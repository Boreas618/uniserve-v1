//! Shared replica-set registry, request routing, adapter loading, and serving-state watch.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use futures::StreamExt as _;
use proto::request::Request;
use tokio::sync::watch;
use tracing::{info, warn};

use super::cache_view::CacheView;
use super::replay_buffer::ReplayBuffer;
use super::replica::{Adapter, AdapterSelection, Replica, Slot};
use super::wal::{ActiveRouteItem, Router, Target, Wal};
use crate::config::Config;
use crate::engine::client::{EngineClient, EngineOp, EngineReply, EngineState, SubmitError};
use crate::engine::hold::{AdmissionGate, GateChanges};
use crate::epoch::Epochs;
use crate::observation::record::Recorder;
use crate::updates::UpdateError;
use crate::updates::observe::Observer;

/// RAII reservation of one newly routed request's `(prefill, decode)` scheduler slots until
/// `replica.submit()` registers the request in the engine client and WAL.
pub(super) struct RouteReservation {
    pending: Arc<std::sync::Mutex<BTreeMap<(u32, u32), usize>>>,
    slots: [Option<(u32, u32)>; 2],
}

impl RouteReservation {
    fn acquire(
        pending: &Arc<std::sync::Mutex<BTreeMap<(u32, u32), usize>>>,
        first: (u32, u32),
        decode: Option<(u32, u32)>,
    ) -> Self {
        let second = decode.filter(|&slot| slot != first);
        let mut map = pending.lock().unwrap_or_else(|e| e.into_inner());
        *map.entry(first).or_insert(0) += 1;
        if let Some(slot) = second {
            *map.entry(slot).or_insert(0) += 1;
        }
        Self {
            pending: Arc::clone(pending),
            slots: [Some(first), second],
        }
    }
}

impl Drop for RouteReservation {
    fn drop(&mut self) {
        let mut map = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        for slot in self.slots.into_iter().flatten() {
            if let Some(count) = map.get_mut(&slot) {
                if *count <= 1 {
                    map.remove(&slot);
                } else {
                    *count -= 1;
                }
            }
        }
    }
}

/// Keeps deployment updates and replica recovery out of a daemon handoff.
pub(crate) struct QuiesceGuard<'a> {
    _deployment: tokio::sync::MutexGuard<'a, ()>,
    _replicas: Vec<tokio::sync::OwnedMutexGuard<()>>,
}

/// Counts one new request in [`Replicas::held`] while it waits for a
/// replica, whichever way the wait ends: served, failed, or dropped with its
/// client.
struct Waiting<'a>(&'a AtomicUsize);

impl<'a> Waiting<'a> {
    fn new(held: &'a AtomicUsize) -> Self {
        held.fetch_add(1, Ordering::Relaxed);
        Self(held)
    }
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The changes of a deployment's serving state: its set of replicas, and each replica's hold
/// and engine lifecycle state.
pub(crate) struct StatusChanges {
    replicas: watch::Receiver<Vec<Arc<Replica>>>,
    holds: Vec<GateChanges>,
    engines: Vec<watch::Receiver<EngineState>>,
}

impl StatusChanges {
    /// The changes of `replicas` from now on.
    fn of(replicas: &Replicas) -> Self {
        let mut changes = Self {
            replicas: replicas.subscribe_serving(),
            holds: Vec::new(),
            engines: Vec::new(),
        };
        changes.follow();
        changes
    }

    /// Follows the replicas that serve now: their holds and the engines those serve with.
    fn follow(&mut self) {
        let current = self.replicas.borrow_and_update().clone();
        self.holds = current
            .iter()
            .map(|replica| replica.hold_changes())
            .collect();
        self.engines = current
            .iter()
            .filter_map(|replica| replica.client())
            .map(|client| client.states())
            .collect();
    }

    /// Resolves at the deployment's next change of serving state, and follows the replicas and
    /// engines that serve after it.
    pub(crate) async fn changed(&mut self) {
        {
            let Self {
                replicas,
                holds,
                engines,
            } = self;
            let mut waits: Vec<
                std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + '_>>,
            > = vec![Box::pin(async move {
                // A deployment whose replica set is gone changes no more.
                if replicas.changed().await.is_err() {
                    std::future::pending::<()>().await;
                }
            })];
            for hold in holds.iter_mut() {
                waits.push(Box::pin(hold.changed()));
            }
            for engine in engines.iter_mut() {
                waits.push(Box::pin(async move {
                    if engine.changed().await.is_err() {
                        std::future::pending::<()>().await;
                    }
                }));
            }
            futures::future::select_all(waits).await;
        }
        self.follow();
    }
}

/// A serving scheduler a route may name.
struct Candidate {
    replica: Arc<Replica>,
    scheduler: u32,
    slot: Slot,
}

/// Where the route `(prefill, decode)`, indices into `candidates`, sends a request: the replica
/// that computes it first and its target, which names a decode replica when that is another one.
fn target(candidates: &[Candidate], (prefill, decode): (usize, usize)) -> (Arc<Replica>, Target) {
    let next = |candidate: &Candidate| candidate.replica.next_target(candidate.scheduler);
    let first = &candidates[prefill];
    let target = Target {
        first: next(first),
        decode: (decode != prefill).then(|| next(&candidates[decode])),
    };
    (Arc::clone(&first.replica), target)
}

/// One post-swap transfer decision produced by `RouteBatch` during live re-evaluation.
struct DecidedTransfer {
    replica: Arc<Replica>,
    wal_id: proto::request::RequestId,
    hold: Arc<AdmissionGate>,
    engine_request: proto::request::RequestId,
    /// Full `(replica, scheduler)` destination chosen once by `Schedule::pick`.
    dest: (u32, u32),
    /// KV positions held by the request (`prompt_len + generated_len`), used to bound concurrent
    /// in-flight handoffs against the destination's step token envelope and live free KV headroom.
    kv_tokens: u64,
    handoff: bool,
    is_active_decode: bool,
}

/// Active `gen > 0` live-decode handoff currently occupying one slot on a
/// `(source_replica, dest_replica)` transfer link.
struct InFlightHandoff {
    source_ordinal: usize,
    wal_id: proto::request::RequestId,
    hold: Arc<AdmissionGate>,
    engine_request: proto::request::RequestId,
    kv_tokens: u64,
}

/// Physical and configuration-derived concurrency window for live-decode handoffs into one
/// destination replica. Every bound derives directly from explicit typed `Config` and live
/// destination scheduler telemetry (zero empirical constants):
/// - `max_in_flight`: parallel rank copy channels (`tensor_parallel_size * queue_depth`), clamped
///   by destination's remaining `max_running_requests - running` capacity.
/// - `token_budget`: destination's step pipeline envelope (`max_num_batched_tokens * queue_depth`),
///   clamped by destination's live reported `slot.free` KV positions (`0` when unmeasured, safely
///   falling back to 1-in-flight so liveness is preserved without oversubscribing unknown capacity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LinkWindow {
    max_in_flight: usize,
    token_budget: u64,
}

impl LinkWindow {
    fn for_destination(dest: &Replica, scheduler: u32) -> Self {
        let config = dest.config();
        let (tp_size, queue_depth) = match &config.placement.worker_groups {
            Some(groups) if !groups.is_empty() => {
                let tp = groups
                    .iter()
                    .map(|g| g.ranks.len().max(1))
                    .min()
                    .unwrap_or(1);
                let qd = groups
                    .iter()
                    .map(|g| g.queue_depth.max(1))
                    .min()
                    .unwrap_or(1);
                (tp, qd)
            }
            _ => (
                config.placement.tensor_parallel_size.get(),
                config.placement.device.queue_depth.get(),
            ),
        };
        let max_num_batched_tokens = config
            .engine
            .max_num_batched_tokens
            .map_or(proto::config::DEFAULT_MAX_NUM_BATCHED_TOKENS, |n| n.get());
        let max_running = config.engine.max_running_requests.get();

        let slots = dest.scheduler_slots();
        let slot = slots
            .iter()
            .find(|(sched, _)| *sched == scheduler)
            .or_else(|| slots.first())
            .map(|(_, slot)| slot);
        let (dest_free_tokens, dest_running) =
            slot.map_or((0, 0), |slot| (slot.free.unwrap_or(0), slot.running));

        let parallel_channels = tp_size.saturating_mul(queue_depth).max(1);
        let free_req_slots = max_running.saturating_sub(dest_running).max(1);
        let max_in_flight = parallel_channels.min(free_req_slots).max(1);

        let step_envelope = u64::try_from(max_num_batched_tokens)
            .unwrap_or(u64::MAX)
            .saturating_mul(u64::try_from(queue_depth).unwrap_or(u64::MAX));
        let token_budget = step_envelope.min(dest_free_tokens);
        Self {
            max_in_flight,
            token_budget,
        }
    }

    /// Whether admitting `next_tokens` alongside `in_flight_count` / `in_flight_tokens` stays
    /// within this link's physical window. Always permits the first entry (`in_flight_count == 0`)
    /// so requests larger than `token_budget` (e.g. 128K contexts) or links before their first
    /// `Stats` report still make forward progress strictly 1-in-flight.
    fn can_admit(self, in_flight_count: usize, in_flight_tokens: u64, next_tokens: u64) -> bool {
        if in_flight_count == 0 {
            return true;
        }
        in_flight_count < self.max_in_flight
            && in_flight_tokens.saturating_add(next_tokens) <= self.token_budget
    }
}

/// Live-decode handoff link key `(source_replica, dest_replica, dest_scheduler)`.
///
/// Keying per destination scheduler matches [`LinkWindow::for_destination`] so multi-scheduler
/// destination replicas (such as intra-host `ExpertUnion`s) pipeline handoffs concurrently across
/// independent destination GPUs rather than serializing all local schedulers onto one link.
type HandoffLink = (usize, u32, u32);

/// Deployment-wide post-swap `SetTransfer` serialization and per-link sliding-window handoff
/// pipeline shared across bulk `reevaluate_transfers` and single-entry `reevaluate_entry`.
#[derive(Default)]
struct HandoffGate {
    /// Program epoch this pipeline state belongs to; advancing `epoch` clears prior state.
    epoch: u64,
    /// Currently in-flight `gen > 0` live-decode handoffs per `(source_replica, dest_replica, dest_scheduler)`.
    in_flight: BTreeMap<HandoffLink, Vec<InFlightHandoff>>,
    /// Remaining queued `gen > 0` live-decode handoffs per `(source_replica, dest_replica, dest_scheduler)`.
    queued: BTreeMap<HandoffLink, std::collections::VecDeque<DecidedTransfer>>,
    /// Whether one background tail-wave driver task is already running for `self.epoch`.
    driver_active: bool,
}

impl HandoffGate {
    fn sync_epoch(&mut self, epoch: u64) {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.in_flight.clear();
            self.queued.clear();
            self.driver_active = false;
        }
    }

    fn prune_settled(&mut self, wal: &Wal) {
        self.in_flight.retain(|_, flights| {
            flights.retain(|flight| {
                wal.is_handoff_in_flight(flight.wal_id, &flight.hold, flight.engine_request)
            });
            !flights.is_empty()
        });
    }

    fn in_flight_load(&self, link: HandoffLink) -> (usize, u64) {
        self.in_flight.get(&link).map_or((0, 0), |flights| {
            let tokens = flights
                .iter()
                .fold(0_u64, |acc, f| acc.saturating_add(f.kv_tokens));
            (flights.len(), tokens)
        })
    }

    fn is_tracked(&self, link: HandoffLink, item: &DecidedTransfer) -> bool {
        if self.in_flight.get(&link).is_some_and(|flights| {
            flights.iter().any(|flight| {
                flight.wal_id == item.wal_id
                    && Arc::ptr_eq(&flight.hold, &item.hold)
                    && flight.engine_request == item.engine_request
            })
        }) {
            return true;
        }
        self.queued.get(&link).is_some_and(|queue| {
            queue.iter().any(|existing| {
                existing.wal_id == item.wal_id
                    && Arc::ptr_eq(&existing.hold, &item.hold)
                    && existing.engine_request == item.engine_request
            })
        })
    }

    fn drop_failed_source(&mut self, ordinal: usize) {
        self.queued.retain(|&(source, _, _), _| source != ordinal);
        self.in_flight
            .retain(|&(source, _, _), _| source != ordinal);
    }

    /// Pops as many queued live-decode handoffs per `(source_replica, dest_replica, dest_scheduler)`
    /// link as fit within each link's live [`LinkWindow`], appending their `SetTransfer` commands
    /// and WAL confirmation records into `by_replica` / `pending_confirm` / `staged_links`.
    fn stage_ready_links(
        &mut self,
        wal: &Wal,
        serving: &[Arc<Replica>],
        by_replica: &mut BTreeMap<usize, TransferBatch>,
        pending_confirm: &mut Vec<PendingTransferConfirm>,
        staged_links: &mut Vec<(HandoffLink, InFlightHandoff)>,
    ) {
        let links: Vec<HandoffLink> = self.queued.keys().copied().collect();
        for link in links {
            let (mut in_flight_count, mut in_flight_tokens) = self.in_flight_load(link);
            let Some(queue) = self.queued.get_mut(&link) else {
                continue;
            };
            while let Some(front) = queue.front() {
                let dest_replica = serving
                    .iter()
                    .find(|replica| u32::try_from(replica.ordinal()).ok() == Some(front.dest.0));
                let window = dest_replica.map_or(
                    LinkWindow {
                        max_in_flight: 1,
                        token_budget: 0,
                    },
                    |replica| LinkWindow::for_destination(replica, front.dest.1),
                );
                if !window.can_admit(in_flight_count, in_flight_tokens, front.kv_tokens) {
                    break;
                }
                let Some(item) = queue.pop_front() else {
                    break;
                };
                let Some(client) = item
                    .replica
                    .client()
                    .filter(|client| client.supports_live_transfer())
                else {
                    continue;
                };
                if !wal.is_placed(item.wal_id, &item.hold, item.engine_request) {
                    continue;
                }
                let ordinal = item.replica.ordinal();
                let kv_tokens = item.kv_tokens;
                pending_confirm.push(PendingTransferConfirm {
                    source_ordinal: ordinal,
                    wal_id: item.wal_id,
                    hold: Arc::clone(&item.hold),
                    engine_request: item.engine_request,
                    handoff: true,
                    dest: item.dest,
                });
                let entry = by_replica.entry(ordinal).or_insert_with(|| TransferBatch {
                    client,
                    handoff: Vec::new(),
                    keep: Vec::new(),
                });
                entry.handoff.push(item.engine_request.0);
                staged_links.push((
                    link,
                    InFlightHandoff {
                        source_ordinal: ordinal,
                        wal_id: item.wal_id,
                        hold: item.hold,
                        engine_request: item.engine_request,
                        kv_tokens,
                    },
                ));
                in_flight_count += 1;
                in_flight_tokens = in_flight_tokens.saturating_add(kv_tokens);
            }
        }
    }
}

struct TransferBatch {
    client: Arc<EngineClient>,
    handoff: Vec<u64>,
    keep: Vec<u64>,
}

struct PendingTransferConfirm {
    source_ordinal: usize,
    wal_id: proto::request::RequestId,
    hold: Arc<AdmissionGate>,
    engine_request: proto::request::RequestId,
    handoff: bool,
    dest: (u32, u32),
}

async fn commit_transfer_wave(
    wal: &Wal,
    epoch: u64,
    by_replica: BTreeMap<usize, TransferBatch>,
    pending_confirm: Vec<PendingTransferConfirm>,
    staged_links: Vec<(HandoffLink, InFlightHandoff)>,
    gate: &mut HandoffGate,
) {
    if by_replica.is_empty() {
        return;
    }

    let mut confirms_by_replica: BTreeMap<usize, Vec<PendingTransferConfirm>> = BTreeMap::new();
    for confirm in pending_confirm {
        // Pre-stage the single chosen `decode` target on the WAL entry BEFORE dispatching
        // `EngineOp::SetTransfer` so an `Event::End(Migratable(Handoff))` arriving ahead of
        // `EngineReply::Operated` still reads `guard.decode == Some(confirm.dest)` instead of
        // falling back to an unpinned `Schedule::pick` re-route. `generation.transfer` and
        // `evaluated_epoch` stay uncommitted until `SetTransfer` confirms success.
        if confirm.handoff {
            wal.stage_decode_if_placed(
                confirm.wal_id,
                &confirm.hold,
                confirm.engine_request,
                confirm.dest,
            );
        }
        confirms_by_replica
            .entry(confirm.source_ordinal)
            .or_default()
            .push(confirm);
    }

    let mut links_by_replica: BTreeMap<usize, Vec<_>> = BTreeMap::new();
    for (link, flight) in staged_links {
        links_by_replica
            .entry(flight.source_ordinal)
            .or_default()
            .push((link, flight));
    }

    let mut updates = tokio::task::JoinSet::new();
    for (
        ordinal,
        TransferBatch {
            client,
            handoff,
            keep,
        },
    ) in by_replica
    {
        if handoff.is_empty() && keep.is_empty() {
            continue;
        }
        updates.spawn(async move {
            let handoff_count = handoff.len();
            let keep_count = keep.len();
            if let Err(error) = client
                .operate(EngineOp::SetTransfer { handoff, keep })
                .await
            {
                warn!(
                    replica = ordinal,
                    handoff = handoff_count,
                    keep = keep_count,
                    %error,
                    "applying post-swap transfer flags on replica failed"
                );
                (ordinal, false)
            } else {
                info!(
                    replica = ordinal,
                    handoff = handoff_count,
                    keep = keep_count,
                    "applied post-swap transfer re-evaluation to live requests"
                );
                (ordinal, true)
            }
        });
    }

    // Commit or revert each replica incrementally as its `SetTransfer` RPC completes rather than
    // waiting behind a cross-replica barrier.
    while let Some(joined) = updates.join_next().await {
        let Ok((ordinal, ok)) = joined else {
            continue;
        };
        if ok {
            for confirm in confirms_by_replica.remove(&ordinal).unwrap_or_default() {
                wal.confirm_transfer_if_placed(
                    confirm.wal_id,
                    &confirm.hold,
                    confirm.engine_request,
                    confirm.handoff,
                    confirm.handoff.then_some(confirm.dest),
                    epoch,
                );
            }
            for (link, flight) in links_by_replica.remove(&ordinal).unwrap_or_default() {
                if wal.is_handoff_in_flight(flight.wal_id, &flight.hold, flight.engine_request) {
                    gate.in_flight.entry(link).or_default().push(flight);
                }
            }
        } else {
            for confirm in confirms_by_replica.remove(&ordinal).unwrap_or_default() {
                if confirm.handoff {
                    wal.revert_staged_decode_if_placed(
                        confirm.wal_id,
                        &confirm.hold,
                        confirm.engine_request,
                        confirm.dest,
                    );
                }
            }
            links_by_replica.remove(&ordinal);
            gate.drop_failed_source(ordinal);
        }
    }

    // Defensive cleanup for any replica whose task panicked or carried no RPC work.
    for (ordinal, confirms) in confirms_by_replica {
        for confirm in confirms {
            if confirm.handoff {
                wal.revert_staged_decode_if_placed(
                    confirm.wal_id,
                    &confirm.hold,
                    confirm.engine_request,
                    confirm.dest,
                );
            }
        }
        gate.drop_failed_source(ordinal);
    }
}

/// The serving replica set and its sequential rollout. Replicas keep a
/// weak reference so an automatic rollback can end the rollout and restore
/// the deployment's request routing.
pub(crate) struct Replicas {
    this: std::sync::Weak<Self>,
    serving: watch::Sender<Vec<Arc<Replica>>>,
    replacing: tokio::sync::Mutex<()>,
    adapters: Arc<std::sync::Mutex<BTreeMap<String, Adapter>>>,
    /// The updater, so a replica that loses its engine asks whether an
    /// update in flight owns that decision.
    updates: std::sync::Weak<crate::updates::Updater>,
    /// Shared epoch table, read by replicas checking whether their epoch still serves.
    epochs: Arc<Epochs>,
    /// The new requests that wait for a replica to accept them.
    held: AtomicUsize,
    /// The next waiter number ([`Self::route`]): each request the deployment's schedule is asked
    /// to route takes one, under which the router counts its wait for a route.
    waiters: AtomicU64,
    /// Monotonic round-robin cursor distributing tie-breaks and `EngineOp::Route` / `RouteBatch`
    /// RPCs evenly across all serving replicas instead of pinning to replica 0.
    route_cursor: AtomicUsize,
    /// Serializes slot selection across concurrent arrivals on multi-scheduler deployments so each
    /// request observes the previous request's [`Self::pending_routes`] reservation instead of a
    /// burst stamping identical stale loads onto one DP rank. Never held across deferral waits.
    route_gate: tokio::sync::Mutex<()>,
    /// In-flight `(replica, scheduler)` slot reservations held between route selection and
    /// `replica.submit()` registration in `EngineClient` / `Wal`.
    pending_routes: Arc<std::sync::Mutex<BTreeMap<(u32, u32), usize>>>,
    /// Monotonic counter incremented before each committed program swap re-evaluation so in-flight
    /// submissions detect racing swaps with a single lock-free atomic read and stale swaps abort.
    program_epoch: Arc<AtomicU64>,
    /// Wakes any in-flight paced post-swap handoff loop immediately when [`Self::program_epoch`]
    /// advances so a superseded swap exits cleanly without waiting for prior handoffs to settle.
    program_epoch_notify: Arc<tokio::sync::Notify>,
    /// Serializes post-swap `Wal` transfer updates, `EngineOp::SetTransfer` dispatches, and the
    /// deployment-wide 1-in-flight per `(source_replica, dest_replica)` live-decode handoff
    /// pipeline across both bulk swaps and single-entry `reevaluate_entry`.
    handoff_gate: Arc<tokio::sync::Mutex<HandoffGate>>,
    /// The part share of the epoch update in flight, while its targets serve beside the replicas
    /// they replace ([`Split`]).
    split: std::sync::Mutex<Option<Split>>,
    /// Pure host-RAM write-ahead log shared across all replicas of this leader.
    wal: Arc<Wal>,
    /// Pure host-RAM real-batch replay buffer shared across all replicas of this leader.
    replay_buffer: Arc<ReplayBuffer>,
    /// Automatic GPU failover notification sender shared with every current and future replica.
    failover: std::sync::Mutex<
        Option<tokio::sync::mpsc::UnboundedSender<super::failover::FailoverRequest>>,
    >,
    /// Post-commit serving-loss notification sender shared with every current and future replica.
    serving_loss:
        std::sync::Mutex<Option<tokio::sync::mpsc::UnboundedSender<super::replica::ServingLoss>>>,
    /// Leader-owned cumulative per-scheduler cache view (confirmed + expected blocks), synced to
    /// every serving engine's read-only router mirror.
    pub(super) cache_view: Arc<CacheView>,
}

/// The two sides of an epoch update whose targets take a part of the new requests
/// (`update_config.share`): each target is a replica of its own beside the replica it replaces,
/// and each new request of the replicas the update moves goes to one side, the targets taking
/// their share as the weighted clusters of a route do (Envoy). The side is chosen by smooth
/// weighted round robin (nginx's upstream balancing): every request adds the targets' share to a
/// credit, and a credit of [`hlse_core::updater::WHOLE`] or more sends the request to the
/// targets and pays it, so of any `WHOLE` consecutive requests the targets take their share
/// exactly. Replicas the update does not move are on both sides.
struct Split {
    /// The replicas the update moves, serving the previous epoch.
    previous: Vec<Arc<Replica>>,
    /// The target replicas beside them.
    targets: Vec<Arc<Replica>>,
    /// The targets' credit, in thousandths of a request.
    credit: u32,
}

impl Split {
    /// Whether the next new request goes to the targets, when they take `share` thousandths.
    fn next_to_targets(&mut self, share: u32) -> bool {
        let whole = hlse_core::updater::WHOLE;
        self.credit = self.credit.saturating_add(share.min(whole));
        if self.credit >= whole {
            self.credit -= whole;
            true
        } else {
            false
        }
    }
}

impl Replicas {
    /// Builds the shared replica registry over optional initial engine clients (`None` for a
    /// closed/lost replica handed across daemon exec so an incoming update can recover it).
    #[expect(
        clippy::too_many_arguments,
        reason = "initial clients, options, observer, recorder, updater, epochs, WAL and replay buffer"
    )]
    pub(super) fn new_optional(
        clients: Vec<Option<Arc<EngineClient>>>,
        options: &Config,
        observer: Arc<Observer>,
        recorder: Recorder,
        updates: &Arc<crate::updates::Updater>,
        epochs: Arc<Epochs>,
        wal: Arc<Wal>,
        replay_buffer: Arc<ReplayBuffer>,
    ) -> Arc<Self> {
        let adapters = Arc::new(std::sync::Mutex::new(BTreeMap::new()));
        let updates = Arc::downgrade(updates);
        // Each replica's migrator routes every migrated request's continuation (`Drain`,
        // `Transfer`, `Loss`, and `Handoff`) through this registry ([`Self::route`]), which it
        // refers to without keeping it alive.
        let replicas = Arc::new_cyclic(|routes: &std::sync::Weak<Self>| {
            let initial: Vec<Arc<Replica>> = clients
                .into_iter()
                .enumerate()
                .map(|(index, client)| {
                    Replica::new_optional(
                        options,
                        client,
                        Arc::clone(&observer),
                        recorder.clone(),
                        index,
                        Arc::clone(&epochs),
                        std::sync::Weak::clone(&updates),
                        Arc::clone(&adapters),
                        std::sync::Weak::clone(routes) as std::sync::Weak<dyn Router>,
                        Arc::clone(&wal),
                        Arc::clone(&replay_buffer),
                    )
                })
                .collect();
            Self {
                this: std::sync::Weak::clone(routes),
                serving: watch::Sender::new(initial),
                replacing: tokio::sync::Mutex::new(()),
                adapters,
                updates,
                epochs,
                held: AtomicUsize::new(0),
                waiters: AtomicU64::new(1),
                route_cursor: AtomicUsize::new(0),
                route_gate: tokio::sync::Mutex::new(()),
                pending_routes: Arc::new(std::sync::Mutex::new(BTreeMap::new())),
                program_epoch: Arc::new(AtomicU64::new(0)),
                program_epoch_notify: Arc::new(tokio::sync::Notify::new()),
                handoff_gate: Arc::new(tokio::sync::Mutex::new(HandoffGate::default())),
                split: std::sync::Mutex::new(None),
                wal,
                replay_buffer,
                failover: std::sync::Mutex::new(None),
                serving_loss: std::sync::Mutex::new(None),
                cache_view: Arc::new(CacheView::default()),
            }
        });
        for replica in replicas.list() {
            if let Some(client) = replica.client() {
                let ordinal = u32::try_from(replica.ordinal()).unwrap_or(u32::MAX);
                replicas.attach_client_cache(ordinal, &client);
                replica.monitor();
            }
        }
        replicas.sync_cache_topology(None);
        replicas
    }

    /// Builds routing candidates with each scheduler's effective running load: live engine
    /// in-flight requests + pending disaggregated decode handoffs in [`Self::wal`] + in-flight
    /// route-to-submit reservations in [`Self::pending_routes`].
    fn candidates_with_reservations(&self, serving: &[Arc<Replica>]) -> Vec<Candidate> {
        let mut candidates = candidates_of(serving);
        let pending_decodes = self.wal.pending_decode_counts();
        let pending_routes = self
            .pending_routes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for candidate in &mut candidates {
            let key = (candidate.slot.replica, candidate.slot.scheduler);
            if let Some(&count) = pending_decodes.get(&key) {
                candidate.slot.running = candidate.slot.running.saturating_add(count);
            }
            if let Some(&count) = pending_routes.get(&key) {
                candidate.slot.running = candidate.slot.running.saturating_add(count);
            }
        }
        candidates
    }

    /// Attaches the leader's `CacheView` delta sink onto `client` for `replica`.
    fn attach_client_cache(&self, replica: u32, client: &Arc<EngineClient>) {
        let weak = std::sync::Weak::clone(&self.this);
        client.set_cache_delta_sink(Arc::new(move |delta| {
            if let Some(replicas) = weak.upgrade() {
                replicas.on_cache_delta(replica, delta);
            }
        }));
    }

    /// Applies one scheduler `CacheDelta` from `replica` and broadcasts any resulting `CacheSync`
    /// to every serving engine's read-only router mirror.
    fn on_cache_delta(&self, replica: u32, delta: proto::request::wire::CacheDelta) {
        if let Some(sync) = self.cache_view.apply_delta(replica, delta) {
            self.broadcast_cache_sync(sync);
        }
    }

    /// Broadcasts `sync` to every replica's live `EngineClient` over its ordered priority write
    /// lane.
    fn broadcast_cache_sync(&self, sync: proto::request::wire::CacheSync) {
        let replicas = self.list();
        for replica in replicas {
            if let Some(client) = replica.client() {
                client.send_cache_sync(sync.clone());
            }
        }
    }

    /// Synchronizes cache-view topology after a replica list change or client install: prunes
    /// departed replicas, updates multi-scheduler reporting (`total_schedulers > 1`), and sends
    /// a full mirror snapshot to `new_client` when multi-scheduler routing or cached state is
    /// active. When `new_client` is `Some((ordinal, client))`, `client.schedulers()` replaces any
    /// older client still attached to `ordinal` so `Replica::install_engine` never double-counts a
    /// single-scheduler replica during relaunch or standby promotion.
    fn sync_cache_topology(&self, new_client: Option<(u32, &Arc<EngineClient>)>) {
        let replicas = self.list();
        let active_ordinals: std::collections::HashSet<u32> = replicas
            .iter()
            .map(|r| u32::try_from(r.ordinal()).unwrap_or(u32::MAX))
            .collect();
        if let Some(removed) = self.cache_view.retain_replicas(&active_ordinals) {
            self.broadcast_cache_sync(removed);
        }
        let mut total_schedulers: usize = 0;
        let mut replaced_existing = false;
        for replica in &replicas {
            let ordinal = u32::try_from(replica.ordinal()).unwrap_or(u32::MAX);
            if let Some((new_ord, client)) = new_client
                && ordinal == new_ord
            {
                replaced_existing = true;
                total_schedulers = total_schedulers
                    .saturating_add(usize::try_from(client.schedulers()).unwrap_or(0));
            } else if let Some(client) = replica.client() {
                total_schedulers = total_schedulers
                    .saturating_add(usize::try_from(client.schedulers()).unwrap_or(0));
            }
        }
        if let Some((_, client)) = new_client
            && !replaced_existing
        {
            total_schedulers =
                total_schedulers.saturating_add(usize::try_from(client.schedulers()).unwrap_or(0));
        }
        let reporting = total_schedulers > 1;
        let toggled = self.cache_view.set_reporting(reporting);
        if let Some(enabled) = toggled {
            // `CacheView` starts with `reporting == false` (matching each engine's startup state),
            // so `toggled` fires only on actual `false -> true` or `true -> false` transitions;
            // every transition (including 2 -> 1 scale-down with empty slots) must broadcast so no
            // surviving engine stays stuck with `cache_reporting = true`.
            self.broadcast_cache_sync(proto::request::wire::CacheSync {
                full_reset: false,
                reporting: Some(enabled),
                slots: Vec::new(),
            });
        }
        if let Some((_, client)) = new_client {
            let snapshot = self.cache_view.full_snapshot(reporting);
            if reporting || !snapshot.slots.is_empty() || toggled == Some(false) {
                client.send_cache_sync(snapshot);
            }
        }
    }

    /// Subscribes to changes in the serving replica list.
    fn subscribe_serving(&self) -> watch::Receiver<Vec<Arc<Replica>>> {
        self.serving.subscribe()
    }

    /// All replicas currently in the deployment.
    pub(crate) fn list(&self) -> Vec<Arc<Replica>> {
        self.serving.borrow().clone()
    }

    /// Enables GPU failover notifications across every existing and future replica in this
    /// registry, returning the receiver consumed by [`crate::node::serve::Node`].
    pub(crate) fn enable_failover(
        &self,
    ) -> tokio::sync::mpsc::UnboundedReceiver<super::failover::FailoverRequest> {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        *service::lock(&self.failover) = Some(tx.clone());
        for replica in self.list() {
            replica.set_failover(tx.clone());
        }
        rx
    }

    /// Enables post-commit serving-loss notifications across every existing and future replica in
    /// this registry, returning the receiver consumed by [`crate::node::serve::Node`].
    pub(crate) fn enable_serving_loss(
        &self,
    ) -> tokio::sync::mpsc::UnboundedReceiver<super::replica::ServingLoss> {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        *service::lock(&self.serving_loss) = Some(tx.clone());
        for replica in self.list() {
            replica.set_serving_loss(tx.clone());
        }
        rx
    }

    /// Retains at least `span` of scheduler reports on every serving replica's observer.
    pub(super) fn retain_observer_span(&self, span: Duration) {
        for replica in self.list() {
            replica.retain_observer_span(span);
        }
    }

    /// Adds a replica to the serving set (used during startup and exec adoption).
    pub(super) fn push(&self, replica: Arc<Replica>) {
        let ordinal = u32::try_from(replica.ordinal()).unwrap_or(u32::MAX);
        let client = replica.client();
        self.serving.send_modify(|replicas| replicas.push(replica));
        if let Some(client) = &client {
            self.attach_client_cache(ordinal, client);
        }
        self.sync_cache_topology(client.as_ref().map(|client| (ordinal, client)));
    }

    /// Replaces the serving replica list during an epoch switch or rollback.
    pub(super) fn replace_serving(&self, replicas: Vec<Arc<Replica>>) {
        let clients: Vec<(u32, Arc<EngineClient>)> = replicas
            .iter()
            .filter_map(|replica| {
                let ordinal = u32::try_from(replica.ordinal()).unwrap_or(u32::MAX);
                replica.client().map(|client| (ordinal, client))
            })
            .collect();
        self.serving.send_replace(replicas);
        for (ordinal, client) in &clients {
            self.attach_client_cache(*ordinal, client);
        }
        self.sync_cache_topology(None);
        let total_schedulers: usize = clients
            .iter()
            .map(|(_, client)| usize::try_from(client.schedulers()).unwrap_or(0))
            .sum();
        let reporting = total_schedulers > 1;
        let snapshot = self.cache_view.full_snapshot(reporting);
        if reporting || !snapshot.slots.is_empty() {
            for (_, client) in &clients {
                client.send_cache_sync(snapshot.clone());
            }
        }
    }

    /// Creates a new replica wired into this registry's shared epoch table, updater, adapters and
    /// routing.
    pub(super) fn create_replica_optional(
        self: &Arc<Self>,
        options: &Config,
        client: Option<Arc<EngineClient>>,
        observer: Arc<Observer>,
        recorder: Recorder,
        ordinal: usize,
    ) -> Arc<Replica> {
        let replica = Replica::new_optional(
            options,
            client,
            observer,
            recorder,
            ordinal,
            Arc::clone(&self.epochs),
            std::sync::Weak::clone(&self.updates),
            Arc::clone(&self.adapters),
            Arc::downgrade(self) as std::sync::Weak<dyn Router>,
            Arc::clone(&self.wal),
            Arc::clone(&self.replay_buffer),
        );
        if let Some(tx) = service::lock(&self.failover).clone() {
            replica.set_failover(tx);
        }
        if let Some(tx) = service::lock(&self.serving_loss).clone() {
            replica.set_serving_loss(tx);
        }
        replica
    }

    pub(super) fn create_replica(
        self: &Arc<Self>,
        options: &Config,
        client: Arc<EngineClient>,
        observer: Arc<Observer>,
        recorder: Recorder,
        ordinal: usize,
    ) -> Arc<Replica> {
        self.create_replica_optional(options, Some(client), observer, recorder, ordinal)
    }

    /// The shared epoch records.
    pub(super) fn epochs(&self) -> &Arc<Epochs> {
        &self.epochs
    }

    /// The replicas that serve requests now.
    pub(super) fn serving_now(&self) -> Vec<Arc<Replica>> {
        self.serving
            .borrow()
            .iter()
            .filter(|replica| replica.is_serving())
            .cloned()
            .collect()
    }

    /// The replicas a new request may not go to: none, but while an epoch update's targets take
    /// a part of the new requests ([`Split`]), those of the side this request does not go to.
    /// Each call is the choice of one request's side, made once per request.
    pub(super) fn excluded(&self) -> Vec<Arc<Replica>> {
        let mut split = service::lock(&self.split);
        let Some(split) = split.as_mut() else {
            return Vec::new();
        };
        let (side, other) = if split.next_to_targets(self.epochs.routed_share()) {
            (&split.targets, &split.previous)
        } else {
            (&split.previous, &split.targets)
        };
        // A side none of whose replicas serves now leaves the request to the other: it is not
        // held for a side that cannot take it.
        if !side.iter().any(|replica| replica.is_serving()) {
            return Vec::new();
        }
        other.clone()
    }

    /// Splits the new requests of the replicas `previous` between them and the target replicas
    /// `targets` beside them, the targets taking the routed share ([`Split`]).
    pub(super) fn begin_split(&self, previous: Vec<Arc<Replica>>, targets: Vec<Arc<Replica>>) {
        *service::lock(&self.split) = Some(Split {
            previous,
            targets,
            credit: 0,
        });
    }

    /// Ends the split of the epoch update in flight: one side alone takes the new requests.
    pub(super) fn end_split(&self) {
        *service::lock(&self.split) = None;
    }

    /// Number of new requests currently held waiting for a ready replica.
    pub(super) fn held(&self) -> usize {
        self.held.load(Ordering::Relaxed)
    }

    /// Changes of the deployment's serving state from now on.
    pub(super) fn status_changes(&self) -> StatusChanges {
        StatusChanges::of(self)
    }

    /// Attempts to lock deployment-wide replacement without waiting.
    pub(super) fn try_lock_replacing(
        &self,
    ) -> Result<tokio::sync::MutexGuard<'_, ()>, tokio::sync::TryLockError> {
        self.replacing.try_lock()
    }

    /// Quiesces the deployment and every replica so an exec handoff can proceed safely.
    pub(super) async fn quiesce(&self) -> QuiesceGuard<'_> {
        let deployment = self.replacing.lock().await;
        let mut replicas = Vec::new();
        for replica in self.list() {
            replicas.push(replica.lock_replacing().await);
        }
        QuiesceGuard {
            _deployment: deployment,
            _replicas: replicas,
        }
    }

    /// Assigns a new request to the least loaded ready replica, waiting if none serves yet.
    pub(super) async fn wait_ready(&self) -> Result<Arc<Replica>, SubmitError> {
        let mut observed = self.serving.subscribe();
        'changed: loop {
            let replicas = observed.borrow_and_update().clone();
            if let Some(replica) = replicas
                .iter()
                .filter(|replica| replica.is_serving())
                .min_by_key(|replica| replica.in_flight())
            {
                return Ok(Arc::clone(replica));
            }
            // The request waits on every replica at once, and counts once.
            let _waiting = Waiting::new(&self.held);
            let mut ready: futures::stream::FuturesUnordered<_> = replicas
                .into_iter()
                .map(|replica| async move { replica.wait_engine().await.map(|()| replica) })
                .collect();
            let mut failure = None;
            loop {
                tokio::select! {
                    changed = observed.changed() => {
                        if changed.is_err() {
                            return Err(SubmitError::Unavailable(
                                "the daemon stopped serving requests".into(),
                            ));
                        }
                        continue 'changed;
                    }
                    result = ready.next() => match result {
                        Some(Ok(replica)) => return Ok(replica),
                        Some(Err(error)) => failure = Some(error),
                        None => {
                            return Err(failure.unwrap_or_else(|| {
                                SubmitError::Unavailable("no replica serves requests".into())
                            }));
                        }
                    }
                }
            }
        }
    }

    /// Returns an `EngineClient` for any currently serving replica, preferring clients that are
    /// actively serving, then live clients, before falling back to any installed replica client so
    /// a dead or draining replica 0 never blocks failover onto healthy replicas `1..N`.
    pub(super) fn any_client(&self) -> Option<Arc<EngineClient>> {
        let serving = self.serving_now();
        serving
            .iter()
            .filter_map(|replica| replica.client())
            .find(|client| client.is_serving())
            .or_else(|| {
                serving
                    .iter()
                    .filter_map(|replica| replica.client())
                    .find(|client| client.is_alive())
            })
            .or_else(|| {
                let all = self.list();
                all.iter()
                    .filter_map(|replica| replica.client())
                    .find(|client| client.is_serving())
                    .or_else(|| {
                        all.iter()
                            .filter_map(|replica| replica.client())
                            .find(|client| client.is_alive())
                    })
                    .or_else(|| all.into_iter().find_map(|replica| replica.client()))
            })
    }

    /// Starts parked standbys for every replica in the deployment.
    pub(crate) fn start_standbys(&self) {
        for replica in self.list() {
            replica.start_standby();
        }
    }

    /// Waits for a currently serving replica and returns its live `EngineClient`.
    pub(super) async fn wait_client(&self) -> Result<Arc<EngineClient>, SubmitError> {
        if let Some(client) = self.any_client().filter(|client| client.is_serving()) {
            return Ok(client);
        }
        let replica = self.wait_ready().await?;
        replica
            .client()
            .filter(|client| client.is_serving())
            .ok_or_else(|| {
                SubmitError::Unavailable("serving replica has no engine client".to_owned())
            })
    }

    /// Waits event-driven for a serving `EngineClient` distinct from `excluded`, waking as soon as
    /// a replacement engine starts serving or failing immediately if no replica serves anymore.
    pub(super) async fn wait_client_other_than(
        &self,
        excluded: &Arc<EngineClient>,
    ) -> Result<Arc<EngineClient>, SubmitError> {
        let mut changes = self.status_changes();
        loop {
            let serving = self.serving_now();
            if let Some(client) = serving
                .iter()
                .filter_map(|replica| replica.client())
                .find(|client| client.is_serving() && !Arc::ptr_eq(client, excluded))
            {
                return Ok(client);
            }
            if !serving.iter().any(|replica| replica.is_serving()) {
                let replica = self.wait_ready().await?;
                if let Some(client) = replica
                    .client()
                    .filter(|client| client.is_serving() && !Arc::ptr_eq(client, excluded))
                {
                    return Ok(client);
                }
            }
            changes.changed().await;
        }
    }

    /// Routes a request to the `(prefill, decode)` schedulers its route names, the
    /// `(replica, scheduler)` coordinates the deployment's `Schedule::pick` chose for it, and
    /// returns the replica that computes it first with where it goes. A new request and every
    /// migration continuation (`Drain`, `Transfer`, `Loss`, and `Handoff`) are routed alike
    /// ([`super::wal`]).
    ///
    /// The leader makes no routing decision of its own: a route that names no serving scheduler
    /// (the schedule placed the request nowhere, or the scheduler it named stopped serving) is
    /// decided again by the deployment's schedule, lent the request and the schedulers serving
    /// now on a serving engine ([`EngineOp::Route`]). A request the schedule places nowhere waits
    /// and is routed again, until a deadline the caller sets ends the wait.
    pub(super) async fn route(
        &self,
        request: &Request,
        prefill_slot: Option<(u32, u32)>,
        decode_slot: Option<(u32, u32)>,
        lender: Option<&proto::request::Lend>,
    ) -> Result<(Arc<Replica>, Target), SubmitError> {
        let (replica, target, _reservation) = self
            .route_reserved(request, prefill_slot, decode_slot, lender)
            .await?;
        Ok((replica, target))
    }

    /// Routes a request and returns an RAII [`RouteReservation`] keeping its chosen `(prefill,
    /// decode)` slots reflected in candidate loads until `replica.submit()` registers the request
    /// in the engine client and WAL.
    pub(super) async fn route_reserved(
        &self,
        request: &Request,
        mut prefill_slot: Option<(u32, u32)>,
        mut decode_slot: Option<(u32, u32)>,
        lender: Option<&proto::request::Lend>,
    ) -> Result<(Arc<Replica>, Target, RouteReservation), SubmitError> {
        // While an epoch update's targets take a part of the new requests, this request goes to
        // one side ([`Replicas::excluded`]): a route the schedule chose on the other side is
        // decided again by the schedule over this side's schedulers.
        let excluded = self.excluded();
        let on_side =
            |replica: &Arc<Replica>| !excluded.iter().any(|other| Arc::ptr_eq(other, replica));
        // The request's waiter number, the same in each ask while this call holds it; taken at
        // its first ask, so a request whose route stands takes none.
        let mut waiter = None;
        let mut route_wait_started: Option<tokio::time::Instant> = None;
        // Cached lightweight wire projection of `request` for `EngineOp::Route`: encoded at most
        // once across deferral retries and never computed at all for local zero-IPC routes.
        let mut encoded_route_request: Option<Vec<u8>> = None;
        loop {
            self.wait_ready().await?;
            // Hold `route_gate` across serving-snapshot -> route -> reserve so concurrent arrival
            // bursts observe each prior placement's `+1` load immediately instead of piling onto
            // one rank whose `free` report is stale by `report_period`. Always dropped before any
            // deferral wait below.
            let route_guard = self.route_gate.lock().await;
            let mut serving = self.serving_now();
            if serving.iter().any(&on_side) {
                serving.retain(&on_side);
            }
            let mut status = self.status_changes();
            let mut records: Vec<watch::Receiver<u64>> = serving
                .iter()
                .map(|replica| replica.observer().records())
                .collect();
            let mut completions: Vec<watch::Receiver<u64>> = serving
                .iter()
                .filter_map(|replica| replica.client())
                .map(|client| client.completions())
                .collect();

            let reserve_and_return =
                |candidates: &[Candidate], (prefill, decode): (usize, usize)| {
                    let first_key = (
                        candidates[prefill].slot.replica,
                        candidates[prefill].slot.scheduler,
                    );
                    let decode_key = (decode != prefill).then_some((
                        candidates[decode].slot.replica,
                        candidates[decode].slot.scheduler,
                    ));
                    let reservation =
                        RouteReservation::acquire(&self.pending_routes, first_key, decode_key);
                    let (replica, resolved) = target(candidates, (prefill, decode));
                    (replica, resolved, reservation)
                };

            let candidates = self.candidates_with_reservations(&serving);
            let find = |pair: (u32, u32)| {
                candidates
                    .iter()
                    .position(|c| c.slot.replica == pair.0 && c.slot.scheduler == pair.1)
            };
            if let Some(prefill) = prefill_slot.and_then(find) {
                let resolved_decode = match decode_slot {
                    Some(pair) => find(pair),
                    None => Some(prefill),
                };
                if let Some(decode) = resolved_decode {
                    let out = reserve_and_return(&candidates, (prefill, decode));
                    drop(route_guard);
                    return Ok(out);
                }
                // A named disaggregated decode target is no longer serving (or lies on the
                // excluded side of an epoch update): fall through to re-route through the
                // schedule instead of silently collapsing decode onto the prefill replica.
            }

            // Local zero-IPC routing for `Request::Media`: `EngineOp::Route` never invokes Wasm
            // `Schedule::pick` for media requests, so serializing the payload over IPC is pure
            // overhead. Break equal-load ties round-robin via `route_cursor`.
            if matches!(request, Request::Media(_)) {
                if lender.is_some() {
                    return Err(SubmitError::Unavailable(
                        "media requests do not support held re-routing".to_owned(),
                    ));
                }
                if let Some(chosen) = pick_least_loaded(&candidates, &self.route_cursor, |_| true) {
                    let out = reserve_and_return(&candidates, (chosen, chosen));
                    drop(route_guard);
                    return Ok(out);
                }
            }

            // Local zero-IPC role-aware routing for explicit heterogeneous `Prefill` / `Decode`
            // pools (`[[replicas]]` with `package = None`): pick directly from live `(running,
            // free, role)` snapshots without serializing the prompt over IPC to an engine.
            if let Some((prefill, decode)) =
                self.route_local_heterogeneous(request, &candidates, lender)
            {
                let out = reserve_and_return(&candidates, (prefill, decode));
                drop(route_guard);
                return Ok(out);
            }

            let waiter =
                *waiter.get_or_insert_with(|| self.waiters.fetch_add(1, Ordering::Relaxed));
            // A held slot indexes the current candidate list. Recompute the index
            // if the schedule waits and the set of serving replicas changes.
            let held = lender.and_then(|source| {
                // Compute each replica's prefix-sum scheduler base across all deployment replicas
                // so heterogeneous pools (e.g. `DEP4 + TP4` with `[4, 1]` schedulers) never
                // collide on precopy owner ordinals.
                let all = self.list();
                let mut bases = Vec::with_capacity(all.len());
                let mut next_base = 0u32;
                for replica in &all {
                    bases.push((replica.ordinal(), next_base));
                    let count = replica
                        .client()
                        .map_or(1, |client| client.capabilities().schedulers.max(1));
                    next_base = next_base.saturating_add(count);
                }
                candidates
                    .iter()
                    .position(|candidate| {
                        candidate.replica.client().is_some_and(|client| {
                            let base = bases
                                .iter()
                                .find(|&&(ordinal, _)| ordinal == candidate.replica.ordinal())
                                .map_or_else(
                                    || {
                                        candidate
                                            .slot
                                            .replica
                                            .saturating_mul(client.capabilities().schedulers.max(1))
                                    },
                                    |&(_, base)| base,
                                );
                            let ordinal = base.saturating_add(candidate.slot.scheduler);
                            client.holds_precopy(source, ordinal)
                        })
                    })
                    .and_then(|index| u32::try_from(index).ok())
            });
            let encoded =
                encoded_route_request.get_or_insert_with(|| encode_route_projection(request));
            (prefill_slot, decode_slot) = self
                .routed(&serving, encoded, &candidates, waiter, held)
                .await?;
            if let Some(prefill) = prefill_slot.and_then(find) {
                let resolved_decode = match decode_slot {
                    Some(pair) => find(pair),
                    None => Some(prefill),
                };
                // Re-verify both chosen replicas are still serving after the `EngineOp::Route`
                // RPC so a replica that transitioned to `Draining`/`Lost` mid-RPC triggers a
                // clean refresh & re-route instead of handing back a non-serving replica.
                if let Some(decode) = resolved_decode
                    && candidates[prefill].replica.is_serving()
                    && candidates[decode].replica.is_serving()
                {
                    let out = reserve_and_return(&candidates, (prefill, decode));
                    drop(route_guard);
                    return Ok(out);
                }
            }
            drop(route_guard);
            if prefill_slot.is_none() {
                // Wait event-driven for any scheduler stats report (free KV positions), request
                // completion, replica/engine status change, or the configured `starvation_timeout`
                // bound (so `Router::starved_at` runs promptly even on an idle/quiet cluster;
                // sleeps purely event-driven with zero timer when unset).
                let started = *route_wait_started.get_or_insert_with(tokio::time::Instant::now);
                let starvation_bound = serving
                    .first()
                    .and_then(|replica| replica.config().engine.scheduler.starvation_timeout)
                    .filter(|duration| !duration.is_zero());
                let starvation_sleep = async {
                    match starvation_bound {
                        Some(bound) => {
                            let deadline = started + bound + Duration::from_millis(1);
                            tokio::time::sleep_until(deadline).await;
                        }
                        None => std::future::pending().await,
                    }
                };
                tokio::select! {
                    () = crate::updates::observe::next_record(&mut records) => {}
                    () = crate::updates::observe::next_record(&mut completions) => {}
                    () = status.changed() => {}
                    () = starvation_sleep => {
                        // Reset so if routing still defers (e.g. every slot genuinely lacks room),
                        // the next wait sleeps a fresh bound instead of spinning at 0ns.
                        route_wait_started = None;
                    }
                }
            }
        }
    }

    /// Current monotonic program-swap epoch (lock-free hot-path read for `Leader::submit_routed`).
    pub(super) fn program_epoch(&self) -> u64 {
        self.program_epoch.load(Ordering::Acquire)
    }

    /// Advances the monotonic program-swap epoch on commit before snapshotting active WAL entries
    /// and immediately wakes any superseded paced handoff loop.
    pub(super) fn advance_program_epoch(&self) -> u64 {
        let next = self.program_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        self.program_epoch_notify.notify_waiters();
        next
    }

    /// Re-evaluates every active generation request sequentially against the newly installed
    /// `Schedule::pick` in one [`EngineOp::RouteBatch`] call (accumulating working slot loads
    /// across items without double-counting held slots), dispatches one batched
    /// [`EngineOp::SetTransfer`] per affected replica, and commits `WalEntry.request.transfer`
    /// plus the single chosen `decode` destination only after the source engine confirms.
    pub(super) async fn reevaluate_transfers(
        &self,
        epoch: u64,
        wal: &Wal,
        active: Vec<ActiveRouteItem>,
    ) {
        if active.is_empty() || self.program_epoch() != epoch {
            return;
        }
        let serving = self.serving_now();
        let candidates = candidates_of(&serving);
        if candidates.is_empty() {
            return;
        }
        let replica_holds: Vec<Arc<AdmissionGate>> = candidates
            .iter()
            .map(|candidate| candidate.replica.hold())
            .collect();
        let slots = wire_slots_of(&candidates);

        struct EligibleItem {
            replica: Arc<Replica>,
            wal_id: proto::request::RequestId,
            hold: Arc<AdmissionGate>,
            current_coords: (u32, u32),
            engine_request: proto::request::RequestId,
            kv_tokens: u64,
            is_active_decode: bool,
        }

        let mut eligible = Vec::with_capacity(active.len());
        let mut wire_items = Vec::with_capacity(active.len());
        let mut router_clients: Vec<Arc<EngineClient>> = Vec::new();

        for item in active {
            let Some(current_slot) = resolve_candidate(
                &candidates,
                &replica_holds,
                &item.placement.hold,
                item.placement.scheduler,
            ) else {
                continue;
            };
            let Ok(held) = u32::try_from(current_slot) else {
                continue;
            };
            // Skip requests on older engines that do not speak `proto::LIVE_TRANSFER`: neither
            // `RouteBatch` nor `SetTransfer` may be sent to them, and their WAL transfer flag
            // must stay consistent with what the legacy scheduler actually holds.
            let Some(client) = candidates[current_slot]
                .replica
                .client()
                .filter(|client| client.supports_live_transfer())
            else {
                continue;
            };
            if !router_clients
                .iter()
                .any(|existing| Arc::ptr_eq(existing, &client))
            {
                router_clients.push(client);
            }
            let current_coords = (
                candidates[current_slot].slot.replica,
                candidates[current_slot].slot.scheduler,
            );
            let is_active_decode = item.is_active_decode();
            let kv_tokens =
                u64::from(item.prompt_len).saturating_add(u64::from(item.generated_len));
            wire_items.push(proto::request::wire::HeldRouteItem {
                request_id: item.placement.engine_request.0,
                priority: item.priority,
                prompt_len: item.prompt_len,
                generated_len: item.generated_len,
                isolation_key: item.isolation_key,
                extras: item.extras.into_iter().collect(),
                held,
            });
            eligible.push(EligibleItem {
                replica: Arc::clone(&candidates[current_slot].replica),
                wal_id: item.wal_id,
                hold: item.placement.hold,
                current_coords,
                engine_request: item.placement.engine_request,
                kv_tokens,
                is_active_decode,
            });
        }

        if router_clients.is_empty() {
            return;
        }
        let start = self.route_cursor.fetch_add(1, Ordering::Relaxed) % router_clients.len();
        let mut routed_slots = None;
        for offset in 0..router_clients.len() {
            let router_client = &router_clients[(start + offset) % router_clients.len()];
            match router_client
                .operate(EngineOp::RouteBatch {
                    slots: slots.clone(),
                    items: wire_items.clone(),
                })
                .await
            {
                Ok(EngineReply::RoutedBatch(results)) => {
                    routed_slots = Some(results);
                    break;
                }
                Ok(other) => {
                    warn!(
                        ?other,
                        "live batch re-evaluation route returned an unexpected reply"
                    );
                }
                Err(error) => {
                    warn!(
                        %error,
                        "live batch re-evaluation route failed after program swap; trying next replica"
                    );
                }
            }
        }
        let Some(routed_slots) = routed_slots else {
            return;
        };

        let mut decided = Vec::with_capacity(eligible.len());
        for (item, decode_slot) in eligible.into_iter().zip(routed_slots) {
            let Some(dest) = decode_slot
                .and_then(|slot| usize::try_from(slot).ok())
                .and_then(|index| candidates.get(index))
                .map(|candidate| (candidate.slot.replica, candidate.slot.scheduler))
            else {
                continue;
            };
            decided.push(DecidedTransfer {
                replica: item.replica,
                wal_id: item.wal_id,
                hold: item.hold,
                engine_request: item.engine_request,
                dest,
                kv_tokens: item.kv_tokens,
                handoff: dest != item.current_coords,
                is_active_decode: item.is_active_decode,
            });
        }

        if decided.is_empty() {
            return;
        }

        // Keep `decided` deterministic so each `(source, dest)` handoff link drains in stable
        // engine-request order.
        decided.sort_by_key(|item| {
            (
                item.replica.ordinal(),
                item.dest.0,
                item.dest.1,
                item.engine_request.0,
            )
        });

        let mut immediate = Vec::new();
        let mut decode_items = Vec::new();
        for item in decided {
            if item.handoff && item.is_active_decode {
                decode_items.push(item);
            } else {
                immediate.push(item);
            }
        }

        // Wave 0: apply all immediate entries plus the first live-decode handoff on each
        // currently-free `(source_replica, dest_replica, dest_scheduler)` link under the shared
        // `handoff_gate`.
        let spawn_driver = {
            let mut gate = self.handoff_gate.lock().await;
            if self.program_epoch() != epoch {
                return;
            }
            gate.sync_epoch(epoch);
            gate.prune_settled(wal);

            for item in decode_items {
                let link = (item.replica.ordinal(), item.dest.0, item.dest.1);
                if !gate.is_tracked(link, &item) {
                    gate.queued.entry(link).or_default().push_back(item);
                }
            }

            let mut by_replica: BTreeMap<usize, TransferBatch> = BTreeMap::new();
            let mut pending_confirm: Vec<PendingTransferConfirm> = Vec::new();
            for item in immediate {
                let Some(client) = item
                    .replica
                    .client()
                    .filter(|client| client.supports_live_transfer())
                else {
                    continue;
                };
                if !wal.is_placed(item.wal_id, &item.hold, item.engine_request) {
                    continue;
                }
                let ordinal = item.replica.ordinal();
                pending_confirm.push(PendingTransferConfirm {
                    source_ordinal: ordinal,
                    wal_id: item.wal_id,
                    hold: item.hold,
                    engine_request: item.engine_request,
                    handoff: item.handoff,
                    dest: item.dest,
                });
                let entry = by_replica.entry(ordinal).or_insert_with(|| TransferBatch {
                    client,
                    handoff: Vec::new(),
                    keep: Vec::new(),
                });
                if item.handoff {
                    entry.handoff.push(item.engine_request.0);
                } else {
                    entry.keep.push(item.engine_request.0);
                }
            }

            let mut staged_links = Vec::new();
            gate.stage_ready_links(
                wal,
                &serving,
                &mut by_replica,
                &mut pending_confirm,
                &mut staged_links,
            );

            commit_transfer_wave(
                wal,
                epoch,
                by_replica,
                pending_confirm,
                staged_links,
                &mut gate,
            )
            .await;
            gate.queued.retain(|_, queue| !queue.is_empty());
            if !gate.queued.is_empty() && !gate.driver_active {
                gate.driver_active = true;
                true
            } else {
                false
            }
        };

        // Waves 1..K: run one event-driven sliding-window driver per program epoch so
        // `reevaluate_transfers` / `swap_programs` returns immediately once Wave 0 has landed
        // while remaining live decodes keep generating at normal ITL and pipeline across each
        // link within its live [`LinkWindow`] as prior handoffs settle (past import admission).
        if spawn_driver {
            let replicas = Weak::clone(&self.this);
            let program_epoch = Arc::clone(&self.program_epoch);
            let program_epoch_notify = Arc::clone(&self.program_epoch_notify);
            let handoff_gate = Arc::clone(&self.handoff_gate);
            let wal = Arc::clone(&self.wal);
            tokio::spawn(async move {
                loop {
                    let settled = wal.handoff_settled_notified();
                    let epoch_changed = program_epoch_notify.notified();
                    tokio::pin!(settled);
                    tokio::pin!(epoch_changed);
                    // Register both `Notified` waiters before inspecting `program_epoch` and
                    // `is_handoff_in_flight` so `notify_waiters()` called concurrently after the
                    // check and before `select!` can never drop a wakeup.
                    settled.as_mut().enable();
                    epoch_changed.as_mut().enable();

                    let wait_for_event = {
                        let mut gate = handoff_gate.lock().await;
                        if program_epoch.load(Ordering::Acquire) != epoch || gate.epoch != epoch {
                            if gate.epoch == epoch {
                                gate.driver_active = false;
                            }
                            return;
                        }
                        let Some(replicas_live) = replicas.upgrade() else {
                            gate.driver_active = false;
                            return;
                        };
                        gate.prune_settled(&wal);
                        gate.queued.retain(|_, queue| !queue.is_empty());
                        if gate.queued.is_empty() {
                            gate.driver_active = false;
                            return;
                        }
                        let serving_now = replicas_live.serving_now();
                        let mut by_replica: BTreeMap<usize, TransferBatch> = BTreeMap::new();
                        let mut pending_confirm: Vec<PendingTransferConfirm> = Vec::new();
                        let mut staged_links = Vec::new();
                        gate.stage_ready_links(
                            &wal,
                            &serving_now,
                            &mut by_replica,
                            &mut pending_confirm,
                            &mut staged_links,
                        );
                        if by_replica.is_empty() {
                            gate.queued.retain(|_, queue| !queue.is_empty());
                            if gate.queued.is_empty() {
                                gate.driver_active = false;
                                return;
                            }
                            true
                        } else {
                            commit_transfer_wave(
                                &wal,
                                epoch,
                                by_replica,
                                pending_confirm,
                                staged_links,
                                &mut gate,
                            )
                            .await;
                            gate.queued.retain(|_, queue| !queue.is_empty());
                            if gate.queued.is_empty() {
                                gate.driver_active = false;
                                return;
                            }
                            false
                        }
                    };
                    if wait_for_event {
                        tokio::select! {
                            () = &mut settled => {}
                            () = &mut epoch_changed => {}
                        }
                    }
                }
            });
        }
    }

    /// Local zero-IPC role-aware routing for explicit heterogeneous `Prefill`/`Decode` pools
    /// (`[[replicas]]` with no custom Wasm schedule package). Returns `None` when the deployment
    /// uses homogeneous unified replicas or a custom Wasm schedule package so `Schedule::pick`
    /// remains authoritative.
    fn route_local_heterogeneous(
        &self,
        request: &Request,
        candidates: &[Candidate],
        lender: Option<&proto::request::Lend>,
    ) -> Option<(usize, usize)> {
        use proto::config::ReplicaRole;

        let first = candidates.first()?;
        let config = first.replica.config();
        if config.placement.replicas.is_empty() || config.engine.package.is_some() {
            return None;
        }
        let roles = replica_roles_of(&config)?;
        let has_prefill = candidates.iter().any(|c| {
            roles
                .get(c.replica.ordinal())
                .is_some_and(|r| *r == ReplicaRole::Prefill)
        });
        let has_decode = candidates.iter().any(|c| {
            roles
                .get(c.replica.ordinal())
                .is_some_and(|r| *r == ReplicaRole::Decode)
        });
        if !has_prefill || !has_decode {
            return None;
        }
        let role_of = |c: &Candidate| {
            roles
                .get(c.replica.ordinal())
                .copied()
                .unwrap_or(ReplicaRole::Unified)
        };
        let continues = lender.is_some()
            || matches!(
                request,
                Request::Generation(generation)
                    if generation.lend.is_some() || !generation.generated_token_ids.is_empty()
            );
        let decode = pick_least_loaded(candidates, &self.route_cursor, |c| {
            matches!(role_of(c), ReplicaRole::Decode | ReplicaRole::Unified)
        })?;
        if continues {
            return Some((decode, decode));
        }
        let prefill = pick_least_loaded(candidates, &self.route_cursor, |c| {
            matches!(role_of(c), ReplicaRole::Prefill | ReplicaRole::Unified)
        })?;
        Some((prefill, decode))
    }

    /// The route the deployment's schedule chooses for `encoded_request` over the serving
    /// `candidates`, as `(replica, scheduler)` coordinates; `None` where it placed the request
    /// nowhere. Distributes `EngineOp::Route` round-robin across all serving clients and fails
    /// over to remaining healthy clients if one transport errors.
    async fn routed(
        &self,
        serving: &[Arc<Replica>],
        encoded_request: &[u8],
        candidates: &[Candidate],
        waiter: u64,
        held: Option<u32>,
    ) -> Result<(Option<(u32, u32)>, Option<(u32, u32)>), SubmitError> {
        let slots = wire_slots_of(candidates);
        let mut clients: Vec<Arc<EngineClient>> = serving
            .iter()
            .filter_map(|replica| replica.client())
            .filter(|client| client.is_serving())
            .collect();
        if clients.is_empty() {
            clients.push(self.wait_client().await?);
        }
        let start = self.route_cursor.fetch_add(1, Ordering::Relaxed) % clients.len();
        let mut last_error: Option<SubmitError> = None;
        let mut answer = None;
        for offset in 0..clients.len() {
            let client = &clients[(start + offset) % clients.len()];
            let operation = EngineOp::Route {
                request: encoded_request.to_vec(),
                slots: slots.clone(),
                waiter,
                held,
            };
            match client.operate(operation).await {
                Ok(EngineReply::Routed { prefill, decode }) => {
                    answer = Some((prefill, decode));
                    break;
                }
                Ok(other) => {
                    last_error = Some(SubmitError::Unavailable(format!(
                        "the engine answered a route with {other:?}"
                    )));
                }
                Err(error) => {
                    last_error = Some(SubmitError::Unavailable(format!(
                        "the deployment's schedule did not route the request: {error}"
                    )));
                }
            }
        }
        let Some((prefill, decode)) = answer else {
            return Err(last_error.unwrap_or_else(|| {
                SubmitError::Unavailable("no replica serves requests".to_owned())
            }));
        };
        let coordinates = |slot: Option<u32>| {
            let candidate = candidates.get(usize::try_from(slot?).ok()?)?;
            Some((candidate.slot.replica, candidate.slot.scheduler))
        };
        Ok((coordinates(prefill), coordinates(decode)))
    }

    /// Looks up a loaded LoRA adapter by name.
    pub(super) fn adapter(&self, name: &str) -> Option<AdapterSelection> {
        service::lock(&self.adapters)
            .get(name)
            .map(|adapter| AdapterSelection {
                slot: adapter.slot,
                identity: adapter.identity.clone(),
            })
    }

    /// Lists all loaded LoRA adapter names.
    pub(super) fn adapter_names(&self) -> Vec<String> {
        service::lock(&self.adapters).keys().cloned().collect()
    }

    /// Clones the adapter map for exec handoff.
    pub(super) fn adapters_snapshot(&self) -> BTreeMap<String, Adapter> {
        service::lock(&self.adapters).clone()
    }

    /// Restores the adapter map adopted from a previous image.
    pub(super) fn restore_adapters(&self, adapters: BTreeMap<String, Adapter>) {
        *service::lock(&self.adapters) = adapters;
    }

    /// Synchronizes loaded LoRA adapters across all serving replicas to match `target`.
    pub(super) async fn hold_adapters(
        &self,
        target: &BTreeMap<String, String>,
    ) -> Result<(), UpdateError> {
        let replicas = self.list();
        let mut owners = Vec::with_capacity(replicas.len());
        let mut clients = Vec::with_capacity(replicas.len());
        for replica in &replicas {
            owners.push(replica.lock_replacing().await);
            clients.push(replica.client().ok_or(UpdateError::NoEngine)?);
        }
        let held: Vec<(String, Adapter)> = service::lock(&self.adapters)
            .iter()
            .map(|(name, adapter)| (name.clone(), adapter.clone()))
            .collect();
        for (name, adapter) in held {
            if target.get(&name) == Some(&adapter.path) {
                continue;
            }
            // Requests stop naming it before its slot is released.
            service::lock(&self.adapters).remove(&name);
            let mut failures = Vec::new();
            for client in &clients {
                if let Err(error) = client
                    .operate(EngineOp::UnloadAdapter { slot: adapter.slot })
                    .await
                {
                    failures.push(error);
                }
            }
            if !failures.is_empty() {
                return Err(UpdateError::Failed(anyhow::anyhow!(
                    "unloading the adapter {name}: {}",
                    failures.join("; ")
                )));
            }
            info!(adapter = name, slot = adapter.slot, "unloaded the adapter");
        }
        for (name, path) in target {
            if service::lock(&self.adapters).contains_key(name) {
                continue;
            }
            let slot = {
                let adapters = service::lock(&self.adapters);
                // Slot 0 is the base model's; a request names its adapter's slot.
                (1..=u32::MAX)
                    .find(|slot| adapters.values().all(|adapter| adapter.slot != *slot))
                    .ok_or_else(|| {
                        UpdateError::Refused(
                            "every adapter slot of the workers is taken".to_owned(),
                        )
                    })?
            };
            for client in &clients {
                if let Err(error) = client
                    .operate(EngineOp::LoadAdapter {
                        slot,
                        path: path.clone(),
                    })
                    .await
                {
                    // The name becomes public only after every replica loads: the partial loads
                    // are released before the failure returns.
                    for client in &clients {
                        if let Err(cleanup) = client.operate(EngineOp::UnloadAdapter { slot }).await
                        {
                            warn!(
                                %cleanup,
                                adapter = name,
                                "could not release a partial adapter load"
                            );
                        }
                    }
                    return Err(UpdateError::Failed(anyhow::anyhow!(
                        "loading the adapter {name}: {error}"
                    )));
                }
            }
            let identity = format!("{name}#{}", uuid::Uuid::new_v4().simple());
            service::lock(&self.adapters).insert(
                name.clone(),
                Adapter {
                    slot,
                    identity,
                    path: path.clone(),
                },
            );
            info!(adapter = name, slot, "loaded the adapter");
        }
        drop(owners);
        Ok(())
    }
}

impl Drop for Replicas {
    fn drop(&mut self) {
        self.program_epoch.fetch_add(1, Ordering::Release);
        self.program_epoch_notify.notify_waiters();
    }
}

impl Router for Replicas {
    fn route<'a>(
        &'a self,
        request: &'a Request,
        named: Option<(u32, u32)>,
        lender: Option<&'a proto::request::Lend>,
    ) -> Pin<Box<dyn Future<Output = Result<Target, SubmitError>> + Send + 'a>> {
        Box::pin(async move {
            let (_replica, target) = self.route(request, named, None, lender).await?;
            Ok(target)
        })
    }

    fn program_epoch(&self) -> u64 {
        Replicas::program_epoch(self)
    }

    fn reevaluate_entry<'a>(
        &'a self,
        epoch: u64,
        wal: &'a Wal,
        active: ActiveRouteItem,
    ) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        Box::pin(async move {
            self.reevaluate_transfers(epoch, wal, vec![active]).await;
        })
    }

    fn expect_request(
        &self,
        wal_id: proto::request::RequestId,
        slot: (u32, u32),
        request: &Request,
    ) {
        let Request::Generation(generation) = request else {
            return;
        };
        let has_images = !generation.multimodal_inputs.images.is_empty();
        if let Some(sync) = self.cache_view.expect_request(
            wal_id,
            slot,
            &generation.prompt_token_ids,
            generation.cache.isolation_key,
            generation.adapter,
            has_images,
        ) {
            self.broadcast_cache_sync(sync);
        }
    }

    fn clear_request(&self, wal_id: proto::request::RequestId) {
        if let Some(sync) = self.cache_view.clear_request(wal_id) {
            self.broadcast_cache_sync(sync);
        }
    }

    fn on_client_installed(&self, replica: u32, client: &Arc<EngineClient>) {
        self.attach_client_cache(replica, client);
        self.sync_cache_topology(Some((replica, client)));
    }
}

fn candidates_of(replicas: &[Arc<Replica>]) -> Vec<Candidate> {
    replicas
        .iter()
        .flat_map(|replica| {
            replica
                .scheduler_slots()
                .into_iter()
                .map(|(scheduler, slot)| Candidate {
                    replica: Arc::clone(replica),
                    scheduler,
                    slot,
                })
        })
        .collect()
}

fn wire_slots_of(candidates: &[Candidate]) -> Vec<proto::request::wire::ReplicaSlot> {
    candidates
        .iter()
        .map(|candidate| proto::request::wire::ReplicaSlot {
            replica: candidate.slot.replica,
            scheduler: candidate.slot.scheduler,
            running: u32::try_from(candidate.slot.running).unwrap_or(u32::MAX),
            free: candidate.slot.free,
        })
        .collect()
}

fn resolve_candidate(
    candidates: &[Candidate],
    replica_holds: &[Arc<AdmissionGate>],
    hold: &Arc<AdmissionGate>,
    scheduler: Option<u32>,
) -> Option<usize> {
    if let Some(scheduler) = scheduler {
        return candidates
            .iter()
            .zip(replica_holds)
            .position(|(candidate, candidate_hold)| {
                Arc::ptr_eq(candidate_hold, hold) && candidate.scheduler == scheduler
            });
    }
    let mut matches = candidates.iter().zip(replica_holds).enumerate().filter_map(
        |(index, (_, candidate_hold))| Arc::ptr_eq(candidate_hold, hold).then_some(index),
    );
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

/// Encodes `request` for `EngineOp::Route`, stripping raw encoded multimodal image bytes that
/// `RouterCore::route` never reads (it inspects only `!images.is_empty()` and prompt metadata).
fn encode_route_projection(request: &Request) -> Vec<u8> {
    if let Request::Generation(generation) = request
        && generation
            .multimodal_inputs
            .images
            .iter()
            .any(|image| !image.encoded.is_empty())
    {
        let mut stripped = generation.clone();
        for image in &mut stripped.multimodal_inputs.images {
            image.encoded.clear();
        }
        return Request::Generation(stripped).encode_wire();
    }
    request.encode_wire()
}

/// Picks the eligible candidate with the fewest `running` requests (preferring slots with
/// `free > 0` when any eligible slot reports free KV positions), breaking ties round-robin via
/// `cursor` instead of always biasing toward index 0.
fn pick_least_loaded(
    candidates: &[Candidate],
    cursor: &AtomicUsize,
    eligible: impl Fn(&Candidate) -> bool,
) -> Option<usize> {
    let n = candidates.len();
    if n == 0 {
        return None;
    }
    let start = cursor.fetch_add(1, Ordering::Relaxed) % n;
    let any_free = candidates
        .iter()
        .any(|candidate| eligible(candidate) && candidate.slot.free.is_some_and(|free| free > 0));
    let mut best: Option<(usize, usize)> = None;
    for offset in 0..n {
        let index = (start + offset) % n;
        let candidate = &candidates[index];
        if !eligible(candidate) {
            continue;
        }
        if any_free && candidate.slot.free == Some(0) {
            continue;
        }
        if best.is_none_or(|(_, running)| candidate.slot.running < running) {
            best = Some((index, candidate.slot.running));
        }
    }
    best.map(|(index, _)| index)
}

/// Resolves the [`proto::config::ReplicaRole`] of each expanded replica index for a heterogeneous
/// `[[replicas]]` deployment. Uses an O(N) direct expansion without constructing full
/// `WorkerGroupConfig` tables for shorthand pools, falling back to `EngineConfig::expand_replicas`
/// only when a pool declares explicit `worker_groups`.
fn replica_roles_of(config: &Config) -> Option<Vec<proto::config::ReplicaRole>> {
    if config.placement.replicas.is_empty() {
        return None;
    }
    if config
        .placement
        .replicas
        .iter()
        .all(|spec| spec.worker_groups.is_none())
    {
        let mut roles = Vec::with_capacity(config.placement.replicas.len());
        for spec in &config.placement.replicas {
            let dp = spec.data_parallel_size.map_or(1, |n| n.get());
            let tp = spec
                .tensor_parallel_size
                .unwrap_or(config.placement.tensor_parallel_size)
                .get();
            let ep = spec
                .moe
                .as_ref()
                .map_or(config.engine.moe.expert_parallel, |m| m.expert_parallel);
            let replicas_in_pool = if ep && tp == 1 && dp > 1 {
                let host = spec
                    .engine_host
                    .as_deref()
                    .or(config.placement.engine_host.as_deref())
                    .or_else(|| config.placement.hosts.first().map(String::as_str))
                    .unwrap_or("");
                let device = spec.device.as_ref().unwrap_or(&config.placement.device);
                1 + device
                    .worker_hosts
                    .iter()
                    .filter(|other| !other.is_empty() && other.as_str() != host)
                    .count()
            } else {
                dp
            };
            roles.extend(std::iter::repeat_n(spec.role, replicas_in_pool));
        }
        return Some(roles);
    }
    let expanded = crate::config::engine_config(config)
        .ok()
        .and_then(|engine| engine.expand_replicas().ok())?;
    Some(
        expanded
            .into_iter()
            .map(|replica| replica.parallel.role)
            .collect(),
    )
}

#[cfg(test)]
mod reservation_tests {
    use super::*;

    #[test]
    fn route_reservation_tracks_prefill_and_decode_without_double_counting_same_slot() {
        let pending = Arc::new(std::sync::Mutex::new(BTreeMap::new()));
        {
            let _same = RouteReservation::acquire(&pending, (0, 1), Some((0, 1)));
            let map = pending.lock().unwrap();
            assert_eq!(map.get(&(0, 1)), Some(&1));
            assert_eq!(map.len(), 1);
            drop(map);

            let _split = RouteReservation::acquire(&pending, (0, 1), Some((1, 2)));
            let map = pending.lock().unwrap();
            assert_eq!(map.get(&(0, 1)), Some(&2));
            assert_eq!(map.get(&(1, 2)), Some(&1));
        }
        assert!(pending.lock().unwrap().is_empty());
    }
}
