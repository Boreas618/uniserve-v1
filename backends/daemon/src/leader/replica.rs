//! Serving replicas, standby lifecycle, failure recovery, and replica-set registry.
//!
//! Each independent replica owns its request hold, migrator, served arguments, standby
//! failure-domain state, and recovery loop. [`Replicas`] owns the shared serving set,
//! active request processor/processors, adapter table, routing schedule, and deployment
//! replacement lock.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::Context as _;
use evoserve_core::updater as core;
use futures::StreamExt as _;
use proto::admin::ServingState;
use proto::request::{Request, wire};
use tokio::sync::watch;
use tracing::{debug, info, warn};

use super::migration::{Migrator, Next, RequestEvents, Router, Target};
use super::prepare::stats_sink;
use super::standby::{Action, MainProcess, StandbyOptions, StandbyRoom, Standbys, Storage, rooms};
use crate::config::Config;
use crate::engine::client::{
    EngineClient, EngineOp, EngineReply, EngineState, Program, StateSeeds, SubmitError,
};
use crate::engine::control::{EngineControl, LaunchNumbers, NodeOp, NodeReply};
use crate::engine::hold::{HoldChanges, HoldState, HoldTarget, RequestHold};
use crate::epoch::Epochs;
use crate::observation::record::Recorder;
use crate::updates::UpdateError;
use crate::updates::interference::Throttle;
use crate::updates::observe::Observer;

/// One scheduler's live load slot used when selecting a replica for a request.
#[derive(Clone, Copy, Debug)]
pub(super) struct Slot {
    pub(super) replica: u32,
    pub(super) scheduler: u32,
    pub(super) running: usize,
    /// The positions a request routed here can take: its device pages free or held by cached
    /// blocks no request holds, in tokens; `None` before the scheduler's first report.
    pub(super) free: Option<u64>,
}

/// Selected LoRA adapter identity passed on requests targeting a loaded adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterSelection {
    pub slot: u32,
    pub identity: String,
}

/// Adapts [`EngineControl`] to the transfer throttling trait used during epoch preparation.
pub(super) struct ControlThrottle(pub(super) Arc<EngineControl>);

impl Throttle for ControlThrottle {
    fn throttle(&self, halve: bool) -> Result<Vec<String>, String> {
        match self
            .0
            .node_op(NodeOp::ThrottleTransfers { halve })
            .map_err(|error| format!("{error:#}"))?
        {
            NodeReply::ThrottledHosts(hosts) => Ok(hosts),
            _ => Err("unexpected reply throttling transfers".to_owned()),
        }
    }
}

/// A LoRA adapter the workers hold.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Adapter {
    /// The slot of the workers' adapter pool it lies in.
    pub(crate) slot: u32,
    /// What keeps its cache entries apart from every other adapter's, one
    /// loaded into the same slot before included: its name and a load's
    /// random identity.
    pub(crate) identity: String,
    /// The adapter's directory (`lora_path`), from which a new engine's workers load it again.
    pub(crate) path: String,
}

/// The standby started beside a replica's serving engine: a parked engine of the serving
/// epoch on every host its worker group spans, promoted in place together when the serving
/// engine is lost.
pub(crate) struct Standby {
    /// The standby world's scheduler node client, which holds its peers'.
    client: Arc<EngineClient>,
    /// Each host's standby engine and the launch generation it was started under, from the
    /// deployment's one allocator, in the world's order.
    generations: Vec<(String, u64)>,
    /// The packages this standby's engines serve with, the built-in packages and the
    /// deployment's.
    program: Program,
}

/// A replica's engine as an exec hands it over (`Leader::engine_handoff`).
/// `client` is `None` (`engine == 0`) when the replica's engine was lost and closed before exec,
/// so an exec to a fixed binary can still proceed and recover the replica in place.
pub(crate) struct EngineHandoff {
    pub(crate) client: Option<Arc<EngineClient>>,
    pub(crate) engine: u64,
    pub(crate) next_engine: u64,
    /// Every `(host, engine_id)` process of this replica's world, scheduler node first.
    pub(crate) processes: Vec<(String, u64)>,
    pub(crate) served: proto::config::EngineArgs,
    pub(crate) config: Config,
    /// New requests wait (`Replica::pause`).
    pub(crate) paused: bool,
    /// The engine sleeps, and whether its sleep paused new requests.
    pub(crate) asleep: bool,
    pub(crate) sleep_paused: bool,
    /// The configurations a rollback marked unavailable.
    pub(crate) unavailable: Vec<proto::admin::Unavailable>,
}

/// What one replica serves, of which the deployment's status is made.
pub(crate) struct ReplicaStatus {
    /// The lifecycle state of the engine the replica's requests go to.
    pub(crate) engine: ServingState,
    /// Why the engine failed or no engine will serve.
    pub(crate) reason: Option<String>,
    /// The epoch the replica executes, or last executed while no engine serves it.
    pub(crate) epoch: u64,
    /// The requests the serving engine has in flight.
    pub(crate) in_flight: usize,
    /// The launch generation of the engine that serves (the scheduler node's, for a world
    /// over several hosts); `None` while none serves, or for an engine this daemon did not
    /// start.
    pub(crate) generation: Option<u64>,
    /// The launch generation of each member of the parked standby beside the serving engine, in
    /// the world's order: the serving generation a promotion leaves is its first.
    pub(crate) standby: Vec<u64>,
}

/// The target of an epoch update, which its follower joins and routes the deployment to.
pub(crate) struct EpochTarget {
    /// What starts and joins the replicas' engines.
    pub(crate) control: Arc<EngineControl>,
    /// Each target replica: the arguments it serves with, once it is no
    /// longer an engine that succeeds another, and its world's engines
    /// by host and launch generation, the scheduler node's first.
    pub(crate) targets: Vec<(proto::config::EngineArgs, Vec<(String, u64)>)>,
    /// The deployment's replicas the update moves, by index (`updates::Sides`):
    /// every replica when the target has another number of replicas, which `targets` then all
    /// replace; and otherwise the replicas the change touches, in the order of `targets`, each
    /// replaced by the target of its index, the others serving on in their epochs.
    pub(crate) moved: Vec<usize>,
    /// The configuration the target serves.
    pub(crate) config: Box<Config>,
    /// The epoch the target serves.
    pub(crate) epoch: u64,
    /// Whether the requests in flight at the switch continue with the state they reached
    /// where the target computes otherwise (`in_flight = keep`).
    pub(crate) keep: bool,
    /// Serving replicas whose GPU memory fraction limit was raised ahead of the epoch switch so
    /// the target epoch can reserve under its higher `mem_fraction_static` without violating S1;
    /// restored if the epoch update rolls back or ends before committing.
    pub(crate) raised_fractions: Vec<(usize, f64, std::collections::BTreeMap<String, f64>)>,
}

/// Keeps deployment updates and replica recovery out of a daemon handoff.
pub(crate) struct Quiescence<'a> {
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
    holds: Vec<HoldChanges>,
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

/// How long a request the deployment's schedule placed nowhere waits before it is routed again.
const ROUTED_AGAIN: Duration = Duration::from_millis(10);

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

/// The serving replica set and its sequential rollout. Replicas keep a
/// weak reference so an automatic rollback can end the rollout and restore
/// the deployment's request routing.
pub(crate) struct Replicas {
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
    /// The part share of the epoch update in flight, while its targets serve beside the replicas
    /// they replace ([`Split`]).
    split: std::sync::Mutex<Option<Split>>,
}

/// The two sides of an epoch update whose targets take a part of the new requests
/// (`update_config.share`): each target is a replica of its own beside the replica it replaces,
/// and each new request of the replicas the update moves goes to one side, the targets taking
/// their share as the weighted clusters of a route do (Envoy). The side is chosen by smooth
/// weighted round robin (nginx's upstream balancing): every request adds the targets' share to a
/// credit, and a credit of [`evoserve_core::updater::WHOLE`] or more sends the request to the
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
        let whole = evoserve_core::updater::WHOLE;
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
    pub(super) fn new_optional(
        clients: Vec<Option<Arc<EngineClient>>>,
        options: &Config,
        observer: Arc<Observer>,
        recorder: Recorder,
        updates: &Arc<crate::updates::Updater>,
        epochs: Arc<Epochs>,
    ) -> Arc<Self> {
        let adapters = Arc::new(std::sync::Mutex::new(BTreeMap::new()));
        let updates = Arc::downgrade(updates);
        // Each replica's migrator routes the requests a loss or a handoff moves through this
        // registry ([`Self::route`]), which it refers to without keeping it alive.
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
                    )
                })
                .collect();
            Self {
                serving: watch::Sender::new(initial),
                replacing: tokio::sync::Mutex::new(()),
                adapters,
                updates,
                epochs,
                held: AtomicUsize::new(0),
                waiters: AtomicU64::new(1),
                split: std::sync::Mutex::new(None),
            }
        });
        for replica in replicas.list() {
            if replica.client().is_some() {
                replica.monitor();
            }
        }
        replicas
    }

    /// Subscribes to changes in the serving replica list.
    fn subscribe_serving(&self) -> watch::Receiver<Vec<Arc<Replica>>> {
        self.serving.subscribe()
    }

    /// All replicas currently in the deployment.
    pub(crate) fn list(&self) -> Vec<Arc<Replica>> {
        self.serving.borrow().clone()
    }

    /// Retains at least `span` of scheduler reports on every serving replica's observer.
    pub(super) fn retain_observer_span(&self, span: Duration) {
        for replica in self.list() {
            replica.retain_observer_span(span);
        }
    }

    /// Adds a replica to the serving set (used during startup and exec adoption).
    pub(super) fn push(&self, replica: Arc<Replica>) {
        self.serving.send_modify(|replicas| replicas.push(replica));
    }

    /// Replaces the serving replica list during an epoch switch or rollback.
    pub(super) fn replace_serving(&self, replicas: Vec<Arc<Replica>>) {
        self.serving.send_replace(replicas);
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
        Replica::new_optional(
            options,
            client,
            observer,
            recorder,
            ordinal,
            Arc::clone(&self.epochs),
            std::sync::Weak::clone(&self.updates),
            Arc::clone(&self.adapters),
            Arc::downgrade(self) as std::sync::Weak<dyn Router>,
        )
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

    /// Whether any replica is currently serving.
    pub(super) fn any_serving(&self) -> bool {
        self.serving
            .borrow()
            .iter()
            .any(|replica| replica.is_serving())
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
    pub(super) async fn quiesce(&self) -> Quiescence<'_> {
        let deployment = self.replacing.lock().await;
        let mut replicas = Vec::new();
        for replica in self.list() {
            replicas.push(replica.lock_replacing().await);
        }
        Quiescence {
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

    /// Returns an `EngineClient` for any currently serving replica (falling back to any replica).
    pub(super) fn any_client(&self) -> Option<Arc<EngineClient>> {
        self.serving_now()
            .into_iter()
            .find_map(|replica| replica.client())
            .or_else(|| self.list().into_iter().find_map(|replica| replica.client()))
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

    /// Routes a request to the `(prefill, decode)` schedulers its route names, the
    /// `(replica, scheduler)` coordinates the deployment's `Schedule::pick` chose for it, and
    /// returns the replica that computes it first with where it goes. A new request and the
    /// continuation a loss or a handoff moves are routed alike ([`super::migration`]).
    ///
    /// The leader makes no routing decision of its own: a route that names no serving scheduler
    /// (the schedule placed the request nowhere, or the scheduler it named stopped serving) is
    /// decided again by the deployment's schedule, lent the request and the schedulers serving
    /// now on a serving engine ([`EngineOp::Route`]). A request the schedule places nowhere waits
    /// and is routed again, until a deadline the caller sets ends the wait.
    pub(super) async fn route(
        &self,
        request: &Request,
        mut prefill_slot: Option<(u32, u32)>,
        mut decode_slot: Option<(u32, u32)>,
    ) -> Result<(Arc<Replica>, Target), SubmitError> {
        let candidates_of = |replicas: Vec<Arc<Replica>>| -> Vec<Candidate> {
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
        };
        // While an epoch update's targets take a part of the new requests, this request goes to
        // one side ([`Replicas::excluded`]): a route the schedule chose on the other side is
        // decided again by the schedule over this side's schedulers.
        let excluded = self.excluded();
        let on_side =
            |replica: &Arc<Replica>| !excluded.iter().any(|other| Arc::ptr_eq(other, replica));
        // The request's waiter number, the same in each ask while this call holds it; taken at
        // its first ask, so a request whose route stands takes none.
        let mut waiter = None;
        loop {
            self.wait_ready().await?;
            let mut serving = self.serving_now();
            if serving.iter().any(&on_side) {
                serving.retain(&on_side);
            }
            let candidates = candidates_of(serving);
            let find = |pair: (u32, u32)| {
                candidates
                    .iter()
                    .position(|c| c.slot.replica == pair.0 && c.slot.scheduler == pair.1)
            };
            if let Some(prefill) = prefill_slot.and_then(find) {
                let decode = decode_slot.and_then(find).unwrap_or(prefill);
                return Ok(target(&candidates, (prefill, decode)));
            }

            let waiter =
                *waiter.get_or_insert_with(|| self.waiters.fetch_add(1, Ordering::Relaxed));
            (prefill_slot, decode_slot) = self.routed(request, &candidates, waiter).await?;
            if prefill_slot.is_none() {
                tokio::time::sleep(ROUTED_AGAIN).await;
            }
        }
    }

    /// The route the deployment's schedule chooses for `request` over the serving `candidates`,
    /// as `(replica, scheduler)` coordinates; `None` where it placed the request nowhere. `waiter`
    /// is the request's waiter number, under which the router counts its wait.
    async fn routed(
        &self,
        request: &Request,
        candidates: &[Candidate],
        waiter: u64,
    ) -> Result<(Option<(u32, u32)>, Option<(u32, u32)>), SubmitError> {
        let slots: Vec<proto::request::wire::ReplicaSlot> = candidates
            .iter()
            .map(|candidate| proto::request::wire::ReplicaSlot {
                replica: candidate.slot.replica,
                scheduler: candidate.slot.scheduler,
                running: u32::try_from(candidate.slot.running).unwrap_or(u32::MAX),
                free: candidate.slot.free,
            })
            .collect();
        let client = self.wait_client().await?;
        let operation = EngineOp::Route {
            request: request.encode_wire(),
            slots,
            waiter,
        };
        let (prefill, decode) = match client.operate(operation).await {
            Ok(EngineReply::Routed { prefill, decode }) => (prefill, decode),
            Ok(other) => {
                return Err(SubmitError::Unavailable(format!(
                    "the engine answered a route with {other:?}"
                )));
            }
            Err(error) => {
                return Err(SubmitError::Unavailable(format!(
                    "the deployment's schedule did not route the request: {error}"
                )));
            }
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

/// One independent replica: the engine its requests go to, the arguments
/// that engine serves with, and its standby.
pub(crate) struct Replica {
    epochs: Arc<Epochs>,
    updates: std::sync::Weak<crate::updates::Updater>,
    pub(super) ordinal: usize,
    migrator: Migrator,
    /// The hold every request passes.
    pub(super) hold: Arc<RequestHold>,
    /// What starts the leader's engine processes; unset for an engine run elsewhere.
    pub(super) control: std::sync::OnceLock<Arc<EngineControl>>,
    /// The arguments the serving engine serves with.
    pub(super) served: std::sync::Mutex<Option<proto::config::EngineArgs>>,
    /// The options the serving engine's configuration was resolved from.
    pub(super) config: std::sync::Mutex<Config>,
    /// The model their statistics are labelled with.
    model_name: String,
    /// Held while an engine is replaced, by an epoch change, a commit, a
    /// rollback or a relaunch, so that replacements do not overlap.
    pub(super) replacing: Arc<tokio::sync::Mutex<()>>,
    /// The engine gave back its KV cache and graph storage.
    asleep: AtomicBool,
    /// The sleep paused new requests, which the wake lets through.
    sleep_paused: AtomicBool,
    /// The LoRA adapters the workers hold, by name.
    adapters: Arc<std::sync::Mutex<BTreeMap<String, Adapter>>>,
    /// Every engine's scheduler statistics.
    pub(super) observer: Arc<Observer>,
    /// The deployment's writer of the observation store.
    pub(super) recorder: Recorder,
    /// The parked standby standing beside the serving engine, if one is live.
    standby: std::sync::Mutex<Option<Standby>>,
    /// The failure-domain rules over the serving engine's processes.
    domain: std::sync::Mutex<Option<Standbys>>,
    /// Serializes starting a standby.
    standby_starting: tokio::sync::Mutex<()>,
    /// Whether an epoch update owns this replica's engines.
    following: AtomicBool,
}

impl Router for Replicas {
    fn route<'a>(
        &'a self,
        request: &'a Request,
        named: Option<(u32, u32)>,
    ) -> Pin<Box<dyn Future<Output = Result<Target, SubmitError>> + Send + 'a>> {
        Box::pin(async move {
            let (_replica, target) = self.route(request, named, None).await?;
            Ok(target)
        })
    }
}

/// How long a replica's engine may take a program: building the target's modules compiles them.
const PROGRAM_BOUND: Duration = Duration::from_secs(600);

/// Has `client`'s engine take `taken`, which `program` asks of it, and returns how it took it.
pub(super) async fn take(client: &EngineClient, taken: Program, program: core::Program) -> Ended {
    let (program, applied) = apply_program(client, program, taken).await;
    match applied {
        Ok(Some(_)) => Ended::Swapped(program),
        Ok(None) => Ended::Declined(program),
        Err(reason) => Ended::Failed(program, reason),
    }
}

/// Has `client`'s engine execute `taken`, which `program` asks of it, from its next step, within
/// [`PROGRAM_BOUND`]: the modules it built of it once it does, `None` when it declined it (its
/// modules compute otherwise on the devices), or why it did not take it; with `program` back,
/// whose end the caller makes of it. The engine's own command carries the updater's effect, so
/// no program the updater did not ask for reaches an engine.
pub(super) async fn apply_program(
    client: &EngineClient,
    program: core::Program,
    taken: Program,
) -> (
    core::Program,
    Result<Option<crate::engine::client::Built>, String>,
) {
    let asked = std::time::Instant::now();
    let (program, reply) = client.take_program(program, taken, PROGRAM_BOUND).await;
    service::logging::phase("program", asked);
    let taken = match reply {
        Ok(EngineReply::ProgramApplied {
            swapped: true,
            built,
        }) => Ok(Some(built)),
        Ok(EngineReply::ProgramApplied { swapped: false, .. }) => Ok(None),
        Ok(_) => Err("an unexpected reply to the program".to_owned()),
        Err(error) => Err(error),
    };
    (program, taken)
}

/// How an engine took a program.
pub(super) enum Ended {
    Swapped(core::Program),
    Declined(core::Program),
    Failed(core::Program, String),
}

impl Ended {
    /// The program's end as the machine takes it, at the time the updater gives.
    pub(super) fn input(self) -> impl FnOnce(u64) -> core::Input {
        move |now_ns| match self {
            Self::Swapped(program) => program.swapped(now_ns),
            Self::Declined(program) => program.declined(now_ns),
            Self::Failed(program, reason) => program.failed(reason, now_ns),
        }
    }
}

impl Replica {
    /// Creates a new replica with an optional serving `client`; when `None`, the hold starts
    /// closed so a subsequent live update can recover the replica in place.
    #[expect(
        clippy::too_many_arguments,
        reason = "the replica's options, engine client, observer, recorder, ordinal, epoch table, updater, adapters and the deployment's routing"
    )]
    pub(crate) fn new_optional(
        options: &Config,
        client: Option<Arc<EngineClient>>,
        observer: Arc<Observer>,
        recorder: Recorder,
        ordinal: usize,
        epochs: Arc<Epochs>,
        updates: std::sync::Weak<crate::updates::Updater>,
        adapters: Arc<std::sync::Mutex<BTreeMap<String, Adapter>>>,
        routes: std::sync::Weak<dyn Router>,
    ) -> Arc<Self> {
        let hold = Arc::new(RequestHold::new());
        let replica = Arc::new(Self {
            epochs,
            updates,
            ordinal,
            migrator: Migrator::new(
                Arc::clone(&hold),
                options.migration_config.max_migrations,
                Some(routes),
            ),
            hold: Arc::clone(&hold),
            control: std::sync::OnceLock::new(),
            served: std::sync::Mutex::new(None),
            config: std::sync::Mutex::new(options.clone()),
            model_name: crate::config::model(options).to_owned(),
            replacing: Arc::new(tokio::sync::Mutex::new(())),
            asleep: AtomicBool::new(false),
            sleep_paused: AtomicBool::new(false),
            adapters,
            observer,
            recorder,
            standby: std::sync::Mutex::new(None),
            domain: std::sync::Mutex::new(None),
            standby_starting: tokio::sync::Mutex::new(()),
            following: AtomicBool::new(false),
        });
        match client {
            Some(client) => hold.set_target(HoldTarget::Engine(client)),
            None => hold.set_target(HoldTarget::Closed(
                "no engine serves the deployment; awaiting live update recovery".to_owned(),
            )),
        }
        replica
    }

    /// Subscribes to changes in this replica's request hold.
    fn hold_changes(&self) -> HoldChanges {
        self.hold.changes()
    }

    /// Updates the live per-request migration ceiling applied by this replica's migrator.
    pub(super) fn set_max_migrations(&self, max_migrations: u32) {
        self.migrator.set_max_migrations(max_migrations);
    }

    /// Retains at least `span` of scheduler reports on this replica's observer.
    pub(super) fn retain_observer_span(&self, span: Duration) {
        self.observer.retain(span);
    }

    /// Clones this replica's scheduler observer handle.
    pub(super) fn observer(&self) -> Arc<Observer> {
        Arc::clone(&self.observer)
    }

    /// Clones this replica's observation store recorder.
    pub(super) fn recorder(&self) -> Recorder {
        self.recorder.clone()
    }

    /// Number of in-flight requests currently assigned to this replica's serving engine.
    pub(super) fn in_flight(&self) -> usize {
        self.hold.client().map_or(0, |client| client.in_flight())
    }

    /// Waits until this replica's hold has a serving engine ready.
    pub(super) async fn wait_engine(&self) -> Result<(), SubmitError> {
        self.hold.ready(None).await.map(|_| ())
    }

    /// Serializes deployment-wide changes against this replica's own replacement lifecycle.
    pub(super) async fn lock_replacing(&self) -> tokio::sync::OwnedMutexGuard<()> {
        Arc::clone(&self.replacing).lock_owned().await
    }

    /// Places this replica under an active epoch update, optionally routing its hold onto
    /// `client` and recording state seeds to keep across the transition.
    pub(super) fn enter_update(&self, client: Option<Arc<EngineClient>>, keep_seeds: bool) {
        self.following.store(true, Ordering::SeqCst);
        if let Some(client) = client {
            if keep_seeds
                && let Some(previous) = self.hold.client()
                && let Some(kept) = StateSeeds::between(&previous, &client)
            {
                self.hold.keep(kept);
            }
            self.hold.set_target(HoldTarget::Engine(client));
        }
    }

    /// Releases this replica from an epoch update and restarts standby monitoring if requested.
    pub(super) fn leave_update(self: &Arc<Self>, resume_standby: bool) {
        self.following.store(false, Ordering::SeqCst);
        if resume_standby {
            self.start_standby();
        }
    }

    /// Has this replica's hold direct its submissions wherever `leading`'s does, from now on and
    /// as it changes, while both replicas live: a target replica that served beside the replica it
    /// replaced and now serves no new request sends the requests it still holds, should they
    /// migrate, where that replica sends its own, including to the engine a relaunch starts.
    pub(super) fn follow_hold(&self, leading: &Replica) {
        let mut targets = leading.hold.targets();
        let hold = Arc::downgrade(&self.hold);
        tokio::spawn(async move {
            loop {
                let target = targets.borrow_and_update().clone();
                match hold.upgrade() {
                    Some(hold) => hold.set_target(target),
                    None => return,
                }
                if targets.changed().await.is_err() {
                    return;
                }
            }
        });
    }

    /// Closes this replica's hold with `reason`.
    pub(super) fn close_hold(&self, reason: String) {
        self.hold.set_target(HoldTarget::Closed(reason));
    }

    /// Replaces this replica's served launch arguments (clearing them on `None`).
    pub(super) fn replace_served(&self, args: Option<proto::config::EngineArgs>) {
        *service::lock(&self.served) = args;
    }

    /// Zero-based index of this replica in the deployment.
    pub(crate) fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Current configuration snapshot of this replica.
    pub(crate) fn config(&self) -> Config {
        service::lock(&self.config).clone()
    }

    /// Lightweight snapshot of this replica's [`crate::config::ServerConfig`].
    pub(crate) fn server_config(&self) -> crate::config::ServerConfig {
        service::lock(&self.config).server_config.clone()
    }

    /// The replica's condition media policy (`media_config`).
    pub(crate) fn media_config(&self) -> crate::config::MediaConfig {
        service::lock(&self.config).media_config.clone()
    }

    /// Replaces the replica's configuration snapshot.
    pub(crate) fn set_config(&self, config: Config) {
        *service::lock(&self.config) = config;
    }

    /// Current served engine arguments, if this daemon launched or adopted the engine.
    pub(crate) fn served(&self) -> Option<proto::config::EngineArgs> {
        service::lock(&self.served).clone()
    }

    /// Records the served engine arguments.
    pub(crate) fn set_served(&self, args: proto::config::EngineArgs) {
        *service::lock(&self.served) = Some(args);
    }

    /// States `revision`, the revision the deployment converged to, to the replica's running
    /// engine and to the arguments a relaunch of it starts from.
    ///
    /// An engine labels each scheduler report with the revision of the step values it last took
    /// (`SchedulerStats.revision`, `Tuning.revision`), and the observation store writes the
    /// report's probe samples under that revision. A change that keeps the engine running
    /// without new step values (a program or generation update, a change of the daemon's own
    /// options, no change at all) would otherwise leave the engine reporting the revision
    /// before it while the daemon serves the new one. The step values are the served
    /// configuration's, so the schedulers take the same values again under the new revision.
    ///
    /// A replica with no running engine or no served arguments has nothing to state. An engine
    /// that does not take the values keeps labelling its reports with the revision it last
    /// took; the change has converged regardless, so that is logged, not returned.
    pub(crate) async fn serve_revision(&self, revision: u64) {
        let Some(client) = self.client() else {
            return;
        };
        let tuning = {
            let mut served = service::lock(&self.served);
            let Some(served) = served.as_mut() else {
                return;
            };
            served.revision = revision;
            proto::config::Tuning::of(&served.engine_config, revision)
        };

        if let Err(error) = client.operate(EngineOp::Tune(tuning)).await {
            warn!(
                %error,
                revision,
                "the engine's reports keep the revision of the step values it last took"
            );
        }
    }

    /// Binds this replica to the deployment's engine control.
    pub(crate) fn set_control(&self, control: Arc<EngineControl>) {
        let _ = self.control.set(control);
    }

    /// Returns the deployment's engine control, if bound.
    pub(crate) fn control(&self) -> Option<Arc<EngineControl>> {
        self.control.get().cloned()
    }

    /// Current engine client serving requests on this replica, if any.
    pub(crate) fn client(&self) -> Option<Arc<EngineClient>> {
        self.hold.client()
    }

    /// Whether this replica's hold currently accepts requests immediately.
    pub(crate) fn is_serving(&self) -> bool {
        self.hold.is_serving()
    }

    /// Whether new admissions on this replica are paused.
    pub(crate) fn is_paused(&self) -> bool {
        self.hold.is_paused()
    }

    /// Span window configured on this replica.
    pub(super) fn span_window(&self) -> Duration {
        service::lock(&self.config).profiling_config.span_window
    }

    /// Closes the replica's request socket to prevent orphaned dials.
    pub(super) fn close_requests(&self) {
        if let Some(control) = self.control.get() {
            control.close();
        }
    }

    /// Resolves once the replica's current engine has no requests in flight.
    pub(super) async fn drained(&self) {
        if let Some(client) = self.hold.client() {
            client.drained().await;
        }
    }

    /// Where a route naming this replica's scheduler `scheduler` sends a request.
    pub(super) fn next_target(&self, scheduler: u32) -> Next {
        Next {
            hold: Arc::clone(&self.hold),
            replica: u32::try_from(self.ordinal).unwrap_or(u32::MAX),
            scheduler,
        }
    }

    /// Submits a request through this replica's migrator.
    pub(super) async fn submit(
        &self,
        request: Request,
        scheduler: Option<u32>,
        handoff: Option<Next>,
    ) -> Result<(RequestEvents, Option<u32>), SubmitError> {
        self.migrator.submit(request, scheduler, handoff).await
    }

    /// Takes over an in-flight engine request stream adopted across a daemon `exec`.
    pub(super) fn take_over(
        &self,
        engine_request: proto::request::RequestId,
        consumed: u64,
        record: Option<Request>,
    ) -> Result<RequestEvents, SubmitError> {
        let client = self.hold.client().ok_or_else(|| {
            SubmitError::Unavailable("adopted replica has no engine client".to_owned())
        })?;
        let stream = client.take_over(engine_request, consumed)?;
        Ok(self.migrator.take_over(stream, consumed, record))
    }

    /// Collects scheduler routing slots `(scheduler_index, slot)` from this replica.
    pub(super) fn scheduler_slots(&self) -> Vec<(u32, Slot)> {
        let Some(client) = self.hold.client() else {
            return Vec::new();
        };
        let page = u64::from(service::lock(&self.config).kv_cache_config.block_tokens());
        let replica = u32::try_from(self.ordinal).unwrap_or(u32::MAX);
        let running = client.in_flight_by_scheduler();
        let mut out = Vec::with_capacity(running.len());
        for (scheduler, running) in running.into_iter().enumerate() {
            let scheduler = u32::try_from(scheduler).unwrap_or(u32::MAX);
            let free = self
                .observer
                .free_pages(scheduler)
                .map(|pages| pages.saturating_mul(page));
            out.push((
                scheduler,
                Slot {
                    replica,
                    scheduler,
                    running: running as usize,
                    free,
                },
            ));
        }
        out
    }

    /// Begins failure handling after the owner has its serving or trial
    /// state. Standby owners are not recovered as committed replicas.
    #[expect(
        clippy::expect_used,
        reason = "the caller has constructed and assigned this replica before monitoring it"
    )]
    pub(crate) fn monitor(self: &Arc<Self>) {
        let client = self
            .hold
            .client()
            .expect("a constructed replica has its engine");
        tokio::spawn(Arc::clone(self).watch_engine(Arc::downgrade(&client)));
        self.start_standby();
    }

    /// Restarts the committed epoch while the caller owns its replacement
    /// lock: the engine starts from the arguments this replica keeps, whose
    /// launch file states the epoch's module set.
    ///
    /// `relaunches` are the generations the failure domain's rules took for the domain's
    /// engines, each host's in the world's order, at which the world starts and which the rules
    /// are told of once it serves ([`Standbys::relaunched`]); `None` starts it at fresh numbers.
    pub(crate) async fn recover(
        self: &Arc<Self>,
        relaunches: Option<Vec<(String, u64)>>,
    ) -> anyhow::Result<Arc<EngineClient>> {
        let control = Arc::clone(
            self.control
                .get()
                .context("the replica has no engine control")?,
        );
        let args = service::lock(&self.served)
            .clone()
            .context("the replica has no served arguments")?;
        self.hold.set_target(HoldTarget::Holding);
        let sink = stats_sink(
            Arc::clone(&self.observer),
            self.recorder.clone(),
            self.ordinal,
        );
        let numbers: Option<Vec<u64>> = relaunches.as_ref().map(|relaunches| {
            relaunches
                .iter()
                .map(|(_, generation)| *generation)
                .collect()
        });
        let client = Arc::new(
            tokio::task::spawn_blocking(move || {
                let numbers = numbers
                    .as_deref()
                    .map_or(LaunchNumbers::Auto, LaunchNumbers::Exact);
                control.start(args, numbers, sink)
            })
            .await??,
        );
        if let Some(relaunches) = &relaunches
            && let Some(standbys) = service::lock(&self.domain).as_mut()
        {
            for (host, generation) in relaunches {
                standbys.relaunched(host, *generation);
            }
        }
        self.reload_adapters(&client).await;
        self.hold
            .set_target(HoldTarget::Engine(Arc::clone(&client)));
        info!("the relaunched engine serves");
        self.start_standby();
        Ok(client)
    }

    /// Starts the standby in the background, if this replica serves and has none.
    pub(crate) fn start_standby(self: &Arc<Self>) {
        let replica = Arc::clone(self);
        tokio::spawn(async move {
            if let Err(error) = replica.keep_standby().await {
                warn!(
                    model = %replica.model_name,
                    "the standby could not be started: {error:#}"
                );
            }
        });
    }

    /// Whether the epoch this replica's launch states is an epoch the deployment serves.
    fn serves_serving_epoch(&self) -> bool {
        if self.updates.upgrade().is_none() {
            return false;
        }
        let Some(served) = service::lock(&self.served).as_ref().map(|args| args.epoch) else {
            return false;
        };
        if self.epochs.serving().is_none() {
            return true;
        }
        self.epochs.get(served).is_some_and(|record| {
            matches!(
                record.status,
                proto::admin::EpochState::Serving | proto::admin::EpochState::Trial
            )
        })
    }

    /// The failure-domain rules over `serving`'s engines.
    fn domain_of(&self, serving: &EngineClient) -> std::sync::MutexGuard<'_, Option<Standbys>> {
        let config = crate::config::engine_config(&service::lock(&self.config)).ok();
        let mut domain = service::lock(&self.domain);
        let current = domain.as_ref().is_some_and(|standbys| {
            let members: Vec<u64> = standbys
                .domains()
                .iter()
                .flatten()
                .map(|process| process.generation)
                .collect();
            let serving: Vec<u64> = serving
                .processes()
                .iter()
                .map(|process| process.engine)
                .collect();
            members == serving
        });
        if !current && let Some(config) = config {
            match domain_processes(serving, &config) {
                Ok(processes) => *domain = Some(Standbys::new(processes)),
                Err(error) => {
                    warn!("the serving engine forms no failure domain: {error:#}");
                    *domain = None;
                }
            }
        }
        domain
    }

    /// Applies the rules' `actions` that end standby processes: a `Terminate` ends the standby
    /// world, whose client shuts its engines down as it is dropped.
    fn end_standby_world(&self, actions: &[Action]) {
        let ends = actions
            .iter()
            .any(|action| matches!(action, Action::Terminate { .. }));
        if ends && let Some(standby) = service::lock(&self.standby).take() {
            info!(
                generations = ?standby.generations,
                "the failure domain's standby epoch is ended"
            );
        }
    }

    /// Applies the actions of a replacement round of the rules that end engines, and returns the
    /// round's relaunches: each host and the generation its serving engine starts again at, in
    /// the domain's order, which is its world's.
    ///
    /// A `Terminate` ends the standby world ([`Self::end_standby_world`]). A `Stop` names a
    /// serving generation the round replaces, which the daemon's supervision stops: the wait ends
    /// with its report that the generation's processes ended, or with why the stop failed, which
    /// is logged; the round goes on either way, since the generation serves nothing more and the
    /// Storage Server ends its writes as the next engine claims its storage. A `Relaunch` is the
    /// caller's to start.
    async fn apply_ends(&self, actions: &[Action]) -> Vec<(String, u64)> {
        self.end_standby_world(actions);
        for action in actions {
            if let Action::Stop {
                host,
                group,
                generation,
            } = action
            {
                self.stop_generation(host, group, *generation).await;
            }
        }
        actions
            .iter()
            .filter_map(|action| match action {
                Action::Relaunch {
                    host, generation, ..
                } => Some((host.clone(), *generation)),
                _ => None,
            })
            .collect()
    }

    /// Has the daemon's supervision stop launch `generation` of `group` on `host`, and waits for
    /// its report that the launch's processes ended.
    async fn stop_generation(&self, host: &str, group: &str, generation: u64) {
        let Some(control) = self.control() else {
            warn!(
                host,
                generation, "no engine control stops the generation the failure domain replaces"
            );
            return;
        };
        let processes = control.processes().clone();
        let stopping = group.to_owned();
        match tokio::task::spawn_blocking(move || processes.stop(&stopping, generation)).await {
            Ok(Ok(())) => info!(
                host,
                generation, "the generation the failure domain replaces was stopped"
            ),
            Ok(Err(error)) => warn!(
                host,
                generation, "the generation the failure domain replaces was not stopped: {error:#}"
            ),
            Err(error) => warn!(
                host,
                generation,
                "the stop of the generation the failure domain replaces did not complete: {error}"
            ),
        }
    }

    /// Ends the parked standby, if one is live.
    pub(crate) fn drop_standby(&self) {
        let retired: Vec<Action> = {
            let mut domain = service::lock(&self.domain);
            let hosts: Vec<String> = domain
                .as_ref()
                .map(|standbys| {
                    standbys
                        .domains()
                        .iter()
                        .flatten()
                        .map(|process| process.host.clone())
                        .collect()
                })
                .unwrap_or_default();
            domain
                .as_mut()
                .map(|standbys| {
                    hosts
                        .iter()
                        .flat_map(|host| standbys.retired(host))
                        .collect()
                })
                .unwrap_or_default()
        };
        self.end_standby_world(&retired);
        let dropped = { service::lock(&self.standby).take() };
        if let Some(standby) = dropped {
            info!(
                generations = ?standby.generations,
                "the standby is dropped: its epoch no longer serves"
            );
        }
    }

    /// Replaces the parked standby with one prepared from what the deployment runs now.
    pub(crate) fn restart_standby(self: &Arc<Self>) {
        let lost: Vec<Action> = {
            let mut domain = service::lock(&self.domain);
            let host = domain.as_ref().and_then(|standbys| {
                standbys
                    .domains()
                    .first()
                    .and_then(|members| members.first().map(|process| process.host.clone()))
            });
            match (domain.as_mut(), host) {
                (Some(standbys), Some(host)) => standbys.standby_lost(&host),
                _ => Vec::new(),
            }
        };
        self.end_standby_world(&lost);
        let replaced = { service::lock(&self.standby).take() };
        drop(replaced);
        self.start_standby();
    }

    /// What each host of the serving engine can keep of a parked standby (`StandbyRoom`).
    async fn standby_rooms(&self, control: &Arc<EngineControl>) -> BTreeMap<String, StandbyRoom> {
        let reading = Arc::clone(control);
        let reports =
            tokio::task::spawn_blocking(move || reading.node_op(NodeOp::StorageReports)).await;
        let deployment = control.deployment().to_owned();
        match reports {
            Ok(Ok(NodeReply::StorageReports(reports))) => rooms(&reports, &deployment),
            Ok(Ok(_)) => {
                warn!("the nodes' quotas returned an unexpected reply");
                BTreeMap::new()
            }
            Ok(Err(error)) => {
                warn!("the nodes' quotas could not be read: {error:#}");
                BTreeMap::new()
            }
            Err(error) => {
                warn!("reading the nodes' quotas did not complete: {error}");
                BTreeMap::new()
            }
        }
    }

    /// Starts the standby that stands beside this replica's serving engine, if one is wanted
    /// and none is live.
    pub(crate) async fn keep_standby(self: &Arc<Self>) -> anyhow::Result<()> {
        let (wanted, storage) = {
            let config = service::lock(&self.config);
            (
                config.worker_config.standby,
                config.worker_config.standby_storage,
            )
        };
        if !wanted {
            return Ok(());
        }
        debug!(model = %self.model_name, "keeping the replica's standby");
        let Some(control) = self.control.get().cloned() else {
            debug!("no standby: the replica has no engine control");
            return Ok(());
        };
        let _starting = self.standby_starting.lock().await;
        let Some(serving) = self.hold.client() else {
            debug!("no standby: no engine serves the replica");
            return Ok(());
        };
        let serves_epoch = self.serves_serving_epoch();
        if !keeps_standby(wanted, serving.state(), serves_epoch) {
            debug!(
                state = ?serving.state(),
                serves_epoch,
                "no standby: the serving engine keeps none"
            );
            return Ok(());
        }
        let served_epoch = service::lock(&self.served).as_ref().map(|args| args.epoch);
        let stale = service::lock(&self.standby)
            .as_ref()
            .is_some_and(|standby| Some(standby.client.epoch()) != served_epoch);
        if stale {
            self.drop_standby();
        }
        {
            let mut slot = service::lock(&self.standby);
            match slot.as_ref().map(|standby| standby.client.state()) {
                Some(EngineState::Parked) => {
                    debug!("no new standby: a parked one stands beside the replica");
                    return Ok(());
                }
                Some(_) => *slot = None,
                None => {}
            }
        }
        let Some(mut args) = service::lock(&self.served).clone() else {
            debug!("no standby: the replica has no served arguments");
            return Ok(());
        };
        if self.updates.upgrade().is_none() {
            debug!("no standby: the deployment's updater is gone");
            return Ok(());
        }
        let rooms = self.standby_rooms(&control).await;
        let options = StandbyOptions {
            enabled: wanted,
            storage,
        };

        let (spawns, members) = {
            let mut domain = self.domain_of(&serving);
            let Some(standbys) = domain.as_mut() else {
                return Ok(());
            };
            let members = standbys
                .domains()
                .into_iter()
                .flatten()
                .cloned()
                .collect::<Vec<_>>();
            let mut actions = standbys.serve(proto::admin::EpochState::Serving, options, &rooms);
            if actions
                .iter()
                .any(|action| matches!(action, Action::Allocate { .. }))
            {
                for action in &actions {
                    if let Action::Allocate { host, .. } = action {
                        standbys.allocated(host, control.launch_number());
                    }
                }
                actions = standbys.serve(proto::admin::EpochState::Serving, options, &rooms);
            }
            let spawns: Vec<(String, u64, Storage)> = actions
                .into_iter()
                .filter_map(|action| match action {
                    Action::Spawn {
                        host,
                        generation,
                        storage,
                        ..
                    } => Some((host, generation, storage)),
                    _ => None,
                })
                .collect();
            (spawns, members)
        };
        if spawns.is_empty() {
            info!(
                model = %self.model_name,
                hosts = ?rooms.keys().collect::<Vec<_>>(),
                "the failure domain keeps no standby: a member's devices cannot keep one"
            );
            return Ok(());
        }
        let generations: Vec<(String, u64)> = members
            .iter()
            .filter_map(|member| {
                spawns
                    .iter()
                    .find(|(host, _, _)| *host == member.host)
                    .map(|(host, generation, _)| (host.clone(), *generation))
            })
            .collect();
        let storage = spawns[0].2;

        args.predecessor = Some(wire::Predecessor {
            epoch: serving.epoch(),
        });
        args.standby_storage = match storage {
            Storage::Resident => crate::config::StandbyStorage::Resident,
            Storage::Suspended => crate::config::StandbyStorage::Suspended,
        };
        let sink = stats_sink(
            Arc::clone(&self.observer),
            self.recorder.clone(),
            self.ordinal,
        );
        let numbers: Vec<u64> = generations
            .iter()
            .map(|(_, generation)| *generation)
            .collect();
        let program = Program::of(&args.engine_config);
        let started = tokio::task::spawn_blocking(move || {
            control.start(args, LaunchNumbers::Exact(&numbers), sink)
        })
        .await?;
        let client = match started {
            Ok(client) => Arc::new(client),
            Err(error) => {
                self.lose_standby(&generations);
                return Err(error);
            }
        };
        if let Some(standbys) = service::lock(&self.domain).as_mut() {
            for (host, generation) in &generations {
                standbys.parked(host, *generation);
            }
        }
        info!(
            generations = ?generations,
            storage = ?storage,
            "the standby epoch of the failure domain is parked"
        );
        *service::lock(&self.standby) = Some(Standby {
            client,
            generations,
            program,
        });
        Ok(())
    }

    /// The parked standby's engine holding its world's first rank, by its host and launch, with
    /// its client: what a program update's standbys install the target's program on.
    pub(super) fn standby_engine(&self) -> Option<(String, u64, Arc<EngineClient>)> {
        let standby = service::lock(&self.standby);
        let standby = standby.as_ref()?;
        let launch = standby.client.engine()?;
        let host = standby
            .generations
            .iter()
            .find(|(_, generation)| *generation == launch)
            .map(|(host, _)| host.clone())?;
        Some((host, launch, Arc::clone(&standby.client)))
    }

    /// How the parked standby of client `client` took `program`, the target's program of a
    /// committed program update: one that took it executes it from now on, and one that did not
    /// is started again from what the deployment runs now.
    pub(super) fn standby_took(
        self: &Arc<Self>,
        client: &Arc<EngineClient>,
        program: &Program,
        took: bool,
    ) {
        if took {
            if let Some(standby) = service::lock(&self.standby).as_mut()
                && Arc::ptr_eq(&standby.client, client)
            {
                standby.program = Program {
                    built: None,
                    ..program.clone()
                };
            }
            return;
        }
        warn!("the parked standby did not take the program update's program; it starts again");
        self.restart_standby();
    }

    /// Marks the standby of `generations` lost.
    fn lose_standby(&self, generations: &[(String, u64)]) {
        let actions: Vec<Action> = match service::lock(&self.domain).as_mut() {
            Some(standbys) => generations
                .iter()
                .flat_map(|(host, _)| standbys.standby_lost(host))
                .collect(),
            None => Vec::new(),
        };
        self.end_standby_world(&actions);
    }

    /// Replaces the serving engine this replica lost as its failure domain's rules decide, and
    /// applies every action they return.
    ///
    /// A domain whose every member keeps a parked standby promotes them all in place; once each
    /// serves, the rules stop the generation the promotion replaced, and the daemon's supervision
    /// stops it ([`Self::promote`]). A domain that cannot, and one whose promotion fails, is
    /// replaced by a relaunch: the rules take its next generations from the deployment's one
    /// allocator, end its standbys and stop its other members' serving engines, and the domain
    /// starts again at those generations ([`Self::recover`]). A replica whose engine no rules
    /// cover starts again at fresh ones.
    async fn replace_lost(self: &Arc<Self>) -> Replacement {
        let starting = self.standby_starting.lock().await;
        let failure = proto::admin::Failure::new(
            proto::admin::FailureKind::ProcessExit,
            "the serving engine ended".to_owned(),
        );
        let control = self.control();
        let actions = {
            let mut domain = service::lock(&self.domain);
            domain
                .as_mut()
                .and_then(|standbys| {
                    let host = standbys.domains().first()?.first()?.host.clone();
                    let actions = standbys.failed(&host, &failure);
                    Some(match &control {
                        Some(control) => allocate(standbys, control, actions),
                        None => actions,
                    })
                })
                .unwrap_or_default()
        };
        if actions.is_empty() {
            // No rules cover the engine, or they replace nothing: the standby beside it is of no
            // use to the engine that starts next at fresh numbers.
            let dropped = service::lock(&self.standby).take();
            drop(dropped);
            *service::lock(&self.domain) = None;
            return Replacement::Relaunch(None);
        }
        let promotions: Vec<(String, u64)> = actions
            .iter()
            .filter_map(|action| match action {
                Action::Promote { host, generation } => Some((host.clone(), *generation)),
                _ => None,
            })
            .collect();
        if promotions.is_empty() {
            // A member keeps no parked standby: the whole domain is relaunched, no member
            // promoted.
            drop(starting);
            return relaunch(self.apply_ends(&actions).await);
        }

        let standby = service::lock(&self.standby).take();
        self.hold.set_target(HoldTarget::Holding);
        drop(starting);
        let promoted = match standby {
            Some(standby) => self.promote(standby, &promotions).await,
            None => Err("the replica holds no standby client to promote".to_owned()),
        };
        match promoted {
            Ok(client) => Replacement::Promoted(client),
            Err(error) => {
                warn!("the standby could not be promoted: {error}; the domain is relaunched");
                let actions = match service::lock(&self.domain).as_mut() {
                    Some(standbys) => {
                        let failed = promotions
                            .iter()
                            .flat_map(|(host, _)| standbys.promote_failed(host))
                            .collect();
                        match &control {
                            Some(control) => allocate(standbys, control, failed),
                            None => failed,
                        }
                    }
                    None => Vec::new(),
                };
                relaunch(self.apply_ends(&actions).await)
            }
        }
    }

    /// Promotes the parked standby `standby` in place, every member of `promotions` on its host
    /// at its generation, and returns its client once it serves, with the generation it replaced
    /// stopped as the rules then decide.
    ///
    /// The requests leave the hold for the promoted standby before that stop, so serving does not
    /// wait for it; the requests the replaced engine still held migrate once its client proved
    /// its process gone. The next standby starts after the stop.
    ///
    /// # Errors
    ///
    /// Fails, with why, when the standby cannot be promoted or does not come to serve; the
    /// standby is dropped then, which ends it.
    async fn promote(
        self: &Arc<Self>,
        standby: Standby,
        promotions: &[(String, u64)],
    ) -> Result<Arc<EngineClient>, String> {
        let updater = self
            .updates
            .upgrade()
            .ok_or("the deployment's updater is gone")?;
        let placed = crate::config::engine_config(&service::lock(&self.config))
            .and_then(|config| first_ranks(&config))
            .and_then(|ranks| {
                promotions
                    .iter()
                    .map(|(host, generation)| Ok((host, *generation, first_rank(&ranks, host)?)))
                    .collect::<anyhow::Result<Vec<_>>>()
            })
            .map_err(|error| format!("its world places no rank: {error:#}"))?;
        // A standby started before the replica's last program update executes the program it was
        // started with: once promoted, its engine executes the replica's serving one, which the
        // updater asks of the engine holding the world's first rank.
        let served = service::lock(&self.served).clone();
        let head = standby.client.engine();
        let reprograms = served
            .as_ref()
            .is_some_and(|served| !standby.program.serves(&served.engine_config));
        for (host, generation, rank) in placed {
            let program = reprograms && Some(generation) == head;
            updater.promote(
                host,
                crate::engine::control::ENGINE_GROUP,
                rank,
                generation,
                program,
            );
        }
        standby
            .client
            .await_serving()
            .await
            .map_err(|error| error.to_string())?;

        let replaced: Vec<Action> = match service::lock(&self.domain).as_mut() {
            Some(standbys) => promotions
                .iter()
                .flat_map(|(host, generation)| standbys.promoted(host, *generation))
                .collect(),
            None => Vec::new(),
        };
        if let Some(served) = served {
            let tuning = proto::config::Tuning::of(&served.engine_config, served.revision);
            if let Err(error) = standby.client.operate(EngineOp::Tune(tuning)).await {
                warn!(%error, "the promoted standby keeps its launch's step values");
            }
            let program = Program::of(&served.engine_config);
            for asked in updater.programs(|asked| Some(asked.launch()) == head) {
                let ended = take(&standby.client, program.clone(), asked).await;
                match &ended {
                    Ended::Swapped(_) => {}
                    Ended::Declined(_) => {
                        warn!("the promoted standby declined the replica's serving program");
                    }
                    Ended::Failed(_, reason) => {
                        warn!(%reason, "the promoted standby keeps its launch's host programs");
                    }
                }
                updater.done(ended.input());
            }
        }
        *service::lock(&self.domain) = None;
        self.hold
            .set_target(HoldTarget::Engine(Arc::clone(&standby.client)));
        info!(
            generations = ?standby.generations,
            "the failure domain's standby epoch was promoted"
        );
        self.apply_ends(&replaced).await;
        self.start_standby();
        Ok(standby.client)
    }

    /// Ends the parked standby this replica keeps, if it has one.
    pub(crate) async fn end_standby(&self) {
        *service::lock(&self.domain) = None;
        let standby = { service::lock(&self.standby).take() };
        if let Some(standby) = standby
            && let Err(error) = tokio::task::spawn_blocking(move || standby.client.shutdown()).await
        {
            warn!("the standby's shutdown did not complete: {error}");
        }
    }

    /// Shuts the replica's standby and serving engine down.
    pub(crate) async fn shutdown(&self) -> anyhow::Result<()> {
        self.end_standby().await;
        let client = self.hold.client();
        self.hold
            .set_target(HoldTarget::Closed("the daemon is shutting down".to_owned()));
        let Some(client) = client else {
            return Ok(());
        };
        tokio::task::spawn_blocking(move || client.shutdown())
            .await
            .context("engine shutdown did not complete")
    }

    /// Starts a fresh engine on a closed/lost replica using newly submitted `target` config and
    /// `args`, then re-arms engine supervision so live updates recover a lost replica in place.
    /// Restores the prior config and served arguments if launch fails.
    pub(crate) async fn recover_with(
        self: &Arc<Self>,
        target: Config,
        args: proto::config::EngineArgs,
    ) -> anyhow::Result<Arc<EngineClient>> {
        let prev_config = std::mem::replace(&mut *service::lock(&self.config), target);
        let prev_served = service::lock(&self.served).replace(args);
        match self.recover(None).await {
            Ok(client) => {
                self.monitor();
                Ok(client)
            }
            Err(error) => {
                *service::lock(&self.config) = prev_config;
                *service::lock(&self.served) = prev_served;
                Err(error)
            }
        }
    }

    /// What an exec hands the next image of this replica's engine. When the replica has no
    /// serving engine (e.g. closed after repeated crashes), hands over `client: None` (`engine: 0`)
    /// so `evoserve serve` can still exec to a fixed binary and recover the deployment in place.
    pub(crate) fn engine_handoff(&self) -> anyhow::Result<EngineHandoff> {
        let client = self.hold.client();
        let engine = match &client {
            Some(client) => client
                .engine()
                .context("the serving engine is not one this daemon started")?,
            None => 0,
        };
        let control = self
            .control
            .get()
            .context("this leader starts no engine of its own")?;
        let served = service::lock(&self.served)
            .clone()
            .context("this leader starts no engine of its own")?;
        let processes = client
            .as_ref()
            .map(|client| {
                client
                    .processes()
                    .into_iter()
                    .map(|process| (process.host, process.engine))
                    .collect()
            })
            .unwrap_or_default();
        Ok(EngineHandoff {
            next_engine: control.next_engine(),
            client,
            engine,
            processes,
            served,
            config: service::lock(&self.config).clone(),
            paused: self.hold.is_paused(),
            asleep: self.asleep.load(Ordering::Acquire),
            sleep_paused: self.sleep_paused.load(Ordering::Acquire),
            unavailable: self
                .updates
                .upgrade()
                .map(|updater| updater.unavailable_marks())
                .unwrap_or_default(),
        })
    }

    /// Takes over the pause and sleep state of the previous image's replica.
    pub(crate) fn adopt_pause(&self, paused: bool, asleep: bool, sleep_paused: bool) {
        if paused {
            self.hold.set_paused(true);
        }
        self.asleep.store(asleep, Ordering::Release);
        self.sleep_paused.store(sleep_paused, Ordering::Release);
    }

    /// What this replica serves now.
    pub(crate) fn status(&self) -> ReplicaStatus {
        let (engine, reason) = match self.hold.state() {
            HoldState::Engine(state) => match state {
                EngineState::Starting => (ServingState::Starting, None),
                EngineState::Parked => (ServingState::Parked, None),
                EngineState::Serving => (ServingState::Serving, None),
                EngineState::Draining => (ServingState::Draining, None),
                EngineState::Stopped => (ServingState::Stopped, None),
                EngineState::Failed(reason) => (ServingState::Failed, Some(reason)),
            },
            HoldState::Holding => (ServingState::Holding, None),
            HoldState::Closed(reason) => (ServingState::Closed, Some(reason)),
        };
        let epoch = self.hold.client().map_or_else(
            || {
                service::lock(&self.served)
                    .as_ref()
                    .map_or(0, |args| args.epoch)
            },
            |client| client.epoch(),
        );
        ReplicaStatus {
            engine,
            reason,
            epoch,
            in_flight: self.hold.client().map_or(0, |client| client.in_flight()),
            generation: self.hold.client().and_then(|client| client.engine()),
            standby: service::lock(&self.standby)
                .as_ref()
                .map(|standby| {
                    standby
                        .generations
                        .iter()
                        .map(|(_, generation)| *generation)
                        .collect()
                })
                .unwrap_or_default(),
        }
    }

    /// Holds new requests until [`Self::resume`]; returns whether requests were held already.
    pub(crate) fn pause(&self) -> bool {
        let paused = self.hold.set_paused(true);
        if !paused {
            info!("new requests wait: generation paused");
        }
        paused
    }

    /// Lets new requests reach the engine again.
    pub(crate) fn resume(&self) {
        self.hold.set_paused(false);
        info!("generation continues");
    }

    /// Has the serving engine `client` give back its KV cache and CUDA graph storage.
    pub(crate) async fn sleep(&self, client: &EngineClient) -> Result<(), UpdateError> {
        if self.asleep.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        if !self.hold.set_paused(true) {
            self.sleep_paused.store(true, Ordering::Release);
        }
        client
            .operate(EngineOp::ResizeCache(wire::CacheChange::Sleep))
            .await
            .map_err(|error| {
                UpdateError::Failed(anyhow::anyhow!(
                    "the engine did not sleep, and requests wait until it wakes: {error}"
                ))
            })?;
        info!("the engine sleeps: its KV cache and graph storage are given back");
        Ok(())
    }

    /// Has the serving engine `client` restore what [`Self::sleep`] gave back.
    pub(crate) async fn wake(&self, client: &EngineClient) -> Result<(), UpdateError> {
        client
            .operate(EngineOp::ResizeCache(wire::CacheChange::Wake))
            .await
            .map_err(|error| {
                UpdateError::Failed(anyhow::anyhow!("the engine did not wake: {error}"))
            })?;
        self.asleep.store(false, Ordering::Release);
        if self.sleep_paused.swap(false, Ordering::AcqRel) {
            self.hold.set_paused(false);
        }
        info!("the engine woke");
        Ok(())
    }

    /// Has the serving engine `client` revoke every cached prefix page.
    pub(crate) fn flush_cache(&self, client: &EngineClient) {
        client.flush_cache();
        info!("flushed the prefix cache");
    }

    /// Loads every adapter of this replica into `client`'s workers, as an engine that replaces
    /// another starts without them.
    pub(super) async fn reload_adapters(&self, client: &EngineClient) {
        let adapters: Vec<(String, Adapter)> = service::lock(&self.adapters)
            .iter()
            .map(|(name, adapter)| (name.clone(), adapter.clone()))
            .collect();
        for (name, adapter) in adapters {
            match client
                .operate(EngineOp::LoadAdapter {
                    slot: adapter.slot,
                    path: adapter.path.clone(),
                })
                .await
            {
                Ok(_) => info!(
                    adapter = name,
                    slot = adapter.slot,
                    "loaded the adapter again"
                ),
                Err(error) => {
                    service::lock(&self.adapters).remove(&name);
                    warn!(
                        adapter = name,
                        "the adapter did not load into the new engine, and requests naming it are \
                         refused: {error}"
                    );
                }
            }
        }
    }

    /// Watches the engine `client` names while the hold serves it, and promotes a standby or
    /// launches another in its place once it is lost.
    ///
    /// An engine is lost only once its end is proven: a state of `Failed` or `Stopped` says that
    /// it serves no more, read from its request link, which may have ended while its process
    /// still computes. The engine is therefore terminated ([`EngineClient::terminate`]), and only
    /// its own report that it stopped or its process's reaping lets a replacement take its
    /// place. An engine whose end is not proven is replaced by nothing: the hold closes with why,
    /// since a replacement could compute beside it on the same devices.
    pub(super) async fn watch_engine(self: Arc<Self>, mut client: std::sync::Weak<EngineClient>) {
        loop {
            let Some(states) = client.upgrade().map(|client| client.states()) else {
                return;
            };
            let reason = self.await_loss(states).await;
            let _replacing = self.replacing.lock().await;
            let Some(lost_client) = client.upgrade() else {
                return;
            };
            if !self
                .hold
                .client()
                .is_some_and(|current| Arc::ptr_eq(&current, &lost_client))
            {
                return;
            }
            if self.following.load(Ordering::SeqCst) {
                tracing::info!(%reason, "the engine ended under an epoch update, which owns it");
                return;
            }
            let ended = lost_client.terminate().await;
            drop(lost_client);
            if let Err(unproven) = ended {
                let reason = format!(
                    "the engine was lost ({reason}) and its end is not proven, so nothing replaces \
                     it: {unproven}"
                );
                tracing::error!(%reason, "no engine serves requests");
                self.hold.set_target(HoldTarget::Closed(reason));
                return;
            }
            // The failure domain's rules decide the replacement of an epoch that serves; an epoch
            // being prepared or on trial keeps no standby, and starts again at fresh numbers.
            let relaunches = if self.serves_serving_epoch() {
                match self.replace_lost().await {
                    Replacement::Promoted(promoted) => {
                        tracing::info!(%reason, "the standby promoted in place; it serves");
                        client = Arc::downgrade(&promoted);
                        continue;
                    }
                    Replacement::Relaunch(relaunches) => relaunches,
                }
            } else {
                None
            };
            tracing::error!(%reason, "the engine was lost; starting another");
            match self.recover(relaunches).await {
                Ok(relaunched) => {
                    client = Arc::downgrade(&relaunched);
                }
                Err(error) => {
                    let reason = format!(
                        "the engine was lost ({reason}) and did not start again: {error:#}"
                    );
                    tracing::error!(%reason, "no engine serves requests");
                    self.hold.set_target(HoldTarget::Closed(reason));
                    return;
                }
            }
        }
    }

    /// Waits until the engine whose states `states` observes is lost, and returns why.
    async fn await_loss(&self, mut states: watch::Receiver<EngineState>) -> String {
        loop {
            match states.borrow_and_update().clone() {
                EngineState::Parked | EngineState::Draining => {
                    if !self.serves_serving_epoch() {
                        self.drop_standby();
                    }
                }
                EngineState::Starting | EngineState::Serving => {}
                EngineState::Failed(error) => return format!("the engine failed: {error}"),
                EngineState::Stopped => return "the engine process ended".to_owned(),
            }
            if states.changed().await.is_err() {
                return "the engine process ended".to_owned();
            }
        }
    }
}

/// How a replica's failure domain replaces the serving engine the replica lost
/// ([`Replica::replace_lost`]).
enum Replacement {
    /// The domain's parked standby was promoted in place and serves.
    Promoted(Arc<EngineClient>),
    /// The domain's engines start again: each host at the generation the rules took for it, in
    /// the world's order, or every host at a fresh number when no rules took any.
    Relaunch(Option<Vec<(String, u64)>>),
}

/// The relaunch of a replacement round whose relaunches are `relaunches`: at their generations,
/// or at fresh numbers when the round took none.
fn relaunch(relaunches: Vec<(String, u64)>) -> Replacement {
    Replacement::Relaunch((!relaunches.is_empty()).then_some(relaunches))
}

/// The actions of a round of `standbys` once its generations are taken: each `Allocate` among
/// `actions` takes a number from the deployment's one allocator, `control`, which the rules
/// record, and gives way to what the round goes on with once its last number is recorded
/// ([`Standbys::allocated`]).
fn allocate(standbys: &mut Standbys, control: &EngineControl, actions: Vec<Action>) -> Vec<Action> {
    let mut round = Vec::with_capacity(actions.len());
    for action in actions {
        match action {
            Action::Allocate { host, .. } => {
                round.extend(standbys.allocated(&host, control.launch_number()));
            }
            action => round.push(action),
        }
    }
    round
}

/// Whether a replica keeps a standby: the deployment reserved room for one,
/// the replica's engine serves, and its epoch is the one the deployment serves.
pub(super) fn keeps_standby(wanted: bool, serving: EngineState, epoch_serves: bool) -> bool {
    wanted && epoch_serves && serving == EngineState::Serving
}

/// The first rank each host of `config`'s world holds, by host.
fn first_ranks(config: &proto::config::EngineConfig) -> anyhow::Result<BTreeMap<String, u32>> {
    Ok(crate::engine::control::world_hosts(config)?
        .into_iter()
        .map(|placed| (placed.host, placed.first))
        .collect())
}

/// The first rank `host` holds of the world `ranks` places.
fn first_rank(ranks: &BTreeMap<String, u32>, host: &str) -> anyhow::Result<u32> {
    ranks
        .get(host)
        .copied()
        .with_context(|| format!("the world places no rank on host {host}"))
}

/// The failure-domain rules' view of the serving engine.
fn domain_processes(
    serving: &EngineClient,
    config: &proto::config::EngineConfig,
) -> anyhow::Result<Vec<MainProcess>> {
    let processes = serving.processes();
    let ranks = first_ranks(config)?;
    let spans = processes.len() > 1;
    processes
        .into_iter()
        .map(|process| {
            Ok(MainProcess {
                rank: first_rank(&ranks, &process.host)?,
                host: process.host,
                group: crate::engine::control::ENGINE_GROUP.to_owned(),
                generation: process.engine,
                standby_generation: None,
                epoch: spans.then(|| serving.epoch()),
            })
        })
        .collect()
}
