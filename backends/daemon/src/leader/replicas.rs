//! Shared replica-set registry, request routing, adapter loading, and serving-state watch.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use futures::StreamExt as _;
use proto::request::Request;
use tokio::sync::watch;
use tracing::{info, warn};

use super::replay_buffer::ReplayBuffer;
use super::replica::{Adapter, AdapterSelection, Replica, Slot};
use super::wal::{Router, Target, Wal};
use crate::config::Config;
use crate::engine::client::{EngineClient, EngineOp, EngineReply, EngineState, SubmitError};
use crate::engine::hold::HoldChanges;
use crate::epoch::Epochs;
use crate::observation::record::Recorder;
use crate::updates::UpdateError;
use crate::updates::observe::Observer;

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
    /// Pure host-RAM write-ahead log shared across all replicas of this leader.
    wal: Arc<Wal>,
    /// Pure host-RAM real-batch replay buffer shared across all replicas of this leader.
    replay_buffer: Arc<ReplayBuffer>,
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
                        Arc::clone(&wal),
                        Arc::clone(&replay_buffer),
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
                wal,
                replay_buffer,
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
            Arc::clone(&self.wal),
            Arc::clone(&self.replay_buffer),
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
    /// returns the replica that computes it first with where it goes. A new request and the
    /// continuation a loss or a handoff moves are routed alike ([`super::wal`]).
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
                // Wait event-driven for any scheduler stats report (free KV positions), request
                // completion, or replica/engine status change before re-routing.
                tokio::select! {
                    () = crate::updates::observe::next_record(&mut records) => {}
                    () = crate::updates::observe::next_record(&mut completions) => {}
                    () = status.changed() => {}
                }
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
