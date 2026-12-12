//! Request ingress, protocol handlers, replica routing, egress relay, and chat/video formatting.

pub(crate) mod chat;
pub(crate) mod egress;
pub mod handlers;
pub(in crate::process) mod requests;
pub(in crate::process) mod router;
pub(in crate::process) mod video;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Result, bail};
use proto::request::{ArtifactMedia, RequestId, wire};

use super::control::EpochLoop;
use super::control::jobs::{FnJob, Lane, OperatedJob};

/// The daemon's answer to an ask a request's handler made while it handles the request.
pub(in crate::process) enum IngressAnswer {
    /// The rows of a cursor (`wire::Fetch`).
    Rows(wire::FetchResponse),
    /// The media a video request names by URL (`wire::FetchMedia`), which came beside the
    /// answer's frame.
    Media(wire::MediaFetched, Vec<Arc<proto::MappedMedia>>),
}

/// Explicitly tagged session payload carried opaquely by the daemon across `HandleBytes` and
/// `FormatEvents` so video and chat sessions never rely on trial-and-error decoding.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
enum FormatSession {
    Chat(Box<chat::ChatFormatSession>),
    Video(Box<handlers::VideoSession>),
}

/// Lock-free bounded channel of idle `HandlerHost` instances belonging to one program epoch.
///
/// Swapping the active `Arc<PoolSlot>` inside an `RwLock` lets concurrent `WorkPool` checkouts
/// share read access and pop/return hosts via lock-free MPMC channel operations without ever
/// serializing behind an exclusive `Mutex` or reallocating a `Vec` under a lock.
struct PoolSlot {
    epoch: u64,
    tx: crossbeam_channel::Sender<handlers::HandlerHost>,
    rx: crossbeam_channel::Receiver<handlers::HandlerHost>,
}

impl PoolSlot {
    fn new(epoch: u64, capacity: usize, initial: Vec<handlers::HandlerHost>) -> Arc<Self> {
        let cap = capacity.max(initial.len()).max(1);
        let (tx, rx) = crossbeam_channel::bounded(cap);
        for host in initial {
            if let Err(full) = tx.try_send(host) {
                crate::reaper::reap(full.into_inner());
            }
        }
        Arc::new(Self { epoch, tx, rx })
    }

    fn drain(&self) -> Vec<handlers::HandlerHost> {
        let mut drained = Vec::new();
        while let Ok(host) = self.rx.try_recv() {
            drained.push(host);
        }
        drained
    }
}

/// Acquires a read guard matching [`service::lock`]'s poison-panic contract.
fn read_lock<T>(lock: &std::sync::RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(|_| panic!("a lock is poisoned"))
}

/// Acquires a write guard matching [`service::lock`]'s poison-panic contract.
fn write_lock<T>(lock: &std::sync::RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(|_| panic!("a lock is poisoned"))
}

/// Pool of engine-hosted wasm protocol `HandlerHost` instances, split into:
/// - a pooled set for concurrent inference `HandleBytes` / `FormatEvents` calls,
/// - a pooled set for `/admin/query` statements, and
/// - a dedicated `admin` slot for `/metrics` and the other `/admin*` routes, so observability
///   traffic never serializes or stalls token streaming, nor waits behind a statement.
///
/// A deployment handler that faulted in one instance is disabled in every instance of the same
/// deployment module: the pool keeps each disabled key with the module it faulted in
/// (`disabled`), learns them as each instance comes back, and disables them in every instance of
/// that module it hands out, idle or built on demand, until the next program's instances replace
/// the pool. The module, not the pool's epoch alone, decides: an instance of the program an
/// update replaced may still come back (or be built for a request accepted before the update)
/// after the update, and its faults are not the new program's.
/// Cached protocol metadata compiled from the current program epoch's `Handler::declare()`
/// declarations so hot-path lane selection (`QueryPool`) and `EngineInfo::host_responses` reads
/// require zero locks or extra Wasm calls.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HandlerMetadata {
    host_responses: hlse::handler::HostResponses,
    query_paths: std::collections::BTreeSet<String>,
}

impl HandlerMetadata {
    fn from_host(host: &handlers::HandlerHost) -> Self {
        Self {
            host_responses: host.host_responses().clone(),
            query_paths: host.query_paths().clone(),
        }
    }
}

#[derive(Clone)]
struct InstalledModules {
    builtins: registry::Module,
    deployment: Option<registry::Module>,
}

impl InstalledModules {
    fn from_host(host: &handlers::HandlerHost) -> Self {
        Self {
            builtins: host.builtins().clone(),
            deployment: host.deployment().cloned(),
        }
    }

    fn matches(&self, builtins: &registry::Module, deployment: Option<&registry::Module>) -> bool {
        self.builtins.same_bytes(builtins)
            && match (&self.deployment, deployment) {
                (Some(a), Some(b)) => a.same_bytes(b),
                (None, None) => true,
                _ => false,
            }
    }

    fn matches_host(&self, host: &handlers::HandlerHost) -> bool {
        self.matches(host.builtins(), host.deployment())
    }
}

#[derive(Default)]
struct EpochState {
    /// Active epoch's installed `(builtins, deployment)` modules recorded by
    /// [`HandlerPool::install`] (`None` before the first install or after [`HandlerPool::reset`]).
    installed: Option<InstalledModules>,
    /// Each key whose deployment handler faulted in an instance of the current epoch, with the
    /// deployment module of that instance.
    disabled: Vec<(registry::Module, String)>,
}

pub(in crate::process) struct HandlerPool {
    work_threads: usize,
    query_threads: usize,
    pool: std::sync::RwLock<Arc<PoolSlot>>,
    queries: std::sync::RwLock<Arc<PoolSlot>>,
    admin: std::sync::Mutex<Option<(u64, handlers::HandlerHost)>>,
    epoch: AtomicU64,
    /// Cached protocol declarations of the active program epoch.
    metadata: arc_swap::ArcSwapOption<HandlerMetadata>,
    /// Monotonic version incremented whenever [`Self::metadata`] changes (on initial build,
    /// program `install`/`reset`, or `learn_disabled` fallback) so `EpochLoop` pushes refreshed
    /// `HostResponses` to connected daemons with a single relaxed check.
    metadata_version: AtomicU64,
    /// Fast-path guard avoiding any lock acquisition in `disable_faulted` when no handler has
    /// faulted in the current program epoch.
    has_disabled: AtomicBool,
    /// Active epoch's installed module identity and fault-disabled deployment handler keys.
    state: std::sync::Mutex<EpochState>,
    store: Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
    probing: std::sync::RwLock<Option<Arc<crate::probes::Probing>>>,
}

impl HandlerPool {
    #[cfg(test)]
    pub(in crate::process) fn new(
        store: Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> Self {
        let (work_threads, query_threads) =
            super::control::jobs::pool_thread_counts(&proto::config::WorkerConfig::default(), 1);
        Self::with_threads(store, egress, work_threads, query_threads)
    }

    pub(in crate::process) fn with_threads(
        store: Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
        work_threads: usize,
        query_threads: usize,
    ) -> Self {
        let work_threads = work_threads.max(1);
        let query_threads = query_threads.max(1);
        Self {
            work_threads,
            query_threads,
            pool: std::sync::RwLock::new(PoolSlot::new(0, work_threads, Vec::new())),
            queries: std::sync::RwLock::new(PoolSlot::new(0, query_threads, Vec::new())),
            admin: std::sync::Mutex::new(None),
            epoch: AtomicU64::new(0),
            metadata: arc_swap::ArcSwapOption::empty(),
            metadata_version: AtomicU64::new(0),
            has_disabled: AtomicBool::new(false),
            state: std::sync::Mutex::new(EpochState::default()),
            store,
            egress,
            probing: std::sync::RwLock::new(None),
        }
    }

    pub(in crate::process) fn set_probing(&self, probing: Option<Arc<crate::probes::Probing>>) {
        *write_lock(&self.probing) = probing;
        self.reset();
    }

    fn probing(&self) -> Option<Arc<crate::probes::Probing>> {
        read_lock(&self.probing).clone()
    }

    /// Invalidates all cached handler instances (inference, query, and admin) after a package or
    /// generation change, reaping every replaced Wasm instance asynchronously outside pool locks
    /// queries, and admin instances consistently.
    pub(in crate::process) fn reset(&self) {
        self.replace_all(Vec::new());
    }

    /// Serves the next calls with `hosts`, instances of a program's modules prepared beside
    /// serving, in place of every cached instance across inference, `/admin/query`, and admin
    /// slots: a host checked out before is dropped asynchronously when it returns
    /// ([`PooledHandler`]). All replaced instances are reaped asynchronously outside locks
    /// (`crate::reaper`).
    pub(in crate::process) fn install(&self, hosts: Vec<handlers::HandlerHost>) {
        self.replace_all(hosts);
    }

    fn publish_metadata_locked(&self, _state: &EpochState, next: Option<HandlerMetadata>) {
        let current = self.metadata.load();
        if current.as_deref() != next.as_ref() {
            self.metadata.store(next.map(Arc::new));
            self.metadata_version.fetch_add(1, Ordering::Release);
        }
    }

    fn replace_all(&self, hosts: Vec<handlers::HandlerHost>) {
        let next_epoch = {
            let mut state = service::lock(&self.state);
            state.disabled.clear();
            state.installed = hosts.first().map(InstalledModules::from_host);
            self.has_disabled.store(false, Ordering::Release);
            let next_epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
            let next_meta = hosts.first().map(HandlerMetadata::from_host);
            self.publish_metadata_locked(&state, next_meta);
            next_epoch
        };
        let next_pool = PoolSlot::new(next_epoch, self.work_threads, hosts);
        let next_queries = PoolSlot::new(next_epoch, self.query_threads, Vec::new());

        let old_pool = std::mem::replace(&mut *write_lock(&self.pool), next_pool);
        let old_queries = std::mem::replace(&mut *write_lock(&self.queries), next_queries);
        let replaced_admin = {
            let mut admin = service::lock(&self.admin);
            if admin
                .as_ref()
                .is_some_and(|(cached_epoch, _)| *cached_epoch < next_epoch)
            {
                admin.take()
            } else {
                None
            }
        };

        let replaced_pool = old_pool.drain();
        let replaced_queries = old_queries.drain();
        crate::reaper::reap((
            replaced_pool,
            replaced_queries,
            replaced_admin,
            old_pool,
            old_queries,
        ));
    }

    /// Disables in `host` every deployment handler that faulted in another instance of its
    /// deployment module.
    fn disable_faulted(&self, host: &mut handlers::HandlerHost) {
        if !self.has_disabled.load(Ordering::Acquire) {
            return;
        }
        let Some(module) = host.deployment().cloned() else {
            return;
        };
        let keys: Vec<String> = service::lock(&self.state)
            .disabled
            .iter()
            .filter(|(faulted, _)| faulted.same_bytes(&module))
            .map(|(_, key)| key.clone())
            .collect();
        for key in keys {
            host.disable(&key);
        }
    }

    /// Learns the deployment handlers `host`, checked out in `epoch`, disabled: an instance
    /// checked out before the current program's instances replaced the pool (or built for a
    /// superseded pre-swap module) teaches nothing.
    fn learn_disabled(&self, epoch: u64, host: &mut handlers::HandlerHost) {
        if host.disabled().next().is_none() {
            return;
        }
        let Some(module) = host.deployment().cloned() else {
            return;
        };
        let mut state = service::lock(&self.state);
        if self.epoch.load(Ordering::Acquire) != epoch
            || state
                .installed
                .as_ref()
                .is_some_and(|installed| !installed.matches_host(host))
        {
            return;
        }
        let mut learned_new = false;
        let faulted_keys: Vec<String> = host.disabled().map(str::to_owned).collect();
        for key in faulted_keys {
            let known = state
                .disabled
                .iter()
                .any(|(faulted, known)| known == &key && faulted.same_bytes(&module));
            if !known {
                state.disabled.push((module.clone(), key));
                self.has_disabled.store(true, Ordering::Release);
                learned_new = true;
            }
        }
        if learned_new {
            // Apply all already-known disabled keys of this module onto `host` before taking its
            // metadata snapshot so concurrent faults on distinct keys never resurrect each other.
            for (faulted, key) in &state.disabled {
                if faulted.same_bytes(&module) {
                    host.disable(key);
                }
            }
            self.publish_metadata_locked(&state, Some(HandlerMetadata::from_host(host)));
        }
    }

    /// Monotonic version of the cached protocol declarations ([`Self::metadata`]).
    pub(in crate::process) fn metadata_version(&self) -> u64 {
        self.metadata_version.load(Ordering::Acquire)
    }

    /// The instances idle in the pool: how many calls ran at once lately, which a program
    /// update prepares as many instances for.
    pub(in crate::process) fn idle(&self) -> usize {
        read_lock(&self.pool).rx.len()
    }

    /// Builds a fresh `HandlerHost` from `(built, module)` and returns `(host, cacheable)`.
    ///
    /// `cacheable` is `true` only when `self.epoch` still equals `epoch` AND `(built, module)`
    /// matches the active epoch's installed program identity (if any). An in-flight pre-swap
    /// request that targets superseded modules receives `cacheable == false` so it never touches
    /// `self.metadata`, never enters `self.admin` / `PoolSlot`, and never teaches `self.state`.
    fn build_from_modules(
        &self,
        epoch: u64,
        built: &registry::Module,
        module: Option<&registry::Module>,
        context: handlers::HandlerContext,
    ) -> Result<(handlers::HandlerHost, bool)> {
        let mut host = handlers::HandlerHost::with_observability(
            built,
            module,
            "/",
            context,
            Arc::clone(&self.store),
            Arc::clone(&self.egress),
            self.probing(),
        )
        .map_err(|err| anyhow::anyhow!("{err}"))?;
        let state = service::lock(&self.state);
        let cacheable = self.epoch.load(Ordering::Acquire) == epoch
            && state
                .installed
                .as_ref()
                .is_none_or(|installed| installed.matches(built, module));
        if cacheable {
            if self.has_disabled.load(Ordering::Acquire)
                && let Some(dep) = host.deployment().cloned()
            {
                for (faulted, key) in &state.disabled {
                    if faulted.same_bytes(&dep) {
                        host.disable(key);
                    }
                }
            }
            self.publish_metadata_locked(&state, Some(HandlerMetadata::from_host(&host)));
        }
        Ok((host, cacheable))
    }

    /// Returns cached protocol declarations for the active program epoch, warming one pooled
    /// [`handlers::HandlerHost`] if declarations have not yet been queried.
    fn ensure_metadata(
        &self,
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
    ) -> Option<Arc<HandlerMetadata>> {
        if let Some(meta) = self.metadata.load_full() {
            return Some(meta);
        }
        if let Ok(_warmed) = self.checkout(builtins, package, handlers::HandlerContext::default()) {
            return self.metadata.load_full();
        }
        None
    }

    /// JSON-encoded [`hlse::handler::HostResponses`] exported to the daemon in `EngineInfo`.
    pub(in crate::process) fn host_responses_bytes(
        &self,
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
    ) -> Vec<u8> {
        self.ensure_metadata(builtins, package)
            .and_then(|meta| serde_json::to_vec(&meta.host_responses).ok())
            .unwrap_or_default()
    }

    /// Whether `path` was declared with [`hlse::handler::ExecutionLane::QueryPool`].
    pub(in crate::process) fn is_query_path(
        &self,
        path: &str,
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
    ) -> bool {
        self.ensure_metadata(builtins, package)
            .is_some_and(|meta| meta.query_paths.contains(path))
    }

    /// Checks out a pooled inference `HandlerHost` (creating one on demand if none are idle).
    pub(in crate::process) fn checkout(
        &self,
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
        context: handlers::HandlerContext,
    ) -> Result<PooledHandler<'_>> {
        self.checkout_from(&self.pool, builtins, package, context)
    }

    /// Checks out a `HandlerHost` of the statements' pool (creating one on demand if none are
    /// idle).
    fn checkout_query(
        &self,
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
        context: handlers::HandlerContext,
    ) -> Result<PooledHandler<'_>> {
        self.checkout_from(&self.queries, builtins, package, context)
    }

    /// Checks out a `HandlerHost` from the lock-free `PoolSlot` behind `slot_lock`.
    fn checkout_from<'a>(
        &'a self,
        slot_lock: &std::sync::RwLock<Arc<PoolSlot>>,
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
        context: handlers::HandlerContext,
    ) -> Result<PooledHandler<'a>> {
        let slot = Arc::clone(&*read_lock(slot_lock));
        if let Ok(mut host) = slot.rx.try_recv() {
            host.set_context(context);
            self.disable_faulted(&mut host);
            return Ok(PooledHandler {
                pool: self,
                slot,
                cacheable: true,
                host: Some(host),
            });
        }
        let built = crate::package::module(builtins).map_err(|err| anyhow::anyhow!("{err}"))?;
        let module = package
            .map(crate::package::module)
            .transpose()
            .map_err(|err| anyhow::anyhow!("{err}"))?;
        self.checkout_from_slot_modules(slot, &built, module.as_ref(), context)
    }

    fn checkout_from_slot_modules<'a>(
        &'a self,
        slot: Arc<PoolSlot>,
        built: &registry::Module,
        module: Option<&registry::Module>,
        context: handlers::HandlerContext,
    ) -> Result<PooledHandler<'a>> {
        let (mut host, cacheable) = match slot.rx.try_recv() {
            Ok(host) => {
                host.set_context(context);
                (host, true)
            }
            Err(_) => self.build_from_modules(slot.epoch, built, module, context)?,
        };
        if cacheable {
            self.disable_faulted(&mut host);
        }
        Ok(PooledHandler {
            pool: self,
            slot,
            cacheable,
            host: Some(host),
        })
    }

    /// Runs `f` on the dedicated observability/admin `HandlerHost` without contending on the
    /// inference pool.
    fn with_admin<T>(
        &self,
        builtins: &proto::config::Package,
        package: Option<&proto::config::Package>,
        context: handlers::HandlerContext,
        f: impl FnOnce(&mut handlers::HandlerHost) -> std::result::Result<T, registry::Error>,
    ) -> Result<T> {
        let built = crate::package::module(builtins).map_err(|err| anyhow::anyhow!("{err}"))?;
        let module = package
            .map(crate::package::module)
            .transpose()
            .map_err(|err| anyhow::anyhow!("{err}"))?;
        self.with_admin_modules(&built, module.as_ref(), context, f)
    }

    fn with_admin_modules<T>(
        &self,
        built: &registry::Module,
        module: Option<&registry::Module>,
        context: handlers::HandlerContext,
        f: impl FnOnce(&mut handlers::HandlerHost) -> std::result::Result<T, registry::Error>,
    ) -> Result<T> {
        let mut guard = service::lock(&self.admin);
        let current_epoch = self.epoch.load(Ordering::Acquire);
        // Discard any cached admin instance from an older epoch immediately so a concurrent
        // `replace_all` blocked on `self.admin` can never let a stale instance masquerade as
        // `current_epoch` and overwrite the new epoch's metadata.
        if guard
            .as_ref()
            .is_some_and(|(cached_epoch, _)| *cached_epoch != current_epoch)
            && let Some((_, stale)) = guard.take()
        {
            crate::reaper::reap(stale);
        }
        let (host_epoch, host) = match guard.as_mut() {
            Some((cached_epoch, host)) => {
                host.set_context(context);
                (*cached_epoch, host)
            }
            None => {
                let (mut fresh, cacheable) =
                    self.build_from_modules(current_epoch, built, module, context)?;
                if !cacheable || self.epoch.load(Ordering::Acquire) != current_epoch {
                    // In-flight pre-swap request targeting superseded modules (or epoch advanced
                    // during instantiation): serve ephemerally without storing into `self.admin`,
                    // mutating `self.metadata`, or learning faults into the new epoch.
                    drop(guard);
                    let result = f(&mut fresh);
                    crate::reaper::reap(fresh);
                    return result.map_err(|err| anyhow::anyhow!("{err}"));
                }
                let (cached_epoch, host) = guard.insert((current_epoch, fresh));
                (*cached_epoch, host)
            }
        };
        self.disable_faulted(host);
        let result = f(host);
        self.learn_disabled(host_epoch, host);
        let ended = host.deployment_ended();
        match result {
            Ok(value) => {
                if ended && let Some((_, faulted)) = guard.take() {
                    crate::reaper::reap(faulted);
                }
                Ok(value)
            }
            Err(err) => {
                if (ended || matches!(err, registry::Error::Fault(_) | registry::Error::Ended(_)))
                    && let Some((_, faulted)) = guard.take()
                {
                    crate::reaper::reap(faulted);
                }
                Err(anyhow::anyhow!("{err}"))
            }
        }
    }
}

/// RAII checkout guard returning a healthy `HandlerHost` to [`HandlerPool`] on drop unless
/// discarded after a wasm fault or invalidated by a generation change.
pub(in crate::process) struct PooledHandler<'a> {
    pool: &'a HandlerPool,
    /// The lock-free slot this host was checked out from.
    slot: Arc<PoolSlot>,
    /// Whether this host belongs to `slot`'s installed program epoch and may be returned to `slot`
    /// and teach `pool.state.disabled` on drop (`false` for an in-flight pre-swap request built on
    /// demand with superseded modules).
    cacheable: bool,
    host: Option<handlers::HandlerHost>,
}

impl PooledHandler<'_> {
    /// The host checked out. It is present from the checkout until the guard is dropped.
    ///
    /// # Errors
    ///
    /// A guard whose host was already given back.
    pub(in crate::process) fn get_mut(&mut self) -> Result<&mut handlers::HandlerHost> {
        self.host
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("the pooled handler host was already given back"))
    }

    /// Drops the instance asynchronously after a fault its fallback did not answer; the handlers
    /// it disabled stay disabled in the others.
    fn discard(&mut self) {
        if let Some(mut host) = self.host.take() {
            if self.cacheable {
                self.pool.learn_disabled(self.slot.epoch, &mut host);
            }
            crate::reaper::reap(host);
        }
    }
}

impl Drop for PooledHandler<'_> {
    fn drop(&mut self) {
        let Some(mut host) = self.host.take() else {
            return;
        };
        if !self.cacheable {
            crate::reaper::reap(host);
            return;
        }
        self.pool.learn_disabled(self.slot.epoch, &mut host);
        if host.deployment_ended() || self.pool.epoch.load(Ordering::Acquire) != self.slot.epoch {
            crate::reaper::reap(host);
            return;
        }
        if let Err(full) = self.slot.tx.try_send(host) {
            crate::reaper::reap(full.into_inner());
            return;
        }
        // If `replace_all` advanced the epoch concurrently with `try_send`, drain the stale slot
        // and hand its hosts to the asynchronous reaper so no serving thread synchronously drops
        // Wasmtime stores.
        if self.pool.epoch.load(Ordering::Acquire) != self.slot.epoch {
            let stale = self.slot.drain();
            if !stale.is_empty() {
                crate::reaper::reap(stale);
            }
        }
    }
}

/// What the daemon is handed for the subscription `request`, which the handler at `key` accepted
/// from the connection's first `consumed` bytes: the subscription's head, which the daemon writes
/// at once, and the subscription it notifies of each batch of events (`Notify`).
fn subscribed(
    consumed: usize,
    key: String,
    request: hlse::request::Request,
    request_id: Option<String>,
) -> Result<wire::HandledBytes> {
    let consumed = u64::try_from(consumed).unwrap_or(u64::MAX);
    let Some(hlse::request::Action::Subscribe { head, after, kinds }) = request.action() else {
        bail!("a subscription's request asks no subscription");
    };
    let (after, kinds) = (*after, kinds.clone());
    let head = handlers::with_request_id(head.clone(), request_id.as_deref());

    // The head is written once, now: the notifications carry the request without it.
    let session = handlers::Subscription {
        key,
        request: request.accepted(),
        request_id,
    };
    let session = service::msgpack::encode(&session)
        .map_err(|err| anyhow::anyhow!("encoding a subscription: {err}"))?;
    Ok(wire::HandledBytes {
        need_more: false,
        need_bytes: 0,
        consumed,
        response: head,
        close_after: false,
        compute: None,
        subscription: Some(wire::Subscription {
            session,
            after,
            kinds,
        }),
        job: None,
    })
}

/// The operation on the leader daemon's job records `request` asks for: the record, the listing,
/// the cancellation or the media of a background request. `None` for a request that computes, a
/// background video request included, whose lowering creates its job.
pub(in crate::process) fn job_operation(
    request: &hlse::request::Request,
) -> Option<wire::job_request::Kind> {
    use hlse::request::Action;
    use wire::job_request::Kind;

    match request.action()? {
        Action::Retrieve(id) => Some(Kind::Retrieve(id.clone())),
        Action::List => Some(Kind::List(wire::JobList {})),
        Action::Cancel(id) => Some(Kind::Cancel(id.clone())),
        Action::Content(id) => Some(Kind::Content(id.clone())),
        _ => None,
    }
}

/// The handler's view of the job record `record` (`hlse::handler::Job`).
fn job_of(record: wire::JobRecord) -> hlse::handler::Job {
    use hlse::handler::JobStatus;

    let status = match wire::JobStatus::try_from(record.status) {
        Ok(wire::JobStatus::Queued) | Err(_) => JobStatus::Queued,
        Ok(wire::JobStatus::InProgress) => JobStatus::InProgress,
        Ok(wire::JobStatus::Completed) => JobStatus::Completed,
        Ok(wire::JobStatus::Failed) => JobStatus::Failed,
    };
    hlse::handler::Job {
        id: record.id,
        model: record.model,
        created_at: record.created_at,
        completed_at: record.completed_at,
        expires_at: record.expires_at,
        seconds: record.seconds,
        num_frames: record.num_frames,
        fps: record.fps,
        size: record.size,
        status,
        phase: record.phase,
        completed_steps: record.completed_steps,
        total_steps: record.total_steps,
        inference_time_s: record.inference_time_s,
        stage_durations: (!record.stage_durations.is_empty())
            .then(|| record.stage_durations.into_iter().collect()),
        error: record.error.map(failure_of),
    }
}

/// The handler's view of a job's failure (`hlse::handler::Failure`).
fn failure_of(failure: wire::JobFailure) -> hlse::handler::Failure {
    hlse::handler::Failure {
        status: u16::try_from(failure.status).unwrap_or(500),
        code: failure.code,
        message: failure.message,
        param: failure.param,
    }
}

/// The outputs a handler responds to an operation on the job records with (`FormatJob`): the
/// refusal alone when the daemon refused it; otherwise each record it concerns, then the media
/// whose bytes the daemon writes after the handler's.
pub(in crate::process) fn job_outputs(format: wire::FormatJob) -> Vec<hlse::handler::Output> {
    use hlse::handler::Output;

    if let Some(failure) = format.failure {
        return vec![Output::Failed(failure_of(failure))];
    }
    let mut outputs: Vec<Output> = format
        .jobs
        .into_iter()
        .map(|record| Output::Job(Box::new(job_of(record))))
        .collect();
    if let Some(media) = format.media {
        outputs.push(Output::Media {
            content_type: media.content_type,
            length: media.length,
        });
    }
    outputs
}

/// The response of a synchronous video request to its events (`FormatEvents` of a
/// [`handlers::VideoSession`]): its job's record, advanced by the events (its phase, steps and
/// durations as its progress reports state them, `wire::JobRecord::progress`, completed once it
/// finished), then the video its `Artifact` carries, whose bytes the daemon writes after the
/// handler's; or the request's failure.
///
/// # Errors
///
/// An event that does not decode, or a handler that cannot be checked out or that fails.
fn format_video(
    handlers: &HandlerPool,
    (builtins, package): (&proto::config::Package, Option<&proto::config::Package>),
    session: handlers::VideoSession,
    events: Vec<wire::TimedEvent>,
) -> Result<Option<wire::operated::Reports>> {
    use hlse::handler::{Failure, Output};
    use proto::request::{Event, FinishReason, RejectionKind};

    let handlers::VideoSession {
        video,
        model,
        seconds,
        num_frames,
        fps,
        size,
        total_steps,
    } = session;
    let mut record = wire::JobRecord {
        model,
        seconds,
        num_frames,
        fps,
        size,
        total_steps,
        ..wire::JobRecord::default()
    };
    let mut media = None;
    let mut failure = None;
    for timed in events {
        let Some(event) = timed.event else {
            continue;
        };
        // The artifact's bytes stay the daemon's, which it writes after the response: the event
        // states their media type and length.
        if let Some(wire::event::Kind::Artifact(artifact)) = &event.kind {
            media = Some(Output::Media {
                content_type: artifact.content_type.clone(),
                length: artifact.bytes,
            });
            continue;
        }
        let (_, event) = Event::from_wire(event, None)
            .map_err(|err| anyhow::anyhow!("decoding a video request's event: {err}"))?;
        match event {
            Event::MediaProgress {
                phase,
                completed_steps,
                elapsed,
            } => {
                record.progress(phase, completed_steps, elapsed);
                record.status = wire::JobStatus::InProgress as i32;
            }
            Event::Finished {
                reason: FinishReason::Completed,
                ..
            } => {
                record.status = wire::JobStatus::Completed as i32;
                record.completed_steps = record.total_steps;
            }
            Event::Rejected { kind, message } => {
                let (status, code) = match kind {
                    RejectionKind::Invalid => (400, "invalid_request_error"),
                    _ => (503, "server_error"),
                };
                failure.get_or_insert(Failure {
                    status,
                    code: code.to_owned(),
                    message,
                    param: None,
                });
            }
            Event::Error { message } => {
                failure.get_or_insert(Failure {
                    status: 500,
                    code: "server_error".to_owned(),
                    message,
                    param: None,
                });
            }
            Event::Finished { reason, .. } => {
                failure.get_or_insert(Failure {
                    status: 500,
                    code: "server_error".to_owned(),
                    message: format!("the video request ended with {reason:?} and no video"),
                    param: None,
                });
            }
            _ => {}
        }
    }
    let failed = failure.is_some() || media.is_none();
    let outputs = match (failure, media) {
        (Some(failure), _) => vec![Output::Failed(failure)],
        (None, Some(media)) => vec![Output::Job(Box::new(job_of(record))), media],
        (None, None) => vec![Output::Failed(Failure {
            status: 500,
            code: "server_error".to_owned(),
            message: "the video request ended with no video".to_owned(),
            param: None,
        })],
    };

    let mut pooled = handlers.checkout(builtins, package, handlers::HandlerContext::default())?;
    let response = pooled
        .get_mut()?
        .respond(&video.key, &video.request, &outputs)
        .map_err(|err| anyhow::anyhow!("{err}"))?;
    Ok(Some(wire::operated::Reports::FormattedEvents(
        wire::FormattedEvents {
            session: Vec::new(),
            response: handlers::with_request_id(response.bytes, video.request_id.as_deref()),
            finished: true,
            failed,
            samples: Vec::new(),
        },
    )))
}

impl EpochLoop {
    /// `HandleBytes`: runs raw connection bytes from the daemon's shared-memory buffer through
    /// the engine-hosted wasm `Handler` (`hlse-builtins` + optional deployment module), lowers
    /// compute requests via `ChatEngine`, routes them through the deployment's wasm `Schedule`,
    /// and returns either an immediate wire reply or a [`wire::ComputeTask`] for `Leader::submit`.
    pub(in crate::process) fn handle_bytes(&mut self, front: usize, req: wire::HandleBytes) {
        let handlers = Arc::clone(&self.services.handlers);
        let router_core = service::lock(&self.services.router).core();
        let (builtins, package) = (
            Arc::clone(&self.generations.options.builtins),
            self.generations.options.package.clone(),
        );
        // The generation whose processor renders the request's prompt and parses its
        // completion to its end.
        let modules = crate::package::processor::Modules::of(&builtins, package.as_deref());
        let chat = Arc::clone(&self.services.chat);
        let limits = self
            .engine
            .as_ref()
            .map(|e| e.schedulers.bounds.limits.clone());
        let fallback_max_logprobs = self.generations.options.max_logprobs;
        let engine_config = Arc::new(self.launch.engine_config.clone());
        let probes = Arc::clone(&self.requests.next_request);
        let arrived_at = registry::clock::now();
        // The trace id the daemon gave the request the bytes may complete: every stage of its
        // handling here names it, and so does every request it lowers to (0: none is recorded).
        let trace = req.trace;

        // An admin request, or a `/metrics` request whose rows a daemon of an interface before
        // `proto::METRICS` handed with it, runs on the admin worker.
        let is_observability = req.is_admin || !req.stats_json.is_empty();
        // A statement handler declaring `ExecutionLane::QueryPool` executes in the statements'
        // pool, apart from the admin worker.
        let is_query = req.is_admin
            && handlers::request_target(&req.input).is_some_and(|path| {
                self.services.handlers.is_query_path(
                    path,
                    &self.launch.engine_config.builtins,
                    self.launch.engine_config.package.as_deref(),
                )
            });
        // The id the command's response names: the `HandleBytes`' own until its handler fetches,
        // then that of the `FetchResponse` that answered the handler's last fetch.
        let reply_to = Arc::new(AtomicU64::new(req.id));
        #[expect(
            clippy::type_complexity,
            reason = "the callable `HandlerContext::fetch` holds"
        )]
        let fetch: Option<
            Arc<dyn Fn(&str, u32, &[String]) -> std::result::Result<Vec<u8>, String> + Send + Sync>,
        > = {
            let fetches = Arc::clone(&self.links.fetches);
            let control = self.jobs.control();
            let reply_to = Arc::clone(&reply_to);
            Some(Arc::new(
                move |table: &str, cursor: u32, names: &[String]| {
                    let report = wire::operated::Reports::Fetch(wire::Fetch {
                        cursor,
                        names: names.to_vec(),
                        table: table.to_owned(),
                    });
                    match ask_daemon_fetch(&fetches, &control, &reply_to, front, report) {
                        Ok(IngressAnswer::Rows(response)) => {
                            reply_to.store(response.id, Ordering::Release);
                            if response.error.is_empty() {
                                Ok(response.rows)
                            } else {
                                Err(response.error)
                            }
                        }
                        Ok(IngressAnswer::Media(fetched, _)) => {
                            reply_to.store(fetched.id, Ordering::Release);
                            Err("the daemon answered a fetch with media".to_owned())
                        }
                        Err(error) => Err(error),
                    }
                },
            ))
        };
        let resolve_media = {
            let fetches = Arc::clone(&self.links.fetches);
            let control = self.jobs.control();
            let reply_to = Arc::clone(&reply_to);
            move |remote: video::Remote| -> std::result::Result<Vec<Vec<u8>>, video::Unresolved> {
                let failed = |message: String| {
                    video::Unresolved::Failed(hlse::handler::Failure {
                        status: 500,
                        code: "server_error".to_owned(),
                        message,
                        param: None,
                    })
                };
                let report = wire::operated::Reports::FetchMedia(wire::FetchMedia {
                    urls: remote.urls,
                    inline_bytes: remote.inline_bytes,
                });
                let (fetched, media) =
                    match ask_daemon_fetch(&fetches, &control, &reply_to, front, report) {
                        Ok(IngressAnswer::Media(fetched, media)) => (fetched, media),
                        Ok(IngressAnswer::Rows(response)) => {
                            reply_to.store(response.id, Ordering::Release);
                            return Err(failed("the daemon answered media with rows".to_owned()));
                        }
                        Err(error) => return Err(failed(error)),
                    };
                reply_to.store(fetched.id, Ordering::Release);
                if !fetched.error.is_empty() {
                    return Err(video::Unresolved::Refused {
                        position: usize::try_from(fetched.refused).unwrap_or(usize::MAX),
                        message: fetched.error,
                    });
                }
                Ok(media.iter().map(|medium| medium.bytes().to_vec()).collect())
            }
        };
        let lane = if is_query {
            Lane::QueryPool
        } else if is_observability {
            Lane::AdminPool
        } else {
            Lane::WorkPool
        };
        self.dispatch(FnJob::new(
            lane,
            move |_| {
                let result = (|| -> Result<Option<wire::operated::Reports>> {
                    // The request is the pooled thread's while it handles it: a service its packages
                    // call meanwhile (the media a processor reads) records its stages under the
                    // request's id.
                    let _attached = service::span::attach(trace);
                    let capabilities = video::capabilities(
                        req.capabilities,
                        chat.media(),
                        &modules,
                        &engine_config,
                    );
                    let context = handlers::HandlerContext {
                        models: req.models,
                        capabilities,
                        stats_json: req.stats_json,
                        events_json: Vec::new(),
                        fetch,
                        generation_config: chat.generation_config().to_vec(),
                    };
                    // One route policy bounds request bodies: the daemon states the general limit,
                    // and a video submission takes the deployment's media allowance above it.
                    let max_request_body = usize::try_from(req.max_request_body).unwrap_or(0);
                    let policy = handlers::RequestPolicy {
                        is_admin: req.is_admin,
                        api_key: req.api_key,
                        max_request_body,
                        max_video_body: proto::config::video_body_bytes(
                            max_request_body,
                            &engine_config.media,
                        ),
                        max_request_head: usize::try_from(req.max_request_head).unwrap_or(0),
                        max_request_id: usize::try_from(req.max_request_id).unwrap_or(usize::MAX),
                        request_id_headers: req.request_id_headers,
                    };
                    let mut pooled_host: Option<PooledHandler<'_>> = None;
                    let parsing = service::span::now();
                    let accepted = if is_observability && !is_query {
                        handlers.with_admin(&builtins, package.as_deref(), context, |host| {
                            host.accept_with(&req.input, &policy)
                        })?
                    } else {
                        let mut pooled = if is_query {
                            handlers.checkout_query(&builtins, package.as_deref(), context)?
                        } else {
                            handlers.checkout(&builtins, package.as_deref(), context)?
                        };
                        match pooled.get_mut()?.accept_with(&req.input, &policy) {
                            Ok(frame) => {
                                pooled_host = Some(pooled);
                                frame
                            }
                            Err(err) => {
                                if matches!(
                                    err,
                                    registry::Error::Fault(_) | registry::Error::Ended(_)
                                ) {
                                    pooled.discard();
                                }
                                return Err(anyhow::anyhow!("{err}"));
                            }
                        }
                    };
                    // The handler framed and parsed a request: bytes that complete none parse nothing.
                    if trace != 0 && !matches!(accepted, handlers::AcceptedFrame::NeedMore) {
                        service::span::interval(
                            service::span::Stage::Parse,
                            trace,
                            parsing,
                            service::span::now(),
                        );
                    }
                    let handled = match accepted {
                        handlers::AcceptedFrame::NeedMore => wire::HandledBytes {
                            need_more: true,
                            need_bytes: u64::try_from(handlers::low_water_mark(&req.input))
                                .unwrap_or(u64::MAX),
                            consumed: 0,
                            response: Vec::new(),
                            close_after: false,
                            compute: None,
                            subscription: None,
                            job: None,
                        },
                        handlers::AcceptedFrame::Reply { consumed, bytes } => wire::HandledBytes {
                            need_more: false,
                            need_bytes: 0,
                            consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                            response: bytes,
                            close_after: false,
                            compute: None,
                            subscription: None,
                            job: None,
                        },
                        handlers::AcceptedFrame::Close { consumed, bytes } => wire::HandledBytes {
                            need_more: false,
                            need_bytes: 0,
                            consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                            response: bytes,
                            close_after: true,
                            compute: None,
                            subscription: None,
                            job: None,
                        },
                        handlers::AcceptedFrame::Compute {
                            consumed,
                            key,
                            request,
                            request_id,
                        } => {
                            let mut pooled = match pooled_host.take() {
                                Some(pooled) => pooled,
                                None => handlers.checkout(
                                    &builtins,
                                    package.as_deref(),
                                    handlers::HandlerContext::default(),
                                )?,
                            };
                            let host = pooled.get_mut()?;
                            let respond_failed =
                                |host: &mut handlers::HandlerHost,
                                 key: &str,
                                 request: &hlse::request::Request,
                                 failure: hlse::handler::Failure|
                                 -> Result<wire::HandledBytes> {
                                    // A request answered elsewhere (`Request::reply_to`) that is refused
                                    // before computing is answered once, on its own connection, with no
                                    // head: its head would accept it.
                                    let response = if request.is_streamed()
                                        && request.replies_to().is_none()
                                    {
                                        let head = host
                                            .respond(key, request, &[])
                                            .map_err(|err| anyhow::anyhow!("{err}"))?;
                                        // The failure continues from what the head's call kept.
                                        let mut request = request.clone();
                                        request.keep(head.state);
                                        let mut wire = head.bytes;
                                        let body = host
                                            .respond(
                                                key,
                                                &request,
                                                &[hlse::handler::Output::Failed(failure)],
                                            )
                                            .map_err(|err| anyhow::anyhow!("{err}"))?
                                            .bytes;
                                        wire.extend_from_slice(&body);
                                        wire
                                    } else {
                                        host.respond(
                                            key,
                                            request,
                                            &[hlse::handler::Output::Failed(failure)],
                                        )
                                        .map_err(|err| anyhow::anyhow!("{err}"))?
                                        .bytes
                                    };
                                    Ok(wire::HandledBytes {
                                        need_more: false,
                                        need_bytes: 0,
                                        consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                                        response: handlers::with_request_id(
                                            response,
                                            request_id.as_deref(),
                                        ),
                                        close_after: false,
                                        compute: None,
                                        subscription: None,
                                        job: None,
                                    })
                                };
                            // An operation on a background request's record is the leader
                            // daemon's to serve: it holds the records.
                            if let Some(asked) = job_operation(&request) {
                                let session = handlers::Subscription {
                                    key,
                                    request: request.accepted(),
                                    request_id: request_id.clone(),
                                };
                                let session =
                                    service::msgpack::encode(&session).map_err(|err| {
                                        anyhow::anyhow!("encoding a job session: {err}")
                                    })?;
                                return Ok(Some(wire::operated::Reports::HandledBytes(
                                    wire::HandledBytes {
                                        need_more: false,
                                        need_bytes: 0,
                                        consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                                        response: Vec::new(),
                                        close_after: false,
                                        compute: None,
                                        subscription: None,
                                        job: Some(wire::JobRequest {
                                            session,
                                            kind: Some(asked),
                                        }),
                                    },
                                )));
                            }
                            // A video request lowers through its model's processor into one media
                            // request: a background one becomes a job of the leader daemon, which
                            // keeps its record; a synchronous one is computed as any request.
                            if let Some(hlse::request::Action::Video { content_type, body }) =
                                request.action()
                            {
                                let (processors, max_model_len) = chat.media();
                                let lowered = video::served(&engine_config, max_model_len)
                                    .map_err(|message| hlse::handler::Failure {
                                        status: 500,
                                        code: "server_error".to_owned(),
                                        message,
                                        param: None,
                                    })
                                    .and_then(|served| {
                                        // A request that states no seed draws one: the arrival
                                        // instant, apart from any other request's by its count.
                                        let parse = service::span::request(
                                            service::span::Stage::Parse,
                                            trace,
                                        );
                                        let parsed = video::parse(
                                            content_type,
                                            body,
                                            || {
                                                arrived_at.rotate_left(17)
                                                    ^ probes.fetch_add(1, Ordering::Relaxed)
                                            },
                                            &engine_config.media,
                                            resolve_media,
                                        )?;
                                        drop(parse);
                                        // The processor lowers the video's conditions: each medium
                                        // it reads and each image it resizes is a stage of the
                                        // request (`fetch`, `preprocess`; `crate::package::media`).
                                        video::lower(processors, &modules, parsed, &served, None)
                                    });
                                let mut lowered = match lowered {
                                    Ok(lowered) => lowered,
                                    Err(failure) => {
                                        return Ok(Some(wire::operated::Reports::HandledBytes(
                                            respond_failed(host, &key, &request, failure)?,
                                        )));
                                    }
                                };
                                lowered.request.trace = trace;
                                // The deployment's routing program places token requests by their
                                // prompts' cached prefixes; a media request names no slot, and the
                                // leader's route of it (`Route`) takes the scheduler of the fewest
                                // running requests.
                                let (prefill_slot, decode_slot) = (None, None);
                                let background = request.is_background();
                                let media = &lowered.request.media;
                                let record = wire::JobRecord {
                                    model: lowered.model.clone().unwrap_or_default(),
                                    seconds: format!(
                                        "{}",
                                        f64::from(media.frames) / f64::from(media.fps.max(1))
                                    ),
                                    num_frames: media.frames,
                                    fps: media.fps,
                                    size: format!("{}x{}", media.width, media.height),
                                    total_steps: lowered.request.total_steps(),
                                    ..wire::JobRecord::default()
                                };
                                // A video request answers where its handler named, as a token
                                // request does (`Request::reply_to`).
                                let reply_to = request.replies_to().map(|reply_to| wire::ReplyTo {
                                    address: reply_to.address.clone(),
                                    preamble: reply_to.preamble.clone(),
                                });
                                let subscription = handlers::Subscription {
                                    key,
                                    request: request.accepted(),
                                    request_id: request_id.clone(),
                                };
                                // A job's records are the daemon's; a synchronous request's response
                                // states its record's facts, which its session carries.
                                let session = if background {
                                    service::msgpack::encode(&subscription)
                                } else {
                                    service::msgpack::encode(&FormatSession::Video(Box::new(
                                        handlers::VideoSession {
                                            video: subscription,
                                            model: record.model.clone(),
                                            seconds: record.seconds.clone(),
                                            num_frames: record.num_frames,
                                            fps: record.fps,
                                            size: record.size.clone(),
                                            total_steps: record.total_steps,
                                        },
                                    )))
                                }
                                .map_err(|err| {
                                    anyhow::anyhow!("encoding a video session: {err}")
                                })?;
                                let task = wire::ComputeTask {
                                    request: proto::request::Request::from(lowered.request)
                                        .encode_wire(),
                                    session: session.clone(),
                                    streamed: false,
                                    return_logprobs: false,
                                    prefill_slot,
                                    decode_slot,
                                    choices: Vec::new(),
                                    reply_to,
                                    conditions: lowered.conditions,
                                };
                                let handled = if background {
                                    wire::HandledBytes {
                                        need_more: false,
                                        need_bytes: 0,
                                        consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                                        response: Vec::new(),
                                        close_after: false,
                                        compute: None,
                                        subscription: None,
                                        job: Some(wire::JobRequest {
                                            session,
                                            kind: Some(wire::job_request::Kind::Create(
                                                wire::JobCreate {
                                                    task: Some(task),
                                                    record: Some(record),
                                                },
                                            )),
                                        }),
                                    }
                                } else {
                                    wire::HandledBytes {
                                        need_more: false,
                                        need_bytes: 0,
                                        consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                                        response: Vec::new(),
                                        close_after: false,
                                        compute: Some(task),
                                        subscription: None,
                                        job: None,
                                    }
                                };
                                return Ok(Some(wire::operated::Reports::HandledBytes(handled)));
                            }
                            // A generation renders a conversation or tokenizes a text into each
                            // prompt's tokens, and computes each prompt once per sample; every
                            // choice lowers into a generation request of its own, which the rest of
                            // this path routes, submits and formats alike. The daemon's engine
                            // client names each request as it submits it.
                            let lowered = match request.action() {
                                Some(hlse::request::Action::Generate(generate)) => chat
                                    .lower_with_extras(
                                        &modules,
                                        generate,
                                        request.extras(),
                                        (RequestId(0), trace),
                                        (limits.as_ref(), fallback_max_logprobs),
                                    ),
                                _ => Err(hlse::handler::Failure {
                                    status: 501,
                                    code: "unsupported_action".to_owned(),
                                    message: "action is not supported on this engine".to_owned(),
                                    param: None,
                                }),
                            };
                            let mut choices = match lowered {
                                Ok(choices) => choices.into_iter(),
                                Err(failure) => {
                                    return Ok(Some(wire::operated::Reports::HandledBytes(
                                        respond_failed(host, &key, &request, failure)?,
                                    )));
                                }
                            };

                            let streamed = request.is_streamed();
                            let reply_to = request.replies_to().map(|reply_to| wire::ReplyTo {
                                address: reply_to.address.clone(),
                                preamble: reply_to.preamble.clone(),
                            });
                            // Strip the prompts immediately after lowering so neither the initial
                            // SSE head nor subsequent `FormatEvents` IPC calls copy or serialize
                            // large prompts through msgpack or wasm linear memory.
                            let mut request = request.accepted();
                            let initial = if streamed {
                                let head = host
                                    .respond(&key, &request, &[])
                                    .map_err(|err| anyhow::anyhow!("{err}"))?;
                                // Every choice's session holds what the head's call kept for the
                                // request's next call.
                                request.keep(head.state);
                                handlers::with_request_id(head.bytes, request_id.as_deref())
                            } else {
                                Vec::new()
                            };

                            // Each choice is routed across the serving replicas by the deployment's
                            // wasm `Schedule`, and its probe spans name a request of its own.
                            let slots: Vec<router::Slot> =
                                req.slots.iter().map(router::Slot::from).collect();
                            let mut return_logprobs = false;
                            let mut prepare = |lowered: chat::LoweredChatRequest| {
                                // The route the lowering proposes is asked once: a request it leaves
                                // unrouted waits at the leader, which counts its wait under the
                                // waiter number it gives it.
                                let route = router_core.route(
                                    &engine_config,
                                    (&builtins, package.as_deref()),
                                    &lowered.generation,
                                    &slots,
                                    None,
                                );
                                let (prefill_slot, decode_slot) = match route {
                                    Some((prefill, decode)) => {
                                        (u32::try_from(prefill).ok(), u32::try_from(decode).ok())
                                    }
                                    None => (None, None),
                                };
                                return_logprobs |= lowered.return_logprobs;
                                let session = chat::ChatFormatSession::new(
                                    key.clone(),
                                    request.clone(),
                                    &lowered,
                                    probes.fetch_add(1, Ordering::Relaxed),
                                    arrived_at,
                                );
                                let wire_request = proto::request::Request::Generation(Box::new(
                                    lowered.generation,
                                ))
                                .encode_wire();
                                let task = wire::ComputeChoice {
                                    request: wire_request,
                                    prefill_slot,
                                    decode_slot,
                                };
                                (session, task)
                            };
                            let first = choices.next().map(&mut prepare).ok_or_else(|| {
                                anyhow::anyhow!("a request lowered into no choice")
                            })?;
                            let (others, tasks): (Vec<_>, Vec<_>) = choices.map(prepare).unzip();

                            let (first, first_task) = first;
                            let mut session = chat::ChatFormatSession::response(first, others);
                            session.request_id = request_id.clone();
                            let encoded_session = service::msgpack::encode(&FormatSession::Chat(
                                Box::new(session),
                            ))
                            .map_err(|err| anyhow::anyhow!("encoding chat session: {err}"))?;
                            wire::HandledBytes {
                                need_more: false,
                                need_bytes: 0,
                                consumed: u64::try_from(consumed).unwrap_or(u64::MAX),
                                response: initial,
                                close_after: false,
                                compute: Some(wire::ComputeTask {
                                    request: first_task.request,
                                    session: encoded_session,
                                    streamed,
                                    return_logprobs,
                                    prefill_slot: first_task.prefill_slot,
                                    decode_slot: first_task.decode_slot,
                                    choices: tasks,
                                    reply_to,
                                    conditions: Vec::new(),
                                }),
                                subscription: None,
                                job: None,
                            }
                        }
                        handlers::AcceptedFrame::Subscribe {
                            consumed,
                            key,
                            request,
                            request_id,
                        } => subscribed(consumed, key, request, request_id)?,
                    };
                    Ok(Some(wire::operated::Reports::HandledBytes(handled)))
                })();
                let id = reply_to.load(Ordering::Acquire);
                (id, result)
            },
            move |(id, result), proc, _| proc.operated(front, id, result),
        ));
    }

    /// `FetchResponse`: resumes the handler that waits for the rows it fetched.
    pub(in crate::process) fn fetch_response(
        &mut self,
        front: usize,
        response: wire::FetchResponse,
    ) {
        let (id, correlation_id) = (response.id, response.correlation_id);
        self.answer(front, id, correlation_id, IngressAnswer::Rows(response));
    }

    /// `MediaFetched`: resumes the handler that waits for the media its request names by URL,
    /// `media` the media that came with the answer, in the order the handler named them.
    pub(in crate::process) fn media_fetched(
        &mut self,
        front: usize,
        fetched: wire::MediaFetched,
        media: Vec<Arc<proto::MappedMedia>>,
    ) {
        let (id, correlation_id) = (fetched.id, fetched.correlation_id);
        self.answer(
            front,
            id,
            correlation_id,
            IngressAnswer::Media(fetched, media),
        );
    }

    /// Hands `answer` (command `id`) to the handler that waits for the answer to the ask it
    /// reported as the response to command `correlation_id`.
    fn answer(&mut self, front: usize, id: u64, correlation_id: u64, answer: IngressAnswer) {
        let waiting = service::lock(&self.links.fetches).remove(&correlation_id);
        match waiting {
            Some((_, waiter)) => {
                let _ = waiter.send(answer);
            }
            None => tracing::warn!(
                front,
                id,
                correlation_id,
                "an answer to an ask that no handler waits for"
            ),
        }
    }

    /// `FormatEvents`: applies timestamped scheduler events to an opaque [`FormatSession`],
    /// runs `Handler::respond` probes synchronously, and formats outbound wire bytes through the
    /// engine-hosted wasm `HandlerHost`.
    pub(in crate::process) fn format_events(&mut self, front: usize, req: wire::FormatEvents) {
        let handlers = Arc::clone(&self.services.handlers);
        let (builtins, package) = (
            Arc::clone(&self.generations.options.builtins),
            self.generations.options.package.clone(),
        );
        let fallback_modules =
            crate::package::processor::Modules::of(&builtins, package.as_deref());
        let incompatible_predecessor = self.services.incompatible_predecessor.clone();
        let chat = Arc::clone(&self.services.chat);
        let probing = self
            .engine
            .as_ref()
            .and_then(|engine| engine.observability.probing.clone());

        self.dispatch(OperatedJob::new(Lane::WorkPool, front, req.id, move |_| {
            let mut session = match service::msgpack::decode::<FormatSession>(&req.session)
                .map_err(|err| anyhow::anyhow!("decoding format session: {err}"))?
            {
                FormatSession::Video(video) => {
                    return format_video(
                        &handlers,
                        (&builtins, package.as_deref()),
                        *video,
                        req.events.clone(),
                    );
                }
                FormatSession::Chat(chat_session) => *chat_session,
            };
            session.bind_modules(&fallback_modules, incompatible_predecessor.as_ref());
            let mut decoded = Vec::with_capacity(req.events.len());
            for timed in req.events {
                if let Some(ev) = timed.event {
                    let (_, event) = proto::request::Event::from_wire(ev, None)
                        .map_err(|err| anyhow::anyhow!("decoding scheduler event: {err}"))?;
                    decoded.push((timed.choice, timed.at_ns, event));
                }
            }
            let respond_fn = |key: &str,
                              request: &hlse::request::Request,
                              outputs: &[hlse::handler::Output]|
             -> std::result::Result<hlse::handler::Response, String> {
                // Check out a pooled `HandlerHost` so concurrent `FormatEvents` RPCs format
                // tokens in parallel and never contend with `/metrics` scrapes.
                let mut pooled = handlers
                    .checkout(
                        &builtins,
                        package.as_deref(),
                        handlers::HandlerContext::default(),
                    )
                    .map_err(|err| err.to_string())?;
                match pooled
                    .get_mut()
                    .map_err(|err| err.to_string())?
                    .respond_without_probe(key, request, outputs)
                {
                    Ok(resp) => Ok(resp),
                    Err(err) => {
                        if matches!(err, registry::Error::Fault(_) | registry::Error::Ended(_)) {
                            pooled.discard();
                        }
                        Err(err.to_string())
                    }
                }
            };
            let formatted = chat
                .format_events(
                    &mut session,
                    Some(&fallback_modules),
                    probing.as_deref(),
                    respond_fn,
                    decoded,
                )
                .map_err(|err| anyhow::anyhow!("{err}"))?;
            // A response that was not streamed writes its head now.
            let response =
                handlers::with_request_id(formatted.response, session.request_id.as_deref());
            let encoded_session = service::msgpack::encode(&FormatSession::Chat(Box::new(session)))
                .map_err(|err| anyhow::anyhow!("encoding chat session: {err}"))?;
            Ok(Some(wire::operated::Reports::FormattedEvents(
                wire::FormattedEvents {
                    session: encoded_session,
                    response,
                    finished: formatted.finished,
                    failed: formatted.failed,
                    samples: formatted.samples,
                },
            )))
        }));
    }

    /// `Route`: the leader's routing decision of a request whose route named no serving
    /// scheduler, lent to the deployment's `Schedule::pick` over the slots the leader states, as
    /// `HandleBytes` lends it for a request it lowers.
    pub(in crate::process) fn route(&mut self, front: usize, req: wire::Route) {
        let router_core = service::lock(&self.services.router).core();
        let (builtins, package) = (
            Arc::clone(&self.generations.options.builtins),
            self.generations.options.package.clone(),
        );
        let engine_config = Arc::new(self.launch.engine_config.clone());

        self.dispatch(OperatedJob::new(Lane::WorkPool, front, req.id, move |_| {
            let decoded = proto::request::Request::decode_wire(&req.request)
                .map_err(|err| anyhow::anyhow!("the routed request: {err}"))?;
            let slots: Vec<router::Slot> = req.slots.iter().map(router::Slot::from).collect();
            let held = req.held.and_then(|slot| usize::try_from(slot).ok());
            // The routing program places a token request by its prompt's cached prefix; a
            // media request reads no cached block, so it goes to the scheduler of the
            // fewest running requests, the first of them on a tie.
            let routed = match (&decoded, held) {
                (proto::request::Request::Generation(request), Some(current)) => router_core
                    .route_held(
                        &engine_config,
                        (&builtins, package.as_deref()),
                        request,
                        &slots,
                        current,
                    ),
                (proto::request::Request::Generation(request), None) => router_core.route(
                    &engine_config,
                    (&builtins, package.as_deref()),
                    request,
                    &slots,
                    Some(req.waiter),
                ),
                (proto::request::Request::Media(_), Some(current)) => {
                    (current < slots.len()).then_some((current, current))
                }
                (proto::request::Request::Media(_), None) => slots
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, slot)| slot.running)
                    .map(|(index, _)| (index, index)),
            };
            let index = |slot: usize| u32::try_from(slot).ok();
            Ok(Some(wire::operated::Reports::Routed(wire::Routed {
                prefill_slot: routed.and_then(|(prefill, _)| index(prefill)),
                decode_slot: routed.and_then(|(_, decode)| index(decode)),
            })))
        }));
    }

    /// `RouteBatch`: sequentially re-evaluates a batch of live held generation requests over
    /// `req.slots` in one `Schedule::pick` checkout, accumulating working slot loads across items.
    pub(in crate::process) fn route_batch(&mut self, front: usize, req: wire::RouteBatch) {
        let router_core = service::lock(&self.services.router).core();
        let (builtins, package) = (
            Arc::clone(&self.generations.options.builtins),
            self.generations.options.package.clone(),
        );
        let engine_config = Arc::new(self.launch.engine_config.clone());

        self.dispatch(OperatedJob::new(Lane::WorkPool, front, req.id, move |_| {
            let slots: Vec<router::Slot> = req.slots.iter().map(router::Slot::from).collect();
            let routed = router_core.route_held_batch(
                &engine_config,
                (&builtins, package.as_deref()),
                &slots,
                &req.items,
            );
            let results = routed
                .into_iter()
                .map(|decode| wire::RoutedSlot {
                    decode_slot: decode.and_then(|slot| u32::try_from(slot).ok()),
                })
                .collect();
            Ok(Some(wire::operated::Reports::RoutedBatch(
                wire::RoutedBatch { results },
            )))
        }));
    }

    /// `CacheSync`: applies leader-daemon cache mirror updates to this engine's router and, when
    /// `sync.reporting` is present, toggles per-step `CacheDelta` emission on every local
    /// scheduler.
    pub(in crate::process) fn apply_cache_sync(&mut self, sync: wire::CacheSync) {
        let router_core = service::lock(&self.services.router).core();
        router_core.apply_cache_sync(&sync);
        if let Some(enabled) = sync.reporting {
            self.cache_reporting = enabled;
            if let Some(engine) = self.engine.as_ref() {
                for scheduler in &engine.schedulers.threads {
                    let _ = scheduler
                        .inbox
                        .send(crate::scheduler::Message::SetCacheReporting(enabled));
                }
            }
        }
    }

    /// `FormatJob`: responds to an operation on the leader daemon's job records through the
    /// engine-hosted wasm `Handler` that accepted it, called once with the records and the media
    /// the daemon read, or with the daemon's refusal. The response finishes the request; the
    /// daemon writes the media's bytes after it.
    pub(in crate::process) fn format_job(&mut self, front: usize, req: wire::FormatJob) {
        let handlers = Arc::clone(&self.services.handlers);
        let (builtins, package) = (
            Arc::clone(&self.generations.options.builtins),
            self.generations.options.package.clone(),
        );

        self.dispatch(OperatedJob::new(Lane::WorkPool, front, req.id, move |_| {
            let handlers::Subscription {
                key,
                request,
                request_id,
            } = service::msgpack::decode(&req.session)
                .map_err(|err| anyhow::anyhow!("decoding a job session: {err}"))?;
            let failed = req.failure.is_some();
            let outputs = job_outputs(req);
            let mut pooled = handlers.checkout(
                &builtins,
                package.as_deref(),
                handlers::HandlerContext::default(),
            )?;
            let response = pooled
                .get_mut()?
                .respond(&key, &request, &outputs)
                .map_err(|err| anyhow::anyhow!("{err}"))?;
            Ok(Some(wire::operated::Reports::FormattedEvents(
                wire::FormattedEvents {
                    session: Vec::new(),
                    response: handlers::with_request_id(response.bytes, request_id.as_deref()),
                    finished: true,
                    failed,
                    samples: Vec::new(),
                },
            )))
        }));
    }

    /// `Notify`: responds to one batch of a subscription's events through the engine-hosted
    /// wasm `Handler` that accepted it, which reads the batch through the `Metrics`
    /// (`hlse::base::observation_events`), on the admin pool as the request's acceptance ran.
    /// The response's bytes are the batch's message (none when its rows are none), and it
    /// finishes the subscription when the handler ends the stream.
    pub(in crate::process) fn notify(&mut self, front: usize, req: wire::Notify) {
        let handlers = Arc::clone(&self.services.handlers);
        let (builtins, package) = (
            Arc::clone(&self.generations.options.builtins),
            self.generations.options.package.clone(),
        );
        let chat = Arc::clone(&self.services.chat);

        self.dispatch(OperatedJob::new(
            Lane::AdminPool,
            front,
            req.id,
            move |_| {
                let handlers::Subscription {
                    key,
                    mut request,
                    request_id,
                } = service::msgpack::decode(&req.session)
                    .map_err(|err| anyhow::anyhow!("decoding a subscription: {err}"))?;
                let context = handlers::HandlerContext {
                    events_json: req.events_json,
                    generation_config: chat.generation_config().to_vec(),
                    ..handlers::HandlerContext::default()
                };
                let response =
                    handlers.with_admin(&builtins, package.as_deref(), context, |host| {
                        host.respond(&key, &request, &[])
                    })?;

                // What the response kept is the handler's at the batch after it.
                request.keep(response.state);
                let session = service::msgpack::encode(&handlers::Subscription {
                    key,
                    request,
                    request_id,
                })
                .map_err(|err| anyhow::anyhow!("encoding a subscription: {err}"))?;
                Ok(Some(wire::operated::Reports::FormattedEvents(
                    wire::FormattedEvents {
                        session,
                        response: response.bytes,
                        finished: response.finished,
                        failed: false,
                        samples: Vec::new(),
                    },
                )))
            },
        ));
    }
}

type PendingFetches = Arc<
    std::sync::Mutex<
        std::collections::HashMap<u64, (usize, crossbeam_channel::Sender<IngressAnswer>)>,
    >,
>;

/// Performs one synchronous `Fetch` / `FetchMedia` round-trip to the daemon from a pooled
/// handler worker thread, advancing `reply_to` correlation cleanly.
fn ask_daemon_fetch(
    fetches: &PendingFetches,
    control: &super::control::jobs::ControlHandle,
    reply_to: &AtomicU64,
    front: usize,
    report: wire::operated::Reports,
) -> std::result::Result<IngressAnswer, String> {
    let asked = reply_to.load(Ordering::Acquire);
    let (answer, answered) = crossbeam_channel::bounded(1);
    // Registered before the ask is sent, so an answer that arrives at once finds it.
    service::lock(fetches).insert(asked, (front, answer));
    let sent = control.post(move |proc, _| {
        proc.operated(front, asked, Ok(Some(report)));
    });
    if !sent {
        service::lock(fetches).remove(&asked);
        return Err("the engine's control thread ended".to_owned());
    }
    answered
        .recv()
        .map_err(|_| "the daemon's link closed before it answered the fetch".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `HandlerPool::install` must invalidate cached `/admin/query`
    /// instances alongside inference and admin instances so hot-swapped programs never serve stale
    /// query Wasm instances.
    #[test]
    fn handler_pool_install_clears_cached_query_instances() {
        let pool = HandlerPool::new(
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        );
        let builtins = testkit::serving::launch().engine_config.builtins;
        let built = crate::package::module(&builtins).expect("builtins module builds");
        let (query_host, _) = pool
            .build_from_modules(0, &built, None, handlers::HandlerContext::default())
            .expect("building builtins handler host");
        read_lock(&pool.queries)
            .tx
            .try_send(query_host)
            .expect("seeding query pool slot");
        assert_eq!(read_lock(&pool.queries).rx.len(), 1);

        pool.install(Vec::new());
        assert!(
            read_lock(&pool.queries).rx.is_empty(),
            "HandlerPool::install must clear cached query handler instances"
        );
    }

    /// Concurrent `HandlerPool::checkout` + `Drop` return healthy hosts to the lock-free slot,
    /// while hosts checked out before `HandlerPool::install` never re-enter the newly installed
    /// epoch's slot.
    #[test]
    fn handler_pool_reuses_lock_free_slot_and_discards_stale_epoch_returns() {
        let pool = HandlerPool::new(
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        );
        let builtins = testkit::serving::launch().engine_config.builtins;
        let built = crate::package::module(&builtins).expect("builtins module builds");
        let (seeded, _) = pool
            .build_from_modules(0, &built, None, handlers::HandlerContext::default())
            .expect("building seeded handler host");
        pool.install(vec![seeded]);
        assert_eq!(pool.idle(), 1);

        // Checking out pops the seeded host; dropping returns it to the same epoch's slot.
        {
            let checked = pool
                .checkout(&builtins, None, handlers::HandlerContext::default())
                .expect("checkout seeded host");
            assert_eq!(pool.idle(), 0);
            drop(checked);
        }
        assert_eq!(pool.idle(), 1);

        // Checking out, swapping via `install`, then dropping the old handle must not leak the
        // stale-epoch host into the fresh slot.
        let stale = pool
            .checkout(&builtins, None, handlers::HandlerContext::default())
            .expect("checkout before install");
        pool.install(Vec::new());
        assert_eq!(pool.idle(), 0);
        drop(stale);
        assert_eq!(
            pool.idle(),
            0,
            "returning a stale-epoch handler must not enter the new slot"
        );
    }

    /// `FormatSession` explicitly tags video vs chat sessions so
    /// decoding never falls back blindly across unrelated payload types.
    #[test]
    fn format_session_preserves_explicit_variant_tag() {
        let video = handlers::VideoSession {
            video: handlers::Subscription {
                key: "/v1/videos/sync".to_owned(),
                request: hlse::request::Request::retrieve("vid-1"),
                request_id: Some("req-video".to_owned()),
            },
            model: "vid".to_owned(),
            seconds: "1".to_owned(),
            num_frames: 16,
            fps: 16,
            size: "64x64".to_owned(),
            total_steps: 4,
        };
        let encoded = service::msgpack::encode(&FormatSession::Video(Box::new(video))).unwrap();
        match service::msgpack::decode::<FormatSession>(&encoded).unwrap() {
            FormatSession::Video(decoded) => assert_eq!(decoded.model, "vid"),
            FormatSession::Chat(_) => panic!("video session must not decode as chat"),
        }
    }

    /// Regression for `#2260` P1:
    /// 1. Lazy pool expansion (`build` creating additional `HandlerHost` instances when no fault
    ///    occurred) must NOT bump `metadata_version` or trigger redundant `EngineInfo` announcements.
    /// 2. After a deployment handler faults and falls back via `learn_disabled`, subsequent `build`
    ///    calls (pool expansion / query / admin slots) must disable faulted keys BEFORE publishing
    ///    metadata so faulted deployment `HostResponses`/`query_paths` are never resurrected and
    ///    `metadata_version` is never spuriously bumped.
    /// 3. Concurrent faults on distinct keys and stale-epoch `build` calls must never resurrect
    ///    already-disabled handlers or clobber a newer epoch's metadata.
    #[test]
    fn handler_pool_build_preserves_faulted_fallback_metadata_and_version_stability() {
        use hlse::handler::{Declaration, ExecutionLane, Handler, HostResponses};
        use hlse::interface::Interface;

        let builtins_pkg = testkit::serving::launch().engine_config.builtins;
        let built = crate::package::module(&builtins_pkg).expect("builtins module builds");
        let builtin_responses = handlers::HandlerHost::with_observability(
            &built,
            None,
            "/",
            handlers::HandlerContext::default(),
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
            None,
        )
        .expect("builtins host")
        .host_responses()
        .clone();
        assert_ne!(builtin_responses.retry_after_secs, Some(42));

        // Build a minimal deployment Wasm module registering two handlers:
        // - handle 1 at "/" with custom `retry_after_secs: 42` that traps on `accept`
        // - handle 2 at "/custom/query" with `ExecutionLane::QueryPool` that traps on `accept`
        let root_decl = Declaration {
            host_responses: Some(HostResponses {
                retry_after_secs: Some(42),
                ..HostResponses::http_json_default()
            }),
            ..Declaration::default()
        };
        let query_decl = Declaration {
            lane: ExecutionLane::QueryPool,
            ..Declaration::default()
        };
        let root_out = hlse::interface::output(&root_decl).expect("encode root declaration");
        let query_out = hlse::interface::output(&query_decl).expect("encode query declaration");
        let hex = |bytes: &[u8]| -> String { bytes.iter().map(|b| format!("\\{b:02x}")).collect() };
        let iface_name = <dyn Handler as Interface>::NAME;
        let root_key = "/";
        let query_key = "/custom/query";
        let wat = format!(
            r#"(module
                (@custom "hlse_abi" "{identity}")
                (import "hlse" "register"
                    (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                (data (i32.const 0) "{iface_name}")
                (data (i32.const 64) "{root_key}")
                (data (i32.const 96) "{query_key}")
                (data (i32.const 256) "{root_hex}")
                (data (i32.const 1024) "{query_hex}")
                (func (export "hlse_alloc") (param i32) (result i32) i32.const 2048)
                (func (export "hlse_free") (param i32 i32))
                (func (export "hlse_invoke")
                    (param i32) (param $entry i32) (param $method i32)
                    (param i32) (param i32) (result i64)
                    (if (i32.eq (local.get $method) (i32.const {declare_method}))
                        (then
                            (if (i32.eq (local.get $entry) (i32.const 1))
                                (then
                                    (return (i64.or
                                        (i64.shl (i64.extend_i32_u (i32.const 256)) (i64.const 32))
                                        (i64.extend_i32_u (i32.const {root_len}))))))
                            (if (i32.eq (local.get $entry) (i32.const 2))
                                (then
                                    (return (i64.or
                                        (i64.shl (i64.extend_i32_u (i32.const 1024)) (i64.const 32))
                                        (i64.extend_i32_u (i32.const {query_len}))))))))
                    (unreachable))
                (func (export "main") (param i32 i32) (result i32)
                    (drop (call $register
                        (i32.const 0) (i32.const {iface_len})
                        (i32.const 64) (i32.const {root_key_len})
                        (i32.const 1) (i32.const 0)))
                    (drop (call $register
                        (i32.const 0) (i32.const {iface_len})
                        (i32.const 96) (i32.const {query_key_len})
                        (i32.const 2) (i32.const 0)))
                    i32.const 0))"#,
            identity = hlse::abi::IDENTITY,
            iface_len = iface_name.len(),
            root_key_len = root_key.len(),
            query_key_len = query_key.len(),
            root_hex = hex(&root_out),
            root_len = root_out.len(),
            query_hex = hex(&query_out),
            query_len = query_out.len(),
            declare_method = <dyn Handler>::DECLARE,
        );
        let deployment = registry::Module::new(&wat::parse_str(&wat).expect("wat parses"))
            .expect("deployment wasm compiles");

        let pool = HandlerPool::new(
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        );
        assert_eq!(pool.metadata_version(), 0);

        // 1. Initial build publishes deployment metadata once (`0 -> 1`).
        let (mut host1, cacheable1) = pool
            .build_from_modules(
                0,
                &built,
                Some(&deployment),
                handlers::HandlerContext::default(),
            )
            .expect("initial host builds");
        assert!(cacheable1);
        assert_eq!(pool.metadata_version(), 1);
        let meta1 = pool.metadata.load_full().expect("metadata populated");
        assert_eq!(meta1.host_responses.retry_after_secs, Some(42));
        assert!(meta1.query_paths.contains(query_key));

        // 2. Subsequent lazy pool expansions must NOT bump `metadata_version`.
        let (mut host2, cacheable2) = pool
            .build_from_modules(
                0,
                &built,
                Some(&deployment),
                handlers::HandlerContext::default(),
            )
            .expect("second host builds");
        assert!(cacheable2);
        let (_host3, cacheable3) = pool
            .build_from_modules(
                0,
                &built,
                Some(&deployment),
                handlers::HandlerContext::default(),
            )
            .expect("third host builds");
        assert!(cacheable3);
        assert_eq!(
            pool.metadata_version(),
            1,
            "lazy pool expansion with unchanged declarations must not bump metadata_version"
        );

        // 3. Fault root "/" handler in `host1` and report via `learn_disabled`.
        let _ = host1.accept(b"GET / HTTP/1.1\r\nHost: local\r\n\r\n");
        assert!(host1.disabled().any(|k| k == root_key));
        pool.learn_disabled(0, &mut host1);
        assert_eq!(pool.metadata_version(), 2);
        let meta2 = pool.metadata.load_full().expect("fallback metadata");
        assert_eq!(
            meta2.host_responses, builtin_responses,
            "faulted root deployment override must fall back to built-in HostResponses"
        );
        assert!(meta2.query_paths.contains(query_key));

        // 4. Expanding the pool after the fault must disable "/" BEFORE publishing metadata,
        //    preserving fallback `HostResponses` without bumping `metadata_version`.
        let (expanded, expanded_cacheable) = pool
            .build_from_modules(
                0,
                &built,
                Some(&deployment),
                handlers::HandlerContext::default(),
            )
            .expect("post-fault host builds");
        assert!(expanded_cacheable);
        assert!(expanded.disabled().any(|k| k == root_key));
        assert_eq!(
            pool.metadata_version(),
            2,
            "post-fault build() must not spuriously bump metadata_version"
        );
        let meta_after_expand = pool.metadata.load_full().expect("metadata after expand");
        assert_eq!(
            meta_after_expand.host_responses, builtin_responses,
            "post-fault build() must never resurrect faulted HostResponses"
        );

        // 5. Concurrent fault on a subpath under "/custom/query" ("/custom/query/sub") in `host2`
        //    (checked out before "/" faulted) must normalize the disabled key to the canonical
        //    mount point "/custom/query", keep "/" disabled, and drop "/custom/query" from
        //    `query_paths` on both `host2` and subsequent fresh `build_from_modules` instances.
        let _ = host2.accept(b"GET /custom/query/sub HTTP/1.1\r\nHost: local\r\n\r\n");
        assert!(
            host2.disabled().any(|k| k == query_key),
            "subpath fault must record canonical mount point `{query_key}`"
        );
        assert!(
            !host2.disabled().any(|k| k == "/custom/query/sub"),
            "subpath fault must not store unnormalized subpath in disabled set"
        );
        pool.learn_disabled(0, &mut host2);
        assert_eq!(pool.metadata_version(), 3);
        let meta3 = pool.metadata.load_full().expect("merged fallback metadata");
        assert_eq!(
            meta3.host_responses, builtin_responses,
            "concurrent fault on another key must never resurrect previously faulted root override"
        );
        assert!(
            !meta3.query_paths.contains(query_key),
            "faulted custom query mount must be removed from cached query_paths even on subpath fault"
        );
        let (expanded_after_subpath, expanded_subpath_cacheable) = pool
            .build_from_modules(
                0,
                &built,
                Some(&deployment),
                handlers::HandlerContext::default(),
            )
            .expect("post-subpath-fault host builds");
        assert!(expanded_subpath_cacheable);
        assert!(expanded_after_subpath.disabled().any(|k| k == query_key));
        assert!(!expanded_after_subpath.query_paths().contains(query_key));
        assert_eq!(pool.metadata_version(), 3);

        // 6. Stale-epoch `build_from_modules` after `install` must never clobber new-epoch metadata.
        let (fresh_builtin, _) = pool
            .build_from_modules(1, &built, None, handlers::HandlerContext::default())
            .expect("fresh builtin host builds");
        pool.install(vec![fresh_builtin]);
        let installed_ver = pool.metadata_version();
        let (_stale_built, stale_cacheable) = pool
            .build_from_modules(
                0,
                &built,
                Some(&deployment),
                handlers::HandlerContext::default(),
            )
            .expect("stale epoch host builds");
        assert!(!stale_cacheable);
        assert_eq!(pool.metadata_version(), installed_ver);
        let meta_installed = pool.metadata.load_full().expect("installed metadata");
        assert_eq!(meta_installed.host_responses, builtin_responses);
        assert!(!meta_installed.query_paths.contains(query_key));

        // 7. Regression for `#2299` P1-2: a cached older-epoch admin host whose `disabled` set is
        //    non-empty (e.g., `with_admin` holding `self.admin` while `replace_all` already bumped
        //    `self.epoch`) must be evicted as stale and never masquerade as the new epoch to
        //    pollute `HandlerPool::disabled` or overwrite `HandlerPool::metadata`.
        let mut stale_admin = handlers::HandlerHost::with_observability(
            &built,
            Some(&deployment),
            "/",
            handlers::HandlerContext::default(),
            Arc::clone(&pool.store),
            Arc::clone(&pool.egress),
            None,
        )
        .expect("stale admin host builds");
        // Disable only "/custom/query" so `stale_admin` still carries custom root `retry_after_secs: 42`
        // AND has a non-empty `disabled` set (healthy `deployment_ended() == false`).
        stale_admin.disable(query_key);
        assert_eq!(stale_admin.host_responses().retry_after_secs, Some(42));
        assert!(!stale_admin.deployment_ended());
        *service::lock(&pool.admin) = Some((0, stale_admin));
        pool.with_admin(
            &builtins_pkg,
            None,
            handlers::HandlerContext::default(),
            |host| {
                assert_eq!(host.host_responses(), &builtin_responses);
                Ok(())
            },
        )
        .expect("with_admin evicts stale-epoch cached host");
        assert_eq!(
            pool.metadata_version(),
            installed_ver,
            "stale-epoch admin host must not bump metadata_version of the new epoch"
        );
        assert!(
            !pool.has_disabled.load(Ordering::Acquire),
            "stale-epoch admin host must not inject disabled keys into the new epoch"
        );
        let meta_after_admin = pool.metadata.load_full().expect("metadata after admin");
        assert_eq!(meta_after_admin.host_responses, builtin_responses);
        assert_eq!(
            service::lock(&pool.admin).as_ref().map(|(ep, _)| *ep),
            Some(pool.epoch.load(Ordering::Acquire))
        );
    }

    /// Builds a minimal deployment Wasm module registering two handlers `(key1, decl1)` and
    /// `(key2, decl2)` whose `declare` returns those declarations and whose `accept` traps.
    fn build_two_route_deployment_wasm(
        key1: &str,
        decl1: &hlse::handler::Declaration,
        key2: &str,
        decl2: &hlse::handler::Declaration,
    ) -> registry::Module {
        use hlse::handler::Handler;
        use hlse::interface::Interface;

        let out1 = hlse::interface::output(decl1).expect("encode declaration 1");
        let out2 = hlse::interface::output(decl2).expect("encode declaration 2");
        let hex = |bytes: &[u8]| -> String { bytes.iter().map(|b| format!("\\{b:02x}")).collect() };
        let iface_name = <dyn Handler as Interface>::NAME;
        let wat = format!(
            r#"(module
                (@custom "hlse_abi" "{identity}")
                (import "hlse" "register"
                    (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                (data (i32.const 0) "{iface_name}")
                (data (i32.const 64) "{key1}")
                (data (i32.const 128) "{key2}")
                (data (i32.const 256) "{out1_hex}")
                (data (i32.const 1024) "{out2_hex}")
                (func (export "hlse_alloc") (param i32) (result i32) i32.const 2048)
                (func (export "hlse_free") (param i32 i32))
                (func (export "hlse_invoke")
                    (param i32) (param $entry i32) (param $method i32)
                    (param i32) (param i32) (result i64)
                    (if (i32.eq (local.get $method) (i32.const {declare_method}))
                        (then
                            (if (i32.eq (local.get $entry) (i32.const 1))
                                (then
                                    (return (i64.or
                                        (i64.shl (i64.extend_i32_u (i32.const 256)) (i64.const 32))
                                        (i64.extend_i32_u (i32.const {out1_len}))))))
                            (if (i32.eq (local.get $entry) (i32.const 2))
                                (then
                                    (return (i64.or
                                        (i64.shl (i64.extend_i32_u (i32.const 1024)) (i64.const 32))
                                        (i64.extend_i32_u (i32.const {out2_len}))))))))
                    (unreachable))
                (func (export "main") (param i32 i32) (result i32)
                    (drop (call $register
                        (i32.const 0) (i32.const {iface_len})
                        (i32.const 64) (i32.const {key1_len})
                        (i32.const 1) (i32.const 0)))
                    (drop (call $register
                        (i32.const 0) (i32.const {iface_len})
                        (i32.const 128) (i32.const {key2_len})
                        (i32.const 2) (i32.const 0)))
                    i32.const 0))"#,
            identity = hlse::abi::IDENTITY,
            iface_len = iface_name.len(),
            key1_len = key1.len(),
            key2_len = key2.len(),
            out1_hex = hex(&out1),
            out1_len = out1.len(),
            out2_hex = hex(&out2),
            out2_len = out2.len(),
            declare_method = <dyn Handler>::DECLARE,
        );
        registry::Module::new(&wat::parse_str(&wat).expect("wat parses"))
            .expect("deployment wasm compiles")
    }

    /// Regression for `#2345` P1-1:
    /// When a deployment registers nested prefix mounts (healthy parent `"/custom"` and faulting
    /// child `"/custom/query"` with no built-in under `"/custom/query"`):
    /// 1. Faulting `"/custom/query/sub"` unregisters ONLY `"/custom/query"` and immediately removes
    ///    `"/custom/query"` from `CompiledDeclarations` / `query_paths` even though prefix lookup
    ///    for `"/custom/query"` still resolves to the healthy deployment parent `"/custom"`.
    /// 2. Subsequent `learn_disabled` and repeated `disable_faulted` checkouts on the same or
    ///    sibling instances must NEVER cascade-unregister healthy parent `"/custom"`.
    #[test]
    fn nested_deployment_mount_fault_preserves_healthy_parent_across_disable_and_recheckout() {
        use hlse::handler::{Declaration, ExecutionLane, HostResponses};

        let builtins_pkg = testkit::serving::launch().engine_config.builtins;
        let built = crate::package::module(&builtins_pkg).expect("builtins module builds");
        let parent_key = "/custom";
        let child_key = "/custom/query";
        let parent_decl = Declaration {
            lane: ExecutionLane::QueryPool,
            host_responses: Some(HostResponses {
                retry_after_secs: Some(77),
                ..HostResponses::http_json_default()
            }),
            ..Declaration::default()
        };
        let child_decl = Declaration {
            lane: ExecutionLane::QueryPool,
            ..Declaration::default()
        };
        let deployment =
            build_two_route_deployment_wasm(parent_key, &parent_decl, child_key, &child_decl);

        let pool = HandlerPool::new(
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        );
        let (mut host1, _) = pool
            .build_from_modules(
                0,
                &built,
                Some(&deployment),
                handlers::HandlerContext::default(),
            )
            .expect("host1 builds");
        let (mut host2, _) = pool
            .build_from_modules(
                0,
                &built,
                Some(&deployment),
                handlers::HandlerContext::default(),
            )
            .expect("host2 builds");

        let meta_before = pool.metadata.load_full().expect("initial metadata");
        assert!(meta_before.query_paths.contains(parent_key));
        assert!(meta_before.query_paths.contains(child_key));
        assert_eq!(meta_before.host_responses.retry_after_secs, Some(77));

        // Fault child via subpath: only `"/custom/query"` is unregistered and dropped from
        // `query_paths`; healthy ancestor `"/custom"` must remain active.
        let _ = host1.accept(b"GET /custom/query/sub HTTP/1.1\r\nHost: local\r\n\r\n");
        let disabled1: Vec<&str> = host1.disabled().collect();
        assert_eq!(disabled1, vec![child_key]);
        assert!(
            !host1.query_paths().contains(child_key),
            "faulted nested child mount must drop from query_paths despite healthy deployment parent"
        );
        assert!(
            host1.query_paths().contains(parent_key),
            "healthy deployment parent mount must remain in query_paths"
        );
        assert_eq!(host1.host_responses().retry_after_secs, Some(77));

        // `learn_disabled` re-runs `host1.disable("/custom/query")` on an instance where
        // `"/custom/query"` is already gone and falls back to parent `"/custom"`; it must NOT
        // cascade-disable `"/custom"`.
        pool.learn_disabled(0, &mut host1);
        let disabled1_after: Vec<&str> = host1.disabled().collect();
        assert_eq!(disabled1_after, vec![child_key]);
        assert!(host1.query_paths().contains(parent_key));
        assert!(!host1.query_paths().contains(child_key));
        let meta_after = pool.metadata.load_full().expect("post-fault metadata");
        assert!(meta_after.query_paths.contains(parent_key));
        assert!(!meta_after.query_paths.contains(child_key));
        assert_eq!(meta_after.host_responses.retry_after_secs, Some(77));
        let ver_after = pool.metadata_version();

        // Repeated `disable_faulted` calls on a sibling instance (simulating multiple checkouts of
        // the same pooled host) disable `"/custom/query"` once and leave `"/custom"` intact.
        pool.disable_faulted(&mut host2);
        pool.disable_faulted(&mut host2);
        let disabled2: Vec<&str> = host2.disabled().collect();
        assert_eq!(disabled2, vec![child_key]);
        assert!(host2.query_paths().contains(parent_key));
        assert!(!host2.query_paths().contains(child_key));
        assert_eq!(host2.host_responses().retry_after_secs, Some(77));

        // Fresh post-fault `build_from_modules` also preserves healthy `"/custom"` and keeps
        // `metadata_version` stable.
        let (host3, _) = pool
            .build_from_modules(
                0,
                &built,
                Some(&deployment),
                handlers::HandlerContext::default(),
            )
            .expect("host3 builds");
        let disabled3: Vec<&str> = host3.disabled().collect();
        assert_eq!(disabled3, vec![child_key]);
        assert!(host3.query_paths().contains(parent_key));
        assert!(!host3.query_paths().contains(child_key));
        assert_eq!(pool.metadata_version(), ver_after);
    }

    /// Regression for `#2345` P1-2:
    /// After `HandlerPool::install(P1)` advances the pool epoch and installs `P1`, in-flight
    /// pre-swap requests still holding superseded `P0` modules calling `with_admin`,
    /// `checkout_query`, or `checkout` on an empty slot must execute ephemerally without
    /// clobbering `P1`'s `HandlerPool::metadata`, polluting `self.admin` / `queries` / `pool`, or
    /// injecting `P0` faults into `P1`'s disabled set.
    #[test]
    fn in_flight_pre_swap_modules_never_clobber_installed_metadata_or_pollute_pools() {
        use hlse::handler::{Declaration, ExecutionLane, HostResponses};

        let builtins_pkg = testkit::serving::launch().engine_config.builtins;
        let built = crate::package::module(&builtins_pkg).expect("builtins module builds");

        let p0 = build_two_route_deployment_wasm(
            "/",
            &Declaration {
                host_responses: Some(HostResponses {
                    retry_after_secs: Some(42),
                    ..HostResponses::http_json_default()
                }),
                ..Declaration::default()
            },
            "/p0/query",
            &Declaration {
                lane: ExecutionLane::QueryPool,
                ..Declaration::default()
            },
        );
        let p1 = build_two_route_deployment_wasm(
            "/",
            &Declaration {
                host_responses: Some(HostResponses {
                    retry_after_secs: Some(99),
                    ..HostResponses::http_json_default()
                }),
                ..Declaration::default()
            },
            "/p1/query",
            &Declaration {
                lane: ExecutionLane::QueryPool,
                ..Declaration::default()
            },
        );

        let pool = HandlerPool::new(
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        );
        let host_p1 = handlers::HandlerHost::with_observability(
            &built,
            Some(&p1),
            "/",
            handlers::HandlerContext::default(),
            Arc::clone(&pool.store),
            Arc::clone(&pool.egress),
            None,
        )
        .expect("P1 host builds");
        pool.install(vec![host_p1]);
        let installed_epoch = pool.epoch.load(Ordering::Acquire);
        let installed_ver = pool.metadata_version();
        let meta_p1 = pool.metadata.load_full().expect("P1 metadata");
        assert_eq!(meta_p1.host_responses.retry_after_secs, Some(99));
        assert!(meta_p1.query_paths.contains("/p1/query"));
        assert!(!meta_p1.query_paths.contains("/p0/query"));

        // 1. In-flight pre-swap `P0` hitting empty `self.admin` (and faulting "/" inside `P0`)
        //    must serve ephemerally without populating `self.admin`, mutating `metadata`, or
        //    recording disabled keys in epoch 1.
        pool.with_admin_modules(
            &built,
            Some(&p0),
            handlers::HandlerContext::default(),
            |host| {
                assert_eq!(host.host_responses().retry_after_secs, Some(42));
                let _ = host.accept(b"GET / HTTP/1.1\r\nHost: local\r\n\r\n");
                Ok(())
            },
        )
        .expect("in-flight P0 admin request completes ephemerally");
        assert!(
            service::lock(&pool.admin).is_none(),
            "in-flight P0 must never be cached into epoch 1 self.admin"
        );
        assert_eq!(pool.metadata_version(), installed_ver);
        assert!(!pool.has_disabled.load(Ordering::Acquire));
        let meta_after_admin = pool.metadata.load_full().expect("metadata after P0 admin");
        assert_eq!(meta_after_admin.host_responses.retry_after_secs, Some(99));
        assert!(meta_after_admin.query_paths.contains("/p1/query"));
        assert!(!meta_after_admin.query_paths.contains("/p0/query"));

        // 2. In-flight pre-swap `P0` hitting empty epoch-1 `queries` slot (and faulting `/p0/query`)
        //    must not clobber `metadata`, must not teach `disabled`, and must be reaped on drop
        //    rather than entering epoch-1 `queries`.
        {
            let query_slot = Arc::clone(&*read_lock(&pool.queries));
            let mut guarded = pool
                .checkout_from_slot_modules(
                    query_slot,
                    &built,
                    Some(&p0),
                    handlers::HandlerContext::default(),
                )
                .expect("in-flight P0 query checkout");
            assert!(!guarded.cacheable);
            let host = guarded.get_mut().expect("query host present");
            assert_eq!(host.host_responses().retry_after_secs, Some(42));
            let _ = host.accept(b"GET /p0/query HTTP/1.1\r\nHost: local\r\n\r\n");
        }
        assert_eq!(
            read_lock(&pool.queries).rx.len(),
            0,
            "in-flight P0 host must never enter epoch 1 queries pool"
        );
        assert_eq!(pool.metadata_version(), installed_ver);
        assert!(!pool.has_disabled.load(Ordering::Acquire));
        assert_eq!(
            pool.metadata
                .load_full()
                .expect("metadata after P0 query")
                .host_responses
                .retry_after_secs,
            Some(99)
        );

        // 3. In-flight pre-swap `P0` hitting an empty epoch-1 inference `pool` slot while the
        //    installed `P1` host is checked out must likewise stay ephemeral and uncached.
        {
            let pool_slot = Arc::clone(&*read_lock(&pool.pool));
            let _holding_p1 = pool
                .checkout_from_slot_modules(
                    Arc::clone(&pool_slot),
                    &built,
                    Some(&p1),
                    handlers::HandlerContext::default(),
                )
                .expect("P1 inference checkout");
            assert_eq!(pool_slot.rx.len(), 0);
            {
                let stale_p0 = pool
                    .checkout_from_slot_modules(
                        Arc::clone(&pool_slot),
                        &built,
                        Some(&p0),
                        handlers::HandlerContext::default(),
                    )
                    .expect("in-flight P0 inference checkout");
                assert!(!stale_p0.cacheable);
            }
            assert_eq!(
                pool_slot.rx.len(),
                0,
                "dropping ephemeral P0 inference host must not insert into epoch 1 pool"
            );
        }
        assert_eq!(pool.idle(), 1, "only the healthy P1 host returned to pool");
        assert_eq!(pool.metadata_version(), installed_ver);

        // 4. Current-epoch `P1` request populates `self.admin` cleanly at `installed_epoch`.
        pool.with_admin_modules(
            &built,
            Some(&p1),
            handlers::HandlerContext::default(),
            |host| {
                assert_eq!(host.host_responses().retry_after_secs, Some(99));
                Ok(())
            },
        )
        .expect("current P1 admin request caches cleanly");
        assert_eq!(
            service::lock(&pool.admin).as_ref().map(|(ep, _)| *ep),
            Some(installed_epoch)
        );
        assert_eq!(pool.metadata_version(), installed_ver);

        // 5. Swapping to builtins-only (`deployment = None`) also rejects in-flight `Some(&p0)`
        //    from clobbering builtins metadata or entering `self.admin`.
        let host_builtin = handlers::HandlerHost::with_observability(
            &built,
            None,
            "/",
            handlers::HandlerContext::default(),
            Arc::clone(&pool.store),
            Arc::clone(&pool.egress),
            None,
        )
        .expect("builtin host builds");
        let builtin_responses = host_builtin.host_responses().clone();
        pool.install(vec![host_builtin]);
        let builtin_ver = pool.metadata_version();
        pool.with_admin_modules(
            &built,
            Some(&p0),
            handlers::HandlerContext::default(),
            |host| {
                assert_eq!(host.host_responses().retry_after_secs, Some(42));
                Ok(())
            },
        )
        .expect("in-flight P0 after builtins-only swap runs ephemerally");
        assert!(service::lock(&pool.admin).is_none());
        assert_eq!(pool.metadata_version(), builtin_ver);
        assert_eq!(
            pool.metadata
                .load_full()
                .expect("builtins metadata")
                .host_responses,
            builtin_responses
        );
    }
}
