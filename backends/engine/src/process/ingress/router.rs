//! Engine-hosted wasm `Schedule::pick` replica router.
//!
//! The leader daemon never links `wasmtime`. Instead, when a compute request is lowered on an
//! engine process during `HandleBytes`, this module lends the deployment's `Schedule::pick`
//! (defaulting to `hlse-builtins`'s `arrival`, or overridden by `disaggregation`,
//! `cache-aware`, etc.) the decision of routing over the serving `(replica, scheduler)` slots
//! passed by the daemon, through the interface's stub (`hlse::interface::Stub`): the one
//! request and the slots, as groups, are the decision's candidates.
//!
//! 1. As a waiting request with its prompt pending: the group of the batch it appears in is the
//!    replica that computes its prompt (routing).
//! 2. As a request running on that group that generated one token and has one pending: the group
//!    of the batch it appears in then is the replica that generates its tokens. A different group
//!    triggers prefill/decode KV handoff (`MigrationCause::Handoff`).
//!
//! A routing decision is held to the rules of a scheduler's step (`crate::scheduler`): an answer
//! the interface refuses (more tokens than the request has pending, or beyond the step's budget)
//! is counted ([`Router::take_refusals`]) and has no effect, as an answer that places the request
//! nowhere has none: the request routes nowhere, waits at the leader and is routed again. As the
//! scheduler's starvation bound counts a waiting request's wait only while it could be admitted,
//! a request's wait counts only while some slot has room for its prompt; a request left unrouted
//! with no room waits for room, and its wait starts over. A request that keeps waiting with room
//! past `starvation_timeout` is the schedule's fault: the deployment's registration is taken down
//! in the router's registry, and the schedule it covered (the built-in one) routes the request
//! and every request after it, until the generation changes. Each wait is the wait of one
//! request, under the waiter number the leader gives the request for as long as it holds it
//! (`wire::Route::waiter`): a request has no identifier before its submission, so requests that
//! wait at once are told apart by their waiter numbers alone.
//!
//! Mirrors per-scheduler confirmed and expected block keys pushed by the leader daemon's
//! `CacheView` (`ToEngine::CacheSync`) as a read-only cache view, hashing prompts with the
//! scheduler's real key scope (`storage::key::PromptCacheKeys`) and computing prefix hit depth
//! through the verified `hlse_core::contexts::prefix_hit_depth`.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use proto::config::{EngineConfig, Package};
use proto::request::{GenerationRequest, wire};
use registry::{Budget as Fuel, Module, Registry};
use service::lock;
use storage::key::{CacheKeyScope, PromptCacheKeys};
use tracing::warn;

use crate::process::control::jobs::pool_thread_counts;
use crate::scheduler::Fault;
use hlse::decision::Brand;
use hlse::interface::Stub;
use hlse::options::Options;
use hlse::request::{Request as View, RequestId as ViewId};
use hlse::schedule::{Budget, Group, Schedule as _};

/// The interface and key the schedule is registered under.
const INTERFACE: &str = "Schedule";
const KEY: &str = "schedule";

/// One serving scheduler slot passed from the leader daemon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Slot {
    pub(super) key: (u32, u32),
    pub(super) running: u32,
    /// The positions the scheduler's free device pages hold (its free pages times the tokens of
    /// a page), from its latest report; `None` before its first. A routing decision lends them
    /// as the group's free positions.
    pub(super) free: Option<u64>,
}

impl From<&wire::ReplicaSlot> for Slot {
    fn from(slot: &wire::ReplicaSlot) -> Self {
        Self {
            key: (slot.replica, slot.scheduler),
            running: slot.running,
            free: slot.free,
        }
    }
}

/// The fields of the one request a routing decision is lent (`hlse::request::Request`): a
/// request that waits for its routing, which no replica has admitted, computed or emitted for.
#[derive(Clone, Copy, Debug, Default)]
struct Fields {
    priority: i32,
    /// When the request arrived at the router, on the base's clock.
    arrived_at: u64,
    /// The prompt's positions.
    prompt: u32,
    generated: u32,
    /// The positions a replica computed of the request: those of a request that continues on
    /// another replica (its prompt and the tokens it generated), none of a new one.
    computed: u32,
    pending: u32,
    /// The isolation key of the request's cache, which names its tenant.
    isolation_key: Option<u64>,
}

/// Request descriptor passed into `Router::decided` / `Router::ask`.
#[derive(Clone, Copy)]
struct PickRequest<'a> {
    id: u64,
    fields: Fields,
    extras: &'a BTreeMap<String, String>,
    held: Option<usize>,
    /// True only when probing the second-stage decode destination of a newly admitted request
    /// whose count is not yet reflected in `slots[held].running`. False for already-held live
    /// requests (`RouteMode::Held` and `route_held_batch`), which are already counted in
    /// `slots[held].running`.
    count_held_as_additional: bool,
}

#[derive(Debug, Default)]
struct Inputs {
    fields: HashMap<u64, Fields>,
    extras: BTreeMap<String, String>,
    options: Vec<u8>,
    hits: Vec<u32>,
    request: u64,
}

#[derive(Clone, Default)]
pub(in crate::process) struct Host {
    inputs: Arc<Mutex<Inputs>>,
}

impl Host {
    fn set_inputs(&self, inputs: Inputs) {
        *lock(&self.inputs) = inputs;
    }
}

impl hlse::objects::Scheduler for Host {
    fn options(&self) -> Vec<u8> {
        lock(&self.inputs).options.clone()
    }

    fn group_hit(&self, group: u32, request: u64) -> u32 {
        let inputs = lock(&self.inputs);
        if inputs.request != request {
            return 0;
        }
        inputs.hits.get(group as usize).copied().unwrap_or(0)
    }

    fn request_field(&self, request: u64, field: u32) -> u64 {
        let inputs = lock(&self.inputs);
        let Some(fields) = inputs.fields.get(&request) else {
            return 0;
        };
        // A request being routed waits: it emitted nothing and was admitted nowhere, so its
        // last output and its admission are its arrival (`Request::emitted_at`,
        // `Request::admitted_at`); no step of it is in flight and its admission has not started.
        match field {
            0 => i64::from(fields.priority) as u64,
            1 | 2 | 6 => fields.arrived_at,
            3 => u64::from(fields.generated),
            4 => u64::from(fields.pending),
            5 => u64::from(fields.prompt),
            7 => u64::from(fields.computed),
            _ => 0,
        }
    }

    fn request_output(&self, _request: u64, _name: &str) -> Vec<f32> {
        Vec::new()
    }

    fn request_extra(&self, request: u64, name: &str) -> Option<String> {
        let inputs = lock(&self.inputs);
        if inputs.request == request
            && let Some(value) = inputs.extras.get(name)
        {
            return Some(value.clone());
        }
        if name == crate::scheduler::ISOLATION_KEY {
            let key = inputs.fields.get(&request)?.isolation_key?;
            return Some(key.to_string());
        }
        None
    }
}

/// The object table of a routing schedule's instance: `store` and `egress`, with the one request
/// being routed and the slots' options and prefix hits (`Scheduler`).
pub(in crate::process) fn objects(
    host: &Host,
    store: &Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
) -> registry::Objects {
    let mut objects = store.objects(egress);
    objects.register_service::<dyn hlse::objects::Scheduler>(
        Box::new(host.clone()),
        registry::Access::Read,
    );
    objects
}

/// The registry a router routes with, of one generation's modules, paired with its dedicated
/// per-instance [`Host`] so concurrent `WorkPool` threads never clobber each other's routing
/// inputs.
pub(in crate::process) struct Served {
    /// The built-in packages and the deployment's package the registry's modules are built from.
    packages: (Package, Option<Package>),
    host: Host,
    registry: Registry,
}

impl Served {
    /// The registry of `built`, the built-in packages' module of `packages.0`, and `module`, the
    /// module of `packages.1`, over `host`, instantiated with their `main`s run: what a router
    /// routes with, which a program update prepares beside serving ([`Router::preparation`],
    /// [`Router::install`]).
    ///
    /// # Errors
    ///
    /// A module whose `main` fails or registers what does not link.
    pub(in crate::process) fn prepare(
        host: Host,
        packages: (Package, Option<Package>),
        (built, module): (&Module, Option<&Module>),
        store: &Arc<crate::stats::Store>,
        egress: &Arc<dyn registry::Egress>,
    ) -> Result<Self, String> {
        let registry = Registry::with_builtins(
            built,
            module,
            objects(&host, store, Arc::clone(egress)),
            Fuel::DAEMON,
        )
        .map_err(|err| err.to_string())?;
        Ok(Self {
            packages,
            host,
            registry,
        })
    }

    fn build(
        packages: &(Package, Option<Package>),
        store: &Arc<crate::stats::Store>,
        egress: &Arc<dyn registry::Egress>,
    ) -> Result<Self, String> {
        let built: Module = crate::package::module(&packages.0).map_err(|err| err.to_string())?;
        let module: Option<Module> = match &packages.1 {
            None => None,
            Some(pkg) => Some(crate::package::module(pkg).map_err(|err| err.to_string())?),
        };
        Self::prepare(
            Host::default(),
            packages.clone(),
            (&built, module.as_ref()),
            store,
            egress,
        )
    }
}

/// How long a request the router has not routed has waited with room, on the router's clock
/// ([`now`]).
#[derive(Clone, Copy, Debug)]
struct Wait {
    /// The instant of the first answer that left it unrouted while a slot had room for it, since
    /// which every answer has left it so with room.
    since: u64,
    /// The instant it was last asked about: the leader asks again while it holds the request.
    asked: u64,
}

/// Pooled Wasm `Schedule` instances for concurrent routing across all `WorkPool` threads.
#[derive(Default)]
struct SchedulePool {
    epoch: u64,
    packages: Option<(Package, Option<Package>)>,
    idle: Vec<Served>,
    /// Set once the deployment's schedule is unregistered for starvation in the current `epoch`
    /// so every pooled or newly built instance of this epoch applies the same fallback.
    deployment_taken_down: bool,
}

/// Read-only per-scheduler cache mirror populated solely by leader-daemon `CacheSync` frames.
#[derive(Debug, Default)]
struct SlotCache {
    scope: Option<CacheKeyScope>,
    /// Non-zero tier bitmask (`CACHE_TIER_DEVICE | CACHE_TIER_HOST | CACHE_TIER_EXPECTED`) per
    /// 64-bit block key prefix. Evicted/cleared blocks (`tiers == 0`) are removed.
    entries: HashMap<u64, u8>,
}

/// Read-only cluster cache mirror indexed by `(replica, scheduler)`.
#[derive(Debug, Default)]
struct CacheMirror {
    slots: HashMap<(u32, u32), SlotCache>,
}

impl CacheMirror {
    fn apply_sync(&mut self, sync: &wire::CacheSync) {
        if sync.full_reset {
            self.slots.clear();
        }
        for update in &sync.slots {
            let key = (update.replica, update.scheduler);
            if update.remove {
                self.slots.remove(&key);
                continue;
            }
            let decoded_scope = update
                .scope
                .as_ref()
                .and_then(proto::request::cache_scope_from_wire);
            let slot = self.slots.entry(key).or_default();
            if update.reset {
                slot.entries.clear();
                if decoded_scope.is_some() || update.scope.is_none() {
                    slot.scope = decoded_scope;
                }
            } else if let Some(scope) = decoded_scope
                && slot.scope.as_ref() != Some(&scope)
            {
                slot.entries.clear();
                slot.scope = Some(scope);
            }
            for entry in &update.entries {
                let tiers = u8::try_from(entry.tiers).unwrap_or(0);
                if tiers == 0 {
                    slot.entries.remove(&entry.key_prefix);
                } else {
                    slot.entries.insert(entry.key_prefix, tiers);
                }
            }
        }
    }
}

/// Concurrent routing core shared via `Arc` so `WorkPool` threads execute prefix lookups and Wasm
/// `Schedule::pick` in parallel without serializing on a single `Mutex<Router>`.
pub(super) struct RouterCore {
    pool: Mutex<SchedulePool>,
    pool_cap: usize,
    cache: RwLock<CacheMirror>,
    /// By the leader's waiter number, the requests whose routing answers routed nothing so far.
    waits: Mutex<HashMap<u64, Wait>>,
    /// The routing answers the interface refused since [`Router::take_refusals`] last took them.
    refusals: AtomicU64,
    store: Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
}

impl Default for RouterCore {
    fn default() -> Self {
        Self::new(
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
            pool_thread_counts(&proto::config::WorkerConfig::default(), 1).0,
        )
    }
}

impl RouterCore {
    fn new(
        store: Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
        pool_cap: usize,
    ) -> Self {
        Self {
            pool: Mutex::new(SchedulePool::default()),
            pool_cap: pool_cap.max(1),
            cache: RwLock::new(CacheMirror::default()),
            waits: Mutex::new(HashMap::new()),
            refusals: AtomicU64::new(0),
            store,
            egress,
        }
    }

    /// Applies one `ToEngine::CacheSync` update from the leader daemon to this router's read-only
    /// cluster cache mirror.
    pub(in crate::process) fn apply_cache_sync(&self, sync: &wire::CacheSync) {
        let mut cache = self
            .cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.apply_sync(sync);
    }

    /// Computes exact per-slot prefix hit tokens for `request` against the read-only cache mirror.
    ///
    /// Image-bearing requests are routed purely by load (returning 0 hits for every slot) because
    /// image block keys depend on worker-side image-encoding digests unknown before admission.
    fn compute_hits(&self, request: &GenerationRequest, slots: &[Slot]) -> Vec<u32> {
        if !request.multimodal_inputs.images.is_empty() || request.prompt_token_ids.is_empty() {
            return vec![0; slots.len()];
        }
        // Snapshot the distinct `CacheKeyScope`s present across `slots` under a brief read lock so
        // SHA-256 prompt hashing never blocks concurrent `apply_cache_sync` writers.
        let (distinct_scopes, slot_scope_indices): (Vec<CacheKeyScope>, Vec<Option<usize>>) = {
            let cache = self
                .cache
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut scopes: Vec<CacheKeyScope> = Vec::new();
            let mut indices = Vec::with_capacity(slots.len());
            for slot in slots {
                let scope_idx = cache
                    .slots
                    .get(&slot.key)
                    .and_then(|entry| entry.scope.as_ref())
                    .map(|scope| {
                        if let Some(pos) = scopes.iter().position(|existing| existing == scope) {
                            pos
                        } else {
                            let pos = scopes.len();
                            scopes.push(scope.clone());
                            pos
                        }
                    });
                indices.push(scope_idx);
            }
            (scopes, indices)
        };
        if distinct_scopes.is_empty() {
            return vec![0; slots.len()];
        }
        let computed: Vec<Option<PromptCacheKeys>> = distinct_scopes
            .iter()
            .map(|scope| {
                PromptCacheKeys::compute(
                    scope,
                    &request.prompt_token_ids,
                    request.cache.isolation_key,
                    request.adapter,
                )
            })
            .collect();
        let cache = self
            .cache
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slots
            .iter()
            .zip(slot_scope_indices)
            .map(|(slot, scope_idx)| {
                let Some(scope_idx) = scope_idx else {
                    return 0;
                };
                let Some(prompt_keys) = computed.get(scope_idx).and_then(Option::as_ref) else {
                    return 0;
                };
                let Some(slot_cache) = cache.slots.get(&slot.key) else {
                    return 0;
                };
                if slot_cache.scope.as_ref() != Some(&distinct_scopes[scope_idx]) {
                    return 0;
                }
                prompt_keys.hit_tokens(|key| slot_cache.entries.contains_key(&key))
            })
            .collect()
    }
}

/// Engine-hosted replica router running the deployment's `Schedule::pick` over serving slots.
#[derive(Default)]
pub(in crate::process) struct Router {
    core: Arc<RouterCore>,
}

impl Router {
    pub(in crate::process) fn with_pool_cap(
        store: Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
        pool_cap: usize,
    ) -> Self {
        Self {
            core: Arc::new(RouterCore::new(store, egress, pool_cap)),
        }
    }
    /// Returns a lock-free handle to the concurrent routing core so `WorkPool` threads release
    /// any outer `Mutex<Router>` immediately before running prefix lookup and Wasm routing.
    pub(super) fn core(&self) -> Arc<RouterCore> {
        Arc::clone(&self.core)
    }

    /// Drops the loaded schedule registry so the next request reloads the active deployment module
    /// (called on generation `Switch` / `Rollback`). Keeps approximate prefix records intact; the
    /// waits start over, each schedule being at fault only for the waits it caused.
    pub(in crate::process) fn clear(&self) {
        let replaced = {
            let mut pool = lock(&self.core.pool);
            pool.epoch = pool.epoch.wrapping_add(1);
            pool.packages = None;
            pool.deployment_taken_down = false;
            std::mem::take(&mut pool.idle)
        };
        crate::reaper::reap(replaced);
        lock(&self.core.waits).clear();
    }

    /// The routing answers the interface refused since the last call: the process states them
    /// in its metrics as the scheduler states the refusals of its steps.
    pub(in crate::process) fn take_refusals(&self) -> u64 {
        self.core.refusals.swap(0, Ordering::AcqRel)
    }

    /// Routes with `served` from the next request on, prepared beside serving
    /// ([`Served::prepare`]), and returns one replaced registry for the caller to drop outside
    /// locks (reaping any additional idle instances asynchronously).
    #[must_use]
    pub(in crate::process) fn install(&self, served: Served) -> Option<Served> {
        let mut replaced = {
            let mut pool = lock(&self.core.pool);
            pool.epoch = pool.epoch.wrapping_add(1);
            pool.packages = Some(served.packages.clone());
            pool.deployment_taken_down = false;
            std::mem::replace(&mut pool.idle, vec![served])
        };
        lock(&self.core.waits).clear();
        let first = replaced.pop();
        if !replaced.is_empty() {
            crate::reaper::reap(replaced);
        }
        first
    }

    #[cfg(test)]
    fn route(
        &mut self,
        config: &EngineConfig,
        packages: (&Package, Option<&Package>),
        request: &GenerationRequest,
        slots: &[Slot],
        waiter: Option<u64>,
    ) -> Option<(usize, usize)> {
        self.core.route(config, packages, request, slots, waiter)
    }

    #[cfg(test)]
    fn route_at(
        &mut self,
        config: &EngineConfig,
        packages: (&Package, Option<&Package>),
        request: &GenerationRequest,
        slots: &[Slot],
        waiter: Option<u64>,
        now: u64,
    ) -> Option<(usize, usize)> {
        self.core
            .route_at(config, packages, request, slots, waiter, now)
    }
}

/// Whether [`RouterCore::route_with_mode`] routes a waiting/migrating request for admission or
/// re-evaluates the decode-phase slot of a live request already held on a serving slot.
#[derive(Clone, Copy)]
enum RouteMode {
    Admit { waiter: Option<u64> },
    Held(usize),
}

impl RouterCore {
    /// Checks out a pooled [`Served`] instance matching `packages` (creating one outside the pool
    /// lock if none are idle so concurrent threads never block each other on Wasm instantiation).
    fn checkout(
        &self,
        (builtins, package): (&Package, Option<&Package>),
    ) -> Result<(u64, Served), String> {
        let wanted = (builtins.clone(), package.cloned());
        let (epoch, existing, taken_down) = {
            let mut pool = lock(&self.pool);
            if pool.packages.as_ref() != Some(&wanted) {
                let stale = std::mem::take(&mut pool.idle);
                pool.epoch = pool.epoch.wrapping_add(1);
                pool.packages = Some(wanted.clone());
                pool.deployment_taken_down = false;
                if !stale.is_empty() {
                    crate::reaper::reap(stale);
                }
            }
            (pool.epoch, pool.idle.pop(), pool.deployment_taken_down)
        };
        let mut served = match existing {
            Some(served) => served,
            None => Served::build(&wanted, &self.store, &self.egress)?,
        };
        if taken_down && served.registry.resolves_in_deployment(INTERFACE, KEY) {
            let _ = served.registry.unregister(INTERFACE, KEY);
        }
        Ok((epoch, served))
    }

    fn checkin(&self, epoch: u64, served: Served) {
        let mut pool = lock(&self.pool);
        if pool.epoch == epoch && pool.idle.len() < self.pool_cap {
            let mut served = served;
            if pool.deployment_taken_down && served.registry.resolves_in_deployment(INTERFACE, KEY)
            {
                let _ = served.registry.unregister(INTERFACE, KEY);
            }
            pool.idle.push(served);
        } else {
            drop(pool);
            crate::reaper::reap(served);
        }
    }

    /// Routes `request` over `slots` with the schedule of the serving generation's `packages`,
    /// returning `(prefill_slot_index, decode_slot_index)` into `slots`.
    pub(super) fn route(
        &self,
        config: &EngineConfig,
        packages: (&Package, Option<&Package>),
        request: &GenerationRequest,
        slots: &[Slot],
        waiter: Option<u64>,
    ) -> Option<(usize, usize)> {
        self.route_with_mode(
            config,
            packages,
            request,
            slots,
            RouteMode::Admit { waiter },
            registry::clock::now(),
        )
    }

    /// Re-evaluates the decode-phase destination of a live request currently held on `current`
    /// under the installed `Schedule::pick` (`held = Some(current)`), returning
    /// `Some((current, decode_slot_index))` without waiter starvation tracking or prefix-table
    /// mutation.
    pub(super) fn route_held(
        &self,
        config: &EngineConfig,
        packages: (&Package, Option<&Package>),
        request: &GenerationRequest,
        slots: &[Slot],
        current: usize,
    ) -> Option<(usize, usize)> {
        self.route_with_mode(
            config,
            packages,
            request,
            slots,
            RouteMode::Held(current),
            registry::clock::now(),
        )
    }

    /// Re-evaluates a batch of live held generation requests sequentially under one checked-out
    /// `Schedule::pick` instance, updating working slot loads after each placement that moves off
    /// its held slot without double-counting the held slot itself.
    pub(super) fn route_held_batch(
        &self,
        config: &EngineConfig,
        packages: (&Package, Option<&Package>),
        slots: &[Slot],
        items: &[wire::HeldRouteItem],
    ) -> Vec<Option<usize>> {
        if slots.is_empty() || items.is_empty() {
            return vec![None; items.len()];
        }
        let (epoch, mut served) = match self.checkout(packages) {
            Ok(pair) => pair,
            Err(err) => {
                warn!(%err, "loading deployment schedule for batch routing failed");
                return vec![None; items.len()];
            }
        };
        let mut keep_served = true;
        let now = registry::clock::now();
        let mut working: Vec<Slot> = slots.to_vec();
        let empty_hits = vec![0u32; working.len()];
        let mut results = Vec::with_capacity(items.len());

        for item in items {
            let Ok(current) = usize::try_from(item.held) else {
                results.push(None);
                continue;
            };
            if current >= working.len() {
                results.push(None);
                continue;
            }
            let extras: BTreeMap<String, String> = item
                .extras
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let decode_fields = Fields {
                priority: item.priority,
                arrived_at: now,
                prompt: item.prompt_len,
                generated: item.generated_len.max(1),
                computed: item.prompt_len.saturating_add(item.generated_len),
                pending: 1,
                isolation_key: item.isolation_key,
            };
            let pick = PickRequest {
                id: item.request_id.max(1),
                fields: decode_fields,
                extras: &extras,
                held: Some(current),
                count_held_as_additional: false,
            };
            let decided = match Self::decided(&mut served, config, &working, &empty_hits, pick) {
                Ok(group) => group,
                Err(fault) => {
                    keep_served &= self.faulted(&fault);
                    None
                }
            };
            if let Some(dest) = decided
                && dest != current
                && dest < working.len()
            {
                working[current].running = working[current].running.saturating_sub(1);
                working[dest].running = working[dest].running.saturating_add(1);
            }
            results.push(decided);
        }

        if keep_served {
            self.checkin(epoch, served);
        } else {
            crate::reaper::reap(served);
        }
        results
    }

    #[cfg(test)]
    fn route_at(
        &self,
        config: &EngineConfig,
        packages: (&Package, Option<&Package>),
        request: &GenerationRequest,
        slots: &[Slot],
        waiter: Option<u64>,
        now: u64,
    ) -> Option<(usize, usize)> {
        self.route_with_mode(
            config,
            packages,
            request,
            slots,
            RouteMode::Admit { waiter },
            now,
        )
    }

    fn route_with_mode(
        &self,
        config: &EngineConfig,
        packages: (&Package, Option<&Package>),
        request: &GenerationRequest,
        slots: &[Slot],
        mode: RouteMode,
        now: u64,
    ) -> Option<(usize, usize)> {
        if slots.is_empty() {
            return None;
        }
        if let RouteMode::Held(current) = mode
            && current >= slots.len()
        {
            return None;
        }
        let hits = match mode {
            RouteMode::Held(_) => vec![0; slots.len()],
            RouteMode::Admit { .. } => self.compute_hits(request, slots),
        };

        let (epoch, mut served) = match self.checkout(packages) {
            Ok(pair) => pair,
            Err(err) => {
                warn!(%err, "loading deployment schedule for routing failed");
                return None;
            }
        };
        let mut keep_served = true;
        let id = request.request_id.0.max(1);
        let continues = request.lend.is_some() || !request.generated_token_ids.is_empty();
        let generated = u32::try_from(request.generated_token_ids.len()).unwrap_or(u32::MAX);
        let prompt = u32::try_from(request.prompt_token_ids.len()).unwrap_or(u32::MAX);
        let waiter = match mode {
            RouteMode::Held(current) => {
                // Live post-swap re-evaluation: ask the installed schedule where this request's
                // decode phase (`generated >= 1`, `computed >= prompt`, `pending = 1`) should run
                // while currently held on `current`, without mutating waiter or prefix state.
                let decode_fields = Fields {
                    priority: request.priority,
                    arrived_at: now,
                    prompt,
                    generated: generated.max(1),
                    computed: prompt.saturating_add(generated),
                    pending: 1,
                    isolation_key: request.cache.isolation_key,
                };
                let pick = PickRequest {
                    id,
                    fields: decode_fields,
                    extras: &request.extras,
                    held: Some(current),
                    count_held_as_additional: false,
                };
                let decided = match Self::decided(&mut served, config, slots, &hits, pick) {
                    Ok(group) => group,
                    Err(fault) => {
                        keep_served &= self.faulted(&fault);
                        None
                    }
                };
                if keep_served {
                    self.checkin(epoch, served);
                } else {
                    crate::reaper::reap(served);
                }
                return decided.map(|decode| (current, decode));
            }
            RouteMode::Admit { waiter } => waiter,
        };
        let fields = Fields {
            priority: request.priority,
            arrived_at: now,
            prompt,
            generated,
            computed: if continues {
                prompt.saturating_add(generated)
            } else {
                0
            },
            pending: if continues { 1 } else { prompt.max(1) },
            isolation_key: request.cache.isolation_key,
        };

        let first = loop {
            let pick = PickRequest {
                id,
                fields,
                extras: &request.extras,
                held: None,
                count_held_as_additional: false,
            };
            match Self::decided(&mut served, config, slots, &hits, pick) {
                Ok(Some(group)) => break group,
                Ok(None) => {}
                Err(fault) => {
                    keep_served &= self.faulted(&fault);
                }
            }
            // The request waits at the leader, routed nowhere; once it has waited with room past
            // the starvation bound, the schedule it covered decides in its place.
            let Some(waiter) = waiter else {
                if keep_served {
                    self.checkin(epoch, served);
                } else {
                    crate::reaper::reap(served);
                }
                return None;
            };
            let bound = config.scheduler.starvation_timeout;
            if !self.starved_at(waiter, bound, room(slots, prompt), now)
                || !self.take_down(epoch, &mut served, waiter)
            {
                if keep_served {
                    self.checkin(epoch, served);
                } else {
                    crate::reaper::reap(served);
                }
                return None;
            }
        };
        if let Some(waiter) = waiter {
            lock(&self.waits).remove(&waiter);
        }

        let decode = if continues {
            first
        } else {
            // The request as it runs once its prompt is computed and its first token generated.
            let running = Fields {
                generated: 1,
                computed: fields.prompt,
                pending: 1,
                ..fields
            };
            let pick = PickRequest {
                id,
                fields: running,
                extras: &request.extras,
                held: Some(first),
                count_held_as_additional: true,
            };
            match Self::decided(&mut served, config, slots, &hits, pick) {
                Ok(group) => group.unwrap_or(first),
                Err(fault) => {
                    keep_served &= self.faulted(&fault);
                    first
                }
            }
        };

        if keep_served {
            self.checkin(epoch, served);
        } else {
            crate::reaper::reap(served);
        }
        Some((first, decode))
    }

    /// A decision ended in `fault`. Returns `true` when the checked-out instance stays healthy
    /// (refused answer), or `false` when the instance should be dropped and rebuilt.
    fn faulted(&self, fault: &Fault) -> bool {
        warn!(%fault, "the deployment's schedule faulted on the request path");
        if matches!(fault, Fault::Illegal(_)) {
            self.refusals.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    /// Whether the request of waiter number `waiter` has waited with room past `bound` at `now`.
    fn starved_at(
        &self,
        waiter: u64,
        bound: Option<std::time::Duration>,
        room: bool,
        now: u64,
    ) -> bool {
        let Some(bound) = bound else {
            return false;
        };
        let bound = u64::try_from(bound.as_nanos()).unwrap_or(u64::MAX);
        let mut waits = lock(&self.waits);
        waits.retain(|&waiting, wait| waiting == waiter || now.saturating_sub(wait.asked) <= bound);
        if !room {
            waits.remove(&waiter);
            return false;
        }

        match waits.entry(waiter) {
            Entry::Vacant(entry) => {
                entry.insert(Wait {
                    since: now,
                    asked: now,
                });
                false
            }
            Entry::Occupied(mut entry) => {
                let wait = entry.get_mut();
                wait.asked = now;
                now.saturating_sub(wait.since) > bound
            }
        }
    }

    /// Unregisters the starved deployment schedule in `served` and records takedown for `epoch`
    /// so every pooled instance of the same generation falls back consistently.
    fn take_down(&self, epoch: u64, served: &mut Served, waiter: u64) -> bool {
        let registry = &mut served.registry;
        if !(registry.resolves_in_deployment(INTERFACE, KEY) && registry.unregister(INTERFACE, KEY))
        {
            return false;
        }

        warn!(
            waiter,
            "the deployment's schedule faulted on the request path: it left the request of \
             waiter {waiter} unrouted past starvation_timeout; the schedule it covered routes"
        );
        {
            let mut pool = lock(&self.pool);
            if pool.epoch == epoch {
                pool.deployment_taken_down = true;
                for idle in &mut pool.idle {
                    if idle.registry.resolves_in_deployment(INTERFACE, KEY) {
                        let _ = idle.registry.unregister(INTERFACE, KEY);
                    }
                }
            }
        }
        lock(&self.waits).clear();
        true
    }

    fn decided(
        served: &mut Served,
        config: &EngineConfig,
        slots: &[Slot],
        hits: &[u32],
        pick: PickRequest<'_>,
    ) -> Result<Option<usize>, Fault> {
        loop {
            let before = served.registry.taken_down().len();
            let fault = match Self::ask(served, config, slots, hits, pick) {
                Ok(group) => return Ok(group),
                Err(fault) => fault,
            };
            let fell_back = served.registry.taken_down().len() > before
                && served.registry.resolves(INTERFACE, KEY);
            if !fell_back {
                return Err(fault);
            }
            warn!(%fault, "the deployment's schedule faulted on the request path; the one it covered routes");
        }
    }

    fn ask(
        served: &mut Served,
        config: &EngineConfig,
        slots: &[Slot],
        hits: &[u32],
        pick: PickRequest<'_>,
    ) -> Result<Option<usize>, Fault> {
        let PickRequest {
            id,
            fields,
            extras,
            held,
            count_held_as_additional,
        } = pick;
        let unprepared = |reason: String| Fault::Package(registry::Error::Load(reason));
        let mut inputs = Inputs {
            extras: extras.clone(),
            options: hlse::abi::encode(&options(config))
                .map_err(|error| unprepared(format!("encoding schedule options: {error}")))?,
            hits: hits.to_vec(),
            request: id,
            ..Inputs::default()
        };
        let mut groups = Vec::with_capacity(slots.len());
        for (index, slot) in slots.iter().enumerate() {
            let mut held_here = Vec::new();
            let mut load = slot.running;
            if held == Some(index) {
                held_here.push(View::new(ViewId(id), Some(index)));
                if count_held_as_additional {
                    load = load.saturating_add(1);
                }
            }
            let free = slot
                .free
                .map_or(u32::MAX, |free| u32::try_from(free).unwrap_or(u32::MAX));
            groups.push(Group::with_load(index, free, load, held_here));
        }
        inputs.fields.insert(id, fields);

        let request = View::new(ViewId(id), held);
        let budget = budget(config);
        served.host.set_inputs(inputs);

        let started = Instant::now();
        served.registry.take_fuel();
        let mut call = |method: u32, input: &[u8]| {
            served
                .registry
                .lease(INTERFACE, KEY, method, input)
                .map_err(Fault::Package)
        };
        let mut schedule = Stub::<dyn hlse::schedule::Schedule, Fault>::new(&mut call);
        let answer = Brand::new(|brand| {
            let batches = schedule.pick(
                brand.candidates(vec![request]),
                brand.candidates(groups),
                budget.clone(),
            );
            batches
                .into_iter()
                .map(|batch| {
                    let work = batch
                        .work
                        .into_iter()
                        .map(|work| (brand.integer(work.request), work.tokens))
                        .collect();
                    (brand.integer(batch.group), work)
                })
                .collect::<Vec<_>>()
        });
        let failure = schedule.failure();
        let fuel = served.registry.take_fuel();
        let routed = match failure {
            Some(fault) => Err(fault),
            None => checked(answer, id, fields.pending, held.is_some(), &budget),
        };
        crate::scheduler::cost::ROUTES.add(fuel, started);
        routed
    }
}

/// The group a routing answer places the request in, the groups by the slots' positions: the
/// one request (lent alone, so picked at most once) computes no more than its `pending` tokens,
/// and, when it `runs` on a group, within `budget`. `None` when the answer places it nowhere.
///
/// The bounds are the scheduler's own (`scheduler::package::checked`): a request that waits,
/// as a new request does when it is routed, starts its admission with its work, which computes
/// nothing in the step, so the budget does not bound it, and its first chunk may hold more
/// tokens than a step computes.
///
/// # Errors
///
/// [`Fault::Illegal`] naming the first value the interface does not allow, stated as a
/// scheduler's step states it of request `id`.
fn checked(
    answer: Vec<(usize, Vec<(usize, NonZeroU32)>)>,
    id: u64,
    pending: u32,
    runs: bool,
    budget: &Budget,
) -> Result<Option<usize>, Fault> {
    let mut found = None;
    for (group, work) in answer {
        for (_, tokens) in work {
            if tokens.get() > pending {
                return Err(Fault::Illegal(format!(
                    "{tokens} tokens of request {id}, which has {pending} pending"
                )));
            }
            if runs && (tokens.get() > budget.tokens || budget.requests == 0) {
                return Err(Fault::Illegal(format!(
                    "{tokens} tokens of request {id} in a step whose budget is {} of {}",
                    budget.tokens, budget.requests
                )));
            }
            found.get_or_insert(group);
        }
    }
    Ok(found)
}

fn options(config: &EngineConfig) -> Options {
    let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
    Options {
        model: config.model.model.clone(),
        max_model_len: config.model.max_model_len,
        max_num_batched_tokens: budget(config).tokens,
        max_running_requests: count(config.max_running_requests.get()),
        chunked_prefill_size: config
            .scheduler
            .chunked_prefill_size
            .map_or(u32::MAX, |size| count(size.get())),
        tensor_parallel_size: count(config.parallel.tensor_parallel_size.get()),
        data_parallel_size: count(config.parallel.data_parallel_size.get()),
        balance_abs_threshold: count(config.scheduler.balance_abs_threshold),
        balance_rel_threshold: config.scheduler.balance_rel_threshold,
        extra: std::collections::BTreeMap::new(),
    }
}

fn budget(config: &EngineConfig) -> Budget {
    let tokens = config.max_num_batched_tokens.map_or(
        config.scheduler.max_num_batched_tokens,
        std::num::NonZeroUsize::get,
    );
    Budget {
        tokens: u32::try_from(tokens.max(1)).unwrap_or(u32::MAX),
        requests: u32::MAX,
        buckets: Vec::new(),
    }
}

/// Whether some slot has room for a request's `prompt` tokens: its free positions hold them, as
/// a schedule's admission reserves them (`hlse::schedule::Packing::admit_waiting`), or it
/// states none (a slot that does not report them has room). The free positions are whole pages'
/// ([`Slot::free`]), so they hold the prompt exactly when its pages fit in the free ones.
fn room(slots: &[Slot], prompt: u32) -> bool {
    slots
        .iter()
        .any(|slot| slot.free.is_none_or(|free| free >= u64::from(prompt)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(id: u64, prompt: u32) -> GenerationRequest {
        GenerationRequest {
            trace: 0,
            request_id: proto::request::RequestId(id),
            prompt_token_ids: (0..prompt).collect(),
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: BTreeMap::new(),
        }
    }

    fn slots(running: &[u32]) -> Vec<Slot> {
        running
            .iter()
            .zip(0u32..)
            .map(|(&running, scheduler)| Slot {
                key: (0, scheduler),
                running,
                free: None,
            })
            .collect()
    }

    #[test]
    fn builtin_arrival_rotates_equally_loaded_slots_and_prefers_least_loaded() {
        let mut router = Router::default();
        let config = testkit::serving::launch().engine_config;
        let packages = (&*config.builtins, None);

        let idle: Vec<Option<(usize, usize)>> = (1..=4)
            .map(|id| {
                router.route(
                    &config,
                    packages,
                    &request(id, 40),
                    &slots(&[0, 0]),
                    Some(id),
                )
            })
            .collect();
        assert_eq!(
            idle,
            [Some((0, 0)), Some((1, 1)), Some((0, 0)), Some((1, 1))]
        );

        let busy = router.route(
            &config,
            packages,
            &request(9, 40),
            &slots(&[3, 1, 2]),
            Some(9),
        );
        assert_eq!(busy, Some((1, 1)));
    }

    /// A prompt longer than a step's token budget is routed: its first chunk starts its
    /// admission, which the budget does not bound, and the scheduler then computes it in chunks.
    /// A deployment that states no chunk size gives the built-in schedule a first chunk of the
    /// whole prompt.
    #[test]
    fn a_prompt_longer_than_the_step_budget_is_routed() {
        let mut router = Router::default();
        let mut config = testkit::serving::launch().engine_config;
        config.scheduler.chunked_prefill_size = None;
        let packages = (&*config.builtins, None);
        let prompt = budget(&config).tokens * 2;

        let routed = router.route(
            &config,
            packages,
            &request(1, prompt),
            &slots(&[0, 1]),
            Some(1),
        );
        assert_eq!(routed, Some((0, 0)));
    }

    /// The testkit's deployment, whose schedule (`Ranked`) asks one token more than a request of
    /// priority -2 has pending, and starts every other waiting request on the first group.
    fn ranked() -> Package {
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/crates/testkit/tests/deployment");
        Package {
            directory: directory.to_string_lossy().into_owned(),
            digest: String::new(),
            kernels: proto::config::Kernels::new(),
        }
    }

    /// A routing answer the interface refuses is counted and routes nothing, and the request
    /// waits; once it has waited past `starvation_timeout`, the deployment's schedule is at fault
    /// and the built-in one it covered routes the request and every request after it.
    #[test]
    fn a_refused_route_is_counted_and_a_starved_request_is_routed_by_the_builtin_schedule() {
        let mut config = testkit::serving::launch().engine_config;
        let (builtins, deployment) = ((*config.builtins).clone(), ranked());
        let packages = (&builtins, Some(&deployment));
        let mut router = Router::default();
        // The built-in schedule routes to the least loaded slot, 1; `Ranked` starts on slot 0.
        let loaded = slots(&[3, 1]);
        // A prompt within the step's budget of 32 tokens even with the token `Ranked` adds.
        let mut excess = request(2, 16);
        excess.priority = -2;

        config.scheduler.starvation_timeout = Some(std::time::Duration::from_secs(3600));
        let routed = router.route(&config, packages, &request(1, 40), &loaded, Some(1));
        assert_eq!(routed, Some((0, 0)), "the deployment's schedule routes");
        assert_eq!(router.take_refusals(), 0);

        // Within the bound, every answer naming the request is refused and counted.
        for _ in 0..2 {
            assert_eq!(
                router.route(&config, packages, &excess, &loaded, Some(2)),
                None
            );
        }
        assert_eq!(router.take_refusals(), 2);

        // Past the bound, the built-in schedule routes the request, and the requests after it.
        config.scheduler.starvation_timeout = Some(std::time::Duration::ZERO);
        let starved = router.route(&config, packages, &excess, &loaded, Some(2));
        assert_eq!(starved, Some((1, 1)), "the built-in schedule routes");
        assert_eq!(router.take_refusals(), 1);
        let next = router.route(&config, packages, &request(3, 40), &loaded, Some(3));
        assert_eq!(next, Some((1, 1)));
        assert_eq!(router.take_refusals(), 0);
    }

    /// The deployment `tests/deployments/starvation`, whose schedule places every request
    /// nowhere.
    fn starvation() -> Package {
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/deployments/starvation");
        Package {
            directory: directory.to_string_lossy().into_owned(),
            digest: String::new(),
            kernels: proto::config::Kernels::new(),
        }
    }

    /// A deployment's schedule that places a request nowhere leaves it waiting while the
    /// starvation bound has not passed; once it has, with a slot that has room, the schedule is
    /// at fault: the one it covered (the built-in one) routes that request and every later one.
    #[test]
    fn a_schedule_that_starves_a_request_gives_way_to_the_one_it_covered() {
        let mut router = Router::default();
        let mut config = testkit::serving::launch().engine_config;
        config.scheduler.starvation_timeout = Some(std::time::Duration::from_millis(200));
        let deployment = starvation();
        let packages = (&*config.builtins, Some(&deployment));

        // Within the bound the request is placed nowhere, asked again and again.
        for now_ms in [0_u64, 100] {
            let routed = router.route_at(
                &config,
                packages,
                &request(1, 40),
                &slots(&[0, 0]),
                Some(1),
                now_ms * 1_000_000,
            );
            assert_eq!(routed, None);
        }

        // Past it, the request is routed, and so is the next one at once.
        let starved = router.route_at(
            &config,
            packages,
            &request(1, 40),
            &slots(&[0, 0]),
            Some(1),
            250 * 1_000_000,
        );
        assert!(starved.is_some());
        let next = router.route_at(
            &config,
            packages,
            &request(2, 40),
            &slots(&[0, 0]),
            Some(2),
            250 * 1_000_000,
        );
        assert!(next.is_some());
    }

    /// A request placed nowhere while no slot has room for its prompt waits for room: the
    /// schedule is not starving it, however long it waits.
    #[test]
    fn a_request_without_room_is_not_starved() {
        let mut router = Router::default();
        let mut config = testkit::serving::launch().engine_config;
        config.scheduler.starvation_timeout = Some(std::time::Duration::from_millis(100));
        let deployment = starvation();
        let packages = (&*config.builtins, Some(&deployment));
        let full = [Slot {
            key: (0, 0),
            running: 4,
            free: Some(0),
        }];

        assert_eq!(
            router.route_at(&config, packages, &request(7, 40), &full, Some(7), 0),
            None
        );
        assert_eq!(
            router.route_at(
                &config,
                packages,
                &request(7, 40),
                &full,
                Some(7),
                150 * 1_000_000,
            ),
            None
        );

        // Once a slot has room, the request's wait counts from then on.
        let roomy = slots(&[0]);
        assert_eq!(
            router.route_at(
                &config,
                packages,
                &request(7, 40),
                &roomy,
                Some(7),
                150 * 1_000_000,
            ),
            None
        );
    }

    /// A slot's free positions that hold fewer tokens than a prompt leave it no room for the
    /// prompt, however many pages of the prompt they would count: the request waits for room, and
    /// the schedule that leaves it unrouted meanwhile is not starving it.
    #[test]
    fn a_slot_whose_free_positions_hold_less_than_the_prompt_has_no_room() {
        let mut router = Router::default();
        let mut config = testkit::serving::launch().engine_config;
        config.scheduler.starvation_timeout = Some(std::time::Duration::from_millis(100));
        let deployment = starvation();
        let packages = (&*config.builtins, Some(&deployment));
        // One free page's positions, and a prompt of four pages.
        let page = config.kv_cache.block_tokens();
        let short = [Slot {
            key: (0, 0),
            running: 1,
            free: Some(u64::from(page)),
        }];
        let prompt = request(7, 4 * page);

        assert_eq!(
            router.route_at(&config, packages, &prompt, &short, Some(7), 0),
            None
        );
        assert_eq!(
            router.route_at(&config, packages, &prompt, &short, Some(7), 150 * 1_000_000,),
            None
        );
    }

    /// Requests that wait at once are held to the starvation bound each by its own wait: a
    /// request that arrives while another has waited with room past the bound is not at fault for
    /// it, and the deployment's schedule keeps deciding it; the request that waited past the
    /// bound gives way to the schedule it covered. Neither request has an identifier, as no
    /// request has one before its submission: the leader's waiter numbers tell them apart.
    #[test]
    fn each_waiting_request_is_held_to_the_bound_by_its_own_wait() {
        let mut router = Router::default();
        let mut config = testkit::serving::launch().engine_config;
        config.scheduler.starvation_timeout = Some(std::time::Duration::from_millis(200));
        let deployment = starvation();
        let packages = (&*config.builtins, Some(&deployment));
        let roomy = slots(&[0]);
        let (waiting, arriving) = (request(0, 40), request(0, 40));

        // The first request waits with room past the bound, asked again within it.
        assert_eq!(
            router.route_at(&config, packages, &waiting, &roomy, Some(1), 0),
            None
        );
        assert_eq!(
            router.route_at(
                &config,
                packages,
                &waiting,
                &roomy,
                Some(1),
                120 * 1_000_000,
            ),
            None
        );

        // The one that arrives now starts its own wait.
        assert_eq!(
            router.route_at(
                &config,
                packages,
                &arriving,
                &roomy,
                Some(2),
                240 * 1_000_000,
            ),
            None
        );
        // The first one starved: the built-in schedule routes it.
        assert!(
            router
                .route_at(
                    &config,
                    packages,
                    &waiting,
                    &roomy,
                    Some(1),
                    240 * 1_000_000,
                )
                .is_some()
        );
    }

    /// Opaque handler-defined `GenerationRequest::extras` flow into the router's `Schedule::pick`
    /// via `Request::extra`, while `isolation_key` remains readable as a fallback.
    #[test]
    fn router_exposes_opaque_request_extras_to_schedule_pick() {
        let config = testkit::serving::launch().engine_config;
        let (builtins, deployment) = ((*config.builtins).clone(), ranked());
        let packages = (&builtins, Some(&deployment));
        let mut router = Router::default();
        let two = slots(&[0, 0]);

        let default_req = request(1, 16);
        assert_eq!(
            router.route(&config, packages, &default_req, &two, Some(1)),
            Some((0, 0)),
            "Ranked defaults to slot 0 without route_group extra"
        );

        let mut tagged = request(2, 16);
        tagged
            .extras
            .insert("route_group".to_owned(), "1".to_owned());
        assert_eq!(
            router.route(&config, packages, &tagged, &two, Some(2)),
            Some((1, 1)),
            "Ranked must read route_group=1 from Request::extra during prefill and decode routing"
        );

        // Host fallback still serves `isolation_key` when not overridden by an explicit extra.
        let host = Host::default();
        let mut inputs = Inputs {
            request: 7,
            extras: BTreeMap::from([("tenant_tier".to_owned(), "gold".to_owned())]),
            ..Inputs::default()
        };
        inputs.fields.insert(
            7,
            Fields {
                isolation_key: Some(99),
                ..Fields::default()
            },
        );
        host.set_inputs(inputs);
        assert_eq!(
            hlse::objects::Scheduler::request_extra(&host, 7, "tenant_tier").as_deref(),
            Some("gold")
        );
        assert_eq!(
            hlse::objects::Scheduler::request_extra(&host, 7, crate::scheduler::ISOLATION_KEY)
                .as_deref(),
            Some("99")
        );
        assert_eq!(
            hlse::objects::Scheduler::request_extra(&host, 7, "absent"),
            None
        );
    }

    fn deployment_package(relative: &str) -> Package {
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
        Package {
            directory: directory.to_string_lossy().into_owned(),
            digest: String::new(),
            kernels: proto::config::Kernels::new(),
        }
    }

    /// `RouterCore::route_held` asks the installed `Schedule::pick` where a live request's decode
    /// phase should run while held on `current` across PD (`LatencySplit`, `DemandSplit`) and
    /// Unified (`Arrival`) schedules, without mutating prefix tables or waiter state.
    #[test]
    fn route_held_re_evaluates_pd_and_unified_schedules_without_prefix_mutation() {
        let config = testkit::serving::launch().engine_config;
        let four = slots(&[2, 2, 1, 3]);

        let mut decoding = request(10, 32);
        decoding.generated_token_ids = vec![101, 102, 103];
        let prefilling = request(11, 32);

        // 1. LatencySplit (2P2D over 4 slots: 0,1 = Prefill; 2,3 = Decode).
        let pd = deployment_package("../../tests/deployments/pd-schedule");
        let router = Router::default();
        let pd_pkgs = (&*config.builtins, Some(&pd));
        for &p_slot in &[0usize, 1] {
            let dec = router
                .core
                .route_held(&config, pd_pkgs, &decoding, &four, p_slot);
            assert!(
                matches!(dec, Some((held, dest)) if held == p_slot && (2..4).contains(&dest)),
                "LatencySplit must move live gen>0 decode off prefill slot {p_slot} to 2..4, got {dec:?}"
            );
            let pre = router
                .core
                .route_held(&config, pd_pkgs, &prefilling, &four, p_slot);
            assert!(
                matches!(pre, Some((held, dest)) if held == p_slot && (2..4).contains(&dest)),
                "LatencySplit must mark gen==0 prefill on prefill slot {p_slot} to transfer to 2..4, got {pre:?}"
            );
        }
        for &d_slot in &[2usize, 3] {
            assert_eq!(
                router
                    .core
                    .route_held(&config, pd_pkgs, &decoding, &four, d_slot),
                Some((d_slot, d_slot)),
                "LatencySplit must keep decode on decode slot {d_slot} with zero jitter"
            );
        }
        assert_eq!(
            router
                .core
                .route_held(&config, pd_pkgs, &decoding, &four, four.len()),
            None,
            "out-of-bounds held slot must return None"
        );
        assert!(
            router.core.cache.read().unwrap().slots.is_empty(),
            "route_held must not mutate the read-only cache mirror"
        );

        // 2. DemandSplit (`tests/deployments/disaggregation` registers `smoothing = 1.0`,
        //    `idle_prefill_share = 0.5`): observing a single decode request (`prompts = 0, decodes = 1`)
        //    with `smoothing = 1.0` adapts immediately to `1P3D` (`slot 0 = Prefill`, `slots 1..4 =
        //    Decode`), so slot 0 moves to least-loaded D slot 2 while slots 1..4 stay resident.
        let disagg = deployment_package("../../tests/deployments/disaggregation");
        let router_disagg = Router::default();
        let disagg_pkgs = (&*config.builtins, Some(&disagg));
        let moved = router_disagg
            .core
            .route_held(&config, disagg_pkgs, &decoding, &four, 0);
        assert!(
            matches!(moved, Some((0, dest)) if (1..4).contains(&dest)),
            "DemandSplit must move live decode off prefill slot 0 to 1..4, got {moved:?}"
        );
        for &d_slot in &[1usize, 2, 3] {
            assert_eq!(
                router_disagg
                    .core
                    .route_held(&config, disagg_pkgs, &decoding, &four, d_slot),
                Some((d_slot, d_slot)),
                "DemandSplit must keep decode resident on decode slot {d_slot}"
            );
        }

        // 3. Built-in Arrival (Unified DP4): every slot keeps its running request resident.
        let router_unified = Router::default();
        let unified_pkgs = (&*config.builtins, None);
        for slot in 0..four.len() {
            assert_eq!(
                router_unified
                    .core
                    .route_held(&config, unified_pkgs, &decoding, &four, slot),
                Some((slot, slot)),
                "Unified Arrival must keep live request resident on slot {slot}"
            );
            assert_eq!(
                router_unified
                    .core
                    .route_held(&config, unified_pkgs, &prefilling, &four, slot),
                Some((slot, slot)),
                "Unified Arrival must keep in-flight prefill resident on slot {slot}"
            );
        }
    }

    /// `RouterCore::route_held` forwards opaque `request.extras` to custom WASM schedules so
    /// policy-free schedules can migrate or retain live requests based on arbitrary extras.
    #[test]
    fn route_held_respects_custom_request_extras_schedule() {
        let config = testkit::serving::launch().engine_config;
        let deployment = ranked();
        let packages = (&*config.builtins, Some(&deployment));
        let router = Router::default();
        let two = slots(&[1, 1]);

        let mut move_req = request(20, 16);
        move_req.generated_token_ids = vec![7, 8];
        move_req
            .extras
            .insert("route_group".to_owned(), "1".to_owned());
        assert_eq!(
            router
                .core
                .route_held(&config, packages, &move_req, &two, 0),
            Some((0, 1)),
            "Ranked must move request with route_group=1 off held slot 0 to slot 1"
        );

        let mut stay_req = request(21, 16);
        stay_req.generated_token_ids = vec![9, 10];
        stay_req
            .extras
            .insert("route_group".to_owned(), "0".to_owned());
        assert_eq!(
            router
                .core
                .route_held(&config, packages, &stay_req, &two, 0),
            Some((0, 0)),
            "Ranked must keep request with route_group=0 resident on held slot 0"
        );
    }

    fn test_scope(root_byte: u8, block_size: u32) -> CacheKeyScope {
        CacheKeyScope {
            computation: [root_byte; 32],
            block_size,
            contexts: vec![storage::key::CacheContextDecl {
                overwrite: false,
                window: 0,
            }],
        }
    }

    fn sync_slot(
        router: &Router,
        replica: u32,
        scheduler: u32,
        scope: &CacheKeyScope,
        reset: bool,
        entries: Vec<(u64, u8)>,
    ) {
        router.core.apply_cache_sync(&wire::CacheSync {
            full_reset: false,
            reporting: None,
            slots: vec![wire::CacheSlotUpdate {
                replica,
                scheduler,
                reset,
                remove: false,
                scope: Some(proto::request::cache_scope_to_wire(scope)),
                entries: entries
                    .into_iter()
                    .map(|(key_prefix, tiers)| wire::CacheEntry {
                        key_prefix,
                        tiers: u32::from(tiers),
                    })
                    .collect(),
            }],
        });
    }

    /// Behavioral test 1 (`HANDOFF.md:464`): a replica with more cached prefix blocks is chosen,
    /// including blocks residing on the host tier (`CACHE_TIER_HOST`).
    #[test]
    fn cache_aware_routes_to_replica_with_more_hits_including_host_tier() {
        let mut router = Router::default();
        let config = testkit::serving::launch().engine_config;
        let cache_aware = deployment_package("../../tests/deployments/cache-aware");
        let packages = (&*config.builtins, Some(&cache_aware));
        let scope = test_scope(7, 16);
        let req = request(1, 64);
        let keys = PromptCacheKeys::compute(&scope, &req.prompt_token_ids, None, 0)
            .expect("prompt keys")
            .context_keys(0)
            .to_vec();
        assert_eq!(keys.len(), 4);

        // Slot 0 has 1 device block; slot 1 has 2 device + 2 host blocks = 4 blocks total.
        sync_slot(
            &router,
            0,
            0,
            &scope,
            true,
            vec![(keys[0], storage::key::CACHE_TIER_DEVICE)],
        );
        sync_slot(
            &router,
            0,
            1,
            &scope,
            true,
            vec![
                (keys[0], storage::key::CACHE_TIER_DEVICE),
                (keys[1], storage::key::CACHE_TIER_DEVICE),
                (keys[2], storage::key::CACHE_TIER_HOST),
                (keys[3], storage::key::CACHE_TIER_HOST),
            ],
        );

        let two = slots(&[1, 1]);
        assert_eq!(
            router.route(&config, packages, &req, &two, Some(1)),
            Some((1, 1))
        );

        // Even after slot 1's device blocks are flushed leaving only host tier, slot 1 still wins.
        sync_slot(
            &router,
            0,
            1,
            &scope,
            false,
            vec![
                (keys[0], storage::key::CACHE_TIER_HOST),
                (keys[1], storage::key::CACHE_TIER_HOST),
            ],
        );
        assert_eq!(
            router.route(&config, packages, &req, &two, Some(2)),
            Some((1, 1))
        );
    }

    /// Behavioral test 2 (`HANDOFF.md:464`): an evicted block (`tiers == 0`) stops contributing
    /// to prefix hits immediately.
    #[test]
    fn evicted_block_stops_hitting_prefix_cache() {
        let mut router = Router::default();
        let config = testkit::serving::launch().engine_config;
        let packages = (&*config.builtins, None);
        let scope = test_scope(9, 16);
        let req = request(1, 64);
        let keys = PromptCacheKeys::compute(&scope, &req.prompt_token_ids, None, 0)
            .expect("prompt keys")
            .context_keys(0)
            .to_vec();

        // Slot 0 holds all 4 blocks; slot 1 holds 3 blocks.
        sync_slot(
            &router,
            0,
            0,
            &scope,
            true,
            keys.iter()
                .map(|&k| (k, storage::key::CACHE_TIER_DEVICE))
                .collect(),
        );
        sync_slot(
            &router,
            0,
            1,
            &scope,
            true,
            keys[..3]
                .iter()
                .map(|&k| (k, storage::key::CACHE_TIER_DEVICE))
                .collect(),
        );
        let two = slots(&[1, 1]);
        assert_eq!(
            router.route(&config, packages, &req, &two, Some(1)),
            Some((0, 0))
        );

        // Evict block 1 from slot 0: slot 0 drops from 64 to 16 hit tokens while slot 1 has 48.
        sync_slot(&router, 0, 0, &scope, false, vec![(keys[1], 0)]);
        assert_eq!(
            router.route(&config, packages, &req, &two, Some(2)),
            Some((1, 1))
        );
    }

    /// Behavioral test 3 (`HANDOFF.md:464`): distinct tenants (`isolation_key`) derive distinct
    /// salted keys and never hit each other's cached blocks.
    #[test]
    fn different_tenants_do_not_hit_each_others_cached_blocks() {
        let mut router = Router::default();
        let config = testkit::serving::launch().engine_config;
        let packages = (&*config.builtins, None);
        let scope = test_scope(11, 16);

        let mut tenant_a = request(1, 64);
        tenant_a.cache.isolation_key = Some(100);
        let mut tenant_b = request(2, 64);
        tenant_b.cache.isolation_key = Some(200);

        let keys_a = PromptCacheKeys::compute(&scope, &tenant_a.prompt_token_ids, Some(100), 0)
            .expect("tenant A keys")
            .all_prefixes();
        sync_slot(
            &router,
            0,
            0,
            &scope,
            true,
            keys_a
                .iter()
                .map(|&k| (k, storage::key::CACHE_TIER_DEVICE))
                .collect(),
        );

        let two = slots(&[2, 0]);
        // Tenant A hits slot 0 (64 tokens > 0) despite slight load difference (within threshold).
        assert_eq!(
            router.route(&config, packages, &tenant_a, &two, Some(1)),
            Some((0, 0))
        );
        // Tenant B gets 0 hits on slot 0 and routes to least-loaded slot 1 instead.
        assert_eq!(router.core.compute_hits(&tenant_b, &two), vec![0, 0]);
        assert_eq!(
            router.route(&config, packages, &tenant_b, &two, Some(2)),
            Some((1, 1))
        );
    }

    /// Behavioral test 4 (`HANDOFF.md:464`): expected blocks (`CACHE_TIER_EXPECTED`) pushed
    /// before prefill completes route a second same-prefix request to the same replica, while
    /// image-bearing requests bypass prefix hashing and route purely by load.
    #[test]
    fn expected_blocks_route_consecutive_same_prefix_and_images_route_by_load() {
        let mut router = Router::default();
        let config = testkit::serving::launch().engine_config;
        let packages = (&*config.builtins, None);
        let scope = test_scope(13, 16);
        let req = request(1, 64);
        let keys = PromptCacheKeys::compute(&scope, &req.prompt_token_ids, None, 0)
            .expect("prompt keys")
            .all_prefixes();

        // Mark all blocks as expected on slot 1 (in-flight prefill of request 1).
        sync_slot(
            &router,
            0,
            1,
            &scope,
            true,
            keys.iter()
                .map(|&k| (k, storage::key::CACHE_TIER_EXPECTED))
                .collect(),
        );
        // Slot 1 has 1 running request (request 1), slot 0 has 0: balanced, so request 2 hits
        // slot 1 via expected blocks.
        let two = slots(&[0, 1]);
        assert_eq!(
            router.route(&config, packages, &req, &two, Some(2)),
            Some((1, 1))
        );

        // An image-bearing request ignores cached/expected text blocks and goes to least-loaded
        // slot 0.
        let mut with_image = request(3, 64);
        with_image
            .multimodal_inputs
            .images
            .push(proto::request::ImageInput {
                digest: [42u8; 32],
                encoded: vec![1, 2, 3],
                position: 0,
                num_positions: 1,
                encoders: Vec::new(),
            });
        assert_eq!(router.core.compute_hits(&with_image, &two), vec![0, 0]);
        assert_eq!(
            router.route(&config, packages, &with_image, &two, Some(3)),
            Some((0, 0))
        );
    }

    /// Behavioral test 5 (`HANDOFF.md:464` & Decision 5): severe load imbalance past
    /// `scheduler_config.{balance_abs_threshold, balance_rel_threshold}` overrides prefix cache
    /// affinity and chooses the least-loaded replica.
    #[test]
    fn severe_load_imbalance_overrides_cache_affinity() {
        let mut router = Router::default();
        let mut config = testkit::serving::launch().engine_config;
        config.scheduler.balance_abs_threshold = 4;
        config.scheduler.balance_rel_threshold = 1.5;
        let cache_aware = deployment_package("../../tests/deployments/cache-aware");
        let packages = (&*config.builtins, Some(&cache_aware));
        let scope = test_scope(17, 16);
        let req = request(1, 64);
        let keys = PromptCacheKeys::compute(&scope, &req.prompt_token_ids, None, 0)
            .expect("prompt keys")
            .all_prefixes();

        sync_slot(
            &router,
            0,
            0,
            &scope,
            true,
            keys.iter()
                .map(|&k| (k, storage::key::CACHE_TIER_DEVICE))
                .collect(),
        );

        // Mild imbalance (`3 - 0 = 3 <= 4`): cache affinity wins on slot 0.
        assert_eq!(
            router.route(&config, packages, &req, &slots(&[3, 0]), Some(1)),
            Some((0, 0))
        );
        // Severe imbalance (`10 - 1 = 9 > 4` AND `10 > 1.5 * 1`): least-loaded slot 1 wins.
        assert_eq!(
            router.route(&config, packages, &req, &slots(&[10, 1]), Some(2)),
            Some((1, 1))
        );
    }

    /// Behavioral test for `HANDOFF.md:1417-1421`: `route_held_batch` evaluates a batch of held
    /// requests sequentially without double-counting the held slot, spreading migrations evenly
    /// across decode replicas instead of piling all of them onto one decode replica.
    #[test]
    fn route_held_batch_spreads_migrations_sequentially_without_double_counting() {
        let config = testkit::serving::launch().engine_config;
        let pd = deployment_package("../../tests/deployments/pd-schedule");
        let packages = (&*config.builtins, Some(&pd));
        let router = Router::default();

        // 4 slots: 0,1 = Prefill (holding 4 active requests), 2,3 = Decode (0 running each).
        let four = slots(&[4, 0, 0, 0]);
        let items: Vec<wire::HeldRouteItem> = (1..=4)
            .map(|id| wire::HeldRouteItem {
                request_id: id,
                priority: 0,
                prompt_len: 32,
                generated_len: 1,
                isolation_key: None,
                extras: HashMap::new(),
                held: 0,
            })
            .collect();

        let results = router
            .core
            .route_held_batch(&config, packages, &four, &items);
        let count_2 = results.iter().filter(|&&dest| dest == Some(2)).count();
        let count_3 = results.iter().filter(|&&dest| dest == Some(3)).count();
        assert_eq!(
            (count_2, count_3),
            (2, 2),
            "4 sequential held migrations over 2 empty decode slots must split 2/2, got {results:?}"
        );
    }

    /// Behavioral test for multi-host `DEP4 + DEP4` (`2` replicas × `4` schedulers = `8` slots):
    /// 1. `CacheMirror` tracks prefix hits independently across `(0, 0..4)` and `(1, 0..4)`;
    /// 2. `Router::route` with disaggregated `pd-schedule` routes concurrent equal-load arrivals
    ///    evenly across all 4 prefill schedulers of Unit 0 (`(0, 0..4)`) AND all 4 decode
    ///    schedulers of Unit 1 (`(1, 0..4)`) with zero single-GPU hot-spotting;
    /// 3. `RouterCore::route_held_batch` spreads 8 active migrations from Unit 0 evenly `2/2/2/2`
    ///    across Unit 1's 4 decode schedulers.
    #[test]
    fn dep4_plus_dep4_eight_slots_balance_prefill_decode_and_held_migrations_across_both_units() {
        let mut router = Router::default();
        let config = testkit::serving::launch().engine_config;
        let pd = deployment_package("../../tests/deployments/pd-schedule");
        let packages = (&*config.builtins, Some(&pd));

        let eight: Vec<Slot> = (0..2u32)
            .flat_map(|replica| {
                (0..4u32).map(move |scheduler| Slot {
                    key: (replica, scheduler),
                    running: 0,
                    free: Some(1 << 20),
                })
            })
            .collect();

        // 1. Cold equal-load burst of 8 requests: must touch all 4 prefill schedulers `(0, 0..4)`
        //    and all 4 decode schedulers `(1, 0..4)` twice each (zero single-GPU piling).
        let mut prefill_counts = [0usize; 4];
        let mut decode_counts = [0usize; 4];
        for id in 1..=8u64 {
            let (prefill, decode) = router
                .route(&config, packages, &request(id, 64), &eight, Some(id))
                .expect("8-slot DEP4+DEP4 route");
            assert!(
                prefill < 4,
                "prefill must land on Unit 0 (0..4), got {prefill}"
            );
            assert!(
                (4..8).contains(&decode),
                "decode must land on Unit 1 (4..8), got {decode}"
            );
            prefill_counts[prefill] += 1;
            decode_counts[decode - 4] += 1;
        }
        assert_eq!(
            prefill_counts,
            [2, 2, 2, 2],
            "8 cold requests must spread evenly across Unit 0's 4 prefill GPUs"
        );
        assert_eq!(
            decode_counts,
            [2, 2, 2, 2],
            "8 cold requests must spread evenly across Unit 1's 4 decode GPUs"
        );

        // 2. CacheMirror prefix hit on `(0, 3)` overrides round-robin among prefill slots while
        //    still handing off decode to Unit 1 `(1, 0..4)`.
        let scope = test_scope(23, 16);
        let cached_req = request(99, 64);
        let keys = PromptCacheKeys::compute(&scope, &cached_req.prompt_token_ids, None, 0)
            .expect("prompt keys")
            .all_prefixes();
        sync_slot(
            &router,
            0,
            3,
            &scope,
            true,
            keys.iter()
                .map(|&k| (k, storage::key::CACHE_TIER_DEVICE))
                .collect(),
        );
        let (hit_p, hit_d) = router
            .route(&config, packages, &cached_req, &eight, Some(99))
            .expect("cache-hit route");
        assert_eq!(hit_p, 3, "prefix hit on (0, 3) must select slot 3");
        assert!(
            (4..8).contains(&hit_d),
            "decode must still target Unit 1 (4..8), got {hit_d}"
        );

        // 3. Batch re-evaluation of 8 active decodes held across Unit 0 (`0..4`) spreads 2/2/2/2
        //    across Unit 1 (`4..8`).
        let held_slots: Vec<Slot> = eight
            .iter()
            .enumerate()
            .map(|(i, s)| Slot {
                running: if i < 4 { 2 } else { 0 },
                ..*s
            })
            .collect();
        let items: Vec<wire::HeldRouteItem> = (0..8u64)
            .map(|i| wire::HeldRouteItem {
                request_id: 200 + i,
                priority: 0,
                prompt_len: 32,
                generated_len: 4,
                isolation_key: None,
                extras: HashMap::new(),
                held: (i % 4) as u32,
            })
            .collect();
        let migrated = router
            .core
            .route_held_batch(&config, packages, &held_slots, &items);
        let mut unit1_counts = [0usize; 4];
        for dest in &migrated {
            let slot = dest.expect("migrated destination");
            assert!(
                (4..8).contains(&slot),
                "migrated decode must land in Unit 1 (4..8), got {slot}"
            );
            unit1_counts[slot - 4] += 1;
        }
        assert_eq!(
            unit1_counts,
            [2, 2, 2, 2],
            "8 held migrations off Unit 0 must split 2/2/2/2 across Unit 1, got {migrated:?}"
        );
    }
}
