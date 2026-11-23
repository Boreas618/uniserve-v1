//! Engine-hosted wasm `Schedule::pick` replica router.
//!
//! The leader daemon never links `wasmtime`. Instead, when a compute request is lowered on an
//! engine process during `HandleBytes`, this module lends the deployment's `Schedule::pick`
//! (defaulting to `evoserve-builtins`'s `arrival`, or overridden by `disaggregation`,
//! `cache-aware`, etc.) the decision of routing over the serving `(replica, scheduler)` slots
//! passed by the daemon, through the interface's stub (`evoserve::interface::Stub`): the one
//! request and the slots, as groups, are the decision's candidates.
//!
//! 1. As a waiting request with its prompt pending: the group of the batch it appears in is the
//!    replica that computes its prompt (routing).
//! 2. As a request running on that group that generated one token and has one pending: the group
//!    of the batch it appears in then is the replica that generates its tokens. A different group
//!    triggers prefill/decode KV handoff (`MigrationCause::Handoff`).
//!
//! A step that places the request nowhere routes nothing: the request waits and is routed again.
//!
//! Maintains an approximate per-scheduler prefix page table (`Prefixes`) so `cache-aware` routes
//! repeated prompts to the replica whose prefix cache holds them.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use proto::config::{EngineConfig, Package};
use proto::request::{GenerationRequest, wire};
use registry::{Budget as Fuel, Module, Registry};
use service::lock;
use tracing::warn;
use evoserve::decision::Brand;
use evoserve::interface::Stub;
use evoserve::options::Options;
use evoserve::request::{Request as View, RequestId as ViewId};
use evoserve::schedule::{Budget, Group, Schedule as _};

/// The interface and key the schedule is registered under.
const INTERFACE: &str = "Schedule";
const KEY: &str = "schedule";

/// The prompt pages remembered per `(replica, scheduler)`, oldest evicted first.
const PREFIX_PAGES: usize = 1 << 16;

/// One serving scheduler slot passed from the leader daemon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Slot {
    pub(super) key: (u32, u32),
    pub(super) running: u32,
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

#[derive(Clone, Copy, Debug, Default)]
struct Fields {
    priority: i32,
    arrived_at: u64,
    generated: u32,
    pending: u32,
    /// The isolation key of the request's cache, which names its tenant.
    isolation_key: Option<u64>,
}

#[derive(Debug, Default)]
struct Inputs {
    fields: HashMap<u64, Fields>,
    options: Vec<u8>,
    hits: Vec<u32>,
    request: u64,
}

#[derive(Clone, Default)]
pub(super) struct Host {
    inputs: Arc<Mutex<Inputs>>,
}

impl Host {
    fn set_inputs(&self, inputs: Inputs) {
        *lock(&self.inputs) = inputs;
    }
}

impl evoserve::objects::RequestStoreObject for Host {
    fn field(&self, request: u64, field: u32) -> u64 {
        let inputs = lock(&self.inputs);
        let Some(fields) = inputs.fields.get(&request) else {
            return 0;
        };
        match field {
            0 => i64::from(fields.priority) as u64,
            1 | 2 => fields.arrived_at,
            3 => u64::from(fields.generated),
            4 => u64::from(fields.pending),
            _ => 0,
        }
    }

    fn output(&self, _request: u64, _name: &str) -> Vec<f32> {
        Vec::new()
    }

    fn extra(&self, request: u64, name: &str) -> Option<String> {
        if name != crate::scheduler::ISOLATION_KEY {
            return None;
        }
        let inputs = lock(&self.inputs);
        let key = inputs.fields.get(&request)?.isolation_key?;
        Some(key.to_string())
    }
}

/// A schedule reads the time on the clock its request's instants are stated in: the router's.
impl evoserve::objects::ClockObject for Host {
    fn now(&self) -> u64 {
        now()
    }
}

impl evoserve::objects::QueueObject for Host {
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
}

struct RouteStats;

impl registry::InterfaceBackend for RouteStats {
    fn interface(&self) -> &'static str {
        <dyn evoserve::objects::StatsObject as evoserve::interface::Interface>::NAME
    }

    fn access(&self, method: u32) -> registry::Access {
        <dyn evoserve::objects::StatsObject as evoserve::interface::Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(registry::Access::Write)
    }

    fn call(
        &mut self,
        handles: &mut registry::Handles<registry::ObjectEntry>,
        _handle: registry::Handle,
        method: u32,
        input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        match method {
            0 => {
                let (name,): (String,) = evoserve::abi::decode(input)?;
                // The series is the instance's until it ends.
                let handle = handles
                    .lend(
                        <dyn evoserve::objects::SeriesObject as evoserve::interface::Interface>::NAME,
                        registry::ObjectEntry::Payload(Box::new(name)),
                        registry::Extent::whole(),
                        registry::Access::Read,
                        registry::Term::Mount,
                    )
                    .map_err(|fault| evoserve::Error::new(fault.to_string()))?;
                registry::ok_reply(&handle)
            }
            1 => {
                let (_kind, _message, _value): (u32, Vec<u8>, f64) = evoserve::abi::decode(input)?;
                registry::ok_reply(&())
            }
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct RouteSeries;

impl registry::InterfaceBackend for RouteSeries {
    fn interface(&self) -> &'static str {
        <dyn evoserve::objects::SeriesObject as evoserve::interface::Interface>::NAME
    }

    fn access(&self, method: u32) -> registry::Access {
        <dyn evoserve::objects::SeriesObject as evoserve::interface::Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(registry::Access::Read)
    }

    fn call(
        &mut self,
        _handles: &mut registry::Handles<registry::ObjectEntry>,
        _handle: registry::Handle,
        method: u32,
        input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        match method {
            0 => {
                let (_window_ns, _quantile): (u64, f64) = evoserve::abi::decode(input)?;
                registry::ok_reply(&f64::NAN)
            }
            1 => {
                let (_window_ns,): (u64,) = evoserve::abi::decode(input)?;
                registry::ok_reply(&f64::NAN)
            }
            2 => {
                let (_window_ns,): (u64,) = evoserve::abi::decode(input)?;
                registry::ok_reply(&0.0_f64)
            }
            3 => {
                let (_window_ns,): (u64,) = evoserve::abi::decode(input)?;
                registry::ok_reply(&f64::NAN)
            }
            4 => {
                let (_window_ns,): (u64,) = evoserve::abi::decode(input)?;
                registry::ok_reply(&0_u64)
            }
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

/// The registry a router routes with, of one generation's modules.
pub(super) struct Served {
    /// The built-in packages and the deployment's package the registry's modules are built from.
    packages: (Package, Option<Package>),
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
    pub(super) fn prepare(
        host: Host,
        packages: (Package, Option<Package>),
        (built, module): (&Module, Option<&Module>),
    ) -> Result<Self, String> {
        let mut objects = registry::Objects::new();
        objects.register_service::<dyn evoserve::objects::QueueObject>(
            Box::new(host.clone()),
            registry::Access::Read,
        );
        objects.register_service::<dyn evoserve::objects::RequestStoreObject>(
            Box::new(host.clone()),
            registry::Access::Read,
        );
        objects.register_service::<dyn evoserve::objects::ClockObject>(
            Box::new(host),
            registry::Access::Read,
        );
        objects.register_backend_service(RouteStats, registry::Access::Write);
        objects.register_backend(RouteSeries);
        let registry = Registry::with_builtins(built, module, objects, Fuel::DAEMON)
            .map_err(|err| err.to_string())?;
        Ok(Self { packages, registry })
    }
}

/// Engine-hosted replica router running the deployment's `Schedule::pick` over serving slots.
#[derive(Default)]
pub(super) struct Router {
    served: Option<Served>,
    host: Host,
    prefixes: HashMap<(u32, u32), Prefixes>,
}

impl Router {
    /// Drops the loaded schedule registry so the next request reloads the active deployment module
    /// (called on generation `Switch` / `Rollback`). Keeps approximate prefix records intact.
    pub(super) fn clear(&mut self) {
        self.served = None;
    }

    /// What a registry of this router is instantiated over: its host, which a program update
    /// prepares the router's next registry with beside serving ([`Served::prepare`]).
    pub(super) fn preparation(&self) -> Host {
        self.host.clone()
    }

    /// Routes with `served` from the next request on, prepared beside serving
    /// ([`Served::prepare`]), and returns the registry it replaces, which the caller drops
    /// outside the router's lock (`crate::reaper`).
    #[must_use]
    pub(super) fn install(&mut self, served: Served) -> Option<Served> {
        self.served.replace(served)
    }

    /// Ensures the registry of the serving generation's built-in packages `builtins` and
    /// deployment's `package` is loaded, building their modules if needed.
    fn ensure_loaded(
        &mut self,
        (builtins, package): (&Package, Option<&Package>),
    ) -> Result<&mut Served, String> {
        let packages = (builtins.clone(), package.cloned());
        let needs_load = self
            .served
            .as_ref()
            .is_none_or(|served| served.packages != packages);
        if needs_load {
            let built: Module = crate::package::module(builtins).map_err(|err| err.to_string())?;
            let module: Option<Module> = match package {
                None => None,
                Some(pkg) => Some(crate::package::module(pkg).map_err(|err| err.to_string())?),
            };
            let host = self.host.clone();
            self.served = Some(Served::prepare(host, packages, (&built, module.as_ref()))?);
        }
        self.served
            .as_mut()
            .ok_or_else(|| "router registry unavailable".to_owned())
    }

    /// Routes `request` over `slots` with the schedule of the serving generation's `packages` (its
    /// built-in packages and its deployment's package), returning `(prefill_slot_index,
    /// decode_slot_index)` into `slots`, or `None` if `slots` is empty or the schedule faults /
    /// declines.
    pub(super) fn route(
        &mut self,
        config: &EngineConfig,
        packages: (&Package, Option<&Package>),
        request: &GenerationRequest,
        slots: &[Slot],
    ) -> Option<(usize, usize)> {
        if slots.is_empty() {
            return None;
        }
        let page = config.kv_cache.block_tokens().max(1);
        let chain = chain(&request.prompt_token_ids, page);
        let hits: Vec<u32> = slots
            .iter()
            .map(|slot| {
                self.prefixes
                    .get(&slot.key)
                    .map_or(0, |prefix| prefix.hit(&chain))
                    .saturating_mul(page)
            })
            .collect();

        if let Err(err) = self.ensure_loaded(packages) {
            warn!(%err, "loading deployment schedule for routing failed");
            return None;
        }
        let id = request.request_id.0.max(1);
        let continues = request.lend.is_some() || !request.generated_token_ids.is_empty();
        let generated = u32::try_from(request.generated_token_ids.len()).unwrap_or(u32::MAX);
        let prompt = u32::try_from(request.prompt_token_ids.len()).unwrap_or(u32::MAX);
        let fields = Fields {
            priority: request.priority,
            arrived_at: now(),
            generated,
            pending: if continues { 1 } else { prompt.max(1) },
            isolation_key: request.cache.isolation_key,
        };

        let first = match self.decided(config, slots, &hits, id, fields, None) {
            Ok(group) => group?,
            Err(fault) => {
                warn!(%fault, "the deployment's schedule faulted on the request path");
                self.served = None;
                return None;
            }
        };

        let decode = if continues {
            first
        } else {
            let running = Fields {
                generated: 1,
                pending: 1,
                ..fields
            };
            match self.decided(config, slots, &hits, id, running, Some(first)) {
                Ok(group) => group.unwrap_or(first),
                Err(fault) => {
                    warn!(%fault, "the deployment's schedule faulted on the request path");
                    self.served = None;
                    first
                }
            }
        };

        for index in [first, decode] {
            self.prefixes
                .entry(slots[index].key)
                .or_default()
                .insert(&chain);
        }
        Some((first, decode))
    }

    /// [`Self::ask`], and again after each call that ended without an answer: the call's lease
    /// expired and the mount point fell back, so the implementation it covered decides, as long
    /// as one is mounted. Each fault unmounts one registration, so the asking ends.
    fn decided(
        &mut self,
        config: &EngineConfig,
        slots: &[Slot],
        hits: &[u32],
        id: u64,
        fields: Fields,
        held: Option<usize>,
    ) -> Result<Option<usize>, String> {
        loop {
            let unmounted = |served: Option<&Served>| {
                served.map_or(0, |served| served.registry.taken_down().len())
            };
            let before = unmounted(self.served.as_ref());
            let fault = match self.ask(config, slots, hits, id, fields, held) {
                Ok(group) => return Ok(group),
                Err(fault) => fault,
            };
            let fell_back = unmounted(self.served.as_ref()) > before
                && self
                    .served
                    .as_ref()
                    .is_some_and(|served| served.registry.resolves(INTERFACE, KEY));
            if !fell_back {
                return Err(fault);
            }
            warn!(%fault, "the deployment's schedule faulted on the request path; the one it covered routes");
        }
    }

    fn ask(
        &mut self,
        config: &EngineConfig,
        slots: &[Slot],
        hits: &[u32],
        id: u64,
        fields: Fields,
        held: Option<usize>,
    ) -> Result<Option<usize>, String> {
        let mut inputs = Inputs {
            options: evoserve::abi::encode(&options(config))
                .map_err(|error| format!("encoding schedule options: {error}"))?,
            hits: hits.to_vec(),
            request: id,
            ..Inputs::default()
        };
        let mut groups = Vec::with_capacity(slots.len());
        for (index, slot) in slots.iter().enumerate() {
            let mut held_here = Vec::new();
            let mut load = u32::try_from(slot.running).unwrap_or(u32::MAX);
            if held == Some(index) {
                held_here.push(View::new(ViewId(id), Some(index)));
                load = load.saturating_add(1);
            }
            let free = slot
                .free
                .map_or(u32::MAX, |free| u32::try_from(free).unwrap_or(u32::MAX));
            groups.push(Group::with_load(index, free, load, held_here));
        }
        inputs.fields.insert(id, fields);

        // The one request, waiting or running on the group that holds it, and the slots as
        // groups are the routing decision's candidates.
        let request = View::new(ViewId(id), held);
        let budget = budget(config);
        self.host.set_inputs(inputs);

        let served = self
            .served
            .as_mut()
            .ok_or_else(|| "router registry unavailable".to_owned())?;
        // The decision's host time and fuel, from its lend to its checked answer, go to the
        // process's routing account (`scheduler::cost::ROUTES`); what the registry ran before
        // (its `main`s) is not this decision's fuel.
        let started = Instant::now();
        served.registry.take_fuel();
        let mut call = |method: u32, input: &[u8]| {
            served
                .registry
                .lease(INTERFACE, KEY, method, input)
                .map_err(|error| evoserve::Error::new(error.to_string()))
        };
        let mut schedule =
            Stub::<dyn evoserve::schedule::Schedule, evoserve::Error>::new(&mut call);
        let answer = Brand::new(|brand| {
            let batches = schedule.pick(
                brand.lend(vec![request]),
                brand.lend(groups),
                budget.clone(),
            );
            batches
                .into_iter()
                .map(|batch| {
                    let work = batch
                        .work
                        .into_iter()
                        .map(|work| (brand.index(work.request), work.tokens))
                        .collect();
                    (brand.index(batch.group), work)
                })
                .collect::<Vec<_>>()
        });
        let failure = schedule.failure();
        let fuel = served.registry.take_fuel();
        let routed = match failure {
            Some(failure) => Err(failure.to_string()),
            None => checked(answer, fields.pending, &budget),
        };
        crate::scheduler::cost::ROUTES.add(fuel, started);
        routed
    }
}

/// The group a routing answer places the request in, the groups by the slots' positions: the
/// one request (lent alone, so picked at most once) computes no more than its `pending` tokens,
/// within `budget`. `None` when the answer places it nowhere.
fn checked(
    answer: Vec<(usize, Vec<(usize, NonZeroU32)>)>,
    pending: u32,
    budget: &Budget,
) -> Result<Option<usize>, String> {
    let mut found = None;
    for (group, work) in answer {
        for (_, tokens) in work {
            if tokens.get() > pending {
                return Err(format!(
                    "{tokens} tokens of a request which has {pending} pending"
                ));
            }
            if tokens.get() > budget.tokens || budget.requests == 0 {
                return Err(format!(
                    "{tokens} tokens of one request in a step whose budget is {} of {}",
                    budget.tokens, budget.requests
                ));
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

fn now() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

fn chain(tokens: &[u32], page: u32) -> Vec<u64> {
    let page = page as usize;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    tokens
        .chunks_exact(page)
        .map(|chunk| {
            chunk.hash(&mut hasher);
            hasher.finish()
        })
        .collect()
}

#[derive(Debug, Default)]
struct Prefixes {
    held: HashSet<u64>,
    order: VecDeque<u64>,
}

impl Prefixes {
    fn hit(&self, chain: &[u64]) -> u32 {
        let held = chain
            .iter()
            .take_while(|page| self.held.contains(page))
            .count();
        u32::try_from(held).unwrap_or(u32::MAX)
    }

    fn insert(&mut self, chain: &[u64]) {
        for &page in chain {
            if self.held.insert(page) {
                self.order.push_back(page);
            }
        }
        while self.order.len() > PREFIX_PAGES {
            if let Some(oldest) = self.order.pop_front() {
                self.held.remove(&oldest);
            }
        }
    }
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
        let packages = (&config.builtins, None);

        let idle: Vec<Option<(usize, usize)>> = (1..=4)
            .map(|id| router.route(&config, packages, &request(id, 40), &slots(&[0, 0])))
            .collect();
        assert_eq!(
            idle,
            [Some((0, 0)), Some((1, 1)), Some((0, 0)), Some((1, 1))]
        );

        let busy = router.route(&config, packages, &request(9, 40), &slots(&[3, 1, 2]));
        assert_eq!(busy, Some((1, 1)));
    }

    #[test]
    fn prefixes_track_leading_prompt_pages() {
        let mut held = Prefixes::default();
        held.insert(&chain(&(0..64).collect::<Vec<_>>(), 16));

        let longer: Vec<u32> = (0..80).collect();
        assert_eq!(held.hit(&chain(&longer, 16)), 4);
        let shared: Vec<u32> = (0..40).chain(100..140).collect();
        assert_eq!(held.hit(&chain(&shared, 16)), 2);
        let other: Vec<u32> = (1..65).collect();
        assert_eq!(held.hit(&chain(&other, 16)), 0);
    }
}
