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
//! Maintains an approximate per-scheduler prefix page table (`Prefixes`) so `cache-aware` routes
//! repeated prompts to the replica whose prefix cache holds them.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use proto::config::{EngineConfig, Package};
use proto::request::{GenerationRequest, wire};
use registry::{Budget as Fuel, Module, Registry};
use service::lock;
use tracing::warn;

use crate::scheduler::Fault;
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

/// The fields of the one request a routing decision is lent (`evoserve::request::Request`): a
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

/// The object table of a routing schedule's instance: what every host lends
/// (`crate::stats::objects`), with the one request being routed and the slots' options and
/// prefix hits (`RequestStore`, `Queue`).
pub(super) fn objects(host: &Host) -> registry::Objects {
    let mut objects = crate::stats::objects();
    objects.register_service::<dyn evoserve::objects::QueueObject>(
        Box::new(host.clone()),
        registry::Access::Read,
    );
    objects.register_service::<dyn evoserve::objects::RequestStoreObject>(
        Box::new(host.clone()),
        registry::Access::Read,
    );
    objects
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
        let registry = Registry::with_builtins(built, module, objects(&host), Fuel::DAEMON)
            .map_err(|err| err.to_string())?;
        Ok(Self { packages, registry })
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

/// Engine-hosted replica router running the deployment's `Schedule::pick` over serving slots.
#[derive(Default)]
pub(super) struct Router {
    served: Option<Served>,
    host: Host,
    prefixes: HashMap<(u32, u32), Prefixes>,
    /// By the leader's waiter number, the requests whose routing answers routed nothing so far.
    waits: HashMap<u64, Wait>,
    /// The routing answers the interface refused since [`Self::take_refusals`] last took them.
    refusals: u64,
}

impl Router {
    /// Drops the loaded schedule registry so the next request reloads the active deployment module
    /// (called on generation `Switch` / `Rollback`). Keeps approximate prefix records intact; the
    /// waits start over, each schedule being at fault only for the waits it caused.
    pub(super) fn clear(&mut self) {
        self.served = None;
        self.waits.clear();
    }

    /// The routing answers the interface refused since the last call: the process states them
    /// in its metrics as the scheduler states the refusals of its steps.
    pub(super) fn take_refusals(&mut self) -> u64 {
        std::mem::take(&mut self.refusals)
    }

    /// What a registry of this router is instantiated over: its host, which a program update
    /// prepares the router's next registry with beside serving ([`Served::prepare`]).
    pub(super) fn preparation(&self) -> Host {
        self.host.clone()
    }

    /// Routes with `served` from the next request on, prepared beside serving
    /// ([`Served::prepare`]), and returns the registry it replaces, which the caller drops
    /// outside the router's lock (`crate::reaper`). The waits start over, each schedule being at
    /// fault only for the waits it caused.
    #[must_use]
    pub(super) fn install(&mut self, served: Served) -> Option<Served> {
        self.waits.clear();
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
    /// decode_slot_index)` into `slots`.
    ///
    /// `None` routes nothing, and the caller holds the request and asks again: `slots` is empty,
    /// the schedule does not load, or its answer places the request nowhere, is refused (counted,
    /// with no effect) or faults. Past `starvation_timeout` since the first answer that left the
    /// request unrouted, each one leaving it so while a slot had room for its prompt, the
    /// deployment's registration is taken down and the schedule it covered routes the request in
    /// this call. A refused or faulting decision of the generating replica
    /// generates the request where its prompt is computed.
    ///
    /// `waiter` is the number the leader gives the request while it holds it and asks again,
    /// distinct among the requests it routes, under which the request's wait is counted. `None`
    /// asks once (the route a request's lowering proposes): an answer that leaves the request
    /// unrouted starts no wait, which the leader's asks count from their first.
    pub(super) fn route(
        &mut self,
        config: &EngineConfig,
        packages: (&Package, Option<&Package>),
        request: &GenerationRequest,
        slots: &[Slot],
        waiter: Option<u64>,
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
            arrived_at: registry::clock::now(),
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
            match self.decided(config, slots, &hits, id, fields, None) {
                Ok(Some(group)) => break group,
                Ok(None) => {}
                Err(fault) => self.faulted(&fault),
            }
            // The request waits at the leader, routed nowhere; once it has waited with room past
            // the starvation bound, the schedule it covered decides in its place.
            let Some(waiter) = waiter else {
                return None;
            };
            let bound = config.scheduler.starvation_timeout;
            if !self.starved(waiter, bound, room(slots, prompt)) || !self.take_down(waiter) {
                return None;
            }
        };
        if let Some(waiter) = waiter {
            self.waits.remove(&waiter);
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
            match self.decided(config, slots, &hits, id, running, Some(first)) {
                Ok(group) => group.unwrap_or(first),
                Err(fault) => {
                    self.faulted(&fault);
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

    /// A decision ended in `fault`, which routes nothing. A refused answer is counted and leaves
    /// the serving instance whole, as a scheduler's step leaves it; any other fault drops the
    /// registry, so the next decision loads the module again.
    fn faulted(&mut self, fault: &Fault) {
        warn!(%fault, "the deployment's schedule faulted on the request path");
        if matches!(fault, Fault::Illegal(_)) {
            self.refusals = self.refusals.saturating_add(1);
        } else {
            self.served = None;
        }
    }

    /// Whether the request of waiter number `waiter`, which a decision just left unrouted while a
    /// slot had `room` for it or not, has waited with room past `bound` since the first answer
    /// that left it so. The first
    /// such answer starts its wait; an answer while no slot has room ends it, as the request then
    /// waits for room, which no schedule can give it. A wait the leader has not asked about for
    /// longer than `bound` is forgotten: its request no longer waits for a route (it was answered
    /// or ended), as the leader asks about a request it holds every few milliseconds.
    fn starved(&mut self, waiter: u64, bound: std::time::Duration, room: bool) -> bool {
        // The base's clock, monotone within the process, on which every wait is stated.
        let now = registry::clock::now();
        let bound = u64::try_from(bound.as_nanos()).unwrap_or(u64::MAX);
        self.waits
            .retain(|&waiting, wait| waiting == waiter || now.saturating_sub(wait.asked) <= bound);
        if !room {
            self.waits.remove(&waiter);
            return false;
        }

        match self.waits.entry(waiter) {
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

    /// The starvation bound's fault of the deployment's schedule, which left the request of
    /// waiter number `waiter` unrouted past it: its registration is taken down in the router's
    /// registry, so the schedule it covered decides from now on, and every wait starts over under
    /// it. `false` when no registration of the deployment's serves, which leaves the request
    /// waiting.
    fn take_down(&mut self, waiter: u64) -> bool {
        let Some(served) = self.served.as_mut() else {
            return false;
        };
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
        self.waits.clear();
        true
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
    ) -> Result<Option<usize>, Fault> {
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
    ) -> Result<Option<usize>, Fault> {
        // What the base could not prepare is no answer of the schedule's: it routes nothing, and
        // the next decision loads the registry again.
        let unprepared = |reason: String| Fault::Package(registry::Error::Load(reason));
        let mut inputs = Inputs {
            options: evoserve::abi::encode(&options(config))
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
            .ok_or_else(|| unprepared("router registry unavailable".to_owned()))?;
        // The decision's host time and fuel, from its lend to its checked answer, go to the
        // process's routing account (`scheduler::cost::ROUTES`); what the registry ran before
        // (its `main`s) is not this decision's fuel.
        let started = Instant::now();
        served.registry.take_fuel();
        // Each call's failure is a `Fault::Package`, and each value outside the interface that
        // the stub refuses a `Fault::Illegal`, as on a scheduler's step.
        let mut call = |method: u32, input: &[u8]| {
            served
                .registry
                .lease(INTERFACE, KEY, method, input)
                .map_err(Fault::Package)
        };
        let mut schedule = Stub::<dyn evoserve::schedule::Schedule, Fault>::new(&mut call);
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
/// a schedule's admission reserves them (`evoserve::schedule::Packing::admit_waiting`), or it
/// states none (a slot that does not report them has room). The free positions are whole pages'
/// ([`Slot::free`]), so they hold the prompt exactly when its pages fit in the free ones.
fn room(slots: &[Slot], prompt: u32) -> bool {
    slots
        .iter()
        .any(|slot| slot.free.is_none_or(|free| free >= u64::from(prompt)))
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
        let packages = (&config.builtins, None);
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
        let (builtins, deployment) = (config.builtins.clone(), ranked());
        let packages = (&builtins, Some(&deployment));
        let mut router = Router::default();
        // The built-in schedule routes to the least loaded slot, 1; `Ranked` starts on slot 0.
        let loaded = slots(&[3, 1]);
        // A prompt within the step's budget of 32 tokens even with the token `Ranked` adds.
        let mut excess = request(2, 16);
        excess.priority = -2;

        config.scheduler.starvation_timeout = std::time::Duration::from_secs(3600);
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
        config.scheduler.starvation_timeout = std::time::Duration::ZERO;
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
        config.scheduler.starvation_timeout = std::time::Duration::from_millis(200);
        let deployment = starvation();
        let packages = (&config.builtins, Some(&deployment));

        // Within the bound the request is placed nowhere, asked again and again.
        for _ in 0..2 {
            let routed = router.route(&config, packages, &request(1, 40), &slots(&[0, 0]), Some(1));
            assert_eq!(routed, None);
        }

        // Past it, the request is routed, and so is the next one at once.
        std::thread::sleep(std::time::Duration::from_millis(250));
        let starved = router.route(&config, packages, &request(1, 40), &slots(&[0, 0]), Some(1));
        assert!(starved.is_some());
        let next = router.route(&config, packages, &request(2, 40), &slots(&[0, 0]), Some(2));
        assert!(next.is_some());
    }

    /// A request placed nowhere while no slot has room for its prompt waits for room: the
    /// schedule is not starving it, however long it waits.
    #[test]
    fn a_request_without_room_is_not_starved() {
        let mut router = Router::default();
        let mut config = testkit::serving::launch().engine_config;
        config.scheduler.starvation_timeout = std::time::Duration::from_millis(100);
        let deployment = starvation();
        let packages = (&config.builtins, Some(&deployment));
        let full = [Slot {
            key: (0, 0),
            running: 4,
            free: Some(0),
        }];

        assert_eq!(
            router.route(&config, packages, &request(7, 40), &full, Some(7)),
            None
        );
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert_eq!(
            router.route(&config, packages, &request(7, 40), &full, Some(7)),
            None
        );

        // Once a slot has room, the request's wait counts from then on.
        let roomy = slots(&[0]);
        assert_eq!(
            router.route(&config, packages, &request(7, 40), &roomy, Some(7)),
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
        config.scheduler.starvation_timeout = std::time::Duration::from_millis(100);
        let deployment = starvation();
        let packages = (&config.builtins, Some(&deployment));
        // One free page's positions, and a prompt of four pages.
        let page = config.kv_cache.block_tokens();
        let short = [Slot {
            key: (0, 0),
            running: 1,
            free: Some(u64::from(page)),
        }];
        let prompt = request(7, 4 * page);

        assert_eq!(
            router.route(&config, packages, &prompt, &short, Some(7)),
            None
        );
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert_eq!(
            router.route(&config, packages, &prompt, &short, Some(7)),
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
        config.scheduler.starvation_timeout = std::time::Duration::from_millis(200);
        let deployment = starvation();
        let packages = (&config.builtins, Some(&deployment));
        let roomy = slots(&[0]);
        let (waiting, arriving) = (request(0, 40), request(0, 40));

        // The first request waits with room past the bound, asked again within it.
        assert_eq!(
            router.route(&config, packages, &waiting, &roomy, Some(1)),
            None
        );
        std::thread::sleep(std::time::Duration::from_millis(120));
        assert_eq!(
            router.route(&config, packages, &waiting, &roomy, Some(1)),
            None
        );
        std::thread::sleep(std::time::Duration::from_millis(120));

        // The one that arrives now starts its own wait.
        assert_eq!(
            router.route(&config, packages, &arriving, &roomy, Some(2)),
            None
        );
        // The first one starved: the built-in schedule routes it.
        assert!(
            router
                .route(&config, packages, &waiting, &roomy, Some(1))
                .is_some()
        );
    }
}
