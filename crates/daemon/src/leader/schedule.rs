//! The deployment's schedule on the leader's request path (`specs/design.md` §4.4): which
//! replica computes a new request's prompt and which generates its tokens.
//!
//! The leader calls the same `uniserve::schedule::Schedule` the engines' schedulers call, at the
//! key `"schedule"` of a [`registry::Registry`] over the built-in package `arrival` and the
//! deployment's module, with the deployment's schedulers as the groups: group `i` is the `i`-th
//! scheduler of the serving replicas, in the deployment's order. Each new request is asked about
//! twice:
//!
//! 1. As a waiting request with its prompt pending: the group of the batch it appears in is the
//!    replica that computes its prompt (routing).
//! 2. As a request running on that group that generated one token and has one pending: the group
//!    of the batch it appears in then is the replica that generates its tokens. Another group than
//!    the first is a handoff once the first token is sampled (prefill and decode
//!    disaggregation); a request the second call leaves out stays where its prompt ran.
//!
//! A continuation (it names a lend or tokens it generated) is asked once, as a waiting request
//! that generated them: it is computed where it is admitted.
//!
//! What the base serves a schedule from on this path: a group's running requests are the
//! scheduler's requests in flight (each with nothing pending, so a schedule counts them and
//! schedules none of them); its free positions are the device pages its scheduler last reported
//! free, unbounded before its first report; `group.hit(request)` is the leading pages of the
//! request's prompt the leader routed to that scheduler before, an approximate prefix tree kept
//! per scheduler as SGLang's cache-aware router keeps one per worker ([`Prefixes`]): it may lag
//! the device cache, which costs only reuse.
//!
//! A schedule reads the deployment's time series on this path as a controller does: `stats(name)`
//! is the observation store's `stats` table by metric name (`time_to_first_token_seconds`, for
//! one), and a metric the schedule records is written there under the revision that serves, so
//! a schedule's soft state it publishes as a gauge is a series of the deployment like any other.
//!
//! The leader holds every response to the interface as an engine does: a batch names a group of the
//! queue, a request appears once per call and is one the queue lists, a work computes 1 to
//! `pending()` tokens, the running work stays within the budget; a refused value, a trap or
//! exhausted fuel is the schedule's fault. The leader then logs it, loads the module again, and
//! routes the request by the built-in rule (the scheduler with the fewest requests in flight).

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::{Arc, Mutex, OnceLock};

use proto::config::Package;
use proto::request::GenerationRequest;
use registry::{Budget as Fuel, Module, Registry};
use service::lock;
use tracing::warn;

use crate::config::Config;
use crate::observation::Labels;
use crate::observation::record::Recorder;
use uniserve::options::Options;
use uniserve::request::{Request as View, RequestId as ViewId};
use uniserve::schedule::{Batch, Budget, Group, Queue};
use uniserve::time::Instant as Moment;

/// The interface and key the schedule is registered under, and `pick`'s method index.
const INTERFACE: &str = "Schedule";
const KEY: &str = "schedule";
const PICK: u32 = 0;

/// The prompt pages the leader remembers per scheduler, the oldest given up first.
const PREFIX_PAGES: usize = 1 << 16;

/// One scheduler of the serving replicas, as the leader's schedule sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    /// The replica's ordinal and the scheduler's index in its engine: what the leader's prefix
    /// record of the scheduler is kept under.
    pub(crate) key: (usize, u32),
    /// The requests the scheduler has in flight.
    pub(crate) running: u32,
    /// The positions its free device pages hold, as it last reported them; `None` before its
    /// first report.
    pub(crate) free: Option<u64>,
}

/// The fields of one request a schedule reads (`uniserve::base::RequestField`, in its order).
#[derive(Clone, Copy, Debug, Default)]
struct Fields {
    priority: i32,
    arrived_at: u64,
    generated: u32,
    pending: u32,
}

/// The inputs the registry's host serves a call from.
#[derive(Debug, Default)]
struct Inputs {
    fields: HashMap<u64, Fields>,
    options: Vec<u8>,
    /// By group, the positions of the routed request's prompt the group holds.
    hits: Vec<u32>,
    /// The request the hits are of.
    request: u64,
}

/// The registry's host on the leader's request path: the inputs of the call in progress, and
/// the deployment's observation store the schedule's series are read from and its metrics
/// written to (`None` in a unit test, whose series read no observation).
#[derive(Clone, Default)]
struct Host {
    inputs: Arc<Mutex<Inputs>>,
    recorder: Option<Recorder>,
}

impl Host {
    /// Replaces the current routing call's request inputs.
    fn set_inputs(&self, inputs: Inputs) {
        *lock(&self.inputs) = inputs;
    }
}

impl uniserve::objects::RequestStoreObject for Host {
    fn field(&self, request: u64, field: u32) -> u64 {
        let inputs = lock(&self.inputs);
        let Some(fields) = inputs.fields.get(&request) else {
            return 0;
        };
        match field {
            // A priority crosses as the bits of its 64-bit extension.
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

    fn extra(&self, _request: u64, _name: &str) -> Option<String> {
        None
    }
}

impl uniserve::objects::QueueObject for Host {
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

struct RouteStats(Host);

impl registry::InterfaceBackend for RouteStats {
    fn interface(&self) -> &'static str {
        <dyn uniserve::objects::StatsObject as uniserve::interface::Interface>::NAME
    }

    fn access(&self, method: u32) -> registry::Access {
        <dyn uniserve::objects::StatsObject as uniserve::interface::Interface>::ACCESS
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
    ) -> uniserve::Result<Vec<u8>> {
        match method {
            0 => {
                let (name,): (String,) = uniserve::abi::decode(input)?;
                let handle = handles.adopt(
                    <dyn uniserve::objects::SeriesObject as uniserve::interface::Interface>::NAME,
                    registry::ObjectEntry::Payload(Box::new(name)),
                    registry::Access::Read,
                );
                registry::ok_reply(&handle)
            }
            1 => {
                let (kind, message, value): (u32, Vec<u8>, f64) = uniserve::abi::decode(input)?;
                if let Some(recorder) = &self.0.recorder
                    && let Ok((name, labels)) =
                        uniserve::abi::decode::<(String, Vec<(String, String)>)>(&message)
                {
                    let labels: Labels = labels.into_iter().collect();
                    let (store, revision) = (recorder.store(), recorder.revision());
                    let written = match kind {
                        0 => store.add(&name, &labels, revision, value),
                        1 => store.set(&name, &labels, revision, value),
                        _ => store.observe(&name, &labels, revision, value),
                    };
                    if let Err(error) = written {
                        warn!(%error, "a metric of the deployment's schedule is not recorded");
                    }
                }
                registry::ok_reply(&())
            }
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct RouteSeries(Host);

impl registry::InterfaceBackend for RouteSeries {
    fn interface(&self) -> &'static str {
        <dyn uniserve::objects::SeriesObject as uniserve::interface::Interface>::NAME
    }

    fn access(&self, method: u32) -> registry::Access {
        <dyn uniserve::objects::SeriesObject as uniserve::interface::Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(registry::Access::Read)
    }

    fn call(
        &mut self,
        handles: &mut registry::Handles<registry::ObjectEntry>,
        handle: registry::Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        let name = handles
            .check(handle, self.interface(), registry::Access::Read)
            .ok()
            .and_then(registry::ObjectEntry::downcast_ref::<String>)
            .cloned();
        let window_of = |window_ns: u64| {
            let recorder = self.0.recorder.as_ref()?;
            let name = name.as_deref()?;
            Some(
                recorder
                    .store()
                    .stats()
                    .series(name)
                    .window(std::time::Duration::from_nanos(window_ns)),
            )
        };
        match method {
            0 => {
                let (window_ns, quantile): (u64, f64) = uniserve::abi::decode(input)?;
                let value = window_of(window_ns)
                    .and_then(|window| window.quantile(quantile))
                    .unwrap_or(f64::NAN);
                registry::ok_reply(&value)
            }
            1 => {
                let (window_ns,): (u64,) = uniserve::abi::decode(input)?;
                let value = window_of(window_ns)
                    .and_then(|window| window.rate())
                    .unwrap_or(f64::NAN);
                registry::ok_reply(&value)
            }
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

/// The registry the leader routes with and the digest of the module it holds.
struct Served {
    digest: Option<String>,
    registry: Registry,
}

/// The leader's schedule and its prefix records.
#[derive(Default)]
pub(crate) struct Routes {
    served: Mutex<Option<Served>>,
    host: Host,
    prefixes: Mutex<HashMap<(usize, u32), Prefixes>>,
}

impl Routes {
    /// The routes of a deployment whose observation store `recorder` writes: the schedule reads
    /// its series there and records its metrics there.
    pub(crate) fn new(recorder: Recorder) -> Self {
        Self {
            host: Host {
                recorder: Some(recorder),
                ..Host::default()
            },
            ..Self::default()
        }
    }

    /// Whether the registry of `package`'s module is the one loaded.
    pub(crate) fn loaded(&self, package: Option<&Package>) -> bool {
        let digest = package.map(|package| &package.digest);
        lock(&self.served)
            .as_ref()
            .is_some_and(|served| served.digest.as_ref() == digest)
    }

    /// Loads the registry of the built-in schedule and `package`'s module, which covers it when
    /// its `main` registers a schedule. Builds the module with cargo when the cache does not hold
    /// it: a caller runs this off the runtime's threads.
    ///
    /// # Errors
    ///
    /// The module does not build or its `main` does not register what links; the built-in
    /// schedule alone then serves.
    pub(crate) fn load(&self, package: Option<&Package>) -> Result<(), String> {
        let module = match package {
            None => None,
            Some(package) => match build(package) {
                Ok(module) => Some(module),
                Err(error) => {
                    self.replace(None, None)?;
                    return Err(error);
                }
            },
        };
        self.replace(
            package.map(|package| package.digest.clone()),
            module.as_ref(),
        )
    }

    /// Serves the registry of `module`, of `digest`, from now on, unless one of that digest
    /// already serves: two routes that found none loaded load it once.
    fn replace(&self, digest: Option<String>, module: Option<&Module>) -> Result<(), String> {
        let mut served = lock(&self.served);
        if served
            .as_ref()
            .is_some_and(|served| served.digest == digest)
        {
            return Ok(());
        }
        let host = self.host.clone();
        let mut objects = registry::Objects::new();
        objects.register_service::<dyn uniserve::objects::QueueObject>(
            Box::new(host.clone()),
            registry::Access::Read,
        );
        objects.register_service::<dyn uniserve::objects::RequestStoreObject>(
            Box::new(host.clone()),
            registry::Access::Read,
        );
        objects.register_backend_service(RouteStats(host.clone()), registry::Access::Write);
        objects.register_backend(RouteSeries(host));
        let registry = Registry::with_builtins(module, objects, Fuel::DAEMON)
            .map_err(|error| error.to_string())?;
        tracing::info!(
            module = digest.as_deref().unwrap_or("none"),
            "the deployment's schedule serves the request path"
        );
        *served = Some(Served { digest, registry });
        Ok(())
    }

    /// The route of `request` over `slots` by the schedule loaded: the indices of the scheduler
    /// that computes its prompt and of the one that generates its tokens. `None` when no
    /// schedule is loaded, the schedule faulted, or it left the request out of every batch; the
    /// leader then routes by its own rule.
    pub(crate) fn route(
        &self,
        config: &Config,
        request: &GenerationRequest,
        slots: &[Slot],
    ) -> Option<(usize, usize)> {
        if slots.is_empty() {
            return None;
        }
        let page = config.kv_cache_config.block_tokens().max(1);
        let chain = chain(&request.prompt_token_ids, page);
        let hits: Vec<u32> = {
            let prefixes = lock(&self.prefixes);
            slots
                .iter()
                .map(|slot| {
                    prefixes
                        .get(&slot.key)
                        .map_or(0, |prefix| prefix.hit(&chain))
                        .saturating_mul(page)
                })
                .collect()
        };

        let mut guard = lock(&self.served);
        let served = guard.as_mut()?;
        let id = request.request_id.0;
        let continues = request.lend.is_some() || !request.generated_token_ids.is_empty();
        let generated = u32::try_from(request.generated_token_ids.len()).unwrap_or(u32::MAX);
        let prompt = u32::try_from(request.prompt_token_ids.len()).unwrap_or(u32::MAX);
        let fields = Fields {
            priority: request.priority,
            arrived_at: now(),
            generated,
            pending: if continues { 1 } else { prompt.max(1) },
        };

        let first = match self.ask(served, config, slots, &hits, id, fields, None) {
            Ok(group) => group?,
            Err(fault) => {
                // The instance that faulted ends: the next route loads a fresh registry of the
                // package that serves then ([`Routes::loaded`] is false meanwhile).
                warn!(%fault, "the deployment's schedule faulted on the request path");
                *guard = None;
                return None;
            }
        };

        let decode = match continues {
            true => first,
            false => {
                let running = Fields {
                    generated: 1,
                    pending: 1,
                    ..fields
                };
                match self.ask(served, config, slots, &hits, id, running, Some(first)) {
                    Ok(group) => group.unwrap_or(first),
                    Err(fault) => {
                        warn!(%fault, "the deployment's schedule faulted on the request path");
                        *guard = None;
                        first
                    }
                }
            }
        };

        // The prompt's pages are held where it was computed and where it is transferred to.
        let mut prefixes = lock(&self.prefixes);
        for index in [first, decode] {
            prefixes.entry(slots[index].key).or_default().insert(&chain);
        }
        Some((first, decode))
    }

    /// The group `request`, of `fields`, appears in when `pick` is called over `slots` with it
    /// waiting (`held` `None`) or running on group `held`.
    #[expect(clippy::too_many_arguments, reason = "one call's whole queue")]
    fn ask(
        &self,
        served: &mut Served,
        config: &Config,
        slots: &[Slot],
        hits: &[u32],
        id: u64,
        fields: Fields,
        held: Option<usize>,
    ) -> Result<Option<usize>, String> {
        // Every request in flight on a group is listed with nothing pending; their identities
        // are counted down from the top, below every request id the daemon gives out.
        let mut inputs = Inputs {
            options: uniserve::abi::encode(&options(config))
                .map_err(|error| format!("encoding schedule options: {error}"))?,
            hits: hits.to_vec(),
            request: id,
            ..Inputs::default()
        };
        let mut placeholder = u64::MAX;
        let mut running = Vec::new();
        let mut groups = Vec::with_capacity(slots.len());
        for (index, slot) in slots.iter().enumerate() {
            let mut held_here = Vec::new();
            for _ in 0..slot.running {
                inputs.fields.insert(placeholder, Fields::default());
                held_here.push(View::new(ViewId(placeholder), Some(index)));
                running.push(View::new(ViewId(placeholder), Some(index)));
                placeholder -= 1;
            }
            if held == Some(index) {
                held_here.push(View::new(ViewId(id), Some(index)));
            }
            let free = slot
                .free
                .map_or(u32::MAX, |free| u32::try_from(free).unwrap_or(u32::MAX));
            groups.push(Group::new(index, free, held_here));
        }
        inputs.fields.insert(id, fields);

        let waiting = match held {
            None => vec![View::new(ViewId(id), None)],
            Some(group) => {
                running.push(View::new(ViewId(id), Some(group)));
                Vec::new()
            }
        };
        let queue = Queue::new(running, waiting, groups, Moment::from_nanos(now()));
        let budget = budget(config);
        self.host.set_inputs(inputs);

        let batches: Vec<Batch> = served
            .registry
            .call(INTERFACE, KEY, PICK, &(&queue, &budget))
            .map_err(|error| error.to_string())?;
        checked(&batches, slots.len(), id, fields.pending, &budget)
    }
}

/// `batches`, as the schedule returned them for a queue of `groups` groups in which request `id`
/// has `pending` tokens and every other request none, held to the interface: the group of the
/// first batch that names `id`, or `None` when none does.
fn checked(
    batches: &[Batch],
    groups: usize,
    id: u64,
    pending: u32,
    budget: &Budget,
) -> Result<Option<usize>, String> {
    let mut seen = HashSet::new();
    let mut found = None;
    let mut tokens = 0u64;
    let mut computed = 0usize;

    for batch in batches {
        if batch.group >= groups {
            return Err(format!(
                "a batch of group {}, of {groups} groups",
                batch.group
            ));
        }
        for work in &batch.work {
            if !seen.insert(work.request.0) {
                return Err(format!("request {} twice in one step", work.request.0));
            }
            // Only the routed request has tokens pending: any other request's work exceeds
            // its `pending()`.
            let allowed = if work.request.0 == id { pending } else { 0 };
            if work.tokens == 0 || work.tokens > allowed {
                return Err(format!(
                    "{} tokens of request {}, which has {allowed} pending",
                    work.tokens, work.request.0
                ));
            }
            tokens += u64::from(work.tokens);
            computed += 1;
            found.get_or_insert(batch.group);
        }
    }
    if tokens > u64::from(budget.tokens) || computed > budget.requests as usize {
        return Err(format!(
            "{tokens} tokens of {computed} requests in a step whose budget is {} of {}",
            budget.tokens, budget.requests
        ));
    }
    Ok(found)
}

/// The options a schedule reads, as the deployment's configuration states them.
fn options(config: &Config) -> Options {
    let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
    Options {
        model: config
            .served_model_name
            .clone()
            .or_else(|| config.model.clone())
            .unwrap_or_default(),
        max_model_len: config.max_model_len.map_or(0, NonZeroU32::get),
        max_num_batched_tokens: budget(config).tokens,
        max_running_requests: count(config.max_running_requests.get()),
        chunked_prefill_size: config
            .scheduler_config
            .chunked_prefill_size
            .map_or(u32::MAX, |size| count(size.get())),
        tensor_parallel_size: count(config.tensor_parallel_size.get()),
        data_parallel_size: count(config.data_parallel_size.get()),
    }
}

/// The budget of one call: the step's token budget, and every request.
fn budget(config: &Config) -> Budget {
    let tokens = config.max_num_batched_tokens.map_or(
        config.scheduler_config.max_num_batched_tokens,
        NonZeroUsize::get,
    );
    Budget {
        tokens: u32::try_from(tokens.max(1)).unwrap_or(u32::MAX),
        requests: u32::MAX,
        buckets: Vec::new(),
    }
}

/// Nanoseconds since the leader's first route: the clock a schedule's `now()` and a request's
/// arrival read on this path.
fn now() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

/// The module of `package`, as this node builds it ([`crate::package::copy::module`]).
fn build(package: &Package) -> Result<Module, String> {
    crate::package::copy::module(package)
}

/// The chain of a prompt's full pages of `page` tokens: each page's hash over every token up to
/// its end, so two prompts share a page's entry exactly when they share every token before it.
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

/// The prompt pages the leader routed to one scheduler, the oldest given up first once
/// [`PREFIX_PAGES`] are held: an approximation of what its device cache holds.
#[derive(Debug, Default)]
struct Prefixes {
    held: HashSet<u64>,
    order: VecDeque<u64>,
}

impl Prefixes {
    /// The leading pages of `chain` held.
    fn hit(&self, chain: &[u64]) -> u32 {
        let held = chain
            .iter()
            .take_while(|page| self.held.contains(page))
            .count();
        u32::try_from(held).unwrap_or(u32::MAX)
    }

    /// Holds every page of `chain`.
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
    use uniserve::request::RequestId as ViewId;
    use uniserve::schedule::Work;

    use super::*;

    /// A fresh request of a `prompt`-token prompt.
    fn request(id: u64, prompt: u32) -> GenerationRequest {
        GenerationRequest {
            trace: 0,
            request_id: proto::request::RequestId(id),
            prompt_token_ids: (0..prompt).collect(),
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 8,
            include_stop_token: false,
            stop_strings: Vec::new(),
            stop_token_ids: Vec::new(),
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

    fn served() -> Routes {
        let routes = Routes::default();
        routes.load(None).unwrap();
        routes
    }

    /// With no schedule of the deployment's, the built-in one routes a request to the scheduler
    /// with the fewest requests in flight, equally loaded ones in turn, and computes it there.
    #[test]
    fn the_built_in_schedule_routes_to_the_least_loaded_in_turn() {
        let routes = served();
        let config = Config::default();

        let idle: Vec<Option<(usize, usize)>> = (0..4)
            .map(|id| routes.route(&config, &request(id, 40), &slots(&[0, 0])))
            .collect();
        assert_eq!(
            idle,
            [Some((0, 0)), Some((1, 1)), Some((0, 0)), Some((1, 1))]
        );

        let busy = routes.route(&config, &request(9, 40), &slots(&[3, 1, 2]));
        assert_eq!(busy, Some((1, 1)));
    }

    /// A schedule's value outside the interface is refused: a group the queue does not number,
    /// a request twice, more tokens than pending, work of a request with nothing pending, and
    /// more tokens than the budget; the routed request's first batch is its group.
    #[test]
    fn a_value_outside_the_interface_is_refused() {
        let budget = Budget {
            tokens: 64,
            requests: u32::MAX,
            buckets: Vec::new(),
        };
        let batch = |group: usize, work: &[(u64, u32)]| {
            let work = work
                .iter()
                .map(|&(request, tokens)| Work {
                    request: ViewId(request),
                    tokens,
                })
                .collect();
            Batch::computed(group, work, 0)
        };

        assert_eq!(
            checked(&[batch(1, &[(7, 10)])], 2, 7, 10, &budget),
            Ok(Some(1))
        );
        assert_eq!(checked(&[batch(0, &[])], 2, 7, 10, &budget), Ok(None));
        for refused in [
            vec![batch(2, &[(7, 10)])],
            vec![batch(0, &[(7, 5)]), batch(1, &[(7, 5)])],
            vec![batch(0, &[(7, 11)])],
            vec![batch(0, &[(7, 1), (u64::MAX, 1)])],
        ] {
            assert!(checked(&refused, 2, 7, 10, &budget).is_err(), "{refused:?}");
        }
        assert!(checked(&[batch(0, &[(7, 100)])], 2, 7, 100, &budget).is_err());
    }

    /// A scheduler holds the leading pages of the prompts routed to it: a prompt that shares
    /// them hits as many, one that differs from its first page hits none.
    #[test]
    fn a_routed_prompt_is_a_hit_of_its_leading_pages() {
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
