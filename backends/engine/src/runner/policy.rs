//! The runner of a rank's steps as a package: which of the shapes the base prepared are
//! captured, and whether a step replays one or executes now (`hlse::runner::Runner`,
//! the architecture documentation).
//!
//! A runner is policy and the base is mechanism. The base prepares the shapes of its buckets
//! (each profiled on the meta device, its kernels compiled and its memory sized) and holds the
//! graphs; the runner registered at the key `runner` decides, through three calls to the base,
//! what is done with them:
//!
//! - `warm_up` is handed the prepared shapes and calls `capture` for each shape it will replay;
//!   the base captures exactly those ([`WasmRunner::captures`]), and profiles the others for eager
//!   execution.
//! - `run` is handed each step's call (the step's function, its tokens and its requests) and
//!   calls `replay` with one of its graphs or `execute`, once for each function the step
//!   computes; the base then launches the graph of that shape or the forward at the smallest
//!   prepared shape that holds the step ([`Decision`]), function by function.
//!
//! `warm_up` returns the shapes the runner serves, each one the base prepared: they are the
//! shapes a batch is formed against, and the schedule reads them with the step time the base
//! measures for each (`hlse::schedule::Budget::buckets`).
//!
//! The built-in package `graph-runner` captures every prepared shape and replays the smallest
//! that holds a step; the deployment's module covers it at the same key. The base checks every value: a capture of a shape it did not prepare, a served shape it
//! did not prepare, a replay of a graph the runner did not capture or one that does not hold the
//! step, and a `run` that leaves a function of the step neither replayed nor executed are refused
//! as the package's fault.
//!
//! A step's function is the model's function the base computes `forward` of, a name the model and
//! the runner package agree on; the base reads only a shape's flags and stride. The shapes of an
//! expert join and of an expert union's capacity classes follow the step's and are not the
//! runner's.

use std::sync::{Arc, Mutex};

use hlse::interface::Interface;
use hlse::model::Forward;
use hlse::objects::Runner as RunnerApi;
use hlse::request::{Request, RequestId};
use hlse::runner::{RunnerOptions, methods as runner_methods};
use hlse::schedule::{Bucket as Shape, Budget as ScheduleBudget};
use registry::{Access, Budget, Handle, Handles, HostObject, Module, ObjectEntry, Registry, reply};
use service::lock;

use crate::error::{Error, Result};
use crate::runner::buckets::{Bucket, Buckets};

/// The interface and the key the runner is registered at.
const RUNNER: &str = runner_methods::NAME;
const KEY: &str = "runner";

/// What the runner decided for one function of a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    /// Replay the graph captured at this shape.
    Replay(Shape),
    /// Execute the step's forward now.
    Execute,
}

fn mode_flags(mode: crate::batch::StepMode) -> u8 {
    let mut flags = 0;
    if mode.is_progress() {
        flags |= Shape::PROGRESS;
    }
    if mode.is_join() {
        flags |= Shape::JOIN;
    }
    if mode.is_host() {
        flags |= Shape::HOST;
    }
    flags
}

/// `bucket` as the runner reads it: its function at its tokens, rows, expert capacity class and
/// microbatches; `None` for a host or media bucket or an auxiliary join bucket.
pub(crate) fn shape(bucket: &Bucket) -> Option<Shape> {
    if bucket.extent != crate::batch::BatchExtent::None
        || bucket.mode.is_host()
        || bucket.is_expert_join()
    {
        return None;
    }

    Some(Shape {
        function: bucket.function.clone(),
        tokens: bucket.tokens,
        requests: bucket.rows,
        micros: 0,
        capacity: bucket.capacity,
        flags: mode_flags(bucket.mode),
        microbatches: bucket.microbatches,
    })
}

/// A batch's shape as the runner reads it: the bucket of its function at its tokens and rows;
/// `None` for a host, media, or join batch.
pub(crate) fn batch_shape(shape: &crate::batch::Shape) -> Option<Shape> {
    if shape.extent != crate::batch::BatchExtent::None
        || shape.mode.is_host()
        || shape.is_expert_join()
    {
        return None;
    }
    Some(Shape {
        function: shape.function.clone(),
        tokens: shape.tokens,
        requests: shape.rows,
        micros: 0,
        capacity: 0,
        flags: mode_flags(shape.mode),
        microbatches: 1,
    })
}

/// Whether two shapes are one prepared/captured shape, including mode flags, expert capacity
/// class, and the microbatches a step of it is cut into.
pub(crate) fn same(one: &Shape, other: &Shape) -> bool {
    one.function == other.function
        && one.tokens == other.tokens
        && one.requests == other.requests
        && one.flags == other.flags
        && one.capacity == other.capacity
        && one.microbatches == other.microbatches
}

/// Whether two shapes serve the same batch geometry (ignoring expert capacity class,
/// microbatches and micros).
fn same_batch(one: &Shape, other: &Shape) -> bool {
    one.function == other.function
        && one.tokens == other.tokens
        && one.requests == other.requests
        && one.flags == other.flags
}

/// What the runner's calls to the base wrote: the shapes it captured, those it serves, and its
/// decisions for the step it runs.
#[derive(Debug, Default)]
struct State {
    /// Encoded [`RunnerOptions`] read by `Runner::buckets` via `RunnerHost::options`.
    options: Vec<u8>,
    /// The shapes the base prepared.
    prepared: Vec<Shape>,
    /// The shapes the runner captured; graph `n` is the `n`-th, from one.
    captured: Vec<Shape>,
    /// The shapes `warm_up` returned: those the runner serves.
    served: Vec<Shape>,
    /// The batch of the step the runner is running, and what it decided for each function of
    /// it, in the order it decided.
    step: Option<u32>,
    decisions: Vec<(String, Decision)>,
}

impl State {
    /// Records `decision` for `function` of the step of batch `batch`: one decision a function.
    fn decide(
        &mut self,
        batch: u32,
        function: &str,
        decision: Decision,
    ) -> std::result::Result<(), String> {
        if self.step != Some(batch) {
            return Err(format!(
                "the runner computes batch {batch}, which is not its step's"
            ));
        }
        if self
            .decisions
            .iter()
            .any(|(decided, _)| decided == function)
        {
            return Err(format!(
                "the runner computes `{function}` of batch {batch} twice in one step"
            ));
        }

        self.decisions.push((function.to_owned(), decision));
        Ok(())
    }
}

/// Host `Runner` backend: captures prepared shapes into read-only `Runner` graph handles,
/// records eager `execute` decisions, exposes runner options, and replays captured graph handles.
#[derive(Clone)]
struct RunnerBackend(Arc<Mutex<State>>);

impl HostObject for RunnerBackend {
    fn interface(&self) -> &'static str {
        <dyn RunnerApi as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn RunnerApi as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Write)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        match method {
            <dyn RunnerApi>::CAPTURE => {
                let (bucket,): (Vec<u8>,) = hlse::abi::decode(input)?;
                let bucket: Shape = hlse::abi::decode(&bucket)?;
                let mut state = lock(&self.0);
                if !state
                    .prepared
                    .iter()
                    .any(|prepared| same(prepared, &bucket))
                {
                    return reply::<u32>(Err(format!(
                        "the runner captures `{}` at {} tokens and {} requests in {} \
                         microbatches, a shape the base did not prepare",
                        bucket.function, bucket.tokens, bucket.requests, bucket.microbatches
                    )));
                }
                if !state
                    .captured
                    .iter()
                    .any(|captured| same(captured, &bucket))
                {
                    state.captured.push(bucket.clone());
                }
                // The captured graph handle is read-only under `Runner` (`replay` allowed,
                // `capture`/`execute` rejected by `Handles` with `Fault::ReadOnly`).
                let graph = handles
                    .lend(
                        self.interface(),
                        ObjectEntry::payload(bucket),
                        registry::Extent::whole(),
                        Access::Read,
                        registry::Lifetime::Mount,
                    )
                    .map_err(|fault| hlse::Error::new(fault.to_string()))?;
                reply(Ok(graph))
            }
            <dyn RunnerApi>::EXECUTE => {
                let (call_bytes, batch): (Vec<u8>, u32) = hlse::abi::decode(input)?;
                let call: Forward = hlse::abi::decode(&call_bytes)?;
                let mut state = lock(&self.0);
                reply(state.decide(batch, call.function(), Decision::Execute))
            }
            <dyn RunnerApi>::OPTIONS => {
                let state = lock(&self.0);
                hlse::interface::output(&state.options)
            }
            <dyn RunnerApi>::REPLAY => {
                let (batch,): (u32,) = hlse::abi::decode(input)?;
                let shape = handles
                    .check(handle, self.interface(), Access::Read)
                    .ok()
                    .and_then(ObjectEntry::downcast_ref::<Shape>)
                    .cloned()
                    .ok_or_else(|| {
                        hlse::Error::new(format!(
                            "the runner replays graph {handle}, which it did not capture"
                        ))
                    })?;
                let function = shape.function.to_string();
                let mut state = lock(&self.0);
                reply(state.decide(batch, &function, Decision::Replay(shape)))
            }
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

/// What the runner decided for one step, function by function.
#[derive(Debug, Default)]
pub(crate) struct Decisions(Vec<(String, Decision)>);

impl Decisions {
    /// The decision for `function` of the step, which the runner must have taken.
    ///
    /// # Errors
    ///
    /// When the runner returned from the step's `run` having neither replayed nor executed
    /// `function`.
    pub(crate) fn of(&self, function: &str, batch: u32) -> Result<Decision> {
        self.0
            .iter()
            .find(|(decided, _)| decided == function)
            .map(|(_, decision)| decision.clone())
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "the deployment's runner returned from batch {batch} having neither \
                     replayed nor executed its `{function}`"
                ))
            })
    }
}

/// A rank's runner: `hlse-builtins` (`graph-runner`) and the deployment's module, as one
/// wasm registry whose key `runner` the rank's causal steps execute by.
pub(crate) struct WasmRunner {
    registry: Registry,
    state: Arc<Mutex<State>>,
}

impl std::fmt::Debug for WasmRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WasmRunner")
            .field("state", &*lock(&self.state))
            .finish_non_exhaustive()
    }
}

impl WasmRunner {
    /// Queries the deployment's registered `Runner::buckets` for the shapes to prepare for
    /// `functions` within `(rows_bound, tokens_bound)`, expanding the returned shapes into engine
    /// [`Buckets`].
    ///
    /// # Errors
    ///
    /// Fails if instantiating the runner module fails, `Runner::buckets` traps, or it returns no
    /// usable bucket.
    pub(crate) fn plan_buckets(
        (builtins, module): (&Module, Option<&Module>),
        functions: &[&str],
        (rows_bound, tokens_bound): (u32, u32),
        options: &RunnerOptions,
        sampled: bool,
        store: &Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> Result<Buckets> {
        let encoded_options = hlse::abi::encode(options).map_err(refused)?;
        let state = Arc::new(Mutex::new(State {
            options: encoded_options,
            ..State::default()
        }));
        let mut objects = store.objects(egress);
        objects.register_backend_service(RunnerBackend(Arc::clone(&state)), Access::Write);
        let mut registry =
            Registry::with_builtins(builtins, module, objects, Budget::MODEL).map_err(refused)?;

        let names: Vec<String> = functions.iter().map(|&name| name.to_owned()).collect();
        let limits = ScheduleBudget {
            tokens: tokens_bound,
            requests: rows_bound,
            buckets: Vec::new(),
        };
        let planned: Vec<Shape> = registry
            .call(RUNNER, KEY, runner_methods::BUCKETS, &(names, limits))
            .map_err(refused)?;
        if planned.is_empty() {
            return Err(Error::Invalid(format!(
                "no captured bucket fits a batch of {rows_bound} rows and {tokens_bound} tokens"
            )));
        }
        Buckets::from_planned(&planned, sampled)
    }

    /// Queries the deployment's registered `Runner::buckets` for the expert-union capacity classes
    /// of `base` up to `capacity` rows per member (with intermediate `beside` rows).
    pub(crate) fn plan_expert_buckets(
        (builtins, module): (&Module, Option<&Module>),
        base: &Buckets,
        capacity: u32,
        beside: u32,
        store: &Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> Result<Buckets> {
        let functions_owned = base.functions();
        let functions: Vec<&str> = functions_owned.iter().map(String::as_str).collect();
        let sampled = base
            .iter()
            .any(|bucket| !bucket.mode.is_greedy() && !bucket.mode.is_host());
        let decode_rows: Vec<u32> = base
            .iter()
            .filter(|bucket| bucket.is_decode())
            .map(|bucket| bucket.rows)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let prefill_tokens: Vec<u32> = base
            .iter()
            .filter(|bucket| bucket.is_prefill())
            .map(|bucket| bucket.tokens)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        // The tokens a row proposes after its next one: the widest stride's beyond its first.
        let proposed = base
            .iter()
            .map(|bucket| bucket.stride().saturating_sub(1))
            .max()
            .unwrap_or(0);
        let (rows_bound, tokens_bound) = base.bounds();
        let options = RunnerOptions {
            decode_batch_sizes: (!decode_rows.is_empty()).then_some(decode_rows),
            prefill_token_sizes: (!prefill_tokens.is_empty()).then_some(prefill_tokens),
            drafts: proposed,
            expert_capacity: capacity,
            expert_beside: beside,
            prefill_budget: None,
        };
        Self::plan_buckets(
            (builtins, module),
            &functions,
            (rows_bound.max(1), tokens_bound.max(1)),
            &options,
            sampled,
            store,
            egress,
        )
    }

    /// The runner of `module` (the one of `builtins`, the built-in packages' module of the same
    /// generation, when the module registers none, or for a model of the engine's own, which
    /// `module` is `None` for), warmed up over the prepared `buckets`: the runner's captures are
    /// what the rank captures.
    ///
    /// # Errors
    ///
    /// What instantiating the modules fails with, and a `warm_up` that fails or captures a shape
    /// the base did not prepare.
    #[cfg(test)]
    pub(crate) fn new<'a>(
        (builtins, module): (&Module, Option<&Module>),
        buckets: impl IntoIterator<Item = &'a Bucket>,
        store: &Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> Result<Self> {
        Self::new_with_options((builtins, module), buckets, None, store, egress)
    }

    /// Like [`WasmRunner::new`], exposing encoded `options` through `RunnerHost::options` during
    /// `warm_up` so built-in `GraphRunner` distinguishes omitted `prefill_token_sizes` (cap CUDA
    /// graph capture at `DEFAULT_PREFILL_GRAPH_MAX_TOKENS` and execute larger prepared prefills
    /// eagerly) from explicit prefill capture tiers.
    pub(crate) fn new_with_options<'a>(
        (builtins, module): (&Module, Option<&Module>),
        buckets: impl IntoIterator<Item = &'a Bucket>,
        options: Option<&RunnerOptions>,
        store: &Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> Result<Self> {
        let mut prepared: Vec<Shape> = Vec::new();
        for shape in buckets.into_iter().filter_map(shape) {
            if !prepared.iter().any(|known| same(known, &shape)) {
                prepared.push(shape);
            }
        }

        let encoded_options = match options {
            Some(opts) => hlse::abi::encode(opts).map_err(refused)?,
            None => Vec::new(),
        };
        let state = Arc::new(Mutex::new(State {
            options: encoded_options,
            prepared: prepared.clone(),
            ..State::default()
        }));
        let mut objects = store.objects(egress);
        objects.register_backend_service(RunnerBackend(Arc::clone(&state)), Access::Write);
        let mut registry =
            Registry::with_builtins(builtins, module, objects, Budget::MODEL).map_err(refused)?;

        // The shapes the runner serves are shapes the base prepared, each with the step time
        // the base measures for it; what the runner states of a step time is not read.
        let served: Vec<Shape> = registry
            .call(RUNNER, KEY, runner_methods::WARM_UP, &prepared)
            .map_err(refused)?;
        {
            let mut state = lock(&state);
            for shape in served {
                if !prepared.iter().any(|known| same(known, &shape)) {
                    return Err(refused(format!(
                        "`warm_up` returns `{}` at {} tokens and {} requests in {} microbatches, \
                         a shape the base did not prepare",
                        shape.function, shape.tokens, shape.requests, shape.microbatches
                    )));
                }
                if !state.served.iter().any(|known| same(known, &shape)) {
                    state.served.push(Shape { micros: 0, ..shape });
                }
            }
        }
        Ok(Self { registry, state })
    }

    /// Whether the runner serves the batch shape `shape`: a shape `warm_up` returned, or a shape
    /// that is not the runner's ([`batch_shape`]), which follows the steps it serves.
    pub(crate) fn serves(&self, shape: &crate::batch::Shape) -> bool {
        match batch_shape(shape) {
            Some(shape) => lock(&self.state)
                .served
                .iter()
                .any(|served| same_batch(served, &shape)),
            None => true,
        }
    }

    /// Whether the runner captured `bucket`: a bucket that is not the runner's ([`shape`]) is
    /// captured as the base's own.
    pub(crate) fn captures(&self, bucket: &Bucket) -> bool {
        match shape(bucket) {
            Some(shape) => lock(&self.state)
                .captured
                .iter()
                .any(|captured| same(captured, &shape)),
            None => true,
        }
    }

    /// What the runner decides for the step of batch `batch`: its `function` over `tokens`
    /// tokens of `requests`, in order, and for each function it computes after it.
    ///
    /// # Errors
    ///
    /// A runner that fails, traps, or computes a function twice in the step.
    pub(crate) fn run(
        &mut self,
        function: &str,
        tokens: u32,
        requests: &[proto::request::RequestId],
        batch: u32,
    ) -> Result<Decisions> {
        {
            let mut state = lock(&self.state);
            state.step = Some(batch);
            state.decisions.clear();
        }

        // The step's inputs stay the base's: the runner decides by its call and its requests,
        // and is lent no tensor (handle 0 names none).
        let requests: Vec<Request> = requests
            .iter()
            .map(|id| Request::new(RequestId(id.0), None))
            .collect();
        let called: Result<()> = self
            .registry
            .call(
                RUNNER,
                KEY,
                runner_methods::RUN,
                &(
                    Forward::named(function.to_owned(), tokens),
                    batch,
                    hlse::model::BatchHandles::default(),
                    requests,
                ),
            )
            .map_err(refused);

        let mut state = lock(&self.state);
        state.step = None;
        called?;
        Ok(Decisions(std::mem::take(&mut state.decisions)))
    }
}

/// A refusal of the runner, as the rank reports it.
fn refused(error: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("the deployment's runner: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The built-in packages' module of the source tree, whose runner a case's policy serves.
    fn builtins() -> &'static Module {
        registry::tree_builtins().expect("the built-in packages build")
    }

    /// A progress step of two rows of four tokens and a decode of one row.
    fn buckets() -> [Bucket; 2] {
        [
            Bucket::strided("chain", 2, 4, true),
            Bucket::decode(1, true),
        ]
    }

    fn open_policy<'a>(buckets: impl IntoIterator<Item = &'a Bucket>) -> WasmRunner {
        WasmRunner::new(
            (builtins(), None),
            buckets,
            &Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        )
        .unwrap()
    }

    #[test]
    fn the_built_in_runner_replays_a_strided_step_as_one_graph() {
        let buckets = buckets();
        let mut policy = open_policy(buckets.iter());
        assert!(buckets.iter().all(|bucket| policy.captures(bucket)));

        let requests = [proto::request::RequestId(1), proto::request::RequestId(2)];
        let decisions = policy.run("chain", 8, &requests, 7).unwrap();

        let shape = Shape {
            function: "chain".into(),
            tokens: 8,
            requests: 2,
            micros: 0,
            capacity: 0,
            flags: Shape::PROGRESS,
            microbatches: 1,
        };
        assert_eq!(decisions.of("chain", 7).unwrap(), Decision::Replay(shape));
    }

    #[test]
    fn a_deployment_computes_each_decode_step_once() {
        let buckets = [Bucket::decode(1, true)];
        let mut policy = open_policy(buckets.iter());

        let decisions = policy
            .run("decode", 1, &[proto::request::RequestId(1)], 3)
            .unwrap();

        assert!(matches!(decisions.of("decode", 3), Ok(Decision::Replay(_))));
    }

    #[test]
    fn the_runner_serves_the_shapes_its_warm_up_returned() {
        let buckets = buckets();
        let policy = open_policy(buckets.iter());

        assert!(buckets.iter().all(|bucket| policy.serves(&bucket.shape())));
    }

    #[test]
    fn a_shape_cut_into_microbatches_is_replayed_with_its_parts() {
        let cut = Bucket::decode(8, true).in_parts(2);
        let buckets = [Bucket::decode(1, true), cut.clone()];
        let mut policy = open_policy(buckets.iter());

        // The parts are part of the shape: the same rows run whole are no shape the base
        // prepared, and the runner captured none of them.
        assert!(policy.captures(&cut));
        assert!(!policy.captures(&Bucket::decode(8, true)));

        let requests: Vec<_> = (1..=8).map(proto::request::RequestId).collect();
        let decisions = policy.run("decode", 8, &requests, 4).unwrap();
        let shape = Shape {
            function: "decode".into(),
            tokens: 8,
            requests: 8,
            micros: 0,
            capacity: 0,
            flags: Shape::PROGRESS,
            microbatches: 2,
        };
        assert_eq!(decisions.of("decode", 4).unwrap(), Decision::Replay(shape));
    }

    #[test]
    fn a_capture_of_a_shape_cut_otherwise_than_prepared_is_refused() {
        let prepared = shape(&Bucket::decode(8, true).in_parts(2)).unwrap();
        let state = Arc::new(Mutex::new(State {
            prepared: vec![prepared.clone()],
            ..State::default()
        }));
        let mut backend = RunnerBackend(Arc::clone(&state));
        let mut handles = Handles::new();
        // `capture(&mut self, bucket: &[u8])`, as the runner package calls it.
        let capture = |shape: &Shape| hlse::abi::encode(&(hlse::abi::encode(shape).unwrap(),));

        let whole = Shape {
            microbatches: 1,
            ..prepared.clone()
        };
        let refused = backend.call(&mut handles, 0, 0, &capture(&whole).unwrap());
        assert!(refused.is_err(), "{refused:?}");

        let captured = backend.call(&mut handles, 0, 0, &capture(&prepared).unwrap());
        assert!(captured.is_ok(), "{captured:?}");
        assert_eq!(lock(&state).captured, vec![prepared]);
    }

    #[test]
    fn a_capture_of_a_shape_with_different_flags_is_refused() {
        let prepared = shape(&Bucket::decode(4, true)).unwrap();
        assert_ne!(prepared.flags, 0);
        let state = Arc::new(Mutex::new(State {
            prepared: vec![prepared.clone()],
            ..State::default()
        }));
        let mut backend = RunnerBackend(Arc::clone(&state));
        let mut handles = Handles::new();
        let capture = |shape: &Shape| hlse::abi::encode(&(hlse::abi::encode(shape).unwrap(),));

        let unflagged = Shape {
            flags: 0,
            ..prepared.clone()
        };
        let refused = backend.call(&mut handles, 0, 0, &capture(&unflagged).unwrap());
        assert!(refused.is_err(), "{refused:?}");

        let captured = backend.call(&mut handles, 0, 0, &capture(&prepared).unwrap());
        assert!(captured.is_ok(), "{captured:?}");
    }

    #[test]
    fn large_prefill_above_decode_ladder_stays_policy_captured_and_replayed() {
        let decode_small = Bucket::decode(1, true);
        let decode_max = Bucket::strided("verify", 64, 4, true); // 256 tokens
        let prefill_512 = Bucket::step("prefill", crate::batch::StepMode::PREFILL_GREEDY, 8, 512);
        let prefill_1024 = Bucket::step("prefill", crate::batch::StepMode::PREFILL_GREEDY, 8, 1024);
        let buckets = [
            decode_small,
            decode_max,
            prefill_512.clone(),
            prefill_1024.clone(),
        ];

        let mut policy = open_policy(buckets.iter());
        assert!(
            policy.captures(&prefill_512),
            "512-token prefill above 256-token decode ladder must remain graph-captured"
        );
        assert!(
            policy.captures(&prefill_1024),
            "1024-token prefill above 256-token decode ladder must remain graph-captured"
        );

        let requests = [proto::request::RequestId(1), proto::request::RequestId(2)];
        let d512 = policy.run("prefill", 512, &requests, 10).unwrap();
        assert_eq!(
            d512.of("prefill", 10).unwrap(),
            Decision::Replay(shape(&prefill_512).unwrap())
        );

        let d1024 = policy.run("prefill", 1024, &requests, 11).unwrap();
        assert_eq!(
            d1024.of("prefill", 11).unwrap(),
            Decision::Replay(shape(&prefill_1024).unwrap())
        );
    }

    #[test]
    fn omitted_prefill_token_sizes_captures_compact_graphs_and_runs_large_prefill_eagerly() {
        let decode_1 = Bucket::decode(1, true);
        let prefill_512 = Bucket::step("prefill", crate::batch::StepMode::PREFILL_GREEDY, 8, 512);
        let prefill_2048 = Bucket::step("prefill", crate::batch::StepMode::PREFILL_GREEDY, 8, 2048);
        let prefill_4096 = Bucket::step("prefill", crate::batch::StepMode::PREFILL_GREEDY, 8, 4096);
        let prefill_8192 = Bucket::step("prefill", crate::batch::StepMode::PREFILL_GREEDY, 8, 8192);
        let buckets = [
            decode_1.clone(),
            prefill_512.clone(),
            prefill_2048.clone(),
            prefill_4096.clone(),
            prefill_8192.clone(),
        ];

        let store = Arc::new(crate::stats::Store::new());
        let opts = RunnerOptions::default();
        let mut policy = WasmRunner::new_with_options(
            (builtins(), None),
            buckets.iter(),
            Some(&opts),
            &store,
            Arc::new(registry::Unreachable),
        )
        .unwrap();

        assert!(policy.captures(&decode_1));
        assert!(policy.captures(&prefill_512));
        assert!(
            policy.captures(&prefill_2048),
            "default omitted prefill tiers up to 4096 must be captured for CUDA graph replay"
        );
        assert!(
            policy.captures(&prefill_4096),
            "default omitted prefill tiers up to 4096 must be captured for CUDA graph replay"
        );
        assert!(
            !policy.captures(&prefill_8192),
            "default omitted prefill tiers above 4096 must stay eager"
        );
        assert!(
            policy.serves(&prefill_8192.shape()),
            "large eager prefill tier must remain served so scheduler ceilings are not clamped"
        );

        let requests = [proto::request::RequestId(1)];
        let d256 = policy.run("prefill", 256, &requests, 20).unwrap();
        assert_eq!(
            d256.of("prefill", 20).unwrap(),
            Decision::Replay(shape(&prefill_512).unwrap())
        );
        let d4096 = policy.run("prefill", 4096, &requests, 21).unwrap();
        assert_eq!(
            d4096.of("prefill", 21).unwrap(),
            Decision::Replay(shape(&prefill_4096).unwrap())
        );
        let d6144 = policy.run("prefill", 6144, &requests, 22).unwrap();
        assert_eq!(d6144.of("prefill", 22).unwrap(), Decision::Execute);
    }
}
