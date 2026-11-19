//! The runner of a rank's steps as a package: which of the shapes the base prepared are
//! captured, and whether a step replays one or executes now (`uniserve::runner::Runner`,
//! `specs/design.md` §4.5).
//!
//! A runner is policy and the base is mechanism. The base prepares the shapes of its buckets
//! (each profiled on the meta device, its kernels compiled and its memory sized) and holds the
//! graphs; the runner registered at the key `runner` decides, through three calls to the base,
//! what is done with them:
//!
//! - `warm_up` is handed the prepared shapes and calls `capture` for each shape it will replay;
//!   the base captures exactly those ([`Policy::captures`]), and profiles the others for eager
//!   execution.
//! - `run` is handed each step's call (the step's function, its tokens and its requests) and
//!   calls `replay` with one of its graphs or `execute`; the base then launches the graph of
//!   that shape or the forward at the smallest prepared shape that holds the step
//!   ([`Decision`]).
//!
//! The built-in package `graph-runner` captures every prepared shape and replays the smallest
//! that holds a step, today's behaviour; the deployment's module covers it at the same key. The
//! base checks every value: a capture of a shape it did not prepare, a replay of a graph the
//! runner did not capture or one that does not hold the step, and a `run` that neither replays
//! nor executes are refused as the package's fault.
//!
//! A step's function is the kind of step the base computes the model's `forward` in: `prefill`,
//! `decode` or `verify`. The shapes a step runs beside its own (a drafter's, an expert join's)
//! follow the step's and are not the runner's.

use std::sync::{Arc, Mutex};

use registry::{Budget, Module, Registry};
use service::lock;
use uniserve::model::Call;
use uniserve::request::{Request, RequestId};
use uniserve::schedule::Bucket as Shape;

use crate::batch::Variant;
use crate::runner::buckets::Bucket;
use crate::worker::{Error, Result};

/// The interface and the key the runner is registered at, and its methods' indices.
const RUNNER: &str = "Runner";
const KEY: &str = "runner";
const WARM_UP: u32 = 0;
const RUN: u32 = 1;

/// What the runner decided for one step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    /// Replay the graph captured at this shape.
    Replay(Shape),
    /// Execute the step's forward now.
    Execute,
}

/// The function of the steps a bucket serves, as the runner names it; `None` for a bucket that
/// runs beside a step (a drafter's, an expert join's), which follows the step it runs beside.
pub(crate) fn function(variant: Variant) -> Option<&'static str> {
    match variant {
        Variant::DecodeGreedy | Variant::DecodeSampled => Some("decode"),
        Variant::VerifyGreedy | Variant::VerifySampled => Some("verify"),
        Variant::PrefillWrite
        | Variant::PrefillOutput
        | Variant::PrefillGreedy
        | Variant::PrefillScored => Some("prefill"),
        _ => None,
    }
}

/// `bucket` as the runner reads it: its function at its tokens and rows; `None` for a bucket
/// that is not the runner's ([`function`]) or a member's capacity class of an expert union.
pub(crate) fn shape(bucket: &Bucket) -> Option<Shape> {
    let function = function(bucket.variant)?;
    if bucket.capacity != 0 {
        return None;
    }

    Some(Shape {
        function: function.into(),
        tokens: bucket.tokens,
        requests: bucket.rows,
        micros: 0,
    })
}

/// Whether two shapes are one, whatever step time either states.
fn same(one: &Shape, other: &Shape) -> bool {
    one.function == other.function && one.tokens == other.tokens && one.requests == other.requests
}

/// What the runner's calls to the base wrote: the shapes it captured and its last decision.
#[derive(Debug, Default)]
struct State {
    /// The shapes the base prepared.
    prepared: Vec<Shape>,
    /// The shapes the runner captured; graph `n` is the `n`-th, from one.
    captured: Vec<Shape>,
    /// The batch of the step the runner is running, and what it decided for it.
    step: Option<u32>,
    decision: Option<Decision>,
}

/// The base's side of the runner's calls: it records them, and the rank acts on them once the
/// call returned.
#[derive(Clone)]
struct Host(Arc<Mutex<State>>);

impl uniserve::host::Host for Host {
    fn capture(&mut self, bucket: &[u8]) -> std::result::Result<u32, String> {
        let bucket: Shape = uniserve::abi::decode(bucket).map_err(|error| error.to_string())?;
        let mut state = lock(&self.0);
        if !state
            .prepared
            .iter()
            .any(|prepared| same(prepared, &bucket))
        {
            return Err(format!(
                "the runner captures `{}` at {} tokens and {} requests, a shape the base did not \
                 prepare",
                bucket.function, bucket.tokens, bucket.requests
            ));
        }

        if !state
            .captured
            .iter()
            .any(|captured| same(captured, &bucket))
        {
            state.captured.push(bucket.clone());
        }
        let graph = state
            .captured
            .iter()
            .position(|captured| same(captured, &bucket))
            .map_or(0, |index| index + 1);
        Ok(graph as u32)
    }

    fn replay(&mut self, graph: u32, batch: u32) -> std::result::Result<(), String> {
        let mut state = lock(&self.0);
        if state.step != Some(batch) {
            return Err(format!(
                "the runner replays on batch {batch}, which is not its step's"
            ));
        }
        let shape = (graph as usize)
            .checked_sub(1)
            .and_then(|index| state.captured.get(index))
            .cloned()
            .ok_or_else(|| format!("the runner replays graph {graph}, which it did not capture"))?;

        state.decision = Some(Decision::Replay(shape));
        Ok(())
    }

    fn execute(&mut self, call: &[u8], batch: u32) -> std::result::Result<(), String> {
        let _: Call = uniserve::abi::decode(call).map_err(|error| error.to_string())?;
        let mut state = lock(&self.0);
        if state.step != Some(batch) {
            return Err(format!(
                "the runner executes batch {batch}, which is not its step's"
            ));
        }

        state.decision = Some(Decision::Execute);
        Ok(())
    }
}

/// A rank's runner: the built-in package `graph-runner` and the deployment's module, as one
/// registry whose key `runner` the rank's causal steps execute by.
pub(crate) struct Policy {
    registry: Registry<Host>,
    state: Arc<Mutex<State>>,
}

impl std::fmt::Debug for Policy {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Policy")
            .field("state", &*lock(&self.state))
            .finish_non_exhaustive()
    }
}

impl Policy {
    /// The runner of `module` (the built-in one when the module registers none, or for a model
    /// of the engine's own, which `module` is `None` for), warmed up over the prepared
    /// `buckets`: the runner's captures are what the rank captures.
    ///
    /// # Errors
    ///
    /// What instantiating the module fails with, and a `warm_up` that fails or captures a shape
    /// the base did not prepare.
    pub(crate) fn new<'a>(
        module: Option<&Module>,
        buckets: impl IntoIterator<Item = &'a Bucket>,
    ) -> Result<Self> {
        let mut prepared: Vec<Shape> = Vec::new();
        for shape in buckets.into_iter().filter_map(shape) {
            if !prepared.iter().any(|known| same(known, &shape)) {
                prepared.push(shape);
            }
        }

        let state = Arc::new(Mutex::new(State {
            prepared: prepared.clone(),
            ..State::default()
        }));
        let host = Host(Arc::clone(&state));
        let mut registry = Registry::new(
            &[graph_runner::register],
            module,
            || host.clone(),
            Budget::MODEL,
        )
        .map_err(refused)?;

        let _: Vec<Shape> = registry
            .call(RUNNER, KEY, WARM_UP, &prepared)
            .map_err(refused)?;
        Ok(Self { registry, state })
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
    /// tokens of `requests`, in order.
    ///
    /// # Errors
    ///
    /// A runner that fails, traps, or returns having neither replayed nor executed the step.
    pub(crate) fn run(
        &mut self,
        function: &'static str,
        tokens: u32,
        requests: &[proto::request::RequestId],
        batch: u32,
    ) -> Result<Decision> {
        {
            let mut state = lock(&self.state);
            state.step = Some(batch);
            state.decision = None;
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
                RUN,
                &(Call::new(function, tokens), batch, [0u32; 5], requests),
            )
            .map_err(refused);

        let mut state = lock(&self.state);
        state.step = None;
        called?;
        state.decision.take().ok_or_else(|| {
            Error::Invalid(format!(
                "the deployment's runner returned from batch {batch} having neither replayed \
                 nor executed it"
            ))
        })
    }
}

/// A refusal of the runner, as the rank reports it.
fn refused(error: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("the deployment's runner: {error}"))
}
