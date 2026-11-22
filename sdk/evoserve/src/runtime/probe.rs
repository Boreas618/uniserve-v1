//! The probe interface: observing calls.

use serde::{Deserialize, Serialize};

use crate::base::{self, SpanField};
use crate::interface;
use crate::kernel::{Arg, Op};
use crate::request::{Request, RequestId};
use crate::request::GroupId;
use crate::schedule::Queue;
use crate::tensor::Tensor;
use crate::time::{Duration, Instant};

/// A probe. Every function is a probe point; a probe chooses the ones it attaches to and gets
/// a span each time one of them returns.
#[interface]
pub trait Probe {
    /// Asked once for each function when the probe is loaded: whether it attaches to it.
    fn enabled(&self, function: &Function) -> bool;

    /// A call of a function the probe attached to returned.
    fn on_close(&mut self, span: &Span);
}

/// The work of one group in one step, as the base computed it: what a probe reads of a span's
/// batch ([`Span::batch`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Batch {
    pub group: GroupId,
    pub work: Vec<Work>,
    /// The tokens of the batch that belong to requests still in prefill.
    prefill: u32,
}

impl Batch {
    /// The batch the base computed for `group`: `work`, of which `prefill` tokens belong to
    /// requests that had generated nothing.
    pub fn computed(group: GroupId, work: Vec<Work>, prefill: u32) -> Self {
        Self {
            group,
            work,
            prefill,
        }
    }

    /// The tokens the batch computes for requests that have generated nothing yet.
    pub fn prefill_tokens(&self) -> u32 {
        self.prefill
    }

    /// The tokens the batch computes.
    pub fn tokens(&self) -> u32 {
        self.work.iter().map(|work| work.tokens).sum()
    }
}

/// The tokens one request computed in one step.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Work {
    pub request: RequestId,
    pub tokens: u32,
}

/// A function a probe may attach to: a function of an interface, another function of a
/// package, or a kernel.
#[derive(Debug, Serialize, Deserialize)]
pub struct Function {
    pub(crate) name: String,
    pub(crate) kernel: bool,
}

impl Function {
    /// The function `name`, a kernel or not.
    pub fn new(name: impl Into<String>, kernel: bool) -> Self {
        Self {
            name: name.into(),
            kernel,
        }
    }

    /// The function's path: `Schedule::pick`, `qwen36::layer::DecoderLayer::forward`, or a
    /// kernel's operator name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether this is the function `name`.
    pub fn is(&self, name: &str) -> bool {
        self.name == name
    }

    /// Whether this is a kernel, whose spans carry device time.
    pub fn is_kernel(&self) -> bool {
        self.kernel
    }
}

/// One call of a function a probe attached to: when it ran, in which step, and what it was
/// called with.
#[derive(Debug, Serialize, Deserialize)]
pub struct Span {
    pub(crate) id: u64,
    pub(crate) start: Instant,
    pub(crate) end: Instant,
    pub(crate) step: u64,
}

impl Span {
    /// Span `id` of a call in step `step` from `start` to `end`.
    pub fn new(id: u64, start: Instant, end: Instant, step: u64) -> Self {
        Self {
            id,
            start,
            end,
            step,
        }
    }

    /// The function that was called.
    pub fn function(&self) -> Function {
        match crate::abi::decode(&base::span_field(self.id, SpanField::Function)) {
            Ok(function) => function,
            Err(error) => panic!("the base's span: {error}"),
        }
    }

    /// When the call began.
    pub fn start(&self) -> Instant {
        self.start
    }

    /// When the call returned.
    pub fn end(&self) -> Instant {
        self.end
    }

    /// How long the call took.
    pub fn duration(&self) -> Duration {
        self.end - self.start
    }

    /// The step the call ran in.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// The request the function was called with, for a function that takes one.
    pub fn request(&self) -> Request {
        let bytes = base::span_field(self.id, SpanField::Request);
        let mut id = [0; 8];
        id[..bytes.len().min(8)].copy_from_slice(&bytes[..bytes.len().min(8)]);

        Request::new(RequestId(u64::from_le_bytes(id)), None)
    }

    /// The queue the function was called with: `Schedule::pick`'s and `Schedule::preempt`'s.
    ///
    /// # Panics
    ///
    /// For a function called with no queue: the base states none.
    pub fn queue(&self) -> Queue {
        crate::abi::decode(&base::span_field(self.id, SpanField::Queue))
            .unwrap_or_else(|error| panic!("{} takes no queue: {error}", self.function().name()))
    }

    /// The batch the function computed: `Runner::run`'s, `Model::forward`'s and every kernel's
    /// and function's inside `forward`, one group's work in the step.
    ///
    /// # Panics
    ///
    /// For a function called with no batch: the base states none.
    pub fn batch(&self) -> Batch {
        crate::abi::decode(&base::span_field(self.id, SpanField::Batch))
            .unwrap_or_else(|error| panic!("{} takes no batch: {error}", self.function().name()))
    }

    /// The tokens the call chose, for a model's function.
    pub fn tokens(&self) -> Vec<u32> {
        base::span_field(self.id, SpanField::Tokens)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|token| u32::from_le_bytes(*token))
            .collect()
    }

    /// The most likely tokens at each position of [`Span::tokens`], most likely first, for a
    /// model's function whose step states them (the tokens a request may ask the log
    /// probabilities of, `max_logprobs` of them); empty otherwise. What a judge of an update
    /// reads a near tie from: two choices that differ where each is among the other side's
    /// most likely tokens.
    pub fn candidates(&self) -> Vec<Vec<u32>> {
        crate::abi::decode(&base::span_field(self.id, SpanField::Candidates)).unwrap_or_default()
    }

    /// What the function's probe point wrote on the device: the `range_marker` kernel's record.
    pub fn record(&self) -> Vec<u8> {
        base::span_field(self.id, SpanField::Record)
    }

    /// The same call computed by the other side of an update. During a preparation and a trial
    /// the base computes each changed function on the same inputs with the code that serves
    /// and with the code on trial; each of the two spans refers to the other.
    pub fn reference(&self) -> Option<Span> {
        crate::abi::decode(&base::span_field(self.id, SpanField::Reference)).ok()
    }
}

/// A probe point on the device. When a probe attaches to a function that runs on the device,
/// the base inserts this call at the function's entry and exit as it captures the function.
/// The kernel writes one record into a slot of a ring of pinned host memory, which the base
/// reads after the step and hands to the probe with the call's span.
pub struct RangeMarker;

/// The arguments of [`RangeMarker`].
pub struct RangeMarkerArgs<'a> {
    /// The function the point belongs to.
    pub function: &'a str,
    /// The tensors the function was called with or returned.
    pub tensors: &'a [&'a Tensor],
    pub record: &'a mut Tensor,
}

impl Op for RangeMarker {
    const NAME: &'static str = "range_marker";
    type Args<'a> = RangeMarkerArgs<'a>;

    fn key(arguments: &RangeMarkerArgs<'_>) -> String {
        arguments.function.to_owned()
    }

    fn arguments<'a>(arguments: &'a mut RangeMarkerArgs<'_>) -> Vec<Arg<'a>> {
        let mut list = vec![Arg::Text(arguments.function)];
        list.extend(arguments.tensors.iter().map(|tensor| Arg::Read(tensor)));
        list.push(Arg::Write(arguments.record));
        list
    }
}
