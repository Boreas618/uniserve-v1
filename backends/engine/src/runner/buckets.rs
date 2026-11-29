//! Bucket choice: which captured size a forward is padded into.
//!
//! A captured graph addresses fixed buffers, so a forward may only be served by a graph captured
//! for a size that holds it, and each batch runs in the smallest captured bucket that holds it.
//! This module is the arithmetic of that rule and nothing else: a [`Shape`] states the rows and
//! tokens of one kind of work and, for a media computation, the extent it is captured for, a
//! [`Bucket`] is a captured size, and [`Buckets`] selects the captured bucket that serves a shape
//! and states the order in which the buckets are captured.
//!
//! The ordering rules:
//!
//! - the smallest captured bucket that holds a forward serves it, never a larger one, and a
//!   forward no bucket holds is an error, never an eager fallback;
//! - captures run largest first, so the smaller captures reuse the allocator blocks of the
//!   larger ones.
//!
//! Everything here is host arithmetic on plain integers, so it is testable without a device and
//! runs on the scheduler's critical path without allocating: [`Buckets::select`] scans a sorted
//! vector and [`Bucket::holds`] compares a few integers.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::batch::{Extent, Shape, StepMode};
use crate::error::{Error, Result};

/// A captured size: the rows and tokens a bucket's graph holds, and what it computes.
///
/// Buckets are ordered by function and mode first, then rows, then tokens, so that the smallest
/// bucket holding a shape is the first one an ascending scan finds and the largest bucket is the
/// last. The ordering is what the capture order and the preemption order both read.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct Bucket {
    pub function: Cow<'static, str>,
    pub mode: StepMode,
    pub rows: u32,
    pub tokens: u32,
    /// A media computation's extent, and [`Extent::None`] for causal-LM steps.
    pub extent: Extent,
    /// The request this bucket serves as `(frames, width, height)`, when the extent alone does not
    /// say: a layout states latents, and a request states output frames and a resolution.
    pub serves: Option<(u32, u32, u32)>,
    /// The rows per rank an expert step of this bucket's graph holds, or zero outside an expert
    /// union. A union's ranks agree a step's rows before they launch, and the graph is the one whose
    /// rows hold them: the expert work of a decode step is then shaped for the rows a decode step
    /// exchanges, not for the largest prefill any rank could send.
    pub capacity: u32,
    /// The parts a step of this bucket is cut into and run interleaved
    /// (`evoserve::schedule::Bucket::microbatches`), `1` for a step run whole. A bucket of more
    /// is a progress bucket whose rows each part takes a consecutive run of
    /// (`crate::runner::step::parts`), or an expert join, whose forward runs once a part.
    pub microbatches: u32,
}

impl Bucket {
    /// A bucket for opaque `function` with `mode` over `rows` rows and `tokens` tokens.
    pub fn step(
        function: impl Into<Cow<'static, str>>,
        mode: StepMode,
        rows: u32,
        tokens: u32,
    ) -> Self {
        Self {
            function: function.into(),
            mode,
            rows,
            tokens,
            extent: Extent::None,
            serves: None,
            capacity: 0,
            microbatches: 1,
        }
    }

    /// This bucket, captured for an expert step of `capacity` rows per rank.
    #[must_use]
    pub(crate) fn at_capacity(&self, capacity: u32) -> Self {
        let mut bucket = self.clone();
        bucket.capacity = capacity;
        bucket
    }

    /// This bucket, its steps cut into `microbatches` parts.
    #[must_use]
    pub(crate) fn in_parts(&self, microbatches: u32) -> Self {
        let mut bucket = self.clone();
        bucket.microbatches = microbatches;
        bucket
    }

    /// Whether this bucket continues its rows from their progress on the device: a bucket of
    /// [`Bucket::stride`] above zero.
    pub fn is_decode(&self) -> bool {
        self.mode.progress
    }

    /// The tokens each row of a progress bucket takes, its rows laid out at this stride (row `r`
    /// from token `r · stride`); zero for a packed bucket, whose rows' spans are packed
    /// (`evoserve::schedule::Bucket::stride`).
    pub fn stride(&self) -> u32 {
        match self.mode.progress {
            true => self.tokens / self.rows.max(1),
            false => 0,
        }
    }

    /// The logits rows a step of this bucket computes: every token of a progress bucket, each
    /// of which chooses the token after it, and one a row of a packed bucket, its last token's.
    pub fn logits(&self) -> u32 {
        match self.mode.progress {
            true => self.tokens,
            false => self.rows,
        }
    }

    /// Whether this bucket is an ingest (prefill) bucket.
    pub fn is_prefill(&self) -> bool {
        !self.mode.host && !self.mode.progress && !self.mode.join
    }

    /// Whether this bucket is an expert-union join bucket.
    pub fn is_expert_join(&self) -> bool {
        self.mode.join
    }

    /// Whether this bucket is a host/media computation rather than a device token step.
    pub fn is_media(&self) -> bool {
        self.mode.host
    }

    /// Human-readable label combining function name and mode.
    pub fn label(&self) -> Cow<'_, str> {
        self.mode.label(&self.function)
    }

    /// Whether a forward of `shape` is served by this bucket: the same function and mode, and room
    /// for its rows and tokens. A progress shape states its rows laid out at a stride, `rows ·
    /// stride` tokens: a progress bucket holds it when it has as many rows and a stride at least
    /// the shape's, since every row of it takes one stride whatever tokens it holds.
    pub fn holds(&self, shape: &Shape) -> bool {
        if self.function != shape.function || self.mode != shape.mode {
            return false;
        }
        if self.mode.host {
            return true;
        }
        if self.mode.progress {
            let stride = shape.tokens.div_ceil(shape.rows.max(1));
            return self.rows >= shape.rows
                && self.stride() >= stride
                && self.extent == shape.extent;
        }
        self.rows >= shape.rows && self.tokens >= shape.tokens && self.extent == shape.extent
    }

    /// Whether this bucket is a causal-LM forward, and the refusal when it is not.
    pub(crate) fn causal_lm(&self) -> Result<()> {
        if self.extent == Extent::None && !self.is_media() {
            return Ok(());
        }
        Err(Error::Invariant(format!(
            "bucket {self} is a {} computation of extent {:?}, and a causal-LM runner serves none \
             of it",
            self.label(),
            self.extent
        )))
    }

    /// The shape a forward of this bucket has when the bucket is exactly full.
    pub(crate) fn shape(&self) -> Shape {
        Shape {
            function: self.function.clone(),
            mode: self.mode,
            rows: self.rows,
            tokens: self.tokens,
            extent: self.extent,
        }
    }
}

impl fmt::Display for Bucket {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.extent {
            Extent::None if self.capacity > 0 => {
                write!(formatter, "{}/{} expert rows", self.shape(), self.capacity)?;
            }
            Extent::None => self.shape().fmt(formatter)?,
            Extent::Media {
                frames,
                width,
                height,
                text_rows,
                condition_rows,
            } => write!(
                formatter,
                "{} of {frames} frames at {width}x{height}, {text_rows} text rows and \
                 {condition_rows} condition rows",
                self.function
            )?,
        }
        if self.microbatches > 1 {
            write!(formatter, " in {} microbatches", self.microbatches)?;
        }
        Ok(())
    }
}

/// Refuses a planned shape cut into parts the base cannot cut it into: none, or more than one
/// part of a shape whose rows do not continue from device progress (a prefill packs its rows'
/// tokens at offsets only the device knows, so no part boundary falls on a fixed token), or more
/// parts than rows.
fn check_microbatches(shape: &evoserve::schedule::Bucket) -> Result<()> {
    use evoserve::schedule::Bucket as Planned;

    let progress = shape.flags & Planned::PROGRESS != 0;
    let fits = match shape.microbatches {
        0 => false,
        1 => true,
        parts => progress && parts <= shape.requests,
    };
    if fits {
        return Ok(());
    }

    Err(Error::Invalid(format!(
        "runner planned `{}` at {} tokens and {} requests in {} microbatches: the base cuts a \
         progress step into parts of at least one row each, and runs every other \
         step whole",
        shape.function, shape.tokens, shape.requests, shape.microbatches
    )))
}

/// The buckets one runner captures, in the order it captures them.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct Buckets {
    /// Every bucket, ascending by size.
    ascending: Vec<Bucket>,
}

impl Buckets {
    /// The bucket set holding exactly `buckets`, each once.
    pub(crate) fn new(buckets: impl IntoIterator<Item = Bucket>) -> Self {
        let set: BTreeSet<Bucket> = buckets.into_iter().collect();
        Self {
            ascending: set.into_iter().collect(),
        }
    }

    /// Expands shapes planned by `Runner::buckets` into engine execution buckets (with the
    /// required `StepMode` variants per shape, preserving expert capacity classes).
    pub(crate) fn from_planned(
        shapes: &[evoserve::schedule::Bucket],
        sampled: bool,
    ) -> Result<Self> {
        use evoserve::schedule::Bucket as Planned;

        let mut buckets = Vec::new();
        for shape in shapes {
            if shape.requests == 0 {
                return Err(Error::Invalid(format!(
                    "runner planned bucket `{}` with 0 requests",
                    shape.function
                )));
            }
            check_microbatches(shape)?;
            let first = buckets.len();
            let function = shape.function.clone();
            if shape.flags & Planned::JOIN != 0 {
                buckets.push(
                    Bucket::step(function, StepMode::EXPERT_JOIN, 1, 1).at_capacity(shape.capacity),
                );
            } else if shape.flags & Planned::HOST != 0 {
                buckets.push(
                    Bucket::step(function, StepMode::HOST, shape.requests, shape.tokens)
                        .at_capacity(shape.capacity),
                );
            } else if shape.flags & Planned::PROGRESS != 0 {
                // A progress shape lays its rows out at its stride, a whole number of tokens a
                // row: one for a decode, a step's next token and the tokens proposed after it
                // for a model that proposes.
                let tokens = shape.requests * shape.stride().max(1);
                buckets.push(
                    Bucket::step(
                        function.clone(),
                        StepMode::DECODE_GREEDY,
                        shape.requests,
                        tokens,
                    )
                    .at_capacity(shape.capacity),
                );
                if sampled {
                    buckets.push(
                        Bucket::step(function, StepMode::DECODE_SAMPLED, shape.requests, tokens)
                            .at_capacity(shape.capacity),
                    );
                }
            } else {
                let tokens = shape.tokens.max(shape.requests);
                for mode in [
                    StepMode::PREFILL_WRITE,
                    StepMode::PREFILL_OUTPUT,
                    StepMode::PREFILL_GREEDY,
                    StepMode::PREFILL_SCORED,
                ] {
                    buckets.push(
                        Bucket::step(function.clone(), mode, shape.requests, tokens)
                            .at_capacity(shape.capacity),
                    );
                }
            }

            // Every mode of the shape is cut into the parts the runner gave it.
            for bucket in &mut buckets[first..] {
                bucket.microbatches = shape.microbatches;
            }
        }
        if buckets.is_empty() {
            return Err(Error::Invalid("runner planned no usable buckets".into()));
        }
        Ok(Self::new(buckets))
    }

    /// The scheduled function names a runner over these buckets serves.
    ///
    /// Expert-union join buckets (`mode.join`) are auxiliary buckets issued beside a batch and
    /// serve no scheduled function.
    pub(crate) fn functions(&self) -> Vec<String> {
        let mut served = BTreeSet::new();
        for bucket in self.iter() {
            if bucket.mode.join {
                continue;
            }
            served.insert(bucket.function.as_ref().to_owned());
        }
        served.into_iter().collect()
    }

    /// The largest decode row count and prefill token count the set captures: **the batch bound the
    /// scheduler may admit**, not an estimate of one.
    pub(crate) fn bounds(&self) -> (u32, u32) {
        let mut rows = 0;
        let mut tokens = 0;
        for bucket in self.iter() {
            if bucket.extent != Extent::None || bucket.mode.host {
                continue;
            }
            rows = rows.max(bucket.rows);
            tokens = tokens.max(bucket.tokens);
        }
        (rows, tokens)
    }

    /// Every bucket, ascending by size.
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = &Bucket> + ExactSizeIterator {
        self.ascending.iter()
    }

    /// Whether the set holds no bucket.
    pub(crate) fn is_empty(&self) -> bool {
        self.ascending.is_empty()
    }

    /// The smallest bucket that holds `shape`, if the set has one ([`Bucket::holds`]).
    pub(crate) fn select(&self, shape: &Shape) -> Option<Bucket> {
        self.ascending
            .iter()
            .find(|bucket| bucket.holds(shape))
            .cloned()
    }

    /// The buckets in capture order: largest first, so smaller captures reuse the allocator blocks
    /// of the larger ones.
    pub(crate) fn capture_order(&self) -> impl Iterator<Item = &Bucket> {
        self.ascending.iter().rev()
    }

    /// Whether the set holds `bucket`.
    pub(crate) fn contains(&self, bucket: &Bucket) -> bool {
        self.ascending.binary_search(bucket).is_ok()
    }
}

#[cfg(test)]
impl Bucket {
    /// The bucket of a rank's join: one step's forward over one row that holds no token.
    pub(crate) const fn expert_join() -> Self {
        Self {
            function: Cow::Borrowed("expert_join"),
            mode: StepMode::EXPERT_JOIN,
            rows: 1,
            tokens: 1,
            extent: Extent::None,
            serves: None,
            capacity: 0,
            microbatches: 1,
        }
    }

    /// A decode bucket of `rows` rows.
    pub const fn decode(rows: u32, greedy: bool) -> Self {
        Self {
            function: Cow::Borrowed("decode"),
            mode: if greedy {
                StepMode::DECODE_GREEDY
            } else {
                StepMode::DECODE_SAMPLED
            },
            rows,
            tokens: rows,
            extent: Extent::None,
            serves: None,
            capacity: 0,
            microbatches: 1,
        }
    }

    /// A progress bucket of `function` over `rows` rows of `stride` tokens each.
    pub(crate) const fn strided(
        function: &'static str,
        rows: u32,
        stride: u32,
        greedy: bool,
    ) -> Self {
        Self {
            function: Cow::Borrowed(function),
            mode: if greedy {
                StepMode::DECODE_GREEDY
            } else {
                StepMode::DECODE_SAMPLED
            },
            rows,
            tokens: rows * stride,
            extent: Extent::None,
            serves: None,
            capacity: 0,
            microbatches: 1,
        }
    }

    /// A prefill bucket of `rows` rows holding `tokens` tokens with `mode`.
    pub(crate) const fn prefill(rows: u32, tokens: u32, mode: StepMode) -> Self {
        Self {
            function: Cow::Borrowed("prefill"),
            mode,
            rows,
            tokens,
            extent: Extent::None,
            serves: None,
            capacity: 0,
            microbatches: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planned_shape(
        function: &'static str,
        requests: u32,
        tokens: u32,
    ) -> evoserve::schedule::Bucket {
        use evoserve::schedule::Bucket as Planned;
        let flags = match function {
            "decode" | "chain" => Planned::PROGRESS,
            "expert_join" => Planned::JOIN,
            _ => 0,
        };
        evoserve::schedule::Bucket {
            function: function.into(),
            tokens,
            requests,
            micros: 0,
            capacity: 0,
            flags,
            microbatches: 1,
        }
    }

    #[test]
    fn a_model_runner_serves_the_functions_its_buckets_are_planned_as() {
        let buckets = Buckets::from_planned(
            &[
                planned_shape("decode", 8, 8),
                planned_shape("prefill", 8, 64),
            ],
            true,
        )
        .unwrap();

        assert_eq!(buckets.functions(), vec!["decode", "prefill"]);
    }

    /// A progress shape of several tokens a row is laid out at its stride, its sampled variant
    /// beside the greedy one, and nothing else is prepared beside it.
    #[test]
    fn a_progress_shape_of_several_tokens_a_row_is_strided() {
        let buckets = Buckets::from_planned(
            &[
                planned_shape("chain", 8, 32),
                planned_shape("prefill", 8, 64),
            ],
            true,
        )
        .unwrap();

        assert_eq!(buckets.functions(), vec!["chain", "prefill"]);
        let strided: Vec<&Bucket> = buckets.iter().filter(|b| b.is_decode()).collect();
        assert_eq!(strided.len(), 2);
        assert!(strided.iter().all(|b| b.stride() == 4 && b.logits() == 32));

        // It holds a step of as many rows whose rows hold at most its stride, and no other.
        let greedy = strided.iter().find(|b| b.mode.greedy).unwrap();
        let held =
            |rows, stride| Shape::step("chain", StepMode::DECODE_GREEDY, rows, rows * stride);
        assert!(greedy.holds(&held(8, 4)) && greedy.holds(&held(3, 1)));
        assert!(!greedy.holds(&held(9, 1)) && !greedy.holds(&held(2, 5)));
    }

    #[test]
    fn a_host_bucket_serves_every_request_of_its_call() {
        let host = |name: &'static str, dealt: bool| Bucket {
            function: Cow::Borrowed(name),
            mode: if dealt {
                StepMode::HOST_DEALT
            } else {
                StepMode::HOST
            },
            rows: 1,
            tokens: 0,
            extent: Extent::None,
            serves: None,
            capacity: 0,
            microbatches: 1,
        };
        let buckets = Buckets::new([
            host("encode_image", false),
            host("custom_host", true),
            Bucket::decode(1, true),
        ]);

        for rows in [1, 2, 4] {
            let batch = Shape::host("encode_image", rows, false);
            assert_eq!(buckets.select(&batch), Some(host("encode_image", false)));
        }

        assert_eq!(buckets.bounds(), (1, 1));
        assert_eq!(
            Buckets::new([host("encode_image", false)]).bounds(),
            (0, 0),
            "a set of host calls states no token admission bound"
        );
    }

    #[test]
    fn a_media_bucket_is_refused_by_a_causal_lm_runner() {
        let custom = Bucket {
            function: Cow::Borrowed("encode_image"),
            mode: StepMode::HOST,
            rows: 1,
            tokens: 64,
            extent: Extent::None,
            serves: None,
            capacity: 0,
            microbatches: 1,
        };
        let refusal = custom
            .causal_lm()
            .expect_err("a causal-LM runner serves no media bucket");
        assert!(refusal.to_string().contains("encode_image"));

        let decode = Bucket::decode(8, true);
        assert_eq!(decode.extent, Extent::None);
        assert!(!decode.is_media());
        decode
            .causal_lm()
            .expect("a decode bucket is a causal-LM bucket");
    }

    #[test]
    fn every_shape_selects_the_smallest_bucket_that_holds_it() {
        let buckets = Buckets::from_planned(
            &[
                planned_shape("decode", 1, 1),
                planned_shape("decode", 8, 8),
                planned_shape("decode", 32, 32),
                planned_shape("prefill", 8, 128),
                planned_shape("prefill", 8, 512),
                planned_shape("prefill", 16, 128),
                planned_shape("prefill", 16, 512),
                planned_shape("prefill", 32, 128),
                planned_shape("prefill", 32, 512),
            ],
            true,
        )
        .unwrap();
        let captured: Vec<Bucket> = buckets.iter().cloned().collect();
        assert!(!captured.is_empty());
        let mut selected = 0;
        for (function, mode) in [
            ("decode", StepMode::DECODE_GREEDY),
            ("decode", StepMode::DECODE_SAMPLED),
            ("prefill", StepMode::PREFILL_WRITE),
            ("prefill", StepMode::PREFILL_OUTPUT),
        ] {
            let decode = function == "decode";
            for rows in 1..=32u32 {
                let counts: Box<dyn Iterator<Item = u32>> = if decode {
                    Box::new(std::iter::once(rows))
                } else {
                    Box::new(rows..=512)
                };
                for tokens in counts {
                    let shape = Shape {
                        function: Cow::Borrowed(function),
                        mode,
                        rows,
                        tokens,
                        extent: Extent::None,
                    };
                    let expected = captured
                        .iter()
                        .filter(|bucket| bucket.holds(&shape))
                        .min_by_key(|bucket| (bucket.rows, bucket.tokens))
                        .cloned();
                    let Some(expected) = expected else {
                        assert_eq!(buckets.select(&shape), None);
                        continue;
                    };
                    selected += 1;
                    assert_eq!(buckets.select(&shape), Some(expected.clone()));
                    for bucket in &captured {
                        if bucket.holds(&shape) {
                            assert!(
                                (bucket.rows, bucket.tokens) >= (expected.rows, expected.tokens),
                                "{bucket} is smaller than {expected} for {shape}"
                            );
                        }
                    }
                }
            }
        }
        assert!(selected > 0);
    }

    #[test]
    fn an_uncovered_shape_selects_no_bucket() {
        let buckets = Buckets::from_planned(
            &[
                planned_shape("decode", 1, 1),
                planned_shape("decode", 8, 8),
                planned_shape("prefill", 8, 128),
            ],
            false,
        )
        .unwrap();
        let long = Shape::prefill(1, 129, StepMode::PREFILL_OUTPUT);
        assert!(buckets.select(&long).is_none());
        let wide = Shape::decode(9, true);
        assert!(buckets.select(&wide).is_none());
        let sampled = Shape::decode(1, false);
        assert!(buckets.select(&sampled).is_none());
        assert_eq!(buckets.bounds(), (8, 128));
    }

    #[test]
    fn the_admission_bound_is_the_largest_warmed_bucket_and_never_the_build_configs() {
        let builtins = registry::tree_builtins().expect("built-in packages build");
        let buckets = crate::runner::policy::Policy::plan_buckets(
            (builtins, None),
            &["decode", "prefill"],
            (256, 1_000_000),
            &evoserve::runner::RunnerOptions::default(),
            true,
        )
        .expect("the built-in runner plans default sizes");
        let (rows, tokens) = buckets.bounds();
        assert_eq!((rows, tokens), (128, 16384));

        for (function, mode) in [
            ("decode", StepMode::DECODE_GREEDY),
            ("decode", StepMode::DECODE_SAMPLED),
            ("prefill", StepMode::PREFILL_WRITE),
            ("prefill", StepMode::PREFILL_OUTPUT),
        ] {
            if function == "decode" {
                for count in 1..=rows {
                    let shape = Shape::decode(count, mode.greedy);
                    assert!(buckets.select(&shape).is_some(), "{shape}");
                }
            } else {
                for count in 1..=tokens {
                    let shape = Shape::prefill(1, count, mode);
                    assert!(buckets.select(&shape).is_some(), "{shape}");
                }
                for row in 1..=rows {
                    let shape = Shape::prefill(row, tokens, mode);
                    assert!(buckets.select(&shape).is_some(), "{shape}");
                }
            }
            let over = if function == "decode" {
                Shape::decode(rows + 1, mode.greedy)
            } else {
                Shape::prefill(1, tokens + 1, mode)
            };
            assert!(buckets.select(&over).is_none(), "{over}");
        }
    }

    #[test]
    fn smallest_holding_bucket_serves_a_forward() {
        let buckets = Buckets::from_planned(
            &[
                planned_shape("decode", 1, 1),
                planned_shape("decode", 8, 8),
                planned_shape("decode", 32, 32),
                planned_shape("prefill", 8, 128),
                planned_shape("prefill", 8, 512),
                planned_shape("prefill", 32, 128),
                planned_shape("prefill", 32, 512),
            ],
            false,
        )
        .unwrap();

        assert_eq!(
            buckets.select(&Shape::decode(5, true)),
            Some(Bucket::decode(8, true))
        );
        assert_eq!(
            buckets.select(&Shape::prefill(5, 200, StepMode::PREFILL_OUTPUT)),
            Some(Bucket::prefill(8, 512, StepMode::PREFILL_OUTPUT))
        );
        assert_eq!(
            buckets.select(&Shape::prefill(5, 200, StepMode::PREFILL_WRITE)),
            Some(Bucket::prefill(8, 512, StepMode::PREFILL_WRITE))
        );
        assert_eq!(buckets.select(&Shape::decode(33, true)), None);
        assert_eq!(buckets.select(&Shape::decode(5, false)), None);
    }

    #[test]
    fn capture_order_is_largest_first() {
        let buckets = Buckets::from_planned(
            &[
                planned_shape("decode", 1, 1),
                planned_shape("decode", 8, 8),
                planned_shape("prefill", 8, 64),
            ],
            false,
        )
        .unwrap();
        let order: Vec<Bucket> = buckets.capture_order().cloned().collect();
        assert_eq!(order.first(), buckets.iter().last());
        assert_eq!(order.len(), buckets.iter().len());
        assert!(order.windows(2).all(|pair| pair[0] >= pair[1]));
        let repeated = Buckets::new([
            Bucket::decode(4, true),
            Bucket::decode(4, true),
            Bucket::decode(4, true),
        ]);
        assert_eq!(repeated.iter().len(), 1);
    }

    #[test]
    fn bucket_sizes_are_consistent() {
        let buckets = Buckets::from_planned(
            &[
                planned_shape("decode", 16, 16),
                planned_shape("prefill", 16, 4),
            ],
            false,
        )
        .unwrap();
        for bucket in buckets.iter() {
            if bucket.is_decode() {
                assert_eq!(bucket.tokens, bucket.rows);
            } else {
                assert!(bucket.tokens >= bucket.rows);
            }
            assert!(bucket.holds(&bucket.shape()));
            assert!(bucket.holds(&Shape {
                function: bucket.function.clone(),
                mode: bucket.mode,
                rows: 1,
                tokens: 1,
                extent: Extent::None,
            }));
        }
    }

    #[test]
    fn planned_shapes_expand_sampling_variants_and_bounds() {
        let shapes = [
            planned_shape("decode", 1, 1),
            planned_shape("decode", 8, 8),
            planned_shape("prefill", 8, 64),
            planned_shape("prefill", 8, 256),
        ];
        let greedy = Buckets::from_planned(&shapes, false).unwrap();
        let sampled = Buckets::from_planned(&shapes, true).unwrap();
        assert!(!greedy.iter().any(|b| b.is_decode() && !b.mode.greedy));
        assert!(sampled.iter().any(|b| b.is_decode() && !b.mode.greedy));
        assert_eq!(greedy.bounds(), (8, 256));
        assert_eq!(sampled.bounds(), (8, 256));
        assert!(Buckets::from_planned(&[], false).is_err());
    }
}
