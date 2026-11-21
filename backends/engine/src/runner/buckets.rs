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

use crate::batch::{Extent, Shape, StepMode, is_token_function};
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
}

impl Bucket {
    /// The bucket of a rank's join: one step's forward over one row that holds no token, the
    /// rank having no batch of its own.
    pub(crate) const fn expert_join() -> Self {
        Self {
            function: Cow::Borrowed("expert_join"),
            mode: StepMode::DEFAULT,
            rows: 1,
            tokens: 1,
            extent: Extent::None,
            serves: None,
            capacity: 0,
        }
    }

    /// This bucket, captured for an expert step of `capacity` rows per rank.
    #[must_use]
    pub(crate) fn at_capacity(&self, capacity: u32) -> Self {
        let mut bucket = self.clone();
        bucket.capacity = capacity;
        bucket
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
        }
    }

    /// A verification bucket of `rows` verifications of at most `drafts` drafts each: a row is
    /// a committed token followed by its drafts, so the bucket holds `rows · (drafts + 1)`
    /// tokens.
    pub(crate) const fn verify(rows: u32, drafts: u32, greedy: bool) -> Self {
        Self {
            function: Cow::Borrowed("verify"),
            mode: if greedy {
                StepMode::VERIFY_GREEDY
            } else {
                StepMode::VERIFY_SAMPLED
            },
            rows,
            tokens: rows * (drafts + 1),
            extent: Extent::None,
            serves: None,
            capacity: 0,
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
        }
    }

    /// A video prompt text-encoding bucket of `rows` rows holding `tokens` tokens.
    pub(crate) const fn encode(rows: u32, tokens: u32) -> Self {
        Self {
            function: Cow::Borrowed("text_encoding"),
            mode: StepMode::DEFAULT,
            rows,
            tokens,
            extent: Extent::None,
            serves: None,
            capacity: 0,
        }
    }

    /// An eager vision-conditioned text-encoding bucket of `rows` rows holding `tokens` tokens.
    pub(crate) const fn condition_encode(rows: u32, tokens: u32) -> Self {
        Self {
            function: Cow::Borrowed("condition_encoding"),
            mode: StepMode::DEFAULT,
            rows,
            tokens,
            extent: Extent::None,
            serves: None,
            capacity: 0,
        }
    }

    /// A denoising bucket: one step over `rows` requests of `layout`.
    pub(crate) const fn denoise(rows: u32, layout: proto::video::Layout) -> Self {
        Self {
            function: Cow::Borrowed("denoise"),
            mode: StepMode::DEFAULT,
            rows,
            tokens: 0,
            extent: Extent::Latents(layout),
            serves: None,
            capacity: 0,
        }
    }

    /// An audio decode bucket: one track of `layout`'s audio, decoded to interleaved PCM.
    pub(crate) const fn audio(rows: u32, layout: proto::video::Layout) -> Self {
        Self {
            function: Cow::Borrowed("audio_decode"),
            mode: StepMode::DEFAULT,
            rows,
            tokens: 0,
            extent: Extent::Latents(layout),
            serves: None,
            capacity: 0,
        }
    }

    /// A video clip decode bucket: one clip of `frames` raster frames at `height` by `width`.
    pub(crate) const fn clip(frames: u32, height: u32, width: u32) -> Self {
        Self {
            function: Cow::Borrowed("video_decode"),
            mode: StepMode::DEFAULT,
            rows: 1,
            tokens: 0,
            extent: Extent::Clip {
                frames,
                height,
                width,
            },
            serves: None,
            capacity: 0,
        }
    }

    /// A host call's bucket for `function`, without a captured graph.
    pub(crate) const fn host(function: &'static str, dealt: bool) -> Self {
        Self {
            function: Cow::Borrowed(function),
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
        }
    }

    /// The same bucket, stating the request `(frames, width, height)` it serves.
    pub(crate) const fn serving(mut self, frames: u32, width: u32, height: u32) -> Self {
        self.serves = Some((frames, width, height));
        self
    }

    /// Whether this bucket is a decode bucket.
    pub fn is_decode(&self) -> bool {
        self.function == "decode"
    }

    /// Whether this bucket is a verification bucket.
    pub fn is_verify(&self) -> bool {
        self.function == "verify"
    }

    /// Whether this bucket is a prefill bucket.
    pub fn is_prefill(&self) -> bool {
        self.function == "prefill"
    }

    /// Whether this bucket is an expert-union join bucket.
    pub fn is_expert_join(&self) -> bool {
        self.function == "expert_join"
    }

    /// Whether this bucket is a media computation rather than a causal-LM forward.
    pub fn is_media(&self) -> bool {
        !is_token_function(&self.function)
    }

    /// Human-readable label combining function name and mode.
    pub fn label(&self) -> Cow<'_, str> {
        self.mode.label(&self.function)
    }

    /// Whether a forward of `shape` is served by this bucket: the same function and mode, room
    /// for its rows and tokens, and, for a media computation, the extent the bucket was captured
    /// for.
    pub fn holds(&self, shape: &Shape) -> bool {
        if self.function != shape.function || self.mode != shape.mode {
            return false;
        }
        if self.mode.host {
            return true;
        }
        self.rows >= shape.rows
            && self.tokens >= shape.tokens
            && match shape.extent {
                Extent::None => true,
                Extent::Request {
                    frames,
                    width,
                    height,
                    text_rows,
                    condition_rows,
                } => self.serves_request(frames, width, height, text_rows, condition_rows),
                stated => self.extent == stated,
            }
    }

    /// Whether this bucket serves a request of `frames` frames at `width` by `height`.
    fn serves_request(
        &self,
        frames: u32,
        width: u32,
        height: u32,
        text_rows: u32,
        condition_rows: u32,
    ) -> bool {
        let same = |served: (u32, u32, u32)| served == (frames, width, height);
        match (self.function.as_ref(), self.extent) {
            (
                "video_decode" | "decode_video",
                Extent::Clip {
                    width: columns,
                    height: rows,
                    ..
                },
            ) => (columns, rows) == (width, height),
            ("audio_decode" | "decode_audio", _) => {
                self.serves.is_none_or(|served| served.0 == frames)
            }
            (_, Extent::Latents(layout)) => {
                self.serves.is_none_or(same)
                    && layout.text_rows >= text_rows
                    && layout.condition_rows >= condition_rows
                    && (layout.condition_rows > 0) == (condition_rows > 0)
            }
            _ => self.serves.is_none_or(same),
        }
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
                write!(formatter, "{}/{} expert rows", self.shape(), self.capacity)
            }
            Extent::None => self.shape().fmt(formatter),
            Extent::Request {
                frames,
                width,
                height,
                ..
            } => write!(
                formatter,
                "{}/{} rows/a request of {frames} frames at {width}x{height}",
                self.label(),
                self.rows
            ),
            Extent::Latents(layout) => write!(
                formatter,
                "{}/{} rows/{} latents {}x{}x{}{} and {} condition rows",
                self.label(),
                self.rows,
                layout.video.frames,
                layout.video.height,
                layout.video.width,
                layout.video.channels,
                if layout.audio.is_some() {
                    " with audio"
                } else {
                    ""
                },
                layout.condition_rows
            ),
            Extent::Clip {
                frames,
                height,
                width,
            } => write!(
                formatter,
                "{}/{} clip {frames}x{height}x{width}",
                self.label(),
                self.rows
            ),
        }
    }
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
        shapes: &[uniserve::schedule::Bucket],
        sampled: bool,
    ) -> Result<Self> {
        let mut buckets = Vec::new();
        for shape in shapes {
            if shape.requests == 0 {
                return Err(Error::Invalid(format!(
                    "runner planned bucket `{}` with 0 requests",
                    shape.function
                )));
            }
            let function = shape.function.as_ref();
            match function {
                "decode" => {
                    buckets.push(Bucket::decode(shape.requests, true).at_capacity(shape.capacity));
                    if sampled {
                        buckets.push(
                            Bucket::decode(shape.requests, false).at_capacity(shape.capacity),
                        );
                    }
                }
                "verify" => {
                    if shape.tokens < shape.requests {
                        return Err(Error::Invalid(format!(
                            "runner planned `verify` bucket with {} tokens for {} requests",
                            shape.tokens, shape.requests
                        )));
                    }
                    let drafts = (shape.tokens / shape.requests).saturating_sub(1);
                    buckets.push(
                        Bucket::verify(shape.requests, drafts, true).at_capacity(shape.capacity),
                    );
                    if sampled {
                        buckets.push(
                            Bucket::verify(shape.requests, drafts, false)
                                .at_capacity(shape.capacity),
                        );
                    }
                }
                "prefill" => {
                    let tokens = shape.tokens.max(shape.requests);
                    for mode in [
                        StepMode::PREFILL_WRITE,
                        StepMode::PREFILL_OUTPUT,
                        StepMode::PREFILL_GREEDY,
                        StepMode::PREFILL_SCORED,
                    ] {
                        buckets.push(
                            Bucket::prefill(shape.requests, tokens, mode)
                                .at_capacity(shape.capacity),
                        );
                    }
                }
                "expert_join" => {
                    buckets.push(Bucket::expert_join().at_capacity(shape.capacity));
                }
                other => {
                    buckets.push(Bucket {
                        function: Cow::Owned(other.to_owned()),
                        mode: StepMode::DECODE_GREEDY,
                        rows: shape.requests,
                        tokens: shape.tokens.max(shape.requests),
                        extent: Extent::None,
                        serves: None,
                        capacity: shape.capacity,
                    });
                }
            }
        }
        if buckets.is_empty() {
            return Err(Error::Invalid("runner planned no usable buckets".into()));
        }
        Ok(Self::new(buckets))
    }

    /// The scheduled function names a runner over these buckets serves.
    ///
    /// `"expert_join"` is an auxiliary bucket issued beside a batch and serves no scheduled
    /// function.
    pub(crate) fn functions(&self) -> Vec<String> {
        let mut served = BTreeSet::new();
        for bucket in self.iter() {
            let name = bucket.function.as_ref();
            if name == "expert_join" {
                continue;
            }
            served.insert(name.to_owned());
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
mod tests {
    use super::*;

    fn planned_shape(
        function: &'static str,
        requests: u32,
        tokens: u32,
    ) -> uniserve::schedule::Bucket {
        uniserve::schedule::Bucket {
            function: function.into(),
            tokens,
            requests,
            micros: 0,
            capacity: 0,
        }
    }

    #[test]
    fn a_model_runner_serves_the_functions_its_buckets_are_planned_as() {
        let buckets = Buckets::from_planned(
            &[planned_shape("decode", 8, 8), planned_shape("prefill", 8, 64)],
            true,
        )
        .unwrap();

        assert_eq!(buckets.functions(), vec!["decode", "prefill"]);
    }

    #[test]
    fn a_speculating_rank_verifies_without_auxiliary_drafter_buckets() {
        let buckets = Buckets::from_planned(
            &[
                planned_shape("verify", 8, 32),
                planned_shape("prefill", 8, 64),
            ],
            true,
        )
        .unwrap();

        assert_eq!(buckets.functions(), vec!["prefill", "verify"]);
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
            &uniserve::runner::RunnerOptions::default(),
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
