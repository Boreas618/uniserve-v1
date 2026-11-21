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

    /// The drafter's bucket behind a forward of `rows` rows holding `tokens` tokens: its
    /// entries over those tokens, then the drafts each row proposes.
    pub(crate) const fn draft(rows: u32, tokens: u32) -> Self {
        Self {
            function: Cow::Borrowed("draft"),
            mode: StepMode::DEFAULT,
            rows,
            tokens,
            extent: Extent::None,
            serves: None,
            capacity: 0,
        }
    }

    /// The drafter's bucket behind a verification bucket of `rows` rows holding
    /// `tokens = rows * (drafts + 1)` tokens, where every row has uniform query length
    /// `drafts + 1` so drafter step 0 uses grouped-Q generation FMHA (`decode: true`).
    pub(crate) const fn draft_verify(rows: u32, tokens: u32) -> Self {
        Self {
            function: Cow::Borrowed("draft"),
            mode: StepMode::VERIFY_GREEDY,
            rows,
            tokens,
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

    /// Whether this bucket is a drafter bucket.
    pub fn is_draft(&self) -> bool {
        self.function == "draft"
    }

    /// Whether this bucket is a verification drafter bucket (uniform `q_len = drafts + 1` per row).
    pub fn is_verify_draft(&self) -> bool {
        self.is_draft() && self.mode == StepMode::VERIFY_GREEDY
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

/// The decode row counts captured when the build config names none: dense small batches kept exact,
/// then strides of eight, because a bucket is captured for every size in the list.
pub(crate) fn default_decode_rows() -> Vec<u32> {
    (1..=32).chain((40..=128).step_by(8)).collect()
}

/// The prefill token counts captured when the build config names none: geometric progression from
/// small prompts up to 16K so default startups stay fast without over-padding chunks.
pub(crate) fn default_prefill_tokens() -> Vec<u32> {
    vec![
        4, 8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288,
        16384,
    ]
}

/// The row buckets of prefill graphs for a batch of at most `rows` rows.
///
/// Powers of two from eight, then `rows`, so that every batch the rank forms fits one and a bucket
/// at most doubles its rows. The last power of two below `rows` merges into it rather than leaving
/// a bucket that holds few row counts.
pub(crate) fn prefill_row_buckets(rows: u32) -> Vec<u32> {
    let mut buckets = Vec::new();
    let mut size = 8;
    while 2 * size <= rows {
        buckets.push(size);
        size *= 2;
    }
    if rows > 0 {
        buckets.push(rows);
    }
    buckets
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

    /// The scheduled function names a runner over these buckets serves.
    ///
    /// A `"prefill"` bucket serves `"prefill"` and `"refill"`; `"draft"` and `"expert_join"`
    /// are auxiliary buckets issued behind or beside a batch and serve no scheduled function.
    pub(crate) fn functions(&self) -> Vec<String> {
        let mut served = BTreeSet::new();
        for bucket in self.iter() {
            let name = bucket.function.as_ref();
            if matches!(name, "draft" | "expert_join") {
                continue;
            }
            served.insert(name.to_owned());
            if name == "prefill" {
                served.insert("refill".to_owned());
            }
        }
        served.into_iter().collect()
    }

    /// The bucket set of a build config's decode row sizes and prefill row and token sizes.
    pub fn causal_lm(rows: &[u32], tokens: &[u32], sampled: bool) -> Self {
        let mut buckets = Vec::new();
        for &rows in rows {
            buckets.push(Bucket::decode(rows, true));
            if sampled {
                buckets.push(Bucket::decode(rows, false));
            }
        }
        for bucket in prefill_row_buckets(rows.iter().copied().max().unwrap_or(0)) {
            for &count in tokens {
                // A prefill chunk never holds fewer tokens than rows: a row holds at least one.
                for mode in [
                    StepMode::PREFILL_WRITE,
                    StepMode::PREFILL_OUTPUT,
                    StepMode::PREFILL_GREEDY,
                    StepMode::PREFILL_SCORED,
                ] {
                    buckets.push(Bucket::prefill(bucket, count.max(bucket), mode));
                }
            }
        }
        Self::new(buckets)
    }

    /// The bucket set of a rank that admits batches of `rows` rows and `tokens` tokens, from the
    /// sizes the deployment configured and the default sizes where it configured none.
    pub(crate) fn for_batch(
        decode: Option<&[u32]>,
        prefill: Option<&[u32]>,
        rows: u32,
        tokens: u32,
        sampled: bool,
    ) -> Result<Self> {
        let mut decode: Vec<u32> = match decode {
            Some(sizes) => sizes.to_vec(),
            None => default_decode_rows(),
        };
        let mut prefill: Vec<u32> = match prefill {
            Some(sizes) => sizes.to_vec(),
            None => default_prefill_tokens(),
        };
        decode.retain(|size| *size != 0 && *size <= rows);
        prefill.retain(|size| *size != 0 && *size <= tokens);
        if decode.is_empty() && prefill.is_empty() {
            return Err(Error::Invalid(format!(
                "no captured bucket fits a batch of {rows} rows and {tokens} tokens"
            )));
        }
        Ok(Self::causal_lm(&decode, &prefill, sampled))
    }

    /// The set of a deployment that speculates with its model's drafter, verifying at most
    /// `drafts` drafts a row: each decode bucket becomes the verification bucket of its rows
    /// ([`Bucket::verify`]), and every prefill and verification size gains the drafter's bucket
    /// ([`Bucket::draft`]).
    #[must_use]
    pub fn with_drafts(&self, drafts: u32) -> Self {
        if drafts == 0 {
            return self.clone();
        }

        let mut buckets = Vec::with_capacity(2 * self.ascending.len());
        for bucket in &self.ascending {
            let target = if bucket.is_decode() {
                Bucket::verify(bucket.rows, drafts, bucket.mode.greedy)
            } else {
                bucket.clone()
            };
            let drafted =
                target.extent == Extent::None && !target.is_media() && !target.is_expert_join();
            let is_verify = target.is_verify();
            let (rows, tokens) = (target.rows, target.tokens);
            buckets.push(target);

            if drafted {
                if is_verify {
                    buckets.push(Bucket::draft_verify(rows, tokens));
                } else {
                    buckets.push(Bucket::draft(rows, tokens));
                }
            }
        }
        Self::new(buckets)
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

    #[test]
    fn a_model_runner_serves_the_functions_its_buckets_are_planned_as() {
        let buckets = Buckets::causal_lm(&[8], &[64], true);

        assert_eq!(
            buckets.functions(),
            vec!["decode", "prefill", "refill"],
            "a prefill and a decode batch route to the rank, and a refill chunk runs as a prefill"
        );
    }

    #[test]
    fn a_speculating_rank_verifies_and_its_drafter_serves_no_function() {
        let buckets = Buckets::causal_lm(&[8], &[64], true).with_drafts(3);

        assert_eq!(buckets.functions(), vec!["prefill", "refill", "verify"]);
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
        let buckets = Buckets::causal_lm(&[1, 8, 32], &[128, 512], true);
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
        let buckets = Buckets::causal_lm(&[1, 8], &[128], false);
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
        let buckets =
            Buckets::for_batch(None, None, 256, 1_000_000, true).expect("the default sizes");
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
        let buckets = Buckets::causal_lm(&[1, 8, 32], &[128, 512], false);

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
        let buckets = Buckets::causal_lm(&[1, 8], &[64], false);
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
        let buckets = Buckets::causal_lm(&[16], &[4], false);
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
    fn the_capture_set_is_the_bucket_set() {
        let buckets = Buckets::for_batch(Some(&[1, 2, 4, 8]), Some(&[512]), 256, 40960, true)
            .expect("the deployment's sizes");
        assert_eq!(buckets.iter().len(), 12);

        let defaults =
            Buckets::for_batch(None, None, u32::MAX, u32::MAX, true).expect("the default sizes");
        let (rows, tokens) = (default_decode_rows(), default_prefill_tokens());
        let mut stated: BTreeSet<Bucket> = BTreeSet::new();
        for &row in &rows {
            stated.insert(Bucket::decode(row, true));
            stated.insert(Bucket::decode(row, false));
        }
        let largest = rows.iter().copied().max().unwrap_or(0);
        for row in prefill_row_buckets(largest) {
            for &count in &tokens {
                for mode in [
                    StepMode::PREFILL_WRITE,
                    StepMode::PREFILL_OUTPUT,
                    StepMode::PREFILL_GREEDY,
                    StepMode::PREFILL_SCORED,
                ] {
                    stated.insert(Bucket::prefill(row, count.max(row), mode));
                }
            }
        }
        assert_eq!(defaults.iter().len(), stated.len());
        for bucket in &stated {
            assert!(defaults.contains(bucket), "{bucket}");
        }
    }

    #[test]
    fn the_default_sizes_are_clamped_to_the_batch_bound() {
        let buckets =
            Buckets::for_batch(None, None, 8, 64, false).expect("default sizes within the bound");
        for bucket in buckets.iter() {
            assert!(bucket.rows <= 8, "{bucket}");
            assert!(bucket.tokens <= 64, "{bucket}");
        }
        assert!(
            buckets
                .select(&Shape::prefill(8, 64, StepMode::PREFILL_WRITE))
                .is_some()
        );
        for rows in 1..=8 {
            assert_eq!(
                buckets
                    .select(&Shape::decode(rows, true))
                    .map(|bucket| bucket.rows),
                Some(rows)
            );
        }
    }

    #[test]
    fn a_configured_size_above_the_bound_is_not_captured() {
        let buckets = Buckets::for_batch(Some(&[4, 1024]), Some(&[512]), 8, 64, false)
            .expect("the sizes below the bound fit");
        assert!(buckets.contains(&Bucket::decode(4, true)));
        assert!(!buckets.contains(&Bucket::decode(1024, true)));
        assert!(
            buckets
                .iter()
                .all(|bucket| bucket.is_decode() || bucket.tokens <= 4)
        );
    }

    #[test]
    fn sizes_that_all_exceed_the_bound_are_refused() {
        assert!(Buckets::for_batch(Some(&[256]), Some(&[4096]), 8, 64, false).is_err());
        assert!(Buckets::for_batch(Some(&[8, 256]), Some(&[4096]), 8, 64, false).is_ok());
    }

    #[test]
    fn sampling_variants_follow_the_deployment() {
        let rows = [4_u32];
        let greedy = Buckets::for_batch(Some(&rows), None, 8, 64, false).expect("a bucket set");
        let sampled = Buckets::for_batch(Some(&rows), None, 8, 64, true).expect("a bucket set");
        assert!(
            !greedy
                .iter()
                .any(|bucket| bucket.is_decode() && !bucket.mode.greedy)
        );
        assert!(
            sampled
                .iter()
                .any(|bucket| bucket.is_decode() && !bucket.mode.greedy)
        );
        let shape = Shape::decode(4, true);
        assert_eq!(greedy.select(&shape), sampled.select(&shape));
    }

    #[test]
    fn the_bounds_are_what_the_set_captures() {
        let buckets =
            Buckets::for_batch(Some(&[1, 8]), Some(&[0, 64, 256]), u32::MAX, u32::MAX, true)
                .expect("sizes within the bound");
        assert_eq!(buckets.bounds(), (8, 256));
        assert!(!buckets.contains(&Bucket::prefill(8, 0, StepMode::PREFILL_WRITE)));
        let defaults =
            Buckets::for_batch(None, None, u32::MAX, u32::MAX, false).expect("the default sizes");
        let (rows, tokens) = defaults.bounds();
        assert_eq!(rows, default_decode_rows().into_iter().max().unwrap());
        assert_eq!(tokens, default_prefill_tokens().into_iter().max().unwrap());
    }
}
