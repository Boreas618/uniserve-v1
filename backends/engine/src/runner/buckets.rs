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
//! - the smallest declared bucket that holds a forward serves it, never a larger one; a forward
//!   whose shape exceeds every declared bucket is an error, while a declared bucket whose graph
//!   is not yet captured runs eagerly on the serving stream while its graph captures in the
//!   background;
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

use crate::batch::{BatchExtent, Shape, StepMode};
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
    /// A media computation's extent, and [`BatchExtent::None`] for causal-LM steps.
    pub extent: BatchExtent,
    /// The request this bucket serves as `(frames, width, height)`, when the extent alone does not
    /// say: a layout states latents, and a request states output frames and a resolution.
    pub serves: Option<(u32, u32, u32)>,
    /// The rows per rank an expert step of this bucket's graph holds, or zero outside an expert
    /// union. A union's ranks agree a step's rows before they launch, and the graph is the one whose
    /// rows hold them: the expert work of a decode step is then shaped for the rows a decode step
    /// exchanges, not for the largest prefill any rank could send.
    pub capacity: u32,
    /// The parts a step of this bucket is cut into and run interleaved
    /// (`hlse::schedule::Bucket::microbatches`), `1` for a step run whole. A bucket of more
    /// is a progress bucket whose rows each part takes a consecutive run of
    /// (`crate::runner::step::plan`), or an expert join, whose forward runs once a part.
    pub microbatches: u32,
}

/// Native-plan class key identifying one distinct kernel family (function, step mode, expert-union
/// capacity, microbatch split, and media extent).
pub(crate) type PlanModeClass = (Cow<'static, str>, StepMode, u32, u32, BatchExtent);

/// Native-plan key covering every hidden, attention, MLP, and MoE kernel whose leading dimension
/// and decode-vs-prefill dispatch branch are determined by `(function, stride, tokens, capacity,
/// microbatches, extent)` (`stride == 0` for prefill, `1` for single-token decode, `1 + drafts`
/// for speculative verify).
pub(crate) type PlanTokenTier = (Cow<'static, str>, u32, u32, u32, u32, BatchExtent);

/// Native-plan key covering `lm_head` shapes whose leading dimension is [`Bucket::logits`] and
/// whose projection path depends on whether the mode is greedy (`StepMode::is_greedy()`, which may
/// take the fused `LmHeadArgmax` path for small row counts and skip `cuBLASLt` `lm_head` GEMM) or
/// projects full logits (`SAMPLED` / `OUTPUT` / `SCORED`, which always invoke `cuBLASLt` GEMM).
pub(crate) type PlanLogitsTier = (Cow<'static, str>, u32, bool, u32, u32, BatchExtent);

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
            extent: BatchExtent::None,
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
        self.mode.is_progress()
    }

    /// The tokens each row of a progress bucket takes, its rows laid out at this stride (row `r`
    /// from token `r · stride`); zero for a packed bucket, whose rows' spans are packed
    /// (`hlse::schedule::Bucket::stride`).
    pub fn stride(&self) -> u32 {
        match self.mode.is_progress() {
            true => self.tokens / self.rows.max(1),
            false => 0,
        }
    }

    /// The logits rows a step of this bucket computes: every token of a progress bucket, each
    /// of which chooses the token after it, and one a row of a packed bucket, its last token's.
    pub fn logits(&self) -> u32 {
        match self.mode.is_progress() {
            true => self.tokens,
            false => self.rows,
        }
    }

    /// The native-plan kernel class for this bucket (`(function, mode, capacity, microbatches,
    /// extent)`).
    pub(crate) fn mode_class(&self) -> PlanModeClass {
        (
            self.function.clone(),
            self.mode,
            self.capacity,
            self.microbatches,
            self.extent,
        )
    }

    /// The native-plan token-dimension tier for this bucket (`(function, stride, tokens, capacity,
    /// microbatches, extent)`).
    pub(crate) fn token_tier(&self) -> PlanTokenTier {
        (
            self.function.clone(),
            self.stride(),
            self.tokens,
            self.capacity,
            self.microbatches,
            self.extent,
        )
    }

    /// The native-plan logits-dimension tier for this bucket (`(function, logits, is_greedy,
    /// capacity, microbatches, extent)`).
    pub(crate) fn logits_tier(&self) -> PlanLogitsTier {
        (
            self.function.clone(),
            self.logits(),
            self.mode.is_greedy(),
            self.capacity,
            self.microbatches,
            self.extent,
        )
    }

    /// Whether this bucket is an ingest (prefill) bucket.
    pub fn is_prefill(&self) -> bool {
        !self.mode.is_host() && !self.mode.is_progress() && !self.mode.is_join()
    }

    /// Whether this bucket is an expert-union join bucket.
    pub fn is_expert_join(&self) -> bool {
        self.mode.is_join()
    }

    /// Whether this bucket is a host/media computation rather than a device token step.
    pub fn is_media(&self) -> bool {
        self.mode.is_host()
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
        if self.mode.is_host() {
            return true;
        }
        if self.mode.is_progress() {
            let stride = shape.tokens.div_ceil(shape.rows.max(1));
            return self.rows >= shape.rows
                && self.stride() >= stride
                && self.extent == shape.extent;
        }
        self.rows >= shape.rows && self.tokens >= shape.tokens && self.extent == shape.extent
    }

    /// Whether this bucket is a causal-LM forward, and the refusal when it is not.
    pub(crate) fn causal_lm(&self) -> Result<()> {
        if self.extent == BatchExtent::None && !self.is_media() {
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
            BatchExtent::None if self.capacity > 0 => {
                write!(formatter, "{}/{} expert rows", self.shape(), self.capacity)?;
            }
            BatchExtent::None => self.shape().fmt(formatter)?,
            BatchExtent::Media {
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
fn check_microbatches(shape: &hlse::schedule::Bucket) -> Result<()> {
    use hlse::schedule::Bucket as Planned;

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
    pub(crate) fn from_planned(shapes: &[hlse::schedule::Bucket], sampled: bool) -> Result<Self> {
        use hlse::schedule::Bucket as Planned;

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
    /// Expert-union join buckets (`mode.is_join()`) are auxiliary buckets issued beside a batch and
    /// serve no scheduled function.
    pub(crate) fn functions(&self) -> Vec<String> {
        let mut served = BTreeSet::new();
        for bucket in self.iter() {
            if bucket.mode.is_join() {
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
            if bucket.extent != BatchExtent::None || bucket.mode.is_host() {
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

/// Foreground startup graph-warmup profile derived from launch context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WarmupProfile {
    /// Cold start: warms latency-sensitive greedy decode/verify ladders, the widest chunked
    /// prefill (`PREFILL_WRITE` and `PREFILL_GREEDY`) buckets per family so any GPU assuming a
    /// prefill role (including live `D -> P` or `Unified` switches) executes chunked prefill via
    /// CUDA graphs on step 1, and all media / expert join buckets, without pre-capturing scored,
    /// sampled, or intermediate prefill tiers.
    Cold,
    /// Co-resident epoch replacement succeeding a live predecessor: bounds warmed decode/verify
    /// rows to the smallest tier holding `active_rows` (all tiers when `0`), includes sampled
    /// decode/verify tiers (and the widest `PREFILL_OUTPUT` bucket) when `warm_sampled` is true,
    /// warms the widest chunked prefill (`PREFILL_WRITE` and `PREFILL_GREEDY`) buckets per family,
    /// and when `active_rows > 0 && block_tokens > 1`, pre-captures the compact continuation-tail
    /// prefill buckets (`tokens <= active_rows * (block_tokens - 1)`) at the active row tier so
    /// migrated requests' uncheckpointed sub-block tails execute via CUDA graphs on step 1 instead
    /// of falling back to eager + background capture during the switchover pause window.
    Replace {
        warm_sampled: bool,
        active_rows: u32,
        block_tokens: u32,
    },
}

impl WarmupProfile {
    /// Derives the startup warmup profile from an optional predecessor descriptor and KV block
    /// token size (`kv_cache.block_tokens()`).
    pub(crate) fn from_predecessor(
        predecessor: Option<&proto::request::wire::Predecessor>,
        block_tokens: u32,
    ) -> Self {
        match predecessor {
            None => Self::Cold,
            Some(predecessor) => Self::Replace {
                warm_sampled: predecessor.warm_sampled,
                active_rows: predecessor.active_rows,
                block_tokens,
            },
        }
    }
}

/// Picks the latency-sensitive active working set captured before an epoch starts serving:
/// - All expert-join and media buckets.
/// - Per `(function, capacity, microbatches, extent)` family:
///   - Decode/verify buckets: greedy decode/verify tiers (or all decode tiers when no greedy tier
///     exists), capped to the smallest tier holding `active_rows` under [`WarmupProfile::Replace`]
///     when `active_rows > 0`, plus sampled decode/verify tiers up to that same row bound when
///     `warm_sampled` is true.
///   - Prefill buckets: the widest `PREFILL_WRITE` and widest `PREFILL_GREEDY` bucket per function
///     (plus widest `PREFILL_OUTPUT` when `warm_sampled` is true, or the widest prefill bucket as
///     fallback for prefill-only families without write/greedy modes). Because `capture_order`
///     captures largest-first, warming these two chunked-prefill buckets adds zero peak VRAM while
///     preventing eager fallback and contended background instantiation whenever a replica takes
///     prefill traffic for the first time (cold start or live `D -> P` / `Unified` role switch).
///     Intermediate prefill tiers and `PREFILL_SCORED` remain lazy-captured on demand.
///
/// Preserves the relative order of `buckets`.
pub(crate) fn hot_startup_buckets(buckets: &[Bucket], profile: WarmupProfile) -> Vec<Bucket> {
    let (warm_sampled, active_rows, block_tokens) = match profile {
        WarmupProfile::Cold => (false, 0, 0),
        WarmupProfile::Replace {
            warm_sampled,
            active_rows,
            block_tokens,
        } => (warm_sampled, active_rows, block_tokens),
    };

    let mut selected = BTreeSet::new();
    let mut families: std::collections::BTreeMap<(u32, u32, BatchExtent), Vec<&Bucket>> =
        std::collections::BTreeMap::new();
    for bucket in buckets {
        if bucket.is_expert_join() || bucket.is_media() {
            selected.insert(bucket.clone());
            continue;
        }
        families
            .entry((bucket.capacity, bucket.microbatches, bucket.extent))
            .or_default()
            .push(bucket);
    }

    for family in families.into_values() {
        let mut decode_by_fn: std::collections::BTreeMap<&str, Vec<&Bucket>> =
            std::collections::BTreeMap::new();
        let mut prefill_by_fn: std::collections::BTreeMap<&str, Vec<&Bucket>> =
            std::collections::BTreeMap::new();
        for &bucket in &family {
            if bucket.is_decode() {
                decode_by_fn
                    .entry(bucket.function.as_ref())
                    .or_default()
                    .push(bucket);
            } else if bucket.is_prefill() {
                prefill_by_fn
                    .entry(bucket.function.as_ref())
                    .or_default()
                    .push(bucket);
            }
        }
        let has_decode = !decode_by_fn.is_empty();
        for decode_any in decode_by_fn.into_values() {
            let decode_greedy: Vec<&Bucket> = decode_any
                .iter()
                .copied()
                .filter(|b| b.mode.is_greedy())
                .collect();
            let primary = if decode_greedy.is_empty() {
                &decode_any
            } else {
                &decode_greedy
            };
            select_rows_up_to(primary, active_rows, &mut selected);

            if warm_sampled {
                let decode_sampled: Vec<&Bucket> = decode_any
                    .iter()
                    .copied()
                    .filter(|b| !b.mode.is_greedy())
                    .collect();
                select_rows_up_to(&decode_sampled, active_rows, &mut selected);
            }
        }

        // Warm the widest chunked-prefill (`PREFILL_WRITE` and `PREFILL_GREEDY`, plus
        // `PREFILL_OUTPUT` when sampled traffic is active) per function in every family so
        // replicas switching from Decode to Prefill or Unified never hit cold graph capture +
        // eager fallback on their first prefill steps.
        for group in prefill_by_fn.into_values() {
            let mut matched = false;
            for mode in [StepMode::PREFILL_WRITE, StepMode::PREFILL_GREEDY] {
                if let Some(widest) = group
                    .iter()
                    .copied()
                    .filter(|b| b.mode == mode)
                    .max_by_key(|b| (b.tokens, b.rows))
                {
                    selected.insert(widest.clone());
                    matched = true;
                }
            }
            if warm_sampled
                && let Some(widest) = group
                    .iter()
                    .copied()
                    .filter(|b| b.mode == StepMode::PREFILL_OUTPUT)
                    .max_by_key(|b| (b.tokens, b.rows))
            {
                selected.insert(widest.clone());
                matched = true;
            }
            if !matched
                && !has_decode
                && let Some(fallback) = group.iter().copied().max_by_key(|b| (b.tokens, b.rows))
            {
                selected.insert(fallback.clone());
            }
        }
    }

    // On a live replacement (`active_rows > 0`) with multi-token KV blocks (`block_tokens > 1`),
    // each migrated request carries up to `block_tokens - 1` uncheckpointed tail tokens past its
    // last full block boundary. Pre-capturing the compact continuation-tail prefill buckets across
    // every row tier up to the active row cap (`rows <= row_cap`, `tokens <= rows * (block_tokens - 1)`)
    // covers both full-batch and partial-wave landing steps without first-step eager fallback or
    // concurrent background graph capture during the switchover pause window.
    if active_rows > 0 && block_tokens > 1 {
        let tail_budget = active_rows.saturating_mul(block_tokens - 1);
        let mut tail_groups: std::collections::BTreeMap<
            (&str, StepMode, u32, u32, BatchExtent),
            Vec<&Bucket>,
        > = std::collections::BTreeMap::new();
        for bucket in buckets {
            if !bucket.is_prefill() {
                continue;
            }
            let tail_mode = bucket.mode == StepMode::PREFILL_WRITE
                || bucket.mode == StepMode::PREFILL_GREEDY
                || (warm_sampled && bucket.mode == StepMode::PREFILL_OUTPUT);
            if !tail_mode {
                continue;
            }
            if bucket.capacity > tail_budget {
                continue;
            }
            tail_groups
                .entry((
                    bucket.function.as_ref(),
                    bucket.mode,
                    bucket.capacity,
                    bucket.microbatches,
                    bucket.extent,
                ))
                .or_default()
                .push(bucket);
        }
        for group in tail_groups.into_values() {
            let Some(row_cap) = group
                .iter()
                .map(|b| b.rows)
                .filter(|&rows| rows >= active_rows)
                .min()
                .or_else(|| group.iter().map(|b| b.rows).max())
            else {
                continue;
            };
            let mut by_rows: std::collections::BTreeMap<u32, Vec<&Bucket>> =
                std::collections::BTreeMap::new();
            for &bucket in group.iter().filter(|b| b.rows <= row_cap) {
                by_rows.entry(bucket.rows).or_default().push(bucket);
            }
            for (rows, tier) in by_rows {
                let row_tail_budget = rows.saturating_mul(block_tokens - 1).min(tail_budget);
                let mut matched_any = false;
                for &bucket in tier.iter().filter(|b| b.tokens <= row_tail_budget) {
                    selected.insert(bucket.clone());
                    matched_any = true;
                }
                if !matched_any && let Some(&smallest) = tier.iter().min_by_key(|b| b.tokens) {
                    selected.insert(smallest.clone());
                }
            }
        }
    }

    buckets
        .iter()
        .filter(|bucket| selected.contains(*bucket))
        .cloned()
        .collect()
}

/// Inserts every bucket in `group` up to the smallest available row tier holding `active_rows`
/// (or all of `group` when `active_rows == 0`).
fn select_rows_up_to(group: &[&Bucket], active_rows: u32, selected: &mut BTreeSet<Bucket>) {
    if group.is_empty() {
        return;
    }
    if active_rows == 0 {
        selected.extend(group.iter().copied().cloned());
        return;
    }
    let row_cap = group
        .iter()
        .map(|b| b.rows)
        .filter(|&rows| rows >= active_rows)
        .min()
        .or_else(|| group.iter().map(|b| b.rows).max())
        .unwrap_or(active_rows);
    for &bucket in group.iter().filter(|b| b.rows <= row_cap) {
        selected.insert(bucket.clone());
    }
}

/// Picks the minimal representative subset of `buckets` whose native planning walks cover every
/// independent GEMM, MoE, attention, `lm_head`, and mode-specific kernel shape on the device:
///
/// 1. The single widest `(tokens, rows)` bucket per distinct
///    `(function, mode, capacity, microbatches, extent)` class (covers every mode-specific kernel
///    family and exact peak workspace scratch).
/// 2. One representative per distinct `(function, stride, tokens, capacity, microbatches, extent)`
///    tier (preferring logits-computing greedy modes, then widest `rows`) so every distinct
///    token-row matrix shape `M = tokens` and decode-vs-prefill branch has its native tactics tuned
///    and cubins loaded before serving or eager fallback.
/// 3. One representative per distinct
///    `(function, logits, is_greedy, capacity, microbatches, extent)` tier among
///    `StepMode::has_outputs()` buckets not already covered by (1)–(2) (preferring non-scored
///    modes and smallest `tokens`) so low-row greedy fused `LmHeadArgmax` buckets never shadow
///    non-greedy (`SAMPLED` / `OUTPUT` / `SCORED`) `cuBLASLt` `lm_head` GEMM shapes.
/// 4. For `StepMode::PREFILL_SCORED` buckets whose prompt-scoring tail `tokens % max_logits` is
///    non-zero and not yet covered as a non-greedy (`is_greedy = false`) logits tier of that
///    function, the smallest scored bucket producing that tail chunk.
///
/// Preserves the relative order of `buckets`.
pub(crate) fn plan_tier_buckets(buckets: &[Bucket]) -> Vec<Bucket> {
    let mut selected: BTreeSet<Bucket> = BTreeSet::new();

    // 1. Widest bucket per distinct `(function, mode, capacity, microbatches, extent)` class.
    let widest_modes = widest_by(
        buckets.iter(),
        |b| {
            (
                b.function.as_ref(),
                b.mode,
                b.capacity,
                b.microbatches,
                b.extent,
            )
        },
        |b| (b.tokens, b.rows),
    );
    selected.extend(widest_modes.into_iter().cloned());

    // 2. One representative per distinct `(function, stride, tokens, capacity, microbatches,
    //    extent)` tier. Prefer logits-computing greedy modes so one walk covers both hidden
    //    (`M = tokens`) and greedy `lm_head` shapes.
    let mut covered_tokens: BTreeSet<PlanTokenTier> =
        selected.iter().map(Bucket::token_tier).collect();
    let mut best_by_token: std::collections::BTreeMap<PlanTokenTier, &Bucket> =
        std::collections::BTreeMap::new();
    for bucket in buckets {
        let tier = bucket.token_tier();
        if covered_tokens.contains(&tier) {
            continue;
        }
        let rank = (
            bucket.mode.has_outputs() && bucket.mode.is_greedy(),
            bucket.mode.has_outputs(),
            bucket.rows,
        );
        best_by_token
            .entry(tier)
            .and_modify(|held| {
                let held_rank = (
                    held.mode.has_outputs() && held.mode.is_greedy(),
                    held.mode.has_outputs(),
                    held.rows,
                );
                if rank > held_rank {
                    *held = bucket;
                }
            })
            .or_insert(bucket);
    }
    for (tier, bucket) in best_by_token {
        covered_tokens.insert(tier);
        selected.insert(bucket.clone());
    }

    // 3. One representative per distinct
    //    `(function, logits, is_greedy, capacity, microbatches, extent)` tier among buckets that
    //    project logits (`has_outputs()`). Separating `is_greedy` guarantees low-row greedy fused
    //    `LmHeadArgmax` buckets never mask non-greedy `cuBLASLt` `lm_head` GEMM shapes. Within a
    //    tier, prefer non-scored modes and smallest `tokens` to keep the walk lightweight.
    let mut covered_logits: BTreeSet<PlanLogitsTier> = selected
        .iter()
        .filter(|b| b.mode.has_outputs())
        .map(Bucket::logits_tier)
        .collect();
    let mut best_by_logits: std::collections::BTreeMap<PlanLogitsTier, &Bucket> =
        std::collections::BTreeMap::new();
    for bucket in buckets {
        if !bucket.mode.has_outputs() {
            continue;
        }
        let tier = bucket.logits_tier();
        if covered_logits.contains(&tier) {
            continue;
        }
        let rank = (!bucket.mode.is_scores(), std::cmp::Reverse(bucket.tokens));
        best_by_logits
            .entry(tier)
            .and_modify(|held| {
                let held_rank = (!held.mode.is_scores(), std::cmp::Reverse(held.tokens));
                if rank > held_rank {
                    *held = bucket;
                }
            })
            .or_insert(bucket);
    }
    for (tier, bucket) in best_by_logits {
        covered_logits.insert(tier);
        selected.insert(bucket.clone());
    }

    // 4. `PREFILL_SCORED` chunks prompt scoring by `max_logits` across all buckets
    //    (`ModelRunner::score_prompt`), invoking non-greedy `compute_logits` (`is_greedy = false`)
    //    with any non-zero tail `tokens % max_logits`. Cover any tail not already represented as a
    //    non-greedy logits tier in `covered_logits`.
    let max_logits = buckets.iter().map(Bucket::logits).max().unwrap_or(1).max(1);
    let mut best_by_tail: std::collections::BTreeMap<PlanLogitsTier, &Bucket> =
        std::collections::BTreeMap::new();
    for bucket in buckets {
        if !bucket.mode.is_scores() {
            continue;
        }
        let rem = bucket.tokens % max_logits;
        if rem == 0 {
            continue;
        }
        let tail_tier = (
            bucket.function.clone(),
            rem,
            false,
            bucket.capacity,
            bucket.microbatches,
            bucket.extent,
        );
        if covered_logits.contains(&tail_tier) {
            continue;
        }
        best_by_tail
            .entry(tail_tier)
            .and_modify(|held| {
                if (bucket.tokens, bucket.rows) < (held.tokens, held.rows) {
                    *held = bucket;
                }
            })
            .or_insert(bucket);
    }
    for bucket in best_by_tail.into_values() {
        selected.insert(bucket.clone());
    }

    buckets
        .iter()
        .filter(|bucket| selected.contains(*bucket))
        .cloned()
        .collect()
}

/// Picks the buckets walked by a rank's synchronous load planning pass before quota division:
/// [`hot_startup_buckets`] for `profile` union [`plan_tier_buckets`] so every native kernel
/// family's first-use plan, exact peak workspace scratch, and every independent `(tokens, logits)`
/// GEMM/attention/MoE shape tier are tuned before serving begins without capturing extra graphs.
/// Preserves the relative order of `buckets`.
pub(crate) fn load_plan_buckets(buckets: &[Bucket], profile: WarmupProfile) -> Vec<Bucket> {
    let mut selected: BTreeSet<Bucket> =
        hot_startup_buckets(buckets, profile).into_iter().collect();
    selected.extend(plan_tier_buckets(buckets));

    buckets
        .iter()
        .filter(|bucket| selected.contains(*bucket))
        .cloned()
        .collect()
}

fn widest_by<'a, K: Ord, S: Ord>(
    buckets: impl IntoIterator<Item = &'a Bucket>,
    key: impl Fn(&'a Bucket) -> K,
    size: impl Fn(&'a Bucket) -> S,
) -> Vec<&'a Bucket> {
    let mut widest: std::collections::BTreeMap<K, &'a Bucket> = std::collections::BTreeMap::new();
    for bucket in buckets {
        widest
            .entry(key(bucket))
            .and_modify(|held| {
                if size(bucket) > size(held) {
                    *held = bucket;
                }
            })
            .or_insert(bucket);
    }
    widest.into_values().collect()
}

/// Orders `buckets` for a live generation update, returning `(ordered, hot_count)`:
/// - Actively replayed buckets (`uses > 0`) come first in descending replay-count order (ties
///   broken by descending bucket size) and form the foreground set.
/// - When no bucket has been replayed yet (`uses` has no positive hits in `buckets`), falls back
///   to [`hot_startup_buckets`] (or the first bucket when empty) as the foreground set.
/// - Remaining unused buckets follow, optionally rank-sharded (`shard_cold == true`).
pub(crate) fn order_for_update(
    buckets: &[Bucket],
    uses: &std::collections::HashMap<Bucket, u64>,
    rank: usize,
    ranks: usize,
    shard_cold: bool,
) -> (Vec<Bucket>, usize) {
    let mut hot: Vec<Bucket> = buckets
        .iter()
        .filter(|bucket| uses.get(*bucket).copied().unwrap_or(0) > 0)
        .cloned()
        .collect();
    hot.sort_by(|a, b| {
        let ua = uses.get(a).copied().unwrap_or(0);
        let ub = uses.get(b).copied().unwrap_or(0);
        ub.cmp(&ua).then_with(|| b.cmp(a))
    });

    if hot.is_empty() {
        hot = hot_startup_buckets(buckets, WarmupProfile::Cold);
        if hot.is_empty()
            && let Some(first) = buckets.first()
        {
            hot.push(first.clone());
        }
    }

    let hot_set: BTreeSet<Bucket> = hot.iter().cloned().collect();
    let cold: Vec<Bucket> = buckets
        .iter()
        .filter(|bucket| !hot_set.contains(*bucket))
        .cloned()
        .collect();
    let cold = if shard_cold {
        rank_sharded_order(&cold, rank, ranks)
    } else {
        cold
    };

    let hot_count = hot.len();
    hot.extend(cold);
    (hot, hot_count)
}

/// Reorders `buckets` for parallel load planning across `ranks` ranks in one process so each rank
/// tunes a disjoint stripe first and then walks peers' stripes in reverse order, maximizing
/// `ops::selection` cache hits across peer ranks without duplicate cuBLASLt timing runs.
pub(crate) fn rank_sharded_order(buckets: &[Bucket], rank: usize, ranks: usize) -> Vec<Bucket> {
    if ranks <= 1 || buckets.len() <= 1 {
        return buckets.to_vec();
    }
    let stripe = rank % ranks;
    let mut own = Vec::with_capacity(buckets.len().div_ceil(ranks));
    let mut others = Vec::with_capacity(buckets.len());
    for (index, bucket) in buckets.iter().enumerate() {
        if index % ranks == stripe {
            own.push(bucket.clone());
        } else {
            others.push(bucket.clone());
        }
    }
    others.reverse();
    own.extend(others);
    own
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
            extent: BatchExtent::None,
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
            extent: BatchExtent::None,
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
            extent: BatchExtent::None,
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
            extent: BatchExtent::None,
            serves: None,
            capacity: 0,
            microbatches: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planned_shape(function: &'static str, requests: u32, tokens: u32) -> hlse::schedule::Bucket {
        use hlse::schedule::Bucket as Planned;
        let flags = match function {
            "decode" | "chain" | "verify" => Planned::PROGRESS,
            "expert_join" => Planned::JOIN,
            _ => 0,
        };
        hlse::schedule::Bucket {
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
        let greedy = strided.iter().find(|b| b.mode.is_greedy()).unwrap();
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
            extent: BatchExtent::None,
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
            extent: BatchExtent::None,
            serves: None,
            capacity: 0,
            microbatches: 1,
        };
        let refusal = custom
            .causal_lm()
            .expect_err("a causal-LM runner serves no media bucket");
        assert!(refusal.to_string().contains("encode_image"));

        let decode = Bucket::decode(8, true);
        assert_eq!(decode.extent, BatchExtent::None);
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
                        extent: BatchExtent::None,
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
        let store = std::sync::Arc::new(crate::stats::Store::new());
        let buckets = crate::runner::policy::WasmRunner::plan_buckets(
            (builtins, None),
            &["decode", "prefill"],
            (256, 1_000_000),
            &hlse::runner::RunnerOptions::default(),
            true,
            &store,
            std::sync::Arc::new(registry::Unreachable),
        )
        .expect("the built-in runner plans default sizes");
        let (rows, tokens) = buckets.bounds();
        // Default decode rows extend to `limits.requests` (256) without silent truncation at 128,
        // while default prefill tokens stay bounded at the default batched-token ceiling (8192)
        // and never stretch to the 1M-token `max_model_len` build config.
        assert_eq!((rows, tokens), (256, 8192));

        for (function, mode) in [
            ("decode", StepMode::DECODE_GREEDY),
            ("decode", StepMode::DECODE_SAMPLED),
            ("prefill", StepMode::PREFILL_WRITE),
            ("prefill", StepMode::PREFILL_OUTPUT),
        ] {
            if function == "decode" {
                for count in 1..=rows {
                    let shape = Shape::decode(count, mode.is_greedy());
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
                Shape::decode(rows + 1, mode.is_greedy())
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
                extent: BatchExtent::None,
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
        assert!(!greedy.iter().any(|b| b.is_decode() && !b.mode.is_greedy()));
        assert!(sampled.iter().any(|b| b.is_decode() && !b.mode.is_greedy()));
        assert_eq!(greedy.bounds(), (8, 256));
        assert_eq!(sampled.bounds(), (8, 256));
        assert!(Buckets::from_planned(&[], false).is_err());
    }

    #[test]
    fn hot_startup_and_load_plan_bound_large_bucket_sets() {
        let mut shapes = Vec::new();
        for rows in [1, 8, 16, 32, 64] {
            shapes.push(planned_shape("decode", rows, rows));
        }
        for rows in [1, 2, 4, 8, 16, 32, 64] {
            for tokens in [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192] {
                if tokens >= rows {
                    shapes.push(planned_shape("prefill", rows, tokens));
                }
            }
        }
        let buckets = Buckets::from_planned(&shapes, true).unwrap();
        let all: Vec<Bucket> = buckets.capture_order().cloned().collect();
        assert!(all.len() > 200);

        let cold_hot = hot_startup_buckets(&all, WarmupProfile::Cold);
        // Cold start warms the greedy decode ladder plus the widest chunked prefill
        // (`PREFILL_WRITE` and `PREFILL_GREEDY`) buckets so any replica assuming a prefill role
        // runs graphed prefill immediately; sampled, scored, and intermediate prefill tiers remain
        // lazy.
        assert_eq!(cold_hot.len(), 7);
        for rows in [1, 8, 16, 32, 64] {
            assert!(cold_hot.contains(&Bucket::decode(rows, true)));
        }
        assert!(cold_hot.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_WRITE)));
        assert!(cold_hot.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(
            !cold_hot
                .iter()
                .any(|b| b.is_decode() && !b.mode.is_greedy())
        );
        assert!(
            !cold_hot
                .iter()
                .any(|b| b.mode == StepMode::PREFILL_OUTPUT || b.mode == StepMode::PREFILL_SCORED)
        );
        assert!(!cold_hot.contains(&Bucket::prefill(16, 512, StepMode::PREFILL_GREEDY)));

        // Co-resident greedy replacement at concurrency 16 with `block_tokens = 0` bounds decode
        // tiers to <= 16 plus the widest `PREFILL_WRITE` and `PREFILL_GREEDY` buckets.
        let greedy_replace = hot_startup_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: false,
                active_rows: 16,
                block_tokens: 0,
            },
        );
        assert_eq!(greedy_replace.len(), 5);
        for rows in [1, 8, 16] {
            assert!(greedy_replace.contains(&Bucket::decode(rows, true)));
        }
        assert!(!greedy_replace.contains(&Bucket::decode(32, true)));
        assert!(!greedy_replace.contains(&Bucket::decode(64, true)));
        assert!(greedy_replace.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_WRITE)));
        assert!(greedy_replace.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(!greedy_replace.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_OUTPUT)));
        assert!(!greedy_replace.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_SCORED)));

        // Co-resident greedy replacement at concurrency 16 with `block_tokens = 16` warms the same
        // decode tiers + widest chunked prefill buckets plus compact continuation-tail prefill
        // buckets across all row tiers up to 16 (`rows <= 16`, `tokens <= rows * 15`,
        // `PREFILL_WRITE` and `PREFILL_GREEDY` only), covering partial-wave landing steps without
        // cold captures.
        let tail_replace = hot_startup_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: false,
                active_rows: 16,
                block_tokens: 16,
            },
        );
        for rows in [1, 8, 16] {
            assert!(tail_replace.contains(&Bucket::decode(rows, true)));
        }
        assert!(tail_replace.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_WRITE)));
        assert!(tail_replace.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(tail_replace.contains(&Bucket::prefill(1, 32, StepMode::PREFILL_GREEDY)));
        assert!(tail_replace.contains(&Bucket::prefill(8, 32, StepMode::PREFILL_GREEDY)));
        assert!(tail_replace.contains(&Bucket::prefill(8, 64, StepMode::PREFILL_GREEDY)));
        assert!(!tail_replace.contains(&Bucket::prefill(8, 128, StepMode::PREFILL_GREEDY)));
        for tokens in [32, 64, 128] {
            assert!(tail_replace.contains(&Bucket::prefill(16, tokens, StepMode::PREFILL_WRITE)));
            assert!(tail_replace.contains(&Bucket::prefill(16, tokens, StepMode::PREFILL_GREEDY)));
        }
        assert!(!tail_replace.contains(&Bucket::prefill(16, 256, StepMode::PREFILL_GREEDY)));
        assert!(!tail_replace.contains(&Bucket::prefill(32, 32, StepMode::PREFILL_GREEDY)));
        assert!(!tail_replace.contains(&Bucket::prefill(16, 64, StepMode::PREFILL_OUTPUT)));
        assert!(!tail_replace.contains(&Bucket::prefill(16, 64, StepMode::PREFILL_SCORED)));

        // Idle sampled replacement warms both greedy and sampled decode tiers plus widest
        // `PREFILL_WRITE`, `PREFILL_GREEDY`, and `PREFILL_OUTPUT` (excluding `PREFILL_SCORED`).
        let hot = hot_startup_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: true,
                active_rows: 0,
                block_tokens: 16,
            },
        );
        assert_eq!(hot.len(), 13);
        for rows in [1, 8, 16, 32, 64] {
            assert!(hot.contains(&Bucket::decode(rows, true)));
            assert!(hot.contains(&Bucket::decode(rows, false)));
        }
        assert!(hot.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_WRITE)));
        assert!(hot.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(hot.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_OUTPUT)));
        assert!(!hot.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_SCORED)));

        // `load_plan_buckets` plans the startup decode set plus every independent
        // `(mode, stride, tokens, logits, is_greedy)` native-plan tier without inflating
        // `hot_startup_buckets`: 5 decode greedy + 5 decode sampled + 4 prefill mode widest +
        // 8 remaining prefill token tiers (32..4096) + 5 remaining greedy prefill logits tiers
        // (rows 1, 2, 4, 8, 16) + 6 remaining non-greedy prefill logits tiers (rows 1..32) = 33
        // out of >260 buckets.
        let planned = load_plan_buckets(&all, WarmupProfile::Cold);
        assert_eq!(planned.len(), 33);
        for rows in [1, 8, 16, 32, 64] {
            assert!(planned.contains(&Bucket::decode(rows, true)));
            assert!(planned.contains(&Bucket::decode(rows, false)));
        }
        assert!(planned.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(planned.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_SCORED)));
        assert!(planned.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_OUTPUT)));
        assert!(planned.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_WRITE)));
        for tokens in [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192] {
            assert!(
                planned.iter().any(|b| b.is_prefill() && b.tokens == tokens),
                "missing prefill token tier {tokens}"
            );
        }
        for rows in [1, 2, 4, 8, 16, 32, 64] {
            for greedy in [true, false] {
                assert!(
                    planned.iter().any(|b| b.is_prefill()
                        && b.mode.has_outputs()
                        && b.mode.is_greedy() == greedy
                        && b.logits() == rows),
                    "missing prefill logits tier rows={rows} greedy={greedy}"
                );
            }
        }

        let replace_planned = load_plan_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: false,
                active_rows: 16,
                block_tokens: 0,
            },
        );
        // Every independent decode/prefill tier is still pre-planned even when `hot_startup_buckets`
        // only pre-captures decode rows <= 16.
        assert_eq!(replace_planned.len(), 33);
        assert!(replace_planned.contains(&Bucket::decode(16, true)));
        assert!(replace_planned.contains(&Bucket::decode(32, true)));
        assert!(replace_planned.contains(&Bucket::decode(64, true)));
        assert!(replace_planned.contains(&Bucket::decode(64, false)));
        assert!(replace_planned.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));

        let r0 = rank_sharded_order(&planned, 0, 2);
        let r1 = rank_sharded_order(&planned, 1, 2);
        assert_eq!(r0.len(), planned.len());
        assert_eq!(r1.len(), planned.len());
        assert_ne!(
            r0[0], r1[0],
            "peer ranks start on disjoint stripes to share GEMM selections"
        );
        let s0: BTreeSet<_> = r0.into_iter().collect();
        let s1: BTreeSet<_> = r1.into_iter().collect();
        assert_eq!(s0, s1);

        // Live update ordering prioritizes actively used buckets into the foreground set.
        let mut uses = std::collections::HashMap::new();
        uses.insert(Bucket::decode(16, true), 5000);
        uses.insert(Bucket::decode(8, true), 1200);
        uses.insert(Bucket::prefill(1, 8192, StepMode::PREFILL_WRITE), 300);
        let (ordered, hot_count) = order_for_update(&all, &uses, 0, 2, true);
        assert_eq!(ordered.len(), all.len());
        assert_eq!(hot_count, 3);
        assert_eq!(ordered[0], Bucket::decode(16, true));
        assert_eq!(ordered[1], Bucket::decode(8, true));
        assert_eq!(
            ordered[2],
            Bucket::prefill(1, 8192, StepMode::PREFILL_WRITE)
        );
    }

    #[test]
    fn hot_startup_buckets_bounds_speculative_decode_working_set() {
        let mut shapes = Vec::new();
        for rows in [1, 2, 4, 8, 16, 24, 32, 48, 64] {
            shapes.push(planned_shape("verify", rows, rows * 4));
        }
        for rows in [8, 16, 32, 64] {
            for tokens in [
                8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192,
            ] {
                if tokens >= rows {
                    shapes.push(planned_shape("prefill", rows, tokens));
                }
            }
        }
        let buckets = Buckets::from_planned(&shapes, true).unwrap();
        let all: Vec<Bucket> = buckets.capture_order().cloned().collect();
        assert_eq!(all.len(), 250);

        let verify = |rows: u32, greedy: bool| Bucket {
            function: "verify".into(),
            mode: if greedy {
                StepMode::DECODE_GREEDY
            } else {
                StepMode::DECODE_SAMPLED
            },
            rows,
            tokens: rows * 4,
            extent: BatchExtent::None,
            serves: None,
            capacity: 0,
            microbatches: 1,
        };

        // Cold start warms all 9 verify_greedy tiers plus the widest `PREFILL_WRITE` and
        // `PREFILL_GREEDY` buckets, leaving sampled, scored, and smaller prefill tiers out.
        let cold_hot = hot_startup_buckets(&all, WarmupProfile::Cold);
        assert_eq!(cold_hot.len(), 11);
        for rows in [1, 2, 4, 8, 16, 24, 32, 48, 64] {
            assert!(cold_hot.contains(&verify(rows, true)));
        }
        assert!(cold_hot.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_WRITE)));
        assert!(cold_hot.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(
            !cold_hot
                .iter()
                .any(|b| b.mode == StepMode::PREFILL_OUTPUT || b.mode == StepMode::PREFILL_SCORED)
        );

        // Co-resident greedy replacement at active_rows=16 with block_tokens=0 warms
        // [1, 2, 4, 8, 16] plus the widest `PREFILL_WRITE` and `PREFILL_GREEDY` buckets.
        let greedy_c16 = hot_startup_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: false,
                active_rows: 16,
                block_tokens: 0,
            },
        );
        assert_eq!(greedy_c16.len(), 7);
        for rows in [1, 2, 4, 8, 16] {
            assert!(greedy_c16.contains(&verify(rows, true)));
        }
        for rows in [24, 32, 48, 64] {
            assert!(!greedy_c16.contains(&verify(rows, true)));
        }
        assert!(greedy_c16.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_WRITE)));
        assert!(greedy_c16.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));

        // Co-resident sampled replacement at active_rows=8 with block_tokens=0 warms greedy and
        // sampled <= 8 plus widest `PREFILL_WRITE`, `PREFILL_GREEDY`, and `PREFILL_OUTPUT`.
        let sampled_c8 = hot_startup_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: true,
                active_rows: 8,
                block_tokens: 0,
            },
        );
        assert_eq!(sampled_c8.len(), 11);
        for rows in [1, 2, 4, 8] {
            assert!(sampled_c8.contains(&verify(rows, true)));
            assert!(sampled_c8.contains(&verify(rows, false)));
        }
        assert!(!sampled_c8.contains(&verify(16, false)));
        assert!(sampled_c8.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_WRITE)));
        assert!(sampled_c8.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(sampled_c8.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_OUTPUT)));
        assert!(!sampled_c8.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_SCORED)));

        // `load_plan_buckets` covers every independent `(mode, stride, tokens, logits, is_greedy)`
        // native-plan tier (all 9 verify greedy + all 9 verify sampled tiers, all 16 prefill token
        // tiers, all 4 greedy + 4 non-greedy prefill logits tiers, and the scored tail chunk
        // `128 % 256`) while leaving `hot_startup_buckets` at 8 captured buckets:
        // 9 verify_greedy + 9 verify_sampled + 4 prefill widest + 15 remaining prefill token tiers
        // + 3 remaining non-greedy prefill logits tiers (8, 16, 32) + 1 scored tail (128) = 41.
        let planned_c8 = load_plan_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: true,
                active_rows: 8,
                block_tokens: 0,
            },
        );
        assert_eq!(planned_c8.len(), 41);
        assert!(planned_c8.contains(&verify(64, true)));
        assert!(planned_c8.contains(&verify(64, false)));
        assert!(planned_c8.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(planned_c8.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_WRITE)));
        assert!(planned_c8.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_OUTPUT)));
        assert!(planned_c8.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_SCORED)));
        for tokens in [
            8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192,
        ] {
            assert!(
                planned_c8
                    .iter()
                    .any(|b| b.is_prefill() && b.tokens == tokens),
                "missing prefill token tier {tokens}"
            );
        }
        for rows in [1, 2, 4, 8, 16, 24, 32, 48, 64] {
            assert!(
                planned_c8.contains(&verify(rows, true)),
                "missing verify greedy tier {rows}"
            );
            assert!(
                planned_c8.contains(&verify(rows, false)),
                "missing verify sampled tier {rows}"
            );
        }
    }

    #[test]
    fn plan_tier_buckets_separates_greedy_and_non_greedy_lm_head_and_stride() {
        // 1. Low-row `DECODE_SAMPLED` (1, 2, 4, 8) and `PREFILL_SCORED` tails <= 8 must never be
        //    shadowed by greedy `LmHeadArgmax` buckets under `WarmupProfile::Cold`.
        let all = vec![
            Bucket::decode(1, true),
            Bucket::decode(1, false),
            Bucket::decode(2, true),
            Bucket::decode(2, false),
            Bucket::decode(4, true),
            Bucket::decode(4, false),
            Bucket::decode(8, true),
            Bucket::decode(8, false),
            Bucket::decode(16, true),
            Bucket::decode(16, false),
            // Prefill with `PREFILL_GREEDY(4, 4)` + `PREFILL_SCORED(16, 20)` (`20 % 16 = 4`) and
            // NO `PREFILL_OUTPUT(4, *)`: Step 4 must select `PREFILL_SCORED(16, 20)` because
            // greedy `PREFILL_GREEDY(4, 4)` does not cover non-greedy `compute_logits(M = 4)`.
            Bucket::prefill(4, 4, StepMode::PREFILL_GREEDY),
            Bucket::prefill(16, 20, StepMode::PREFILL_SCORED),
            Bucket::prefill(16, 32, StepMode::PREFILL_SCORED),
            Bucket::prefill(16, 32, StepMode::PREFILL_GREEDY),
            // Single-function model sharing `"step"` across decode (`stride = 1`) and prefill
            // (`stride = 0`) at identical `tokens = 8`: `PlanTokenTier` must keep both strides.
            Bucket::step("step", StepMode::DECODE_GREEDY, 8, 8),
            Bucket::step("step", StepMode::DECODE_GREEDY, 16, 16),
            Bucket::step("step", StepMode::PREFILL_WRITE, 4, 8),
            Bucket::step("step", StepMode::PREFILL_WRITE, 4, 16),
        ];
        let ordered: Vec<Bucket> = Buckets::new(all).capture_order().cloned().collect();
        let planned = load_plan_buckets(&ordered, WarmupProfile::Cold);

        for rows in [1, 2, 4, 8, 16] {
            assert!(
                planned.contains(&Bucket::decode(rows, false)),
                "low-row DECODE_SAMPLED({rows}) must not be masked by greedy LmHeadArgmax"
            );
        }
        assert!(
            planned.contains(&Bucket::prefill(16, 20, StepMode::PREFILL_SCORED)),
            "PREFILL_SCORED tail rem=4 must not be masked by PREFILL_GREEDY(4, 4)"
        );
        assert!(planned.contains(&Bucket::step("step", StepMode::DECODE_GREEDY, 8, 8)));
        assert!(planned.contains(&Bucket::step("step", StepMode::PREFILL_WRITE, 4, 8)));
    }

    #[test]
    fn plan_tier_buckets_covers_every_independent_token_logits_capacity_and_microbatch_tier() {
        let mut all = Vec::new();
        for capacity in [0, 32, 128] {
            for microbatches in [1, 2] {
                all.push(
                    Bucket::decode(8, true)
                        .at_capacity(capacity)
                        .in_parts(microbatches),
                );
                all.push(
                    Bucket::decode(8, false)
                        .at_capacity(capacity)
                        .in_parts(microbatches),
                );
                all.push(
                    Bucket::decode(32, true)
                        .at_capacity(capacity)
                        .in_parts(microbatches),
                );
                all.push(
                    Bucket::decode(32, false)
                        .at_capacity(capacity)
                        .in_parts(microbatches),
                );
            }
            for rows in [4, 16, 32] {
                for tokens in [16, 64, 512] {
                    for mode in [
                        StepMode::PREFILL_WRITE,
                        StepMode::PREFILL_OUTPUT,
                        StepMode::PREFILL_GREEDY,
                        StepMode::PREFILL_SCORED,
                    ] {
                        all.push(Bucket::prefill(rows, tokens, mode).at_capacity(capacity));
                    }
                }
            }
        }
        let ordered: Vec<Bucket> = Buckets::new(all).capture_order().cloned().collect();
        let planned = plan_tier_buckets(&ordered);

        // Must strictly shrink the bucket set (only representatives, not all sibling modes).
        assert!(planned.len() < ordered.len() / 2, "{}", planned.len());

        // Every mode class, token tier, and output-bearing logits tier of `ordered` is covered.
        let planned_modes: BTreeSet<_> = planned.iter().map(Bucket::mode_class).collect();
        let planned_tokens: BTreeSet<_> = planned.iter().map(Bucket::token_tier).collect();
        let planned_logits: BTreeSet<_> = planned
            .iter()
            .filter(|b| b.mode.has_outputs())
            .map(Bucket::logits_tier)
            .collect();
        for bucket in &ordered {
            assert!(
                planned_modes.contains(&bucket.mode_class()),
                "uncovered mode class for {bucket}"
            );
            assert!(
                planned_tokens.contains(&bucket.token_tier()),
                "uncovered token tier for {bucket}"
            );
            if bucket.mode.has_outputs() {
                assert!(
                    planned_logits.contains(&bucket.logits_tier()),
                    "uncovered logits tier for {bucket}"
                );
            }
        }
    }
}
