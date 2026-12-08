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
        self.mode.progress
    }

    /// The tokens each row of a progress bucket takes, its rows laid out at this stride (row `r`
    /// from token `r · stride`); zero for a packed bucket, whose rows' spans are packed
    /// (`hlse::schedule::Bucket::stride`).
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
            if bucket.extent != BatchExtent::None || bucket.mode.host {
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

/// Bucket counts at or below this threshold are planned and warmed in full without splitting into
/// hot and cold sets, keeping tiny test models and single-bucket runners simple.
const HOT_STARTUP_PASSTHROUGH: usize = 8;

/// Maximum number of progress (decode/verify) sizes per `(function, capacity, microbatches, extent)`
/// group warmed synchronously in the foreground at startup. Covers standard 9-tier decode/verify
/// ladders (`[1, 2, 4, 8, 16, 24, 32, 48, 64]`) in full without lazy first-replay instantiation on
/// intermediate tiers (`2`, `8`, `32`).
const HOT_DECODE_CAP: usize = 12;

/// Low-concurrency sampled decode/verify row tiers warmed alongside greedy decode buckets when
/// replacing a predecessor that serves sampled or logprobs traffic so those workloads do not hit
/// synchronous on-demand capture and first-replay `cuGraphInstantiate` across an epoch switchover.
const HOT_SAMPLED_DECODE_TIERS: [u32; 4] = [1, 4, 8, 16];

/// Foreground startup graph-warmup profile derived from launch context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WarmupProfile {
    /// Cold start with exclusive GPU ownership (`launch.predecessor.is_none()`): warms greedy
    /// decode/verify tiers and the largest greedy prefill bucket without pre-instantiating sampled
    /// or output prefill graphs before KV-cache quota settlement.
    Cold,
    /// Co-resident epoch replacement succeeding a live predecessor (`launch.predecessor.is_some()`):
    /// bounds foreground decode/verify tiers to the predecessor's observed concurrency (`active_rows`,
    /// unbounded up to [`HOT_DECODE_CAP`] when `0`) and pre-warms sampled decode/verify and small
    /// output prefill graphs only when `warm_sampled` is true.
    Replace {
        warm_sampled: bool,
        active_rows: u32,
    },
}

impl WarmupProfile {
    /// Derives the startup warmup profile from an optional predecessor descriptor.
    pub(crate) fn from_predecessor(
        predecessor: Option<&proto::request::wire::Predecessor>,
    ) -> Self {
        match predecessor {
            None => Self::Cold,
            Some(predecessor) => Self::Replace {
                warm_sampled: predecessor.warm_sampled,
                active_rows: predecessor.active_rows,
            },
        }
    }
}

/// Picks the minimal foreground bucket subset that must be captured and instantiated before an
/// epoch or runner starts serving: all expert-join and media buckets, greedy decode/verify sizes
/// per progress group (falling back to sampled decode when no greedy decode exists), and the
/// largest greedy prefill bucket (or largest prefill bucket) per prefill group.
///
/// Under [`WarmupProfile::Replace`], foreground decode/verify rows are capped to the smallest
/// available tier holding `active_rows` (when `active_rows > 0`) so co-resident warm-up does not
/// instantiate unused high-concurrency graphs while the predecessor still serves on the same GPUs,
/// the smallest `PREFILL_GREEDY` bucket is included for short continuation prefills, and sampled
/// decode/verify tiers plus the smallest `PREFILL_OUTPUT` bucket are included only when
/// `warm_sampled` is true. Preserves the relative order of `buckets`.
pub(crate) fn hot_startup_buckets(buckets: &[Bucket], profile: WarmupProfile) -> Vec<Bucket> {
    if buckets.len() <= HOT_STARTUP_PASSTHROUGH {
        return buckets.to_vec();
    }

    let (is_replace, warm_sampled, active_rows) = match profile {
        WarmupProfile::Cold => (false, false, 0),
        WarmupProfile::Replace {
            warm_sampled,
            active_rows,
        } => (true, warm_sampled, active_rows),
    };

    let mut selected = BTreeSet::new();

    // Group progress (decode/verify) and prefill buckets by their structural shape family so each
    // function, expert capacity class, microbatch count, and media extent gets coverage.
    type Family<'a> = (&'a str, u32, u32, BatchExtent);
    let mut decode_greedy: std::collections::BTreeMap<Family<'_>, Vec<&Bucket>> =
        std::collections::BTreeMap::new();
    let mut decode_sampled: std::collections::BTreeMap<Family<'_>, Vec<&Bucket>> =
        std::collections::BTreeMap::new();
    let mut decode_any: std::collections::BTreeMap<Family<'_>, Vec<&Bucket>> =
        std::collections::BTreeMap::new();
    let mut prefill_greedy: std::collections::BTreeMap<Family<'_>, &Bucket> =
        std::collections::BTreeMap::new();
    let mut prefill_greedy_smallest: std::collections::BTreeMap<Family<'_>, &Bucket> =
        std::collections::BTreeMap::new();
    let mut prefill_greedy_all: std::collections::BTreeMap<Family<'_>, Vec<&Bucket>> =
        std::collections::BTreeMap::new();
    let mut prefill_write_all: std::collections::BTreeMap<Family<'_>, Vec<&Bucket>> =
        std::collections::BTreeMap::new();
    let mut prefill_output_smallest: std::collections::BTreeMap<Family<'_>, &Bucket> =
        std::collections::BTreeMap::new();
    let mut prefill_any: std::collections::BTreeMap<Family<'_>, &Bucket> =
        std::collections::BTreeMap::new();

    for bucket in buckets {
        if bucket.is_expert_join() || bucket.is_media() {
            selected.insert(bucket.clone());
            continue;
        }
        let family = (
            bucket.function.as_ref(),
            bucket.capacity,
            bucket.microbatches,
            bucket.extent,
        );
        if bucket.is_decode() {
            if bucket.mode.greedy {
                decode_greedy.entry(family).or_default().push(bucket);
            } else {
                decode_sampled.entry(family).or_default().push(bucket);
            }
            decode_any.entry(family).or_default().push(bucket);
        } else if bucket.is_prefill() {
            let larger =
                |held: &Bucket, next: &Bucket| (next.tokens, next.rows) > (held.tokens, held.rows);
            let smaller =
                |held: &Bucket, next: &Bucket| (next.tokens, next.rows) < (held.tokens, held.rows);
            if bucket.mode == StepMode::PREFILL_GREEDY {
                prefill_greedy
                    .entry(family)
                    .and_modify(|held| {
                        if larger(held, bucket) {
                            *held = bucket;
                        }
                    })
                    .or_insert(bucket);
                prefill_greedy_smallest
                    .entry(family)
                    .and_modify(|held| {
                        if smaller(held, bucket) {
                            *held = bucket;
                        }
                    })
                    .or_insert(bucket);
                prefill_greedy_all.entry(family).or_default().push(bucket);
            } else if bucket.mode == StepMode::PREFILL_WRITE {
                prefill_write_all.entry(family).or_default().push(bucket);
            } else if bucket.mode == StepMode::PREFILL_OUTPUT {
                prefill_output_smallest
                    .entry(family)
                    .and_modify(|held| {
                        if smaller(held, bucket) {
                            *held = bucket;
                        }
                    })
                    .or_insert(bucket);
            }
            prefill_any
                .entry(family)
                .and_modify(|held| {
                    if larger(held, bucket) {
                        *held = bucket;
                    }
                })
                .or_insert(bucket);
        }
    }

    // Select up to `HOT_DECODE_CAP` sizes per decode family, preferring greedy decode buckets and
    // keeping both endpoints (largest and smallest) when capping larger families. When replacing a
    // busy predecessor (`active_rows > 0`), cap rows at the smallest available tier `>= active_rows`
    // so co-resident graph instantiation skips unused higher-concurrency tiers until retirement.
    for (family, any) in decode_any {
        let mut group = decode_greedy.remove(&family).unwrap_or(any);
        if active_rows > 0 {
            group.sort_by_key(|a| (a.rows, a.tokens));
            let row_cap = group
                .iter()
                .find(|bucket| bucket.rows >= active_rows)
                .or_else(|| group.last())
                .map(|bucket| bucket.rows)
                .unwrap_or(active_rows);
            group.retain(|bucket| bucket.rows <= row_cap);
        }
        group.sort_by_key(|a| std::cmp::Reverse((a.rows, a.tokens)));
        if group.len() <= HOT_DECODE_CAP {
            for bucket in group {
                selected.insert(bucket.clone());
            }
        } else {
            let last = group.len() - 1;
            for slot in 0..HOT_DECODE_CAP {
                let idx = (slot * last) / (HOT_DECODE_CAP - 1);
                selected.insert(group[idx].clone());
            }
        }
    }

    // On epoch replacement of a predecessor serving sampled or logprobs traffic, also include
    // sampled decode/verify tiers up to the active concurrency (or `HOT_SAMPLED_DECODE_TIERS` when
    // idle) so those steps hit already-instantiated graphs immediately after promotion.
    if warm_sampled {
        for mut sampled in decode_sampled.into_values() {
            sampled.sort_by_key(|b| (b.rows, b.tokens));
            let row_cap = if active_rows > 0 {
                sampled
                    .iter()
                    .find(|bucket| bucket.rows >= active_rows)
                    .or_else(|| sampled.last())
                    .map(|bucket| bucket.rows)
            } else {
                None
            };
            for target_rows in HOT_SAMPLED_DECODE_TIERS {
                if row_cap.is_some_and(|cap| target_rows > cap) {
                    continue;
                }
                if let Some(bucket) = sampled.iter().find(|b| b.rows >= target_rows) {
                    selected.insert((*bucket).clone());
                }
            }
            if let Some(cap) = row_cap
                && let Some(bucket) = sampled.iter().find(|b| b.rows >= cap)
            {
                selected.insert((*bucket).clone());
            }
        }
    }

    // On cold starts and idle replacements, include the widest prefill bucket per family (e.g.
    // `64/8192`). On busy co-resident replacements (`is_replace && active_rows > 0`), skip the
    // wide `64×8192` prefill tier when min-row chunked prefill (`8/8192`, `8/4096`, `8/64`) is
    // available below: `64×8192` runs a ~627 ms planning burst on the shared GPU, whereas
    // `plan_load` sizes `PlanningRegion` to the exact full profiled peak on CPU without running
    // that wide kernel.
    if !is_replace || active_rows == 0 {
        for (family, fallback) in prefill_any {
            let chosen = prefill_greedy.remove(&family).unwrap_or(fallback);
            selected.insert(chosen.clone());
        }
    } else {
        for (family, fallback) in prefill_any {
            if !prefill_greedy_all.contains_key(&family) && !prefill_write_all.contains_key(&family)
            {
                let chosen = prefill_greedy.remove(&family).unwrap_or(fallback);
                selected.insert(chosen.clone());
            }
        }
    }
    // Pre-warm chunked-prefill tiers (`tokens >= 1536`, e.g. `1536, 2048, 3072, 4096, 6144, 8192`)
    // plus short continuation prefills (smallest `>= 64` tokens, e.g. `8/64`) at the smallest
    // prefill row tier for both `PREFILL_GREEDY` and `PREFILL_WRITE` on cold starts and busy
    // replacements so neither initial long prefills nor post-switch chunked continuations trigger
    // synchronous on-demand cold capture during live serving. On busy replacements, `plan_load`
    // (`load_plan_buckets`) still skips `>= 4096` prefill walks and lets `warm_up` capture them
    // gently under `6 * dt` closed-loop pacing once native first-uses are already planned.
    if !is_replace || active_rows > 0 {
        let add_min_row_prefill = |group: &[&Bucket], selected: &mut BTreeSet<Bucket>| {
            let Some(min_rows) = group.iter().map(|b| b.rows).min() else {
                return;
            };
            let mut at_min: Vec<&Bucket> = group
                .iter()
                .copied()
                .filter(|b| b.rows == min_rows)
                .collect();
            at_min.sort_by_key(|b| b.tokens);
            if let Some(&short) = at_min.iter().find(|b| b.tokens >= 64) {
                selected.insert(short.clone());
            }
            let mut added_chunked = false;
            for &bucket in at_min.iter().filter(|b| b.tokens >= 1536) {
                selected.insert(bucket.clone());
                added_chunked = true;
            }
            if !added_chunked && let Some(&largest) = at_min.last() {
                selected.insert(largest.clone());
            }
        };
        for group in prefill_greedy_all.values() {
            add_min_row_prefill(group, &mut selected);
        }
        for group in prefill_write_all.values() {
            add_min_row_prefill(group, &mut selected);
        }
    }
    // On busy co-resident replacements (`active_rows > 0`), single-wave promotion lands all active
    // requests on the first post-switch step together (e.g. `prefill_greedy/16 rows/16 tokens` at
    // c16). Pre-warm the smallest-token `PREFILL_GREEDY` bucket at the smallest row tier
    // `>= active_rows` so the switch step never hits an on-demand cold capture.
    if is_replace && active_rows > 0 {
        for group in prefill_greedy_all.values() {
            let Some(row_tier) = group
                .iter()
                .map(|b| b.rows)
                .filter(|&rows| rows >= active_rows)
                .min()
                .or_else(|| group.iter().map(|b| b.rows).max())
            else {
                continue;
            };
            if let Some(&switch_step) = group
                .iter()
                .filter(|b| b.rows == row_tier)
                .min_by_key(|b| b.tokens)
            {
                selected.insert(switch_step.clone());
            }
        }
    }
    if is_replace {
        for bucket in prefill_greedy_smallest.into_values() {
            selected.insert(bucket.clone());
        }
    }
    if warm_sampled {
        for bucket in prefill_output_smallest.into_values() {
            selected.insert(bucket.clone());
        }
    }

    buckets
        .iter()
        .filter(|bucket| selected.contains(*bucket))
        .cloned()
        .collect()
}

/// Picks the buckets that a rank's load planning pass (`process::ranks::load::plan_load`) walks
/// synchronously before quota division.
///
/// Under [`WarmupProfile::Cold`], plans the full startup superset plus the widest bucket of every
/// `(function, mode, capacity, microbatches, extent)` class so every execution mode's native
/// kernels and exact peak workspace/scratch memory are measured before `divide()`.
///
/// Under [`WarmupProfile::Replace`], plans only [`hot_startup_buckets`] for `profile` plus the
/// single widest bucket per decode/prefill family (needed to size the standing `PlanningRegion`
/// to the true peak scratch footprint without launching redundant `prefill_scored`/`prefill_output`
/// planning walks beside a live predecessor). Preserves the relative order of `buckets`.
pub(crate) fn load_plan_buckets(buckets: &[Bucket], profile: WarmupProfile) -> Vec<Bucket> {
    if buckets.len() <= HOT_STARTUP_PASSTHROUGH {
        return buckets.to_vec();
    }

    match profile {
        WarmupProfile::Cold => {
            let mut selected: BTreeSet<Bucket> = hot_startup_buckets(
                buckets,
                WarmupProfile::Replace {
                    warm_sampled: true,
                    active_rows: 0,
                },
            )
            .into_iter()
            .chain(hot_startup_buckets(buckets, WarmupProfile::Cold))
            .collect();

            type ModeFamily<'a> = (&'a str, StepMode, u32, u32, BatchExtent);
            let mut widest_per_mode: std::collections::BTreeMap<ModeFamily<'_>, &Bucket> =
                std::collections::BTreeMap::new();
            for bucket in buckets {
                let key = (
                    bucket.function.as_ref(),
                    bucket.mode,
                    bucket.capacity,
                    bucket.microbatches,
                    bucket.extent,
                );
                widest_per_mode
                    .entry(key)
                    .and_modify(|held| {
                        if (bucket.tokens, bucket.rows) > (held.tokens, held.rows) {
                            *held = bucket;
                        }
                    })
                    .or_insert(bucket);
            }
            for bucket in widest_per_mode.into_values() {
                selected.insert(bucket.clone());
            }

            buckets
                .iter()
                .filter(|bucket| selected.contains(*bucket))
                .cloned()
                .collect()
        }
        WarmupProfile::Replace { active_rows, .. } => {
            let mut selected: BTreeSet<Bucket> = hot_startup_buckets(buckets, profile)
                .into_iter()
                // Skip `>= 4096`-token prefill walks in co-resident `plan_load` beside an active
                // predecessor so large prefill kernels never spike the shared GPU during load
                // planning; `plan_load` sizes `PlanningRegion` to the full pure-CPU profiled peak
                // across all buckets, and `warm_up` captures those buckets gently under `6 * dt`
                // pacing once `8/64` and `<= 3072` buckets have planned native first-uses.
                .filter(|bucket| !(active_rows > 0 && bucket.is_prefill() && bucket.tokens >= 4096))
                .collect();

            // Retain only the single widest sampled decode bucket per decode family (its logits
            // buffer sets the standing `PlanningRegion` high-water mark) without planning
            // redundant intermediate sampled tiers or `prefill_scored`/`prefill_output` shapes
            // beside a live predecessor.
            type Family<'a> = (&'a str, u32, u32, BatchExtent);
            let mut widest_decode_sampled: std::collections::BTreeMap<Family<'_>, &Bucket> =
                std::collections::BTreeMap::new();
            for bucket in buckets {
                if bucket.is_decode() && !bucket.mode.greedy {
                    let family = (
                        bucket.function.as_ref(),
                        bucket.capacity,
                        bucket.microbatches,
                        bucket.extent,
                    );
                    widest_decode_sampled
                        .entry(family)
                        .and_modify(|held| {
                            if (bucket.rows, bucket.tokens) > (held.rows, held.tokens) {
                                *held = bucket;
                            }
                        })
                        .or_insert(bucket);
                }
            }
            for bucket in widest_decode_sampled.into_values() {
                selected.insert(bucket.clone());
            }

            buckets
                .iter()
                .filter(|bucket| selected.contains(*bucket))
                .cloned()
                .collect()
        }
    }
}

/// Maximum number of hot buckets that gate `Prepared` and `Switch` during a live generation
/// update before cold buckets continue asynchronously in the background.
pub(crate) const HOT_UPDATE_CAP: usize = 6;

/// Orders `buckets` for a live generation update, returning `(ordered, hot_count)`:
/// - Small bucket sets (`buckets.len() <= HOT_STARTUP_PASSTHROUGH`) stay fully in the foreground.
/// - Larger sets place up to [`HOT_UPDATE_CAP`] hot buckets first: actively replayed buckets
///   (`uses > 0`) sorted by descending replay count (ties broken by descending bucket size),
///   padded from [`hot_startup_buckets`] if fewer than 2 buckets have recorded replays.
/// - Remaining cold buckets follow, optionally rank-sharded (`shard == true`) for paths where
///   ranks capture cold buckets independently without chunk-wise barriers.
pub(crate) fn order_for_update(
    buckets: &[Bucket],
    uses: &std::collections::HashMap<Bucket, u64>,
    rank: usize,
    ranks: usize,
    shard_cold: bool,
) -> (Vec<Bucket>, usize) {
    if buckets.len() <= HOT_STARTUP_PASSTHROUGH {
        return (buckets.to_vec(), buckets.len());
    }

    let mut active: Vec<Bucket> = buckets
        .iter()
        .filter(|bucket| uses.get(*bucket).copied().unwrap_or(0) > 0)
        .cloned()
        .collect();
    active.sort_by(|a, b| {
        let ua = uses.get(a).copied().unwrap_or(0);
        let ub = uses.get(b).copied().unwrap_or(0);
        ub.cmp(&ua).then_with(|| b.cmp(a))
    });
    active.truncate(HOT_UPDATE_CAP);

    let mut hot_set: BTreeSet<Bucket> = active.iter().cloned().collect();
    let mut hot = active;
    if hot.len() < 2 {
        for candidate in hot_startup_buckets(buckets, WarmupProfile::Cold) {
            if hot.len() >= HOT_UPDATE_CAP {
                break;
            }
            if hot_set.insert(candidate.clone()) {
                hot.push(candidate);
            }
        }
    }
    if hot.is_empty()
        && let Some(first) = buckets.first()
    {
        hot_set.insert(first.clone());
        hot.push(first.clone());
    }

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
        let buckets = crate::runner::policy::Policy::plan_buckets(
            (builtins, None),
            &["decode", "prefill"],
            (256, 1_000_000),
            &hlse::runner::RunnerOptions::default(),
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
        assert!(!greedy.iter().any(|b| b.is_decode() && !b.mode.greedy));
        assert!(sampled.iter().any(|b| b.is_decode() && !b.mode.greedy));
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
        // Cold start: 5 greedy decode buckets + largest greedy prefill + min-row short/chunked
        // greedy/write prefills (1/64, 1/2048, 1/4096, 1/8192) = 14 buckets (zero sampled/output
        // graphs instantiated before KV quota settlement).
        assert_eq!(cold_hot.len(), 14);
        assert!(cold_hot.contains(&Bucket::decode(64, true)));
        assert!(cold_hot.contains(&Bucket::decode(1, true)));
        assert!(cold_hot.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(cold_hot.contains(&Bucket::prefill(1, 64, StepMode::PREFILL_GREEDY)));
        assert!(cold_hot.contains(&Bucket::prefill(1, 2048, StepMode::PREFILL_GREEDY)));
        assert!(cold_hot.contains(&Bucket::prefill(1, 8192, StepMode::PREFILL_GREEDY)));
        assert!(cold_hot.contains(&Bucket::prefill(1, 4096, StepMode::PREFILL_GREEDY)));
        assert!(cold_hot.contains(&Bucket::prefill(1, 64, StepMode::PREFILL_WRITE)));
        assert!(cold_hot.contains(&Bucket::prefill(1, 2048, StepMode::PREFILL_WRITE)));
        assert!(cold_hot.contains(&Bucket::prefill(1, 8192, StepMode::PREFILL_WRITE)));
        assert!(cold_hot.contains(&Bucket::prefill(1, 4096, StepMode::PREFILL_WRITE)));
        assert!(!cold_hot.iter().any(|b| b.is_decode() && !b.mode.greedy));
        assert!(!cold_hot.iter().any(|b| b.mode == StepMode::PREFILL_OUTPUT));
        assert!(!cold_hot.iter().any(|b| b.mode == StepMode::PREFILL_SCORED));
        assert!(!cold_hot.contains(&Bucket::prefill(1, 32, StepMode::PREFILL_GREEDY)));

        // Co-resident greedy replacement at concurrency 16: decode tiers <= 16 (1, 8, 16) +
        // smallest greedy prefill (1/32) + switch-step greedy prefill at active rows (16/32) +
        // min-row short/chunked greedy/write prefills (1/64, 1/2048, 1/4096, 1/8192) = 13 buckets,
        // skipping wide `64/8192` prefill and sampled/output graphs beside the live predecessor.
        let greedy_replace = hot_startup_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: false,
                active_rows: 16,
            },
        );
        assert_eq!(greedy_replace.len(), 13);
        assert!(greedy_replace.contains(&Bucket::decode(1, true)));
        assert!(greedy_replace.contains(&Bucket::decode(8, true)));
        assert!(greedy_replace.contains(&Bucket::decode(16, true)));
        assert!(!greedy_replace.contains(&Bucket::decode(32, true)));
        assert!(!greedy_replace.contains(&Bucket::decode(64, true)));
        assert!(
            !greedy_replace
                .iter()
                .any(|b| b.is_decode() && !b.mode.greedy)
        );
        assert!(!greedy_replace.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(greedy_replace.contains(&Bucket::prefill(1, 32, StepMode::PREFILL_GREEDY)));
        assert!(greedy_replace.contains(&Bucket::prefill(16, 32, StepMode::PREFILL_GREEDY)));
        assert!(greedy_replace.contains(&Bucket::prefill(1, 64, StepMode::PREFILL_GREEDY)));
        assert!(greedy_replace.contains(&Bucket::prefill(1, 2048, StepMode::PREFILL_GREEDY)));
        assert!(greedy_replace.contains(&Bucket::prefill(1, 4096, StepMode::PREFILL_GREEDY)));
        assert!(greedy_replace.contains(&Bucket::prefill(1, 8192, StepMode::PREFILL_GREEDY)));
        assert!(greedy_replace.contains(&Bucket::prefill(1, 64, StepMode::PREFILL_WRITE)));
        assert!(greedy_replace.contains(&Bucket::prefill(1, 2048, StepMode::PREFILL_WRITE)));
        assert!(greedy_replace.contains(&Bucket::prefill(1, 4096, StepMode::PREFILL_WRITE)));
        assert!(greedy_replace.contains(&Bucket::prefill(1, 8192, StepMode::PREFILL_WRITE)));
        assert!(
            !greedy_replace
                .iter()
                .any(|b| b.mode == StepMode::PREFILL_OUTPUT)
        );
        assert!(
            !greedy_replace
                .iter()
                .any(|b| b.mode == StepMode::PREFILL_SCORED)
        );

        let hot = hot_startup_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: true,
                active_rows: 0,
            },
        );
        // Idle sampled epoch replacement: 5 greedy decode buckets + 3 low-concurrency sampled
        // decode tiers (1, 8, 16) + largest/smallest greedy prefill + smallest prefill_output.
        assert_eq!(hot.len(), 11);
        assert!(hot.contains(&Bucket::decode(64, true)));
        assert!(hot.contains(&Bucket::decode(1, true)));
        assert!(hot.contains(&Bucket::decode(1, false)));
        assert!(hot.contains(&Bucket::decode(8, false)));
        assert!(hot.contains(&Bucket::decode(16, false)));
        assert!(hot.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(hot.contains(&Bucket::prefill(1, 32, StepMode::PREFILL_GREEDY)));
        assert!(hot.contains(&Bucket::prefill(1, 32, StepMode::PREFILL_OUTPUT)));

        let planned = load_plan_buckets(&all, WarmupProfile::Cold);
        // Cold start: 11 sampled-idle hot buckets + 8 min-row short/chunked greedy/write prefills
        // (1/64, 1/2048, 1/4096, 1/8192) + largest of decode_sampled, prefill_scored,
        // prefill_output, prefill_write = 23.
        assert_eq!(planned.len(), 23);
        assert!(planned.contains(&Bucket::decode(64, false)));
        assert!(planned.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_SCORED)));
        assert!(planned.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_OUTPUT)));
        assert!(planned.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_WRITE)));
        assert!(planned.contains(&Bucket::prefill(1, 64, StepMode::PREFILL_GREEDY)));
        assert!(planned.contains(&Bucket::prefill(1, 64, StepMode::PREFILL_WRITE)));

        // Co-resident greedy replacement at c16: plans only the 9 `< 4096` hot buckets + widest
        // sampled decode (`decode_sampled/64`) = 10 buckets, skipping `>= 4096` prefill walks in
        // `plan_load` while `warm_up` captures `1/4096` & `1/8192` gently under `6 * dt` pacing.
        let replace_planned = load_plan_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: false,
                active_rows: 16,
            },
        );
        assert_eq!(replace_planned.len(), 10);
        assert!(replace_planned.contains(&Bucket::decode(64, false)));
        assert!(replace_planned.contains(&Bucket::prefill(16, 32, StepMode::PREFILL_GREEDY)));
        assert!(replace_planned.contains(&Bucket::prefill(1, 2048, StepMode::PREFILL_GREEDY)));
        assert!(!replace_planned.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(!replace_planned.contains(&Bucket::prefill(1, 4096, StepMode::PREFILL_GREEDY)));
        assert!(!replace_planned.contains(&Bucket::prefill(1, 8192, StepMode::PREFILL_GREEDY)));
        assert!(!replace_planned.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_SCORED)));
        assert!(!replace_planned.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_OUTPUT)));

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

        // Live update ordering prioritizes actively used buckets into a compact foreground set.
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
    fn hot_startup_buckets_covers_speculative_sampled_and_small_prefill_tiers() {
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
        // 9*2 verify + 58*4 prefill = 250 buckets (Qwen3.6 TP4 layout).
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

        // Cold start: all 9 verify_greedy tiers + largest prefill_greedy + min-row short/chunked
        // greedy/write prefills (8/64 and >= 1536: 1536, 2048, 3072, 4096, 6144, 8192) = 24
        // buckets, with zero verify_sampled, prefill_output, or prefill_scored buckets.
        let cold_hot = hot_startup_buckets(&all, WarmupProfile::Cold);
        assert_eq!(cold_hot.len(), 24);
        for rows in [1, 2, 4, 8, 16, 24, 32, 48, 64] {
            assert!(
                cold_hot.contains(&verify(rows, true)),
                "cold start missing verify_greedy/{rows}"
            );
        }
        assert!(cold_hot.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        for tokens in [64, 1536, 2048, 3072, 4096, 6144, 8192] {
            assert!(cold_hot.contains(&Bucket::prefill(8, tokens, StepMode::PREFILL_GREEDY)));
            assert!(cold_hot.contains(&Bucket::prefill(8, tokens, StepMode::PREFILL_WRITE)));
        }
        assert!(!cold_hot.iter().any(|b| b.is_decode() && !b.mode.greedy));
        assert!(!cold_hot.contains(&Bucket::prefill(8, 8, StepMode::PREFILL_GREEDY)));
        assert!(!cold_hot.contains(&Bucket::prefill(8, 8, StepMode::PREFILL_OUTPUT)));

        // Co-resident greedy replacement at c16: 5 verify_greedy tiers ([1,2,4,8,16]) +
        // smallest prefill_greedy (8/8) + switch-step greedy prefill (16/16) + min-row
        // short/chunked greedy/write prefills (8/64, 8/{1536..8192}) = 21 buckets, skipping wide
        // `64/8192`, verify_sampled, prefill_output, and prefill_scored.
        let greedy_c16 = hot_startup_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: false,
                active_rows: 16,
            },
        );
        assert_eq!(greedy_c16.len(), 21);
        for rows in [1, 2, 4, 8, 16] {
            assert!(greedy_c16.contains(&verify(rows, true)));
        }
        for rows in [24, 32, 48, 64] {
            assert!(!greedy_c16.contains(&verify(rows, true)));
        }
        assert!(!greedy_c16.iter().any(|b| b.is_decode() && !b.mode.greedy));
        assert!(!greedy_c16.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(greedy_c16.contains(&Bucket::prefill(8, 8, StepMode::PREFILL_GREEDY)));
        assert!(greedy_c16.contains(&Bucket::prefill(16, 16, StepMode::PREFILL_GREEDY)));
        for tokens in [64, 1536, 2048, 3072, 4096, 6144, 8192] {
            assert!(greedy_c16.contains(&Bucket::prefill(8, tokens, StepMode::PREFILL_GREEDY)));
            assert!(greedy_c16.contains(&Bucket::prefill(8, tokens, StepMode::PREFILL_WRITE)));
        }
        assert!(
            !greedy_c16
                .iter()
                .any(|b| b.mode == StepMode::PREFILL_OUTPUT)
        );
        // `load_plan_buckets` at c16 filters out `>= 4096` prefill walks (-6) and adds
        // `verify_sampled/64` (+1) = 16 buckets.
        let planned_c16 = load_plan_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: false,
                active_rows: 16,
            },
        );
        assert_eq!(planned_c16.len(), 16);
        assert!(planned_c16.contains(&Bucket::prefill(16, 16, StepMode::PREFILL_GREEDY)));
        assert!(planned_c16.contains(&Bucket::prefill(8, 3072, StepMode::PREFILL_WRITE)));
        assert!(!planned_c16.contains(&Bucket::prefill(8, 4096, StepMode::PREFILL_GREEDY)));
        assert!(!planned_c16.contains(&Bucket::prefill(8, 8192, StepMode::PREFILL_WRITE)));

        // Co-resident sampled/logprobs replacement at c8: 4 verify_greedy ([1,2,4,8]) +
        // 3 verify_sampled ([1,4,8]) + smallest prefill_greedy (8/8, also covers active_rows=8) +
        // 14 min-row short/chunked greedy/write prefills + smallest prefill_output (8/8) = 23.
        let sampled_c8 = hot_startup_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: true,
                active_rows: 8,
            },
        );
        assert_eq!(sampled_c8.len(), 23);
        for rows in [1, 2, 4, 8] {
            assert!(sampled_c8.contains(&verify(rows, true)));
        }
        for rows in [1, 4, 8] {
            assert!(sampled_c8.contains(&verify(rows, false)));
        }
        assert!(!sampled_c8.contains(&verify(16, false)));
        assert!(sampled_c8.contains(&Bucket::prefill(8, 8, StepMode::PREFILL_OUTPUT)));

        // Idle sampled epoch replacement (`active_rows = 0`): all 9 verify_greedy tiers + 4
        // verify_sampled ([1,4,8,16]) + largest/smallest prefill_greedy + smallest prefill_output = 16.
        let hot = hot_startup_buckets(
            &all,
            WarmupProfile::Replace {
                warm_sampled: true,
                active_rows: 0,
            },
        );
        assert_eq!(hot.len(), 16);
        for rows in [1, 2, 4, 8, 16, 24, 32, 48, 64] {
            assert!(
                hot.contains(&verify(rows, true)),
                "missing verify_greedy/{rows}"
            );
        }
        for rows in [1, 4, 8, 16] {
            assert!(
                hot.contains(&verify(rows, false)),
                "missing verify_sampled/{rows}"
            );
        }
        assert!(hot.contains(&Bucket::prefill(64, 8192, StepMode::PREFILL_GREEDY)));
        assert!(hot.contains(&Bucket::prefill(8, 8, StepMode::PREFILL_GREEDY)));
        assert!(hot.contains(&Bucket::prefill(8, 8, StepMode::PREFILL_OUTPUT)));
    }
}
