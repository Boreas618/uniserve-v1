//! The runner interface: how a batch executes on the device.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::compute::{Graph, capture, execute, replay};
use crate::interface::{Interface, output, unknown};
use crate::model::{Batch, Forward};
use crate::request::Request;
use crate::schedule::{Bucket, Budget};
use crate::tensor::Tensor;
use crate::{Result, abi, base};

/// Deployment sizing and expert-union configuration read by [`Runner::buckets`] from the base.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerOptions {
    /// Explicit decode/verification row tiers (`cuda_graph_config.decode_batch_sizes`).
    pub decode_batch_sizes: Option<Vec<u32>>,
    /// Explicit prefill token tiers (`cuda_graph_config.prefill_token_sizes`).
    pub prefill_token_sizes: Option<Vec<u32>>,
    /// Maximum speculative drafts verified per row (`0` when not speculating).
    pub drafts: u32,
    /// Largest step token capacity for an expert-parallel union (`0` outside an expert union).
    pub expert_capacity: u32,
    /// Intermediate step token capacity (`moe_config.beside_rows`) for an expert-parallel union.
    pub expert_beside: u32,
    /// Explicit deployment `max_num_batched_tokens` budget when configured, allowing the default
    /// eager prefill ladder (when `prefill_token_sizes` is `None`) to extend up to that budget
    /// without ever stretching to an unbounded `max_model_len`.
    pub prefill_budget: Option<u32>,
}

/// Reads the deployment's [`RunnerOptions`] from the runner host.
pub fn options() -> RunnerOptions {
    let bytes = base::runner_options();
    if bytes.is_empty() {
        return RunnerOptions::default();
    }
    abi::decode(&bytes).unwrap_or_default()
}

/// A runner: which shapes the base prepares, which of them are captured as graphs, and how a
/// step executes them. Capture and replay are the backend's mechanism ([`capture`], [`replay`],
/// [`execute`]); which shapes are planned, captured, and replayed is the runner's policy.
pub trait Runner {
    /// Before profiling and capture: returns the shapes the base prepares (profiles, compiles the
    /// kernels of, and sizes memory for) for `functions` within `limits`.
    fn buckets(&self, functions: &[&str], limits: &Budget) -> Vec<Bucket>;

    /// Before serving: `prepared` are the shapes the base prepared, each a function at a number
    /// of tokens and requests whose kernels its profile runs compiled and whose memory it sized.
    /// The runner captures those it replays and returns the shapes it serves, which the schedule
    /// reads in its budget.
    fn warm_up(&mut self, prepared: &[Bucket]) -> Result<Vec<Bucket>>;

    /// Every step: runs the batch's function, by replaying a captured graph or executing it
    /// now.
    fn run(&mut self, batch: &mut Batch<'_>) -> Result<()>;
}

crate::interface::define_interface_methods! {
    /// Wire interface name and compile-time method ordinals for [`Runner`].
    pub mod methods {
        name = "Runner";
        BUCKETS => "buckets" (Access::Read),
        WARM_UP => "warm_up" (Access::Write),
        RUN => "run" (Access::Write),
    }
}

impl Interface for dyn Runner {
    const NAME: &'static str = methods::NAME;
    const METHODS: &'static [&'static str] = methods::METHODS;
    const ACCESS: &'static [crate::interface::Access] = methods::ACCESS;

    fn dispatch(runner: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        match method {
            methods::BUCKETS => {
                let (functions, limits): (Vec<String>, Budget) = abi::decode(input)?;
                let refs: Vec<&str> = functions.iter().map(String::as_str).collect();
                output(&runner.buckets(&refs, &limits))
            }

            methods::WARM_UP => {
                let prepared: Vec<Bucket> = abi::decode(input)?;
                output(&runner.warm_up(&prepared)?)
            }

            // run(forward, batch, [ids, parents, positions, offsets, logits, draws, sampling,
            // following, draft, draft_rows], requests): the step's function and tokens, and the
            // batch's inputs lent for the call.
            methods::RUN => {
                type DecodedArgs = (Forward, u32, crate::model::BatchHandles, Vec<Request>);
                let (forward, id, inputs, requests): DecodedArgs = abi::decode(input)?;
                let [
                    ids,
                    parents,
                    positions,
                    offsets,
                    logits,
                    draws,
                    sampling,
                    following,
                    draft,
                    draft_rows,
                ] = inputs.map(Tensor::from_handle);

                runner.run(&mut Batch {
                    ids: &ids,
                    parents: &parents,
                    positions: &positions,
                    offsets: &offsets,
                    logits: &logits,
                    draws: &draws,
                    sampling: &sampling,
                    following: &following,
                    draft: &draft,
                    draft_rows: &draft_rows,
                    requests: &requests,
                    contexts: &mut (),
                    // A runner's batch is a token step: it lends no media request's buffers.
                    workspace: &[],
                    function: forward.function(),
                    tokens: forward.positions(),
                    id,
                })?;
                output(&())
            }

            other => Err(unknown(Self::NAME, other)),
        }
    }
}

/// The runner of devices that record graphs: it captures each shape once and replays it.
///
/// [`GraphRunner::default`] plans the bucket ladder ([`plan_buckets`]) and captures every shape
/// the base prepared; [`GraphRunner::new`] plans and captures only `buckets`. A batch that no captured shape holds is executed.
#[derive(Default)]
pub struct GraphRunner {
    /// The shapes to plan and capture; `None` for every prepared one.
    only: Option<Vec<Bucket>>,
    /// The captured shapes, smallest first, and their graphs.
    captured: Vec<(Bucket, Graph)>,
}

impl GraphRunner {
    /// A runner that plans and captures the shapes of `buckets`.
    pub fn new(buckets: Vec<Bucket>) -> Self {
        Self {
            only: Some(buckets),
            captured: Vec::new(),
        }
    }
}

/// Whether two buckets are one shape, whatever step time either states: the parts a step is cut
/// into are part of it.
fn same_shape(one: &Bucket, other: &Bucket) -> bool {
    one.function == other.function
        && one.tokens == other.tokens
        && one.requests == other.requests
        && one.capacity == other.capacity
        && one.microbatches == other.microbatches
}

/// Default capability flags inferred by a runner package from its own function names: a
/// function's name is a contract between the model and the runner package, and the base reads
/// only the flags and the bucket's stride.
fn function_flags(function: &str) -> u8 {
    match function {
        "decode" | "verify" => Bucket::PROGRESS,
        "expert_join" => Bucket::JOIN,
        _ => 0,
    }
}

// The bucket ladder
// ---------------------------------------------------------------------------

/// Largest default prefill token tier captured as a CUDA graph when
/// `cuda_graph_config.prefill_token_sizes` is omitted. Every captured graph reuses the single
/// shared `cuda.region` already sized for the widest prepared prefill tier (`8192`), so capturing
/// through `4096` adds zero activation scratch while keeping `<= 4096`-token prefills off eager
/// launch (and off per-layer host exchange barriers on expert unions). Larger prepared tiers
/// (`8192`+) stay eager by default unless explicitly listed in `prefill_token_sizes`.
pub const DEFAULT_PREFILL_GRAPH_MAX_TOKENS: u32 = 4096;

/// Default decode/verification row sizes when `cuda_graph_config.decode_batch_sizes` is omitted,
/// sized for `stride` tokens per row (`1` for plain decode, `drafts + 1` for speculative
/// verification) up to `max_requests`.
///
/// Each padded row multiplies wasted compute by `stride`:
/// - For plain decode (`stride <= 1`), uses powers of two up to 8, step 4 through 32, step 8
///   through 128, step 16 through 256, step 32 through 512, and power-of-two doubling above 512.
/// - For speculative verification (`stride >= 2`), uses finer steps (step 2 in `10..=64`, step 4
///   in `68..=128`, step 8 in `136..=256`, step 16 in `272..=512`, doubling above 512) so padding
///   waste stays bounded (`<= 3.0%` above 32 rows, `<= 2.0%` above 48 rows) instead of 4-row or
///   16-row jumps (`+6–45%` wasted verify tokens).
pub fn default_decode_rows_for_stride(stride: u32, max_requests: u32) -> Vec<u32> {
    if max_requests == 0 {
        return Vec::new();
    }
    let mut rows: Vec<u32> = if stride <= 1 {
        let mut v = vec![1, 2, 4, 8];
        v.extend((12..=32).step_by(4));
        v.extend((40..=128).step_by(8));
        v.extend((144..=256).step_by(16));
        v.extend((288..=512).step_by(32));
        v
    } else {
        let mut v = vec![1, 2, 4, 6, 8];
        v.extend((10..=64).step_by(2));
        v.extend((68..=128).step_by(4));
        v.extend((136..=256).step_by(8));
        v.extend((272..=512).step_by(16));
        v
    };
    rows.retain(|&size| size <= max_requests);
    let mut next = rows.last().copied().unwrap_or(1).saturating_mul(2);
    while next > 0 && next < max_requests {
        rows.push(next);
        next = next.saturating_mul(2);
    }
    if max_requests > rows.last().copied().unwrap_or(0) {
        rows.push(max_requests);
    }
    rows
}

/// Default plain-decode row sizes up to 128 when `cuda_graph_config.decode_batch_sizes` is omitted.
pub fn default_decode_rows() -> Vec<u32> {
    default_decode_rows_for_stride(1, 128)
}

/// Default prefill token sizes prepared when `cuda_graph_config.prefill_token_sizes` is omitted:
/// power-of-two ladder `[16..=8192]` matching the default batched-token budget. Tiers up to
/// [`DEFAULT_PREFILL_GRAPH_MAX_TOKENS`] (`4096`) are captured as CUDA graphs by
/// [`GraphRunner::warm_up`]; larger prepared prefills (`8192`+) execute eagerly rather than
/// clamping the scheduler ceiling.
pub fn default_prefill_tokens() -> Vec<u32> {
    (4..=13).map(|exp| 1u32 << exp).collect()
}

/// The microbatches of each shape of an expert union: two for a shape whose rows continue from
/// device progress (a decode or a verification) of at least `split_rows` rows, one for every
/// other.
fn microbatches(bucket: &Bucket, split_rows: u32) -> u32 {
    let progress = bucket.flags & Bucket::PROGRESS != 0;
    if progress && bucket.capacity > 0 && bucket.requests >= split_rows.max(2) {
        2
    } else {
        1
    }
}

/// Plans buckets for `functions` within `limits` using `opts`, an expert union's decode and
/// verification shapes of at least `split_rows` rows cut into two microbatches (`u32::MAX` cuts
/// none).
///
/// Decode/verify buckets use the compact geometric row ladder; prefill buckets use one
/// row-bounded bucket per token tier (`requests = max_decode_rows.min(tokens)`) instead of a
/// row×token Cartesian product, keeping hot graph capture sets small while large prefills execute
/// eagerly on demand.
///
/// When `functions` is empty, defaults to the standard causal-LM functions (`["verify", "prefill"]`
/// when speculating with `opts.drafts > 0`, otherwise `["decode", "prefill"]`).
pub fn plan_buckets(
    functions: &[&str],
    limits: &Budget,
    opts: &RunnerOptions,
    split_rows: u32,
) -> Vec<Bucket> {
    let defaults: &[&str] = if opts.drafts > 0 {
        &["verify", "prefill"]
    } else {
        &["decode", "prefill"]
    };
    let functions = if functions.is_empty() {
        defaults
    } else {
        functions
    };

    let stride = opts.drafts.saturating_add(1);
    let mut decode_rows = match &opts.decode_batch_sizes {
        Some(explicit) => explicit.clone(),
        None => default_decode_rows_for_stride(stride, limits.requests),
    };
    let mut prefill_tokens = match &opts.prefill_token_sizes {
        Some(explicit) => explicit.clone(),
        None => {
            let mut tokens = default_prefill_tokens();
            if let Some(budget) = opts.prefill_budget.map(|b| b.min(limits.tokens)) {
                let mut next = tokens.last().copied().unwrap_or(8192).saturating_mul(2);
                while next > 0 && next < budget {
                    tokens.push(next);
                    next = next.saturating_mul(2);
                }
                if budget > tokens.last().copied().unwrap_or(0) {
                    tokens.push(budget);
                }
            }
            tokens
        }
    };
    decode_rows.retain(|&size| size > 0 && size <= limits.requests);
    prefill_tokens.retain(|&size| size > 0 && size <= limits.tokens);

    let max_decode_rows = decode_rows
        .iter()
        .copied()
        .max()
        .unwrap_or(limits.requests)
        .min(limits.requests);
    let mut base = Vec::new();

    for &function in functions {
        match function {
            "decode" => {
                for &rows in &decode_rows {
                    base.push(Bucket {
                        function: "decode".into(),
                        tokens: rows,
                        requests: rows,
                        micros: 0,
                        capacity: 0,
                        flags: Bucket::PROGRESS,
                        microbatches: 1,
                    });
                }
            }
            "verify" => {
                let stride = opts.drafts.saturating_add(1);
                for &rows in &decode_rows {
                    base.push(Bucket {
                        function: "verify".into(),
                        tokens: rows.saturating_mul(stride),
                        requests: rows,
                        micros: 0,
                        capacity: 0,
                        flags: Bucket::PROGRESS,
                        microbatches: 1,
                    });
                }
            }
            "prefill" => {
                if max_decode_rows > 0 {
                    for &tokens in &prefill_tokens {
                        let rows = max_decode_rows.min(tokens).max(1);
                        base.push(Bucket {
                            function: "prefill".into(),
                            tokens: tokens.max(rows),
                            requests: rows,
                            micros: 0,
                            capacity: 0,
                            flags: 0,
                            microbatches: 1,
                        });
                    }
                }
            }
            other => {
                if limits.requests > 0 && limits.tokens > 0 {
                    base.push(Bucket {
                        function: other.to_owned().into(),
                        tokens: limits.tokens,
                        requests: limits.requests,
                        micros: 0,
                        capacity: 0,
                        flags: function_flags(other),
                        microbatches: 1,
                    });
                }
            }
        }
    }

    if opts.expert_capacity == 0 {
        return dedup_buckets(base);
    }

    let mut classes = expand_expert_classes(&base, opts.expert_capacity, opts.expert_beside);
    for bucket in &mut classes {
        bucket.microbatches = microbatches(bucket, split_rows);
    }
    classes
}

/// Expands `buckets` (plus the `"expert_join"` bucket) across the expert-union step capacity
/// classes up to `capacity`, using one shared sorted class ladder (`decode`, optional `beside`,
/// `capacity`) so every co-executing rank selects the exact same `bucket.capacity`.
pub fn expand_expert_classes(buckets: &[Bucket], capacity: u32, beside: u32) -> Vec<Bucket> {
    let decode = buckets
        .iter()
        .filter(|bucket| {
            bucket.flags & Bucket::PROGRESS != 0
                || matches!(bucket.function.as_ref(), "decode" | "verify")
        })
        .map(|bucket| bucket.tokens)
        .max()
        .unwrap_or(1)
        .min(capacity);

    let mut classes = Vec::with_capacity(3);
    if decode.saturating_mul(4) <= capacity {
        classes.push(decode);
    }
    if decode < beside && beside.saturating_mul(4) <= capacity {
        classes.push(beside);
    }
    if classes.last().copied() != Some(capacity) {
        classes.push(capacity);
    }

    let join = Bucket {
        function: "expert_join".into(),
        tokens: 1,
        requests: 1,
        micros: 0,
        capacity: 0,
        flags: Bucket::JOIN,
        microbatches: 1,
    };

    let mut expanded = Vec::new();
    for bucket in buckets.iter().chain(std::iter::once(&join)) {
        for &class in &classes {
            if class >= bucket.tokens || class == capacity {
                expanded.push(Bucket {
                    capacity: class,
                    ..bucket.clone()
                });
            }
        }
    }

    dedup_buckets(expanded)
}

fn dedup_buckets(buckets: Vec<Bucket>) -> Vec<Bucket> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(buckets.len());
    for bucket in buckets {
        let key = (
            bucket.function.to_string(),
            bucket.requests,
            bucket.tokens,
            bucket.capacity,
        );
        if seen.insert(key) {
            out.push(bucket);
        }
    }
    out
}

impl Runner for GraphRunner {
    fn buckets(&self, functions: &[&str], limits: &Budget) -> Vec<Bucket> {
        if let Some(only) = &self.only {
            return only
                .iter()
                .filter(|bucket| {
                    (functions.is_empty()
                        || functions
                            .iter()
                            .any(|name| *name == bucket.function.as_ref()))
                        && bucket.requests > 0
                        && bucket.requests <= limits.requests
                        && bucket.tokens <= limits.tokens
                })
                .cloned()
                .collect();
        }
        plan_buckets(functions, limits, &options(), u32::MAX)
    }

    fn warm_up(&mut self, prepared: &[Bucket]) -> Result<Vec<Bucket>> {
        // When the host explicitly passes `RunnerOptions` with `prefill_token_sizes: None` (and no
        // explicit `only` filter is set), capture only compact prefill buckets up to
        // `DEFAULT_PREFILL_GRAPH_MAX_TOKENS` while leaving larger prepared prefill tiers eager so
        // compute-bound prefills run unchunked without inflating CUDA graph memory. When
        // `runner_options()` is empty or `prefill_token_sizes` is `Some(...)`, capture every
        // prepared tier.
        let default_prefill_cap = if self.only.is_none() {
            let raw = base::runner_options();
            (!raw.is_empty())
                .then(|| abi::decode::<RunnerOptions>(&raw).ok())
                .flatten()
                .filter(|opts| opts.prefill_token_sizes.is_none())
                .map(|_| DEFAULT_PREFILL_GRAPH_MAX_TOKENS)
        } else {
            None
        };
        let mut chosen: Vec<Bucket> = prepared
            .iter()
            .filter(|bucket| match &self.only {
                Some(only) => only.iter().any(|wanted| same_shape(wanted, bucket)),
                None => match default_prefill_cap {
                    Some(cap)
                        if bucket.flags & (Bucket::PROGRESS | Bucket::JOIN | Bucket::HOST) == 0 =>
                    {
                        bucket.tokens <= cap
                    }
                    _ => true,
                },
            })
            .cloned()
            .collect();

        // Capture largest first, so the smaller captures reuse the memory of the larger ones.
        chosen.sort_by_key(|bucket| {
            std::cmp::Reverse((bucket.capacity, bucket.tokens, bucket.requests))
        });
        self.captured.clear();
        for bucket in chosen {
            let graph = capture(&bucket)?;
            self.captured.push((bucket, graph));
        }
        self.captured
            .sort_by_key(|(bucket, _)| (bucket.capacity, bucket.tokens, bucket.requests));

        Ok(prepared.to_vec())
    }

    fn run(&mut self, batch: &mut Batch<'_>) -> Result<()> {
        // A batch runs at the smallest captured shape that holds it, and is executed when none
        // does. Scan `self.captured` directly without cloning buckets on every step.
        let requests = u32::try_from(batch.requests.len()).unwrap_or(u32::MAX);
        let Some((_, graph)) = self
            .captured
            .iter()
            .filter(|(bucket, _)| {
                bucket.function == batch.function()
                    && bucket.tokens >= batch.tokens()
                    && bucket.requests >= requests
            })
            .min_by_key(|(bucket, _)| (bucket.tokens, bucket.requests))
        else {
            return execute(batch);
        };

        replay(graph, batch)
    }
}

/// The runner of devices without graphs, or of a deployment that executes every step: it
/// plans the graph runners' buckets ([`plan_buckets`]), captures nothing and executes each step
/// at the smallest shape the base prepared that holds it, the shape a graph runner replays.
#[derive(Default)]
pub struct EagerRunner;

impl Runner for EagerRunner {
    fn buckets(&self, functions: &[&str], limits: &Budget) -> Vec<Bucket> {
        // The graph runners' ladder: a step executes at the shape a graph would replay.
        plan_buckets(functions, limits, &options(), u32::MAX)
    }

    fn warm_up(&mut self, prepared: &[Bucket]) -> Result<Vec<Bucket>> {
        Ok(prepared.to_vec())
    }

    fn run(&mut self, batch: &mut Batch<'_>) -> Result<()> {
        execute(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPLIT_ROWS: u32 = u32::MAX;

    fn limits(requests: u32, tokens: u32) -> Budget {
        Budget {
            tokens,
            requests,
            buckets: Vec::new(),
        }
    }

    #[test]
    fn default_ladder_filters_to_deployment_limits() {
        let planned = plan_buckets(
            &["decode", "prefill"],
            &limits(8, 64),
            &RunnerOptions::default(),
            SPLIT_ROWS,
        );
        let decode_rows: Vec<u32> = planned
            .iter()
            .filter(|b| b.function.as_ref() == "decode")
            .map(|b| b.requests)
            .collect();
        assert_eq!(decode_rows, vec![1, 2, 4, 8]);

        let prefill_buckets: Vec<(u32, u32)> = planned
            .iter()
            .filter(|b| b.function.as_ref() == "prefill")
            .map(|b| (b.requests, b.tokens))
            .collect();
        assert_eq!(prefill_buckets, vec![(8, 16), (8, 32), (8, 64)]);
    }

    #[test]
    fn speculative_verify_scales_tokens_by_draft_stride() {
        let opts = RunnerOptions {
            decode_batch_sizes: Some(vec![1, 4]),
            prefill_token_sizes: Some(vec![64]),
            drafts: 3,
            ..RunnerOptions::default()
        };
        let planned = plan_buckets(&["verify", "prefill"], &limits(16, 1024), &opts, SPLIT_ROWS);
        let verify: Vec<(u32, u32)> = planned
            .iter()
            .filter(|b| b.function.as_ref() == "verify")
            .map(|b| (b.requests, b.tokens))
            .collect();
        assert_eq!(verify, vec![(1, 4), (4, 16)]);
    }

    #[test]
    fn expert_classes_add_join_and_capacity_tiers() {
        let opts = RunnerOptions {
            decode_batch_sizes: Some(vec![1, 8]),
            prefill_token_sizes: Some(vec![64]),
            expert_capacity: 1024,
            expert_beside: 128,
            ..RunnerOptions::default()
        };
        let planned = plan_buckets(&["decode", "prefill"], &limits(16, 1024), &opts, SPLIT_ROWS);
        let join_caps: BTreeSet<u32> = planned
            .iter()
            .filter(|b| b.function.as_ref() == "expert_join")
            .map(|b| b.capacity)
            .collect();
        assert_eq!(join_caps, BTreeSet::from([8, 128, 1024]));
    }

    #[test]
    fn expert_classes_include_verify_token_tier_and_beside() {
        let opts = RunnerOptions {
            decode_batch_sizes: Some(vec![1, 8]),
            prefill_token_sizes: Some(vec![64]),
            drafts: 3,
            expert_capacity: 1024,
            expert_beside: 128,
            ..RunnerOptions::default()
        };
        let planned = plan_buckets(&["verify", "prefill"], &limits(16, 1024), &opts, SPLIT_ROWS);
        // Max verify bucket has 8 rows * stride 4 = 32 tokens, so both `verify` and `expert_join`
        // share the `[32, 128, 1024]` capacity classes (never falling back to capacity 1).
        let join_caps: BTreeSet<u32> = planned
            .iter()
            .filter(|b| b.function.as_ref() == "expert_join")
            .map(|b| b.capacity)
            .collect();
        assert_eq!(join_caps, BTreeSet::from([32, 128, 1024]));

        let verify_small_caps: BTreeSet<u32> = planned
            .iter()
            .filter(|b| b.function.as_ref() == "verify" && b.requests == 1)
            .map(|b| b.capacity)
            .collect();
        assert_eq!(verify_small_caps, BTreeSet::from([32, 128, 1024]));
    }

    #[test]
    fn expert_classes_share_one_global_ladder_without_orphan_prefill_tiers() {
        // With `decode = 256 * 6 = 1536` and `expert_capacity = 8192`, `prefill/2048` must not
        // invent a private `2048` capacity class that `expert_join` and `verify` lack; every
        // bucket draws from `[1536, 8192]`.
        let opts = RunnerOptions {
            decode_batch_sizes: Some(vec![1, 64, 256]),
            prefill_token_sizes: Some(vec![64, 1024, 2048, 4096, 8192]),
            drafts: 5,
            expert_capacity: 8192,
            expert_beside: 0,
            ..RunnerOptions::default()
        };
        let planned = plan_buckets(
            &["verify", "prefill"],
            &limits(256, 8192),
            &opts,
            SPLIT_ROWS,
        );
        let caps_of = |function: &str, tokens: u32| -> BTreeSet<u32> {
            planned
                .iter()
                .filter(|b| b.function.as_ref() == function && b.tokens == tokens)
                .map(|b| b.capacity)
                .collect()
        };
        assert_eq!(caps_of("expert_join", 1), BTreeSet::from([1536, 8192]));
        assert_eq!(caps_of("verify", 1536), BTreeSet::from([1536, 8192]));
        assert_eq!(caps_of("prefill", 1024), BTreeSet::from([1536, 8192]));
        assert_eq!(caps_of("prefill", 2048), BTreeSet::from([8192]));
        assert_eq!(caps_of("prefill", 4096), BTreeSet::from([8192]));
        assert_eq!(caps_of("prefill", 8192), BTreeSet::from([8192]));
    }

    /// The microbatches of each planned shape, by function and rows, over every capacity class.
    fn parts(planned: &[Bucket]) -> BTreeSet<(String, u32, u32)> {
        planned
            .iter()
            .map(|b| (b.function.to_string(), b.requests, b.microbatches))
            .collect()
    }

    #[test]
    fn an_expert_union_cuts_its_decodes_of_the_split_rows_and_more_in_two() {
        let union = RunnerOptions {
            decode_batch_sizes: Some(vec![1, 16, 32, 64]),
            prefill_token_sizes: Some(vec![64]),
            expert_capacity: 2048,
            expert_beside: 128,
            ..RunnerOptions::default()
        };
        let planned = plan_buckets(&["decode", "prefill"], &limits(64, 1024), &union, 32);

        // A decode of 32 rows or more is cut in two at every capacity class; a smaller decode,
        // a prefill and the join run whole.
        let decodes: BTreeSet<(String, u32, u32)> = parts(&planned)
            .into_iter()
            .filter(|(function, _, _)| function == "decode")
            .collect();
        let decode = |rows, parts| ("decode".to_owned(), rows, parts);
        assert_eq!(
            decodes,
            BTreeSet::from([decode(1, 1), decode(16, 1), decode(32, 2), decode(64, 2)])
        );
        assert!(
            planned
                .iter()
                .filter(|b| b.function.as_ref() != "decode")
                .all(|b| b.microbatches == 1)
        );

        // A verification is cut as a decode is.
        let speculating = RunnerOptions {
            drafts: 3,
            ..union.clone()
        };
        let verify = plan_buckets(&["verify"], &limits(64, 1024), &speculating, 32);
        assert!(
            verify
                .iter()
                .filter(|b| b.function.as_ref() == "verify")
                .all(|b| b.microbatches == u32::from(b.requests >= 32) + 1)
        );

        // `u32::MAX` cuts none.
        let whole = plan_buckets(&["decode"], &limits(64, 1024), &union, u32::MAX);
        assert!(whole.iter().all(|b| b.microbatches == 1));
    }

    #[test]
    fn a_shape_outside_an_expert_union_runs_whole() {
        let opts = RunnerOptions {
            decode_batch_sizes: Some(vec![32, 64]),
            prefill_token_sizes: Some(vec![64]),
            ..RunnerOptions::default()
        };
        let planned = plan_buckets(&["decode", "prefill"], &limits(64, 1024), &opts, 2);

        assert!(planned.iter().all(|b| b.microbatches == 1));
    }

    #[test]
    fn default_ladder_prepares_intermediate_decode_tiers_and_full_prefill_ceiling() {
        let planned = plan_buckets(
            &["decode", "prefill"],
            &limits(256, 8192),
            &RunnerOptions::default(),
            SPLIT_ROWS,
        );
        let decode_rows: Vec<u32> = planned
            .iter()
            .filter(|b| b.function.as_ref() == "decode")
            .map(|b| b.requests)
            .collect();
        assert_eq!(
            decode_rows,
            vec![
                1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120,
                128, 144, 160, 176, 192, 208, 224, 240, 256,
            ]
        );

        let prefill_tokens: Vec<u32> = planned
            .iter()
            .filter(|b| b.function.as_ref() == "prefill")
            .map(|b| b.tokens)
            .collect();
        assert_eq!(
            prefill_tokens,
            vec![16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
        );

        // An explicit `prefill_budget` (e.g. `max_num_batched_tokens = 16384`) extends the default
        // prefill ladder up to it, while an unbounded `limits.tokens` (e.g. `max_model_len = 1M`)
        // with `prefill_budget: None` stays bounded at `default_prefill_tokens()` max (8192).
        let unbounded_len = plan_buckets(
            &["decode", "prefill"],
            &limits(64, 1_000_000),
            &RunnerOptions::default(),
            SPLIT_ROWS,
        );
        let unbounded_prefill_max = unbounded_len
            .iter()
            .filter(|b| b.function.as_ref() == "prefill")
            .map(|b| b.tokens)
            .max();
        assert_eq!(unbounded_prefill_max, Some(8192));

        let wide = plan_buckets(
            &["decode", "prefill"],
            &limits(64, 131_072),
            &RunnerOptions {
                prefill_budget: Some(16_384),
                ..RunnerOptions::default()
            },
            SPLIT_ROWS,
        );
        let wide_prefill_max = wide
            .iter()
            .filter(|b| b.function.as_ref() == "prefill")
            .map(|b| b.tokens)
            .max();
        assert_eq!(wide_prefill_max, Some(16_384));
    }

    #[test]
    fn speculative_default_ladder_uses_fine_four_row_steps_to_bound_padding_waste() {
        let planned = plan_buckets(
            &["verify", "prefill"],
            &limits(256, 8192),
            &RunnerOptions {
                drafts: 5,
                ..RunnerOptions::default()
            },
            SPLIT_ROWS,
        );
        let verify_rows: Vec<u32> = planned
            .iter()
            .filter(|b| b.function.as_ref() == "verify")
            .map(|b| b.requests)
            .collect();
        // Strictly increasing, step 2 in 10..=64, step 4 in 68..=128, step 8 in 136..=256.
        assert!(verify_rows.windows(2).all(|w| w[0] < w[1]));
        for target in [
            10, 12, 14, 16, 18, 20, 24, 30, 32, 34, 48, 50, 54, 64, 68, 128, 136, 192, 256,
        ] {
            assert!(verify_rows.contains(&target), "missing tier {target}");
        }
        // Padding at 33 rows (c=128+1 per DP4 rank), 49 rows (c=192+1), and 53 rows stays <= 3%.
        let bucket_for = |rows: u32| verify_rows.iter().copied().find(|&r| r >= rows).unwrap();
        assert_eq!(bucket_for(33), 34);
        assert_eq!(bucket_for(49), 50);
        assert_eq!(bucket_for(53), 54);
        assert_eq!(bucket_for(129), 136);
        // Every verify bucket scales tokens by stride = drafts + 1 = 6.
        assert!(
            planned
                .iter()
                .filter(|b| b.function.as_ref() == "verify")
                .all(|b| b.tokens == b.requests * 6)
        );
    }
}
