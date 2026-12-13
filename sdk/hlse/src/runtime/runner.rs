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

/// Default decode/verification row sizes when `cuda_graph_config.decode_batch_sizes` is omitted:
/// a compact power-of-two ladder `[1, 2, 4, 8, 16, 32, 64, 128]` avoiding dense graph explosion.
pub fn default_decode_rows() -> Vec<u32> {
    (0..=7).map(|exp| 1u32 << exp).collect()
}

/// Default prefill token sizes when `cuda_graph_config.prefill_token_sizes` is omitted: compact
/// power-of-two hot ladder `[16, 32, 64, 128, 256, 512]`. Larger compute-bound prefills execute
/// eagerly rather than multiplying graph memory.
pub fn default_prefill_tokens() -> Vec<u32> {
    (4..=9).map(|exp| 1u32 << exp).collect()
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

    let mut decode_rows = opts
        .decode_batch_sizes
        .clone()
        .unwrap_or_else(default_decode_rows);
    let mut prefill_tokens = opts
        .prefill_token_sizes
        .clone()
        .unwrap_or_else(default_prefill_tokens);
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
/// classes up to `capacity`, adding the smallest class and intermediate `beside` class whenever
/// they are at most one quarter of `capacity`.
pub fn expand_expert_classes(buckets: &[Bucket], capacity: u32, beside: u32) -> Vec<Bucket> {
    let decode = buckets
        .iter()
        .filter(|bucket| {
            bucket.flags & Bucket::PROGRESS != 0
                || matches!(bucket.function.as_ref(), "decode" | "verify")
        })
        .map(|bucket| bucket.tokens)
        .max()
        .unwrap_or(1);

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
        let small = bucket.tokens.max(decode).min(capacity);
        expanded.push(Bucket {
            capacity,
            ..bucket.clone()
        });
        if small.saturating_mul(4) <= capacity {
            expanded.push(Bucket {
                capacity: small,
                ..bucket.clone()
            });
        }
        let is_progress_or_join = bucket.flags & Bucket::PROGRESS != 0
            || bucket.flags & Bucket::JOIN != 0
            || matches!(
                bucket.function.as_ref(),
                "decode" | "verify" | "expert_join"
            );
        if is_progress_or_join && small < beside && beside.saturating_mul(4) <= capacity {
            expanded.push(Bucket {
                capacity: beside,
                ..bucket.clone()
            });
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
        let mut chosen: Vec<Bucket> = prepared
            .iter()
            .filter(|bucket| match &self.only {
                Some(only) => only.iter().any(|wanted| same_shape(wanted, bucket)),
                None => true,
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
}
