//! The built-in runner: what a deployment that registers no runner of its own is served by.
//!
//! [`BuiltInRunner::buckets`] owns the default CUDA-graph sizing ladder (`default_decode_rows`,
//! `default_prefill_tokens`, `prefill_row_buckets`) and expert-parallel capacity classes,
//! honoring any explicit overrides from `cuda_graph_config` and `moe_config.beside_rows`.
//! Every planned shape is captured once during `warm_up`, and each step replays the smallest
//! captured shape that holds it. A deployment covers it by registering its own runner at the key
//! `runner`: another choice of shapes (`GraphRunner::new`), or a runner that executes every step
//! (`EagerRunner`).
//!
//! ## Microbatches
//!
//! A member of an expert union exchanges every expert layer's routes with the other members. The
//! runner cuts an expert-union decode or verification shape of at least [`SPLIT_ROWS`] rows (the
//! package's parameter, [`register_split`]) into two microbatches
//! (`evoserve::schedule::Bucket::microbatches`), which the base runs interleaved so that one
//! part's exchange overlaps the other's computation; every other shape runs whole. A small batch
//! is not cut: halving it leaves too little computation to hide an exchange behind, and each
//! part's kernels run at half the rows. The default is the threshold of vLLM's dual-batch overlap
//! for a batch of decodes (`dbo_decode_token_threshold`, 32).

use std::collections::BTreeSet;

use evoserve::Result;
use evoserve::model::Batch;
use evoserve::register;
use evoserve::runner::{GraphRunner, Runner, RunnerOptions, options};
use evoserve::schedule::{Bucket, Budget};

/// Default decode/verification row sizes when `cuda_graph_config.decode_batch_sizes` is omitted:
/// dense small batches kept exact, then strides of eight up to 128.
pub fn default_decode_rows() -> Vec<u32> {
    (1..=32).chain((40..=128).step_by(8)).collect()
}

/// The fewest rows of an expert-union decode or verification shape the built-in runner cuts into
/// two microbatches when the deployment registers it without a parameter ([`register`]): none
/// (`u32::MAX`), until an end-to-end measurement of the cut (`tools/cases/microbatches`) shows it
/// gains; a deployment states its own threshold with [`register_split`].
pub const SPLIT_ROWS: u32 = u32::MAX;

/// The microbatches the built-in runner gives each shape of an expert union: two for a shape whose
/// rows continue from device progress (a decode or a verification) of at least `split_rows`
/// rows, one for every other.
fn microbatches(bucket: &Bucket, split_rows: u32) -> u32 {
    let progress = bucket.flags & Bucket::PROGRESS != 0;
    if progress && bucket.capacity > 0 && bucket.requests >= split_rows.max(2) {
        2
    } else {
        1
    }
}

/// Default prefill token sizes when `cuda_graph_config.prefill_token_sizes` is omitted:
/// geometric progression from 4 up to 16384.
pub fn default_prefill_tokens() -> Vec<u32> {
    vec![
        4, 8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288,
        16384,
    ]
}

/// Row buckets for prefill graphs up to `rows` rows: powers of two from 8, then `rows`.
pub fn prefill_row_buckets(rows: u32) -> Vec<u32> {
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

/// Plans buckets for `functions` within `limits` using `opts`, an expert union's decode and
/// verification shapes of at least `split_rows` rows cut into two microbatches.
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

    let max_decode_rows = decode_rows.iter().copied().max().unwrap_or(0);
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
                        flags: Bucket::PROGRESS | Bucket::VERIFY,
                        microbatches: 1,
                    });
                }
            }
            "prefill" => {
                for rows in prefill_row_buckets(max_decode_rows) {
                    for &tokens in &prefill_tokens {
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
                        flags: 0,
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
        .filter(|bucket| bucket.function.as_ref() == "decode")
        .map(|bucket| bucket.requests)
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
        let is_decode_or_join = matches!(bucket.function.as_ref(), "decode" | "expert_join");
        if is_decode_or_join && small < beside && beside.saturating_mul(4) <= capacity {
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

/// The built-in CUDA graph runner: plans shapes using the built-in ladder and expert capacity
/// classes, captures every prepared shape during `warm_up`, and replays the smallest captured
/// shape that holds each step.
pub struct BuiltInRunner {
    inner: GraphRunner,
    /// The fewest rows of an expert-union decode or verification shape cut into two
    /// microbatches.
    split_rows: u32,
}

impl Default for BuiltInRunner {
    fn default() -> Self {
        Self::splitting(SPLIT_ROWS)
    }
}

impl BuiltInRunner {
    /// The built-in runner, cutting every expert-union decode or verification shape of at least
    /// `split_rows` rows into two microbatches; `u32::MAX` cuts none.
    pub fn splitting(split_rows: u32) -> Self {
        Self {
            inner: GraphRunner::default(),
            split_rows,
        }
    }
}

impl Runner for BuiltInRunner {
    fn buckets(&self, functions: &[&str], limits: &Budget) -> Vec<Bucket> {
        plan_buckets(functions, limits, &options(), self.split_rows)
    }

    fn warm_up(&mut self, prepared: &[Bucket]) -> Result<Vec<Bucket>> {
        self.inner.warm_up(prepared)
    }

    fn run(&mut self, batch: &mut Batch<'_>) -> Result<()> {
        self.inner.run(batch)
    }
}

/// Registers the built-in runner at the key `runner`, cutting expert-union decode and
/// verification shapes of at least [`SPLIT_ROWS`] rows into two microbatches (none by default).
pub fn register() {
    register::runner(BuiltInRunner::default());
}

/// Registers the built-in runner at the key `runner`, cutting expert-union decode and
/// verification shapes of at least `split_rows` rows into two microbatches; `u32::MAX` cuts none.
pub fn register_split(split_rows: u32) {
    register::runner(BuiltInRunner::splitting(split_rows));
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(decode_rows, vec![1, 2, 3, 4, 5, 6, 7, 8]);

        let prefill_tokens: BTreeSet<u32> = planned
            .iter()
            .filter(|b| b.function.as_ref() == "prefill")
            .map(|b| b.tokens)
            .collect();
        assert_eq!(prefill_tokens, BTreeSet::from([8, 16, 32, 64]));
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
