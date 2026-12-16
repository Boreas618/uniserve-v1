//! The engine's runners' options and its bounds under a generation's graph options, for the
//! deployment of `testkit::serving::launch`: one group of eight slots, decodes of one and two
//! rows, prefills of 16 and 32 tokens, a longest sequence of 64.

use std::num::{NonZeroU32, NonZeroUsize};

use proto::config::{CudaGraphConfig, EngineConfig, GraphOptions, SchedulerConfig};
use proto::request::GenerationLimits;
use storage::runtime::GroupId;

use super::{Bounds, runner_options};
use crate::batch::{Capacity, Shape};
use crate::scheduler::ceilings;

fn config() -> EngineConfig {
    testkit::serving::launch().engine_config
}

fn sizes(sizes: &[u32]) -> Option<Vec<NonZeroU32>> {
    Some(
        sizes
            .iter()
            .map(|size| NonZeroU32::new(*size).unwrap())
            .collect(),
    )
}

/// `config`'s options with decodes of `decode` rows and prefills of `prefill` tokens.
fn graph_buckets(config: &EngineConfig, decode: &[u32], prefill: &[u32]) -> GraphOptions {
    GraphOptions {
        cuda_graph: CudaGraphConfig {
            decode_batch_sizes: sizes(decode),
            prefill_token_sizes: sizes(prefill),
        },
        ..config.graph_options()
    }
}

/// The bounds of `config`'s engine as it starts, its one group stating its buckets' shapes and
/// a host call beside them.
fn serving(config: &EngineConfig) -> Bounds {
    let options = runner_options(config, &config.graph_options()).unwrap();
    let mut capacity = crate::scheduler::tests::capacity();
    capacity.buckets = options
        .buckets
        .iter()
        .map(|bucket| bucket.shape())
        .chain([Shape::host("mux", 1, false)])
        .collect();
    capacity.functions = options
        .buckets
        .functions()
        .into_iter()
        .map(|function| (function, capacity.slots))
        .collect();
    let capacities = vec![(GroupId(0), capacity)];
    let ceilings = ceilings(capacities.iter().map(|(_, capacity)| capacity));
    let limits = GenerationLimits {
        max_logprobs: config.max_logprobs,
        ..GenerationLimits::default()
    };
    Bounds::of(
        capacities,
        ceilings,
        limits,
        (SchedulerConfig::of(config, 2, 32), None),
    )
}

/// The token shapes `capacity` states, by rows and tokens.
fn token_shapes(capacity: &Capacity) -> Vec<(u32, u32)> {
    let mut shapes: Vec<(u32, u32)> = capacity
        .buckets
        .iter()
        .filter(|shape| matches!(shape.function.as_ref(), "prefill" | "decode" | "verify"))
        .map(|shape| (shape.rows, shape.tokens))
        .collect();
    shapes.sort_unstable();
    shapes.dedup();
    shapes
}

#[test]
fn a_generation_s_buckets_bound_the_groups_steps_and_requests() {
    let config = config();
    let bounds = serving(&config);

    // Decodes of up to four rows and prefills of up to 64 tokens, with three candidates and
    // verifications of two drafts.
    let mut options = graph_buckets(&config, &[1, 4], &[64]);
    options.max_logprobs = 3;
    options.num_speculative_tokens = 2;
    let runners = runner_options(&config, &options).unwrap();
    let under = bounds.under(&config, &runners, options.max_logprobs);

    let (_, capacity) = &under.capacities[0];
    let shapes = token_shapes(capacity);
    // A verification of a row and two drafts holds three tokens; one of four rows twelve.
    assert!(
        shapes.contains(&(1, 3)) && shapes.contains(&(4, 12)),
        "{shapes:?}"
    );
    assert!(shapes.iter().all(|(_, tokens)| *tokens <= 64), "{shapes:?}");
    assert!(
        capacity.buckets.contains(&Shape::host("mux", 1, false)),
        "a group's other shapes are its own"
    );
    assert_eq!(under.ceilings.tokens, 64);
    assert_eq!(under.limits.max_logprobs, 3);
    assert_eq!(under.scheduling.max_logprobs, 3);
    assert_eq!(under.scheduling.config.draft_tokens, 2);
    assert_eq!(under.scheduling.config.max_num_batched_tokens, 64);
    assert_eq!(under.scheduling.buckets[0].1, capacity.buckets);

    // The serving bounds are what a rollback restores: they state what they stated.
    assert_eq!(
        token_shapes(&bounds.capacities[0].1),
        [(1, 1), (2, 2), (2, 16), (2, 32)]
    );
    assert_eq!(bounds.ceilings.tokens, 32);
}

#[test]
fn buckets_above_the_longest_sequence_are_refused() {
    let config = config();

    // A token tier above the longest sequence is captured and never filled.
    let long = graph_buckets(&config, &[1, 2], &[128]);
    let refused = format!("{:#}", runner_options(&config, &long).unwrap_err());
    assert!(refused.contains("max_model_len"), "{refused}");
}

/// A stated token budget bounds the prefill tiers the ranks capture, stated or default: no step
/// admits more tokens than the budget, so a wider tier would never be filled.
#[test]
fn the_token_budget_bounds_the_captured_prefill_tiers() {
    let mut config = config();
    let bounds = serving(&config);
    let options = graph_buckets(&config, &[1, 2], &[16, 32, 64]);
    let widest = |config: &EngineConfig| {
        let runners = runner_options(config, &options).unwrap();
        let under = bounds.under(config, &runners, options.max_logprobs);
        let shapes = token_shapes(&under.capacities[0].1);
        shapes.iter().map(|(_, tokens)| *tokens).max().unwrap()
    };

    assert_eq!(widest(&config), 64);
    config.max_num_batched_tokens = NonZeroUsize::new(32);
    assert_eq!(widest(&config), 32);
}

/// Drafts where none were make a group's decodes verifications, and none again make them decodes:
/// the bounds state the functions the group serves under them.
#[test]
fn drafts_from_or_to_none_change_the_token_phases_a_group_serves() {
    let config = config();
    let bounds = serving(&config);

    let mut drafting = config.graph_options();
    drafting.num_speculative_tokens = 2;
    let runners = runner_options(&config, &drafting).unwrap();
    let under = bounds.under(&config, &runners, drafting.max_logprobs);
    let (_, capacity) = &under.capacities[0];
    assert!(capacity.serves("verify"));
    assert!(!capacity.serves("decode"));
    assert!(capacity.serves("prefill"));
    assert_eq!(
        under.scheduling.functions,
        vec![(GroupId(0), capacity.functions.clone())]
    );
    assert!(
        capacity
            .buckets
            .iter()
            .any(|shape| shape.mode.is_progress() && shape.tokens > shape.rows)
    );

    let decoding = under.under(
        &config,
        &runner_options(&config, &config.graph_options()).unwrap(),
        0,
    );
    let (_, capacity) = &decoding.capacities[0];
    assert!(capacity.serves("decode"));
    assert!(!capacity.serves("verify"));
}
