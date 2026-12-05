//! The scheduler's tests: the helpers other modules' tests build schedulers with, and the
//! driver's behavior over a real queue pair whose buffer pool end the tests play by hand.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use arc_swap::ArcSwap;
use proto::config::Tuning;

use crate::batch::{Capacity, Numerics};

/// What a group's workers state in the tests: sixteen slots of sequences of 4096 tokens, and no
/// function or cache until a test gives them.
pub(crate) fn capacity() -> Capacity {
    Capacity {
        functions: BTreeMap::new(),
        slots: 16,
        kv_cache: None,
        cache_groups: Vec::new(),
        seeds: Vec::new(),
        buckets: Vec::new().into(),
        max_model_len: 4096,
        bos_token_id: 0,
        eos_token_ids: Vec::new(),
        token_history: 0,
        feature_bytes: 0,
        encoder_identity: String::new(),
        call_window: 2,
        ..Capacity::default()
    }
}

/// The modules of the built-in schedule alone, which a scheduler of the tests serves: the source
/// tree's built-in packages' module and no deployment's, with the numerics of the tests' kernels
/// ([`numerics`]).
pub(crate) fn built_in() -> (registry::Module, Option<registry::Module>, Numerics) {
    let builtins = registry::tree_builtins().expect("the built-in packages build");
    (builtins.clone(), None, numerics())
}

/// What the kernels of the tests' schedulers compute with: the numerics of the built-in packages
/// of no device slice and no kernel source, compiled for no device.
pub(crate) fn numerics() -> Numerics {
    let build = compile::Build::new("meta", "meta", "meta");
    Numerics::of(&build, ("", &proto::config::Kernels::new()), None)
}

/// The step values of a scheduler of the tests, which no deployment changes: the default batch,
/// and the capture's tokens and the default chunk.
pub(crate) fn tuned() -> Arc<ArcSwap<Tuning>> {
    Arc::new(ArcSwap::from_pointee(Tuning {
        revision: 0,
        chunked_prefill_size: None,
        max_batch: NonZeroUsize::new(proto::config::DEFAULT_MAX_BATCH).unwrap(),
        max_num_batched_tokens: None,
        max_queued_requests: None,
        queue_depths: Default::default(),
        prefix_caching: true,
        host_tier: true,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        report_period: proto::config::DEFAULT_REPORT_PERIOD,
        watchdog_timeout: proto::config::DEFAULT_WATCHDOG_TIMEOUT,
        compare_timeout: proto::config::DEFAULT_COMPARE_TIMEOUT,
        shadow: proto::config::ShadowBounds::default(),
        nvtx_ranges: false,
        kernel_records: None,
        kv_events: Default::default(),
        starvation_timeout: proto::config::DEFAULT_STARVATION_TIMEOUT,
        prefetch_min_tokens: proto::config::DEFAULT_PREFETCH_MIN_TOKENS,
        schedule_fuel: proto::config::DEFAULT_SCHEDULE_FUEL,
        prefetch_timeout_base: proto::config::DEFAULT_PREFETCH_TIMEOUT_BASE,
        prefetch_timeout_per_ki_token: proto::config::DEFAULT_PREFETCH_TIMEOUT_PER_KI_TOKEN,
        lease: proto::config::DEFAULT_LEASE,
        boundary_interval: proto::config::DEFAULT_BOUNDARY_INTERVAL,
        checkpoint_interval: proto::config::DEFAULT_CHECKPOINT_INTERVAL,
    }))
}
