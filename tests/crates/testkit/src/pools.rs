//! What a fake engine is launched with and what its worker groups state.
//!
//! [`args`] and [`launch`] are a deployment's launch arguments on the CPU, as the daemon writes
//! them; [`cache`] is the cache a fake engine's ranks hold and [`capacity`] what each of its
//! worker groups serves, from which the engine's schedulers build their whole view of the groups
//! (`engine::batch::Capacity`), as they do from a rank start's.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use engine::batch::{Capacity, Numerics};
use engine::batch::{Shape, StepMode};
use engine::memory::pool::CacheLayout;
use proto::config::{EngineArgs, WorkerGroupConfig};
use proto::request::{ModelDtype, PrefixCacheDtype};

/// The tokens of a block of [`cache`].
pub const BLOCK_TOKENS: u32 = 64;

/// The most calls of a batch the buckets of [`capacity`] hold, and the most tokens of a prefill
/// batch.
const BATCH_CALLS: u32 = 16;
const BATCH_TOKENS: u32 = 512;

/// The longest sequence a fake engine's groups serve, in tokens.
const MAX_MODEL_LEN: u32 = 4096;

/// [`launch`] of one scheduler.
pub fn args(name: &str) -> EngineArgs {
    launch(name, 1)
}

/// The launch arguments of a deployment of model `name` on the CPU with `schedulers`
/// data-parallel schedulers, each over a worker group of one rank on a device of its own on this
/// host: a text model's generation limits without a model-imposed bound, sequences of up to 4096
/// tokens, the fake's end of text ([`crate::EOS`]), two batches in flight, the module set's `arrival` policy, and
/// every other section's default. The epoch is the first, and the process its daemon's first
/// engine.
///
/// # Panics
///
/// For no scheduler.
pub fn launch(name: &str, schedulers: usize) -> EngineArgs {
    #[expect(
        clippy::expect_used,
        reason = "DEFAULT_MAX_RUNNING_REQUESTS is a positive constant"
    )]
    let max_running_requests =
        NonZeroUsize::new(proto::config::DEFAULT_MAX_RUNNING_REQUESTS).expect("a positive default");
    #[expect(clippy::expect_used, reason = "a caller's count of schedulers")]
    let data_parallel_size = NonZeroUsize::new(schedulers).expect("a deployment of a scheduler");

    // Each group's rank names a device of its own, so the groups' memories are distinct, as on a
    // host of one GPU per data-parallel scheduler.
    let mut groups = WorkerGroupConfig::data_parallel(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cpu,
        schedulers,
        1,
        2,
        WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 1),
    );
    for (index, group) in groups.iter_mut().enumerate() {
        for rank in &mut group.ranks {
            rank.device = proto::config::RankDevice {
                kind: proto::config::DeviceKind::Cpu,
                index: Some(index as u32),
            };
        }
    }

    let config = proto::config::EngineConfig {
        executable: proto::BUILD.to_owned(),
        model: proto::config::ModelConfig {
            model: name.to_owned(),
            root: None,
            locks: proto::checkpoint::Locks::default(),
            base: None,
            lora_path: None,
            max_model_len: MAX_MODEL_LEN,
            dtype: ModelDtype::BFloat16,
            quantization: Default::default(),
            // A text model's: it understands, and computes the candidates of every sampled
            // token's log-probability that `max_logprobs` names.
            generation_limits: proto::request::GenerationLimits {
                features: proto::request::GenerationFeatures::UNDERSTANDING,
                max_vae_grid_tokens: u32::MAX,
                max_vit_grid_tokens: u32::MAX,
                max_latent_feature_bytes: 256 << 20,
                max_vision_feature_bytes: 256 << 20,
                encoder_cache_entries: 256,
                max_logprobs: 20,
            },
            bos: 0,
            // The end of text a fake samples (`crate::EOS`), which the scheduler must
            // recognize to finish a request.
            eos: vec![crate::EOS],
        },
        parallel: proto::config::ParallelConfig {
            tensor_parallel_size: NonZeroUsize::MIN,
            data_parallel_size,
            engine_host: "localhost".to_owned(),
            worker_groups: groups.clone(),
        },
        max_running_requests,
        max_num_batched_tokens: None,
        max_logprobs: 20,
        // The ranks are no device's: the engine launches nothing on one, and warms nothing.
        device: proto::config::DeviceConfig {
            device: proto::config::DeviceKind::Cpu,
            ..Default::default()
        },
        scheduler: Default::default(),
        media: Default::default(),
        mem_fraction_static: 0.9,
        load: Default::default(),
        kv_cache: Default::default(),
        moe: Default::default(),
        cuda_graph: Default::default(),
        compile: Default::default(),
        worker: Default::default(),
        speculative: Default::default(),
        video: Default::default(),
        profiling: Default::default(),
        kv_events: Default::default(),
        package: None,
        builtins: crate::builtins::package(),
    };
    let mut args = EngineArgs::new(config);
    args.deployment = format!("deployment-{}", uuid::Uuid::new_v4().simple());
    // A fake keeps no host tier: it has no Storage Server to keep one in.
    args.engine_config.kv_cache.host_tier = false;
    args.epoch = 1;
    args.engine = 1;
    args.scheduler_node = true;
    args.host = "localhost".to_owned();
    args.group = groups[0].id.0.clone();
    args.world_size = 1;
    args
}

/// The arena a fake engine's ranks hold: one appended context of keys and values in
/// [`BLOCK_TOKENS`]-token blocks over one layer of one head of 64 BF16 elements. Its sizes are an
/// accounting figure: no rank holds the memory.
pub fn cache() -> CacheLayout {
    use engine::memory::context::{AttentionPlanes, ContextLayout, StateField};

    let bf16 = ops::abi::from_wire(PrefixCacheDtype::BFloat16.dtype());
    let field = |name: &str| StateField {
        name: name.to_owned(),
        dtype: bf16,
        dims: vec![1, 64],
    };
    let planes = AttentionPlanes {
        layers: 1,
        kv_heads: 1,
        head_dim: 64,
        index_keys: None,
    };
    let keys =
        ContextLayout::appended_planes("kv", (0, 0), planes, vec![field("keys"), field("values")]);
    #[expect(clippy::expect_used, reason = "a fixture's one context lays out")]
    CacheLayout::new(&[keys], BLOCK_TOKENS, bf16).expect("the fixture's arena")
}

/// The bytes of one unit of a fake engine's arena: an accounting figure, the largest alignment a
/// page is read at.
pub const ARENA_UNIT: u64 = engine::memory::pool::layout::MAX_ALIGN;

/// What the kernels of a fake engine compute with, which its schedulers bind their keys to
/// (`engine::batch::Numerics`): a fake computes no forward, so every fake's are these.
pub fn numerics() -> Numerics {
    Numerics(storage::key::Digest::new(b"testkit-numerics").key())
}

/// What each worker group of a fake engine of `launch` serves over `cache`, as a rank start
/// states it of a text model's ranks (`engine::batch::Capacity`): prefill and decode, the
/// launch's request slots in each, the cache's groups seeded by the model's name as by the
/// weights that compute their pages, the launch's sequences and control tokens, and buckets of up
/// to 16 calls and of prefills of up to 512 tokens in every variant a token batch chooses among.
///
/// # Panics
///
/// For a launch of more request slots than the protocol addresses, or whose worker group the
/// launch's configuration does not place.
pub fn capacity(launch: &EngineArgs, cache: &CacheLayout) -> Capacity {
    let config = &launch.engine_config;
    #[expect(clippy::expect_used, reason = "a fixture's launch states its slots")]
    let slots = u32::try_from(config.max_running_requests.get()).expect("slots a u32 holds");

    let functions = BTreeMap::from([("prefill".to_owned(), slots), ("decode".to_owned(), slots)]);

    let prefills = [
        StepMode::PREFILL_WRITE,
        StepMode::PREFILL_GREEDY,
        StepMode::PREFILL_OUTPUT,
        StepMode::PREFILL_SCORED,
    ]
    .into_iter()
    .map(|mode| Shape::step("prefill", mode, BATCH_CALLS, BATCH_TOKENS));
    let decodes = [StepMode::DECODE_GREEDY, StepMode::DECODE_SAMPLED]
        .into_iter()
        .map(|mode| Shape::step("decode", mode, BATCH_CALLS, BATCH_CALLS));
    // The batches the launch's worker group keeps in flight, as a rank of it reports its window.
    #[expect(
        clippy::expect_used,
        reason = "a fixture's launch serves a group of its configuration"
    )]
    let depth = config
        .parallel
        .worker_groups
        .iter()
        .find(|group| group.id.0 == launch.group)
        .map(|group| group.queue_depth)
        .expect("the launch's group is placed");
    #[expect(clippy::expect_used, reason = "a placed group keeps batches in flight")]
    let window = engine::memory::division::call_window(depth, BATCH_CALLS as usize)
        .expect("positive bounds");

    // The page identity of a fake's model: its name, as the weights of a served model are.
    let mut identity = storage::key::Digest::new(b"testkit-page-identity");
    identity.text(&config.model.model);
    let seed = storage::key::page_seed(&identity.key());
    Capacity {
        functions,
        slots,
        kv_cache: Some(config.kv_cache.clone()),
        cache_groups: cache.cache_groups(),
        seeds: vec![seed; cache.classes.len()],
        buckets: prefills.chain(decodes).collect(),
        max_model_len: config.model.max_model_len,
        bos_token_id: config.model.bos,
        eos_token_ids: config.model.eos.clone(),
        token_history: 0,
        feature_bytes: 0,
        encoder_identity: String::new(),
        call_window: u32::try_from(window).unwrap_or(u32::MAX),
        ..Capacity::default()
    }
}
