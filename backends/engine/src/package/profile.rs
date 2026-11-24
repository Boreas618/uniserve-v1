//! Profile runs of the model packages on the meta backend over the released checkpoints'
//! headers: `packages/qwen3` (Qwen3-32B and Qwen3-30B-A3B), `packages/qwen36` with its vision
//! tower (`packages/qwen3-vl`), the drafter of `packages/qwen36-mtp` (Qwen3.6-35B-A3B) and
//! `packages/qwen4-exp` (Qwen3.8 Flash Next), each in every parallel shape it is served in; and the
//! functions `packages/minimax-h3` names a video request (FastH3 8-step), opened over its
//! pipeline's extents as a video scheduler opens it.
//!
//! A package is loaded as a rank loads a deployment's model: built for wasm32 from the root
//! crate that registers it (`tests/deployments`), or linked into the base as a built-in package,
//! and opened at the mesh the base derives from the rank's place in the deployment's shape. Each
//! bucket (a decode bucket of eight rows, a prefill bucket of two rows of 256 tokens) runs one
//! step of the package's forward under a meta context that records every launch, twice: a
//! profile run passes when the step launches kernels, clears the decode kernel's arrival
//! counters once before its first paged attention, and a second run of the same bucket launches
//! the same kernels in the same order. A shape a package does not divide is refused at load,
//! and each test states the shapes it refuses.
//!
//! The tests read the releases through the Hugging Face cache and build the root crates with
//! cargo; they are ignored by default:
//!
//! ```text
//! cargo test -p engine --lib package::profile -- --ignored --nocapture
//! ```

use std::path::Path;
use std::sync::Arc;

use nn::family::TextSplit;
use nn::{ContentBatch, DType, ExpertExchange, MetaWeights, Split, Tensor};
use nn_testing::text::{self, WORKSPACE_BYTES};
use nn_testing::{Launch, PAGE_TOKENS, Release, meta, record};
use testkit::assets::{
    QWEN3_6_35B_A3B, QWEN3_6_35B_A3B_NVFP4, QWEN3_8_FLASH_NEXT_NVFP4, QWEN3_30B_A3B,
    QWEN3_30B_A3B_NVFP4, QWEN3_32B,
};

use crate::memory::context::{self, state_layers};
use crate::memory::pool::{Blocks, CacheLayout, KvCacheConfig, KvCacheMemory};
use crate::runner::model::StateViews;

/// Multiprocessor count of the meta profile fixture's virtual device.
const PROFILE_MULTIPROCESSORS: u32 = 148;

/// Request slots of the recurrent state's buffers.
const SLOTS: usize = 8;

/// The index columns of a meta batch of `rows` rows of `tokens` tokens in all, whose rows may
/// each read `row_pages` pages.
fn batch(decode: bool, rows: usize, tokens: usize, row_pages: usize) -> nn::TokenBatch {
    batch_reading(decode, rows, tokens, row_pages, None)
}

/// [`batch`] for a model that reads the ids before each entry, `history` of them a row
/// ([`TextModel::token_history`]).
fn batch_reading(
    decode: bool,
    rows: usize,
    tokens: usize,
    row_pages: usize,
    history: Option<&nn::family::TokenHistory>,
) -> nn::TokenBatch {
    // Every step is lent the token after each token, which a context whose positions depend on
    // the input after them embeds.
    record(&[], || {
        let batch = text::batch(
            decode,
            [
                meta(tokens, DType::I32),
                meta(tokens, DType::U32),
                meta(rows, DType::U32),
                meta(rows + 1, DType::U32),
                meta(rows, DType::U32),
            ],
            history.map(|history| {
                (
                    meta(tokens, DType::U32),
                    meta((rows, history.width as usize), DType::U32),
                )
            }),
            PAGE_TOKENS,
            PAGE_TOKENS * row_pages as u32,
        );
        Ok(nn::TokenBatch {
            following: Some(meta(tokens, DType::U32)),
            ..batch
        })
    })
    .0
    .expect("meta batch")
}

/// The meta blocks of an appended context of `layers` layers of `kv_heads` heads of `head_dim`
/// in `dtype`, with the index keys `index_keys` states, over `blocks` blocks of [`PAGE_TOKENS`]
/// positions, and the tables of `rows` rows of `row_pages` blocks: what the base lends a step of
/// a model that declares it.
/// The views of `layers`' fields a cache on the meta device lends a forward: a pool of the
/// padding unit and [`SLOTS`] state blocks, laid out beside the appended context `pages` as a
/// rank lays its cache out, so each field's view has the frames it has when served.
fn state_views(
    (layers, kv_heads, head_dim, _): context::KeyValues,
    fields: &[Vec<crate::memory::context::StateField>],
) -> StateViews {
    let layout = CacheLayout::hybrid(
        PAGE_TOKENS,
        layers,
        kv_heads,
        head_dim,
        proto::request::PrefixCacheDtype::BFloat16,
        fields,
    )
    .expect("a hybrid layout of the model's contexts");
    let units = 1 + SLOTS as u32 * layout.state_units();
    let cache = KvCacheMemory::meta(KvCacheConfig {
        layout: std::sync::Arc::new(layout),
        units,
        slots: SLOTS as u32,
        width: 1,
        segments: None,
        workspace_bytes: 1 << 10,
    })
    .expect("a meta cache of the model's contexts");
    cache
        .state_views(fields)
        .expect("the state views of the model's fields")
}

fn meta_blocks(
    (layers, kv_heads, head_dim, index_keys): context::KeyValues,
    dtype: DType,
    blocks: usize,
    (rows, row_pages): (usize, usize),
) -> Blocks {
    let (layers, kv_heads, head_dim) = (layers as usize, kv_heads as usize, head_dim as usize);
    let plane = || {
        meta(
            (layers, blocks, PAGE_TOKENS as usize, kv_heads, head_dim),
            dtype,
        )
    };
    let flags = |dtype| meta((layers, blocks, 1, 1, 1), dtype);

    Blocks {
        tables: meta((rows, row_pages), DType::U32),
        writable: meta((rows, row_pages), DType::U32),
        block_size: PAGE_TOKENS,
        planes: [plane(), plane()],
        flags: [flags(DType::U8), flags(DType::U8)],
        scales: (dtype == DType::F8E4M3).then(|| [flags(DType::F32), flags(DType::F32)]),
        index_keys: index_keys.map(|keys| {
            let groups = (PAGE_TOKENS / keys.ratio) as usize;
            meta((layers, blocks, groups, keys.width as usize), dtype)
        }),
        workspace: meta(WORKSPACE_BYTES, DType::U8),
    }
}

/// One step of `model` over `batch`, recorded at the rank's place `axes` in its group: its
/// contexts are meta blocks and buffers laid out as the base derives them from the model's
/// declaration, and `forward` computes the step.
fn step(
    model: &crate::package::PackageModel,
    batch: &nn::TokenBatch,
    axes: &[Split],
    forward: impl FnOnce(&nn::TokenBatch, &Tensor, &[Blocks], Option<&StateViews>) -> nn::Result<()>,
) -> Vec<Launch> {
    recorded_step(model, batch, axes, forward).launches
}

/// One step of `model` over `batch` as [`step`] records it, with everything the recording
/// states.
fn recorded_step(
    model: &crate::package::PackageModel,
    batch: &nn::TokenBatch,
    axes: &[Split],
    forward: impl FnOnce(&nn::TokenBatch, &Tensor, &[Blocks], Option<&StateViews>) -> nn::Result<()>,
) -> nn_testing::Recording {
    let (rows, tokens) = (batch.rows(), batch.tokens());
    let row_pages = (batch.max_kv_len / PAGE_TOKENS) as usize;
    let contexts = model.contexts();

    let (stepped, recording) = record(axes, || {
        let all_pages = context::all_pages(&contexts);
        let (_, pages) = all_pages.first().copied().ok_or_else(|| {
            nn::Error::Unsupported("the model declares no context of keys and values".into())
        })?;
        let blocks: Vec<Blocks> = all_pages
            .iter()
            .map(|&(_, kv)| meta_blocks(kv, model.dtype(), rows * row_pages, (rows, row_pages)))
            .collect();

        // The overwritten contexts' views as a cache of [`SLOTS`] state blocks lends them, each
        // field from its own cells on, and the batch's state rows, which are its rows.
        let layers = state_layers(&contexts);
        let views: StateViews = match layers.is_empty() {
            true => Vec::new(),
            false => state_views(pages, &layers),
        };
        let stated = match layers.is_empty() {
            true => batch.clone(),
            false => text::with_state(
                batch.clone(),
                [
                    meta(rows + 1, DType::U32),
                    meta(rows, DType::U32),
                    meta(rows, DType::U32),
                    meta(rows, DType::U32),
                    meta(rows, DType::U32),
                ],
                None,
            ),
        };
        let state = (!layers.is_empty()).then_some(&views);
        forward(&stated, &meta(tokens, DType::U32), &blocks, state)
    });
    stepped.unwrap_or_else(|error| {
        panic!(
            "a {} step: {error}",
            if batch.decode { "decode" } else { "prefill" }
        )
    });
    recording
}

/// Returns `launches` recorded for one profiled step of `what`.
fn model_launches(_what: &str, launches: Vec<Launch>) -> Vec<Launch> {
    launches
}

/// A model loaded for a profile run.
type Model = Arc<crate::package::PackageModel>;

/// The model package registered for `release`'s architecture, loaded from its headers through a
/// meta store at the mesh the base derives from `split`, as a rank loads it: the model the
/// root crate `tests/deployments/<root>` registers, built for wasm32, or for no root the base's
/// built-in package.
fn loaded(
    release: Release,
    root: Option<&str>,
    split: &TextSplit,
) -> nn::Result<Model> {
    let checkpoint = release.checkpoint();
    let store = MetaWeights::new();

    let module = root.map(|root| {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/deployments")
            .join(root);
        let deployment = proto::config::Package {
            directory: root.to_string_lossy().into_owned(),
            digest: String::new(),
            kernels: proto::config::Kernels::new(),
        };
        super::module(&deployment).unwrap_or_else(|error| panic!("the package: {error}"))
    });
    let architecture =
        super::architecture(checkpoint.root()).expect("the checkpoint's architecture");
    let loader = super::loader(&checkpoint, &store).expect("the checkpoint's declaration");
    super::load_with_format(
        (
            registry::tree_builtins().expect("the built-in packages build"),
            module.as_ref(),
        ),
        &architecture,
        (
            &checkpoint,
            // An expert group of one-rank schedulers is an expert union.
            super::mesh(
                split,
                split.experts.size() > 1 && !split.tensor_experts,
            ),
            (&std::collections::BTreeMap::new(), &[]),
            &nn::family::ExpertOrder::new(),
        ),
        &loader,
        &[],
        "safetensors",
        &proto::config::Quantization::default(),
        (split.draft_tokens, &[]),
    )
}

/// [`loaded`], which must load.
fn model(release: Release, root: Option<&str>, split: &TextSplit) -> Model {
    loaded(release, root, split)
        .unwrap_or_else(|error| panic!("{release}: the package's model: {error}"))
}

/// One profiled step: `run` twice, which must launch kernels, the same in the same order.
fn profiled(what: &str, mut run: impl FnMut() -> Vec<Launch>) -> Vec<Launch> {
    let (first, second) = (run(), run());
    assert!(!first.is_empty(), "{what}: no launch");
    assert_launches_repeat(what, &first, &second);
    first
}

/// `first` and `second`, two runs of one bucket, launch the same kernels in the same order.
fn assert_launches_repeat(what: &str, first: &[Launch], second: &[Launch]) {
    let differs = first
        .iter()
        .zip(second)
        .position(|(one, other)| one != other);
    assert!(
        differs.is_none() && first.len() == second.len(),
        "{what}: {} launches, then {}, the first difference at {differs:?}: {:?} against {:?}",
        first.len(),
        second.len(),
        differs.and_then(|index| first.get(index)),
        differs.and_then(|index| second.get(index)),
    );
    println!("{what}: {} launches", first.len());
}

/// A profile run of `model` at one rank of a split, `what`: a decode and a prefill bucket, each
/// step recorded at the rank's place `axes` in its group and lent the expert group's exchange
/// over `exchanged` ranks for a rank of an expert group.
fn assert_rank_profiles(
    what: &str,
    model: &crate::package::PackageModel,
    axes: &[Split],
    exchanged: Option<u32>,
) {
    let routes = model
        .experts()
        .map(|shape| (model.dtype(), shape));

    // A step lends no sampling record: the model's `sample` takes each row's largest logit.
    for (decode, rows, tokens) in [(true, 8_usize, 8_usize), (false, 2, 512)] {
        let row_pages = (tokens / rows).div_ceil(PAGE_TOKENS as usize).max(2);
        let history = model.token_history();
        let batch = batch_reading(decode, rows, tokens, row_pages, history.as_ref());
        let lent = exchanged.map(|ranks| {
            exchange(
                ranks,
                routes.expect("an exchange of routed experts"),
                tokens,
            )
        });

        profiled(
            &format!(
                "{what}: a {} step of {rows} rows of {tokens} tokens",
                if decode { "decode" } else { "prefill" }
            ),
            || {
                let launches = step(model, &batch, axes, |stated, ids, pages, state| {
                    let sampling = meta((rows, 4), DType::F32);
                    model
                        .step(
                            "forward",
                            stated,
                            (ids, &stated.logits_rows, &sampling),
                            (pages, state, lent.as_ref()),
                            None,
                        )
                        .map(drop)
                });
                model_launches(what, launches)
            },
        );
    }
}

/// A profile run of every rank of each split of `splits` of `release`, the package
/// registered by `root` opened at the mesh the base derives from the rank's place: the shapes
/// named in `refused` are refused at load, every other one profiles on every rank. An expert
/// group's ranks exchange their routes.
fn assert_splits_profile(
    release: Release,
    root: &str,
    splits: &[Shape],
    refused: &[&str],
) {
    for (shape, placed, ranks) in splits {
        for rank in 0..*ranks {
            let split = placed(*ranks, rank);
            let model = match (
                loaded(release, Some(root), &split),
                refused.contains(shape),
            ) {
                (Ok(model), false) => model,
                (Err(refusal), true) => {
                    println!("{release} {shape}: refused: {refusal}");
                    break;
                }
                (loaded, _) => panic!(
                    "{release} {shape}, rank {rank} of {ranks}: {:?}, {} expected",
                    loaded.map(drop),
                    if refused.contains(shape) {
                        "a refusal"
                    } else {
                        "a load"
                    }
                ),
            };

            // A forward runs over one group: its tensor split, its pipeline, its expert union or
            // its sequence split.
            let axes: Vec<Split> = [
                split.tensor,
                split.pipeline,
                split.experts,
                split.sequence.split,
            ]
            .into_iter()
            .filter(|axis| axis.size() > 1)
            .take(1)
            .collect();
            let exchanged = (split.experts.size() > 1).then_some(split.experts.size());

            assert_rank_profiles(
                &format!("{release} {shape}, rank {rank} of {ranks}"),
                &model,
                &axes,
                exchanged,
            );
        }
    }
}

/// The shapes no split of a model whose recurrent layers scan every row in order divides: its
/// sequence splits.
const SEQUENCE_SPLITS: [&str; 4] = [
    "sequence split of 2 gathering rows",
    "sequence split of 4 gathering rows",
    "sequence split of 2 exchanging projections",
    "sequence split of 4 exchanging projections",
];

/// The rows of an expert group's exchange over `ranks` ranks for a model in `dtype` routing
/// `routed` (its experts, `top` of them a token, each token's row `hidden` wide), as execution
/// lends them to a bucket of `tokens` tokens (`runner::step::experts::Regions::exchange`): each
/// rank may send every token.
fn exchange(
    ranks: u32,
    (dtype, routed): (DType, nn::family::ExpertShape),
    tokens: usize,
) -> ExpertExchange {
    let (top, hidden) = (routed.top as usize, routed.hidden as usize);
    let rank_rows = tokens as u32;
    let rows = ranks as usize * tokens;

    ExpertExchange {
        ranks,
        attention: 0,
        rank_rows,
        step_rows: rank_rows,
        multiprocessors: PROFILE_MULTIPROCESSORS,
        experts: routed.experts,
        states: meta((rows, hidden), dtype),
        ids: meta((rows, top), DType::U32),
        weights: meta((rows, top), DType::F32),
        combined: meta((rows, hidden), dtype),
        live: meta(1, DType::U32),
        source_only: false,
    }
}

/// A rank `rank` of a tensor split of `ranks` ranks: its share of every head, of the vocabulary
/// and of every expert's width.
fn tensor_rank(ranks: u32, rank: u32) -> TextSplit {
    TextSplit {
        tensor: Split::new(ranks, rank).expect("a rank of the split"),
        ..TextSplit::WHOLE
    }
}

/// A rank of a tensor split whose ranks each hold whole experts of their window
/// (`moe_config.expert_parallel` over one group's tensor ranks).
fn tensor_experts_rank(ranks: u32, rank: u32) -> TextSplit {
    TextSplit {
        tensor_experts: true,
        ..tensor_rank(ranks, rank)
    }
}

/// A stage `rank` of a pipeline of `ranks` stages: its share of the decoder layers, in order.
fn pipeline_rank(ranks: u32, rank: u32) -> TextSplit {
    TextSplit {
        pipeline: Split::new(ranks, rank).expect("a stage of the pipeline"),
        ..TextSplit::WHOLE
    }
}

/// A rank of an expert group of `ranks` one-rank schedulers (`data_parallel_size` with
/// `moe_config.expert_parallel`): its window of the experts, the whole of everything else.
fn expert_rank(ranks: u32, rank: u32) -> TextSplit {
    TextSplit {
        experts: Split::new(ranks, rank).expect("a rank of the expert group"),
        ..TextSplit::WHOLE
    }
}

/// A member `rank` of a sequence split of `ranks` members (Ulysses) whose attention gathers
/// every member's rows: its share of a batch's rows, its share of the heads of every row.
fn sequence_gather_rank(ranks: u32, rank: u32) -> TextSplit {
    TextSplit {
        sequence: nn::family::SequenceSplit {
            split: Split::new(ranks, rank).expect("a member of the split"),
            projection: nn::family::Projection::Gather,
        },
        ..TextSplit::WHOLE
    }
}

/// [`sequence_gather_rank`] for an attention that exchanges its members' projections.
fn sequence_exchange_rank(ranks: u32, rank: u32) -> TextSplit {
    TextSplit {
        sequence: nn::family::SequenceSplit {
            split: Split::new(ranks, rank).expect("a member of the split"),
            projection: nn::family::Projection::Exchange,
        },
        ..TextSplit::WHOLE
    }
}

/// A parallel shape by name: the split of each of its ranks, and the ranks.
type Shape = (&'static str, fn(u32, u32) -> TextSplit, u32);

/// The parallel shapes a routed model is served in, by name, with the ranks of each.
const SPLITS: &[Shape] = &[
    ("tensor split of 2", tensor_rank, 2),
    ("tensor split of 4", tensor_rank, 4),
    (
        "tensor split of 2 holding whole experts",
        tensor_experts_rank,
        2,
    ),
    (
        "tensor split of 4 holding whole experts",
        tensor_experts_rank,
        4,
    ),
    ("expert group of 2", expert_rank, 2),
    ("expert group of 4", expert_rank, 4),
    ("pipeline of 2", pipeline_rank, 2),
    ("pipeline of 4", pipeline_rank, 4),
    (
        "sequence split of 2 gathering rows",
        sequence_gather_rank,
        2,
    ),
    (
        "sequence split of 4 gathering rows",
        sequence_gather_rank,
        4,
    ),
    (
        "sequence split of 2 exchanging projections",
        sequence_exchange_rank,
        2,
    ),
    (
        "sequence split of 4 exchanging projections",
        sequence_exchange_rank,
        4,
    ),
];

/// Every rank of every split of Qwen3-30B-A3B profiles through the Qwen3 package.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3-30B-A3B and builds a package for wasm32"]
fn the_qwen3_package_profiles_every_rank_of_every_split() {
    assert_splits_profile(QWEN3_30B_A3B, "qwen3", SPLITS, &[]);
}

/// Every rank of every split of Qwen3.6-35B-A3B profiles through the Qwen3.6 package: the tensor
/// splits of 2 and 4 (its two key/value heads replicated at 4), with whole experts or split ones;
/// it refuses the pipeline that does not divide its 40 layers evenly by kind, and every sequence
/// split.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_qwen36_package_profiles_every_rank_of_every_split() {
    let refused = [&["pipeline of 4"][..], &SEQUENCE_SPLITS[..]].concat();
    assert_splits_profile(QWEN3_6_35B_A3B, "qwen36", SPLITS, &refused);
}

/// Every rank of every split of Qwen3.8 Flash Next profiles through its package: the tensor
/// splits of 2 and 4 (key/value heads replicated at 4), the tensor group holding whole experts
/// and the expert group exchanging its routes; its pipeline and sequence splits are refused.
#[test]
#[ignore = "reads the Hugging Face release RadixArk/Qwen3.8-Flash-Next-NVFP4 and builds a package \
            for wasm32"]
fn the_qwen4_exp_package_profiles_every_rank_of_every_split() {
    let refused = [
        &["pipeline of 2", "pipeline of 4"][..],
        &SEQUENCE_SPLITS[..],
    ]
    .concat();
    assert_splits_profile(QWEN3_8_FLASH_NEXT_NVFP4, "qwen4-exp", SPLITS, &refused);
}

/// The base's built-in model packages serve every causal family a deployment names without a
/// model package of its own: each release's whole model profiles through the package the base
/// links natively.
#[test]
#[ignore = "reads the Hugging Face releases of every built-in model package"]
fn the_built_in_packages_profile_every_causal_family() {
    let releases = [
        QWEN3_32B,
        QWEN3_30B_A3B,
        QWEN3_30B_A3B_NVFP4,
        QWEN3_6_35B_A3B,
        QWEN3_8_FLASH_NEXT_NVFP4,
    ];
    for release in releases {
        let model = model(release, None, &TextSplit::WHOLE);
        assert_rank_profiles(&format!("{release}, built in"), &model, &[], None);
    }
}

/// The Qwen3 package profiles Qwen3-30B-A3B, every layer routed over 128 experts, and the dense
/// Qwen3-32B on one rank.
#[test]
#[ignore = "reads the Hugging Face releases Qwen/Qwen3-30B-A3B and Qwen/Qwen3-32B and builds a \
            package for wasm32"]
fn the_qwen3_package_profiles_routed_and_dense_qwen3() {
    let routed = model(QWEN3_30B_A3B, Some("qwen3"), &TextSplit::WHOLE);
    assert!(routed.experts().is_some());
    assert_eq!(routed.expert_layers().len(), 48);
    assert_rank_profiles("Qwen3-30B-A3B", &routed, &[], None);

    let dense = model(QWEN3_32B, Some("qwen3"), &TextSplit::WHOLE);
    assert!(dense.experts().is_none() && dense.expert_layers().is_empty());
    assert_rank_profiles("Qwen3-32B", &dense, &[], None);
}

/// The Qwen3 package profiles Qwen3-30B-A3B in NVFP4: its encoded projections and expert stacks
/// read as the export stores them.
#[test]
#[ignore = "reads the Hugging Face release nvidia/Qwen3-30B-A3B-NVFP4 and builds a package for \
            wasm32"]
fn the_qwen3_package_profiles_an_nvfp4_export() {
    let model = model(QWEN3_30B_A3B_NVFP4, Some("qwen3"), &TextSplit::WHOLE);
    assert!(model.experts().is_some());
    assert_rank_profiles("Qwen3-30B-A3B-NVFP4", &model, &[], None);
}

/// The Qwen3.6 package profiles on one rank: its contexts are the attention layers' keys and
/// values and the gated delta layers' state.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_qwen36_package_profiles_its_buckets() {
    let model = model(QWEN3_6_35B_A3B, Some("qwen36"), &TextSplit::WHOLE);
    assert_eq!(
        context::pages(&model.contexts()).map(|(layers, ..)| layers),
        Some(10)
    );
    assert!(!state_layers(&model.contexts()).is_empty());
    assert_rank_profiles("Qwen3.6-35B-A3B", &model, &[], None);
}

/// The Qwen3.6 package profiles the NVFP4 export on one rank: its weight-only experts are read
/// as the export stores them, one module an expert, and multiplied by the products that decode
/// them.
#[test]
#[ignore = "reads the Hugging Face release nvidia/Qwen3.6-35B-A3B-NVFP4 and builds a package for \
            wasm32"]
fn the_qwen36_package_profiles_a_weight_only_export() {
    let model = model(QWEN3_6_35B_A3B_NVFP4, Some("qwen36"), &TextSplit::WHOLE);
    assert!(model.experts().is_some());
    assert_rank_profiles("Qwen3.6-35B-A3B-NVFP4", &model, &[], None);
}

/// The Qwen3.6 package with the `chunked-gated-delta` kernel package profiles on one rank: its
/// prompt steps' gated delta rule is the package's kernel, which reads the layers' state through
/// the context's field.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_chunked_gated_delta_package_profiles_qwen36() {
    let model = model(
        QWEN3_6_35B_A3B,
        Some("qwen36-chunked-delta"),
        &TextSplit::WHOLE,
    );
    assert_rank_profiles("Qwen3.6-35B-A3B chunked", &model, &[], None);
}

/// The Qwen3.6 package with the `f16-weights` representation profiles on one rank: its weights
/// are loaded as FP16, and its activations follow them.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_f16_weights_package_profiles_qwen36() {
    let model = model(QWEN3_6_35B_A3B, Some("qwen36-f16"), &TextSplit::WHOLE);
    assert_eq!(model.dtype(), DType::F16);
    assert_rank_profiles("Qwen3.6-35B-A3B f16", &model, &[], None);
}

/// The Qwen3.8 Flash Next package profiles on one rank: its contexts hold the attention layers'
/// keys and values with their index keys, and an overwritten state of the gated delta layers,
/// the indexer's ring and the PLE convolution's window; its forward reads the ids before each
/// entry. Each rank of an expert group of two exchanges its routed tokens' hidden states, one
/// row of the hidden width a token, although its forward returns the hyper-connected streams.
#[test]
#[ignore = "reads the Hugging Face release RadixArk/Qwen3.8-Flash-Next-NVFP4 and builds a package \
            for wasm32"]
fn the_qwen4_exp_package_profiles_its_buckets() {
    let model = model(
        QWEN3_8_FLASH_NEXT_NVFP4,
        Some("qwen4-exp"),
        &TextSplit::WHOLE,
    );
    assert!(context::pages(&model.contexts()).is_some_and(|(.., keys)| keys.is_some()));
    assert!(model.token_history().is_some());
    assert_rank_profiles("Qwen3.8 Flash Next", &model, &[], None);

    for rank in 0..2 {
        let split = expert_rank(2, rank);
        let ranked = self::model(QWEN3_8_FLASH_NEXT_NVFP4, Some("qwen4-exp"), &split);
        assert_rank_profiles(
            &format!("Qwen3.8 Flash Next, expert rank {rank} of 2"),
            &ranked,
            &[split.experts],
            Some(2),
        );
    }
}

/// A rank that serves the vision tower beside the whole model.
const WITH_VISION: TextSplit = TextSplit {
    vision: true,
    ..TextSplit::WHOLE
};

/// The Qwen3.6 package's vision tower encodes a 28 x 42 patch grid of 294 rows into its content
/// fields (`features`, `coordinates`): the same kernels on every run.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_qwen36_package_encodes_an_image() {
    let package = model(QWEN3_6_35B_A3B, Some("qwen36"), &WITH_VISION);
    assert!(package.content_context().is_some());

    let (t, h, w) = (1usize, 28usize, 42usize);
    let rows = (h / 2) * (w / 2);
    let tubelet = 3 * 2 * 16 * 16;
    let elem = package.dtype().size_in_bytes().expect("activation width");
    let mut payload_bytes = vec![0u8; 12 + t * h * w * tubelet * elem];
    payload_bytes[0..4].copy_from_slice(&(t as u32).to_le_bytes());
    payload_bytes[4..8].copy_from_slice(&(h as u32).to_le_bytes());
    payload_bytes[8..12].copy_from_slice(&(w as u32).to_le_bytes());
    let payload = Tensor::from_slice(&payload_bytes, payload_bytes.len(), &tensor::Device::Cpu)
        .expect("host payload");

    profiled("an image of 28x42 patches", || {
        let (encoded, recording) = record(&[], || {
            let features = meta((rows, package.hidden() as usize), package.dtype());
            let coords = meta((rows, 3), DType::I32);
            package.encode_content(
                &payload,
                &[
                    ("features".to_owned(), features),
                    ("coordinates".to_owned(), coords),
                ],
            )
        });
        encoded.unwrap_or_else(|error| panic!("the image's rows: {error}"));
        recording.launches
    });
}

/// A prefill whose tokens hold an image's rows: the package places the rows the runner lends it
/// and turns each token by its M-RoPE coordinates.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_qwen36_package_prefills_image_rows() {
    let package = model(QWEN3_6_35B_A3B, Some("qwen36"), &WITH_VISION);

    let (rows, tokens) = (2_usize, 512_usize);
    let row_pages = (tokens / rows).div_ceil(PAGE_TOKENS as usize);
    let hidden = package.hidden() as usize;
    let images = |batch: nn::TokenBatch| nn::TokenBatch {
        content: Some(ContentBatch {
            fields: vec![
                ("features".to_owned(), meta((tokens, hidden), package.dtype())),
                ("coordinates".to_owned(), meta((tokens, 3), DType::I32)),
            ],
            marks: meta((tokens, 1), DType::U8),
        }),
        ..batch
    };
    let batch = images(batch(false, rows, tokens, row_pages));

    profiled(
        "a prefill of 2 rows of 256 tokens holding image rows",
        || {
            let launches = step(&package, &batch, &[], |stated, ids, pages, state| {
                let sampling = meta((rows, 4), DType::F32);
                package
                    .step(
                        "forward",
                        stated,
                        (ids, &stated.logits_rows, &sampling),
                        (pages, state, None),
                        None,
                    )
                    .map(drop)
            });
            model_launches("the package", launches)
        },
    );
}

/// The drafts a speculating deployment of the drafter test verifies a step.
const DRAFTS: u32 = 3;

/// The Qwen3.6 package with MTP drafts profiles its embedded MTP drafter inside the unified
/// forward step over both its main attention context and its secondary `mtp` context.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_qwen36_mtp_package_drafts() {
    let split = TextSplit {
        drafter: true,
        draft_tokens: DRAFTS,
        ..TextSplit::WHOLE
    };
    let package = model(QWEN3_6_35B_A3B, Some("qwen36"), &split);
    assert_eq!(context::all_pages(&package.contexts()).len(), 2);
    assert_rank_profiles("Qwen3.6-35B-A3B MTP", &package, &[], None);
}

/// A kernel package's calls name the modules they reach, as the built-in package's do: every
/// `add_rms_norm` call of Qwen3-32B's forward, which `packages/chunked-rms-norm` computes in the
/// deployment `tests/deployments/qwen3-chunked-norm`, is recorded under its path with the key of
/// the module its source compiles to, which is what a generation compiles and loads.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3-32B and builds a package for wasm32"]
fn a_kernel_package_s_calls_name_the_modules_they_reach() {
    let package = model(QWEN3_32B, Some("qwen3-chunked-norm"), &TextSplit::WHOLE);
    let (rows, tokens) = (8, 8);
    let decode = batch(true, rows, tokens, 1);

    let recording = recorded_step(&package, &decode, &[], |stated, ids, pages, state| {
        let sampling = meta((rows, 4), DType::F32);
        package
            .step(
                "forward",
                stated,
                (ids, &stated.logits_rows, &sampling),
                (pages, state, None),
                None,
            )
            .map(drop)
    });

    // 64 layers: one residual-add normalization after each attention, one before every layer
    // but the first, and the final one.
    let norms: Vec<&String> = recording
        .compilations
        .iter()
        .filter(|(operator, _)| *operator == "add_rms_norm")
        .map(|(_, compilation)| compilation)
        .collect();
    assert_eq!(norms.len(), 128, "{:?}", recording.compilations);
    for compilation in norms {
        let words: Vec<&str> = compilation.split(' ').collect();
        assert_eq!(words[0], "add_rms_norm", "{compilation}");
        assert_eq!(words.len(), 2, "one module per call: {compilation}");
        compile::Key::parse(words[1]).unwrap_or_else(|_| panic!("a module key: {compilation}"));
    }
}
