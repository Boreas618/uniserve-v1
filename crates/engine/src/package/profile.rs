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

use nn::family::TextPlacement;
use nn::{DType, ExpertExchange, ImageRows, MetaWeights, Phase, Split, Tensor};
use nn_testing::text::{self, WORKSPACE_BYTES};
use nn_testing::{Launch, PAGE_TOKENS, Release, meta, record};

use crate::memory::cache::{Blocks, CacheLayout, KvCacheConfig, KvCacheMemory};
use crate::memory::context::{self, state_layers};
use crate::runner::model::{StateViews, TextModel};

/// Qwen3.6-35B-A3B in BF16, at the commit the end-to-end cases serve.
const QWEN3_6_35B_A3B: Release = Release {
    repository: "Qwen/Qwen3.6-35B-A3B",
    revision: "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
};

/// Qwen3-30B-A3B in BF16, every layer routed, at the commit the end-to-end cases serve.
const QWEN3_30B_A3B: Release = Release {
    repository: "Qwen/Qwen3-30B-A3B",
    revision: "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
};

/// Qwen3-32B, the dense Qwen3, at the commit the end-to-end cases serve.
const QWEN3_32B: Release = Release {
    repository: "Qwen/Qwen3-32B",
    revision: "9216db5781bf21249d130ec9da846c4624c16137",
};

/// Request slots of the recurrent state's buffers.
const SLOTS: usize = 8;

/// The launch that clears the decode kernel's arrival counters: a fill of the cache's workspace
/// (`nn::functional::zero_arrival_counters_`), the one fill of a step.
const COUNTERS: &str = "fill";

/// Qwen3.8 Flash Next exported by RadixArk, its experts NVFP4, at the commit the end-to-end
/// cases serve.
const QWEN3_8_FLASH_NEXT_NVFP4: Release = Release {
    repository: "RadixArk/Qwen3.8-Flash-Next-NVFP4",
    revision: "7b719225242aacd3dbd3f9407468c2ee9a9d2594",
};

/// The index columns of a meta batch of `rows` rows of `tokens` tokens in all, whose rows may
/// each read `row_pages` pages.
fn batch(phase: Phase, rows: usize, tokens: usize, row_pages: usize) -> nn::TokenBatch {
    batch_reading(phase, rows, tokens, row_pages, None)
}

/// [`batch`] for a model that reads the ids before each entry, `history` of them a row
/// ([`TextModel::token_history`]).
fn batch_reading(
    phase: Phase,
    rows: usize,
    tokens: usize,
    row_pages: usize,
    history: Option<&nn::family::TokenHistory>,
) -> nn::TokenBatch {
    text::batch(
        phase,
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
    )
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
    model: &dyn TextModel,
    batch: &nn::TokenBatch,
    axes: &[Split],
    forward: impl FnOnce(&nn::TokenBatch, &Tensor, &Blocks, Option<&StateViews>) -> nn::Result<()>,
) -> Vec<Launch> {
    recorded_step(model, batch, axes, forward).launches
}

/// One step of `model` over `batch` as [`step`] records it, with everything the recording
/// states.
fn recorded_step(
    model: &dyn TextModel,
    batch: &nn::TokenBatch,
    axes: &[Split],
    forward: impl FnOnce(&nn::TokenBatch, &Tensor, &Blocks, Option<&StateViews>) -> nn::Result<()>,
) -> nn_testing::Recording {
    let (rows, tokens) = (batch.rows(), batch.tokens());
    let row_pages = (batch.max_kv_len / PAGE_TOKENS) as usize;
    let contexts = model.contexts();

    let (stepped, recording) = record(axes, || {
        let pages = context::pages(&contexts).ok_or_else(|| {
            nn::Error::Unsupported("the model declares no context of keys and values".into())
        })?;
        let blocks = meta_blocks(pages, model.dtype(), rows * row_pages, (rows, row_pages));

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
    stepped.unwrap_or_else(|error| panic!("a {:?} step: {error}", batch.phase));
    recording
}

/// `launches` without the clearing of the arrival counters, which it asserts happens once,
/// before the first paged attention. A step of no paged attention (an indexed attention's) is
/// compared whole.
fn model_launches(what: &str, launches: Vec<Launch>) -> Vec<Launch> {
    if !launches
        .iter()
        .any(|(operator, _)| *operator == "paged_attention")
    {
        return launches;
    }
    let cleared: Vec<usize> = launches
        .iter()
        .enumerate()
        .filter(|(_, (operator, _))| *operator == COUNTERS)
        .map(|(index, _)| index)
        .collect();
    let attended = launches
        .iter()
        .position(|(operator, _)| *operator == "paged_attention");
    assert!(
        matches!((cleared.as_slice(), attended), ([clear], Some(first)) if *clear < first),
        "{what} clears the arrival counters at {cleared:?}, its first attention at {attended:?}"
    );

    launches
        .into_iter()
        .filter(|(operator, _)| *operator != COUNTERS)
        .collect()
}

/// A model loaded for a profile run.
type Model = Arc<dyn TextModel>;

/// The model package registered for `release`'s architecture, loaded from its headers through a
/// meta store at the mesh the base derives from `placement`, as a rank loads it: the model the
/// root crate `tests/deployments/<root>` registers, built for wasm32, or for no root the base's
/// built-in package. `family` is the checkpoint's family as request processing serves it.
fn loaded(
    release: Release,
    family: nn::family::Family,
    root: Option<&str>,
    placement: &TextPlacement,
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
        };
        super::module(&deployment).unwrap_or_else(|error| panic!("the package: {error}"))
    });
    let architecture =
        super::architecture(checkpoint.root()).expect("the checkpoint's architecture");
    let loader = super::loader(&checkpoint, &store).expect("the checkpoint's declaration");
    super::load(
        module.as_ref(),
        (&architecture, &family.request),
        (
            &checkpoint,
            // An expert group of one-rank schedulers is an expert union.
            super::mesh(
                placement,
                placement.experts.size() > 1 && !placement.tensor_experts,
            ),
            &nn::family::ExpertOrder::new(),
        ),
        &loader,
        &[],
    )
}

/// [`loaded`], which must load.
fn model(
    release: Release,
    family: nn::family::Family,
    root: Option<&str>,
    placement: &TextPlacement,
) -> Model {
    loaded(release, family, root, placement)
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
/// over `exchanged` ranks for a rank of an expert group, and for such a rank the joined step of
/// a step with no tokens of its own (every routed layer's exchange).
fn assert_rank_profiles(what: &str, model: &dyn TextModel, axes: &[Split], exchanged: Option<u32>) {
    let routes = model.experts().map(|shape| {
        (
            model.hidden() as usize,
            shape.top as usize,
            model.dtype(),
            shape.encoded,
        )
    });

    // A selection that chooses a token for each row and launches nothing: the runner's sampler.
    let choose = |logits: &Tensor| Ok(meta(logits.dims()[0], DType::U32));

    for (phase, rows, tokens) in [(Phase::Decode, 8_usize, 8_usize), (Phase::Prefill, 2, 512)] {
        let row_pages = (tokens / rows).div_ceil(PAGE_TOKENS as usize).max(2);
        let history = model.token_history();
        let batch = batch_reading(phase, rows, tokens, row_pages, history.as_ref());
        let lent = exchanged.map(|ranks| {
            exchange(
                ranks,
                routes.expect("an exchange of routed experts"),
                tokens,
            )
        });

        profiled(
            &format!("{what}: a {phase:?} step of {rows} rows of {tokens} tokens"),
            || {
                let launches = step(model, &batch, axes, |stated, ids, pages, state| {
                    let sampling = meta((rows, 4), DType::F32);
                    let mut select = choose;
                    model
                        .step(
                            stated,
                            (ids, &stated.logits_rows, &sampling),
                            (pages, state, lent.as_ref()),
                            &mut select,
                        )
                        .expect("a package computes its step whole")
                        .map(drop)
                });
                model_launches(what, launches)
            },
        );
    }

    if let Some(ranks) = exchanged {
        let lent = exchange(ranks, routes.expect("routed experts"), 8);
        profiled(&format!("{what}: a joined step"), || {
            let (joined, recording) = record(axes, || model.join_expert_step(&lent));
            joined.unwrap_or_else(|error| panic!("{what}: a joined step: {error}"));
            recording.launches
        });
    }
}

/// A profile run of every rank of each split of `placements` of `release`, the package
/// registered by `root` opened at the mesh the base derives from the rank's place: the shapes
/// named in `refused` are refused at load, every other one profiles on every rank. An expert
/// group's ranks exchange their routes.
fn assert_splits_profile(
    release: Release,
    family: nn::family::Family,
    root: &str,
    placements: &[Shape],
    refused: &[&str],
) {
    for (shape, placed, ranks) in placements {
        for rank in 0..*ranks {
            let placement = placed(*ranks, rank);
            let model = match (
                loaded(release, family.clone(), Some(root), &placement),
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
                placement.tensor,
                placement.pipeline,
                placement.experts,
                placement.sequence.split,
            ]
            .into_iter()
            .filter(|axis| axis.size() > 1)
            .take(1)
            .collect();
            let exchanged = (placement.experts.size() > 1).then_some(placement.experts.size());

            assert_rank_profiles(
                &format!("{release} {shape}, rank {rank} of {ranks}"),
                &*model,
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

/// The rows of an expert group's exchange over `ranks` ranks for a model of `hidden` columns in
/// `dtype` routing `top` experts a token, as execution lends them to a bucket of `tokens` tokens
/// (`runner::causal_lm::experts::Regions::exchange`): each rank may send every token. The
/// exchange of encoded experts runs in one launch, as a rank creates its transport for them.
fn exchange(
    ranks: u32,
    (hidden, top, dtype, encoded): (usize, usize, DType, bool),
    tokens: usize,
) -> ExpertExchange {
    let rank_rows = tokens as u32;
    let rows = ranks as usize * tokens;

    ExpertExchange {
        ranks,
        attention: 0,
        rank_rows,
        step_rows: rank_rows,
        multiprocessors: 148,
        states: meta((rows, hidden), dtype),
        ids: meta((rows, top), DType::U32),
        weights: meta((rows, top), DType::F32),
        combined: meta((rows, hidden), dtype),
        live: meta(1, DType::U32),
        packed: meta((tokens, hidden / 2), DType::U8),
        packed_scales: meta((tokens, hidden / 16), DType::F8E4M3),
        fused: encoded,
        source_only: false,
    }
}

/// A rank `rank` of a tensor split of `ranks` ranks: its share of every head, of the vocabulary
/// and of every expert's width.
fn tensor_rank(ranks: u32, rank: u32) -> TextPlacement {
    TextPlacement {
        tensor: Split::new(ranks, rank).expect("a rank of the split"),
        ..TextPlacement::WHOLE
    }
}

/// A rank of a tensor split whose ranks each hold whole experts of their window
/// (`moe_config.expert_parallel` over one group's tensor ranks).
fn tensor_experts_rank(ranks: u32, rank: u32) -> TextPlacement {
    TextPlacement {
        tensor_experts: true,
        ..tensor_rank(ranks, rank)
    }
}

/// A stage `rank` of a pipeline of `ranks` stages: its share of the decoder layers, in order.
fn pipeline_rank(ranks: u32, rank: u32) -> TextPlacement {
    TextPlacement {
        pipeline: Split::new(ranks, rank).expect("a stage of the pipeline"),
        ..TextPlacement::WHOLE
    }
}

/// A rank of an expert group of `ranks` one-rank schedulers (`data_parallel_size` with
/// `moe_config.expert_parallel`): its window of the experts, the whole of everything else.
fn expert_rank(ranks: u32, rank: u32) -> TextPlacement {
    TextPlacement {
        experts: Split::new(ranks, rank).expect("a rank of the expert group"),
        ..TextPlacement::WHOLE
    }
}

/// A member `rank` of a sequence split of `ranks` members (Ulysses) whose attention gathers
/// every member's rows: its share of a batch's rows, its share of the heads of every row.
fn sequence_gather_rank(ranks: u32, rank: u32) -> TextPlacement {
    TextPlacement {
        sequence: nn::family::SequenceSplit {
            split: Split::new(ranks, rank).expect("a member of the split"),
            projection: nn::family::Projection::Gather,
        },
        ..TextPlacement::WHOLE
    }
}

/// [`sequence_gather_rank`] for an attention that exchanges its members' projections.
fn sequence_exchange_rank(ranks: u32, rank: u32) -> TextPlacement {
    TextPlacement {
        sequence: nn::family::SequenceSplit {
            split: Split::new(ranks, rank).expect("a member of the split"),
            projection: nn::family::Projection::Exchange,
        },
        ..TextPlacement::WHOLE
    }
}

/// A parallel shape by name: the placement of each of its ranks, and the ranks.
type Shape = (&'static str, fn(u32, u32) -> TextPlacement, u32);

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
    assert_splits_profile(
        QWEN3_30B_A3B,
        models::qwen3::family::FAMILY,
        "qwen3",
        SPLITS,
        &[],
    );
}

/// Every rank of every split of Qwen3.6-35B-A3B profiles through the Qwen3.6 package: the tensor
/// splits of 2 and 4 (its two key/value heads replicated at 4), with whole experts or split ones;
/// it refuses the pipeline that does not divide its 40 layers evenly by kind, and every sequence
/// split.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_qwen36_package_profiles_every_rank_of_every_split() {
    let refused = [&["pipeline of 4"][..], &SEQUENCE_SPLITS[..]].concat();
    assert_splits_profile(
        QWEN3_6_35B_A3B,
        models::qwen3::family::HYBRID_FAMILY,
        "qwen36",
        SPLITS,
        &refused,
    );
}

/// Every rank of every split of Qwen3.8 Flash Next profiles through its package: the tensor
/// splits of 2 and 4 (key/value heads replicated at 4), the tensor group holding whole experts
/// and the expert group exchanging its NVFP4 experts' routes in one launch; its pipeline and
/// sequence splits are refused.
#[test]
#[ignore = "reads the Hugging Face release RadixArk/Qwen3.8-Flash-Next-NVFP4 and builds a package \
            for wasm32"]
fn the_qwen4_exp_package_profiles_every_rank_of_every_split() {
    let refused = [
        &["pipeline of 2", "pipeline of 4"][..],
        &SEQUENCE_SPLITS[..],
    ]
    .concat();
    assert_splits_profile(
        QWEN3_8_FLASH_NEXT_NVFP4,
        models::qwen3::family::QWEN4_EXP_FAMILY,
        "qwen4-exp",
        SPLITS,
        &refused,
    );
}

/// The base's built-in model packages serve every causal family a deployment names without a
/// model package of its own: each release's whole model profiles through the package the base
/// links natively.
#[test]
#[ignore = "reads the Hugging Face releases of every built-in model package"]
fn the_built_in_packages_profile_every_causal_family() {
    let releases = [
        (QWEN3_32B, models::qwen3::family::FAMILY),
        (QWEN3_30B_A3B, models::qwen3::family::FAMILY),
        (QWEN3_30B_A3B_NVFP4, models::qwen3::family::FAMILY),
        (QWEN3_6_35B_A3B, models::qwen3::family::HYBRID_FAMILY),
        (
            QWEN3_8_FLASH_NEXT_NVFP4,
            models::qwen3::family::QWEN4_EXP_FAMILY,
        ),
    ];
    for (release, family) in releases {
        let model = model(release, family, None, &TextPlacement::WHOLE);
        assert_rank_profiles(&format!("{release}, built in"), &*model, &[], None);
    }
}

/// The Qwen3 package profiles Qwen3-30B-A3B, every layer routed over 128 experts, and the dense
/// Qwen3-32B on one rank.
#[test]
#[ignore = "reads the Hugging Face releases Qwen/Qwen3-30B-A3B and Qwen/Qwen3-32B and builds a \
            package for wasm32"]
fn the_qwen3_package_profiles_routed_and_dense_qwen3() {
    let routed = model(
        QWEN3_30B_A3B,
        models::qwen3::family::FAMILY,
        Some("qwen3"),
        &TextPlacement::WHOLE,
    );
    assert!(routed.experts().is_some());
    assert_eq!(routed.expert_layers().len(), 48);
    assert_rank_profiles("Qwen3-30B-A3B", &*routed, &[], None);

    let dense = model(
        QWEN3_32B,
        models::qwen3::family::FAMILY,
        Some("qwen3"),
        &TextPlacement::WHOLE,
    );
    assert!(dense.experts().is_none() && dense.expert_layers().is_empty());
    assert_rank_profiles("Qwen3-32B", &*dense, &[], None);
}

/// Qwen3-30B-A3B exported in NVFP4 by NVIDIA, its attention and its experts packed.
const QWEN3_30B_A3B_NVFP4: Release = Release {
    repository: "nvidia/Qwen3-30B-A3B-NVFP4",
    revision: "2538ded2a4edb247b4d2b4a8ba24e44bd4c017c3",
};

/// The Qwen3 package profiles Qwen3-30B-A3B in NVFP4: its encoded projections and expert stacks
/// read as the export stores them.
#[test]
#[ignore = "reads the Hugging Face release nvidia/Qwen3-30B-A3B-NVFP4 and builds a package for \
            wasm32"]
fn the_qwen3_package_profiles_an_nvfp4_export() {
    let model = model(
        QWEN3_30B_A3B_NVFP4,
        models::qwen3::family::FAMILY,
        Some("qwen3"),
        &TextPlacement::WHOLE,
    );
    assert!(model.experts().is_some_and(|experts| experts.encoded));
    assert_rank_profiles("Qwen3-30B-A3B-NVFP4", &*model, &[], None);
}

/// The Qwen3.6 package profiles on one rank: its contexts are the attention layers' keys and
/// values and the gated delta layers' state.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_qwen36_package_profiles_its_buckets() {
    let model = model(
        QWEN3_6_35B_A3B,
        models::qwen3::family::HYBRID_FAMILY,
        Some("qwen36"),
        &TextPlacement::WHOLE,
    );
    assert_eq!(
        context::pages(&model.contexts()).map(|(layers, ..)| layers),
        Some(10)
    );
    assert!(!state_layers(&model.contexts()).is_empty());
    assert_rank_profiles("Qwen3.6-35B-A3B", &*model, &[], None);
}

/// Qwen3.6-35B-A3B exported by NVIDIA in ModelOpt's mixed precision: its attention and gated
/// delta projections per-tensor FP8, its experts, shared experts and head weight-only NVFP4
/// (`W4A16_NVFP4`), each expert one module.
const QWEN3_6_35B_A3B_NVFP4: Release = Release {
    repository: "nvidia/Qwen3.6-35B-A3B-NVFP4",
    revision: "1355db6a052410cfd62085d94b58866fd0f2c3c5",
};

/// The Qwen3.6 package profiles the NVFP4 export on one rank: its weight-only experts are read
/// as the export stores them, one module an expert, and multiplied by the products that decode
/// them, whose expert group exchanges unencoded rows.
#[test]
#[ignore = "reads the Hugging Face release nvidia/Qwen3.6-35B-A3B-NVFP4 and builds a package for \
            wasm32"]
fn the_qwen36_package_profiles_a_weight_only_export() {
    let model = model(
        QWEN3_6_35B_A3B_NVFP4,
        models::qwen3::family::HYBRID_FAMILY,
        Some("qwen36"),
        &TextPlacement::WHOLE,
    );
    assert!(model.experts().is_some_and(|experts| !experts.encoded));
    assert_rank_profiles("Qwen3.6-35B-A3B-NVFP4", &*model, &[], None);
}

/// The Qwen3.6 package with the `chunked-gated-delta` kernel package profiles on one rank: its
/// prompt steps' gated delta rule is the package's kernel, which reads the layers' state through
/// the context's field.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_chunked_gated_delta_package_profiles_qwen36() {
    let model = model(
        QWEN3_6_35B_A3B,
        models::qwen3::family::HYBRID_FAMILY,
        Some("qwen36-chunked-delta"),
        &TextPlacement::WHOLE,
    );
    assert_rank_profiles("Qwen3.6-35B-A3B chunked", &*model, &[], None);
}

/// The Qwen3.6 package with the `f16-weights` representation profiles on one rank: its weights
/// are loaded as FP16, and its activations follow them.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_f16_weights_package_profiles_qwen36() {
    let model = model(
        QWEN3_6_35B_A3B,
        models::qwen3::family::HYBRID_FAMILY,
        Some("qwen36-f16"),
        &TextPlacement::WHOLE,
    );
    assert_eq!(model.dtype(), DType::F16);
    assert_rank_profiles("Qwen3.6-35B-A3B f16", &*model, &[], None);
}

/// The Qwen3.8 Flash Next package profiles on one rank: its contexts hold the attention layers'
/// keys and values with their index keys, and an overwritten state of the gated delta layers,
/// the indexer's ring and the PLE convolution's window; its forward reads the ids before each
/// entry.
#[test]
#[ignore = "reads the Hugging Face release RadixArk/Qwen3.8-Flash-Next-NVFP4 and builds a package \
            for wasm32"]
fn the_qwen4_exp_package_profiles_its_buckets() {
    let model = model(
        QWEN3_8_FLASH_NEXT_NVFP4,
        models::qwen3::family::QWEN4_EXP_FAMILY,
        Some("qwen4-exp"),
        &TextPlacement::WHOLE,
    );
    assert!(context::pages(&model.contexts()).is_some_and(|(.., keys)| keys.is_some()));
    assert!(model.token_history().is_some());
    assert_rank_profiles("Qwen3.8 Flash Next", &*model, &[], None);
}

/// A rank that serves the vision tower beside the whole model.
const WITH_VISION: TextPlacement = TextPlacement {
    vision: true,
    ..TextPlacement::WHOLE
};

/// The Qwen3.6 package's vision tower sizes an image of 448 x 672 pixels to a 28 x 42 patch grid
/// of 294 rows at three M-RoPE axes, and encodes it: the same kernels on every run.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_qwen36_package_encodes_an_image() {
    let package = model(
        QWEN3_6_35B_A3B,
        models::qwen3::family::HYBRID_FAMILY,
        Some("qwen36"),
        &WITH_VISION,
    );
    let encoder = package.images().expect("the package's images");

    let grid = encoder.image_grid(448, 672).expect("an image's grid");
    assert_eq!(grid, [1, 28, 42]);
    let rows = encoder.image_rows(grid).expect("whole merge blocks");
    assert_eq!(rows, 294);
    assert_eq!(encoder.position_axes(), 3);
    assert!(encoder.max_image_rows() >= rows);

    profiled("an image of 28x42 patches", || {
        let (encoded, recording) = record(&[], || {
            let format = encoder.patch_format();
            let pixels = meta((28 * 42, format.width() as usize), format.dtype);
            let features = meta((rows as usize, package.hidden() as usize), package.dtype());
            package.encode_image(grid, &pixels, &features)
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
    let package = model(
        QWEN3_6_35B_A3B,
        models::qwen3::family::HYBRID_FAMILY,
        Some("qwen36"),
        &WITH_VISION,
    );

    let (rows, tokens) = (2_usize, 512_usize);
    let row_pages = (tokens / rows).div_ceil(PAGE_TOKENS as usize);
    let hidden = package.hidden() as usize;
    let images = |batch: nn::TokenBatch| nn::TokenBatch {
        rope_positions: Some(meta((3, tokens), DType::I32)),
        image_rows: Some(ImageRows {
            features: meta((tokens, hidden), package.dtype()),
            marks: meta((tokens, 1), DType::U8),
        }),
        ..batch
    };
    let batch = images(batch(Phase::Prefill, rows, tokens, row_pages));
    let choose = |logits: &Tensor| Ok(meta(logits.dims()[0], DType::U32));

    profiled(
        "a prefill of 2 rows of 256 tokens holding image rows",
        || {
            let launches = step(&*package, &batch, &[], |stated, ids, pages, state| {
                let sampling = meta((rows, 4), DType::F32);
                let mut select = choose;
                package
                    .step(
                        stated,
                        (ids, &stated.logits_rows, &sampling),
                        (pages, state, None),
                        &mut select,
                    )
                    .expect("a package computes its step whole")
                    .map(drop)
            });
            model_launches("the package", launches)
        },
    );
}

/// The drafts a speculating deployment of the drafter test verifies a step.
const DRAFTS: u32 = 3;

/// One draft step over `batch`, recorded: its context is meta blocks of the drafter's appended
/// context `pages` in `dtype`, and `draft` computes the step over the batch's ids and the rows it
/// continues from.
fn draft_step(
    (pages, dtype): (context::KeyValues, DType),
    hidden: usize,
    batch: &nn::TokenBatch,
    draft: impl FnOnce(&Tensor, &Tensor, &Blocks) -> nn::Result<()>,
) -> Vec<Launch> {
    let (rows, tokens) = (batch.rows(), batch.tokens());
    let row_pages = (batch.max_kv_len / PAGE_TOKENS) as usize;

    let (drafted, recording) = record(&[], || {
        let cache = meta_blocks(pages, dtype, rows * row_pages, (rows, row_pages));
        draft(
            &meta(tokens, DType::U32),
            &meta((tokens, hidden), dtype),
            &cache,
        )
    });
    drafted.unwrap_or_else(|error| panic!("a draft of {tokens} entries: {error}"));
    recording.launches
}

/// The drafter package's draft function profiles over the rows it continues from, with the
/// model's embedding and head; its contexts hold the drafter's own keys and values and no
/// recurrent state.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_qwen36_mtp_package_drafts() {
    let placement = TextPlacement {
        drafter: true,
        draft_tokens: DRAFTS,
        ..TextPlacement::WHOLE
    };
    let package = model(
        QWEN3_6_35B_A3B,
        models::qwen3::family::HYBRID_FAMILY,
        Some("qwen36-mtp"),
        &placement,
    );
    let drafter = package.drafter().expect("the package's drafter");

    let hidden = package.hidden() as usize;
    let pages = context::draft_pages(&package.contexts()).expect("the drafter's context");
    let shape = (pages, package.dtype());
    for (rows, tokens) in [(8_usize, 8_usize), (2, 512)] {
        let row_pages = (tokens / rows).div_ceil(PAGE_TOKENS as usize);
        let batch = batch(Phase::Prefill, rows, tokens, row_pages);

        profiled(
            &format!("a draft of {rows} rows of {tokens} entries"),
            || {
                let launches = draft_step(shape, hidden, &batch, |ids, rows_from, cache| {
                    let mut argmax = |logits: &Tensor| nn::functional::argmax(logits);
                    drafter
                        .step(
                            &batch,
                            (ids, rows_from, &batch.logits_rows),
                            cache,
                            &mut argmax,
                        )
                        .expect("a package drafts whole")
                        .map(drop)
                });
                model_launches("the package's drafter", launches)
            },
        );
    }
}

/// A kernel package's calls name the modules they reach, as the built-in package's do: every
/// `add_rms_norm` call of Qwen3-32B's forward, which `packages/chunked-rms-norm` computes in the
/// deployment `tests/deployments/qwen3-chunked-norm`, is recorded under its path with the key of
/// the module its source compiles to, which is what a generation compiles and loads.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3-32B and builds a package for wasm32"]
fn a_kernel_package_s_calls_name_the_modules_they_reach() {
    let package = model(
        QWEN3_32B,
        models::qwen3::family::FAMILY,
        Some("qwen3-chunked-norm"),
        &TextPlacement::WHOLE,
    );
    let (rows, tokens) = (8, 8);
    let decode = batch(Phase::Decode, rows, tokens, 1);
    let choose = |logits: &Tensor| Ok(meta(logits.dims()[0], DType::U32));

    let recording = recorded_step(&*package, &decode, &[], |stated, ids, pages, state| {
        let sampling = meta((rows, 4), DType::F32);
        let mut select = choose;
        package
            .step(
                stated,
                (ids, &stated.logits_rows, &sampling),
                (pages, state, None),
                &mut select,
            )
            .expect("a package computes its step whole")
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

/// The eight-step FastH3 student (a DMD ladder of eight steps), which the MiniMax-H3 package
/// serves.
const FASTH3_8_STEP: Release = Release {
    repository: "FastVideo/FastVideo-FastH3-8-Step-V2",
    revision: "3da2ddfe1954d9cda4c05b643dc0f26007a655c5",
};

/// A video scheduler's model: the MiniMax-H3 package, opened over the pipeline the family the
/// engine makes of the package composes from `release`'s sources, as a video deployment's
/// scheduler opens it (`package::Next`), names a request's functions in turn with their calls,
/// `steps` denoising steps among them, until it ends the request.
fn video_functions(release: Release, steps: u32) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/deployments/minimax-h3");
    let deployment = proto::config::Package {
        directory: root.to_string_lossy().into_owned(),
        digest: String::new(),
    };
    let source = release.snapshot();
    let family = super::pipeline::family(&deployment, &source)
        .unwrap_or_else(|error| panic!("{release}: {error}"))
        .expect("the package registers the pipeline's model");
    let nn::family::Model::Video(video) = family.model else {
        panic!("{release} is no video pipeline");
    };
    let (checkpoint, _) = video
        .open(&release.sources(), &Default::default())
        .unwrap_or_else(|error| panic!("{release}: {error}"));
    let module = super::module(&deployment).unwrap_or_else(|error| panic!("the package: {error}"));
    let mut next = super::Next::open(Some(&module), Arc::new(checkpoint))
        .unwrap_or_else(|error| panic!("{release}: {error}"))
        .expect("the package registers the pipeline's model");

    // A timeline of three media units, each function's calls counted given in turn.
    let mut given: Vec<(String, u32)> = Vec::new();
    let mut named = Vec::new();
    while let Some(call) = {
        let computed: Vec<String> = given
            .iter()
            .map(|(function, calls)| format!("{function}:{calls}"))
            .collect();
        let waiting = super::Waiting {
            extra: std::collections::HashMap::from([
                ("computed".to_owned(), computed.join(",")),
                ("video_units".to_owned(), "3".to_owned()),
            ]),
            ..super::Waiting::default()
        };
        next.next(waiting).unwrap()
    } {
        assert!(named.len() < 8, "{release}: functions past {named:?}");
        named.push((call.name().to_owned(), call.tokens()));
        given.push((call.name().to_owned(), call.tokens()));
    }

    let expected = [
        ("encode", 1),
        ("condition", 1),
        ("denoise", steps),
        ("decode_audio", 1),
        ("decode_video", 3),
    ];
    let expected: Vec<(String, u32)> = expected
        .iter()
        .map(|(function, calls)| ((*function).to_owned(), *calls))
        .collect();
    assert_eq!(named, expected, "{release}");
}

#[test]
#[ignore = "reads the releases and builds tests/deployments/minimax-h3"]
fn the_minimax_h3_package_names_a_video_request_s_functions() {
    video_functions(FASTH3_8_STEP, 8);
}
