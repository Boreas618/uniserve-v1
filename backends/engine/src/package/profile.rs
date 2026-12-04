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
use nn_testing::text;
use nn_testing::{Launch, PAGE_TOKENS, Release, meta, record};
use testkit::assets::{
    QWEN3_6_35B_A3B, QWEN3_6_35B_A3B_NVFP4, QWEN3_8_FLASH_NEXT_NVFP4, QWEN3_30B_A3B,
    QWEN3_30B_A3B_NVFP4, QWEN3_32B,
};

use crate::memory::context::{self, ContextLayout};
use crate::memory::pool::{Blocks, StepCounts, View, meta_arena};

/// Multiprocessor count of the meta profile fixture's virtual device.
const PROFILE_MULTIPROCESSORS: u32 = 148;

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
    // the input after them embeds, and each token's row of the draft distributions.
    record(&[], || {
        let batch = text::batch(
            decode,
            [
                meta(tokens, DType::I32),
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
            // Each token's row of the draft distributions; the meta profile's deployment keeps
            // none (`Acceptance::default`), so no table is lent.
            draft_rows: Some(meta(tokens, DType::I32)),
            ..batch
        })
    })
    .0
    .expect("meta batch")
}

/// One step of `model` over `batch`, recorded at the rank's place `axes` in its group: its
/// contexts are meta blocks and buffers laid out as the base derives them from the model's
/// declaration, and `forward` computes the step.
fn step(
    model: &crate::package::PackageModel,
    batch: &nn::TokenBatch,
    axes: &[Split],
    forward: impl FnOnce(&nn::TokenBatch, &Tensor, &[Blocks], Option<&View>) -> nn::Result<()>,
) -> Vec<Launch> {
    recorded_step(model, batch, axes, forward).launches
}

/// One step of `model` over `batch` as [`step`] records it, with everything the recording
/// states.
fn recorded_step(
    model: &crate::package::PackageModel,
    batch: &nn::TokenBatch,
    axes: &[Split],
    forward: impl FnOnce(&nn::TokenBatch, &Tensor, &[Blocks], Option<&View>) -> nn::Result<()>,
) -> nn_testing::Recording {
    let (rows, tokens) = (batch.rows(), batch.tokens());
    let row_pages = (batch.max_kv_len / PAGE_TOKENS) as usize;
    let contexts = model.contexts();

    let (stepped, recording) = record(axes, || {
        // The model's contexts as an arena of `rows` slots lends them, each row on its slot,
        // every token's cache slot in each layer stated, and the batch's state rows its rows.
        let strided = batch.span() > 1;
        // Each row's slot keeps a ring of the step's span: its live block and `span − 1` spares.
        let step = StepCounts {
            pages: if strided {
                (rows * (batch.span() - 1)) as u32
            } else {
                0
            },
        };
        let arena = meta_arena(
            &contexts,
            (PAGE_TOKENS, model.dtype()),
            (rows as u32, row_pages.max(1) as u32),
            step,
        )
        .map_err(|error| nn::Error::Unsupported(error.to_string()))?;
        let rows_of = meta(rows, DType::U32);
        let mut blocks = Vec::new();
        for (class, appended) in arena.layout().appended() {
            let mut lent = arena
                .blocks(class)
                .map_err(|error| nn::Error::Unsupported(error.to_string()))?
                .gathered(&rows_of)?;
            lent.slots = Some(meta((appended.layers as usize, tokens), DType::U32));
            blocks.push(lent);
        }

        let fields = arena.layout().fields.len();
        let stated = match fields {
            0 => batch.clone(),
            _ => text::with_state(
                batch.clone(),
                [
                    meta(rows + 1, DType::U32),
                    meta(rows, DType::U32),
                    meta((fields, rows), DType::I64),
                    meta(rows, DType::U32),
                    meta((fields, rows), DType::I64),
                ],
                strided.then(|| meta((fields, tokens), DType::I64)),
            ),
        };
        let view = arena.view();
        let state = (fields > 0).then_some(&view);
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
fn loaded(release: Release, root: Option<&str>, split: &TextSplit) -> nn::Result<Model> {
    loaded_from(release.checkpoint(), root, split)
}

/// [`loaded`] over `checkpoint`, opened from wherever it lies.
fn loaded_from(
    checkpoint: nn::Checkpoint,
    root: Option<&str>,
    split: &TextSplit,
) -> nn::Result<Model> {
    loaded_accepting(
        checkpoint,
        root,
        split,
        &hlse::progress::Acceptance::default(),
    )
}

/// [`loaded_from`] for a deployment whose verifications accept the drafts as `acceptance` states
/// (`speculative_config.draft_sample_method`, `rejection_sample_method`).
fn loaded_accepting(
    checkpoint: nn::Checkpoint,
    root: Option<&str>,
    split: &TextSplit,
    acceptance: &hlse::progress::Acceptance,
) -> nn::Result<Model> {
    let checkpoint = Arc::new(checkpoint);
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
            super::mesh(split, split.experts.size() > 1 && !split.tensor_experts),
            (&std::collections::BTreeMap::new(), &[]),
            &nn::family::ExpertOrder::new(),
        ),
        &loader,
        &[],
        "safetensors",
        (split.draft_tokens, acceptance),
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
/// over `exchanged` ranks for a rank of an expert group. Returns the most bytes of host values
/// any of the steps moved to the device: what a captured graph of the step copies in before
/// each replay, after a forward under the meta context computed them.
fn assert_rank_profiles(
    what: &str,
    model: &crate::package::PackageModel,
    axes: &[Split],
    exchanged: Option<u32>,
) -> u64 {
    assert_steps_profile(what, model, (axes, exchanged), 0)
}

/// [`assert_rank_profiles`] of a model whose drafter draws `drafts` drafts after each token, each
/// by a draw the step lends beside the token's own (`Batch::draws`, `[2 + drafts, tokens]`).
fn assert_steps_profile(
    what: &str,
    model: &crate::package::PackageModel,
    (axes, exchanged): (&[Split], Option<u32>),
    drafts: usize,
) -> u64 {
    let routes = model.experts().map(|shape| (model.dtype(), shape));
    let mut moved = 0;

    // A step lends no sampling record: the model's `sample` takes each row's largest logit.
    for (decode, rows, tokens) in [(true, 8_usize, 8_usize), (false, 2, 512)] {
        let row_pages = (tokens / rows).div_ceil(PAGE_TOKENS as usize).max(2);
        let history = model.token_history();
        let batch = batch_reading(decode, rows, tokens, row_pages, history.as_ref());
        let batch = match drafts {
            0 => batch,
            _ => record(&[], || {
                Ok(nn::TokenBatch {
                    draws: Some(meta((2 + drafts, tokens), DType::F32)),
                    ..batch.clone()
                })
            })
            .0
            .expect("a step's draws"),
        };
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
                let recording = recorded_step(model, &batch, axes, |stated, ids, pages, state| {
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
                moved = moved.max(recording.host_bytes);
                model_launches(what, recording.launches)
            },
        );
    }

    println!("{what}: {moved} bytes of host values a step");
    moved
}

/// A profile run of every rank of each split of `splits` of `release`, the package
/// registered by `root` opened at the mesh the base derives from the rank's place: the shapes
/// named in `refused` are refused at load, every other one profiles on every rank. An expert
/// group's ranks exchange their routes.
fn assert_splits_profile(release: Release, root: &str, splits: &[Shape], refused: &[&str]) {
    for (shape, placed, ranks) in splits {
        for rank in 0..*ranks {
            let split = placed(*ranks, rank);
            let model = match (loaded(release, Some(root), &split), refused.contains(shape)) {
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

/// Qwen3-30B-A3B split 8 ways, more ranks than its 4 key/value heads, along the tensor axis and
/// along a Ulysses sequence split under either projection: every rank opens through the Qwen3
/// package and profiles, each holding its 4 of the 32 query heads and the one key/value head they
/// read, which it shares with the consecutive rank beside it (rank `r` keeps head `r / 2`), as
/// its context's keys and values declare. The tensor group splits each expert's 768 intermediate
/// features into eighths of 96, which the routed product's layouts pad to 128, or holds whole
/// experts.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3-30B-A3B and builds a package for wasm32"]
fn the_qwen3_package_replicates_key_value_heads_over_a_larger_split() {
    use hlse::context::Slice;

    let shapes: [Shape; 4] = [
        ("tensor split of 8", tensor_rank, 8),
        (
            "tensor split of 8 holding whole experts",
            tensor_experts_rank,
            8,
        ),
        (
            "sequence split of 8 gathering rows",
            sequence_gather_rank,
            8,
        ),
        (
            "sequence split of 8 exchanging projections",
            sequence_exchange_rank,
            8,
        ),
    ];
    for (shape, placed, ranks) in shapes {
        for rank in 0..ranks {
            let what = format!("{QWEN3_30B_A3B} {shape}, rank {rank}");
            let split = placed(ranks, rank);
            let model = loaded(QWEN3_30B_A3B, Some("qwen3"), &split)
                .unwrap_or_else(|error| panic!("{what}: {error}"));

            let held = Slice {
                extent: 4,
                start: rank as usize / 2,
                count: 1,
            };
            let contexts = model.contexts();
            let kv = contexts
                .iter()
                .find(|context| context.is_paged())
                .unwrap_or_else(|| panic!("{what}: no appended context"));
            for shard in &kv.shards {
                let shard = shard
                    .as_ref()
                    .unwrap_or_else(|| panic!("{what}: a field of no split"));
                assert_eq!(
                    (shard.dim, shard.slices.as_slice()),
                    (0, &[held][..]),
                    "{what}"
                );
            }

            let axis = [split.tensor, split.sequence.split]
                .into_iter()
                .find(|axis| axis.size() > 1)
                .expect("a split axis");
            assert_rank_profiles(&what, &model, &[axis], None);
        }
    }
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
    assert_eq!(context::pages(&model.contexts()), Some(10));
    assert!(model.contexts().iter().any(ContextLayout::is_overwrite));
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
/// No step moves a host value to the device: a captured graph of one has no input copy, so it
/// replays without its forward running again under the meta context first.
#[test]
#[ignore = "reads the Hugging Face release RadixArk/Qwen3.8-Flash-Next-NVFP4 and builds a package \
            for wasm32"]
fn the_qwen4_exp_package_profiles_its_buckets() {
    let model = model(
        QWEN3_8_FLASH_NEXT_NVFP4,
        Some("qwen4-exp"),
        &TextSplit::WHOLE,
    );
    let indexed = model
        .contexts()
        .into_iter()
        .find(|context| context.is_paged());
    assert!(
        indexed.is_some_and(|context| context.strides.iter().any(|&every| every > 1)),
        "the attention context keeps its index keys once every several positions"
    );
    assert!(model.token_history().is_some());
    let moved = assert_rank_profiles("Qwen3.8 Flash Next", &model, &[], None);
    assert_eq!(
        moved, 0,
        "a step's captured graph has input copies, so its forward runs again before every replay"
    );

    for rank in 0..2 {
        let split = expert_rank(2, rank);
        let ranked = self::model(QWEN3_8_FLASH_NEXT_NVFP4, Some("qwen4-exp"), &split);
        let moved = assert_rank_profiles(
            &format!("Qwen3.8 Flash Next, expert rank {rank} of 2"),
            &ranked,
            &[split.experts],
            Some(2),
        );
        assert_eq!(moved, 0, "expert rank {rank}: a step moves host values");
    }
}

/// A rank that serves the vision tower beside the whole model.
const WITH_VISION: TextSplit = TextSplit {
    vision: true,
    ..TextSplit::WHOLE
};

/// The Qwen3.6 package's vision tower encodes a 448 x 672 image, a 28 x 42 patch grid of 294
/// rows, into its content fields (`features`, `coordinates`): the same kernels on every run.
///
/// The package is lent what serving lends it: the frame the base decodes from the client's
/// bytes, a host `[height, width, 3]` tensor of 8-bit RGB.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_qwen36_package_encodes_an_image() {
    let package = model(QWEN3_6_35B_A3B, Some("qwen36"), &WITH_VISION);
    assert!(package.content_context().is_some());

    // Sides that are multiples of the checkpoint's 32-pixel merged patch (16-pixel patches
    // merged 2 x 2) and hold a pixel count inside its processor's bounds, so the processor keeps
    // the image's size: a grid of 448 / 16 = 28 by 672 / 16 = 42 patches, one row per 2 x 2
    // merged block.
    let (height, width) = (448_usize, 672_usize);
    let rows = (height / 32) * (width / 32);
    let rgb = vec![0_u8; height * width * 3];
    let payload =
        Tensor::from_slice(&rgb, (height, width, 3), &tensor::Device::Cpu).expect("host frame");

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
                (
                    "features".to_owned(),
                    meta((tokens, hidden), package.dtype()),
                ),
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

/// The checkpoint the deployment `tests/deployments/<root>` serves: resolved from
/// `HLSE_<ROOT>_CHECKPOINT` when set, otherwise from the manifest's
/// `[package.metadata.hlse] model_dir`, as a transformers checkpoint, with the drafter it
/// states as a checkpoint of its own (`speculative_config.model_dir`) composed as its `drafter`
/// component, as a rank opens them.
fn deployment_checkpoint(root: &str) -> nn::Checkpoint {
    deployment_checkpoint_with(root, None)
}

/// [`deployment_checkpoint`] with the drafter at `drafter` composed in place of the one the
/// manifest states, when one is given.
fn deployment_checkpoint_with(root: &str, drafter: Option<&Path>) -> nn::Checkpoint {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/deployments")
        .join(root)
        .join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest)
        .unwrap_or_else(|error| panic!("{}: {error}", manifest.display()));
    let table: toml::Table = text
        .parse()
        .unwrap_or_else(|error| panic!("{}: {error}", manifest.display()));
    let options = table
        .get("package")
        .and_then(|package| package.get("metadata"))
        .and_then(|metadata| metadata.get("hlse"));
    let env_key = format!(
        "HLSE_{}_CHECKPOINT",
        root.to_ascii_uppercase().replace('-', "_")
    );
    let directory = std::env::var(&env_key)
        .ok()
        .filter(|value| !value.is_empty())
        .or_else(|| {
            options
                .and_then(|options| options.get("model_dir"))
                .and_then(toml::Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or_else(|| {
            panic!(
                "{} names no model_dir; set {env_key} to the local checkpoint directory",
                manifest.display()
            )
        });
    let stated = options
        .and_then(|options| options.get("speculative_config"))
        .and_then(|speculative| speculative.get("model_dir"))
        .and_then(toml::Value::as_str)
        .map(Path::new);

    super::open_checkpoint(Path::new(&directory), None, drafter.or(stated))
        .unwrap_or_else(|error| panic!("{directory}: {error}"))
}

/// The DeepSeek-V4.1 package loads and profiles on every rank of the tensor splits of four and
/// eight it is served in: its target context, one layer of every plane of its compact layout, is
/// kept in the arena's pages. At four each rank holds every routed expert's quarter width; at
/// eight, whose eighth of the 2,304-wide experts is no whole tile, each rank holds 48 of the 384
/// experts whole.
#[test]
#[ignore = "reads the checkpoint the deployment tests/deployments/deepseek-v41 names and builds a \
            package for wasm32"]
fn the_deepseek_v41_package_profiles_every_tensor_rank() {
    let ranks = [4, 8]
        .into_iter()
        .flat_map(|ranks| (0..ranks).map(move |rank| (ranks, rank)));
    for (ranks, rank) in ranks {
        let what = format!("DeepSeek-V4.1, tensor rank {rank} of {ranks}");
        let split = tensor_rank(ranks, rank);
        let package = loaded_from(
            deployment_checkpoint("deepseek-v41"),
            Some("deepseek-v41"),
            &split,
        )
        .unwrap_or_else(|error| panic!("{what}: the package's model: {error}"));
        assert_eq!(
            context::all_pages(&package.contexts()).first(),
            Some(&("rows", 1)),
            "{what}"
        );
        assert_rank_profiles(&what, &package, &[split.tensor], None);
    }
}

/// The Ergo package loads and profiles on one rank holding the whole model and on every rank of
/// the tensor split of eight its deployment serves (attention over the eight ranks, the routed
/// experts whole on each, 32 a layer): two appended contexts, the sliding-window layers' and the
/// global layers'.
#[test]
#[ignore = "reads the checkpoint the deployment tests/deployments/ergo names and builds a package \
            for wasm32"]
fn the_ergo_package_profiles_one_rank_and_every_rank_of_its_tensor_split() {
    let splits = std::iter::once(("whole", TextSplit::WHOLE))
        .chain((0..8).map(|rank| ("tensor rank of 8", tensor_experts_rank(8, rank))));
    for (index, (shape, split)) in splits.enumerate() {
        let what = format!("Ergo, {shape} ({index})");
        let package = loaded_from(deployment_checkpoint("ergo"), Some("ergo"), &split)
            .unwrap_or_else(|error| panic!("{what}: the package's model: {error}"));
        let contexts = package.contexts();
        assert_eq!(
            context::all_pages(&contexts),
            [("local", 48), ("global", 16)],
            "{what}"
        );
        assert_rank_profiles(&what, &package, &[split.tensor], None);
    }
}

/// The DeepSeek-V4.1 package lays out one arena whatever the drafts its rank opens it for: its
/// DSpark draft cache (`drafter`, whose entries depend on no input after their positions) is
/// kept in pages beside the target context at no drafts as at three, so a kernel generation that
/// starts speculating finds its cache group in the layout the epoch laid out. Both contexts hold
/// the model's own encoding in BF16 containers: a deployment that states an FP8 cache
/// (`kv_cache_config.dtype`) is refused, naming the option.
///
/// Both epochs open one checkpoint, which must hold the drafter's `mtp.*` tensors for the
/// three-draft rank to load: the directory `DSV41_DRAFTER_CHECKPOINT` names, or the
/// deployment's.
#[test]
#[ignore = "reads a DeepSeek-V4.1 checkpoint that carries its drafter and builds a package for \
            wasm32"]
fn the_deepseek_v41_package_lays_out_its_draft_cache_whatever_the_drafts() {
    use proto::request::PrefixCacheDtype;

    let checkpoint = || match std::env::var("DSV41_DRAFTER_CHECKPOINT") {
        Ok(directory) => nn::Checkpoint::shards(
            &nn::Source::Local(directory.clone().into()),
            nn::Library::Transformers,
        )
        .unwrap_or_else(|error| panic!("{directory}: {error}")),
        Err(_) => deployment_checkpoint("deepseek-v41"),
    };
    let opened = |drafts: u32| {
        let split = TextSplit {
            drafter: drafts > 0,
            draft_tokens: drafts,
            ..tensor_rank(4, 0)
        };
        loaded_from(checkpoint(), Some("deepseek-v41"), &split)
            .unwrap_or_else(|error| panic!("DeepSeek-V4.1 of {drafts} drafts: {error}"))
    };
    // The digest of the arena the rank lays out for `model`'s declarations: what names its
    // device region, which an epoch's generations keep.
    let laid = |model: &Model| {
        let contexts = model.contexts();
        let stored = crate::memory::pool::layout::stored_types(
            &contexts,
            model.dtype(),
            &proto::config::KvCacheConfig::default(),
        )
        .expect("the cache's element types");
        let layout = crate::memory::pool::CacheLayout::new(&contexts, PAGE_TOKENS, stored)
            .expect("the arena's layout");
        let mut digest = storage::key::Digest::new(b"layout");
        layout.digest(&mut digest);
        (contexts, digest.finish())
    };

    let (serving, serving_digest) = laid(&opened(0));
    let (drafting, drafting_digest) = laid(&opened(DRAFTS));
    assert_eq!(
        context::all_pages(&serving),
        [("rows", 1), ("drafter", 1)],
        "the draft cache in pages without drafts"
    );
    assert_eq!(serving, drafting);
    assert_eq!(serving_digest, drafting_digest);

    let refusal = crate::memory::pool::layout::stored_types(
        &serving,
        DType::BF16,
        &proto::config::KvCacheConfig {
            dtype: Some(PrefixCacheDtype::Float8E4m3Fn),
            ..proto::config::KvCacheConfig::default()
        },
    )
    .expect_err("an FP8 cache over the model's own encoding")
    .to_string();
    assert!(refusal.contains("kv_cache_config.dtype"), "{refusal}");
}

/// Ergo's DSpark drafter as the hosts hold it (`Amazon-FMR/Ergo-dspark`, revision dd6ea892), a
/// checkpoint of its own that a deployment composes as the drafter component
/// (`speculative_config.model`).
const ERGO_DRAFTER: &str = "/workspace/models/Ergo-dspark";

/// The drafts Ergo's DSpark deployment proposes a step (`num_draft_tokens`), its drafter's block.
const ERGO_DRAFTS: u32 = 8;

/// The Ergo package of the deployment `tests/deployments/ergo`, its DSpark drafter composed, at
/// the rank `split` places, proposing `drafts` drafts a step as `acceptance` states.
fn ergo_drafting(
    split: &TextSplit,
    drafts: u32,
    acceptance: &hlse::progress::Acceptance,
) -> nn::Result<Model> {
    let split = TextSplit {
        drafter: drafts > 0,
        draft_tokens: drafts,
        ..*split
    };
    loaded_accepting(
        deployment_checkpoint_with("ergo", Some(Path::new(ERGO_DRAFTER))),
        Some("ergo"),
        &split,
        acceptance,
    )
}

/// A profile run of a drafting `model`'s verification at the rank's place `axes`: one step of
/// 8 rows of `drafts + 1` tokens, every token a logits row, lent each token's parent, the draws a drafter that draws its
/// drafts reads beside each token's own, every row's sampling parameters and, where the
/// deployment keeps them, the slots' draft distributions.
fn assert_verification_profiles(what: &str, model: &Model, axes: &[Split], drafts: usize) {
    let (rows, tokens) = (8_usize, 8 * (drafts + 1));
    let row_pages = (tokens / rows).div_ceil(PAGE_TOKENS as usize).max(2);
    let draws = 2 + match model.draws_drafts() {
        true => drafts,
        false => 0,
    };
    let vocabulary = model.vocabulary() as usize;
    let batch = batch(true, rows, tokens, row_pages);
    let lent = record(&[], || {
        Ok(nn::TokenBatch {
            // Every position a verification checks chooses its next token: a logits row a
            // token. Each token's parent among its row's, which the acceptance walks.
            logits_rows: meta(tokens, DType::U32),
            parents: Some(meta(tokens, DType::I32)),
            draws: Some(meta((draws, tokens), DType::F32)),
            draft: model
                .keeps_distributions()
                .then(|| meta(((rows + 1) * drafts, vocabulary), DType::F32)),
            ..batch.clone()
        })
    })
    .0
    .expect("a verification's batch");

    profiled(
        &format!(
            "{what}: a verification of {rows} rows of {} tokens",
            drafts + 1
        ),
        || {
            let launches = step(model, &lent, axes, |stated, ids, pages, state| {
                let sampling = meta((tokens, 8), DType::F32);
                model
                    .step(
                        "verify",
                        stated,
                        (ids, &stated.logits_rows, &sampling),
                        (pages, state, None),
                        None,
                    )
                    .map(drop)
            });
            model_launches(what, launches)
        },
    );
}

/// The Ergo package with its DSpark drafter (`Amazon-FMR/Ergo-dspark`, composed as the drafter
/// component) drafting 8 sampled drafts a step that block verification judges, which serves, loads
/// and profiles on one rank holding the whole model and on every rank of its tensor split of eight:
/// its prompt and decode steps, which draft, and its verification, which judges the drafts by the
/// slots' draft distributions and drafts again. It declares the draft cache beside its two
/// contexts; a rank opened for greedy drafts under the standard rule profiles too, and so does
/// every rank of the timing version, sampled drafts under the synthetic rule at 7 tokens a
/// verification, which keeps no distributions and draws each draft on the ranks' vocabulary shards.
#[test]
#[ignore = "reads the checkpoints the deployment tests/deployments/ergo and its drafter name and \
            builds a package for wasm32"]
fn the_ergo_package_drafts_with_its_dspark_drafter_on_one_rank_and_every_rank_of_its_split() {
    use hlse::progress::{Acceptance, Drafting, Rule};

    let sampled = Acceptance {
        rule: Rule::Block,
        drafting: Drafting::Sampled,
        rates: Vec::new(),
    };
    let greedy = Acceptance::default();
    // vLLM's minimum-variance rates of 7 tokens a verification over 8 drafts: the first six
    // drafts stand, the rest never.
    let synthetic = Acceptance {
        rule: Rule::Synthetic,
        drafting: Drafting::Sampled,
        rates: vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
    };
    let splits = std::iter::once(("whole", TextSplit::WHOLE, &sampled))
        .chain((0..8).map(|rank| ("tensor rank of 8", tensor_experts_rank(8, rank), &sampled)))
        .chain(std::iter::once((
            "whole, greedy drafts",
            TextSplit::WHOLE,
            &greedy,
        )))
        .chain((0..8).map(|rank| {
            (
                "tensor rank of 8, synthetic acceptance",
                tensor_experts_rank(8, rank),
                &synthetic,
            )
        }));
    for (index, (shape, split, acceptance)) in splits.enumerate() {
        let what = format!("Ergo with DSpark, {shape} ({index})");
        let package = ergo_drafting(&split, ERGO_DRAFTS, acceptance)
            .unwrap_or_else(|error| panic!("{what}: the package's model: {error}"));
        assert_eq!(
            context::all_pages(&package.contexts()),
            [("local", 48), ("global", 16), ("drafter", 5)],
            "{what}"
        );
        assert_eq!(
            package.keeps_distributions(),
            acceptance.keeps_distributions(),
            "{what}"
        );
        let drawn = match package.draws_drafts() {
            true => ERGO_DRAFTS as usize,
            false => 0,
        };
        assert_steps_profile(&what, &package, (&[split.tensor], None), drawn);
        assert_verification_profiles(&what, &package, &[split.tensor], ERGO_DRAFTS as usize);
    }
}

/// The Ergo package lays out one arena whatever the drafts its rank opens it for, as long as
/// the deployment composes its drafter: the DSpark draft cache (`drafter`, five layers of the
/// drafter's key/value heads) is kept in pages beside the two contexts at no drafts as at eight,
/// so a kernel generation that starts drafting finds it in the layout its epoch laid out. Only
/// the block's reach past a step's commit (`Context::ahead`) follows the drafts.
#[test]
#[ignore = "reads the checkpoints the deployment tests/deployments/ergo and its drafter name and \
            builds a package for wasm32"]
fn the_ergo_package_lays_out_its_draft_cache_whatever_the_drafts() {
    use hlse::progress::{Acceptance, Drafting, Rule};

    let acceptance = Acceptance {
        rule: Rule::Block,
        drafting: Drafting::Sampled,
        rates: Vec::new(),
    };
    let laid = |drafts: u32| {
        let model = ergo_drafting(&tensor_experts_rank(8, 0), drafts, &acceptance)
            .unwrap_or_else(|error| panic!("Ergo of {drafts} drafts: {error}"));
        let contexts = model.contexts();
        let stored = crate::memory::pool::layout::stored_types(
            &contexts,
            model.dtype(),
            &proto::config::KvCacheConfig::default(),
        )
        .expect("the cache's element types");
        let layout = crate::memory::pool::CacheLayout::new(&contexts, PAGE_TOKENS, stored)
            .expect("the arena's layout");
        let mut digest = storage::key::Digest::new(b"layout");
        layout.digest(&mut digest);
        (contexts, digest.finish())
    };

    let (serving, serving_digest) = laid(0);
    let (drafting, drafting_digest) = laid(ERGO_DRAFTS);
    assert_eq!(
        context::all_pages(&serving),
        [("local", 48), ("global", 16), ("drafter", 5)],
        "the draft cache in pages without drafts"
    );
    assert_eq!(context::all_pages(&serving), context::all_pages(&drafting));
    assert_eq!(serving_digest, drafting_digest);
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
