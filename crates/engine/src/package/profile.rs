//! The model packages against the native families they replace, on the meta backend over the
//! released checkpoints' headers: `packages/qwen3` against `models::qwen3::family::FAMILY`
//! (Qwen3-32B and Qwen3-30B-A3B), `packages/qwen36` against `HYBRID_FAMILY` and the drafter of
//! `packages/qwen36-mtp` against the native `Mtp`.
//!
//! A package (registered by its root crate under `tests/deployments`) is built for wasm32 and
//! loaded as a rank loads a deployment's model; the native family is loaded from the same
//! checkpoint through the same meta weights. Each bucket runs one step of both under a meta context that records every
//! launch: the native model as the causal runner computes it (the embeddings, the decoder stack,
//! the logits of the rows that choose, the selection), the package's forward whole. Both launch
//! the same kernels in the same order, so the package computes what the native family computes.
//!
//! The decode kernel's arrival counters live in the cache's workspace, which the base clears
//! once a step before the first attention layer: the native forward at its start, the base's
//! attention kernel at the package's first attention layer. Both clear them once, before the
//! first paged attention, and every other launch is compared in order.
//!
//! The tests read the releases through the Hugging Face cache and build the root crates with
//! cargo; they are ignored by default:
//!
//! ```text
//! cargo test -p engine --lib package::profile -- --ignored --nocapture
//! ```

use std::path::Path;
use std::sync::Arc;

use nn::family::{TextModel, TextPlacement};
use nn::{DType, KvCache, MetaWeights, Phase, RecurrentState, Tensor, WeightLoader};
use nn_testing::text::{self, WORKSPACE_BYTES};
use nn_testing::{Launch, PAGE_TOKENS, Release, meta, record};

/// Qwen3.6-35B-A3B in BF16, at the commit the native family's profile runs read.
const QWEN3_6_35B_A3B: Release = Release {
    repository: "Qwen/Qwen3.6-35B-A3B",
    revision: "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
};

/// Qwen3-30B-A3B in BF16, every layer routed, at the commit the native family's profile runs
/// read.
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

/// The index columns of a meta batch of `rows` rows of `tokens` tokens in all, whose rows may
/// each read `row_pages` pages.
fn batch(phase: Phase, rows: usize, tokens: usize, row_pages: usize) -> nn::TokenBatch {
    text::batch(
        phase,
        [
            meta(tokens, DType::I32),
            meta(tokens, DType::U32),
            meta(rows, DType::U32),
            meta(rows + 1, DType::U32),
            meta(rows, DType::U32),
        ],
        None,
        PAGE_TOKENS,
        PAGE_TOKENS * row_pages as u32,
    )
}

/// One step of `model` over `batch`, recorded: its cache and its recurrent state are meta
/// buffers laid out as the model states them, and `forward` computes the step.
fn step(
    model: &dyn TextModel,
    batch: &nn::TokenBatch,
    forward: impl FnOnce(&Tensor, &[KvCache], &RecurrentState) -> nn::Result<()>,
) -> Vec<Launch> {
    let (rows, tokens) = (batch.rows(), batch.tokens());
    let row_pages = (batch.max_kv_len / PAGE_TOKENS) as usize;

    let (stepped, recording) = record(&[], || {
        let cache = KvCache::allocate(
            model.cache(),
            model.dtype(),
            rows * row_pages,
            PAGE_TOKENS,
            meta((rows, row_pages), DType::U32),
            meta(WORKSPACE_BYTES, DType::U8),
            |shape, dtype| Ok(meta(shape, dtype)),
        )?;
        let buffers = || {
            RecurrentState::buffers(
                &model.state_layers(),
                |_| SLOTS,
                |shape, dtype| Ok(meta(shape, dtype)),
            )
        };
        let state = text::state(
            [
                meta(rows + 1, DType::U32),
                meta(rows, DType::U32),
                meta(rows, DType::U32),
                meta(rows, DType::U32),
            ],
            &buffers()?,
            &buffers()?,
            None,
        );
        forward(&meta(tokens, DType::U32), &[cache], &state)
    });
    stepped.unwrap_or_else(|error| panic!("a {:?} step: {error}", batch.phase));
    recording.launches
}

/// `launches` without the clearing of the arrival counters, which it asserts happens once,
/// before the first paged attention.
fn model_launches(what: &str, launches: Vec<Launch>) -> Vec<Launch> {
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

/// The native family `family` and the model package the root crate `tests/deployments/<root>`
/// registers, both loaded from `release`'s headers through one meta store, the native family at
/// `placement`.
fn models(
    release: Release,
    family: nn::family::Family,
    root: &str,
    placement: &TextPlacement,
) -> (Arc<dyn TextModel>, Arc<dyn TextModel>) {
    let checkpoint = release.checkpoint();
    let store = MetaWeights::new();

    let mut loader = WeightLoader::new(&checkpoint, &store, None);
    let native = text::load(&[family], &checkpoint, &mut loader, placement)
        .unwrap_or_else(|error| panic!("the native family: {error}"));

    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/deployments")
        .join(root);
    let deployment = proto::config::Package {
        directory: root.to_string_lossy().into_owned(),
        digest: String::new(),
    };
    let module = super::module(&deployment).unwrap_or_else(|error| panic!("the package: {error}"));
    let architecture = super::architecture(&checkpoint).expect("the checkpoint's architecture");
    let loader = WeightLoader::new(&checkpoint, &store, None);
    let package = super::load(
        &module,
        (&architecture, &family.request),
        &checkpoint,
        &loader,
        &[],
    )
    .unwrap_or_else(|error| panic!("the package's model: {error}"));

    (native, package)
}

/// The package's forward of `package` launches, bucket for bucket, the kernels the native
/// family's `native` launches, in the same order, over a decode bucket of eight rows and a
/// prefill bucket of two rows of 256 tokens; the package's contexts are laid out as the native
/// family's cache and recurrent state.
fn assert_steps_agree(native: &dyn TextModel, package: &dyn TextModel) {
    assert_eq!(package.cache(), native.cache());
    assert_eq!(package.state_layers(), native.state_layers());
    assert_eq!(
        (package.hidden(), package.vocabulary(), package.dtype()),
        (native.hidden(), native.vocabulary(), native.dtype())
    );

    // A selection that chooses a token for each row and launches nothing: the runner's sampler
    // is the same on both sides.
    let choose = |logits: &Tensor| Ok(meta(logits.dims()[0], DType::U32));

    for (phase, rows, tokens) in [(Phase::Decode, 8_usize, 8_usize), (Phase::Prefill, 2, 512)] {
        let row_pages = (tokens / rows).div_ceil(PAGE_TOKENS as usize);
        let batch = batch(phase, rows, tokens, row_pages);

        let expected = step(native, &batch, |ids, cache, state| {
            let embedded = native.embed_input_ids(ids)?;
            let hidden = native.forward(&batch, cache, Some(state), None, &embedded)?;
            let gathered = hidden.index_select(&batch.logits_rows, 0)?;
            let logits = native.compute_logits(&gathered)?;
            choose(&logits).map(drop)
        });
        let actual = step(package, &batch, |ids, cache, state| {
            let sampling = meta((rows, 4), DType::F32);
            let mut select = choose;
            let stepped = package.step(
                &batch,
                (ids, &batch.logits_rows, &sampling),
                (cache, Some(state)),
                &mut select,
            );
            stepped
                .expect("a package computes its step whole")
                .map(drop)
        });

        let expected = model_launches("the native family", expected);
        let actual = model_launches("the package", actual);
        let first = expected
            .iter()
            .zip(&actual)
            .position(|(native, package)| native != package);
        assert!(
            first.is_none() && expected.len() == actual.len(),
            "a {phase:?} step of {rows} rows of {tokens} tokens: {} launches against {}, the \
             first difference at {first:?}: {:?} against {:?}",
            expected.len(),
            actual.len(),
            first.and_then(|index| expected.get(index)),
            first.and_then(|index| actual.get(index)),
        );
        println!(
            "{phase:?} {rows}x{}: {} launches agree",
            tokens / rows,
            actual.len()
        );
    }
}

/// The package's forward of Qwen3.6 launches, bucket for bucket, the kernels the native family
/// launches, in the same order; its contexts are laid out as the native family's cache and
/// recurrent state.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_qwen36_package_launches_what_the_native_family_launches() {
    let (native, package) = models(
        QWEN3_6_35B_A3B,
        models::qwen3::family::HYBRID_FAMILY,
        "qwen36",
        &TextPlacement::WHOLE,
    );
    assert_steps_agree(&*native, &*package);
}

/// The Qwen3 package's forward of Qwen3-30B-A3B, every layer routed over 128 experts, launches
/// the kernels the native family launches, in the same order.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3-30B-A3B and builds a package for wasm32"]
fn the_qwen3_package_launches_what_the_native_family_launches_for_qwen3_moe() {
    let (native, package) = models(
        QWEN3_30B_A3B,
        models::qwen3::family::FAMILY,
        "qwen3",
        &TextPlacement::WHOLE,
    );
    assert!(native.experts().is_some());
    assert_steps_agree(&*native, &*package);
}

/// The Qwen3 package's forward of the dense Qwen3-32B launches the kernels the native family
/// launches, in the same order.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3-32B and builds a package for wasm32"]
fn the_qwen3_package_launches_what_the_native_family_launches_for_dense_qwen3() {
    let (native, package) = models(
        QWEN3_32B,
        models::qwen3::family::FAMILY,
        "qwen3",
        &TextPlacement::WHOLE,
    );
    assert!(native.experts().is_none());
    assert_steps_agree(&*native, &*package);
}

/// The drafts a speculating deployment of the drafter test verifies a step.
const DRAFTS: u32 = 3;

/// One draft step over `batch`, recorded: its cache is a meta draft cache of `shape` in
/// `dtype`, and `draft` computes the step over the batch's ids and the rows it continues from.
fn draft_step(
    (shape, dtype): (nn::family::CacheShape, DType),
    hidden: usize,
    batch: &nn::TokenBatch,
    draft: impl FnOnce(&Tensor, &Tensor, &KvCache) -> nn::Result<()>,
) -> Vec<Launch> {
    let (rows, tokens) = (batch.rows(), batch.tokens());
    let row_pages = (batch.max_kv_len / PAGE_TOKENS) as usize;

    let (drafted, recording) = record(&[], || {
        let cache = KvCache::allocate(
            shape,
            dtype,
            rows * row_pages,
            PAGE_TOKENS,
            meta((rows, row_pages), DType::U32),
            meta(WORKSPACE_BYTES, DType::U8),
            |shape, dtype| Ok(meta(shape, dtype)),
        )?;
        draft(
            &meta(tokens, DType::U32),
            &meta((tokens, hidden), dtype),
            &cache,
        )
    });
    drafted.unwrap_or_else(|error| panic!("a draft of {tokens} entries: {error}"));
    recording.launches
}

/// The drafter package's draft function launches, bucket for bucket, the kernels the native
/// family's drafter launches with the model's embedding and head, in the same order, over the
/// rows the drafter continues from; its contexts are laid out as the native family's draft cache
/// and, for a deployment that drafts, as its recurrent state, whose verifications keep the state
/// after each token in the trail.
#[test]
#[ignore = "reads the Hugging Face release Qwen/Qwen3.6-35B-A3B and builds a package for wasm32"]
fn the_qwen36_mtp_package_drafts_what_the_native_drafter_drafts() {
    let placement = TextPlacement {
        drafter: true,
        draft_tokens: DRAFTS,
        ..TextPlacement::WHOLE
    };
    let (native, package) = models(
        QWEN3_6_35B_A3B,
        models::qwen3::family::HYBRID_FAMILY,
        "qwen36-mtp",
        &placement,
    );

    assert_eq!(package.cache(), native.cache());
    assert_eq!(package.state_layers(), native.state_layers());
    let (native_drafter, drafter) = (
        native.drafter().expect("the native family's drafter"),
        package.drafter().expect("the package's drafter"),
    );
    assert_eq!(drafter.cache(), native_drafter.cache());
    assert!(drafter.state_layers().is_empty());

    let hidden = native.hidden() as usize;
    let shape = (native_drafter.cache(), native.dtype());
    for (rows, tokens) in [(8_usize, 8_usize), (2, 512)] {
        let row_pages = (tokens / rows).div_ceil(PAGE_TOKENS as usize);
        let batch = batch(Phase::Prefill, rows, tokens, row_pages);

        // The runner's draft: the drafter's rows over the entries' embeddings, the rows that
        // propose gathered, the model's head over them and their argmax.
        let expected = draft_step(shape, hidden, &batch, |ids, rows_from, cache| {
            let embedded = native.embed_input_ids(ids)?;
            let out = native_drafter.forward(&batch, cache, None, &embedded, rows_from)?;
            let current = out.index_select(&batch.logits_rows, 0)?;
            let logits = native.compute_logits(&native_drafter.logits_rows(&current)?)?;
            nn::functional::argmax(&logits).map(drop)
        });
        let actual = draft_step(shape, hidden, &batch, |ids, rows_from, cache| {
            let mut argmax = |logits: &Tensor| nn::functional::argmax(logits);
            let stepped = drafter.step(
                &batch,
                (ids, rows_from, &batch.logits_rows),
                cache,
                &mut argmax,
            );
            stepped.expect("a package drafts whole").map(drop)
        });

        let expected = model_launches("the native drafter", expected);
        let actual = model_launches("the package's drafter", actual);
        let first = expected
            .iter()
            .zip(&actual)
            .position(|(native, package)| native != package);
        assert!(
            first.is_none() && expected.len() == actual.len(),
            "a draft of {rows} rows of {tokens} entries: {} launches against {}, the first \
             difference at {first:?}: {:?} against {:?}",
            expected.len(),
            actual.len(),
            first.and_then(|index| expected.get(index)),
            first.and_then(|index| actual.get(index)),
        );
        println!(
            "draft {rows}x{}: {} launches agree",
            tokens / rows,
            actual.len()
        );
    }
}
