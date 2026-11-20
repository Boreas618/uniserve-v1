//! Profile runs of the Qwen3-VL encoder on the meta device over the released checkpoints' headers.
//!
//! A meta load reads a checkpoint's shard headers and no tensor data, and a forward over meta
//! tensors under a meta context launches nothing: it checks every operand, states the kernel
//! each launch would run and counts what the forward allocates. The test loads MiniMax-H3's text
//! encoder, encodes a prompt that presents an image, and asserts what it launches, that a second
//! encode of the same layout states the same keys, and the host values it moves.
//!
//! The tests read the releases of [`crate::releases`] through the Hugging Face cache and need
//! no device; they are ignored by default and fail, naming the release, when asked for without
//! it:
//!
//! ```text
//! cargo test -p models --test it qwen3::profile -- --ignored --nocapture
//! ```

use std::collections::BTreeSet;

use models::qwen3::{Config, Qwen3VlModel};
use nn::config::Fields;
use nn::{
    DType, Encoder, MetaWeights, Phase, Shape, Split,
    WeightLoader,
};
use nn_testing::text::{self};
use nn_testing::{
    PAGE_TOKENS, Recording, assert_operators, meta, record, report,
};
use processing::qwen_vl::ProcessorConfig;

use crate::releases::MINIMAX_H3;

/// The kernels a forward stated: `(operator, key)` pairs.
type Keys = BTreeSet<(&'static str, String)>;

/// The distinct kernels of `recording`.
fn keys(recording: &Recording) -> Keys {
    recording.compilations.iter().cloned().collect()
}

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

/// The operators of `keys`.
fn operators(keys: &Keys) -> BTreeSet<&'static str> {
    keys.iter().map(|(operator, _)| *operator).collect()
}

/// The keys of `operator` among `keys`.
fn keys_of<'k>(keys: &'k Keys, operator: &str) -> Vec<&'k str> {
    keys.iter()
        .filter(|(named, _)| *named == operator)
        .map(|(_, key)| key.as_str())
        .collect()
}

/// The Qwen3-VL encoder over the MiniMax-H3 text encoder's headers: fifty of its layers before
/// the final norm, its tower and DeepStack mergers, encoding a prompt that presents an image.
#[test]
#[ignore = "reads the Hugging Face release MiniMaxAI/MiniMax-H3"]
fn the_vl_encoder_profiles_a_prompt_with_an_image() {
    // The pipeline keeps the encoder's weights and its processor files in two directories, as
    // the family composes them.
    let (pipeline, _) = models::minimax_h3::family::compose(&MINIMAX_H3.sources())
        .unwrap_or_else(|error| panic!("{MINIMAX_H3}: {error}"));
    let checkpoint = pipeline.stage("text_encoder").expect("the text encoder");
    let config = Config::open(checkpoint).expect("the configuration");
    let sidecar = |file: &str| {
        pipeline
            .sidecar(&format!("processor/{file}"))
            .expect("a readable processor file")
            .unwrap_or_else(|| panic!("the pipeline holds no processor/{file}"))
    };
    let [image_file, video_file] = ProcessorConfig::FILES;
    let (image, video) = (sidecar(image_file), sidecar(video_file));
    let images = (
        ProcessorConfig::from_values(&image, &video).expect("the processor"),
        Fields::of(image_file, &image)
            .and_then(|fields| fields.pixel_norm())
            .expect("the pixel normalization"),
    );

    let store = MetaWeights::new();
    let loader = WeightLoader::new(checkpoint, &store, None);
    let model = Qwen3VlModel::load(&config, loader.root(), images, Split::WHOLE, 50, false)
        .expect("the meta load");
    let vision = config.vision.as_ref().expect("a tower");
    let hidden = config.text.hidden_size as usize;

    // Three text tokens, one 24 x 36-patch image (216 merged rows), two text tokens.
    let grid = [1, 24, 36];
    let (patches, merged) = (24 * 36, 24 * 36 / 4);
    let ids = [
        vec![10, 11, 12],
        vec![vision.image_token_id; merged],
        vec![13, 14],
    ]
    .concat();
    let tokens = ids.len();

    let encode = |prompt: &[u32]| -> (nn::Result<()>, Recording) {
        record(&[], || {
            let batch = batch(
                Phase::Prefill,
                1,
                tokens,
                tokens.div_ceil(PAGE_TOKENS as usize),
            );
            let layout = model.layout(&batch, &[grid]).unwrap();
            assert_eq!((layout.rows, layout.tokens), (tokens as u32, tokens as u32));

            let pixels = meta((patches, vision.tubelet() as usize), DType::BF16);
            model.encode(
                prompt,
                &meta(tokens, DType::U32),
                &batch,
                &[pixels],
                &layout,
                &meta(Shape::from((tokens, hidden)), DType::BF16),
            )
        })
    };

    let (encoded, recording) = encode(&ids);
    encoded.expect("the encode");
    let keys = keys(&recording);
    assert_eq!(
        self::keys(&encode(&ids).1),
        keys,
        "two encodes of one layout differ"
    );
    report(
        &format!("MiniMax-H3 text encoder {tokens} tokens, 24x36 image"),
        &recording,
    );

    assert_operators(
        "an encode",
        &operators(&keys),
        &[
            "embedding",
            "index",
            "layer_norm",
            "dense_attention",
            "qk_norm_rope",
            "act_and_mul",
        ],
        &["paged_attention", "kv_write"],
    );

    // The tower's repeated 2-D spectrum and the language model's sectioned M-RoPE are two
    // kernels.
    assert_eq!(keys_of(&keys, "rotary_factors").len(), 2);

    // The prompt's M-RoPE coordinates and placeholder rows, and the frame's taps, weights,
    // rotary coordinates and offsets, are the host values the encode moves to the device.
    let host = 4 * (3 * tokens + merged) + patches * (4 * 4 + 4 * 4 + 2 * 4) + 8;
    assert!(
        recording.host_bytes >= host as u64,
        "{} bytes of host values, at least {host} expected",
        recording.host_bytes
    );

    // A prompt whose placeholders do not hold the image's merged rows is refused.
    let mut short = ids.clone();
    short[4] = 15;
    assert!(encode(&short).0.is_err());
}
