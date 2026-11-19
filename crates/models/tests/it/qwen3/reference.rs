//! Reference vectors on the CPU device: the Qwen3-VL encoder's tiny checkpoint (`qwen3_vl`,
//! `Qwen3VLModel`), loaded through the family's own loading path, computes what the reference
//! implementation computed from the same weights in PyTorch (the `qwen3-fixtures` generator,
//! `crates/models/python`): the tower's features with DeepStack, a prompt with an image and a
//! video, whole and truncated.
//!
//! ## The tolerance
//!
//! The fixtures are FP32 and both sides evaluate the same formulas in FP32, in different
//! orders: PyTorch's matrix products and reductions are blocked and vectorized, the tensor
//! library's are its own, and a fused function rounds where a composition rounds twice. A
//! reduction of `n` terms evaluated in FP32 differs from its exact value by at most
//! `n · u · Σ|terms|` to first order, `u = 2⁻²⁴` being the unit roundoff, so two evaluations
//! differ by at most twice that, and the errors of consecutive stages add to first order. The
//! bound of an output is therefore `2 · u · terms`, where `terms` counts the terms of every
//! reduction on the path from the inputs ([`layer_terms`], [`tower_terms`]), relative to the
//! magnitude of the values reduced, which the largest magnitude of the compared tensor stands
//! for: a reduction's bound is relative to the sum of its terms' magnitudes, not to a result
//! they may cancel to. The count is a function of the fixture's widths and of nothing
//! measured.
//!
//! Nothing here touches a GPU.

use std::ops::Range;

use models::qwen3::config::VisionConfig;
use models::qwen3::{Config, Qwen3VlModel};
use nn::{
    CpuWeights, DType, Device, Encoder, Phase, Shape, Split, Tensor,
    TokenBatch, WeightLoader,
};
use nn_testing::text::{self};
use nn_testing::{Fixture, PAGE_TOKENS};

/// The pages of each of two rows, in the order the row fills them, out of [`PAGES`]: a row of
/// seventy tokens spans two pages of [`PAGE_TOKENS`].
const TABLES: [[u32; 2]; 2] = [[3, 0], [1, 2]];

/// The unit roundoff of FP32.
const UNIT_ROUNDOFF: f32 = f32::EPSILON / 2.0;

/// The bound two FP32 evaluations of one formula differ by when their reductions sum `terms`
/// terms in all (module documentation).
fn tolerance(terms: u32) -> f32 {
    2.0 * UNIT_ROUNDOFF * terms as f32
}

/// The terms the reductions of one decoder layer of `config` sum for a token that reads
/// `keys` keys or earlier tokens.
fn layer_terms(config: &Config, linear: bool, keys: u32) -> u32 {
    let text = &config.text;
    let hidden = text.hidden_size;

    let mixer = match (linear, text.gated_delta_net) {
        // The projections of the row, the convolution's taps, the normalization of each
        // query and key, the state's decay and update by every earlier token, its read, the
        // output norm and the output projection.
        (true, Some(network)) => {
            hidden
                + network.conv_width
                + 2 * network.key_dim
                + keys * 2 * network.key_dim
                + network.key_dim
                + network.value_dim
                + network.value_heads * network.value_dim
        }
        // The projections of the row, the norm of each head, its rotation, the scores'
        // products, the softmax and the weighted sum over the keys, the gate and the output
        // projection.
        _ => {
            hidden
                + text.head_dim
                + 2
                + text.head_dim
                + 2 * keys
                + 1
                + text.num_attention_heads * text.head_dim
        }
    };

    let feed_forward = match &config.moe {
        // The router, its softmax over the experts and the renormalization of the chosen
        // ones, each expert's two products and the weighted sum of the routes; then the
        // shared expert's products, its gate and its sum into the routed output.
        Some(moe) => {
            let routed = hidden
                + moe.num_experts
                + moe.num_experts_per_tok
                + hidden
                + 1
                + moe.moe_intermediate_size
                + moe.num_experts_per_tok;
            let shared = moe
                .shared_expert_intermediate_size
                .map_or(0, |intermediate| hidden + 1 + intermediate + hidden + 2);

            routed + shared
        }
        None => hidden + 1 + text.intermediate_size,
    };

    // The two pre-norms' mean squares and the two sums into the stream.
    2 * hidden + 2 + mixer + feed_forward
}

/// The terms of the first `layers` decoder layers of `config` over rows of `keys` tokens, and
/// of the final norm.
fn stack_terms(config: &Config, layers: usize, keys: u32) -> u32 {
    let stack: u32 = config.text.linear_layers[..layers]
        .iter()
        .map(|linear| layer_terms(config, *linear, keys))
        .sum();

    stack + config.text.hidden_size
}

/// The terms of the vision tower of `vision` over frames of `frame` patches: the patch
/// embedding, the position blend, each block's two normalizations (a mean and a variance),
/// projections, rotation, attention over the frame and MLP, and a merger.
fn tower_terms(vision: &VisionConfig, frame: u32) -> u32 {
    let hidden = vision.hidden_size;
    let block = 4 * hidden
        + hidden
        + 2
        + vision.head_dim()
        + 2 * frame
        + hidden
        + hidden
        + 1
        + vision.intermediate_size
        + 2;
    let merger = 2 * vision.merged_width() + vision.merged_width() + 1 + vision.merged_width();

    vision.tubelet() + 4 + vision.depth * block + merger
}

/// The `Qwen3VLModel` fixture, with the processor files of its tower.
fn qwen3_vl() -> Fixture {
    nn_testing::fixture!("data/qwen3_vl": [
        "model/config.json",
        "model/model.safetensors",
        "model/preprocessor_config.json",
        "model/video_preprocessor_config.json",
        "reference.safetensors",
    ])
}

/// The token ids the reference stored as `ids`.
fn ids(ids: &Tensor) -> Vec<u32> {
    let ids: Vec<i32> = ids.to_vec1().expect("a column of ids");
    ids.into_iter().map(|id| id as u32).collect()
}

/// A CPU column of U32 `values`.
fn column(values: &[u32]) -> Tensor {
    Tensor::new(values, &Device::Cpu).expect("a column")
}

/// A CPU tensor of zeros.
fn zeros(shape: Shape, dtype: DType) -> Tensor {
    Tensor::zeros(shape, dtype, &Device::Cpu).expect("zeros")
}

/// The batch of a call in which row `r` presents its tokens at positions `ranges[r]`, their
/// cache slots on the pages [`TABLES`] gives the row.
fn batch(phase: Phase, ranges: &[Range<u32>]) -> TokenBatch {
    let positions: Vec<i32> = ranges
        .iter()
        .flat_map(|range| range.clone().map(|position| position as i32))
        .collect();
    let slots: Vec<u32> = ranges
        .iter()
        .zip(TABLES)
        .flat_map(|(range, pages)| {
            range.clone().map(move |position| {
                pages[(position / PAGE_TOKENS) as usize] * PAGE_TOKENS + position % PAGE_TOKENS
            })
        })
        .collect();
    let seq_lens: Vec<u32> = ranges.iter().map(|range| range.end).collect();

    let mut offsets = vec![0];
    for range in ranges {
        offsets.push(offsets[offsets.len() - 1] + range.len() as u32);
    }
    let last: Vec<u32> = offsets[1..].iter().map(|end| end - 1).collect();

    text::batch(
        phase,
        [
            Tensor::new(positions.as_slice(), &Device::Cpu).expect("positions"),
            column(&slots),
            column(&seq_lens),
            column(&offsets),
            column(&last),
        ],
        None,
        PAGE_TOKENS,
        PAGE_TOKENS * TABLES[0].len() as u32,
    )
}

/// Asserts that `actual` is `expected` to within `tolerance` of the largest magnitude of
/// `expected`, and prints the largest difference found.
fn assert_close(what: &str, actual: &Tensor, expected: &Tensor, tolerance: f32) {
    assert_eq!(actual.dims(), expected.dims(), "{what}: the shapes differ");
    let flat = |tensor: &Tensor| -> Vec<f32> {
        tensor
            .to_dtype(DType::F32)
            .and_then(|tensor| tensor.flatten_all())
            .and_then(|tensor| tensor.to_vec1())
            .expect("a tensor's elements")
    };
    let (actual, expected) = (flat(actual), flat(expected));

    let scale = expected.iter().fold(0.0_f32, |scale, x| scale.max(x.abs()));
    let worst = actual
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f32, f32::max);
    println!(
        "{what}: differs by {:.2e} of its magnitude, bound {tolerance:.2e}",
        worst / scale
    );

    for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance * scale,
            "{what}, element {index}: {actual} against {expected}, beyond {tolerance} of {scale}"
        );
    }
}

/// The Qwen3-VL tower returns each merged row's features beside its DeepStack features, and
/// the encoder computes the reference's states of a prompt with an image and a video: whole
/// with the final norm, and over a prefix of its layers without it.
#[test]
fn the_vl_encoder_computes_the_references_states() {
    let fixture = qwen3_vl();
    let checkpoint = fixture.checkpoint("model");
    let config = Config::open(&checkpoint).expect("the configuration");
    let reference = fixture.tensors("reference.safetensors");
    let vision = config.vision.as_ref().expect("a tower's configuration");
    let images = models::qwen3::config::processor(&checkpoint).expect("the processor files");

    let store = CpuWeights::new();
    let loader = WeightLoader::new(&checkpoint, &store, None);
    let load = |layers, final_norm| {
        Qwen3VlModel::load(
            &config,
            loader.root(),
            images,
            Split::WHOLE,
            layers,
            final_norm,
        )
        .expect("the encoder")
    };

    // The tower over the image: six merged rows, each its features and two DeepStack
    // features.
    let (image_grid, video_grid) = ([1, 4, 6], [2, 2, 4]);
    let whole = load(config.text.num_hidden_layers, true);
    let features = whole
        .tower()
        .forward(image_grid, &reference["image.pixels"])
        .expect("the tower");
    let features_bound = tolerance(tower_terms(vision, 24));
    assert_eq!(features.dims(), [6, 3 * 16]);
    assert_close(
        "image and DeepStack features",
        &features,
        &reference["image.features"],
        features_bound,
    );

    // The prompt: one sequence of every token, the image's and the video's rows in prompt
    // order.
    let ids = ids(&reference["prompt.ids"]);
    let tokens = ids.len() as u32;
    let batch = batch(Phase::Prefill, std::slice::from_ref(&(0..tokens)));
    let pixels = [
        reference["image.pixels"].clone(),
        reference["video.pixels"].clone(),
    ];

    for (name, layers, encoder) in [
        ("prompt.encoded", 3, &whole),
        ("prompt.truncated", 2, &load(2, false)),
    ] {
        let layout = encoder.layout(&batch, &[image_grid, video_grid]);
        assert_eq!((layout.rows, layout.tokens), (tokens, tokens));

        let out = zeros(
            Shape::from((tokens as usize, config.text.hidden_size as usize)),
            DType::F32,
        );
        encoder
            .encode(&ids, &column(&ids), &batch, &pixels, &layout, &out)
            .expect("the encode");

        // The tower's rows enter the stream and each DeepStack feature a layer's output.
        assert_close(
            name,
            &out,
            &reference[name],
            features_bound + tolerance(stack_terms(&config, layers, tokens)),
        );
    }

    // A prompt whose placeholders do not hold its grids is refused before anything is
    // written.
    let layout = whole.layout(&batch, &[image_grid]);
    let out = zeros(Shape::from((tokens as usize, 16)), DType::F32);
    let refused = whole.encode(&ids, &column(&ids), &batch, &pixels[..1], &layout, &out);
    assert!(refused.is_err());
}
