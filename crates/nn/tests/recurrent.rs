//! The recurrent mixers of a gated delta network: the causal convolution and the gated delta
//! rule on CPU tensors against their recurrences written out in loops, the state they leave in
//! the slots' buffers, and the operators they and the `GatedDeltaNet` module call under a meta
//! context.
//!
//! Nothing here touches a GPU.

// The helpers below unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]

use std::sync::{Arc, Mutex};

use nn::collective::Split;
use nn::family::{StateField, StateRows, StateShape};
use nn::functional::{self, WeightOrder};
use nn::modules::{GatedDeltaNet, GatedDeltaNetConfig};
use nn::{
    CpuWeights, DType, Device, MetaWeights, NO_SLOT, Phase, RecurrentState, Tensor, TokenBatch,
    WeightLoader,
};
use nn_testing::{
    Recording, assert_close, checkpoint, meta, operators, record, sequence, tensor, values,
};
use ops::recurrent::{CausalConv1d, CausalConv1dArgs, GatedDeltaRule, GatedDeltaRuleArgs};
use ops::{Kernel, Registry};

/// The tolerance of an FP32 result against a reference accumulated in another order.
const F32_TOLERANCE: f32 = 2e-5;

/// A CPU column of U32 `values`.
fn column(values: &[u32]) -> Tensor {
    Tensor::new(values, &Device::Cpu).unwrap()
}

/// A CPU state of one recurrent layer over `slots` slots: `rows` are the state rows' offsets,
/// lengths, slots and checkpoints, `fields` the element type and extents of each field, and
/// `trail` the tokens of the trail the batch keeps, when it keeps one. Every buffer is zeros.
fn state(
    rows: [&[u32]; 4],
    fields: &[(DType, Vec<usize>)],
    slots: usize,
    trail: Option<usize>,
) -> RecurrentState {
    let buffers = |leading: usize| -> Vec<Vec<Tensor>> {
        let layer = fields
            .iter()
            .map(|(dtype, dims)| {
                let shape = [&[leading][..], dims.as_slice()].concat();
                Tensor::zeros(shape, *dtype, &Device::Cpu).unwrap()
            })
            .collect();
        vec![layer]
    };

    RecurrentState {
        query_offsets: column(rows[0]),
        seq_lens: column(rows[1]),
        slots: column(rows[2]),
        checkpoints: column(rows[3]),
        live: buffers(slots),
        checkpoint: buffers(slots),
        trail: trail.map(buffers),
        verify: None,
    }
}

/// A batch of `phase` over pages of `page_size` tokens, on the CPU or of meta tensors; the
/// recurrent functions read nothing else of it.
fn batch(phase: Phase, page_size: u32, on_meta: bool) -> TokenBatch {
    let column = |dtype| {
        if on_meta {
            meta(1, dtype)
        } else {
            Tensor::zeros(1, dtype, &Device::Cpu).unwrap()
        }
    };

    TokenBatch {
        positions: column(DType::I32),
        slot_mapping: column(DType::U32),
        seq_lens: column(DType::U32),
        query_offsets: column(DType::U32),
        logits_rows: column(DType::U32),
        phase,
        page_size,
        num_tokens: 1,
        max_kv_len: 4096,
        draft_lens: None,
        rope_positions: None,
        image_rows: None,
        live_tokens: None,
        token_ids: None,
        token_history: None,
    }
}

/// Writes `values` into row `row` of the CPU buffer `buffer`.
fn fill(buffer: &Tensor, row: usize, values: &[f32]) {
    let mut dims = buffer.dims().to_vec();
    dims[0] = 1;
    buffer
        .slice_set(&tensor(values, dims, buffer.dtype()), 0, row)
        .unwrap();
}

/// Row `row` of `buffer`, flat.
fn row_of(buffer: &Tensor, row: usize) -> Vec<f32> {
    values(&buffer.get(row).unwrap())
}

// ---- The causal convolution -------------------------------------------------------------------

/// `silu(Σ_j w[c][j] · window[t + j][c])` for each of the window's last tokens: `window` is
/// `[width − 1 + tokens][channels]` flat, the inputs the taps read, and `weight`
/// `[channels][width]` flat.
fn convolve(window: &[f32], weight: &[f32], channels: usize, width: usize) -> Vec<f32> {
    let tokens = window.len() / channels - (width - 1);

    (0..tokens)
        .flat_map(|token| {
            (0..channels).map(move |channel| {
                let sum: f32 = (0..width)
                    .map(|tap| {
                        weight[channel * width + tap] * window[(token + tap) * channels + channel]
                    })
                    .sum();
                sum / (1.0 + (-sum).exp())
            })
        })
        .collect()
}

#[test]
fn causal_conv1d_continues_each_row_from_its_slots_last_inputs() {
    let (channels, width) = (6, 4);
    let kept = width - 1;

    // Seven tokens: a row of three that starts its sequence in slot 1 and keeps a checkpoint
    // after its second token, a row of two that continues slot 0 at position seven, a padding
    // row of one, and the bucket's last token, which no row names.
    let state = state(
        [&[0, 3, 5, 6], &[3, 9, 1], &[1, 0, NO_SLOT], &[2, 0, 0]],
        &[(DType::F32, vec![kept, channels])],
        3,
        Some(7),
    );
    let held = sequence(kept * channels, 1);
    fill(&state.live[0][0], 0, &held);

    let (x, weight) = (sequence(7 * channels, 2), sequence(channels * width, 3));
    let out = functional::causal_conv1d(
        &tensor(&x, (7, channels), DType::F32),
        &tensor(&weight, (channels, width), DType::F32),
        1,
        true,
        &batch(Phase::Decode, 64, false),
        &state,
        0,
        0,
    )
    .unwrap();
    assert_eq!(out.dims(), [7, channels]);

    // The inputs each row's taps read: zeros or the slot's last inputs, then the row's own.
    let inputs =
        |tokens: std::ops::Range<usize>| x[tokens.start * channels..tokens.end * channels].to_vec();
    let first = [vec![0.0; kept * channels], inputs(0..3)].concat();
    let second = [held.clone(), inputs(3..5)].concat();

    let mut expected = convolve(&first, &weight, channels, width);
    expected.extend(convolve(&second, &weight, channels, width));
    expected.extend(vec![0.0; 2 * channels]);
    assert_close(&values(&out), &expected, F32_TOLERANCE);

    // Each slot holds its row's last inputs, the padding row's none; the checkpoint is the
    // window after the first row's second token.
    let window =
        |inputs: &[f32], seen: usize| inputs[seen * channels..][..kept * channels].to_vec();
    let (live, checkpoint) = (&state.live[0][0], &state.checkpoint[0][0]);
    assert_eq!(row_of(live, 1), window(&first, 3));
    assert_eq!(row_of(live, 0), window(&second, 2));
    assert_eq!(row_of(live, 2), vec![0.0; kept * channels]);
    assert_eq!(row_of(checkpoint, 1), window(&first, 2));
    assert_eq!(row_of(checkpoint, 0), vec![0.0; kept * channels]);

    // The trail holds the window after every token of a row.
    let trail = &state.trail.as_ref().unwrap()[0][0];
    for token in 0..3 {
        assert_eq!(row_of(trail, token), window(&first, token + 1));
    }
    for token in 0..2 {
        assert_eq!(row_of(trail, 3 + token), window(&second, token + 1));
    }

    // A state of another extent, and a field the state does not hold.
    let narrow = tensor(&weight[..channels * 3], (channels, 3), DType::F32);
    let input = tensor(&x, (7, channels), DType::F32);
    let decode = batch(Phase::Decode, 64, false);
    let refused = functional::causal_conv1d(&input, &narrow, 1, true, &decode, &state, 0, 0);
    assert!(refused.unwrap_err().to_string().contains("live buffer"));

    let weight = tensor(&weight, (channels, width), DType::F32);
    assert!(functional::causal_conv1d(&input, &weight, 1, true, &decode, &state, 0, 1).is_err());
    assert!(functional::causal_conv1d(&input, &weight, 1, true, &decode, &state, 1, 0).is_err());
}

// ---- The gated delta rule ---------------------------------------------------------------------

/// The heads of the delta-rule tests: two key heads of four elements, each serving two value
/// heads of three.
const KEY_HEADS: usize = 2;
const VALUE_HEADS: usize = 4;
const KEY_DIM: usize = 4;
const VALUE_DIM: usize = 3;

/// The per-head parameters and one token's inputs of the rule.
struct Step<'a> {
    query: &'a [f32],
    key: &'a [f32],
    value: &'a [f32],
    a: &'a [f32],
    b: &'a [f32],
}

/// One token of the gated delta rule, written out: decays `memory`
/// (`[VALUE_HEADS][KEY_DIM][VALUE_DIM]` flat), steps it toward the token's value along its
/// key, and returns what the query reads, `[VALUE_HEADS][VALUE_DIM]` flat.
fn advance(memory: &mut [f32], step: &Step<'_>, a_log: &[f32], dt_bias: &[f32]) -> Vec<f32> {
    let group = VALUE_HEADS / KEY_HEADS;
    let unit = |x: &[f32]| -> Vec<f32> {
        let length = (x.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        x.iter().map(|x| x / length).collect()
    };
    let mut out = Vec::new();

    for head in 0..VALUE_HEADS {
        let key_head = head / group;
        let key = unit(&step.key[key_head * KEY_DIM..][..KEY_DIM]);
        let query: Vec<f32> = unit(&step.query[key_head * KEY_DIM..][..KEY_DIM])
            .iter()
            .map(|q| q / (KEY_DIM as f32).sqrt())
            .collect();
        let value = &step.value[head * VALUE_DIM..][..VALUE_DIM];

        let rate = step.a[head] + dt_bias[head];
        let softplus = if rate > 20.0 {
            rate
        } else {
            (1.0 + rate.exp()).ln()
        };
        let decay = (-a_log[head].exp() * softplus).exp();
        let beta = 1.0 / (1.0 + (-step.b[head]).exp());

        let memory = &mut memory[head * KEY_DIM * VALUE_DIM..][..KEY_DIM * VALUE_DIM];
        for element in memory.iter_mut() {
            *element *= decay;
        }
        for column in 0..VALUE_DIM {
            let recalled: f32 = (0..KEY_DIM)
                .map(|row| key[row] * memory[row * VALUE_DIM + column])
                .sum();
            let error = beta * (value[column] - recalled);
            for row in 0..KEY_DIM {
                memory[row * VALUE_DIM + column] += key[row] * error;
            }
        }
        for column in 0..VALUE_DIM {
            out.push(
                (0..KEY_DIM)
                    .map(|row| query[row] * memory[row * VALUE_DIM + column])
                    .sum(),
            );
        }
    }
    out
}

/// The inputs of `tokens` tokens of the rule, different for each `seed`.
struct Inputs {
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
}

impl Inputs {
    fn new(tokens: usize, seed: u32) -> Self {
        Self {
            query: sequence(tokens * KEY_HEADS * KEY_DIM, seed),
            key: sequence(tokens * KEY_HEADS * KEY_DIM, seed + 1),
            value: sequence(tokens * VALUE_HEADS * VALUE_DIM, seed + 2),
            // Decay inputs on both sides of the softplus's linear threshold.
            a: sequence(tokens * VALUE_HEADS, seed + 3)
                .iter()
                .map(|a| a * 30.0)
                .collect(),
            b: sequence(tokens * VALUE_HEADS, seed + 4),
        }
    }

    /// Token `token`'s inputs.
    fn step(&self, token: usize) -> Step<'_> {
        Step {
            query: &self.query[token * KEY_HEADS * KEY_DIM..][..KEY_HEADS * KEY_DIM],
            key: &self.key[token * KEY_HEADS * KEY_DIM..][..KEY_HEADS * KEY_DIM],
            value: &self.value[token * VALUE_HEADS * VALUE_DIM..][..VALUE_HEADS * VALUE_DIM],
            a: &self.a[token * VALUE_HEADS..][..VALUE_HEADS],
            b: &self.b[token * VALUE_HEADS..][..VALUE_HEADS],
        }
    }

    /// The rule over these inputs' `tokens` tokens, the rows and buffers `state`'s.
    fn rule(
        &self,
        tokens: usize,
        (a_log, dt_bias): (&[f32], &[f32]),
        batch: &TokenBatch,
        state: &RecurrentState,
    ) -> nn::Result<Tensor> {
        let heads = |x: &[f32], heads, dim| tensor(x, (tokens, heads, dim), DType::F32);
        let gate = |x: &[f32]| tensor(x, (tokens, VALUE_HEADS), DType::F32);

        functional::gated_delta_rule(
            &heads(&self.query, KEY_HEADS, KEY_DIM),
            &heads(&self.key, KEY_HEADS, KEY_DIM),
            &heads(&self.value, VALUE_HEADS, VALUE_DIM),
            &gate(&self.a),
            &gate(&self.b),
            &tensor(a_log, VALUE_HEADS, DType::F32),
            &tensor(dt_bias, VALUE_HEADS, DType::F32),
            functional::StateAxes::KeyValue,
            batch,
            state,
            0,
            0,
        )
    }
}

/// The extents of one slot's delta-rule state.
fn memory_field() -> (DType, Vec<usize>) {
    (DType::F32, vec![VALUE_HEADS, KEY_DIM, VALUE_DIM])
}

/// The rule over several tokens of several rows is the recurrence computed token by token:
/// a row that starts its sequence from zeros, a row that continues its slot's state, the
/// checkpoint a row keeps and the trail of every token.
#[test]
fn the_gated_delta_rule_is_its_recurrence_over_each_rows_tokens() {
    let memory = VALUE_HEADS * KEY_DIM * VALUE_DIM;
    let (a_log, dt_bias) = (sequence(VALUE_HEADS, 1), sequence(VALUE_HEADS, 2));

    // Six tokens: a row of three that starts its sequence in slot 0 and keeps a checkpoint
    // after its second token, a row of two that continues slot 2, and a padding row of one.
    let state = state(
        [&[0, 3, 5, 6], &[3, 7, 1], &[0, 2, NO_SLOT], &[2, 0, 0]],
        &[memory_field()],
        3,
        Some(6),
    );
    let held = sequence(memory, 3);
    fill(&state.live[0][0], 2, &held);

    let inputs = Inputs::new(6, 4);
    let decode = batch(Phase::Decode, 64, false);
    let out = inputs.rule(6, (&a_log, &dt_bias), &decode, &state).unwrap();
    assert_eq!(out.dims(), [6, VALUE_HEADS, VALUE_DIM]);

    // The recurrence, token by token, with the state after each.
    let mut expected = Vec::new();
    let mut after = Vec::new();
    for (tokens, mut memory) in [(0..3, vec![0.0; memory]), (3..5, held)] {
        for token in tokens {
            expected.extend(advance(&mut memory, &inputs.step(token), &a_log, &dt_bias));
            after.push(memory.clone());
        }
    }
    expected.extend(vec![0.0; VALUE_HEADS * VALUE_DIM]);
    assert_close(&values(&out), &expected, F32_TOLERANCE);

    let (live, checkpoint) = (&state.live[0][0], &state.checkpoint[0][0]);
    assert_close(&row_of(live, 0), &after[2], F32_TOLERANCE);
    assert_close(&row_of(live, 2), &after[4], F32_TOLERANCE);
    assert_eq!(row_of(live, 1), vec![0.0; memory]);
    assert_close(&row_of(checkpoint, 0), &after[1], F32_TOLERANCE);
    assert_eq!(row_of(checkpoint, 2), vec![0.0; memory]);

    let trail = &state.trail.as_ref().unwrap()[0][0];
    for (token, after) in after.iter().enumerate() {
        assert_close(&row_of(trail, token), after, F32_TOLERANCE);
    }
}

/// A prompt advanced in one batch and a token appended by a decode read the same state: the
/// decode continues from what the prompt left in the slot.
#[test]
fn a_decode_continues_the_state_its_prompt_left() {
    let memory = VALUE_HEADS * KEY_DIM * VALUE_DIM;
    let (a_log, dt_bias) = (sequence(VALUE_HEADS, 5), sequence(VALUE_HEADS, 6));
    let prompt = Inputs::new(5, 7);
    let next = Inputs::new(1, 20);

    let rows = |offsets: &'static [u32], seen: &'static [u32]| {
        state([offsets, seen, &[1], &[0]], &[memory_field()], 2, None)
    };
    let prefill = rows(&[0, 5], &[5]);
    prompt
        .rule(
            5,
            (&a_log, &dt_bias),
            &batch(Phase::Prefill, 64, false),
            &prefill,
        )
        .unwrap();

    // The decode's state is the prompt's buffers: one more token of the same slot.
    let mut decode = rows(&[0, 1], &[6]);
    decode.live = prefill.live.clone();
    let out = next
        .rule(
            1,
            (&a_log, &dt_bias),
            &batch(Phase::Decode, 64, false),
            &decode,
        )
        .unwrap();

    let mut state = vec![0.0; memory];
    for token in 0..5 {
        advance(&mut state, &prompt.step(token), &a_log, &dt_bias);
    }
    let expected = advance(&mut state, &next.step(0), &a_log, &dt_bias);
    assert_close(&values(&out), &expected, F32_TOLERANCE);
    assert_close(&row_of(&decode.live[0][0], 1), &state, F32_TOLERANCE);
}

#[test]
fn the_rule_refuses_what_its_form_cannot_keep() {
    let (a_log, dt_bias) = (sequence(VALUE_HEADS, 1), sequence(VALUE_HEADS, 2));
    let inputs = Inputs::new(2, 3);
    let rows: [&[u32]; 4] = [&[0, 2], &[2], &[0], &[0]];

    // A batch that advances in chunks keeps no trail, and its pages are whole chunks.
    let trailed = state(rows, &[memory_field()], 1, Some(2));
    let refused = inputs.rule(
        2,
        (&a_log, &dt_bias),
        &batch(Phase::Prefill, 64, false),
        &trailed,
    );
    assert!(refused.unwrap_err().to_string().contains("no trail"));

    let plain = state(rows, &[memory_field()], 1, None);
    let refused = inputs.rule(
        2,
        (&a_log, &dt_bias),
        &batch(Phase::Prefill, 48, false),
        &plain,
    );
    assert!(refused.unwrap_err().to_string().contains("whole number"));

    // The state is FP32 matrices of the heads' extents, one per value head.
    let narrow = state(
        rows,
        &[(DType::F32, vec![VALUE_HEADS, KEY_DIM, 2])],
        1,
        None,
    );
    let refused = inputs.rule(
        2,
        (&a_log, &dt_bias),
        &batch(Phase::Decode, 64, false),
        &narrow,
    );
    assert!(refused.unwrap_err().to_string().contains("live buffer"));
}

/// A meta state of one layer of a network of `config`, over four slots, for `tokens` tokens;
/// `trail` says whether the batch keeps one.
fn meta_state(config: &GatedDeltaNetConfig, tokens: usize, trail: bool) -> RecurrentState {
    let layer = [StateShape {
        layers: 1,
        fields: config.state_fields(DType::BF16),
    }];
    let buffers = |leading: usize| {
        RecurrentState::buffers(&layer, |_| leading, |shape, dtype| Ok(meta(shape, dtype))).unwrap()
    };

    RecurrentState {
        query_offsets: meta(2, DType::U32),
        seq_lens: meta(1, DType::U32),
        slots: meta(1, DType::U32),
        checkpoints: meta(1, DType::U32),
        live: buffers(4),
        checkpoint: buffers(4),
        trail: trail.then(|| buffers(tokens)),
        verify: None,
    }
}

/// The widths of the module tests: two key heads and four value heads of `value_dim`.
fn config(value_dim: u32) -> GatedDeltaNetConfig {
    GatedDeltaNetConfig {
        hidden: 16,
        key_heads: 2,
        value_heads: 4,
        key_dim: 4,
        value_dim,
        conv_width: 4,
        eps: 1e-6,
        sigmoid_gate: false,
        axes: functional::StateAxes::KeyValue,
        draft_tokens: 0,
        split: Split::WHOLE,
    }
}

/// A kernel package that computes nothing and keeps what each call stated: the path its kernel
/// is registered at and what the call's arguments say of its form. Registered over the built-in
/// kernels, it stands for a package that covers the operators.
#[derive(Clone)]
struct Package {
    path: &'static str,
    stated: Arc<Mutex<Vec<String>>>,
}

impl Kernel<CausalConv1d> for Package {
    fn launch(&self, args: CausalConv1dArgs) -> ops::Result<()> {
        self.stated.lock().unwrap().push(format!(
            "{} dilation {} activation {} stepwise {} window {} slots {}",
            self.path,
            args.dilation,
            args.activation,
            args.stepwise,
            args.state.dim(1),
            args.slots.map_or(1, |slots| slots.state_indices.dim(1)),
        ));
        Ok(())
    }
}

impl Kernel<GatedDeltaRule> for Package {
    fn launch(&self, args: GatedDeltaRuleArgs) -> ops::Result<()> {
        self.stated.lock().unwrap().push(format!(
            "{} {:?} {:?} slots {}",
            self.path,
            args.form,
            args.axes,
            args.slots.map_or(1, |slots| slots.state_indices.dim(1)),
        ));
        Ok(())
    }
}

/// Runs `forward` under a meta context whose calls resolve in a registry of [`Package`], with a
/// kernel at the convolution and at each phase of the rule, and returns what it returned with
/// what each call stated, in call order.
fn stated<T>(forward: impl FnOnce() -> nn::Result<T>) -> (nn::Result<T>, Vec<String>) {
    let stated = Arc::new(Mutex::new(Vec::new()));
    let package = |path| Package {
        path,
        stated: Arc::clone(&stated),
    };
    let mut registry = Registry::new();
    registry.kernel::<CausalConv1d, _>("package", "", package("causal_conv1d"));
    registry.kernel::<GatedDeltaRule, _>("package", "decode", package("gated_delta_rule/decode"));
    registry.kernel::<GatedDeltaRule, _>("package", "prefill", package("gated_delta_rule/prefill"));

    let context = ops::Context::meta(None);
    context.set_kernels(Arc::new(
        ops::Generation::new(0).with_registry(Arc::new(registry)),
    ));
    let output = {
        let _guard = context.enter();
        forward()
    };
    let stated = stated.lock().unwrap().clone();
    (output, stated)
}

#[test]
fn the_recurrent_functions_call_their_operators() {
    let config = config(4);
    let channels = config.conv_channels() as usize;
    let tokens = 8;

    // The plain convolution: adjacent taps, its SiLU, a window that is its history.
    let state = meta_state(&config, tokens, false);
    let convolution = || {
        functional::causal_conv1d(
            &meta((tokens, channels), DType::BF16),
            &meta((channels, 4), DType::BF16),
            1,
            true,
            &batch(Phase::Decode, 64, true),
            &state,
            0,
            0,
        )
    };
    let (mixed, Recording { launches, .. }) = record(&[], convolution);
    assert_eq!(mixed.unwrap().dims(), [tokens, channels]);
    assert_eq!(launches, [("causal_conv1d", "causal_conv1d".to_owned())]);
    let (_, calls) = stated(convolution);
    assert_eq!(
        calls,
        ["causal_conv1d dilation 1 activation true stepwise false window 3 slots 1"]
    );

    // A decode advances token by token and any other batch in chunks: the call's key is its
    // phase. The queries, keys and values are three runs of heads of one convolved row.
    let rule = |phase, state: &RecurrentState| {
        let batch = batch(phase, 64, true);
        let row = meta((tokens, channels), DType::BF16)
            .reshape((tokens, channels / 4, 4))
            .unwrap();
        let heads = |first, heads| row.narrow(1, first, heads).unwrap();

        functional::gated_delta_rule(
            &heads(0, 2),
            &heads(2, 2),
            &heads(4, 4),
            &meta((tokens, 4), DType::BF16),
            &meta((tokens, 4), DType::BF16),
            &meta(4, DType::BF16),
            &meta(4, DType::BF16),
            functional::StateAxes::KeyValue,
            &batch,
            state,
            0,
            1,
        )
    };

    let trailed = meta_state(&config, tokens, true);
    let (out, Recording { launches, .. }) = record(&[], || rule(Phase::Decode, &trailed));
    assert_eq!(out.unwrap().dims(), [tokens, 4, 4]);
    assert_eq!(
        launches,
        [("gated_delta_rule", "gated_delta_rule".to_owned())]
    );
    let (_, calls) = stated(|| rule(Phase::Decode, &trailed));
    assert_eq!(
        calls,
        ["gated_delta_rule/decode Recurrent KeyValue slots 1"]
    );

    let (out, Recording { launches, .. }) = record(&[], || rule(Phase::Prefill, &state));
    out.unwrap();
    assert_eq!(
        launches,
        [("gated_delta_rule", "gated_delta_rule".to_owned())]
    );
    let (_, calls) = stated(|| rule(Phase::Prefill, &state));
    assert_eq!(calls, ["gated_delta_rule/prefill Chunked KeyValue slots 1"]);
}

/// A state that lends request slots: the convolution's window holds a row per draft and the
/// rule a slot per row of a step, which each call states to the kernel that covers it; the
/// built-in kernels compute neither.
#[test]
fn request_slots_state_their_window_and_their_slots() {
    let drafted = GatedDeltaNetConfig {
        axes: functional::StateAxes::ValueKey,
        draft_tokens: 3,
        ..config(4)
    };
    let channels = drafted.conv_channels() as usize;
    let tokens = 8;
    let fields = drafted.state_fields(DType::BF16);
    assert_eq!(fields[0].dims, [6, channels]);
    // The matrices keep a slot per token of a step; the window keeps its drafts in its one slot.
    assert!(!fields[0].stepwise && fields[1].stepwise);

    let state = RecurrentState {
        query_offsets: meta(3, DType::U32),
        seq_lens: meta(2, DType::U32),
        slots: meta(2, DType::U32),
        checkpoints: meta(2, DType::U32),
        verify: Some(nn::VerifySlots {
            state_indices: meta((2, 4), DType::U32),
            num_accepted: meta(2, DType::U32),
        }),
        ..meta_state(&drafted, tokens, false)
    };

    // A decode-phase batch leaves the window for a step that chooses; a prefill does not.
    let convolution = |phase, dilation, activation| {
        let window = if dilation == 1 {
            state.clone()
        } else {
            // A dilation of three reads nine inputs back: a window of twelve rows.
            RecurrentState {
                live: vec![vec![meta((4, 12, channels), DType::BF16)]],
                checkpoint: vec![vec![meta((4, 12, channels), DType::BF16)]],
                ..state.clone()
            }
        };
        let (mixed, calls) = stated(|| {
            functional::causal_conv1d(
                &meta((tokens, channels), DType::BF16),
                &meta((channels, 4), DType::BF16),
                dilation,
                activation,
                &batch(phase, 64, true),
                &window,
                0,
                0,
            )
        });
        mixed.unwrap();
        calls[0].clone()
    };
    assert_eq!(
        convolution(Phase::Decode, 1, true),
        "causal_conv1d dilation 1 activation true stepwise true window 6 slots 4"
    );
    assert_eq!(
        convolution(Phase::Prefill, 1, true),
        "causal_conv1d dilation 1 activation true stepwise false window 6 slots 4"
    );
    assert_eq!(
        convolution(Phase::Decode, 3, false),
        "causal_conv1d dilation 3 activation false stepwise true window 12 slots 4"
    );

    let row = meta((tokens, channels), DType::BF16)
        .reshape((tokens, channels / 4, 4))
        .unwrap();
    let heads = |first, heads| row.narrow(1, first, heads).unwrap();
    let rule = || {
        functional::gated_delta_rule(
            &heads(0, 2),
            &heads(2, 2),
            &heads(4, 4),
            &meta((tokens, 4), DType::BF16),
            &meta((tokens, 4), DType::BF16),
            &meta(4, DType::BF16),
            &meta(4, DType::BF16),
            functional::StateAxes::ValueKey,
            &batch(Phase::Decode, 64, true),
            &state,
            0,
            1,
        )
    };
    let (out, calls) = stated(rule);
    out.unwrap();
    assert_eq!(
        calls,
        ["gated_delta_rule/decode Recurrent ValueKey slots 4"]
    );

    // The built-in kernels refuse what they do not compute rather than compute the plain form.
    let (refused, _) = record(&[], rule);
    assert!(refused.is_err());

    // A trail and request slots are two ways to keep a step's states: not both.
    let both = RecurrentState {
        trail: meta_state(&drafted, tokens, true).trail,
        ..state.clone()
    };
    let (refused, _) = record(&[], || {
        functional::causal_conv1d(
            &meta((tokens, channels), DType::BF16),
            &meta((channels, 4), DType::BF16),
            1,
            true,
            &batch(Phase::Decode, 64, true),
            &both,
            0,
            0,
        )
    });
    assert!(refused.is_err());
}

// ---- The module -------------------------------------------------------------------------------

/// The weights of a gated delta network `mixer` of `config`.
fn weights(config: &GatedDeltaNetConfig) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
    let hidden = config.hidden as usize;
    let channels = config.conv_channels() as usize;
    let heads = config.value_heads as usize;
    let value_width = heads * config.value_dim as usize;
    let filled = |shape: Vec<usize>, seed| {
        let count = shape.iter().product();
        (shape, sequence(count, seed))
    };
    let named = |name, (shape, values): (Vec<usize>, Vec<f32>)| (name, shape, values);

    vec![
        named(
            "mixer.in_proj_qkv.weight",
            filled(vec![channels, hidden], 1),
        ),
        named(
            "mixer.in_proj_z.weight",
            filled(vec![value_width, hidden], 2),
        ),
        named("mixer.in_proj_b.weight", filled(vec![heads, hidden], 3)),
        named("mixer.in_proj_a.weight", filled(vec![heads, hidden], 4)),
        named(
            "mixer.conv1d.weight",
            filled(vec![channels, 1, config.conv_width as usize], 5),
        ),
        named("mixer.A_log", filled(vec![heads], 6)),
        named("mixer.dt_bias", filled(vec![heads], 7)),
        named(
            "mixer.norm.weight",
            filled(vec![config.value_dim as usize], 8),
        ),
        named(
            "mixer.out_proj.weight",
            filled(vec![hidden, value_width], 9),
        ),
    ]
}

/// The weight `name` of `weights`, as an FP32 CPU tensor of `shape`.
fn weight(
    weights: &[(&'static str, Vec<usize>, Vec<f32>)],
    name: &str,
    shape: impl Into<nn::Shape>,
) -> Tensor {
    let (_, _, values) = weights.iter().find(|(stored, ..)| *stored == name).unwrap();
    tensor(values, shape, DType::F32)
}

/// The module is its functions in order, over the two fields of its layer's state: the
/// projections, the convolution, the rule over the convolved heads, the gated norm per value
/// head and the output projection. Value heads twice as wide as the key heads are read out of
/// the convolved row all the same.
#[test]
fn a_gated_delta_net_mixes_its_rows_through_the_slots_state() {
    for value_dim in [4, 8] {
        let config = config(value_dim);
        let directory = tempfile::tempdir().unwrap();
        let weights = weights(&config);
        let checkpoint = checkpoint(directory.path(), DType::F32, &weights);
        let store = CpuWeights::new();
        let loader = WeightLoader::new(&checkpoint, &store, None);
        let network = GatedDeltaNet::load(&config, loader.root().pp("mixer")).unwrap();
        assert_eq!(network.output().n(), 16);

        // Five tokens of one row that starts its sequence in slot 1, and keeps a trail.
        let fields: Vec<(DType, Vec<usize>)> = config
            .state_fields(DType::F32)
            .into_iter()
            .map(|field| (field.dtype, field.dims))
            .collect();
        let fresh = || state([&[0, 5], &[5], &[1], &[4]], &fields, 2, Some(5));
        let decode = batch(Phase::Decode, 64, false);
        let tokens = 5;
        let hidden = tensor(&sequence(tokens * 16, 10), (tokens, 16), DType::F32);

        let mixed_state = fresh();
        let out = network.forward(&hidden, &decode, &mixed_state, 0).unwrap();
        assert_eq!(out.dims(), [tokens, 16]);

        // The same functions, in order, over a state of their own.
        let (channels, value_width) = (config.conv_channels() as usize, 4 * value_dim as usize);
        let project = |x: &Tensor, name: &str, shape: (usize, usize)| {
            functional::linear(x, &weight(&weights, name, shape), None, WeightOrder::NxK).unwrap()
        };
        let reference = fresh();
        let convolved = functional::causal_conv1d(
            &project(&hidden, "mixer.in_proj_qkv.weight", (channels, 16)),
            &weight(&weights, "mixer.conv1d.weight", (channels, 4)),
            1,
            true,
            &decode,
            &reference,
            0,
            0,
        )
        .unwrap();
        let heads = |first: usize, heads: usize, dim: usize| {
            convolved
                .narrow(1, first, heads * dim)
                .unwrap()
                .reshape((tokens, heads, dim))
                .unwrap()
        };
        let core = functional::gated_delta_rule(
            &heads(0, 2, 4),
            &heads(8, 2, 4),
            &heads(16, 4, value_dim as usize),
            &project(&hidden, "mixer.in_proj_a.weight", (4, 16)),
            &project(&hidden, "mixer.in_proj_b.weight", (4, 16)),
            &weight(&weights, "mixer.A_log", 4),
            &weight(&weights, "mixer.dt_bias", 4),
            functional::StateAxes::KeyValue,
            &decode,
            &reference,
            0,
            1,
        )
        .unwrap();
        let normed = functional::gated_rms_norm(
            &core,
            &project(&hidden, "mixer.in_proj_z.weight", (value_width, 16))
                .reshape((tokens, 4, value_dim as usize))
                .unwrap(),
            &weight(&weights, "mixer.norm.weight", value_dim as usize),
            1e-6,
            false,
        )
        .unwrap();
        let expected = project(
            &normed.reshape((tokens, value_width)).unwrap(),
            "mixer.out_proj.weight",
            (16, value_width),
        );
        assert_eq!(
            values(&out),
            values(&expected),
            "value heads of {value_dim}"
        );

        // Both fields advanced as the functions' own state did: the live state, the checkpoint
        // after the fourth token and the trail.
        let trails = |state: &RecurrentState| state.trail.clone().unwrap();
        for field in 0..2 {
            for (mixed, reference) in [
                (&mixed_state.live, &reference.live),
                (&mixed_state.checkpoint, &reference.checkpoint),
                (&trails(&mixed_state), &trails(&reference)),
            ] {
                assert_eq!(values(&mixed[0][field]), values(&reference[0][field]));
            }
        }
        assert!(
            row_of(&mixed_state.checkpoint[0][1], 1)
                .iter()
                .any(|x| *x != 0.0)
        );
    }
}

/// A field's slot is its elements at their whole-byte width; an element type the operator ABI
/// gives no such width has no byte count, and the field says so instead of assuming one.
#[test]
fn a_state_field_states_its_slot_bytes_or_refuses_a_sub_byte_element() {
    let field = |dtype| StateField {
        name: "conv",
        dtype,
        dims: vec![3, 32],
        stepwise: false,
        rows: StateRows::Window { history: 3 },
    };

    assert_eq!(field(DType::BF16).bytes().unwrap(), 3 * 32 * 2);
    assert!(field(DType::F4).bytes().is_err());
}

/// A checkpoint keeps the rows a field holds at zero drafts: all of a field no draft count
/// changes, a window's history before its draft rows, and a ring's first group.
#[test]
fn a_checkpoint_keeps_the_rows_a_field_holds_at_zero_drafts() {
    let field = |dims: Vec<usize>, rows| StateField {
        name: "field",
        dtype: DType::BF16,
        dims,
        stepwise: false,
        rows,
    };

    let whole = field(vec![4, 4, 4], StateRows::Whole);
    assert_eq!(whole.kept_rows(), 4);
    assert_eq!(whole.kept_bytes().unwrap(), whole.bytes().unwrap());

    // A window of three inputs with two draft rows keeps its three inputs.
    let window = field(vec![5, 32], StateRows::Window { history: 3 });
    assert_eq!(window.row_bytes().unwrap(), 32 * 2);
    assert_eq!(window.kept_bytes().unwrap(), 3 * 32 * 2);

    // A ring of two groups of four keeps one group.
    let ring = field(vec![8, 16], StateRows::Ring { group: 4 });
    assert_eq!(ring.kept_bytes().unwrap(), 4 * 16 * 2);
}

#[test]
fn a_gated_delta_net_states_its_fields_and_its_kernels() {
    let config = config(4);
    assert_eq!(config.conv_channels(), 32);
    assert_eq!(
        config.state_fields(DType::BF16),
        [
            StateField {
                name: "conv",
                dtype: DType::BF16,
                dims: vec![3, 32],
                stepwise: false,
                rows: StateRows::Window { history: 3 },
            },
            StateField {
                name: "recurrent",
                dtype: DType::F32,
                dims: vec![4, 4, 4],
                stepwise: false,
                rows: StateRows::Whole,
            },
        ]
    );

    let directory = tempfile::tempdir().unwrap();
    let checkpoint = checkpoint(directory.path(), DType::BF16, &weights(&config));
    let store = MetaWeights::new();
    let loader = WeightLoader::new(&checkpoint, &store, None);
    let network = GatedDeltaNet::load(&config, loader.root().pp("mixer")).unwrap();

    // The heads of the convolved row are views of it, so the forward is the eight launches of
    // its stages and nothing between them.
    let tokens = 8;
    let hidden = meta((tokens, 16), DType::BF16);
    let prefill = batch(Phase::Prefill, 64, true);
    let state = meta_state(&config, tokens, false);
    let (out, Recording { launches, .. }) =
        record(&[], || network.forward(&hidden, &prefill, &state, 0));
    assert_eq!(out.unwrap().dims(), [tokens, 16]);
    assert_eq!(
        operators(&launches),
        [
            "gemm",
            "gemm",
            "gemm",
            "gemm",
            "causal_conv1d",
            "gated_delta_rule",
            "gated_rms_norm",
            "gemm"
        ]
    );
    assert_eq!(launches[5].1, "gated_delta_rule");

    // A state whose layer holds another number of fields is not this network's.
    let mut short = meta_state(&config, tokens, false);
    short.live[0].pop();
    let (refused, _) = record(&[], || network.forward(&hidden, &prefill, &short, 0));
    assert!(refused.unwrap_err().to_string().contains("two expected"));

    // A rank of a tensor-parallel group holds a share of the key heads and of the value heads
    // they serve, so the split divides the key heads.
    let halves = GatedDeltaNetConfig {
        split: Split::new(2, 1).unwrap(),
        ..config
    };
    assert_eq!(halves.conv_channels(), config.conv_channels() / 2);
    assert_eq!(halves.state_fields(DType::BF16)[1].dims[0], 2);
    assert!(GatedDeltaNet::load(&halves, loader.root().pp("mixer")).is_ok());

    let thirds = GatedDeltaNetConfig {
        split: Split::new(3, 0).unwrap(),
        ..config
    };
    let refused = GatedDeltaNet::load(&thirds, loader.root().pp("mixer"));
    assert!(
        refused
            .err()
            .unwrap()
            .to_string()
            .contains("does not hold a share")
    );

    let ungrouped = GatedDeltaNetConfig {
        value_heads: 3,
        ..config
    };
    assert!(GatedDeltaNet::load(&ungrouped, loader.root().pp("mixer")).is_err());

    // The convolved row is whole heads of both widths, so each run of heads is a view of it.
    let uneven = GatedDeltaNetConfig {
        value_dim: 6,
        ..config
    };
    let refused = GatedDeltaNet::load(&uneven, loader.root().pp("mixer"));
    assert!(
        refused
            .err()
            .unwrap()
            .to_string()
            .contains("do not both divide")
    );
}
