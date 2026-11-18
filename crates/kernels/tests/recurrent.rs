//! The recurrent kernels on the device: the causal convolution and the gated delta rule, in its
//! recurrent walk and its chunked form, against the CPU's computation of the same functions over
//! the same slots, checkpoints and trail.

// The checks unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]

mod support;

use nn::{DType, Device, NO_SLOT, Phase, RecurrentState, Tensor, TokenBatch};

/// The widths of the checks: a convolution of four taps over 64 channels, and a rule of two key
/// heads serving four value heads, every head 128 wide (two programs' value blocks), in slots of
/// one recurrent layer of two fields.
const CHANNELS: usize = 64;
const WIDTH: usize = 4;
const KEY_HEADS: usize = 2;
const VALUE_HEADS: usize = 4;
const KEY_DIM: usize = 128;
const VALUE_DIM: usize = 128;
const SLOTS: usize = 3;

/// `count` values of a fixed pattern, as an FP32 CPU tensor of `shape`.
fn values(count: usize, phase: f32, shape: impl Into<nn::Shape>) -> Tensor {
    let data: Vec<f32> = (0..count)
        .map(|index| (index as f32 * 0.29 + phase).sin() * 0.8)
        .collect();
    Tensor::from_vec(data, shape, &Device::Cpu).unwrap()
}

/// A U32 CPU column.
fn column(values: &[u32]) -> Tensor {
    Tensor::from_slice(values, values.len(), &Device::Cpu).unwrap()
}

/// A batch's state columns: each row's packed offsets, lengths, slots and checkpoints.
type Columns<'a> = [&'a [u32]; 4];

/// The CPU state of one layer over [`SLOTS`] slots: the rows' offsets, lengths, slots and
/// checkpoints, the window and the matrix fields with the slots' prior contents, and a trail of
/// `trail` tokens when the batch keeps one.
fn state(rows: Columns<'_>, trail: Option<usize>) -> RecurrentState {
    let fields = |leading: usize, phase: f32| {
        vec![
            values(
                leading * (WIDTH - 1) * CHANNELS,
                phase,
                (leading, WIDTH - 1, CHANNELS),
            ),
            values(
                leading * VALUE_HEADS * KEY_DIM * VALUE_DIM,
                phase + 1.0,
                (leading, VALUE_HEADS, KEY_DIM, VALUE_DIM),
            ),
        ]
    };

    RecurrentState {
        query_offsets: column(rows[0]),
        seq_lens: column(rows[1]),
        slots: column(rows[2]),
        checkpoints: column(rows[3]),
        live: vec![fields(SLOTS, 0.5)],
        checkpoint: vec![
            fields(SLOTS, 0.0)
                .iter()
                .map(|field| field.zeros_like().unwrap())
                .collect(),
        ],
        trail: trail.map(|tokens| {
            vec![
                fields(tokens, 0.0)
                    .iter()
                    .map(|field| field.zeros_like().unwrap())
                    .collect(),
            ]
        }),
        verify: None,
    }
}

/// `state` with every tensor copied to the bench's device.
fn upload(bench: &mut support::Bench, state: &RecurrentState) -> RecurrentState {
    let mut layers = |buffers: &[Vec<Tensor>]| -> Vec<Vec<Tensor>> {
        buffers
            .iter()
            .map(|fields| fields.iter().map(|field| bench.upload(field)).collect())
            .collect()
    };
    let (live, checkpoint) = (layers(&state.live), layers(&state.checkpoint));
    let trail = state.trail.as_deref().map(&mut layers);

    RecurrentState {
        query_offsets: bench.upload(&state.query_offsets),
        seq_lens: bench.upload(&state.seq_lens),
        slots: bench.upload(&state.slots),
        checkpoints: bench.upload(&state.checkpoints),
        live,
        checkpoint,
        trail,
        verify: None,
    }
}

/// A batch of `phase` over pages of 64 tokens; the recurrent functions read nothing else of it.
fn batch(phase: Phase) -> TokenBatch {
    let column = |dtype| Tensor::zeros(1, dtype, &Device::Cpu).unwrap();

    TokenBatch {
        positions: column(DType::I32),
        slot_mapping: column(DType::U32),
        seq_lens: column(DType::U32),
        query_offsets: column(DType::U32),
        logits_rows: column(DType::U32),
        phase,
        page_size: 64,
        num_tokens: 1,
        max_kv_len: 4096,
        draft_lens: None,
        rope_positions: None,
        live_tokens: None,
        token_ids: None,
        token_history: None,
    }
}

/// Asserts that every buffer of `got`, a device state, is within `tolerance` of `expected`'s.
fn assert_state(
    bench: &support::Bench,
    got: &RecurrentState,
    expected: &RecurrentState,
    tolerance: f32,
) {
    let mut pairs = vec![
        ("live", &got.live, &expected.live),
        ("checkpoint", &got.checkpoint, &expected.checkpoint),
    ];
    if let (Some(got), Some(expected)) = (&got.trail, &expected.trail) {
        pairs.push(("trail", got, expected));
    }
    for (name, got, expected) in pairs {
        for (field, (got, expected)) in got[0].iter().zip(&expected[0]).enumerate() {
            let difference = support::max_difference(&bench.download(got), expected);
            assert!(
                difference <= tolerance,
                "field {field} of the {name} buffers: {difference}"
            );
        }
    }
}

#[test]
fn the_convolution_continues_each_row_as_the_cpu_does() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // Seven tokens: a row of three that starts its sequence in slot 1 and keeps a checkpoint
    // after its second token, a row of two that continues slot 0, a padding row of one, and the
    // bucket's last token, which no row names; the batch keeps a trail.
    let rows: Columns<'_> = [&[0, 3, 5, 6], &[3, 9, 1], &[1, 0, NO_SLOT], &[2, 0, 0]];
    let tokens = 7;
    let x = values(tokens * CHANNELS, 2.0, (tokens, CHANNELS));
    let weight = values(CHANNELS * WIDTH, 3.0, (CHANNELS, WIDTH));
    let convolve = |x: &Tensor, weight: &Tensor, batch: &TokenBatch, state: &RecurrentState| {
        nn::functional::causal_conv1d(x, weight, 1, true, batch, state, 0, 0)
    };

    let expected = state(rows, Some(tokens));
    let out = convolve(&x, &weight, &batch(Phase::Decode), &expected).unwrap();

    let device = upload(&mut bench, &state(rows, Some(tokens)));
    let (x, weight) = (bench.upload(&x), bench.upload(&weight));
    let decode = batch(Phase::Decode);
    let got = bench.run(|| convolve(&x, &weight, &decode, &device));

    let tolerance = 1e-5;
    let difference = support::max_difference(&bench.download(&got), &out);
    assert!(difference <= tolerance, "the convolution: {difference}");
    assert_state(&bench, &device, &expected, tolerance);
}

/// The rule's inputs over `tokens` tokens: one row of every head, `[tokens, heads, 128]` (the
/// queries, the keys and the values are runs of its heads), the gates' inputs and each head's
/// parameters.
fn rule_inputs(tokens: usize) -> [Tensor; 5] {
    let heads = 2 * KEY_HEADS + VALUE_HEADS;
    [
        values(tokens * heads * KEY_DIM, 4.0, (tokens, heads, KEY_DIM)),
        values(tokens * VALUE_HEADS, 5.0, (tokens, VALUE_HEADS)),
        values(tokens * VALUE_HEADS, 6.0, (tokens, VALUE_HEADS)),
        values(VALUE_HEADS, 7.0, VALUE_HEADS),
        values(VALUE_HEADS, 8.0, VALUE_HEADS),
    ]
}

/// The gated delta rule of `inputs` over the matrix field of `state`, the queries, keys and values
/// read as views of the one row of heads.
fn rule(inputs: &[Tensor; 5], batch: &TokenBatch, state: &RecurrentState) -> nn::Result<Tensor> {
    let [heads, a, b, a_log, dt_bias] = inputs;
    nn::functional::gated_delta_rule(
        &heads.narrow(1, 0, KEY_HEADS)?,
        &heads.narrow(1, KEY_HEADS, KEY_HEADS)?,
        &heads.narrow(1, 2 * KEY_HEADS, VALUE_HEADS)?,
        a,
        b,
        a_log,
        dt_bias,
        nn::functional::StateAxes::KeyValue,
        batch,
        state,
        0,
        1,
    )
}

#[test]
fn the_rule_walks_a_decode_and_solves_a_prefill_as_the_cpu_does() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // A decode of three rows of one or two tokens, one of them padding, keeping a trail; and a
    // prefill of a row of 70 tokens from the start of its sequence, checkpointed at the page
    // boundary 64, and a row of 10 continuing slot 0 at position 64.
    let cases: [(Phase, Columns<'_>, Option<usize>, f32); 2] = [
        (
            Phase::Decode,
            [&[0, 2, 3, 4], &[6, 1, 9], &[1, 0, NO_SLOT], &[0, 0, 0]],
            Some(4),
            1e-4,
        ),
        // The chunked form's products are split TF32 products on the tensor cores.
        (
            Phase::Prefill,
            [&[0, 70, 80], &[70, 74], &[1, 0], &[64, 0]],
            None,
            2e-3,
        ),
    ];
    for (phase, rows, trail, tolerance) in cases {
        let tokens = (*rows[0].last().unwrap()) as usize;
        let inputs = rule_inputs(tokens);
        let expected = state(rows, trail);
        let out = rule(&inputs, &batch(phase), &expected).unwrap();

        let device = upload(&mut bench, &state(rows, trail));
        let device_inputs = inputs.each_ref().map(|input| bench.upload(input));
        let step = batch(phase);
        let got = bench.run(|| rule(&device_inputs, &step, &device));

        let difference = support::max_difference(&bench.download(&got), &out);
        assert!(
            difference <= tolerance,
            "the {phase:?} rule's output: {difference}"
        );
        assert_state(&bench, &device, &expected, tolerance);
    }
}
