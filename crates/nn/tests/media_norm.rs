//! The normalizations fused with a residual update or a modulation, the per-frame group
//! normalization, and the blocks built from them: their arithmetic on CPU tensors against each
//! formula written out in loops, and the kernels they state under a meta context.
//!
//! Nothing here touches a GPU.

// The helpers below unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]

use nn::functional::{self};
use nn::{DType, Device, Tensor};
use nn_testing::{Recording, assert_close, meta, record, sequence, tensor, values};

/// The tolerance of an FP32 result against a reference accumulated in another order.
const F32_TOLERANCE: f32 = 2e-5;

/// `value` rounded into BF16, to nearest even, as the library's conversion rounds it.
fn bf16(value: f32) -> f32 {
    values(&tensor(&[value], 1, DType::BF16))[0]
}

/// A column of `U32` parameter rows.
fn parameter_rows(rows: &[u32]) -> Tensor {
    Tensor::from_slice(rows, rows.len(), &Device::Cpu).unwrap()
}

// ---- Scaled residual --------------------------------------------------------------------------

/// The FP32 sum `hidden + (update + bias) · scale`, row by row.
fn scaled_sum(hidden: &[f32], update: &[f32], bias: &[f32], scale: &[f32]) -> Vec<f32> {
    let width = bias.len();

    hidden
        .iter()
        .zip(update)
        .enumerate()
        .map(|(index, (hidden, update))| {
            let column = index % width;
            hidden + (update + bias[column]) * scale[column % scale.len()]
        })
        .collect()
}

#[test]
fn a_scaled_residual_rms_norm_updates_the_stream_and_normalizes_its_sum() {
    let (hidden, update) = (sequence(3 * 8, 1), sequence(3 * 8, 2));
    let (bias, scale, weight) = (sequence(8, 3), sequence(8, 4), sequence(8, 5));
    let eps = 1e-6;

    let stream = tensor(&hidden, (3, 8), DType::F32);
    let (normalized, updated) = functional::scaled_residual_rms_norm_(
        stream.clone(),
        &tensor(&update, (3, 8), DType::F32),
        Some(&tensor(&bias, 8, DType::F32)),
        &tensor(&scale, 8, DType::F32),
        &tensor(&weight, 8, DType::F32),
        eps,
    )
    .unwrap();

    let sum = scaled_sum(&hidden, &update, &bias, &scale);
    let expected: Vec<f32> = sum
        .chunks(8)
        .flat_map(|row| {
            let mean_square = row.iter().map(|value| value * value).sum::<f32>() / 8.0;
            let scale = 1.0 / (mean_square + eps).sqrt();
            row.iter()
                .zip(&weight)
                .map(move |(value, weight)| value * scale * weight)
        })
        .collect();
    assert_close(&values(&normalized), &expected, F32_TOLERANCE);

    // The stream is written in place: the caller's tensor holds the sum.
    assert_close(&values(&updated), &sum, F32_TOLERANCE);
    assert_eq!(values(&stream), values(&updated));

    // One scale for the whole stream broadcasts, and a strided stream has no rows to write.
    let (_, updated) = functional::scaled_residual_rms_norm_(
        tensor(&hidden, (3, 8), DType::F32),
        &tensor(&update, (3, 8), DType::F32),
        None,
        &tensor(&[0.5], 1, DType::F32),
        &tensor(&weight, 8, DType::F32),
        eps,
    )
    .unwrap();
    assert_close(
        &values(&updated),
        &scaled_sum(&hidden, &update, &[0.0; 8], &[0.5]),
        F32_TOLERANCE,
    );

    let strided = tensor(&hidden, (8, 3), DType::F32).t().unwrap();
    let refused = functional::scaled_residual_rms_norm_(
        strided,
        &tensor(&update, (3, 8), DType::F32),
        None,
        &tensor(&scale, 8, DType::F32),
        &tensor(&weight, 8, DType::F32),
        eps,
    );
    assert!(refused.unwrap_err().to_string().contains("in place"));
}

/// The stream stores the sum rounded once, and the normalization reads the sum before that
/// rounding and writes the update's narrower type.
#[test]
fn a_scaled_residual_rms_norm_keeps_the_stream_s_type_and_writes_the_update_s() {
    let (hidden, update) = (sequence(2 * 4, 6), sequence(2 * 4, 7));
    let (scale, weight) = (sequence(4, 8), sequence(4, 9));

    let narrow_update = tensor(&update, (2, 4), DType::BF16);
    let (normalized, stream) = functional::scaled_residual_rms_norm_(
        tensor(&hidden, (2, 4), DType::F32),
        &narrow_update,
        None,
        &tensor(&scale, 4, DType::F32),
        &tensor(&weight, 4, DType::F32),
        1e-6,
    )
    .unwrap();
    assert_eq!(
        (stream.dtype(), normalized.dtype()),
        (DType::F32, DType::BF16)
    );

    let sum = scaled_sum(&hidden, &values(&narrow_update), &[0.0; 4], &scale);
    assert_close(&values(&stream), &sum, F32_TOLERANCE);
}

#[test]
fn a_scaled_residual_layer_norm_leaves_the_stream_as_it_was() {
    let (hidden, update) = (sequence(3 * 8, 10), sequence(3 * 8, 11));
    let (scale, weight, bias) = (sequence(8, 12), sequence(8, 13), sequence(8, 14));
    let eps = 1e-5;

    let stream = tensor(&hidden, (3, 8), DType::F32);
    let normalized = functional::scaled_residual_layer_norm(
        &stream,
        &tensor(&update, (3, 8), DType::F32),
        None,
        &tensor(&scale, 8, DType::F32),
        &tensor(&weight, 8, DType::F32),
        &tensor(&bias, 8, DType::F32),
        eps,
    )
    .unwrap();

    let expected: Vec<f32> = scaled_sum(&hidden, &update, &[0.0; 8], &scale)
        .chunks(8)
        .flat_map(|row| {
            let mean = row.iter().sum::<f32>() / 8.0;
            let variance = row.iter().map(|value| (value - mean).powi(2)).sum::<f32>() / 8.0;
            let scale = 1.0 / (variance + eps).sqrt();
            row.iter()
                .zip(weight.iter().zip(&bias))
                .map(move |(value, (weight, bias))| (value - mean) * scale * weight + bias)
                .collect::<Vec<f32>>()
        })
        .collect();
    assert_close(&values(&normalized), &expected, F32_TOLERANCE);
    assert_eq!(values(&stream), hidden);
}

// ---- Modulation -------------------------------------------------------------------------------

/// The modulated normalization of one BF16 row by its parameter row's scale and shift, every
/// step rounded into BF16 where the kernel rounds.
fn modulated_row(row: &[f32], weight: &[f32], scale: &[f32], shift: &[f32], eps: f32) -> Vec<f32> {
    let mean_square = row.iter().map(|value| value * value).sum::<f32>() / row.len() as f32;
    let rsqrt = 1.0 / (mean_square + eps).sqrt();

    (0..row.len())
        .map(|column| {
            let normalized = bf16(row[column] * rsqrt * weight[column]);
            let factor = bf16(1.0 + scale[column]);
            bf16(bf16(normalized * factor) + shift[column])
        })
        .collect()
}

#[test]
fn a_modulated_rms_norm_rounds_each_step_into_the_activation_type() {
    const WIDTH: usize = 4;
    let narrow = |values: &[f32], shape: (usize, usize)| tensor(values, shape, DType::BF16);

    // A table of three parameter rows of two vectors each: shift, then scale.
    let table = narrow(&sequence(3 * 2 * WIDTH, 15), (3, 2 * WIDTH));
    let (shift, scale) = (
        table.narrow(1, 0, WIDTH).unwrap(),
        table.narrow(1, WIDTH, WIDTH).unwrap(),
    );
    let x = narrow(&sequence(4 * WIDTH, 16), (4, WIDTH));
    let weight = tensor(&sequence(WIDTH, 17), WIDTH, DType::BF16);
    let rows = [2_u32, 0, 2, 1];

    let out = functional::modulated_rms_norm(
        &x,
        &weight,
        &shift,
        &scale,
        &parameter_rows(&rows),
        1e-6,
        DType::BF16,
    )
    .unwrap();

    let (x, weight, table) = (values(&x), values(&weight), values(&table));
    let expected: Vec<f32> = rows
        .iter()
        .enumerate()
        .flat_map(|(row, parameter)| {
            let vectors = &table[*parameter as usize * 2 * WIDTH..][..2 * WIDTH];
            modulated_row(
                &x[row * WIDTH..][..WIDTH],
                &weight,
                &vectors[WIDTH..],
                &vectors[..WIDTH],
                1e-6,
            )
        })
        .collect();
    assert_close(&values(&out), &expected, 1.0 / 128.0);

    // The parameter rows are 32-bit unsigned indices, one per activation row.
    let signed = Tensor::from_slice(&[0_i64; 4], 4, &Device::Cpu).unwrap();
    let narrow_x = narrow(&x, (4, WIDTH));
    let narrow_weight = tensor(&weight, WIDTH, DType::BF16);
    for wrong in [signed, parameter_rows(&[0, 1])] {
        assert!(
            functional::modulated_rms_norm(
                &narrow_x,
                &narrow_weight,
                &shift,
                &scale,
                &wrong,
                1e-6,
                DType::BF16
            )
            .is_err()
        );
    }
}

#[test]
fn a_gated_modulated_rms_norm_stores_the_sum_over_its_update() {
    const WIDTH: usize = 4;
    let narrow = |values: &[f32], shape: (usize, usize)| tensor(values, shape, DType::BF16);

    let table = narrow(&sequence(2 * 3 * WIDTH, 18), (2, 3 * WIDTH));
    let vector = |index: usize| table.narrow(1, index * WIDTH, WIDTH).unwrap();
    let (hidden, update) = (
        narrow(&sequence(3 * WIDTH, 19), (3, WIDTH)),
        narrow(&sequence(3 * WIDTH, 20), (3, WIDTH)),
    );
    let weight = tensor(&sequence(WIDTH, 21), WIDTH, DType::BF16);
    let rows = [1_u32, 0, 1];
    let update_values = values(&update);

    let (normalized, sum) = functional::modulated_rms_norm_(
        update.clone(),
        &hidden,
        &vector(2),
        &weight,
        &vector(0),
        &vector(1),
        &parameter_rows(&rows),
        1e-6,
        DType::BF16,
    )
    .unwrap();

    // The gated update rounds, then the sum rounds, and the normalization reads that sum.
    let (hidden, weight, table) = (values(&hidden), values(&weight), values(&table));
    let mut expected_sum = Vec::new();
    let mut expected = Vec::new();
    for (row, parameter) in rows.iter().enumerate() {
        let vectors = &table[*parameter as usize * 3 * WIDTH..][..3 * WIDTH];
        let residual: Vec<f32> = (0..WIDTH)
            .map(|column| {
                let gated = bf16(vectors[2 * WIDTH + column] * update_values[row * WIDTH + column]);
                bf16(hidden[row * WIDTH + column] + gated)
            })
            .collect();

        expected.extend(modulated_row(
            &residual,
            &weight,
            &vectors[WIDTH..2 * WIDTH],
            &vectors[..WIDTH],
            1e-6,
        ));
        expected_sum.extend(residual);
    }
    assert_close(&values(&sum), &expected_sum, 1.0 / 128.0);
    assert_close(&values(&normalized), &expected, 1.0 / 128.0);

    // The update is spent: the kernel stores the sum over it.
    assert_eq!(values(&update), values(&sum));
}

#[test]
fn the_fused_normalizations_state_their_kernels() {
    let (stream, update) = (meta((3, 16), DType::BF16), meta((3, 16), DType::BF16));
    let vector = || meta(16, DType::BF16);
    let (weight, scale, bias) = (vector(), vector(), vector());

    let (output, Recording { launches, .. }) = record(&[], || {
        let (normalized, stream) =
            functional::scaled_residual_rms_norm_(stream, &update, None, &scale, &weight, 1e-6)?;
        functional::scaled_residual_layer_norm(
            &stream,
            &normalized,
            Some(&bias),
            &scale,
            &weight,
            &bias,
            1e-6,
        )
    });
    assert_eq!(output.unwrap().dims(), [3, 16]);
    assert_eq!(
        launches,
        [
            ("scaled_residual_rms_norm", "scaled_residual_rms_norm"),
            ("scaled_residual_layer_norm", "scaled_residual_layer_norm"),
        ]
        .map(|(operator, key)| (std::borrow::Cow::Borrowed(operator), key.to_owned()))
    );

    // The vectors of a modulation are column windows of one table, so the kernel is told the
    // table's row stride; the gated form also stores the sum it normalized.
    let table = meta((4, 3 * 16), DType::BF16);
    let rows = meta(3, DType::U32);
    let (output, Recording { launches, .. }) = record(&[], || {
        let window = |index: usize| table.narrow(1, index * 16, 16);
        let hidden = meta((3, 16), DType::BF16);

        let normalized = functional::modulated_rms_norm(
            &hidden,
            &weight,
            &window(0)?,
            &window(1)?,
            &rows,
            1e-6,
            DType::BF16,
        )?;
        functional::modulated_rms_norm_(
            normalized,
            &hidden,
            &window(2)?,
            &weight,
            &window(0)?,
            &window(1)?,
            &rows,
            1e-6,
            DType::BF16,
        )
    });
    let (normalized, sum) = output.unwrap();
    assert_eq!(
        (normalized.dims(), sum.dims()),
        (&[3, 16][..], &[3, 16][..])
    );

    // Both calls resolve to the built-in kernel at the operator's name.
    assert_eq!(
        launches,
        [
            ("modulated_rms_norm", "modulated_rms_norm"),
            ("modulated_rms_norm", "modulated_rms_norm"),
        ]
        .map(|(operator, key)| (std::borrow::Cow::Borrowed(operator), key.to_owned()))
    );
}

// ---- Frames -----------------------------------------------------------------------------------

// ---- AdaLN ------------------------------------------------------------------------------------
