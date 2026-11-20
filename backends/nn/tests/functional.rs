//! The functions of `nn::functional`: their arithmetic on CPU tensors against each formula written
//! out in loops, and the kernels they state under a meta context.
//!
//! Nothing here touches a GPU: a CPU tensor is computed by the function's formula, and a meta
//! context launches nothing.

// The helpers below unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]

use nn::functional::{self, WeightOrder};
use nn::{DType, Device, Tensor};
use nn_testing::{Recording, assert_close, meta, record, sequence, tensor, values};

/// The tolerance of an FP32 result against a reference accumulated in another order.
const F32_TOLERANCE: f32 = 2e-5;

/// `rows` rows of `width` values each, as `[rows, width]` nested for a loop to read.
fn rows_of(values: &[f32], width: usize) -> Vec<&[f32]> {
    values.chunks(width).collect()
}

// ---- Normalization ----------------------------------------------------------------------------

/// One row normalized by its root mean square and scaled by `gain`.
fn rms_row(row: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    let mean_square = row.iter().map(|value| value * value).sum::<f32>() / row.len() as f32;
    let scale = 1.0 / (mean_square + eps).sqrt();

    row.iter()
        .zip(gain)
        .map(|(value, gain)| value * scale * gain)
        .collect()
}

#[test]
fn rms_norm_scales_each_row_by_its_root_mean_square_and_its_gain() {
    let (x, weight) = (sequence(3 * 8, 1), sequence(8, 2));
    let eps = 1e-6;

    let plain = functional::rms_norm(
        &tensor(&x, (3, 8), DType::F32),
        &tensor(&weight, 8, DType::F32),
        eps,
        false,
        DType::F32,
    )
    .unwrap();
    let expected: Vec<f32> = rows_of(&x, 8)
        .iter()
        .flat_map(|row| rms_row(row, &weight, eps))
        .collect();
    assert_close(&values(&plain), &expected, F32_TOLERANCE);

    // A zero-centred weight scales by one plus itself.
    let centred = functional::rms_norm(
        &tensor(&x, (3, 8), DType::F32),
        &tensor(&weight, 8, DType::F32),
        eps,
        true,
        DType::F32,
    )
    .unwrap();
    let gain: Vec<f32> = weight.iter().map(|weight| 1.0 + weight).collect();
    let expected: Vec<f32> = rows_of(&x, 8)
        .iter()
        .flat_map(|row| rms_row(row, &gain, eps))
        .collect();
    assert_close(&values(&centred), &expected, F32_TOLERANCE);
}

#[test]
fn rms_norm_reads_leading_axes_as_rows_and_narrows_into_its_output_type() {
    let (x, weight) = (sequence(2 * 3 * 4, 3), sequence(4, 4));
    let narrowed = functional::rms_norm(
        &tensor(&x, (2, 3, 4), DType::F32),
        &tensor(&weight, 4, DType::F32),
        1e-5,
        false,
        DType::BF16,
    )
    .unwrap();

    assert_eq!(narrowed.dims(), [2, 3, 4]);
    assert_eq!(narrowed.dtype(), DType::BF16);

    // The FP32 formula, rounded once into BF16.
    let expected: Vec<f32> = rows_of(&x, 4)
        .iter()
        .flat_map(|row| rms_row(row, &weight, 1e-5))
        .collect();
    assert_close(
        &values(&narrowed),
        &values(&tensor(&expected, (2, 3, 4), DType::BF16)),
        1.0 / 128.0,
    );

    // No kernel adds the one of a zero-centred gain while it narrows.
    let refused = functional::rms_norm(
        &tensor(&x, (2, 3, 4), DType::F32),
        &tensor(&weight, 4, DType::F32),
        1e-5,
        true,
        DType::BF16,
    );
    assert!(refused.unwrap_err().to_string().contains("zero-centred"));
}

#[test]
fn a_normalization_refuses_a_weight_of_another_width() {
    let x = tensor(&sequence(2 * 8, 12), (2, 8), DType::F32);
    let wrong = tensor(&sequence(6, 13), 6, DType::F32);

    assert!(matches!(
        functional::rms_norm(&x, &wrong, 1e-6, false, DType::F32),
        Err(nn::Error::Shape { .. })
    ));
}

// ---- Linear -----------------------------------------------------------------------------------

/// `x · weightᵀ + bias`, `weight` stored `[n, k]`.
fn project(x: &[f32], weight: &[f32], bias: Option<&[f32]>, k: usize) -> Vec<f32> {
    let n = weight.len() / k;

    rows_of(x, k)
        .iter()
        .flat_map(|row| {
            (0..n).map(|column| {
                let product: f32 = row
                    .iter()
                    .zip(&weight[column * k..][..k])
                    .map(|(x, weight)| x * weight)
                    .sum();
                product + bias.map_or(0.0, |bias| bias[column])
            })
        })
        .collect()
}

#[test]
fn linear_multiplies_the_rows_by_the_weight_in_either_order() {
    let (x, weight, bias) = (sequence(3 * 4, 22), sequence(5 * 4, 23), sequence(5, 24));
    let input = tensor(&x, (3, 4), DType::F32);

    let stored = tensor(&weight, (5, 4), DType::F32);
    let out = functional::linear(
        &input,
        &stored,
        Some(&tensor(&bias, 5, DType::F32)),
        WeightOrder::NxK,
    )
    .unwrap();
    assert_eq!(out.dims(), [3, 5]);
    assert_close(
        &values(&out),
        &project(&x, &weight, Some(&bias), 4),
        F32_TOLERANCE,
    );

    // The same matrix with the contraction axis first.
    let transposed = stored.t().unwrap().contiguous().unwrap();
    let out = functional::linear(&input, &transposed, None, WeightOrder::KxN).unwrap();
    assert_close(&values(&out), &project(&x, &weight, None, 4), F32_TOLERANCE);

    // Leading axes count rows.
    let batched = functional::linear(
        &tensor(&x, (1, 3, 4), DType::F32),
        &stored,
        None,
        WeightOrder::NxK,
    )
    .unwrap();
    assert_eq!(batched.dims(), [1, 3, 5]);

    let refused = functional::linear(&input, &stored, None, WeightOrder::KxN);
    assert!(matches!(refused, Err(nn::Error::Shape { .. })));
}

// ---- Embedding --------------------------------------------------------------------------------

#[test]
fn embedding_gathers_the_shard_s_rows_and_zeros_the_tokens_outside_it() {
    // Rows 10..14 of a vocabulary: row `r` holds `r` and `-r`.
    let table: Vec<f32> = (10..14)
        .flat_map(|row| [row as f32, -(row as f32)])
        .collect();
    let ids = Tensor::new(&[12_u32, 3, 13, 14, 10, 4_000_000_000], &Device::Cpu).unwrap();

    let rows = functional::embedding(&ids, &tensor(&table, (4, 2), DType::F32), 10).unwrap();
    assert_eq!(rows.dims(), [6, 2]);
    assert_eq!(
        values(&rows),
        [
            12.0, -12.0, 0.0, 0.0, 13.0, -13.0, 0.0, 0.0, 10.0, -10.0, 0.0, 0.0
        ]
    );

    // A rank past the vocabulary's end holds no row.
    let empty = Tensor::zeros((0, 2), DType::F32, &Device::Cpu).unwrap();
    let rows = functional::embedding(&ids, &empty, 16).unwrap();
    assert_eq!(values(&rows), [0.0; 12]);
}

// ---- Kernels stated under a meta context ------------------------------------------------------

#[test]
fn the_normalizations_state_their_kernels() {
    let (output, Recording { launches, .. }) = record(&[], || {
        let x = meta((5, 8), DType::BF16);
        let weight = meta(8, DType::BF16);

        let plain = functional::rms_norm(&x, &weight, 1e-6, false, DType::BF16)?;
        let centred = functional::rms_norm(&x, &weight, 1e-6, true, DType::BF16)?;
        let stream = meta((5, 8), DType::F32);
        let narrowed =
            functional::rms_norm(&stream, &meta(8, DType::F32), 1e-6, false, DType::BF16)?;

        Ok([plain, centred, narrowed].map(|tensor| (tensor.dims().to_vec(), tensor.dtype())))
    });

    assert_eq!(output.unwrap(), [(); 3].map(|()| (vec![5, 8], DType::BF16)));
    assert_eq!(
        launches,
        [
            ("rms_norm", "rms_norm"),
            ("rms_norm", "rms_norm"),
            ("weighted_rms_norm", "weighted_rms_norm"),
        ]
        .map(|(operator, key)| (std::borrow::Cow::Borrowed(operator), key.to_owned()))
    );
}

#[test]
fn the_dense_projection_and_embedding_state_their_kernels() {
    let (output, Recording { launches, .. }) = record(&[], || {
        let x = meta((7, 64), DType::BF16);
        let dense = functional::linear(
            &x,
            &meta((8, 64), DType::BF16),
            Some(&meta(8, DType::BF16)),
            WeightOrder::NxK,
        )?;
        let rows = functional::embedding(&meta(5, DType::U32), &meta((16, 8), DType::BF16), 32)?;

        Ok((dense.dims().to_vec(), rows.dims().to_vec()))
    });

    assert_eq!(output.unwrap(), (vec![7, 8], vec![5, 8]));
    assert_eq!(
        launches,
        [("gemm", "gemm"), ("embedding", "embedding")]
            .map(|(operator, key)| (std::borrow::Cow::Borrowed(operator), key.to_owned()))
    );
}
