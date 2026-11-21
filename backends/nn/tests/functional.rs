//! The functions of `nn::functional`: their arithmetic on CPU tensors against each formula written
//! out in loops, and the kernels they state under a meta context.
//!
//! Nothing here touches a GPU: a CPU tensor is computed by the function's formula, and a meta
//! context launches nothing.

// The helpers below unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]

use nn::functional::{self, WeightOrder};
use nn::DType;
use nn_testing::{Recording, assert_close, meta, record, sequence, tensor, values};

/// The tolerance of an FP32 result against a reference accumulated in another order.
const F32_TOLERANCE: f32 = 2e-5;

/// `rows` rows of `width` values each, as `[rows, width]` nested for a loop to read.
fn rows_of(values: &[f32], width: usize) -> Vec<&[f32]> {
    values.chunks(width).collect()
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

// ---- Kernels stated under a meta context ------------------------------------------------------

#[test]
fn the_dense_projection_states_its_kernel() {
    let (output, Recording { launches, .. }) = record(&[], || {
        let x = meta((7, 64), DType::BF16);
        let dense = functional::linear(
            &x,
            &meta((8, 64), DType::BF16),
            Some(&meta(8, DType::BF16)),
            WeightOrder::NxK,
        )?;

        Ok(dense.dims().to_vec())
    });

    assert_eq!(output.unwrap(), vec![7, 8]);
    assert_eq!(
        launches,
        [("gemm", "gemm")].map(|(operator, key)| (std::borrow::Cow::Borrowed(operator), key.to_owned()))
    );
}
