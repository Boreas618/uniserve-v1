#![cfg(test)]

//! The dense product's kernel on the device, against the product computed on the CPU.
//!
//! The bound is the dot-product bound of a contraction of `k` mixed-sign terms accumulated in
//! FP32 and rounded once into the output, held against the output's largest magnitude:
//! `2·γ_k(u_f32)·√k + u_out`. A kernel that split the contraction into pieces accumulated in
//! BF16 fails it. The cases are the served form and the call's two runtime words: a bias, and a
//! factor `alpha` over an input whose rows are wider than the contraction, as a fused activation
//! leaves them.

use crate::support;

use nn::{DType, Device, Tensor};
use ops::gemm::{Args, Gemm, WeightOrder};

/// The product's extents.
const M: usize = 128;
const N: usize = 4096;
const K: usize = 2048;

/// `count` standard-normal values of a fixed seed (xorshift and Box–Muller).
fn normal(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut uniform = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    (0..count)
        .map(|_| {
            let (u, v) = (uniform(), uniform());
            ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
        })
        .collect()
}

/// `rows × columns` normal values as BF16 on the CPU.
fn matrix(rows: usize, columns: usize, seed: u64) -> Tensor {
    Tensor::from_vec(normal(rows * columns, seed), (rows, columns), &Device::Cpu)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap()
}

/// The unit roundoff of FP32 and of BF16.
const U_F32: f64 = 5.960_464_477_539_063e-8;
const U_BF16: f64 = 3.906_25e-3;

/// The relative bound of a `k`-term FP32 contraction rounded once into BF16.
fn bound(k: usize) -> f64 {
    let terms = k as f64 * U_F32;
    let gamma = terms / (1.0 - terms);
    2.0 * gamma * (k as f64).sqrt() + U_BF16
}

#[test]
fn the_product_is_within_the_dot_bound_of_the_exact_one() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (biased, alpha, row_stride) in [(false, 1.0_f32, K), (true, 1.0, K), (false, 0.5, 2080)] {
        let storage = matrix(M, row_stride, 1);
        let x = storage.narrow(1, 0, K).unwrap();
        // The weight stored `[n, k]`, as a checkpoint stores a projection.
        let weight = matrix(N, K, 2);
        let bias = matrix(1, N, 3).flatten_all().unwrap();

        let wide = |tensor: &Tensor| tensor.to_dtype(DType::F32).unwrap();
        let mut expected =
            (wide(&x).matmul(&wide(&weight).t().unwrap()).unwrap() * f64::from(alpha)).unwrap();
        if biased {
            expected = expected.broadcast_add(&wide(&bias)).unwrap();
        }

        let storage = bench.upload(&storage);
        let x = storage.narrow(1, 0, K).unwrap();
        let (weight, bias) = (bench.upload(&weight), bench.upload(&bias));
        let out = bench.run(|| {
            let out = ops::empty((M, N), DType::BF16)?;
            ops::call::<Gemm>(Args {
                input: ops::operand(&x)?,
                weight: ops::operand(&weight)?,
                bias: biased.then(|| ops::operand(&bias)).transpose()?,
                out: ops::operand(&out)?,
                alpha,
                order: WeightOrder::NxK,
            })?;
            Ok(out)
        });
        let out = bench.download(&out);

        let largest = support::max_difference(&expected, &expected.zeros_like().unwrap());
        let difference = support::max_difference(&out, &expected);
        assert!(
            f64::from(difference) <= bound(K) * f64::from(largest),
            "bias {biased}, alpha {alpha}, row stride {row_stride}: max |out - exact| = \
             {difference} exceeds {} of the largest value {largest}",
            bound(K)
        );
    }
}

/// The layer's projection, which states its call through the operator, on the device and on the
/// CPU.
#[test]
fn a_linear_layer_computes_on_the_device_what_it_computes_on_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let (x, weight) = (matrix(5, 256, 4), matrix(96, 256, 5));
    let expected = nn::functional::linear(&x, &weight, None, WeightOrder::NxK).unwrap();
    let largest = support::max_difference(&expected, &expected.zeros_like().unwrap());

    let (x, weight) = (bench.upload(&x), bench.upload(&weight));
    let out = bench.run(|| nn::functional::linear(&x, &weight, None, WeightOrder::NxK));
    let out = bench.download(&out);

    // Both round the FP32 product once into BF16: one rounding apart at most.
    let difference = support::max_difference(&out, &expected);
    assert!(
        f64::from(difference) <= (bound(256) + U_BF16) * f64::from(largest),
        "max |device - cpu| = {difference} of the largest value {largest}"
    );
}
