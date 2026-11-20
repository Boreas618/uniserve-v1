//! The per-tensor FP8 product's kernels and the dynamic scale's on the device, against the CPU's
//! computation of the same `nn` functions.
//!
//! The scale is a maximum, two divisions and a product, each rounded to nearest, so both
//! implementations write the same bits; the encode multiplies and rounds once to E4M3, so the
//! codes agree, and the product differs only by its FP32 association of the contraction and the
//! one rounding into the output.

// The helpers below unwrap, as tests do (`clippy.toml`).
#![cfg(test)]

use crate::support;

use nn::functional::{dynamic_scales, linear_fp8};
use nn::{DType, Tensor};
use ops::Tolerance;
use ops::dynamic_scale::{FP8_RANGE, NVFP4_RANGE};
use support::Bench;
use support::operands::{assert_close, real, reals, values};

#[test]
fn the_dynamic_scales_are_the_cpus_bit_for_bit() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in [DType::BF16, DType::F16, DType::F32] {
        for (rows, columns) in [(37, 64), (2048 + 5, 16), (1, 1)] {
            for range in [FP8_RANGE, NVFP4_RANGE] {
                let label = format!("dynamic_scales {dtype:?} {rows}x{columns} range {range}");
                let x = values(dtype, &[rows, columns], (rows + columns) as u64);
                let weight_amax = reals(&[2.5], &[1], DType::F32);
                let (encode, alpha) = dynamic_scales(&x, &weight_amax, range).unwrap();

                let (device, device_amax) = (bench.upload(&x), bench.upload(&weight_amax));
                let (got_encode, got_alpha) =
                    bench.run(|| dynamic_scales(&device, &device_amax, range));
                let (got_encode, got_alpha) =
                    (bench.download(&got_encode), bench.download(&got_alpha));
                assert_close(&label, &got_encode, &real(&encode), Tolerance::exact());
                assert_close(&label, &got_alpha, &real(&alpha), Tolerance::exact());
            }
        }
    }

    // An activation of zeros keeps a finite multiplier.
    let zeros = Tensor::zeros((4, 32), DType::BF16, &nn::Device::Cpu).unwrap();
    let weight_amax = reals(&[1.0], &[1], DType::F32);
    let (encode, _) = dynamic_scales(&zeros, &weight_amax, FP8_RANGE).unwrap();
    let (device, device_amax) = (bench.upload(&zeros), bench.upload(&weight_amax));
    let (got, _) = bench.run(|| dynamic_scales(&device, &device_amax, FP8_RANGE));
    assert_close(
        "zeros",
        &bench.download(&got),
        &real(&encode),
        Tolerance::exact(),
    );
}

#[test]
fn the_fp8_product_matches_the_cpu_with_and_without_a_bias() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in [DType::BF16, DType::F16] {
        for (m, n, k) in [(5, 48, 64), (130, 257, 384), (1, 16, 16)] {
            let seed = (m * n + k) as u64;
            let x = values(dtype, &[m, k], seed);
            let weight = values(DType::F32, &[n, k], seed + 1)
                .affine(10.0, 0.0)
                .unwrap()
                .to_dtype(DType::F8E4M3)
                .unwrap();
            let bias = values(dtype, &[n], seed + 2);
            let weight_amax = reals(&[30.0], &[1], DType::F32);
            for biased in [false, true] {
                let label = format!("linear_fp8 {dtype:?} {m}x{n}x{k} biased {biased}");
                let (encode, alpha) = dynamic_scales(&x, &weight_amax, FP8_RANGE).unwrap();
                let expected =
                    linear_fp8(&x, &weight, biased.then_some(&bias), &encode, &alpha).unwrap();

                let inputs =
                    [&x, &weight, &bias, &encode, &alpha].map(|tensor| bench.upload(tensor));
                let out = bench.run(|| {
                    linear_fp8(
                        &inputs[0],
                        &inputs[1],
                        biased.then_some(&inputs[2]),
                        &inputs[3],
                        &inputs[4],
                    )
                });
                let out = bench.download(&out);
                let bound = Tolerance::dot(k as u64, DType::F32, dtype);
                assert_close(&label, &out, &real(&expected), bound);
            }
        }
    }
}
