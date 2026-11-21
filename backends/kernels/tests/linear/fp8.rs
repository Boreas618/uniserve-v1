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

use nn::{DType, Device, Tensor};
use ops::Tolerance;
use ops::dynamic_scale::{self, DynamicScale, FLOOR, FP8_RANGE, NVFP4_RANGE};
use ops::fp8::{E4M3_MAX, Fp8Gemm, Fp8GemmArgs, Fp8Quantize, Fp8QuantizeArgs};
use ops::reduce::{self, Reduce};
use uniserve::primitives::Reduction;
use support::Bench;
use support::operands::{assert_close, real, reals, values};

fn dynamic_scales(x: &Tensor, weight_amax: &Tensor, range: f32) -> nn::Result<(Tensor, Tensor)> {
    if matches!(x.device(), Device::Cpu) {
        let amax = x
            .to_dtype(DType::F32)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?
            .max(FLOOR);
        let weight = weight_amax
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?[0];
        return Ok((
            Tensor::new(&[range / amax], &Device::Cpu)?,
            Tensor::new(&[(amax / range) * (weight / range)], &Device::Cpu)?,
        ));
    }
    let count = x.dims()[0];
    let partials = ops::empty((count, 1), x.dtype())?;
    ops::call::<Reduce>(reduce::Args {
        x: ops::operand(x)?,
        out: ops::operand(&partials)?,
        axes: &[1],
        function: Reduction::AbsMax,
    })?;
    let encode = ops::empty(1, DType::F32)?;
    let alpha = ops::empty(1, DType::F32)?;
    ops::call::<DynamicScale>(dynamic_scale::Args {
        partials: ops::operand(&partials.flatten_all()?)?,
        weight_amax: ops::operand(weight_amax)?,
        encode: ops::operand(&encode)?,
        alpha: ops::operand(&alpha)?,
        range,
        floor: FLOOR,
    })?;
    Ok((encode, alpha))
}

fn linear_fp8(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    encode: &Tensor,
    alpha: &Tensor,
) -> nn::Result<Tensor> {
    if matches!(x.device(), Device::Cpu) {
        let limit = f64::from(E4M3_MAX);
        let encoded = x
            .to_dtype(DType::F32)?
            .broadcast_mul(&encode.reshape(())?)?
            .clamp(-limit, limit)?
            .to_dtype(DType::F8E4M3)?
            .to_dtype(DType::F32)?;
        let mut product = encoded
            .matmul(&weight.to_dtype(DType::F32)?.t()?)?
            .broadcast_mul(&alpha.reshape(())?)?;
        if let Some(bias) = bias {
            product = product.broadcast_add(&bias.to_dtype(DType::F32)?)?;
        }
        return Ok(product.to_dtype(x.dtype())?);
    }
    let (m, k) = x.dims2()?;
    let n = weight.dims()[0];
    let codes = ops::empty((m, k), DType::F8E4M3)?;
    ops::call::<Fp8Quantize>(Fp8QuantizeArgs {
        input: ops::operand(x)?,
        out: ops::operand(&codes)?,
        encode: ops::operand(encode)?,
    })?;
    let out = ops::empty((m, n), x.dtype())?;
    ops::call::<Fp8Gemm>(Fp8GemmArgs {
        input: ops::operand(&codes)?,
        weight: ops::operand(weight)?,
        bias: bias.map(ops::operand).transpose()?,
        out: ops::operand(&out)?,
        alpha: ops::operand(alpha)?,
    })?;
    Ok(out)
}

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
