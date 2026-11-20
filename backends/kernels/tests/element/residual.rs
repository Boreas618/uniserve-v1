//! The residual stream's kernels on the device, against the CPU's computation of the same
//! functions, and the two blends without a layer function against their formulas in FP32.
//!
//! Each side computes in FP32 and rounds into the stored types, so a result agrees with the CPU's
//! to a few units in the last place of its type, relative to the row's magnitude.

#![cfg(test)]

use crate::support;

use nn::{D, DType, Device, Tensor};
use ops::residual::{
    ScaledAdd, ScaledAddArgs, ScaledResidual, ScaledResidualArgs, ScaledResidualLayerNorm,
    ScaledResidualLayerNormArgs, ScaledResidualRmsNorm, ScaledResidualRmsNormArgs, SigmoidGatedAdd,
    SigmoidGatedAddArgs,
};

fn scaled_sum_cpu(
    hidden: &Tensor,
    update: &Tensor,
    update_bias: Option<&Tensor>,
    scale: &Tensor,
) -> nn::Result<Tensor> {
    let mut u = update.to_dtype(DType::F32)?;
    if let Some(bias) = update_bias {
        u = u.broadcast_add(&bias.to_dtype(DType::F32)?)?;
    }
    Ok((hidden.to_dtype(DType::F32)? + u.broadcast_mul(&scale.to_dtype(DType::F32)?)?)?)
}

fn scaled_residual_rms_norm_(
    hidden: Tensor,
    update: &Tensor,
    update_bias: Option<&Tensor>,
    scale: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> nn::Result<(Tensor, Tensor)> {
    if matches!(hidden.device(), Device::Cpu) {
        let sum = scaled_sum_cpu(&hidden, update, update_bias, scale)?;
        let rms = (sum.sqr()?.mean_keepdim(D::Minus1)? + f64::from(eps))?
            .sqrt()?
            .recip()?;
        let normalized = sum
            .broadcast_mul(&rms)?
            .broadcast_mul(&weight.to_dtype(DType::F32)?)?;
        hidden.slice_set(&sum.to_dtype(hidden.dtype())?, 0, 0)?;
        return Ok((normalized.to_dtype(update.dtype())?, hidden));
    }
    let out = ops::empty(hidden.shape(), update.dtype())?;
    ops::call::<ScaledResidualRmsNorm>(ScaledResidualRmsNormArgs {
        hidden: ops::operand(&hidden)?,
        update: ops::operand(update)?,
        update_bias: update_bias.map(ops::operand).transpose()?,
        scale: ops::operand(scale)?,
        weight: ops::operand(weight)?,
        out: ops::operand(&out)?,
        eps,
        partials: None,
    })?;
    Ok((out, hidden))
}

fn scaled_residual_layer_norm(
    hidden: &Tensor,
    update: &Tensor,
    update_bias: Option<&Tensor>,
    scale: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> nn::Result<Tensor> {
    if matches!(hidden.device(), Device::Cpu) {
        let sum = scaled_sum_cpu(hidden, update, update_bias, scale)?;
        let centred = sum.broadcast_sub(&sum.mean_keepdim(D::Minus1)?)?;
        let var = centred.sqr()?.mean_keepdim(D::Minus1)?;
        let inv = (var + f64::from(eps))?.sqrt()?.recip()?;
        return Ok(centred
            .broadcast_mul(&inv)?
            .broadcast_mul(&weight.to_dtype(DType::F32)?)?
            .broadcast_add(&bias.to_dtype(DType::F32)?)?
            .to_dtype(update.dtype())?);
    }
    let out = ops::empty(hidden.shape(), update.dtype())?;
    ops::call::<ScaledResidualLayerNorm>(ScaledResidualLayerNormArgs {
        hidden: ops::operand(hidden)?,
        update: ops::operand(update)?,
        update_bias: update_bias.map(ops::operand).transpose()?,
        scale: ops::operand(scale)?,
        weight: ops::operand(weight)?,
        bias: ops::operand(bias)?,
        out: ops::operand(&out)?,
        eps,
        partials: None,
    })?;
    Ok(out)
}

fn sigmoid_gated_add_(target: Tensor, update: &Tensor, gate: &Tensor) -> nn::Result<Tensor> {
    if matches!(target.device(), Device::Cpu) {
        let scaled = gate
            .to_dtype(DType::F32)?
            .sigmoid()?
            .broadcast_mul(&update.to_dtype(DType::F32)?)?;
        let sum = (target.to_dtype(DType::F32)? + scaled)?.to_dtype(target.dtype())?;
        target.slice_set(&sum, 0, 0)?;
        return Ok(target);
    }
    ops::call::<SigmoidGatedAdd>(SigmoidGatedAddArgs {
        target: ops::operand(&target)?,
        update: ops::operand(update)?,
        gate: ops::operand(gate)?,
    })?;
    Ok(target)
}

/// `dims` values of a fixed pattern of amplitude two, as `dtype` on the CPU.
fn values(dims: &[usize], phase: f32, dtype: DType) -> Tensor {
    let count: usize = dims.iter().product();
    let data: Vec<f32> = (0..count)
        .map(|index| ((index as f32 * 0.37 + phase).sin()) * 2.0)
        .collect();
    Tensor::from_vec(data, dims, &nn::Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

/// `units` units in the last place of `dtype` at the magnitude of `expected`.
fn bound(expected: &Tensor, dtype: DType, units: f32) -> f32 {
    let unit = match dtype {
        DType::BF16 => 2.0_f32.powi(-8),
        DType::F16 => 2.0_f32.powi(-11),
        _ => 2.0_f32.powi(-20),
    };
    let largest = expected
        .to_dtype(DType::F32)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    units * unit * largest.max(1.0)
}

/// The residual updated in place and the RMS rows of its unrounded sum, for a per-channel scale
/// and a broadcast one, with and without an update bias, and an FP32 stream under FP16 rows.
#[test]
fn scaled_residual_rms_norm_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, columns, biased, broadcast, dtype, activation) in [
        (4, 3072, false, false, DType::BF16, DType::BF16),
        (3, 1000, true, true, DType::BF16, DType::BF16),
        (2, 512, true, false, DType::F32, DType::F16),
    ] {
        let hidden = values(&[rows, columns], 0.0, dtype);
        let update = values(&[rows, columns], 1.0, activation);
        let bias = values(&[columns], 2.0, dtype);
        let scale = values(&[if broadcast { 1 } else { columns }], 3.0, dtype);
        let weight = values(&[columns], 4.0, dtype);
        let bias = biased.then_some(&bias);

        let (expected, expected_sum) = scaled_residual_rms_norm_(
            hidden.copy().unwrap(),
            &update,
            bias,
            &scale,
            &weight,
            1e-6,
        )
        .unwrap();

        let stream = bench.upload(&hidden);
        let (update, scale, weight) = (
            bench.upload(&update),
            bench.upload(&scale),
            bench.upload(&weight),
        );
        let bias = bias.map(|bias| bench.upload(bias));
        let (out, sum) = bench.run(|| {
            scaled_residual_rms_norm_(
                stream.clone(),
                &update,
                bias.as_ref(),
                &scale,
                &weight,
                1e-6,
            )
        });
        let (out, sum) = (bench.download(&out), bench.download(&sum));

        let case = format!(
            "{rows}x{columns}, bias {biased}, broadcast {broadcast}, {dtype:?}/{activation:?}"
        );
        assert!(
            support::max_difference(&sum, &expected_sum) <= bound(&expected_sum, dtype, 4.0),
            "{case}"
        );
        assert!(
            support::max_difference(&out, &expected) <= bound(&expected, activation, 8.0),
            "{case}"
        );
    }
}

#[test]
fn scaled_residual_layer_norm_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, columns, biased, broadcast) in [(4, 1152, true, false), (3, 64, false, true)] {
        let hidden = values(&[rows, columns], 0.0, DType::BF16);
        let update = values(&[rows, columns], 1.0, DType::BF16);
        let update_bias = values(&[columns], 2.0, DType::BF16);
        let scale = values(&[if broadcast { 1 } else { columns }], 3.0, DType::BF16);
        let weight = values(&[columns], 4.0, DType::BF16);
        let bias = values(&[columns], 5.0, DType::BF16);
        let update_bias = biased.then_some(&update_bias);

        let expected = scaled_residual_layer_norm(
            &hidden,
            &update,
            update_bias,
            &scale,
            &weight,
            &bias,
            1e-6,
        )
        .unwrap();

        let (hidden, update, scale) = (
            bench.upload(&hidden),
            bench.upload(&update),
            bench.upload(&scale),
        );
        let (weight, bias) = (bench.upload(&weight), bench.upload(&bias));
        let update_bias = update_bias.map(|bias| bench.upload(bias));
        let out = bench.run(|| {
            scaled_residual_layer_norm(
                &hidden,
                &update,
                update_bias.as_ref(),
                &scale,
                &weight,
                &bias,
                1e-6,
            )
        });
        let out = bench.download(&out);

        let difference = support::max_difference(&out, &expected);
        assert!(
            difference <= bound(&expected, DType::BF16, 8.0),
            "{rows}x{columns}, bias {biased}, broadcast {broadcast}: {difference}"
        );
    }
}

/// `rms_norm` into a narrower output is the weighted normalization's program.
#[test]
fn weighted_rms_norm_narrows_as_the_cpu_does() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, columns, output) in [(5, 3072, DType::BF16), (2, 100, DType::F16)] {
        let x = values(&[rows, columns], 0.5, DType::F32);
        let weight = values(&[columns], 1.5, DType::F32);
        let expected = nn::functional::rms_norm(&x, &weight, 1e-6, false, output).unwrap();

        let (x, weight) = (bench.upload(&x), bench.upload(&weight));
        let out = bench.run(|| nn::functional::rms_norm(&x, &weight, 1e-6, false, output));
        let out = bench.download(&out);

        let difference = support::max_difference(&out, &expected);
        assert!(
            difference <= bound(&expected, output, 4.0),
            "{rows}x{columns}: {difference}"
        );
    }
}

#[test]
fn sigmoid_gated_add_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, columns) in [(5, 2048), (3, 100)] {
        let target = values(&[rows, columns], 0.0, DType::BF16);
        let update = values(&[rows, columns], 1.0, DType::BF16);
        let gate = values(&[rows, 1], 2.0, DType::BF16);
        let expected = sigmoid_gated_add_(target.copy().unwrap(), &update, &gate).unwrap();

        let (target, update, gate) = (
            bench.upload(&target),
            bench.upload(&update),
            bench.upload(&gate),
        );
        let out = bench.run(|| sigmoid_gated_add_(target.clone(), &update, &gate));
        let out = bench.download(&out);

        let difference = support::max_difference(&out, &expected);
        assert!(
            difference <= bound(&expected, DType::BF16, 4.0),
            "{rows}x{columns}: {difference}"
        );
    }
}

/// `scaled_residual` against `h + (u + b) · scale` in FP32, rounded once into the residual.
#[test]
fn scaled_residual_matches_its_formula() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, columns, biased) in [(4, 1024, true), (3, 100, false)] {
        let hidden = values(&[rows, columns], 0.0, DType::BF16);
        let update = values(&[rows, columns], 1.0, DType::BF16);
        let bias = values(&[columns], 2.0, DType::BF16);
        let scale = values(&[columns], 3.0, DType::BF16);

        let wide = |tensor: &Tensor| tensor.to_dtype(DType::F32).unwrap();
        let mut biased_update = wide(&update);
        if biased {
            biased_update = biased_update.broadcast_add(&wide(&bias)).unwrap();
        }
        let expected = (wide(&hidden) + biased_update.broadcast_mul(&wide(&scale)).unwrap())
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();

        let stream = bench.upload(&hidden);
        let (update, bias, scale) = (
            bench.upload(&update),
            bench.upload(&bias),
            bench.upload(&scale),
        );
        bench.run(|| {
            Ok(ops::call::<ScaledResidual>(ScaledResidualArgs {
                hidden: ops::operand(&stream)?,
                update: ops::operand(&update)?,
                update_bias: biased.then(|| ops::operand(&bias)).transpose()?,
                scale: ops::operand(&scale)?,
            })?)
        });
        let out = bench.download(&stream);

        let difference = support::max_difference(&out, &expected);
        assert!(
            difference <= bound(&expected, DType::BF16, 4.0),
            "{rows}x{columns}: {difference}"
        );
    }
}

/// `scaled_add` against `β · t + α · s` in FP32, a BF16 target stepped by an FP32 source, and the
/// copy that a zero `β` makes of a source of the target's type.
#[test]
fn scaled_add_matches_its_formula() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, columns, source_type, alpha, beta) in [
        (3, 4096, DType::F32, 0.25_f32, 0.875_f32),
        (2, 100, DType::BF16, 1.0, 0.0),
    ] {
        let target = values(&[rows, columns], 0.0, DType::BF16);
        let source = values(&[rows, columns], 1.0, source_type);

        let wide = |tensor: &Tensor| tensor.to_dtype(DType::F32).unwrap();
        let expected = ((wide(&target) * f64::from(beta)).unwrap()
            + (wide(&source) * f64::from(alpha)).unwrap())
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();

        let stepped = bench.upload(&target);
        let source = bench.upload(&source);
        bench.run(|| {
            Ok(ops::call::<ScaledAdd>(ScaledAddArgs {
                target: ops::operand(&stepped)?,
                source: ops::operand(&source)?,
                alpha,
                beta,
            })?)
        });
        let out = bench.download(&stepped);

        let difference = support::max_difference(&out, &expected);
        assert!(
            difference <= bound(&expected, DType::BF16, 2.0),
            "{rows}x{columns}: {difference}"
        );
    }
}
