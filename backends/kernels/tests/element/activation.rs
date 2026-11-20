//! The gated activations' and the anti-aliased activation's kernels on the device, against the
//! CPU's computation of the same `nn` functions.
//!
//! Each pair of implementations evaluates in FP32 and rounds into the element type, so the bound
//! is the operator's: the roundings its formula makes in the output type, relative to the element,
//! with the output's subnormal unit as the absolute part; the anti-aliased chain sums `2·kernel`
//! taps, which may cancel.

// The helpers below unwrap, as tests do (`clippy.toml`).
#![cfg(test)]

use crate::support;

use nn::functional::Activation;
use nn::{D, DType, Device, Tensor};
use ops::Tolerance;
use ops::activation::{
    ActAndMul, ActAndMulArgs, Swiglu, SwigluArgs, ValueFirstSwiglu, ValueFirstSwigluArgs,
};
use ops::activation1d::{
    Activation1d, Args as Activation1dArgs, BETA_FLOOR, crop, lowpass_pads, upsample_pad,
};
use ops::tolerance::{VALUE_ENVELOPE, gamma, underflow, unit_roundoff};
use support::Bench;
use support::operands::{assert_close, real, values};

fn act_and_mul(
    gate: &Tensor,
    value: &Tensor,
    activation: Activation,
    stepwise: bool,
) -> nn::Result<Tensor> {
    if matches!(gate.device(), Device::Cpu) {
        let g = gate.to_dtype(DType::F32)?;
        let mut activated = match activation {
            Activation::Silu => g.silu()?,
            Activation::Gelu => g.gelu_erf()?,
            Activation::GeluTanh => g.gelu()?,
            Activation::Sigmoid => g.sigmoid()?,
        };
        if stepwise {
            activated = activated.to_dtype(gate.dtype())?.to_dtype(DType::F32)?;
        }
        return Ok((activated * value.to_dtype(DType::F32)?)?.to_dtype(gate.dtype())?);
    }
    let out = ops::empty(gate.shape(), gate.dtype())?;
    ops::call::<ActAndMul>(ActAndMulArgs {
        gate: ops::operand(gate)?,
        value: ops::operand(value)?,
        out: ops::operand(&out)?,
        activation,
        stepwise,
    })?;
    Ok(out)
}

fn swiglu(
    value: &Tensor,
    gate: &Tensor,
    value_bias: Option<&Tensor>,
    gate_bias: Option<&Tensor>,
) -> nn::Result<Tensor> {
    if matches!(value.device(), Device::Cpu) {
        let biased = |half: &Tensor, bias: Option<&Tensor>| -> nn::Result<Tensor> {
            let half = half.to_dtype(DType::F32)?;
            match bias {
                Some(bias) => Ok(half.broadcast_add(&bias.to_dtype(DType::F32)?)?),
                None => Ok(half),
            }
        };
        let (v, g) = (biased(value, value_bias)?, biased(gate, gate_bias)?);
        let denom = (g.neg()?.exp()? + 1.0)?;
        return Ok(((v * &g)? / denom)?.to_dtype(value.dtype())?);
    }
    let out = ops::empty(value.shape(), value.dtype())?;
    ops::call::<Swiglu>(SwigluArgs {
        value: ops::operand(value)?,
        gate: ops::operand(gate)?,
        value_bias: value_bias.map(ops::operand).transpose()?,
        gate_bias: gate_bias.map(ops::operand).transpose()?,
        out: ops::operand(&out)?,
        partials: None,
    })?;
    Ok(out)
}

fn value_first_swiglu(value_gate: &Tensor, bias: Option<&Tensor>) -> nn::Result<Tensor> {
    let (rows, packed) = value_gate.dims2()?;
    let width = packed / 2;
    if matches!(value_gate.device(), Device::Cpu) {
        let mut halves = value_gate.to_dtype(DType::F32)?;
        if let Some(bias) = bias {
            halves = halves.broadcast_add(&bias.to_dtype(DType::F32)?)?;
        }
        let value = halves.narrow(D::Minus1, 0, width)?;
        let gate = halves.narrow(D::Minus1, width, width)?;
        let denom = (gate.neg()?.exp()? + 1.0)?;
        return Ok(((value * &gate)? / denom)?.to_dtype(value_gate.dtype())?);
    }
    let out = ops::empty((rows, width), value_gate.dtype())?;
    ops::call::<ValueFirstSwiglu>(ValueFirstSwigluArgs {
        value_gate: ops::operand(value_gate)?,
        bias: bias.map(ops::operand).transpose()?,
        out: ops::operand(&out)?,
        partials: None,
    })?;
    Ok(out)
}

fn activation1d(
    x: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    filter_up: &Tensor,
    filter_down: &Tensor,
    ratio: u32,
) -> nn::Result<Tensor> {
    let (batch, channels, length) = x.dims3()?;
    let step = ratio as usize;
    let taps = filter_up.elem_count() as u64;
    if matches!(x.device(), Device::Cpu) {
        let signal = x
            .to_dtype(DType::F32)?
            .reshape((batch * channels, 1, length))?;
        let (up, down) = (
            filter_up.to_dtype(DType::F32)?,
            filter_down.to_dtype(DType::F32)?,
        );
        let pad = upsample_pad(taps, u64::from(ratio)) as usize;
        let upsampled = signal
            .pad_with_same(2, pad, pad)?
            .conv_transpose1d(&up, 0, 0, step, 1, 1)?
            .broadcast_mul(&Tensor::new(ratio as f32, &Device::Cpu)?)?
            .narrow(2, crop(taps, u64::from(ratio)) as usize, length * step)?
            .reshape((batch, channels, length * step))?;
        let per_channel = |p: &Tensor| -> nn::Result<Tensor> {
            Ok(p.to_dtype(DType::F32)?.exp()?.reshape((1, channels, 1))?)
        };
        let periodic = upsampled
            .broadcast_mul(&per_channel(alpha)?)?
            .sin()?
            .sqr()?
            .broadcast_div(&(per_channel(beta)? + f64::from(BETA_FLOOR))?)?;
        let activated = (upsampled + periodic)?;
        let (left, right) = lowpass_pads(taps);
        let filtered = activated
            .reshape((batch * channels, 1, length * step))?
            .pad_with_same(2, left as usize, right as usize)?
            .conv1d(&down, 0, step, 1, 1)?;
        return Ok(filtered.reshape(x.shape())?.to_dtype(x.dtype())?);
    }
    let out = ops::empty((batch, channels, length), x.dtype())?;
    for row in 0..batch {
        ops::call::<Activation1d>(Activation1dArgs {
            values: ops::operand(&x.get(row)?)?,
            alpha: ops::operand(alpha)?,
            beta: ops::operand(beta)?,
            filter_up: ops::operand(filter_up)?,
            filter_down: ops::operand(filter_down)?,
            out: ops::operand(&out.get(row)?)?,
            ratio,
        })?;
    }
    Ok(out)
}

/// The bound of a gated product whose formula rounds `roundings` times in `dtype`, over gates of
/// at most `gate` in magnitude, with the output's subnormal unit as the absolute part.
///
/// The two implementations' exponentials each round the argument `−gate·log₂e` they evaluate, an
/// absolute error that reaches the result scaled by the argument: up to `⌈gate·log₂e⌉` more
/// roundings in FP32, which an FP32 output sees and a 16-bit one does not.
fn gated(roundings: f32, dtype: DType, gate: f64) -> Tolerance {
    let scaled = (gate * std::f64::consts::LOG2_E).ceil() as u64 + roundings as u64;
    Tolerance::new(
        underflow(dtype) as f32,
        roundings * unit_roundoff(dtype) as f32 + 2.0 * gamma(scaled, DType::F32) as f32,
    )
}

/// The largest magnitude of a tensor's elements.
fn largest(tensor: &Tensor) -> f64 {
    real(tensor)
        .into_iter()
        .fold(0.0, |largest, value| largest.max(value.abs()))
}

#[test]
fn act_and_mul_matches_the_cpu_for_every_activation_and_rounding() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // Two separate halves, and the two halves of one packed projection read as strided views;
    // widths of whole vectors and one of eight elements.
    let activations = [
        (Activation::Silu, 3.0),
        (Activation::Sigmoid, 3.0),
        (Activation::Gelu, 4.0),
        (Activation::GeluTanh, 4.0),
    ];
    for dtype in [DType::BF16, DType::F16, DType::F32] {
        for (rows, width) in [(5, 64), (3, 8), (2, 4096 + 16)] {
            let packed = values(dtype, &[rows, 2 * width], (rows + width) as u64);
            for (activation, count) in activations {
                for stepwise in [false, true] {
                    let label =
                        format!("{activation} {dtype:?} {rows}x{width} stepwise {stepwise}");
                    let halves = |packed: &Tensor| -> nn::Result<(Tensor, Tensor)> {
                        Ok((packed.narrow(1, 0, width)?, packed.narrow(1, width, width)?))
                    };
                    let (gate, value) = halves(&packed).unwrap();
                    let expected = act_and_mul(&gate, &value, activation, stepwise).unwrap();

                    let device = bench.upload(&packed);
                    let out = bench.run(|| {
                        let (gate, value) = halves(&device)?;
                        act_and_mul(&gate, &value, activation, stepwise)
                    });
                    let out = bench.download(&out);
                    // The stepwise form rounds the activation once more. A GELU's sum with one
                    // cancels where the gate is strongly negative: the transcendental's last
                    // place stays as an absolute error, scaled by at most the value envelope.
                    let mut bound =
                        gated(count + f32::from(u8::from(stepwise)), dtype, largest(&gate));
                    if matches!(activation, Activation::Gelu | Activation::GeluTanh) {
                        let envelope = 2.0 * VALUE_ENVELOPE * unit_roundoff(DType::F32) as f32;
                        bound = bound.with_atol(envelope * largest(&value) as f32);
                    }
                    assert_close(&label, &out, &real(&expected), bound);
                }
            }
        }
    }
}

#[test]
fn both_swiglu_forms_match_the_cpu_with_and_without_biases() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in [DType::BF16, DType::F16, DType::F32] {
        for (rows, width) in [(7, 96), (2, 40), (1, 2048)] {
            let seed = (rows * width) as u64;
            let (value, gate) = (
                values(dtype, &[rows, width], seed),
                values(dtype, &[rows, width], seed + 1),
            );
            let (value_bias, gate_bias) = (
                values(dtype, &[width], seed + 2),
                values(dtype, &[width], seed + 3),
            );
            for biased in [false, true] {
                let label = format!("swiglu {dtype:?} {rows}x{width} biased {biased}");
                let biases = |value_bias: &Tensor, gate_bias: &Tensor| {
                    if biased {
                        (Some(value_bias.clone()), Some(gate_bias.clone()))
                    } else {
                        (None, None)
                    }
                };
                let (vb, gb) = biases(&value_bias, &gate_bias);
                let expected = swiglu(&value, &gate, vb.as_ref(), gb.as_ref()).unwrap();

                let inputs =
                    [&value, &gate, &value_bias, &gate_bias].map(|tensor| bench.upload(tensor));
                let out = bench.run(|| {
                    let (vb, gb) = biases(&inputs[2], &inputs[3]);
                    swiglu(&inputs[0], &inputs[1], vb.as_ref(), gb.as_ref())
                });
                let out = bench.download(&out);
                // Two bias adds, the sigmoid, its product with the biased gate and the product with
                // the biased value.
                let gate_max = largest(&gate) + if biased { largest(&gate_bias) } else { 0.0 };
                assert_close(&label, &out, &real(&expected), gated(5.0, dtype, gate_max));
            }

            let packed = values(dtype, &[rows, 2 * width], seed + 4);
            let bias = values(dtype, &[2 * width], seed + 5);
            for biased in [false, true] {
                let label = format!("value_first_swiglu {dtype:?} {rows}x{width} biased {biased}");
                let expected = value_first_swiglu(&packed, biased.then_some(&bias)).unwrap();
                let (device, device_bias) = (bench.upload(&packed), bench.upload(&bias));
                let out = bench.run(|| value_first_swiglu(&device, biased.then_some(&device_bias)));
                let out = bench.download(&out);
                // The sigmoid, its product with the gate, the bias add and the product with the
                // value.
                let gate_max = largest(&packed) + if biased { largest(&bias) } else { 0.0 };
                assert_close(&label, &out, &real(&expected), gated(4.0, dtype, gate_max));
            }
        }
    }
}

#[test]
fn activation1d_matches_the_cpu_over_lengths_that_span_several_blocks() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // The vocoder's 12-tap filters at ratio 2, and a wider filter at ratio 4.
    for dtype in [DType::F32, DType::BF16] {
        for (batch, channels, length, kernel, ratio) in
            [(1, 16, 300, 12, 2), (2, 8, 37, 16, 4), (1, 3, 1, 12, 2)]
        {
            let label = format!(
                "activation1d {dtype:?} {batch}x{channels}x{length} kernel {kernel} ratio {ratio}"
            );
            let seed = (channels * length) as u64;
            let x = values(dtype, &[batch, channels, length], seed);
            let alpha = values(DType::F32, &[channels], seed + 1)
                .affine(0.1, 0.0)
                .unwrap();
            let beta = values(DType::F32, &[channels], seed + 2)
                .affine(0.1, 0.0)
                .unwrap();
            let up = values(dtype, &[1, 1, kernel], seed + 3)
                .affine(0.1, 0.0)
                .unwrap();
            let down = values(dtype, &[1, 1, kernel], seed + 4)
                .affine(0.1, 0.0)
                .unwrap();
            let expected = activation1d(&x, &alpha, &beta, &up, &down, ratio).unwrap();

            let inputs = [&x, &alpha, &beta, &up, &down].map(|tensor| bench.upload(tensor));
            let out = bench.run(|| {
                activation1d(
                    &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], ratio,
                )
            });
            let out = bench.download(&out);
            // `2·kernel` taps enter the low-pass, each the product chain the upsample and the
            // activation leave behind, accumulated in FP32 and rounded once into the output.
            let bound = Tolerance::dot(2 * kernel as u64 + 1, DType::F32, dtype);
            assert_close(&label, &out, &real(&expected), bound);
        }
    }
}
