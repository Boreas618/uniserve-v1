//! The convolution's cuDNN module on the device, against the convolution's definition evaluated on
//! the host in `f64`.
//!
//! The module computes the three convolutions the operator has: a 1-d one, a 3-d one and a
//! transposed 1-d one, each over FP32 and over BF16 operands, with channel-first and channels-last
//! activations, a unit stride and a stride of two, and a bias. The FP32 products are exact (TF32
//! withheld). The bound is the operator's: each output element sums `n` products (its group's
//! input channels times the filter taps that reach it) in FP32 and rounds once into the output,
//! `2γₙ√n + u_out` of the output's largest magnitude, the statistical bound for a sum of
//! mixed-sign products.
//!
//! A wide FP32 convolution, the first one of MiniMax-H3's audio decoder (`conv_pre`, 2048 to 1024
//! channels over 7 taps) over 207 latent frames, is one for which cuDNN's heuristic proposes only
//! tensor-core engines on sm_100, which an exact FP32 call may not take: the module serves it from
//! cuDNN's fallback list.

#![cfg(test)]

use crate::support;

use nn::{DType, Device, Tensor};
use ops::conv::{Args, Conv, ProductPrecision};
use support::Bench;

/// The three convolutions.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Pass {
    Conv1d,
    Conv3d,
    Transposed1d,
}

impl Pass {
    fn rank(self) -> usize {
        if self == Pass::Conv3d { 3 } else { 1 }
    }
}

/// One case: the pass, the element type, the activations' order, the batch, the input and output
/// channels, the spatial extent per axis, and the filter's taps, stride and padding along each
/// spatial axis (a unit dilation).
#[derive(Clone, Copy, Debug)]
struct Case {
    pass: Pass,
    dtype: DType,
    channels_last: bool,
    batch: usize,
    channels: usize,
    out_channels: usize,
    length: usize,
    taps: usize,
    stride: usize,
    padding: usize,
}

/// `count` values of a fixed bell-shaped pattern about zero of deviation near one, distinct per
/// `seed` (xorshift64*).
fn pattern(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut draw = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        bits as f32 / (1_u64 << 23) as f32 - 1.0
    };
    (0..count)
        .map(|_| (draw() + draw() + draw()) * 1.2)
        .collect()
}

/// A CPU tensor of `dims` holding `seed`'s pattern rounded into `dtype`.
fn drawn(dims: &[usize], dtype: DType, seed: u64) -> Tensor {
    Tensor::from_vec(pattern(dims.iter().product(), seed), dims, &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

/// The values of a CPU tensor, row-major, as `f64`.
fn flat(tensor: &Tensor) -> Vec<f64> {
    tensor
        .to_dtype(DType::F64)
        .unwrap()
        .contiguous()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

/// The axis order of `[n, c, s…]` stored channels-last, `[n, s…, c]`, and its inverse.
fn orders(rank: usize) -> (Vec<usize>, Vec<usize>) {
    let mut last: Vec<usize> = vec![0];
    last.extend(2..rank + 2);
    last.push(1);
    let mut logical = vec![0, rank + 1];
    logical.extend(1..=rank);
    (last, logical)
}

/// The output extent of a spatial axis of `length`.
fn out_length(case: &Case) -> usize {
    let span = case.taps - 1;
    match case.pass {
        Pass::Transposed1d => (case.length - 1) * case.stride + span + 1 - 2 * case.padding,
        _ => (case.length + 2 * case.padding - span - 1) / case.stride + 1,
    }
}

/// The convolution's output at every position of the output channels `selected`, by the
/// definition in `f64`: `[batch, selected, out spatial…]` row-major.
///
/// A convolution's output position `o` reads input `o·s + j − p` through tap `j`; a transposed
/// one's input `i` reaches output `i·s + j − p` through tap `j`.
fn reference(case: &Case, x: &[f64], weight: &[f64], bias: &[f64], selected: &[usize]) -> Vec<f64> {
    let rank = case.pass.rank();
    let (length, out) = (case.length, out_length(case));
    let (channels, taps) = (case.channels, case.taps);
    let positions = out.pow(rank as u32);
    let inputs = length.pow(rank as u32);
    let window = taps.pow(rank as u32);

    // The `rank` coordinates of a flat index over an extent per axis.
    let coordinates = |mut index: usize, extent: usize| {
        let mut axes = [0_usize; 3];
        for axis in (0..rank).rev() {
            axes[axis] = index % extent;
            index /= extent;
        }
        axes
    };

    let mut values = Vec::with_capacity(case.batch * selected.len() * positions);
    for sample in 0..case.batch {
        for &k in selected {
            let mut sums = vec![bias[k]; positions];
            for c in 0..channels {
                let filter = match case.pass {
                    Pass::Transposed1d => (c * case.out_channels + k) * window,
                    _ => (k * channels + c) * window,
                };
                for tap in 0..window {
                    let tap_axes = coordinates(tap, taps);
                    let w = weight[filter + tap];
                    if case.pass == Pass::Transposed1d {
                        for i in 0..length {
                            let o = (i * case.stride + tap_axes[0]).checked_sub(case.padding);
                            if let Some(o) = o.filter(|&o| o < out) {
                                sums[o] += x[(sample * channels + c) * inputs + i] * w;
                            }
                        }
                        continue;
                    }
                    for (position, sum) in sums.iter_mut().enumerate() {
                        let axes = coordinates(position, out);
                        let mut input = 0;
                        let mut inside = true;
                        for axis in 0..rank {
                            match (axes[axis] * case.stride + tap_axes[axis])
                                .checked_sub(case.padding)
                            {
                                Some(source) if source < length => input = input * length + source,
                                _ => inside = false,
                            }
                        }
                        if inside {
                            *sum += x[(sample * channels + c) * inputs + input] * w;
                        }
                    }
                }
            }
            values.extend(sums);
        }
    }
    values
}

/// Launches `case` on the device and holds the output channels `selected` to the definition
/// within the operator's bound.
fn compare(bench: &mut Bench, case: &Case, selected: &[usize]) {
    let rank = case.pass.rank();
    let spatial = vec![case.length; rank];
    let input_dims: Vec<usize> = [case.batch, case.channels]
        .into_iter()
        .chain(spatial)
        .collect();
    let mut weight_dims = match case.pass {
        Pass::Transposed1d => vec![case.channels, case.out_channels],
        _ => vec![case.out_channels, case.channels],
    };
    weight_dims.extend(vec![case.taps; rank]);
    let out_dims: Vec<usize> = [case.batch, case.out_channels]
        .into_iter()
        .chain(vec![out_length(case); rank])
        .collect();

    let x = drawn(&input_dims, case.dtype, 1);
    let weight = drawn(&weight_dims, case.dtype, 2);
    let bias = drawn(&[case.out_channels], case.dtype, 3);
    let (last, logical) = orders(rank);

    // Channels-last activations are `[n, s…, c]` storage viewed in the logical order.
    let device_x = if case.channels_last {
        let stored = x.permute(last.clone()).unwrap().contiguous().unwrap();
        bench.upload(&stored).permute(logical.clone()).unwrap()
    } else {
        bench.upload(&x)
    };
    let (device_weight, device_bias) = (bench.upload(&weight), bench.upload(&bias));

    let window = |value: usize, unit: u32| -> [u32; 3] {
        std::array::from_fn(|axis| if axis < rank { value as u32 } else { unit })
    };
    let stored = bench.run(|| {
        let (stored, out) = if case.channels_last {
            let dims: Vec<usize> = last.iter().map(|&axis| out_dims[axis]).collect();
            let stored = ops::empty(dims, case.dtype)?;
            let out = stored.permute(logical.clone())?;
            (stored, out)
        } else {
            let stored = ops::empty(out_dims.clone(), case.dtype)?;
            (stored.clone(), stored)
        };
        ops::call::<Conv>(Args {
            input: ops::operand(&device_x)?,
            weight: ops::operand(&device_weight)?,
            bias: Some(ops::operand(&device_bias)?),
            out: ops::operand(&out)?,
            transposed: case.pass == Pass::Transposed1d,
            stride: window(case.stride, 1),
            padding: window(case.padding, 0),
            dilation: window(1, 1),
            groups: 1,
            precision: ProductPrecision::Exact,
        })?;
        Ok(stored)
    });
    let got = bench.download(&stored);
    let got = if case.channels_last {
        got.permute(logical.clone()).unwrap().contiguous().unwrap()
    } else {
        got
    };
    let index = Tensor::from_vec(
        selected.iter().map(|&k| k as u32).collect::<Vec<_>>(),
        selected.len(),
        &Device::Cpu,
    )
    .unwrap();
    let got = flat(&got.index_select(&index, 1).unwrap());

    let expected = reference(case, &flat(&x), &flat(&weight), &flat(&bias), selected);

    // The products one output element sums: every input channel times the taps that reach it,
    // `⌈t / s⌉` of them along a transposed axis of unit dilation.
    let reaching = match case.pass {
        Pass::Transposed1d => case.taps.div_ceil(case.stride),
        _ => case.taps,
    };
    let products = (case.channels * reaching.pow(rank as u32)) as f64;
    let terms = products * 2_f64.powi(-24);
    let unit = if case.dtype == DType::BF16 {
        2_f64.powi(-8)
    } else {
        2_f64.powi(-24)
    };
    let relative = 2.0 * terms / (1.0 - terms) * products.sqrt() + unit;

    let largest = expected
        .iter()
        .fold(0.0_f64, |most, value| most.max(value.abs()));
    let worst = got
        .iter()
        .zip(&expected)
        .map(|(got, expected)| {
            let difference = (got - expected).abs();
            if difference.is_nan() {
                f64::INFINITY
            } else {
                difference
            }
        })
        .fold(0.0_f64, f64::max);
    assert!(
        worst <= relative * largest,
        "{case:?}: max |out − exact| {worst:.6e} exceeds the bound {relative:.3e} of the largest \
         value {largest:.6e}"
    );
}

#[test]
fn every_convolution_matches_its_definition_within_the_operators_bound() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for pass in [Pass::Conv1d, Pass::Conv3d, Pass::Transposed1d] {
        for dtype in [DType::F32, DType::BF16] {
            for channels_last in [false, true] {
                for stride in [1, 2] {
                    let case = Case {
                        pass,
                        dtype,
                        channels_last,
                        batch: 2,
                        channels: 8,
                        out_channels: 12,
                        length: 17,
                        taps: 3,
                        stride,
                        padding: 1,
                    };
                    compare(
                        &mut bench,
                        &case,
                        &(0..case.out_channels).collect::<Vec<_>>(),
                    );
                }
            }
        }
    }
}

#[test]
fn a_wide_exact_fp32_convolution_is_served() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let case = Case {
        pass: Pass::Conv1d,
        dtype: DType::F32,
        channels_last: false,
        batch: 2,
        channels: 2048,
        out_channels: 1024,
        length: 207,
        taps: 7,
        stride: 1,
        padding: 3,
    };
    // Every position of sixteen output channels spread over the range: the definition's cost is
    // the reduction's per element, and each channel's column of the filter is its own.
    let selected: Vec<usize> = (0..16).map(|index| index * 64 + index % 7).collect();
    compare(&mut bench, &case, &selected);
}
