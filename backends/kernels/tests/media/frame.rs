//! The frame statistics and the normalized, activated and padded frame on the device, against
//! PyTorch's group norm evaluated on the host in `f64`.
//!
//! Each check calls the operator on device views in the layouts a model feeds it: the values of a
//! `[batch, channels, frames, height, width]` clip channel-first or channels-last, and the padded
//! output contiguous or channels-last. The pad copies, so it equals the CPU's causal pad bit for
//! bit. The bound is `frame_norm_pad`'s and `frame_moments`' own,
//! `2γₙ + u` of FP32 at the widest frame a launch carries (`n = 2¹⁶`), relative to the
//! statistic, and for the normalized value to the terms its expression sums, which may cancel.

#![cfg(test)]

use crate::support;

use nn::{DType, Device, Tensor};
use ops::frame::{
    FrameMoments, FrameMomentsArgs, FrameNormPad, FrameNormPadArgs, FramePad, FramePadArgs,
};
use support::Bench;

/// The extents every case normalizes: channels, groups, frames, height and width.
const CHANNELS: usize = 32;
const GROUPS: usize = 4;
const FRAMES: usize = 3;
const HEIGHT: usize = 9;
const WIDTH: usize = 7;

const EPSILON: f32 = 1e-6;

/// `γₙ` of FP32's unit roundoff: `n·u / (1 − n·u)`.
fn gamma(reduction: f64) -> f64 {
    let terms = reduction * 2_f64.powi(-24);
    terms / (1.0 - terms)
}

/// The operators' relative bound: the FP32 reduction of `2¹⁶` values, rounded once into FP32.
fn bound() -> f64 {
    2.0 * gamma(65_536.0) + 2_f64.powi(-24)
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

/// `[batch, channels, frames, height, width]` values on the device: channel-first, or stored
/// with each pixel's channels contiguous and viewed in the logical order.
fn clip(bench: &mut Bench, host: &Tensor, channels_last: bool) -> Tensor {
    if channels_last {
        let stored = host.permute((0, 2, 3, 4, 1)).unwrap().contiguous().unwrap();
        bench.upload(&stored).permute((0, 4, 1, 2, 3)).unwrap()
    } else {
        bench.upload(host)
    }
}

/// Each frame's group means and reciprocal standard deviations, `[batch · frames, groups]`, in
/// PyTorch's definition: the population variance over a group's channels and the frame's pixels.
fn moments(
    values: &[f64],
    [batch, channels, frames, height, width]: [usize; 5],
    groups: usize,
) -> (Vec<f64>, Vec<f64>) {
    let (pixels, per_group) = (height * width, channels / groups);
    let (mut mean, mut rstd) = (Vec::new(), Vec::new());
    for sample in 0..batch {
        for frame in 0..frames {
            for group in 0..groups {
                let members: Vec<f64> = (0..per_group)
                    .flat_map(|member| {
                        let channel = group * per_group + member;
                        let start = ((sample * channels + channel) * frames + frame) * pixels;
                        values[start..start + pixels].iter().copied()
                    })
                    .collect();
                let average = members.iter().sum::<f64>() / members.len() as f64;
                let variance = members
                    .iter()
                    .map(|value| (value - average).powi(2))
                    .sum::<f64>()
                    / members.len() as f64;
                mean.push(average);
                rstd.push(1.0 / (variance + f64::from(EPSILON)).sqrt());
            }
        }
    }
    (mean, rstd)
}

/// Both statistics of one clip, channel-first and channels-last, for one sample and for two.
#[test]
fn frame_moments_match_the_group_norms_statistics() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (batch, channels_last) in [(1, false), (1, true), (2, false), (2, true)] {
        let dims = [batch, CHANNELS, FRAMES, HEIGHT, WIDTH];
        let host =
            Tensor::from_vec(pattern(dims.iter().product(), 3), &dims[..], &Device::Cpu).unwrap();
        let values = clip(&mut bench, &host, channels_last);

        let (mean, rstd) = bench.run(|| {
            let mean = ops::empty((batch * FRAMES, GROUPS), DType::F32)?;
            let rstd = ops::empty((batch * FRAMES, GROUPS), DType::F32)?;
            ops::call::<FrameMoments>(FrameMomentsArgs {
                values: ops::operand(&values)?,
                mean: ops::operand(&mean)?,
                rstd: ops::operand(&rstd)?,
                groups: GROUPS as u64,
                eps: EPSILON,
            })?;
            Ok((mean, rstd))
        });

        let (expected_mean, expected_rstd) = moments(&flat(&host), dims, GROUPS);
        for (name, got, expected) in [
            ("mean", flat(&bench.download(&mean)), expected_mean),
            ("rstd", flat(&bench.download(&rstd)), expected_rstd),
        ] {
            for (index, (got, expected)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (got - expected).abs() <= bound() * expected.abs(),
                    "{name} of batch {batch}, channels-last {channels_last}, at {index}: {got} \
                     against {expected}"
                );
            }
        }
    }
}

/// The normalization branch a case takes: with the affine parameters, without them, or a frame of
/// one pixel without them.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Branch {
    Affine,
    Centered,
    SinglePixel,
}

/// The source position a padded index reads: the mirror or the clamp at the edge.
fn source(index: isize, extent: usize, reflect: bool) -> usize {
    let last = extent as isize - 1;
    let inside = if reflect {
        let mirrored = index.abs();
        if mirrored > last {
            2 * last - mirrored
        } else {
            mirrored
        }
    } else {
        index.clamp(0, last)
    };
    inside as usize
}

/// The padded output with every branch, each padding by replicating and by reflecting except a
/// single pixel, which has no border, into a contiguous and a channels-last output; two samples
/// in the last case.
#[test]
fn frame_norm_pad_matches_the_padded_activated_group_norm() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let mut cases = Vec::new();
    for channels_last in [false, true] {
        for branch in [Branch::Affine, Branch::Centered] {
            for reflect in [false, true] {
                cases.push((branch, reflect, channels_last, 1));
            }
        }
        cases.push((Branch::SinglePixel, false, channels_last, 1));
    }
    cases.push((Branch::Affine, true, true, 2));

    for (branch, reflect, channels_last, batch) in cases {
        let (height, width) = if branch == Branch::SinglePixel {
            (1, 1)
        } else {
            (HEIGHT, WIDTH)
        };
        let [top, bottom, left, right, front] = if branch == Branch::SinglePixel {
            [0, 0, 0, 0, 2]
        } else {
            [4, 2, 3, 3, 2]
        };
        let out_dims = [
            batch,
            CHANNELS,
            FRAMES + front,
            height + top + bottom,
            width + left + right,
        ];
        let dims = [batch, CHANNELS, FRAMES, height, width];
        let label =
            format!("{branch:?}, reflect {reflect}, channels-last {channels_last}, batch {batch}");

        let host =
            Tensor::from_vec(pattern(dims.iter().product(), 5), &dims[..], &Device::Cpu).unwrap();
        let values = flat(&host);
        // The statistics a call reads are PyTorch's, rounded into the FP32 buffers it reads.
        let (mean, rstd) = moments(&values, dims, GROUPS);
        let (mean, rstd): (Vec<f32>, Vec<f32>) = (
            mean.iter().map(|&value| value as f32).collect(),
            rstd.iter().map(|&value| value as f32).collect(),
        );
        let statistics = |values: &[f32]| {
            Tensor::from_vec(values.to_vec(), (batch * FRAMES, GROUPS), &Device::Cpu).unwrap()
        };
        let weight = pattern(CHANNELS, 7);
        let bias = pattern(CHANNELS, 11);
        let affine = branch == Branch::Affine;

        let device_values = bench.upload(&host);
        let (device_mean, device_rstd) = (
            bench.upload(&statistics(&mean)),
            bench.upload(&statistics(&rstd)),
        );
        let parameters = affine.then(|| {
            (
                bench.upload(&Tensor::from_vec(weight.clone(), CHANNELS, &Device::Cpu).unwrap()),
                bench.upload(&Tensor::from_vec(bias.clone(), CHANNELS, &Device::Cpu).unwrap()),
            )
        });

        let stored = bench.run(|| {
            let [n, c, f, h, w] = out_dims;
            // A channels-last output is `[n, f, h, w, c]` storage viewed in the logical order.
            let (stored, out) = if channels_last {
                let stored = ops::empty((n, f, h, w, c), DType::F32)?;
                let out = stored.permute((0, 4, 1, 2, 3))?;
                (stored, out)
            } else {
                let stored = ops::empty((n, c, f, h, w), DType::F32)?;
                (stored.clone(), stored)
            };
            ops::call::<FrameNormPad>(FrameNormPadArgs {
                values: ops::operand(&device_values)?,
                mean: ops::operand(&device_mean)?,
                rstd: ops::operand(&device_rstd)?,
                weight: parameters
                    .as_ref()
                    .map(|(weight, _)| ops::operand(weight))
                    .transpose()?,
                bias: parameters
                    .as_ref()
                    .map(|(_, bias)| ops::operand(bias))
                    .transpose()?,
                out: ops::operand(&out)?,
                groups: GROUPS as u64,
                top: top as u64,
                left: left as u64,
                front: front as u64,
                reflect,
            })?;
            Ok(stored)
        });
        let got = bench.download(&stored);
        let got = if channels_last {
            got.permute((0, 4, 1, 2, 3)).unwrap()
        } else {
            got
        };
        let got = flat(&got);

        // Each output element from the definition: a front frame is zero, any other copies the
        // normalized and activated source pixel its mirrored or clamped row and column name.
        let [_, _, out_frames, out_rows, out_columns] = out_dims;
        let per_group = CHANNELS / GROUPS;
        let mut index = 0;
        for sample in 0..batch {
            for channel in 0..CHANNELS {
                for out_frame in 0..out_frames {
                    for row in 0..out_rows {
                        for column in 0..out_columns {
                            let element = got[index];
                            index += 1;
                            if out_frame < front {
                                assert_eq!(element, 0.0, "{label}: a front frame holds {element}");
                                continue;
                            }

                            let frame = out_frame - front;
                            let pixel = source(row as isize - top as isize, height, reflect)
                                * width
                                + source(column as isize - left as isize, width, reflect);
                            let x = values[((sample * CHANNELS + channel) * FRAMES + frame)
                                * height
                                * width
                                + pixel];
                            let statistic =
                                (sample * FRAMES + frame) * GROUPS + channel / per_group;
                            let (mean, rstd) =
                                (f64::from(mean[statistic]), f64::from(rstd[statistic]));

                            // The pre-activation and the magnitude of the terms it sums, which its
                            // rounding is relative to.
                            let (value, terms) = if affine {
                                let scale = rstd * f64::from(weight[channel]);
                                let shift = -scale * mean + f64::from(bias[channel]);
                                (scale * x + shift, (scale * x).abs() + shift.abs())
                            } else {
                                ((x - mean) * rstd, (x.abs() + mean.abs()) * rstd)
                            };
                            let expected = value / (1.0 + (-value).exp());
                            assert!(
                                (element - expected).abs() <= bound() * (expected.abs() + terms),
                                "{label}: [{sample}, {channel}, {out_frame}, {row}, {column}] is \
                                 {element}, {expected} expected"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The causal pad in BF16 and FP32, replicated and reflected, from a channel-first and a
/// channels-last source into a contiguous and a channels-last output, in both of the program's
/// traverses (whole rows, and tiles of columns and channels).
#[test]
fn frame_pad_is_the_causal_pad() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (dtype, reflect, source_last, out_last) in [
        (DType::F32, true, false, false),
        (DType::BF16, false, false, false),
        (DType::F32, false, true, false),
        (DType::BF16, true, false, true),
        (DType::F32, true, true, true),
    ] {
        let dims = [2, 5, 3, 6, 7];
        let [top, bottom, left, right, front] = [2, 1, 3, 2, 2];
        let host = Tensor::from_vec(pattern(dims.iter().product(), 13), &dims[..], &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let src = flat(&host);
        let [n, c, f, h, w] = dims;
        let out_dims = [n, c, f + front, h + top + bottom, w + left + right];
        let mut expected = Vec::with_capacity(out_dims.iter().product());
        for sample in 0..n {
            for channel in 0..c {
                for out_frame in 0..out_dims[2] {
                    let frame = out_frame.saturating_sub(front);
                    for row in 0..out_dims[3] {
                        let y = source(row as isize - top as isize, h, reflect);
                        for column in 0..out_dims[4] {
                            let x = source(column as isize - left as isize, w, reflect);
                            let idx = (((sample * c + channel) * f + frame) * h + y) * w + x;
                            expected.push(src[idx]);
                        }
                    }
                }
            }
        }
        let values = clip(&mut bench, &host, source_last);

        let stored = bench.run(|| {
            let [n, c, f, h, w] = out_dims;
            let (stored, out) = if out_last {
                let stored = ops::empty((n, f, h, w, c), dtype)?;
                let out = stored.permute((0, 4, 1, 2, 3))?;
                (stored, out)
            } else {
                let stored = ops::empty((n, c, f, h, w), dtype)?;
                (stored.clone(), stored)
            };
            ops::call::<FramePad>(FramePadArgs {
                values: ops::operand(&values)?,
                out: ops::operand(&out)?,
                top: top as u64,
                left: left as u64,
                front: front as u64,
                reflect,
            })?;
            Ok(stored)
        });
        let got = bench.download(&stored);
        let got = if out_last {
            got.permute((0, 4, 1, 2, 3)).unwrap()
        } else {
            got
        };

        let got = flat(&got);
        let differing = got
            .iter()
            .zip(&expected)
            .filter(|(got, expected)| got.to_bits() != expected.to_bits())
            .count();
        assert_eq!(
            differing,
            0,
            "{dtype:?}, reflect {reflect}, channels-last source {source_last}, channels-last output \
             {out_last}: {differing} of {} elements differ",
            got.len()
        );
    }
}
