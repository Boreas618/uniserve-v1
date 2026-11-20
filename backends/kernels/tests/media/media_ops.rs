//! The media operators' kernels on the device, each through `ops::call` with the launch a model
//! makes, against its definition computed on the host.
//!
//! The snake activation and the adaptive pool are `nn`'s functions, held to their CPU computation.
//! The permutations (`patch`, `unpatchify_video`), the quantizations (`pcm_interleave`,
//! `rgb_bytes`) and the blends in the element type (`channel_affine`, `cross_fade`,
//! `tile_stitch`) are held to their formulas evaluated in FP32 on the host: a permutation and a
//! formula rounded at the same steps are bit-exact, and a formula whose products the compiler may
//! contract is held to a few units of FP32's last place. Views inside larger buffers carry the
//! strides a decoder's tiles and seams have.

#![cfg(test)]

use crate::support;

use nn::{DType, Device, Tensor};
use ops::channel_affine::{self, ChannelAffine};
use ops::cross_fade::{self, CrossFade};
use ops::patch::{self, Patch};
use ops::pcm::{self, PcmInterleave};
use ops::rgb::{self, RgbBytes};
use ops::tile_stitch::{self, TileStitch};
use ops::unpatchify::{self, Unpatchify};
use support::Bench;

/// `count` values of a fixed pattern in `[-1, 1)`, distinct per `seed`.
fn pattern(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1_u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// A CPU tensor of `values` shaped `dims`.
fn host<T: tensor::WithDType>(values: Vec<T>, dims: &[usize]) -> Tensor {
    Tensor::from_vec(values, dims, &Device::Cpu).unwrap()
}

/// The values of a CPU tensor as FP32, in row-major order.
fn floats(tensor: &Tensor) -> Vec<f32> {
    tensor
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

/// The largest difference between `got` and `expected` relative to `1 + |expected|`.
fn deviation(got: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(got.len(), expected.len());
    got.iter()
        .zip(expected)
        .map(|(got, expected)| (got - expected).abs() / (1.0 + expected.abs()))
        .fold(0.0, f32::max)
}

/// `snake` in FP32 and BF16 against its CPU computation: the same FP32 formula, rounded once into
/// the element type, with the device's own `sin`.
#[test]
fn snake_matches_the_cpu() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for (dtype, bound) in [
        (DType::F32, 4.0 * f32::EPSILON),
        (DType::BF16, 2.0_f32.powi(-7)),
    ] {
        let (rows, channels, width) = (2, 4, 37);
        let x = host(
            pattern(rows * channels * width, 1),
            &[rows, channels, width],
        )
        .affine(2.0, 0.0)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
        let alpha = host(pattern(channels, 2), &[channels])
            .affine(0.5, 1.0)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let x32 = x.to_dtype(DType::F32).unwrap();
        let a32 = alpha
            .to_dtype(DType::F32)
            .unwrap()
            .reshape((1, channels, 1))
            .unwrap();
        let periodic = x32
            .broadcast_mul(&a32)
            .unwrap()
            .sin()
            .unwrap()
            .sqr()
            .unwrap()
            .broadcast_div(&(a32 + 1e-9).unwrap())
            .unwrap();
        let expected = (x32 + periodic).unwrap().to_dtype(dtype).unwrap();

        let (x, alpha) = (bench.upload(&x), bench.upload(&alpha));
        let got = bench.run(|| {
            let out = ops::empty(x.shape(), dtype)?;
            ops::call::<ops::snake::Snake>(ops::snake::Args {
                x: ops::operand(&x)?,
                alpha: ops::operand(&alpha)?,
                out: ops::operand(&out)?,
            })?;
            Ok(out)
        });
        let got = bench.download(&got);

        let error = deviation(&floats(&got), &floats(&expected));
        assert!(error <= bound, "{dtype:?}: {error}");
    }
}

/// `adaptive_pool` against its CPU computation, over the encoder's shape, a width the output
/// does not divide and a widening pool.
#[test]
fn adaptive_pool_matches_the_cpu() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for (heads, width, output) in [(8, 256, 32), (8, 24, 7), (8, 8, 16)] {
        let rows = 3;
        let x = host(pattern(rows * heads * width, 3), &[rows, heads, width]);
        let mut pooled = Vec::with_capacity(output);
        for index in 0..output {
            let start = index * width / output;
            let end = ((index + 1) * width).div_ceil(output).max(start + 1);
            let window = x
                .narrow(2, start, end - start)
                .unwrap()
                .sum_keepdim((1, 2))
                .unwrap();
            let count = Tensor::new(((end - start) * heads) as f32, &Device::Cpu).unwrap();
            pooled.push(window.broadcast_div(&count).unwrap());
        }
        let expected = Tensor::cat(&pooled, 2).unwrap();

        let x = bench.upload(&x);
        let got = bench.run(|| {
            let out = ops::empty((rows, output), x.dtype())?;
            ops::call::<ops::adaptive_pool::AdaptivePool>(ops::adaptive_pool::Args {
                x: ops::operand(&x)?,
                out: ops::operand(&out)?,
            })?;
            Ok(out.unsqueeze(1)?)
        });
        let got = bench.download(&got);

        // The fused sum and the CPU's differ in the order of one FP32 accumulation of
        // `heads · window` terms.
        let window = width.div_ceil(output) + 1;
        let bound = 2.0 * (heads * window) as f32 * f32::EPSILON;
        let error = deviation(&floats(&got), &floats(&expected));
        assert!(error <= bound, "{heads}x{width} to {output}: {error}");
    }
}

/// `channel_affine` in place and into another tensor: the product and the sum each rounded once in
/// FP32, then into the element type, bit for bit.
#[test]
fn channel_affine_is_the_two_roundings() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for (dtype, in_place) in [(DType::F32, false), (DType::BF16, true)] {
        let (batch, channels, positions) = (2, 5, 33);
        let x = host(
            pattern(batch * channels * positions, 4),
            &[batch, channels, positions],
        )
        .to_dtype(dtype)
        .unwrap();
        let scale = host(pattern(channels, 5), &[channels])
            .to_dtype(dtype)
            .unwrap();
        let shift = host(pattern(channels, 6), &[channels])
            .to_dtype(dtype)
            .unwrap();

        let (values, factors, offsets) = (floats(&x), floats(&scale), floats(&shift));
        let expected: Vec<f32> = values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let channel = index / positions % channels;
                let product = value * factors[channel];
                product + offsets[channel]
            })
            .collect();
        let expected = floats(&host(expected, &[values.len()]).to_dtype(dtype).unwrap());

        let (x, scale, shift) = (bench.upload(&x), bench.upload(&scale), bench.upload(&shift));
        let got = bench.run(|| {
            let out = if in_place {
                x.clone()
            } else {
                ops::empty((batch, channels, positions), dtype)?
            };
            ops::call::<ChannelAffine>(channel_affine::Args {
                x: ops::operand(&x)?,
                scale: ops::operand(&scale)?,
                shift: ops::operand(&shift)?,
                out: ops::operand(&out)?,
            })?;
            Ok(out)
        });

        assert_eq!(floats(&bench.download(&got)), expected, "{dtype:?}");
    }
}

/// `patch` packs a latent's `1×2×2` patches into rows, element for element.
#[test]
fn patch_packs_the_latent_into_its_rows() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let (channels, frames, height, width) = (3, 2, 4, 6);
    let latent = host(
        pattern(channels * frames * height * width, 7),
        &[channels, frames, height, width],
    )
    .to_dtype(DType::BF16)
    .unwrap();
    let values = floats(&latent);
    let (rows, row_width) = (frames * height / 2 * width / 2, channels * 4);
    let mut expected = vec![0.0; rows * row_width];
    for (row, packed) in expected.chunks_mut(row_width).enumerate() {
        let (frame, within) = (
            row / (height / 2 * width / 2),
            row % (height / 2 * width / 2),
        );
        let (i, j) = (within / (width / 2), within % (width / 2));
        for (column, value) in packed.iter_mut().enumerate() {
            let (channel, a, b) = (column / 4, column % 4 / 2, column % 2);
            *value = values[((channel * frames + frame) * height + 2 * i + a) * width + 2 * j + b];
        }
    }

    let latent = bench.upload(&latent);
    let got = bench.run(|| {
        let out = ops::empty((rows, row_width), DType::BF16)?;
        ops::call::<Patch>(patch::Args {
            x: ops::operand(&latent)?,
            out: ops::operand(&out)?,
            frames: frames as u32,
            channels: channels as u32,
            height: height as u32,
            width: width as u32,
        })?;
        Ok(out)
    });

    assert_eq!(floats(&bench.download(&got)), expected);
}

/// `unpatchify_video` scatters tokens into a raster that is a window of a larger one, plain and
/// with the per-channel affine.
#[test]
fn unpatchify_video_scatters_tokens_into_a_window_of_the_raster() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let (frames, height, width) = (2, 3, 2);
    let (channels, patch_frames, patch_height, patch_width) = (3, 2, 2, 4);
    let volume = patch_frames * patch_height * patch_width;
    let tokens = frames * height * width;
    let raster = [
        channels,
        frames * patch_frames,
        height * patch_height,
        width * patch_width,
    ];
    // The raster is placed at row 1, column 2 of a raster two rows and five columns larger.
    let resolution = [raster[0], raster[1], raster[2] + 2, raster[3] + 5];

    for affine in [false, true] {
        let host_tokens = host(
            pattern(tokens * channels * volume, 8),
            &[tokens, channels * volume],
        );
        let host_scale = host(pattern(channels, 9), &[channels]);
        let host_bias = host(pattern(channels, 10), &[channels]);
        let (values, factors, offsets) = (
            floats(&host_tokens),
            floats(&host_scale),
            floats(&host_bias),
        );

        let mut expected = vec![0.0_f32; resolution.iter().product()];
        for token in 0..tokens {
            let (t, y, x) = (
                token / (height * width),
                token / width % height,
                token % width,
            );
            for element in 0..channels * volume {
                let (c, inside) = (element / volume, element % volume);
                let (pt, hi, wi) = (
                    inside / (patch_height * patch_width),
                    inside / patch_width % patch_height,
                    inside % patch_width,
                );
                let mut value = values[token * channels * volume + element];
                if affine {
                    value = value * factors[c] + offsets[c];
                }
                let (f, r, k) = (
                    t * patch_frames + pt,
                    1 + y * patch_height + hi,
                    2 + x * patch_width + wi,
                );
                expected[((c * resolution[1] + f) * resolution[2] + r) * resolution[3] + k] = value;
            }
        }

        let device_tokens = bench.upload(&host_tokens);
        let (scale, bias) = (bench.upload(&host_scale), bench.upload(&host_bias));
        let stored =
            bench.upload(&Tensor::zeros(&resolution[..], DType::F32, &Device::Cpu).unwrap());
        let window = stored
            .narrow(2, 1, raster[2])
            .unwrap()
            .narrow(3, 2, raster[3])
            .unwrap();
        bench.run(|| {
            ops::call::<Unpatchify>(unpatchify::Args {
                tokens: ops::operand(&device_tokens)?,
                scale: affine.then(|| ops::operand(&scale)).transpose()?,
                bias: affine.then(|| ops::operand(&bias)).transpose()?,
                out: ops::operand(&window)?,
                frames: frames as u32,
                height: height as u32,
                width: width as u32,
                channels: channels as u32,
                patch_frames: patch_frames as u32,
                patch_height: patch_height as u32,
                patch_width: patch_width as u32,
            })?;
            Ok(())
        });

        // The affine product and sum may be one fused multiply-add: one rounding fewer.
        let error = deviation(&floats(&bench.download(&stored)), &expected);
        assert!(error <= 2.0 * f32::EPSILON, "affine {affine}: {error}");
    }
}

/// `pcm_interleave` quantizes ties to the even neighbour and clips out-of-range samples.
#[test]
fn pcm_interleave_rounds_ties_to_even_and_clips() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let samples = 3000;
    let mut left = pattern(samples, 11);
    let mut right: Vec<f32> = pattern(samples, 12)
        .iter()
        .map(|value| value * 1.5)
        .collect();
    // Samples whose scaled value is a tie, and the two ends.
    for (index, scaled) in [0.5_f32, 1.5, 2.5, -0.5, -2.5, 32766.5]
        .into_iter()
        .enumerate()
    {
        left[index] = scaled / 32767.0;
    }
    right[0] = 1.0;
    right[1] = -1.0;
    let quantize = |value: f32| (value.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16;
    let expected: Vec<i16> = left
        .iter()
        .zip(&right)
        .flat_map(|(left, right)| [quantize(*left), quantize(*right)])
        .collect();

    let (left, right) = (
        bench.upload(&host(left, &[samples])),
        bench.upload(&host(right, &[samples])),
    );
    let got = bench.run(|| {
        let out = ops::empty((samples, 2), DType::I16)?;
        ops::call::<PcmInterleave>(pcm::Args {
            left: ops::operand(&left)?,
            right: ops::operand(&right)?,
            out: ops::operand(&out)?,
            samples: samples as u32,
        })?;
        Ok(out)
    });

    let got = bench
        .download(&got)
        .flatten_all()
        .unwrap()
        .to_vec1::<i16>()
        .unwrap();
    assert_eq!(got, expected);
}

/// `rgb_bytes` from a channel-major F16 raster that is a window of a larger one into packed bytes
/// that are a window of a larger image: within one byte of the FP32 formula, whose
/// multiply-and-add the compiler may contract.
#[test]
fn rgb_bytes_quantizes_a_window_into_a_window() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let (channels, frames, rows, columns) = (3, 2, 5, 7);
    let mean = [0.485_f32, 0.456, 0.406];
    let std = [0.229_f32, 0.224, 0.225];
    let resolution = [channels, frames, rows + 1, columns + 3];
    let input = host(pattern(resolution.iter().product(), 13), &resolution[..])
        .affine(2.5, 0.0)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let source = input
        .narrow(2, 1, rows)
        .unwrap()
        .narrow(3, 2, columns)
        .unwrap();
    let values = floats(&source.contiguous().unwrap());

    let image = [frames, rows + 2, columns + 4, channels];
    let mut expected = vec![0_u8; image.iter().product()];
    for (index, value) in values.iter().enumerate() {
        let (k, f, r, c) = (
            index / (frames * rows * columns),
            index / (rows * columns) % frames,
            index / columns % rows,
            index % columns,
        );
        let scaled = (value * std[k] + mean[k]) * 255.0;
        expected[((f * image[1] + r + 2) * image[2] + c + 1) * image[3] + k] =
            scaled.clamp(0.0, 255.0).round_ties_even() as u8;
    }

    let input = bench.upload(&input);
    let source = input
        .narrow(2, 1, rows)
        .unwrap()
        .narrow(3, 2, columns)
        .unwrap();
    let (mean, std) = (
        bench.upload(&host(mean.to_vec(), &[channels])),
        bench.upload(&host(std.to_vec(), &[channels])),
    );
    let stored = bench.upload(&Tensor::zeros(&image[..], DType::U8, &Device::Cpu).unwrap());
    let window = stored
        .narrow(1, 2, rows)
        .unwrap()
        .narrow(2, 1, columns)
        .unwrap();
    bench.run(|| {
        ops::call::<RgbBytes>(rgb::Args {
            input: ops::operand(&source)?,
            mean: ops::operand(&mean)?,
            std: ops::operand(&std)?,
            out: ops::operand(&window)?,
        })?;
        Ok(())
    });

    let got = bench
        .download(&stored)
        .flatten_all()
        .unwrap()
        .to_vec1::<u8>()
        .unwrap();
    let worst = got
        .iter()
        .zip(&expected)
        .map(|(got, expected)| got.abs_diff(*expected))
        .max()
        .unwrap();
    assert!(worst <= 1, "a byte is {worst} away from the formula's");
    // Outside the window the image is untouched.
    for (index, byte) in got.iter().enumerate() {
        let (r, c) = (
            index / (image[2] * image[3]) % image[1],
            index / image[3] % image[2],
        );
        if !(2..2 + rows).contains(&r) || !(1..1 + columns).contains(&c) {
            assert_eq!(*byte, 0, "byte {index} outside the window was written");
        }
    }
}

/// The overlap blend's arithmetic in FP32, rounded at every step: `previous · (1 − i/n) +
/// current · (i/n)`.
fn fade(previous: f32, current: f32, position: usize, extent: usize) -> f32 {
    let ratio = position as f32 / extent as f32;
    let complement = 1.0 - ratio;
    let (kept, faded) = (previous * complement, current * ratio);
    kept + faded
}

/// `cross_fade` over a seam band along the height and over a whole tile along the width, the
/// previous tile's band read from inside its raster and the blend written in place.
#[test]
fn cross_fade_blends_the_band_and_copies_the_rest() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // (axis, extent, the operands' extents): a seam exactly `extent` rows tall, and a whole tile
    // whose leading three columns blend.
    for (axis, extent, dims) in [(2_usize, 4_usize, [2, 3, 4, 9]), (3, 3, [2, 2, 5, 8])] {
        let count: usize = dims.iter().product();
        // The previous tile lies in a raster one plane taller and three columns wider.
        let parent = [dims[0], dims[1] + 1, dims[2], dims[3] + 3];
        let previous = host(pattern(parent.iter().product(), 14), &parent[..]);
        let current = host(pattern(count, 15), &dims[..]);
        let before = floats(
            &previous
                .narrow(1, 1, dims[1])
                .unwrap()
                .narrow(3, 3, dims[3])
                .unwrap()
                .contiguous()
                .unwrap(),
        );
        let now = floats(&current);

        let expected: Vec<f32> = (0..count)
            .map(|index| {
                let (row, column) = (index / dims[3] % dims[2], index % dims[3]);
                let position = if axis == 3 { column } else { row };
                if position >= extent {
                    return now[index];
                }
                // The previous band is the last `extent` positions of its axis.
                let source = if axis == 3 {
                    index - column + (dims[3] - extent + column)
                } else {
                    index - row * dims[3] + (dims[2] - extent + row) * dims[3]
                };
                fade(before[source], now[index], position, extent)
            })
            .collect();

        let previous = bench.upload(&previous);
        let band = previous
            .narrow(1, 1, dims[1])
            .unwrap()
            .narrow(3, 3, dims[3])
            .unwrap();
        let current = bench.upload(&current);
        bench.run(|| {
            ops::call::<CrossFade>(cross_fade::Args {
                previous: ops::operand(&band)?,
                current: ops::operand(&current)?,
                out: ops::operand(&current)?,
                extent: extent as u32,
                axis: axis as u32,
            })?;
            Ok(())
        });

        assert_eq!(floats(&bench.download(&current)), expected, "axis {axis}");
    }
}

/// `tile_stitch` of a 2×2 grid of overlapping tiles into a window of a larger raster: every pixel
/// is its tile's token value, faded against the tile above and then the tile to the left where
/// it lies in a seam, both neighbours as decoded.
#[test]
fn tile_stitch_fades_the_seams_and_crops_the_overlap() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let (channels, patch_frames, patch_side) = (2, 2, 2);
    let (tile_side, seam, grid) = (4, 2, 2);
    let frames = patch_frames;
    let cells = tile_side / patch_side;
    let token_rows = cells * cells;
    let patch = channels * patch_frames * patch_side * patch_side;
    let side = tile_side + (grid - 1) * (tile_side - seam);

    // Each raster row's (and column's) tile, position inside it and seam width.
    let axis: Vec<[i32; 3]> = (0..side)
        .map(|pixel| {
            // Past the first tile's unshared rows every pixel is the second tile's.
            let tile = usize::from(pixel >= tile_side - seam);
            let position = pixel - tile * (tile_side - seam);
            let blend = if tile > 0 && position < seam { seam } else { 0 };
            [tile as i32, position as i32, blend as i32]
        })
        .collect();
    let tokens = host(
        pattern(grid * grid * token_rows * patch, 16),
        &[grid * grid * token_rows, patch],
    );
    let values = floats(&tokens);
    let token = |tile: usize, row: usize, column: usize, channel: usize, frame: usize| {
        let cell = (row / patch_side) * cells + column / patch_side;
        let inside = ((channel * patch_frames + frame) * patch_side + row % patch_side)
            * patch_side
            + column % patch_side;
        values[(tile * token_rows + cell) * patch + inside]
    };

    let resolution = [channels, frames, side + 1, side + 4];
    let mut expected = vec![0.0_f32; resolution.iter().product()];
    for channel in 0..channels {
        for frame in 0..frames {
            for y in 0..side {
                for x in 0..side {
                    let [tile_row, row, row_seam] = axis[y].map(|word| word as usize);
                    let [tile_column, column, column_seam] = axis[x].map(|word| word as usize);
                    let tile = tile_row * grid + tile_column;
                    let mut value = token(tile, row, column, channel, frame);
                    if row_seam > 0 {
                        let above = token(
                            tile - grid,
                            tile_side - row_seam + row,
                            column,
                            channel,
                            frame,
                        );
                        value = fade(above, value, row, row_seam);
                    }
                    if column_seam > 0 {
                        let left = token(
                            tile - 1,
                            row,
                            tile_side - column_seam + column,
                            channel,
                            frame,
                        );
                        value = fade(left, value, column, column_seam);
                    }
                    expected[((channel * frames + frame) * resolution[2] + y + 1)
                        * resolution[3]
                        + x
                        + 4] = value;
                }
            }
        }
    }

    let table = host(axis.iter().flatten().copied().collect(), &[side, 3]);
    let (tokens, rows, columns) = (
        bench.upload(&tokens),
        bench.upload(&table),
        bench.upload(&table),
    );
    let stored = bench.upload(&Tensor::zeros(&resolution[..], DType::F32, &Device::Cpu).unwrap());
    let window = stored
        .narrow(2, 1, side)
        .unwrap()
        .narrow(3, 4, side)
        .unwrap();
    bench.run(|| {
        ops::call::<TileStitch>(tile_stitch::Args {
            tokens: ops::operand(&tokens)?,
            rows: ops::operand(&rows)?,
            columns: ops::operand(&columns)?,
            out: ops::operand(&window)?,
            patch_frames: patch_frames as u32,
            patch_side: patch_side as u32,
            tile_columns: grid as u32,
            token_rows: token_rows as u32,
            tile_height: tile_side as u32,
            tile_width: tile_side as u32,
        })?;
        Ok(())
    });

    // The fade's products may be contracted with its sum in FP32: one rounding fewer each.
    let error = deviation(&floats(&bench.download(&stored)), &expected);
    assert!(error <= 4.0 * f32::EPSILON, "{error}");
}
