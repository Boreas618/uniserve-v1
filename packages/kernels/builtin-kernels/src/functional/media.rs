//! Convolution, audio/video VAE processing, tile stitching, padding, and Philox noise kernels.

use hlse::compute::{Arg, Constant, Grid, Source, Value};
use hlse::kernel::Kernel;
use hlse::primitives::{Conv, ConvArgs, ProductPrecision};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, base, compute, register};
use layers::ops::{
    Activation1d, Activation1dArgs, AdaptiveAvgPool, AdaptiveAvgPoolArgs, Blend, BlendArgs,
    CausalPad, CausalPadArgs, FrameNormPad, FrameNormPadArgs, GridPositions, GridPositionsArgs,
    PhiloxNormalLike, PhiloxNormalLikeArgs, Snake, SnakeArgs, StitchTiles, StitchTilesArgs,
    padding,
};

use crate::triton::{
    F32_PTR_UNALIGNED, I32_ARG, I32_PTR_UNALIGNED, I64_ARG, I64_PTR_UNALIGNED, U32_ARG, copy,
    numel, parse_ranges, ptr, ptr_unaligned,
};

const CONV_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "conv/build.py"),
        hlse::kernel_file!("conv.cu", "conv/conv.cu"),
        hlse::kernel_file!("conv.h", "conv/conv.h"),
    ],
    module: "build",
};

const FRAME_PAD_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!("frame_pad.py", "frame/frame_pad.py")],
    module: "frame_pad",
    kernel: "_frame_pad_kernel",
};

const FRAME_MOMENTS_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "frame/moments/build.py"),
        hlse::kernel_file!("moments.cu", "frame/moments/moments.cu"),
        hlse::kernel_file!("moments.h", "frame/moments/moments.h"),
    ],
    module: "build",
};

const FRAME_NORM_PAD_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "frame/norm_pad/build.py"),
        hlse::kernel_file!("norm_pad.cu", "frame/norm_pad/norm_pad.cu"),
        hlse::kernel_file!("norm_pad.h", "frame/norm_pad/norm_pad.h"),
    ],
    module: "build",
};

const SNAKE_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!("snake.py", "element/snake/snake.py")],
    module: "snake",
    kernel: "_snake_kernel",
};

const ACTIVATION1D_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "activation1d.py",
        "element/activation1d/activation1d.py"
    )],
    module: "activation1d",
    kernel: "_activation1d_kernel",
};

const ADAPTIVE_POOL_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "adaptive_pool.py",
        "media/adaptive_pool/adaptive_pool.py"
    )],
    module: "adaptive_pool",
    kernel: "_adaptive_pool_kernel",
};

const CROSS_FADE_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "cross_fade.py",
        "media/cross_fade/cross_fade.py"
    )],
    module: "cross_fade",
    kernel: "_cross_fade_kernel",
};

const TILE_STITCH_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "tile_stitch.py",
        "media/tile_stitch/tile_stitch.py"
    )],
    module: "tile_stitch",
    kernel: "_tile_stitch_kernel",
};

const PHILOX_NOISE_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "philox_noise.py",
        "media/noise/philox_noise.py"
    )],
    module: "philox_noise",
    kernel: "_philox_noise_kernel",
};

fn cudnn_data_type(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::Bf16 => Ok("CUDNN_DATA_BFLOAT16"),
        DType::F32 => Ok("CUDNN_DATA_FLOAT"),
        other => Err(Error::new(format!(
            "conv supports bf16 or f32 operands, not {}",
            other.name()
        ))),
    }
}

fn is_channels_last(shape: &[usize], strides: &[usize]) -> bool {
    if shape.len() < 3 || shape.len() != strides.len() {
        return false;
    }
    let channels = shape[1];
    let mut expected = vec![0usize; shape.len()];
    expected[1] = 1;
    let mut inner = channels;
    for axis in (2..shape.len()).rev() {
        expected[axis] = inner;
        inner = inner.saturating_mul(shape[axis]);
    }
    expected[0] = inner;
    strides == expected && strides != crate::triton::contiguous_strides(shape)
}

/// Builds the `[extent, 3]` i32 axis lookup table (`tile, pos_in_tile, seam`) for `_tile_stitch_kernel`.
pub(crate) fn axis_stitch_table(ranges: &[(usize, usize)], total: usize) -> Vec<i32> {
    let mut table = vec![0i32; total * 3];
    for (tile_idx, &(start, end)) in ranges.iter().enumerate() {
        let prev_end = if tile_idx > 0 {
            ranges[tile_idx - 1].1
        } else {
            start
        };
        let seam = prev_end.saturating_sub(start);
        for pos in start..end.min(total) {
            let local = pos - start;
            let row_seam = if local < seam { seam } else { 0 };
            table[pos * 3] = tile_idx as i32;
            table[pos * 3 + 1] = local as i32;
            table[pos * 3 + 2] = row_seam as i32;
        }
    }
    table
}

/// Launches the cuDNN convolution (`hlse_conv_call`, 40 positional fields) of a 1-D or 3-D
/// input.
#[allow(clippy::too_many_arguments)]
fn launch_conv(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &mut Tensor,
    kernel: [usize; 3],
    stride: [usize; 3],
    padding: [usize; 3],
    dilation: [usize; 3],
    groups: usize,
    transposed: bool,
    tf32: bool,
) -> Result<()> {
    let in_shape = input.shape();
    let w_shape = weight.shape();
    let o_shape = out.shape();
    let rank = in_shape.len().saturating_sub(2);
    if !matches!(rank, 1 | 3) || w_shape.len() != rank + 2 || o_shape.len() != rank + 2 {
        return Err(Error::new(format!(
            "conv expects 1D (3D tensor) or 3D (5D tensor) shapes, got {in_shape:?} and {w_shape:?}"
        )));
    }
    let pad5 = |dims: &[usize]| -> [usize; 5] {
        let mut arr = [1usize; 5];
        for (dst, &src) in arr.iter_mut().zip(dims) {
            *dst = src;
        }
        arr
    };
    let in5 = pad5(&in_shape);
    let w5 = pad5(&w_shape);
    let o5 = pad5(&o_shape);
    let channels_last = is_channels_last(&in_shape, &input.strides());
    let constants: [Constant; 3] = [
        (
            "HLSE_CONV_INPUT",
            Value::Text(cudnn_data_type(input.dtype())?),
        ),
        (
            "HLSE_CONV_WEIGHT",
            Value::Text(cudnn_data_type(weight.dtype())?),
        ),
        (
            "HLSE_CONV_OUTPUT",
            Value::Text(cudnn_data_type(out.dtype())?),
        ),
    ];
    let program = compute::module(CONV_SOURCE, &constants)?;

    // The memory the convolution works in, temporaries of this forward (`conv.h`): the engine's
    // workspace, and for a staged call (a bias and an output narrower than FP32) the FP32 copy of
    // each operand narrower than FP32 and the FP32 sum the bias is added to. The workspace is the
    // bytes the module's plan entry states for this shape's engine (`compute::plan`), asked with
    // the call packed as its launch packs it and no workspace yet, on a pass that loads modules;
    // a meta pass loads none, asks nothing and allocates no workspace, its peak being replaced by
    // the planning pass's, which allocates the real one. Every temporary's storage is a block of
    // the installed context's allocator, taken when the launch binds it: the runner's region when
    // the forward launches or captures, the planning region's addresses on the planning pass.
    let staged = bias.is_some() && out.dtype() != DType::F32;
    let fp32_buffer = |present: bool, elements: usize| {
        present.then(|| Tensor::temporary(&[elements], DType::F32))
    };
    let mut wide_input = fp32_buffer(staged && input.dtype() != DType::F32, numel(&in_shape));
    let mut wide_weight = fp32_buffer(staged && weight.dtype() != DType::F32, numel(&w_shape));
    let mut sum = fp32_buffer(staged, numel(&o_shape));

    let mut args = vec![Arg::Write(out), Arg::Read(input), Arg::Read(weight)];
    match bias {
        Some(bias) => args.push(Arg::Read(bias)),
        None => args.push(Arg::from(0)),
    }
    for dim in in5 {
        args.push(Arg::from(dim));
    }
    for dim in w5 {
        args.push(Arg::from(dim));
    }
    for dim in o5 {
        args.push(Arg::from(dim));
    }
    for v in kernel {
        args.push(Arg::from(v));
    }
    for v in stride {
        args.push(Arg::from(v));
    }
    for v in padding {
        args.push(Arg::from(v));
    }
    for v in dilation {
        args.push(Arg::from(v));
    }
    args.push(Arg::from(groups));
    args.push(Arg::from(usize::from(transposed)));
    args.push(Arg::from(usize::from(tf32 && input.dtype() == DType::F32)));
    args.push(Arg::from(usize::from(channels_last)));

    // The workspace field (`workspace`, `workspace_bytes`) is the two arguments after the operand
    // and shape fields; the plan entry reads neither.
    let workspace_at = args.len();
    args.push(Arg::from(0));
    args.push(Arg::from(0));
    args.push(Arg::write_bound(wide_input.as_mut()));
    args.push(Arg::write_bound(wide_weight.as_mut()));
    args.push(Arg::write_bound(sum.as_mut()));
    let workspace_bytes = match compute::loads_modules()? {
        true => usize::try_from(compute::plan(&program, &mut args)?.workspace_bytes)
            .map_err(|_| Error::new("a convolution's workspace exceeds the address space"))?,
        false => 0,
    };

    let mut workspace =
        (workspace_bytes > 0).then(|| Tensor::temporary(&[workspace_bytes], DType::U8));
    args[workspace_at] = Arg::write_bound(workspace.as_mut());
    args[workspace_at + 1] = Arg::from(workspace_bytes);
    compute::launch(&program, Grid::linear(1), &mut args)
}

struct BuiltinGridPositions;
impl Kernel<GridPositions> for BuiltinGridPositions {
    fn launch(&self, a: GridPositionsArgs<'_>) -> Result<()> {
        let cells = a.frames * a.height * a.width;
        let values = grid_positions([a.frames, a.height, a.width], a.scale);
        *a.out = Tensor::host(&values, &[3, cells])?;
        Ok(())
    }
}

/// The `[3, cells]` coordinates of the cells of a `[frames, height, width]` grid in row-major
/// order: on each axis of `n` cells, cell `i`'s length-normalized centre `2 · (i + 0.5) / n − 1`
/// in `[-1, 1)`, scaled by `scale` (`create_token_ids(..., "length_normalized")` and the angle
/// scale of the MiniMax-H3 video VAE's rotary embedding). Each value is formed in FP32 in that
/// order, as the reference forms it.
fn grid_positions(extents: [usize; 3], scale: f32) -> Vec<f32> {
    let [frames, height, width] = extents;
    let centre = |index: usize, cells: usize| -> f32 {
        ((index as f32 + 0.5) / cells as f32 * 2.0 - 1.0) * scale
    };

    let cells = frames * height * width;
    let mut values = Vec::with_capacity(3 * cells);
    // Row `axis` of the output holds that axis's coordinate of every cell, in raster order.
    for axis in 0..3 {
        for frame in 0..frames {
            for row in 0..height {
                for column in 0..width {
                    let (index, cells) = match axis {
                        0 => (frame, frames),
                        1 => (row, height),
                        _ => (column, width),
                    };
                    values.push(centre(index, cells));
                }
            }
        }
    }
    values
}

struct BuiltinStitchTiles;
impl Kernel<StitchTiles> for BuiltinStitchTiles {
    fn launch(&self, a: StitchTilesArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;

        let shape = a.rasters.shape();
        if shape.len() != 5 {
            return Err(Error::new(format!(
                "stitch_tiles expects 5D [tiles, channels, frames, tile_h, tile_w], got {shape:?}"
            )));
        }
        let (tiles, channels, frames, tile_h, tile_w) =
            (shape[0], shape[1], shape[2], shape[3], shape[4]);
        let row_ranges = parse_ranges(a.rows)?;
        let col_ranges = parse_ranges(a.columns)?;
        let height = row_ranges
            .iter()
            .map(|&(_, end)| end)
            .max()
            .unwrap_or(tile_h);
        let width = col_ranges
            .iter()
            .map(|&(_, end)| end)
            .max()
            .unwrap_or(tile_w);
        let tile_columns = col_ranges.len().max(1);
        let dtype = a.rasters.dtype();
        let mut out = Tensor::temporary(&[channels, frames, height, width], dtype);

        if tiles > 0 && channels > 0 && frames > 0 && height > 0 && width > 0 {
            // Reorder `[tiles, channels, frames, tile_h, tile_w]` to packed patch-1 tokens
            // `[tiles, frames, tile_h, tile_w, channels]` so `_tile_stitch_kernel` reads each
            // pixel directly with `PATCH_FRAMES = 1, PATCH_SIDE = 1`.
            let permuted = a.rasters.permute(&[0, 2, 3, 4, 1])?;
            let mut tokens = Tensor::temporary(&[tiles, frames, tile_h, tile_w, channels], dtype);
            copy(&permuted, &mut tokens)?;

            let row_table_host =
                Tensor::host(&axis_stitch_table(&row_ranges, height), &[height, 3])?;
            let row_table = Tensor::temporary(&[height, 3], DType::I32);
            base::copy(row_table.handle(), row_table_host.handle())?;

            let col_table_host = Tensor::host(&axis_stitch_table(&col_ranges, width), &[width, 3])?;
            let col_table = Tensor::temporary(&[width, 3], DType::I32);
            base::copy(col_table.handle(), col_table_host.handle())?;

            let out_strides = out.strides();
            let token_rows = frames * tile_h * tile_w;
            let constants: [Constant; 18] = [
                ("tokens_ptr", ptr_unaligned(dtype)),
                ("rows_ptr", I32_PTR_UNALIGNED),
                ("columns_ptr", I32_PTR_UNALIGNED),
                ("out_ptr", ptr_unaligned(dtype)),
                ("frames", U32_ARG),
                ("width", U32_ARG),
                ("out_stride0", I64_ARG),
                ("out_stride1", I64_ARG),
                ("out_stride2", I64_ARG),
                ("tile_columns", U32_ARG),
                ("token_rows", U32_ARG),
                ("tile_height", U32_ARG),
                ("tile_width", U32_ARG),
                ("CHANNELS", Value::from(channels)),
                ("PATCH_FRAMES", Value::Integer(1)),
                ("PATCH_SIDE", Value::Integer(1)),
                ("BLOCK", Value::from(BLOCK)),
                ("num_warps", Value::Integer(8)),
            ];
            let program = compute::module(TILE_STITCH_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([width.div_ceil(BLOCK), height, channels * frames]),
                &mut [
                    Arg::Read(&tokens),
                    Arg::Read(&row_table),
                    Arg::Read(&col_table),
                    Arg::Write(&mut out),
                    Arg::from(frames),
                    Arg::from(width),
                    Arg::from(out_strides[0]),
                    Arg::from(out_strides[1]),
                    Arg::from(out_strides[2]),
                    Arg::from(tile_columns),
                    Arg::from(token_rows),
                    Arg::from(tile_h),
                    Arg::from(tile_w),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

/// The tensor library's convolution (`hlse::primitives::Conv`) on its cuDNN module, into the
/// output the caller allocated.
struct BuiltinConv;
impl Kernel<Conv> for BuiltinConv {
    fn launch(&self, a: ConvArgs<'_>) -> Result<()> {
        // The filter's spatial extents, one or three; an axis past the rank is one tap.
        let mut taps = [1_usize; 3];
        for (tap, &extent) in taps.iter_mut().zip(a.weight.shape().iter().skip(2)) {
            *tap = extent;
        }
        let window = |values: [u32; 3]| values.map(|value| value as usize);
        launch_conv(
            a.input,
            a.weight,
            a.bias,
            a.out,
            taps,
            window(a.stride),
            window(a.padding),
            window(a.dilation),
            a.groups as usize,
            a.transposed,
            a.precision == ProductPrecision::Tf32,
        )
    }
}

struct BuiltinSnake;
impl Kernel<Snake> for BuiltinSnake {
    fn launch(&self, a: SnakeArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let shape = a.x.shape();
        if shape.len() != 3 {
            return Err(Error::new(format!(
                "snake expects 3D [batch, channels, width], got {shape:?}"
            )));
        }
        let (batch, channels, width) = (shape[0], shape[1], shape[2]);
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        let count = numel(&shape);
        if count > 0 {
            let dtype = a.x.dtype();
            let constants: [Constant; 9] = [
                ("x_ptr", ptr_unaligned(dtype)),
                ("alpha_ptr", ptr_unaligned(a.alpha.dtype())),
                ("out_ptr", ptr_unaligned(out.dtype())),
                ("rows", I64_ARG),
                ("channels", I32_ARG),
                ("width", I32_ARG),
                ("BLOCK", Value::from(BLOCK)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(SNAKE_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(count.div_ceil(BLOCK)),
                &mut [
                    Arg::Read(a.x),
                    Arg::Read(a.alpha),
                    Arg::Write(&mut out),
                    Arg::from(batch),
                    Arg::from(channels),
                    Arg::from(width),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinAdaptiveAvgPool;
impl Kernel<AdaptiveAvgPool> for BuiltinAdaptiveAvgPool {
    fn launch(&self, a: AdaptiveAvgPoolArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let shape = a.x.shape();
        if shape.len() != 3 {
            return Err(Error::new(format!(
                "adaptive_avg_pool expects 3D [rows, heads, width], got {shape:?}"
            )));
        }
        let (num_rows, heads, width) = (shape[0], shape[1], shape[2]);
        let output = a.columns;
        let mut out = Tensor::temporary(&[num_rows, output], a.x.dtype());
        if num_rows > 0 && heads > 0 && width > 0 && output > 0 {
            let window = width.div_ceil(output) + 1;
            let constants: [Constant; 13] = [
                ("x", ptr_unaligned(a.x.dtype())),
                ("out", ptr_unaligned(out.dtype())),
                ("rows", I64_ARG),
                ("heads", I32_ARG),
                ("width", I32_ARG),
                ("output", I32_ARG),
                ("HEADS", Value::from(heads)),
                ("WIDTH", Value::from(width)),
                ("OUTPUT", Value::from(output)),
                ("WINDOW", Value::from(window)),
                ("BLOCK", Value::from(BLOCK)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(ADAPTIVE_POOL_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear((num_rows * output).div_ceil(BLOCK)),
                &mut [
                    Arg::Read(a.x),
                    Arg::Write(&mut out),
                    Arg::from(num_rows),
                    Arg::from(heads),
                    Arg::from(width),
                    Arg::from(output),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinActivation1d;
impl Kernel<Activation1d> for BuiltinActivation1d {
    fn launch(&self, a: Activation1dArgs<'_>) -> Result<()> {
        const BLOCK: usize = 256;
        let shape = a.x.shape();
        let (batch, channels, length) = match *shape.as_slice() {
            [channels, length] => (None, channels, length),
            [batch, channels, length] => (Some(batch), channels, length),
            _ => {
                return Err(Error::new(format!(
                    "activation1d expects 2D [channels, length] or 3D [batch, channels, length], got {shape:?}"
                )));
            }
        };
        let taps = a.filter_up.width();
        let ratio = a.ratio;
        let padded = length * ratio + taps.saturating_sub(1);
        if taps == 0 || ratio == 0 || padded < taps {
            return Err(Error::new(format!(
                "activation1d invalid filter taps={taps}, ratio={ratio}, length={length}"
            )));
        }
        let out_length = (padded - taps) / ratio + 1;
        let out_shape = match batch {
            Some(b) => vec![b, channels, out_length],
            None => vec![channels, out_length],
        };
        let dtype = a.x.dtype();
        let mut out = Tensor::temporary(&out_shape, dtype);
        if channels > 0 && length > 0 && batch.unwrap_or(1) > 0 {
            let constants: [Constant; 16] = [
                ("values_ptr", ptr(dtype)),
                ("alpha_ptr", F32_PTR_UNALIGNED),
                ("beta_ptr", F32_PTR_UNALIGNED),
                ("filter_up_ptr", ptr(a.filter_up.dtype())),
                ("filter_down_ptr", ptr(a.filter_down.dtype())),
                ("out_ptr", ptr(out.dtype())),
                ("KERNEL", Value::from(taps)),
                ("RATIO", Value::from(ratio)),
                ("BLOCK", Value::from(BLOCK)),
                ("num_warps", Value::Integer(4)),
                ("channels", I32_ARG),
                ("kernel", I32_ARG),
                ("ratio", I32_ARG),
                ("length", I32_ARG),
                ("out_length", I32_ARG),
                ("block", I32_ARG),
            ];
            let program = compute::module(ACTIVATION1D_SOURCE, &constants)?;
            let grid = Grid::new([channels, length.div_ceil(BLOCK), 1]);
            match batch {
                None => {
                    compute::launch(
                        &program,
                        grid,
                        &mut [
                            Arg::Read(a.x),
                            Arg::Read(a.alpha),
                            Arg::Read(a.beta),
                            Arg::Read(a.filter_up),
                            Arg::Read(a.filter_down),
                            Arg::Write(&mut out),
                            Arg::from(channels),
                            Arg::from(taps),
                            Arg::from(ratio),
                            Arg::from(length),
                            Arg::from(out_length),
                            Arg::from(BLOCK),
                        ],
                    )?;
                }
                Some(b_count) => {
                    for b in 0..b_count {
                        let x_b = a.x.narrow(0, b, 1)?.reshape(&[channels, length])?;
                        let mut o_b = out.narrow(0, b, 1)?.reshape(&[channels, out_length])?;
                        compute::launch(
                            &program,
                            grid,
                            &mut [
                                Arg::Read(&x_b),
                                Arg::Read(a.alpha),
                                Arg::Read(a.beta),
                                Arg::Read(a.filter_up),
                                Arg::Read(a.filter_down),
                                Arg::Write(&mut o_b),
                                Arg::from(channels),
                                Arg::from(taps),
                                Arg::from(ratio),
                                Arg::from(length),
                                Arg::from(out_length),
                                Arg::from(BLOCK),
                            ],
                        )?;
                    }
                }
            }
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinBlend;
impl Kernel<Blend> for BuiltinBlend {
    fn launch(&self, a: BlendArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let shape = a.current.shape();
        if shape.len() != 4 {
            return Err(Error::new(format!(
                "blend expects 4D [channels, frames, rows, columns], got {shape:?}"
            )));
        }
        if !matches!(a.axis, 1..=3) {
            return Err(Error::new(format!(
                "blend supports axis 1, 2, or 3, got {}",
                a.axis
            )));
        }
        let dtype = a.current.dtype();
        let mut out = Tensor::temporary(&shape, dtype);
        let count = numel(&shape);
        if count > 0 {
            // `_cross_fade_kernel` blends along axis 2 (`rows`) or axis 3 (`columns`) using
            // explicit outer strides. For axis 1 (`frames`), swap axes 1 and 2 in the logical
            // extents and strides with `AXIS = 2`, leaving the unit-strided last axis intact.
            let prev_s = a.previous.strides();
            let cur_s = a.current.strides();
            let out_s = out.strides();
            let (kernel_axis, frames, rows_dim, ps, cs, os) = if a.axis == 1 {
                (
                    2usize,
                    shape[2],
                    shape[1],
                    [prev_s[0], prev_s[2], prev_s[1]],
                    [cur_s[0], cur_s[2], cur_s[1]],
                    [out_s[0], out_s[2], out_s[1]],
                )
            } else {
                (
                    a.axis,
                    shape[1],
                    shape[2],
                    [prev_s[0], prev_s[1], prev_s[2]],
                    [cur_s[0], cur_s[1], cur_s[2]],
                    [out_s[0], out_s[1], out_s[2]],
                )
            };
            let constants: [Constant; 24] = [
                ("previous_ptr", ptr_unaligned(dtype)),
                ("current_ptr", ptr_unaligned(dtype)),
                ("out_ptr", ptr_unaligned(dtype)),
                ("extent", U32_ARG),
                ("axis", U32_ARG),
                ("channels", U32_ARG),
                ("frames", U32_ARG),
                ("rows", U32_ARG),
                ("columns", U32_ARG),
                ("previous_stride0", U32_ARG),
                ("previous_stride1", U32_ARG),
                ("previous_stride2", U32_ARG),
                ("current_stride0", U32_ARG),
                ("current_stride1", U32_ARG),
                ("current_stride2", U32_ARG),
                ("out_stride0", U32_ARG),
                ("out_stride1", U32_ARG),
                ("out_stride2", U32_ARG),
                ("block", U32_ARG),
                ("AXIS", Value::from(kernel_axis)),
                ("BLOCK", Value::from(BLOCK)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(8)),
                ("enable_fp_fusion", Value::Bool(false)),
            ];
            let program = compute::module(CROSS_FADE_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(count.div_ceil(BLOCK)),
                &mut [
                    Arg::Read(a.previous),
                    Arg::Read(a.current),
                    Arg::Write(&mut out),
                    Arg::from(a.extent),
                    Arg::from(kernel_axis),
                    Arg::from(shape[0]),
                    Arg::from(frames),
                    Arg::from(rows_dim),
                    Arg::from(shape[3]),
                    Arg::from(ps[0]),
                    Arg::from(ps[1]),
                    Arg::from(ps[2]),
                    Arg::from(cs[0]),
                    Arg::from(cs[1]),
                    Arg::from(cs[2]),
                    Arg::from(os[0]),
                    Arg::from(os[1]),
                    Arg::from(os[2]),
                    Arg::from(BLOCK),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinCausalPad;
impl Kernel<CausalPad> for BuiltinCausalPad {
    fn launch(&self, a: CausalPadArgs<'_>) -> Result<()> {
        const ROW_PIXELS: usize = 512;
        const ROW_ELEMENTS: usize = 2048;
        const PAD_PIXELS: usize = 32;
        const PAD_CHANNELS: usize = 64;

        let in_shape = a.x.shape();
        if in_shape.len() != 5 {
            return Err(Error::new(format!(
                "causal_pad expects 5D input, got {in_shape:?}"
            )));
        }
        let [top, bottom, left, right] = a.spatial;
        let (batch, channels, in_frames, height, width) = (
            in_shape[0],
            in_shape[1],
            in_shape[2],
            in_shape[3],
            in_shape[4],
        );
        let out_frames = in_frames + a.front;
        let out_height = height + top + bottom;
        let out_width = width + left + right;
        let out_shape = [batch, channels, out_frames, out_height, out_width];
        let mut out = Tensor::temporary(&out_shape, a.x.dtype());
        if numel(&out_shape) > 0 {
            let in_s = a.x.strides();
            let out_s = out.strides();
            let row_major = out_s == crate::triton::contiguous_strides(&out_shape);
            let (block_pixels, block_channels) = if in_s[4] == 1 && row_major {
                let pixels = ROW_PIXELS.min(out_width.next_power_of_two().max(1));
                (pixels, ROW_ELEMENTS / pixels)
            } else {
                (PAD_PIXELS, PAD_CHANNELS)
            };
            let reflect = a.padding == padding::REFLECT;
            let dtype = a.x.dtype();
            let constants: [Constant; 25] = [
                ("values", ptr_unaligned(dtype)),
                ("out", ptr_unaligned(dtype)),
                ("stride_batch", I32_ARG),
                ("stride_channel", I32_ARG),
                ("stride_frame", I32_ARG),
                ("stride_height", I32_ARG),
                ("stride_width", I32_ARG),
                ("out_batch", I32_ARG),
                ("out_channel", I32_ARG),
                ("out_frame_stride", I32_ARG),
                ("out_height_stride", I32_ARG),
                ("out_width_stride", I32_ARG),
                ("height", I32_ARG),
                ("width", I32_ARG),
                ("out_frames", I32_ARG),
                ("out_height", I32_ARG),
                ("out_width", I32_ARG),
                ("channels", I32_ARG),
                ("pad_top", I32_ARG),
                ("pad_left", I32_ARG),
                ("pad_front", I32_ARG),
                ("reflect", Value::Bool(reflect)),
                ("block_pixels", Value::from(block_pixels)),
                ("block_channels", Value::from(block_channels)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(FRAME_PAD_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([
                    batch * out_frames * out_height,
                    out_width.div_ceil(block_pixels),
                    channels.div_ceil(block_channels),
                ]),
                &mut [
                    Arg::Read(a.x),
                    Arg::Write(&mut out),
                    Arg::from(in_s[0]),
                    Arg::from(in_s[1]),
                    Arg::from(in_s[2]),
                    Arg::from(in_s[3]),
                    Arg::from(in_s[4]),
                    Arg::from(out_s[0]),
                    Arg::from(out_s[1]),
                    Arg::from(out_s[2]),
                    Arg::from(out_s[3]),
                    Arg::from(out_s[4]),
                    Arg::from(height),
                    Arg::from(width),
                    Arg::from(out_frames),
                    Arg::from(out_height),
                    Arg::from(out_width),
                    Arg::from(channels),
                    Arg::from(top),
                    Arg::from(left),
                    Arg::from(a.front),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinFrameNormPad;
impl Kernel<FrameNormPad> for BuiltinFrameNormPad {
    fn launch(&self, a: FrameNormPadArgs<'_>) -> Result<()> {
        let in_shape = a.x.shape();
        if in_shape.len() != 5 {
            return Err(Error::new(format!(
                "frame_norm_pad expects 5D input, got {in_shape:?}"
            )));
        }
        let [top, bottom, left, right] = a.spatial;
        let (batch, channels, frames, height, width) = (
            in_shape[0],
            in_shape[1],
            in_shape[2],
            in_shape[3],
            in_shape[4],
        );
        if a.groups == 0 || !channels.is_multiple_of(a.groups) {
            return Err(Error::new(format!(
                "frame_norm_pad: {channels} channels do not divide into {} groups",
                a.groups
            )));
        }
        let out_frames = frames + a.front;
        let out_rows = height + top + bottom;
        let out_columns = width + left + right;
        let out_shape = [batch, channels, out_frames, out_rows, out_columns];
        let out = Tensor::temporary(&out_shape, a.x.dtype());
        if batch > 0 && frames > 0 && channels > 0 {
            let in_s = a.x.strides();
            let out_s = out.strides();
            let pixel_stride = if in_s[4] == 1 && in_s[3] == width && in_s[2] == height * width {
                1usize
            } else if in_s[1] == 1
                && in_s[4] == channels
                && in_s[3] == width * channels
                && in_s[2] == height * width * channels
            {
                channels
            } else {
                return Err(Error::new(format!(
                    "frame_norm_pad expects channel-first or channels-last input, got strides {in_s:?}"
                )));
            };
            let pixels = height * width;
            let channels_per_group = channels / a.groups;
            let has_affine = a.weight.handle() != 0 && a.bias.handle() != 0;
            // The kernel's `Normalization` (`frame/norm_pad/norm_pad.h`): 0 fused, 1 centered, 2 a
            // single pixel.
            let normalization = if pixels == 1 {
                2usize
            } else if has_affine {
                0usize
            } else {
                1usize
            };
            let reflect = usize::from(a.padding == padding::REFLECT);

            let mean = Tensor::temporary(&[batch * frames, a.groups], DType::F32);
            let rstd = Tensor::temporary(&[batch * frames, a.groups], DType::F32);
            let moments_prog = compute::module(FRAME_MOMENTS_SOURCE, &[])?;
            let norm_pad_prog = compute::module(FRAME_NORM_PAD_SOURCE, &[])?;

            for sample in 0..batch {
                let x_s = a.x.narrow(0, sample, 1)?;
                let mut mean_s = mean.narrow(0, sample * frames, frames)?;
                let mut rstd_s = rstd.narrow(0, sample * frames, frames)?;
                compute::launch(
                    &moments_prog,
                    Grid::linear(1),
                    &mut [
                        Arg::Read(&x_s),
                        Arg::from(in_s[0]),
                        Arg::from(in_s[1]),
                        Arg::from(in_s[2]),
                        Arg::from(pixel_stride),
                        Arg::from(frames),
                        Arg::from(pixels),
                        Arg::from(channels_per_group),
                        Arg::from(a.groups),
                        Arg::from(a.eps),
                        Arg::Write(&mut mean_s),
                        Arg::Write(&mut rstd_s),
                    ],
                )?;

                let mut out_s_view = out.narrow(0, sample, 1)?;
                let mut norm_args = vec![
                    Arg::Read(&x_s),
                    Arg::from(in_s[0]),
                    Arg::from(in_s[1]),
                    Arg::from(in_s[2]),
                    Arg::Read(&mean_s),
                    Arg::Read(&rstd_s),
                ];
                if has_affine {
                    norm_args.push(Arg::Read(a.weight));
                    norm_args.push(Arg::Read(a.bias));
                } else {
                    norm_args.push(Arg::from(0));
                    norm_args.push(Arg::from(0));
                }
                norm_args.extend([
                    Arg::Write(&mut out_s_view),
                    Arg::from(out_s[0]),
                    Arg::from(out_s[1]),
                    Arg::from(out_s[2]),
                    Arg::from(out_s[3]),
                    Arg::from(out_s[4]),
                    Arg::from(channels),
                    Arg::from(frames),
                    Arg::from(height),
                    Arg::from(width),
                    Arg::from(out_frames),
                    Arg::from(out_rows),
                    Arg::from(out_columns),
                    Arg::from(channels_per_group),
                    Arg::from(a.groups),
                    Arg::from(top),
                    Arg::from(left),
                    Arg::from(a.front),
                    Arg::from(reflect),
                    Arg::from(normalization),
                ]);
                compute::launch(&norm_pad_prog, Grid::linear(1), &mut norm_args)?;
            }
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinPhiloxNormalLike;
impl Kernel<PhiloxNormalLike> for BuiltinPhiloxNormalLike {
    fn launch(&self, a: PhiloxNormalLikeArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let shape = a.like.shape();
        let mut out = Tensor::temporary(&shape, a.like.dtype());
        let count = numel(&shape);
        if count > 0 {
            // Reassemble the full 64-bit Philox key into a 1-element device `I64` table and
            // launch with `ROWS = true` so the upper 32 bits are never truncated on `wasm32`.
            let key_bits: u64 = ((a.seed_high as u64) << 32) | ((a.seed_low as u64) & 0xffff_ffff);
            let keys_host = Tensor::host(&[key_bits as i64], &[1])?;
            let keys_dev = Tensor::temporary(&[1], DType::I64);
            base::copy(keys_dev.handle(), keys_host.handle())?;

            let constants: [Constant; 11] = [
                ("out_ptr", ptr_unaligned(out.dtype())),
                ("keys_ptr", I64_PTR_UNALIGNED),
                ("elements", I64_ARG),
                ("stage", I32_ARG),
                ("draw", I32_ARG),
                ("key", I64_ARG),
                ("offset", I64_ARG),
                ("BLOCK", Value::from(BLOCK)),
                ("NORMAL", Value::Bool(true)),
                ("ROWS", Value::Bool(true)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(PHILOX_NOISE_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([1, count.div_ceil(BLOCK), 1]),
                &mut [
                    Arg::Write(&mut out),
                    Arg::Read(&keys_dev),
                    Arg::from(count),
                    Arg::from(0),
                    Arg::from(0),
                    Arg::from(0),
                    Arg::from(a.offset),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

pub(super) fn register() {
    register::kernel::<GridPositions>("", BuiltinGridPositions);
    register::kernel::<StitchTiles>("", BuiltinStitchTiles);
    register::kernel::<Conv>("", BuiltinConv);
    register::kernel::<Snake>("", BuiltinSnake);
    register::kernel::<AdaptiveAvgPool>("", BuiltinAdaptiveAvgPool);
    register::kernel::<Activation1d>("", BuiltinActivation1d);
    register::kernel::<Blend>("", BuiltinBlend);
    register::kernel::<CausalPad>("", BuiltinCausalPad);
    register::kernel::<FrameNormPad>("", BuiltinFrameNormPad);
    register::kernel::<PhiloxNormalLike>("", BuiltinPhiloxNormalLike);
}

#[cfg(test)]
mod tests {
    use super::grid_positions;

    /// Each axis's coordinates are its cells' centres normalized to `[-1, 1)` and scaled, in the
    /// grid's raster order: the time of every cell of a frame, then the row, then the column.
    #[test]
    fn grid_positions_are_length_normalized_cell_centres() {
        let values = grid_positions([2, 1, 4], 2.0);
        let (time, row, column) = (&values[0..8], &values[8..16], &values[16..24]);

        assert_eq!(time, [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(row, [0.0; 8]);
        assert_eq!(column, [-1.5, -0.5, 0.5, 1.5, -1.5, -0.5, 0.5, 1.5]);
    }
}
