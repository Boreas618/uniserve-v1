//! The kernels of `ops::frame`'s operators: the causal pad on a Triton program, and the frame's
//! group statistics and its normalized, activated and padded copy on two native modules.
//!
//! `frame_moments` and `frame_norm_pad` reproduce PyTorch's group norm bit for bit: the moments
//! with ATen's own Welford operator, block reduction and launch width (`moments/moments.cu`), the
//! apply with the arithmetic of PyTorch's CUDA kernels and its SiLU (`norm_pad/norm_pad.cu`). Each
//! module launches its own grid over one sample's frames, so a call of several samples is one
//! entry call per sample. Every extent, stride, the epsilon, the normalization branch and the
//! storage order travel in the call structure, so each module is compiled once.

use std::ffi::c_char;

use ops::abi::{self, MESSAGE};
use ops::compute::{self, Arg, File, Source, Value};
use ops::frame::{
    FrameMoments, FrameMomentsArgs, FrameNormPad, FrameNormPadArgs, FramePad, FramePadArgs,
    is_channels_last,
};
use ops::{Error, Kernel, LaunchGrid, NativeCall, Op, Operand, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

/// `frame_pad`'s Triton program: one program writes a row segment of the padded output through
/// both operands' strides.
const FRAME_PAD: Source = Source::Triton {
    files: &[File {
        path: "frame_pad.py",
        text: include_str!("frame_pad.py"),
    }],
    module: "frame_pad",
    kernel: "_frame_pad_kernel",
};

/// `frame_moments`' native module: ATen's Welford reduction of each frame's channel groups.
const MOMENTS: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("moments/build.py"),
        },
        File {
            path: "moments.cu",
            text: include_str!("moments/moments.cu"),
        },
    ],
    module: "build",
};

/// `frame_norm_pad`'s native module: the normalization, the SiLU and the padded store in one pass.
const NORM_PAD: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("norm_pad/build.py"),
        },
        File {
            path: "norm_pad.cu",
            text: include_str!("norm_pad/norm_pad.cu"),
        },
    ],
    module: "build",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<FramePad, _>(crate::PACKAGE, "", FramePadTriton);
    registry.kernel::<FrameMoments, _>(crate::PACKAGE, "", MomentsNative);
    registry.kernel::<FrameNormPad, _>(crate::PACKAGE, "", NormPadNative);
}

/// The output columns one `frame_pad` program covers when the source and the output rows are
/// contiguous.
const ROW_PIXELS: u32 = 512;

/// The elements one contiguous `frame_pad` program handles.
const ROW_ELEMENTS: u32 = 2048;

/// The columns one `frame_pad` program handles when its rows are not contiguous.
const PAD_PIXELS: u32 = 32;

/// The channels one `frame_pad` program handles when its rows are not contiguous.
const PAD_CHANNELS: u32 = 64;

/// The columns and channels one `frame_pad` program covers.
///
/// A unit-strided source with a contiguous output traverses a whole output row at a time, up to
/// [`ROW_PIXELS`]: one of the two axes the block covers is then contiguous in each operand. A
/// channels-last source, a channels-last output, or any other pair traverses fixed tiles of columns
/// and channels, which coalesces in the layout the operands are stored in.
fn pad_tiles(values: &Operand, out: &Operand) -> (u32, u32) {
    if values.last_stride() == 1 && out.is_row_major() {
        let pixels = ROW_PIXELS.min(out.dim(4).next_power_of_two().max(1) as u32);
        (pixels, ROW_ELEMENTS / pixels)
    } else {
        (PAD_PIXELS, PAD_CHANNELS)
    }
}

/// `value` as one of the program's 32-bit words, or the refusal naming it.
fn word(name: &str, value: u64) -> Result<i32> {
    i32::try_from(value).map_err(|_| {
        Error::argument(
            FramePad::NAME,
            format!("the {name} {value} does not fit the kernel's int32"),
        )
    })
}

/// `frame_pad` on its Triton program.
struct FramePadTriton;

impl Kernel<FramePad> for FramePadTriton {
    fn launch(&self, args: FramePadArgs) -> Result<()> {
        const NAME: &str = FramePad::NAME;

        args.values.require_rank(NAME, 5)?;
        args.out.require_rank(NAME, 5)?;
        let dtype = args.values.dtype;
        if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) || args.out.dtype != dtype {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} values into {} output; the pad copies bf16, f16 or f32 into its own type",
                    abi::name(dtype),
                    abi::name(args.out.dtype)
                ),
            ));
        }
        if !args.out.is_row_major() && !is_channels_last(&args.out) {
            return Err(Error::argument(
                NAME,
                "the output is neither contiguous nor channels-last".to_owned(),
            ));
        }
        let (batch, channels) = (args.values.dim(0), args.values.dim(1));
        if args.out.dim(0) != batch || args.out.dim(1) != channels {
            return Err(Error::argument(
                NAME,
                format!(
                    "the output holds {} batches and {} channels, the source {batch} and {channels}",
                    args.out.dim(0),
                    args.out.dim(1)
                ),
            ));
        }
        let (height, width) = (args.values.dim(3), args.values.dim(4));
        let (out_frames, out_height, out_width) =
            (args.out.dim(2), args.out.dim(3), args.out.dim(4));
        if args.top >= out_height
            || args.left >= out_width
            || args.top + height > out_height
            || args.left + width > out_width
        {
            return Err(Error::argument(
                NAME,
                format!(
                    "a {height}x{width} source at ({}, {}) does not fit a {out_height}x{out_width} \
                     output",
                    args.top, args.left
                ),
            ));
        }
        if out_frames < args.values.dim(2) || args.front != out_frames - args.values.dim(2) {
            return Err(Error::argument(
                NAME,
                format!(
                    "the output holds {out_frames} frames for {} source frames, the call pads {}",
                    args.values.dim(2),
                    args.front
                ),
            ));
        }

        // Every stride, extent and padding is a 32-bit word, as the eager launch casts them: the
        // five source strides, the five output strides, then the extents and the padding.
        let mut words = Vec::with_capacity(19);
        for (name, stride) in ["source stride"; 5].into_iter().zip(args.values.strides()) {
            words.push(word(name, *stride as u64)?);
        }
        for (name, stride) in ["output stride"; 5].into_iter().zip(args.out.strides()) {
            words.push(word(name, *stride as u64)?);
        }
        for (name, value) in [
            ("height", height),
            ("width", width),
            ("output frames", out_frames),
            ("output height", out_height),
            ("output width", out_width),
            ("channels", channels),
            ("top padding", args.top),
            ("left padding", args.left),
            ("front padding", args.front),
        ] {
            words.push(word(name, value)?);
        }

        let (block_pixels, block_channels) = pad_tiles(&args.values, &args.out);
        let mut constants = vec![
            ("values", pointer(dtype, false)),
            ("out", pointer(dtype, false)),
        ];
        // The words' parameters, in the program's order: every one an `i32`.
        constants.extend(
            [
                "stride_batch",
                "stride_channel",
                "stride_frame",
                "stride_height",
                "stride_width",
                "out_batch",
                "out_channel",
                "out_frame_stride",
                "out_height_stride",
                "out_width_stride",
                "height",
                "width",
                "out_frames",
                "out_height",
                "out_width",
                "channels",
                "pad_top",
                "pad_left",
                "pad_front",
            ]
            .map(|name| (name, Value::of("i32"))),
        );
        constants.extend([
            ("reflect", args.reflect.into()),
            ("block_pixels", block_pixels.into()),
            ("block_channels", block_channels.into()),
            ("num_warps", 4_i64.into()),
        ]);
        let module = compute::module(&FRAME_PAD, &constants)?;

        let grid = LaunchGrid::new([
            batch * out_frames * out_height,
            out_width.div_ceil(u64::from(block_pixels)),
            channels.div_ceil(u64::from(block_channels)),
        ])?;
        let mut arguments = vec![Arg::Read(&args.values), Arg::Write(&args.out)];
        arguments.extend(words.into_iter().map(Arg::I32));
        compute::launch(&module, grid, &mut arguments)
    }
}

/// The element step between neighbouring pixels of one frame, in either layout a video tensor is
/// stored in.
///
/// A frame's reduction is a group's channels by its pixels, in PyTorch's folded order, whatever the
/// storage order is; the layout changes only where the next pixel is. Channel-first storage keeps a
/// frame's pixels of one channel contiguous, so the step is `1`. Channels-last storage keeps a
/// pixel's channels contiguous and moves a pixel by the channel count. Anything else is refused by
/// name rather than traversed at the wrong stride: the reduction would still produce two plausible
/// numbers. The batch axis is not constrained: the entry is told its step and never derives it.
fn pixel_stride(values: &Operand) -> Result<i64> {
    let (channels, height, width) = (values.dim(1), values.dim(3), values.dim(4));
    let stride = |axis| values.stride(axis);
    // Channel-first: `[batch, channels, frames, height, width]`, a frame's pixels contiguous.
    if stride(4) == 1 && stride(3) == width && stride(2) == height * width {
        return Ok(1);
    }
    // Channels-last: the same logical axes, a pixel's channels contiguous.
    if stride(1) == 1
        && stride(4) == channels
        && stride(3) == width * channels
        && stride(2) == height * width * channels
    {
        return Ok(i64::try_from(channels).unwrap_or(i64::MAX));
    }
    Err(Error::argument(
        FrameMoments::NAME,
        format!(
            "the frame's pixels are in neither layout a video tensor is stored in: strides {:?} \
             for {:?} are not channel-first (a frame's pixels contiguous) nor channels-last (a \
             pixel's channels contiguous)",
            values.strides(),
            values.dims(),
        ),
    ))
}

/// Refuses statistics buffers other than `[batch · frames, groups]` FP32 rows.
fn require_statistics(
    operator: &'static str,
    rows: u64,
    groups: u64,
    statistics: [(&str, &Operand); 2],
) -> Result<()> {
    for (name, view) in statistics {
        if view.dtype != DType::F32 {
            return Err(Error::argument(
                operator,
                format!("the {name} buffer is {}, not f32", abi::name(view.dtype)),
            ));
        }
        view.require_shape(operator, &[rows, groups])?;
        view.require_row(operator, DType::F32, groups)?;
        if rows > 1 && view.stride(0) != groups {
            return Err(Error::argument(
                operator,
                format!(
                    "the {name} buffer's rows are {} elements apart, not {groups}: the entry reads \
                     them packed",
                    view.stride(0)
                ),
            ));
        }
    }
    Ok(())
}

/// Refuses a group count that does not divide `channels`.
fn require_groups(operator: &'static str, channels: u64, groups: u64) -> Result<()> {
    if groups == 0 || !channels.is_multiple_of(groups) {
        return Err(Error::argument(
            operator,
            format!("{channels} channels do not divide into {groups} groups"),
        ));
    }
    Ok(())
}

/// The bytes between consecutive elements of an FP32 operand along `axis`.
fn f32_bytes(view: &Operand, axis: usize) -> u64 {
    view.stride(axis) * 4
}

/// The call structure of `frame_moments`' module, declared to it as
/// `uniserve_frame_moments_call` (`uniserve_frame_moments.h`, generated with its layout asserted:
/// `headers`).
#[derive(Clone, Copy, abi::Layout)]
#[repr(C)]
pub(crate) struct FrameMomentsCall {
    /// The values' address.
    pub(crate) values: u64,
    /// Elements between batches.
    pub(crate) values_batch: i64,
    /// Elements between channels.
    pub(crate) values_channel: i64,
    /// Elements between frames.
    pub(crate) values_frame: i64,
    /// Elements between neighbouring pixels of one frame: `1` channel-first, the channel count
    /// channels-last. A frame's reduction is `[channels, pixels]` in PyTorch's folded order in
    /// either layout; only the address of the next pixel changes.
    pub(crate) values_pixel: i64,
    /// Frames per batch.
    pub(crate) frames: i64,
    /// Pixels per frame and channel, `height · width`.
    pub(crate) pixels: i64,
    /// Channels in one group.
    pub(crate) channels_per_group: i64,
    /// Groups per frame.
    pub(crate) groups: i64,
    /// The epsilon added to the variance before its reciprocal square root.
    pub(crate) epsilon: f32,
    /// The mean buffer's address, `[frames, groups]` FP32 of one sample.
    pub(crate) mean: u64,
    /// The reciprocal standard deviation buffer's address, the same shape.
    pub(crate) rstd: u64,
    /// The entry's NUL-terminated error message.
    pub(crate) error: [c_char; MESSAGE],
}

impl NativeCall for FrameMomentsCall {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// `frame_moments` on its native module.
struct MomentsNative;

impl Kernel<FrameMoments> for MomentsNative {
    fn launch(&self, args: FrameMomentsArgs) -> Result<()> {
        const NAME: &str = FrameMoments::NAME;

        args.values.require_rank(NAME, 5)?;
        if args.values.dtype != DType::F32 {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} values; the moments reduce f32 values",
                    abi::name(args.values.dtype)
                ),
            ));
        }
        let pixel = pixel_stride(&args.values)?;
        let (batch, channels, frames) =
            (args.values.dim(0), args.values.dim(1), args.values.dim(2));
        require_groups(NAME, channels, args.groups)?;
        require_statistics(
            NAME,
            batch * frames,
            args.groups,
            [("mean", &args.mean), ("rstd", &args.rstd)],
        )?;
        let module = compute::module(&MOMENTS, &[])?;

        // The entry reduces one sample's frames per call: each sample is one call, its values and
        // its rows of statistics offset by the sample.
        let pixels = args.values.dim(3) * args.values.dim(4);
        let sample_statistics = frames * args.groups * 4;
        for sample in 0..batch {
            let mut call = FrameMomentsCall {
                values: args.values.ptr.address() + sample * f32_bytes(&args.values, 0),
                values_batch: args.values.stride(0) as i64,
                values_channel: args.values.stride(1) as i64,
                values_frame: args.values.stride(2) as i64,
                values_pixel: pixel,
                frames: frames as i64,
                pixels: pixels as i64,
                channels_per_group: (channels / args.groups) as i64,
                groups: args.groups as i64,
                epsilon: args.eps,
                mean: args.mean.ptr.address() + sample * sample_statistics,
                rstd: args.rstd.ptr.address() + sample * sample_statistics,
                error: [0; MESSAGE],
            };
            compute::launch(
                &module,
                LaunchGrid::linear(1)?,
                &mut [Arg::Native(&mut call)],
            )?;
        }
        Ok(())
    }
}

/// The normalization a frame's values take in `frame_norm_pad`: the branch PyTorch's
/// `GroupNormKernelImplInternal` takes for the parameters and the frame's size. The call carries
/// its number (`uniserve_normalization`).
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Normalization {
    /// `ComputeFusedParamsCUDAKernel`'s `a = rstd · gamma` and `b = −a · mean + beta`, then the
    /// apply's `a · x + b`.
    Fused = 0,
    /// No affine parameters: `(x − mean) · rstd`.
    Centered = 1,
    /// One-pixel frames (`GroupNorm1dForward`).
    SinglePixel = 2,
}

/// The call structure of `frame_norm_pad`'s module, declared to it as
/// `uniserve_frame_norm_pad_call` (`uniserve_frame_norm_pad.h`, generated with its layout
/// asserted: `headers`).
#[derive(Clone, Copy, abi::Layout)]
#[repr(C)]
pub(crate) struct FrameNormPadCall {
    /// The values' address.
    pub(crate) values: u64,
    /// Elements between batches.
    pub(crate) values_batch: i64,
    /// Elements between channels.
    pub(crate) values_channel: i64,
    /// Elements between frames.
    pub(crate) values_frame: i64,
    /// The per-frame group means' address.
    pub(crate) mean: u64,
    /// The per-frame reciprocal standard deviations' address.
    pub(crate) rstd: u64,
    /// The weight's address, or zero when the kernel normalizes without one.
    pub(crate) weight: u64,
    /// The bias's address, or zero when the kernel normalizes without one.
    pub(crate) bias: u64,
    /// The padded output's address.
    pub(crate) out: u64,
    /// Elements between output batches.
    pub(crate) out_batch: i64,
    /// Elements between output channels.
    pub(crate) out_channel: i64,
    /// Elements between output frames.
    pub(crate) out_frame: i64,
    /// Elements between output rows.
    pub(crate) out_height: i64,
    /// Elements between output columns.
    pub(crate) out_width: i64,
    /// Channels of the source.
    pub(crate) channels: i64,
    /// Frames of the source.
    pub(crate) frames: i64,
    /// Rows of the source.
    pub(crate) height: i64,
    /// Columns of the source.
    pub(crate) width: i64,
    /// Frames of the output.
    pub(crate) out_frames: i64,
    /// Rows of the output.
    pub(crate) out_rows: i64,
    /// Columns of the output.
    pub(crate) out_columns: i64,
    /// Channels in one group.
    pub(crate) channels_per_group: i64,
    /// Groups per frame.
    pub(crate) groups: i64,
    /// Output rows above the source.
    pub(crate) top: i64,
    /// Output columns left of the source.
    pub(crate) left: i64,
    /// Zero frames written before the source.
    pub(crate) front: i64,
    /// Mirror the padded rows and columns instead of replicating them.
    pub(crate) reflect: i32,
    /// The [`Normalization`] the kernel takes, by its number.
    pub(crate) normalization: i32,
    /// The entry's NUL-terminated error message.
    pub(crate) error: [c_char; MESSAGE],
}

impl NativeCall for FrameNormPadCall {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// Refuses arguments `frame_norm_pad`'s module does not compute, and names the normalization it
/// takes for them.
fn check_norm_pad(args: &FrameNormPadArgs) -> Result<Normalization> {
    const NAME: &str = FrameNormPad::NAME;

    args.values.require_rank(NAME, 5)?;
    args.out.require_rank(NAME, 5)?;
    if args.values.dtype != DType::F32 || args.out.dtype != DType::F32 {
        return Err(Error::argument(
            NAME,
            format!(
                "{} values into {} output; the module normalizes and stores f32",
                abi::name(args.values.dtype),
                abi::name(args.out.dtype)
            ),
        ));
    }
    let (batch, channels, frames) = (args.values.dim(0), args.values.dim(1), args.values.dim(2));
    let (height, width) = (args.values.dim(3), args.values.dim(4));
    if args.values.stride(4) != 1 || args.values.stride(3) != width {
        return Err(Error::argument(
            NAME,
            "a frame's pixels of one channel are not contiguous".to_owned(),
        ));
    }
    if args.out.dim(0) != batch || args.out.dim(1) != channels {
        return Err(Error::argument(
            NAME,
            "the output's batch and channels differ from the source's".to_owned(),
        ));
    }
    // The entry derives the store path from the output's strides; a frame in neither packed order
    // is refused, not traversed.
    if !is_channels_last(&args.out) && !args.out.is_row_major() {
        return Err(Error::argument(
            NAME,
            format!(
                "the output is neither contiguous nor channels-last: strides {:?} for {:?}",
                args.out.strides(),
                args.out.dims()
            ),
        ));
    }
    // The padding is both sides of a frame and `top` and `left` place the source inside it, as
    // `frame_pad` reads them: what lies past the source is the bottom and right padding.
    if height + args.top > args.out.dim(3)
        || width + args.left > args.out.dim(4)
        || args.out.dim(2) != frames + args.front
    {
        return Err(Error::argument(
            NAME,
            format!(
                "a {frames}x{height}x{width} source at ({}, {}) after {} frames does not fit a \
                 {:?} output",
                args.top,
                args.left,
                args.front,
                args.out.dims()
            ),
        ));
    }
    require_groups(NAME, channels, args.groups)?;
    require_statistics(
        NAME,
        batch * frames,
        args.groups,
        [("mean", &args.mean), ("rstd", &args.rstd)],
    )?;
    let affine = match (&args.weight, &args.bias) {
        (Some(weight), Some(bias)) => {
            for (name, view) in [("weight", weight), ("bias", bias)] {
                if view.dtype != DType::F32 {
                    return Err(Error::argument(
                        NAME,
                        format!("the {name} is {}, not f32", abi::name(view.dtype)),
                    ));
                }
                view.require_shape(NAME, &[channels])?;
                view.require_row(NAME, DType::F32, channels)?;
            }
            true
        }
        (None, None) => false,
        _ => {
            return Err(Error::argument(
                NAME,
                "an affine normalization takes both a weight and a bias".to_owned(),
            ));
        }
    };
    // The entry addresses rows and channels with 32-bit indices.
    let rows = batch * args.out.dim(2) * args.out.dim(3);
    if rows >= 1 << 31 || channels >= 1 << 31 {
        return Err(Error::argument(
            NAME,
            format!("{rows} output rows and {channels} channels do not fit 32-bit indices"),
        ));
    }

    Ok(if height * width == 1 {
        Normalization::SinglePixel
    } else if affine {
        Normalization::Fused
    } else {
        Normalization::Centered
    })
}

/// `frame_norm_pad` on its native module.
struct NormPadNative;

impl Kernel<FrameNormPad> for NormPadNative {
    fn launch(&self, args: FrameNormPadArgs) -> Result<()> {
        let normalization = check_norm_pad(&args)?;
        let module = compute::module(&NORM_PAD, &[])?;

        let (batch, channels, frames) =
            (args.values.dim(0), args.values.dim(1), args.values.dim(2));
        let (height, width) = (args.values.dim(3), args.values.dim(4));
        let address = |view: &Option<Operand>| view.as_ref().map_or(0, |view| view.ptr.address());

        // The entry pads one sample per call: each sample is one call, its values, its rows of
        // statistics and its output offset by the sample.
        let sample_statistics = frames * args.groups * 4;
        for sample in 0..batch {
            let mut call = FrameNormPadCall {
                values: args.values.ptr.address() + sample * f32_bytes(&args.values, 0),
                values_batch: args.values.stride(0) as i64,
                values_channel: args.values.stride(1) as i64,
                values_frame: args.values.stride(2) as i64,
                mean: args.mean.ptr.address() + sample * sample_statistics,
                rstd: args.rstd.ptr.address() + sample * sample_statistics,
                weight: address(&args.weight),
                bias: address(&args.bias),
                out: args.out.ptr.address() + sample * f32_bytes(&args.out, 0),
                out_batch: args.out.stride(0) as i64,
                out_channel: args.out.stride(1) as i64,
                out_frame: args.out.stride(2) as i64,
                out_height: args.out.stride(3) as i64,
                out_width: args.out.stride(4) as i64,
                channels: channels as i64,
                frames: frames as i64,
                height: height as i64,
                width: width as i64,
                out_frames: args.out.dim(2) as i64,
                out_rows: args.out.dim(3) as i64,
                out_columns: args.out.dim(4) as i64,
                channels_per_group: (channels / args.groups) as i64,
                groups: args.groups as i64,
                top: args.top as i64,
                left: args.left as i64,
                front: args.front as i64,
                reflect: i32::from(args.reflect),
                normalization: normalization as i32,
                error: [0; MESSAGE],
            };
            compute::launch(
                &module,
                LaunchGrid::linear(1)?,
                &mut [Arg::Native(&mut call)],
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;

    use super::*;

    fn view(shape: &[u64], strides: &[u64]) -> Operand {
        Operand::with_strides(DevicePtr::from_address(0x1000), DType::F32, shape, strides)
    }

    /// The same frame in the two layouts a video tensor is stored in: `[1, 4, 3, 2, 5]` is 120
    /// values either way and the pixel step is the only thing the layout changes.
    fn channel_first() -> Operand {
        view(&[1, 4, 3, 2, 5], &[120, 30, 10, 5, 1])
    }

    fn channels_last() -> Operand {
        view(&[1, 4, 3, 2, 5], &[120, 1, 40, 20, 4])
    }

    #[test]
    fn a_frames_pixel_step_follows_the_layout() {
        assert_eq!(pixel_stride(&channel_first()).expect("channel-first"), 1);
        // A pixel's channels are contiguous, so the next pixel is a channel count away.
        assert_eq!(pixel_stride(&channels_last()).expect("channels-last"), 4);

        // A row of pixels two elements apart is neither layout: the reduction would visit pixels
        // that are not there and still produce two plausible numbers.
        let scrambled = view(&[1, 4, 3, 2, 5], &[120, 30, 10, 10, 2]);
        let error = pixel_stride(&scrambled).expect_err("neither layout must refuse");
        assert!(error.to_string().contains("neither layout"), "{error}");
    }

    #[test]
    fn a_channels_last_source_traverses_tiles_rather_than_rows() {
        // A channels-last source has no unit-strided columns, so the launch takes the tiled traversal.
        assert_eq!(
            pad_tiles(&channels_last(), &channel_first()),
            (PAD_PIXELS, PAD_CHANNELS)
        );
        // A unit-strided source with a contiguous output keeps the whole-row traversal: five columns
        // padded to the next power of two, and the rest of the block's elements over the channels.
        assert_eq!(
            pad_tiles(&channel_first(), &channel_first()),
            (8, ROW_ELEMENTS / 8)
        );
    }
}
