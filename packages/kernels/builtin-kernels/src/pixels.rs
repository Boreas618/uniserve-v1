//! The preparation of a decoded image for a vision tower, on the device: the antialiased bicubic
//! resize of its 8-bit planes (`resize_bicubic`) and its normalized patches (`patchify`).
//!
//! The resize is torch's native `uint8` kernel of `interpolate(..., mode="bicubic",
//! antialias=True)`, which torchvision's `resize` and Hugging Face's torchvision image processors
//! run on a `uint8` image: one separable filter per axis, Keys' cubic convolution with `a = -0.5`
//! over a support the downscale widens (`_compute_indices_min_size_weights_aa`), each output's
//! weights normalized and converted to int16 fixed point at a precision the largest weight sets
//! (`_compute_index_ranges_int16_weights`), applied horizontally and then vertically with integer
//! accumulation (`basic_loop_aa_horizontal<uint8_t>`, `..._vertical<uint8_t>`). The filters are
//! host arithmetic in `f64`, as the reference computes them; the passes are integer arithmetic on
//! the device, so the result is the reference's to the bit.

use layers::ops::{Patchify, PatchifyArgs, ResizeBicubic, ResizeBicubicArgs, TensorExt};
use uniserve::compute::{self, Arg, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, kernel_file, register};

use crate::triton::{I32_PTR_UNALIGNED, I64_ARG, ptr_name};

const RESIZE_BICUBIC: Source = Source::Triton {
    files: &[kernel_file!(
        "resize_bicubic.py",
        "media/pixels/resize_bicubic.py"
    )],
    module: "resize_bicubic",
    kernel: "_resize_bicubic_kernel",
};

const PATCHIFY: Source = Source::Triton {
    files: &[kernel_file!("patchify.py", "media/pixels/patchify.py")],
    module: "patchify",
    kernel: "_patchify_kernel",
};

/// The elements one program writes.
const BLOCK: usize = 1024;

/// The warps of a program.
const WARPS: i64 = 4;

/// The filter's radius in output pixels before a downscale widens it.
const SUPPORT: f64 = 2.0;

/// Keys' cubic convolution parameter of the reference's antialiased path.
const A: f64 = -0.5;

/// The largest fixed-point precision the reference considers.
const MAX_PRECISION: u32 = 22;

const U8_PTR: Value = Value::Type {
    name: "*u8",
    aligned: false,
};

const F32_PTR: Value = Value::Type {
    name: "*fp32",
    aligned: false,
};

/// One axis' filter: the source window of each output position and its fixed-point weights.
struct Filter {
    /// The first source position each output reads.
    starts: Vec<i32>,
    /// How many source positions each output reads.
    counts: Vec<i32>,
    /// `[outputs, taps]` int16 weights of the reference, each in a 32-bit word.
    weights: Vec<i32>,
    /// Weights reserved per output.
    taps: usize,
    /// Fractional bits of the weights.
    precision: u32,
}

/// Keys' cubic convolution, the reference's `aa_filter` with `a = -0.5`.
fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// The filter resizing an axis of `input` positions to `output`, as the reference computes it.
///
/// # Errors
///
/// An extent of no position, or a filter whose positions exceed an `i32`.
fn filter(input: usize, output: usize) -> Result<Filter> {
    if input == 0 || output == 0 || i32::try_from(input.max(output)).is_err() {
        return Err(Error::new(format!(
            "resize_bicubic: an axis of {input} positions cannot resize to {output}"
        )));
    }
    let scale = input as f64 / output as f64;
    // A downscaling filter widens with the scale, so it averages every source position the
    // output position covers.
    let support = if scale >= 1.0 {
        SUPPORT * scale
    } else {
        SUPPORT
    };
    let taps = support.ceil() as usize * 2 + 1;
    let inverse_scale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };

    let mut starts = Vec::with_capacity(output);
    let mut counts = Vec::with_capacity(output);
    let mut normalized = Vec::with_capacity(output);
    let mut largest = 0.0_f64;
    for position in 0..output {
        let center = scale * (position as f64 + 0.5);
        // The reference casts these bounds to int64, which truncates toward zero before the
        // clamps.
        let start = ((center - support + 0.5) as i64).max(0) as usize;
        let end = ((center + support + 0.5) as i64).min(input as i64) as usize;
        let count = end.saturating_sub(start).min(taps);

        let mut weights: Vec<f64> = (0..count)
            .map(|tap| cubic(((tap + start) as f64 - center + 0.5) * inverse_scale))
            .collect();
        let total: f64 = weights.iter().sum();
        if total != 0.0 {
            for weight in &mut weights {
                *weight /= total;
                largest = largest.max(*weight);
            }
        }
        // Both bounds lie in the axis, which the check above holds within an `i32`.
        starts.push(start as i32);
        counts.push(count as i32);
        normalized.push(weights);
    }

    // The precision is the first at which the largest weight, doubled and rounded, fills the
    // int16 range's high bit.
    let precision = (0..MAX_PRECISION)
        .find(|&bits| (0.5 + largest * 2f64.powi(bits as i32 + 1)) as i64 >= 1 << 15)
        .unwrap_or(MAX_PRECISION);
    if precision == 0 {
        return Err(Error::new(
            "resize_bicubic: a filter whose weights leave no fractional bit",
        ));
    }
    let mut weights = vec![0_i32; output * taps];
    for (position, row) in normalized.iter().enumerate() {
        for (tap, weight) in row.iter().enumerate() {
            let value = weight * 2f64.powi(precision as i32);
            // Rounded half away from zero into int16, as the reference converts them.
            let fixed = if value < 0.0 {
                (value - 0.5) as i16
            } else {
                (value + 0.5) as i16
            };
            weights[position * taps + tap] = i32::from(fixed);
        }
    }
    Ok(Filter {
        starts,
        counts,
        weights,
        taps,
        precision,
    })
}

/// One pass of the resize: `source` filtered along its columns (`horizontal`) or its rows into
/// `out`, contiguous `[channels, rows, columns]` of the pass's output extents.
fn pass(source: &Tensor, filter: &Filter, horizontal: bool, out: &mut Tensor) -> Result<()> {
    let [channels, rows, columns] = out.shape()[..] else {
        return Err(Error::new("resize_bicubic: a pass writes three axes"));
    };
    let strides = source.strides();
    let starts = source.constant(&filter.starts, &[filter.starts.len()])?;
    let counts = source.constant(&filter.counts, &[filter.counts.len()])?;
    let weights = source.constant(&filter.weights, &[filter.weights.len()])?;

    let module = compute::module(
        RESIZE_BICUBIC,
        &[
            ("source", U8_PTR),
            ("starts", I32_PTR_UNALIGNED),
            ("counts", I32_PTR_UNALIGNED),
            ("weights", I32_PTR_UNALIGNED),
            ("out", U8_PTR),
            ("channels", I64_ARG),
            ("rows", I64_ARG),
            ("columns", I64_ARG),
            ("stride_channel", I64_ARG),
            ("stride_row", I64_ARG),
            ("stride_column", I64_ARG),
            ("taps", I64_ARG),
            ("precision", I64_ARG),
            ("HORIZONTAL", Value::Bool(horizontal)),
            ("BLOCK", Value::from(BLOCK)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(WARPS)),
        ],
    )?;
    compute::launch(
        &module,
        Grid::linear((channels * rows * columns).div_ceil(BLOCK)),
        &mut [
            Arg::Read(source),
            Arg::Read(&starts),
            Arg::Read(&counts),
            Arg::Read(&weights),
            Arg::Write(out),
            Arg::from(channels),
            Arg::from(rows),
            Arg::from(columns),
            Arg::from(strides[0]),
            Arg::from(strides[1]),
            Arg::from(strides[2]),
            Arg::from(filter.taps),
            Arg::from(filter.precision as usize),
        ],
    )
}

struct ResizeBicubicTriton;

impl Kernel<ResizeBicubic> for ResizeBicubicTriton {
    fn launch(&self, args: ResizeBicubicArgs<'_>) -> Result<()> {
        let (input, out) = (args.x.shape(), args.out.shape());
        let (&[channels, rows, columns], &[out_channels, out_rows, out_columns]) =
            (input.as_slice(), out.as_slice())
        else {
            return Err(Error::new(format!(
                "resize_bicubic: [channels, rows, columns] planes, not {input:?} into {out:?}"
            )));
        };
        let contiguous = args.out.strides() == [out_rows * out_columns, out_columns, 1];
        if args.x.dtype() != DType::U8
            || args.out.dtype() != DType::U8
            || out_channels != channels
            || !contiguous
        {
            return Err(Error::new(format!(
                "resize_bicubic: U8 planes {input:?} into contiguous U8 planes of as many \
                 channels, not {out:?} {}",
                args.out.dtype().name()
            )));
        }
        if channels == 0 {
            return Ok(());
        }

        // The horizontal pass first, into 8-bit planes of the source's rows, then the vertical
        // pass of those into the output. An axis whose extent is kept has the identity filter
        // (each output's one weight is the whole unit), so running both passes is the
        // reference's result whether or not it skips one.
        let mut horizontal = Tensor::temporary(&[channels, rows, out_columns], DType::U8);
        pass(
            args.x,
            &filter(columns, out_columns)?,
            true,
            &mut horizontal,
        )?;
        pass(&horizontal, &filter(rows, out_rows)?, false, args.out)
    }
}

struct PatchifyTriton;

impl Kernel<Patchify> for PatchifyTriton {
    fn launch(&self, args: PatchifyArgs<'_>) -> Result<()> {
        let (patch, merge, temporal) = (args.patch, args.merge, args.temporal);
        let input = args.x.shape();
        let [channels, rows, columns] = input[..] else {
            return Err(Error::new(format!(
                "patchify: [channels, rows, columns] planes, not {input:?}"
            )));
        };
        let side = patch * merge;
        if args.x.dtype() != DType::U8
            || args.x.strides() != [rows * columns, columns, 1]
            || patch == 0
            || merge == 0
            || temporal == 0
            || !rows.is_multiple_of(side)
            || !columns.is_multiple_of(side)
        {
            return Err(Error::new(format!(
                "patchify: contiguous U8 planes {input:?} of whole {merge}x{merge} blocks of \
                 {patch}-pixel patches over {temporal} frames"
            )));
        }
        for (name, constants) in [("mean", args.mean), ("std", args.std)] {
            if constants.shape() != [channels] || constants.dtype() != DType::F32 {
                return Err(Error::new(format!("patchify: [{channels}] F32 {name}")));
            }
        }
        let patches = (rows / patch) * (columns / patch);
        let width = channels * temporal * patch * patch;
        let dtype = args.out.dtype();
        if args.out.shape() != [patches, width]
            || args.out.strides() != [width, 1]
            || !matches!(dtype, DType::F32 | DType::Bf16 | DType::F16)
        {
            return Err(Error::new(format!(
                "patchify: a contiguous [{patches}, {width}] F32, BF16 or F16 output, not {:?} {}",
                args.out.shape(),
                dtype.name()
            )));
        }
        if patches == 0 {
            return Ok(());
        }

        let module = compute::module(
            PATCHIFY,
            &[
                ("source", U8_PTR),
                ("mean", F32_PTR),
                ("std", F32_PTR),
                (
                    "out",
                    Value::Type {
                        name: ptr_name(dtype),
                        aligned: false,
                    },
                ),
                ("rows", I64_ARG),
                ("columns", I64_ARG),
                ("patch", I64_ARG),
                ("merge", I64_ARG),
                ("temporal", I64_ARG),
                ("patches", I64_ARG),
                ("width", I64_ARG),
                ("BLOCK", Value::from(BLOCK)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(WARPS)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::linear((patches * width).div_ceil(BLOCK)),
            &mut [
                Arg::Read(args.x),
                Arg::Read(args.mean),
                Arg::Read(args.std),
                Arg::Write(args.out),
                Arg::from(rows),
                Arg::from(columns),
                Arg::from(patch),
                Arg::from(merge),
                Arg::from(temporal),
                Arg::from(patches),
                Arg::from(width),
            ],
        )
    }
}

/// Registers the preparation of a decoded image.
pub(crate) fn register() {
    register::kernel::<ResizeBicubic>("", ResizeBicubicTriton);
    register::kernel::<Patchify>("", PatchifyTriton);
}
