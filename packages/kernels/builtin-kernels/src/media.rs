//! The packing of a decoded clip into the bytes the base muxes (`evoserve::primitives`): a
//! raster's frames into 8-bit RGB (`rgb_bytes`) and its two audio channels into interleaved 16-bit
//! PCM (`pcm_interleave`).

use evoserve::compute::{self, Arg, Grid, Source, Value};
use evoserve::kernel::Kernel;
use evoserve::primitives::{PcmInterleave, PcmInterleaveArgs, RGB_CHANNELS, RgbBytes, RgbBytesArgs};
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, kernel_file, register};

const RGB_BYTES: Source = Source::Triton {
    files: &[kernel_file!("rgb_bytes.py", "media/rgb/rgb_bytes.py")],
    module: "rgb_bytes",
    kernel: "_rgb_bytes_kernel",
};

const PCM_INTERLEAVE: Source = Source::Triton {
    files: &[kernel_file!(
        "pcm_interleave.py",
        "media/pcm/pcm_interleave.py"
    )],
    module: "pcm_interleave",
    kernel: "_pcm_interleave_kernel",
};

/// The elements one program packs.
const BLOCK: usize = 1024;

/// The warps of a packing program.
const WARPS: i64 = 2;

const I64: Value = Value::Type {
    name: "i64",
    aligned: false,
};

const I32: Value = Value::Type {
    name: "i32",
    aligned: false,
};

const FP32: Value = Value::Type {
    name: "*fp32",
    aligned: false,
};

/// Check that `view`, a rank-4 raster the call `name`s, steps over every element once: no zero
/// stride, and no axis whose stride falls inside the axis within it.
fn raster(name: &str, view: &Tensor) -> Result<()> {
    let (dims, strides) = (view.shape(), view.strides());
    for axis in 0..dims.len() {
        if strides[axis] == 0 {
            return Err(Error::new(format!(
                "rgb_bytes: the {name} raster has a zero stride on axis {axis}"
            )));
        }
        if axis + 1 < dims.len() && strides[axis] < dims[axis + 1] * strides[axis + 1] {
            return Err(Error::new(format!(
                "rgb_bytes: the {name} raster overlaps on axis {axis}: strides {strides:?} over \
                 {dims:?}"
            )));
        }
    }
    Ok(())
}

struct RgbBytesTriton;

impl Kernel<RgbBytes> for RgbBytesTriton {
    fn launch(&self, args: RgbBytesArgs<'_>) -> Result<()> {
        let dtype = args.input.dtype();
        let pointer = match dtype {
            DType::F32 => "*fp32",
            DType::Bf16 => "*bf16",
            DType::F16 => "*fp16",
            other => {
                return Err(Error::new(format!(
                    "rgb_bytes: an f16, bf16 or f32 raster, not {}",
                    other.name()
                )));
            }
        };
        let input = args.input.shape();
        let [channels, frames, rows, columns] = input[..] else {
            return Err(Error::new(format!(
                "rgb_bytes: a [channels, frames, rows, columns] raster, not {input:?}"
            )));
        };
        if channels != RGB_CHANNELS || args.input.strides()[3] != 1 {
            return Err(Error::new(format!(
                "rgb_bytes: a raster of {RGB_CHANNELS} channels unit-strided along a row, not \
                 {input:?} at {:?}",
                args.input.strides()
            )));
        }
        for (name, constants) in [("mean", args.mean), ("std", args.std)] {
            if constants.shape() != [RGB_CHANNELS] || constants.dtype() != DType::F32 {
                return Err(Error::new(format!(
                    "rgb_bytes: [{RGB_CHANNELS}] f32 {name}"
                )));
            }
        }
        let out = args.out.shape();
        if out != [frames, rows, columns, RGB_CHANNELS]
            || args.out.dtype() != DType::U8
            || args.out.strides()[3] != 1
        {
            return Err(Error::new(format!(
                "rgb_bytes: a [{frames}, {rows}, {columns}, {RGB_CHANNELS}] u8 output, not \
                 {out:?}"
            )));
        }
        raster("input", args.input)?;
        raster("out", args.out)?;

        let (input_strides, out_strides) = (args.input.strides(), args.out.strides());
        let module = compute::module(
            RGB_BYTES,
            &[
                (
                    "input",
                    Value::Type {
                        name: pointer,
                        aligned: false,
                    },
                ),
                ("mean", FP32),
                ("std", FP32),
                (
                    "out",
                    Value::Type {
                        name: "*u8",
                        aligned: false,
                    },
                ),
                ("frames", I64),
                ("rows", I64),
                ("columns", I64),
                ("channels", I32),
                ("in0", I64),
                ("in1", I64),
                ("in2", I64),
                ("out0", I64),
                ("out1", I64),
                ("out2", I64),
                ("CHANNELS", Value::from(RGB_CHANNELS)),
                ("BLOCK", Value::from(BLOCK)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(WARPS)),
            ],
        )?;
        let elements = frames * rows * columns * RGB_CHANNELS;
        compute::launch(
            &module,
            Grid::linear(elements.div_ceil(BLOCK)),
            &mut [
                Arg::Read(args.input),
                Arg::Read(args.mean),
                Arg::Read(args.std),
                Arg::Write(args.out),
                Arg::from(frames),
                Arg::from(rows),
                Arg::from(columns),
                Arg::from(RGB_CHANNELS),
                Arg::from(input_strides[0]),
                Arg::from(input_strides[1]),
                Arg::from(input_strides[2]),
                Arg::from(out_strides[0]),
                Arg::from(out_strides[1]),
                Arg::from(out_strides[2]),
            ],
        )
    }
}

struct PcmInterleaveTriton;

impl Kernel<PcmInterleave> for PcmInterleaveTriton {
    fn launch(&self, args: PcmInterleaveArgs<'_>) -> Result<()> {
        let samples = args.samples;
        if samples == 0 || i32::try_from(samples).is_err() {
            return Err(Error::new(format!(
                "pcm_interleave: a clip of {samples} samples is not one launch word of samples"
            )));
        }
        for (name, channel) in [("left", args.left), ("right", args.right)] {
            if channel.shape() != [samples] || channel.dtype() != DType::F32 {
                return Err(Error::new(format!(
                    "pcm_interleave: a [{samples}] f32 {name} channel"
                )));
            }
        }
        if args.out.shape() != [samples, 2] || args.out.dtype() != DType::I16 {
            return Err(Error::new(format!(
                "pcm_interleave: a [{samples}, 2] i16 output"
            )));
        }
        let module = compute::module(
            PCM_INTERLEAVE,
            &[
                ("left", FP32),
                ("right", FP32),
                (
                    "out",
                    Value::Type {
                        name: "*i16",
                        aligned: false,
                    },
                ),
                ("samples", I32),
                ("block", I32),
                ("BLOCK", Value::from(BLOCK)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(WARPS)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::linear(samples.div_ceil(BLOCK)),
            &mut [
                Arg::Read(args.left),
                Arg::Read(args.right),
                Arg::Write(args.out),
                Arg::from(samples),
                Arg::from(BLOCK),
            ],
        )
    }
}

/// Registers the packing of a decoded clip.
pub(crate) fn register() {
    register::kernel::<RgbBytes>("", RgbBytesTriton);
    register::kernel::<PcmInterleave>("", PcmInterleaveTriton);
}
