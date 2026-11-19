//! The raster-to-bytes conversion's kernel: one Triton program per block of output bytes.

use ops::compute::{self, Arg, File, Source, Value};
use ops::rgb::{Args, CHANNELS, RgbBytes};
use ops::{Error, Kernel, LaunchGrid, Op, Operand, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

/// `rgb_bytes`' Triton program: one program de-normalizes, scales and rounds [`BLOCK`] bytes of
/// the packed image, traversing both rasters through their outer strides.
const RGB_BYTES: Source = Source::Triton {
    files: &[File {
        path: "rgb_bytes.py",
        text: include_str!("rgb_bytes.py"),
    }],
    module: "rgb_bytes",
    kernel: "_rgb_bytes_kernel",
};

/// The output bytes one program converts.
const BLOCK: u64 = 1024;

/// The warps of a program: one for every 512 output bytes, three loads and a store each.
const WARPS: i64 = 2;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<RgbBytes, _>(crate::PACKAGE, "", RgbBytesTriton);
}

/// Refuses a raster view that is a broadcast or that overlaps itself.
///
/// The innermost axis is unit-strided by the crate's row rule (`require_row`), so what the
/// program needs is the three outer strides that carry it between planes, rows and columns
/// ([`outer_strides`]). A view with a **zero** stride on an axis (a broadcast) and one whose axes
/// **overlap** (`stride[i]` below `extent[i+1] · stride[i+1]`, two elements sharing a byte) are
/// refused. A sub-region of a larger raster passes: it is only a bigger outer stride, which is
/// what the decoder's tile-in-a-resolution write needs.
fn raster(name: &str, view: &Operand) -> Result<()> {
    let rank = view.rank();
    for axis in 0..rank {
        let stride = view.stride(axis);
        if stride == 0 {
            return Err(Error::argument(
                RgbBytes::NAME,
                format!("the {name} raster has a zero stride on axis {axis}"),
            ));
        }
        if axis + 1 < rank {
            let needed = view.dim(axis + 1) * view.stride(axis + 1);
            if stride < needed {
                return Err(Error::argument(
                    RgbBytes::NAME,
                    format!(
                        "the {name} raster overlaps on axis {axis}: stride {stride} is below \
                         {needed}"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// The three outer strides, in elements, of a rank-4 raster view [`raster`] accepted.
fn outer_strides(view: &Operand) -> [u64; 3] {
    [view.stride(0), view.stride(1), view.stride(2)]
}

/// `rgb_bytes` on its Triton program.
struct RgbBytesTriton;

impl Kernel<RgbBytes> for RgbBytesTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = RgbBytes::NAME;

        let dtype = args.input.dtype;
        if !matches!(dtype, DType::F32 | DType::BF16 | DType::F16) {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected an f16, bf16 or f32 raster, found {}",
                    ops::abi::name(dtype)
                ),
            ));
        }
        let channels = u64::from(CHANNELS);
        args.input.require_rank(NAME, 4)?;
        let (frames, rows, columns) = (args.input.dim(1), args.input.dim(2), args.input.dim(3));
        if args.input.dim(0) != channels {
            return Err(Error::argument(
                NAME,
                format!(
                    "the raster's first axis is {}, and the de-normalization has {channels} \
                     constants",
                    args.input.dim(0)
                ),
            ));
        }
        // The program reads along the columns axis, so that axis is unit-stride; the
        // channel-major outer axes may be strided.
        args.input.require_row(NAME, dtype, columns)?;

        for (name, view) in [("mean", &args.mean), ("std", &args.std)] {
            view.require_shape(NAME, &[channels])?;
            if view.dtype != DType::F32 {
                return Err(Error::argument(
                    NAME,
                    format!("expected f32 {name}, found {}", ops::abi::name(view.dtype)),
                ));
            }
        }

        args.out.require_rank(NAME, 4)?;
        if args.out.dtype != DType::U8 {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected u8 output, found {}",
                    ops::abi::name(args.out.dtype)
                ),
            ));
        }
        args.out
            .require_shape(NAME, &[frames, rows, columns, channels])?;
        args.out.require_row(NAME, DType::U8, channels)?;

        // The program traverses `out` as a block of a larger raster and `input` as a slice of the
        // latent through their outer strides, so neither may broadcast or overlap.
        raster("input", &args.input)?;
        raster("out", &args.out)?;
        let input = outer_strides(&args.input);
        let out = outer_strides(&args.out);

        // The extents and strides are 64-bit, because a long clip outgrows 32 bits.
        let wide = Value::of("i64");
        let module = compute::module(
            &RGB_BYTES,
            &[
                ("input", pointer(dtype, false)),
                ("mean", Value::of("*fp32")),
                ("std", Value::of("*fp32")),
                ("out", Value::of("*u8")),
                ("frames", wide.clone()),
                ("rows", wide.clone()),
                ("columns", wide.clone()),
                ("channels", Value::of("i32")),
                ("in0", wide.clone()),
                ("in1", wide.clone()),
                ("in2", wide.clone()),
                ("out0", wide.clone()),
                ("out1", wide.clone()),
                ("out2", wide),
                ("CHANNELS", CHANNELS.into()),
                ("BLOCK", BLOCK.into()),
                ("PDL", false.into()),
                ("num_warps", WARPS.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(args.out.numel().div_ceil(BLOCK))?,
            &mut [
                Arg::Read(&args.input),
                Arg::Read(&args.mean),
                Arg::Read(&args.std),
                Arg::Write(&args.out),
                Arg::U64(frames),
                Arg::U64(rows),
                Arg::U64(columns),
                Arg::U32(CHANNELS),
                Arg::U64(input[0]),
                Arg::U64(input[1]),
                Arg::U64(input[2]),
                Arg::U64(out[0]),
                Arg::U64(out[1]),
                Arg::U64(out[2]),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;

    use super::*;

    #[test]
    fn a_tile_inside_a_raster_is_accepted_and_a_broadcast_or_an_overlap_is_not() {
        let view = |strides: &[u64]| {
            Operand::with_strides(
                DevicePtr::from_address(0),
                DType::U8,
                &[2, 4, 32, 3],
                strides,
            )
        };

        // One tile of a larger packed raster, placed every 1000 bytes along the larger raster's rows.
        let tile = view(&[4 * 1000, 1000, 3, 1]);
        raster("out", &tile).expect("a sub-region is a valid raster");
        assert_eq!(outer_strides(&tile), [4000, 1000, 3]);

        // The same view squeezed against its neighbour: the rows would share bytes.
        assert!(raster("out", &view(&[4 * 90, 90, 3, 1])).is_err());

        // A broadcast axis is not a raster.
        assert!(raster("out", &view(&[0, 1000, 3, 1])).is_err());
    }
}
