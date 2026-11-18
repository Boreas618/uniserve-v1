//! The tile seam's kernel: one Triton program per block of the blended view.

use ops::compute::{self, Arg, File, Source, Value};
use ops::cross_fade::{Args, CrossFade};
use ops::{Error, Kernel, LaunchGrid, Operator, Registry, Result};
use tensor::DType;

use crate::raster::{row_strides, word};
use crate::triton::pointer;

/// `cross_fade`'s Triton program: one lane per element of the destination; the leading `extent`
/// positions along the axis blend and the rest copy `current`.
const CROSS_FADE: Source = Source::Triton {
    files: &[File {
        path: "cross_fade.py",
        text: include_str!("cross_fade.py"),
    }],
    module: "cross_fade",
    kernel: "_cross_fade_kernel",
};

/// The destination elements one program blends.
const BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<CrossFade, _>(crate::PACKAGE, "", CrossFadeTriton);
}

/// `cross_fade` on its Triton program.
struct CrossFadeTriton;

impl Kernel<CrossFade> for CrossFadeTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = CrossFade::NAME;

        if args.axis != 2 && args.axis != 3 {
            return Err(Error::argument(
                NAME,
                format!(
                    "the overlap runs along the height (2) or the width (3) of a \
                     [channels, frames, height, width] tile, not along {}",
                    args.axis
                ),
            ));
        }
        let dtype = args.current.dtype;
        if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(Error::argument(
                NAME,
                format!("a {} tile is not bf16, f16 or f32", ops::abi::name(dtype)),
            ));
        }
        args.current.require_rank(NAME, 4)?;
        let extent = u64::from(args.extent);
        let along = args.current.dim(args.axis as usize);
        // A seam the caller passed has exactly `extent` positions along the axis; a whole tile has
        // more, and the positions past the band copy.
        if extent == 0 || extent > along {
            return Err(Error::argument(
                NAME,
                format!(
                    "a seam of {extent} voxels along axis {}, and the operands handed have {along} \
                     there: what crosses the seam is that band's shape, not the tile's",
                    args.axis
                ),
            ));
        }
        for (name, view) in [("previous", &args.previous), ("current", &args.current)] {
            // What a cross-fade blends is the band each tile contributes to the seam — the last
            // `extent` voxels of one and the first `extent` of the next — so both operands are
            // the same shape by construction.
            if view.dims() != args.current.dims() {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "a cross-fade blends two views of the same shape, and {name} is {:?} \
                         against the current tile's {:?}: the operands are the seam band each \
                         tile contributes along axis {}, not the tiles themselves",
                        view.dims(),
                        args.current.dims(),
                        args.axis
                    ),
                ));
            }
            if view.dtype != dtype {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "expected {} {name}, found {}",
                        ops::abi::name(dtype),
                        ops::abi::name(view.dtype)
                    ),
                ));
            }
        }
        args.out.require_dims(NAME, args.current.dims())?;
        if args.out.dtype != dtype {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected {} out, found {}",
                    ops::abi::name(dtype),
                    ops::abi::name(args.out.dtype)
                ),
            ));
        }

        // `out` may alias `current`: every element is read before the position it lives at is
        // written. Every extent and stride travels as a 32-bit word.
        let mut strides = Vec::with_capacity(9);
        for (role, view) in [
            ("previous", &args.previous),
            ("current", &args.current),
            ("destination", &args.out),
        ] {
            for (axis, stride) in row_strides(view, NAME, role)?.into_iter().enumerate() {
                strides.push(word(
                    NAME,
                    &format!("the {role}'s axis {axis} stride"),
                    stride,
                )?);
            }
        }
        let dims = [0, 1, 2, 3].map(|axis| args.current.dim(axis));
        let [channels, frames, rows, columns] = [
            word(NAME, "a channel count", dims[0])?,
            word(NAME, "a frame count", dims[1])?,
            word(NAME, "a row count", dims[2])?,
            word(NAME, "a column count", dims[3])?,
        ];

        let mut constants = vec![
            ("previous_ptr", pointer(dtype, false)),
            ("current_ptr", pointer(dtype, false)),
            ("out_ptr", pointer(dtype, false)),
        ];
        for name in [
            "extent",
            "axis",
            "channels",
            "frames",
            "rows",
            "columns",
            "previous_stride0",
            "previous_stride1",
            "previous_stride2",
            "current_stride0",
            "current_stride1",
            "current_stride2",
            "out_stride0",
            "out_stride1",
            "out_stride2",
            "block",
        ] {
            constants.push((name, Value::of("u32")));
        }
        // The blend rounds each product into the element type before the sum, as the reference
        // does, so a product and the sum must not fuse into one multiply-add. The axis is
        // compiled: the blend's position, the previous band's read and the mask follow from it.
        constants.extend([
            ("AXIS", args.axis.into()),
            ("BLOCK", BLOCK.into()),
            ("PDL", false.into()),
            ("num_warps", 8_i64.into()),
            ("enable_fp_fusion", false.into()),
        ]);
        let module = compute::module(&CROSS_FADE, &constants)?;

        let mut arguments = vec![
            Arg::Read(&args.previous),
            Arg::Read(&args.current),
            Arg::Write(&args.out),
            Arg::U32(args.extent),
            Arg::U32(args.axis),
            Arg::U32(channels),
            Arg::U32(frames),
            Arg::U32(rows),
            Arg::U32(columns),
        ];
        arguments.extend(strides.into_iter().map(Arg::U32));
        arguments.push(Arg::U64(BLOCK));

        // One lane per destination element: the leading band blends and everything after it
        // copies, and both write the position they read `current` at.
        compute::launch(
            &module,
            LaunchGrid::linear(args.out.numel().div_ceil(BLOCK))?,
            &mut arguments,
        )
    }
}
