//! `copy_block`'s kernel: a Triton program that moves a rank-four block between two strided views,
//! its extents and both views' strides launch words, so one module serves every tile geometry.

use ops::compute::{self, Arg, File, Source, Value};
use ops::copy_block::{self, CopyBlock, RANK};
use ops::{Error, Kernel, LaunchGrid, Registry, Result};

use crate::triton::pointer;

const COPY_BLOCK: Source = Source::Triton {
    files: &[File {
        path: "copy_block.py",
        text: include_str!("copy_block.py"),
    }],
    module: "copy_block",
    kernel: "_copy_block_kernel",
};

/// What a wide copy's launch words and addresses are multiples of.
const WIDE_ALIGNMENT: u64 = 16;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<CopyBlock, _>(crate::PACKAGE, "", CopyBlockTriton);
}

/// `copy_block` on its Triton program.
struct CopyBlockTriton;

impl Kernel<CopyBlock> for CopyBlockTriton {
    fn launch(&self, args: copy_block::Args<'_>) -> Result<()> {
        const NAME: &str = "copy_block";

        if args.source.dtype != args.out.dtype {
            return Err(Error::argument(
                NAME,
                format!(
                    "a copy of {} into {} converts nothing: both sides move one element type",
                    args.source.dtype.as_str(),
                    args.out.dtype.as_str()
                ),
            ));
        }
        args.source.require_rank(NAME, RANK)?;
        args.out.require_rank(NAME, RANK)?;
        let extents: [u64; RANK] = std::array::from_fn(|axis| args.out.dim(axis));
        for (axis, extent) in extents.iter().enumerate() {
            if args.source.dim(axis) != *extent {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "axis {axis}: the source has {} elements and the destination {extent}; a \
                         block copy moves one logical block",
                        args.source.dim(axis)
                    ),
                ));
            }
        }
        // An empty block moves nothing, so nothing is launched and its strides bind nothing.
        if extents.contains(&0) {
            return Ok(());
        }
        let mut source_strides = [0_i64; RANK];
        for (axis, stride) in source_strides.iter_mut().enumerate() {
            *stride = i64::try_from(args.source.stride(axis)).map_err(|_| {
                Error::argument(
                    NAME,
                    format!("the source stride of axis {axis} does not fit a signed 64-bit word"),
                )
            })?;
        }
        if let Some(axis) = args.out_strides.iter().position(|stride| *stride < 0) {
            return Err(Error::argument(
                NAME,
                format!(
                    "axis {axis} has stride {}: a block copy reads and writes forward",
                    args.out_strides[axis]
                ),
            ));
        }
        if args.wide {
            let aligned = |value: u64| value.is_multiple_of(WIDE_ALIGNMENT);
            let leading = source_strides[..RANK - 1]
                .iter()
                .chain(&args.out_strides[..RANK - 1])
                .all(|stride| aligned(*stride as u64));
            if source_strides[RANK - 1] != 1
                || args.out_strides[RANK - 1] != 1
                || !leading
                || !aligned(extents[RANK - 1])
                || !aligned(args.source.ptr.address())
                || !aligned(args.out.ptr.address())
            {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "a wide copy moves unit-stride rows of whole {WIDE_ALIGNMENT}-element runs \
                         between {WIDE_ALIGNMENT}-byte addresses"
                    ),
                ));
            }
        }

        // A wide copy moves a row of one member's heads in one pass, each lane on whole vectors,
        // and states its launch words aligned; the `block` word restates the module's `BLOCK`.
        let wide = args.wide;
        let copy: u64 = if wide { 2048 } else { 1024 };
        let word = |aligned: bool, ty: &'static str| {
            if aligned {
                Value::aligned(ty)
            } else {
                Value::of(ty)
            }
        };
        let module = compute::module(
            &COPY_BLOCK,
            &[
                ("source_ptr", pointer(args.source.dtype, wide)),
                ("out_ptr", pointer(args.out.dtype, wide)),
                ("e0", word(false, "u64")),
                ("e1", word(false, "u64")),
                ("e2", word(false, "u64")),
                ("e3", word(wide, "u64")),
                ("s0", word(wide, "i64")),
                ("s1", word(wide, "i64")),
                ("s2", word(wide, "i64")),
                ("s3", word(false, "i64")),
                ("d0", word(wide, "i64")),
                ("d1", word(wide, "i64")),
                ("d2", word(wide, "i64")),
                ("d3", word(false, "i64")),
                ("total", word(false, "u64")),
                ("block", word(false, "u32")),
                ("BLOCK", copy.into()),
                ("WIDE", wide.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;

        // A last axis one program wide or more is walked a row at a time, so the grid counts each
        // row's blocks rather than the elements.
        let elements = extents.iter().product::<u64>();
        let grid = if wide || extents[RANK - 1] >= copy {
            let rows = extents[0] * extents[1] * extents[2];
            LaunchGrid::linear(rows * extents[RANK - 1].div_ceil(copy))?
        } else {
            LaunchGrid::covering(elements, copy)?
        };
        let [e0, e1, e2, e3] = extents;
        let [s0, s1, s2, s3] = source_strides;
        let [d0, d1, d2, d3] = *args.out_strides;
        compute::launch(
            &module,
            grid,
            &mut [
                Arg::Read(&args.source),
                Arg::Write(&args.out),
                Arg::U64(e0),
                Arg::U64(e1),
                Arg::U64(e2),
                Arg::U64(e3),
                Arg::I64(s0),
                Arg::I64(s1),
                Arg::I64(s2),
                Arg::I64(s3),
                Arg::I64(d0),
                Arg::I64(d1),
                Arg::I64(d2),
                Arg::I64(d3),
                Arg::U64(elements),
                Arg::U32(copy as u32),
            ],
        )
    }
}
