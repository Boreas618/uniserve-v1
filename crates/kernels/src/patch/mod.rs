//! The latent-to-rows packing's kernel: one Triton program per slice of one packed row.

use ops::compute::{self, Arg, File, Source, Value};
use ops::patch::{Args, Patch};
use ops::{Error, Kernel, LaunchGrid, Op, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

/// `patch`'s Triton program: one program gathers [`BLOCK`] columns of one packed row from the
/// latent.
const PATCH: Source = Source::Triton {
    files: &[File {
        path: "patch.py",
        text: include_str!("patch.py"),
    }],
    module: "patch",
    kernel: "_patch_kernel",
};

/// The columns of a packed row one program stores.
const BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Patch, _>(crate::PACKAGE, "", PatchTriton);
}

/// Refuses a latent shape no `1×2×2` raster can have: every side nonzero and both of the
/// resolution's even. An odd side is a model's shape bug, named here rather than arriving as an indexing
/// fault in the program.
fn even_shape(channels: u32, height: u32, width: u32) -> Result<()> {
    if channels == 0
        || height == 0
        || width == 0
        || !height.is_multiple_of(2)
        || !width.is_multiple_of(2)
    {
        return Err(Error::argument(
            Patch::NAME,
            format!(
                "a latent of {channels} channels and {height}\u{d7}{width} has no \
                 1\u{d7}2\u{d7}2 patch raster: every side must be nonzero and even"
            ),
        ));
    }
    Ok(())
}

/// `patch` on its Triton program.
struct PatchTriton;

impl Kernel<Patch> for PatchTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = Patch::NAME;

        even_shape(args.channels, args.height, args.width)?;
        if args.frames == 0 {
            return Err(Error::argument(
                NAME,
                "a latent with no frames has no rows to map".to_owned(),
            ));
        }
        let dtype = args.x.dtype;
        if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(Error::argument(
                NAME,
                format!("a {} latent is not bf16, f16 or f32", ops::abi::name(dtype)),
            ));
        }
        let rows = u64::from(args.frames) * args.rows_per_frame();
        let row_width = args.row_width();
        args.x.require_shape(
            NAME,
            &[
                u64::from(args.channels),
                u64::from(args.frames),
                u64::from(args.height),
                u64::from(args.width),
            ],
        )?;
        args.out.require_shape(NAME, &[rows, row_width])?;
        if args.out.dtype != dtype {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} rows of a {} latent",
                    ops::abi::name(args.out.dtype),
                    ops::abi::name(dtype)
                ),
            ));
        }
        // The program reads every shape word as an `i32`.
        let narrow = |what: &str, value: u64| {
            i32::try_from(value).map_err(|_| {
                Error::argument(
                    NAME,
                    format!("{what} of {value} does not fit a kernel parameter"),
                )
            })
        };
        let rows_word = narrow("a packed row count", rows)?;
        narrow("a row width", row_width)?;

        let module = compute::module(
            &PATCH,
            &[
                ("x_ptr", pointer(dtype, false)),
                ("out_ptr", pointer(dtype, false)),
                ("frames", Value::of("i32")),
                ("rows", Value::of("i32")),
                ("channels", Value::of("i32")),
                ("height", Value::of("i32")),
                ("width", Value::of("i32")),
                ("block", Value::of("i32")),
                ("BLOCK", BLOCK.into()),
                ("num_warps", 8_i64.into()),
            ],
        )?;

        // One program per (row, column slice): a row element is written by exactly one program
        // and reads a single latent element, so the order between programs never matters.
        compute::launch(
            &module,
            LaunchGrid::new([rows, row_width.div_ceil(BLOCK), 1])?,
            &mut [
                Arg::Read(&args.x),
                Arg::Write(&args.out),
                Arg::U32(args.frames),
                Arg::I32(rows_word),
                Arg::U32(args.channels),
                Arg::U32(args.height),
                Arg::U32(args.width),
                Arg::U64(BLOCK),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_odd_side_is_refused_before_a_launch() {
        // A side of an output resolution is a multiple of 32 and a latent side is that over 16, so every raster a
        // request can produce is even. An odd one is a shape bug, refused by name.
        assert!(even_shape(24, 48, 48).is_ok());
        assert!(even_shape(24, 48, 21).is_err());
        assert!(even_shape(24, 21, 48).is_err());
        assert!(even_shape(0, 48, 48).is_err());
    }
}
