//! The tile stitch's kernel: one Triton program per run of raster columns of one row.

use ops::compute::{self, Arg, File, Source, Value};
use ops::tile_stitch::{Args, TABLE_WIDTH, TileStitch};
use ops::{Error, Kernel, LaunchGrid, Operator, Registry, Result};
use tensor::DType;

use crate::raster::{row_strides, word};
use crate::triton::pointer;

/// `tile_stitch`'s Triton program: one program writes [`BLOCK`] columns of one raster row of one
/// channel's frame, each from its tile's token and the seams it lies in.
const TILE_STITCH: Source = Source::Triton {
    files: &[File {
        path: "tile_stitch.py",
        text: include_str!("tile_stitch.py"),
    }],
    module: "tile_stitch",
    kernel: "_tile_stitch_kernel",
};

/// The raster columns one program writes.
const BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<TileStitch, _>(crate::PACKAGE, "", TileStitchTriton);
}

/// `tile_stitch` on its Triton program.
struct TileStitchTriton;

impl Kernel<TileStitch> for TileStitchTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = TileStitch::NAME;

        let dtype = args.out.dtype;
        if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(Error::argument(
                NAME,
                format!("a {} raster is not bf16, f16 or f32", ops::abi::name(dtype)),
            ));
        }
        if args.patch_frames == 0 || args.patch_side == 0 {
            return Err(Error::argument(
                NAME,
                format!(
                    "a token of {} frames and side {} carries no pixel",
                    args.patch_frames, args.patch_side
                ),
            ));
        }
        args.out.require_rank(NAME, 4)?;
        let [channels, frames, height, width] = [0, 1, 2, 3].map(|axis| args.out.dim(axis));
        let channels_word = word(NAME, "a channel count", channels)?;
        args.out.require_row(NAME, dtype, width)?;
        let patch = channels
            * u64::from(args.patch_frames)
            * u64::from(args.patch_side)
            * u64::from(args.patch_side);
        args.tokens.require_row(NAME, dtype, patch)?;
        args.rows.require_shape(NAME, &[height, TABLE_WIDTH])?;
        args.columns.require_shape(NAME, &[width, TABLE_WIDTH])?;
        for (name, table) in [("row", &args.rows), ("column", &args.columns)] {
            if table.dtype != DType::I32 {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "the {name} table is {}, not i32",
                        ops::abi::name(table.dtype)
                    ),
                ));
            }
        }
        // The raster may be a window of the frame it lands in, written a row at a time.
        let strides = row_strides(&args.out, NAME, "destination")?;
        let frames_word = word(NAME, "a frame count", frames)?;
        let width_word = word(NAME, "a width", width)?;

        let wide = Value::of("i64");
        let narrow = Value::of("u32");
        let module = compute::module(
            &TILE_STITCH,
            &[
                ("tokens_ptr", pointer(dtype, false)),
                ("rows_ptr", Value::of("*i32")),
                ("columns_ptr", Value::of("*i32")),
                ("out_ptr", pointer(dtype, false)),
                ("frames", narrow.clone()),
                ("width", narrow.clone()),
                ("out_stride0", wide.clone()),
                ("out_stride1", wide.clone()),
                ("out_stride2", wide),
                ("tile_columns", narrow.clone()),
                ("token_rows", narrow.clone()),
                ("tile_height", narrow.clone()),
                ("tile_width", narrow),
                ("CHANNELS", channels_word.into()),
                ("PATCH_FRAMES", args.patch_frames.into()),
                ("PATCH_SIDE", args.patch_side.into()),
                ("BLOCK", BLOCK.into()),
                ("num_warps", 8_i64.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::new([width.div_ceil(BLOCK), height, channels * frames])?,
            &mut [
                Arg::Read(&args.tokens),
                Arg::Read(&args.rows),
                Arg::Read(&args.columns),
                Arg::Write(&args.out),
                Arg::U32(frames_word),
                Arg::U32(width_word),
                Arg::U64(strides[0]),
                Arg::U64(strides[1]),
                Arg::U64(strides[2]),
                Arg::U32(args.tile_columns),
                Arg::U32(args.token_rows),
                Arg::U32(args.tile_height),
                Arg::U32(args.tile_width),
            ],
        )
    }
}
