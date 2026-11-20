//! `position_interpolate`'s kernel: a Triton program that gathers and weights four taps of a
//! learned position table for each output point, one block of a point's channels per program.

use ops::compute::{self, Arg, File, Source, Value};
use ops::position::{self, PositionInterpolate, TAPS};
use ops::{Error, Kernel, LaunchGrid, Registry, Result};
use tensor::DType;

use crate::triton::pointer;
use crate::triton::row_tile;

const POSITION_INTERPOLATE: Source = Source::Triton {
    files: &[File {
        path: "position_interpolate.py",
        text: include_str!("position_interpolate.py"),
    }],
    module: "position_interpolate",
    kernel: "_position_interpolate_kernel",
};

/// The most channels of a point one program weights.
const BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<PositionInterpolate, _>(crate::PACKAGE, "", PositionInterpolateTriton);
}

/// `position_interpolate` on its Triton program.
struct PositionInterpolateTriton;

impl Kernel<PositionInterpolate> for PositionInterpolateTriton {
    fn launch(&self, args: position::Args) -> Result<()> {
        const NAME: &str = "position_interpolate";

        // The output's point count is the call's own extent: the grid's shape is the caller's,
        // and the program never divides by a side.
        let dtype = args.table.dtype;
        let channels = args.out.last();
        let points = args.out.rows();
        args.table.require_rank(NAME, 2)?;
        args.table.require_row(NAME, dtype, channels)?;
        args.out.require_shape(NAME, &[points, channels])?;
        args.out.require_row(NAME, dtype, channels)?;
        args.indices.require_shape(NAME, &[points, TAPS])?;
        args.weights.require_shape(NAME, &[points, TAPS])?;
        if args.indices.dtype != DType::I32 || args.weights.dtype != DType::F32 {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected i32 tap indices and f32 tap weights, found {} and {}",
                    args.indices.dtype.as_str(),
                    args.weights.dtype.as_str()
                ),
            ));
        }
        // The program traverses the table and the destination as rows of `channels` elements: a row
        // that is not that wide would make the tap arithmetic address the wrong elements.
        for (name, view) in [("table", &args.table), ("output", &args.out)] {
            if !view.is_row_major() {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "the {name} is row-major; found strides {:?}",
                        view.strides()
                    ),
                ));
            }
        }
        let words = u32::try_from(points).ok().zip(u32::try_from(channels).ok());
        let (point_word, channel_word) = words.ok_or_else(|| {
            Error::argument(
                NAME,
                format!("{points} points of {channels} channels exceed a u32"),
            )
        })?;

        let block = row_tile(channels).min(BLOCK);
        let module = compute::module(
            &POSITION_INTERPOLATE,
            &[
                ("table_ptr", pointer(dtype, false)),
                ("indices_ptr", Value::of("*i32")),
                ("weights_ptr", Value::of("*fp32")),
                ("out_ptr", pointer(dtype, false)),
                ("points", Value::of("u32")),
                ("channels", Value::of("u32")),
                ("block", Value::of("u32")),
                ("CHANNELS", channels.into()),
                ("BLOCK", block.into()),
                ("PDL", false.into()),
                ("num_warps", if block >= 1024 { 8_i64 } else { 4 }.into()),
            ],
        )?;

        // One block per (output point, channel block): the four taps of a point are read and
        // summed by one block, so the sum's order is fixed and two blocks never write one element.
        compute::launch(
            &module,
            LaunchGrid::new([points, channels.div_ceil(block), 1])?,
            &mut [
                Arg::Read(&args.table),
                Arg::Read(&args.indices),
                Arg::Read(&args.weights),
                Arg::Write(&args.out),
                Arg::U32(point_word),
                Arg::U32(channel_word),
                Arg::U32(block as u32),
            ],
        )
    }
}
