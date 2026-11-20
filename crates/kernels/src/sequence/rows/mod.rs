//! `rows`' kernel: a Triton program that places, adds or skips the source rows a call picks out by
//! index, one block of one row's elements per program.

use ops::compute::{self, Arg, File, Source, Value};
use ops::rows::{self, Mode, Rows};
use ops::{Error, Kernel, LaunchGrid, Registry, Result};
use tensor::DType;

use crate::triton::pointer;
use crate::triton::row_tile;

const ROWS: Source = Source::Triton {
    files: &[File {
        path: "rows.py",
        text: include_str!("rows.py"),
    }],
    module: "rows",
    kernel: "_rows_kernel",
};

/// The most elements of a row one program moves.
const BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Rows, _>(crate::PACKAGE, "", RowsTriton);
}

/// `rows` on its Triton program.
struct RowsTriton;

impl Kernel<Rows> for RowsTriton {
    fn launch(&self, args: rows::Args) -> Result<()> {
        const NAME: &str = "rows";

        let count = args.indices.numel();
        args.indices.require_shape(NAME, &[count])?;
        if args.indices.dtype != DType::I32 {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected i32 row indices, found {}",
                    args.indices.dtype.as_str()
                ),
            ));
        }
        let dtype = args.source.dtype;
        let columns = args.source.last();
        args.source.require_shape(NAME, &[count, columns])?;
        args.source.require_row(NAME, dtype, columns)?;
        args.destination.require_row(NAME, dtype, columns)?;
        // The destination is traversed as a grid of rows: a non-unit last stride would make an element
        // block read across two rows.
        if !args.destination.is_row_major() {
            return Err(Error::argument(
                NAME,
                format!(
                    "the destination is written row-major; found strides {:?}",
                    args.destination.strides()
                ),
            ));
        }
        let words = u32::try_from(count).ok().zip(u32::try_from(columns).ok());
        let (count_word, columns_word) = words.ok_or_else(|| {
            Error::argument(
                NAME,
                format!("{count} rows of {columns} do not fit a kernel parameter"),
            )
        })?;

        // A replace and a place store the row; a place skips a negative index.
        let (replace, skip) = match args.mode {
            Mode::Replace => (true, false),
            Mode::Add => (false, false),
            Mode::Place => (true, true),
        };
        let block = row_tile(columns).min(BLOCK);
        let module = compute::module(
            &ROWS,
            &[
                ("source_ptr", pointer(dtype, false)),
                ("destination_ptr", pointer(dtype, false)),
                ("indices_ptr", Value::of("*i32")),
                ("count", Value::of("u32")),
                ("columns", Value::of("u32")),
                ("block", Value::of("u32")),
                ("COLUMNS", columns.into()),
                ("REPLACE", replace.into()),
                ("BLOCK", block.into()),
                ("PDL", false.into()),
                ("SKIP", skip.into()),
                ("num_warps", if block >= 1024 { 8_i64 } else { 4 }.into()),
            ],
        )?;

        // One block covers one row's element block, so a row's writes are ordered inside a block
        // and two blocks never touch the same destination element.
        compute::launch(
            &module,
            LaunchGrid::new([count, columns.div_ceil(block), 1])?,
            &mut [
                Arg::Read(&args.source),
                Arg::Write(&args.destination),
                Arg::Read(&args.indices),
                Arg::U32(count_word),
                Arg::U32(columns_word),
                Arg::U32(block as u32),
            ],
        )
    }
}
