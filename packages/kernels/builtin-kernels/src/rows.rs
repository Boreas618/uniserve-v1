//! The copies of a context's rows between blocks (`uniserve::context::CopyRowsBatch`): one CUDA
//! launch moves the rows of up to [`VIEWS`] fields at once, each block a row's bytes in
//! vectorized 16-byte words.

use uniserve::compute::{self, Arg, Grid, Source, Value};
use uniserve::context::{CopyRowsBatch, CopyRowsBatchArgs};
use uniserve::kernel::Kernel;
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, kernel_file, register};

const COPY_ROWS: Source = Source::Cuda {
    files: &[
        kernel_file!("copy_rows_build.py", "sequence/rows/copy_rows_build.py"),
        kernel_file!("copy_rows_cuda.cu", "sequence/rows/copy_rows_cuda.cu"),
    ],
    module: "copy_rows_build",
};

/// The views one launch copies the rows of: the program's pointer parameters.
const VIEWS: usize = 32;

/// The most bytes one block of a row moves: a row is split over at most sixteen blocks.
/// 64 KiB covers a 32 KiB page frame in one CTA (256 threads x 8 unrolled `uint4`s/thread),
/// halving CTA launch count on recurrent-state verification copies.
const BLOCK_BYTES: usize = 64 * 1024;

fn refused(reason: String) -> Error {
    Error::new(format!("copy_rows_batch: {reason}"))
}

/// The bytes of one row of `view`, a row-major `[rows, columns]` tensor.
fn row_bytes(view: &Tensor) -> Result<usize> {
    let (shape, strides) = (view.shape(), view.strides());
    let [_, columns] = shape[..] else {
        return Err(refused(format!("a view is [rows, columns], not {shape:?}")));
    };
    if strides[1] != 1 && columns > 1 || strides[0] != columns {
        return Err(refused(format!(
            "views are row-major; found strides {strides:?} over {shape:?}"
        )));
    }
    Ok(columns * view.dtype().size())
}

/// The fewest rows any of `views`, row-major `[rows, columns]` tensors, holds.
fn rows_of<'a>(views: impl Iterator<Item = &'a Tensor>) -> usize {
    views.map(|view| view.shape()[0]).min().unwrap_or(0)
}

/// `copy_rows_batch` on its CUDA program.
struct CopyRowsCuda;

impl Kernel<CopyRowsBatch> for CopyRowsCuda {
    fn launch(&self, args: CopyRowsBatchArgs<'_>) -> Result<()> {
        let Some(first) = args.destinations.first() else {
            return Ok(());
        };
        let count = args.into.len();
        for (name, indices) in [("destination", args.into), ("source", args.from)] {
            if indices.shape() != [count] || indices.dtype() != DType::I32 {
                return Err(refused(format!(
                    "the {name} rows are {} {:?}, [{count}] i32 expected",
                    indices.dtype().name(),
                    indices.shape()
                )));
            }
        }
        if !args.sources.is_empty() && args.sources.len() != args.destinations.len() {
            return Err(refused(format!(
                "{} sources for {} destinations",
                args.sources.len(),
                args.destinations.len()
            )));
        }
        let width = row_bytes(first)?;
        for view in args
            .destinations
            .iter()
            .map(|view| &**view)
            .chain(args.sources.iter().copied())
        {
            let bytes = row_bytes(view)?;
            if bytes != width {
                return Err(refused(format!(
                    "a row of {bytes} bytes beside rows of {width}"
                )));
            }
        }
        if count == 0 || width == 0 {
            return Ok(());
        }

        // The rows every view of a side holds: the program copies no row an index names past
        // them, whatever the indices, which the device computes.
        let into_rows = rows_of(args.destinations.iter().map(|view| &**view));
        let from_rows = match args.sources.is_empty() {
            true => into_rows,
            false => rows_of(args.sources.iter().copied()),
        };

        let blocks = width.div_ceil(BLOCK_BYTES).clamp(1, 16);
        let module = compute::module(
            COPY_ROWS,
            &[("KERNEL", Value::Text("uniserve_copy_rows_batch32_bytes"))],
        )?;

        // A destination copies within itself when the call passes no sources.
        let in_place = args.sources.is_empty();
        let (mut destinations, sources) = (args.destinations, args.sources);
        for start in (0..destinations.len()).step_by(VIEWS) {
            let end = (start + VIEWS).min(destinations.len());
            let views = end - start;
            let mut arguments: Vec<Arg<'_>> = Vec::with_capacity(2 * VIEWS + 5);
            // An absent view is a null pointer, which the program never dereferences.
            arguments.extend(
                destinations[start..end]
                    .iter_mut()
                    .map(|view| Arg::Write(view)),
            );
            arguments.extend((views..VIEWS).map(|_| Arg::from(0_u64)));
            match in_place {
                // A null source view reads its destination, which the launch passes once.
                true => arguments.extend((0..VIEWS).map(|_| Arg::from(0_u64))),
                false => {
                    arguments.extend(sources[start..end].iter().map(|view| Arg::Read(view)));
                    arguments.extend((views..VIEWS).map(|_| Arg::from(0_u64)));
                }
            }
            arguments.push(Arg::Read(args.from));
            arguments.push(Arg::Read(args.into));
            arguments.push(Arg::from(count));
            arguments.push(Arg::from(width));
            arguments.push(Arg::from(views));
            arguments.push(Arg::from(from_rows));
            arguments.push(Arg::from(into_rows));
            compute::launch(&module, Grid::new([count, blocks, views]), &mut arguments)?;
        }
        Ok(())
    }
}

/// Registers the copies of a context's rows.
pub(crate) fn register() {
    register::kernel::<CopyRowsBatch>("", CopyRowsCuda);
}
