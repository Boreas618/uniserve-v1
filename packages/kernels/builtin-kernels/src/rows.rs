//! The copies of an overwritten context's pages inside the device arena
//! (`evoserve::context::CopyPages`): one Triton launch copies the pages of every layer field, each
//! program one row's page of one field, or a chunk of it, in 32-bit words.

use evoserve::compute::{self, Arg, Grid, Source, Value};
use evoserve::context::{CopyPages, CopyPagesArgs};
use evoserve::kernel::Kernel;
use evoserve::tensor::DType;
use evoserve::{Error, Result, kernel_file, register};

use crate::triton::contiguous_strides;

const COPY_PAGES: Source = Source::Triton {
    files: &[kernel_file!("copy_pages.py", "sequence/rows/copy_pages.py")],
    module: "copy_pages",
    kernel: "copy_pages",
};

/// The words one program copies: 64 KiB, so a 2 MiB state spreads over 32 programs.
const CHUNK: usize = 16 * 1024;

/// The words one pass of a program copies.
const TILE: usize = 1024;

fn refused(reason: String) -> Error {
    Error::new(format!("copy_pages: {reason}"))
}

/// A pointer of the launch to elements of `name`, which the program reads unaligned.
fn pointer(name: &'static str) -> Value {
    Value::Type {
        name,
        aligned: false,
    }
}

/// The launch type of a 64-bit integer argument.
const INTEGER: Value = Value::Type {
    name: "i64",
    aligned: false,
};

/// `copy_pages` on its Triton program.
struct CopyPagesTriton;

impl Kernel<CopyPages> for CopyPagesTriton {
    fn launch(&self, args: CopyPagesArgs<'_>) -> Result<()> {
        let [fields, rows] = args.into.shape()[..] else {
            return Err(refused(format!(
                "the receiving pages are {:?}, [fields, rows] expected",
                args.into.shape()
            )));
        };
        let sources = match args.from.shape()[..] {
            [held, sources] if held == fields => sources,
            _ => {
                return Err(refused(format!(
                    "the source pages are {:?}, [{fields}, sources] expected",
                    args.from.shape()
                )));
            }
        };
        let columns = [
            ("receiving pages", args.into, DType::I64, vec![fields, rows]),
            ("source pages", args.from, DType::I64, vec![fields, sources]),
            ("picks", args.pick, DType::I32, vec![rows]),
            ("page sizes", args.bytes, DType::I64, vec![fields]),
        ];
        for (name, tensor, dtype, shape) in columns {
            let contiguous = tensor.strides() == contiguous_strides(&shape);
            if tensor.dtype() != dtype || tensor.shape() != shape || !contiguous {
                return Err(refused(format!(
                    "the {name} are {} {:?}, contiguous {} {shape:?} expected",
                    tensor.dtype().name(),
                    tensor.shape(),
                    dtype.name()
                )));
            }
        }
        if args.arena.dtype() != DType::U8 || args.arena.shape().len() != 1 {
            return Err(refused(format!(
                "the arena is {} {:?}, [bytes] u8 expected",
                args.arena.dtype().name(),
                args.arena.shape()
            )));
        }
        if rows == 0 || fields == 0 || sources == 0 {
            return Ok(());
        }

        // The page sizes are on the device: each (row, field) takes `LANES` programs, which
        // stride over the page's chunks whatever its size.
        let module = compute::module(
            COPY_PAGES,
            &[
                ("arena", pointer("*u8")),
                ("into", pointer("*i64")),
                ("source", pointer("*i64")),
                ("pick", pointer("*i32")),
                ("sizes", pointer("*i64")),
                ("rows", INTEGER),
                ("sources", INTEGER),
                ("CHUNK", Value::from(CHUNK)),
                ("TILE", Value::from(TILE)),
                ("num_warps", Value::Integer(4)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::new([rows, fields, LANES]),
            &mut [
                Arg::Write(args.arena),
                Arg::Read(args.into),
                Arg::Read(args.from),
                Arg::Read(args.pick),
                Arg::Read(args.bytes),
                Arg::from(rows),
                Arg::from(sources),
            ],
        )
    }
}

/// The programs one row's page of one field spreads over: a 2 MiB page is one chunk each.
const LANES: usize = 32;

/// Registers the copies of a context's pages.
pub(crate) fn register() {
    register::kernel::<CopyPages>("", CopyPagesTriton);
}
