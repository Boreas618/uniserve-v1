//! The copies of an overwritten context's pages inside the device arena
//! (`hlse::context::CopyPages`): one native CUDA launch copies the pages of every layer field
//! in vectorized 256-bit (sm_100+) or 128-bit streaming transfers.

use hlse::compute::{self, Arg, Grid, Source};
use hlse::context::{CopyPages, CopyPagesArgs};
use hlse::kernel::Kernel;
use hlse::tensor::DType;
use hlse::{Error, Result, kernel_file, register};

use crate::triton::row_major;

const COPY_PAGES: Source = Source::Cuda {
    files: &[
        kernel_file!("build.py", "sequence/rows/copy_pages_build.py"),
        kernel_file!("copy_pages.cu", "sequence/rows/copy_pages.cu"),
    ],
    module: "build",
};

/// Target active CTAs across the GPU so large recurrent-state pages spread across multiple SMs
/// (hiding load-balance tails against shorter convolution-window fields).
const TARGET_CTAS: usize = 4096;

/// Upper bound on slice lanes per `(row, field)` page so single-request decode does not spawn
/// excessive empty CTAs on short fields (e.g. 12 KiB convolution windows).
const MAX_LANES: usize = 12;

fn refused(reason: String) -> Error {
    Error::new(format!("copy_pages: {reason}"))
}

/// `copy_pages` on its vectorized native CUDA kernel.
struct CopyPagesCuda;

impl Kernel<CopyPages> for CopyPagesCuda {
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
            // The kernel addresses `[fields, rows]` row-major, which an axis of one element at any
            // stride is (one receiving row's transposed pages).
            let contiguous = row_major(&tensor.shape(), &tensor.strides());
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

        // Size `lanes` to saturate all SMs on small batches (`rows * fields < TARGET_CTAS`) while
        // launching 1 CTA per `(row, field)` once `rows * fields` already fills the GPU, avoiding
        // tens of thousands of empty CTAs on small fields.
        let pairs = rows.saturating_mul(fields);
        let lanes = TARGET_CTAS.div_ceil(pairs).clamp(1, MAX_LANES);

        let module = compute::module(COPY_PAGES, &[])?;
        compute::launch(
            &module,
            Grid::new([rows, fields, lanes]),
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

/// Registers the copies of a context's pages.
pub(crate) fn register() {
    register::kernel::<CopyPages>("", CopyPagesCuda);
}
