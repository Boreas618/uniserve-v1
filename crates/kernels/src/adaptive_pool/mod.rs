//! The fused head average and adaptive width pool's kernel: one Triton program per block of
//! pooled elements.

use ops::adaptive_pool::{AdaptivePool, Args};
use ops::compute::{self, Arg, File, Source, Value};
use ops::{Error, Kernel, LaunchGrid, Operator, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

/// `adaptive_pool`'s Triton program: one lane per pooled element sums its window of every head in
/// FP32 and divides once.
const ADAPTIVE_POOL: Source = Source::Triton {
    files: &[File {
        path: "adaptive_pool.py",
        text: include_str!("adaptive_pool.py"),
    }],
    module: "adaptive_pool",
    kernel: "_adaptive_pool_kernel",
};

/// The pooled elements one program produces.
const BLOCK: u64 = 1024;

/// The warps of a program: one for every 256 pooled elements, each reading `heads · window`
/// values, so the loads stay in flight without running out of registers for the accumulators.
const WARPS: i64 = 4;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<AdaptivePool, _>(crate::PACKAGE, "", AdaptivePoolTriton);
}

/// The longest window pooling `width` positions to `output` gives, which the program unrolls:
/// `ceil(width / output) + 1`, because a window is `ceil((i+1)·width/output) -
/// floor(i·width/output)` positions and for a width the output does not divide the two roundings
/// can add one (24 pooled to 7 gives windows of four and of five).
fn window(width: u64, output: u64) -> u64 {
    width.div_ceil(output) + 1
}

/// `adaptive_pool` on its Triton program.
struct AdaptivePoolTriton;

impl Kernel<AdaptivePool> for AdaptivePoolTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = AdaptivePool::NAME;

        let dtype = args.x.dtype;
        if !matches!(dtype, DType::F16 | DType::BF16 | DType::F32) {
            return Err(Error::argument(
                NAME,
                format!("{} values are not f16, bf16 or f32", ops::abi::name(dtype)),
            ));
        }
        args.x.require_rank(NAME, 3)?;
        args.out.require_rank(NAME, 2)?;
        let (rows, heads, width) = (args.x.dim(0), args.x.dim(1), args.x.dim(2));
        let output = args.out.dim(1);
        if heads == 0 || width == 0 || output == 0 {
            return Err(Error::argument(
                NAME,
                "a pool needs heads, a width and an output width".to_owned(),
            ));
        }
        args.x.require_row(NAME, dtype, width)?;
        if !args.x.is_row_major() {
            return Err(Error::argument(
                NAME,
                format!(
                    "the attended values are read contiguous; found strides {:?}",
                    args.x.strides()
                ),
            ));
        }
        args.out.require_shape(NAME, &[rows, output])?;
        args.out.require_row(NAME, dtype, output)?;
        // The three extents are compiled loops and launch words the program reads as `i32`.
        let narrow = |what: &str, value: u64| {
            i32::try_from(value).map_err(|_| {
                Error::argument(
                    NAME,
                    format!("{what} of {value} does not fit a kernel parameter"),
                )
            })
        };
        let (heads, width, output) = (
            narrow("a head count", heads)?,
            narrow("a width", width)?,
            narrow("a pooled width", output)?,
        );

        let module = compute::module(
            &ADAPTIVE_POOL,
            &[
                ("x", pointer(dtype, false)),
                ("out", pointer(dtype, false)),
                ("rows", Value::of("i64")),
                ("heads", Value::of("i32")),
                ("width", Value::of("i32")),
                ("output", Value::of("i32")),
                ("HEADS", heads.into()),
                ("WIDTH", width.into()),
                ("OUTPUT", output.into()),
                ("WINDOW", window(width as u64, output as u64).into()),
                ("BLOCK", BLOCK.into()),
                ("PDL", false.into()),
                ("num_warps", WARPS.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::covering(rows * output as u64, BLOCK)?,
            &mut [
                Arg::Read(&args.x),
                Arg::Write(&args.out),
                Arg::U64(rows),
                Arg::I32(heads),
                Arg::I32(width),
                Arg::I32(output),
            ],
        )
    }
}
