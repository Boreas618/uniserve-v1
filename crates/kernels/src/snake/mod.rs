//! The periodic activation's kernel: one Triton program per block of the row-major signal.

use ops::compute::{self, Arg, File, Source, Value};
use ops::snake::{Args, Snake};
use ops::{Error, Kernel, LaunchGrid, Operator, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

/// `snake`'s Triton program: one lane per element of the signal, the channel taken from the
/// linear index so each lane reads one `α`.
const SNAKE: Source = Source::Triton {
    files: &[File {
        path: "snake.py",
        text: include_str!("snake.py"),
    }],
    module: "snake",
    kernel: "_snake_kernel",
};

/// The elements one program evaluates.
const BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Snake, _>(crate::PACKAGE, "", SnakeTriton);
}

/// `snake` on its Triton program.
struct SnakeTriton;

impl Kernel<Snake> for SnakeTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = Snake::NAME;

        let dtype = args.x.dtype;
        if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(Error::argument(
                NAME,
                format!("a {} signal is not bf16, f16 or f32", ops::abi::name(dtype)),
            ));
        }
        args.x.require_rank(NAME, 3)?;
        let (rows, channels, width) = (args.x.dim(0), args.x.dim(1), args.x.dim(2));
        args.x.require_row(NAME, dtype, width)?;
        if !args.x.is_row_major() {
            return Err(Error::argument(
                NAME,
                format!(
                    "the activation is read row-major; found strides {:?}",
                    args.x.strides()
                ),
            ));
        }
        args.out.require_dims(NAME, args.x.dims())?;
        args.out.require_row(NAME, dtype, width)?;
        args.alpha.require_shape(NAME, &[channels])?;
        args.alpha.require_row(NAME, dtype, channels)?;
        // The program reads the channel count and the width as `i32` launch words.
        let narrow = |what: &str, value: u64| {
            u32::try_from(value)
                .ok()
                .filter(|value| *value <= i32::MAX as u32)
                .ok_or_else(|| {
                    Error::argument(
                        NAME,
                        format!("{what} of {value} does not fit a kernel parameter"),
                    )
                })
        };
        let channels = narrow("a channel count", channels)?;
        let width = narrow("a width", width)?;

        let module = compute::module(
            &SNAKE,
            &[
                ("x_ptr", pointer(dtype, false)),
                ("alpha_ptr", pointer(dtype, false)),
                ("out_ptr", pointer(dtype, false)),
                ("rows", Value::of("i64")),
                ("channels", Value::of("i32")),
                ("width", Value::of("i32")),
                ("BLOCK", BLOCK.into()),
                ("PDL", false.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;

        // One lane per element; the plane stride is the row-major one the checks above pin.
        compute::launch(
            &module,
            LaunchGrid::covering(args.x.numel(), BLOCK)?,
            &mut [
                Arg::Read(&args.x),
                Arg::Read(&args.alpha),
                Arg::Write(&args.out),
                Arg::U64(rows),
                Arg::U32(channels),
                Arg::U32(width),
            ],
        )
    }
}
