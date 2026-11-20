//! The kernel of `ops::noise`'s operator: Philox noise, one Triton program per block of a row, or
//! of the flattened buffer when one key addresses the whole draw.

use ops::compute::{self, Arg, File, Source, Value};
use ops::noise::{NoiseArgs, NoiseKind, PhiloxNoise};
use ops::{Error, Kernel, LaunchGrid, Registry, Result};
use platform::DevicePtr;
use tensor::DType;

use crate::triton::pointer;

/// `philox_noise`'s Triton program: one lane per element, the element's Philox word addressed by
/// the key and the element's place in the stream.
const PHILOX_NOISE: Source = Source::Triton {
    files: &[File {
        path: "philox_noise.py",
        text: include_str!("philox_noise.py"),
    }],
    module: "philox_noise",
    kernel: "_philox_noise_kernel",
};

/// The elements one program draws.
const BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<PhiloxNoise, _>(crate::PACKAGE, "", PhiloxNoiseTriton);
}

/// `philox_noise` on its Triton program.
struct PhiloxNoiseTriton;

impl Kernel<PhiloxNoise> for PhiloxNoiseTriton {
    fn launch(&self, args: NoiseArgs) -> Result<()> {
        const NAME: &str = "philox_noise";

        let dtype = args.out.dtype;
        if !matches!(dtype, DType::F16 | DType::BF16 | DType::F32) {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} is not a floating noise type: the draw is computed in FP32",
                    ops::abi::name(dtype)
                ),
            ));
        }
        args.out.require_rank(NAME, 2)?;
        if !args.out.is_row_major() {
            return Err(Error::argument(
                NAME,
                "the noise buffer is not contiguous".to_owned(),
            ));
        }
        let rows = args.out.dim(0);
        let row_elements = args.out.dim(1);

        // A keys view addresses one stream per row, the grid's first axis the row; one key
        // addresses the buffer flattened, so an element's value depends on the key and its own
        // position and on nothing about the launch.
        let (keys, elements, grid) = match &args.keys {
            Some(keys) => {
                keys.require_shape(NAME, &[rows])?;
                keys.require_row(NAME, DType::I64, rows)?;
                if args.key != 0 {
                    return Err(Error::argument(
                        NAME,
                        format!(
                            "the per-row form draws from the keys view; key {} is read without \
                             one only",
                            args.key
                        ),
                    ));
                }
                let grid = LaunchGrid::new([rows, row_elements.div_ceil(BLOCK), 1])?;
                (keys.ptr, row_elements, grid)
            }
            None => {
                let elements = rows * row_elements;
                let grid = LaunchGrid::new([elements.div_ceil(BLOCK), 1, 1])?;
                (DevicePtr::from_address(0), elements, grid)
            }
        };

        let module = compute::module(
            &PHILOX_NOISE,
            &[
                ("out_ptr", pointer(dtype, false)),
                ("keys_ptr", Value::of("*i64")),
                ("elements", Value::of("i64")),
                ("stage", Value::of("i32")),
                ("draw", Value::of("i32")),
                ("key", Value::of("i64")),
                ("offset", Value::of("i64")),
                ("BLOCK", BLOCK.into()),
                ("NORMAL", (args.kind == NoiseKind::Normal).into()),
                ("ROWS", args.keys.is_some().into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;

        // The key is a bit pattern, which the program reads as the bits of an `i64`: the same
        // sixty-four bits, whatever number they make.
        compute::launch(
            &module,
            grid,
            &mut [
                Arg::Write(&args.out),
                Arg::Pointer(keys),
                Arg::I64(elements as i64),
                Arg::I32(args.stage as i32),
                Arg::I32(args.draw as i32),
                Arg::I64(args.key as i64),
                Arg::I64(args.offset as i64),
            ],
        )
    }
}
