//! `cast`'s kernel: one Triton program per block of the output's row-major elements, the input
//! read through its strides ([`crate::strided`]).

use ops::cast::{Args, Cast};
use ops::compute::{self, Arg, File, Source};
use ops::{Error, Kernel, LaunchGrid, Registry, Result, abi};
use tensor::DType;

use crate::strided::{self, BLOCK, ELEMENTS};

/// `cast`'s Triton program.
const CAST: Source = Source::Triton {
    files: &[File {
        path: "cast.py",
        text: include_str!("cast.py"),
    }],
    module: "cast",
    kernel: "_cast_kernel",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Cast, _>(crate::PACKAGE, "", CastTriton);
}

/// The width in bits of a floating element type, or `None` for an integer.
fn float_width(dtype: DType) -> Option<u32> {
    match dtype {
        DType::F16 | DType::BF16 => Some(16),
        DType::F32 => Some(32),
        DType::F64 => Some(64),
        _ => None,
    }
}

/// The steps a conversion from `input` to `output` takes: whether it passes FP32 first
/// (`THROUGH`), which a half-precision type on either side makes the middle of the conversion
/// unless FP32 is already the other side, and whether its last step takes a float to a narrower
/// float (`NARROWS`), the one conversion that names its rounding.
fn steps(input: DType, output: DType) -> (bool, bool) {
    let half = |dtype| matches!(dtype, DType::F16 | DType::BF16);
    let through = (half(input) && output != DType::F32) || (half(output) && input != DType::F32);
    let last = if through { DType::F32 } else { input };
    let narrows = matches!(
        (float_width(last), float_width(output)),
        (Some(from), Some(to)) if to < from
    );
    (through, narrows)
}

/// `cast` on its Triton program.
struct CastTriton;

impl Kernel<Cast> for CastTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = "cast";

        let (input, output) = (args.x.dtype, args.out.dtype);
        strided::require_element(NAME, "input", input, &ELEMENTS)?;
        strided::require_element(NAME, "output", output, &ELEMENTS)?;
        if input == output {
            return Err(Error::argument(
                NAME,
                format!(
                    "a conversion from {} to itself moves elements, which copy_strided does",
                    abi::name(input)
                ),
            ));
        }
        strided::require_shape(NAME, "out", &args.out, args.x.dims())?;
        strided::require_elements(NAME, "x", &args.x)?;
        strided::require_contiguous(NAME, "out", &args.out)?;

        let [x, out] = strided::merge_axes([&args.x, &args.out]);
        let elements = out.numel();
        let (through, narrows) = steps(input, output);
        let mut constants = vec![
            ("x", strided::pointer(input)),
            ("out", strided::pointer(output)),
            ("THROUGH", through.into()),
            ("NARROWS", narrows.into()),
        ];
        constants.extend(strided::words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5",
        ]));
        constants.extend(strided::traversal(strided::rank(NAME, &out)?));
        let module = compute::module(&CAST, &constants)?;

        let mut arguments = vec![Arg::Read(&x), Arg::Write(&out), Arg::I64(elements as i64)];
        arguments.extend(strided::extents(&out));
        arguments.extend(strided::strides(&x));
        compute::launch(
            &module,
            LaunchGrid::covering(elements, BLOCK)?,
            &mut arguments,
        )
    }
}
