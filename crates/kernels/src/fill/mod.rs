//! `fill`'s kernel: one Triton program per block of the destination's row-major elements, the
//! destination addressed through its strides ([`crate::strided`]).

use ops::compute::{self, Arg, File, Source, Value};
use ops::fill::{Args, Fill};
use ops::{Error, Kernel, LaunchGrid, Registry, Result, abi};

use crate::strided::{self, BLOCK, MOVED};

/// `fill`'s Triton program.
const FILL: Source = Source::Triton {
    files: &[File {
        path: "fill.py",
        text: include_str!("fill.py"),
    }],
    module: "fill",
    kernel: "_fill_kernel",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Fill, _>(crate::PACKAGE, "", FillTriton);
}

/// `fill` on its Triton program.
struct FillTriton;

impl Kernel<Fill> for FillTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = "fill";

        let dtype = args.destination.dtype;
        strided::require_element(NAME, "dtype", dtype, &MOVED)?;
        strided::require_elements(NAME, "destination", &args.destination)?;
        strided::require_window(NAME, "destination", &args.destination)?;

        // Every element type of a fill is a whole number of bytes (`MOVED`), and its bits travel
        // in the unsigned word as wide as it is.
        let width = abi::bytes(dtype).map_or(0, |bytes| bytes as u32 * u8::BITS);
        if width < u64::BITS && args.bits >> width != 0 {
            return Err(Error::argument(
                NAME,
                format!(
                    "the bits {:#x} do not fit a {} element of {width} bits",
                    args.bits,
                    abi::name(dtype)
                ),
            ));
        }

        let [destination] = strided::merge_axes([&args.destination]);
        let elements = destination.numel();
        let mut constants = vec![
            ("destination", strided::pointer(dtype)),
            ("bits", Value::of(format!("u{width}"))),
            ("WIDTH", width.into()),
        ];
        constants.extend(strided::words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "t0", "t1", "t2", "t3", "t4", "t5",
        ]));
        constants.extend(strided::traversal(strided::rank(NAME, &destination)?));
        let module = compute::module(&FILL, &constants)?;

        let mut arguments = vec![Arg::Write(&destination), Arg::I64(elements as i64)];
        arguments.extend(strided::extents(&destination));
        arguments.extend(strided::strides(&destination));
        arguments.push(Arg::U64(args.bits));
        compute::launch(
            &module,
            LaunchGrid::covering(elements, BLOCK)?,
            &mut arguments,
        )
    }
}
