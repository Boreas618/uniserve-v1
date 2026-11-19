//! `copy_strided`'s kernel: one Triton program per block of the shape's row-major elements, both
//! sides addressed through their strides ([`crate::strided`]).

use ops::compute::{self, Arg, File, Source};
use ops::copy_strided::{Args, CopyStrided};
use ops::{Kernel, LaunchGrid, Registry, Result};

use crate::strided::{self, BLOCK, MOVED};

/// `copy_strided`'s Triton program.
const COPY: Source = Source::Triton {
    files: &[File {
        path: "copy_strided.py",
        text: include_str!("copy_strided.py"),
    }],
    module: "copy_strided",
    kernel: "_copy_strided_kernel",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<CopyStrided, _>(crate::PACKAGE, "", CopyTriton);
}

/// `copy_strided` on its Triton program.
struct CopyTriton;

impl Kernel<CopyStrided> for CopyTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = "copy_strided";

        let dtype = args.source.dtype;
        strided::require_element(NAME, "dtype", dtype, &MOVED)?;
        strided::require_dtype(NAME, "destination", &args.destination, dtype)?;
        strided::require_shape(NAME, "destination", &args.destination, args.source.dims())?;
        strided::require_elements(NAME, "source", &args.source)?;
        strided::require_elements(NAME, "destination", &args.destination)?;
        strided::require_window(NAME, "destination", &args.destination)?;

        let [source, destination] = strided::merge_axes([&args.source, &args.destination]);
        let elements = destination.numel();
        let mut constants = vec![
            ("source", strided::pointer(dtype)),
            ("destination", strided::pointer(dtype)),
        ];
        constants.extend(strided::words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5", "t0",
            "t1", "t2", "t3", "t4", "t5",
        ]));
        constants.extend(strided::traversal(strided::rank(NAME, &destination)?));
        let module = compute::module(&COPY, &constants)?;

        let mut arguments = vec![
            Arg::Read(&source),
            Arg::Write(&destination),
            Arg::I64(elements as i64),
        ];
        arguments.extend(strided::extents(&destination));
        arguments.extend(strided::strides(&source));
        arguments.extend(strided::strides(&destination));
        compute::launch(
            &module,
            LaunchGrid::covering(elements, BLOCK)?,
            &mut arguments,
        )
    }
}
