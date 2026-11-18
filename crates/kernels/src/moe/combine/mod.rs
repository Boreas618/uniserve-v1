//! The kernel of `moe_unpermute`: trtllm-gen's combine kernel with its C entry, a native module.
//!
//! One program per token reads its routes, scales each in FP32 and rounds once into the output.
//! The extents, the element types and the routes' row convention are launch values, so one module
//! serves every combine; the entry reads a row in whole 8-element groups.

use std::ffi::{c_char, c_void};

use ops::abi::{self, MESSAGE};
use ops::compute::{self, Arg, File, Source};
use ops::moe::combine::{Layout, MoeUnpermute, UnpermuteArgs};
use ops::{Error, Kernel, LaunchGrid, NativeCall, Operator, Registry, Result};
use tensor::DType;

use super::{address, to_i64};

/// `moe_unpermute`'s module: its C entry and the build module that compiles it with trtllm-gen's
/// combine kernel.
const COMBINE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("build.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("entry.cpp"),
        },
    ],
    module: "build",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<MoeUnpermute, _>(crate::PACKAGE, "", CombineTrtllm);
}

/// The call structure the module's entry receives, declared to it as `uniserve_unpermute_call`
/// (`uniserve_moe_unpermute.h`, generated with its layout asserted: `headers`).
#[repr(C)]
#[derive(abi::Layout)]
pub(crate) struct Call {
    pub(crate) routes: *const c_void,
    pub(crate) out: *mut c_void,
    pub(crate) expanded_to_permuted: *const i32,
    pub(crate) scales: *const c_void,
    pub(crate) tokens: i64,
    pub(crate) top: i64,
    pub(crate) hidden: i64,
    pub(crate) routes_rows: i64,
    pub(crate) input_dtype: i64,
    pub(crate) scales_dtype: i64,
    pub(crate) output_dtype: i64,
    /// Nonzero when the routes are one row per expanded route (`token · top + route`), zero when
    /// they are permuted rows read through `expanded_to_permuted`.
    pub(crate) expanded: i64,
    /// The entry's message on a nonzero return.
    pub(crate) error: [c_char; MESSAGE],
}

impl NativeCall for Call {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// `moe_unpermute` on trtllm-gen's combine kernel.
struct CombineTrtllm;

impl Kernel<MoeUnpermute> for CombineTrtllm {
    fn launch(&self, args: UnpermuteArgs) -> Result<()> {
        const NAME: &str = MoeUnpermute::NAME;

        let hidden = args.routes.last();
        let top = args.expanded_to_permuted.last();
        let tokens = args.out.rows();
        let routes = args.routes.rows();

        args.routes.require_shape(NAME, &[routes, hidden])?;
        args.routes.require_row(NAME, args.routes.dtype, hidden)?;
        args.out.require_shape(NAME, &[tokens, hidden])?;
        args.out.require_row(NAME, args.out.dtype, hidden)?;
        args.expanded_to_permuted
            .require_shape(NAME, &[tokens, top])?;
        args.scales.require_shape(NAME, &[tokens, top])?;
        if args.expanded_to_permuted.dtype != DType::U32 {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected u32 route maps, found {}",
                    abi::name(args.expanded_to_permuted.dtype)
                ),
            ));
        }
        if routes < tokens * top {
            return Err(Error::argument(
                NAME,
                format!("{routes} route rows cannot hold {} routes", tokens * top),
            ));
        }

        let module = compute::module(&COMBINE, &[])?;
        let mut call = Call {
            routes: address(&args.routes),
            out: address::<c_void>(&args.out).cast_mut(),
            expanded_to_permuted: address(&args.expanded_to_permuted),
            scales: address(&args.scales),
            tokens: to_i64(NAME, tokens)?,
            top: to_i64(NAME, top)?,
            hidden: to_i64(NAME, hidden)?,
            routes_rows: to_i64(NAME, routes)?,
            input_dtype: abi::code(args.routes.dtype)?,
            scales_dtype: abi::code(args.scales.dtype)?,
            output_dtype: abi::code(args.out.dtype)?,
            expanded: i64::from(args.layout == Layout::Expanded),
            error: [0; MESSAGE],
        };
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}
