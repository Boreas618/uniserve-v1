//! The per-channel affine map's kernel: one Triton program per block of the contiguous tensor.

use ops::channel_affine::{Args, ChannelAffine};
use ops::compute::{self, Arg, File, Source, Value};
use ops::{Error, Kernel, LaunchGrid, Operator, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

/// `channel_affine`'s Triton program: one lane per element, `x · scale[c] + shift[c]` rounded
/// twice in FP32.
const CHANNEL_AFFINE: Source = Source::Triton {
    files: &[File {
        path: "channel_affine.py",
        text: include_str!("channel_affine.py"),
    }],
    module: "channel_affine",
    kernel: "_channel_affine_kernel",
};

/// The elements one program maps.
const BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<ChannelAffine, _>(crate::PACKAGE, "", ChannelAffineTriton);
}

/// `channel_affine` on its Triton program.
struct ChannelAffineTriton;

impl Kernel<ChannelAffine> for ChannelAffineTriton {
    fn launch(&self, args: Args) -> Result<()> {
        const NAME: &str = ChannelAffine::NAME;

        let dtype = args.x.dtype;
        if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(Error::argument(
                NAME,
                format!("a {} tensor is not bf16, f16 or f32", ops::abi::name(dtype)),
            ));
        }
        args.x.require_rank(NAME, 3)?;
        let dims = args.x.dims();
        for (name, view) in [("x", &args.x), ("out", &args.out)] {
            view.require_dims(NAME, dims)?;
            view.require_row(NAME, dtype, args.x.dim(2))?;
            if !view.is_row_major() {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "{name} is read as contiguous; found strides {:?}",
                        view.strides()
                    ),
                ));
            }
        }
        let channels = args.x.dim(1);
        for view in [&args.scale, &args.shift] {
            view.require_shape(NAME, &[channels])?;
            view.require_row(NAME, dtype, channels)?;
        }

        // The product and the sum round separately, as the reference's two tensor operations
        // do, so the compiler may not contract them into a fused multiply-add.
        let module = compute::module(
            &CHANNEL_AFFINE,
            &[
                ("x", pointer(dtype, false)),
                ("scale", pointer(dtype, false)),
                ("shift", pointer(dtype, false)),
                ("out", pointer(dtype, false)),
                ("channels", Value::of("i64")),
                ("positions", Value::of("i64")),
                ("elements", Value::of("i64")),
                ("BLOCK", BLOCK.into()),
                ("PDL", false.into()),
                ("num_warps", 4_i64.into()),
                ("enable_fp_fusion", false.into()),
            ],
        )?;

        let elements = args.x.numel();
        compute::launch(
            &module,
            LaunchGrid::covering(elements, BLOCK)?,
            &mut [
                Arg::Read(&args.x),
                Arg::Read(&args.scale),
                Arg::Read(&args.shift),
                Arg::Write(&args.out),
                Arg::U64(channels),
                Arg::U64(args.x.dim(2)),
                Arg::U64(elements),
            ],
        )
    }
}
