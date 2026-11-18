//! The kernel of `topk_softmax`: one CUDA cubin, one warp per token.
//!
//! The expert count and the top-k width are compiled in (`topk_softmax.cu` derives from them a
//! lane's score count and the renormalizing butterfly's width), and so are the warps of a block,
//! each routing one token. The scores' and the scale's storage kinds, the renormalization, the
//! map, the live count and the expert load are launch values; the optional tables are null
//! pointers without them.

use ops::abi;
use ops::compute::{self, Arg, File, Source};
use ops::moe::routing::{TopkArgs, TopkSoftmax};
use ops::{Error, Kernel, LaunchGrid, Operand, Operator, Registry, Result};
use platform::DevicePtr;
use tensor::DType;

use super::{row_stride, to_i32, to_i64};
use crate::triton::element;

/// `topk_softmax`'s CUDA source and the build module that compiles it into a cubin.
const TOPK_SOFTMAX: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("build.py"),
        },
        File {
            path: "topk_softmax.cu",
            text: include_str!("topk_softmax.cu"),
        },
    ],
    module: "build",
};

/// The warps of one block, each routing one token.
const WARPS: u64 = 4;

/// The widest router the kernel serves: a lane walks at most 32 scores, one bit each of its
/// taken mask, so 1024 experts, and the first `top` lanes store one pick each, so 32 picks.
const MAX_EXPERTS: u64 = 1024;
const MAX_TOP: u64 = 32;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<TopkSoftmax, _>(crate::PACKAGE, "", TopkSoftmaxCuda);
}

/// `topk_softmax` on its CUDA cubin.
struct TopkSoftmaxCuda;

/// The storage kind the kernel's parameter takes for elements of `dtype`.
fn kind(dtype: DType) -> Result<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::BF16 => Ok(1),
        DType::F16 => Ok(2),
        other => Err(Error::Unsupported {
            operation: TopkSoftmax::NAME,
            reason: format!("scores of {} are not routeable", abi::name(other)),
        }),
    }
}

/// Holds an optional table to its extents and element type.
fn require(table: Option<&Operand>, dims: &[u64], dtype: DType, what: &str) -> Result<()> {
    let Some(table) = table else {
        return Ok(());
    };
    table.require_shape(TopkSoftmax::NAME, dims)?;
    if table.dtype != dtype {
        return Err(Error::argument(
            TopkSoftmax::NAME,
            format!(
                "expected {} {what}, found {}",
                abi::name(dtype),
                abi::name(table.dtype)
            ),
        ));
    }
    Ok(())
}

impl Kernel<TopkSoftmax> for TopkSoftmaxCuda {
    fn launch(&self, args: TopkArgs) -> Result<()> {
        const NAME: &str = TopkSoftmax::NAME;

        let tokens = args.scores.rows();
        let experts = args.scores.last();
        let top = args.ids.last();
        let score_kind = kind(args.scores.dtype)?;
        if experts == 0 || experts > MAX_EXPERTS {
            return Err(Error::Unsupported {
                operation: NAME,
                reason: format!(
                    "a router over {experts} experts; the kernel routes 1 to {MAX_EXPERTS}"
                ),
            });
        }
        if top == 0 || top > experts || top > MAX_TOP {
            return Err(Error::Unsupported {
                operation: NAME,
                reason: format!(
                    "top {top} is outside 1..={} of {experts} experts",
                    experts.min(MAX_TOP)
                ),
            });
        }
        args.scores.require_shape(NAME, &[tokens, experts])?;
        args.scores.require_row(NAME, args.scores.dtype, experts)?;
        args.ids.require_shape(NAME, &[tokens, top])?;
        args.weights.require_shape(NAME, &[tokens, top])?;
        require(Some(&args.ids), &[tokens, top], DType::U32, "ids")?;
        require(Some(&args.weights), &[tokens, top], DType::F32, "weights")?;
        let scale_kind = match &args.scale {
            Some(scale) => {
                scale.require_shape(NAME, &[experts])?;
                kind(scale.dtype)?
            }
            None => -1,
        };
        require(args.map.as_ref(), &[experts], DType::U32, "expert map")?;
        require(args.live.as_ref(), &[1], DType::U32, "live count")?;
        require(
            args.load.as_ref(),
            &[experts],
            DType::I64,
            "expert load counters",
        )?;

        // The scale's parameter is a device address whatever its kind says: an absent scale is a
        // null pointer the kind tells the program not to read.
        let scale_type = args
            .scale
            .as_ref()
            .map_or("fp32", |scale| element(scale.dtype));
        let module = compute::module(
            &TOPK_SOFTMAX,
            &[
                ("experts", experts.into()),
                ("top", top.into()),
                ("warps", WARPS.into()),
                ("scores", format!("*{}", element(args.scores.dtype)).into()),
                ("scale", format!("*{scale_type}").into()),
            ],
        )?;

        // Each optional table is a null pointer without one, which the program reads as absent.
        let pointer = |operand: Option<&Operand>| {
            Arg::Pointer(operand.map_or(DevicePtr::from_address(0), |operand| operand.ptr))
        };
        // One warp routes one token, so a block routes as many tokens as it holds warps.
        compute::launch(
            &module,
            LaunchGrid::covering(tokens, WARPS)?,
            &mut [
                Arg::Read(&args.scores),
                Arg::I32(score_kind),
                Arg::I64(to_i64(NAME, row_stride(&args.scores))?),
                Arg::I32(to_i32(NAME, tokens)?),
                Arg::I32(to_i32(NAME, experts)?),
                Arg::I32(to_i32(NAME, top)?),
                Arg::I32(i32::from(args.renormalize)),
                pointer(args.scale.as_ref()),
                Arg::I32(scale_kind),
                Arg::Write(&args.ids),
                Arg::Write(&args.weights),
                pointer(args.map.as_ref()),
                pointer(args.live.as_ref()),
                pointer(args.load.as_ref()),
            ],
        )
    }
}
