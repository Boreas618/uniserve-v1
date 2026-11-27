//! Overlapped Blackwell `sm_100a` MXFP8 Shared Expert (`SharedUpSwigluQuant` +
//! `SharedDown -> FP32 shared_out` for `tokens <= 128`, and `SharedDown`-only `20`-CTA `tcgen05`
//! overlap during `ExpertUp` for `129 <= tokens <= 256`), followed by zero-SMEM PDL `Combine`
//! or direct `ExpertDownAccum` accumulation into `shared_out`.

use evoserve::compute::{self, Arg, Grid, Source};
use evoserve::kernel::Kernel;
use evoserve::tensor::{DType, Tensor};
use evoserve::{Result, register};

use super::is_sm100;

/// Native Blackwell `sm_100a` non-TMEM PDL shared-expert overlap module.
const SHARED_OVERLAP_SM100: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("shared_overlap_build.py", "shared_overlap_build.py"),
        evoserve::kernel_file!("shared_overlap_sm100.cu", "shared_overlap_sm100.cu"),
    ],
    module: "shared_overlap_build",
};

operator! {
    /// Auxiliary-stream fork (`phase = 0`) and join (`phase = 1`) for the non-TMEM MXFP8 shared
    /// expert (`SharedUpSwigluQuant` + `SharedDown -> FP32 shared_out`), overlapped concurrently
    /// with `Router + ExpertUp` on the main stream and joined before `ExpertDown`.
    ///
    /// Both `phase = 0` and `phase = 1` take `sh_codes`, `sh_scales`, and `shared_out` as written
    /// operands so the temporary allocator cannot alias them while the auxiliary stream is active.
    SharedOverlapFork, SharedOverlapForkArgs = "shared_overlap_fork" {
        x_codes: read,
        x_scales: read,
        up_weight: read,
        up_scale: read,
        down_weight: read,
        down_scale: read,
        sh_codes: write,
        sh_scales: write,
        shared_out: write,
        top: integer,
        phase: integer,
        limit: float,
    }
}

operator! {
    /// Zero-SMEM, zero-barrier Blackwell PDL combine summing BF16 routed `products`
    /// `[tokens * top, hidden]` into pre-joined FP32 `shared_out` `[tokens, hidden]` with a
    /// single FP32->BF16 rounding directly after `ExpertDown`.
    SharedOverlapCombine, SharedOverlapCombineArgs = "shared_overlap_combine" {
        shared_out: read,
        products: read,
        out: write,
        top: integer,
    }
}

struct SharedOverlapForkKernel;

impl Kernel<SharedOverlapFork> for SharedOverlapForkKernel {
    fn launch(&self, a: SharedOverlapForkArgs<'_>) -> Result<()> {
        let tokens = a.x_codes.len();
        let hidden = a.x_codes.width();
        let inter = a.sh_codes.width();
        if tokens == 0 {
            return Ok(());
        }
        let module = compute::module(SHARED_OVERLAP_SM100, &[])?;
        let mut args = vec![
            Arg::Read(a.x_codes),
            Arg::Read(a.x_scales),
            Arg::Read(a.up_weight),
            Arg::Read(a.up_scale),
            Arg::Read(a.down_weight),
            Arg::Read(a.down_scale),
            Arg::Write(a.sh_codes),
            Arg::Write(a.sh_scales),
            Arg::Write(a.shared_out),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(tokens),
            Arg::from(hidden),
            Arg::from(inter),
            Arg::from(a.top),
            Arg::from(a.phase),
            Arg::from(a.limit),
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

struct SharedOverlapCombineKernel;

impl Kernel<SharedOverlapCombine> for SharedOverlapCombineKernel {
    fn launch(&self, a: SharedOverlapCombineArgs<'_>) -> Result<()> {
        let tokens = a.shared_out.len();
        let hidden = a.shared_out.width();
        if tokens == 0 {
            return Ok(());
        }
        let module = compute::module(SHARED_OVERLAP_SM100, &[])?;
        let mut args = vec![
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::Read(a.shared_out),
            Arg::Read(a.products),
            Arg::Write(a.out),
            Arg::from(tokens),
            Arg::from(hidden),
            Arg::from(0usize),
            Arg::from(a.top),
            Arg::from(2usize),
            Arg::from(0.0f32),
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

/// Whether the non-TMEM SM100 auxiliary-stream shared-expert overlap path serves this MoE step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shared_is_overlapped(
    tokens: usize,
    hidden: usize,
    inter: usize,
    top: usize,
    x_codes: &Tensor,
    x_scales: &Tensor,
    up_weight: &Tensor,
    up_scale: &Tensor,
    down_weight: &Tensor,
    down_scale: &Tensor,
) -> Result<bool> {
    if tokens == 0 || tokens > 128 {
        return Ok(false);
    }
    Ok(is_sm100()?
        && hidden > 0
        && hidden.is_multiple_of(128)
        && inter >= 64
        && inter.is_multiple_of(64)
        && matches!(top, 3 | 6)
        && x_codes.dtype() == DType::Fp8
        && x_scales.dtype() == DType::U8
        && x_codes.len() == tokens
        && x_codes.width() == hidden
        && x_scales.len() == tokens
        && x_scales.width() == hidden / 32
        && up_weight.dtype() == DType::Fp8
        && up_scale.dtype() == DType::U8
        && down_weight.dtype() == DType::Fp8
        && down_scale.dtype() == DType::U8
        && up_weight.len() == 2 * inter
        && up_weight.width() == hidden
        && up_scale.len() == (2 * inter) / 32
        && up_scale.width() == hidden / 32
        && down_weight.len() == hidden
        && down_weight.width() == inter
        && down_scale.len() == hidden / 32
        && down_scale.width() == inter / 32)
}

/// Whether the BS=64 (`129 <= tokens <= 256`) `SharedDown`-only `20`-CTA `tcgen05` overlap path
/// (`phase = 3` forked right before `ExpertUp`, joined before `ExpertDownAccum`) serves this step.
pub(crate) fn shared_down_is_overlapped(
    tokens: usize,
    hidden: usize,
    inter: usize,
    top: usize,
    down_weight: &Tensor,
    down_scale: &Tensor,
) -> Result<bool> {
    if !(129..=256).contains(&tokens) {
        return Ok(false);
    }
    Ok(is_sm100()?
        && hidden > 0
        && hidden.is_multiple_of(128)
        && inter >= 64
        && inter.is_multiple_of(64)
        && matches!(top, 3 | 6)
        && down_weight.dtype() == DType::Fp8
        && down_scale.dtype() == DType::U8
        && down_weight.len() == hidden
        && down_weight.width() == inter
        && down_scale.len() == hidden / 32
        && down_scale.width() == inter / 32)
}

pub(super) fn register() {
    register::kernel::<SharedOverlapFork>("", SharedOverlapForkKernel);
    register::kernel::<SharedOverlapCombine>("", SharedOverlapCombineKernel);
}
