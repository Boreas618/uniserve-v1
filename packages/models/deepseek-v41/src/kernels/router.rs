//! Overlapped Blackwell `sm_100a` non-TMEM PDL MoE router (`gate` BF16->FP32 GEMV/MMA + fused
//! `route_align` / split `route` + deterministic bitmask `align`) running on an isolated
//! auxiliary stream concurrently with `SharedUpSwigluQuant`.

use evoserve::compute::{self, Arg, Grid, Source};
use evoserve::kernel::Kernel;
use evoserve::tensor::{DType, Tensor};
use evoserve::{Result, register};

use super::{Grouping, is_sm100};

/// Native Blackwell `sm_100a` non-TMEM PDL MoE router module.
const ROUTER_OVERLAP_SM100: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("router_overlap_build.py", "router_overlap_build.py"),
        evoserve::kernel_file!("router_overlap_sm100.cu", "router_overlap_sm100.cu"),
    ],
    module: "router_overlap_build",
};

operator! {
    /// Overlapped non-TMEM MoE router: computes FP32 `logits = x · weightᵀ`, selects top-k experts
    /// (`sqrt(softplus(logit)) + bias` with lowest-index tie-break) into `routes` `[tokens, 2·top]`
    /// I32, and builds the deterministic `Grouping` tile layout in `aligned`.
    ///
    /// `phase` selects the native entry action:
    /// - `0`: fork the isolated auxiliary stream and launch `gate + route + align` there;
    /// - `1`: join the auxiliary stream back onto the main stream before `ExpertUp`;
    /// - `2`: execute `gate + route + align` synchronously on the main stream (using 2D-TMA
    ///   `tcgen05` `W128xX32` split-K `gate` when `tokens > 64`);
    /// - `3`: fork the isolated auxiliary stream and launch `route + align` only (reading
    ///   precomputed FP32 `logits` from cuBLASLt `Gemm`) concurrently with `SharedUpSwigluQuant`;
    /// - `4`: execute main-stream 2D-TMA `tcgen05` (`W128xX32`) split-K BF16->FP32 `gate` (zero
    ///   aux TMEM), then fork non-TMEM 1-launch `route_align_sk` onto `router_aux` concurrently
    ///   with `SharedUpSwigluQuant`.
    RouterOverlap, RouterOverlapArgs = "router_overlap" {
        x: read,
        weight: read,
        bias: read,
        logits: write,
        routes: write,
        aligned: write,
        first: integer,
        held: integer,
        scale: float,
        phase: integer,
    }
}

struct RouterOverlapKernel;

impl Kernel<RouterOverlap> for RouterOverlapKernel {
    fn launch(&self, a: RouterOverlapArgs<'_>) -> Result<()> {
        let tokens = a.x.len();
        let hidden = a.x.width();
        let experts = a.weight.len();
        let top = a.routes.width() / 2;
        if tokens == 0 || a.held == 0 {
            return Ok(());
        }
        let grouping = Grouping::new(tokens * top, a.held);
        let module = compute::module(ROUTER_OVERLAP_SM100, &[])?;
        let mut args = vec![
            Arg::Read(a.x),
            Arg::Read(a.weight),
            Arg::Read(a.bias),
            Arg::Write(a.logits),
            Arg::Write(a.routes),
            Arg::Write(a.aligned),
            Arg::from(tokens),
            Arg::from(hidden),
            Arg::from(experts),
            Arg::from(top),
            Arg::from(a.first),
            Arg::from(a.held),
            Arg::from(grouping.capacity),
            Arg::from(grouping.tiles),
            Arg::from(grouping.tile),
            Arg::from(a.phase),
            Arg::from(a.scale),
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

/// Whether the non-TMEM SM100 PDL router overlap path serves this physical MoE geometry.
#[allow(clippy::too_many_arguments)]
pub(crate) fn router_is_overlapped(
    tokens: usize,
    hidden: usize,
    experts: usize,
    top: usize,
    first: usize,
    held: usize,
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
) -> Result<bool> {
    if tokens == 0 || tokens > 64 || held == 0 || held > 512 {
        return Ok(false);
    }
    let grouping = Grouping::new(tokens * top, held);
    Ok(is_sm100()?
        && hidden > 0
        && hidden.is_multiple_of(32)
        && experts > 0
        && experts <= 512
        && experts.is_multiple_of(8)
        && experts >= top
        && first + held <= experts
        && matches!(top, 3 | 6)
        && grouping.tile == 16
        && x.dtype() == DType::Bf16
        && weight.dtype() == DType::Bf16
        && bias.dtype() == DType::F32)
}

/// Whether non-TMEM SM100 PDL `route + align` (`RouterOverlap` `phase = 3`) can overlap
/// `SharedUpSwigluQuant` after cuBLASLt `gate` `Gemm` (`tokens <= 256`, covering BS=32/64).
#[allow(clippy::too_many_arguments)]
pub(crate) fn router_route_align_is_overlapped(
    tokens: usize,
    hidden: usize,
    experts: usize,
    top: usize,
    first: usize,
    held: usize,
    bias: &Tensor,
) -> Result<bool> {
    if tokens == 0 || tokens > 256 || held == 0 || held > 512 {
        return Ok(false);
    }
    let grouping = Grouping::new(tokens * top, held);
    Ok(is_sm100()?
        && hidden > 0
        && hidden.is_multiple_of(32)
        && experts > 0
        && experts <= 512
        && experts.is_multiple_of(8)
        && experts >= top
        && first + held <= experts
        && matches!(top, 3 | 6)
        && grouping.tile == 16
        && bias.dtype() == DType::F32)
}

pub(super) fn register() {
    register::kernel::<RouterOverlap>("", RouterOverlapKernel);
}
