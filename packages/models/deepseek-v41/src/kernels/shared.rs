//! Blackwell `sm_100a` MXFP8 Shared Expert started beside the forward (`SharedUpSwigluQuant` +
//! `SharedDown -> FP32 shared_out` for `tokens <= 128`, and `SharedDown`-only `20`-CTA `tcgen05`
//! overlap during `ExpertUp` for `129 <= tokens <= 320`), followed by zero-SMEM PDL `Combine`
//! or direct `ExpertDownAccum` accumulation into `shared_out`.

use hlse::compute::{self, Arg, Grid, Source, Started};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Result, register};

use super::{SHARED_OVERLAP_TCGEN05_BM, supports_tcgen05_sm10x};

/// Maximum tokens served by the full auxiliary shared-expert path (`phase = 0`: `SharedUp` +
/// `SharedDown`): up to two `kTcgen05BM` M-tiles so the auxiliary `<= 20`-CTA launch completes
/// inside `ExpertUp`.
pub(crate) const SHARED_OVERLAP_MAX_TOKENS: usize = 2 * SHARED_OVERLAP_TCGEN05_BM;

/// Maximum tokens served by the `SharedDown`-only auxiliary path (`phase = 3`): up to five
/// `kTcgen05BM` M-tiles (`(SHARED_OVERLAP_MAX_TOKENS + 1)..=SHARED_DOWN_OVERLAP_MAX_TOKENS`,
/// covering 4-token verify batches up to c80 = 320 tokens).
pub(crate) const SHARED_DOWN_OVERLAP_MAX_TOKENS: usize = 5 * SHARED_OVERLAP_TCGEN05_BM;

/// Native Blackwell `sm_100a` non-TMEM PDL shared-expert overlap module.
const SHARED_OVERLAP_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("shared_overlap_build.py", "shared_overlap_build.py"),
        hlse::kernel_file!("shared_overlap_sm100.cu", "shared_overlap_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
    ],
    module: "shared_overlap_build",
};

/// The arguments of [`start_shared_expert`] and [`start_shared_down`]: the non-TMEM MXFP8
/// shared expert's input `(x_codes, x_scales)`, its up/gate and down weights with their scales,
/// its gated activation `(sh_codes, sh_scales)` and its FP32 output `shared_out`.
pub struct SharedOverlapArgs<'a> {
    pub x_codes: &'a Tensor,
    pub x_scales: &'a Tensor,
    pub up_weight: &'a Tensor,
    pub up_scale: &'a Tensor,
    pub down_weight: &'a Tensor,
    pub down_scale: &'a Tensor,
    pub sh_codes: &'a mut Tensor,
    pub sh_scales: &'a mut Tensor,
    pub shared_out: &'a mut Tensor,
    pub top: usize,
    pub limit: f32,
}

/// Starts the module's `phase` beside the forward.
fn start_shared(a: SharedOverlapArgs<'_>, phase: usize) -> Result<Started<'_>> {
    let tokens = a.x_codes.len();
    let hidden = a.x_codes.width();
    let inter = a.sh_codes.width();
    let module = compute::module(SHARED_OVERLAP_SM100, &[])?;
    let args = vec![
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
        Arg::from(phase),
        Arg::from(a.limit),
    ];
    compute::start(&module, Grid::linear(1), args)
}

/// Starts the whole shared expert (`SharedUpSwigluQuant` + `SharedDown -> FP32 shared_out`,
/// `phase = 0`) beside the forward's router and `ExpertUp`. `shared_out` is readable after the
/// returned launch is waited for, before `ExpertDown`.
pub fn start_shared_expert(a: SharedOverlapArgs<'_>) -> Result<Started<'_>> {
    start_shared(a, 0)
}

/// Starts the 20-CTA `tcgen05` `SharedDown -> accum_f32` (`phase = 3`) over the gated activation
/// `(sh_codes, sh_scales)` the forward already computed, beside its `ExpertUp`. `shared_out` is
/// readable after the returned launch is waited for, before `ExpertDownAccum`.
pub fn start_shared_down(a: SharedOverlapArgs<'_>) -> Result<Started<'_>> {
    start_shared(a, 3)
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
pub(crate) fn shared_is_overlapped(
    tokens: usize,
    hidden: usize,
    inter: usize,
    top: usize,
    x: (&Tensor, &Tensor),
    up: (&Tensor, &Tensor),
    down: (&Tensor, &Tensor),
) -> Result<bool> {
    let (x_codes, x_scales) = x;
    let (up_weight, up_scale) = up;
    let (down_weight, down_scale) = down;
    if tokens == 0 || tokens > SHARED_OVERLAP_MAX_TOKENS {
        return Ok(false);
    }
    Ok(supports_tcgen05_sm10x()?
        && hidden > 0
        && hidden.is_multiple_of(128)
        && inter >= 64
        && inter.is_multiple_of(64)
        && matches!(top, 3 | 6)
        && x_codes.dtype() == DType::Fp8
        && x_scales.dtype() == DType::E8m0
        && x_codes.len() == tokens
        && x_codes.width() == hidden
        && x_scales.len() == tokens
        && x_scales.width() == hidden / 32
        && up_weight.dtype() == DType::Fp8
        && up_scale.dtype() == DType::E8m0
        && down_weight.dtype() == DType::Fp8
        && down_scale.dtype() == DType::E8m0
        && up_weight.len() == 2 * inter
        && up_weight.width() == hidden
        && up_scale.len() == (2 * inter) / 32
        && up_scale.width() == hidden / 32
        && down_weight.len() == hidden
        && down_weight.width() == inter
        && down_scale.len() == hidden / 32
        && down_scale.width() == inter / 32)
}

/// Whether the BS=64..80 (`129 <= tokens <= 320`) `SharedDown`-only `20`-CTA `tcgen05` overlap
/// path ([`start_shared_down`] right before `ExpertUp`, waited for before `ExpertDownAccum`)
/// serves this step.
pub(crate) fn shared_down_is_overlapped(
    tokens: usize,
    hidden: usize,
    inter: usize,
    top: usize,
    down_weight: &Tensor,
    down_scale: &Tensor,
) -> Result<bool> {
    if tokens <= SHARED_OVERLAP_MAX_TOKENS || tokens > SHARED_DOWN_OVERLAP_MAX_TOKENS {
        return Ok(false);
    }
    Ok(supports_tcgen05_sm10x()?
        && hidden > 0
        && hidden.is_multiple_of(128)
        && inter >= 64
        && inter.is_multiple_of(64)
        && matches!(top, 3 | 6)
        && down_weight.dtype() == DType::Fp8
        && down_scale.dtype() == DType::E8m0
        && down_weight.len() == hidden
        && down_weight.width() == inter
        && down_scale.len() == hidden / 32
        && down_scale.width() == inter / 32)
}

pub(super) fn register() {
    register::kernel::<SharedOverlapCombine>("", SharedOverlapCombineKernel);
}
