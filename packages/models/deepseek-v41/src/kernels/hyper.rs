//! Sinkhorn hyper-connection kernels: stream expansion, mix/Sinkhorn weights, reduce, post, and
//! fused post/reduce/RMSNorm/MXFP8 quantization.

use hlse::compute::{self, Arg, Grid, Started, Value, collective};
use hlse::kernel::{Kernel, call};
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};
use layers::nn::HyperStreams;
use layers::ops::{AllReduce, AllReduceArgs, RmsNorm as RmsNormOp, RmsNormArgs, TensorExt};

use super::{
    DsparkReduceArgmax, DsparkReduceArgmaxArgs, HC_ALLREDUCE_LAMPORT_SM100, HC_ROPE_QUANT_SM100,
    HC_SPREAD_OVERLAP_SM100, LAMPORT_ARGMAX_SLOT_BYTES, LAMPORT_ARRIVAL_STRIDE,
    LAMPORT_DATA_IN_BYTES, LAMPORT_DATA_SLOT_BYTES, LAMPORT_EMPTY, LAMPORT_FLAG_INPUT_F32,
    LAMPORT_FLAG_SKIP_PUBLISH, LAMPORT_FLAG_SWIZZLE_SCALES, LAMPORT_MAX_ROUTES,
    LAMPORT_RINGS_BYTES, LAMPORT_RINGS_LOCAL_BYTES, LAMPORT_ROW_WIDTH, LAMPORT_TWO_SHOT_BYTES,
    LAMPORT_TWO_SHOT_LOCAL_BYTES, MegaMoeInputOffsets, Param, capability_at_least, device_sms,
    launch, supports_tcgen05_sm10x, warps,
};

/// The Lamport rings' symmetric buffer name (layout constants in `super`).
const LAMPORT_RINGS: &str = "deepseek-v41/lamport_rings";

/// The fused two-shot's symmetric buffer name (layout constants in `super`).
const LAMPORT_TWO_SHOT: &str = "deepseek-v41/lamport_two_shot";

/// The Lamport rings' symmetric buffer on `axis` ([`LAMPORT_RINGS`]), `None` unless the device
/// is Blackwell (`sm_100`) and the axis has symmetric buffers over 2, 4 or 8 ranks, the ranks the
/// module's kernels are instantiated for. A producer that stores its output straight into the
/// data ring (BlockLinear `op = 6`) reserves it as the Lamport module does.
pub(crate) fn lamport_rings(axis: Axis) -> Result<Option<collective::Symmetric>> {
    if !capability_at_least(10, 0)? {
        return Ok(None);
    }
    let rings = collective::symmetric(
        axis,
        LAMPORT_RINGS,
        LAMPORT_RINGS_BYTES,
        LAMPORT_RINGS_LOCAL_BYTES,
        collective::Fill::Bits16(LAMPORT_EMPTY),
    )?;
    Ok(rings.filter(|rings| matches!(rings.ranks, 2 | 4 | 8)))
}

/// The Lamport module's two symmetric buffers on `axis`.
struct LamportBuffers {
    rings: collective::Symmetric,
    two_shot: collective::Symmetric,
}

impl LamportBuffers {
    /// Both buffers, `None` when the axis has no Lamport rings ([`lamport_rings`]). Each call that
    /// could take the module reserves them, whatever its operands, so every forward of the model
    /// reserves alike.
    fn reserve(axis: Axis) -> Result<Option<Self>> {
        let Some(rings) = lamport_rings(axis)? else {
            return Ok(None);
        };
        let two_shot = collective::symmetric(
            axis,
            LAMPORT_TWO_SHOT,
            LAMPORT_TWO_SHOT_BYTES,
            LAMPORT_TWO_SHOT_LOCAL_BYTES,
            collective::Fill::Zero,
        )?
        .ok_or_else(|| {
            Error::new("an axis with the Lamport ring buffer has no two-shot symmetric buffer")
        })?;

        Ok(Some(Self { rings, two_shot }))
    }

    fn ranks(&self) -> usize {
        self.rings.ranks as usize
    }

    /// The module's buffer operands, in `hlse_dsv41_lamport_call` order from `unicast` to
    /// `ranks`.
    fn args(&mut self) -> [Arg<'_>; 13] {
        let (region, local) = (self.rings.unicast.len(), self.rings.local.len());
        let (two_shot, two_shot_local) = (self.two_shot.unicast.len(), self.two_shot.local.len());
        let (rank, ranks) = (self.rings.rank, self.rings.ranks);
        [
            Arg::Write(&mut self.rings.unicast),
            Arg::Write(&mut self.rings.multicast),
            Arg::Write(&mut self.rings.peers),
            Arg::Write(&mut self.rings.local),
            Arg::from(region),
            Arg::from(local),
            Arg::Write(&mut self.two_shot.unicast),
            Arg::Write(&mut self.two_shot.multicast),
            Arg::Write(&mut self.two_shot.local),
            Arg::from(two_shot),
            Arg::from(two_shot_local),
            Arg::from(rank),
            Arg::from(ranks),
        ]
    }
}

/// The `routes` and `top` operands of the module's call: an MoE's routed rows `routes`
/// `[tokens · top, 5120]` FP32 that a fused HC collective adds, in route order, to its FP32 input
/// `f` `[tokens, 5120]` (the shared expert's output) before the BF16 rounding, or none (null, 0)
/// for an unbound `routes`.
fn routed_args<'a>(
    operator: &str,
    f: &Tensor,
    routes: &'a Tensor,
    top: usize,
) -> Result<[Arg<'a>; 2]> {
    if !routes.is_bound() {
        return Ok([Arg::from(0usize), Arg::from(0usize)]);
    }
    if f.dtype() != DType::F32
        || routes.dtype() != DType::F32
        || !(1..=LAMPORT_MAX_ROUTES).contains(&top)
        || routes.len() != f.len() * top
        || routes.width() != f.width()
    {
        return Err(Error::new(format!(
            "{operator}: routed rows {:?} {} over top {top} for FP32 input {:?} {}",
            routes.shape(),
            routes.dtype().name(),
            f.shape(),
            f.dtype().name(),
        )));
    }
    Ok([Arg::Read(routes), Arg::from(top)])
}

/// The error of a fused HC collective whose batch it cannot take although `f` comes with routed
/// rows, which only the fused collective adds ([`routed_args`]).
fn unfused_routes(operator: &str) -> Error {
    Error::new(format!(
        "{operator}: `f` comes with routed rows, which only the fused collective adds, and this \
         batch cannot take it"
    ))
}

operator! {
    /// Fused hyper-connection mix and Sinkhorn weights: computes `mixes = (x · weightᵀ) ·
    /// rsqrt(mean(x²) + norm_eps)` and writes `pre`, `post` and `comb` into `out` `[tokens,
    /// (2 + hc) · hc]` FP32.
    HcMix, HcMixArgs = "hc_spread" {
        x: read,
        weight: read,
        scale: read,
        base: read,
        iterations: integer,
        norm_eps: float,
        eps: float,
        out: write,
    }
}

struct HcMixKernel;

const MIX_DEPTH: usize = 32;

/// Computes `(tiles, chunk, runs)` for `hc_mix_tcgen05_sm100` (`BM = 128`, 2 CTAs/SM): keeps the
/// grid inside a single `2 * sms` resident wave whenever `tiles <= 2 * sms` (eliminating 3rd-wave
/// tail imbalance) while rounding each K-chunk to whole 128-channel slabs.
pub(crate) fn select_hc_mix_sm100_split(
    tokens: usize,
    width: usize,
    sms: usize,
) -> (usize, usize, usize) {
    let tiles = tokens.div_ceil(128).max(1);
    let target_runs = (2 * sms / tiles).clamp(1, (width / 128).max(1));
    let chunk = width.div_ceil(target_runs).div_ceil(128) * 128;
    let runs = width.div_ceil(chunk);
    (tiles, chunk, runs)
}

fn launch_hc_mix(
    x: &Tensor,
    weight: &Tensor,
    dims: (usize, usize, usize, usize),
    sm100_hc_shape: bool,
    sms: usize,
) -> Result<(usize, Tensor)> {
    let (tokens, width, mixes, padded) = dims;
    if sm100_hc_shape {
        let (tiles, chunk, runs) = select_hc_mix_sm100_split(tokens, width, sms);
        let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
        let module = compute::module(
            HC_ROPE_QUANT_SM100,
            &[("kernel", Value::Text("hc_mix_tcgen05_sm100"))],
        )?;
        let mut args = vec![
            Arg::Read(x),
            Arg::Read(weight),
            Arg::Write(&mut partial),
            Arg::from(tokens),
            Arg::from(width),
            Arg::from(chunk),
        ];
        compute::launch(
            &module,
            Grid {
                blocks: [tiles, runs, 1],
            },
            &mut args,
        )?;
        return Ok((runs, partial));
    }

    let (block_t, warp_count) = match tokens {
        0..=256 => (16, 4),
        _ => (128, 8),
    };
    let tiles = tokens.div_ceil(block_t);
    let runs = (2 * sms).div_ceil(tiles).clamp(1, (width / 256).max(1));
    let chunk = width.div_ceil(runs).div_ceil(MIX_DEPTH) * MIX_DEPTH;
    let runs = width.div_ceil(chunk);
    let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
    launch(
        "hc_mix",
        vec![
            Param::Read("x_ptr", x),
            Param::Read("fn_ptr", weight),
            Param::Write("partial_ptr", &mut partial),
            Param::Int("tokens", tokens),
            Param::Int("width", width),
            Param::Int("chunk", chunk),
        ],
        &[
            ("MIXES", Value::from(mixes)),
            ("PADDED", Value::from(padded)),
            ("BLOCK_T", Value::from(block_t)),
            ("BLOCK_K", Value::from(MIX_DEPTH)),
            warps(warp_count),
        ],
        [tiles, runs, 1],
    )?;
    Ok((runs, partial))
}

fn launch_hc_weights(
    a: HcMixArgs<'_>,
    partial: &mut Tensor,
    dims: (usize, usize, usize, usize, usize),
    runs: usize,
    sm100: bool,
) -> Result<()> {
    let (tokens, width, hc, mixes, padded) = dims;
    if sm100
        && hc == 4
        && mixes == 24
        && padded == 32
        && a.iterations >= 1
        && a.scale.dtype() == DType::F32
        && a.base.dtype() == DType::F32
        && a.out.dtype() == DType::F32
    {
        // Above sixteen tokens the `tcgen05` mix already ran on the main stream; only its
        // Sinkhorn weights remain, and the overlap module's entry owns that reduction.
        let module = compute::module(HC_SPREAD_OVERLAP_SM100, &[])?;
        let mut args = vec![
            Arg::Read(a.x),
            Arg::Read(a.weight),
            Arg::Read(a.scale),
            Arg::Read(a.base),
            Arg::Write(partial),
            Arg::Write(a.out),
            Arg::from(tokens),
            Arg::from(width),
            Arg::from(0usize),
            Arg::from(runs),
            Arg::from(a.iterations),
            Arg::from(a.norm_eps),
            Arg::from(a.eps),
            Arg::from(2usize),
        ];
        return compute::launch(&module, Grid::linear(1), &mut args);
    }

    launch(
        "hc_mix_weights",
        vec![
            Param::Read("partial_ptr", partial),
            Param::Read("scale_ptr", a.scale),
            Param::Read("base_ptr", a.base),
            Param::Write("out_ptr", a.out),
            Param::Int("tokens", tokens),
            Param::Int("width", width),
            Param::Int("runs", runs),
            Param::Int("iterations", a.iterations),
            Param::Float("norm_eps", a.norm_eps),
            Param::Float("eps", a.eps),
        ],
        &[
            ("HC", Value::from(hc)),
            ("MIXES", Value::from(mixes)),
            ("PADDED", Value::from(padded)),
            warps(1),
        ],
        [tokens, 1, 1],
    )
}

impl Kernel<HcMix> for HcMixKernel {
    fn launch(&self, a: HcMixArgs<'_>) -> Result<()> {
        let tokens = a.x.len();
        let width = a.x.shape().iter().skip(1).product::<usize>();
        let mixes = a.weight.len();
        let hc = HyperStreams::from_sinkhorn_mixes(mixes);
        if tokens == 0 {
            return Ok(());
        }

        let sms = device_sms()?;
        let tcgen05 = supports_tcgen05_sm10x()?;
        let sm100_plus = capability_at_least(10, 0)?;
        let padded = mixes.next_power_of_two().max(16);
        let sm100_hc_shape = tcgen05
            && hc == 4
            && mixes == 24
            && padded == 32
            && width.is_multiple_of(128)
            && a.x.dtype() == DType::Bf16
            && a.weight.dtype() == DType::F32;

        let (runs, mut partial) = launch_hc_mix(
            a.x,
            a.weight,
            (tokens, width, mixes, padded),
            sm100_hc_shape,
            sms,
        )?;
        launch_hc_weights(
            a,
            &mut partial,
            (tokens, width, hc, mixes, padded),
            runs,
            sm100_plus,
        )
    }
}

/// The arguments of [`start_hc_mix`].
pub struct HcMixOverlapArgs<'a> {
    pub x: &'a Tensor,
    pub weight: &'a Tensor,
    pub scale: &'a Tensor,
    pub base: &'a Tensor,
    pub iterations: usize,
    pub norm_eps: f32,
    pub eps: f32,
    pub partial: &'a mut Tensor,
    pub out: &'a mut Tensor,
}

/// Starts the hyper-connection spread beside the forward: `out` `[tokens, (2 + hc) · hc]` FP32
/// from `x` `[tokens, hc, hidden]` and its mixing weight, through the width-split partial mixes
/// `partial`. Both are readable after the returned launch is waited for.
pub fn start_hc_mix(a: HcMixOverlapArgs<'_>) -> Result<Started<'_>> {
    let tokens = a.x.len();
    let width = a.x.shape().iter().skip(1).product::<usize>();
    let (runs, chunk) = narrow_spread_split(tokens, width)?;
    let module = compute::module(HC_SPREAD_OVERLAP_SM100, &[])?;
    let args = vec![
        Arg::Read(a.x),
        Arg::Read(a.weight),
        Arg::Read(a.scale),
        Arg::Read(a.base),
        Arg::Write(a.partial),
        Arg::Write(a.out),
        Arg::from(tokens),
        Arg::from(width),
        Arg::from(chunk),
        Arg::from(runs),
        Arg::from(a.iterations),
        Arg::from(a.norm_eps),
        Arg::from(a.eps),
        // Phase 0: the mix and the Sinkhorn weights, on the stream the launch is given.
        Arg::from(0usize),
    ];
    compute::start(&module, Grid::linear(1), args)
}

operator! {
    /// A sublayer's input from a token's streams `x` `[tokens, hc, dim]`, `out = Σ_i pre_i · x_i`.
    HcReduce, HcReduceArgs = "hc_reduce" { weights: read, x: read, first: integer, out: write }
}

struct HcReduceKernel;

impl Kernel<HcReduce> for HcReduceKernel {
    fn launch(&self, a: HcReduceArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.x.len(), a.out.width());
        let hc = a.x.shape().get(1).copied().unwrap_or(1);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "hc_reduce",
            vec![
                Param::Read("weights_ptr", a.weights),
                Param::Read("x_ptr", a.x),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                ("FIRST", Value::Bool(a.first == 1)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

/// Fused `hc_reduce + rms_norm + quantize` for `hc = 4`, `dim = 5120`: produces both the BF16
/// normalized sublayer input `x_out` and its MXFP8 `(codes, scales)` in one `sm_100a` kernel.
pub struct HcReduceNormQuant;

/// The arguments of [`HcReduceNormQuant`].
pub struct HcReduceNormQuantArgs<'a> {
    /// The streams `[tokens, hc, dim]` BF16.
    pub h: &'a Tensor,
    /// The `[tokens, 24]` FP32 spread whose `pre` weights the streams, or none for the first
    /// sublayer, which reads the first stream alone.
    pub weights: Option<&'a Tensor>,
    pub gamma: &'a Tensor,
    pub eps: f32,
    pub x_out: &'a mut Tensor,
    pub codes: &'a mut Tensor,
    pub scales: &'a mut Tensor,
}

impl hlse::kernel::Op for HcReduceNormQuant {
    const NAME: &'static str = "hc_reduce_norm_quant";
    type Args<'a> = HcReduceNormQuantArgs<'a>;

    /// The base lists the weights as a count of none or one tensor, then the tensor, as the
    /// SDK's optional operands are listed (`hlse::primitives::Conv`'s bias).
    fn arguments<'a>(arguments: &'a mut HcReduceNormQuantArgs<'_>) -> Vec<Arg<'a>> {
        let mut listed = vec![
            Arg::Read(arguments.h),
            Arg::from(usize::from(arguments.weights.is_some())),
        ];
        listed.extend(arguments.weights.map(Arg::Read));
        listed.extend([
            Arg::Read(arguments.gamma),
            Arg::from(arguments.eps),
            Arg::Write(&mut *arguments.x_out),
            Arg::Write(&mut *arguments.codes),
            Arg::Write(&mut *arguments.scales),
        ]);
        listed
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<HcReduceNormQuantArgs<'a>> {
        let malformed = || {
            hlse::Error::new(
                "`hc_reduce_norm_quant` takes [h, n, weights…, gamma, eps, x_out, codes, scales]",
            )
        };
        let mut listed = arguments.into_iter();
        let mut next = || listed.next().ok_or_else(malformed);
        let h = next()?.read()?;
        let weights = match next()?.integer::<usize>()? {
            0 => None,
            1 => Some(next()?.read()?),
            _ => return Err(malformed()),
        };
        let gamma = next()?.read()?;
        let eps = next()?.float()?;
        let x_out = next()?.write()?;
        let codes = next()?.write()?;
        let scales = next()?.write()?;
        if next().is_ok() {
            return Err(malformed());
        }

        Ok(HcReduceNormQuantArgs {
            h,
            weights,
            gamma,
            eps,
            x_out,
            codes,
            scales,
        })
    }
}

struct HcReduceNormQuantKernel;

impl Kernel<HcReduceNormQuant> for HcReduceNormQuantKernel {
    fn launch(&self, a: HcReduceNormQuantArgs<'_>) -> Result<()> {
        let tokens = a.h.len();
        let width = a.h.width();
        if tokens == 0 {
            return Ok(());
        }
        let skip_x_out = a.x_out.shape().len() == 1 && a.x_out.len() == 1;
        let split_weights = a.weights.is_some_and(|w| w.width() == 4);
        let scale_layout = if a.scales.dtype() == DType::U32 {
            2usize
        } else if a.scales.shape().len() == 1 {
            1usize
        } else {
            0usize
        };
        if scale_layout == 2 {
            let expected = [width / 128, tokens.next_multiple_of(128)];
            if a.scales.shape() != expected {
                return Err(Error::new(format!(
                    "hc_reduce_norm_quant: MN-major U32 scales shape {:?}, expected {expected:?}",
                    a.scales.shape(),
                )));
            }
        } else if scale_layout == 1 {
            let expected = tokens
                .next_multiple_of(128)
                .saturating_mul((width / 32).next_multiple_of(4));
            if a.scales.len() != expected || a.scales.dtype() != DType::E8m0 {
                return Err(Error::new(format!(
                    "hc_reduce_norm_quant: 1D swizzled scales shape {:?} ({:?}), expected [{expected}] E8M0",
                    a.scales.shape(),
                    a.scales.dtype()
                )));
            }
        }
        let mut fields = vec![
            ("kernel", Value::Text("hc_reduce_rmsnorm_quant_sm100")),
            ("skip_x_out", Value::Bool(skip_x_out)),
        ];
        if scale_layout == 2 {
            fields.push(("scale_layout", Value::from(2usize)));
        } else {
            fields.push(("swizzle_scales", Value::Bool(scale_layout == 1)));
        }
        if split_weights {
            fields.push(("split_weights", Value::Bool(true)));
        }
        let module = compute::module(HC_ROPE_QUANT_SM100, &fields)?;
        // The first sublayer (`first`) reads no weights: the kernel's `*fp32` parameter is then a
        // null pointer, which it never reads.
        let first = usize::from(a.weights.is_none());
        let mut args = vec![
            Arg::Read(a.h),
            a.weights.map_or(Arg::from(0), Arg::Read),
            Arg::Read(a.gamma),
            Arg::Write(a.x_out),
            Arg::Write(a.codes),
            Arg::Write(a.scales),
            Arg::from(first),
            Arg::from(a.eps),
        ];
        compute::launch(&module, Grid::linear(tokens), &mut args)
    }
}

operator! {
    /// `out_j = post_j · f + Σ_i comb[i, j] · residual_i`.
    HcPost, HcPostArgs = "hc_post" { f: read, residual: read, weights: read, out: write }
}

/// Launches Blackwell `hc_post_{bf16,from_f32}_sm100` directly over split `post [T, 4]` and
/// `comb [T, 16]` tensors from `sm100_mega_mhc_impl`, eliminating `concat` (`_copy_strided`).
/// Returns `Ok(false)` when preconditions do not hold so the caller can fall back to packed.
pub(crate) fn launch_hc_post_split(
    f: &Tensor,
    residual: &Tensor,
    post: &Tensor,
    comb: &Tensor,
    out: &mut Tensor,
) -> Result<bool> {
    let (tokens, dim) = (f.len(), f.width());
    if tokens == 0 {
        return Ok(true);
    }
    if !capability_at_least(10, 0)?
        || !dim.is_multiple_of(1024)
        || residual.dtype() != DType::Bf16
        || post.dtype() != DType::F32
        || comb.dtype() != DType::F32
        || out.dtype() != DType::Bf16
        || post.width() != 4
        || comb.width() != 16
    {
        return Ok(false);
    }
    let kernel = match f.dtype() {
        DType::Bf16 => "hc_post_bf16_sm100",
        DType::F32 => "hc_post_from_f32_sm100",
        _ => return Ok(false),
    };
    let module = compute::module(
        HC_ROPE_QUANT_SM100,
        &[
            ("kernel", Value::Text(kernel)),
            ("split_weights", Value::Bool(true)),
        ],
    )?;
    let mut args = vec![
        Arg::Read(f),
        Arg::Read(residual),
        Arg::Read(post),
        Arg::Read(comb),
        Arg::Write(out),
        Arg::from(dim),
    ];
    compute::launch(
        &module,
        Grid {
            blocks: [tokens, dim / 1024, 1],
        },
        &mut args,
    )?;
    Ok(true)
}

struct HcPostKernel;

impl Kernel<HcPost> for HcPostKernel {
    fn launch(&self, a: HcPostArgs<'_>) -> Result<()> {
        let (tokens, dim, hc) = (
            a.f.len(),
            a.f.width(),
            HyperStreams::from_sinkhorn_mixes(a.weights.width()),
        );
        if tokens == 0 {
            return Ok(());
        }

        let sm100 = capability_at_least(10, 0)?;
        if sm100
            && a.f.dtype() == DType::Bf16
            && hc == 4
            && dim.is_multiple_of(1024)
            && a.residual.dtype() == DType::Bf16
            && a.weights.dtype() == DType::F32
            && a.out.dtype() == DType::Bf16
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_post_bf16_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.f),
                Arg::Read(a.residual),
                Arg::Read(a.weights),
                Arg::Write(a.out),
                Arg::from(dim),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, dim / 1024, 1],
                },
                &mut args,
            );
        }

        if sm100
            && a.f.dtype() == DType::F32
            && hc == 4
            && dim.is_multiple_of(1024)
            && a.residual.dtype() == DType::Bf16
            && a.weights.dtype() == DType::F32
            && a.out.dtype() == DType::Bf16
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_post_from_f32_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.f),
                Arg::Read(a.residual),
                Arg::Read(a.weights),
                Arg::Write(a.out),
                Arg::from(dim),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, dim / 1024, 1],
                },
                &mut args,
            );
        }

        let cast_f = if a.f.dtype() != a.out.dtype() {
            Some(a.f.to_dtype(a.out.dtype())?)
        } else {
            None
        };
        let f_in = cast_f.as_ref().unwrap_or(a.f);

        launch(
            "hc_post",
            vec![
                Param::Read("f_ptr", f_in),
                Param::Read("residual_ptr", a.residual),
                Param::Read("weights_ptr", a.weights),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// Fused `hc_post(BF16) + hc_reduce + rms_norm + quantize` for `hc = 4`, `dim = 5120`.
    HcPostReduceNormQuant, HcPostReduceNormQuantArgs = "hc_post_reduce_norm_quant" {
        f: read,
        residual: read,
        weights: read,
        gamma: read,
        eps: float,
        h_out: write,
        x_out: write,
        codes: write,
        scales: write,
    }
}

operator! {
    /// Fused `add_bf16_f32 + hc_post(BF16) + hc_reduce + rms_norm + quantize` for `hc = 4`,
    /// `dim = 5120`: sums FP32 `add_f32` into BF16 `f` with a single BF16 rounding before
    /// `hc_post` (DEP routed BF16 + shared FP32 without a standalone `add_bf16_f32` launch).
    HcPostAddReduceNormQuant, HcPostAddReduceNormQuantArgs = "hc_post_add_reduce_norm_quant" {
        f: read,
        add_f32: read,
        residual: read,
        weights: read,
        gamma: read,
        eps: float,
        h_out: write,
        x_out: write,
        codes: write,
        scales: write,
    }
}

/// Selects the 1-wave Blackwell `hc_post_reduce_norm_quant*` kernel and optional cluster size:
/// - `tokens <= sms`: `Cluster=4` (160 thr/CTA, 6 CTAs/SM -> up to `4*sms <= 6*sms` CTAs).
/// - `tokens * 2 <= 3 * sms`: `Cluster=2` (320 thr/CTA, 3 CTAs/SM -> up to `3*sms` CTAs = 1 wave).
/// - `tokens <= 3 * sms`: contiguous zero-hole 2-pass `hc_post_reduce_norm_quant_sm100`
///   (320 thr/CTA, 3 CTAs/SM -> up to `3*sms` = 444 tokens on GB200 in 1 wave).
/// - `tokens > 3 * sms`: 1-CTA/token streaming kernel (160 thr/CTA, 6 CTAs/SM -> 1 wave up to
///   `6 * sms` tokens without 2-wave cluster gang-scheduling stalls).
pub(crate) fn hc_post_reduce_norm_quant_tier(
    tokens: usize,
    sms: usize,
) -> (&'static str, Option<usize>) {
    if tokens <= sms {
        ("hc_post_reduce_norm_quant_cluster_sm100", Some(4))
    } else if tokens * 2 <= 3 * sms {
        ("hc_post_reduce_norm_quant_cluster_sm100", Some(2))
    } else if tokens <= 3 * sms {
        ("hc_post_reduce_norm_quant_sm100", None)
    } else {
        ("hc_post_reduce_norm_quant_stream_sm100", None)
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_hc_post_reduce_norm_quant(
    f: &Tensor,
    add_f32: Option<&Tensor>,
    residual: &Tensor,
    weights: &Tensor,
    gamma: &Tensor,
    eps: f32,
    h_out: &mut Tensor,
    x_out: &mut Tensor,
    codes: &mut Tensor,
    scales: &mut Tensor,
) -> Result<()> {
    let tokens = f.len();
    let width = f.width();
    if tokens == 0 {
        return Ok(());
    }
    let has_add = add_f32.is_some();
    let skip_x_out = x_out.shape().len() == 1 && x_out.len() == 1;
    let swizzle_scales = scales.shape().len() == 1;
    if swizzle_scales {
        let expected = tokens
            .next_multiple_of(128)
            .saturating_mul((width / 32).next_multiple_of(4));
        if scales.len() != expected || scales.dtype() != DType::E8m0 {
            return Err(Error::new(format!(
                "hc_post_reduce_norm_quant: 1D swizzled scales shape {:?} ({:?}), expected [{expected}] E8M0",
                scales.shape(),
                scales.dtype()
            )));
        }
    }
    let sms = device_sms()?;
    let (kernel, cluster) = hc_post_reduce_norm_quant_tier(tokens, sms);
    let mut fields = vec![
        ("kernel", Value::Text(kernel)),
        ("swizzle_scales", Value::Bool(swizzle_scales)),
        ("skip_x_out", Value::Bool(skip_x_out)),
        ("add_f32", Value::Bool(has_add)),
        ("mega_stage", Value::Bool(false)),
    ];
    if let Some(c) = cluster {
        fields.push(("cluster", Value::from(c)));
    }
    let module = compute::module(HC_ROPE_QUANT_SM100, &fields)?;
    let mut args = Vec::with_capacity(if has_add { 10 } else { 9 });
    args.push(Arg::Read(f));
    if let Some(add) = add_f32 {
        args.push(Arg::Read(add));
    }
    args.extend([
        Arg::Read(residual),
        Arg::Read(weights),
        Arg::Read(gamma),
        Arg::Write(h_out),
        Arg::Write(x_out),
        Arg::Write(codes),
        Arg::Write(scales),
        Arg::from(eps),
    ]);
    let grid = Grid::linear(tokens * cluster.unwrap_or(1));
    compute::launch(&module, grid, &mut args)
}

/// Hyper-connection mix weights passed to `hc_post_reduce_norm_*` without copying split buffers.
pub(crate) enum HcWeights<'a> {
    Packed(&'a Tensor),
    Split {
        pre: &'a Tensor,
        post: &'a Tensor,
        comb: &'a Tensor,
    },
}

/// Fused final-boundary `hc_post + hc_reduce + rms_norm` (and optional MXFP8 quant) that elides
/// the dead `[tokens, 4, 5120]` `h_out` write and reads split `(pre, post, comb)` weights directly.
pub(crate) struct HcFinalNormArgs<'a> {
    pub f: &'a Tensor,
    pub residual: &'a Tensor,
    pub weights: HcWeights<'a>,
    pub gamma: &'a Tensor,
    pub eps: f32,
    pub x_out: &'a mut Tensor,
    pub quant: Option<(&'a mut Tensor, &'a mut Tensor)>,
}

/// Launches `hc_post_reduce_norm_quant_{cluster,sm100,stream}` with `skip_h_out = true` for final
/// backbone or drafter boundaries (`hc == 4, dim == 5120`, zero `_copy_strided` and zero dead
/// `h_out` traffic).
pub(crate) fn launch_hc_post_reduce_norm_final(a: HcFinalNormArgs<'_>) -> Result<()> {
    let tokens = a.f.len();
    let width = a.f.width();
    if tokens == 0 {
        return Ok(());
    }
    let skip_x_out = a.x_out.shape().len() == 1 && a.x_out.len() == 1;
    let skip_quant = a.quant.is_none();
    let split_weights = matches!(a.weights, HcWeights::Split { .. });
    let swizzle_scales = a
        .quant
        .as_ref()
        .is_some_and(|(_, scales)| scales.shape().len() == 1);
    if let Some((_, ref scales)) = a.quant
        && swizzle_scales
    {
        let expected = tokens
            .next_multiple_of(128)
            .saturating_mul((width / 32).next_multiple_of(4));
        if scales.len() != expected || scales.dtype() != DType::E8m0 {
            return Err(Error::new(format!(
                "hc_post_reduce_norm_final: 1D swizzled scales shape {:?} ({:?}), expected [{expected}] E8M0",
                scales.shape(),
                scales.dtype()
            )));
        }
    }
    let sms = device_sms()?;
    let (kernel, cluster) = hc_post_reduce_norm_quant_tier(tokens, sms);
    let mut fields = vec![
        ("kernel", Value::Text(kernel)),
        ("swizzle_scales", Value::Bool(swizzle_scales)),
        ("skip_x_out", Value::Bool(skip_x_out)),
        ("skip_h_out", Value::Bool(true)),
        ("skip_quant", Value::Bool(skip_quant)),
        ("split_weights", Value::Bool(split_weights)),
        ("add_f32", Value::Bool(false)),
        ("mega_stage", Value::Bool(false)),
    ];
    if let Some(c) = cluster {
        fields.push(("cluster", Value::from(c)));
    }
    let module = compute::module(HC_ROPE_QUANT_SM100, &fields)?;
    let mut args = vec![Arg::Read(a.f), Arg::Read(a.residual)];
    match a.weights {
        HcWeights::Packed(w) => args.push(Arg::Read(w)),
        HcWeights::Split { pre, post, comb } => {
            args.extend([Arg::Read(pre), Arg::Read(post), Arg::Read(comb)]);
        }
    }
    args.extend([Arg::Read(a.gamma), Arg::Write(a.x_out)]);
    if let Some((codes, scales)) = a.quant {
        args.extend([Arg::Write(codes), Arg::Write(scales)]);
    }
    args.push(Arg::from(a.eps));
    let grid = Grid::linear(tokens * cluster.unwrap_or(1));
    compute::launch(&module, grid, &mut args)
}

/// Fused `hc_post + hc_reduce + rms_norm + quantize` writing quantized MXFP8 activations, row-major
/// UE8M0 scales, and UTCCP-swizzled `shared_l1_sf` directly into DeepGEMM MegaMoE's symmetric
/// `sym.unicast` buffer with `live` padding-row masking (eliminating temporary `codes`/`scales`
/// tensors and `mega_moe_stage_inputs` activation copies).
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_hc_post_reduce_norm_stage_mega(
    f: &Tensor,
    residual: &Tensor,
    weights: &Tensor,
    gamma: &Tensor,
    eps: f32,
    h_out: &mut Tensor,
    x_out: &mut Tensor,
    sym: &mut collective::Symmetric,
    live: Option<&Tensor>,
    offsets: MegaMoeInputOffsets,
) -> Result<()> {
    let tokens = f.len();
    if tokens == 0 {
        return Ok(());
    }
    let sms = device_sms()?;
    let (kernel, cluster) = hc_post_reduce_norm_quant_tier(tokens, sms);
    let mut fields = vec![
        ("kernel", Value::Text(kernel)),
        ("swizzle_scales", Value::Bool(false)),
        ("skip_x_out", Value::Bool(false)),
        ("add_f32", Value::Bool(false)),
        ("mega_stage", Value::Bool(true)),
    ];
    if let Some(c) = cluster {
        fields.push(("cluster", Value::from(c)));
    }
    let module = compute::module(HC_ROPE_QUANT_SM100, &fields)?;
    let live_arg = match live {
        Some(t) => Arg::Read(t),
        None => Arg::from(0usize),
    };
    let mut args = vec![
        Arg::Read(f),
        Arg::Read(residual),
        Arg::Read(weights),
        Arg::Read(gamma),
        Arg::Write(h_out),
        Arg::Write(x_out),
        Arg::Write(&mut sym.unicast),
        live_arg,
        Arg::from(offsets.input_token_bytes),
        Arg::from(offsets.input_sf_bytes),
        Arg::from(offsets.shared_l1_sf_bytes),
        Arg::from(offsets.shared_sf_tokens),
        Arg::from(offsets.block_m),
        Arg::from(offsets.sf_block_m),
        Arg::from(eps),
    ];
    let grid = Grid::linear(tokens * cluster.unwrap_or(1));
    collective::launch(Axis::Experts, &module, grid, &mut args)
}

struct HcPostReduceNormQuantKernel;

impl Kernel<HcPostReduceNormQuant> for HcPostReduceNormQuantKernel {
    fn launch(&self, a: HcPostReduceNormQuantArgs<'_>) -> Result<()> {
        launch_hc_post_reduce_norm_quant(
            a.f, None, a.residual, a.weights, a.gamma, a.eps, a.h_out, a.x_out, a.codes, a.scales,
        )
    }
}

struct HcPostAddReduceNormQuantKernel;

impl Kernel<HcPostAddReduceNormQuant> for HcPostAddReduceNormQuantKernel {
    fn launch(&self, a: HcPostAddReduceNormQuantArgs<'_>) -> Result<()> {
        launch_hc_post_reduce_norm_quant(
            a.f,
            Some(a.add_f32),
            a.residual,
            a.weights,
            a.gamma,
            a.eps,
            a.h_out,
            a.x_out,
            a.codes,
            a.scales,
        )
    }
}

operator! {
    /// `out[t, i] = table[ids[t]]` for each of `out`'s streams: the embedding rows written
    /// straight into the hyper-connection streams, a zero row for an id outside the table.
    HcEmbed, HcEmbedArgs = "hc_embed" { ids: read, table: read, out: write }
}

struct HcEmbedKernel;

impl Kernel<HcEmbed> for HcEmbedKernel {
    fn launch(&self, a: HcEmbedArgs<'_>) -> Result<()> {
        let (tokens, rows, dim) = (a.ids.len(), a.table.len(), a.table.width());
        let hc = a.out.shape().get(1).copied().unwrap_or(1);
        if tokens == 0 {
            return Ok(());
        }

        if capability_at_least(10, 0)?
            && hc == 4
            && dim.is_multiple_of(8)
            && a.ids.dtype() == DType::U32
            && a.table.dtype() == DType::Bf16
            && a.out.dtype() == DType::Bf16
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_embed_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.ids),
                Arg::Read(a.table),
                Arg::Write(a.out),
                Arg::from(dim),
                Arg::from(rows),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, dim.div_ceil(2048), 1],
                },
                &mut args,
            );
        }

        launch(
            "hc_embed",
            vec![
                Param::Read("ids_ptr", a.ids),
                Param::Read("table_ptr", a.table),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
                Param::Int("rows", rows),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// Fused NVSwitch Multimem `AllReduce(BF16 [rows, 5120]) + hc_post(hc=4) + hc_reduce +
    /// rms_norm + MXFP8 quant` (`op = 0`): zero-barrier 3-ring Lamport for small payloads and
    /// single-launch fused 2-shot up to 24 MiB (`<= 2457` rows). A bound `routes` `[rows · top,
    /// 5120]` FP32 is added to FP32 `f` in route order before the rounding ([`routed_args`]).
    AllReduceHcPostReduceNormQuant, AllReduceHcPostReduceNormQuantArgs = "all_reduce_hc_post_reduce_norm_quant" {
        axis: integer,
        f: read,
        routes: bound,
        top: integer,
        residual: read,
        weights: read,
        gamma: read,
        eps: float,
        published: integer,
        h_out: write,
        x_out: write,
        codes: write,
        scales: write,
    }
}

struct AllReduceHcPostReduceNormQuantKernel;

impl Kernel<AllReduceHcPostReduceNormQuant> for AllReduceHcPostReduceNormQuantKernel {
    fn launch(&self, a: AllReduceHcPostReduceNormQuantArgs<'_>) -> Result<()> {
        let tokens = a.f.len();
        let width = a.f.width();
        if tokens == 0 {
            return Ok(());
        }
        let axis = Axis::of(a.axis as u32).ok_or_else(|| {
            Error::new(format!(
                "all_reduce_hc_post_reduce_norm_quant: unknown axis {}",
                a.axis
            ))
        })?;
        let f_is_f32 = a.f.dtype() == DType::F32;
        let skip_x_out = a.x_out.shape().len() == 1 && a.x_out.len() == 1;
        let swizzle_scales = a.scales.shape().len() == 1;
        if swizzle_scales {
            let expected = tokens
                .next_multiple_of(128)
                .saturating_mul((width / 32).next_multiple_of(4));
            if a.scales.len() != expected || a.scales.dtype() != DType::E8m0 {
                return Err(Error::new(format!(
                    "all_reduce_hc_post_reduce_norm_quant: 1D swizzled scales shape {:?} ({:?}), expected [{expected}] E8M0",
                    a.scales.shape(),
                    a.scales.dtype()
                )));
            }
        }
        let shape_ok = capability_at_least(10, 0)?
            && width == 5120
            && matches!(a.f.dtype(), DType::Bf16 | DType::F32)
            && a.residual.dtype() == DType::Bf16
            && a.weights.dtype() == DType::F32
            && a.gamma.dtype() == DType::Bf16
            && a.h_out.dtype() == DType::Bf16
            && a.x_out.dtype() == DType::Bf16
            && a.codes.dtype() == DType::Fp8
            && a.scales.dtype() == DType::E8m0;

        let routed = routed_args("all_reduce_hc_post_reduce_norm_quant", a.f, a.routes, a.top)?;
        let buffers = LamportBuffers::reserve(axis)?;
        if shape_ok && let Some(mut buffers) = buffers {
            let module = compute::module(HC_ALLREDUCE_LAMPORT_SM100, &[])?;
            let mut op_word = 0usize;
            if swizzle_scales {
                op_word |= LAMPORT_FLAG_SWIZZLE_SCALES;
            }
            if f_is_f32 {
                op_word |= LAMPORT_FLAG_INPUT_F32;
            }
            if a.published != 0 {
                op_word |= LAMPORT_FLAG_SKIP_PUBLISH;
            }
            let x_out_arg = if skip_x_out {
                Arg::from(0usize)
            } else {
                Arg::Write(a.x_out)
            };
            let mut args = vec![
                Arg::Read(a.f),
                Arg::Read(a.residual),
                Arg::Read(a.weights),
                Arg::Read(a.gamma),
                Arg::Write(a.h_out),
                x_out_arg,
                Arg::Write(a.codes),
                Arg::Write(a.scales),
            ];
            args.extend(buffers.args());
            args.extend([
                Arg::from(tokens),
                Arg::from(0usize),
                Arg::from(a.eps),
                Arg::from(op_word),
            ]);
            args.extend(routed);
            return collective::launch(axis, &module, Grid::linear(1), &mut args);
        }

        if a.routes.is_bound() {
            return Err(unfused_routes("all_reduce_hc_post_reduce_norm_quant"));
        }
        if a.published != 0 {
            return Err(Error::new(
                "all_reduce_hc_post_reduce_norm_quant: `f` was stored into the Lamport data ring, \
                 which only the fused collective consumes, and this batch cannot take it",
            ));
        }

        let mut reduced = if f_is_f32 {
            a.f.to_dtype(DType::Bf16)?
        } else {
            // Fresh storage: the all-reduce below writes in place, and `f` is a read operand.
            a.f.duplicate()?
        };
        call::<AllReduce>(AllReduceArgs {
            axis: a.axis,
            x: &mut reduced,
        })?;
        HcPostReduceNormQuantKernel.launch(HcPostReduceNormQuantArgs {
            f: &reduced,
            residual: a.residual,
            weights: a.weights,
            gamma: a.gamma,
            eps: a.eps,
            h_out: a.h_out,
            x_out: a.x_out,
            codes: a.codes,
            scales: a.scales,
        })
    }
}

operator! {
    /// Fused NVSwitch Multimem `AllReduce(BF16/F32 [rows, 5120]) + hc_post(hc=4) + hc_reduce +
    /// rms_norm` skipping dead `h_out` writes (`op = 3`; target final block and DSpark final block).
    /// A bound `routes` is added to FP32 `f` as in [`AllReduceHcPostReduceNormQuant`].
    AllReduceHcPostReduceNorm, AllReduceHcPostReduceNormArgs = "all_reduce_hc_post_reduce_norm" {
        axis: integer,
        f: read,
        routes: bound,
        top: integer,
        residual: read,
        weights: read,
        gamma: read,
        eps: float,
        x_out: write,
    }
}

struct AllReduceHcPostReduceNormKernel;

impl Kernel<AllReduceHcPostReduceNorm> for AllReduceHcPostReduceNormKernel {
    fn launch(&self, a: AllReduceHcPostReduceNormArgs<'_>) -> Result<()> {
        let tokens = a.f.len();
        let width = a.f.width();
        if tokens == 0 {
            return Ok(());
        }
        let axis = Axis::of(a.axis as u32).ok_or_else(|| {
            Error::new(format!(
                "all_reduce_hc_post_reduce_norm: unknown axis {}",
                a.axis
            ))
        })?;
        let f_is_f32 = a.f.dtype() == DType::F32;
        let shape_ok = capability_at_least(10, 0)?
            && width == 5120
            && matches!(a.f.dtype(), DType::Bf16 | DType::F32)
            && a.residual.dtype() == DType::Bf16
            && a.weights.dtype() == DType::F32
            && a.gamma.dtype() == DType::Bf16
            && a.x_out.dtype() == DType::Bf16;

        let routed = routed_args("all_reduce_hc_post_reduce_norm", a.f, a.routes, a.top)?;
        let buffers = LamportBuffers::reserve(axis)?;
        if shape_ok && let Some(mut buffers) = buffers {
            let module = compute::module(HC_ALLREDUCE_LAMPORT_SM100, &[])?;
            let op_word = 3usize | if f_is_f32 { LAMPORT_FLAG_INPUT_F32 } else { 0 };
            let mut args = vec![
                Arg::Read(a.f),
                Arg::Read(a.residual),
                Arg::Read(a.weights),
                Arg::Read(a.gamma),
                Arg::from(0usize),
                Arg::Write(a.x_out),
                Arg::from(0usize),
                Arg::from(0usize),
            ];
            args.extend(buffers.args());
            args.extend([
                Arg::from(tokens),
                Arg::from(0usize),
                Arg::from(a.eps),
                Arg::from(op_word),
            ]);
            args.extend(routed);
            return collective::launch(axis, &module, Grid::linear(1), &mut args);
        }

        if a.routes.is_bound() {
            return Err(unfused_routes("all_reduce_hc_post_reduce_norm"));
        }
        let mut reduced = if f_is_f32 {
            a.f.to_dtype(DType::Bf16)?
        } else {
            // Fresh storage: the all-reduce below writes in place, and `f` is a read operand.
            a.f.duplicate()?
        };
        call::<AllReduce>(AllReduceArgs {
            axis: a.axis,
            x: &mut reduced,
        })?;
        let mut h_out = a.residual.like();
        HcPostKernel.launch(HcPostArgs {
            f: &reduced,
            residual: a.residual,
            weights: a.weights,
            out: &mut h_out,
        })?;
        let mut collapsed = Tensor::temporary(&[tokens, width], a.residual.dtype());
        HcReduceKernel.launch(HcReduceArgs {
            weights: a.weights,
            x: &h_out,
            first: 0,
            out: &mut collapsed,
        })?;
        call::<RmsNormOp>(RmsNormArgs {
            x: &collapsed,
            weight: a.gamma,
            eps: a.eps,
            centred: false,
            out: a.x_out,
        })
    }
}

operator! {
    /// Fused NVSwitch Multimem `AllReduce(BF16/F32 [rows, 5120]) + hc_post(hc=4)` (`op = 4`;
    /// blocks immediately preceding an Engram layer). A bound `routes` is added to FP32 `f` as in
    /// [`AllReduceHcPostReduceNormQuant`].
    AllReduceHcPost, AllReduceHcPostArgs = "all_reduce_hc_post" {
        axis: integer,
        f: read,
        routes: bound,
        top: integer,
        residual: read,
        weights: read,
        h_out: write,
    }
}

struct AllReduceHcPostKernel;

impl Kernel<AllReduceHcPost> for AllReduceHcPostKernel {
    fn launch(&self, a: AllReduceHcPostArgs<'_>) -> Result<()> {
        let tokens = a.f.len();
        let width = a.f.width();
        if tokens == 0 {
            return Ok(());
        }
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("all_reduce_hc_post: unknown axis {}", a.axis)))?;
        let f_is_f32 = a.f.dtype() == DType::F32;
        let shape_ok = capability_at_least(10, 0)?
            && width == 5120
            && matches!(a.f.dtype(), DType::Bf16 | DType::F32)
            && a.residual.dtype() == DType::Bf16
            && a.weights.dtype() == DType::F32
            && a.h_out.dtype() == DType::Bf16;

        let routed = routed_args("all_reduce_hc_post", a.f, a.routes, a.top)?;
        let buffers = LamportBuffers::reserve(axis)?;
        if shape_ok && let Some(mut buffers) = buffers {
            let module = compute::module(HC_ALLREDUCE_LAMPORT_SM100, &[])?;
            let op_word = 4usize | if f_is_f32 { LAMPORT_FLAG_INPUT_F32 } else { 0 };
            let mut args = vec![
                Arg::Read(a.f),
                Arg::Read(a.residual),
                Arg::Read(a.weights),
                Arg::from(0usize),
                Arg::Write(a.h_out),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::from(0usize),
            ];
            args.extend(buffers.args());
            args.extend([
                Arg::from(tokens),
                Arg::from(0usize),
                Arg::from(0.0f32),
                Arg::from(op_word),
            ]);
            args.extend(routed);
            return collective::launch(axis, &module, Grid::linear(1), &mut args);
        }

        if a.routes.is_bound() {
            return Err(unfused_routes("all_reduce_hc_post"));
        }
        let mut reduced = if f_is_f32 {
            a.f.to_dtype(DType::Bf16)?
        } else {
            // Fresh storage: the all-reduce below writes in place, and `f` is a read operand.
            a.f.duplicate()?
        };
        call::<AllReduce>(AllReduceArgs {
            axis: a.axis,
            x: &mut reduced,
        })?;
        HcPostKernel.launch(HcPostArgs {
            f: &reduced,
            residual: a.residual,
            weights: a.weights,
            out: a.h_out,
        })
    }
}

operator! {
    /// Standalone in-place zero-barrier 3-ring NVSwitch Multimem Lamport BF16 `AllReduce` (`op = 1`),
    /// falling back to `layers::ops::AllReduce` when peer NVLink RX exceeds the 1-shot threshold.
    LamportAllReduce, LamportAllReduceArgs = "lamport_all_reduce" {
        axis: integer,
        x: write,
    }
}

struct LamportAllReduceKernel;

impl Kernel<LamportAllReduce> for LamportAllReduceKernel {
    fn launch(&self, a: LamportAllReduceArgs<'_>) -> Result<()> {
        let count: usize = a.x.shape().iter().product();
        if count == 0 {
            return Ok(());
        }
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("lamport_all_reduce: unknown axis {}", a.axis)))?;
        let bytes = count.saturating_mul(2);
        let shape_ok =
            capability_at_least(10, 0)? && a.x.dtype() == DType::Bf16 && count.is_multiple_of(8);

        let buffers = LamportBuffers::reserve(axis)?;
        if shape_ok
            && let Some(mut buffers) =
                buffers.filter(|b| bytes.saturating_mul(b.ranks()) <= LAMPORT_DATA_SLOT_BYTES)
        {
            let module = compute::module(HC_ALLREDUCE_LAMPORT_SM100, &[])?;
            let mut args = vec![
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::Write(a.x),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::from(0usize),
            ];
            args.extend(buffers.args());
            args.extend([
                Arg::from(count),
                Arg::from(0usize),
                Arg::from(0.0f32),
                Arg::from(1usize),
                // No routed rows (`routes`, `top`).
                Arg::from(0usize),
                Arg::from(0usize),
            ]);
            return collective::launch(axis, &module, Grid::linear(1), &mut args);
        }

        call::<AllReduce>(AllReduceArgs {
            axis: a.axis,
            x: a.x,
        })
    }
}

operator! {
    /// Distributed greedy argmax reduction over rank-local `[rows, 2]` I32 `(f32_bits, global_idx)`
    /// via a dedicated zero-barrier 3-ring NVSwitch Multimem Lamport ring (`op = 2`), falling back
    /// to `collective::all_gather` + `DsparkReduceArgmax`.
    LamportReduceArgmax, LamportReduceArgmaxArgs = "lamport_reduce_argmax" {
        axis: integer,
        local_best: read,
        ranks: integer,
        vocab: integer,
        out_tok: write,
    }
}

struct LamportReduceArgmaxKernel;

impl Kernel<LamportReduceArgmax> for LamportReduceArgmaxKernel {
    fn launch(&self, a: LamportReduceArgmaxArgs<'_>) -> Result<()> {
        let rows = a.out_tok.len();
        if rows == 0 {
            return Ok(());
        }
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("lamport_reduce_argmax: unknown axis {}", a.axis)))?;
        let shape_ok = capability_at_least(10, 0)?
            && a.local_best.dtype() == DType::I32
            && a.out_tok.dtype() == DType::U32;

        let buffers = LamportBuffers::reserve(axis)?;
        if shape_ok
            && let Some(mut buffers) = buffers.filter(|b| {
                rows.saturating_mul(16).saturating_mul(b.ranks()) <= LAMPORT_ARGMAX_SLOT_BYTES
            })
        {
            let module = compute::module(HC_ALLREDUCE_LAMPORT_SM100, &[])?;
            let mut args = vec![
                Arg::Read(a.local_best),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::Write(a.out_tok),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::from(0usize),
            ];
            args.extend(buffers.args());
            args.extend([
                Arg::from(rows),
                Arg::from(a.vocab),
                Arg::from(0.0f32),
                Arg::from(2usize),
                // No routed rows (`routes`, `top`).
                Arg::from(0usize),
                Arg::from(0usize),
            ]);
            return collective::launch(axis, &module, Grid::linear(1), &mut args);
        }

        if a.ranks <= 1 {
            call::<DsparkReduceArgmax>(DsparkReduceArgmaxArgs {
                all_best: a.local_best,
                out_tok: a.out_tok,
                ranks: 1,
                vocab: a.vocab,
            })
        } else {
            let mut all_best = Tensor::temporary(&[rows, 2 * a.ranks], DType::I32);
            collective::all_gather(axis, a.local_best, &mut all_best)?;
            call::<DsparkReduceArgmax>(DsparkReduceArgmaxArgs {
                all_best: &all_best,
                out_tok: a.out_tok,
                ranks: a.ranks,
                vocab: a.vocab,
            })
        }
    }
}

operator! {
    /// Zero-barrier 3-ring NVSwitch Multimem Lamport `AllGather` for `I32` index tensors (`op = 5`,
    /// sharing the 3 x 8 MiB data ring; valid indices `>= -1` never collide with
    /// sentinel `0x80008000`), falling back to `collective::all_gather` when out of range.
    LamportAllGatherI32, LamportAllGatherI32Args = "lamport_all_gather_i32" {
        axis: integer,
        local: read,
        out: write,
    }
}

struct LamportAllGatherI32Kernel;

impl Kernel<LamportAllGatherI32> for LamportAllGatherI32Kernel {
    fn launch(&self, a: LamportAllGatherI32Args<'_>) -> Result<()> {
        let local_elems: usize = a.local.shape().iter().product();
        if local_elems == 0 {
            return Ok(());
        }
        let axis = Axis::of(a.axis as u32).ok_or_else(|| {
            Error::new(format!("lamport_all_gather_i32: unknown axis {}", a.axis))
        })?;
        let out_elems: usize = a.out.shape().iter().product();
        let shard_bytes = local_elems.saturating_mul(4);
        let shape_ok = capability_at_least(10, 0)?
            && a.local.dtype() == DType::I32
            && a.out.dtype() == DType::I32
            && local_elems.is_multiple_of(4);

        let buffers = LamportBuffers::reserve(axis)?;
        if shape_ok
            && let Some(mut buffers) = buffers.filter(|b| {
                out_elems == local_elems.saturating_mul(b.ranks())
                    && shard_bytes.saturating_mul(b.ranks()) <= LAMPORT_DATA_IN_BYTES
            })
        {
            let module = compute::module(HC_ALLREDUCE_LAMPORT_SM100, &[])?;
            let mut args = vec![
                Arg::Read(a.local),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::Write(a.out),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::from(0usize),
            ];
            args.extend(buffers.args());
            args.extend([
                Arg::from(local_elems),
                Arg::from(0usize),
                Arg::from(0.0f32),
                Arg::from(5usize),
                // No routed rows (`routes`, `top`).
                Arg::from(0usize),
                Arg::from(0usize),
            ]);
            return collective::launch(axis, &module, Grid::linear(1), &mut args);
        }

        collective::all_gather(axis, a.local, a.out)
    }
}

/// Whether `tokens` rows of width `width` BF16 can take the fused NVSwitch Multimem HC collective
/// path (`op = 0, 3, 4`: 0-barrier 3-ring Lamport for small payloads, and fused 2-shot
/// automatically chunked on 128-row swizzle boundaries over the 24 MiB window for large prefills)
/// on `axis`.
pub(crate) fn lamport_hc_fits(axis: Axis, tokens: usize, width: usize) -> Result<bool> {
    if tokens == 0 || width != 5120 || !capability_at_least(10, 0)? {
        return Ok(false);
    }
    Ok(LamportBuffers::reserve(axis)?.is_some())
}

/// Whether `rows` rows of `wo_b` (`width = LAMPORT_ROW_WIDTH`) fit inside one per-rank Lamport
/// input lane and a 1-shot Lamport cluster tier (`ClusterY in {10, 5, 4, 2}`) on a device with
/// `sms` multiprocessors so `hc_allreduce_lamport_sm100` can consume pre-published ring data
/// (`skip_publish = true`).
pub(crate) fn lamport_publish_rows_fit(rows: usize, ranks: usize, sms: usize) -> bool {
    if rows == 0 || !matches!(ranks, 2 | 4 | 8) {
        return false;
    }
    let ll_max_rows = (LAMPORT_DATA_IN_BYTES / ranks) / (LAMPORT_ROW_WIDTH * 2);
    if rows > ll_max_rows {
        return false;
    }
    let limit = sms.min(LAMPORT_ARRIVAL_STRIDE);
    rows * 2 <= limit
}

pub(crate) fn lamport_publish_fits(axis: Axis, rows: usize) -> Result<bool> {
    if rows == 0 || !capability_at_least(10, 0)? {
        return Ok(false);
    }
    let Some(buffers) = LamportBuffers::reserve(axis)? else {
        return Ok(false);
    };
    let ranks = buffers.rings.ranks as usize;
    Ok(lamport_publish_rows_fit(rows, ranks, device_sms()?))
}

pub(super) fn register() {
    register::kernel::<HcMix>("", HcMixKernel);
    register::kernel::<HcReduce>("", HcReduceKernel);
    register::kernel::<HcReduceNormQuant>("", HcReduceNormQuantKernel);
    register::kernel::<HcPostReduceNormQuant>("", HcPostReduceNormQuantKernel);
    register::kernel::<HcPostAddReduceNormQuant>("", HcPostAddReduceNormQuantKernel);
    register::kernel::<AllReduceHcPostReduceNormQuant>("", AllReduceHcPostReduceNormQuantKernel);
    register::kernel::<AllReduceHcPostReduceNorm>("", AllReduceHcPostReduceNormKernel);
    register::kernel::<AllReduceHcPost>("", AllReduceHcPostKernel);
    register::kernel::<LamportAllReduce>("", LamportAllReduceKernel);
    register::kernel::<LamportReduceArgmax>("", LamportReduceArgmaxKernel);
    register::kernel::<LamportAllGatherI32>("", LamportAllGatherI32Kernel);
    register::kernel::<HcPost>("", HcPostKernel);
    register::kernel::<HcEmbed>("", HcEmbedKernel);
}

/// The width split of the overlapped spread: the runs its mix splits the width into, and the
/// channels of one run. Token tiling (`BT = 4, 8, 16`) matches `hc_spread_overlap_sm100.cu` so
/// auxiliary-stream grids stay compact (`<= sms / 2` CTAs) without starving main-stream GEMMs.
pub(crate) fn narrow_spread_split(tokens: usize, width: usize) -> Result<(usize, usize)> {
    let sms = device_sms()?;
    let block_tokens = if tokens <= 4 {
        4usize
    } else if tokens <= 8 {
        8usize
    } else {
        16usize
    };
    let tiles = tokens.div_ceil(block_tokens).max(1);
    let target_runs = ((sms / 2) / tiles).clamp(1, (width / 128).max(1));
    let chunk = width.div_ceil(target_runs).div_ceil(128) * 128;
    Ok((width.div_ceil(chunk), chunk))
}

/// Maximum tokens served by the auxiliary-stream hyper-connection spread (`hc_mix_bt16_sm100`
/// and `hc_mix_weights_warp_sm100`): covers decode and `K=5` speculative verify batches up to
/// `c=256+` DEP4 (`512` tokens = 32 token tiles of 16 -> `<= 64` CTAs `<= sms / 2`, keeping exact
/// FP32 precision and finishing behind Attention/MegaMoE without main-stream cliffs).
pub(crate) const SPREAD_OVERLAP_MAX_TOKENS: usize = 512;

/// Whether `tokens` rows of `x` take the non-TMEM auxiliary-stream spread: Blackwell, four
/// hyper-connection streams (24 mixes), a hidden width of whole 128-channel runs, and at most
/// [`SPREAD_OVERLAP_MAX_TOKENS`] tokens.
pub(crate) fn spread_is_overlapped(
    tokens: usize,
    width: usize,
    mixes: usize,
    x: &Tensor,
    weight: &Tensor,
) -> Result<bool> {
    if tokens == 0 || tokens > SPREAD_OVERLAP_MAX_TOKENS {
        return Ok(false);
    }
    let hc = HyperStreams::from_sinkhorn_mixes(mixes);
    Ok(capability_at_least(10, 0)?
        && hc == 4
        && mixes == 24
        && width.is_multiple_of(128)
        && x.dtype() == DType::Bf16
        && weight.dtype() == DType::F32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc_mix_sm100_split_stays_single_wave_across_prefill_shapes() {
        for sms in [64usize, 148, 192] {
            for tokens in [512usize, 1024, 2048, 4096, 8192] {
                let (tiles, chunk, runs) = select_hc_mix_sm100_split(tokens, 20480, sms);
                assert_eq!(tiles, tokens.div_ceil(128));
                assert!(chunk.is_multiple_of(128));
                assert!(runs * chunk >= 20480);
                assert!(
                    tiles * runs <= 2 * sms,
                    "sms={sms} tokens={tokens}: {tiles} * {runs} > {}",
                    2 * sms
                );
            }
        }
        // At 148 SMs and 4096 tokens: 32 tiles x 9 runs = 288 CTAs <= 296 (97.3% single-wave fill).
        assert_eq!(select_hc_mix_sm100_split(4096, 20480, 148), (32, 2304, 9));
    }
}
