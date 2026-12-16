//! Blackwell `sm_100a` non-TMEM PDL MoE router (`gate` BF16->FP32 GEMV/MMA + fused
//! `route_align` / split `route` + deterministic bitmask `align`), on the forward's stream or
//! started beside it ([`start_router`]) concurrently with `SharedUpSwigluQuant`.

use hlse::compute::{self, Arg, Grid, Source, Started, collective};
use hlse::kernel::{Kernel, Op, listed};
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};

use super::{
    Grouping, MEGA_MOE_MAX_TOKENS, MegaMoeInputOffsets, ROUTER_COUNTERS, ROUTER_PARTIALS,
    ROUTER_RECORD_TOKENS, supports_tcgen05_sm10x,
};

/// Strongly-typed phase selector for [`RouterOverlap`] matching the native dispatch table in
/// `router_overlap_sm100.cu`.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterPhase {
    /// Side-stream `gate + route + align` overlapped beside `SharedUpSwigluQuant`.
    OverlapGateRouteAlign = 0,
    /// Main-stream `gate + route + align` (uses 2D-TMA `tcgen05` split-K `gate` for larger batches).
    GateRouteAlign = 2,
    /// Side-stream `route + align` over precomputed FP32 `logits`.
    OverlapRouteAlign = 3,
    /// Main-stream 2D-TMA `tcgen05` split-K BF16->FP32 `gate` alone, feeding [`Self::OverlapSplitKReduce`].
    SplitKGate = 4,
    /// Side-stream 1-launch `route_align_sk` reduce of a [`Self::SplitKGate`] pass.
    OverlapSplitKReduce = 5,
    /// Main-stream `gate + route` writing `routes` alone for a consumer that groups rows itself.
    RoutesOnly = 6,
    /// Main-stream `gate + route` at small batches whose one-cluster top-k also writes the routed
    /// chain's route record into `aligned`.
    RouteRecord = 7,
    /// Main-stream `gate + route` writing unpacked `(ids, weights)` directly into
    /// `(routes, aligned)` for `DEP` (`collective::dispatch`) without an intermediate pack/unpack.
    IdsWeights = 8,
    /// Main-stream `gate + route` writing `(i64 topk_idx, f32 topk_weights)` directly into
    /// DeepGEMM MegaMoE's `sym.unicast` with `live` padding-row masking (unlocked past the 320-tok
    /// bitmask align cap up to `ROUTER_PARTIALS / experts.next_multiple_of(128)`).
    MegaStage = 9,
}

impl RouterPhase {
    /// Converts a wire integer phase code into [`RouterPhase`], failing explicitly on unknown
    /// phase values.
    pub fn from_raw(raw: usize) -> Result<Self> {
        match raw {
            0 => Ok(Self::OverlapGateRouteAlign),
            2 => Ok(Self::GateRouteAlign),
            3 => Ok(Self::OverlapRouteAlign),
            4 => Ok(Self::SplitKGate),
            5 => Ok(Self::OverlapSplitKReduce),
            6 => Ok(Self::RoutesOnly),
            7 => Ok(Self::RouteRecord),
            8 => Ok(Self::IdsWeights),
            9 => Ok(Self::MegaStage),
            other => Err(Error::new(format!("unknown router_overlap phase {other}"))),
        }
    }
}

/// Native Blackwell `sm_100a` non-TMEM PDL MoE router module.
const ROUTER_OVERLAP_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("router_overlap_build.py", "router_overlap_build.py"),
        hlse::kernel_file!("router_overlap_sm100.cu", "router_overlap_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
        hlse::kernel_file!("routed_route.cuh", "routed_route.cuh"),
    ],
    module: "router_overlap_build",
};

/// The split-K scratch of one router call, or of a `phase = 4` gate and the `phase = 5` reduce
/// started after it, which read the same partials: `(partials, counters)`, temporaries of the
/// launching forward. The module zeroes the counters on the stream of each launch that arrives
/// on them.
pub fn router_scratch() -> (Tensor, Tensor) {
    (
        Tensor::temporary(&[ROUTER_PARTIALS], DType::F32),
        Tensor::temporary(&[ROUTER_COUNTERS], DType::U32),
    )
}

/// Overlapped non-TMEM MoE router: computes FP32 `logits = x · weightᵀ`, selects top-k experts
/// (`sqrt(softplus(logit)) + bias` with lowest-index tie-break) into `routes` `[tokens, 2·top]`
/// I32, and builds the deterministic `Grouping` tile layout in `aligned`.
pub struct RouterOverlap;

/// The arguments of [`RouterOverlap`].
pub struct RouterOverlapArgs<'a> {
    pub x: &'a Tensor,
    pub weight: &'a Tensor,
    pub bias: &'a Tensor,
    pub logits: &'a mut Tensor,
    pub routes: &'a mut Tensor,
    pub aligned: &'a mut Tensor,
    pub partials: &'a mut Tensor,
    pub counters: &'a mut Tensor,
    pub live: Option<&'a Tensor>,
    pub slots: Option<&'a Tensor>,
    pub load: Option<&'a mut Tensor>,
    pub first: usize,
    pub held: usize,
    pub scale: f32,
    pub phase: RouterPhase,
}

impl Op for RouterOverlap {
    const NAME: &'static str = "router_overlap";
    type Args<'a> = RouterOverlapArgs<'a>;

    fn arguments<'a>(arguments: &'a mut RouterOverlapArgs<'_>) -> Vec<Arg<'a>> {
        let opt_read = |tensor: Option<&'a Tensor>| match tensor {
            Some(t) => Arg::read_bound(t),
            None => Arg::from(0usize),
        };
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.weight),
            Arg::Read(arguments.bias),
            Arg::Write(arguments.logits),
            Arg::Write(arguments.routes),
            Arg::Write(arguments.aligned),
            Arg::Write(arguments.partials),
            Arg::Write(arguments.counters),
            opt_read(arguments.live),
            opt_read(arguments.slots),
            Arg::write_bound(arguments.load.as_deref_mut()),
            Arg::from(arguments.first),
            Arg::from(arguments.held),
            Arg::from(arguments.scale),
            Arg::from(arguments.phase as usize),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<RouterOverlapArgs<'a>> {
        let [
            x,
            weight,
            bias,
            logits,
            routes,
            aligned,
            partials,
            counters,
            live,
            slots,
            load,
            first,
            held,
            scale,
            phase,
        ] = listed(Self::NAME, arguments)?;
        let live = live.bound()?;
        let slots = slots.bound()?;
        Ok(RouterOverlapArgs {
            x: x.read()?,
            weight: weight.read()?,
            bias: bias.read()?,
            logits: logits.write()?,
            routes: routes.write()?,
            aligned: aligned.write()?,
            partials: partials.write()?,
            counters: counters.write()?,
            live: live.is_bound().then_some(live),
            slots: slots.is_bound().then_some(slots),
            load: load.bound_mut()?,
            first: first.integer()?,
            held: held.integer()?,
            scale: scale.float()?,
            phase: RouterPhase::from_raw(phase.integer()?)?,
        })
    }
}

/// The call of `phase` over `a`.
fn router_call(a: RouterOverlapArgs<'_>, phase: RouterPhase) -> Option<Vec<Arg<'_>>> {
    let tokens = a.x.len();
    let hidden = a.x.width();
    let experts = a.weight.len();
    let top = if phase == RouterPhase::IdsWeights {
        a.routes.width()
    } else {
        a.routes.width() / 2
    };
    if tokens == 0 || a.held == 0 {
        return None;
    }
    let grouping = Grouping::new(tokens * top, a.held);
    let block_count: i64 = if phase == RouterPhase::IdsWeights {
        -1
    } else {
        grouping.tiles as i64
    };
    let live_arg = match a.live {
        Some(t) if t.is_bound() => Arg::Read(t),
        _ => Arg::from(0usize),
    };
    let slots_arg = match a.slots {
        Some(t) if t.is_bound() => Arg::Read(t),
        _ => Arg::from(0usize),
    };
    let load_arg = match a.load {
        Some(t) if t.is_bound() => Arg::Write(t),
        _ => Arg::from(0usize),
    };
    Some(vec![
        Arg::Read(a.x),
        Arg::Read(a.weight),
        Arg::Read(a.bias),
        Arg::Write(a.logits),
        Arg::Write(a.routes),
        Arg::Write(a.aligned),
        Arg::Write(a.partials),
        Arg::Write(a.counters),
        Arg::from(tokens),
        Arg::from(hidden),
        Arg::from(experts),
        Arg::from(top),
        Arg::from(a.first),
        Arg::from(a.held),
        Arg::from(grouping.capacity),
        Arg::from(block_count),
        Arg::from(grouping.tile),
        Arg::from(phase as usize),
        Arg::from(0usize),
        live_arg,
        Arg::from(0usize),
        Arg::from(0usize),
        slots_arg,
        load_arg,
        Arg::from(a.scale),
    ])
}

struct RouterOverlapKernel;

impl Kernel<RouterOverlap> for RouterOverlapKernel {
    fn launch(&self, a: RouterOverlapArgs<'_>) -> Result<()> {
        let phase = a.phase;
        let Some(mut args) = router_call(a, phase) else {
            return Ok(());
        };
        let module = compute::module(ROUTER_OVERLAP_SM100, &[])?;
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

/// Starts router `a.phase` (`0`, `3` or `5`) beside the forward: `routes` and `aligned` (and
/// `logits` for phase `0`) are readable after the returned launch is waited for. `None` for no
/// tokens or no held experts.
pub fn start_router(a: RouterOverlapArgs<'_>) -> Result<Option<Started<'_>>> {
    let phase = a.phase;
    let Some(args) = router_call(a, phase) else {
        return Ok(None);
    };
    let module = compute::module(ROUTER_OVERLAP_SM100, &[])?;
    compute::start(&module, Grid::linear(1), args).map(Some)
}

/// Whether router phase 7 can write the routed chain's route record for this routing: the shapes
/// `router_overlap_sm100.cu` instantiates its one-cluster record path for, and the bound its
/// launch checks (`record_fits`).
///
/// The cluster split-K gate is a template over the router's full shape
/// (`router_mma_cluster_e{128,384}_k5120`: the hidden width sets the cluster's K split and the
/// expert count each CTA's columns), and the cluster gate_route over the expert count and top-k
/// (`router_gate_route_cluster_e{128,384}_t{3,6}`, one thread per expert). Every other shape has
/// no record kernel. The record's layout (routed_route.cuh) takes 32-aligned held experts up to
/// 384, the routed chain's own bound.
pub fn router_records(
    tokens: usize,
    hidden: usize,
    experts: usize,
    top: usize,
    held: usize,
) -> bool {
    (1..=ROUTER_RECORD_TOKENS).contains(&tokens)
        && hidden == 5120
        && matches!(experts, 128 | 384)
        && matches!(top, 3 | 6)
        && held.is_multiple_of(32)
        && (32..=384).contains(&held)
}

/// Whether the non-TMEM SM100 PDL router overlap path serves this physical MoE geometry.
pub(crate) fn router_is_overlapped(
    tokens: usize,
    hidden: usize,
    experts: usize,
    top: usize,
    held: std::ops::Range<usize>,
    x: &Tensor,
    weights: (&Tensor, &Tensor),
) -> Result<bool> {
    let (weight, bias) = weights;
    let (first, count) = (held.start, held.len());
    if tokens == 0 || tokens > 64 || count == 0 || count > 512 {
        return Ok(false);
    }
    let grouping = Grouping::new(tokens * top, count);
    Ok(supports_tcgen05_sm10x()?
        && hidden > 0
        && hidden.is_multiple_of(32)
        && experts > 0
        && experts <= 512
        && experts.is_multiple_of(8)
        && experts >= top
        && first + count <= experts
        && matches!(top, 3 | 6)
        && grouping.tile == 16
        && x.dtype() == DType::Bf16
        && weight.dtype() == DType::Bf16
        && bias.dtype() == DType::F32)
}

/// Maximum tokens served by `router_overlap_sm100.cu` bitmask alignment (`kMaxAlignWords * 32`,
/// covering decode and 4-token speculative verify batches up to c80 = 320 tokens).
pub(crate) const ROUTER_ROUTE_ALIGN_MAX_TOKENS: usize = 320;

/// Whether non-TMEM SM100 PDL `route + align` (`RouterOverlap` `phase = 3` / `phase = 4+5`) can
/// overlap `SharedUpSwigluQuant` (`tokens <= ROUTER_ROUTE_ALIGN_MAX_TOKENS`, covering BS=32..80).
pub(crate) fn router_route_align_is_overlapped(
    tokens: usize,
    hidden: usize,
    experts: usize,
    top: usize,
    first: usize,
    held: usize,
    bias: &Tensor,
) -> Result<bool> {
    if tokens == 0 || tokens > ROUTER_ROUTE_ALIGN_MAX_TOKENS || held == 0 || held > 512 {
        return Ok(false);
    }
    let grouping = Grouping::new(tokens * top, held);
    Ok(supports_tcgen05_sm10x()?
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

/// Maximum tokens served by `RouterPhase::MegaStage` (`phase = 9`), matching `MEGA_MOE_MAX_TOKENS`
/// (`8192`): `router_overlap_sm100.cu` automatically chunks `tokens` above
/// `ROUTER_PARTIALS / experts.next_multiple_of(128)` so every rank in an `Axis::Experts` union
/// issues the exact same collective count across decode, verify, and 4K/8K prefill.
pub(crate) const fn router_mega_stage_max_tokens(experts: usize) -> usize {
    if experts == 0 {
        return 0;
    }
    MEGA_MOE_MAX_TOKENS
}

/// Whether `RouterPhase::MegaStage` (`phase = 9`) can compute gate + top-k routing and write
/// `(i64 topk_idx, f32 topk_weights)` directly into DeepGEMM MegaMoE's `sym.unicast` buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn router_mega_stage_fits(
    tokens: usize,
    hidden: usize,
    experts: usize,
    physical_experts: usize,
    top: usize,
    first: usize,
    held: usize,
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
) -> Result<bool> {
    if tokens == 0
        || tokens > router_mega_stage_max_tokens(experts)
        || held == 0
        || held > 512
        || experts == 0
        || experts > 512
        || experts < top
        || first + held > physical_experts
        || !matches!(top, 3 | 6)
    {
        return Ok(false);
    }
    let shape_ok = (tokens <= 8 && hidden == 5120 && matches!(experts, 128 | 384))
        || (tokens > 8 && hidden >= 64 && hidden.is_multiple_of(64) && experts.is_multiple_of(8));
    Ok(shape_ok
        && supports_tcgen05_sm10x()?
        && x.dtype() == DType::Bf16
        && weight.dtype() == DType::Bf16
        && bias.dtype() == DType::F32)
}

/// Launches `RouterPhase::MegaStage` (`phase = 9`): fused SM100 PDL gate + top-k writing
/// `(i64 topk_idx, f32 topk_weights)` directly into `sym.unicast` with `live` padding-row masking,
/// fixed-VA `slots` mapping, and optional logical `expert_load` accounting.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_router_mega_stage(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    sym: &mut collective::Symmetric,
    live: Option<&Tensor>,
    slots: Option<&Tensor>,
    load: Option<&mut Tensor>,
    offsets: MegaMoeInputOffsets,
    first: usize,
    held: usize,
    top: usize,
    scale: f32,
) -> Result<()> {
    let tokens = x.len();
    let hidden = x.width();
    let experts = weight.len();
    if tokens == 0 || held == 0 {
        return Ok(());
    }
    let (mut partials, mut counters) = router_scratch();
    let live_arg = match live {
        Some(t) if t.is_bound() => Arg::Read(t),
        _ => Arg::from(0usize),
    };
    let slots_arg = match slots {
        Some(t) if t.is_bound() => Arg::Read(t),
        _ => Arg::from(0usize),
    };
    let load_arg = match load {
        Some(t) if t.is_bound() => Arg::Write(t),
        _ => Arg::from(0usize),
    };
    let mut args = vec![
        Arg::Read(x),
        Arg::Read(weight),
        Arg::Read(bias),
        Arg::from(0usize), // logits (unused; m <= 8 uses partials)
        Arg::from(0usize), // routes (unused; phase=9 writes into sym_unicast)
        Arg::from(0usize), // aligned (unused; offsets into sym_unicast passed below)
        Arg::Write(&mut partials),
        Arg::Write(&mut counters),
        Arg::from(tokens),
        Arg::from(hidden),
        Arg::from(experts),
        Arg::from(top),
        Arg::from(first),
        Arg::from(held),
        Arg::from(0usize),
        Arg::from(-2i64),
        Arg::from(16usize),
        Arg::from(RouterPhase::MegaStage as usize),
        Arg::Write(&mut sym.unicast),
        live_arg,
        Arg::from(offsets.input_topk_idx_bytes),
        Arg::from(offsets.input_topk_weights_bytes),
        slots_arg,
        load_arg,
        Arg::from(scale),
    ];
    let module = compute::module(ROUTER_OVERLAP_SM100, &[])?;
    collective::launch(Axis::Experts, &module, Grid::linear(1), &mut args)?;
    drop((partials, counters));
    Ok(())
}

pub(super) fn register() {
    register::kernel::<RouterOverlap>("", RouterOverlapKernel);
}
