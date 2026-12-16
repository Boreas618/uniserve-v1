//! The feed-forward block of every DeepSeek-V4.1 layer: 384 routed experts in FP4 and one
//! shared expert in E4M3 (the reference's `MoE`, `Gate` and `Expert`).
//!
//! ```text
//! scores       = sqrt(softplus(x · gateᵀ))                         FP32
//! ids          = top-6 of scores + bias
//! weights      = scores[ids] / Σ scores[ids] · 1.5
//! routed       = Σ_routes w2_e(weight · silu(min(w1_e x, 10)) · clamp(w3_e x, ±10))
//! out          = routed + shared(x)
//! ```
//!
//! Over a tensor-parallel group whose per-rank intermediate width is a multiple of 64 (TP2
//! `1152`, TP4 `576`), every rank holds all experts sliced along the intermediate dimension
//! (column-parallel `w1`/`w3`, row-parallel `w2`). Every rank therefore executes identical work
//! on every layer — eliminating cross-rank MoE straggler skew before the single `all_reduce`.
//! When intermediate-sharding is not aligned, ranks fall back to contiguous expert sharding.

use std::ops::Range;

use hlse::checkpoint::{AxisRuns, Layout, Rows, Tiles};
use hlse::compute::{Started, collective};
use layers::ops::{Gemm, GemmArgs, Mxfp8Gemm};
use layers::prelude::*;

use crate::config::MoeConfig;
use crate::hyper::Partial;
pub use crate::hyper::RoutedSum;
use crate::kernels::{
    Align, AlignArgs, Combine, CombineArgs, DSPARK_MEGA_MOE_MAX_TOKENS, ExpertDown,
    ExpertDownAccum, ExpertDownAccumArgs, ExpertDownArgs, ExpertUp, ExpertUpArgs, Grouping,
    MEGA_MOE_STAGED_TOPK, MegaMoEArgs, MegaMoeInputOffsets, ROUTER_PARTIALS, Route, RouteArgs,
    RoutedExperts, RoutedExpertsArgs, RouterOverlap, RouterOverlapArgs, RouterPhase,
    SHARED_OVERLAP_MAX_TOKENS, SharedDownCombine, SharedDownCombineArgs, SharedOverlapArgs,
    SharedOverlapCombine, SharedOverlapCombineArgs, SharedUpSwigluQuant, SharedUpSwigluQuantArgs,
    SwigluQuant, SwigluQuantArgs, capability_at_least, device_sms, dspark_mega_moe_buffer,
    expert_down_joins_before, launch_add_bf16_f32, launch_align_dispatched, launch_combine_masked,
    launch_mega_moe, launch_pack_dispatched_routes, launch_pack_quantize_dispatched,
    launch_remap_routes, launch_router_mega_stage, launch_unpack_routes, mega_moe_buffer,
    mega_moe_input_offsets, routed_record_len, router_is_overlapped, router_mega_stage_fits,
    router_records, router_route_align_is_overlapped, router_scratch, shared_down_is_overlapped,
    shared_is_overlapped, start_router, start_shared_down, start_shared_expert,
    supports_deep_gemm_mega_moe, supports_down_accum, supports_routed_experts, supports_sm100_moe,
};
use crate::linear::{BlockScaled, quantize};

/// Resolved sharding and execution mode for one MoE block on one rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MoePlacement {
    /// Physical slot range this rank holds (`0..experts` when `all_local`).
    pub(crate) held: Range<usize>,
    /// Per-rank intermediate width (`576` on TP4, `2304` on TEP4/DEP4/TP1).
    pub(crate) inter_local: usize,
    /// Intermediate-dimension split when sharding each expert's width (`TP2`/`TP4`), `None` when
    /// holding whole experts (`TEP4`/`DEP4`/`TP1`/fallback).
    pub(crate) inter_split: Option<Split>,
    /// Whether this rank holds every logical expert (`TP4`/`TP2`/`TP1`, or DSpark under `DEP`).
    pub(crate) all_local: bool,
    /// Whether routed tokens are exchanged across `Axis::Experts` (`DEP` `ExpertUnion`).
    pub(crate) exchanges: bool,
    /// Whether the final block output is a partial sum requiring `Axis::Tensor` all-reduce.
    pub(crate) reduces: bool,
    /// Whether the shared expert's output is a partial sum requiring `Axis::Tensor` all-reduce.
    pub(crate) shared_reduces: bool,
}

impl MoePlacement {
    /// Resolves expert and intermediate sharding from `mesh`:
    /// - `TP4` (`tensor=4, experts=1, exchange=false`): every rank holds all experts sliced to
    ///   `inter / 4 = 576` (`all_local = true`, `reduces = true`).
    /// - `TEP4` / `DP2xTEP4` (`tensor=4, experts=4, exchange=false`): each rank holds `1/4` of
    ///   whole experts (`96 x 2304` target, `32 x 2304` DSpark) and reduces over `Axis::Tensor`.
    /// - `DEP4` (`tensor=1, experts=4, exchange=true`): target layers hold `1/4` of whole experts
    ///   (`96 x 2304`) and exchange tokens via `collective::dispatch`/`combine`; DSpark's 3
    ///   lightweight `128/3` layers replicate locally (`128 x 2304`, `+5.0 GiB/GPU`) to avoid
    ///   single-`meta.routed` conflicts, `live_tokens < 3 * rows` truncation on short prefills,
    ///   and 3 extra cross-GPU roundtrips per step.
    ///
    /// When `dspark_mega` is true on Blackwell `DEP` (`exchange = true`, `tensor = 1`), DSpark
    /// instead shards `1/EP` whole experts (`32 x 2304` on DEP4) through DeepGEMM MegaMoE,
    /// cutting per-step DSpark HBM weight reads 4× and freeing 3.75 GiB/GPU vs local replication.
    pub(crate) fn resolve(
        mesh: &DeviceMesh,
        experts: usize,
        intermediate: usize,
        is_drafter: bool,
        dspark_mega: bool,
    ) -> Result<Self> {
        let tensor_parts = mesh.tensor.parts as usize;
        let expert_parts = mesh.experts.parts as usize;

        if is_drafter && mesh.exchanges_experts() {
            if dspark_mega
                && tensor_parts == 1
                && expert_parts > 1
                && experts.is_multiple_of(expert_parts)
            {
                return Ok(Self {
                    held: mesh.experts.range(experts),
                    inter_local: intermediate,
                    inter_split: None,
                    all_local: false,
                    exchanges: true,
                    reduces: false,
                    shared_reduces: false,
                });
            }
            let expert_tensor = mesh.tensor;
            let tp_inter = tensor_parts > 1
                && intermediate.is_multiple_of(tensor_parts)
                && (intermediate / tensor_parts).is_multiple_of(64);
            let (inter_local, inter_split) = if tp_inter {
                (intermediate / tensor_parts, Some(expert_tensor))
            } else {
                (intermediate, None)
            };
            return Ok(Self {
                held: 0..experts,
                inter_local,
                inter_split,
                all_local: true,
                exchanges: false,
                reduces: tensor_parts > 1,
                shared_reduces: tensor_parts > 1,
            });
        }

        let expert_tensor = mesh.expert_tensor();
        let et_parts = expert_tensor.parts as usize;
        let tp_intermediate = expert_parts == 1
            && et_parts > 1
            && intermediate.is_multiple_of(et_parts)
            && (intermediate / et_parts).is_multiple_of(64);

        if expert_parts > 1 {
            if !experts.is_multiple_of(expert_parts) {
                return Err(Error::new(format!(
                    "{experts} experts cannot shard evenly across {expert_parts} expert ranks"
                )));
            }
            if et_parts > 1
                && (!intermediate.is_multiple_of(et_parts)
                    || !(intermediate / et_parts).is_multiple_of(64))
            {
                return Err(Error::new(format!(
                    "expert intermediate {intermediate} over {et_parts} expert-tensor ranks must \
                     divide into multiples of 64"
                )));
            }
            let exchanges = mesh.exchanges_experts();
            return Ok(Self {
                held: mesh.experts.range(experts),
                inter_local: intermediate / et_parts,
                inter_split: (et_parts > 1).then_some(expert_tensor),
                all_local: false,
                exchanges,
                reduces: !exchanges && tensor_parts > 1,
                shared_reduces: tensor_parts > 1,
            });
        }

        if tp_intermediate {
            return Ok(Self {
                held: 0..experts,
                inter_local: intermediate / et_parts,
                inter_split: Some(expert_tensor),
                all_local: true,
                exchanges: false,
                reduces: tensor_parts > 1,
                shared_reduces: tensor_parts > 1,
            });
        }

        if !experts.is_multiple_of(tensor_parts) {
            return Err(Error::new(format!(
                "{experts} experts over {tensor_parts} ranks"
            )));
        }

        Ok(Self {
            held: mesh.tensor.range(experts),
            inter_local: intermediate,
            inter_split: None,
            all_local: tensor_parts == 1,
            exchanges: false,
            reduces: tensor_parts > 1,
            shared_reduces: tensor_parts > 1,
        })
    }
}

/// Resolves an optional `moe_config.expert_order` (`phy2log`) for `block` into:
/// - the checkpoint expert ids held in this rank's physical `window`,
/// - this rank's deterministic `[experts]` U32 map (`logical -> physical slot`), and
/// - whether the mapping is the identity bijection `0..experts`.
///
/// Supports both pure permutations (`order.len() == experts`) and redundant physical replicas
/// (`order.len() > experts`, every logical expert `0..experts` appearing at least once). For a
/// replicated logical expert `e`, each rank deterministically prefers its own local replica
/// (zero NVLink hop) and otherwise splits non-holding ranks evenly across `e`'s replicas in
/// ascending rank order, with zero runtime RNG.
pub(crate) fn resolve_expert_order(
    block: &str,
    experts: usize,
    window: &Range<usize>,
    rank: usize,
    ep_ranks: usize,
    order: &[u32],
) -> Result<(Vec<usize>, Vec<u32>, bool)> {
    if order.is_empty() {
        return Ok((
            window.clone().collect(),
            (0..experts as u32).collect(),
            true,
        ));
    }
    if order.len() < experts {
        return Err(Error::new(format!(
            "the order of {block} names {} of its {experts} experts",
            order.len()
        )));
    }
    if window.end > order.len() {
        return Err(Error::new(format!(
            "the order of {block} has {} physical slots, shorter than window {:?}",
            order.len(),
            window
        )));
    }

    let mut replicas: Vec<Vec<u32>> = vec![Vec::new(); experts];
    let mut identity = order.len() == experts;
    for (slot, &expert) in order.iter().enumerate() {
        let Some(list) = replicas.get_mut(expert as usize) else {
            return Err(Error::new(format!(
                "the order of {block} names expert {expert} out of {experts}"
            )));
        };
        list.push(slot as u32);
        if expert as usize != slot {
            identity = false;
        }
    }
    for (expert, list) in replicas.iter().enumerate() {
        if list.is_empty() {
            return Err(Error::new(format!(
                "the order of {block} omits expert {expert}"
            )));
        }
    }

    let held = window.len();
    let total_ranks = ep_ranks.max(1);
    let my_rank = rank.min(total_ranks - 1);
    let mut slots = vec![0u32; experts];
    for (expert, reps) in replicas.iter().enumerate() {
        if reps.len() == 1 || held == 0 || total_ranks == 1 {
            slots[expert] = reps[0];
            continue;
        }
        // Deterministically assign each rank `r in 0..total_ranks` to one replica of `expert`:
        // 1) Any rank holding >= 1 local replica takes its least-loaded local replica first.
        // 2) Remaining non-holding ranks pick the least-loaded replica (tie-break lowest slot).
        let mut assigned_counts = vec![0usize; reps.len()];
        let mut rank_choice = vec![None::<usize>; total_ranks];
        for (r, choice) in rank_choice.iter_mut().enumerate() {
            let best_local = reps
                .iter()
                .enumerate()
                .filter(|(_, p)| (**p as usize) / held == r)
                .min_by_key(|(idx, p)| (assigned_counts[*idx], **p))
                .map(|(idx, _)| idx);
            if let Some(idx) = best_local {
                assigned_counts[idx] += 1;
                *choice = Some(idx);
            }
        }
        for choice in &mut rank_choice {
            if choice.is_none() {
                let best = reps
                    .iter()
                    .enumerate()
                    .min_by_key(|(idx, p)| (assigned_counts[*idx], **p))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                assigned_counts[best] += 1;
                *choice = Some(best);
            }
        }
        slots[expert] = reps[rank_choice[my_rank].unwrap_or(0)];
    }

    let held_experts = order[window.clone()]
        .iter()
        .map(|&expert| expert as usize)
        .collect();
    Ok((held_experts, slots, identity))
}

/// Standard routed + shared expert weights for `ExpertUp`/`ExpertDown` and `BlockScaled` shared
/// expert paths (TP, non-SM100, or non-symmetric `DEP`).
struct StandardWeights {
    /// `[held, 2 · inter_local, hidden / 2]` I8, the checkpoint's FP4 pairs: each held expert's
    /// FP4 `w1` rows, then its `w3` rows; and their UE8M0 scales ([`up_gate_scales`]).
    up_gate: (Tensor, Tensor),
    /// `[held, hidden, inter_local / 2]` I8 and `[held, hidden, inter_local / 32]`.
    down: (Tensor, Tensor),
    /// The shared expert's `[w1 | w3]` and `w2`, sharded across `mesh.tensor`.
    shared_up_gate: BlockScaled,
    shared_down: BlockScaled,
}

/// Load-arranged weights and UTCCP (`Tiles::SwizzledK`) scale tensors for Blackwell DeepGEMM
/// `sm100_fp8_fp4_mega_moe_impl` on `DEP` (`Axis::Experts`), loaded exclusively without retaining
/// duplicate standard `up_gate`/`down`/`shared` copies.
struct MegaMoeWeights {
    /// `[held, 2 * inter, hidden / 2]` I8 FP4, 8-row gate/up interleaved.
    l1_weights: Tensor,
    /// `[held, hidden / 128, 2 * inter]` packed UTCCP UE8M0 scales (stored as E8M0 bytes).
    l1_scales: Tensor,
    /// `[held, hidden, inter / 2]` I8 FP4.
    l2_weights: Tensor,
    /// `[held, inter / 128, hidden]` packed UTCCP UE8M0 scales.
    l2_scales: Tensor,
    /// `[2 * inter, hidden]` FP8 E4M3, 8-row gate/up interleaved.
    shared_l1_weights: Tensor,
    /// `[hidden / 128, 2 * inter]` packed UTCCP UE8M0 scales for `shared_l1_weights`.
    shared_l1_scales: Tensor,
    /// `[hidden, inter]` FP8 E4M3.
    shared_l2_weights: Tensor,
    /// `[inter / 128, hidden]` packed UTCCP UE8M0 scales for `shared_l2_weights`.
    shared_l2_scales: Tensor,
}

/// Mutually exclusive weight storage for an MoE layer so DeepGEMM MegaMoE incurs zero duplicate
/// weight memory and cannot asymmetrically fall back across ranks to `dispatch_quantized`.
enum ExpertWeights {
    Standard(StandardWeights),
    Mega(MegaMoeWeights),
}

/// A layer's routed experts and its shared expert, on one rank.
pub struct Experts {
    /// `[experts, hidden]` BF16: the router, whose logits are FP32.
    gate: Tensor,
    /// `[experts]` FP32: each expert's bias in the choice of experts, not in their weights.
    bias: Tensor,
    /// Routed + shared expert weights in either standard or DeepGEMM MegaMoE layout.
    weights: ExpertWeights,
    /// Routed block module path (`layers.<l>.ffn`) for `compute::expert_load`; empty on drafter.
    block: String,
    /// Total physical expert slots across all EP ranks (`experts + redundant_experts`).
    physical_experts: usize,
    /// `[experts]` U32 on the device (published in `WeightStore`): logical expert -> physical slot.
    slots: Tensor,
    /// Whether `slots` was identity (`0..experts`) at open time (used only by non-MegaMoE TP path).
    identity_slots: bool,
    /// Physical slot window this rank holds (`first .. first + count`).
    held: Range<usize>,
    /// Whether this rank holds all `experts` (TP intermediate-sharding, TP=1, or DEP DSpark).
    all_local: bool,
    /// Whether routed tokens exchange across `Axis::Experts` (`DEP` `ExpertUnion`).
    exchanges: bool,
    /// Whether this MoE block belongs to the DSpark drafter (uses its own compact `1024`-token
    /// symmetric buffer and unmasked draft rows rather than target `live_rows`).
    is_drafter: bool,
    top: usize,
    scale: f32,
    limit: f32,
    reduces: bool,
    shared_reduces: bool,
}

/// StackedExpertWeights `names` (`w1`, `w2`, `w3` and their `scale`) over `held` expert ids with
/// per-tensor slice `selection` into one tensor of `shape`.
fn stack_selected(
    experts: &Weights<'_>,
    held: &[usize],
    names: &[&str],
    tensor: &str,
    selection: AxisRuns<'_>,
    shape: &[usize],
) -> Result<Tensor> {
    let parts: Vec<(Weights<'_>, AxisRuns<'_>)> = held
        .iter()
        .copied()
        .flat_map(|expert| {
            names
                .iter()
                .map(move |name| (experts.at(expert).at(name).at(tensor), selection))
        })
        .collect();

    Weights::concat(shape, &parts)
}

/// The UE8M0 scales of the held experts' `w1` and `w3` rows `rows` (this rank's intermediate
/// slice), `hidden / 32` per row.
///
/// Where the native `sm_100a` `ExpertUp` serves them ([`supports_sm100_moe`]), the load
/// arranges them once into the 512-byte slabs that kernel copies into tensor memory with
/// `tcgen05.cp.32x128b`: per expert, its rows in fused 128-row tiles, one per 64 output columns
/// (those 64 `w1` rows, then the matching 64 `w3` rows), each tile's scales as one slab per 4
/// scale columns (128 depth channels), row `r` and column `c` of a slab at byte
/// `(r mod 32) · 16 + (r / 32) · 4 + c`. That is the 128x4 scale-factor atom
/// ([`Tiles::Swizzled`]) of the rows in this tile order, so the base produces it from a
/// selection in that order: `[held, rows / 64, hidden / 128, 512]`. The decode kernels run one
/// tile per slab; the prefill kernel's 128-column tile `p` takes slabs `2p` and `2p + 1` as the
/// operands of its two MMAs, and an odd count's last slab (TP4's 576 rows) is its 64-column
/// tail. Elsewhere they stay in the checkpoint's order, `w1` rows then `w3` rows:
/// `[held, 2 · rows, hidden / 32]`, as the portable expert GEMM reads them.
fn up_gate_scales(
    experts: &Weights<'_>,
    held: &[usize],
    rows: Range<usize>,
    hidden: usize,
) -> Result<Tensor> {
    let count = held.len();
    let inter = rows.len();
    let columns = hidden / 32;

    if !supports_sm100_moe(count, hidden, inter, 16) {
        let whole: [(usize, &[Range<usize>]); 1] = [(0, std::slice::from_ref(&rows))];
        return stack_selected(
            experts,
            held,
            &["w1", "w3"],
            "scale",
            whole.as_slice(),
            &[count * 2 * inter, columns],
        )?
        .reshape(&[count, 2 * inter, columns]);
    }

    // Each expert's rows in the kernel's tile order: per 64 output columns, those 64 `w1` rows
    // then the matching 64 `w3` rows, one fused 128-row tile.
    let chunks: Vec<Range<usize>> = (rows.start..rows.end)
        .step_by(64)
        .map(|start| start..start + 64)
        .collect();
    let selections: Vec<_> = chunks
        .iter()
        .map(|chunk| [(0usize, std::slice::from_ref(chunk))])
        .collect();
    let order: Vec<_> = selections
        .iter()
        .flat_map(|selection| [(selection.as_slice(), "w1"), (selection.as_slice(), "w3")])
        .collect();

    let slabs = Layout::new(Rows::Stored, Tiles::Swizzled);
    let parts: Vec<(Weights<'_>, AxisRuns<'_>)> = held
        .iter()
        .copied()
        .flat_map(|expert| {
            order.iter().map(move |&(selection, name)| {
                let at = experts.at(expert).at(name).at("scale").layout(slabs);
                (at, selection)
            })
        })
        .collect();
    Weights::concat(&[count, 2 * inter, columns], &parts)?.reshape(&[
        count,
        2 * inter / 128,
        columns / 4,
        512,
    ])
}

impl Experts {
    /// The target decoder block at `weights` (`layers.<layer>.ffn`), at the rank `mesh` places.
    pub fn new(
        hidden: usize,
        moe: &MoeConfig,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        block: &str,
    ) -> Result<Self> {
        Self::new_with(
            hidden,
            moe,
            weights,
            mesh,
            moe.routed.num_experts,
            moe.routed.num_experts_per_tok,
            block,
            false,
        )
    }

    /// An MoE block with explicit routed expert count `experts` and top-k `top` (shared between
    /// the 384/6 target layers and the 128/3 DSpark draft layers).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with(
        hidden: usize,
        moe: &MoeConfig,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        experts: usize,
        top: usize,
        block: &str,
        is_drafter: bool,
    ) -> Result<Self> {
        let split = mesh.tensor;
        let parts = split.parts as usize;
        let intermediate = moe.routed.moe_intermediate_size;
        if moe.n_shared_experts != 1 {
            return Err(Error::new(format!(
                "{experts} experts over {parts} ranks, {} shared",
                moe.n_shared_experts
            )));
        }

        let expert_parts = mesh.experts.parts as usize;
        let dspark_mega = is_drafter
            && mesh.exchanges_experts()
            && parts == 1
            && expert_parts > 1
            && experts.is_multiple_of(expert_parts)
            && supports_deep_gemm_mega_moe(
                experts,
                experts / expert_parts,
                hidden,
                intermediate,
                top,
            )?;
        let base_placement =
            MoePlacement::resolve(mesh, experts, intermediate, is_drafter, dspark_mega)?;
        let order = if !is_drafter {
            hlse::base::routed(block, experts, top, base_placement.inter_local, hidden)?
        } else {
            Vec::new()
        };
        let physical_experts = if order.is_empty() {
            experts
        } else {
            order.len()
        };
        let placement = if physical_experts == experts {
            base_placement
        } else {
            MoePlacement::resolve(
                mesh,
                physical_experts,
                intermediate,
                is_drafter,
                dspark_mega,
            )?
        };
        let (ep_rank, ep_ranks) = if mesh.experts.parts > 1 {
            (mesh.experts.index as usize, mesh.experts.parts as usize)
        } else {
            (mesh.tensor.index as usize, mesh.tensor.parts as usize)
        };
        let (held_experts, slot_vec, identity_slots) =
            resolve_expert_order(block, experts, &placement.held, ep_rank, ep_ranks, &order)?;
        let count = held_experts.len();
        let inter_local = placement.inter_local;

        let gate = weights.at("gate");
        let gate_weight = gate
            .at("weight")
            .tensor(&[experts, hidden], Parallel::None)?;
        let bias = gate
            .with_dtype(DType::F32)
            .at("bias")
            .tensor(&[experts], Parallel::None)?;
        let slots = Tensor::host(&slot_vec, &[slot_vec.len()])?.to_device(&gate_weight)?;

        // The routed experts' weights are FP4 E2M1 pairs the checkpoint stores as I8
        // (`quantization_config.expert_dtype`, which `Config` requires to be `fp4`), each block of
        // 32 scaled by an E8M0 exponent.
        let routed = weights.with_dtype(DType::I8).at("experts");
        let routed_scales = weights.with_dtype(DType::E8m0).at("experts");
        let shared = weights.at("shared_experts");
        let shared_fp8 = shared.with_dtype(DType::Fp8);
        let shared_scale_weights = shared.with_dtype(DType::E8m0);
        if !intermediate.is_multiple_of(parts) || !(intermediate / 32).is_multiple_of(parts) {
            return Err(Error::new(format!(
                "shared expert intermediate {intermediate} over {parts} ranks"
            )));
        }

        // Load DeepGEMM MegaMoE 8-row gate/up interleaved weights and UTCCP (`Tiles::SwizzledK`)
        // scales exclusively (zero duplicate `up_gate`/`down`/`shared` weight copies) whenever DEP
        // runs on Blackwell SM10x with `tensor == 1`. Must not depend on `symmetric_ranks` because
        // `Target::Meta` (`ReadAddedWeights` during hot-update) returns `None` for symmetric heaps
        // while still requiring the exact same weight-layout decision as `Target::Runtime`.
        let use_mega = placement.exchanges
            && parts == 1
            && !placement.shared_reduces
            && supports_deep_gemm_mega_moe(physical_experts, count, hidden, inter_local, top)?;

        let expert_weights = if use_mega {
            let whole: AxisRuns<'_> = &[];
            // `Rows::Interleaved { block: 8 }` places the second half (`w1`) at even 8-row groups
            // and the first half (`w3`) at odd 8-row groups, matching DeepGEMM's
            // `[gate[0..8], up[0..8], gate[8..16], up[8..16], ...]` L1 layout.
            let interleave_w = Layout::new(Rows::Interleaved { block: 8 }, Tiles::RowMajor);
            let interleave_sf = Layout::new(Rows::Interleaved { block: 8 }, Tiles::SwizzledK);
            let swizzled_k = Layout::new(Rows::Stored, Tiles::SwizzledK);

            let routed_ref = &routed;
            let routed_scales_ref = &routed_scales;
            let l1_w_parts: Vec<(Weights<'_>, AxisRuns<'_>)> = held_experts
                .iter()
                .copied()
                .flat_map(|expert| {
                    ["w3", "w1"].into_iter().map(move |name| {
                        (
                            routed_ref
                                .at(expert)
                                .at(name)
                                .at("weight")
                                .layout(interleave_w),
                            whole,
                        )
                    })
                })
                .collect();
            let l1_weights = Weights::concat(&[count, 2 * inter_local, hidden / 2], &l1_w_parts)?;

            let l1_s_parts: Vec<(Weights<'_>, AxisRuns<'_>)> = held_experts
                .iter()
                .copied()
                .flat_map(|expert| {
                    ["w3", "w1"].into_iter().map(move |name| {
                        (
                            routed_scales_ref
                                .at(expert)
                                .at(name)
                                .at("scale")
                                .layout(interleave_sf),
                            whole,
                        )
                    })
                })
                .collect();
            let l1_scales = Weights::concat(&[count, 2 * inter_local, hidden / 32], &l1_s_parts)?;

            let l2_weights = stack_selected(
                &routed,
                &held_experts,
                &["w2"],
                "weight",
                whole,
                &[count * hidden, inter_local / 2],
            )?
            .reshape(&[count, hidden, inter_local / 2])?;

            let l2_s_parts: Vec<(Weights<'_>, AxisRuns<'_>)> = held_experts
                .iter()
                .copied()
                .map(|expert| {
                    (
                        routed_scales_ref
                            .at(expert)
                            .at("w2")
                            .at("scale")
                            .layout(swizzled_k),
                        whole,
                    )
                })
                .collect();
            let l2_scales = Weights::concat(&[count, hidden, inter_local / 32], &l2_s_parts)?;

            let shared_l1_weights = Weights::concat(
                &[2 * inter_local, hidden],
                &[
                    (shared_fp8.at("w3").at("weight").layout(interleave_w), whole),
                    (shared_fp8.at("w1").at("weight").layout(interleave_w), whole),
                ],
            )?;

            // Shared L1 scales have 32-row blocks in the checkpoint (`[inter / 32, hidden / 32]`);
            // to match the 8-row interleaved `shared_l1_weights`, repeat each `(w1[g], w3[g])`
            // scale row 4× and expand each row by `block = 8` into `Tiles::SwizzledK`.
            let sh_scale_rows = inter_local / 32;
            let sh_row_ranges: Vec<Range<usize>> = (0..sh_scale_rows).map(|g| g..g + 1).collect();
            let sh_row_sels: Vec<_> = sh_row_ranges
                .iter()
                .map(|r| [(0usize, std::slice::from_ref(r))])
                .collect();
            let sh_l1_sf_layout = Layout::new(Rows::Expanded { block: 8 }, Tiles::SwizzledK);
            let mut sh_l1_s_parts: Vec<(Weights<'_>, AxisRuns<'_>)> =
                Vec::with_capacity(sh_scale_rows * 8);
            for sel in &sh_row_sels {
                for _ in 0..4 {
                    sh_l1_s_parts.push((
                        shared_scale_weights
                            .at("w1")
                            .at("scale")
                            .layout(sh_l1_sf_layout),
                        sel.as_slice(),
                    ));
                    sh_l1_s_parts.push((
                        shared_scale_weights
                            .at("w3")
                            .at("scale")
                            .layout(sh_l1_sf_layout),
                        sel.as_slice(),
                    ));
                }
            }
            let shared_l1_scales =
                Weights::concat(&[sh_scale_rows * 8, hidden / 32], &sh_l1_s_parts)?;

            let shared_l2_weights = shared_fp8
                .at("w2")
                .at("weight")
                .tensor(&[hidden, inter_local], Parallel::None)?;

            let sh_l2_sf_layout = Layout::new(Rows::Expanded { block: 32 }, Tiles::SwizzledK);
            let shared_l2_scales = shared_scale_weights
                .at("w2")
                .at("scale")
                .layout(sh_l2_sf_layout)
                .tensor(&[hidden / 32, inter_local / 32], Parallel::None)?;

            ExpertWeights::Mega(MegaMoeWeights {
                l1_weights,
                l1_scales,
                l2_weights,
                l2_scales,
                shared_l1_weights,
                shared_l1_scales,
                shared_l2_weights,
                shared_l2_scales,
            })
        } else {
            let (up_gate, down) = if let Some(inter_split) = placement.inter_split {
                let row_slice = inter_split.range(intermediate);
                let col_w_slice = inter_split.range(intermediate / 2);
                let col_s_slice = inter_split.range(intermediate / 32);
                let row_sel: [(usize, &[Range<usize>]); 1] =
                    [(0, std::slice::from_ref(&row_slice))];
                let col_w_sel: [(usize, &[Range<usize>]); 1] =
                    [(1, std::slice::from_ref(&col_w_slice))];
                let col_s_sel: [(usize, &[Range<usize>]); 1] =
                    [(1, std::slice::from_ref(&col_s_slice))];
                (
                    (
                        stack_selected(
                            &routed,
                            &held_experts,
                            &["w1", "w3"],
                            "weight",
                            row_sel.as_slice(),
                            &[count * 2 * inter_local, hidden / 2],
                        )?
                        .reshape(&[count, 2 * inter_local, hidden / 2])?,
                        up_gate_scales(&routed_scales, &held_experts, row_slice.clone(), hidden)?,
                    ),
                    (
                        stack_selected(
                            &routed,
                            &held_experts,
                            &["w2"],
                            "weight",
                            col_w_sel.as_slice(),
                            &[count * hidden, inter_local / 2],
                        )?
                        .reshape(&[count, hidden, inter_local / 2])?,
                        stack_selected(
                            &routed_scales,
                            &held_experts,
                            &["w2"],
                            "scale",
                            col_s_sel.as_slice(),
                            &[count * hidden, inter_local / 32],
                        )?
                        .reshape(&[count, hidden, inter_local / 32])?,
                    ),
                )
            } else {
                let whole: AxisRuns<'_> = &[];
                (
                    (
                        stack_selected(
                            &routed,
                            &held_experts,
                            &["w1", "w3"],
                            "weight",
                            whole,
                            &[count * 2 * inter_local, hidden / 2],
                        )?
                        .reshape(&[count, 2 * inter_local, hidden / 2])?,
                        up_gate_scales(&routed_scales, &held_experts, 0..inter_local, hidden)?,
                    ),
                    (
                        stack_selected(
                            &routed,
                            &held_experts,
                            &["w2"],
                            "weight",
                            whole,
                            &[count * hidden, inter_local / 2],
                        )?
                        .reshape(&[count, hidden, inter_local / 2])?,
                        stack_selected(
                            &routed_scales,
                            &held_experts,
                            &["w2"],
                            "scale",
                            whole,
                            &[count * hidden, inter_local / 32],
                        )?
                        .reshape(&[count, hidden, inter_local / 32])?,
                    ),
                )
            };

            // The shared expert is sharded across the tensor-parallel group (column-parallel
            // up/gate, row-parallel down) so its partial sum adds locally to the routed partial
            // before the single all-reduce per layer (or adds locally with zero all-reduce under
            // DEP where `mesh.tensor.parts == 1`).
            let shared_rows = split.range(intermediate);
            let shared_scales = split.range(intermediate / 32);
            let shared_w_sel: [(usize, &[Range<usize>]); 1] =
                [(0, std::slice::from_ref(&shared_rows))];
            let shared_s_sel: [(usize, &[Range<usize>]); 1] =
                [(0, std::slice::from_ref(&shared_scales))];
            let shared_up_weight = Weights::concat(
                &[2 * shared_rows.len(), hidden],
                &[
                    (shared_fp8.at("w1").at("weight"), shared_w_sel.as_slice()),
                    (shared_fp8.at("w3").at("weight"), shared_w_sel.as_slice()),
                ],
            )?;
            let shared_up_scale = Weights::concat(
                &[2 * shared_scales.len(), hidden / 32],
                &[
                    (
                        shared_scale_weights.at("w1").at("scale"),
                        shared_s_sel.as_slice(),
                    ),
                    (
                        shared_scale_weights.at("w3").at("scale"),
                        shared_s_sel.as_slice(),
                    ),
                ],
            )?;
            let shared_up_arranged = Weights::concat(
                &[2 * shared_scales.len(), hidden / 32],
                &[
                    (
                        shared_scale_weights
                            .at("w1")
                            .at("scale")
                            .layout(Mxfp8Gemm::WEIGHT_SCALES),
                        shared_s_sel.as_slice(),
                    ),
                    (
                        shared_scale_weights
                            .at("w3")
                            .at("scale")
                            .layout(Mxfp8Gemm::WEIGHT_SCALES),
                        shared_s_sel.as_slice(),
                    ),
                ],
            )?;
            let shared_up_product_scale =
                shared_up_arranged.reshape(&[shared_up_arranged.shape().iter().product()])?;
            let row = match parts {
                1 => Parallel::None,
                _ => Parallel::Row(split),
            };
            let shared_down = BlockScaled::new(shared_fp8.at("w2"), intermediate, hidden, row)?;

            ExpertWeights::Standard(StandardWeights {
                up_gate,
                down,
                shared_up_gate: BlockScaled::from_parts_arranged(
                    shared_up_weight,
                    Some(shared_up_scale),
                    Some(shared_up_product_scale),
                )?,
                shared_down,
            })
        };

        Ok(Self {
            gate: gate_weight,
            bias,
            weights: expert_weights,
            block: if is_drafter {
                String::new()
            } else {
                block.to_owned()
            },
            physical_experts,
            slots,
            identity_slots,
            held: placement.held,
            all_local: placement.all_local,
            exchanges: placement.exchanges,
            is_drafter,
            top,
            scale: moe.routed_scaling_factor,
            limit: moe.swiglu_limit,
            reduces: placement.reduces,
            shared_reduces: placement.shared_reduces,
        })
    }

    /// Whether this MoE block produces a tensor-parallel partial sum requiring reduction across
    /// `Axis::Tensor`.
    pub fn reduces(&self) -> bool {
        self.reduces
    }

    /// Whether this MoE block executes through DeepGEMM MegaMoE over `Axis::Experts`.
    pub fn is_mega_moe(&self) -> bool {
        matches!(self.weights, ExpertWeights::Mega(_))
    }

    fn mega_buffer(
        &self,
        experts: usize,
        held: usize,
        hidden: usize,
        intermediate: usize,
    ) -> Result<Option<collective::Symmetric>> {
        if self.is_drafter {
            dspark_mega_moe_buffer(
                Axis::Experts,
                experts,
                held,
                hidden,
                intermediate,
                self.top,
                1,
            )
        } else {
            mega_moe_buffer(
                Axis::Experts,
                experts,
                held,
                hidden,
                intermediate,
                self.top,
                1,
            )
        }
    }

    /// Reserves this layer's `Axis::Experts` DeepGEMM MegaMoE symmetric buffer and computes the
    /// exact `sym.unicast` staging offsets + dynamic `block_m` for zero-copy direct-write from the
    /// preceding norm/quant and router kernels. Returns `Ok(None)` when this layer does not use
    /// MegaMoE or under `Target::Meta` where symmetric buffers are not lent.
    pub fn mega_moe_staging(
        &self,
        tokens: usize,
        hidden: usize,
        max_tokens: usize,
    ) -> Result<Option<(collective::Symmetric, MegaMoeInputOffsets)>> {
        let ExpertWeights::Mega(mega) = &self.weights else {
            return Ok(None);
        };
        let held = self.held.len();
        let intermediate = mega.l2_weights.width() * 2;
        let Some(sym) = self
            .mega_buffer(self.physical_experts, held, hidden, intermediate)?
            .filter(|s| {
                s.ranks as usize * held == self.physical_experts
                    && s.rank as usize * held == self.held.start
            })
        else {
            return Ok(None);
        };
        let eff_max_tokens = if self.is_drafter {
            DSPARK_MEGA_MOE_MAX_TOKENS
        } else {
            max_tokens
        };
        let offsets = mega_moe_input_offsets(
            sym.ranks as usize,
            held,
            tokens,
            hidden,
            self.top,
            eff_max_tokens,
        );
        Ok(Some((sym, offsets)))
    }

    /// Computes local top-k routing and writes `(i64 topk_idx, f32 topk_weights)` directly into
    /// DeepGEMM MegaMoE's `sym.unicast` buffer with `live` padding-row masking, fixed-VA `slots`
    /// mapping, and logical `expert_load` accounting via `RouterPhase::MegaStage` (`phase = 9`).
    /// Always reads `self.slots` so in-epoch `CommitExperts` weight/slot rebinds take effect
    /// without CUDA graph recapture.
    pub fn try_stage_mega_routes(
        &self,
        x: &Tensor,
        sym: &mut collective::Symmetric,
        offsets: MegaMoeInputOffsets,
        live: Option<&Tensor>,
    ) -> Result<bool> {
        let tokens = x.len();
        let hidden = x.width();
        let experts = self.gate.len();
        let held = self.held.len();
        if !router_mega_stage_fits(
            tokens,
            hidden,
            experts,
            self.physical_experts,
            self.top,
            self.held.start,
            held,
            x,
            &self.gate,
            &self.bias,
        )? {
            return Ok(false);
        }
        let mut load = if !self.block.is_empty() {
            hlse::compute::expert_load(&self.block)?
        } else {
            Tensor::unbound()
        };
        launch_router_mega_stage(
            x,
            &self.gate,
            &self.bias,
            sym,
            live,
            Some(&self.slots),
            load.is_bound().then_some(&mut load),
            offsets,
            self.held.start,
            held,
            self.top,
            self.scale,
        )?;
        Ok(true)
    }

    /// Executes a DeepGEMM MegaMoE layer whose inputs were already written directly into
    /// `sym.unicast` as indicated by `staged_flags` (`MEGA_MOE_STAGED_ACTS`,
    /// `MEGA_MOE_STAGED_TOPK`). When `MEGA_MOE_STAGED_TOPK` is unset, routes `x` into temporary
    /// `(ids, weights)` and lets `mega_moe_sm100` stage only the compact top-k metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_mega_staged<F>(
        &self,
        x: &Tensor,
        x_codes: Option<&Tensor>,
        x_scales: Option<&Tensor>,
        mut sym: collective::Symmetric,
        staged_flags: u32,
        max_tokens: usize,
        before_combine: F,
    ) -> Result<Partial>
    where
        F: FnOnce() -> Result<()>,
    {
        let ExpertWeights::Mega(mega) = &self.weights else {
            return Err(Error::new(
                "forward_mega_staged called on non-MegaMoE layer",
            ));
        };
        let tokens = x.len();
        let hidden = x.width();
        let (top, held) = (self.top, self.held.len());
        let experts = self.gate.len();
        let topk_staged = (staged_flags & MEGA_MOE_STAGED_TOPK) != 0;
        let routed_pair = if topk_staged {
            None
        } else {
            Some(self.route_ids_weights(x, tokens, hidden, experts, top, held)?)
        };
        let live = if self.is_drafter {
            Tensor::unbound()
        } else {
            hlse::compute::live_rows()?
        };
        let eff_max_tokens = if self.is_drafter {
            DSPARK_MEGA_MOE_MAX_TOKENS
        } else {
            max_tokens
        };
        let mut routed_out = x.like();
        launch_mega_moe(
            MegaMoEArgs {
                x_codes,
                x_scales,
                ids: routed_pair.as_ref().map(|(ids, _)| ids),
                weights: routed_pair.as_ref().map(|(_, w)| w),
                live: live.is_bound().then_some(&live),
                top,
                staged_flags,
                max_tokens: eff_max_tokens,
                l1_weights: &mega.l1_weights,
                l1_scales: &mega.l1_scales,
                l2_weights: &mega.l2_weights,
                l2_scales: &mega.l2_scales,
                shared_l1_weights: Some(&mega.shared_l1_weights),
                shared_l1_scales: Some(&mega.shared_l1_scales),
                shared_l2_weights: Some(&mega.shared_l2_weights),
                shared_l2_scales: Some(&mega.shared_l2_scales),
                out: &mut routed_out,
            },
            &mut sym,
        )?;
        drop((routed_pair, live));
        before_combine()?;
        Ok(Partial::Rows(routed_out))
    }

    /// Computes local `(ids: [tokens, top] U32, weights: [tokens, top] F32)` routes for `DEP`.
    fn route_ids_weights(
        &self,
        x: &Tensor,
        tokens: usize,
        hidden: usize,
        experts: usize,
        top: usize,
        held: usize,
    ) -> Result<(Tensor, Tensor)> {
        let mut ids = Tensor::temporary(&[tokens, top], DType::U32);
        let mut weights = Tensor::temporary(&[tokens, top], DType::F32);
        let held_clamped = held.min(experts);
        let use_router_overlap = router_is_overlapped(
            tokens,
            hidden,
            experts,
            top,
            0..held_clamped,
            x,
            (&self.gate, &self.bias),
        )? || (x.dtype() == DType::Bf16
            && self.gate.dtype() == DType::Bf16
            && router_route_align_is_overlapped(
                tokens,
                hidden,
                experts,
                top,
                0,
                held_clamped,
                &self.bias,
            )?);
        let direct_ids_weights = use_router_overlap
            && ((tokens <= 8 && hidden == 5120 && matches!(experts, 128 | 384))
                || (tokens > 8 && hidden.is_multiple_of(64) && experts.is_multiple_of(8)));
        if direct_ids_weights {
            let live = hlse::compute::live_rows()?;
            let mut load = if !self.block.is_empty() {
                hlse::compute::expert_load(&self.block)?
            } else {
                Tensor::unbound()
            };
            let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
            let (mut partials, mut counters) = router_scratch();
            call::<RouterOverlap>(RouterOverlapArgs {
                x,
                weight: &self.gate,
                bias: &self.bias,
                logits: &mut logits,
                routes: &mut ids,
                aligned: &mut weights,
                partials: &mut partials,
                counters: &mut counters,
                live: live.is_bound().then_some(&live),
                slots: Some(&self.slots),
                load: load.is_bound().then_some(&mut load),
                first: self.held.start,
                held,
                scale: self.scale,
                phase: RouterPhase::IdsWeights,
            })?;
            drop((logits, partials, counters, live, load));
        } else {
            let mut routes = Tensor::temporary(&[tokens, 2 * top], DType::I32);
            if use_router_overlap {
                let grouping = Grouping::new(tokens * top, held_clamped);
                let mut dummy_aligned = Tensor::temporary(&[grouping.elements()], DType::I32);
                let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
                let (mut partials, mut counters) = router_scratch();
                call::<RouterOverlap>(RouterOverlapArgs {
                    x,
                    weight: &self.gate,
                    bias: &self.bias,
                    logits: &mut logits,
                    routes: &mut routes,
                    aligned: &mut dummy_aligned,
                    partials: &mut partials,
                    counters: &mut counters,
                    live: None,
                    slots: None,
                    load: None,
                    first: 0,
                    held: held_clamped,
                    scale: self.scale,
                    phase: RouterPhase::RoutesOnly,
                })?;
                drop((dummy_aligned, logits, partials, counters));
            } else {
                let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
                call::<Gemm>(GemmArgs::nxk(x, &self.gate, &mut logits))?;
                call::<Route>(RouteArgs {
                    logits: &logits,
                    bias: &self.bias,
                    scale: self.scale,
                    out: &mut routes,
                })?;
                drop(logits);
            }
            launch_unpack_routes(&routes, Some(&self.slots), &mut ids, &mut weights)?;
            drop(routes);
        }
        Ok((ids, weights))
    }

    /// The block over BF16 `x` and pre-quantized MXFP8 `(x_codes, x_scales)`, returning this TP
    /// rank's pre-allreduce output so the caller can fuse `AllReduce` into hyper-connection
    /// post+reduce+norm+quant: BF16 rows, or, on TP > 1 with `hidden == 5120` where the down
    /// projection lands beside the shared expert's output, a [`RoutedSum`] the fused collective
    /// sums. Invokes `before_combine` right after `ExpertDown` (before
    /// `SharedUpSwigluQuant`/`SharedDownCombine` or `Combine`) so an overlapped spread stream
    /// joins without breaking the `SharedDownCombine` -> Lamport PDL edge.
    pub fn forward_quantized_local<F>(
        &self,
        x: &Tensor,
        x_codes: &Tensor,
        x_scales: &Tensor,
        before_combine: F,
    ) -> Result<Partial>
    where
        F: FnOnce() -> Result<()>,
    {
        self.forward_quantized_local_with_max_tokens(
            x,
            x_codes,
            x_scales,
            crate::kernels::MEGA_MOE_MAX_TOKENS,
            before_combine,
        )
    }

    pub fn forward_quantized_local_with_max_tokens<F>(
        &self,
        x: &Tensor,
        x_codes: &Tensor,
        x_scales: &Tensor,
        mega_max_tokens: usize,
        before_combine: F,
    ) -> Result<Partial>
    where
        F: FnOnce() -> Result<()>,
    {
        if self.exchanges {
            return self.forward_exchanged(x, x_codes, x_scales, mega_max_tokens, before_combine);
        }

        let ExpertWeights::Standard(std) = &self.weights else {
            return Err(Error::new(
                "MegaMoE weights are only valid on exchanged DEP MoE layers",
            ));
        };
        let tokens = x.len();
        let hidden = x.width();
        let (top, held) = (self.top, self.held.len());
        let experts = self.gate.len();
        let grouping = Grouping::new(tokens * top, held);
        let intermediate = std.down.0.width() * 2;
        let shared_inter = std.shared_up_gate.features() / 2;

        let shared_fused = if matches!(top, 3 | 6)
            && hidden.is_multiple_of(128)
            && shared_inter.is_multiple_of(64)
            && let (Some((su_w, su_s)), Some((sd_w, sd_s))) = (
                std.shared_up_gate.quantized_parts(),
                std.shared_down.quantized_parts(),
            ) {
            Some((su_w, su_s, sd_w, sd_s))
        } else {
            None
        };

        let mut routes = Tensor::temporary(&[tokens, 2 * top], DType::I32);
        let mut aligned = Tensor::temporary(&[grouping.elements()], DType::I32);
        let mut up_work_ctr: Option<Tensor> = None;
        let mut shared_ready: Option<(Tensor, Tensor)> = None;
        let mut shared_out_ready: Option<Tensor> = None;
        // The shared expert started beside the forward (`start_shared_expert`, or
        // `start_shared_down` over an activation the forward computed): its gated activation and
        // FP32 output, declared before the launch that holds them until it is waited for.
        let mut shared_buffers: Option<(Tensor, Tensor, Tensor)> = None;
        let mut shared_started: Option<Started<'_>> = None;
        let mut down_buffers: Option<(Tensor, Tensor, Tensor)> = None;
        let mut down_started: Option<Started<'_>> = None;
        let mut before_combine = Some(before_combine);

        let overlap_router = self.identity_slots
            && shared_fused.is_some()
            && router_is_overlapped(
                tokens,
                hidden,
                experts,
                top,
                self.held.clone(),
                x,
                (&self.gate, &self.bias),
            )?;

        let overlap_route_align = !overlap_router
            && self.identity_slots
            && shared_fused.is_some()
            && router_route_align_is_overlapped(
                tokens,
                hidden,
                experts,
                top,
                self.held.start,
                held,
                &self.bias,
            )?;

        let overlap_shared = match shared_fused {
            Some((su_w, su_s, sd_w, sd_s)) => shared_is_overlapped(
                tokens,
                hidden,
                shared_inter,
                top,
                (x_codes, x_scales),
                (su_w, su_s),
                (sd_w, sd_s),
            )?,
            None => false,
        };

        // When the shared expert is not started whole beside the forward (`!overlap_shared`) and
        // `ExpertDownAccum` serves this expert layout, skip BF16 `products`: the shared expert's
        // FP32 `accum_f32` and the routed experts' FP32 rows ([`Self::down_onto_shared`]) are
        // summed in route order by their consumer. When `overlap_shared_down` is active,
        // `SharedUpSwigluQuant` writes linear 2D `[tokens, inter / 32]` UE8M0 scales and
        // `SharedDown -> accum_f32` runs concurrently with `ExpertUp` (`start_shared_down`);
        // otherwise `sh_scales` is pre-swizzled into 1D `128x4 VEC32_UE8M0` for cuBLASLt
        // `Mxfp8Gemm`.
        let use_down_accum = self.all_local
            && !overlap_shared
            && x.dtype() == DType::Bf16
            && shared_fused.is_some()
            && supports_down_accum(held, hidden, intermediate, top, grouping.tile);
        let overlap_shared_down = (use_down_accum || (!self.all_local && !overlap_shared))
            && (overlap_router || overlap_route_align)
            && match shared_fused {
                Some((_, _, sd_w, sd_s)) => {
                    shared_down_is_overlapped(tokens, hidden, shared_inter, top, sd_w, sd_s)?
                }
                None => false,
            };
        let alloc_sh_scales = || {
            if (use_down_accum || !self.all_local) && !overlap_shared_down {
                Tensor::temporary(
                    &[tokens.next_multiple_of(128) * (shared_inter / 32).next_multiple_of(4)],
                    DType::E8m0,
                )
            } else {
                Tensor::temporary(&[tokens, shared_inter / 32], DType::E8m0)
            }
        };

        // Up to 48 tokens with the shared expert started beside the forward, the routed experts
        // run upstream's 8-row chain ([`RoutedExperts`]), which groups the rows by expert itself
        // from `routes`: the router then builds no `Grouping` tile layout (`phase = 6`, or no
        // `Align` after the fallback route).
        let routed_chain = self.all_local
            && self.identity_slots
            && overlap_shared
            && x.dtype() == DType::Bf16
            && supports_routed_experts(
                tokens,
                top,
                held,
                hidden,
                intermediate,
                std.up_gate.1.shape().len() == 4,
            );

        // At 1-8 tokens the router's one-cluster top-k also writes the chain's route record
        // (`phase = 7`, upstream's gate_route slot), so the chain's GEMM1 follows the router
        // directly. `aligned` then holds that record instead of the tile layout.
        let record_in_router = routed_chain
            && router_records(tokens, hidden, experts, top, held)
            && (overlap_router || (overlap_route_align && self.gate.dtype() == DType::Bf16));
        if record_in_router {
            aligned = Tensor::temporary(&[routed_record_len(tokens, top, held)], DType::I32);
        }

        if let (true, Some((su_w, su_s, sd_w, sd_s))) = (overlap_shared, shared_fused) {
            // Start the full non-TMEM MXFP8 shared expert (`SharedUpSwigluQuant + SharedDown ->
            // FP32 shared_out`) beside the forward; the launch holds `sh_codes`, `sh_scales` and
            // `shared_out` until it is waited for before `ExpertDown`.
            //
            // It starts BEFORE `RouterOverlap(phase=2)` at every `tokens <= 128` (BS=1..32), so it
            // overlaps both `Router` and `ExpertUp` and finishes before `ExpertUp` ends even on
            // skewed layers. At `65 <= tokens <= 128` both use tensor memory (the shared expert's
            // `<= 20`-CTA 128-column `tcgen05`, the router's 32-column gate), and their shared
            // memory (59,392 B and 83,200 B of a 233,472 B SM) caps the columns resident on an SM
            // at 384 of 512, so the two cannot exhaust tensor memory together.
            let route_on_stream =
                |routes: &mut Tensor, aligned: &mut Tensor| -> Result<Option<Tensor>> {
                    if overlap_router
                        || (overlap_route_align
                            && x.dtype() == DType::Bf16
                            && self.gate.dtype() == DType::Bf16)
                    {
                        // Synchronous PDL `gate + route + align` on the main stream (uses main-stream
                        // 2D-TMA `tcgen05` W128xX32 split-K `gate` when `tokens > 64`). Its zeroed
                        // `counters` buffer carries `counters[32] == 0` straight into dynamic
                        // `ExpertUp` with no extra memset or static allocation.
                        let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
                        let (mut partials, mut counters) = router_scratch();
                        call::<RouterOverlap>(RouterOverlapArgs {
                            x,
                            weight: &self.gate,
                            bias: &self.bias,
                            logits: &mut logits,
                            routes,
                            aligned,
                            partials: &mut partials,
                            counters: &mut counters,
                            live: None,
                            slots: None,
                            load: None,
                            first: self.held.start,
                            held,
                            scale: self.scale,
                            phase: if record_in_router {
                                RouterPhase::RouteRecord
                            } else if routed_chain {
                                RouterPhase::RoutesOnly
                            } else {
                                RouterPhase::GateRouteAlign
                            },
                        })?;
                        drop(logits);
                        Ok(Some(counters))
                    } else {
                        let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
                        call::<Gemm>(GemmArgs::nxk(x, &self.gate, &mut logits))?;
                        call::<Route>(RouteArgs {
                            logits: &logits,
                            bias: &self.bias,
                            scale: self.scale,
                            out: routes,
                        })?;
                        drop(logits);
                        if !self.identity_slots {
                            launch_remap_routes(routes, &self.slots)?;
                        }
                        if !routed_chain {
                            call::<Align>(AlignArgs {
                                routes,
                                first: self.held.start,
                                held,
                                out: aligned,
                            })?;
                        }
                        Ok(None)
                    }
                };

            let (sh_codes, sh_scales, shared_out) = shared_buffers.insert((
                Tensor::temporary(&[tokens, shared_inter], DType::Fp8),
                Tensor::temporary(&[tokens, shared_inter / 32], DType::E8m0),
                Tensor::temporary(&[tokens, hidden], DType::F32),
            ));
            shared_started = Some(start_shared_expert(SharedOverlapArgs {
                x_codes,
                x_scales,
                up_weight: su_w,
                up_scale: su_s,
                down_weight: sd_w,
                down_scale: sd_s,
                sh_codes,
                sh_scales,
                shared_out,
                top,
                limit: self.limit,
            })?);
            up_work_ctr = route_on_stream(&mut routes, &mut aligned)?;
        } else if let (true, Some((su_w, su_s, _, _))) = (overlap_router, shared_fused) {
            // Fallback when the router runs started beside the forward while the forward runs
            // TMEM `SharedUpSwigluQuant` concurrently.
            let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
            let (mut partials, mut counters) = router_scratch();
            let router = start_router(RouterOverlapArgs {
                x,
                weight: &self.gate,
                bias: &self.bias,
                logits: &mut logits,
                routes: &mut routes,
                aligned: &mut aligned,
                partials: &mut partials,
                counters: &mut counters,
                live: None,
                slots: None,
                load: None,
                first: self.held.start,
                held,
                scale: self.scale,
                phase: RouterPhase::OverlapGateRouteAlign,
            })?;
            let mut sh_codes = Tensor::temporary(&[tokens, shared_inter], DType::Fp8);
            let mut sh_scales = alloc_sh_scales();
            call::<SharedUpSwigluQuant>(SharedUpSwigluQuantArgs {
                codes: x_codes,
                scales: x_scales,
                weight: su_w,
                w_scale: su_s,
                limit: self.limit,
                h_codes: &mut sh_codes,
                h_scales: &mut sh_scales,
            })?;
            router.map(Started::wait).transpose()?;
            drop(logits);
            up_work_ctr = Some(counters);
            shared_ready = Some((sh_codes, sh_scales));
            if let Some(wait_spread) = before_combine.take() {
                wait_spread()?;
            }
        } else if let (true, Some((su_w, su_s, _, _))) = (overlap_route_align, shared_fused) {
            // BS=32/64 hybrid (`65 <= tokens <= 256`, when the started shared expert is not
            // active): run main-stream PDL 2D-TMA `tcgen05` (`W128xX32`) split-K `gate`
            // (`phase = 4`, zero TMEM beside the forward) directly into L2-resident partials,
            // then start the non-TMEM 1-launch `route_align_sk` (`phase = 5`) beside TMEM
            // `SharedUpSwigluQuant` on the forward's stream. The gate and the reduce read the same
            // split-K scratch.
            let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
            let (mut partials, mut counters) = router_scratch();
            let split_gate = x.dtype() == DType::Bf16
                && self.gate.dtype() == DType::Bf16
                && hidden.is_multiple_of(64)
                && tokens * experts.next_multiple_of(128) <= ROUTER_PARTIALS;
            if split_gate {
                call::<RouterOverlap>(RouterOverlapArgs {
                    x,
                    weight: &self.gate,
                    bias: &self.bias,
                    logits: &mut logits,
                    routes: &mut routes,
                    aligned: &mut aligned,
                    partials: &mut partials,
                    counters: &mut counters,
                    live: None,
                    slots: None,
                    load: None,
                    first: self.held.start,
                    held,
                    scale: self.scale,
                    phase: RouterPhase::SplitKGate,
                })?;
            } else {
                call::<Gemm>(GemmArgs::nxk(x, &self.gate, &mut logits))?;
            }
            let router = start_router(RouterOverlapArgs {
                x,
                weight: &self.gate,
                bias: &self.bias,
                logits: &mut logits,
                routes: &mut routes,
                aligned: &mut aligned,
                partials: &mut partials,
                counters: &mut counters,
                live: None,
                slots: None,
                load: None,
                first: self.held.start,
                held,
                scale: self.scale,
                phase: if split_gate {
                    RouterPhase::OverlapSplitKReduce
                } else {
                    RouterPhase::OverlapRouteAlign
                },
            })?;
            let mut sh_codes = Tensor::temporary(&[tokens, shared_inter], DType::Fp8);
            let mut sh_scales = alloc_sh_scales();
            call::<SharedUpSwigluQuant>(SharedUpSwigluQuantArgs {
                codes: x_codes,
                scales: x_scales,
                weight: su_w,
                w_scale: su_s,
                limit: self.limit,
                h_codes: &mut sh_codes,
                h_scales: &mut sh_scales,
            })?;
            router.map(Started::wait).transpose()?;
            drop(logits);
            up_work_ctr = Some(counters);
            shared_ready = Some((sh_codes, sh_scales));
            if tokens <= SHARED_OVERLAP_MAX_TOKENS
                && let Some(wait_spread) = before_combine.take()
            {
                wait_spread()?;
            }
        } else {
            let mut logits = Tensor::temporary(&[tokens, experts], DType::F32);
            call::<Gemm>(GemmArgs::nxk(x, &self.gate, &mut logits))?;
            call::<Route>(RouteArgs {
                logits: &logits,
                bias: &self.bias,
                scale: self.scale,
                out: &mut routes,
            })?;
            drop(logits);
            if !self.identity_slots {
                launch_remap_routes(&mut routes, &self.slots)?;
            }
            call::<Align>(AlignArgs {
                routes: &routes,
                first: self.held.start,
                held,
                out: &mut aligned,
            })?;
        }

        // At BS=64 (`overlap_shared_down`), `(sh_codes, sh_scales)` are already ready from the
        // `RouterOverlap(phase=4) + SharedUpSwigluQuant` branch above: start ONLY the `20`-CTA
        // `tcgen05` `SharedDown -> accum_f32` beside the forward right before `ExpertUp`; the
        // launch holds `(sh_codes, sh_scales, accum_f32)` until it is waited for before
        // `ExpertDownAccum`.
        if overlap_shared_down
            && let (Some((sh_codes, sh_scales)), Some((su_w, su_s, sd_w, sd_s))) =
                (shared_ready.take(), shared_fused)
        {
            let (sh_codes, sh_scales, accum_f32) = down_buffers.insert((
                sh_codes,
                sh_scales,
                Tensor::temporary(&[tokens, hidden], DType::F32),
            ));
            down_started = Some(start_shared_down(SharedOverlapArgs {
                x_codes,
                x_scales,
                up_weight: su_w,
                up_scale: su_s,
                down_weight: sd_w,
                down_scale: sd_s,
                sh_codes,
                sh_scales,
                shared_out: accum_f32,
                top,
                limit: self.limit,
            })?);
        }

        // The routed chain ([`RoutedExperts`]: route kernel, GEMM1, GEMM2 back to back under PDL
        // in 8-row tiles; no route kernel when the router wrote the record), its FP32 route rows
        // summed onto the shared expert's output in route order. The started shared expert (and
        // `ffn_spread`) is waited for after the chain, so nothing stands between its launches.
        if routed_chain {
            drop(up_work_ctr);
            let unbound = Tensor::unbound();
            let mut routed = Tensor::temporary(&[tokens * top, hidden], DType::F32);
            call::<RoutedExperts>(RoutedExpertsArgs {
                codes: x_codes,
                scales: x_scales,
                routes: &routes,
                record: if record_in_router { &aligned } else { &unbound },
                up_gate: &std.up_gate.0,
                up_scale: &std.up_gate.1,
                down: &std.down.0,
                down_scale: &std.down.1,
                first: self.held.start,
                limit: self.limit,
                out: &mut routed,
            })?;
            drop((routes, aligned));
            if let Some(wait_spread) = before_combine.take() {
                wait_spread()?;
            }
            // Waiting consumes the launch, whose borrow of `shared_buffers` ends there.
            shared_started.map(Started::wait).transpose()?;
            let Some((sh_codes, sh_scales, shared_out)) = shared_buffers.take() else {
                return Err(Error::new("a started shared expert holds no buffers"));
            };
            drop((sh_codes, sh_scales));
            return self.onto_shared(shared_out, routed);
        }

        let mut h_codes = Tensor::temporary(&[grouping.capacity, intermediate], DType::Fp8);
        let mut h_scales = Tensor::temporary(&[grouping.capacity, intermediate / 32], DType::E8m0);
        let mut work_ctr = up_work_ctr.unwrap_or_else(|| Tensor::temporary(&[1], DType::U32));
        call::<ExpertUp>(ExpertUpArgs {
            codes: x_codes,
            scales: x_scales,
            aligned: &aligned,
            routes: &routes,
            up_gate: &std.up_gate.0,
            scale: &std.up_gate.1,
            limit: self.limit,
            h_codes: &mut h_codes,
            h_scales: &mut h_scales,
            work_ctr: &mut work_ctr,
        })?;
        drop(work_ctr);

        if use_down_accum && let Some((su_w, su_s, _, _)) = shared_fused {
            if let Some(wait_spread) = before_combine.take() {
                wait_spread()?;
            }
            // Waiting consumes the launch, whose borrow of `down_buffers` ends there.
            let accum_f32 = if down_started.map(Started::wait).transpose()?.is_some() {
                let Some((sh_codes, sh_scales, accum_f32)) = down_buffers.take() else {
                    return Err(Error::new(
                        "a started shared down projection holds no buffers",
                    ));
                };
                drop((sh_codes, sh_scales));
                accum_f32
            } else if shared_ready.is_none() && tokens > crate::kernels::BLOCK_LINEAR_MAX_ROWS {
                // Above `BLOCK_LINEAR_MAX_ROWS`, arithmetic intensity favors 2SM cuBLASLt
                // `Mxfp8Gemm` + streaming `SwigluQuant` + 2SM `Mxfp8Gemm` over 1SM
                // `SharedUpSwigluQuant`.
                self.shared(std, x_codes, x_scales)?
            } else {
                let (sh_codes, sh_scales) = match shared_ready {
                    Some(ready) => ready,
                    None => {
                        let mut sh_codes = Tensor::temporary(&[tokens, shared_inter], DType::Fp8);
                        let mut sh_scales = alloc_sh_scales();
                        call::<SharedUpSwigluQuant>(SharedUpSwigluQuantArgs {
                            codes: x_codes,
                            scales: x_scales,
                            weight: su_w,
                            w_scale: su_s,
                            limit: self.limit,
                            h_codes: &mut sh_codes,
                            h_scales: &mut sh_scales,
                        })?;
                        (sh_codes, sh_scales)
                    }
                };
                let accum_f32 =
                    std.shared_down
                        .local_quantized_input(&sh_codes, &sh_scales, 1, DType::F32)?;
                drop((sh_codes, sh_scales));
                accum_f32
            };
            let out = self.down_onto_shared(std, &h_codes, &h_scales, &aligned, accum_f32)?;
            drop((h_codes, h_scales, aligned, routes));
            return Ok(out);
        }

        // Wait for the started shared expert (and `ffn_spread` via `before_combine`) BEFORE the
        // down projection so `shared_out` (`[tokens, hidden]` FP32) is visible and the trailing
        // Blackwell PDL chain into `LamportAllReduce` remains unbroken. Waiting consumes the
        // launch, whose borrow of `shared_buffers` ends there.
        if shared_started.map(Started::wait).transpose()?.is_some() {
            let Some((sh_codes, sh_scales, shared_out)) = shared_buffers.take() else {
                return Err(Error::new("a started shared expert holds no buffers"));
            };
            drop((sh_codes, sh_scales));
            // `shared_out` is already unrounded FP32 `[tokens, hidden]` hot in L2: when
            // `ExpertDownAccum` serves this expert layout, sum the routed experts' FP32 rows onto
            // it in route order ([`Self::down_onto_shared`]), eliminating `[tokens * top, hidden]`
            // BF16 `products`, `SharedOverlapCombine`, and both intermediate BF16 roundings.
            if self.all_local
                && x.dtype() == DType::Bf16
                && supports_down_accum(held, hidden, intermediate, top, grouping.tile)
            {
                if let Some(wait_spread) = before_combine.take() {
                    wait_spread()?;
                }
                let out = self.down_onto_shared(std, &h_codes, &h_scales, &aligned, shared_out)?;
                drop((h_codes, h_scales, aligned, routes));
                return Ok(out);
            }
            shared_out_ready = Some(shared_out);
            // When `ExpertDown`'s expert M-tiles fit inside its co-resident CTA capacity, join the
            // auxiliary spread now so `ExpertDown -> SharedOverlapCombine` stays back-to-back.
            if expert_down_joins_before(grouping, device_sms()?)
                && let Some(wait_spread) = before_combine.take()
            {
                wait_spread()?;
            }
        } else if !use_down_accum && down_started.map(Started::wait).transpose()?.is_some() {
            let Some((sh_codes, sh_scales, shared_out)) = down_buffers.take() else {
                return Err(Error::new(
                    "a started shared down projection holds no buffers",
                ));
            };
            drop((sh_codes, sh_scales));
            shared_out_ready = Some(shared_out);
            if expert_down_joins_before(grouping, device_sms()?)
                && let Some(wait_spread) = before_combine.take()
            {
                wait_spread()?;
            }
        }

        let mut products = Tensor::temporary(
            &[tokens * top, hidden],
            if self.all_local {
                DType::Bf16
            } else {
                DType::F32
            },
        );
        call::<ExpertDown>(ExpertDownArgs {
            h_codes: &h_codes,
            h_scales: &h_scales,
            aligned: &aligned,
            down: &std.down.0,
            scale: &std.down.1,
            out: &mut products,
        })?;
        drop((h_codes, h_scales, aligned));
        if let Some(wait_spread) = before_combine.take() {
            wait_spread()?;
        }

        let mut out = if !self.all_local && self.reduces {
            Tensor::temporary(&[tokens, hidden], DType::F32)
        } else {
            x.like()
        };
        if !self.all_local {
            // TEP / expert-sharded path: only routes belonging to `self.held` were computed into
            // FP32 `products`; sum strictly those local routes plus this rank's shared-expert FP32
            // output in FP32 so cross-rank reduction (`Axis::Tensor`) completes before the single
            // BF16 rounding (preventing BF16 catastrophic cancellation across opposite-sign
            // expert partials).
            let shared_out = if let Some(shared_out) = shared_out_ready {
                shared_out
            } else if let Some((sh_codes, sh_scales)) = shared_ready {
                let s =
                    std.shared_down
                        .local_quantized_input(&sh_codes, &sh_scales, 1, DType::F32)?;
                drop((sh_codes, sh_scales));
                s
            } else {
                self.shared(std, x_codes, x_scales)?
            };
            if capability_at_least(10, 0)?
                && matches!(top, 3 | 6)
                && hidden.is_multiple_of(8)
                && matches!(out.dtype(), DType::Bf16 | DType::F32)
            {
                launch_combine_masked(
                    &products,
                    &routes,
                    Some(&shared_out),
                    None,
                    self.held.start,
                    held,
                    &mut out,
                )?;
            } else {
                call::<Combine>(CombineArgs {
                    products: &products,
                    routes: &routes,
                    shared: &shared_out,
                    first: self.held.start,
                    held,
                    out: &mut out,
                })?;
            }
            drop((products, routes, shared_out));
        } else if let Some(shared_out) = shared_out_ready {
            call::<SharedOverlapCombine>(SharedOverlapCombineArgs {
                shared_out: &shared_out,
                products: &products,
                top,
                out: &mut out,
            })?;
            drop((shared_out, products, routes));
        } else if let Some((su_w, su_s, sd_w, sd_s)) = shared_fused {
            if shared_ready.is_none()
                && tokens > crate::kernels::BLOCK_LINEAR_MAX_ROWS
                && capability_at_least(10, 0)?
            {
                // Above `BLOCK_LINEAR_MAX_ROWS`, route both shared-expert projections through 2SM
                // cuBLASLt `Mxfp8Gemm` (with load-arranged weight scales and 1D pre-swizzled
                // `SwigluQuant` scales) and fuse the FP32 shared output with BF16 routed products
                // in streaming `SharedOverlapCombine`.
                let shared_out = self.shared(std, x_codes, x_scales)?;
                call::<SharedOverlapCombine>(SharedOverlapCombineArgs {
                    shared_out: &shared_out,
                    products: &products,
                    top,
                    out: &mut out,
                })?;
                drop((shared_out, products, routes));
            } else {
                let (sh_codes, sh_scales) = match shared_ready {
                    Some(ready) => ready,
                    None => {
                        let mut sh_codes = Tensor::temporary(&[tokens, shared_inter], DType::Fp8);
                        let mut sh_scales =
                            Tensor::temporary(&[tokens, shared_inter / 32], DType::E8m0);
                        call::<SharedUpSwigluQuant>(SharedUpSwigluQuantArgs {
                            codes: x_codes,
                            scales: x_scales,
                            weight: su_w,
                            w_scale: su_s,
                            limit: self.limit,
                            h_codes: &mut sh_codes,
                            h_scales: &mut sh_scales,
                        })?;
                        (sh_codes, sh_scales)
                    }
                };
                call::<SharedDownCombine>(SharedDownCombineArgs {
                    h_codes: &sh_codes,
                    h_scales: &sh_scales,
                    weight: sd_w,
                    w_scale: sd_s,
                    products: &products,
                    top,
                    out: &mut out,
                })?;
                drop((sh_codes, sh_scales, products, routes));
            }
        } else {
            let shared = self.shared(std, x_codes, x_scales)?;
            call::<Combine>(CombineArgs {
                products: &products,
                routes: &routes,
                shared: &shared,
                first: self.held.start,
                held,
                out: &mut out,
            })?;
            drop((products, routes, shared));
        }
        Ok(Partial::Rows(out))
    }

    /// `DEP` (`ExpertUnion`) MoE path: routes local tokens, exchanges tokens across
    /// `Axis::Experts` via `collective::dispatch`/`combine`, runs native `sm_100a` `Align` +
    /// `ExpertUp(2304)` + `ExpertDown(2304)` + masked combine respecting `dispatched.live`, and
    /// adds the local shared expert (with zero `Axis::Tensor` all-reduce when `tensor == 1`).
    fn forward_exchanged<F>(
        &self,
        x: &Tensor,
        x_codes: &Tensor,
        x_scales: &Tensor,
        mega_max_tokens: usize,
        before_combine: F,
    ) -> Result<Partial>
    where
        F: FnOnce() -> Result<()>,
    {
        let tokens = x.len();
        let hidden = x.width();
        let (top, held) = (self.top, self.held.len());
        let experts = self.gate.len();

        let mut shared_buffers: Option<(Tensor, Tensor, Tensor)> = None;
        let mut shared_started: Option<Started<'_>> = None;
        if let ExpertWeights::Standard(std) = &self.weights {
            let shared_inter = std.shared_up_gate.features() / 2;
            let shared_fused = if matches!(top, 3 | 6)
                && hidden.is_multiple_of(128)
                && shared_inter.is_multiple_of(64)
                && let (Some((su_w, su_s)), Some((sd_w, sd_s))) = (
                    std.shared_up_gate.quantized_parts(),
                    std.shared_down.quantized_parts(),
                ) {
                Some((su_w, su_s, sd_w, sd_s))
            } else {
                None
            };
            let overlap_shared = match shared_fused {
                Some((su_w, su_s, sd_w, sd_s)) => shared_is_overlapped(
                    tokens,
                    hidden,
                    shared_inter,
                    top,
                    (x_codes, x_scales),
                    (su_w, su_s),
                    (sd_w, sd_s),
                )?,
                None => false,
            };
            if let (true, Some((su_w, su_s, sd_w, sd_s))) = (overlap_shared, shared_fused) {
                let (sh_codes, sh_scales, shared_out) = shared_buffers.insert((
                    Tensor::temporary(&[tokens, shared_inter], DType::Fp8),
                    Tensor::temporary(&[tokens, shared_inter / 32], DType::E8m0),
                    Tensor::temporary(&[tokens, hidden], DType::F32),
                ));
                shared_started = Some(start_shared_expert(SharedOverlapArgs {
                    x_codes,
                    x_scales,
                    up_weight: su_w,
                    up_scale: su_s,
                    down_weight: sd_w,
                    down_scale: sd_s,
                    sh_codes,
                    sh_scales,
                    shared_out,
                    top,
                    limit: self.limit,
                })?);
            }
        }

        // 1. Local routing -> `(ids: [tokens, top] U32, weights: [tokens, top] F32)`.
        let (ids, weights) = self.route_ids_weights(x, tokens, hidden, experts, top, held)?;

        // 2-4. Cross-rank token exchange + local routed experts + partial combine.
        //
        // When `ExpertWeights::Mega` is loaded (Blackwell `sm_100` `DEP` with an `Axis::Experts`
        // symmetric heap), EVERY rank unconditionally enters DeepGEMM's persistent 2SM MegaMoE
        // with in-kernel shared expert (zero cross-rank collective divergence across unequal
        // per-rank token counts). Otherwise run `collective::dispatch_quantized` (or BF16
        // `collective::dispatch`) + `ExpertUp`/`ExpertDown`/`combine` + `self.shared`.
        let mut routed_out = x.like();
        let std = match &self.weights {
            ExpertWeights::Mega(mega) => {
                let intermediate = mega.l2_weights.width() * 2;
                let maybe_sym = self
                    .mega_buffer(self.physical_experts, held, hidden, intermediate)?
                    .filter(|s| {
                        s.ranks as usize * held == self.physical_experts
                            && s.rank as usize * held == self.held.start
                    });
                let Some(mut sym) = maybe_sym else {
                    if !hlse::compute::loads_modules()? {
                        // Meta extent-learning walk (`Target::Meta`) lends no symmetric buffers
                        // and executes no kernels; `routed_out` already holds the `[tokens, hidden]`
                        // BF16 output shape.
                        drop((ids, weights));
                        before_combine()?;
                        return Ok(Partial::Rows(routed_out));
                    }
                    return Err(Error::new(
                        "DeepGEMM MegaMoE weights loaded without matching Axis::Experts \
                         symmetric heap",
                    ));
                };
                let live = if self.is_drafter {
                    Tensor::unbound()
                } else {
                    hlse::compute::live_rows()?
                };
                let eff_max_tokens = if self.is_drafter {
                    DSPARK_MEGA_MOE_MAX_TOKENS
                } else {
                    mega_max_tokens
                };
                launch_mega_moe(
                    MegaMoEArgs {
                        x_codes: Some(x_codes),
                        x_scales: Some(x_scales),
                        ids: Some(&ids),
                        weights: Some(&weights),
                        live: live.is_bound().then_some(&live),
                        top,
                        staged_flags: 0,
                        max_tokens: eff_max_tokens,
                        l1_weights: &mega.l1_weights,
                        l1_scales: &mega.l1_scales,
                        l2_weights: &mega.l2_weights,
                        l2_scales: &mega.l2_scales,
                        shared_l1_weights: Some(&mega.shared_l1_weights),
                        shared_l1_scales: Some(&mega.shared_l1_scales),
                        shared_l2_weights: Some(&mega.shared_l2_weights),
                        shared_l2_scales: Some(&mega.shared_l2_scales),
                        out: &mut routed_out,
                    },
                    &mut sym,
                )?;
                drop((ids, weights, live));
                before_combine()?;
                return Ok(Partial::Rows(routed_out));
            }
            ExpertWeights::Standard(std) => std,
        };
        if capability_at_least(10, 0)?
            && x_codes.dtype() == DType::Fp8
            && x_scales.dtype() == DType::E8m0
            && hidden.is_multiple_of(32)
        {
            let mut dispatched = collective::dispatch_quantized(
                Axis::Experts,
                x_codes,
                x_scales,
                &ids,
                &weights,
                x.dtype(),
            )?;
            drop((ids, weights));

            let received = dispatched.codes.len();
            if received > 0 {
                let live_opt = dispatched.live.is_bound().then_some(&dispatched.live);
                let mut d_routes = Tensor::temporary(&[received, 2 * top], DType::I32);
                let mut work_ctr = Tensor::temporary(&[64], DType::U32);
                let expert_shards = (experts / held.max(1)).max(1);
                let d_grouping = Grouping::for_sharded(received * top, held, expert_shards);
                let pre_aligned =
                    if matches!(top, 3 | 6) && held <= 512 && matches!(d_grouping.tile, 16 | 32) {
                        let mut d_aligned = Tensor::temporary(&[d_grouping.elements()], DType::I32);
                        launch_align_dispatched(
                            &dispatched.ids,
                            &dispatched.weights,
                            live_opt,
                            &mut d_routes,
                            &mut d_aligned,
                            Some(&mut work_ctr),
                            self.held.start,
                            d_grouping,
                        )?;
                        Some(d_aligned)
                    } else {
                        launch_pack_dispatched_routes(
                            &dispatched.ids,
                            &dispatched.weights,
                            live_opt,
                            &mut d_routes,
                            Some(&mut work_ctr),
                        )?;
                        None
                    };
                self.run_exchanged_experts(
                    std,
                    &dispatched.codes,
                    &dispatched.scales,
                    &d_routes,
                    pre_aligned.as_ref(),
                    &mut work_ctr,
                    live_opt,
                    &mut dispatched.sums,
                )?;
                drop((d_routes, pre_aligned, work_ctr));
            }
            collective::combine_quantized(dispatched, &mut routed_out)?;
        } else {
            let mut dispatched = collective::dispatch(Axis::Experts, x, &ids, &weights)?;
            drop((ids, weights));

            let received = dispatched.hidden.len();
            if received > 0 {
                let live_opt = dispatched.live.is_bound().then_some(&dispatched.live);
                let mut d_routes = Tensor::temporary(&[received, 2 * top], DType::I32);
                let mut work_ctr = Tensor::temporary(&[64], DType::U32);
                let (d_codes, d_scales) = if capability_at_least(10, 0)?
                    && dispatched.hidden.dtype() == DType::Bf16
                    && hidden.is_multiple_of(32)
                    && (hidden / 8) >= top
                {
                    let mut codes = Tensor::temporary(&[received, hidden], DType::Fp8);
                    let mut scales = Tensor::temporary(&[received, hidden / 32], DType::E8m0);
                    launch_pack_quantize_dispatched(
                        &dispatched.ids,
                        &dispatched.weights,
                        live_opt,
                        &dispatched.hidden,
                        &mut d_routes,
                        &mut codes,
                        &mut scales,
                        &mut work_ctr,
                    )?;
                    (codes, scales)
                } else {
                    launch_pack_dispatched_routes(
                        &dispatched.ids,
                        &dispatched.weights,
                        live_opt,
                        &mut d_routes,
                        None,
                    )?;
                    work_ctr = Tensor::temporary(&[1], DType::U32);
                    quantize(&dispatched.hidden)?
                };
                self.run_exchanged_experts(
                    std,
                    &d_codes,
                    &d_scales,
                    &d_routes,
                    None,
                    &mut work_ctr,
                    live_opt,
                    &mut dispatched.sums,
                )?;
                drop((d_codes, d_scales, d_routes, work_ctr));
            }
            collective::combine(dispatched, &mut routed_out)?;
        }

        before_combine()?;

        // 5. Join or compute the local shared expert and add once into BF16 `out`.
        let mut shared_out = if shared_started.map(Started::wait).transpose()?.is_some() {
            let Some((sh_codes, sh_scales, shared_out)) = shared_buffers.take() else {
                return Err(Error::new("a started shared expert holds no buffers"));
            };
            drop((sh_codes, sh_scales));
            shared_out
        } else {
            self.shared(std, x_codes, x_scales)?
        };
        if self.shared_reduces {
            collective::all_reduce(Axis::Tensor, &mut shared_out)?;
        }

        if !self.reduces
            && hidden == 5120
            && routed_out.dtype() == DType::Bf16
            && shared_out.dtype() == DType::F32
        {
            return Ok(Partial::Added {
                rows: routed_out,
                add_f32: shared_out,
            });
        }
        let mut out = x.like();
        launch_add_bf16_f32(&routed_out, &shared_out, &mut out)?;
        drop((routed_out, shared_out));
        Ok(Partial::Rows(out))
    }

    /// Executes this rank's held routed experts over received MXFP8 `(d_codes, d_scales)` and
    /// packed `d_routes`, accumulating masked local partial sums into `sums`.
    #[allow(clippy::too_many_arguments)]
    fn run_exchanged_experts(
        &self,
        std: &StandardWeights,
        d_codes: &Tensor,
        d_scales: &Tensor,
        d_routes: &Tensor,
        pre_aligned: Option<&Tensor>,
        work_ctr: &mut Tensor,
        live_opt: Option<&Tensor>,
        sums: &mut Tensor,
    ) -> Result<()> {
        let (received, hidden) = (d_codes.len(), d_codes.width());
        let (top, held) = (self.top, self.held.len());
        let experts = self.gate.len();
        let intermediate = std.down.0.width() * 2;
        let expert_shards = (experts / held.max(1)).max(1);
        let d_grouping = Grouping::for_sharded(received * top, held, expert_shards);
        let owned_aligned;
        let d_aligned = if let Some(aligned) = pre_aligned {
            aligned
        } else {
            let mut a = Tensor::temporary(&[d_grouping.elements()], DType::I32);
            call::<Align>(AlignArgs {
                routes: d_routes,
                first: self.held.start,
                held,
                out: &mut a,
            })?;
            owned_aligned = a;
            &owned_aligned
        };
        let mut h_codes = Tensor::temporary(&[d_grouping.capacity, intermediate], DType::Fp8);
        let mut h_scales =
            Tensor::temporary(&[d_grouping.capacity, intermediate / 32], DType::E8m0);
        call::<ExpertUp>(ExpertUpArgs {
            codes: d_codes,
            scales: d_scales,
            aligned: d_aligned,
            routes: d_routes,
            up_gate: &std.up_gate.0,
            scale: &std.up_gate.1,
            limit: self.limit,
            h_codes: &mut h_codes,
            h_scales: &mut h_scales,
            work_ctr,
        })?;

        let mut products = Tensor::temporary(&[received * top, hidden], DType::F32);
        call::<ExpertDown>(ExpertDownArgs {
            h_codes: &h_codes,
            h_scales: &h_scales,
            aligned: d_aligned,
            down: &std.down.0,
            scale: &std.down.1,
            out: &mut products,
        })?;
        drop((h_codes, h_scales));

        launch_combine_masked(
            &products,
            d_routes,
            None,
            live_opt,
            self.held.start,
            held,
            sums,
        )?;
        drop(products);
        Ok(())
    }

    /// The routed down projection ([`ExpertDownAccum`]) over `(h_codes, h_scales)` from
    /// `ExpertUp`, beside `accum`, the shared expert's FP32 output `[tokens, hidden]`.
    ///
    /// On TP > 1 with `hidden == 5120` the fused HC all-reduce sums the routed rows onto `accum`
    /// at its FP32 input load, so the pair is handed on unsummed ([`RoutedSum`]); every other
    /// path sums it here into BF16 rows ([`RoutedSum::sum`]). Both sums are the same bits.
    fn down_onto_shared(
        &self,
        std: &StandardWeights,
        h_codes: &Tensor,
        h_scales: &Tensor,
        aligned: &Tensor,
        accum: Tensor,
    ) -> Result<Partial> {
        let (tokens, hidden) = (accum.len(), accum.width());
        let mut routes = Tensor::temporary(&[tokens * self.top, hidden], DType::F32);
        call::<ExpertDownAccum>(ExpertDownAccumArgs {
            h_codes,
            h_scales,
            aligned,
            down: &std.down.0,
            scale: &std.down.1,
            top: self.top,
            routes: &mut routes,
        })?;
        self.onto_shared(accum, routes)
    }

    /// The routed experts' FP32 route rows `routes` `[tokens * top, hidden]` beside `accum`, the
    /// shared expert's FP32 output `[tokens, hidden]`: handed on unsummed to the fused HC
    /// all-reduce on TP > 1 with `hidden == 5120` ([`RoutedSum`]), else summed here into BF16 rows
    /// ([`RoutedSum::sum`]); both sums are the same bits.
    fn onto_shared(&self, accum: Tensor, routes: Tensor) -> Result<Partial> {
        let hidden = accum.width();
        let sum = RoutedSum {
            accum,
            routes,
            top: self.top,
        };
        if self.reduces && hidden == 5120 {
            return Ok(Partial::Routed(sum));
        }
        Ok(Partial::Rows(sum.sum()?))
    }

    /// This rank's share of the shared expert over pre-quantized `x`:
    /// `w2_local(silu(min(w1_local x, limit)) · clamp(w3_local x, ±limit))`, FP32.
    fn shared(&self, std: &StandardWeights, x_codes: &Tensor, x_scales: &Tensor) -> Result<Tensor> {
        let up_gate = std
            .shared_up_gate
            .forward_quantized(x_codes, x_scales, 1, DType::Bf16)?;
        let rows = x_codes.len();
        let width = up_gate.width() / 2;
        let mut h_codes = Tensor::temporary(&[rows, width], DType::Fp8);
        let swizzle_scales = rows > 16
            && width.is_multiple_of(32)
            && up_gate.dtype() == DType::Bf16
            && capability_at_least(10, 0).unwrap_or(false);
        let mut h_scales = if swizzle_scales {
            Tensor::temporary(
                &[rows.next_multiple_of(128) * (width / 32).next_multiple_of(4)],
                DType::E8m0,
            )
        } else {
            Tensor::temporary(&[rows, width / 32], DType::E8m0)
        };

        call::<SwigluQuant>(SwigluQuantArgs {
            x: &up_gate,
            limit: self.limit,
            codes: &mut h_codes,
            scales: &mut h_scales,
        })?;
        drop(up_gate);
        std.shared_down
            .local_quantized_input(&h_codes, &h_scales, 1, DType::F32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hlse::mesh::Projection;

    fn mesh(tensor: Split, experts: Split, exchange: bool) -> DeviceMesh {
        DeviceMesh {
            tensor,
            pipeline: Split::WHOLE,
            sequence: Split::WHOLE,
            gather: Split::WHOLE,
            experts,
            projection: Projection::Gather,
            exchange,
        }
    }

    #[test]
    fn moe_placement_resolves_tp4_tep4_dep4_and_dspark() -> Result<()> {
        let tp4 = mesh(Split::new(4, 2)?, Split::WHOLE, false);
        let target_tp4 = MoePlacement::resolve(&tp4, 384, 2304, false, false)?;
        assert_eq!(target_tp4.held, 0..384);
        assert_eq!(target_tp4.inter_local, 576);
        assert_eq!(target_tp4.inter_split, Some(Split::new(4, 2)?));
        assert!(target_tp4.all_local);
        assert!(!target_tp4.exchanges);
        assert!(target_tp4.reduces);
        assert!(target_tp4.shared_reduces);

        let dspark_tp4 = MoePlacement::resolve(&tp4, 128, 2304, true, false)?;
        assert_eq!(dspark_tp4.held, 0..128);
        assert_eq!(dspark_tp4.inter_local, 576);
        assert!(dspark_tp4.all_local);
        assert!(!dspark_tp4.exchanges);
        assert!(dspark_tp4.reduces);

        // TEP4 & DP2xTEP4: `tensor == experts == (4, r)`, `exchange = false` -> whole experts!
        let tep4 = mesh(Split::new(4, 1)?, Split::new(4, 1)?, false);
        let target_tep4 = MoePlacement::resolve(&tep4, 384, 2304, false, false)?;
        assert_eq!(target_tep4.held, 96..192);
        assert_eq!(target_tep4.inter_local, 2304);
        assert_eq!(target_tep4.inter_split, None);
        assert!(!target_tep4.all_local);
        assert!(!target_tep4.exchanges);
        assert!(target_tep4.reduces);
        assert!(target_tep4.shared_reduces);

        let dspark_tep4 = MoePlacement::resolve(&tep4, 128, 2304, true, false)?;
        assert_eq!(dspark_tep4.held, 32..64);
        assert_eq!(dspark_tep4.inter_local, 2304);
        assert_eq!(dspark_tep4.inter_split, None);
        assert!(!dspark_tep4.all_local);
        assert!(!dspark_tep4.exchanges);
        assert!(dspark_tep4.reduces);

        // DEP4 (`ExpertUnion`): `tensor = WHOLE`, `experts = (4, r)`, `exchange = true`.
        let dep4 = mesh(Split::WHOLE, Split::new(4, 3)?, true);
        let target_dep4 = MoePlacement::resolve(&dep4, 384, 2304, false, false)?;
        assert_eq!(target_dep4.held, 288..384);
        assert_eq!(target_dep4.inter_local, 2304);
        assert_eq!(target_dep4.inter_split, None);
        assert!(!target_dep4.all_local);
        assert!(target_dep4.exchanges);
        assert!(!target_dep4.reduces);
        assert!(!target_dep4.shared_reduces);

        // DSpark under DEP4 replicates locally when MegaMoE is unavailable, and shards `1/EP`
        // whole experts (`32 x 2304`, `exchanges = true`) when Blackwell MegaMoE is available.
        let dspark_dep4 = MoePlacement::resolve(&dep4, 128, 2304, true, false)?;
        assert_eq!(dspark_dep4.held, 0..128);
        assert_eq!(dspark_dep4.inter_local, 2304);
        assert_eq!(dspark_dep4.inter_split, None);
        assert!(dspark_dep4.all_local);
        assert!(!dspark_dep4.exchanges);
        assert!(!dspark_dep4.reduces);
        assert!(!dspark_dep4.shared_reduces);

        let dspark_dep4_mega = MoePlacement::resolve(&dep4, 128, 2304, true, true)?;
        assert_eq!(dspark_dep4_mega.held, 96..128);
        assert_eq!(dspark_dep4_mega.inter_local, 2304);
        assert_eq!(dspark_dep4_mega.inter_split, None);
        assert!(!dspark_dep4_mega.all_local);
        assert!(dspark_dep4_mega.exchanges);
        assert!(!dspark_dep4_mega.reduces);
        assert!(!dspark_dep4_mega.shared_reduces);

        // TP1 keeps all experts whole without reduction or exchange.
        let tp1 = mesh(Split::WHOLE, Split::WHOLE, false);
        let target_tp1 = MoePlacement::resolve(&tp1, 384, 2304, false, false)?;
        assert_eq!(target_tp1.held, 0..384);
        assert_eq!(target_tp1.inter_local, 2304);
        assert!(target_tp1.all_local);
        assert!(!target_tp1.exchanges);
        assert!(!target_tp1.reduces);

        // TP8 (`2304 / 8 = 288`, not 64-aligned) falls back to contiguous expert sharding.
        let tp8 = mesh(Split::new(8, 2)?, Split::WHOLE, false);
        let target_tp8 = MoePlacement::resolve(&tp8, 384, 2304, false, false)?;
        assert_eq!(target_tp8.held, 96..144);
        assert_eq!(target_tp8.inter_local, 2304);
        assert_eq!(target_tp8.inter_split, None);
        assert!(!target_tp8.all_local);
        assert!(!target_tp8.exchanges);
        assert!(target_tp8.reduces);
        Ok(())
    }

    #[test]
    fn expert_order_maps_checkpoint_ids_to_physical_slots_and_rejects_bad_orders() -> Result<()> {
        let (held, slots, identity) = resolve_expert_order("layers.0.ffn", 4, &(2..4), 1, 2, &[])?;
        assert_eq!(held, vec![2, 3]);
        assert_eq!(slots, vec![0, 1, 2, 3]);
        assert!(identity);

        // Physical slot 0 holds expert 3, slot 1 holds 1, slot 2 holds 0, slot 3 holds 2.
        let (held, slots, identity) =
            resolve_expert_order("layers.0.ffn", 4, &(2..4), 1, 2, &[3, 1, 0, 2])?;
        assert_eq!(held, vec![0, 2]);
        assert_eq!(slots, vec![2, 1, 3, 0]);
        assert!(!identity);

        // Redundant experts: 4 logical -> 6 physical across 2 ranks (3/rank), experts 0 and 2
        // replicated on both ranks (`[0, 1, 2 | 0, 2, 3]`). Each rank prefers its local replica.
        let redundant = [0, 1, 2, 0, 2, 3];
        let (held0, slots0, id0) =
            resolve_expert_order("layers.0.ffn", 4, &(0..3), 0, 2, &redundant)?;
        let (held1, slots1, id1) =
            resolve_expert_order("layers.0.ffn", 4, &(3..6), 1, 2, &redundant)?;
        assert_eq!(held0, vec![0, 1, 2]);
        assert_eq!(held1, vec![0, 2, 3]);
        assert_eq!(slots0, vec![0, 1, 2, 5]);
        assert_eq!(slots1, vec![3, 1, 4, 5]);
        assert!(!id0 && !id1);

        // 4 ranks, 1 replicated expert on rank 0 (slot 0) and rank 2 (slot 4) -> ranks 0 & 2 use
        // local replicas, ranks 1 & 3 split 1:1 across slots 0 & 4.
        let ep4 = [0, 1, 2, 3, 0, 4, 5, 6];
        let mut chosen_e0 = Vec::new();
        for r in 0..4 {
            let (_, slots, _) =
                resolve_expert_order("layers.0.ffn", 7, &(r * 2..r * 2 + 2), r, 4, &ep4)?;
            chosen_e0.push(slots[0]);
        }
        assert_eq!(chosen_e0, vec![0, 0, 4, 4]);

        assert!(resolve_expert_order("layers.0.ffn", 4, &(0..2), 0, 2, &[0, 1, 2]).is_err());
        assert!(resolve_expert_order("layers.0.ffn", 4, &(0..2), 0, 2, &[0, 1, 1, 2]).is_err());
        assert!(resolve_expert_order("layers.0.ffn", 4, &(0..2), 0, 2, &[0, 1, 2, 4]).is_err());
        Ok(())
    }
}
