//! Blackwell `sm_100a` DeepGEMM persistent 2SM (`cta_group::2`) symmetric MegaMoE for `DEP`
//! (`Axis::Experts`).
//!
//! Wraps DeepGEMM's `sm100_fp8_fp4_mega_moe_impl` (routed MXFP8×FP4 experts + in-kernel MXFP8×FP8
//! shared expert overlapped during the NVLink dispatch gap + per-K-block L1→L2 overlap + TMA
//! combine) directly over HLSE's `Axis::Experts` symmetric heap.

use hlse::compute::{self, Arg, Grid, Value, collective};
use hlse::kernel::{Kernel, call};
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};

use super::{MEGA_MOE_SM100, device_sms, supports_tcgen05_sm10x};

/// Symmetric buffer reservation name on `Axis::Experts` for target layers.
const MEGA_MOE_BUFFER: &str = "deepseek-v41/mega_moe_sm100";
/// Dedicated compact symmetric buffer reservation name on `Axis::Experts` for DSpark drafter
/// layers (`128` experts / `top = 3` / `max_tokens = 1024`, ~80 MB vs 3.75 GiB HBM freed).
const DSPARK_MEGA_MOE_BUFFER: &str = "deepseek-v41/dspark_mega_moe_sm100";

/// Maximum per-rank tokens served by DeepGEMM MegaMoE in a single collective launch
/// (`DEFAULT_MAX_NUM_BATCHED_TOKENS = 8192`: covers decode, `K=5` verify, 4K prefill, and 8K
/// chunked prefill without ever diverging onto a different cross-rank collective).
pub(crate) const MEGA_MOE_MAX_TOKENS: usize = 8192;
/// Fixed per-rank token capacity for DSpark's `DEP` MegaMoE layers (`1024` draft tokens = up to
/// `256` concurrent requests/rank at `drafts = 4`, uniform across every rank including
/// `expert_join` and mixed prefill/decode unions).
pub(crate) const DSPARK_MEGA_MOE_MAX_TOKENS: usize = 1024;

/// Maximum expert-parallel ranks supported by DeepGEMM `SymBuffer` (`kNumMaxRanks`).
pub(crate) const MEGA_MOE_MAX_RANKS: usize = 72;
/// Maximum total experts supported by DeepGEMM `MegaMoESignals::kNumMaxExperts`.
pub(crate) const MEGA_MOE_MAX_EXPERTS: usize = 2048;
/// Maximum locally held experts supported by DeepGEMM `MegaMoESignals::kNumMaxExpertsPerRank`.
pub(crate) const MEGA_MOE_MAX_HELD: usize = 512;
/// Bit 0 of `staged_flags`: `input_token_buffer`, `input_sf_buffer`, and `shared_l1_sf_buffer`
/// were already written directly into `sym.unicast` (with rows `>= live` zero-masked).
pub const MEGA_MOE_STAGED_ACTS: u32 = 1;
/// Bit 1 of `staged_flags`: `input_topk_idx_buffer` (`i64`) and `input_topk_weights_buffer` (`f32`)
/// were already written directly into `sym.unicast` (with rows `>= live` masked to `-1, 0.0f`).
pub const MEGA_MOE_STAGED_TOPK: u32 = 2;

/// Common ring-token alignment multiple covering all dynamic `BLOCK_M` tiers (`64`, `128`, `192`).
const MEGA_MOE_RING_ALIGN: usize = 384;
/// Minimum dynamic `BLOCK_M` tier, used to size `sf_ring_tokens` uniformly across all ranks.
const MEGA_MOE_MIN_BLOCK_M: usize = 64;
/// Baseline `BLOCK_M` tier used to compute live ring-block capacity.
const MEGA_MOE_BLOCK_M: usize = 128;

/// Exact byte offsets and UTCCP `shared_l1_sf` parameters inside `sym.unicast` for zero-copy
/// direct-write staging from preceding norm/quant and router kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MegaMoeInputOffsets {
    pub input_token_bytes: usize,
    pub input_sf_bytes: usize,
    pub input_topk_idx_bytes: usize,
    pub input_topk_weights_bytes: usize,
    pub shared_l1_sf_bytes: usize,
    pub shared_sf_tokens: usize,
    pub block_m: usize,
    pub sf_block_m: usize,
    pub max_tokens: usize,
}

/// Selects the dynamic `BLOCK_M` tile height without altering numerical precision (exact BF16
/// combine across every tier):
/// - `tokens <= 768`: `64` (`8` pipeline stages, halves wasted MMA padding at low-to-mid tokens per
///   expert) when `held >= 32` (EP4..EP8), else `128` (`<= 400`) / `192` (`401..=768`)
/// - `769..=1536`: `128` (`7` stages)
/// - `> 1536`: `192` (`6` stages, higher arithmetic intensity on 2K/4K/8K prefill)
pub const fn mega_moe_block_m(tokens: usize, held: usize) -> usize {
    if tokens <= 768 {
        if held >= 32 {
            64
        } else if tokens <= 400 {
            128
        } else {
            192
        }
    } else if tokens <= 1536 {
        128
    } else {
        192
    }
}

/// Maximum pipeline stage count fitting inside SM100's 227 KiB dynamic shared memory per `BLOCK_M`.
pub const fn mega_moe_num_stages(block_m: usize) -> usize {
    match block_m {
        64 => 8,
        192 => 6,
        _ => 7,
    }
}

const fn align_up(n: usize, a: usize) -> usize {
    n.div_ceil(a) * a
}

/// Exact byte size of `deep_gemm::layout::Workspace` (`align_up(..., 16)`).
const fn deep_gemm_workspace_bytes(
    ranks: usize,
    held: usize,
    max_tokens: usize,
    top: usize,
) -> usize {
    let experts = ranks * held;
    let min_top_held = if top < held { top } else { held };
    let max_pool_tokens = align_up(ranks * max_tokens * min_top_held + held * (240 - 1), 1920);
    align_up(
        deep_gemm_signals_bytes()
            + experts * max_tokens * 4
            + max_pool_tokens * 12
            + max_tokens * top * 4,
        16,
    )
}

/// Quantizes the rank-uniform `step_capacity` (`bucket.capacity` shared across every rank of the
/// `Axis::Experts` union) up to the tightest DeepGEMM `kMaxTokens` binary-mantissa tier
/// (`1.0×` / `1.5×` × `2^k` in `[512, MEGA_MOE_MAX_TOKENS]`).
///
/// Using a compact per-step `max_tokens` over the fixed `8192` symmetric reservation shrinks the
/// active decode/verify `MegaMoEBuffer` 4.35× (`898.9 -> 206.4 MB` at `1536`) and `combine` slot
/// stride 5.3× (`83.9 -> 15.7 MB`) while keeping large prefills single-chunk (`8192`) with zero
/// extra launches and zero symmetric-heap resize.
pub const fn mega_moe_step_max_tokens(step_capacity: usize) -> usize {
    if step_capacity == 0 || step_capacity > MEGA_MOE_MAX_TOKENS {
        return MEGA_MOE_MAX_TOKENS;
    }
    const MIN_TIER: usize = 512;
    if step_capacity <= MIN_TIER {
        return MIN_TIER;
    }
    let pow2 = step_capacity.next_power_of_two();
    let mid = (pow2 / 4) * 3;
    let tier = if step_capacity <= mid { mid } else { pow2 };
    if tier > MEGA_MOE_MAX_TOKENS {
        MEGA_MOE_MAX_TOKENS
    } else {
        tier
    }
}

/// Single source of truth for `sym.unicast` input buffer byte offsets and UTCCP `shared_l1_sf`
/// parameters shared across `hc_post_reduce_norm_quant`, `router_overlap`, and `mega_moe_sm100`.
pub const fn mega_moe_input_offsets(
    ranks: usize,
    held: usize,
    tokens: usize,
    hidden: usize,
    top: usize,
    max_tokens: usize,
) -> MegaMoeInputOffsets {
    let input_token_bytes = deep_gemm_workspace_bytes(ranks, held, max_tokens, top);
    let input_sf_bytes = input_token_bytes + max_tokens * hidden;
    let input_topk_idx_bytes = input_sf_bytes + max_tokens * (hidden / 32);
    let input_topk_weights_bytes = input_topk_idx_bytes + max_tokens * top * 8;
    let shared_l1_sf_bytes = input_topk_weights_bytes + max_tokens * top * 4;
    let shared_sf_tokens = max_tokens.div_ceil(8) * 128;
    let block_m = mega_moe_block_m(tokens, held);
    let sf_block_m = align_up(block_m, 128);
    MegaMoeInputOffsets {
        input_token_bytes,
        input_sf_bytes,
        input_topk_idx_bytes,
        input_topk_weights_bytes,
        shared_l1_sf_bytes,
        shared_sf_tokens,
        block_m,
        sf_block_m,
        max_tokens,
    }
}

/// Exact byte size of `deep_gemm::layout::MegaMoESignals` (`alignas(128)`).
const fn deep_gemm_signals_bytes() -> usize {
    let mut at = 128usize; // grid_sync_count[4] + nvl_barrier + task_counts, aligned to 128 B
    at += align_up(MEGA_MOE_MAX_RANKS * 8, 128); // combine_ready_grid_idx[72]
    at += align_up(MEGA_MOE_MAX_RANKS * 8, 128); // peer_grid_idx[72]
    at += MEGA_MOE_MAX_EXPERTS * 8; // expert_send_count[2048]
    at += MEGA_MOE_MAX_EXPERTS * 8; // expert_recv_count[2048]
    at += MEGA_MOE_MAX_HELD * 8; // expert_recv_count_sum[512]
    at += (1usize << 20) * 4; // l1_full_count
    at += (1usize << 20) * 4; // l1_empty_count
    at += (1usize << 20) * 8; // l2_full_mask
    at += (1usize << 20) * 4; // l2_empty_count
    at += (1usize << 15) * 4; // shared_l2_full_count
    align_up(at, 128)
}

/// Selects the persistent 2SM CTA count (`kNumSMs`, even) from the physical SM count.
///
/// Blackwell disables SMs in 2-SM TPC pairs so every GPC has an even SM count (`6×18 + 2×20 =
/// 148` SMs = `74` 2SM clusters on GB200). Because HLSE runs MegaMoE exclusively on the main
/// stream with no concurrent compute side stream, using all `physical_sms & !1` SMs (`148` on
/// GB200) reclaims 4 idle SMs (`+2.8%`) over `144`.
pub(crate) fn mega_moe_sms(physical_sms: usize) -> usize {
    physical_sms & !1
}

/// Computes `(ring_tokens, sf_ring_tokens, sym_region_bytes)` matching DeepGEMM's
/// `sched::get_num_max_live_pool_blocks` and `layout::MegaMoEBuffer::get_num_bytes` byte-for-byte.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mega_moe_layout(
    ranks: usize,
    held: usize,
    max_tokens: usize,
    hidden: usize,
    inter: usize,
    top: usize,
    shared: usize,
    sms: usize,
    fp8_combine: bool,
) -> (usize, usize, usize) {
    let ws_bytes = deep_gemm_workspace_bytes(ranks, held, max_tokens, top);

    let total_m_blocks = (ranks * max_tokens * top).div_ceil(MEGA_MOE_BLOCK_M) + held;
    let num_clusters = sms / 2;
    let l1_nc = (inter * 2) / 256;
    let l2_nc = hidden / 256;
    let l1_clusters = total_m_blocks * l1_nc;
    let l1_waves = l1_clusters.div_ceil(num_clusters);
    let first_l2_m = num_clusters.div_ceil(l2_nc);
    let w1 = (first_l2_m * l1_nc).div_ceil(num_clusters);
    let diff = l1_nc.saturating_sub(l2_nc);
    let w2 = (l1_nc + total_m_blocks.saturating_sub(1) * diff).div_ceil(num_clusters) + 1;
    let warmup_waves = w1.max(w2).min(l1_waves);
    let warmup_clusters = (warmup_waves * num_clusters).min(l1_clusters);
    let live_after = warmup_clusters.div_ceil(l1_nc);
    let growth = if l2_nc > l1_nc {
        (total_m_blocks * (l2_nc - l1_nc)).div_ceil(l2_nc)
    } else {
        0
    };
    let margin = num_clusters.div_ceil(l1_nc.min(l2_nc));
    let live_blocks = total_m_blocks.min(live_after + growth + margin);
    // Align `ring_tokens` to 384 (LCM of dynamic BLOCK_M tiers {64, 128, 192}) and size
    // `sf_ring_tokens` for the minimum tier (64 -> 2x) so every rank shares the exact same
    // `MegaMoEBuffer` byte layout even when ranks run different dynamic `BLOCK_M` tiers.
    let ring_tokens = align_up(live_blocks * MEGA_MOE_BLOCK_M, MEGA_MOE_RING_ALIGN);
    let sf_ring_tokens = (ring_tokens / MEGA_MOE_MIN_BLOCK_M) * 128;

    let shared_sf_tokens = if shared > 0 {
        max_tokens.div_ceil(8) * 128
    } else {
        0
    };
    let shared_inter = inter * shared;

    let mut bytes = ws_bytes;
    bytes += max_tokens * hidden; // input_token_buffer
    bytes += max_tokens * (hidden / 32); // input_sf_buffer
    bytes += max_tokens * top * 8; // input_topk_idx_buffer
    bytes += max_tokens * top * 4; // input_topk_weights_buffer
    if shared > 0 {
        bytes += shared_sf_tokens * (hidden / 32); // shared_l1_sf_buffer
        bytes += max_tokens * shared_inter; // shared_l2_token_buffer
        bytes += shared_sf_tokens * (shared_inter / 32); // shared_l2_sf_buffer
    }
    bytes += ring_tokens * hidden; // l1_token_buffer
    bytes += sf_ring_tokens * (hidden / 32); // l1_sf_buffer
    bytes += ring_tokens * 4; // l1_topk_weights_buffer
    bytes += ring_tokens * inter; // l2_token_buffer
    bytes += sf_ring_tokens * (inter / 32); // l2_sf_buffer
    let combine_slots = top + usize::from(shared > 0);
    bytes += combine_slots * max_tokens * if fp8_combine { hidden } else { hidden * 2 };
    bytes += combine_slots * max_tokens * if fp8_combine { hidden / 128 } else { 0 };
    bytes += max_tokens * 4; // input_x_scales_buffer
    bytes += ring_tokens * 4; // l1_x_scales_buffer

    (ring_tokens, sf_ring_tokens, align_up(bytes, 256))
}

/// Whether the routed + shared expert geometry satisfies DeepGEMM SM100 MegaMoE invariants.
pub(crate) fn supports_deep_gemm_mega_moe(
    experts: usize,
    held: usize,
    hidden: usize,
    inter: usize,
    top: usize,
) -> Result<bool> {
    if !supports_tcgen05_sm10x()?
        || experts == 0
        || experts > MEGA_MOE_MAX_EXPERTS
        || held == 0
        || held > MEGA_MOE_MAX_HELD
        || !experts.is_multiple_of(held)
        || top == 0
        || top > 16
        || hidden < 512
        || !hidden.is_multiple_of(512)
        || !(hidden.is_multiple_of(5120) || hidden.is_multiple_of(2560))
        || inter < 128
        || !inter.is_multiple_of(128)
    {
        return Ok(false);
    }
    let ranks = experts / held;
    Ok((2..=MEGA_MOE_MAX_RANKS).contains(&ranks))
}

/// Reserves a named symmetric DeepGEMM MegaMoE workspace on `axis` sized for `reserve_max_tokens`
/// when running on Blackwell `sm_100` with an `Axis::Experts` symmetric heap and supported expert
/// geometry.
#[allow(clippy::too_many_arguments)]
fn mega_moe_buffer_for(
    axis: Axis,
    buffer_name: &'static str,
    reserve_max_tokens: usize,
    experts: usize,
    held: usize,
    hidden: usize,
    inter: usize,
    top: usize,
    shared: usize,
) -> Result<Option<collective::Symmetric>> {
    if !supports_deep_gemm_mega_moe(experts, held, hidden, inter, top)? {
        return Ok(None);
    }
    let ranks = experts / held;
    let sms = mega_moe_sms(device_sms()?);
    if sms < 2 {
        return Ok(None);
    }
    let (_, _, region_bytes) = mega_moe_layout(
        ranks,
        held,
        reserve_max_tokens,
        hidden,
        inter,
        top,
        shared,
        sms,
        false,
    );
    let sym = collective::symmetric(axis, buffer_name, region_bytes, 256, collective::Fill::Zero)?;
    Ok(sym.filter(|s| s.ranks as usize == ranks))
}

/// Reserves the symmetric DeepGEMM MegaMoE workspace for target layers (`8192` reservation) on
/// `axis`.
pub(crate) fn mega_moe_buffer(
    axis: Axis,
    experts: usize,
    held: usize,
    hidden: usize,
    inter: usize,
    top: usize,
    shared: usize,
) -> Result<Option<collective::Symmetric>> {
    mega_moe_buffer_for(
        axis,
        MEGA_MOE_BUFFER,
        MEGA_MOE_MAX_TOKENS,
        experts,
        held,
        hidden,
        inter,
        top,
        shared,
    )
}

/// Reserves the compact symmetric DeepGEMM MegaMoE workspace for DSpark drafter layers (`1024`
/// reservation) on `axis`.
pub(crate) fn dspark_mega_moe_buffer(
    axis: Axis,
    experts: usize,
    held: usize,
    hidden: usize,
    inter: usize,
    top: usize,
    shared: usize,
) -> Result<Option<collective::Symmetric>> {
    mega_moe_buffer_for(
        axis,
        DSPARK_MEGA_MOE_BUFFER,
        DSPARK_MEGA_MOE_MAX_TOKENS,
        experts,
        held,
        hidden,
        inter,
        top,
        shared,
    )
}

operator! {
    /// Blackwell `sm_100a` DeepGEMM persistent 2SM symmetric MegaMoE (`DEP`).
    ///
    /// Registered as a first-class operator so `hlse::call` natively records `%globaltimer`
    /// timing when kernel profiling counters are enabled, with zero overhead when disabled.
    MegaMoe, MegaMoeOpArgs = "mega_moe_sm100" {
        x_codes: bound,
        x_scales: bound,
        ids: bound,
        weights: bound,
        live: bound,
        l1_weights: read,
        l1_scales: read,
        l2_weights: read,
        l2_scales: read,
        shared_l1_weights: bound,
        shared_l1_scales: bound,
        shared_l2_weights: bound,
        shared_l2_scales: bound,
        out: write,
        sym_unicast: write,
        sym_peers: write,
        sym_local: write,
        top: integer,
        staged_flags: integer,
        rank: integer,
        ranks: integer,
        max_tokens: integer,
    }
}

struct MegaMoeKernel;

impl Kernel<MegaMoe> for MegaMoeKernel {
    fn launch(&self, a: MegaMoeOpArgs<'_>) -> Result<()> {
        let tokens = a.out.len();
        let max_tokens = a.max_tokens;
        let hidden = a.out.width();
        let top = a.top;
        let held = a.l1_weights.shape()[0];
        let inter = a.l2_weights.width() * 2;
        let ranks = a.ranks;
        let rank = a.rank;
        let experts = held * ranks;
        let shared = usize::from(a.shared_l1_weights.is_bound());
        let acts_staged = (a.staged_flags & MEGA_MOE_STAGED_ACTS as usize) != 0;
        let topk_staged = (a.staged_flags & MEGA_MOE_STAGED_TOPK as usize) != 0;
        if a.out.dtype() != DType::Bf16 {
            return Err(Error::new("launch_mega_moe: requires BF16 out"));
        }
        if !acts_staged {
            if !a.x_codes.is_bound() || !a.x_scales.is_bound() {
                return Err(Error::new(
                    "launch_mega_moe: missing x_codes/x_scales when MEGA_MOE_STAGED_ACTS is unset",
                ));
            }
            if a.x_codes.dtype() != DType::Fp8 || a.x_scales.dtype() != DType::E8m0 {
                return Err(Error::new(
                    "launch_mega_moe: requires FP8 x_codes and E8M0 x_scales",
                ));
            }
        }
        if !topk_staged {
            if !a.ids.is_bound() || !a.weights.is_bound() {
                return Err(Error::new(
                    "launch_mega_moe: missing ids/weights when MEGA_MOE_STAGED_TOPK is unset",
                ));
            }
            if a.ids.dtype() != DType::U32 || a.weights.dtype() != DType::F32 {
                return Err(Error::new(
                    "launch_mega_moe: requires U32 ids and F32 weights",
                ));
            }
        }
        if tokens > max_tokens || max_tokens > MEGA_MOE_MAX_TOKENS {
            return Err(Error::new(format!(
                "launch_mega_moe: tokens ({tokens}) exceed step max_tokens ({max_tokens}) or \
                 MEGA_MOE_MAX_TOKENS ({MEGA_MOE_MAX_TOKENS})"
            )));
        }
        let sms = mega_moe_sms(device_sms()?);
        let block_m = mega_moe_block_m(tokens, held);
        let num_stages = mega_moe_num_stages(block_m);
        let (ring_tokens, sf_ring_tokens, _) = mega_moe_layout(
            ranks, held, max_tokens, hidden, inter, top, shared, sms, false,
        );
        let constants = [
            ("max_tokens", Value::from(max_tokens)),
            ("hidden", Value::from(hidden)),
            ("inter", Value::from(inter)),
            ("experts", Value::from(experts)),
            ("shared", Value::from(shared)),
            ("top", Value::from(top)),
            ("ranks", Value::from(ranks)),
            ("sms", Value::from(sms)),
            ("block_m", Value::from(block_m)),
            ("num_stages", Value::from(num_stages)),
            ("ring_tokens", Value::from(ring_tokens)),
            ("sf_ring_tokens", Value::from(sf_ring_tokens)),
            ("fp8_combine", Value::from(0usize)),
        ];
        let module = compute::module(MEGA_MOE_SM100, &constants)?;
        fn opt_read(tensor: &Tensor) -> Arg<'_> {
            match tensor.is_bound() {
                true => Arg::Read(tensor),
                false => Arg::from(0usize),
            }
        }
        let region_bytes = a.sym_unicast.len();
        let local_bytes = a.sym_local.len();
        let mut args = [
            opt_read(a.x_codes),
            opt_read(a.x_scales),
            opt_read(a.ids),
            opt_read(a.weights),
            opt_read(a.live),
            Arg::Read(a.l1_weights),
            Arg::Read(a.l1_scales),
            Arg::Read(a.l2_weights),
            Arg::Read(a.l2_scales),
            opt_read(a.shared_l1_weights),
            opt_read(a.shared_l1_scales),
            opt_read(a.shared_l2_weights),
            opt_read(a.shared_l2_scales),
            Arg::Write(a.out),
            Arg::Write(a.sym_unicast),
            Arg::Write(a.sym_peers),
            Arg::Write(a.sym_local),
            Arg::from(region_bytes),
            Arg::from(local_bytes),
            Arg::from(tokens),
            Arg::from(rank),
            Arg::from(a.staged_flags),
        ];
        collective::launch(Axis::Experts, &module, Grid::linear(1), &mut args)
    }
}

pub(super) fn register() {
    register::kernel::<MegaMoe>("", MegaMoeKernel);
}

/// Operands for [`launch_mega_moe`].
pub struct MegaMoEArgs<'a> {
    pub x_codes: Option<&'a Tensor>,
    pub x_scales: Option<&'a Tensor>,
    pub ids: Option<&'a Tensor>,
    pub weights: Option<&'a Tensor>,
    pub live: Option<&'a Tensor>,
    pub top: usize,
    pub staged_flags: u32,
    pub max_tokens: usize,
    pub l1_weights: &'a Tensor,
    pub l1_scales: &'a Tensor,
    pub l2_weights: &'a Tensor,
    pub l2_scales: &'a Tensor,
    pub shared_l1_weights: Option<&'a Tensor>,
    pub shared_l1_scales: Option<&'a Tensor>,
    pub shared_l2_weights: Option<&'a Tensor>,
    pub shared_l2_scales: Option<&'a Tensor>,
    pub out: &'a mut Tensor,
}

/// Launches DeepGEMM's persistent 2SM symmetric MegaMoE along `Axis::Experts`.
pub fn launch_mega_moe<'a>(a: MegaMoEArgs<'a>, sym: &mut collective::Symmetric) -> Result<()> {
    let unbound = Tensor::unbound();
    call::<MegaMoe>(MegaMoeOpArgs {
        x_codes: a.x_codes.unwrap_or(&unbound),
        x_scales: a.x_scales.unwrap_or(&unbound),
        ids: a.ids.unwrap_or(&unbound),
        weights: a.weights.unwrap_or(&unbound),
        live: a.live.unwrap_or(&unbound),
        l1_weights: a.l1_weights,
        l1_scales: a.l1_scales,
        l2_weights: a.l2_weights,
        l2_scales: a.l2_scales,
        shared_l1_weights: a.shared_l1_weights.unwrap_or(&unbound),
        shared_l1_scales: a.shared_l1_scales.unwrap_or(&unbound),
        shared_l2_weights: a.shared_l2_weights.unwrap_or(&unbound),
        shared_l2_scales: a.shared_l2_scales.unwrap_or(&unbound),
        out: a.out,
        sym_unicast: &mut sym.unicast,
        sym_peers: &mut sym.peers,
        sym_local: &mut sym.local,
        top: a.top,
        staged_flags: a.staged_flags as usize,
        rank: sym.rank as usize,
        ranks: sym.ranks as usize,
        max_tokens: a.max_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mega_moe_layout_matches_deep_gemm_dep4_geometry() {
        let (ring_144, sf_ring_144, bytes_144) =
            mega_moe_layout(4, 96, MEGA_MOE_MAX_TOKENS, 5120, 2304, 6, 1, 144, false);
        assert_eq!(ring_144, 22_656);
        assert_eq!(sf_ring_144, 45_312);
        assert_eq!(bytes_144, align_up(895_823_744, 256));

        let (ring_148, sf_ring_148, bytes_148) =
            mega_moe_layout(4, 96, MEGA_MOE_MAX_TOKENS, 5120, 2304, 6, 1, 148, false);
        assert_eq!(ring_148, 23_040);
        assert_eq!(sf_ring_148, 46_080);
        assert_eq!(bytes_148, align_up(898_855_808, 256));
        assert_eq!(mega_moe_sms(148), 148);

        // DSpark DEP4 (`128` experts, `held = 32`, `top = 3`, `max_tokens = 1024`, `148` SMs):
        // matches C++ `MegaMoEBuffer::get_num_bytes()` = `102,770,560` bytes (~102.8 MB).
        let (ds_ring, ds_sf_ring, ds_bytes) = mega_moe_layout(
            4,
            32,
            DSPARK_MEGA_MOE_MAX_TOKENS,
            5120,
            2304,
            3,
            1,
            148,
            false,
        );
        assert_eq!(ds_ring, 3_456);
        assert_eq!(ds_sf_ring, 6_912);
        assert_eq!(ds_bytes, align_up(102_770_560, 256));
        assert_eq!(mega_moe_sms(149), 148);

        // Compact decode/verify tiers verified byte-for-byte against C++ `MegaMoEBuffer`.
        let (ring_768, sf_ring_768, bytes_768) =
            mega_moe_layout(4, 96, 768, 5120, 2304, 6, 1, 148, false);
        assert_eq!((ring_768, sf_ring_768), (4_992, 9_984));
        assert_eq!(bytes_768, align_up(126_046_592, 256));

        let (ring_1536, sf_ring_1536, bytes_1536) =
            mega_moe_layout(4, 96, 1536, 5120, 2304, 6, 1, 148, false);
        assert_eq!((ring_1536, sf_ring_1536), (6_912, 13_824));
        assert_eq!(bytes_1536, align_up(206_419_328, 256));

        let (ring_3072, sf_ring_3072, bytes_3072) =
            mega_moe_layout(4, 96, 3072, 5120, 2304, 6, 1, 148, false);
        assert_eq!((ring_3072, sf_ring_3072), (10_752, 21_504));
        assert_eq!(bytes_3072, align_up(367_141_760, 256));

        assert_eq!(mega_moe_step_max_tokens(0), 8192);
        assert_eq!(mega_moe_step_max_tokens(1), 512);
        assert_eq!(mega_moe_step_max_tokens(512), 512);
        assert_eq!(mega_moe_step_max_tokens(768), 768);
        assert_eq!(mega_moe_step_max_tokens(1024), 1024);
        assert_eq!(mega_moe_step_max_tokens(1536), 1536);
        assert_eq!(mega_moe_step_max_tokens(2048), 2048);
        assert_eq!(mega_moe_step_max_tokens(3072), 3072);
        assert_eq!(mega_moe_step_max_tokens(4096), 4096);
        assert_eq!(mega_moe_step_max_tokens(8192), 8192);

        let off_dec = mega_moe_input_offsets(4, 96, 192, 5120, 6, MEGA_MOE_MAX_TOKENS);
        assert_eq!(off_dec.input_token_bytes, 36_569_984);
        assert_eq!(off_dec.input_sf_bytes, 78_513_024);
        assert_eq!(off_dec.input_topk_idx_bytes, 79_823_744);
        assert_eq!(off_dec.input_topk_weights_bytes, 80_216_960);
        assert_eq!(off_dec.shared_l1_sf_bytes, 80_413_568);
        assert_eq!(off_dec.shared_sf_tokens, 131_072);
        assert_eq!(off_dec.block_m, 64);
        assert_eq!(off_dec.sf_block_m, 128);
        assert_eq!(off_dec.max_tokens, 8192);

        let off_1536 = mega_moe_input_offsets(4, 96, 288, 5120, 6, 1536);
        assert_eq!(off_1536.max_tokens, 1536);
        assert_eq!(off_1536.shared_sf_tokens, 24_576);
        assert_eq!(off_1536.block_m, 64);

        assert_eq!(mega_moe_block_m(96, 96), 64);
        assert_eq!(mega_moe_block_m(288, 96), 64);
        assert_eq!(mega_moe_block_m(400, 96), 64);
        assert_eq!(mega_moe_block_m(512, 96), 64);
        assert_eq!(mega_moe_block_m(400, 16), 128);
        assert_eq!(mega_moe_block_m(512, 16), 192);
        assert_eq!(mega_moe_block_m(1024, 96), 128);
        assert_eq!(mega_moe_block_m(4096, 96), 192);
        assert_eq!(
            mega_moe_input_offsets(4, 96, 4096, 5120, 6, MEGA_MOE_MAX_TOKENS).sf_block_m,
            256
        );
    }
}
