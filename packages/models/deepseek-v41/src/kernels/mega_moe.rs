//! Blackwell `sm_100a` DeepGEMM persistent 2SM (`cta_group::2`) symmetric MegaMoE for `DEP`
//! (`Axis::Experts`).
//!
//! Wraps DeepGEMM's `sm100_fp8_fp4_mega_moe_impl` (routed MXFP8×FP4 experts + in-kernel MXFP8×FP8
//! shared expert overlapped during the NVLink dispatch gap + per-K-block L1→L2 overlap + TMA
//! combine) directly over EvoServe's `Axis::Experts` symmetric heap.

use hlse::compute::{self, Arg, Grid, Value, collective};
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};

use super::{MEGA_MOE_SM100, device_sms, supports_tcgen05_sm10x};

/// Symmetric buffer reservation name on `Axis::Experts`.
const MEGA_MOE_BUFFER: &str = "deepseek-v41/mega_moe_sm100";

/// Maximum per-rank tokens served by DeepGEMM MegaMoE in a single collective launch
/// (`DEFAULT_MAX_NUM_BATCHED_TOKENS = 8192`: covers decode, `K=5` verify, 4K prefill, and 8K
/// chunked prefill without ever diverging onto a different cross-rank collective).
pub(crate) const MEGA_MOE_MAX_TOKENS: usize = 8192;

/// Maximum expert-parallel ranks supported by DeepGEMM `SymBuffer` (`kNumMaxRanks`).
pub(crate) const MEGA_MOE_MAX_RANKS: usize = 72;
/// Maximum total experts supported by DeepGEMM `MegaMoESignals::kNumMaxExperts`.
pub(crate) const MEGA_MOE_MAX_EXPERTS: usize = 2048;
/// Maximum locally held experts supported by DeepGEMM `MegaMoESignals::kNumMaxExpertsPerRank`.
pub(crate) const MEGA_MOE_MAX_HELD: usize = 512;
/// Tile M-height (`BLOCK_M = 128`, matching EvolvingInfra `DG_MEGA_MOE_TILES="2,128,32,128,2"`).
const MEGA_MOE_BLOCK_M: usize = 128;

const fn align_up(n: usize, a: usize) -> usize {
    n.div_ceil(a) * a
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

/// Selects the GPC-safe persistent 2SM CTA count (`kNumSMs`, even) from the physical SM count.
///
/// On 8-GPC 148-SM GB200 (`4×18 + 4×19` SMs), odd-SM GPCs cannot pair their 19th SM across GPCs,
/// so at most `72` 2SM clusters (`144` CTAs) can be simultaneously resident across cooperative
/// `grid_sync`. Reserving 4 SMs (or rounding down to a multiple of 8 for SM >= 16) matches
/// hardware 2SM cluster residency without relying on a chip-specific constant.
pub(crate) fn mega_moe_sms(physical_sms: usize) -> usize {
    if physical_sms >= 16 {
        (physical_sms / 8) * 8
    } else {
        physical_sms & !1
    }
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
    let experts = ranks * held;
    let max_pool_tokens = align_up(ranks * max_tokens * top.min(held) + held * (240 - 1), 1920);
    let ws_bytes = align_up(
        deep_gemm_signals_bytes()
            + experts * max_tokens * 4
            + max_pool_tokens * 12
            + max_tokens * top * 4,
        16,
    );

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
    let ring_tokens = live_blocks * MEGA_MOE_BLOCK_M;
    let sf_ring_tokens = ring_tokens; // SF_BLOCK_M == 128 == BLOCK_M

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

/// Reserves the symmetric DeepGEMM MegaMoE workspace on `axis` when running on Blackwell `sm_100`
/// with an `Axis::Experts` symmetric heap and supported expert geometry.
pub(crate) fn mega_moe_buffer(
    axis: Axis,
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
        MEGA_MOE_MAX_TOKENS,
        hidden,
        inter,
        top,
        shared,
        sms,
        false,
    );
    let sym = collective::symmetric(
        axis,
        MEGA_MOE_BUFFER,
        region_bytes,
        256,
        collective::Fill::Zero,
    )?;
    Ok(sym.filter(|s| s.ranks as usize == ranks))
}

/// Operands for [`launch_mega_moe`].
pub struct MegaMoEArgs<'a> {
    pub x_codes: &'a Tensor,
    pub x_scales: &'a Tensor,
    pub ids: &'a Tensor,
    pub weights: &'a Tensor,
    pub live: Option<&'a Tensor>,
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
    let tokens = a.x_codes.len();
    let hidden = a.x_codes.width();
    let top = a.ids.width();
    let held = a.l1_weights.shape()[0];
    let inter = a.l2_weights.width() * 2;
    let ranks = sym.ranks as usize;
    let rank = sym.rank as usize;
    let experts = held * ranks;
    let shared = usize::from(a.shared_l1_weights.is_some());
    if a.x_codes.dtype() != DType::Fp8
        || a.x_scales.dtype() != DType::E8m0
        || a.ids.dtype() != DType::U32
        || a.weights.dtype() != DType::F32
        || a.out.dtype() != DType::Bf16
    {
        return Err(Error::new(
            "launch_mega_moe: requires FP8/E8M0 inputs, U32 ids, F32 weights, and BF16 out",
        ));
    }
    if tokens > MEGA_MOE_MAX_TOKENS {
        return Err(Error::new(format!(
            "launch_mega_moe: tokens ({tokens}) exceed MEGA_MOE_MAX_TOKENS ({MEGA_MOE_MAX_TOKENS})"
        )));
    }
    let sms = mega_moe_sms(device_sms()?);
    let (ring_tokens, sf_ring_tokens, _) = mega_moe_layout(
        ranks,
        held,
        MEGA_MOE_MAX_TOKENS,
        hidden,
        inter,
        top,
        shared,
        sms,
        false,
    );
    let constants = [
        ("max_tokens", Value::from(MEGA_MOE_MAX_TOKENS)),
        ("hidden", Value::from(hidden)),
        ("inter", Value::from(inter)),
        ("experts", Value::from(experts)),
        ("shared", Value::from(shared)),
        ("top", Value::from(top)),
        ("ranks", Value::from(ranks)),
        ("sms", Value::from(sms)),
        ("ring_tokens", Value::from(ring_tokens)),
        ("sf_ring_tokens", Value::from(sf_ring_tokens)),
        ("fp8_combine", Value::from(0usize)),
    ];
    let module = compute::module(MEGA_MOE_SM100, &constants)?;
    let opt_read = |t: Option<&'a Tensor>| match t {
        Some(tensor) => Arg::Read(tensor),
        None => Arg::from(0usize),
    };
    let region_bytes = sym.unicast.len();
    let local_bytes = sym.local.len();
    let mut args = [
        Arg::Read(a.x_codes),
        Arg::Read(a.x_scales),
        Arg::Read(a.ids),
        Arg::Read(a.weights),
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
        Arg::Write(&mut sym.unicast),
        Arg::Write(&mut sym.peers),
        Arg::Write(&mut sym.local),
        Arg::from(region_bytes),
        Arg::from(local_bytes),
        Arg::from(tokens),
        Arg::from(rank),
    ];
    collective::launch(Axis::Experts, &module, Grid::linear(1), &mut args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mega_moe_layout_matches_deep_gemm_dep4_geometry() {
        let (ring_1k, sf_ring_1k, bytes_1k) =
            mega_moe_layout(4, 96, 1024, 5120, 2304, 6, 1, 144, false);
        assert_eq!(ring_1k, 5248);
        assert_eq!(sf_ring_1k, 5248);
        assert_eq!(bytes_1k, align_up(148_580_224, 256));

        let (ring_8k, sf_ring_8k, bytes_8k) =
            mega_moe_layout(4, 96, MEGA_MOE_MAX_TOKENS, 5120, 2304, 6, 1, 144, false);
        assert_eq!(ring_8k, 22_528);
        assert_eq!(sf_ring_8k, 22_528);
        assert_eq!(bytes_8k, align_up(889_586_560, 256));
        assert_eq!(mega_moe_sms(148), 144);
    }
}
