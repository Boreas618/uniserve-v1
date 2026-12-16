//! Blackwell `sm_100a` DeepGEMM SM100 Paged MQA Logits (`kind::mxf4`, `SPLIT_KV=256`,
//! `kNumKVStages=10`, BF16 reduction/logits) and DeepSelect BF16 TopK (`TopkSelectKernelBF16Normal`).

use hlse::Result;
use hlse::compute::{self, Arg, Grid, Started, Value};
use hlse::tensor::{DType, Tensor};

use super::sources::DEEPGEMM_INDEXER_SM100;
use crate::kernels::device_sms;
use crate::kernels::kv::{KvPlacement, SourceRows, page_stride};

/// Required byte size for `meta_buf` (`MetaHeader` + `schedule[sms + 1]` + `ReqChunk[max_chunks]`).
pub fn deepgemm_mqa_meta_bytes(sms: usize, requests: usize, q_count: usize) -> usize {
    let header_and_sched = (16 + (sms + 1) * 8).next_multiple_of(16);
    // Worst case: every request plus every 6-token chunk of long prefill requests.
    let max_chunks = requests.saturating_add(q_count / 6).saturating_add(2);
    header_and_sched + max_chunks * 32
}

/// Computes the 1024 B-aligned (512-bf16) L2-set-decorrelated row stride for BF16 index scores.
pub fn deepgemm_score_stride(max_entries: usize) -> usize {
    let aligned = max_entries.max(512).next_multiple_of(512);
    // Odd multiple of 512 bf16 (1024 B) prevents power-of-two L2 cache-set aliasing across rows
    // when `max_entries` is large (e.g., 128K / 1M context tables).
    aligned | 512
}

/// Arguments for Op 0 (`plan_meta`).
pub struct PlanDeepGemmMqaMetaArgs<'a> {
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub topk: usize,
    pub max_cand_blocks: usize,
    pub meta: &'a mut Tensor,
    pub vis_lens: &'a mut Tensor,
}

/// Op 0 (`plan_meta`): computes per-token `vis_lens` (`[2 * q_count]` I32: raw + candidate-capped)
/// and the balanced persistent `sms`-CTA schedule in `meta_buf` (once per ratio per step).
pub fn plan_deepgemm_mqa_meta(a: PlanDeepGemmMqaMetaArgs<'_>) -> Result<()> {
    let sms = device_sms()?;
    let module = compute::module(DEEPGEMM_INDEXER_SM100, &[("sms", Value::from(sms))])?;
    let requests = a.place.offsets.len() - 1;
    let tokens = a.place.positions.len();
    let mut args = [
        Arg::from(0i64),              // q_codes_ptr
        Arg::from(0i64),              // q_scales_ptr
        Arg::from(0i64),              // weights_ptr
        Arg::from(0i64),              // src_plane_ptr
        Arg::from(0i64),              // tables_ptr
        Arg::Read(a.place.slots),     // slots_ptr
        Arg::Read(a.place.positions), // positions_ptr
        Arg::Read(a.place.offsets),   // offsets_ptr
        Arg::from(0i64),              // candidates_ptr
        Arg::Write(a.meta),           // meta_ptr
        Arg::Write(a.vis_lens),       // vis_lens_ptr
        Arg::from(0i64),              // scores_ptr
        Arg::from(0i64),              // blk_max_ptr
        Arg::from(0i64),              // out_ptr
        Arg::from(0usize),            // total_pages
        Arg::from(a.q_offset),        // q_offset
        Arg::from(a.q_count),         // q_count
        Arg::from(requests),          // requests
        Arg::from(tokens),            // tokens
        Arg::from(0usize),            // width
        Arg::from(0usize),            // pitch
        Arg::from(0usize),            // page_stride
        Arg::from(0usize),            // key_off
        Arg::from(a.source.capacity), // capacity
        Arg::from(0usize),            // score_stride
        Arg::from(a.max_cand_blocks), // max_blocks
        Arg::from(a.source.ratio),    // ratio
        Arg::from(a.topk),            // topk
        Arg::from(0usize),            // op = 0 (plan_meta)
        Arg::from(0usize),            // flags
        Arg::from(0.0f32),            // scale
        Arg::from(0.0f32),            // _pad
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Arguments for Op 1 (`paged_mqa_score`).
pub struct DeepGemmPagedMqaScoreArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub meta: &'a Tensor,
    pub vis_lens: &'a Tensor,
    pub scores: &'a mut Tensor,
    pub blk_max: Option<&'a mut Tensor>,
    pub q_count: usize,
    pub topk: usize,
    pub scale: f32,
    pub check_short: bool,
}

/// Op 1 (`paged_mqa_score`): launches `hlse_sm100_paged_mqa_logits_kernel` (`kind::mxf4`,
/// `SPLIT_KV=256`, `kNumKVStages=10`, host `CUtensorMap`, BF16 reduction & BF16 logits).
pub fn launch_deepgemm_paged_mqa_score(a: DeepGemmPagedMqaScoreArgs<'_>) -> Result<()> {
    let sms = device_sms()?;
    let module = compute::module(DEEPGEMM_INDEXER_SM100, &[("sms", Value::from(sms))])?;
    let total_pages = a.src_plane.len();
    let width = a.src_plane.width();
    let pitch = a.place.tables.width();
    let pstride = page_stride(a.src_plane)?;
    let score_stride = a.scores.width();
    let emit_blkmax = a.blk_max.is_some();
    let max_blocks = a.blk_max.as_ref().map_or(0usize, |b| b.width());
    let flags = usize::from(emit_blkmax) | (usize::from(a.check_short) << 1);
    let blk_arg = match a.blk_max {
        Some(b) => Arg::Write(b),
        None => Arg::from(0i64),
    };
    let mut args = [
        Arg::Read(a.q_codes),
        Arg::Read(a.q_scales),
        Arg::Read(a.weights),
        Arg::Read(a.src_plane),
        Arg::Read(a.place.tables),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::Read(a.meta),
        Arg::Read(a.vis_lens),
        Arg::Write(a.scores),
        blk_arg,
        Arg::from(0i64),
        Arg::from(total_pages),
        Arg::from(0usize),
        Arg::from(a.q_count),
        Arg::from(a.place.offsets.len() - 1),
        Arg::from(a.place.positions.len()),
        Arg::from(width),
        Arg::from(pitch),
        Arg::from(pstride),
        Arg::from(a.source.key_off),
        Arg::from(a.source.capacity),
        Arg::from(score_stride),
        Arg::from(max_blocks),
        Arg::from(a.source.ratio),
        Arg::from(a.topk),
        Arg::from(1usize), // op = 1 (paged_mqa_score)
        Arg::from(flags),
        Arg::from(a.scale),
        Arg::from(0.0f32),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Arguments for Op 3 (`cand_mqa_score`, long-context `max_vis > 16384` candidate blocks).
pub struct DeepGemmCandMqaScoreArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub candidates: &'a Tensor,
    pub meta: &'a Tensor,
    pub vis_lens: &'a Tensor,
    pub scores: &'a mut Tensor,
    pub q_offset: usize,
    pub q_count: usize,
    pub topk: usize,
    pub scale: f32,
}

/// Op 3 (`cand_mqa_score`): scores ONLY candidate blocks when `meta->is_short == 0` (early exits
/// in `< 1 us` when `meta->is_short != 0`).
pub fn launch_deepgemm_cand_mqa_score(a: DeepGemmCandMqaScoreArgs<'_>) -> Result<()> {
    let sms = device_sms()?;
    let module = compute::module(DEEPGEMM_INDEXER_SM100, &[("sms", Value::from(sms))])?;
    let total_pages = a.src_plane.len();
    let width = a.src_plane.width();
    let pitch = a.place.tables.width();
    let pstride = page_stride(a.src_plane)?;
    let score_stride = a.scores.width();
    let topk_blocks = a.candidates.width();
    let mut args = [
        Arg::Read(a.q_codes),
        Arg::Read(a.q_scales),
        Arg::Read(a.weights),
        Arg::Read(a.src_plane),
        Arg::Read(a.place.tables),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::Read(a.place.offsets),
        Arg::Read(a.candidates),
        Arg::Read(a.meta),
        Arg::Read(a.vis_lens),
        Arg::Write(a.scores),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(total_pages),
        Arg::from(a.q_offset),
        Arg::from(a.q_count),
        Arg::from(a.place.offsets.len() - 1),
        Arg::from(a.place.positions.len()),
        Arg::from(width),
        Arg::from(pitch),
        Arg::from(pstride),
        Arg::from(a.source.key_off),
        Arg::from(a.source.capacity),
        Arg::from(score_stride),
        Arg::from(topk_blocks),
        Arg::from(a.source.ratio),
        Arg::from(a.topk),
        Arg::from(3usize), // op = 3 (cand_mqa_score)
        Arg::from(0usize),
        Arg::from(a.scale),
        Arg::from(0.0f32),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Arguments for Op 2 (`deepselect_topk_bf16`).
pub struct DeepSelectTopkBf16Args<'a> {
    pub scores: &'a Tensor,
    pub vis_lens: &'a Tensor,
    pub candidates: Option<&'a Tensor>,
    pub out: &'a mut Tensor,
    pub q_count: usize,
    pub vocab_size: usize,
    pub topk: usize,
}

fn build_deepselect_args(a: DeepSelectTopkBf16Args<'_>) -> [Arg<'_>; 32] {
    let score_stride = a.scores.width();
    let page_transform = a.candidates.is_some();
    let cand_stride = a.candidates.map_or(0usize, |c| c.width());
    let cand_arg = match a.candidates {
        Some(c) => Arg::Read(c),
        None => Arg::from(0i64),
    };
    let flags = usize::from(page_transform) << 2;
    [
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        cand_arg,
        Arg::from(0i64),
        Arg::Read(a.vis_lens),
        Arg::Read(a.scores),
        Arg::from(0i64),
        Arg::Write(a.out),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(a.q_count),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(a.vocab_size),
        Arg::from(score_stride),
        Arg::from(cand_stride),
        Arg::from(1usize),
        Arg::from(a.topk),
        Arg::from(2usize), // op = 2 (deepselect_topk_bf16)
        Arg::from(flags),
        Arg::from(0.0f32),
        Arg::from(0.0f32),
    ]
}

/// Launches DeepSelect BF16 top-512 on the forward stream.
pub fn launch_deepselect_topk_bf16(a: DeepSelectTopkBf16Args<'_>) -> Result<()> {
    debug_assert_eq!(a.scores.dtype(), DType::Bf16);
    let sms = device_sms()?;
    let module = compute::module(DEEPGEMM_INDEXER_SM100, &[("sms", Value::from(sms))])?;
    let mut args = build_deepselect_args(a);
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Starts non-TMEM DeepSelect BF16 top-512 on the branch stream beside `Attention::wq_b`.
pub fn start_deepselect_topk_bf16<'a>(
    a: DeepSelectTopkBf16Args<'a>,
) -> Result<Option<Started<'a>>> {
    debug_assert_eq!(a.scores.dtype(), DType::Bf16);
    let sms = device_sms()?;
    let module = compute::module(DEEPGEMM_INDEXER_SM100, &[("sms", Value::from(sms))])?;
    let args = build_deepselect_args(a);
    compute::start(&module, Grid::linear(1), args.into()).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deepgemm_score_stride_is_1024b_aligned_and_odd_512_decorrelated() {
        for entries in [1usize, 512, 4096, 8192, 16_384, 131_072, 1_048_576] {
            let stride = deepgemm_score_stride(entries);
            assert!(stride >= entries);
            assert_eq!((stride * 2) % 1024, 0);
            assert_eq!(stride % 1024, 512);
        }
        assert!(deepgemm_mqa_meta_bytes(152, 48, 288) >= 16 + 153 * 8 + 48 * 32);
    }
}
