//! Candidate-stage sparse indexer scoring and top-k selection kernels.

use hlse::compute::{self, Arg, Grid, Value};
use hlse::kernel::{Kernel, Op, listed};
use hlse::tensor::{DType, Tensor};
use hlse::{Result, register};

use super::sources::{INDEX_SCORE_SM100, RADIX_TOPK_CUDA};
use crate::kernels::kv::{KvPlacement, SourceRows, page_stride};
use crate::kernels::{Param, device_sms, launch, supports_tcgen05_sm10x, warps};

/// The arguments of [`IndexScoreCandidates`].
pub struct IndexScoreCandidatesArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub candidates: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub topk: usize,
    pub block_size: usize,
    pub scale: f32,
    pub is_prefill: bool,
    pub scores: &'a mut Tensor,
}

/// Level-2 indexer scoring: scores ONLY entries inside layer-20's candidate blocks.
pub struct IndexScoreCandidates;

impl Op for IndexScoreCandidates {
    const NAME: &'static str = "index_score_candidates";
    type Args<'a> = IndexScoreCandidatesArgs<'a>;

    fn arguments<'a>(a: &'a mut IndexScoreCandidatesArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_codes),
            Arg::Read(a.q_scales),
            Arg::Read(a.weights),
            Arg::Read(a.candidates),
            Arg::Read(a.src_plane),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.topk),
            Arg::from(a.block_size),
            Arg::from(a.scale),
            Arg::from(usize::from(a.is_prefill)),
            Arg::Write(a.scores),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<IndexScoreCandidatesArgs<'a>> {
        let [
            q_codes,
            q_scales,
            weights,
            candidates,
            src_plane,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            topk,
            block_size,
            scale,
            is_prefill,
            scores,
        ] = listed(Self::NAME, arguments)?;
        Ok(IndexScoreCandidatesArgs {
            q_codes: q_codes.read()?,
            q_scales: q_scales.read()?,
            weights: weights.read()?,
            candidates: candidates.read()?,
            src_plane: src_plane.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            topk: topk.integer()?,
            block_size: block_size.integer()?,
            scale: scale.float()?,
            is_prefill: is_prefill.integer::<usize>()? != 0,
            scores: scores.write()?,
        })
    }
}

/// Decides whether Level-2 candidate scoring should use request-grouped
/// `dsv41_index_score_cand_g4_sm100` rather than token-parallel `dsv41_index_score_cand_sm100`.
///
/// Prefill CUDA graph buckets pad `requests` to `max_decode_rows` (e.g., `128`) even when one
/// request owns all tokens (`offsets = [0, 4096, 4096, ...]`), so request-grouped scheduling
/// would assign only `2 * sms / 128 = 2` CTAs (1 SM) to all 4096 tokens while 127 empty groups
/// exit immediately. Prefill therefore always stays on token-parallel `index_score_cand_sm100`.
pub(crate) fn candidates_use_g4(
    is_prefill: bool,
    sharded: bool,
    requests: usize,
    total_tokens: usize,
    q_count: usize,
    sms: usize,
) -> bool {
    if is_prefill {
        return false;
    }
    let min_g4_q = if sharded { 8usize } else { 48usize };
    let max_g4_splits = if sharded { 64usize } else { 16usize };
    q_count >= min_g4_q
        && (total_tokens <= 4 * requests || requests.saturating_mul(max_g4_splits) >= 2 * sms)
}

fn launch_index_score_candidates(
    a: IndexScoreCandidatesShardedArgs<'_>,
    sharded: bool,
) -> Result<()> {
    let IndexScoreCandidatesShardedArgs {
        q_codes,
        q_scales,
        weights,
        candidates,
        src_plane,
        place,
        source,
        q_offset,
        q_count,
        topk,
        block_size,
        scale,
        is_prefill,
        scores,
    } = a;
    let shape = q_codes.shape();
    let (q_rows, heads, index) = (shape[0], shape[1], shape[2]);
    let q_count = q_count.min(q_rows);
    if q_count == 0 {
        return Ok(());
    }
    let topk_blocks = candidates.width();
    let requests = place.offsets.len() - 1;
    let total_tokens = place.positions.len();
    let width = src_plane.width();
    let page_size = src_plane.shape()[1];
    let pitch = place.tables.width();

    let sms = device_sms()?;
    let sm100 = supports_tcgen05_sm10x()?;

    // Dispatch Blackwell `sm_100a` 14-warp 2-CTAs/SM 2D-TMA page-strided 8-consumer 4-token
    // request-grouped Level-2 candidate indexer (`dsv41_index_score_cand_g4_sm100`, 256 TMEM cols,
    // `STAGES=3`, `CHUNK_BLKS=1024`, `79,872 B` SMEM, <= 64 regs, `4` scale warps, 0 spills).
    // Targeting `wave = 2 * sms` doubles TMA/scale issue rate and page-strided split-K parallelism.
    // The query-count bounds (8 sharded, 48 unsharded) are fitted on the 128K Pareto points (1,
    // 8, 16, 32 and 64 requests of 4 tokens); no general rule is derived.
    let max_g4_splits = if sharded { 64usize } else { 16usize };
    if sm100
        && heads == 32
        && index == 128
        && block_size == 8
        && source.ratio == 1
        && page_size == 64
        && (source.key_off * 2).is_multiple_of(16)
        && (width * 2).is_multiple_of(16)
        && candidates_use_g4(is_prefill, sharded, requests, total_tokens, q_count, sms)
    {
        let total_groups = requests.max(1);
        let active_groups = if q_count >= total_tokens {
            total_groups
        } else {
            total_groups
                .saturating_mul(q_count)
                .div_ceil(total_tokens.max(1))
                .clamp(1, total_groups)
        };
        let wave = 2 * sms;
        let splits = (wave / active_groups).clamp(1, max_g4_splits);
        let work_groups = if active_groups >= total_groups {
            total_groups
        } else {
            (active_groups + 2).min(total_groups)
        };
        let grid_blocks = (work_groups * splits).clamp(1, wave);
        let total_pages = src_plane.len();
        // Two 128 B tensormaps per CTA: slot 0 = 8-row candidate block (`> 16K`), slot 1 =
        // 64-row full page (`<= 16K` unfiltered contiguous fast path).
        let mut tmap_ws = Tensor::temporary(&[(grid_blocks * 2 + 1) * 128], DType::U8);
        let module = compute::module(
            INDEX_SCORE_SM100,
            &[
                ("kernel", Value::Text("index_score_cand_g4_sm100")),
                ("RATIO", Value::from(source.ratio)),
                ("HEADS", Value::from(heads)),
                ("INDEX", Value::from(index)),
                ("TOPK", Value::from(topk)),
                ("PAGE", Value::from(page_size)),
                ("CBLOCK", Value::from(block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(q_codes),
            Arg::Read(q_scales),
            Arg::Read(weights),
            Arg::Read(candidates),
            Arg::Read(src_plane),
            Arg::Read(place.tables),
            Arg::Read(place.slots),
            Arg::Read(place.positions),
            Arg::Read(place.offsets),
            Arg::Write(scores),
            Arg::Write(&mut tmap_ws),
            Arg::from(total_pages),
            Arg::from(q_offset),
            Arg::from(q_count),
            Arg::from(requests),
            Arg::from(total_tokens),
            Arg::from(width),
            Arg::from(pitch),
            Arg::from(page_stride(src_plane)?),
            Arg::from(source.key_off),
            Arg::from(source.capacity),
            Arg::from(scale),
            Arg::from(splits),
        ];
        return compute::launch(
            &module,
            Grid {
                blocks: [grid_blocks, 1, 1],
            },
            &mut args,
        );
    }

    // Dispatch Blackwell `sm_100a` persistent (`4 CTAs/SM`) `tcgen05` Level-2 candidate
    // indexer (`M=128 x N=32 x K=128`, `tcgen05.ld.x32`, early `acc_empty` release).
    // Choosing a power-of-two `splits` in `2..=64` divides the 128 candidate slabs evenly and
    // saturates resident CTA slots without tail waves.
    if sm100 && heads == 32 && index == 128 {
        let max_ctas = 4 * sms;
        let target_splits = (2 * max_ctas) / q_count.max(1);
        let splits =
            (1usize << (usize::BITS - 1 - target_splits.max(2).leading_zeros())).clamp(2, 64);
        let grid_blocks = (q_count * splits).clamp(1, max_ctas);
        let module = compute::module(
            INDEX_SCORE_SM100,
            &[
                ("kernel", Value::Text("index_score_cand_sm100")),
                ("RATIO", Value::from(source.ratio)),
                ("HEADS", Value::from(heads)),
                ("INDEX", Value::from(index)),
                ("TOPK", Value::from(topk)),
                ("PAGE", Value::from(page_size)),
                ("CBLOCK", Value::from(block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(q_codes),
            Arg::Read(q_scales),
            Arg::Read(weights),
            Arg::Read(candidates),
            Arg::Read(src_plane),
            Arg::Read(place.tables),
            Arg::Read(place.slots),
            Arg::Read(place.positions),
            Arg::Read(place.offsets),
            Arg::Write(scores),
            Arg::from(q_offset),
            Arg::from(q_count),
            Arg::from(requests),
            Arg::from(total_tokens),
            Arg::from(width),
            Arg::from(pitch),
            Arg::from(page_stride(src_plane)?),
            Arg::from(source.key_off),
            Arg::from(source.capacity),
            Arg::from(scale),
            Arg::from(splits),
        ];
        return compute::launch(
            &module,
            Grid {
                blocks: [grid_blocks, 1, 1],
            },
            &mut args,
        );
    }

    if sharded {
        return Err(hlse::Error::new(
            "index_score_candidates_sharded requires sm_100a with 32x128 indexer",
        ));
    }

    let [page, lanes] = place.constants(src_plane);
    let sizes = place.sizes(src_plane)?;
    let splits = (2 * sms / q_count.max(1)).clamp(1, 16);

    let mut params = vec![
        Param::Read("q_codes_ptr", q_codes),
        Param::Read("q_scales_ptr", q_scales),
        Param::Read("w_ptr", weights),
        Param::Read("candidates_ptr", candidates),
        Param::Read("src_plane_ptr", src_plane),
    ];
    params.extend(place.params());
    params.push(Param::Write("scores_ptr", scores));
    params.extend(sizes);
    params.extend([
        Param::Int("key", source.key_off),
        Param::Int("capacity", source.capacity),
        Param::Float("scale", scale),
        Param::Int("splits", splits),
    ]);
    launch(
        "index_score_candidates",
        params,
        &[
            ("RATIO", Value::from(source.ratio)),
            ("HEADS", Value::from(heads)),
            ("INDEX", Value::from(index)),
            ("TOPK", Value::from(topk)),
            ("CBLOCK", Value::from(block_size)),
            ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ("BLOCK", Value::Integer(128)),
            page,
            lanes,
            warps(4),
            ("num_stages", Value::Integer(2)),
        ],
        [q_count, splits, 1],
    )
}

struct IndexScoreCandidatesKernel;

impl Kernel<IndexScoreCandidates> for IndexScoreCandidatesKernel {
    fn launch(&self, a: IndexScoreCandidatesArgs<'_>) -> Result<()> {
        let q_count = a.q_codes.len();
        launch_index_score_candidates(
            IndexScoreCandidatesShardedArgs {
                q_codes: a.q_codes,
                q_scales: a.q_scales,
                weights: a.weights,
                candidates: a.candidates,
                src_plane: a.src_plane,
                place: a.place,
                source: a.source,
                q_offset: 0,
                q_count,
                topk: a.topk,
                block_size: a.block_size,
                scale: a.scale,
                is_prefill: a.is_prefill,
                scores: a.scores,
            },
            false,
        )
    }
}

/// The arguments of [`SelectTopkCandidates`].
pub struct SelectTopkCandidatesArgs<'a> {
    pub scores: &'a Tensor,
    pub candidates: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub block_size: usize,
    pub out: &'a mut Tensor,
}

/// Selects top-K entries from compact candidate scores and restores original entry indices.
pub struct SelectTopkCandidates;

impl Op for SelectTopkCandidates {
    const NAME: &'static str = "select_topk_candidates";
    type Args<'a> = SelectTopkCandidatesArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkCandidatesArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores), Arg::Read(a.candidates)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([Arg::from(a.block_size), Arg::Write(a.out)]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkCandidatesArgs<'a>> {
        let [
            scores,
            candidates,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            block_size,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectTopkCandidatesArgs {
            scores: scores.read()?,
            candidates: candidates.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            block_size: block_size.integer()?,
            out: out.write()?,
        })
    }
}

fn launch_select_topk_candidates(
    scores: &Tensor,
    candidates: &Tensor,
    place: KvPlacement<'_>,
    source: SourceRows,
    q_offset: usize,
    block_size: usize,
    out: &mut Tensor,
) -> Result<()> {
    let q_count = out.len();
    if q_count == 0 {
        return Ok(());
    }
    let topk = out.width();
    let topk_blocks = candidates.width();
    let requests = place.offsets.len() - 1;
    let total_tokens = place.positions.len();
    let module = compute::module(
        RADIX_TOPK_CUDA,
        &[
            ("KERNEL", Value::Text("dsv41_select_topk_candidates")),
            ("RATIO", Value::from(source.ratio)),
            ("TOPK", Value::from(topk)),
            ("CBLOCK", Value::from(block_size)),
            ("TOPK_BLOCKS", Value::from(topk_blocks)),
        ],
    )?;
    let mut args = vec![
        Arg::Read(scores),
        Arg::Read(candidates),
        Arg::Read(place.slots),
        Arg::Read(place.positions),
        Arg::Read(place.offsets),
        Arg::Write(out),
        Arg::from(q_offset),
        Arg::from(requests),
        Arg::from(total_tokens),
        Arg::from(source.capacity),
    ];
    compute::launch(&module, Grid::linear(q_count), &mut args)
}

struct SelectTopkCandidatesKernel;

impl Kernel<SelectTopkCandidates> for SelectTopkCandidatesKernel {
    fn launch(&self, a: SelectTopkCandidatesArgs<'_>) -> Result<()> {
        launch_select_topk_candidates(
            a.scores,
            a.candidates,
            a.place,
            a.source,
            0,
            a.block_size,
            a.out,
        )
    }
}

/// The arguments of [`IndexScoreCandidatesSharded`].
pub struct IndexScoreCandidatesShardedArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub candidates: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub topk: usize,
    pub block_size: usize,
    pub scale: f32,
    pub is_prefill: bool,
    pub scores: &'a mut Tensor,
}

/// TP-sharded Level-2 candidate-filtered indexer scoring over shard-local inputs starting at
/// global token `q_offset`.
pub struct IndexScoreCandidatesSharded;

impl Op for IndexScoreCandidatesSharded {
    const NAME: &'static str = "index_score_candidates_sharded";
    type Args<'a> = IndexScoreCandidatesShardedArgs<'a>;

    fn arguments<'a>(a: &'a mut IndexScoreCandidatesShardedArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_codes),
            Arg::Read(a.q_scales),
            Arg::Read(a.weights),
            Arg::Read(a.candidates),
            Arg::Read(a.src_plane),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.q_offset),
            Arg::from(a.q_count),
            Arg::from(a.topk),
            Arg::from(a.block_size),
            Arg::from(a.scale),
            Arg::from(usize::from(a.is_prefill)),
            Arg::Write(a.scores),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<IndexScoreCandidatesShardedArgs<'a>> {
        let [
            q_codes,
            q_scales,
            weights,
            candidates,
            src_plane,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            q_count,
            topk,
            block_size,
            scale,
            is_prefill,
            scores,
        ] = listed(Self::NAME, arguments)?;
        Ok(IndexScoreCandidatesShardedArgs {
            q_codes: q_codes.read()?,
            q_scales: q_scales.read()?,
            weights: weights.read()?,
            candidates: candidates.read()?,
            src_plane: src_plane.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            q_count: q_count.integer()?,
            topk: topk.integer()?,
            block_size: block_size.integer()?,
            scale: scale.float()?,
            is_prefill: is_prefill.integer::<usize>()? != 0,
            scores: scores.write()?,
        })
    }
}

struct IndexScoreCandidatesShardedKernel;

impl Kernel<IndexScoreCandidatesSharded> for IndexScoreCandidatesShardedKernel {
    fn launch(&self, a: IndexScoreCandidatesShardedArgs<'_>) -> Result<()> {
        launch_index_score_candidates(a, true)
    }
}

/// The arguments of [`SelectTopkCandidatesSharded`].
pub struct SelectTopkCandidatesShardedArgs<'a> {
    pub scores: &'a Tensor,
    pub candidates: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub block_size: usize,
    pub out: &'a mut Tensor,
}

/// TP-sharded Level-2 candidate top-k reading global `place` at `q_offset + local_q` and writing
/// shard-local `out[local_q]`.
pub struct SelectTopkCandidatesSharded;

impl Op for SelectTopkCandidatesSharded {
    const NAME: &'static str = "select_topk_candidates_sharded";
    type Args<'a> = SelectTopkCandidatesShardedArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkCandidatesShardedArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores), Arg::Read(a.candidates)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.q_offset),
            Arg::from(a.block_size),
            Arg::Write(a.out),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkCandidatesShardedArgs<'a>> {
        let [
            scores,
            candidates,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            block_size,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectTopkCandidatesShardedArgs {
            scores: scores.read()?,
            candidates: candidates.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            block_size: block_size.integer()?,
            out: out.write()?,
        })
    }
}

struct SelectTopkCandidatesShardedKernel;

impl Kernel<SelectTopkCandidatesSharded> for SelectTopkCandidatesShardedKernel {
    fn launch(&self, a: SelectTopkCandidatesShardedArgs<'_>) -> Result<()> {
        launch_select_topk_candidates(
            a.scores,
            a.candidates,
            a.place,
            a.source,
            a.q_offset,
            a.block_size,
            a.out,
        )
    }
}

pub(super) fn register() {
    register::kernel::<IndexScoreCandidates>("", IndexScoreCandidatesKernel);
    register::kernel::<SelectTopkCandidates>("", SelectTopkCandidatesKernel);
    register::kernel::<IndexScoreCandidatesSharded>("", IndexScoreCandidatesShardedKernel);
    register::kernel::<SelectTopkCandidatesSharded>("", SelectTopkCandidatesShardedKernel);
}

#[cfg(test)]
mod tests {
    use super::candidates_use_g4;

    #[test]
    fn candidates_g4_skips_padded_prefill_buckets_and_keeps_k5_verify() {
        let sms = 148;
        // Prefill CUDA graph buckets pad `requests = 128` even for a single prompt; must NEVER
        // route into request-grouped `cand_g4` (which would give request 0 only 2 CTAs / 1 SM).
        assert!(!candidates_use_g4(true, false, 128, 4096, 4096, sms));
        assert!(!candidates_use_g4(true, false, 128, 2048, 2048, sms));
        assert!(!candidates_use_g4(true, false, 128, 512, 512, sms));
        assert!(!candidates_use_g4(true, true, 128, 4096, 1024, sms));

        // K=5 speculative verify (`is_prefill = false`, `6` tokens/req) stays on `cand_g4`
        // once `requests * 16 >= 2 * sms` (c=128/192: `requests = 32/48`).
        assert!(candidates_use_g4(false, false, 32, 192, 192, sms));
        assert!(candidates_use_g4(false, false, 48, 288, 288, sms));
        // 4-token verify (`c=64`, `requests = 16`, `tokens = 64`) stays on `cand_g4`.
        assert!(candidates_use_g4(false, false, 16, 64, 64, sms));
    }
}
