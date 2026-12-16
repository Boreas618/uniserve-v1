//! DeepSeek-V4.1's attention (`Attention`, `Compressor` and two-level sparse `Indexer`) over
//! the 16-plane compact MXFP8/NVFP4 paged context layout.
//!
//! PlaneMap (`PLANES = 16`, `PLANE_WIDTH = 1216` BF16 = `2,432 B` per plane):
//! - Planes `0..10`: 40 layers' packed MXFP8 sliding-window keys (4 layers/plane, `272` BF16
//!   = `544 B` each: `512` E4M3 codes + `16` UE8M0 scales + `16 B` pad).
//! - Planes `10..16`:
//!   - Ratio-2 sources `s in 0..3` (layers `2, 8, 14`): FP32 `pool_kv` (`1024` BF16) at plane
//!     `10 + 2*s` offset `0`, FP32 `pool_score` (`1024` BF16) at plane `10 + 2*s + 1` offset `0`.
//!   - All 4 KV sources `s in 0..4` (layers `2, 8, 14, 20`): packed NVFP4 `entry` (`144` BF16 =
//!     `288 B`) at plane `10 + s` offset `1024`, packed MXFP4 `index_key` (`48` BF16 = `96 B`) at
//!     plane `10 + s` offset `1168`. (`1024 + 144 + 48 = 1216` exact.)

use std::cell::RefCell;

use hlse::checkpoint::AxisRuns;
use hlse::compute::Started;
use layers::nn::RmsNorm;
use layers::ops::{Gemm, GemmArgs, InvFreq, InvFreqArgs, Mxfp8Gemm};
use layers::prelude::*;

use crate::config::{AttentionConfig, Config, RopeConfig};
use crate::hyper::{NormQuant, Partial};
use crate::kernels::indexer::{
    DeepGemmCandMqaScoreArgs, DeepGemmPagedMqaScoreArgs, DeepSelectTopkBf16Args,
    IndexScoreCandidatesSharded, IndexScoreCandidatesShardedArgs, IndexScoreFullBlockMaxSharded,
    IndexScoreFullBlockMaxShardedArgs, PlanDeepGemmMqaMetaArgs, ReindexSelectArgs,
    SelectCandidateBlocksBlockMaxSharded, SelectCandidateBlocksBlockMaxShardedArgs,
    SelectTopkCandidatesSharded, SelectTopkCandidatesShardedArgs, SelectTopkFullBlockMaxSharded,
    SelectTopkFullBlockMaxShardedArgs, SliceSwizzledScales, SliceSwizzledScalesArgs,
    deepgemm_mqa_meta_bytes, deepgemm_score_stride, launch_deepgemm_cand_mqa_score,
    launch_deepgemm_paged_mqa_score, launch_deepselect_topk_bf16, plan_deepgemm_mqa_meta,
    start_deepselect_topk_bf16, start_reindex_select,
};
use crate::kernels::{
    AttendRopeInvQuant, AttendRopeInvQuantDedup, AttendRopeInvQuantDedupArgs, AttentionQuant,
    AttentionQuantArgs, AttnOverlapCompressArgs, AttnOverlapSelectCandidateBlocksBlockMaxArgs,
    AttnOverlapSelectTopkCandidatesArgs, AttnOverlapSelectTopkFullBlockMaxArgs,
    AttnOverlapWeightsProj, AttnOverlapWeightsProjArgs, Compress, CompressArgs,
    IndexScoreCandidates, IndexScoreCandidatesArgs, IndexScoreFull, IndexScoreFullArgs,
    IndexScoreFullBlockMax, IndexScoreFullBlockMaxArgs, KvPlacement, REINDEX_MAX_ROWS, RopeHeads,
    RopeHeadsArgs, RopeHeadsIndex, RopeHeadsIndexArgs, Rotation, SelectCandidateBlocks,
    SelectCandidateBlocksArgs, SelectCandidateBlocksBlockMax, SelectCandidateBlocksBlockMaxArgs,
    SelectTopkAndBlocks, SelectTopkAndBlocksArgs, SelectTopkCandidates, SelectTopkCandidatesArgs,
    SelectTopkFull, SelectTopkFullArgs, SelectTopkFullBlockMax, SelectTopkFullBlockMaxArgs,
    SelectionUnion, SelectionUnionArgs, SourceRows, SplitQKvNormCommit, SplitQKvNormCommitArgs,
    capability_at_least, launch_select_topk_candidates, launch_select_topk_full_blkmax,
    start_compress, start_select_candidate_blocks_blkmax, start_select_topk_candidates,
    start_select_topk_full_blkmax, start_weights_proj, supports_tcgen05_sm10x,
};
use crate::linear::BlockScaled;

/// Maximum number of planes supported by the static context field names ([`PLANE_FIELDS`]).
pub const MAX_PLANES: usize = 32;

/// The channels of a position's key and value head of a context (`MARK = 16` BF16).
pub(crate) const MARK: usize = 16;

/// The names of a context's planes, in order: plane `p` is the field `PLANE_FIELDS[p]` of the
/// context's one layer, so every plane of a block lies in the block's one page and one table
/// names the pages of them all.
pub(crate) const PLANE_FIELDS: [&str; MAX_PLANES] = [
    "plane0", "plane1", "plane2", "plane3", "plane4", "plane5", "plane6", "plane7", "plane8",
    "plane9", "plane10", "plane11", "plane12", "plane13", "plane14", "plane15", "plane16",
    "plane17", "plane18", "plane19", "plane20", "plane21", "plane22", "plane23", "plane24",
    "plane25", "plane26", "plane27", "plane28", "plane29", "plane30", "plane31",
];

/// Packed MXFP8 window key stride in BF16 elements for a given `head_dim`:
/// `head_dim` E4M3 codes + `head_dim / 32` UE8M0 scales, padded to a 32-byte boundary
/// (`544 B = 272 BF16` for `head_dim = 512`).
pub const fn win_stride_bf16(head_dim: usize) -> usize {
    (head_dim + head_dim.div_ceil(32)).next_multiple_of(32) / 2
}

/// Packed NVFP4 compressed KV entry width in BF16 elements for a given `head_dim`:
/// `head_dim / 2` FP4 code bytes + `head_dim / 16` FP8 scale bytes, padded to 32 bytes
/// (`288 B = 144 BF16` for `head_dim = 512`).
pub const fn entry_bf16(head_dim: usize) -> usize {
    (head_dim / 2 + head_dim.div_ceil(16)).next_multiple_of(32) / 2
}

/// Packed MXFP4 compressed index key width in BF16 elements for a given `index_head_dim`:
/// `index_head_dim / 2` FP4 code bytes + `index_head_dim / 16` FP8 scale bytes, padded to 32 bytes
/// (`96 B = 48 BF16` for `index_head_dim = 128`).
pub const fn key_bf16(index_head_dim: usize) -> usize {
    (index_head_dim / 2 + index_head_dim.div_ceil(16)).next_multiple_of(32) / 2
}

/// Byte budget for the full-context Level-1 indexer `scores` scratch buffer per chunk.
/// Computes dynamic query chunk rows (`budget / (capacity * sizeof(u32))`) so context scales to
/// 1M+ without hardcoded context caps, while keeping decode/verify batches up to 512 tokens/rank
/// unchunked at 1M (`capacity = 1,048,576` -> 512 rows = 2 GiB, `524,288` -> 1024 rows = 2 GiB;
/// `c=192` `M=288` allocates only 1.15 GiB and stays on the single-chunk fast path on layer 20).
const INDEX_SCORES_BUDGET_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Where one layer's window key and optional compressed source lie in the 16-plane layout.
#[derive(Clone, Copy, Debug)]
pub struct LayerRows {
    /// Plane index holding this layer's packed MXFP8 window key (`0..10`).
    pub win_plane: usize,
    /// Offset in BF16 elements inside `win_plane` (`0, 272, 544, 816`).
    pub win_off: usize,
    /// Positions one compressed entry pools (`0` for pure sliding-window layers).
    pub ratio: usize,
    /// Index into [`PlaneMap::sources`].
    pub source: Option<usize>,
}

/// Compact multi-plane KV/index context layout derived from `AttentionConfig`,
/// `index_head_dim`, and `num_hidden_layers`.
#[derive(Clone, Debug)]
pub struct PlaneMap {
    pub layers: Vec<LayerRows>,
    pub sources: Vec<SourceRows>,
    pub window: usize,
    /// Number of leading planes (`0..win_planes`) storing packed MXFP8 sliding-window keys
    /// (up to 4 layers per plane).
    pub win_planes: usize,
    pub planes: usize,
    pub plane_width: usize,
}

impl PlaneMap {
    /// Derives the compact multi-plane layout from `attention`, `index_head_dim`,
    /// `num_hidden_layers`, and `positions` maximum sequence positions.
    pub fn new(
        attention: &AttentionConfig,
        index_head_dim: usize,
        num_hidden_layers: usize,
        positions: usize,
    ) -> Result<Self> {
        let kv_dim = attention.head_dim;
        if kv_dim == 0 || !kv_dim.is_multiple_of(32) {
            return Err(Error::new(format!(
                "attention.head_dim ({kv_dim}) must be a positive multiple of 32 for MXFP8/NVFP4 KV packing"
            )));
        }
        if index_head_dim == 0 || !index_head_dim.is_multiple_of(16) {
            return Err(Error::new(format!(
                "index_head_dim ({index_head_dim}) must be a positive multiple of 16 for MXFP4 index packing"
            )));
        }
        if num_hidden_layers == 0 {
            return Err(Error::new("num_hidden_layers must be positive"));
        }
        if positions == 0 {
            return Err(Error::new("positions must be positive"));
        }
        if attention.sliding_window == 0 {
            return Err(Error::new("attention.sliding_window must be positive"));
        }
        let win_stride = win_stride_bf16(kv_dim);
        // Pooling planes hold two `kv_dim` BF16 slots (`0..2 * kv_dim`), followed by the packed
        // compressed KV entry and index key.
        let entry_off = 2 * kv_dim;
        let key_off = entry_off + entry_bf16(kv_dim);
        let plane_width = (key_off + key_bf16(index_head_dim)).max(4 * win_stride);

        let win_planes = num_hidden_layers.div_ceil(4);

        // First pass: count unique ratio > 1 pooling sources so every source's `src_plane` can be
        // assigned disjoint from its own `(pool_kv_plane, pool_sc_plane)` without aliasing.
        let mut pooling_sources = 0usize;
        for layer in 0..num_hidden_layers {
            let ratio = attention.ratio(layer);
            if ratio > 1 && attention.kv_source(layer) == Some(layer) {
                pooling_sources += 1;
            }
        }
        // Each ratio > 1 source owns 2 pooling planes `(kv, sc)`; a single pooling source needs
        // one extra plane so `src_plane` stays disjoint from its own pair.
        let mut planes = win_planes
            + match pooling_sources {
                0 => 0,
                1 => 3,
                n => 2 * n,
            };

        let mut sources = Vec::new();
        let mut layers = Vec::new();
        let mut pool_pair = 0usize;
        let mut ratio1_sources = 0usize;

        for layer in 0..num_hidden_layers {
            let win_plane = layer / 4;
            let win_off = (layer % 4) * win_stride;
            let ratio = attention.ratio(layer);
            let source = match ratio {
                0 => None,
                _ => {
                    let Some(owner) = attention.kv_source(layer) else {
                        return Err(Error::new(format!(
                            "layer {layer} has entries of no source"
                        )));
                    };
                    if attention.ratio(owner) != ratio {
                        return Err(Error::new(format!(
                            "layer {layer} of ratio {ratio} reads layer {owner}'s entries"
                        )));
                    }
                    if owner == layer {
                        let (src_plane, pool_kv_plane, pool_sc_plane) = if ratio == 1 {
                            let sp = if pooling_sources > 0 {
                                win_planes + 2 * ratio1_sources + 1
                            } else {
                                win_planes + ratio1_sources
                            };
                            ratio1_sources += 1;
                            planes = planes.max(sp + 1);
                            (sp, 0, 1)
                        } else {
                            let kv_p = win_planes + 2 * pool_pair;
                            let sc_p = kv_p + 1;
                            let sp = if pooling_sources == 1 {
                                win_planes + 2
                            } else {
                                win_planes + 2 * ((pool_pair + 1) % pooling_sources)
                            };
                            pool_pair += 1;
                            (sp, kv_p, sc_p)
                        };
                        sources.push(SourceRows {
                            ratio,
                            src_plane,
                            entry_off,
                            key_off,
                            pool_kv_plane,
                            pool_sc_plane,
                            capacity: positions / ratio,
                        });
                    }
                    Some(sources.len() - 1)
                }
            };
            layers.push(LayerRows {
                win_plane,
                win_off,
                ratio,
                source,
            });
        }

        if planes > PLANE_FIELDS.len() {
            return Err(Error::new(format!(
                "compact plane layout needs {planes} planes, exceeding PLANE_FIELDS capacity {}",
                PLANE_FIELDS.len()
            )));
        }

        Ok(Self {
            layers,
            sources,
            window: attention.sliding_window,
            win_planes,
            planes,
            plane_width,
        })
    }
}

/// The rotary embeddings of the model's layers (plain base theta and YaRN compressed theta).
pub struct Rope {
    plain: Tensor,
    compressed: Tensor,
    yarn: (f32, f32, f32),
}

impl Rope {
    pub fn new(rope: &RopeConfig, qk_rope_head_dim: usize) -> Result<Self> {
        let frequencies = |theta: f32| -> Result<Tensor> {
            let mut out = Tensor::unbound();
            call::<InvFreq>(InvFreqArgs {
                theta,
                dim: qk_rope_head_dim,
                axes: 1,
                out: &mut out,
            })?;
            Ok(out)
        };

        Ok(Self {
            plain: frequencies(rope.rope_theta)?,
            compressed: frequencies(rope.compress_rope_theta)?,
            yarn: rope.yarn(qk_rope_head_dim),
        })
    }

    pub fn of(&self, compresses: bool) -> Rotation<'_> {
        match compresses {
            true => Rotation {
                freq: &self.compressed,
                yarn: Some(self.yarn),
            },
            false => Rotation {
                freq: &self.plain,
                yarn: None,
            },
        }
    }

    /// Plain inverse frequencies (`rope_theta`), used by pure sliding-window and DSpark layers.
    pub fn plain_freq(&self) -> &Tensor {
        &self.plain
    }
}

struct Compressor {
    projections: BlockScaled,
    norm: RmsNorm,
    wk: Tensor,
    k_norm: Tensor,
    rows: SourceRows,
}

struct Indexer {
    /// Separate index query projection; `None` when merged into [`Attention::wq_b`] on unsharded
    /// Blackwell `TP=1`/`DEP` (`[32768 + 4096, 1280]`).
    wq_b: Option<BlockScaled>,
    weights_proj: Tensor,
    heads: usize,
    dim: usize,
    topk: usize,
    is_candidate_source: bool,
    uses_candidates: bool,
    candidate_topk_blocks: usize,
    candidate_block_size: usize,
    rank: usize,
    ranks: usize,
}

/// One backbone layer's attention on one rank.
pub struct Attention {
    wq_kv: BlockScaled,
    q_norm: Tensor,
    wq_b: BlockScaled,
    kv_norm: Tensor,
    wo_a: BlockScaled,
    wo_b: BlockScaled,
    sink: Tensor,
    compressor: Option<Compressor>,
    indexer: Option<Indexer>,
    rows: LayerRows,
    source: Option<SourceRows>,
    win_planes: usize,
    window: usize,
    heads: usize,
    groups: usize,
    head_dim: usize,
    q_lora_rank: usize,
    eps: f32,
}

impl Attention {
    pub fn new(
        config: &Config,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        layer: usize,
        layout: &PlaneMap,
    ) -> Result<Self> {
        let attn = &config.attention;
        let idx = &config.indexer;
        let split = mesh.tensor;
        let parts = split.parts as usize;
        if !attn.num_attention_heads.is_multiple_of(parts) || !attn.o_groups.is_multiple_of(parts) {
            return Err(Error::new(format!(
                "{} heads in {} groups over {parts} ranks",
                attn.num_attention_heads, attn.o_groups
            )));
        }
        let (column, row) = match parts {
            1 => (Parallel::None, Parallel::None),
            _ => (Parallel::Column(split), Parallel::Row(split)),
        };
        let eps = config.rms_norm_eps;
        let rows = layout.layers[layer];
        let source = rows.source.map(|index| layout.sources[index]);
        let owns = attn.kv_source_layer_ids.contains(&layer) && rows.ratio > 0;
        let indexes = idx.index_source_layer_ids.contains(&layer) && rows.ratio > 0;

        let hidden = config.hidden_size;
        let dim = attn.head_dim;
        let q_lora_rank = attn.q_lora_rank;
        let total_heads = attn.num_attention_heads;
        let total_groups = attn.o_groups;
        let o_lora_rank = attn.o_lora_rank;
        let fp8 = weights.with_dtype(DType::Fp8);
        let scales = weights.with_dtype(DType::E8m0);

        let compressor = match (owns, source) {
            (true, Some(source)) => {
                let compressor = weights.at("compressor");
                let indexer = weights.at("indexer");
                let whole: AxisRuns<'_> = &[];
                let mut joined = vec![(compressor.at("wkv").at("weight"), whole)];
                let proj_rows = if source.ratio > 1 {
                    joined.push((compressor.at("wgate").at("weight"), whole));
                    2 * dim
                } else {
                    dim
                };
                Some(Compressor {
                    projections: BlockScaled::from_parts(
                        Weights::concat(&[proj_rows, hidden], &joined)?,
                        None,
                    )?,
                    norm: RmsNorm::new(compressor.at("norm"), dim, eps)?,
                    wk: indexer
                        .at("wk")
                        .at("weight")
                        .tensor(&[idx.index_head_dim, dim], Parallel::None)?,
                    k_norm: indexer
                        .at("k_norm")
                        .at("weight")
                        .tensor(&[idx.index_head_dim], Parallel::None)?,
                    rows: source,
                })
            }
            _ => None,
        };

        let cand_layer = idx.candidate_source_layer_id;
        let idx_features = idx.index_n_heads * idx.index_head_dim;
        // On unsharded Blackwell (`TP=1`/`DEP`), merge `indexer.wq_b` (`4096`) onto `wq_b`
        // (`32768 -> 36864`, 288 2SM `N=128` blocks = still 2 waves on 148 SMs), eliminating 8
        // `indexer.wq_b` GEMMs/step and unlocking zero-repack `mn_major_qr_scales` on all 8
        // indexer layers while both `attend_h64_k64_cuda` and `rope_heads_index_sm100` read their
        // slices zero-copy via stride/offset.
        let merge_index_q = indexes
            && parts == 1
            && total_heads == 64
            && dim == 512
            && idx.index_n_heads == 32
            && idx.index_head_dim == 128
            && q_lora_rank.is_multiple_of(128)
            && supports_tcgen05_sm10x().unwrap_or(false);
        let indexer = match indexes {
            true => {
                let indexer = weights.at("indexer");
                let idx_wq_b = if merge_index_q {
                    None
                } else {
                    Some(BlockScaled::new(
                        indexer.with_dtype(DType::Fp8).at("wq_b"),
                        q_lora_rank,
                        idx_features,
                        Parallel::None,
                    )?)
                };
                Some(Indexer {
                    wq_b: idx_wq_b,
                    weights_proj: indexer
                        .at("weights_proj")
                        .at("weight")
                        .tensor(&[idx.index_n_heads, hidden], Parallel::None)?,
                    heads: idx.index_n_heads,
                    dim: idx.index_head_dim,
                    topk: idx.index_topk,
                    is_candidate_source: cand_layer == layer,
                    uses_candidates: layer > cand_layer,
                    candidate_topk_blocks: idx.candidate_topk_blocks,
                    candidate_block_size: idx.candidate_block_size,
                    rank: split.index as usize,
                    ranks: parts,
                })
            }
            false => None,
        };

        // On unsharded Blackwell (`TP=1`/`DEP`, `heads=64, dim=512, groups=8, rope=64`), permute
        // `wq_b` rows (`[64_h, 16_blk32, 32_d] -> [16_blk32, 64_h, 32_d]`) and `wo_a` columns
        // (`[8_g, rank, 8_h, 16_blk32, 32_d] -> [8_g, rank, 16_blk32, 8_h, 32_d]`) once at load
        // time (0-ULP, aligned to exact 32-element MXFP8 scale blocks) so `attend_h64_k64_cuda`
        // consumes `Q` and emits `O` with coalesced 4-warp vector IO.
        let interleaved_h64 = parts == 1
            && total_heads == 64
            && dim == 512
            && total_groups == 8
            && attn.qk_rope_head_dim == 64
            && q_lora_rank.is_multiple_of(32)
            && o_lora_rank.is_multiple_of(32)
            && (source.is_none() || idx.index_topk == 512)
            && supports_tcgen05_sm10x().unwrap_or(false);

        let whole: AxisRuns<'_> = &[];
        let wq_b = if merge_index_q {
            let idx_fp8 = weights.at("indexer").with_dtype(DType::Fp8);
            let idx_scales = weights.at("indexer").with_dtype(DType::E8m0);
            let merged_out = total_heads * dim + idx_features;
            let wq_b_weight = Weights::concat(
                &[merged_out, q_lora_rank],
                &[
                    (fp8.at("wq_b").at("weight"), whole),
                    (idx_fp8.at("wq_b").at("weight"), whole),
                ],
            )?;
            let wq_b_scale = Weights::concat(
                &[merged_out / 32, q_lora_rank / 32],
                &[
                    (scales.at("wq_b").at("scale"), whole),
                    (idx_scales.at("wq_b").at("scale"), whole),
                ],
            )?;
            if interleaved_h64 {
                BlockScaled::from_parts_interleaved_h64_q(wq_b_weight, wq_b_scale)?
            } else {
                let wq_b_arranged = Weights::concat(
                    &[merged_out / 32, q_lora_rank / 32],
                    &[
                        (
                            scales
                                .at("wq_b")
                                .at("scale")
                                .layout(Mxfp8Gemm::WEIGHT_SCALES),
                            whole,
                        ),
                        (
                            idx_scales
                                .at("wq_b")
                                .at("scale")
                                .layout(Mxfp8Gemm::WEIGHT_SCALES),
                            whole,
                        ),
                    ],
                )?;
                let wq_b_product_scale =
                    wq_b_arranged.reshape(&[wq_b_arranged.shape().iter().product()])?;
                BlockScaled::from_parts_arranged(
                    wq_b_weight,
                    Some(wq_b_scale),
                    Some(wq_b_product_scale),
                )?
            }
        } else if interleaved_h64 {
            BlockScaled::new_interleaved_h64_q(
                fp8.at("wq_b"),
                q_lora_rank,
                total_heads * dim,
                column,
            )?
        } else {
            BlockScaled::new(fp8.at("wq_b"), q_lora_rank, total_heads * dim, column)?
        };
        let wo_a = if interleaved_h64 {
            BlockScaled::new_interleaved_h64_wo_a(
                fp8.at("wo_a"),
                total_heads * dim / total_groups,
                total_groups * o_lora_rank,
                total_groups / parts,
                column,
            )?
        } else {
            BlockScaled::new_grouped(
                fp8.at("wo_a"),
                total_heads * dim / total_groups,
                total_groups * o_lora_rank,
                total_groups / parts,
                column,
            )?
        };
        if wq_b.is_interleaved_h64() != wo_a.is_interleaved_h64() {
            return Err(Error::new(
                "attention wq_b and wo_a interleaved_h64 layouts must match",
            ));
        }
        let wq_kv_weight = Weights::concat(
            &[q_lora_rank + dim, hidden],
            &[
                (fp8.at("wq_a").at("weight"), whole),
                (fp8.at("wkv").at("weight"), whole),
            ],
        )?;
        let wq_kv_scale = Weights::concat(
            &[(q_lora_rank + dim) / 32, hidden / 32],
            &[
                (scales.at("wq_a").at("scale"), whole),
                (scales.at("wkv").at("scale"), whole),
            ],
        )?;
        let wq_kv_arranged = Weights::concat(
            &[(q_lora_rank + dim) / 32, hidden / 32],
            &[
                (
                    scales
                        .at("wq_a")
                        .at("scale")
                        .layout(Mxfp8Gemm::WEIGHT_SCALES),
                    whole,
                ),
                (
                    scales
                        .at("wkv")
                        .at("scale")
                        .layout(Mxfp8Gemm::WEIGHT_SCALES),
                    whole,
                ),
            ],
        )?;
        let wq_kv_product_scale =
            wq_kv_arranged.reshape(&[wq_kv_arranged.shape().iter().product()])?;

        Ok(Self {
            wq_kv: BlockScaled::from_parts_arranged(
                wq_kv_weight,
                Some(wq_kv_scale),
                Some(wq_kv_product_scale),
            )?,
            q_norm: weights
                .at("q_norm")
                .at("weight")
                .tensor(&[q_lora_rank], Parallel::None)?,
            wq_b,
            kv_norm: weights
                .at("kv_norm")
                .at("weight")
                .tensor(&[dim], Parallel::None)?,
            wo_a,
            wo_b: BlockScaled::new(fp8.at("wo_b"), total_groups * o_lora_rank, hidden, row)?,
            sink: weights
                .with_dtype(DType::F32)
                .at("attn_sink")
                .tensor(&[total_heads], column)?,
            compressor,
            indexer,
            rows,
            source,
            win_planes: layout.win_planes,
            window: layout.window,
            heads: total_heads / parts,
            groups: total_groups / parts,
            head_dim: dim,
            q_lora_rank,
            eps,
        })
    }

    /// Whether this attention block's output projection produces a tensor-parallel partial sum
    /// that requires reduction across `Axis::Tensor`.
    pub fn reduces(&self) -> bool {
        self.wo_b.reduces()
    }

    /// Whether this attention layer consumes BF16 `x` (for compressor or indexer projections).
    /// Non-compressor, non-indexer layers read only pre-quantized `(x_codes, x_scales)`.
    pub fn needs_bf16_x(&self) -> bool {
        self.compressor.is_some() || self.indexer.is_some()
    }

    /// Whether `wq_kv` dispatches to `DeepGemmLinear` (consuming MN-major U32 scales) at `rows`.
    pub fn wq_kv_uses_deepgemm(&self, rows: usize) -> Result<bool> {
        self.wq_kv.uses_deepgemm(rows)
    }

    /// Attention over pre-quantized `(x, x_codes, x_scales)` ([`NormQuant`]), returning this TP
    /// rank's pre-allreduce output as [`Partial`] so the caller can fuse `AllReduce` into
    /// hyper-connection post+reduce+norm+quant. Invokes `before_out` right before `wo_b` (after
    /// `wo_a`) so a spread started beside the forward is waited for before `wo_b` without breaking
    /// the `wo_b` -> Lamport PDL dependency edge.
    ///
    /// With `publish`, a small batch's `wo_b` (`rows <= 16` on Blackwell) stores its output into
    /// the Lamport data ring of the tensor axis and returns [`Partial::Published`], which the
    /// caller's fused HC all-reduce consumes.
    pub fn forward_quantized_local<F>(
        &self,
        input: &NormQuant,
        batch: &mut AttentionMetadata<'_>,
        before_out: F,
        publish: bool,
    ) -> Result<Partial>
    where
        F: FnOnce() -> Result<()>,
    {
        let (x, x_codes, x_scales) = input;
        let tokens = x_codes.len();
        let (heads, dim) = (self.heads, self.head_dim);
        let rotation = batch.rope.of(self.rows.ratio > 0);
        let sm100_plus = capability_at_least(10, 0)?;
        let tcgen05 = supports_tcgen05_sm10x()?;

        // Fused `wq_a` + `wkv` projection using pre-quantized activations, plus optional
        // compressor pool projections, followed by a single fused `SplitQKvNormCommit` kernel
        // that produces MXFP8 `qr` and writes packed MXFP8 window keys (and ratio-2 pools)
        // directly into `win_plane` without temporary key buffers or a separate `Commit` launch.
        // An indexer layer's head weights read only `x`: at a batch the indexer does not row-shard
        // they start here, beside `wq_kv`, the split and the index query, rather than after the
        // index query on the forward's stream, and the indexer waits for them where its scores
        // first read them. The launch writes a view of `head_weights`, which the indexer reads
        // once it waited for the launch.
        let head_weights = match (&self.indexer, self.source) {
            (Some(indexer), Some(_)) if sm100_plus && indexer.starts_weights_early(x) => {
                Some(Tensor::temporary(&[tokens, indexer.heads], DType::Bf16))
            }
            _ => None,
        };
        let mut head_weights_view = head_weights
            .as_ref()
            .map(|weights| weights.narrow(0, 0, tokens))
            .transpose()?;
        let head_weights_started = match (&self.indexer, head_weights_view.as_mut()) {
            (Some(indexer), Some(view)) => start_weights_proj(x, &indexer.weights_proj, view)?,
            _ => None,
        };
        let mut early_weights = head_weights.as_ref().map(|weights| EarlyWeights {
            weights,
            started: head_weights_started,
        });

        let compressor = self.compressor.as_ref();
        // At 1-8 tokens on the layers without an indexer or compressor, nothing reads `qr` but
        // `wq_b`, so `wq_b` normalizes and quantizes the q-LoRA rows of `q_kv` itself (BlockLinear
        // op 14, the split's reduction tree and MXFP8 rounding, so `query` is the same bits). Then
        // `wq_kv`, `wq_b`, the split and the attention form one chain on the forward's stream,
        // each started by its predecessor's programmatic release: `wq_kv` releases right after its
        // wait (`wq_b` holds no tensor memory), so `wq_b` streams its weights while `wq_kv` runs
        // and only normalizes, multiplies and stores once `q_kv` is complete; `wq_b` releases the
        // split right after its own wait, and the split (`after_query`) computes its rows from
        // the complete `q_kv` while `wq_b` multiplies, then stores them after its own wait and
        // releases the attention. Each kernel's wait still waits for its predecessor's
        // completion, so the attention reads the split's KV row and, through the split's wait,
        // `wq_b`'s query.
        let q_norm_in_wq_b = tcgen05
            && self.indexer.is_none()
            && compressor.is_none()
            && tokens <= 8
            && self.q_lora_rank == 1280
            && self.wq_kv.features() == self.q_lora_rank + 512
            && rotation.freq.len() == 32
            && self.wq_b.is_fp8()
            && self.q_norm.dtype() == DType::Bf16
            && self.sink.dtype() == DType::F32;
        let q_kv = if q_norm_in_wq_b {
            self.wq_kv.forward_releasing(x_codes, x_scales)?
        } else {
            self.wq_kv
                .forward_quantized(x_codes, x_scales, 1, DType::Bf16)?
        };
        let projections = match compressor {
            Some(compressor) => Some(compressor.projections.forward(x, DType::F32)?),
            None => None,
        };
        let pools = compressor.map(|c| c.rows);
        let ratio = pools.map_or(0, |r| r.ratio);
        let mut qr_codes = Tensor::temporary(&[tokens, self.q_lora_rank], DType::Fp8);
        // Emit DeepGEMM MN-major `[1280 / 128, align128(tokens)]` U32 scales directly whenever
        // every consumer of `qr_scales` (`wq_b`, and `indexer.wq_b` on unsharded indexer layers)
        // dispatches to 2SM `DeepGemmLinear`, eliminating up to 48 `repack_sfa` launches/step.
        let mn_major_qr_scales = sm100_plus
            && self.q_lora_rank == 1280
            && q_kv.width().saturating_sub(self.q_lora_rank) == 512
            && rotation.freq.len() == 32
            && !q_norm_in_wq_b
            && self.wq_b.uses_deepgemm(tokens)?
            && match &self.indexer {
                None => true,
                Some(idx) => {
                    idx.ranks == 1
                        && match &idx.wq_b {
                            Some(w) => w.uses_deepgemm(tokens)?,
                            None => true,
                        }
                }
            };
        // Otherwise emit 1D 128x4 pre-swizzled `VEC32_UE8M0` scales when `tokens > 16` on `sm_100+`
        // so both `wq_b` (40 layers) and `indexer.wq_b` (8 layers) skip `swizzle_a_scale`.
        let swizzle_qr_scales = !mn_major_qr_scales
            && tokens > 16
            && sm100_plus
            && self.q_lora_rank == 1280
            && q_kv.width().saturating_sub(self.q_lora_rank) == 512
            && rotation.freq.len() == 32
            && self.wq_b.is_fp8()
            && self
                .indexer
                .as_ref()
                .is_none_or(|idx| idx.wq_b.as_ref().is_none_or(BlockScaled::is_fp8));
        let mut qr_scales = if mn_major_qr_scales {
            Tensor::temporary(
                &[self.q_lora_rank / 128, tokens.next_multiple_of(128)],
                DType::U32,
            )
        } else if swizzle_qr_scales {
            Tensor::temporary(
                &[tokens.next_multiple_of(128) * (self.q_lora_rank / 32).next_multiple_of(4)],
                DType::E8m0,
            )
        } else {
            Tensor::temporary(&[tokens, self.q_lora_rank / 32], DType::E8m0)
        };
        let fused_query = {
            let mut planes = batch.planes.borrow_mut();
            let win_idx = self.rows.win_plane;
            // Disjoint plane borrows: win_plane is always in `0..self.win_planes`, while pool
            // planes start at `self.win_planes`.
            let (win_part, pool_part) = planes.split_at_mut(self.win_planes);
            let win_plane = &mut win_part[win_idx];
            let mut unbound_pool_kv = Tensor::unbound();
            let mut unbound_pool_sc = Tensor::unbound();
            let (pool_kv_plane, pool_sc_plane) = match pools {
                Some(r) if r.ratio > 1 => {
                    let kv_i = r.pool_kv_plane - self.win_planes;
                    let sc_i = r.pool_sc_plane - self.win_planes;
                    let (lo, hi) = pool_part.split_at_mut(sc_i);
                    (&mut lo[kv_i], &mut hi[0])
                }
                _ if pool_part.len() >= 2 => {
                    let (lo, hi) = pool_part.split_at_mut(1);
                    (&mut lo[0], &mut hi[0])
                }
                _ => (&mut unbound_pool_kv, &mut unbound_pool_sc),
            };
            let split = SplitQKvNormCommitArgs {
                q_kv: &q_kv,
                q_norm: &self.q_norm,
                kv_norm: &self.kv_norm,
                projections: projections.as_ref().unwrap_or(&self.sink),
                rotation,
                place: batch.place(),
                window: self.rows.win_off,
                ratio,
                eps: self.eps,
                qr_codes: &mut qr_codes,
                qr_scales: &mut qr_scales,
                win_plane,
                pool_kv_plane,
                pool_sc_plane,
                after_query: q_norm_in_wq_b,
            };
            if q_norm_in_wq_b {
                let query = self.wq_b.forward_qnorm(&q_kv, &self.q_norm, self.eps)?;
                call::<SplitQKvNormCommit>(split)?;
                Some(query)
            } else {
                call::<SplitQKvNormCommit>(split)?;
                None
            }
        };
        drop(q_kv);

        let mut query = if let Some(query) = fused_query {
            drop(projections);
            query.reshape(&[tokens, heads, dim])?
        } else if let (Some(indexer), Some(source)) = (&self.indexer, self.source) {
            // On indexer layers, hand `compressor` + `projections` and the `Attention::wq_b`
            // closure into `Indexer::select` so non-TMEM `Compress` + `weights_proj` overlap
            // `SliceSwizzledScales + indexer.wq_b + RopeHeadsIndex`, started beside the forward,
            // and non-TMEM `SelectTopk*` overlaps the forward's `Attention::wq_b` (0 concurrent
            // TMEM).
            let comp_proj = compressor
                .as_ref()
                .zip(projections.as_ref())
                .map(|(c, p)| (*c, p));
            let merge_index_q = indexer.wq_b.is_none();
            let (sel, query) = indexer.select(
                (&qr_codes, &qr_scales, x),
                batch,
                (rotation, source),
                comp_proj,
                early_weights.take(),
                || {
                    let out = self
                        .wq_b
                        .forward_quantized(&qr_codes, &qr_scales, 1, DType::Bf16)?;
                    if merge_index_q {
                        Ok(out)
                    } else {
                        out.reshape(&[tokens, heads, dim])
                    }
                },
            )?;
            drop(projections);
            // Unsharded 64-head MQA (`TP=1`/`DEP`) uses 1-token x 64-head `attend_h64_k64_cuda`
            // directly over each token's own 512 selection, skipping 4-token `SelectionUnion`.
            let g4_heads = heads >= 16 && heads != 64 && heads.is_multiple_of(16);
            let g4_sparse_tokens = if heads > 16 { 32 } else { 128 };
            if tcgen05
                && dim == 512
                && tokens >= g4_sparse_tokens
                && g4_heads
                && sel.width() == 512
                && rotation.freq.len() == 32
                && query.dtype() == DType::Bf16
            {
                let num_groups = tokens.div_ceil(4);
                let page_size = batch.planes.borrow()[self.rows.win_plane].shape()[1];
                let mut meta = Tensor::temporary(&[num_groups, 16], DType::I32);
                let mut upack = Tensor::temporary(&[num_groups, 2048], DType::U32);
                call::<SelectionUnion>(SelectionUnionArgs {
                    list: &sel,
                    place: batch.place(),
                    window: self.window,
                    ratio: source.ratio,
                    page_size,
                    meta: &mut meta,
                    upack: &mut upack,
                })?;
                batch.dedup = Some((source.ratio, self.window, meta, upack));
            } else {
                batch.dedup = None;
            }
            batch.selection = Some(sel);
            query
        } else {
            let query = self
                .wq_b
                .forward_quantized(&qr_codes, &qr_scales, 1, DType::Bf16)?
                .reshape(&[tokens, heads, dim])?;
            if let (Some(compressor), Some(projections)) = (compressor, &projections) {
                launch_serial_compress(compressor, projections, batch, rotation, batch.place())?;
            }
            drop(projections);
            query
        };
        drop((qr_codes, qr_scales));

        let (list, source) = match (self.source, batch.selection.as_ref()) {
            (Some(source), Some(list)) => (list, Some(source)),
            _ => (batch.positions, None),
        };
        let fuse_rope_q = tcgen05
            && dim == 512
            && heads.is_multiple_of(16)
            && rotation.freq.len() == 32
            && query.dtype() == DType::Bf16
            && source.is_none_or(|_| list.width().is_multiple_of(64));
        if !fuse_rope_q {
            if query.shape().len() == 2 {
                query = query
                    .narrow(1, 0, heads * dim)?
                    .contiguous()?
                    .reshape(&[tokens, heads, dim])?;
            }
            call::<RopeHeads>(RopeHeadsArgs {
                x: &mut query,
                positions: batch.positions,
                rotation,
                quantize: false,
                inverse: false,
            })?;
        }
        let interleaved_h64 = self.wq_b.is_interleaved_h64() && self.wo_a.is_interleaved_h64();
        let mn_major_wo = if self.wo_b.is_fp8() && !self.wo_a.reduces() {
            if publish {
                self.wo_b.uses_deepgemm_publish(Axis::Tensor, tokens)?
            } else {
                self.wo_b.uses_deepgemm(tokens)?
            }
        } else {
            false
        };
        let use_flashmla_h64 = interleaved_h64
            && fuse_rope_q
            && heads == 64
            && dim == 512
            && self.window == 128
            && source.is_none_or(|_| list.width() == 512);
        let mn_major_att_scales = use_flashmla_h64
            && self.wo_b.is_fp8()
            && !self.wo_a.reduces()
            && self
                .wo_a
                .uses_deepgemm_batched_quant(tokens, self.groups, mn_major_wo)?;
        let mut att_codes = Tensor::temporary(&[tokens, heads * dim], DType::Fp8);
        let mut att_scales = if mn_major_att_scales {
            Tensor::temporary(
                &[heads * dim / 128, tokens.next_multiple_of(128)],
                DType::U32,
            )
        } else {
            Tensor::temporary(&[tokens, heads * dim / 32], DType::E8m0)
        };
        {
            let planes = batch.planes.borrow();
            let win_plane = &planes[self.rows.win_plane];
            let src_plane = match source {
                Some(s) => &planes[s.src_plane],
                None => win_plane,
            };
            let attend_args = AttentionQuantArgs {
                query: &query,
                list,
                win_plane,
                src_plane,
                place: batch.place(),
                sink: &self.sink,
                rotation,
                window: self.rows.win_off,
                positions: self.window,
                source,
                scale: 1.0 / (dim as f32).sqrt(),
                codes: &mut att_codes,
                scales: &mut att_scales,
                interleaved_h64,
            };
            // Unsharded 64-head MQA (`TP=1`/`DEP`) uses 1-token x 64-head `attend_h64_k64_cuda`
            // directly over each token's own 512 selection, skipping 4-token `SelectionUnion`.
            let g4_heads = heads >= 16 && heads != 64 && heads.is_multiple_of(16);
            let g4_sparse_tokens = if heads > 16 { 32 } else { 128 };
            let prededup = match (fuse_rope_q, source, batch.dedup.as_ref()) {
                (true, Some(s), Some((d_ratio, d_window, meta, upack)))
                    if tokens >= g4_sparse_tokens
                        && g4_heads
                        && list.width() == 512
                        && *d_ratio == s.ratio
                        && *d_window == self.window =>
                {
                    Some((meta, upack))
                }
                _ => None,
            };
            if let Some((dedup_meta, dedup_upack)) = prededup {
                call::<AttendRopeInvQuantDedup>(AttendRopeInvQuantDedupArgs {
                    attend: attend_args,
                    dedup_meta,
                    dedup_upack,
                })?;
            } else if fuse_rope_q {
                call::<AttendRopeInvQuant>(attend_args)?;
            } else {
                call::<AttentionQuant>(attend_args)?;
            }
        }
        drop(query);
        if self.wo_b.is_fp8() && !self.wo_a.reduces() {
            let (grp_codes, grp_scales) = self.wo_a.forward_quantized_to_mxfp8(
                &att_codes,
                &att_scales,
                self.groups,
                mn_major_wo,
            )?;
            drop((att_codes, att_scales));
            before_out()?;
            if publish {
                let (out, published) =
                    self.wo_b
                        .local_quantized_publish(Axis::Tensor, &grp_codes, &grp_scales)?;
                return Ok(if published {
                    Partial::Published(out)
                } else {
                    Partial::Rows(out)
                });
            }
            return Ok(Partial::Rows(self.wo_b.local_quantized_input(
                &grp_codes,
                &grp_scales,
                1,
                DType::Bf16,
            )?));
        }
        let grouped =
            self.wo_a
                .forward_quantized(&att_codes, &att_scales, self.groups, DType::Bf16)?;
        drop((att_codes, att_scales));
        before_out()?;
        Ok(Partial::Rows(self.wo_b.local(&grouped, 1, DType::Bf16)?))
    }
}

fn split_compress_planes(planes: &mut [Tensor], s: SourceRows) -> (&mut Tensor, &Tensor, &Tensor) {
    // `src_plane`, `pool_kv_plane`, and `pool_sc_plane` are guaranteed pairwise distinct by
    // `PlaneMap::new`, so split the slice safely into disjoint borrows.
    if s.src_plane > s.pool_sc_plane {
        let (lo, hi) = planes.split_at_mut(s.src_plane);
        (&mut hi[0], &lo[s.pool_kv_plane], &lo[s.pool_sc_plane])
    } else {
        let (lo, hi) = planes.split_at_mut(s.src_plane + 1);
        (
            &mut lo[s.src_plane],
            &hi[s.pool_kv_plane - (s.src_plane + 1)],
            &hi[s.pool_sc_plane - (s.src_plane + 1)],
        )
    }
}

fn launch_serial_compress(
    compressor: &Compressor,
    projections: &Tensor,
    batch: &AttentionMetadata<'_>,
    rotation: Rotation<'_>,
    place: KvPlacement<'_>,
) -> Result<()> {
    let mut planes = batch.planes.borrow_mut();
    let s = compressor.rows;
    let (src_plane, pool_kv_plane, pool_sc_plane) = split_compress_planes(&mut planes, s);
    call::<Compress>(CompressArgs {
        projections,
        norm: compressor.norm.weight(),
        wk: &compressor.wk,
        k_norm: &compressor.k_norm,
        rotation,
        src_plane,
        pool_kv_plane,
        pool_sc_plane,
        place,
        source: s,
        eps: compressor.norm.eps(),
    })
}

fn can_aux_compress(
    sm100: bool,
    compressor: &Compressor,
    projections: &Tensor,
    batch: &AttentionMetadata<'_>,
    rotation: Rotation<'_>,
) -> bool {
    if !sm100 || projections.is_empty() {
        return false;
    }
    let s = compressor.rows;
    let planes = batch.planes.borrow();
    matches!(s.ratio, 1 | 2)
        && compressor.norm.weight().len() == 512
        && compressor.wk.len() == 128
        && rotation.freq.len() == 32
        && projections.dtype() == DType::F32
        && projections.width() == s.ratio * 512
        && compressor.norm.weight().dtype() == DType::Bf16
        && compressor.wk.dtype() == DType::Bf16
        && compressor.k_norm.dtype() == DType::Bf16
        && rotation.freq.dtype() == DType::F32
        && planes[s.src_plane].dtype() == DType::Bf16
        && planes[s.pool_kv_plane].dtype() == DType::Bf16
        && planes[s.pool_sc_plane].dtype() == DType::Bf16
}

/// Whether to row-shard replicated indexer work evenly across TP ranks.
///
/// Requires `ranks > 1`, `tokens >= 8 * ranks` (strictly disjoint from
/// [`Indexer::starts_weights_early`], which runs only when `tokens < 8 * ranks`, while avoiding
/// 8x all-gather overhead on small batches), and `tokens` divisible by `4 * ranks` so every rank
/// owns a whole number of 4-token query groups (`shard_len = tokens / ranks`).
fn should_shard_indexer(can_shard_path: bool, ranks: usize, tokens: usize) -> bool {
    can_shard_path && ranks > 1 && tokens >= 8 * ranks && tokens.is_multiple_of(4 * ranks)
}

/// An indexer layer's head weights (`indexer.weights_proj` of `x`, `[tokens, heads]` BF16)
/// started beside the forward before `wq_kv` ([`Indexer::starts_weights_early`]): `weights` is
/// readable once `started` is waited for.
struct EarlyWeights<'a> {
    weights: &'a Tensor,
    started: Option<Started<'a>>,
}

/// Returns the precomputed merged `wq_b` output if already produced inside Window #1, or evaluates
/// the deferred `Attention::wq_b` closure once.
fn take_query<F: FnOnce() -> Result<Tensor>>(
    precomputed: &mut Option<Tensor>,
    make_query: &mut Option<F>,
) -> Result<Tensor> {
    if let Some(q) = precomputed.take() {
        Ok(q)
    } else if let Some(f) = make_query.take() {
        f()
    } else {
        Err(Error::new("indexer: query projection already consumed"))
    }
}

impl Indexer {
    /// Whether the head weights of `x` start before `wq_kv`: the non-TMEM warp-MMA projection
    /// (`start_weights_proj`) serves their shapes, and the batch is one [`Indexer::select`] never
    /// row-shards (sharding takes at least 8 rows a rank), so the weights cover its rows.
    fn starts_weights_early(&self, x: &Tensor) -> bool {
        let tokens = x.len();
        tokens > 0
            && (self.ranks <= 1 || tokens < 8 * self.ranks)
            && self.heads.is_multiple_of(8)
            && self.weights_proj.len() == self.heads
            && x.width() == self.weights_proj.width()
            && x.width().is_multiple_of(32)
            && x.dtype() == DType::Bf16
            && self.weights_proj.dtype() == DType::Bf16
    }

    fn select<F>(
        &self,
        inputs: (&Tensor, &Tensor, &Tensor),
        batch: &mut AttentionMetadata<'_>,
        target: (Rotation<'_>, SourceRows),
        comp_proj: Option<(&Compressor, &Tensor)>,
        early: Option<EarlyWeights<'_>>,
        make_query: F,
    ) -> Result<(Tensor, Tensor)>
    where
        F: FnOnce() -> Result<Tensor>,
    {
        let (qr_codes, qr_scales, x) = inputs;
        let (rotation, source) = target;
        let tokens = x.len();
        let place = batch.place();
        let (page_size, plane_width) = {
            let planes = batch.planes.borrow();
            let src_plane = &planes[source.src_plane];
            (src_plane.shape()[1], src_plane.width())
        };
        let sm100 = supports_tcgen05_sm10x()?;
        let use_blkmax = sm100
            && self.heads == 32
            && self.dim == 128
            && self.topk <= 512
            && self.candidate_block_size == 8
            && self.candidate_topk_blocks <= 3840
            && page_size == 64
            && matches!(source.ratio, 1 | 2)
            && source.capacity.is_multiple_of(8)
            && (source.key_off * 2).is_multiple_of(16)
            && (plane_width * 2).is_multiple_of(16);

        let can_deepgemm_mqa = sm100
            && self.heads == 32
            && self.dim == 128
            && self.topk == 512
            && self.candidate_block_size == 8
            && self.candidate_topk_blocks == 2048
            && page_size == 64
            && matches!(source.ratio, 1 | 2)
            && source.capacity.is_multiple_of(8)
            && (source.key_off * 2).is_multiple_of(16)
            && (plane_width * 2).is_multiple_of(16);
        let max_table_entries = (place.tables.width() * page_size / source.ratio)
            .min(source.capacity)
            .max(1);
        let cand_cap = self.candidate_topk_blocks * self.candidate_block_size;
        let need_cand_long = max_table_entries > cand_cap;

        // Row-shard replicated indexer work across TP ranks on both high-batch Decode/Verify and
        // Prefill batches (`tokens >= 8 * ranks`, preserving 4-token query-group alignment while
        // avoiding 8x all-gather overhead on small batches where `tokens < 8 * ranks`). Each rank
        // scores and selects its contiguous `[shard_off .. shard_off + shard_len)` slice, keeping
        // layer-20 candidate block lists rank-local and gathering only the compact `I32` top-K
        // selection `[tokens, topk]`.
        let can_shard_path = match self.uses_candidates {
            true => {
                sm100
                    && self.heads == 32
                    && self.dim == 128
                    && ((can_deepgemm_mqa && !need_cand_long)
                        || batch
                            .candidates
                            .as_ref()
                            .is_some_and(|c| self.ranks > 0 && c.len() == tokens / self.ranks))
            }
            false => use_blkmax,
        };
        let sharded = should_shard_indexer(can_shard_path, self.ranks, tokens);
        let shard_len = if sharded { tokens / self.ranks } else { tokens };
        let shard_off = if sharded { self.rank * shard_len } else { 0 };

        let dg_score_stride = deepgemm_score_stride(max_table_entries);
        let dg_scores_bytes = shard_len
            .saturating_mul(dg_score_stride)
            .saturating_mul(std::mem::size_of::<u16>());
        let use_deepgemm_mqa = can_deepgemm_mqa
            && shard_len > 0
            && dg_scores_bytes <= INDEX_SCORES_BUDGET_BYTES
            && (!self.uses_candidates || !need_cand_long || batch.candidates.is_some());

        let qr_codes_owned = sharded
            .then(|| qr_codes.narrow(0, shard_off, shard_len))
            .transpose()?;
        let x_owned = sharded
            .then(|| x.narrow(0, shard_off, shard_len))
            .transpose()?;
        let pos_owned = sharded
            .then(|| batch.positions.narrow(0, shard_off, shard_len))
            .transpose()?;
        let qr_codes_s = qr_codes_owned.as_ref().unwrap_or(qr_codes);
        let x_s = x_owned.as_ref().unwrap_or(x);
        let pos_s = pos_owned.as_ref().unwrap_or(batch.positions);

        let can_fast_wproj = sm100
            && shard_len > 0
            && self.heads.is_multiple_of(8)
            && self.weights_proj.len() == self.heads
            && x_s.width() == self.weights_proj.width()
            && x_s.width().is_multiple_of(32)
            && x_s.dtype() == DType::Bf16
            && self.weights_proj.dtype() == DType::Bf16;
        let aux_comp = comp_proj
            .filter(|(c, p)| can_fast_wproj && can_aux_compress(sm100, c, p, batch, rotation));
        if let Some((compressor, projections)) = comp_proj
            && aux_comp.is_none()
        {
            launch_serial_compress(compressor, projections, batch, rotation, place)?;
        }

        // Window #1 (Pairs B + C): start non-TMEM `indexer.weights_proj` (+ the compression of the
        // 4 L1 source layers) beside the forward's `SliceSwizzledScales + indexer.wq_b +
        // RopeHeadsIndex` (0 concurrent TMEM). The started launches hold `weights` and the planes
        // they write until they are waited for, after `RopeHeadsIndex`.
        if early.is_some() && sharded {
            return Err(Error::new(
                "indexer: head weights started before wq_kv serve only an unsharded batch",
            ));
        }
        let (early_weights, early_started) = match early {
            Some(early) => (Some(early.weights), early.started),
            None => (None, None),
        };
        // This launch's own head weights, computed below when they were not started early.
        let mut own_weights = early_weights
            .is_none()
            .then(|| Tensor::temporary(&[shard_len, self.heads], DType::Bf16));
        let window1_on_aux = aux_comp.is_some() || (can_fast_wproj && shard_len >= 8);
        let mut compress_planes = aux_comp
            .filter(|_| window1_on_aux)
            .map(|_| batch.planes.borrow_mut());
        let mut window1 = Vec::new();
        if window1_on_aux {
            if let Some(weights) = own_weights.as_mut() {
                window1.extend(start_weights_proj(x_s, &self.weights_proj, weights)?);
            }
            if let (Some((compressor, projections)), Some(planes)) =
                (aux_comp, compress_planes.as_mut())
            {
                let s = compressor.rows;
                let (src_plane, pool_kv_plane, pool_sc_plane) = split_compress_planes(planes, s);
                window1.extend(start_compress(AttnOverlapCompressArgs {
                    projections,
                    norm: compressor.norm.weight(),
                    wk: &compressor.wk,
                    k_norm: &compressor.k_norm,
                    rotation,
                    src_plane,
                    pool_kv_plane,
                    pool_sc_plane,
                    place,
                    source: s,
                    eps: compressor.norm.eps(),
                })?);
            }
        }

        let qr_scales_owned = if sharded {
            if qr_scales.shape().len() == 1 {
                let k_sf = qr_codes.width() / 32;
                let out_swizzled = shard_len > 16
                    || !(self.heads * self.dim).is_multiple_of(128)
                    || !qr_codes.width().is_multiple_of(128);
                let mut sliced = if out_swizzled {
                    Tensor::temporary(
                        &[shard_len.next_multiple_of(128) * k_sf.next_multiple_of(4)],
                        DType::E8m0,
                    )
                } else {
                    Tensor::temporary(&[shard_len, k_sf], DType::E8m0)
                };
                call::<SliceSwizzledScales>(SliceSwizzledScalesArgs {
                    src: qr_scales,
                    shard_off,
                    shard_len,
                    k_sf,
                    out_swizzled,
                    dst: &mut sliced,
                })?;
                Some(sliced)
            } else {
                Some(qr_scales.narrow(0, shard_off, shard_len)?)
            }
        } else {
            None
        };
        let qr_scales_s = qr_scales_owned.as_ref().unwrap_or(qr_scales);

        let mut make_query = Some(make_query);
        let mut precomputed_query: Option<Tensor> = None;
        let mut q_codes = if use_deepgemm_mqa {
            Tensor::temporary(&[shard_len, self.heads, self.dim / 2], DType::U8)
        } else {
            Tensor::temporary(&[shard_len, self.heads, self.dim], DType::Fp8)
        };
        let mut q_scales = Tensor::temporary(&[shard_len, self.heads, self.dim / 32], DType::E8m0);
        if let Some(idx_wq_b) = &self.wq_b {
            let idx_query = idx_wq_b
                .forward_quantized(qr_codes_s, qr_scales_s, 1, DType::Bf16)?
                .reshape(&[shard_len, self.heads, self.dim])?;
            call::<RopeHeadsIndex>(RopeHeadsIndexArgs {
                x: &idx_query,
                positions: pos_s,
                rotation,
                q_codes: &mut q_codes,
                q_scales: &mut q_scales,
            })?;
        } else {
            if sharded {
                return Err(Error::new(
                    "indexer: merged wq_b requires unsharded indexer execution",
                ));
            }
            let q_merged = take_query(&mut precomputed_query, &mut make_query)?;
            call::<RopeHeadsIndex>(RopeHeadsIndexArgs {
                x: &q_merged,
                positions: pos_s,
                rotation,
                q_codes: &mut q_codes,
                q_scales: &mut q_scales,
            })?;
            precomputed_query = Some(q_merged);
        }

        if window1_on_aux {
            for started in window1 {
                started.wait()?;
            }
        } else {
            drop(window1);
            if let Some(weights) = own_weights.as_mut() {
                if can_fast_wproj {
                    call::<AttnOverlapWeightsProj>(AttnOverlapWeightsProjArgs {
                        x: x_s,
                        weight: &self.weights_proj,
                        out: weights,
                    })?;
                } else {
                    call::<Gemm>(GemmArgs::nxk(x_s, &self.weights_proj, weights))?;
                }
            }
        }
        drop(compress_planes);
        if let Some(started) = early_started {
            started.wait()?;
        }
        let weights: &Tensor = match (early_weights, own_weights.as_ref()) {
            (Some(weights), _) | (None, Some(weights)) => weights,
            (None, None) => unreachable!("the head weights are started early or computed here"),
        };

        let scale = 1.0 / ((self.dim * self.heads) as f32).sqrt();
        let mut list_local = Tensor::temporary(&[shard_len, self.topk], DType::I32);

        // Blackwell sm_100a DeepGEMM SM100 Paged/Candidate MQA Logits (`kind::mxf4`,
        // `SPLIT_KV=256`, `kNumKVStages=10`, host `CUtensorMap`, BF16 reduction & L2-resident
        // BF16 logits) + DeepSelect BF16 TopK (`TopkSelectKernelBF16Normal`).
        if use_deepgemm_mqa {
            let ratio_slot = usize::from(source.ratio == 2);
            let need_plan = !matches!(
                batch.mqa_meta[ratio_slot].as_ref(),
                Some((off, len, _, _)) if *off == shard_off && *len == shard_len
            );
            if need_plan {
                let sms = crate::kernels::device_sms()?;
                let meta_bytes = deepgemm_mqa_meta_bytes(sms, batch.offsets.len() - 1, shard_len);
                let mut meta = Tensor::temporary(&[meta_bytes], DType::U8);
                let mut vis_lens = Tensor::temporary(&[2 * shard_len], DType::I32);
                plan_deepgemm_mqa_meta(PlanDeepGemmMqaMetaArgs {
                    place: batch.place(),
                    source,
                    q_offset: shard_off,
                    q_count: shard_len,
                    topk: self.topk,
                    max_cand_blocks: self.candidate_topk_blocks,
                    meta: &mut meta,
                    vis_lens: &mut vis_lens,
                })?;
                batch.mqa_meta[ratio_slot] = Some((shard_off, shard_len, meta, vis_lens));
            }
            let place = batch.place();
            let Some((_, _, meta, vis_lens)) = batch.mqa_meta[ratio_slot].as_ref() else {
                return Err(Error::new("indexer: mqa_meta missing after plan"));
            };

            let max_blocks = source.capacity.div_ceil(self.candidate_block_size.max(1));
            let emit_blkmax = self.is_candidate_source && need_cand_long;
            let mut scores = Tensor::temporary(&[shard_len, dg_score_stride], DType::Bf16);
            let mut blk_max =
                emit_blkmax.then(|| Tensor::temporary(&[shard_len, max_blocks], DType::U32));
            let use_cand_dispatch = self.uses_candidates && need_cand_long;
            {
                let planes = batch.planes.borrow();
                let src_plane = &planes[source.src_plane];
                launch_deepgemm_paged_mqa_score(DeepGemmPagedMqaScoreArgs {
                    q_codes: &q_codes,
                    q_scales: &q_scales,
                    weights,
                    src_plane,
                    place,
                    source,
                    meta,
                    vis_lens,
                    scores: &mut scores,
                    blk_max: blk_max.as_mut(),
                    q_count: shard_len,
                    topk: self.topk,
                    scale,
                    check_short: use_cand_dispatch,
                })?;
                if use_cand_dispatch && let Some(cand) = batch.candidates.as_ref() {
                    launch_deepgemm_cand_mqa_score(DeepGemmCandMqaScoreArgs {
                        q_codes: &q_codes,
                        q_scales: &q_scales,
                        weights,
                        src_plane,
                        place,
                        source,
                        candidates: cand,
                        meta,
                        vis_lens,
                        scores: &mut scores,
                        q_offset: shard_off,
                        q_count: shard_len,
                        topk: self.topk,
                        scale,
                    })?;
                }
            }
            drop((q_codes, q_scales, weights));

            let cand_for_topk = use_cand_dispatch
                .then_some(batch.candidates.as_ref())
                .flatten();
            let topk_args = DeepSelectTopkBf16Args {
                scores: &scores,
                vis_lens,
                candidates: cand_for_topk,
                out: &mut list_local,
                q_count: shard_len,
                vocab_size: if use_cand_dispatch {
                    cand_cap
                } else {
                    max_table_entries
                },
                topk: self.topk,
            };
            let query = if let Some(query) = precomputed_query.take() {
                launch_deepselect_topk_bf16(topk_args)?;
                query
            } else {
                let started = start_deepselect_topk_bf16(topk_args)?;
                let query = take_query(&mut precomputed_query, &mut make_query)?;
                started.map(Started::wait).transpose()?;
                query
            };
            drop(scores);

            let mut cand_out = emit_blkmax
                .then(|| Tensor::temporary(&[shard_len, self.candidate_topk_blocks], DType::I32));
            let cand_started = match (cand_out.as_mut(), blk_max.as_ref()) {
                (Some(cand), Some(bm)) if sharded => start_select_candidate_blocks_blkmax(
                    AttnOverlapSelectCandidateBlocksBlockMaxArgs {
                        blk_max: bm,
                        slots: place.slots,
                        positions: place.positions,
                        out: cand,
                        q_count: shard_len,
                        q_offset: shard_off,
                        out_offset: 0,
                        capacity: source.capacity,
                        max_blocks,
                        ratio: source.ratio,
                        cblock: self.candidate_block_size,
                        topk_blocks: self.candidate_topk_blocks,
                    },
                )?,
                (Some(cand), Some(bm)) => {
                    call::<SelectCandidateBlocksBlockMax>(SelectCandidateBlocksBlockMaxArgs {
                        blk_max: bm,
                        place,
                        source,
                        q_offset: shard_off,
                        q_count: shard_len,
                        block_size: self.candidate_block_size,
                        out: cand,
                    })?;
                    None
                }
                _ => None,
            };

            let out_list = if sharded {
                let mut list = Tensor::temporary(&[tokens, self.topk], DType::I32);
                crate::hyper::lamport_all_gather_i32(&list_local, &mut list)?;
                list
            } else {
                list_local
            };

            cand_started.map(Started::wait).transpose()?;
            if let Some(cand) = cand_out {
                batch.candidates = Some(cand);
            }
            return Ok((out_list, query));
        }

        // Level-2 candidate-filtered indexing (layers 24, 28, 32, 36): score ONLY the
        // `candidate_topk_blocks * candidate_block_size = 16,384` entries selected by layer 20.
        if self.uses_candidates
            && let Some(cand) = batch.candidates.as_ref()
        {
            // Up to 8 rows (concurrency 1 and 2 unsharded, concurrency 8 sharded over 4 ranks):
            // the fused consumer scores and selects each row in one 16-CTA cluster, started
            // beside `make_query`, with the same selection as the two-launch path below. The key
            // rows and pages must be 32-byte aligned for its 3D tensor map.
            let planes = batch.planes.borrow();
            let src_plane = &planes[source.src_plane];
            let can_fuse = sm100
                && (1..=REINDEX_MAX_ROWS).contains(&shard_len)
                && self.heads == 32
                && self.dim == 128
                && source.ratio == 1
                && src_plane.shape()[1] == 64
                && self.topk == 512
                && self.candidate_block_size == 8
                && self.candidate_topk_blocks == 2048
                && (source.key_off * 2).is_multiple_of(32)
                && (src_plane.width() * 2).is_multiple_of(32);
            if can_fuse {
                let started = start_reindex_select(ReindexSelectArgs {
                    q_codes: &q_codes,
                    q_scales: &q_scales,
                    weights,
                    candidates: cand,
                    src_plane,
                    place,
                    key_off: source.key_off,
                    capacity: source.capacity,
                    q_offset: shard_off,
                    topk: self.topk,
                    scale,
                    out: &mut list_local,
                })?;
                let query = take_query(&mut precomputed_query, &mut make_query)?;
                started.map(Started::wait).transpose()?;
                drop((q_codes, q_scales, weights, planes));
                if sharded {
                    let mut list = Tensor::temporary(&[tokens, self.topk], DType::I32);
                    crate::hyper::lamport_all_gather_i32(&list_local, &mut list)?;
                    return Ok((list, query));
                }
                return Ok((list_local, query));
            }
            drop(planes);

            let cand_cap = self.candidate_topk_blocks * self.candidate_block_size;
            let mut scores = Tensor::temporary(&[shard_len, cand_cap], DType::U32);
            {
                let planes = batch.planes.borrow();
                let src_plane = &planes[source.src_plane];
                if sharded {
                    call::<IndexScoreCandidatesSharded>(IndexScoreCandidatesShardedArgs {
                        q_codes: &q_codes,
                        q_scales: &q_scales,
                        weights,
                        candidates: cand,
                        src_plane,
                        place,
                        source,
                        q_offset: shard_off,
                        q_count: shard_len,
                        topk: self.topk,
                        block_size: self.candidate_block_size,
                        scale,
                        is_prefill: batch.is_prefill,
                        scores: &mut scores,
                    })?;
                } else {
                    call::<IndexScoreCandidates>(IndexScoreCandidatesArgs {
                        q_codes: &q_codes,
                        q_scales: &q_scales,
                        weights,
                        candidates: cand,
                        src_plane,
                        place,
                        source,
                        topk: self.topk,
                        block_size: self.candidate_block_size,
                        scale,
                        is_prefill: batch.is_prefill,
                        scores: &mut scores,
                    })?;
                }
            }
            drop((q_codes, q_scales, weights));

            // Window #2 (Pair A): start non-TMEM `SelectTopkCandidates` beside the forward's
            // `Attention::wq_b` (`make_query`).
            let can_aux_topk_cand = sm100
                && shard_len > 0
                && matches!(source.ratio, 1 | 2)
                && self.topk == 512
                && self.candidate_block_size == 8
                && self.candidate_topk_blocks == 2048;
            let query = if can_aux_topk_cand {
                let topk_args = AttnOverlapSelectTopkCandidatesArgs {
                    scores: &scores,
                    candidates: cand,
                    slots: place.slots,
                    positions: place.positions,
                    out: &mut list_local,
                    q_count: shard_len,
                    q_offset: shard_off,
                    capacity: source.capacity,
                    ratio: source.ratio,
                    topk: self.topk,
                    cblock: self.candidate_block_size,
                    topk_blocks: self.candidate_topk_blocks,
                };
                if let Some(query) = precomputed_query.take() {
                    launch_select_topk_candidates(topk_args)?;
                    query
                } else {
                    let started = start_select_topk_candidates(topk_args)?;
                    let query = take_query(&mut precomputed_query, &mut make_query)?;
                    started.map(Started::wait).transpose()?;
                    query
                }
            } else {
                if sharded {
                    call::<SelectTopkCandidatesSharded>(SelectTopkCandidatesShardedArgs {
                        scores: &scores,
                        candidates: cand,
                        place,
                        source,
                        q_offset: shard_off,
                        block_size: self.candidate_block_size,
                        out: &mut list_local,
                    })?;
                } else {
                    call::<SelectTopkCandidates>(SelectTopkCandidatesArgs {
                        scores: &scores,
                        candidates: cand,
                        place,
                        source,
                        block_size: self.candidate_block_size,
                        out: &mut list_local,
                    })?;
                }
                take_query(&mut precomputed_query, &mut make_query)?
            };
            drop(scores);
            if sharded {
                let mut list = Tensor::temporary(&[tokens, self.topk], DType::I32);
                crate::hyper::lamport_all_gather_i32(&list_local, &mut list)?;
                return Ok((list, query));
            }
            return Ok((list_local, query));
        }

        // Full-context indexing (layers 2, 8, 14, and candidate-source layer 20): dynamically size
        // the query chunk from `INDEX_SCORES_BUDGET_BYTES` so `scores` scratch stays <= 1 GiB
        // across any context length (including 1M), keeping decode/verify batches unchunked and
        // cutting large-prefill chunk launches 4x.
        let score_row_bytes = source
            .capacity
            .saturating_mul(std::mem::size_of::<u32>())
            .max(1);
        let q_chunk = (INDEX_SCORES_BUDGET_BYTES / score_row_bytes)
            .max(1)
            .min(shard_len.max(1));
        let mut scores = Tensor::temporary(&[q_chunk, source.capacity], DType::U32);

        let mut cand_out = match self.is_candidate_source {
            true => Some(Tensor::temporary(
                &[shard_len, self.candidate_topk_blocks],
                DType::I32,
            )),
            false => None,
        };
        let max_blocks = source.capacity.div_ceil(self.candidate_block_size.max(1));

        let mut block_scores = match self.is_candidate_source || use_blkmax {
            true => Some(Tensor::temporary(&[q_chunk, max_blocks], DType::U32)),
            false => None,
        };

        // Fast single-chunk block-max path (100% of decode/verify BS=1..64 at 128K): overlap
        // non-TMEM `SelectTopkFullBlockMax`, started beside the forward, with `Attention::wq_b`, and
        // on sharded layer 20 overlap non-TMEM `SelectCandidateBlocksBlockMax` with
        // `lamport_all_gather_i32`.
        if use_blkmax
            && shard_len > 0
            && q_chunk == shard_len
            && self.topk == 512
            && matches!(source.ratio, 1 | 2)
            && let Some(blk_max) = block_scores.as_mut()
        {
            {
                let planes = batch.planes.borrow();
                let src_plane = &planes[source.src_plane];
                if sharded {
                    call::<IndexScoreFullBlockMaxSharded>(IndexScoreFullBlockMaxShardedArgs {
                        q_codes: &q_codes,
                        q_scales: &q_scales,
                        weights,
                        src_plane,
                        place,
                        source,
                        q_offset: shard_off,
                        q_count: shard_len,
                        q_in_base: shard_off,
                        topk: self.topk,
                        scale,
                        is_prefill: batch.is_prefill,
                        scores: &mut scores,
                        blk_max,
                    })?;
                } else {
                    call::<IndexScoreFullBlockMax>(IndexScoreFullBlockMaxArgs {
                        q_codes: &q_codes,
                        q_scales: &q_scales,
                        weights,
                        src_plane,
                        place,
                        source,
                        q_offset: shard_off,
                        q_count: shard_len,
                        topk: self.topk,
                        scale,
                        is_prefill: batch.is_prefill,
                        scores: &mut scores,
                        blk_max,
                    })?;
                }
            }
            drop((q_codes, q_scales, weights));

            // Window #2 (Pair A): `SelectTopkFullBlockMax` runs directly on the forward stream
            // when `wq_b` was already fused with `indexer.wq_b`, or overlaps `Attention::wq_b` on
            // the branch stream otherwise.
            let topk_args = AttnOverlapSelectTopkFullBlockMaxArgs {
                scores: &scores,
                blk_max,
                slots: place.slots,
                positions: place.positions,
                out: &mut list_local,
                q_count: shard_len,
                q_offset: shard_off,
                out_offset: 0,
                capacity: source.capacity,
                max_blocks,
                ratio: source.ratio,
                topk: self.topk,
            };
            let query = if let Some(query) = precomputed_query.take() {
                launch_select_topk_full_blkmax(topk_args)?;
                query
            } else {
                let started = start_select_topk_full_blkmax(topk_args)?;
                let query = take_query(&mut precomputed_query, &mut make_query)?;
                started.map(Started::wait).transpose()?;
                query
            };
            drop(scores);

            // Window #3 (Layer 20): when sharded, start non-TMEM `SelectCandidateBlocksBlockMax`
            // beside the forward's `lamport_all_gather_i32`.
            let overlap_cand = sharded
                && cand_out.is_some()
                && self.candidate_block_size == 8
                && self.candidate_topk_blocks == 2048;
            let cand_started = match cand_out.as_mut() {
                Some(cand) if overlap_cand => start_select_candidate_blocks_blkmax(
                    AttnOverlapSelectCandidateBlocksBlockMaxArgs {
                        blk_max,
                        slots: place.slots,
                        positions: place.positions,
                        out: cand,
                        q_count: shard_len,
                        q_offset: shard_off,
                        out_offset: 0,
                        capacity: source.capacity,
                        max_blocks,
                        ratio: source.ratio,
                        cblock: self.candidate_block_size,
                        topk_blocks: self.candidate_topk_blocks,
                    },
                )?,
                Some(cand) => {
                    if sharded {
                        call::<SelectCandidateBlocksBlockMaxSharded>(
                            SelectCandidateBlocksBlockMaxShardedArgs {
                                blk_max,
                                place,
                                source,
                                q_offset: shard_off,
                                out_offset: 0,
                                q_count: shard_len,
                                block_size: self.candidate_block_size,
                                out: cand,
                            },
                        )?;
                    } else {
                        call::<SelectCandidateBlocksBlockMax>(SelectCandidateBlocksBlockMaxArgs {
                            blk_max,
                            place,
                            source,
                            q_offset: shard_off,
                            q_count: shard_len,
                            block_size: self.candidate_block_size,
                            out: cand,
                        })?;
                    }
                    None
                }
                None => None,
            };

            let out_list = if sharded {
                let mut list = Tensor::temporary(&[tokens, self.topk], DType::I32);
                crate::hyper::lamport_all_gather_i32(&list_local, &mut list)?;
                list
            } else {
                list_local
            };

            cand_started.map(Started::wait).transpose()?;
            if let Some(cand) = cand_out {
                batch.candidates = Some(cand);
            }
            return Ok((out_list, query));
        }

        let planes = batch.planes.borrow();
        let src_plane = &planes[source.src_plane];
        let mut local_off = 0;
        while local_off < shard_len {
            let q_count = (shard_len - local_off).min(q_chunk);
            let q_offset = shard_off + local_off;
            if use_blkmax && let Some(blk_max) = block_scores.as_mut() {
                if sharded {
                    call::<IndexScoreFullBlockMaxSharded>(IndexScoreFullBlockMaxShardedArgs {
                        q_codes: &q_codes,
                        q_scales: &q_scales,
                        weights,
                        src_plane,
                        place,
                        source,
                        q_offset,
                        q_count,
                        q_in_base: shard_off,
                        topk: self.topk,
                        scale,
                        is_prefill: batch.is_prefill,
                        scores: &mut scores,
                        blk_max,
                    })?;
                    if self.topk == 512 && matches!(source.ratio, 1 | 2) {
                        launch_select_topk_full_blkmax(AttnOverlapSelectTopkFullBlockMaxArgs {
                            scores: &scores,
                            blk_max,
                            slots: place.slots,
                            positions: place.positions,
                            out: &mut list_local,
                            q_count,
                            q_offset,
                            out_offset: local_off,
                            capacity: source.capacity,
                            max_blocks,
                            ratio: source.ratio,
                            topk: self.topk,
                        })?;
                    } else {
                        call::<SelectTopkFullBlockMaxSharded>(SelectTopkFullBlockMaxShardedArgs {
                            scores: &scores,
                            blk_max,
                            place,
                            source,
                            q_offset,
                            out_offset: local_off,
                            q_count,
                            out: &mut list_local,
                        })?;
                    }
                    if let Some(cand) = cand_out.as_mut() {
                        call::<SelectCandidateBlocksBlockMaxSharded>(
                            SelectCandidateBlocksBlockMaxShardedArgs {
                                blk_max,
                                place,
                                source,
                                q_offset,
                                out_offset: local_off,
                                q_count,
                                block_size: self.candidate_block_size,
                                out: cand,
                            },
                        )?;
                    }
                } else {
                    call::<IndexScoreFullBlockMax>(IndexScoreFullBlockMaxArgs {
                        q_codes: &q_codes,
                        q_scales: &q_scales,
                        weights,
                        src_plane,
                        place,
                        source,
                        q_offset,
                        q_count,
                        topk: self.topk,
                        scale,
                        is_prefill: batch.is_prefill,
                        scores: &mut scores,
                        blk_max,
                    })?;
                    if self.topk == 512 && matches!(source.ratio, 1 | 2) {
                        launch_select_topk_full_blkmax(AttnOverlapSelectTopkFullBlockMaxArgs {
                            scores: &scores,
                            blk_max,
                            slots: place.slots,
                            positions: place.positions,
                            out: &mut list_local,
                            q_count,
                            q_offset,
                            out_offset: local_off,
                            capacity: source.capacity,
                            max_blocks,
                            ratio: source.ratio,
                            topk: self.topk,
                        })?;
                    } else {
                        call::<SelectTopkFullBlockMax>(SelectTopkFullBlockMaxArgs {
                            scores: &scores,
                            blk_max,
                            place,
                            source,
                            q_offset,
                            q_count,
                            out: &mut list_local,
                        })?;
                    }
                    if let Some(cand) = cand_out.as_mut() {
                        call::<SelectCandidateBlocksBlockMax>(SelectCandidateBlocksBlockMaxArgs {
                            blk_max,
                            place,
                            source,
                            q_offset,
                            q_count,
                            block_size: self.candidate_block_size,
                            out: cand,
                        })?;
                    }
                }
            } else {
                call::<IndexScoreFull>(IndexScoreFullArgs {
                    q_codes: &q_codes,
                    q_scales: &q_scales,
                    weights,
                    src_plane,
                    place,
                    source,
                    q_offset,
                    q_count,
                    topk: self.topk,
                    scale,
                    scores: &mut scores,
                })?;
                if let (Some(cand), Some(bscores)) = (cand_out.as_mut(), block_scores.as_mut())
                    && self.candidate_block_size == 8
                    && self.topk <= 3840
                    && self.candidate_topk_blocks <= 3840
                {
                    call::<SelectTopkAndBlocks>(SelectTopkAndBlocksArgs {
                        scores: &scores,
                        block_scores: bscores,
                        place,
                        source,
                        q_offset,
                        q_count,
                        block_size: self.candidate_block_size,
                        out_topk: &mut list_local,
                        out_cands: cand,
                    })?;
                } else {
                    call::<SelectTopkFull>(SelectTopkFullArgs {
                        scores: &scores,
                        place,
                        source,
                        q_offset,
                        q_count,
                        out: &mut list_local,
                    })?;
                    if let (Some(cand), Some(bscores)) = (cand_out.as_mut(), block_scores.as_mut())
                    {
                        call::<SelectCandidateBlocks>(SelectCandidateBlocksArgs {
                            scores: &scores,
                            block_scores: bscores,
                            place,
                            source,
                            q_offset,
                            q_count,
                            block_size: self.candidate_block_size,
                            out: cand,
                        })?;
                    }
                }
            }
            local_off += q_count;
        }

        drop(planes);
        let query = take_query(&mut precomputed_query, &mut make_query)?;
        if let Some(cand) = cand_out {
            batch.candidates = Some(cand);
        }
        if sharded {
            let mut list = Tensor::temporary(&[tokens, self.topk], DType::I32);
            crate::hyper::lamport_all_gather_i32(&list_local, &mut list)?;
            return Ok((list, query));
        }
        Ok((list_local, query))
    }
}

/// What a layer reads and carries across one forward step: positions, offsets, page tables,
/// cache slots, all 16 planes, rotary tables, and sparse indexer selection/dedup caches.
pub struct AttentionMetadata<'a> {
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
    pub tables: Tensor,
    pub slots: Tensor,
    pub planes: RefCell<Vec<Tensor>>,
    pub rope: &'a Rope,
    /// True when executing a prefill step (as opposed to uniform-stride decode or speculative
    /// `"verify"`), where padded CUDA graph buckets carry `requests = max_decode_rows` even when
    /// a single request owns all tokens.
    pub is_prefill: bool,
    pub selection: Option<Tensor>,
    pub candidates: Option<Tensor>,
    pub dedup: Option<(usize, usize, Tensor, Tensor)>,
    /// Cached DeepGEMM SM100 paged MQA logits schedule metadata `(shard_off, shard_len, meta,
    /// vis_lens)` indexed by `usize::from(ratio == 2)` (computed once per ratio per step).
    pub mqa_meta: [Option<(usize, usize, Tensor, Tensor)>; 2],
}

impl AttentionMetadata<'_> {
    pub fn place(&self) -> KvPlacement<'_> {
        KvPlacement {
            tables: &self.tables,
            slots: &self.slots,
            positions: self.positions,
            offsets: self.offsets,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::should_shard_indexer;

    #[test]
    fn indexer_sharding_covers_prefill_and_verify_without_overlapping_early_weights() {
        // TP1 never shards.
        assert!(!should_shard_indexer(true, 1, 4096));

        // TP4: threshold is 8 * 4 = 32 tokens, aligned to 4 * 4 = 16 tokens.
        assert!(!should_shard_indexer(true, 4, 0));
        assert!(!should_shard_indexer(true, 4, 16));
        assert!(!should_shard_indexer(true, 4, 28));
        assert!(should_shard_indexer(true, 4, 32));
        // High-batch decode/verify (c32..c80 x 4 tokens) and prefill buckets (512, 2048, 4096).
        for tokens in [128, 256, 288, 320, 512, 2048, 4096] {
            assert!(
                should_shard_indexer(true, 4, tokens),
                "expected TP4 sharding at tokens={tokens}"
            );
            assert!(
                should_shard_indexer(true, 8, tokens),
                "expected TP8 sharding at tokens={tokens}"
            );
        }
        // Ragged token counts not divisible by `4 * ranks` stay unsharded.
        assert!(!should_shard_indexer(true, 4, 4097));
        assert!(!should_shard_indexer(true, 4, 40));
        // Unavailable kernel path disables sharding.
        assert!(!should_shard_indexer(false, 4, 4096));

        // Strict mutual exclusion with `Indexer::starts_weights_early` (`tokens < 8 * ranks`).
        for ranks in [2usize, 4, 8] {
            for tokens in 0..=(16 * ranks) {
                let early_eligible = tokens > 0 && tokens < 8 * ranks;
                let sharded = should_shard_indexer(true, ranks, tokens);
                assert!(
                    !(early_eligible && sharded),
                    "ranks={ranks} tokens={tokens} cannot be both early-weights and sharded"
                );
            }
        }
    }

    #[test]
    fn plane_map_derives_layout_from_attention_and_indexer_config() {
        let cfg = crate::config::Config::parse(include_bytes!("../tests/fixtures/config.json"))
            .expect("fixture config");
        let map = super::PlaneMap::new(
            &cfg.attention,
            cfg.indexer.index_head_dim,
            cfg.num_hidden_layers,
            cfg.positions(),
        )
        .expect("default v41 plane map");
        assert_eq!(map.win_planes, 10);
        assert_eq!(map.planes, 16);
        assert_eq!(map.plane_width, 1216);
        assert_eq!(map.layers.len(), 40);
        assert_eq!(
            (0..4).map(|i| map.layers[i].win_off).collect::<Vec<_>>(),
            vec![0, 272, 544, 816]
        );
        let src_planes: Vec<usize> = map.sources.iter().map(|s| s.src_plane).collect();
        assert_eq!(src_planes, vec![12, 14, 10, 11]);
        for s in &map.sources {
            assert_eq!(s.entry_off, 1024);
            assert_eq!(s.key_off, 1168);
            if s.ratio > 1 {
                assert_ne!(s.src_plane, s.pool_kv_plane);
                assert_ne!(s.src_plane, s.pool_sc_plane);
            }
        }

        // Verify derivation scales cleanly to a different (head_dim, index_head_dim, layers).
        let mut custom = cfg.attention.clone();
        custom.head_dim = 256;
        let scaled = super::PlaneMap::new(&custom, 64, 64, 131_072).expect("scaled plane map");
        assert_eq!(scaled.win_planes, 16);
        assert_eq!(scaled.planes, 22);
        assert_eq!(scaled.layers[1].win_off, super::win_stride_bf16(256));
        assert_eq!(scaled.sources[0].entry_off, 512);
        assert_eq!(scaled.sources[0].key_off, 512 + super::entry_bf16(256));
    }

    #[test]
    fn plane_map_rejects_zero_or_misaligned_bounds() {
        let cfg = crate::config::Config::parse(include_bytes!("../tests/fixtures/config.json"))
            .expect("fixture config");
        let base_attn = cfg.attention.clone();
        let idx_dim = cfg.indexer.index_head_dim;
        let layers = cfg.num_hidden_layers;
        let pos = cfg.positions();

        let mut bad_hd = base_attn.clone();
        bad_hd.head_dim = 0;
        assert!(super::PlaneMap::new(&bad_hd, idx_dim, layers, pos).is_err());
        bad_hd.head_dim = 48;
        assert!(super::PlaneMap::new(&bad_hd, idx_dim, layers, pos).is_err());

        assert!(super::PlaneMap::new(&base_attn, 0, layers, pos).is_err());
        assert!(super::PlaneMap::new(&base_attn, 24, layers, pos).is_err());
        assert!(super::PlaneMap::new(&base_attn, idx_dim, 0, pos).is_err());
        assert!(super::PlaneMap::new(&base_attn, idx_dim, layers, 0).is_err());

        let mut bad_win = base_attn.clone();
        bad_win.sliding_window = 0;
        assert!(super::PlaneMap::new(&bad_win, idx_dim, layers, pos).is_err());
    }
}
