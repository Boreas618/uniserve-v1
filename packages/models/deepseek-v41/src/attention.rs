//! DeepSeek-V4.1's attention (`Attention`, `Compressor` and two-level sparse `Indexer`) over
//! the 16-plane compact MXFP8/NVFP4 paged context layout.
//!
//! Layout (`PLANES = 16`, `PLANE_WIDTH = 1216` BF16 = `2,432 B` per plane):
//! - Planes `0..10`: 40 layers' packed MXFP8 sliding-window keys (4 layers/plane, `272` BF16
//!   = `544 B` each: `512` E4M3 codes + `16` U8 UE8M0 scales + `16 B` pad).
//! - Planes `10..16`:
//!   - Ratio-2 sources `s in 0..3` (layers `2, 8, 14`): FP32 `pool_kv` (`1024` BF16) at plane
//!     `10 + 2*s` offset `0`, FP32 `pool_score` (`1024` BF16) at plane `10 + 2*s + 1` offset `0`.
//!   - All 4 KV sources `s in 0..4` (layers `2, 8, 14, 20`): packed NVFP4 `entry` (`144` BF16 =
//!     `288 B`) at plane `10 + s` offset `1024`, packed MXFP4 `index_key` (`48` BF16 = `96 B`) at
//!     plane `10 + s` offset `1168`. (`1024 + 144 + 48 = 1216` exact.)

use std::cell::RefCell;

use layers::nn::RmsNorm;
use layers::ops::{InvFreq, InvFreqArgs};
use layers::prelude::*;
use uniserve::checkpoint::Selection;

use crate::config::Config;
use crate::kernels::{
    AttendInvQuant, AttendInvQuantArgs, Compress, CompressArgs, IndexScoreCandidates,
    IndexScoreCandidatesArgs, IndexScoreFull, IndexScoreFullArgs, IndexScoreFullBlkmax,
    IndexScoreFullBlkmaxArgs, Place, RopeHeads, RopeHeadsArgs, RopeHeadsIndex, RopeHeadsIndexArgs,
    Rotation, SelectCandidateBlocks, SelectCandidateBlocksArgs, SelectCandidateBlocksBlkmax,
    SelectCandidateBlocksBlkmaxArgs, SelectTopkAndBlocks, SelectTopkAndBlocksArgs,
    SelectTopkCandidates, SelectTopkCandidatesArgs, SelectTopkFull, SelectTopkFullArgs,
    SelectTopkFullBlkmax, SelectTopkFullBlkmaxArgs, SourceRows, SplitQKvNormCommit,
    SplitQKvNormCommitArgs,
};
use crate::linear::BlockScaled;

/// Number of context layers (planes) in the target appended KV cache.
/// Using 16 target layers ensures the draft cache (`1` layer) shares `span_of(16, 1) = 16`,
/// yielding 1,024 tokens per draft unit and keeping 128K × BS=128 KV cache compact in HBM.
pub const PLANES: usize = 16;

/// Width of each plane in BF16 elements (`1216 * 2 = 2432 B`).
pub const PLANE_WIDTH: usize = 1216;

/// Packed MXFP8 window key stride in BF16 elements (`512 E4M3 + 16 UE8M0 + 16 pad = 544 B`).
pub const WIN_STRIDE_BF16: usize = 272;

/// Offset in BF16 elements of the packed NVFP4 compressed entry (`288 B = 144 BF16`).
const ENTRY_OFF_BF16: usize = 1024;

/// Offset in BF16 elements of the packed MXFP4 index key (`96 B = 48 BF16`).
const KEY_OFF_BF16: usize = 1168;

/// Byte budget for the full-context Level-1 indexer `scores` scratch buffer per chunk.
/// Computes dynamic query chunk rows (`budget / (capacity * sizeof(u32))`) following vLLM's
/// `dense_logits_rows` pattern so context scales to 1M+ without hardcoded context caps, while
/// keeping decode batches up to BS=64 unchunked at 1M (`capacity = 1,048,576` -> 64 rows = 256 MiB).
const INDEX_SCORES_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Where one layer's window key and optional compressed source lie in the 16-plane layout.
#[derive(Clone, Copy, Debug)]
pub struct LayerRows {
    /// Plane index holding this layer's packed MXFP8 window key (`0..10`).
    pub win_plane: usize,
    /// Offset in BF16 elements inside `win_plane` (`0, 272, 544, 816`).
    pub win_off: usize,
    /// Positions one compressed entry pools (`0` for pure sliding-window layers).
    pub ratio: usize,
    /// Index into [`Layout::sources`].
    pub source: Option<usize>,
}

/// The 16-plane compact context layout for all 40 backbone layers and 4 KV sources.
#[derive(Clone, Debug)]
pub struct Layout {
    pub layers: Vec<LayerRows>,
    pub sources: Vec<SourceRows>,
    pub window: usize,
    pub planes: usize,
    pub plane_width: usize,
}

impl Layout {
    /// Builds the 16-plane compact layout for `config`.
    pub fn new(config: &Config) -> Result<Self> {
        let positions = config.positions();
        if config.num_hidden_layers > 40 {
            return Err(Error::new(format!(
                "compact 16-plane layout supports at most 40 layers, got {}",
                config.num_hidden_layers
            )));
        }

        let mut sources = Vec::new();
        let mut layers = Vec::new();
        let mut pool_pair = 0usize;

        for layer in 0..config.num_hidden_layers {
            let win_plane = layer / 4;
            let win_off = (layer % 4) * WIN_STRIDE_BF16;
            let ratio = config.ratio(layer);
            let source = match ratio {
                0 => None,
                _ => {
                    let Some(owner) = Config::source(&config.kv_source_layer_ids, layer) else {
                        return Err(Error::new(format!(
                            "layer {layer} has entries of no source"
                        )));
                    };
                    if config.ratio(owner) != ratio {
                        return Err(Error::new(format!(
                            "layer {layer} of ratio {ratio} reads layer {owner}'s entries"
                        )));
                    }
                    if owner == layer {
                        let s_idx = sources.len();
                        // Assign `src_plane` disjoint from each source's own `(pool_kv, pool_sc)`
                        // planes so `Compress` borrows all three planes mutably/immutably without
                        // aliasing:
                        //   s=0 (L2,  r=2): pool=(10,11), src=12
                        //   s=1 (L8,  r=2): pool=(12,13), src=14
                        //   s=2 (L14, r=2): pool=(14,15), src=10
                        //   s=3 (L20, r=1): pool=(0,1),   src=11
                        const SRC_PLANES: [usize; 4] = [12, 14, 10, 11];
                        if s_idx >= SRC_PLANES.len() {
                            return Err(Error::new(format!(
                                "too many KV sources ({}) for 16-plane layout",
                                s_idx + 1
                            )));
                        }
                        let src_plane = SRC_PLANES[s_idx];
                        let (pool_kv_plane, pool_sc_plane) = match ratio {
                            1 => (0, 1),
                            _ => {
                                let kv_p = 10 + 2 * pool_pair;
                                let sc_p = kv_p + 1;
                                pool_pair += 1;
                                if sc_p >= PLANES {
                                    return Err(Error::new(
                                        "too many ratio>1 pooling sources for 16-plane layout",
                                    ));
                                }
                                (kv_p, sc_p)
                            }
                        };
                        sources.push(SourceRows {
                            ratio,
                            src_plane,
                            entry_off: ENTRY_OFF_BF16,
                            key_off: KEY_OFF_BF16,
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

        Ok(Self {
            layers,
            sources,
            window: config.sliding_window,
            planes: PLANES,
            plane_width: PLANE_WIDTH,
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
    pub fn new(config: &Config) -> Result<Self> {
        let frequencies = |theta: f32| -> Result<Tensor> {
            let mut out = Tensor::unbound();
            call::<InvFreq>(InvFreqArgs {
                theta,
                dim: config.qk_rope_head_dim,
                out: &mut out,
            })?;
            Ok(out)
        };

        Ok(Self {
            plain: frequencies(config.rope_theta)?,
            compressed: frequencies(config.compress_rope_theta)?,
            yarn: config.yarn(),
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
    wq_b: BlockScaled,
    weights_proj: BlockScaled,
    heads: usize,
    dim: usize,
    topk: usize,
    is_candidate_source: bool,
    uses_candidates: bool,
    candidate_topk_blocks: usize,
    candidate_block_size: usize,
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
        layout: &Layout,
    ) -> Result<Self> {
        let split = mesh.tensor;
        let parts = split.parts as usize;
        if !config.num_attention_heads.is_multiple_of(parts)
            || !config.o_groups.is_multiple_of(parts)
        {
            return Err(Error::new(format!(
                "{} heads in {} groups over {parts} ranks",
                config.num_attention_heads, config.o_groups
            )));
        }
        let (column, row) = match parts {
            1 => (Parallel::None, Parallel::None),
            _ => (Parallel::Column(split), Parallel::Row(split)),
        };
        let eps = config.rms_norm_eps;
        let rows = layout.layers[layer];
        let source = rows.source.map(|index| layout.sources[index]);
        let owns = config.kv_source_layer_ids.contains(&layer) && rows.ratio > 0;
        let indexes = config.index_source_layer_ids.contains(&layer) && rows.ratio > 0;

        let hidden = config.hidden_size;
        let dim = config.head_dim;
        let q_lora_rank = config.q_lora_rank;
        let total_heads = config.num_attention_heads;
        let total_groups = config.o_groups;
        let o_lora_rank = config.o_lora_rank;
        let fp8 = weights.with_dtype(DType::Fp8);
        let u8_weights = weights.with_dtype(DType::U8);

        let compressor = match (owns, source) {
            (true, Some(source)) => {
                let compressor = weights.at("compressor");
                let indexer = weights.at("indexer");
                let whole: Selection<'_> = &[];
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
                        .tensor(&[config.index_head_dim, dim], Parallel::None)?,
                    k_norm: indexer
                        .at("k_norm")
                        .at("weight")
                        .tensor(&[config.index_head_dim], Parallel::None)?,
                    rows: source,
                })
            }
            _ => None,
        };

        let cand_layer = config.candidate_source_layer_id;
        let indexer = match indexes {
            true => {
                let indexer = weights.at("indexer");
                Some(Indexer {
                    wq_b: BlockScaled::new(
                        indexer.with_dtype(DType::Fp8).at("wq_b"),
                        q_lora_rank,
                        config.index_n_heads * config.index_head_dim,
                        Parallel::None,
                    )?,
                    weights_proj: BlockScaled::new(
                        indexer.at("weights_proj"),
                        hidden,
                        config.index_n_heads,
                        Parallel::None,
                    )?,
                    heads: config.index_n_heads,
                    dim: config.index_head_dim,
                    topk: config.index_topk,
                    is_candidate_source: cand_layer == Some(layer),
                    uses_candidates: cand_layer.is_some_and(|src| layer > src),
                    candidate_topk_blocks: config.candidate_topk_blocks,
                    candidate_block_size: config.candidate_block_size,
                })
            }
            false => None,
        };

        let whole: Selection<'_> = &[];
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
                (u8_weights.at("wq_a").at("scale"), whole),
                (u8_weights.at("wkv").at("scale"), whole),
            ],
        )?;

        Ok(Self {
            wq_kv: BlockScaled::from_parts(wq_kv_weight, Some(wq_kv_scale))?,
            q_norm: weights
                .at("q_norm")
                .at("weight")
                .tensor(&[q_lora_rank], Parallel::None)?,
            wq_b: BlockScaled::new(fp8.at("wq_b"), q_lora_rank, total_heads * dim, column)?,
            kv_norm: weights
                .at("kv_norm")
                .at("weight")
                .tensor(&[dim], Parallel::None)?,
            wo_a: BlockScaled::new(
                fp8.at("wo_a"),
                total_heads * dim / total_groups,
                total_groups * o_lora_rank,
                column,
            )?,
            wo_b: BlockScaled::new(fp8.at("wo_b"), total_groups * o_lora_rank, hidden, row)?,
            sink: weights
                .with_dtype(DType::F32)
                .at("attn_sink")
                .tensor(&[total_heads], column)?,
            compressor,
            indexer,
            rows,
            source,
            window: layout.window,
            heads: config.num_attention_heads / parts,
            groups: config.o_groups / parts,
            head_dim: config.head_dim,
            q_lora_rank: config.q_lora_rank,
            eps,
        })
    }

    /// Attention over pre-quantized `(x_codes, x_scales)` alongside BF16 `x` (for BF16 compressor /
    /// indexer weight projections). Returns FP32 directly from `all_reduce` when tensor-parallel so
    /// the caller's `hc_post` fuses `cast(F32 -> BF16) + hc_post` with zero intermediate cast.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_quantized(
        &self,
        x: &Tensor,
        x_codes: &Tensor,
        x_scales: &Tensor,
        batch: &Lent<'_>,
        rope: &Rope,
        selection: &mut Option<Tensor>,
        candidates: &mut Option<Tensor>,
    ) -> Result<Tensor> {
        let tokens = x.len();
        let (heads, dim) = (self.heads, self.head_dim);
        let rotation = rope.of(self.rows.ratio > 0);
        let place = batch.place();

        // Fused `wq_a` + `wkv` projection using pre-quantized activations, plus optional
        // compressor pool projections, followed by a single fused `SplitQKvNormCommit` kernel
        // that produces MXFP8 `qr` and writes packed MXFP8 window keys (and ratio-2 pools)
        // directly into `win_plane` without temporary key buffers or a separate `Commit` launch.
        let q_kv = self
            .wq_kv
            .forward_quantized(x_codes, x_scales, 1, DType::Bf16)?;
        let compressor = self.compressor.as_ref();
        let projections = match compressor {
            Some(compressor) => Some(compressor.projections.forward(x, DType::F32)?),
            None => None,
        };
        let pools = compressor.map(|c| c.rows);
        let ratio = pools.map_or(0, |r| r.ratio);
        let mut qr_codes = Tensor::temporary(&[tokens, self.q_lora_rank], DType::Fp8);
        let mut qr_scales = Tensor::temporary(&[tokens, self.q_lora_rank / 32], DType::U8);
        {
            let mut planes = batch.planes.borrow_mut();
            let win_idx = self.rows.win_plane;
            // Disjoint plane borrows: win_plane is always in 0..10, while pool planes are in 10..16.
            let (win_part, pool_part) = planes.split_at_mut(10);
            let win_plane = &mut win_part[win_idx];
            let (pool_kv_plane, pool_sc_plane) = match pools {
                Some(r) if r.ratio > 1 => {
                    let kv_i = r.pool_kv_plane - 10;
                    let sc_i = r.pool_sc_plane - 10;
                    let (lo, hi) = pool_part.split_at_mut(sc_i);
                    (&mut lo[kv_i], &mut hi[0])
                }
                _ => {
                    let (lo, hi) = pool_part.split_at_mut(1);
                    (&mut lo[0], &mut hi[0])
                }
            };
            call::<SplitQKvNormCommit>(SplitQKvNormCommitArgs {
                q_kv: &q_kv,
                q_norm: &self.q_norm,
                kv_norm: &self.kv_norm,
                projections: projections.as_ref().unwrap_or(&self.sink),
                rotation,
                place,
                window: self.rows.win_off,
                ratio,
                eps: self.eps,
                qr_codes: &mut qr_codes,
                qr_scales: &mut qr_scales,
                win_plane,
                pool_kv_plane,
                pool_sc_plane,
            })?;
        }
        drop(q_kv);

        let mut query = self
            .wq_b
            .forward_quantized(&qr_codes, &qr_scales, 1, DType::Bf16)?
            .reshape(&[tokens, heads, dim])?;
        call::<RopeHeads>(RopeHeadsArgs {
            x: &mut query,
            positions: batch.positions,
            rotation,
            quantize: false,
            inverse: false,
        })?;

        if let (Some(compressor), Some(projections)) = (compressor, &projections) {
            let mut planes = batch.planes.borrow_mut();
            let s = compressor.rows;
            // `src_plane`, `pool_kv_plane`, and `pool_sc_plane` are guaranteed pairwise distinct
            // by `Layout::new`, so split the slice safely into disjoint borrows.
            let (src_plane, pool_kv_plane, pool_sc_plane): (&mut Tensor, &Tensor, &Tensor) =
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
                };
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
            })?;
        }
        drop(projections);

        if let (Some(indexer), Some(source)) = (&self.indexer, self.source) {
            *selection = Some(indexer.select(
                &qr_codes, &qr_scales, x, batch, rotation, source, candidates,
            )?);
        }
        drop((qr_codes, qr_scales));

        let (list, source) = match (self.source, selection.as_ref()) {
            (Some(source), Some(list)) => (list, Some(source)),
            _ => (&query, None),
        };
        let mut att_codes = Tensor::temporary(&[tokens, heads * dim], DType::Fp8);
        let mut att_scales = Tensor::temporary(&[tokens, heads * dim / 32], DType::U8);
        {
            let planes = batch.planes.borrow();
            let win_plane = &planes[self.rows.win_plane];
            let src_plane = match source {
                Some(s) => &planes[s.src_plane],
                None => win_plane,
            };
            call::<AttendInvQuant>(AttendInvQuantArgs {
                query: &query,
                list,
                win_plane,
                src_plane,
                place,
                sink: &self.sink,
                rotation,
                window: self.rows.win_off,
                positions: self.window,
                source,
                scale: 1.0 / (dim as f32).sqrt(),
                codes: &mut att_codes,
                scales: &mut att_scales,
            })?;
        }
        drop(query);
        if self.wo_b.is_fp8() && !self.wo_a.reduces() {
            let (grp_codes, grp_scales) =
                self.wo_a
                    .forward_quantized_to_mxfp8(&att_codes, &att_scales, self.groups)?;
            drop((att_codes, att_scales));
            return self
                .wo_b
                .forward_quantized(&grp_codes, &grp_scales, 1, DType::Bf16);
        }
        let grouped =
            self.wo_a
                .forward_quantized(&att_codes, &att_scales, self.groups, DType::Bf16)?;
        drop((att_codes, att_scales));
        self.wo_b.forward(&grouped, DType::Bf16)
    }
}

impl Indexer {
    #[allow(clippy::too_many_arguments)]
    fn select(
        &self,
        qr_codes: &Tensor,
        qr_scales: &Tensor,
        x: &Tensor,
        batch: &Lent<'_>,
        rotation: Rotation<'_>,
        source: SourceRows,
        candidates: &mut Option<Tensor>,
    ) -> Result<Tensor> {
        let tokens = x.len();
        let query = self
            .wq_b
            .forward_quantized(qr_codes, qr_scales, 1, DType::Bf16)?
            .reshape(&[tokens, self.heads, self.dim])?;
        let mut q_codes = Tensor::temporary(&[tokens, self.heads, self.dim], DType::Fp8);
        let mut q_scales = Tensor::temporary(&[tokens, self.heads, self.dim / 32], DType::U8);
        call::<RopeHeadsIndex>(RopeHeadsIndexArgs {
            x: &query,
            positions: batch.positions,
            rotation,
            q_codes: &mut q_codes,
            q_scales: &mut q_scales,
        })?;
        drop(query);

        let weights = self.weights_proj.forward(x, DType::Bf16)?;
        let scale = 1.0 / ((self.dim * self.heads) as f32).sqrt();
        let place = batch.place();
        let planes = batch.planes.borrow();
        let src_plane = &planes[source.src_plane];

        let mut list = Tensor::temporary(&[tokens, self.topk], DType::I32);

        // Level-2 candidate-filtered indexing (layers 24, 28, 32, 36): score ONLY the
        // `candidate_topk_blocks * candidate_block_size = 16,384` entries selected by layer 20.
        if self.uses_candidates
            && let Some(cand) = candidates.as_ref()
        {
            let cand_cap = self.candidate_topk_blocks * self.candidate_block_size;
            let mut scores = Tensor::temporary(&[tokens, cand_cap], DType::U32);
            call::<IndexScoreCandidates>(IndexScoreCandidatesArgs {
                q_codes: &q_codes,
                q_scales: &q_scales,
                weights: &weights,
                candidates: cand,
                src_plane,
                place,
                source,
                topk: self.topk,
                block_size: self.candidate_block_size,
                scale,
                scores: &mut scores,
            })?;
            call::<SelectTopkCandidates>(SelectTopkCandidatesArgs {
                scores: &scores,
                candidates: cand,
                place,
                source,
                block_size: self.candidate_block_size,
                out: &mut list,
            })?;
            return Ok(list);
        }

        // Full-context indexing (layers 2, 8, 14, and candidate-source layer 20): dynamically size
        // the query chunk from `INDEX_SCORES_BUDGET_BYTES` so `scores` scratch stays <= 256 MiB
        // across any context length (including 1M), while keeping decode batches unchunked.
        let score_row_bytes = source
            .capacity
            .saturating_mul(std::mem::size_of::<u32>())
            .max(1);
        let q_chunk = (INDEX_SCORES_BUDGET_BYTES / score_row_bytes)
            .max(1)
            .min(tokens.max(1));
        let mut scores = Tensor::temporary(&[q_chunk, source.capacity], DType::U32);

        let mut cand_out = match self.is_candidate_source {
            true => Some(Tensor::temporary(
                &[tokens, self.candidate_topk_blocks],
                DType::I32,
            )),
            false => None,
        };
        let max_blocks = source.capacity.div_ceil(self.candidate_block_size.max(1));
        let requests = batch.offsets.len().saturating_sub(1);
        let page_size = src_plane.shape()[1];
        let plane_width = src_plane.width();
        let use_blkmax = self.heads == 32
            && self.dim == 128
            && self.topk <= 512
            && self.candidate_block_size == 8
            && self.candidate_topk_blocks <= 3840
            && page_size == 64
            && matches!(source.ratio, 1 | 2)
            && source.capacity.is_multiple_of(8)
            && (source.key_off * 2).is_multiple_of(16)
            && (plane_width * 2).is_multiple_of(16)
            && tokens <= 4 * requests;

        let mut block_scores = match self.is_candidate_source || use_blkmax {
            true => Some(Tensor::temporary(&[q_chunk, max_blocks], DType::U32)),
            false => None,
        };

        let mut q_offset = 0;
        while q_offset < tokens {
            let q_count = (tokens - q_offset).min(q_chunk);
            if use_blkmax && let Some(blk_max) = block_scores.as_mut() {
                call::<IndexScoreFullBlkmax>(IndexScoreFullBlkmaxArgs {
                    q_codes: &q_codes,
                    q_scales: &q_scales,
                    weights: &weights,
                    src_plane,
                    place,
                    source,
                    q_offset,
                    q_count,
                    topk: self.topk,
                    scale,
                    scores: &mut scores,
                    blk_max,
                })?;
                call::<SelectTopkFullBlkmax>(SelectTopkFullBlkmaxArgs {
                    scores: &scores,
                    blk_max,
                    place,
                    source,
                    q_offset,
                    q_count,
                    out: &mut list,
                })?;
                if let Some(cand) = cand_out.as_mut() {
                    call::<SelectCandidateBlocksBlkmax>(SelectCandidateBlocksBlkmaxArgs {
                        blk_max,
                        place,
                        source,
                        q_offset,
                        q_count,
                        block_size: self.candidate_block_size,
                        out: cand,
                    })?;
                }
            } else {
                call::<IndexScoreFull>(IndexScoreFullArgs {
                    q_codes: &q_codes,
                    q_scales: &q_scales,
                    weights: &weights,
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
                        out_topk: &mut list,
                        out_cands: cand,
                    })?;
                } else {
                    call::<SelectTopkFull>(SelectTopkFullArgs {
                        scores: &scores,
                        place,
                        source,
                        q_offset,
                        q_count,
                        out: &mut list,
                    })?;
                    if let (Some(cand), Some(bscores)) = (cand_out.as_mut(), block_scores.as_mut()) {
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
            q_offset += q_count;
        }

        if let Some(cand) = cand_out {
            *candidates = Some(cand);
        }
        Ok(list)
    }
}

/// What a layer reads of the batch: positions, offsets, page tables, cache slots and all 16 planes.
pub struct Lent<'a> {
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
    pub tables: Tensor,
    pub slots: Tensor,
    pub planes: RefCell<Vec<Tensor>>,
}

impl Lent<'_> {
    pub fn place(&self) -> Place<'_> {
        Place {
            tables: &self.tables,
            slots: &self.slots,
            positions: self.positions,
            offsets: self.offsets,
        }
    }
}
