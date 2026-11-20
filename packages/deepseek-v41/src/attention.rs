//! DeepSeek-V4.1's attention (the reference's `Attention`, `Compressor` and `Indexer`): one key
//! head of `head_dim` channels whose rows are the keys and the values alike, over a sliding
//! window of the last positions and the compressed entries an indexer selects, with a learned
//! sink in each head's softmax.
//!
//! ```text
//! qr   = q_norm(wq_a(x));  q = rope(wq_b(qr))_h                          per head
//! k    = fp8_round(rope(kv_norm(wkv(x))))                                one row a position
//! c_g  = fp4_round(rope(norm(Σ_j softmax_j(score_j) · kv_j)))           every ratio positions
//! sel  = top-k_g Σ_h relu(fp4(rope(iq_h)) · fp4(rope(k_norm(wk(c_g))))) · w_h
//! o_h  = softmax(q_h · [k window, c sel] / √d, sink_h) · [k, c]
//! out  = wo_b(wo_a(fp8_round(unrope(o))) per group)
//! ```
//!
//! Entries are shared along the stack: a source layer (`kv_source_layer_ids`) compresses its
//! input into entries and their index keys, which the layers up to the next source attend; an
//! index source (`index_source_layer_ids`) selects the entries by its indexer, and the layers
//! up to the next one attend its selection.
//!
//! A request keeps its attention state in the appended context, one row a position
//! ([`Layout`]): every layer's window key, and for every source the entry and the index key of
//! a group in the row of the group's last position, and a pooling source's projections of the
//! position. A step first writes its tokens' window keys and projections into their rows, then
//! a source writes the entries and index keys its tokens complete, so the selection and the
//! attention read every key and entry from the rows. The context is the base's: it pages it,
//! shares the pages of a common prefix between requests, and offloads them to the host tier; a
//! group never spans a page, so a prefix the base shares ends at a group's end.
//!
//! The indexer's first level (the candidate blocks of `candidate_source_layer_id`) keeps every
//! entry within `candidate_topk_blocks · candidate_block_size` positions, the longest context
//! the deployment admits (`Config::positions`): the selection is the second level's alone.

use uniserve::checkpoint::Selection;
use uniserve::nn::RmsNorm;
use uniserve::ops::{InvFreq, InvFreqArgs};
use uniserve::prelude::*;

use crate::config::Config;
use crate::kernels::{
    Attend, AttendArgs, Commit, CommitArgs, Compress, CompressArgs, Place, RopeHeads,
    RopeHeadsArgs, Rotation, SelectEntries, SelectEntriesArgs, SourceRows, SplitQKvNorm,
    SplitQKvNormArgs,
};
use crate::linear::BlockScaled;

/// Where one layer's values lie in a position's row, in BF16 elements.
#[derive(Clone, Copy, Debug)]
pub struct LayerRows {
    /// The layer's window key, `head_dim` BF16.
    pub window: usize,
    /// The positions one of the entries it attends pools, `0` for none.
    pub ratio: usize,
    /// The source whose entries it attends, an index of [`Layout::sources`].
    pub source: Option<usize>,
}

/// A position's row of the appended context: every layer's window key and every source's
/// values, `width` BF16 elements.
#[derive(Clone, Debug)]
pub struct Layout {
    pub layers: Vec<LayerRows>,
    pub sources: Vec<SourceRows>,
    /// The positions a window holds.
    pub window: usize,
    pub width: usize,
}

impl Layout {
    /// The layout of `config`'s layers.
    pub fn new(config: &Config) -> Result<Self> {
        let dim = config.head_dim;
        let positions = config.positions();

        let mut width = 0;
        let mut take = |elements: usize| {
            let at = width;
            width += elements.div_ceil(16) * 16;
            at
        };
        let mut sources = Vec::new();
        let mut layers = Vec::new();
        for layer in 0..config.num_hidden_layers {
            let window = take(dim);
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
                        // A pooling source keeps the position's keys and scores, FP32, two
                        // elements of the row each.
                        let pool = match ratio {
                            1 => 0,
                            _ => take(2 * dim * 2),
                        };
                        sources.push(SourceRows {
                            ratio,
                            entry: take(dim),
                            key: take(config.index_head_dim),
                            pool,
                            capacity: positions / ratio,
                        });
                    }
                    Some(sources.len() - 1)
                }
            };
            layers.push(LayerRows {
                window,
                ratio,
                source,
            });
        }

        Ok(Self {
            layers,
            sources,
            window: config.sliding_window,
            width,
        })
    }
}

/// The rotary embeddings of the model's layers: each a base's inverse frequencies, FP32 `[rope
/// / 2]`, and for the layers with entries YaRN's interpolation of them.
pub struct Rope {
    plain: Tensor,
    compressed: Tensor,
    yarn: (f32, f32, f32),
}

impl Rope {
    /// The two embeddings of `config`'s layers.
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

    /// The rotation of a layer with entries (`true`) or without.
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
}

/// A source layer's compressor: the projections of its pooled keys and their scores, the
/// latents' norm, and the index keys' projection and norm.
struct Compressor {
    /// `[ratio > 1 ? 2 · head_dim : head_dim, hidden]` BF16: `wkv`'s rows, then `wgate`'s;
    /// FP32 products.
    projections: BlockScaled,
    norm: RmsNorm,
    /// `[index_head_dim, head_dim]` BF16 and `[index_head_dim]`.
    wk: Tensor,
    k_norm: Tensor,
    rows: SourceRows,
}

/// An index source's indexer: its queries' projection and their heads' weights, whole on every
/// rank.
struct Indexer {
    /// `[heads · index_head_dim, q_lora_rank]` E4M3.
    wq_b: BlockScaled,
    /// `[heads, hidden]` BF16.
    weights_proj: BlockScaled,
    heads: usize,
    dim: usize,
    topk: usize,
}

/// One layer's attention on one rank: its share of the query heads, the whole key head.
pub struct Attention {
    /// `[q_lora_rank + head_dim, hidden]` E4M3: `wq_a`'s rows followed by `wkv`'s.
    wq_kv: BlockScaled,
    q_norm: Tensor,
    wq_b: BlockScaled,
    kv_norm: Tensor,
    /// `[groups · o_lora_rank, heads · head_dim / groups]` E4M3, computed per group.
    wo_a: BlockScaled,
    wo_b: BlockScaled,
    /// `[heads]` FP32: each head's sink logit.
    sink: Tensor,
    compressor: Option<Compressor>,
    indexer: Option<Indexer>,
    rows: LayerRows,
    /// The entries this layer attends: its source's.
    source: Option<SourceRows>,
    window: usize,
    heads: usize,
    groups: usize,
    head_dim: usize,
    q_lora_rank: usize,
    eps: f32,
}

impl Attention {
    /// The attention at `weights` (`layers.<layer>.attn`) of layer `layer`, at the rank `mesh`
    /// places: each rank holds a share of the query heads and of the output groups.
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

        let compressor = match (owns, source) {
            (true, Some(source)) => {
                let compressor = weights.at("compressor");
                let indexer = weights.at("indexer");
                let whole: Selection<'_> = &[];
                let mut joined = vec![(compressor.at("wkv").at("weight"), whole)];
                if source.ratio > 1 {
                    joined.push((compressor.at("wgate").at("weight"), whole));
                }
                Some(Compressor {
                    projections: BlockScaled::from_parts(Weights::concat(&joined)?, None),
                    norm: RmsNorm::new(compressor.at("norm"), eps)?,
                    wk: indexer.at("wk").at("weight").tensor(Parallel::None)?,
                    k_norm: indexer.at("k_norm").at("weight").tensor(Parallel::None)?,
                    rows: source,
                })
            }
            _ => None,
        };
        let indexer = match indexes {
            true => {
                let indexer = weights.at("indexer");
                Some(Indexer {
                    wq_b: BlockScaled::new(indexer.at("wq_b"), Parallel::None)?,
                    weights_proj: BlockScaled::new(indexer.at("weights_proj"), Parallel::None)?,
                    heads: config.index_n_heads,
                    dim: config.index_head_dim,
                    topk: config.index_topk,
                })
            }
            false => None,
        };

        let whole: Selection<'_> = &[];
        let wq_kv_weight = Weights::concat(&[
            (weights.at("wq_a").at("weight"), whole),
            (weights.at("wkv").at("weight"), whole),
        ])?;
        let wq_kv_scale = Weights::concat(&[
            (weights.at("wq_a").at("scale"), whole),
            (weights.at("wkv").at("scale"), whole),
        ])?;

        Ok(Self {
            wq_kv: BlockScaled::from_parts(wq_kv_weight, Some(wq_kv_scale)),
            q_norm: weights.at("q_norm").at("weight").tensor(Parallel::None)?,
            wq_b: BlockScaled::new(weights.at("wq_b"), column)?,
            kv_norm: weights.at("kv_norm").at("weight").tensor(Parallel::None)?,
            wo_a: BlockScaled::new(weights.at("wo_a"), column)?,
            wo_b: BlockScaled::new(weights.at("wo_b"), row)?,
            sink: weights.at("attn_sink").tensor(column)?,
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

    /// The layer over the step's tokens `x` `[tokens, hidden]` BF16, writing their rows and
    /// reading every earlier one: `[tokens, hidden]` BF16. `selection` is the entries the last
    /// index source selected, `[tokens, topk]` I32, which an index source replaces.
    pub fn forward(
        &self,
        x: &Tensor,
        batch: &Lent<'_>,
        rope: &Rope,
        selection: &mut Option<Tensor>,
    ) -> Result<Tensor> {
        let tokens = x.len();
        let (heads, dim) = (self.heads, self.head_dim);
        let rotation = rope.of(self.rows.ratio > 0);
        let place = batch.place();

        // Fused `wq_a` + `wkv` projection, then fused `q_norm` + quantize(`qr`) and `kv_norm` +
        // RoPE + FP8 round (`keys`) in one kernel launch.
        let q_kv = self.wq_kv.forward(x, DType::Bf16)?;
        let mut qr_codes = Tensor::temporary(&[tokens, self.q_lora_rank], DType::Fp8);
        let mut qr_scales = Tensor::temporary(&[tokens, self.q_lora_rank / 32], DType::U8);
        let mut keys = Tensor::temporary(&[tokens, dim], DType::Bf16);
        call::<SplitQKvNorm>(SplitQKvNormArgs {
            q_kv: &q_kv,
            q_norm: &self.q_norm,
            kv_norm: &self.kv_norm,
            positions: batch.positions,
            rotation,
            eps: self.eps,
            qr_codes: &mut qr_codes,
            qr_scales: &mut qr_scales,
            keys: &mut keys,
        })?;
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

        // The step's rows first: its window keys and a pooling source's projections; then the
        // entries and index keys its tokens complete.
        let compressor = self.compressor.as_ref();
        let projections = match compressor {
            Some(compressor) => Some(compressor.projections.forward(x, DType::F32)?),
            None => None,
        };
        let pools = compressor.map(|compressor| compressor.rows);
        call::<Commit>(CommitArgs {
            keys: &keys,
            projections: projections.as_ref().unwrap_or(&keys),
            rows: &mut batch.rows.borrow_mut(),
            place,
            window: self.rows.window,
            ratio: pools.map_or(0, |rows| rows.ratio),
            pool: pools.map_or(0, |rows| rows.pool),
        })?;
        drop(keys);
        if let (Some(compressor), Some(projections)) = (compressor, &projections) {
            call::<Compress>(CompressArgs {
                projections,
                norm: compressor.norm.weight(),
                wk: &compressor.wk,
                k_norm: &compressor.k_norm,
                rotation,
                rows: &mut batch.rows.borrow_mut(),
                place,
                source: compressor.rows,
                eps: compressor.norm.eps(),
            })?;
        }
        drop(projections);

        if let (Some(indexer), Some(source)) = (&self.indexer, self.source) {
            *selection = Some(indexer.select(&qr_codes, &qr_scales, x, batch, rotation, source)?);
        }
        drop((qr_codes, qr_scales));

        let (list, source) = match (self.source, selection.as_ref()) {
            (Some(source), Some(list)) => (list, Some(source)),
            _ => (&query, None),
        };
        let mut attended = query.like();
        call::<Attend>(AttendArgs {
            query: &query,
            list,
            rows: &batch.rows.borrow(),
            place,
            sink: &self.sink,
            window: self.rows.window,
            positions: self.window,
            source,
            scale: 1.0 / (dim as f32).sqrt(),
            out: &mut attended,
        })?;
        drop(query);

        // Each head's output turned back from its position, then the grouped low-rank output
        // projection of its E4M3 rounding.
        call::<RopeHeads>(RopeHeadsArgs {
            x: &mut attended,
            positions: batch.positions,
            rotation,
            quantize: false,
            inverse: true,
        })?;
        let grouped = self.wo_a.grouped(
            &attended.reshape(&[tokens, heads * dim])?,
            self.groups,
            DType::Bf16,
        )?;
        drop(attended);
        self.wo_b.forward(&grouped, DType::Bf16)
    }
}

impl Indexer {
    /// The entries of `source` each token attends: the top `topk` of its scores ([`SelectEntries`]),
    /// `[tokens, topk]` I32.
    fn select(
        &self,
        qr_codes: &Tensor,
        qr_scales: &Tensor,
        x: &Tensor,
        batch: &Lent<'_>,
        rotation: Rotation<'_>,
        source: SourceRows,
    ) -> Result<Tensor> {
        let tokens = x.len();
        let mut query = self
            .wq_b
            .forward_quantized(qr_codes, qr_scales, 1, DType::Bf16)?
            .reshape(&[tokens, self.heads, self.dim])?;
        call::<RopeHeads>(RopeHeadsArgs {
            x: &mut query,
            positions: batch.positions,
            rotation,
            quantize: true,
            inverse: false,
        })?;
        let weights = self.weights_proj.forward(x, DType::Bf16)?;

        let mut scores = Tensor::temporary(&[tokens, source.capacity], DType::F32);
        let mut list = Tensor::temporary(&[tokens, self.topk], DType::I32);
        call::<SelectEntries>(SelectEntriesArgs {
            query: &query,
            weights: &weights,
            rows: &batch.rows.borrow(),
            place: batch.place(),
            source,
            scale: 1.0 / ((self.dim * self.heads) as f32).sqrt(),
            scores: &mut scores,
            out: &mut list,
        })?;
        Ok(list)
    }
}

/// What a layer reads of the batch: each token's position, where each request's tokens begin,
/// and the step's place in the appended context ([`Place`]) with its rows, written in place.
pub struct Lent<'a> {
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
    pub tables: Tensor,
    pub slots: Tensor,
    pub rows: std::cell::RefCell<Tensor>,
}

impl Lent<'_> {
    /// The step's place in the context.
    pub fn place(&self) -> Place<'_> {
        Place {
            tables: &self.tables,
            slots: &self.slots,
            positions: self.positions,
            offsets: self.offsets,
        }
    }
}
