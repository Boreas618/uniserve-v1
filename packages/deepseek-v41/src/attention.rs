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
//! A request keeps every layer's window ring and every source's pooled projections, entries and
//! index keys in one overwritten context. A step reads the state as its request left it: a
//! source writes the entries and index keys its tokens complete into the state first, so the
//! selection and the attention read every entry from it; the window keys and pooled
//! projections are written after the attention, as a later token of the step may take a ring
//! slot an earlier one reads.
//!
//! The indexer's first level (the candidate blocks of `candidate_source_layer_id`) keeps every
//! entry within `candidate_topk_blocks · candidate_block_size` positions, which the state holds
//! (`Config::positions`): the selection is the second level's alone.

use uniserve::checkpoint::Selection;
use uniserve::nn::RmsNorm;
use uniserve::ops::{InvFreq, InvFreqArgs};
use uniserve::prelude::*;

use crate::config::Config;
use crate::kernels::{
    Attend, AttendArgs, Commit, CommitArgs, Compress, CompressArgs, KeyPrepare, KeyPrepareArgs,
    RopeHeads, RopeHeadsArgs, Rotation, SelectEntries, SelectEntriesArgs, SourceRows,
};
use crate::linear::BlockScaled;

/// Where one layer's attention state lies in a request's state row.
#[derive(Clone, Copy, Debug)]
pub struct LayerRows {
    /// The keys of the last `window` positions, one BF16 row of `head_dim` a position modulo
    /// `window`.
    pub ring: usize,
    /// The positions one of the entries it attends pools, `0` for none.
    pub ratio: usize,
    /// The source whose entries it attends, an index of [`Layout::sources`].
    pub source: Option<usize>,
}

/// The state of every layer, every source and the engram history in one request's context.
#[derive(Clone, Debug)]
pub struct Layout {
    pub layers: Vec<LayerRows>,
    pub sources: Vec<SourceRows>,
    pub window: usize,
    /// The positions a request's state holds the entries of.
    pub positions: usize,
    /// The byte offset of the engram's history.
    pub history: usize,
    bytes: usize,
}

impl Layout {
    /// The layout of `config`'s layers, with `history` bytes of engram history.
    pub fn new(config: &Config, history: usize) -> Result<Self> {
        let dim = config.head_dim;
        let window = config.sliding_window;
        let positions = config.positions();

        let mut bytes = 0;
        let mut take = |size: usize| {
            let at = bytes;
            bytes += size.div_ceil(16) * 16;
            at
        };
        let mut sources = Vec::new();
        let mut layers = Vec::new();
        for layer in 0..config.num_hidden_layers {
            let ring = take(window * dim * 2);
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
                        let pool = match ratio {
                            1 => 0,
                            _ => ratio * dim * 4,
                        };
                        let capacity = positions / ratio;
                        sources.push(SourceRows {
                            ratio,
                            pool_kv: take(pool),
                            pool_score: take(pool),
                            stored: take(capacity * dim * 2),
                            keys: take(capacity * config.index_head_dim * 2),
                            capacity,
                        });
                    }
                    Some(sources.len() - 1)
                }
            };
            layers.push(LayerRows {
                ring,
                ratio,
                source,
            });
        }
        let history = take(history);

        Ok(Self {
            layers,
            sources,
            window,
            positions,
            history,
            bytes,
        })
    }

    /// The bytes of one request's state.
    pub fn bytes(&self) -> usize {
        self.bytes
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
    wq_a: BlockScaled,
    q_norm: RmsNorm,
    wq_b: BlockScaled,
    wkv: BlockScaled,
    kv_norm: RmsNorm,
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

        Ok(Self {
            wq_a: BlockScaled::new(weights.at("wq_a"), Parallel::None)?,
            q_norm: RmsNorm::new(weights.at("q_norm"), eps)?,
            wq_b: BlockScaled::new(weights.at("wq_b"), column)?,
            wkv: BlockScaled::new(weights.at("wkv"), Parallel::None)?,
            kv_norm: RmsNorm::new(weights.at("kv_norm"), eps)?,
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
        })
    }

    /// The layer over the step's tokens `x` `[tokens, hidden]` BF16, reading and advancing each
    /// request's state: `[tokens, hidden]` BF16. `selection` is the entries the last index
    /// source selected, `[tokens, topk]` I32, which an index source replaces.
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

        let qr = self.q_norm.forward(&self.wq_a.forward(x, DType::Bf16)?)?;
        let mut query = self
            .wq_b
            .forward(&qr, DType::Bf16)?
            .reshape(&[tokens, heads, dim])?;
        call::<RopeHeads>(RopeHeadsArgs {
            x: &mut query,
            positions: batch.positions,
            rotation,
            quantize: false,
            inverse: false,
        })?;

        let mut keys = self.kv_norm.forward(&self.wkv.forward(x, DType::Bf16)?)?;
        call::<KeyPrepare>(KeyPrepareArgs {
            kv: &mut keys,
            positions: batch.positions,
            rotation,
        })?;

        // A source writes the entries and index keys its tokens complete into the state.
        let projections = match &self.compressor {
            Some(compressor) => {
                let projections = compressor.projections.forward(x, DType::F32)?;
                call::<Compress>(CompressArgs {
                    projections: &projections,
                    norm: compressor.norm.weight(),
                    wk: &compressor.wk,
                    k_norm: &compressor.k_norm,
                    rotation,
                    state: &mut batch.state.borrow_mut(),
                    slots: batch.slots,
                    positions: batch.positions,
                    offsets: batch.offsets,
                    rows: compressor.rows,
                    eps: compressor.norm.eps(),
                })?;
                Some(projections)
            }
            None => None,
        };

        if let (Some(indexer), Some(source)) = (&self.indexer, self.source) {
            *selection = Some(indexer.select(&qr, x, batch, rotation, source)?);
        }
        drop(qr);

        let (list, topk, stored) = match (self.source, selection.as_ref()) {
            (Some(source), Some(list)) => (list, list.width(), source.stored),
            _ => (&keys, 0, 0),
        };
        let mut attended = query.like();
        call::<Attend>(AttendArgs {
            query: &query,
            keys: &keys,
            list,
            state: &batch.state.borrow(),
            slots: batch.slots,
            sink: &self.sink,
            positions: batch.positions,
            offsets: batch.offsets,
            ring: self.rows.ring,
            stored,
            window: self.window,
            topk,
            scale: 1.0 / (dim as f32).sqrt(),
            out: &mut attended,
        })?;
        drop(query);

        let pools = self.compressor.as_ref().map(|compressor| compressor.rows);
        call::<Commit>(CommitArgs {
            keys: &keys,
            projections: projections.as_ref().unwrap_or(&keys),
            positions: batch.positions,
            offsets: batch.offsets,
            slots: batch.slots,
            ring: self.rows.ring,
            window: self.window,
            ratio: pools.map_or(0, |rows| rows.ratio),
            pool_kv: pools.map_or(0, |rows| rows.pool_kv),
            pool_score: pools.map_or(0, |rows| rows.pool_score),
            state: &mut batch.state.borrow_mut(),
        })?;
        drop((projections, keys));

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
        qr: &Tensor,
        x: &Tensor,
        batch: &Lent<'_>,
        rotation: Rotation<'_>,
        source: SourceRows,
    ) -> Result<Tensor> {
        let tokens = x.len();
        let mut query = self
            .wq_b
            .forward(qr, DType::Bf16)?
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
            state: &batch.state.borrow(),
            slots: batch.slots,
            positions: batch.positions,
            offsets: batch.offsets,
            keys: source.keys,
            capacity: source.capacity,
            ratio: source.ratio,
            scale: 1.0 / ((self.dim * self.heads) as f32).sqrt(),
            scores: &mut scores,
            out: &mut list,
        })?;
        Ok(list)
    }
}

/// What a layer reads of the batch: each token's position, where each request's tokens begin,
/// the state pool and each request's row of it.
pub struct Lent<'a> {
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
    pub slots: &'a Tensor,
    pub state: std::cell::RefCell<&'a mut Tensor>,
}
