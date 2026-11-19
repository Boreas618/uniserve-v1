//! DeepSeek-V4's attention (the reference's `Attention` and `Compressor`): one key head of
//! `head_dim` channels whose rows are the keys and the values alike, over a sliding window of
//! the last tokens and the entries a learned pooling of every `ratio` tokens writes, with a
//! learned sink in each head's softmax.
//!
//! ```text
//! q    = rms(wq_b(q_norm(wq_a(x))))_h, its trailing channels turned     per head
//! k    = fp8_round(rope(kv_norm(wkv(x))))                                one row a token
//! c_g  = fp8_round(rope(norm(Σ_j softmax_j(score_j) · kv_j)))           every ratio tokens
//! o_h  = softmax(q_h · [k window, c visible] / √d, sink_h) · [k, c]
//! out  = wo_b(wo_a(unrope(o)) per group)
//! ```
//!
//! A request keeps every layer's attention state in one overwritten context: a ring of its
//! last `window` keys, and in a layer that compresses a ring of the compressor's projections of
//! its last `coff · ratio` tokens (keys and scores, FP32) and every entry it completed. A step
//! reads the state as its request left it, computes its tokens' keys and the entries they
//! complete, attends, then writes its tokens into the state. With `ratio` 4 the pooling
//! overlaps: an entry pools the previous group's tokens through the first half of the
//! projections and its own through the second.
//!
//! A layer of ratio 4 selects the entries it attends by an indexer's scores, the top
//! `index_topk`; while a request's entries number no more than that, the selection is every
//! visible entry, which is what this attention computes. The state holds the entries of
//! `ratio · index_topk` positions (`Layout::positions`), the context a deployment serves.

use uniserve::checkpoint::Selection;
use uniserve::nn::RmsNorm;
use uniserve::prelude::*;

use crate::config::Config;
use crate::kernels::{
    Attend, AttendArgs, Commit, CommitArgs, Compress, CompressArgs, KeyPrepare, KeyPrepareArgs,
    RopeHeads, RopeHeadsArgs, Rotation, StateRows,
};
use crate::linear::BlockScaled;
use uniserve::ops::{InvFreq, InvFreqArgs};

/// The state of every layer in one request's context.
#[derive(Clone, Debug)]
pub struct Layout {
    pub layers: Vec<StateRows>,
    pub window: usize,
    /// The positions a request's state holds the entries of.
    pub positions: usize,
    bytes: usize,
}

impl Layout {
    pub fn new(config: &Config) -> Self {
        let dim = config.head_dim;
        let window = config.sliding_window;
        let finest = config
            .compress_ratios
            .iter()
            .copied()
            .filter(|ratio| *ratio > 0)
            .min()
            .unwrap_or(1);
        let positions = config.index_topk * finest;

        let mut bytes = 0;
        let mut take = |size: usize| {
            let at = bytes;
            bytes += size.div_ceil(16) * 16;
            at
        };
        let layers = (0..config.num_hidden_layers)
            .map(|layer| {
                let ratio = config.ratio(layer);
                let ring = take(window * dim * 2);
                if ratio == 0 {
                    return StateRows {
                        ring,
                        ratio,
                        pool_kv: 0,
                        pool_score: 0,
                        stored: 0,
                        capacity: 0,
                        window,
                    };
                }
                let coff = overlap(ratio);
                let pool = coff * ratio * coff * dim * 4;
                let capacity = positions / ratio;
                StateRows {
                    ring,
                    ratio,
                    pool_kv: take(pool),
                    pool_score: take(pool),
                    stored: take(capacity * dim * 2),
                    capacity,
                    window,
                }
            })
            .collect();

        Self {
            layers,
            window,
            positions,
            bytes,
        }
    }

    /// The bytes of one request's state.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// The groups one entry's pooling spans: two for the overlapping pool of ratio 4.
pub fn overlap(ratio: usize) -> usize {
    match ratio {
        4 => 2,
        _ => 1,
    }
}

/// The rotary embeddings of the model's layers: each a base's inverse frequencies, FP32 `[rope
/// / 2]`, and for the layers that compress YaRN's interpolation of them.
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

    /// The rotation of a layer that compresses (`true`) or does not.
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

/// A layer's compressor: the projections of its pooled keys and their scores, the scores'
/// positional bias within a group, and the entries' norm.
struct Compressor {
    /// `[2 · coff · head_dim, hidden]` BF16: `wkv`'s rows, then `wgate`'s; FP32 products.
    projections: BlockScaled,
    /// `[ratio, coff · head_dim]` FP32.
    ape: Tensor,
    norm: RmsNorm,
}

/// One layer's attention on one rank: its share of the query heads, the whole key head.
pub struct Attention {
    wq_a: BlockScaled,
    q_norm: RmsNorm,
    wq_b: BlockScaled,
    wkv: BlockScaled,
    kv_norm: RmsNorm,
    /// `[groups · o_lora_rank, heads · head_dim / groups]`, computed in BF16 per group.
    wo_a: BlockScaled,
    wo_b: BlockScaled,
    /// `[heads]` FP32: each head's sink logit.
    sink: Tensor,
    compressor: Option<Compressor>,
    rows: StateRows,
    heads: usize,
    groups: usize,
    head_dim: usize,
    eps: f32,
}

impl Attention {
    /// The attention at `weights` (`layers.<layer>.attn`) of layer `layer`, at the rank `mesh`
    /// places: each rank holds a quarter of the query heads and of the output groups.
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

        let compressor = match rows.ratio {
            0 => None,
            ratio => {
                let compressor = weights.at("compressor");
                let whole: Selection<'_> = &[];
                let joined = Weights::concat(&[
                    (compressor.at("wkv").at("weight"), whole),
                    (compressor.at("wgate").at("weight"), whole),
                ])?;
                let ape = compressor.at("ape").tensor(Parallel::None)?;
                if ape.len() != ratio {
                    return Err(Error::new(format!(
                        "an ape of {:?} for ratio {ratio}",
                        ape.shape()
                    )));
                }
                Some(Compressor {
                    projections: BlockScaled::from_parts(joined, None),
                    ape,
                    norm: RmsNorm::new(compressor.at("norm"), eps)?,
                })
            }
        };

        Ok(Self {
            wq_a: BlockScaled::new(weights.at("wq_a"), Parallel::None)?,
            q_norm: RmsNorm::new(weights.at("q_norm"), eps)?,
            wq_b: BlockScaled::new(weights.at("wq_b"), column)?,
            wkv: BlockScaled::new(weights.at("wkv"), Parallel::None)?,
            kv_norm: RmsNorm::new(weights.at("kv_norm"), eps)?,
            wo_a: BlockScaled::new(weights.at("wo_a"), column)?.decoded(),
            wo_b: BlockScaled::new(weights.at("wo_b"), row)?,
            sink: weights.at("attn_sink").tensor(column)?,
            compressor,
            rows,
            heads: config.num_attention_heads / parts,
            groups: config.o_groups / parts,
            head_dim: config.head_dim,
            eps,
        })
    }

    /// The layer over the step's tokens `x` `[tokens, hidden]` BF16, reading and advancing each
    /// request's state in `state` `[requests, bytes]`: `[tokens, hidden]` BF16.
    pub fn forward(&self, x: &Tensor, batch: &Lent<'_>, rope: &Rope) -> Result<Tensor> {
        let (slots, state) = (batch.slots, &mut *batch.state.borrow_mut());
        let tokens = x.len();
        let (heads, dim) = (self.heads, self.head_dim);
        let freq = rope.of(self.rows.ratio > 0);

        let qr = self.q_norm.forward(&self.wq_a.forward(x, DType::Bf16)?)?;
        let mut query = self
            .wq_b
            .forward(&qr, DType::Bf16)?
            .reshape(&[tokens, heads, dim])?;
        drop(qr);
        call::<RopeHeads>(RopeHeadsArgs {
            x: &mut query,
            positions: batch.positions,
            rotation: freq,
            eps: self.eps,
            norm: true,
            inverse: false,
        })?;

        let mut keys = self.kv_norm.forward(&self.wkv.forward(x, DType::Bf16)?)?;
        call::<KeyPrepare>(KeyPrepareArgs {
            kv: &mut keys,
            positions: batch.positions,
            rotation: freq,
        })?;

        // The step's compressor projections and the entries its tokens complete; a layer that
        // does not compress reads neither, and is lent its keys in their place.
        let compressed = match &self.compressor {
            Some(compressor) => {
                let mut entries = Tensor::temporary(&[tokens, dim], DType::Bf16);
                let projections = compressor.projections.forward(x, DType::F32)?;
                call::<Compress>(CompressArgs {
                    projections: &projections,
                    ape: &compressor.ape,
                    norm: compressor.norm.weight(),
                    rotation: freq,
                    state,
                    slots,
                    positions: batch.positions,
                    offsets: batch.offsets,
                    rows: self.rows,
                    eps: compressor.norm.eps(),
                    entries: &mut entries,
                })?;
                Some((projections, entries, &compressor.ape))
            }
            None => None,
        };
        let (projections, entries, ape) = match &compressed {
            Some((projections, entries, ape)) => (projections, entries, *ape),
            None => (&keys, &keys, &keys),
        };

        let mut attended = query.like();
        call::<Attend>(AttendArgs {
            query: &query,
            keys: &keys,
            entries,
            state,
            slots,
            sink: &self.sink,
            positions: batch.positions,
            offsets: batch.offsets,
            rows: self.rows,
            scale: 1.0 / (dim as f32).sqrt(),
            out: &mut attended,
        })?;
        drop(query);

        call::<Commit>(CommitArgs {
            keys: &keys,
            projections,
            entries,
            ape,
            positions: batch.positions,
            offsets: batch.offsets,
            slots,
            rows: self.rows,
            state,
        })?;
        drop(compressed);
        drop(keys);

        // Each head's output turned back from its position, then the grouped low-rank output
        // projection.
        call::<RopeHeads>(RopeHeadsArgs {
            x: &mut attended,
            positions: batch.positions,
            rotation: freq,
            eps: self.eps,
            norm: false,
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

/// What a layer reads of the batch: each token's position, where each request's tokens begin,
/// the state pool and each request's row of it.
pub struct Lent<'a> {
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
    pub slots: &'a Tensor,
    pub state: std::cell::RefCell<&'a mut Tensor>,
}
