//! The layer library: modules that hold weights and compute with operators.
//!
//! These are ordinary Rust types built into the package that uses them. A module loads its
//! weights in `new`, as this rank holds them, and its `forward` calls operators; it knows
//! nothing of kernels, graphs or the base's memory.

use crate::Result;
use crate::checkpoint::Weights;
use crate::compute::collective;
use crate::context::Context;
use crate::mesh::Parallel;
use crate::ops::{
    AddRmsNorm, AddRmsNormArgs, Embedding as EmbeddingOp, EmbeddingArgs, Gemm, GemmArgs,
    IndexSelect, IndexSelectArgs, InvFreq, InvFreqArgs, PagedAttention, PagedAttentionArgs,
    QkNormRope, QkNormRopeArgs, RmsNorm as RmsNormOp, RmsNormArgs, Rotary as RotaryOp, RotaryArgs,
    Sample, SampleArgs, SiluAndMul, SiluAndMulArgs, VocabUnpad, VocabUnpadArgs, call,
};
use crate::tensor::{DType, Tensor};

/// A token embedding table.
pub struct Embedding {
    table: Tensor,
}

impl Embedding {
    pub fn new(weights: Weights<'_>) -> Result<Self> {
        Ok(Self {
            table: weights.at("weight").tensor(Parallel::None)?,
        })
    }

    /// The element type of the table, which the embeddings take.
    pub fn dtype(&self) -> DType {
        self.table.dtype()
    }

    /// The rows of `ids`, `[tokens, hidden]` in the table's element type.
    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        let mut out = Tensor::temporary(&[ids.len(), self.table.width()], self.table.dtype());

        call::<EmbeddingOp>(EmbeddingArgs {
            ids,
            table: &self.table,
            out: &mut out,
        })?;

        Ok(out)
    }
}

/// A linear map without bias, sharded along the tensor axis as `parallel` states.
pub struct Linear {
    weight: Tensor,
    parallel: Parallel,
}

impl Linear {
    pub fn new(weights: Weights<'_>, parallel: Parallel) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(parallel)?,
            parallel,
        })
    }

    /// The map of `weight`, `[out_features, in_features]` as this rank holds it, read by the
    /// caller: a share of a weight that is not one block of it, such as runs of its rows.
    pub fn from_weight(weight: Tensor, parallel: Parallel) -> Self {
        Self { weight, parallel }
    }

    /// `x · weightᵀ`, `[rows, out_features]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut out = Tensor::temporary(&[x.len(), self.weight.len()], x.dtype());

        call::<Gemm>(GemmArgs {
            x,
            weight: &self.weight,
            out: &mut out,
        })?;

        // A row-parallel layer computed a partial sum over its share of the input features.
        if let Parallel::Row(_) = self.parallel {
            collective::all_reduce(&mut out)?;
        }

        Ok(out)
    }

    /// The rows the weight maps to: its output features on this rank.
    pub fn features(&self) -> usize {
        self.weight.len()
    }
}

/// RMS normalization, alone or fused with the residual addition before it.
pub struct RmsNorm {
    weight: Tensor,
    eps: f32,
    /// Whether the weight is stored zero-centred, so a row is scaled by one plus it.
    centred: bool,
}

impl RmsNorm {
    pub fn new(weights: Weights<'_>, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(Parallel::None)?,
            eps,
            centred: false,
        })
    }

    /// A normalization whose weight the checkpoint stores zero-centred (Gemma's and Qwen3.5's
    /// `RMSNorm`): a row is scaled by one plus the weight.
    pub fn centred(weights: Weights<'_>, eps: f32) -> Result<Self> {
        Ok(Self {
            centred: true,
            ..Self::new(weights, eps)?
        })
    }

    /// The normalized `x`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut out = x.like();

        call::<RmsNormOp>(RmsNormArgs {
            x,
            weight: &self.weight,
            eps: self.eps,
            centred: self.centred,
            out: &mut out,
        })?;

        Ok(out)
    }

    /// Adds `x` into `residual` and returns the normalized sum.
    pub fn add(&self, x: &Tensor, residual: &mut Tensor) -> Result<Tensor> {
        let mut out = x.like();

        call::<AddRmsNorm>(AddRmsNormArgs {
            x,
            residual,
            weight: &self.weight,
            eps: self.eps,
            centred: self.centred,
            out: &mut out,
        })?;

        Ok(out)
    }

    /// The weight, for an operator that normalizes as part of another (`qk_norm_rope`).
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// The variance floor.
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Whether the weight is stored zero-centred.
    pub fn is_centred(&self) -> bool {
        self.centred
    }
}

/// A rotary position embedding: its inverse frequencies, and the factor tables of a batch.
pub struct Rotary {
    inv_freq: Tensor,
}

impl Rotary {
    /// The embedding of `dim` rotated channels of base `theta`.
    pub fn new(theta: f32, dim: usize) -> Result<Self> {
        let mut inv_freq = Tensor::unbound();

        call::<InvFreq>(InvFreqArgs {
            theta,
            dim,
            out: &mut inv_freq,
        })?;

        Ok(Self { inv_freq })
    }

    /// The factor tables `(cos, sin)` of `positions`.
    pub fn forward(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        let pairs = self.inv_freq.len();
        let mut cos = Tensor::temporary(&[positions.len(), pairs], DType::F32);
        let mut sin = Tensor::temporary(&[positions.len(), pairs], DType::F32);

        call::<RotaryOp>(RotaryArgs {
            positions,
            inv_freq: &self.inv_freq,
            cos: &mut cos,
            sin: &mut sin,
        })?;

        Ok((cos, sin))
    }
}

/// The shape of an attention's heads on this rank, and the most keys a row reads.
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    /// Query heads.
    pub heads: usize,
    /// Key and value heads.
    pub kv_heads: usize,
    /// Channels of one head.
    pub head_dim: usize,
    /// The context length the model was built for (`max_position_embeddings`).
    pub max_kv_len: usize,
}

/// Causal self-attention whose keys and values are a request's appended context: separate
/// query, key and value projections, each head's query and key normalized by RMS and rotated
/// in one operator (Qwen3's attention).
pub struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
    heads: Heads,
    scale: f32,
}

impl Attention {
    pub fn new(weights: Weights<'_>, parallel: Parallel, heads: Heads, eps: f32) -> Result<Self> {
        let (split, reduce) = match parallel {
            Parallel::Column(split) | Parallel::Row(split) => {
                (Parallel::Column(split), Parallel::Row(split))
            }
            Parallel::None => (Parallel::None, Parallel::None),
        };

        Ok(Self {
            query: Linear::new(weights.at("q_proj"), split)?,
            key: Linear::new(weights.at("k_proj"), split)?,
            value: Linear::new(weights.at("v_proj"), split)?,
            output: Linear::new(weights.at("o_proj"), reduce)?,
            query_norm: RmsNorm::new(weights.at("q_norm"), eps)?,
            key_norm: RmsNorm::new(weights.at("k_norm"), eps)?,
            heads,
            scale: 1.0 / (heads.head_dim as f32).sqrt(),
        })
    }

    /// Attends the step's tokens `x`, `[tokens, hidden]`, over `context` as its layer `layer`:
    /// the keys and values earlier steps wrote, and the ones this step writes at the tokens'
    /// positions. `rope` is the batch's factor tables.
    pub fn forward(
        &self,
        x: &Tensor,
        rope: (&Tensor, &Tensor),
        context: &mut Context,
        layer: usize,
    ) -> Result<Tensor> {
        let tokens = x.len();
        let Heads {
            heads,
            kv_heads,
            head_dim,
            max_kv_len,
        } = self.heads;

        let mut query = self.query.forward(x)?.reshape(&[tokens, heads, head_dim])?;
        let mut key = self
            .key
            .forward(x)?
            .reshape(&[tokens, kv_heads, head_dim])?;
        let value = self
            .value
            .forward(x)?
            .reshape(&[tokens, kv_heads, head_dim])?;

        call::<QkNormRope>(QkNormRopeArgs {
            query: &mut query,
            key: &mut key,
            query_weight: self.query_norm.weight(),
            key_weight: self.key_norm.weight(),
            cos: rope.0,
            sin: rope.1,
            eps: self.query_norm.eps(),
            centred: self.query_norm.is_centred(),
        })?;

        let (past, present) = context.split();
        let mut attended = query.like();

        call::<PagedAttention>(PagedAttentionArgs {
            query: &query,
            key: &key,
            value: &value,
            past,
            present,
            layer,
            scale: self.scale,
            max_kv_len,
            out: &mut attended,
        })?;
        drop((query, key, value));

        self.output
            .forward(&attended.reshape(&[tokens, heads * head_dim])?)
    }
}

/// The gated feed-forward network: `down(silu(gate(x)) · up(x))`.
pub struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    pub fn new(weights: Weights<'_>, parallel: Parallel) -> Result<Self> {
        let (split, reduce) = match parallel {
            Parallel::Column(split) | Parallel::Row(split) => {
                (Parallel::Column(split), Parallel::Row(split))
            }
            Parallel::None => (Parallel::None, Parallel::None),
        };

        Ok(Self {
            gate: Linear::new(weights.at("gate_proj"), split)?,
            up: Linear::new(weights.at("up_proj"), split)?,
            down: Linear::new(weights.at("down_proj"), reduce)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.gate.forward(x)?;
        let up = self.up.forward(x)?;
        let mut hidden = gate.like();

        call::<SiluAndMul>(SiluAndMulArgs {
            gate: &gate,
            up: &up,
            out: &mut hidden,
        })?;
        drop((gate, up));

        self.down.forward(&hidden)
    }
}

/// The language model head: the logits of hidden rows over the vocabulary, FP32.
pub struct Head {
    projection: Linear,
    vocabulary: usize,
}

impl Head {
    pub fn new(weights: Weights<'_>, vocabulary: usize) -> Result<Self> {
        Ok(Self {
            projection: Linear::new(weights, Parallel::None)?,
            vocabulary,
        })
    }

    /// The logits of the rows `rows` of `hidden`, `[rows, vocabulary]` FP32.
    pub fn forward(&self, hidden: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let mut gathered = Tensor::temporary(&[rows.len(), hidden.width()], hidden.dtype());

        call::<IndexSelect>(IndexSelectArgs {
            x: hidden,
            indices: rows,
            out: &mut gathered,
        })?;

        let projected = self.projection.forward(&gathered)?;
        drop(gathered);
        let mut logits = Tensor::temporary(&[rows.len(), self.vocabulary], DType::F32);

        call::<VocabUnpad>(VocabUnpadArgs {
            projected: &projected,
            vocabulary: self.vocabulary,
            out: &mut logits,
        })?;

        Ok(logits)
    }
}

/// Chooses each row's token from its logits.
pub fn sample(logits: &Tensor, sampling: &Tensor) -> Result<Tensor> {
    let mut tokens = Tensor::temporary(&[logits.len()], DType::U32);

    call::<Sample>(SampleArgs {
        logits,
        sampling,
        tokens: &mut tokens,
    })?;

    Ok(tokens)
}
