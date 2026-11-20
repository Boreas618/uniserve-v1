//! Gated attention (Qwen3-Next's and Qwen3.5's `attn_output_gate`): each query head is
//! projected with a gate of the head's width beside it, the attended heads are scaled by the
//! sigmoid of their gates before the output projection.
//!
//! ```text
//! [q_h | g_h] = q_proj(x)_h;   k, v = k_proj(x), v_proj(x)
//! q, k        = qk_norm_rope(q, k)       zero-centred q/k RMS norms fused into the rotation
//! o_h         = attention(q, k, v)_h · sigmoid(g_h)
//! out         = o_proj(o)
//! ```

use layers::nn::{Heads, Linear, RmsNorm};
use layers::ops::{
    ActAndMul, ActAndMulArgs, Contiguous, ContiguousArgs, PagedAttention, PagedAttentionArgs,
    QkNormRope, QkNormRopeArgs, activation,
};
use layers::prelude::*;

/// Causal self-attention over the request's appended keys and values, its heads gated.
pub struct GatedAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
    heads: Heads,
    scale: f32,
}

impl GatedAttention {
    /// The attention at `weights` (`<layer>.self_attn`) of the model's `heads`, split along the
    /// tensor axis of `mesh`: each rank projects its block of the query heads with their gates
    /// and the key and value heads they read, and the output projection sums the ranks' heads.
    /// A rank's key and value heads are its block of them, or, when the split exceeds them, the
    /// one head its consecutive ranks share ([`Split::over`]), as vLLM's and SGLang's attention
    /// replicates them.
    ///
    /// # Errors
    ///
    /// A split that does not divide the query heads, or neither divides nor replicates the key
    /// and value heads evenly; weights the checkpoint lacks.
    pub fn new(
        weights: Weights<'_>,
        hidden: usize,
        mesh: &DeviceMesh,
        heads: Heads,
        eps: f32,
    ) -> Result<Self> {
        let tensor = mesh.tensor;
        let parts = tensor.parts.max(1) as usize;
        if !heads.heads.is_multiple_of(parts) {
            return Err(Error::new(format!(
                "a tensor split of {parts} does not divide {} query heads",
                heads.heads
            )));
        }
        let kv = tensor.over(heads.kv_heads)?;

        let column = |split: Split| match split.parts {
            1 => Parallel::None,
            _ => Parallel::Column(split),
        };
        let reduce = match parts {
            1 => Parallel::None,
            _ => Parallel::Row(tensor),
        };
        let full_query = heads.heads * heads.head_dim;
        let full_kv = heads.kv_heads * heads.head_dim;
        let heads = Heads {
            heads: heads.heads / parts,
            kv_heads: heads.kv_heads / kv.parts as usize,
            ..heads
        };

        Ok(Self {
            query: Linear::new(weights.at("q_proj"), hidden, 2 * full_query, column(tensor))?,
            key: Linear::new(weights.at("k_proj"), hidden, full_kv, column(kv))?,
            value: Linear::new(weights.at("v_proj"), hidden, full_kv, column(kv))?,
            output: Linear::new(weights.at("o_proj"), full_query, hidden, reduce)?,
            query_norm: RmsNorm::centred(weights.at("q_norm"), heads.head_dim, eps)?,
            key_norm: RmsNorm::centred(weights.at("k_norm"), heads.head_dim, eps)?,
            heads,
            scale: 1.0 / (heads.head_dim as f32).sqrt(),
        })
    }

    /// Attends the step's tokens `x`, `[tokens, hidden]`, over `context` as its layer `layer`:
    /// the keys and values earlier steps wrote, and the ones this step writes at the tokens'
    /// positions. `rope` is the batch's factor tables, which turn the leading channels of each
    /// head they span.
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

        let projected = self.query.forward(x)?;
        let mut key = self
            .key
            .forward(x)?
            .reshape(&[tokens, kv_heads, head_dim])?;
        let value = self
            .value
            .forward(x)?
            .reshape(&[tokens, kv_heads, head_dim])?;

        // A head's query and gate sit side by side in its row: the queries are packed for the
        // normalization and rotation, and the gates are read where the projection wrote them.
        let pairs = projected.reshape(&[tokens * heads, 2 * head_dim])?;
        let mut packed = Tensor::unbound();
        call::<Contiguous>(ContiguousArgs {
            x: &pairs.narrow(1, 0, head_dim)?,
            out: &mut packed,
        })?;
        let mut query = packed.reshape(&[tokens, heads, head_dim])?;
        let gate = pairs.narrow(1, head_dim, head_dim)?;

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

        // Each attended head scaled by the sigmoid of its own gate, rounded once.
        let mut gated = Tensor::unbound();
        call::<ActAndMul>(ActAndMulArgs {
            gate: &gate,
            value: &attended.reshape(&[tokens * heads, head_dim])?,
            activation: activation::SIGMOID,
            stepwise: 0,
            out: &mut gated,
        })?;
        drop((attended, gate, pairs, projected));

        self.output
            .forward(&gated.reshape(&[tokens, heads * head_dim])?)
    }
}
