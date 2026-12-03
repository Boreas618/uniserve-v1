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

use layers::quantization::Quantization;
use std::ops::Range;

use layers::nn::{Heads, Linear, Partial, RmsNorm, RowLinear, kv_split};
use layers::ops::{
    DEFAULT_SPAN, GatedScatter, GatedScatterArgs, RopeKvStage, RopeKvStageArgs, StagedAttention,
    StagedAttentionArgs,
};
use layers::prelude::*;

/// Where an attention call's tokens sit in the request's keys and values, passed to the
/// rotation's cache write, the staged attention and the gated un-staging: the step's own
/// columns ([`AttentionCoords::step`], every override unbound), or a drafter pass's
/// (`layers::nn::Pass`).
#[derive(Clone, Copy)]
pub struct AttentionCoords<'a> {
    /// `[rows]` U32: the positions each row holds once its tokens are written, or unbound.
    pub lengths: &'a Tensor,
    /// `[rows + 1]` U32: where each row's tokens begin, or unbound.
    pub offsets: &'a Tensor,
    /// `[rows]` U32: the tokens each row writes, or unbound.
    pub queries: &'a Tensor,
    /// `[tokens]` U32: the cache slot each token writes, `u32::MAX` for none, or unbound.
    pub slots: &'a Tensor,
    /// The tokens of a row's span: [`DEFAULT_SPAN`] for the step's own.
    pub span: usize,
}

impl<'a> AttentionCoords<'a> {
    /// The step's own columns, every override `unbound`.
    pub fn step(unbound: &'a Tensor) -> Self {
        Self {
            lengths: unbound,
            offsets: unbound,
            queries: unbound,
            slots: unbound,
            span: DEFAULT_SPAN,
        }
    }
}

/// Causal self-attention over the request's appended keys and values, its heads gated.
pub struct GatedAttention {
    /// Fused `[Q (local_heads) | Gate (local_heads) | K (local_kv_heads) | V (local_kv_heads)]`
    /// input projection with `q_proj`'s interleaved `[q_h | g_h]` pairs de-interleaved at load
    /// time so Q, Gate, K, and V are each contiguous within a token's row (zero `Contiguous`
    /// copy and 1 GEMM instead of 3).
    qkv_gate: Linear,
    output: RowLinear,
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
    /// one head its consecutive ranks share ([`kv_split`]), as vLLM's and SGLang's
    /// attention replicates them.
    ///
    /// # Errors
    ///
    /// A split that does not divide the query heads, or neither divides nor replicates the key
    /// and value heads evenly; weights the checkpoint lacks.
    pub fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        hidden: usize,
        mesh: &DeviceMesh,
        heads: Heads,
        eps: f32,
    ) -> Result<Self> {
        let tensor = mesh.tensor;
        let kv = kv_split(tensor, heads.heads, heads.kv_heads)?;

        let head_dim = heads.head_dim;
        let full_query = heads.heads * head_dim;

        // De-interleave `q_proj` (`[q_0, g_0, q_1, g_1, ...]`) at load time and concatenate
        // `[Q | Gate | K | V]` along axis 0 into a single fused input projection.
        let q_head_range = tensor.range(heads.heads);
        let q_runs: Vec<Range<usize>> = q_head_range
            .clone()
            .map(|h| (h * 2 * head_dim)..(h * 2 * head_dim + head_dim))
            .collect();
        let g_runs: Vec<Range<usize>> = q_head_range
            .map(|h| (h * 2 * head_dim + head_dim)..(h * 2 * head_dim + 2 * head_dim))
            .collect();
        let kv_head_range = kv.range(heads.kv_heads);
        let kv_run = (kv_head_range.start * head_dim)..(kv_head_range.end * head_dim);
        let kv_runs = std::slice::from_ref(&kv_run);
        let qkv_gate = Linear::concat(
            quantization,
            hidden,
            &[
                (weights.at("q_proj"), q_runs.as_slice()),
                (weights.at("q_proj"), g_runs.as_slice()),
                (weights.at("k_proj"), kv_runs),
                (weights.at("v_proj"), kv_runs),
            ],
        )?;

        let heads = heads.split(tensor)?;

        Ok(Self {
            qkv_gate,
            output: RowLinear::new(
                weights.at("o_proj"),
                quantization,
                full_query,
                hidden,
                tensor,
            )?,
            query_norm: RmsNorm::centred(weights.at("q_norm"), heads.head_dim, eps)?,
            key_norm: RmsNorm::centred(weights.at("k_norm"), heads.head_dim, eps)?,
            heads,
            scale: 1.0 / (heads.head_dim as f32).sqrt(),
        })
    }

    /// Attends `x` over `context` up to the `[tokens, heads * head_dim]` gated pre-`o_proj`
    /// activations, allowing callers to fuse `o_proj` with downstream projections.
    pub fn core_forward(
        &self,
        x: &Tensor,
        rope: (&Tensor, &Tensor),
        context: &mut Context,
        layer: usize,
        coords: AttentionCoords<'_>,
    ) -> Result<Tensor> {
        let tokens = x.len();
        let Heads {
            heads,
            kv_heads,
            head_dim,
            max_kv_len,
        } = self.heads;
        let total_heads = 2 * heads + 2 * kv_heads;

        // Single fused GEMM producing `[tokens, (2*heads + 2*kv_heads) * head_dim]`:
        // slice zero-copy strided views for Q, Gate, K, and V.
        let projected = self.qkv_gate.forward(x)?;
        let heads_view = projected.reshape(&[tokens, total_heads, head_dim])?;
        let query = heads_view.narrow(1, 0, heads)?;
        let gate = projected.narrow(1, heads * head_dim, heads * head_dim)?;
        let key = heads_view.narrow(1, 2 * heads, kv_heads)?;
        let value = heads_view.narrow(1, 2 * heads + kv_heads, kv_heads)?;

        let (past, present) = context.split();

        // Fused Q/K RMSNorm + RoPE + paged KV cache write + verification query staging.
        let mut staged_q = Tensor::temporary(&[tokens, heads, head_dim], query.dtype());
        call::<RopeKvStage>(RopeKvStageArgs {
            query: &query,
            key: &key,
            value: &value,
            query_weight: self.query_norm.weight(),
            key_weight: self.key_norm.weight(),
            cos: rope.0,
            sin: rope.1,
            eps: self.query_norm.eps(),
            centred: self.query_norm.is_centred(),
            interleaved: false,
            past,
            present,
            layer,
            lengths: coords.lengths,
            offsets: coords.offsets,
            queries: coords.queries,
            slots: coords.slots,
            span: coords.span,
            out: Some(&mut staged_q),
        })?;
        drop((query, key, value, heads_view));

        let mut attended = staged_q.like();
        call::<StagedAttention>(StagedAttentionArgs {
            query: &staged_q,
            past,
            present,
            layer,
            scale: self.scale,
            max_kv_len,
            out: &mut attended,
            lengths: coords.lengths,
            offsets: coords.offsets,
            queries: coords.queries,
            slots: coords.slots,
            span: coords.span,
            window: 0,
            unstage: false,
        })?;
        drop(staged_q);

        // Fused verification output un-staging + sigmoid head gating, rounded once.
        let mut gated = Tensor::temporary(&[tokens, heads * head_dim], attended.dtype());
        call::<GatedScatter>(GatedScatterArgs {
            attended: &attended,
            gate: &gate,
            past,
            present,
            layer,
            queries: coords.queries,
            span: coords.span,
            out: &mut gated,
        })?;
        drop((attended, gate, projected));

        Ok(gated)
    }

    /// The dense `[hidden, local_q_width]` output projection weight, when dense.
    pub fn output_weight(&self) -> Option<&Tensor> {
        self.output.dense_weight()
    }

    /// Attends the tokens `x`, `[tokens, hidden]`, over `context` as its layer `layer`: the keys
    /// and values earlier steps wrote, and the ones this call writes at the places `coords`
    /// state. `rope` is the call's factor tables, which turn the leading channels of each head
    /// they span.
    pub fn forward(
        &self,
        x: &Tensor,
        rope: (&Tensor, &Tensor),
        context: &mut Context,
        layer: usize,
        coords: AttentionCoords<'_>,
    ) -> Result<Partial> {
        let gated = self.core_forward(x, rope, context, layer, coords)?;
        self.output.forward(&gated)
    }
}
