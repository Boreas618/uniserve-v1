//! The gated delta network: a linear-attention token mixer over the request's overwritten
//! context (Hugging Face's `Qwen3_5MoeGatedDeltaNet`).
//!
//! ```text
//! qkv = in_proj_qkv(x)                         [q | k | v]: key heads, key heads, value heads
//! qkv = causal_conv1d(qkv)                     depthwise, SiLU, from the context's last inputs
//! o   = gated_delta_rule(q, k, v, a = in_proj_a(x), b = in_proj_b(x))   from its matrices
//! o   = rms_norm(o) · weight · silu(in_proj_z(x))                       per value head
//! out = out_proj(o)
//! ```
//!
//! Over a tensor-parallel group a rank holds a contiguous run of the key heads and the value
//! heads they serve: three runs of the rows of `in_proj_qkv` and of the convolution's
//! channels, its rows of `in_proj_z`, `in_proj_b`, `in_proj_a`, its entries of `A_log` and
//! `dt_bias`, and its columns of `out_proj`, whose partial products the group sums.

use std::ops::Range;

use uniserve::nn::Linear;
use uniserve::ops::{
    CausalConv1d, CausalConv1dArgs, GatedDeltaRule, GatedDeltaRuleArgs, GatedRmsNorm,
    GatedRmsNormArgs,
};
use uniserve::prelude::*;

use crate::config::TextConfig;

/// A gated delta network on one rank.
pub struct GatedDeltaNet {
    in_proj_qkv: Linear,
    in_proj_z: Linear,
    in_proj_b: Linear,
    in_proj_a: Linear,
    /// `[channels, width]`: each channel's taps, the oldest input's first.
    conv1d: Tensor,
    /// `[value_heads]`: each head's log decay rate.
    a_log: Tensor,
    /// `[value_heads]`: each head's time-step bias.
    dt_bias: Tensor,
    /// `[value_dim]`: the gated output norm's weight.
    norm: Tensor,
    eps: f32,
    out_proj: Linear,
    /// This rank's heads: `(key_heads, key_dim, value_heads, value_dim)`.
    heads: (usize, usize, usize, usize),
}

impl GatedDeltaNet {
    /// The network at `weights` (`<layer>.linear_attn`), at the rank `mesh` places.
    pub fn new(config: &TextConfig, weights: Weights<'_>, mesh: &DeviceMesh) -> Result<Self> {
        let parts = mesh.tensor.parts as usize;
        let (key_heads, key_dim) = (config.linear_num_key_heads, config.linear_key_head_dim);
        let (value_heads, value_dim) =
            (config.linear_num_value_heads, config.linear_value_head_dim);
        if key_heads % parts != 0 || value_heads % key_heads != 0 {
            return Err(Error::new(format!(
                "{key_heads} key heads and {value_heads} value heads over {parts} ranks"
            )));
        }
        let (key_width, value_width) = (key_heads * key_dim, value_heads * value_dim);
        let width = config.linear_conv_kernel_dim;
        let channels = config.conv_channels(parts);

        // The rank's runs of the `[q | k | v]` rows, and of the per-head entries.
        let rank = mesh.tensor.index as usize;
        let (own_key, own_value) = (key_width / parts, value_width / parts);
        let runs: [Range<usize>; 3] = [
            rank * own_key..(rank + 1) * own_key,
            key_width + rank * own_key..key_width + (rank + 1) * own_key,
            2 * key_width + rank * own_value..2 * key_width + (rank + 1) * own_value,
        ];
        let heads = mesh.tensor.range(value_heads);

        let (split, reduce) = match parts {
            1 => (Parallel::None, Parallel::None),
            _ => (Parallel::Column(mesh.tensor), Parallel::Row(mesh.tensor)),
        };
        let whole = parts == 1;

        let in_proj_qkv = match whole {
            true => Linear::new(weights.at("in_proj_qkv"), Parallel::None)?,
            false => Linear::from_weight(
                weights
                    .at("in_proj_qkv")
                    .at("weight")
                    .select(&[(0, &runs)])?,
                Parallel::None,
            ),
        };

        // PyTorch's depthwise `Conv1d` stores one input channel per group: `[channels, 1,
        // width]`, whose taps are its rows.
        let conv1d = match whole {
            true => weights.at("conv1d").at("weight").tensor(Parallel::None)?,
            false => weights.at("conv1d").at("weight").select(&[(0, &runs)])?,
        }
        .reshape(&[channels, width])?;
        let per_head = |name: &str| -> Result<Tensor> {
            match whole {
                true => weights.at(name).tensor(Parallel::None),
                false => weights
                    .at(name)
                    .select(&[(0, std::slice::from_ref(&heads))]),
            }
        };

        Ok(Self {
            in_proj_qkv,
            in_proj_z: Linear::new(weights.at("in_proj_z"), split)?,
            in_proj_b: Linear::new(weights.at("in_proj_b"), split)?,
            in_proj_a: Linear::new(weights.at("in_proj_a"), split)?,
            conv1d,
            a_log: per_head("A_log")?,
            dt_bias: per_head("dt_bias")?,
            norm: weights.at("norm").at("weight").tensor(Parallel::None)?,
            eps: config.rms_norm_eps,
            out_proj: Linear::new(weights.at("out_proj"), reduce)?,
            heads: (key_heads / parts, key_dim, value_heads / parts, value_dim),
        })
    }

    /// `x`, `[tokens, hidden]`, mixed through the network over layer `layer` of `context`,
    /// whose state each request's tokens read and advance in place.
    pub fn forward(&self, x: &Tensor, context: &mut Context, layer: usize) -> Result<Tensor> {
        let tokens = x.len();
        let (key_heads, key_dim, value_heads, value_dim) = self.heads;

        let qkv = self.in_proj_qkv.forward(x)?;
        let z = self.in_proj_z.forward(x)?;
        let b = self.in_proj_b.forward(x)?;
        let a = self.in_proj_a.forward(x)?;

        let (past, present) = context.split();
        let mut mixed = qkv.like();
        call::<CausalConv1d>(CausalConv1dArgs {
            x: &qkv,
            weight: &self.conv1d,
            silu: true,
            past,
            present,
            layer,
            out: &mut mixed,
        })?;
        drop(qkv);

        // The convolved row is [q | k | v]: three runs of heads of one row, each a view.
        let key_width = key_heads * key_dim;
        let query = heads_of_rows(&mixed, 0, key_heads, key_dim)?;
        let key = heads_of_rows(&mixed, key_width, key_heads, key_dim)?;
        let value = heads_of_rows(&mixed, 2 * key_width, value_heads, value_dim)?;

        let (past, present) = context.split();
        let mut core = Tensor::temporary(&[tokens, value_heads, value_dim], query.dtype());
        call::<GatedDeltaRule>(GatedDeltaRuleArgs {
            query: &query,
            key: &key,
            value: &value,
            a: &a,
            b: &b,
            a_log: &self.a_log,
            dt_bias: &self.dt_bias,
            past,
            present,
            layer,
            out: &mut core,
        })?;
        drop((query, key, value, mixed, a, b));

        // The output norm runs per value head, gated by the same head's slice of `z`.
        let rows = [tokens * value_heads, value_dim];
        let mut normed = Tensor::temporary(&rows, core.dtype());
        call::<GatedRmsNorm>(GatedRmsNormArgs {
            x: &core.reshape(&rows)?,
            gate: &z.reshape(&rows)?,
            weight: &self.norm,
            eps: self.eps,
            sigmoid: false,
            out: &mut normed,
        })?;
        drop((core, z));

        self.out_proj
            .forward(&normed.reshape(&[tokens, value_heads * value_dim])?)
    }
}

/// The `heads` heads of `dim` elements that start at column `first` of each row of `rows`,
/// `[tokens, width]`, as a view: `[tokens, heads, dim]`, its rows one row of `rows` apart.
fn heads_of_rows(rows: &Tensor, first: usize, heads: usize, dim: usize) -> Result<Tensor> {
    let (tokens, width) = (rows.len(), rows.width());

    rows.reshape(&[tokens, width / dim, dim])?
        .narrow(1, first / dim, heads)
}
