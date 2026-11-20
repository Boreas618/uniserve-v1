//! Gated delta network with explicit weight shape declarations.

use std::ops::Range;

use uniserve::checkpoint::Weights;
use uniserve::context::Context;
use uniserve::kernel::call;
use uniserve::mesh::{DeviceMesh, Parallel};
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result};

use super::layers::Linear;
use crate::ops::{
    CausalConv1d, CausalConv1dArgs, GatedDeltaRule, GatedDeltaRuleArgs, GatedRmsNorm,
    GatedRmsNormArgs,
};

/// Shape and numerics of a gated delta network.
#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaConfig {
    pub key_heads: usize,
    pub key_dim: usize,
    pub value_heads: usize,
    pub value_dim: usize,
    pub width: usize,
    pub eps: f32,
    pub sigmoid_gate: bool,
    pub axes: usize,
}

impl GatedDeltaConfig {
    pub fn channels(&self, parts: usize) -> usize {
        (2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim) / parts
    }

    pub fn layer_bytes(&self, parts: usize, element: usize) -> usize {
        let window = (self.width - 1) * self.channels(parts) * element;
        let matrices = self.value_heads / parts * self.key_dim * self.value_dim * 4;

        window + matrices
    }
}

/// A gated delta network on one rank.
pub struct GatedDeltaNet {
    in_proj_qkv: Linear,
    in_proj_z: Linear,
    in_proj_b: Linear,
    in_proj_a: Linear,
    conv1d: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    norm: Tensor,
    out_proj: Linear,
    config: GatedDeltaConfig,
    heads: (usize, usize),
}

impl GatedDeltaNet {
    /// Loads a gated delta network over `hidden` features at `weights` for `mesh`.
    pub fn new(
        config: GatedDeltaConfig,
        weights: Weights<'_>,
        hidden: usize,
        mesh: &DeviceMesh,
    ) -> Result<Self> {
        let parts = mesh.tensor.parts as usize;
        let (key_heads, value_heads) = (config.key_heads, config.value_heads);
        if key_heads % parts != 0 || value_heads % key_heads != 0 {
            return Err(Error::new(format!(
                "{key_heads} key heads and {value_heads} value heads over {parts} ranks"
            )));
        }
        let (key_width, value_width) = (key_heads * config.key_dim, value_heads * config.value_dim);
        let full_channels = 2 * key_width + value_width;
        let channels = config.channels(parts);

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
            true => Linear::new(weights.at("in_proj_qkv"), hidden, full_channels, Parallel::None)?,
            false => Linear::from_weight(
                weights
                    .at("in_proj_qkv")
                    .at("weight")
                    .select(&[channels, hidden], &[(0, &runs)])?,
                Parallel::None,
            ),
        };

        let conv1d = match whole {
            true => weights
                .at("conv1d")
                .at("weight")
                .tensor(&[full_channels, 1, config.width], Parallel::None)?,
            false => weights
                .at("conv1d")
                .at("weight")
                .select(&[channels, 1, config.width], &[(0, &runs)])?,
        }
        .reshape(&[channels, config.width])?;

        let per_head = |name: &str, dtype: DType| -> Result<Tensor> {
            let slot = weights.at(name).with_dtype(dtype);
            match whole {
                true => slot.tensor(&[value_heads], Parallel::None),
                false => slot.select(&[heads.len()], &[(0, std::slice::from_ref(&heads))]),
            }
        };

        Ok(Self {
            in_proj_qkv,
            in_proj_z: Linear::new(weights.at("in_proj_z"), hidden, value_width, split)?,
            in_proj_b: Linear::new(weights.at("in_proj_b"), hidden, value_heads, split)?,
            in_proj_a: Linear::new(weights.at("in_proj_a"), hidden, value_heads, split)?,
            conv1d,
            a_log: per_head("A_log", DType::F32)?,
            dt_bias: per_head("dt_bias", weights.dtype())?,
            norm: weights
                .at("norm")
                .at("weight")
                .tensor(&[config.value_dim], Parallel::None)?,
            out_proj: Linear::new(weights.at("out_proj"), value_width, hidden, reduce)?,
            heads: (key_heads / parts, value_heads / parts),
            config,
        })
    }

    pub fn forward(&self, x: &Tensor, context: &mut Context, layer: usize) -> Result<Tensor> {
        let tokens = x.len();
        let (key_heads, value_heads) = self.heads;
        let (key_dim, value_dim) = (self.config.key_dim, self.config.value_dim);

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
            dilation: 1,
            past,
            present,
            layer,
            out: &mut mixed,
        })?;
        drop(qkv);

        let key_width = key_heads * key_dim;
        let query = heads_of(&mixed, 0, key_heads, key_dim)?;
        let key = heads_of(&mixed, key_width, key_heads, key_dim)?;
        let value = heads_of(&mixed, 2 * key_width, value_heads, value_dim)?;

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
            axes: self.config.axes,
            past,
            present,
            layer,
            out: &mut core,
        })?;
        drop((query, key, value, mixed, a, b));

        let heads = [tokens * value_heads, value_dim];
        let mut normed = Tensor::temporary(&heads, core.dtype());
        call::<GatedRmsNorm>(GatedRmsNormArgs {
            x: &core.reshape(&heads)?,
            gate: &z.reshape(&heads)?,
            weight: &self.norm,
            eps: self.config.eps,
            sigmoid: self.config.sigmoid_gate,
            out: &mut normed,
        })?;
        drop((core, z));

        self.out_proj
            .forward(&normed.reshape(&[tokens, value_heads * value_dim])?)
    }
}

fn heads_of(x: &Tensor, first: usize, heads: usize, dim: usize) -> Result<Tensor> {
    let (tokens, width) = (x.len(), x.width());

    x.reshape(&[tokens, width / dim, dim])?
        .narrow(1, first / dim, heads)
}
