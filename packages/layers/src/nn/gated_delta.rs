//! Gated delta network with explicit weight shape declarations.

use std::ops::Range;

use uniserve::checkpoint::Weights;
use uniserve::context::Context;
use uniserve::kernel::call;
use uniserve::mesh::{DeviceMesh, Parallel};
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result};

use super::layers::{Linear, Partial, RowLinear};
use crate::quantization::Quantization;
use crate::ops::{
    CausalConv1d, CausalConv1dArgs, GatedDeltaRule, GatedDeltaRuleArgs, GatedRmsNorm,
    GatedRmsNormArgs, MATRICES, WINDOW, axes,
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

    /// The overwritten context of `layers` such networks of a rank with `parts` tensor parts:
    /// each layer keeps a request's convolution window, the last `width − 1` inputs of its
    /// channels in `dtype`, and its rule's state matrices in F32, in the order [`Self::axes`]
    /// states.
    pub fn context(&self, layers: usize, parts: usize, dtype: DType) -> Context {
        let heads = self.value_heads / parts;
        let matrices = if self.axes == axes::VALUE_KEY {
            [heads, self.value_dim, self.key_dim]
        } else {
            [heads, self.key_dim, self.value_dim]
        };

        Context::overwrite(
            layers,
            &[
                (WINDOW, dtype, &[self.width - 1, self.channels(parts)]),
                (MATRICES, DType::F32, &matrices),
            ],
        )
    }
}

/// A gated delta network on one rank.
pub struct GatedDeltaNet {
    /// Fused `[in_proj_qkv | in_proj_z | in_proj_b | in_proj_a]` projection: collapses 4 GEMMs
    /// into 1 per linear-attention layer (-90 GEMMs/step on Qwen3.6).
    in_proj: Linear,
    channels: usize,
    value_width: usize,
    conv1d: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    norm: Tensor,
    out_proj: RowLinear,
    config: GatedDeltaConfig,
    heads: (usize, usize),
}

impl GatedDeltaNet {
    /// Loads a gated delta network over `hidden` features at `weights` for `mesh`.
    pub fn new(
        config: GatedDeltaConfig,
        weights: Weights<'_>,
        quantization: &Quantization,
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
        let z_run = rank * own_value..(rank + 1) * own_value;
        let heads = mesh.tensor.range(value_heads);
        let own_v_heads = heads.len();

        let whole = parts == 1;

        let full_qkv_run = 0..full_channels;
        let qkv_rows: &[Range<usize>] = match whole {
            true => std::slice::from_ref(&full_qkv_run),
            false => runs.as_slice(),
        };
        let in_proj = Linear::concat(
            quantization,
            hidden,
            &[
                (weights.at("in_proj_qkv"), qkv_rows),
                (weights.at("in_proj_z"), std::slice::from_ref(&z_run)),
                (weights.at("in_proj_b"), std::slice::from_ref(&heads)),
                (weights.at("in_proj_a"), std::slice::from_ref(&heads)),
            ],
        )?;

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
            in_proj,
            channels,
            value_width: own_value,
            conv1d,
            // The rule's kernels read the log decay rates and the time-step biases in the
            // activations' element type and widen them to F32 as they compute.
            a_log: per_head("A_log", weights.dtype())?,
            dt_bias: per_head("dt_bias", weights.dtype())?,
            norm: weights
                .at("norm")
                .at("weight")
                .tensor(&[config.value_dim], Parallel::None)?,
            out_proj: RowLinear::new(
                weights.at("out_proj"),
                quantization,
                value_width,
                hidden,
                mesh.tensor,
            )?,
            heads: (key_heads / parts, own_v_heads),
            config,
        })
    }

    /// The layer's output over `x`: this rank's addend of the output projection's sum over the
    /// tensor axis.
    pub fn forward(&self, x: &Tensor, context: &mut Context, layer: usize) -> Result<Partial> {
        let tokens = x.len();
        let (key_heads, value_heads) = self.heads;
        let (key_dim, value_dim) = (self.config.key_dim, self.config.value_dim);

        let fused = self.in_proj.forward(x)?;
        let qkv = fused.narrow(1, 0, self.channels)?;
        let z = fused.narrow(1, self.channels, self.value_width)?;
        let b = fused.narrow(1, self.channels + self.value_width, value_heads)?;
        let a = fused.narrow(
            1,
            self.channels + self.value_width + value_heads,
            value_heads,
        )?;

        let (past, present) = context.split();
        let mut mixed = Tensor::temporary(&[tokens, self.channels], fused.dtype());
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

        let mut normed = Tensor::temporary(&[tokens, value_heads, value_dim], core.dtype());
        call::<GatedRmsNorm>(GatedRmsNormArgs {
            x: &core,
            gate: &z,
            weight: &self.norm,
            eps: self.config.eps,
            sigmoid: self.config.sigmoid_gate,
            out: &mut normed,
        })?;
        drop((core, z, fused));

        self.out_proj
            .forward(&normed.reshape(&[tokens, value_heads * value_dim])?)
    }
}

fn heads_of(x: &Tensor, first: usize, heads: usize, dim: usize) -> Result<Tensor> {
    let (tokens, width) = (x.len(), x.width());

    x.reshape(&[tokens, width / dim, dim])?
        .narrow(1, first / dim, heads)
}
