//! Gated delta network with explicit weight shape declarations.

use std::ops::Range;

use hlse::checkpoint::Weights;
use hlse::context::{AxisRange, Context};
use hlse::kernel::call;
use hlse::mesh::{DeviceMesh, Parallel, Split};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};
use serde::{Deserialize, Deserializer};

use super::linear::{Linear, Partial, RowLinear};
use crate::ops::{GatedDelta, GatedDeltaArgs, MATRICES, WINDOW, axes};
use crate::quantization::Quantization;

/// What a hybrid decoder layer mixes its tokens with (`layer_types`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    /// A gated delta network over the request's overwritten state.
    LinearAttention,
    /// Full or indexed attention over the request's appended keys and values.
    FullAttention,
}

impl LayerType {
    /// Checks that `layer_types` declares one entry for each of `num_layers` layers.
    pub fn validate(layer_types: &[Self], num_layers: usize) -> Result<()> {
        if layer_types.len() != num_layers {
            return Err(Error::new(format!(
                "{} layer types for {num_layers} layers",
                layer_types.len()
            )));
        }
        Ok(())
    }

    /// Number of layers of `self` kind in `layer_types`.
    #[must_use]
    pub fn count(self, layer_types: &[Self]) -> usize {
        layer_types.iter().filter(|kind| **kind == self).count()
    }

    /// Each layer in `range`'s `(index, kind, ordinal)`, where `ordinal` counts earlier layers
    /// of the same kind within `range`.
    #[must_use]
    pub fn indexed(layer_types: &[Self], range: Range<usize>) -> Vec<(usize, Self, usize)> {
        let mut ordinals = [0usize; 2];
        layer_types[range.clone()]
            .iter()
            .zip(range)
            .map(|(&kind, index)| {
                let ordinal = ordinals[kind as usize];
                ordinals[kind as usize] += 1;
                (index, kind, ordinal)
            })
            .collect()
    }
}

/// Hugging Face checkpoint fields for gated delta linear-attention layers, normalized into
/// [`GatedDeltaConfig`] once at model open time.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct LinearAttentionConfig {
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    /// Optional output gate mode (`"sigmoid"` or `"silu"`; SiLU when omitted).
    #[serde(default)]
    pub output_gate_type: Option<String>,
    /// Optional state matrix dtype (`mamba_ssm_dtype`, e.g. `"float32"`).
    #[serde(default, deserialize_with = "state_dtype")]
    pub mamba_ssm_dtype: Option<DType>,
}

impl LinearAttentionConfig {
    /// Resolves the numerical [`GatedDeltaConfig`] over activations of `activations`.
    #[must_use]
    pub fn gated_delta(&self, eps: f32, axes: usize, activations: DType) -> GatedDeltaConfig {
        GatedDeltaConfig {
            key_heads: self.linear_num_key_heads,
            key_dim: self.linear_key_head_dim,
            value_heads: self.linear_num_value_heads,
            value_dim: self.linear_value_head_dim,
            width: self.linear_conv_kernel_dim,
            eps,
            sigmoid_gate: self.output_gate_type.as_deref() == Some("sigmoid"),
            axes,
            state: self.mamba_ssm_dtype.unwrap_or(activations),
        }
    }
}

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
    /// The element type the context keeps the rule's state matrices in. The rule accumulates in
    /// FP32 registers either way; a 16-bit type rounds the state between steps (and between the
    /// tokens of a verification, so it matches single-token decoding), F32 keeps it whole.
    pub state: DType,
}

/// Reads a checkpoint configuration's `mamba_ssm_dtype`: the element type the checkpoint keeps
/// its gated delta rules' state matrices in, by its PyTorch name (`float32`, `bfloat16` or
/// `float16`). A model whose checkpoint states none keeps them in its activations' type, as vLLM
/// does for such a checkpoint (its `mamba_ssm_cache_dtype` `auto`).
///
/// For `#[serde(default, deserialize_with = "layers::nn::state_dtype")]` on an
/// `Option<DType>` field; any other name is refused when the configuration is read.
pub fn state_dtype<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<DType>, D::Error> {
    let Some(name) = Option::<String>::deserialize(deserializer)? else {
        return Ok(None);
    };
    match name.as_str() {
        "float32" => Ok(Some(DType::F32)),
        "bfloat16" => Ok(Some(DType::Bf16)),
        "float16" => Ok(Some(DType::F16)),
        other => Err(serde::de::Error::custom(format!(
            "`mamba_ssm_dtype` {other:?}: float32, bfloat16 or float16 expected"
        ))),
    }
}

impl GatedDeltaConfig {
    pub fn channels(&self, parts: usize) -> usize {
        (2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim) / parts
    }

    /// The convolution channels a rank of the tensor split `tensor` holds, in the order its
    /// input projection concatenates them: its slices of the query, the key and the value
    /// channels, each the rank's heads' channels of the model's.
    pub fn channel_slices(&self, tensor: Split) -> [AxisRange; 3] {
        let (keys, values) = (
            self.key_heads * self.key_dim,
            self.value_heads * self.value_dim,
        );
        [
            AxisRange::of(tensor, keys),
            AxisRange::of(tensor, keys),
            AxisRange::of(tensor, values),
        ]
    }

    /// The overwritten context of `layers` such networks of a rank of the tensor split
    /// `tensor`: each layer keeps a request's convolution window, the last `width − 1` inputs of
    /// its channels in the activations' type `dtype`, and its rule's state matrices in
    /// [`Self::state`], in the order [`Self::axes`] states. The window is split over the group
    /// by its channels ([`Self::channel_slices`]), the matrices by their value heads, as the rank
    /// computes them.
    pub fn context(&self, layers: usize, tensor: Split, dtype: DType) -> Context {
        let parts = tensor.parts.max(1) as usize;
        let heads = AxisRange::of(tensor, self.value_heads);
        let matrices = if self.axes == axes::VALUE_KEY {
            [heads.count, self.value_dim, self.key_dim]
        } else {
            [heads.count, self.key_dim, self.value_dim]
        };

        Context::overwrite(
            layers,
            &[
                (WINDOW, dtype, &[self.width - 1, self.channels(parts)]),
                (MATRICES, self.state, &matrices),
            ],
        )
        .shard(WINDOW, 1, &self.channel_slices(tensor))
        .shard(MATRICES, 0, &[heads])
    }
}

/// A gated delta network on one rank.
pub struct GatedDeltaNet {
    /// Fused `[in_proj_qkv | in_proj_z | in_proj_b | in_proj_a]` projection: one GEMM per
    /// layer in place of four.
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

        // The rank's query, key and value channels, as its context declares them: each slice's
        // rows of the fused projection, which lays the three out one after another.
        let slices = config.channel_slices(mesh.tensor);
        let firsts = [0, key_width, 2 * key_width];
        let runs: [Range<usize>; 3] = std::array::from_fn(|index| {
            let (first, slice) = (firsts[index], slices[index]);
            first + slice.start..first + slice.start + slice.count
        });
        let own_value = slices[2].count;
        let z_run = slices[2].start..slices[2].start + own_value;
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
        let flat = self.core_forward(x, context, layer)?;
        self.out_proj.forward(&flat)
    }

    /// Runs the gated delta recurrence up to its flattened `[tokens, value_heads * value_dim]`
    /// pre-`out_proj` activations, allowing callers to fuse `out_proj` with downstream projections.
    pub fn core_forward(&self, x: &Tensor, context: &mut Context, layer: usize) -> Result<Tensor> {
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
        let mut normed = Tensor::temporary(&[tokens, value_heads, value_dim], fused.dtype());
        call::<GatedDelta>(GatedDeltaArgs {
            qkv: &qkv,
            conv_weight: &self.conv1d,
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            a: &a,
            b: &b,
            a_log: &self.a_log,
            dt_bias: &self.dt_bias,
            gate: &z,
            norm_weight: &self.norm,
            eps: self.config.eps,
            sigmoid_gate: self.config.sigmoid_gate,
            axes: self.config.axes,
            past,
            present,
            layer,
            out: &mut normed,
        })?;
        drop((qkv, a, b, z, fused));

        normed.reshape(&[tokens, value_heads * value_dim])
    }

    /// The dense `[hidden, local_value_width]` output projection weight, when dense.
    pub fn out_proj_weight(&self) -> Option<&Tensor> {
        self.out_proj.dense_weight()
    }
}

#[cfg(test)]
mod tests {
    use hlse::tensor::DType;

    use super::{LayerType, LinearAttentionConfig};

    #[test]
    fn linear_attention_config_resolves_defaults_and_rejects_unknown_state_dtype() {
        let minimal: LinearAttentionConfig = serde_json::from_value(serde_json::json!({
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4
        }))
        .unwrap();
        let gd = minimal.gated_delta(1e-6, 0, DType::Bf16);
        assert!(!gd.sigmoid_gate);
        assert_eq!(gd.state, DType::Bf16);

        let explicit: LinearAttentionConfig = serde_json::from_value(serde_json::json!({
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "mamba_ssm_dtype": "float32"
        }))
        .unwrap();
        let gd = explicit.gated_delta(1e-6, 1, DType::Bf16);
        assert!(gd.sigmoid_gate);
        assert_eq!(gd.state, DType::F32);

        let bad = serde_json::from_value::<LinearAttentionConfig>(serde_json::json!({
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "mamba_ssm_dtype": "float8_e4m3fn"
        }));
        assert!(bad.is_err());
    }

    #[test]
    fn hybrid_layer_types_validate_count_and_assign_ordinals() {
        let types = [
            LayerType::LinearAttention,
            LayerType::LinearAttention,
            LayerType::FullAttention,
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ];
        LayerType::validate(&types, 5).unwrap();
        assert!(LayerType::validate(&types, 4).is_err());
        assert_eq!(LayerType::LinearAttention.count(&types), 3);
        assert_eq!(LayerType::FullAttention.count(&types), 2);
        assert_eq!(
            LayerType::indexed(&types, 1..5),
            vec![
                (1, LayerType::LinearAttention, 0),
                (2, LayerType::FullAttention, 0),
                (3, LayerType::LinearAttention, 1),
                (4, LayerType::FullAttention, 1),
            ]
        );
    }
}
