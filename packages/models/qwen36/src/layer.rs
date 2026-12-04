//! A Qwen3.6 decoder layer: a token mixer (gated attention or a gated delta network) and the
//! routed feed-forward block, each after a zero-centred RMS norm that adds the previous output
//! into the residual stream. The decoder stack and the multi-token-prediction drafter compose
//! the same layer.

use layers::nn::{GatedDeltaNet, Heads, Partial, RmsNorm, SparseMoe};
use layers::prelude::*;
use layers::quantization::Quantization;

use crate::attention::{AttentionCoords, GatedAttention};
use crate::config::{LayerType, TextConfig};
use crate::moe::sparse_moe;
use crate::route_lin::{self, RouteLin};

/// What a decoder layer mixes its tokens with.
enum Mixer {
    Attention(GatedAttention),
    Linear(GatedDeltaNet),
}

/// One decoder layer: a token mixer and the routed feed-forward block, each after a
/// zero-centred RMS norm that adds the previous output into the residual stream.
pub struct DecoderLayer {
    input_layernorm: RmsNorm,
    mixer: Mixer,
    post_attention_layernorm: RmsNorm,
    mlp: SparseMoe,
    /// Optional pre-folded `out_proj + route_lin + shared_gu` fusion weights for low-M TP4 decode.
    route_lin: Option<RouteLin>,
    /// The layer's place among the layers of its mixer: its layer of the context it reads.
    ordinal: usize,
}

impl DecoderLayer {
    /// The layer at `weights` (`<stack>.layers.<index>`), mixing with `kind`, the `ordinal`-th
    /// layer of that kind, at the rank `mesh` places. `block` names its routed block among the
    /// model's routed layers, or is empty for a layer outside the decoder stack.
    pub fn new(
        config: &TextConfig,
        weights: Weights<'_>,
        quantization: &Quantization,
        mesh: &DeviceMesh,
        kind: LayerType,
        ordinal: usize,
        block: String,
    ) -> Result<Self> {
        let eps = config.rms_norm_eps;

        let mixer = match kind {
            LayerType::FullAttention => Mixer::Attention(GatedAttention::new(
                weights.at("self_attn"),
                quantization,
                config.hidden_size,
                mesh,
                Heads {
                    heads: config.num_attention_heads,
                    kv_heads: config.num_key_value_heads,
                    head_dim: config.head_dim,
                    max_kv_len: config.max_position_embeddings,
                },
                eps,
            )?),
            LayerType::LinearAttention => Mixer::Linear(GatedDeltaNet::new(
                config.gated_delta(weights.dtype()),
                weights.at("linear_attn"),
                quantization,
                config.hidden_size,
                mesh,
            )?),
        };

        let post_attention_layernorm = RmsNorm::centred(
            weights.at("post_attention_layernorm"),
            config.hidden_size,
            eps,
        )?;
        let out_proj_weight = match &mixer {
            Mixer::Attention(attention) => attention.output_weight(),
            Mixer::Linear(network) => network.out_proj_weight(),
        };
        let route_lin = RouteLin::try_open(
            config,
            weights.at("mlp"),
            quantization,
            mesh,
            &post_attention_layernorm,
            out_proj_weight,
        )?;

        Ok(Self {
            input_layernorm: RmsNorm::centred(
                weights.at("input_layernorm"),
                config.hidden_size,
                eps,
            )?,
            mixer,
            post_attention_layernorm,
            mlp: sparse_moe(config, weights.at("mlp"), quantization, mesh, block)?,
            route_lin,
            ordinal,
        })
    }

    /// Whether the layer mixes with a gated delta network, over the overwritten context.
    pub fn is_linear(&self) -> bool {
        matches!(self.mixer, Mixer::Linear(_))
    }

    /// The layer over `hidden`, the previous layer's output sum `[tokens, hidden]`: its
    /// feed-forward output sum, not yet added into `residual`, the stream. A stack's first
    /// layer opens the stream with its `hidden` (`residual` `None`); every later layer's input
    /// norm adds `hidden` into it first, its reduction inside the norm's kernel. `context` is
    /// the one the layer's mixer reads: the appended keys and values of an attention layer, the
    /// overwritten state of a gated delta layer. `coords` place an attention layer's tokens: the
    /// step's own columns ([`AttentionCoords::step`]), or a drafter pass's.
    pub fn forward(
        &self,
        hidden: Partial,
        residual: &mut Option<Tensor>,
        rope: (&Tensor, &Tensor),
        context: &mut Context,
        coords: AttentionCoords<'_>,
    ) -> Result<Partial> {
        let normalized = match residual.as_mut() {
            None => {
                let hidden = hidden.reduce()?;
                let normalized = self.input_layernorm.forward(&hidden)?;
                *residual = Some(hidden);
                normalized
            }
            Some(stream) => self.input_layernorm.add(hidden, stream)?,
        };
        let stream = residual
            .as_mut()
            .ok_or_else(|| Error::new("the residual stream opens at the first layer"))?;

        // Unconditionally reserve the dedicated symmetric Lamport buffer before checking
        // `tokens <= route_lin::MAX_TOKENS` so every profile run reserves it before capture.
        let route_lin_sym = match &self.route_lin {
            Some(rl) => rl.reserve_symmetric()?,
            None => None,
        };
        let tokens = normalized.len();
        let out_proj_weight = match &self.mixer {
            Mixer::Attention(attention) => attention.output_weight(),
            Mixer::Linear(network) => network.out_proj_weight(),
        };
        if let (Some(rl), Some(sym), Some(w_out)) =
            (&self.route_lin, route_lin_sym, out_proj_weight)
            && tokens > 0
            && tokens <= route_lin::MAX_TOKENS
            && sym.ranks == 4
            && normalized.dtype() == DType::Bf16
            && stream.dtype() == DType::Bf16
        {
            let z_r = match &self.mixer {
                Mixer::Attention(attention) => {
                    attention.core_forward(&normalized, rope, context, self.ordinal, coords)?
                }
                Mixer::Linear(network) => {
                    network.core_forward(&normalized, context, self.ordinal)?
                }
            };
            drop(normalized);

            // The consumer chooses the block's routes from the router logits it holds, so the
            // block's products follow it with no router launch.
            let mut routes = self
                .mlp
                .routes(tokens)?
                .filter(|routes| RouteLin::chooses(routes));
            let (normalized, combined) = rl.forward(
                &z_r,
                stream,
                w_out,
                self.post_attention_layernorm.weight(),
                self.post_attention_layernorm.eps(),
                sym,
                routes.as_mut(),
            )?;
            drop(z_r);
            return match routes {
                Some(routes) => self.mlp.forward_routed(&normalized, &combined, routes),
                None => self.mlp.forward_projected(&normalized, &combined),
            };
        }

        let mixed = match &self.mixer {
            Mixer::Attention(attention) => {
                attention.forward(&normalized, rope, context, self.ordinal, coords)?
            }
            Mixer::Linear(network) => network.forward(&normalized, context, self.ordinal)?,
        };
        drop(normalized);

        let normalized = self.post_attention_layernorm.add(mixed, stream)?;
        self.mlp.forward(&normalized)
    }
}
