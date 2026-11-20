//! The Qwen3 decoder layer, which every Qwen3 model composes.
//!
//! The layer is Hugging Face's `Qwen3DecoderLayer`, with the feed-forward block of
//! `Qwen3MoeDecoderLayer` and the token mixer and shared expert of `Qwen3_5MoeDecoderLayer`,
//! in vLLM's residual form (`Qwen3NextDecoderLayer.forward(hidden_states, residual,
//! positions)`, `vllm:vllm/model_executor/models/qwen3_next.py:583-655`):
//!
//! ```text
//! residual None:     residual = hidden;            x = input_layernorm(hidden)
//! residual Some(r):  x, residual = input_layernorm(hidden, r)       add, then normalize
//! mixer:             hidden = self_attn(x)          q/k RMSNorm fused into the rotation
//!                    x, residual = post_attention_layernorm(hidden, residual)
//! feed-forward:      hidden = mlp(x)                gated MLP, or routed experts and a shared one
//! ```
//!
//! A layer returns `(hidden, residual)`: its feed-forward output, not yet added to the residual
//! stream, and the stream. The next layer's input norm, or the model's final norm, adds the
//! two in the operator that normalizes their sum.
//!
//! A layer holds no rotation: a model turns its queries and keys by the factors of its
//! positions, computed once per forward, and may hold more than one spectrum (a text batch and
//! an image batch of a Qwen3.5 model turn by different spectra of the same rotary width).

use nn::family::{ExpertOrder, TextPlacement};
use nn::functional::Rounding;
use nn::modules::{
    Attention, AttentionConfig, GateUp, Mlp, MlpConfig, MoE, QkNorm, QkvBias, QkvLinearConfig,
    QkvNames, RmsNorm, RmsNormConfig, SharedExpert, SharedExpertConfig,
};
use nn::{ExpertExchange, Result, Split, Tensor, VarBuilder};

use crate::qwen3::ID;
use crate::qwen3::config::{Config, TextConfig};

/// The profiler class of one decoder layer, at path `<stack>.layers.<i>`, which a deployment's
/// range patterns select (`docs/profiling.md`).
pub const LAYER: &str = "models.qwen3.transformer.TransformerLayer";

/// The profiler class of a layer's token mixer, at path `<layer>.self_attn`.
pub const ATTENTION: &str = "models.qwen3.transformer.Attention";

/// The profiler class of a layer's feed-forward block, at path `<layer>.mlp`.
pub const MLP: &str = "models.qwen3.transformer.MoE";

/// The gated MLP of `hidden → intermediate → hidden` gated by `text`'s activation, named as a
/// Qwen3 checkpoint names it, at `split`'s rank.
///
/// The product `act(gate) · up` is one FP32 expression rounded once, as the references' fused
/// `SiluAndMul` evaluates it.
fn gated_mlp(text: &TextConfig, intermediate: u32, split: Split) -> MlpConfig {
    MlpConfig {
        hidden: text.hidden_size,
        intermediate,
        activation: text.hidden_act,
        rounding: Rounding::Fused,
        gate_up: GateUp::Split {
            gate: "gate_proj",
            up: "up_proj",
        },
        down: "down_proj",
        bias: false,
        split,
    }
}

/// The RMS normalization of the residual stream of `text`, at its epsilon and gain.
pub(crate) fn stream_norm(text: &TextConfig) -> RmsNormConfig {
    RmsNormConfig {
        width: text.hidden_size,
        eps: text.rms_norm_eps,
        centred: text.rms_norm_centred,
        output: None,
    }
}

/// One decoder layer, its modules named as the checkpoint names them.
///
/// A layer mixes its tokens with `self_attn` and feeds them forward through `mlp` or through
/// `experts` (with `shared_expert` beside them when the checkpoint has one): exactly one of the
/// pair is loaded, as the references construct one (`qwen3_next.py:525-560`).
pub struct DecoderLayer {
    input_layernorm: RmsNorm,
    self_attn: Attention,
    post_attention_layernorm: RmsNorm,
    mlp: Option<Mlp>,
    experts: Option<MoE>,
    shared_expert: Option<SharedExpert>,
    /// The layer's module path, which names its profiler ranges.
    path: String,
}

impl DecoderLayer {
    /// The layer the module at `vb` (`<stack>.layers.<i>`) states, at the ranks `placement`
    /// states: its rank of the tensor-parallel group, its attention exchanging its rows over the
    /// Ulysses sequence split ([`nn::family::SequenceSplit::WHOLE`] for none).
    ///
    /// `linear` states a layer whose mixer is a gated delta network, which is refused: its
    /// recurrent state is a context of the model package that computes it. `routed` loads
    /// routed experts (and the shared expert the configuration states) in place of the dense
    /// MLP, held at the placement's share of them (its window of the expert group's slots, or
    /// of the tensor group's when that group holds whole experts). `stack` is the layer's index
    /// in the model's own decoder stack and the deployment's expert order, which name its routed
    /// block and its slots ([`nn::causal_lm::MoeConfig::block`]); `None` for a layer outside the
    /// stack, which holds its experts in the checkpoint's order.
    ///
    /// # Errors
    ///
    /// A linear layer, a routed layer of a configuration that states no routed experts, a
    /// module the loader refuses, or a split that does not divide what it shards.
    pub fn load(
        config: &Config,
        vb: VarBuilder<'_, '_>,
        linear: bool,
        routed: bool,
        placement: &TextPlacement,
        stack: Option<(u32, &ExpertOrder)>,
    ) -> Result<Self> {
        let (tensor, sequence) = (placement.tensor, placement.sequence);
        let text = &config.text;
        let norm = stream_norm(text);
        let refuse = |missing: &str| ID.config(format!("{} states no {missing}", vb.path()));

        if linear {
            return Err(ID.config(format!(
                "{} mixes its tokens with a gated delta network, whose state the layer computed \
                 over its rows alone does not keep",
                vb.path()
            )));
        }
        let self_attn = {
            let attention = AttentionConfig {
                qkv: QkvLinearConfig {
                    hidden: text.hidden_size,
                    heads: text.num_attention_heads,
                    kv_heads: text.num_key_value_heads,
                    head_dim: text.head_dim,
                    gated: text.attn_output_gate,
                    names: QkvNames::Separate(["q_proj", "k_proj", "v_proj"]),
                    bias: if text.attention_bias {
                        QkvBias::Present
                    } else {
                        QkvBias::Absent
                    },
                    split: tensor,
                },
                output: "o_proj",
                output_bias: text.attention_bias,
                qk_norm: QkNorm::Fused {
                    gains: Some(["q_norm", "k_norm"]),
                    eps: text.rms_norm_eps,
                    centred: text.rms_norm_centred,
                },
                scale: text.rope.score_scale(text.head_dim)?,
                causal: true,
                window: None,
                max_kv_len: text.max_position_embeddings,
                sequence,
            };

            Attention::load(&attention, vb.pp("self_attn"))?
        };

        let (mlp, routed_experts, shared_expert) = if routed {
            let moe = config
                .moe
                .as_ref()
                .ok_or_else(|| refuse("routed experts"))?;
            let block = moe.block(text.hidden_size, text.hidden_act, placement, stack);
            let shared = match moe.shared_expert_intermediate_size {
                Some(intermediate) => Some(SharedExpert::load(
                    &SharedExpertConfig {
                        mlp: gated_mlp(text, intermediate, tensor),
                        module: "shared_expert",
                        gate: "shared_expert_gate",
                    },
                    vb.pp("mlp"),
                )?),
                None => None,
            };

            (None, Some(MoE::load(&block, vb.pp("mlp"))?), shared)
        } else {
            let dense = gated_mlp(text, text.intermediate_size, tensor);
            (Some(Mlp::load(&dense, vb.pp("mlp"))?), None, None)
        };

        Ok(Self {
            input_layernorm: RmsNorm::load(&norm, vb.pp("input_layernorm"))?,
            self_attn,
            post_attention_layernorm: RmsNorm::load(&norm, vb.pp("post_attention_layernorm"))?,
            mlp,
            experts: routed_experts,
            shared_expert,
            path: vb.path().to_owned(),
        })
    }

    /// The layer's routed experts, when it routes.
    pub const fn experts(&self) -> Option<&MoE> {
        self.experts.as_ref()
    }

    /// The layer's module path in the checkpoint.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The layer over rows that attend as the variable-length sequences `offsets` names, with
    /// no cache: `(hidden, residual)` as [`Self::forward`] returns them.
    ///
    /// `offsets` is the `[sequences + 1]` U32 cumulative row counts of the sequences, which
    /// attend themselves under the causal mask, and `max_kv_len` the bound on one sequence's
    /// keys.
    ///
    /// # Errors
    ///
    /// A linear layer, whose state only a batch's slots address, or tensors a module refuses.
    pub fn forward_varlen(
        &self,
        hidden: &Tensor,
        residual: Option<&Tensor>,
        rope: (&Tensor, &Tensor),
        offsets: &Tensor,
        max_kv_len: u32,
    ) -> Result<(Tensor, Tensor)> {
        nn::profiler::range(LAYER, &self.path, || {
            let (normalized, residual) = self.normalize(hidden, residual)?;

            let attention = &self.self_attn;
            let mixed =
                nn::profiler::range(ATTENTION, &format!("{}.self_attn", self.path), || {
                    attention.forward_varlen(
                        &normalized,
                        Some(rope),
                        offsets,
                        offsets,
                        None,
                        max_kv_len,
                    )
                })?;

            self.feed_forward(&mixed, &residual, None, None)
        })
    }

    /// The input norm: `(normalized, residual)`, the rows the mixer reads and the stream,
    /// which `hidden` is added into when there is one and is itself otherwise.
    fn normalize(&self, hidden: &Tensor, residual: Option<&Tensor>) -> Result<(Tensor, Tensor)> {
        match residual {
            None => Ok((self.input_layernorm.forward(hidden)?, hidden.clone())),
            Some(residual) => Ok(self.input_layernorm.forward_residual(hidden, residual)?),
        }
    }

    /// The second half of the layer: `mixed`, the mixer's output, is added into the stream,
    /// and the feed-forward block runs over the normalized sum.
    fn feed_forward(
        &self,
        mixed: &Tensor,
        residual: &Tensor,
        live_tokens: Option<&Tensor>,
        exchange: Option<&ExpertExchange>,
    ) -> Result<(Tensor, Tensor)> {
        let (normalized, residual) = self
            .post_attention_layernorm
            .forward_residual(mixed, residual)?;

        let hidden = nn::profiler::range(MLP, &format!("{}.mlp", self.path), || {
            match (&self.mlp, &self.experts) {
                (Some(mlp), _) => mlp.forward(&normalized),
                (None, Some(experts)) => {
                    let routed = experts.forward(&normalized, live_tokens, exchange)?;

                    match &self.shared_expert {
                        Some(shared) => shared.forward(&normalized, routed),
                        None => Ok(routed),
                    }
                }
                (None, None) => Err(nn::Error::shape(
                    "DecoderLayer",
                    format!("{} has no feed-forward block", self.path),
                )),
            }
        })?;

        Ok((hidden, residual))
    }
}
