//! The model: open, declare, next, forward.

use layers::quantization::Quantization;
use layers::nn::{
    Embedding, GatedDeltaConfig, GatedDeltaNet, Head, Heads, Partial, Pipeline, RmsNorm, Rotary,
    SparseMoe, attention_context, sample,
};
use layers::prelude::*;
use qwen3_vl::{VisionConfig, VisionTower};

use crate::attention::GatedAttention;
use crate::config::{Config, LayerType, TextConfig};
use crate::moe::sparse_moe;

/// What one request keeps on the device.
#[derive(Contexts)]
pub struct Qwen36State {
    /// The attention layers' keys and values: one position a token, never changed once written.
    pub kv: Context,
    /// The gated delta layers' state: each layer's last convolution inputs and its matrices,
    /// overwritten by every step.
    pub gdn: Context,
    /// Each image's rows as the vision tower encodes them: one row of the model's width a
    /// position, a function of the image alone.
    pub image: Context,
}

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
                config.gated_delta(),
                weights.at("linear_attn"),
                quantization,
                config.hidden_size,
                mesh,
            )?),
        };

        Ok(Self {
            input_layernorm: RmsNorm::centred(
                weights.at("input_layernorm"),
                config.hidden_size,
                eps,
            )?,
            mixer,
            post_attention_layernorm: RmsNorm::centred(
                weights.at("post_attention_layernorm"),
                config.hidden_size,
                eps,
            )?,
            mlp: sparse_moe(config, weights.at("mlp"), quantization, mesh, block)?,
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
    /// overwritten state of a gated delta layer.
    pub fn forward(
        &self,
        hidden: Partial,
        residual: &mut Option<Tensor>,
        rope: (&Tensor, &Tensor),
        context: &mut Context,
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

        let mixed = match &self.mixer {
            Mixer::Attention(attention) => {
                attention.forward(&normalized, rope, context, self.ordinal)?
            }
            Mixer::Linear(network) => network.forward(&normalized, context, self.ordinal)?,
        };
        drop(normalized);

        let normalized = self.post_attention_layernorm.add(mixed, stream)?;
        self.mlp.forward(&normalized)
    }
}

/// Qwen3.6 on one rank: its language model and its vision tower.
pub struct Qwen36 {
    embed_tokens: Embedding,
    /// The decoder layers of this rank's pipeline stage, in order.
    layers: Vec<DecoderLayer>,
    pipeline: Pipeline,
    norm: RmsNorm,
    lm_head: Head,
    /// The rotation of a step whose every token sits at one position on every axis: the
    /// default spectrum over the rotated channels, which interleaved M-RoPE is for such a step.
    rotary: Rotary,
    /// The rotation of a step that places image rows, each token at its own coordinates.
    mrope: Rotary,
    visual: VisionTower,
    /// The attention layers this rank holds, the key/value heads it keeps of each and their
    /// width, of which `state` declares the appended context.
    kv: (usize, usize, usize),
    /// The gated delta layers' config, their count on this rank and the tensor parts, from which
    /// `state` declares their context, and the element type of their convolution windows.
    gated_delta: ((GatedDeltaConfig, usize, usize), DType),
    /// The width of an encoded image row, in the element type of the embedding.
    image_width: usize,
}

impl Qwen36 {
    /// Embeds token ids with the model's embedding table, which a drafter shares.
    pub fn embed_input_ids(&self, ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.forward(ids)
    }

    /// Projects the selected normalized hidden states into vocabulary logits, which a drafter shares.
    pub fn project_logits(&self, hidden: &Tensor, selected: &Tensor) -> Result<Tensor> {
        self.lm_head.forward(hidden, selected)
    }

    /// Pure-greedy distributed argmax over the selected normalized hidden states, shared with the drafter.
    pub fn greedy_tokens(&self, hidden: &Tensor, selected: &Tensor) -> Result<Tensor> {
        self.lm_head.greedy_argmax(hidden, selected)
    }

    /// The batch's rotation factors, every layer's: of each token's position, `[tokens]`, or of
    /// its coordinates on the three M-RoPE axes, `[3, tokens]`, for a step that places image
    /// rows.
    pub fn rope(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        match positions.shape().len() {
            1 => self.rotary.forward(positions),
            _ => self.mrope.forward(positions),
        }
    }

    /// The decoder stack and the final norm over the batch's embeddings `hidden`: the last
    /// hidden state of every token, normalized.
    pub fn decode(
        &self,
        hidden: Tensor,
        rope: (&Tensor, &Tensor),
        state: &mut Qwen36State,
    ) -> Result<Tensor> {
        // A later stage of a pipeline starts from the rows the stage before it left.
        let (hidden, mut residual) = self.pipeline.input(hidden)?;
        let mut hidden = Partial::from(hidden);

        for layer in &self.layers {
            let context = match layer.is_linear() {
                true => &mut state.gdn,
                false => &mut state.kv,
            };
            hidden = layer.forward(hidden, &mut residual, rope, context)?;
        }

        let stream = residual.ok_or_else(|| Error::new("a decoder stack of no layers"))?;
        self.pipeline.output(hidden, stream, &self.norm)
    }
}

impl Model for Qwen36 {
    type Contexts = Qwen36State;

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        Quantization::check_own(checkpoint, "Qwen3.6")?;
        let config: Config = checkpoint.config()?;
        let text = &config.text_config;
        let dtype = text.dtype();
        let weights = checkpoint.weights(dtype).at("model").at("language_model");
        text.validate()?;

        // A recurrent scan reads every row of a request in order, so no member of a sequence
        // split holds a share of them.
        if mesh.sequence.parts > 1 {
            return Err(Error::new(format!(
                "a sequence split over {} members of a model whose gated delta layers scan every \
                 row in order",
                mesh.sequence.parts
            )));
        }

        // A stage of a pipeline holds its share of the layers, as many attention layers as every
        // other. A layer's ordinal counts the stage's layers of its own kind before it: its
        // layer of the context its mixer reads.
        let pipeline = Pipeline::new(mesh.pipeline);
        let held = pipeline.layers(text.num_hidden_layers, |layer| {
            text.is_full_attention(layer)
        })?;
        let layers = text
            .layer_kinds(held.clone())
            .into_iter()
            .map(|(index, kind, ordinal)| {
                DecoderLayer::new(
                    text,
                    weights.at("layers").at(index),
                    &config.quantization,
                    mesh,
                    kind,
                    ordinal,
                    format!("layers.{index}.mlp.experts"),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let embed_tokens = Embedding::vocab_parallel(
            weights.at("embed_tokens"),
            text.vocab_size,
            text.hidden_size,
            mesh.tensor,
        )?;

        // A tied head reads the embedding table.
        let head = match text.tie_word_embeddings {
            true => weights.at("embed_tokens"),
            false => checkpoint.weights(dtype).at("lm_head"),
        };

        let vision = VisionConfig::read(checkpoint, "config.json")?;
        let image_width = vision.out_hidden;
        let visual = VisionTower::new(
            vision,
            &checkpoint.weights(dtype).at("model").at("visual"),
            &config.quantization,
        )?;
        let (rotary, mrope) = text.rotaries()?;

        Ok(Self {
            lm_head: Head::vocab_parallel(
                head,
                &config.quantization,
                text.hidden_size,
                text.vocab_size,
                mesh.tensor,
            )?,
            norm: RmsNorm::centred(weights.at("norm"), text.hidden_size, text.rms_norm_eps)?,
            rotary,
            mrope,
            visual,
            kv: text.attention_heads(held.clone(), mesh),
            gated_delta: (text.gated_delta_layers(held, mesh), embed_tokens.dtype()),
            image_width,
            embed_tokens,
            layers,
            pipeline,
        })
    }

    fn contexts(&self) -> Qwen36State {
        Qwen36State {
            kv: {
                let (layers, kv_heads, head_dim) = self.kv;
                attention_context(layers, kv_heads, head_dim, self.embed_tokens.dtype())
            },
            gdn: {
                let ((config, layers, parts), dtype) = self.gated_delta;
                config.context(layers, parts, dtype)
            },
            image: Context::append(
                1,
                &[("features", self.embed_tokens.dtype(), &[self.image_width])],
            )
            .content(),
        }
    }

    fn next(&self, request: &Request) -> Option<Forward> {
        // The tokens not yet computed: the rest of the prompt, or the token just sampled.
        match request.pending() {
            0 => None,
            tokens => Some(Forward::new("forward", tokens)),
        }
    }

    /// A step of the language model, or the `encode` of an image's rows into the context keyed
    /// by content, which the base calls for each image before the prefill that places it.
    fn forward(&self, batch: &mut Batch<Qwen36State>) -> Result<Outputs> {
        if batch.function() == qwen3_vl::ENCODE {
            self.visual.encode(batch.requests, &mut batch.contexts.image)?;
            return Ok(Outputs::default());
        }

        // A prefill's image tokens take the rows their images encoded to.
        let embedded = self.embed_tokens.forward(batch.ids)?;
        let hidden = qwen3_vl::place(embedded, &mut batch.contexts.image)?;

        // Every attention layer turns its queries and keys by the factors of the batch's
        // positions, over the leading channels of each head.
        let (cos, sin) = self.rope(batch.positions)?;
        let normalized = self.decode(hidden, (&cos, &sin), batch.contexts)?;
        drop((cos, sin));

        let tokens = if batch.sampling.width() == 0 {
            self.lm_head.greedy_argmax(&normalized, batch.logits)?
        } else {
            let logits = self.lm_head.forward(&normalized, batch.logits)?;
            sample(&logits, batch.sampling)?
        };

        Ok(Outputs::tokens(tokens).hidden(normalized))
    }

    /// The head's logits of normalized hidden rows, as the forward projects its chosen rows.
    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.lm_head.project(hidden)
    }
}
