//! The model: open, declare, next, forward.

use uniserve::nn::{Attention, Embedding, Head, Heads, Mlp, RmsNorm, Rotary, sample};
use uniserve::prelude::*;

use crate::config::Config;

/// What one request keeps on the device.
#[derive(State)]
pub struct Qwen3State {
    /// Every layer's keys and values: one position a token, never changed once written.
    pub kv: Context,
}

/// One decoder layer.
struct DecoderLayer {
    input_layernorm: RmsNorm,
    self_attn: Attention,
    post_attention_layernorm: RmsNorm,
    mlp: Mlp,
}

impl DecoderLayer {
    fn new(config: &Config, weights: Weights<'_>, mesh: &DeviceMesh) -> Result<Self> {
        let parallel = match mesh.tensor.parts {
            1 => Parallel::None,
            _ => Parallel::Column(mesh.tensor),
        };
        let parts = mesh.tensor.parts as usize;
        let heads = Heads {
            heads: config.num_attention_heads / parts,
            kv_heads: config.num_key_value_heads / parts,
            head_dim: config.head_dim,
            max_kv_len: config.max_position_embeddings,
        };

        Ok(Self {
            input_layernorm: RmsNorm::new(weights.at("input_layernorm"), config.rms_norm_eps)?,
            self_attn: Attention::new(
                weights.at("self_attn"),
                parallel,
                heads,
                config.rms_norm_eps,
            )?,
            post_attention_layernorm: RmsNorm::new(
                weights.at("post_attention_layernorm"),
                config.rms_norm_eps,
            )?,
            mlp: Mlp::new(weights.at("mlp"), parallel)?,
        })
    }
}

/// Qwen3 on one rank.
pub struct Qwen3 {
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    lm_head: Head,
    rotary: Rotary,
    kv_bytes: usize,
}

impl Model for Qwen3 {
    type State = Qwen3State;

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        let config: Config = checkpoint.config()?;
        let weights = checkpoint.weights().at("model");

        let layers = (0..config.num_hidden_layers)
            .map(|index| DecoderLayer::new(&config, weights.at("layers").at(index), mesh))
            .collect::<Result<Vec<_>>>()?;
        let embed_tokens = Embedding::new(weights.at("embed_tokens"))?;

        // A tied head reads the embedding table.
        let head = match config.tie_word_embeddings {
            true => weights.at("embed_tokens"),
            false => checkpoint.weights().at("lm_head"),
        };
        let kv_heads = config.num_key_value_heads / mesh.tensor.parts as usize;

        Ok(Self {
            lm_head: Head::new(head, config.vocab_size)?,
            norm: RmsNorm::new(weights.at("norm"), config.rms_norm_eps)?,
            rotary: Rotary::new(config.rope_theta, config.head_dim)?,
            kv_bytes: config.kv_bytes(kv_heads, embed_tokens.dtype().size()),
            embed_tokens,
            layers,
        })
    }

    fn state(&self) -> Qwen3State {
        Qwen3State {
            kv: Context::append(self.kv_bytes),
        }
    }

    fn next(&self, request: &Request) -> Option<Call> {
        // The tokens not yet computed: the rest of the prompt, or the token just sampled.
        match request.pending() {
            0 => None,
            tokens => Some(Call::new("forward", tokens)),
        }
    }

    fn forward(&self, batch: &mut Batch<Qwen3State>) -> Result<Outputs> {
        // Every layer turns its queries and keys by the factors of the batch's positions.
        let (cos, sin) = self.rotary.forward(batch.positions)?;

        // The first layer normalizes the embeddings alone, which open the residual stream;
        // every later norm adds the previous layer's output into the stream first.
        let mut hidden = self.embed_tokens.forward(batch.ids)?;
        let mut residual: Option<Tensor> = None;

        for (index, layer) in self.layers.iter().enumerate() {
            let normalized = match residual.as_mut() {
                None => {
                    let normalized = layer.input_layernorm.forward(&hidden)?;
                    residual = Some(hidden);
                    normalized
                }
                Some(stream) => layer.input_layernorm.add(&hidden, stream)?,
            };
            let stream = residual
                .as_mut()
                .ok_or_else(|| Error::new("the residual stream opens at the first layer"))?;

            let mixed =
                layer
                    .self_attn
                    .forward(&normalized, (&cos, &sin), &mut batch.state.kv, index)?;
            drop(normalized);

            let normalized = layer.post_attention_layernorm.add(&mixed, stream)?;
            drop(mixed);
            hidden = layer.mlp.forward(&normalized)?;
        }

        let mut stream = residual.ok_or_else(|| Error::new("a decoder stack of no layers"))?;
        let normalized = self.norm.add(&hidden, &mut stream)?;
        drop((hidden, stream));

        let logits = self.lm_head.forward(&normalized, batch.logits)?;
        let tokens = sample(&logits, batch.sampling)?;

        Ok(Outputs::tokens(tokens).hidden(normalized))
    }
}
