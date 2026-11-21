//! The drafter and the composition.

use layers::nn::{Linear, Partial, RmsNorm, attention_context};
use layers::ops::{Cat, CatArgs};
use layers::prelude::*;
use qwen36::{Config, DecoderLayer, LayerType, Qwen36, Qwen36State};

/// What the drafter keeps for a request: the target's last hidden states, which each
/// verification keeps for the draft after it, and the keys and values of its own layer.
#[derive(Contexts)]
pub struct MtpState {
    pub hidden: Context,
    pub drafter: Context,
}

/// The multi-token-prediction module of the checkpoint, its modules named as it names them.
pub struct Mtp {
    pre_fc_norm_embedding: RmsNorm,
    pre_fc_norm_hidden: RmsNorm,
    fc: Linear,
    layer: DecoderLayer,
    norm: RmsNorm,
    /// The width of the target's hidden states and their element type.
    hidden: (usize, DType),
    /// The key/value heads the drafter's layer keeps on this rank and their width.
    kv: (usize, usize),
}

impl Mtp {
    /// The drafter at `mtp` of the checkpoint, at the rank `mesh` places: one decoder layer of
    /// gated attention whose experts keep the checkpoint's order.
    ///
    /// # Errors
    ///
    /// A checkpoint that carries no drafter, or one of several layers: a draft forward runs one
    /// layer, as SGLang's and vLLM's drafters of one layer do.
    pub fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        let config: Config = checkpoint.config()?;
        let text = &config.text_config;
        if text.mtp_num_hidden_layers != 1 {
            return Err(Error::new(format!(
                "a drafter of {} multi-token-prediction layers; one is served",
                text.mtp_num_hidden_layers
            )));
        }
        let dtype = text.dtype();
        let mtp = checkpoint.weights(dtype).at("mtp");
        let eps = text.rms_norm_eps;
        let kv_heads = text.kv_heads(mesh);

        Ok(Self {
            pre_fc_norm_embedding: RmsNorm::centred(
                mtp.at("pre_fc_norm_embedding"),
                text.hidden_size,
                eps,
            )?,
            pre_fc_norm_hidden: RmsNorm::centred(
                mtp.at("pre_fc_norm_hidden"),
                text.hidden_size,
                eps,
            )?,
            fc: Linear::new(
                mtp.at("fc"),
                &config.quantization,
                2 * text.hidden_size,
                text.hidden_size,
                Parallel::None,
            )?,
            layer: DecoderLayer::new(
                text,
                mtp.at("layers").at(0),
                &config.quantization,
                mesh,
                LayerType::FullAttention,
                0,
                String::new(),
            )?,
            norm: RmsNorm::centred(mtp.at("norm"), text.hidden_size, eps)?,
            hidden: (text.hidden_size, dtype),
            kv: (kv_heads, text.head_dim),
        })
    }

    /// The drafter's contexts: the target's hidden state at each position, a position a token,
    /// and its layer's keys and values.
    pub fn contexts(&self) -> MtpState {
        MtpState {
            hidden: {
                let (width, dtype) = self.hidden;
                Context::append(1, &[("hidden", dtype, &[width])])
            },
            drafter: {
                let ((kv_heads, head_dim), (_, dtype)) = (self.kv, self.hidden);
                attention_context(1, kv_heads, head_dim, dtype)
            },
        }
    }

    /// Keeps the target's last hidden states of the step, what the next draft reads.
    fn condition(&self, hidden: &Tensor, batch: &mut Batch<MtpState>) -> Result<()> {
        let (_, kept) = batch.contexts.hidden.split();

        compute::copy(kept, hidden)
    }

    /// One draft step: the drafter's hidden state of each entry, and the token the target's head
    /// chooses from it.
    fn draft(&self, target: &Qwen36, batch: &mut Batch<MtpState>) -> Result<Outputs> {
        let embedded = target.embed_input_ids(batch.ids)?;
        let (hidden, _) = batch.contexts.hidden.split();

        // The two normalized inputs side by side: the embedding's in the first half of `fc`'s
        // input and the hidden state's in the second.
        let embedded = self.pre_fc_norm_embedding.forward(&embedded)?;
        let hidden = self.pre_fc_norm_hidden.forward(hidden)?;
        let mut joined = Tensor::temporary(
            &[embedded.len(), embedded.width() + hidden.width()],
            embedded.dtype(),
        );
        call::<Cat>(CatArgs {
            left: &embedded,
            right: &hidden,
            out: &mut joined,
        })?;
        drop((embedded, hidden));
        let stream = self.fc.forward(&joined)?;
        drop(joined);

        let (cos, sin) = target.rope(batch.positions)?;
        let mut residual = None;
        let output = self.layer.forward(
            Partial::from(stream),
            &mut residual,
            (&cos, &sin),
            &mut batch.contexts.drafter,
        )?;
        let mut residual =
            residual.ok_or_else(|| Error::new("the drafter's layer opens its residual stream"))?;
        let normalized = self.norm.add(output, &mut residual)?;

        // The drafter always proposes deterministic argmax tokens, so use distributed greedy
        // argmax directly instead of full-vocabulary all-gather + unpad + FP32 sample.
        let drafts = target.greedy_tokens(&normalized, batch.logits)?;
        Ok(Outputs::tokens(drafts).hidden(normalized))
    }
}

/// Qwen3.6 with its drafter: one model with two functions, `verify` and `draft`.
pub struct Qwen36Mtp {
    target: Qwen36,
    mtp: Mtp,
}

impl Model for Qwen36Mtp {
    type Contexts = (Qwen36State, MtpState);

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        Ok(Self {
            target: Qwen36::open(checkpoint, mesh)?,
            mtp: Mtp::open(checkpoint, mesh)?,
        })
    }

    fn contexts(&self) -> Self::Contexts {
        (self.target.contexts(), self.mtp.contexts())
    }

    fn next(&self, request: &Request) -> Option<Forward> {
        // The target decides whether the request goes on; a step begins by verifying.
        let call = self.target.next(request)?;

        Some(Forward::new("verify", call.positions()))
    }

    fn forward(&self, batch: &mut Batch<Self::Contexts>) -> Result<Outputs> {
        match batch.function() {
            "draft" => {
                let target = &self.target;
                self.mtp
                    .draft(target, &mut batch.part(|state| &mut state.1))
            }
            // A verification: the target's forward over each request's certain token and its
            // drafts, which keeps its last hidden states for the draft that follows. Which
            // drafts stand is the speculating runner's judgement of the tokens this forward
            // chose, by the rejection rule.
            _ => {
                let outputs = self.target.forward(&mut batch.part(|state| &mut state.0))?;

                if let Some(hidden) = outputs.last_hidden() {
                    self.mtp
                        .condition(hidden, &mut batch.part(|state| &mut state.1))?;
                }
                Ok(outputs)
            }
        }
    }

    /// The target's logits: a verification returns the target's hidden states.
    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.target.compute_logits(hidden)
    }
}
