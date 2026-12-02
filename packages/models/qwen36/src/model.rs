//! The model: open, declare, next, forward.

use layers::nn::{
    Embedding, GatedDeltaConfig, Head, Partial, Pipeline, RmsNorm, attention_context, sample,
};
use layers::prelude::*;
use qwen3_vl::{ImageRules, VisionConfig, VisionTower};

use crate::attention::AttentionCoords;
use crate::config::Config;
use crate::layer::DecoderLayer;
use crate::mtp::{Drafting, Mtp};
use crate::rope::Rope;

/// What one request keeps on the device.
pub struct Qwen36State {
    /// The attention layers' keys and values: one position a token, never changed once written.
    pub kv: Context,
    /// The gated delta layers' state: each layer's last convolution inputs and its matrices,
    /// overwritten by every step.
    pub gdn: Context,
    /// Each image's rows as the vision tower encodes them: one row of the model's width a
    /// position, a function of the image alone.
    pub image: Context,
    /// The multi-token-prediction drafter's keys and values (the draft cache), declared when the
    /// checkpoint carries the drafter (`mtp_num_hidden_layers`), whether or not the deployment
    /// speculates (`layers::nn::draft_context`).
    pub mtp: Option<Context>,
}

impl Contexts for Qwen36State {
    fn named(&mut self) -> Vec<(&'static str, &mut Context)> {
        let mut contexts = vec![
            ("kv", &mut self.kv),
            ("gdn", &mut self.gdn),
            ("image", &mut self.image),
        ];
        if let Some(mtp) = &mut self.mtp {
            contexts.push(("mtp", mtp));
        }
        contexts
    }
}

/// Qwen3.6 on one rank: its language model, vision tower, and optional embedded MTP drafter.
pub struct Qwen36 {
    embed_tokens: Embedding,
    /// The decoder layers of this rank's pipeline stage, in order.
    layers: Vec<DecoderLayer>,
    pipeline: Pipeline,
    norm: RmsNorm,
    lm_head: Head,
    /// Every attention layer's rotation, the drafter's too.
    rope: Rope,
    visual: VisionTower,
    /// Optional 1-layer multi-token-prediction drafter, loaded when `checkpoint.drafts() > 0`.
    mtp: Option<Mtp>,
    /// What the drafter's attention keeps on this rank (its slice of the key/value heads, their
    /// width and element type), when the checkpoint carries a drafter: the draft cache is
    /// declared from it whether or not the drafter is loaded.
    draft_kv: Option<(Slice, usize, DType)>,
    /// The attention layers this rank holds, the key/value heads it keeps of each (its slice of
    /// the layer's) and their width, of which `state` declares the appended context.
    kv: (usize, Slice, usize),
    /// The gated delta layers' config, their count on this rank and the tensor split, from which
    /// `state` declares their context, and the element type of their convolution windows.
    gated_delta: ((GatedDeltaConfig, usize, Split), DType),
    /// The width of an encoded image row, in the element type of the embedding.
    image_width: usize,
}

impl Qwen36 {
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

        // The stack's attention layers place the step's own tokens.
        let unbound = Tensor::unbound();
        let coords = AttentionCoords::step(&unbound);
        for layer in &self.layers {
            let context = match layer.is_linear() {
                true => &mut state.gdn,
                false => &mut state.kv,
            };
            hidden = layer.forward(hidden, &mut residual, rope, context, coords)?;
        }

        let stream = residual.ok_or_else(|| Error::new("a decoder stack of no layers"))?;
        self.pipeline.output(hidden, stream, &self.norm)
    }
}

/// Qwen3.6 encodes images: its `image` context holds the rows its vision tower's `encode` writes, which its forward places at each image's tokens.
impl qwen3_vl::Modalities for Qwen36 {
    const IMAGES: bool = true;
}

impl Model for Qwen36 {
    type Contexts = Qwen36State;

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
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
        // Replicate the untied input embedding table across TP ranks so main-backbone and MTP
        // token embeddings execute locally with zero AllReduce barriers per step.
        let embed_tokens = Embedding::new(
            weights.at("embed_tokens"),
            text.vocab_size,
            text.hidden_size,
        )?;

        // A tied head reads the embedding table.
        let head = match text.tie_word_embeddings {
            true => weights.at("embed_tokens"),
            false => checkpoint.weights(dtype).at("lm_head"),
        };

        let vision = VisionConfig::read(checkpoint, "config.json")?;
        let image_width = vision.out_hidden;
        // The tower's `encode` resizes, normalizes and patches each decoded frame by the
        // checkpoint's image processor; a checkpoint that states none encodes no image.
        let visual = VisionTower::new(
            vision,
            &checkpoint.weights(dtype).at("model").at("visual"),
            &config.quantization,
        )?
        .with_images(ImageRules::open(checkpoint)?)?;
        let rope = Rope::new(text)?;
        let drafts = checkpoint.drafts();
        let draft_kv = (text.mtp_num_hidden_layers > 0)
            .then(|| (text.kv_heads(mesh), text.head_dim, text.dtype()));
        let mtp = if drafts > 0 {
            Some(Mtp::open(&config, checkpoint, mesh, drafts)?)
        } else {
            None
        };

        Ok(Self {
            lm_head: Head::vocab_parallel(
                head,
                &config.quantization,
                text.hidden_size,
                text.vocab_size,
                mesh.tensor,
            )?,
            norm: RmsNorm::centred(weights.at("norm"), text.hidden_size, text.rms_norm_eps)?,
            rope,
            visual,
            mtp,
            draft_kv,
            kv: text.attention_heads(held.clone(), mesh),
            gated_delta: (
                text.gated_delta_layers(held, mesh, embed_tokens.dtype()),
                embed_tokens.dtype(),
            ),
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
                let ((config, layers, tensor), dtype) = self.gated_delta;
                config.context(layers, tensor, dtype)
            },
            image: Context::append(
                1,
                &[
                    ("features", self.embed_tokens.dtype(), &[self.image_width]),
                    ("coordinates", DType::I32, &[3]),
                ],
            )
            .content(),
            // The draft cache chains the loaded drafter's proposals, none without it.
            mtp: self.draft_kv.map(|kv| {
                let drafts = self.mtp.as_ref().map_or(0, |mtp| mtp.chain().drafts());
                layers::nn::draft_context(kv, drafts)
            }),
        }
    }

    /// The prompt positions no step was issued for, as one prompt step; once every prompt
    /// position is issued, a verification of the token the request continues from and the
    /// drafter's proposals after it, or a decode of that token alone without a drafter. The
    /// choice reads the host's facts only (`unissued`), so it waits for no step in flight.
    fn next(&self, request: &Request) -> Option<Forward> {
        match (request.unissued(), &self.mtp) {
            (0, Some(mtp)) => Some(Forward::new("verify", mtp.chain().drafts() as u32 + 1)),
            (0, None) => Some(Forward::new("forward", 1)),
            (left, _) => Some(Forward::new("forward", left)),
        }
    }

    /// A step of the language model (prefill, decode, or speculative verification with embedded
    /// MTP drafting), or the `encode` of an image's rows into the context keyed by content.
    fn forward(&self, batch: &mut Batch<Qwen36State>) -> Result<Outputs> {
        if batch.function() == qwen3_vl::ENCODE {
            self.visual.encode(batch.requests, &mut batch.contexts.image)?;
            return Ok(Outputs::default());
        }

        // A prefill's image tokens take the rows and M-RoPE coordinates their images encoded to.
        let embedded = self.embed_tokens.forward(batch.ids)?;
        let (hidden, positions) =
            qwen3_vl::place(embedded, batch.positions, &mut batch.contexts.image)?;

        // Every attention layer turns its queries and keys by the factors of the batch's
        // positions, over the leading channels of each head.
        let (cos, sin) = self.rope.forward(&positions)?;
        let normalized = self.decode(hidden, (&cos, &sin), batch.contexts)?;

        let chosen = if batch.sampling.shape().len() == 2 && batch.sampling.width() == 0 {
            self.lm_head.greedy_argmax(&normalized, batch.logits)?
        } else {
            let logits = self.lm_head.forward(&normalized, batch.logits)?;
            sample(&logits, batch.sampling)?
        };

        let Some(mtp) = &self.mtp else {
            drop((cos, sin));
            return Ok(Outputs::tokens(chosen).hidden(normalized));
        };
        let is_verify = batch.function() == "verify";
        let ids = batch.ids;
        let following = batch.following;
        let logits = batch.logits;
        let parents = batch.parents;
        let positions = batch.positions;
        let offsets = batch.offsets;
        let draws = batch.draws;
        let mtp_ctx = batch
            .contexts
            .mtp
            .as_mut()
            .ok_or_else(|| Error::new("MTP drafter enabled without lent `mtp` context"))?;

        let drafter = Drafting {
            mtp,
            embedding: &self.embed_tokens,
            head: &self.lm_head,
            rope: &self.rope,
        };
        if is_verify {
            let (commit, committed) = mtp.chain().accept(&chosen, ids, parents, offsets, draws)?;
            drop(chosen);

            let proposal = mtp.chain().propose(
                &drafter,
                (following, logits),
                positions,
                (&cos, &sin),
                offsets,
                &normalized,
                &committed,
                Some(&commit),
                mtp_ctx,
            )?;
            drop((cos, sin));
            return Ok(Outputs::tokens(committed)
                .commit(commit)
                .propose(proposal)
                .hidden(normalized));
        }

        let proposal = mtp.chain().propose(
            &drafter,
            (following, logits),
            positions,
            (&cos, &sin),
            offsets,
            &normalized,
            &chosen,
            None,
            mtp_ctx,
        )?;
        drop((cos, sin));
        Ok(Outputs::tokens(chosen).propose(proposal).hidden(normalized))
    }

    /// The head's logits of normalized hidden rows, as the forward projects its chosen rows.
    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.lm_head.project(hidden)
    }
}
