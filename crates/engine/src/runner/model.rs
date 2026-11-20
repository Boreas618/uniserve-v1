//! The causal language model as the causal runner serves it: a model package's model on a rank
//! (`crate::package`), over the contexts it declares, which the base lends each step.
//!
//! The base holds every context's memory (`specs/design.md` §6). A step is lent:
//!
//! - the batch's index columns ([`TokenBatch`]): the positions this step writes into its
//!   appended contexts (`slot_mapping`), and, for a model that declares an overwritten context,
//!   the state rows and their slots;
//! - the appended context of the forward's keys and values, every layer's planes over its blocks
//!   with the rows' block tables ([`Blocks`]);
//! - the overwritten contexts' buffers ([`Buffers`]), each layer's fields.
//!
//! What a model declares and the base derives of it is the layout of its contexts
//! ([`TextModel::contexts`], [`crate::memory::context`]): no cache shape or state field is the
//! model's to state.

use std::collections::BTreeMap;

use nn::family::{ExpertShape, TokenHistory};
use nn::{ExpertExchange, PatchFormat, PixelNorm, Result, Tensor, TokenBatch};
use processing::ImageProcessor;
use tensor::DType;

use crate::memory::cache::Blocks;
use crate::memory::context::{Backing, StateField};

/// The buffers of a model's overwritten contexts, one entry per layer of every overwritten
/// context (the first context's first), each the layer's fields as `[slots, …]` tensors.
pub type StateBuffers = Vec<Vec<Tensor>>;

/// The overwritten contexts' buffers a step is lent: the live buffers, the buffers its
/// checkpoints go to (`TokenBatch::checkpoints`), and the trail of a batch that keeps the state
/// after each of its tokens, `[tokens, …]` per field.
pub type Buffers<'a> = (&'a StateBuffers, &'a StateBuffers, Option<&'a StateBuffers>);

/// An autoregressive token model.
///
/// The batch is already in the layout the kernels read, so no method here converts or gathers
/// on the host.
pub trait CausalLm {
    /// The embeddings of `ids`, a `[tokens]` U32 column: `[tokens, hidden]` in the model's
    /// activation type.
    ///
    /// # Errors
    ///
    /// Ids the embedding refuses.
    fn embed_input_ids(&self, ids: &Tensor) -> Result<Tensor>;

    /// Runs the decoder stack over `hidden`, the batch's embeddings, and returns the final
    /// normalized hidden state, `[tokens, hidden]`; a model that carries several residual
    /// streams returns them side by side, `[tokens, stream_width]`
    /// ([`TextModel::stream_width`]), and reads them out in [`Self::compute_logits`].
    ///
    /// `pages` is the appended context of every attention layer's keys and values, whose blocks
    /// the batch's slot mapping writes in place. `state` is the buffers of a model that declares
    /// an overwritten context, advanced in place, and `None` for a model that declares none.
    /// `exchange` is lent to a model whose routed experts are split across ranks, and is `None`
    /// otherwise.
    ///
    /// # Errors
    ///
    /// A batch or a context a module refuses.
    fn forward(
        &self,
        batch: &TokenBatch,
        pages: &Blocks,
        state: Option<Buffers<'_>>,
        exchange: Option<&ExpertExchange>,
        hidden: &Tensor,
    ) -> Result<Tensor>;

    /// The logits of `hidden`, the rows of [`Self::forward`]'s result named by
    /// [`TokenBatch::logits_rows`], which execution gathered: `[rows, vocabulary]` FP32.
    ///
    /// # Errors
    ///
    /// Rows the head refuses.
    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor>;

    /// One step computed whole by the model's own forward, for a model that does not compute
    /// through [`Self::embed_input_ids`], [`Self::forward`] and [`Self::compute_logits`]: the
    /// batch's token ids `ids` in, the last hidden states and each logits row's chosen token
    /// out. The model chooses its tokens with `sample`, which execution supplies over `sampling`,
    /// the batch's sampling parameters, and the logits of the hidden rows `logits` names: the
    /// rows of [`TokenBatch::logits_rows`], or every token of a prefill that scores its prompt.
    /// The contexts are lent as [`Self::forward`] takes them. `None` for a model of the three
    /// methods.
    fn step(
        &self,
        batch: &TokenBatch,
        (ids, logits, sampling): (&Tensor, &Tensor, &Tensor),
        (pages, state, exchange): (&Blocks, Option<Buffers<'_>>, Option<&ExpertExchange>),
        sample: &mut dyn FnMut(&Tensor) -> Result<Tensor>,
    ) -> Option<Result<(Tensor, Tensor)>> {
        let _ = (batch, ids, logits, sampling, pages, state, exchange, sample);
        None
    }

    /// Runs every expert layer of one step with no tokens of this rank's own.
    ///
    /// A rank of an expert group runs every step of the group, because its experts serve the
    /// tokens its peers route to them.
    ///
    /// # Errors
    ///
    /// A model without split experts has nothing to join.
    fn join_expert_step(&self, exchange: &ExpertExchange) -> Result<()> {
        let _ = exchange;
        Err(nn::Error::Unsupported(
            "this model splits no experts across ranks, so it has no expert step to join"
                .to_owned(),
        ))
    }
}

/// A causal language model's own drafter: multi-token-prediction layers that propose the token
/// after the next from the model's hidden state and the next token (DeepSeek-V3's and
/// Qwen3-Next's MTP module, vLLM's and SGLang's `*MTP` drafters).
///
/// The drafter's entry at position `i` reads the model's final hidden state at `i` (the output
/// of its [`CausalLm::forward`]) and the embedding of the token at `i + 1`; its own hidden
/// state there is what [`CausalLm::compute_logits`] turns into the distribution of the token at
/// `i + 2`, and what its next entry reads in place of the model's when it drafts further ahead.
/// The drafter embeds its tokens with the model's [`CausalLm::embed_input_ids`] and projects
/// with the model's head; its own layers attend over an appended context of their own, which the
/// model declares beside its own ([`Backing::DraftPages`]).
///
/// Which positions a step evaluates, which drafts it proposes and how a verification accepts
/// them are execution's: the drafter computes one forward over the rows it is given.
pub trait Drafter: Send + Sync {
    /// Runs the drafter over `batch`: `embedded [tokens, hidden]` holds the embedding of each
    /// entry's next token and `hidden` the rows each entry reads, rows of the model's
    /// [`TextModel::stream_width`]; returns the drafter's own rows, of the same width. `pages`
    /// is the drafter's appended context, which the batch's slot mapping writes in place.
    ///
    /// `state` holds the live buffers of the drafter's layers ([`Self::state_layers`]),
    /// advanced in place, with no checkpoint and no trail; its rows are the batch's, as its state
    /// columns state them. Execution lends it exactly when the drafter keeps a state, and `None`
    /// otherwise.
    ///
    /// # Errors
    ///
    /// Tensors a module refuses, a stateful drafter run without its state, or a stateless one
    /// lent a state.
    fn forward(
        &self,
        batch: &TokenBatch,
        pages: &Blocks,
        state: Option<Buffers<'_>>,
        embedded: &Tensor,
        hidden: &Tensor,
    ) -> Result<Tensor>;

    /// The state its layers keep per request slot beside its appended context, each layer's
    /// fields, in the order [`Self::forward`] is lent their buffers; empty for a drafter that
    /// keeps none.
    ///
    /// Execution keeps one live row of each field per request slot and nothing else: no field
    /// is stepwise ([`StateField::stepwise`]), and the state is neither kept in the prefix
    /// cache's checkpoints nor restored from them. A request that resumes from a cached prefix,
    /// or starts on a slot, runs the drafter from that block boundary over rows that hold
    /// whatever the slot last held, and every forward advances the state over all its rows, the
    /// entries a verification rejects and the proposals past the accepted position included. A
    /// drafter therefore states only fields of which a forward whose state rows start at a block
    /// boundary reads no entry from before it, and that a forward overwrites at a position before
    /// any later forward reads them there, such as a ring of the recent rows of an index group
    /// the block divides; a field that summarizes every earlier token, as a recurrent layer's
    /// does, has no place here.
    fn state_layers(&self) -> Vec<Vec<StateField>>;

    /// The rows [`CausalLm::compute_logits`] reads of `hidden`, rows of the drafter's output:
    /// the output itself, or what the drafter's own read of it computes when the model's head
    /// projects another width than the drafter returns.
    ///
    /// # Errors
    ///
    /// Rows a module refuses.
    fn logits_rows(&self, hidden: &Tensor) -> Result<Tensor> {
        Ok(hidden.clone())
    }

    /// One draft step computed whole by the drafter's own forward, for a drafter that does not
    /// compute through [`Self::forward`] and the model's head: `ids`, the token after each entry
    /// of `batch`, and `hidden`, the rows each entry continues from, in; the drafter's own rows
    /// and the chosen token of each of its rows `logits` names out. The drafter embeds the ids
    /// and projects with the model's head itself, and chooses its tokens with `select`, which
    /// execution supplies over their logits. `None` for a drafter of [`Self::forward`].
    fn step(
        &self,
        batch: &TokenBatch,
        (ids, hidden, logits): (&Tensor, &Tensor, &Tensor),
        pages: &Blocks,
        select: &mut dyn FnMut(&Tensor) -> Result<Tensor>,
    ) -> Option<Result<(Tensor, Tensor)>> {
        let _ = (batch, ids, hidden, logits, pages, select);
        None
    }
}

/// A loaded causal language model, as execution sizes and serves it. It is `Any`, so the part of
/// execution that made a model of its own kind (a deployment module's model) finds it again in a
/// `dyn TextModel`.
pub trait TextModel: CausalLm + Send + Sync + std::any::Any {
    /// The width of a hidden row.
    fn hidden(&self) -> u32;

    /// The vocabulary a logit row spans.
    fn vocabulary(&self) -> u32;

    /// The element type of its activations.
    fn dtype(&self) -> DType;

    /// The contexts the model declares, in its order, each with what backs it as the base
    /// derived it ([`crate::memory::context`]): what the rank lays out for the model's requests
    /// and lends its steps.
    fn contexts(&self) -> Vec<(String, Backing)>;

    /// The width of the rows [`CausalLm::forward`] returns, which [`CausalLm::compute_logits`]
    /// and the drafter read: [`Self::hidden`], or the residual streams' joint width for a model
    /// that carries several and reads them out at its head.
    fn stream_width(&self) -> u32 {
        self.hidden()
    }

    /// Its routed experts, when it has any.
    fn experts(&self) -> Option<ExpertShape>;

    /// Its routed expert layers by module path (`layers.<i>.mlp.experts`), each with its expert
    /// count: what an expert redistribution orders. Empty for a dense model.
    fn expert_layers(&self) -> BTreeMap<String, u32> {
        BTreeMap::new()
    }

    /// The drafter its checkpoint carries for speculative decoding (multi-token prediction
    /// layers), when the model loaded one; `None` for a model that drafts nothing.
    fn drafter(&self) -> Option<&dyn Drafter>;

    /// The images it encodes, when the checkpoint declares a vision tower and the placement
    /// serves it (`nn::family::TextPlacement::vision`): the checkpoint's image processor, by
    /// which execution sizes an image and places its rows; the model then takes image rows in a
    /// prefill ([`TokenBatch::rope_positions`]). `None` for a model that encodes none.
    fn images(&self) -> Option<&Images> {
        None
    }

    /// The model's encode of one image of `grid`: `pixels` (`[patches, width]` in
    /// [`Images::patch_format`]) into `out`, the buffer execution keeps the image's rows in,
    /// `[rows, hidden]` in the model's activation type, `rows` being [`Images::image_rows`].
    ///
    /// # Errors
    ///
    /// A model that encodes no image, tensors that do not describe `grid`, or what the model
    /// refuses.
    fn encode_image(&self, grid: [u32; 3], pixels: &Tensor, out: &Tensor) -> Result<()> {
        let _ = (grid, pixels, out);
        Err(nn::Error::Unsupported(
            "a model that encodes no image".to_owned(),
        ))
    }

    /// The token ids its layers read beside the embeddings, such as an n-gram hash embedding
    /// that hashes each token with the ones before it: execution then lends
    /// [`TokenBatch::token_ids`] and the history before each row
    /// ([`TokenBatch::token_history`]) to every forward, and lends neither for a model that
    /// states `None`.
    fn token_history(&self) -> Option<TokenHistory>;
}

/// The images a model encodes, as execution sizes them, lays their pixels out and places their
/// rows: the checkpoint's image processor (request processing's rules, `processing::ImageProcessor`),
/// how the tower reads an image's pixels, and the rotary axes of a row's coordinates. The encode
/// itself is the model's ([`TextModel::encode_image`]).
pub struct Images {
    processor: Box<dyn ImageProcessor>,
    /// The rotary axes of a row's coordinates.
    axes: u32,
    /// The processor's patch rows, in the model's activation type.
    format: PatchFormat,
}

impl Images {
    /// The images `processor` sizes, read as patch rows of `dtype`.
    ///
    /// # Errors
    ///
    /// A processor that states no coordinates of its smallest block.
    pub fn new(processor: Box<dyn ImageProcessor>, dtype: DType) -> Result<Self> {
        // The axes of the smallest block's coordinates: one merge block of one frame.
        let patches = processor.patches();
        let axes = processor
            .coordinates([1, patches.merge, patches.merge])
            .map_err(nn::Error::Unsupported)?
            .len() as u32;
        let format = PatchFormat {
            side: patches.side,
            temporal: patches.temporal,
            merge: patches.merge,
            channels: patches.channels,
            norm: PixelNorm {
                mean: patches.mean,
                std: patches.std,
            },
            dtype,
        };
        Ok(Self {
            processor,
            axes,
            format,
        })
    }

    /// The patch grid `[time, rows, columns]` an image of `height` x `width` pixels is resized
    /// to: the processor's rule.
    ///
    /// # Errors
    ///
    /// An image the processor cannot size (an aspect it refuses).
    pub fn image_grid(&self, height: u32, width: u32) -> Result<[u32; 3]> {
        self.processor
            .grid(width, height)
            .map_err(nn::Error::Unsupported)
    }

    /// How the tower reads an image's pixels: one patch row per patch of the grid.
    pub fn patch_format(&self) -> PatchFormat {
        self.format
    }

    /// The rows one image of `grid` encodes to: the tokens of its block in the context.
    ///
    /// # Errors
    ///
    /// A grid of more than one time step, or one the processor states no coordinates of.
    pub fn image_rows(&self, grid: [u32; 3]) -> Result<u32> {
        if grid[0] != 1 {
            return Err(nn::Error::Unsupported(format!(
                "an image is one time step, not the grid {grid:?}"
            )));
        }
        let coordinates = self
            .processor
            .coordinates(grid)
            .map_err(nn::Error::Unsupported)?;

        Ok(coordinates.first().map_or(0, Vec::len) as u32)
    }

    /// The most rows an image the processor sizes encodes to: the block of the largest image.
    pub fn max_image_rows(&self) -> u32 {
        self.processor.max_tokens()
    }

    /// The patch grid execution captures an encode of `rows` rows over: one time step, its sides
    /// the most nearly equal whole merge blocks that make `rows` rows.
    ///
    /// # Errors
    ///
    /// A row count no grid encodes to.
    pub fn bucket_grid(&self, rows: u32) -> Result<[u32; 3]> {
        let merge = self.format.merge;
        let short = (1..=rows.isqrt())
            .rev()
            .find(|side| rows.is_multiple_of(*side));
        match short {
            Some(short) => Ok([1, short * merge, rows / short * merge]),
            None => Err(nn::Error::Unsupported(format!(
                "no image grid encodes to {rows} rows"
            ))),
        }
    }

    /// The rotary axes of [`TokenBatch::rope_positions`] a batch with image rows states.
    pub fn position_axes(&self) -> u32 {
        self.axes
    }

    /// The rotary coordinates of an image block of `grid` whose first row takes logical position
    /// `start`: an `[axes, rows]` I32 CPU tensor, axis-major, `rows` being
    /// [`Images::image_rows`]. A text row reads its own position on every axis.
    ///
    /// # Errors
    ///
    /// As [`Images::image_rows`].
    pub fn image_positions(&self, grid: [u32; 3], start: u32) -> Result<Tensor> {
        let start = i32::try_from(start)
            .map_err(|_| nn::Error::Unsupported(format!("an image block at position {start}")))?;
        let axes = self
            .processor
            .coordinates(grid)
            .map_err(nn::Error::Unsupported)?;
        let rows = axes.first().map_or(0, Vec::len);
        let values: Vec<i32> = axes.iter().flatten().map(|value| value + start).collect();

        Ok(Tensor::from_vec(
            values,
            (axes.len(), rows),
            &tensor::Device::Cpu,
        )?)
    }
}
