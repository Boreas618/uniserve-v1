//! The model interface: what to compute.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::checkpoint::Checkpoint;
use crate::context::Context;
use crate::mesh::{Axis, DeviceMesh};
pub use crate::request::Forward;
use crate::request::Request;
use crate::tensor::{DType, Tensor};

crate::interface::define_interface_methods! {
    /// Wire interface name and compile-time method ordinals for [`Model`] (`dyn Architecture`).
    pub mod methods {
        name = "Model";
        OPEN => "open" (Access::Read),
        CONTEXTS => "contexts" (Access::Read),
        NEXT => "next" (Access::Read),
        FORWARD => "forward" (Access::Read),
        COMPUTE_LOGITS => "compute_logits" (Access::Read),
        BLOCKS => "blocks" (Access::Read),
        WORKSPACE => "workspace" (Access::Read),
        ADAPTER_FORMAT => "adapter_format" (Access::Read),
    }
}

/// The contexts one request keeps on the device between its steps, as a struct of them, which
/// the base owns and lends each forward. `#[derive(Contexts)]` implements this for a struct whose
/// fields are [`Context`]s.
pub trait Contexts {
    /// Every context with its field's name.
    fn named(&mut self) -> Vec<(&'static str, &mut Context)>;
}

impl<A: Contexts, B: Contexts> Contexts for (A, B) {
    fn named(&mut self) -> Vec<(&'static str, &mut Context)> {
        let mut contexts = self.0.named();
        contexts.extend(self.1.named());

        contexts
    }
}

impl Contexts for () {
    fn named(&mut self) -> Vec<(&'static str, &mut Context)> {
        Vec::new()
    }
}

/// A model: it opens from a checkpoint, declares the contexts a request keeps on the device, says
/// what each request runs next, and computes one step of a batch. It holds only the weights and
/// the configuration it opened with: every method takes `&self`, and what a request keeps
/// between steps is its contexts, which the base owns and lends each forward.
pub trait Model: Sized + 'static {
    /// The contexts of one request.
    type Contexts: Contexts;

    /// The blocks of the model the checkpoint holds: the parts a deployment's worker groups
    /// place by name (`[worker_groups.blocks.<name>]`), each with the checkpoint components its
    /// functions read, the functions it computes and the partitions it admits. The base places
    /// a block's ranks from the deployment's statement of it, refuses a statement the block does
    /// not admit, and lends each rank its place in every block that holds it
    /// ([`Checkpoint::mesh`]).
    ///
    /// The default is the one block [`Submodel::MODEL`]: every function over the whole checkpoint,
    /// split along the tensor, pipeline, sequence and expert axes, the rank's place in it being
    /// the `mesh` [`Model::open`] takes.
    fn blocks(checkpoint: &Checkpoint) -> Result<Vec<Submodel>> {
        let _ = checkpoint;
        Ok(vec![Submodel::model()])
    }

    /// The weight-adapter container format this model fuses when a deployment specifies
    /// `model.lora_path`, or `None` when the model declares no weight-adapter format.
    fn adapter_format() -> Option<AdapterFormat> {
        None
    }

    /// Opens the model on one rank, from the checkpoint and the rank's place in the mesh: its
    /// place in the [`Submodel::MODEL`] block, or [`DeviceMesh::WHOLE`] for a model whose blocks
    /// are others, which reads its place in each of them from [`Checkpoint::mesh`].
    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self>;

    /// Declares the contexts of a request. The base does every memory operation from this.
    fn contexts(&self) -> Self::Contexts;

    /// What the request runs next: which function, and the most positions it may commit.
    /// `None` ends the request.
    fn next(&self, request: &Request) -> Option<Forward>;

    /// One step of a batch. It depends on the batch's shape only, so a runner may capture it
    /// once and replay it.
    fn forward(&self, batch: &mut Batch<Self::Contexts>) -> Result<Outputs>;

    /// The buffers the calls of a media request (`Request::media`) are lent beside its contexts,
    /// as the model states them from the request's record: each one's name, element type and
    /// extents ([`Workspace`]). The base allocates every one when the request's first call runs on
    /// a rank, zeroed, keeps it for the request's life on that rank and releases it with the
    /// request; the model holds none of it, and states only what it computes in.
    ///
    /// A buffer named after a context keyed by content ([`Context::content`]) is that context's
    /// rows of the request: the base lends them as both halves of the context, the past read-only
    /// ([`Batch`]). Every other buffer is lent by its name to every call of the request
    /// ([`Batch::workspace`]): what one call writes and a later one reads, such as a clip a decode
    /// writes and a splice reads, or what a call computes in.
    ///
    /// A buffer that states a decoding ([`Workspace::decoding`]) holds, from the request's first call
    /// on the rank, what the base decoded of one of the request's conditions as the record states
    /// it ([`Decoding`]): the model prepares the decoded media on the device itself.
    ///
    /// The default states none: a model whose calls read only their contexts and inputs.
    fn workspace(&self, request: &Request) -> Vec<Workspace> {
        let _ = request;
        Vec::new()
    }

    /// The logits of `hidden`, rows of the last hidden states a step returned
    /// ([`Outputs::hidden`]): `[rows, vocabulary]` FP32, each row the distribution of the token
    /// after its own.
    ///
    /// The base scores a prompt through it (a request's `prompt_logprobs`): the step chooses the
    /// tokens of [`Batch::logits`] alone, and the base projects every prompt token's hidden state
    /// a few rows at a time, so no step holds the logits of every token at once. Over a tensor
    /// split every rank of the group is called with its copy of the same rows. A model that
    /// scores no prompt keeps the default, which refuses.
    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let _ = hidden;
        Err(crate::Error::new(
            "the model computes no logits of hidden states, so it scores no prompt",
        ))
    }
}

/// How an adapter tensor enters the checkpoint parameter it edits.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum AdapterRole {
    /// The down projection of a low-rank pair, `[rank, in]`.
    Down,
    /// The up projection of a low-rank pair, `[out, rank]`.
    Up,
    /// A full-rank delta of the parameter, its extents.
    Diff,
    /// A parameter the base does not hold, assigned as it is.
    Assign,
}

/// One suffix rule mapping an adapter tensor name to a checkpoint parameter leaf and
/// [`AdapterRole`].
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct AdapterRule {
    pub suffix: String,
    pub leaf: String,
    pub role: AdapterRole,
}

/// Declarative weight-adapter container format owned by a model package ([`Model::adapter_format`]).
///
/// Models state their container filename, the filename of the student's contract beside it,
/// suffix-to-parameter rules, and safetensors header completeness keys without placing
/// model-specific format code in shared crates.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct AdapterFormat {
    /// Expected value of the safetensors header metadata `"format"` entry.
    pub format: String,
    /// Filename inside an adapter directory holding the safetensors container.
    pub file: String,
    /// Filename inside an adapter directory stating the student the adapter makes of the
    /// release (its contract: the student's schedule and attention). The base presents it over
    /// the checkpoint's own files, so the model reads it as it reads a student export's; a
    /// directory that does not hold it is refused, since the model would otherwise run the
    /// student's weights on the release's own schedule.
    pub contract: String,
    /// Suffix rules matched in declaration order (put more specific suffixes before shorter ones).
    pub rules: Vec<AdapterRule>,
    /// Metadata key stating the count of low-rank factor tensors (`Down` + `Up`).
    pub low_rank_key: String,
    /// Metadata key stating the count of full-rank delta tensors (`Diff`).
    pub diff_key: String,
    /// Metadata key stating the count of assigned parameters (`Assign`).
    pub assigned_key: String,
    /// Optional metadata key checked against observed low-rank factor ranks when present.
    pub rank_key: Option<String>,
}

/// One buffer of a media request's calls ([`Model::workspace`]): the name a call asks for it by,
/// its element type and its extents. The base lays it out contiguous, row-major.
///
/// Its precedent is a library's workspace: the operator states the bytes it computes in
/// (cuDNN's `cudnnGetConvolutionForwardWorkspaceSize`, cuBLAS's workspace), and the caller owns,
/// allocates and lends them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Workspace {
    pub name: String,
    pub dtype: DType,
    pub extents: Vec<usize>,
    /// What the base writes into the buffer before the request's first call on the rank; `None`
    /// for a buffer the base allocates zeroed.
    pub decoding: Option<Decoding>,
    /// The functions whose calls write the buffer, and those whose calls read what they wrote:
    /// when a reading call runs on ranks the last writing call did not, the base sends them the
    /// buffer from the first rank of that call before the reading call runs. Empty for a buffer
    /// its calls write and read on the same ranks.
    #[serde(default)]
    pub writers: Vec<String>,
    #[serde(default)]
    pub readers: Vec<String>,
}

impl Workspace {
    /// The buffer `name` of `dtype` elements of `extents`, allocated zeroed.
    pub fn new(name: impl Into<String>, dtype: DType, extents: &[usize]) -> Self {
        Self {
            name: name.into(),
            dtype,
            extents: extents.to_vec(),
            decoding: None,
            writers: Vec::new(),
            readers: Vec::new(),
        }
    }

    /// The buffer written by the calls of `writers` and read by those of `readers`
    /// ([`Workspace::writers`]).
    #[must_use]
    pub fn flows(mut self, writers: &[&str], readers: &[&str]) -> Self {
        self.writers = writers.iter().map(|name| (*name).to_owned()).collect();
        self.readers = readers.iter().map(|name| (*name).to_owned()).collect();
        self
    }

    /// The buffer holding `decoding`, whose element type and extents the decoded media must have:
    /// the base refuses the request's call otherwise.
    #[must_use]
    pub fn with_decoding(mut self, decoding: Decoding) -> Self {
        self.decoding = Some(decoding);
        self
    }
}

/// A condition of a media request as the base decodes its container
/// (`crate::request::Condition::decode`, through the base's media decoders): what a buffer of
/// the request holds ([`Workspace::decoding`]). Each variant names the condition by its index in
/// the record's conditions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Decoding {
    /// The condition's frames, `[frames, height, width, 3]` U8 RGB: an image's one frame of its
    /// kept window (`Decode::Image`), or a video's frames (`Decode::Video`).
    Pixels(u32),
    /// The condition's soundtrack, `[2, samples]` F32 planar stereo at the model's sample rate:
    /// an audio track (`Decode::Audio`) or a video's soundtrack.
    Samples(u32),
}

/// A part of a model that a deployment places on ranks by name, as [`Model::blocks`] declares
/// it: the checkpoint components its functions read, the functions it computes, and how its
/// ranks may divide it. A function belongs to one block, and a request's call of it runs on the
/// ranks of that block.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Submodel {
    /// The block's name in the deployment's layout (`[worker_groups.blocks.<name>]`).
    pub name: String,
    /// The checkpoint components (a pipeline's directories, such as `text_encoder`) the block's
    /// functions read; empty for a flat checkpoint's own shards. A rank reads the components of
    /// the blocks that hold it and no other.
    pub components: Vec<String>,
    /// The functions of the model the block computes; empty for every function.
    pub functions: Vec<String>,
    /// How the block's ranks may divide it.
    pub partition: Partition,
}

impl Submodel {
    /// The name of the block of a model that is one part: the whole model.
    pub const MODEL: &'static str = "model";

    /// The whole model as one block: every function over the checkpoint's own shards, its ranks
    /// one model-parallel group along the tensor, pipeline, sequence and expert axes.
    pub fn model() -> Self {
        Self {
            name: Self::MODEL.to_owned(),
            components: Vec::new(),
            functions: Vec::new(),
            partition: Partition::Mesh(vec![
                Axis::Tensor,
                Axis::Pipeline,
                Axis::Sequence,
                Axis::Experts,
            ]),
        }
    }

    /// Whether the block computes `function`.
    pub fn computes(&self, function: &str) -> bool {
        self.functions.is_empty() || self.functions.iter().any(|named| named == function)
    }
}

/// How the ranks of a block may divide it: the partitions the model's numerics admit, of which
/// the deployment states one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Partition {
    /// The block's ranks form one model-parallel group whose degrees lie along these axes of
    /// the mesh: a deployment may state a degree above one on these axes alone, and the block's
    /// ranks number the product of its degrees. A block of one rank holds it whole.
    Mesh(Vec<Axis>),
    /// Every rank of the block holds it whole and computes independent units of a request's
    /// work (a video's temporal units), which the base deals over the block's ranks
    /// (`distribution = "temporal_units"`): each call states its unit (`Forward::with_unit`),
    /// and a call of none runs on the block's first rank. A block of one rank needs no
    /// distribution. A [`Partition::Mesh`] block whose deployment states a distribution is
    /// dealt the same way.
    Units,
}

/// The tensor handles lent with one [`Batch`] across the WebAssembly boundary:
/// `[ids, parents, positions, offsets, logits, draws, sampling, following, draft, draft_rows]`.
///
/// Every host and module caller encoding or decoding `Model::forward` or `Runner::run` uses this
/// type so a change to [`Batch`]'s lent tensors fails to compile at every call site rather than
/// mismatching the decoder at runtime.
pub type BatchHandles = [u32; 10];

/// One step's batch on one rank: the requests a schedule put together, their tokens, and their
/// contexts lent for the step.
#[derive(Debug)]
pub struct Batch<'step, S = ()> {
    /// The token ids of the step, every request's after the previous one's.
    pub ids: &'step Tensor,
    /// Each token's parent among its row's tokens (`[tokens]` I32): `-1` for the row's root or
    /// for a column carrying no proposal, `0..` for a proposed token's parent offset in the row.
    pub parents: &'step Tensor,
    /// The position of each token in its request, `[tokens]`; or, for a step lent the rows of a
    /// context keyed by content whose rows take a position on several rotary axes (an image's
    /// rows: time, row and column), each token's coordinates, `[axes, tokens]`: a token the
    /// context holds no row at takes its position on every axis.
    pub positions: &'step Tensor,
    /// Where each request's tokens begin in `ids`, with the total after the last.
    pub offsets: &'step Tensor,
    /// The tokens of the step whose next token is chosen: each request's last, and every
    /// position a verification step checks.
    pub logits: &'step Tensor,
    /// The step's Philox uniform draws (`[2 + drafts, tokens]` F32): row 0 for sampling, row 1
    /// for verification acceptance, and, in a deployment whose drafter draws its drafts
    /// ([`Drafting::Sampled`]), row `2 + d` the draw of the draft at depth `d` a drafter proposes
    /// after the token the step chooses at the token (`crate::progress`).
    ///
    /// [`Drafting::Sampled`]: crate::progress::Drafting::Sampled
    pub draws: &'step Tensor,
    /// Each request's sampling parameters and seed, from its record.
    pub sampling: &'step Tensor,
    /// The token after each token of the step where the step does not choose it (`[tokens]`
    /// U32, `prepare_inputs`' `following`, [`crate::progress`]): a staged token's next staged
    /// one, and after a prompt chunk's last the prompt token after the chunk, which a context
    /// whose positions depend on the input after them ([`Context::after`]) embeds there.
    /// `u32::MAX` where the step chooses it: a token continued from the device, a prompt's
    /// last.
    ///
    /// [`Context::after`]: crate::context::Context::after
    pub following: &'step Tensor,
    /// `[entries, vocabulary]` F32: the distributions the requests' drafts were drawn from, as
    /// the base keeps them from the step that proposed the drafts ([`Proposal::drawn_from`]) to
    /// the step that verifies them, which hands it to its acceptance as it is lent, with
    /// `draft_rows` ([`AcceptArgs::draft`]). Unbound where the deployment's verification reads
    /// no draft distribution.
    ///
    /// [`AcceptArgs::draft`]: crate::progress::AcceptArgs::draft
    pub draft: &'step Tensor,
    /// `[tokens]` I32: each token's row of `draft`, the distribution it was drawn from; −1 for a
    /// token drawn from none: a row's first, a staged token, a column past its row's proposal.
    pub draft_rows: &'step Tensor,
    /// The batch's requests in its order: what a function reads of their records beyond the
    /// tensors, such as the steps a request computed ([`Request::generated`]) and the fields its
    /// client stated ([`Request::extra`]).
    pub requests: &'step [Request],
    /// The requests' contexts: what earlier steps wrote and what this step writes.
    pub contexts: &'step mut S,
    /// The buffers of a media request's call by their names ([`Model::workspace`]); empty for
    /// every other batch.
    pub(crate) workspace: &'step [(String, Tensor)],
    pub(crate) function: &'step str,
    /// The tokens of the step, which pick the shape it runs at.
    pub(crate) tokens: u32,
    pub(crate) id: u32,
}

impl<S> Batch<'_, S> {
    /// The same batch with one part of its contexts, for a model that wraps another.
    pub fn part<T>(&mut self, part: impl FnOnce(&mut S) -> &mut T) -> Batch<'_, T> {
        Batch {
            ids: self.ids,
            parents: self.parents,
            positions: self.positions,
            offsets: self.offsets,
            logits: self.logits,
            draws: self.draws,
            sampling: self.sampling,
            following: self.following,
            draft: self.draft,
            draft_rows: self.draft_rows,
            requests: self.requests,
            contexts: part(self.contexts),
            workspace: self.workspace,
            function: self.function,
            tokens: self.tokens,
            id: self.id,
        }
    }

    /// The function of the model this step runs.
    pub fn function(&self) -> &str {
        self.function
    }

    /// The tokens of the step.
    pub fn tokens(&self) -> u32 {
        self.tokens
    }

    /// The buffer `name` of the media request this call computes ([`Model::workspace`]): the
    /// base's storage, which the call reads and writes through views of it.
    ///
    /// # Errors
    ///
    /// A name the model's workspace did not state for the request.
    pub fn workspace(&self, name: &str) -> Result<&Tensor> {
        self.workspace
            .iter()
            .find(|(lent, _)| lent == name)
            .map(|(_, tensor)| tensor)
            .ok_or_else(|| crate::Error::new(format!("the base lent no workspace `{name}`")))
    }
}

/// What a step produced. In a message its tensors are their handles.
///
/// `commit` and `propose` are the two facts of a request's progress a function states
/// ([`crate::progress`]): the base applies them on the device before the next step prepares its
/// inputs, and records them on the host once the step's results arrive.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Outputs {
    pub(crate) tokens: Option<Tensor>,
    pub(crate) commit: Option<Tensor>,
    #[serde(default)]
    pub(crate) propose: Option<Proposal>,
    pub(crate) hidden: Option<Tensor>,
    pub(crate) named: Vec<(Cow<'static, str>, Tensor)>,
    /// The rows of the request's buffers a media call finished: `(buffer, first, rows)`.
    #[serde(default)]
    pub(crate) finished: Vec<(Cow<'static, str>, u32, u32)>,
}

/// The tokens a function proposes for each row's next step, which that step takes after the
/// row's next token: `tokens`, `[rows, width]` U32, and `parents`, `[rows, width]` I32, each
/// token's parent among them (−1 for one that follows the next token, `j` for one that follows
/// token `j`): a chain when token `j` follows `j − 1`, a tree otherwise. A row proposes its
/// tokens up to the first past the vocabulary.
///
/// A drafter that draws its tokens ([`Drafting::Sampled`]) also states the distribution each
/// token was drawn from ([`Proposal::drawn_from`]), which the next step's verification judges it
/// by ([`Batch::draft`]): the base keeps it with the proposal between the two steps.
///
/// [`Drafting::Sampled`]: crate::progress::Drafting::Sampled
#[derive(Debug, Serialize, Deserialize)]
pub struct Proposal {
    pub tokens: Tensor,
    pub parents: Tensor,
    /// `[rows, width, vocabulary]` F32: row `r`, column `j` the distribution proposed token `j` of
    /// row `r` was drawn from; `None` for a drafter that proposes its argmax.
    #[serde(default)]
    pub distributions: Option<Tensor>,
}

impl Proposal {
    /// The proposal of `tokens`, `[rows, width]` U32, each with its parent among them in
    /// `parents`, `[rows, width]` I32, chosen without a distribution the verification reads (a
    /// drafter's argmax, a prompt lookup's continuation).
    pub fn new(tokens: Tensor, parents: Tensor) -> Self {
        Self {
            tokens,
            parents,
            distributions: None,
        }
    }

    /// The same proposal, its tokens drawn from `distributions`, `[rows, width, vocabulary]` F32:
    /// row `r`, column `j` the distribution token `j` of row `r` was drawn from, at the request's
    /// sampling temperature, the one the next step's verification reads for it.
    #[must_use]
    pub fn drawn_from(mut self, distributions: Tensor) -> Self {
        self.distributions = Some(distributions);
        self
    }
}

impl Outputs {
    /// The token the function chose at each position of the step. The base appends them to
    /// the requests' records; sampling is the function's own, an operator like any other.
    pub fn tokens(tokens: Tensor) -> Self {
        Self {
            tokens: Some(tokens),
            ..Self::default()
        }
    }

    /// States which positions of the step are committed: one flag a position, in the step's
    /// order. The base keeps the committed positions of every appended context in order and
    /// drops the others, and records the tokens of the committed positions only. Without it
    /// every position is committed.
    pub fn commit(mut self, positions: Tensor) -> Self {
        self.commit = Some(positions);
        self
    }

    /// States the tokens the requests' next steps take after their next tokens ([`Proposal`]):
    /// a verification's drafter proposes the next drafts, a prompt lookup the continuation it
    /// matched. Without it a request's next step takes its next token alone.
    pub fn propose(mut self, proposal: Proposal) -> Self {
        self.propose = Some(proposal);
        self
    }

    /// The proposal, when the function stated one.
    pub fn proposal(&self) -> Option<&Proposal> {
        self.propose.as_ref()
    }

    /// The chosen tokens, when the function stated them.
    pub fn chosen(&self) -> Option<&Tensor> {
        self.tokens.as_ref()
    }

    /// The commit flags, when the function stated them.
    pub fn committed(&self) -> Option<&Tensor> {
        self.commit.as_ref()
    }

    /// Every named output, in the order the function stated them.
    pub fn outputs(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.named
            .iter()
            .map(|(name, tensor)| (name.as_ref(), tensor))
    }

    /// Adds the last hidden state of every token, for a model that wraps this one.
    pub fn hidden(mut self, hidden: Tensor) -> Self {
        self.hidden = Some(hidden);
        self
    }

    /// The last hidden states, when the function stated them.
    pub fn last_hidden(&self) -> Option<&Tensor> {
        self.hidden.as_ref()
    }

    /// Adds an output the base records with each request under `name`; a schedule reads it at
    /// the next step with [`Request::output`].
    pub fn with(mut self, name: &'static str, values: Tensor) -> Self {
        self.named.push((Cow::Borrowed(name), values));
        self
    }

    /// States that rows `first..first + rows` of the request's buffer `buffer` (along its first
    /// axis) hold their final values once this media call ran: no later call of the request
    /// writes them, so the base may read them while the request's later calls run (a video's
    /// frames, which it encodes while the clips after them decode).
    pub fn finishing(mut self, buffer: &'static str, first: u32, rows: u32) -> Self {
        self.finished.push((Cow::Borrowed(buffer), first, rows));
        self
    }

    /// The rows of the request's buffers this call finished ([`Outputs::finishing`]).
    pub fn finished(&self) -> impl Iterator<Item = (&str, u32, u32)> {
        self.finished
            .iter()
            .map(|(buffer, first, rows)| (buffer.as_ref(), *first, *rows))
    }

    /// The output named `name`, when the function stated one.
    pub fn named(&self, name: &str) -> Option<&Tensor> {
        self.named
            .iter()
            .find(|(named, _)| named == name)
            .map(|(_, tensor)| tensor)
    }
}
