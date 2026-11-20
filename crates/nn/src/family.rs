//! Model families: what a concrete model supplies to execution and to request processing.
//!
//! A model crate exports one [`Family`] value, and the executable registers it once: execution
//! resolves a checkpoint to the family that claims its declared class ([`Registry`]) and from
//! then on dispatches by capability alone ([`Family::model`]); request processing reads only the
//! family's request side ([`Family::request`], a [`processing::Family`]) from a registry built
//! of the same list, and links no numerical crate. The two kinds of model differ in what they
//! compute:
//!
//! - a causal language model ([`Model::Text`]) is the `Model` a package registers for the
//!   checkpoint's architecture (a built-in package of the base or the deployment's own), which
//!   execution serves with prefill and decode forwards over the contexts it declares;
//! - a [`VideoFamily`] loads a video generation pipeline ([`VideoModel`]): a text encoder, a
//!   denoiser, decoders and the media format of its conditions, which execution serves as the
//!   calls of one diffusion request.
//!
//! The interface is numerical. A family reads its checkpoint and states its mathematical facts
//! (widths, cache shape, frame rule, the layout of a request and the extents of its conditions);
//! it receives the deployment's mathematical partition ([`Split`], [`SequenceSplit`],
//! [`DenoiserSplit`]) and the rows execution sizes its layouts for ([`LayoutCapacity`]), and it
//! holds no runtime object: execution owns the devices, streams, memory, graphs, the buckets it
//! captures and warms, and scheduling.
//!
//! ## One shape for every family
//!
//! Execution opens a [`Checkpoint`] and gives it to the family (a video family composes its
//! checkpoint from the deployment's [`Sources`] itself, [`VideoFamily::open`]): `open` reads and
//! normalizes the configuration once, from the checkpoint's own sidecars, into the opened
//! checkpoint value that holds it, and interprets the deployment's precision policy
//! (`quantization`) against it, so a
//! policy the family does not serve for that checkpoint is refused before any weight is read;
//! `load` builds the deployment's share from that configuration, the same checkpoint and a
//! loader, and takes no path. Nothing between the two reads a configuration file again.
//! The loader decides what a load is: over a store of a device it loads the model execution
//! serves, over [`CpuWeights`](crate::CpuWeights) the model a host check computes, and a meta
//! loader the model of a profile run, by the same `load`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use proto::config::Quantization;
use proto::module::Phase;
use proto::video::{LatentShape, Layout};
use tensor::{DType, Tensor};

use crate::capability::{
    Clip, ConditionPiece, ConditionShape, EncoderLayout, MediaFormat, PixelNorm, Splice, Step,
    VideoRequest,
};
use crate::collective::Split;
use crate::quantization::Declaration;
use crate::{Checkpoint, Result, Sources, WeightLoader};

pub use uniserve::video::{
    ConditionBounds, ConditionMedia, Description, LayoutCapacity, RequestKind, VisionTokens,
};

/// One model family a build serves: what execution loads of its checkpoints, beside how they
/// declare it and what request processing serves ([`processing::Family`]).
#[derive(Clone)]
pub struct Family {
    /// How the family's checkpoints declare it and what request processing serves of it.
    pub request: processing::Family,
    /// What execution loads of a checkpoint.
    pub model: Model,
}

impl Family {
    /// The family's stable identifier, as the daemon reports it.
    pub fn id(&self) -> &'static str {
        self.request.id
    }
}

/// The model a family's checkpoints load to.
#[derive(Clone)]
pub enum Model {
    /// A causal language model, which the model package registered for the checkpoint's
    /// architecture computes.
    Text,
    /// A video generation pipeline.
    Video(Arc<dyn VideoFamily>),
}

impl std::fmt::Debug for Family {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.request.fmt(formatter)
    }
}

impl PartialEq for Family {
    /// Families are one value each: equal when they are the same family.
    fn eq(&self, other: &Self) -> bool {
        self.request == other.request
    }
}

impl Eq for Family {}

/// The families an executable loads, each claiming the classes its checkpoints declare.
///
/// The claims are request processing's registry ([`processing::Registry`]) of the same families,
/// so both sides resolve a checkpoint by one rule.
#[derive(Clone, Debug, Default)]
pub struct Registry {
    families: Vec<Family>,
    claims: processing::Registry,
}

impl Registry {
    /// A registry of `families`.
    ///
    /// # Errors
    ///
    /// Fails, naming the class, when two families claim one class: a checkpoint of it would
    /// resolve to either.
    pub fn new(families: impl IntoIterator<Item = Family>) -> Result<Self> {
        let families: Vec<Family> = families.into_iter().collect();
        let claims = processing::Registry::new(families.iter().map(|family| family.request))
            .map_err(|error| crate::Error::Unsupported(error.to_string()))?;
        Ok(Self { families, claims })
    }

    /// The family a checkpoint declares by its class: a transformers checkpoint's
    /// `architectures[0]`, or a diffusers pipeline's `_class_name`.
    pub fn by_class(&self, class: &str) -> Option<Family> {
        let claimed = self.claims.by_class(class)?;
        self.families
            .iter()
            .find(|family| family.request == claimed)
            .cloned()
    }

    /// Every family, in registration order.
    pub fn families(&self) -> &[Family] {
        &self.families
    }
}

/// The expert slots of each routed layer, by module path: entry `i` is the checkpoint expert
/// held in slot `i`. A layer it does not name keeps the checkpoint's order.
pub type ExpertOrder = BTreeMap<String, Vec<u32>>;

/// How a deployment splits a causal language model, and this rank's place in the split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextPlacement {
    /// The tensor-parallel split of every layer.
    pub tensor: Split,
    /// The pipeline split of the decoder stack: this rank's stage holds its share of the
    /// layers, in order, and passes its rows to the next stage over the forward's group.
    pub pipeline: Split,
    /// The Ulysses sequence split of every layer's rows: this rank's member holds its share of
    /// a batch's rows and attends its share of the heads of every row.
    pub sequence: SequenceSplit,
    /// The expert group's split of the routed experts: this rank holds one window of every
    /// routed layer's slots, and the group's exchange carries each token's routes to the ranks
    /// that hold their experts.
    pub experts: Split,
    /// Whether the tensor split divides the routed experts whole instead of every expert's
    /// intermediate width: rank `r` of `P` holds the slots `[r·E/P, (r + 1)·E/P)` of every
    /// routed layer, each expert at its full width, runs them over every token of the batch,
    /// and the tensor group's all-reduce sums the ranks' outputs, routes to other ranks'
    /// experts contributing nothing. No exchange moves a token, so the expert group's split
    /// is then whole. A tensor split of one rank holds every expert whole either way.
    pub tensor_experts: bool,
    /// Whether the deployment speculates with the checkpoint's own drafter, so its layers load
    /// beside the model's; a deployment that does not leaves them unread.
    pub drafter: bool,
    /// Whether the deployment serves the vision tower the checkpoint's configuration declares,
    /// so the tower's weights load beside the model's and its processor files are read; a
    /// deployment that does not, or a checkpoint that declares no tower, leaves them unread. No deployment option states it: execution serves every
    /// tower a checkpoint declares.
    pub vision: bool,
    /// The tokens a step of the deployment drafts beyond the one it commits, zero for a
    /// deployment that does not speculate.
    pub draft_tokens: u32,
}

impl TextPlacement {
    /// One rank holding the whole model: no split along any axis, no drafter, no vision tower.
    pub const WHOLE: Self = Self {
        tensor: Split::WHOLE,
        pipeline: Split::WHOLE,
        sequence: SequenceSplit::WHOLE,
        experts: Split::WHOLE,
        tensor_experts: false,
        drafter: false,
        vision: false,
        draft_tokens: 0,
    };
}

/// The token ids before each token a model's layers read beside the embeddings, as the model
/// states them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenHistory {
    /// The ids before a token its layers read, at least one: an n-gram embedding of order `n`
    /// reads `n − 1`.
    pub width: u32,
    /// The id that stands for a position before the request's first token, as the checkpoint
    /// states it for the layers that read the history.
    pub fill: u32,
}

/// The routed experts of a causal language model, as an expert exchange carries them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertShape {
    /// Routed experts of each layer.
    pub experts: u32,
    /// The width of one expert's intermediate projection.
    pub intermediate: u32,
    /// Experts each row is routed to.
    pub top: u32,
    /// Whether the experts are read packed, so a step encodes its activations before the exchange.
    pub encoded: bool,
}

/// A video generation pipeline family.
pub trait VideoFamily: Send + Sync {
    /// Composes the checkpoint a deployment names from `sources` and reads and normalizes its
    /// configuration, once, from its sidecars; returns the composed checkpoint and its reading.
    ///
    /// Composition is the family's checkpoint mapping: which components its pipeline has, and
    /// which source each comes from (the checkpoint, the base release it continues, an adapter
    /// fused into one of its stages), as the checkpoint's index and manifests declare it. The
    /// deployment's precision policy `quantization` is interpreted against what the checkpoint
    /// declares.
    ///
    /// # Errors
    ///
    /// Fails when the sources do not compose to a checkpoint this family serves (a component
    /// absent from its declared source, a base or an adapter the checkpoint does not take), when
    /// the configuration cannot be read or states a pipeline this family cannot build, or when
    /// the policy is one the family does not serve for this checkpoint.
    fn open(
        &self,
        sources: &Sources,
        quantization: &Quantization,
    ) -> Result<(Checkpoint, Box<dyn VideoCheckpoint>)>;
}

/// A video generation checkpoint, read but not loaded.
pub trait VideoCheckpoint: Send + Sync {
    /// The checkpoint's pipeline as execution runs it: its phases, its products and the blocks
    /// a deployment may place, each block under the name a deployment file places it by
    /// ([`uniserve::video::Pipeline`]). A checkpoint may hold several networks that serve one phase, of
    /// which a deployment places one.
    fn pipeline(&self) -> uniserve::video::Pipeline;

    /// The condition rows a layout of the denoiser a rank placing `stages` loads (`None` places
    /// the whole pipeline) holds when the deployment states no condition capacity: the rows of
    /// the conditions the network's tasks are sized for at the largest resolution the checkpoint
    /// generates, in whole capacity units; one unit for a network whose requests carry none.
    ///
    /// Execution chooses the capacity it loads the denoiser for ([`LayoutCapacity`]): the
    /// deployment's, or this one.
    ///
    /// # Errors
    ///
    /// Fails when `stages` places no network the checkpoint holds, or when the whole pipeline
    /// holds two networks a deployment chooses between.
    fn condition_rows(&self, stages: Option<&BTreeSet<String>>) -> Result<u32>;

    /// How each component of the checkpoint reads its weights, by the component's name: the
    /// declaration its loader is given, the calibration its export states or the projections the
    /// deployment's precision converts at load ([`crate::quantization`]). A component it names
    /// not is read in its own dense representation.
    fn declarations(&self) -> BTreeMap<String, Declaration> {
        BTreeMap::new()
    }

    /// Loads the pipeline's share of `checkpoint`, the checkpoint [`VideoFamily::open`] read, for
    /// `placement`, its weights reached through `loader`.
    ///
    /// # Errors
    ///
    /// Fails when the placement does not divide the pipeline, places no network the checkpoint
    /// holds, or a weight cannot be loaded.
    fn load(
        &self,
        checkpoint: &Checkpoint,
        loader: &mut WeightLoader<'_>,
        placement: &VideoPlacement,
    ) -> Result<Arc<dyn VideoModel>>;
}

/// How a deployment splits a video pipeline and sizes it, and this rank's place in the split.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoPlacement {
    /// The stages the deployment places on this rank's group; `None` places the whole
    /// pipeline.
    pub stages: Option<BTreeSet<String>>,
    /// The denoiser's partition and this rank's place in it.
    pub denoiser: DenoiserSplit,
    /// The text encoder's tensor split.
    pub tensor: Split,
    /// The element type the deployment computes in.
    pub dtype: DType,
    /// The rows execution sizes the denoiser's layouts for.
    pub capacity: LayoutCapacity,
}

/// The collective axes of a partitioned denoiser's forward, in the order execution states their
/// groups (`ops::Context::set_axes`) and the denoiser addresses them ([`crate::collective::along`]):
/// the Ulysses group of a sequence split, its all-gather group, the tensor group and the stages
/// of the layer split. An axis of one rank has no group, and nothing addresses it.
pub const ULYSSES_AXIS: usize = 0;
/// The all-gather group of a denoiser's sequence split ([`ULYSSES_AXIS`]).
pub const GATHER_AXIS: usize = 1;
/// The tensor group of a denoiser's blocks ([`ULYSSES_AXIS`]).
pub const TENSOR_AXIS: usize = 2;
/// The stages of a denoiser's layer split ([`ULYSSES_AXIS`]).
pub const LAYER_AXIS: usize = 3;

/// A Ulysses sequence split: the members that trade their shares of a sequence's rows for their
/// shares of the heads of every row around each attention, this rank's place among them, and
/// how a member's merged head projections reach it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequenceSplit {
    /// Members the sequence is split over, and this rank's position.
    pub split: Split,
    /// How a member's merged head projections reach it.
    pub projection: Projection,
}

impl SequenceSplit {
    /// No split: the sequence is this rank's own.
    pub const WHOLE: Self = Self {
        split: Split::WHOLE,
        projection: Projection::Exchange,
    };
}

/// How a deployment partitions a denoiser over the ranks of its block, and this rank's place:
/// one split per collective axis of its forward ([`ULYSSES_AXIS`] and after).
///
/// A block's ranks number the product of four degrees, and a rank's place in the block's order
/// is its coordinate on each, the Ulysses degree varying fastest, then the tensor degree, then
/// the all-gather degree, the layer degree slowest:
///
/// - the **sequence split** ([`Self::sequence`]) divides the packed rows into one contiguous
///   interval per place: each all-gather place ([`Self::gather`]) holds an interval of the
///   sequence, which its Ulysses group ([`Self::ulysses`]) splits further and trades for heads
///   around each attention, and the groups gather each other's keys and values;
/// - the **tensor split** ([`Self::tensor`]) divides every block's heads and feed-forward width;
/// - the **layer split** ([`Self::layers`]) gives each stage consecutive blocks of the stack,
///   the earlier stages one block more when the blocks do not divide evenly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenoiserSplit {
    /// The Ulysses split of an all-gather place's rows, and its head projection.
    pub ulysses: SequenceSplit,
    /// The all-gather split: the intervals the sequence's rows are cut into, one per Ulysses
    /// group, and the one this rank's group holds.
    pub gather: Split,
    /// The tensor split of every block's heads and feed-forward width.
    pub tensor: Split,
    /// The layer split: this rank's stage of the block stack.
    pub layers: Split,
}

impl DenoiserSplit {
    /// No partition: the whole denoiser on one rank.
    pub const WHOLE: Self = Self {
        ulysses: SequenceSplit::WHOLE,
        gather: Split::WHOLE,
        tensor: Split::WHOLE,
        layers: Split::WHOLE,
    };

    /// This rank's split of each collective axis of the denoiser's forward, indexed by
    /// [`ULYSSES_AXIS`], [`GATHER_AXIS`], [`TENSOR_AXIS`] and [`LAYER_AXIS`]: the places an
    /// execution context states as the forward's axes.
    pub const fn axes(&self) -> [Split; 4] {
        let mut axes = [Split::WHOLE; 4];
        axes[ULYSSES_AXIS] = self.ulysses.split;
        axes[GATHER_AXIS] = self.gather;
        axes[TENSOR_AXIS] = self.tensor;
        axes[LAYER_AXIS] = self.layers;
        axes
    }

    /// The places of the sequence split (the Ulysses degree times the all-gather degree) and
    /// this rank's, the Ulysses place varying fastest: the interval of the packed rows the rank
    /// holds.
    pub const fn sequence(&self) -> Split {
        self.gather.nest(self.ulysses.split)
    }
}

/// How the members of a sequence split reach their merged head projections, which decides the
/// weights a member holds and the communication its attention runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    /// Every member gathers every member's rows and projects its own head shard with
    /// head-partitioned weights: one all-gather of the normalized rows per layer.
    Gather,
    /// Every member projects its own rows for all heads with whole weights and sends each member
    /// its block: one all-to-all per projection.
    Exchange,
}

/// The tensors one call of a video model's function is lent of one of the model's contexts: its
/// earlier half, what the call reads, and its present half, what it writes.
pub type Halves<'a> = (Option<&'a Tensor>, Option<&'a Tensor>);

/// What execution lends one call of a video model's function ([`VideoModel::forward`]): the
/// halves of each context the model declares, the batch's index tensors and the record of the
/// call's request. Every tensor is execution's memory, borrowed for the call alone.
#[derive(Clone, Copy, Default)]
pub struct Lend<'a> {
    /// The prompt's features, as the text encoder writes them.
    pub text: Halves<'a>,
    /// The rows the network reads of the request.
    pub conditioning: Halves<'a>,
    /// The video latents, or a clip's latents and its raster.
    pub video: Halves<'a>,
    /// The audio latents, or the track's latents and its waveform.
    pub audio: Halves<'a>,
    /// The batch's token ids, positions, offsets of its sequences, chosen rows and sampling
    /// parameters, those the function reads.
    pub inputs: [Option<&'a Tensor>; 5],
    /// The record of the call's request: the fields execution resolved of it, and the steps it
    /// computed and those that wait; `None` for a call that computes no request.
    pub record: Option<&'a Fields>,
}

/// The record of the request one call computes: named fields of what execution resolved of the
/// request and the layout it serves it in, and the steps it computed and those that wait.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fields {
    /// The named fields, each a plain value in its decimal or listed text.
    pub extra: BTreeMap<String, String>,
    /// The steps of the request's function it computed.
    pub generated: u32,
    /// The steps that wait.
    pub pending: u32,
}

impl Fields {
    /// A record of `fields` and no step.
    pub fn of(fields: &[(&str, String)]) -> Self {
        Self {
            extra: fields
                .iter()
                .map(|(name, value)| ((*name).to_owned(), value.clone()))
                .collect(),
            ..Self::default()
        }
    }
}

/// A loaded video generation pipeline, as execution sizes and serves it: the rules of its
/// requests and of their media, and its functions, which execution calls by name
/// ([`VideoModel::forward`]).
///
/// A rank serves the stages its blocks place ([`VideoModel::serves`]); execution binds the
/// runners of those stages and states to its scheduler the calls they serve. Every function a
/// stage runs is one call of `forward` over the contexts execution lends it.
pub trait VideoModel: Send + Sync {
    /// Whether this rank computes the functions of `phase`: its blocks place that stage.
    fn serves(&self, phase: Phase) -> bool;

    /// The rows the denoiser's layouts are sized for, as the rank was loaded for them.
    fn capacity(&self) -> LayoutCapacity;

    /// The width of the conditioning rows the text encoder writes.
    fn text_width(&self) -> u32;

    /// The width of the conditioning rows the network reads, when it differs from the text
    /// encoder's: the encoder's rows are then projected by the latent preparation.
    fn conditioning_width(&self) -> Option<u32>;

    /// The element type the denoiser's trajectory and noise are kept in.
    fn sample_type(&self) -> DType;

    /// The element type of a decoded raster.
    fn raster_type(&self) -> DType;

    /// The element type of a decoded waveform.
    fn waveform_type(&self) -> DType;

    /// The soundtrack's sample rate, in samples per second.
    fn audio_rate(&self) -> u32;

    /// The output's frame rate, in frames per second.
    fn frame_rate(&self) -> u32;

    /// The frames one decode call produces: the video decoder's window.
    fn decode_window(&self) -> u32;

    /// How the pipeline's encoders read a request's condition media, which execution lays out.
    ///
    /// # Errors
    ///
    /// Fails when the configuration states no format for the deployment's element type.
    fn format(&self) -> Result<MediaFormat>;

    /// The frames of the least legal timeline that lasts at least `seconds`; a duration shorter
    /// than the shortest timeline lasts the shortest.
    ///
    /// # Errors
    ///
    /// Fails when `seconds` is no positive duration.
    fn timeline(&self, seconds: f64) -> Result<u32>;

    /// The frames of each decode unit of a `frames`-frame timeline, in order.
    ///
    /// # Errors
    ///
    /// Fails when `frames` is no legal timeline.
    fn video_units(&self, frames: u32) -> Result<Vec<u32>>;

    /// The extents one request's conditions may reach on this rank.
    fn condition_bounds(&self) -> ConditionBounds;

    /// The rasters the pipeline generates, `(width, height)` in pixels, of which a deployment
    /// serves some.
    ///
    /// # Errors
    ///
    /// Fails when the checkpoint's resolution rule states no raster of an aspect it names.
    fn resolutions(&self) -> Result<Vec<(u32, u32)>>;

    /// The timelines a request lasting at most `seconds` may take, ascending: every legal frame
    /// count from the shortest a request is admitted at to the least that lasts `seconds`.
    ///
    /// # Errors
    ///
    /// Fails when `seconds` is no positive duration.
    fn timelines(&self, seconds: f64) -> Result<Vec<u32>>;

    /// The kinds of request the placed denoiser serves, in the checkpoint's order of its tasks;
    /// on a rank that places no network, those of every network the checkpoint holds.
    fn requests(&self) -> Vec<RequestKind>;

    /// The rows a layout's text and condition capacities are whole multiples of.
    ///
    /// # Errors
    ///
    /// Fails when this rank places no denoiser.
    fn capacity_unit(&self) -> Result<u32>;

    /// The denoiser rows `conditions` take in a layout of a request at the resolution `resolution`
    /// (`(width, height)` in pixels), as request processing packs them: a request whose
    /// conditions take these rows rides a condition rung of at least as many.
    ///
    /// # Errors
    ///
    /// Fails when this rank places no denoiser, or when the checkpoint states no rule to prepare
    /// a condition of the set.
    fn condition_rows(&self, conditions: &[ConditionShape], resolution: (u32, u32)) -> Result<u32>;

    /// The largest conditions whose extents follow the client's media ([`ConditionMedia::Client`])
    /// that `rows` condition rows hold, for a request at `resolution` lasting at most `frames`
    /// frames: one of each form the pipeline takes (an image, a video with its soundtrack, a
    /// track alone) that the rows hold any of.
    ///
    /// They bound what an opening of a layout of `rows` rows encodes: none of its conditions is
    /// larger in pixels, in frames or in samples than the one of its form here. Empty for a
    /// pipeline whose requests carry no such condition.
    ///
    /// # Errors
    ///
    /// Fails when this rank places no denoiser.
    fn largest_conditions(
        &self,
        resolution: (u32, u32),
        frames: u32,
        rows: u32,
    ) -> Result<Vec<ConditionShape>>;

    /// How a prompt presents a vision block to the text encoder.
    ///
    /// # Errors
    ///
    /// Fails when the checkpoint states no rule to size a vision block, or its text encoder no
    /// vision tower.
    fn vision_tokens(&self) -> Result<VisionTokens>;

    /// The patch grid `[time, rows, columns]` a frame of `width x height` pixels presents in a
    /// prompt: a keyframe's, as the text encoder's processor sizes it.
    ///
    /// # Errors
    ///
    /// Fails when the checkpoint states no rule to size a vision block, or the processor refuses
    /// the raster.
    fn vision_grid(&self, width: u32, height: u32) -> Result<[u32; 3]>;

    /// What the placed denoiser serves at the deployment's `sizes` (`(width, height)` in pixels),
    /// within the capacity it was loaded for, as the deployment's request processing admits
    /// requests against it.
    ///
    /// # Errors
    ///
    /// Fails when this rank places no denoiser, or `sizes` states a size the pipeline does not
    /// generate.
    fn description(&self, sizes: &[(u32, u32)]) -> Result<Description>;

    /// The shape an encode of a prompt of `tokens` tokens presenting images of the patch grids
    /// `images` (`[time, rows, columns]` each) has, which the encoder's runner captures by.
    ///
    /// # Errors
    ///
    /// Fails when the rules state no shape for those inputs.
    fn encoder_layout(&self, tokens: u32, images: &[[u32; 3]]) -> Result<EncoderLayout>;

    /// The latent layout `request` is served in.
    ///
    /// # Errors
    ///
    /// Fails when the request is not one the rank's denoiser serves.
    fn layout(&self, request: &VideoRequest) -> Result<Layout>;

    /// The denoising steps of `request`, in order.
    ///
    /// # Errors
    ///
    /// Fails when the rules state no schedule for the request.
    fn schedule(&self, request: &VideoRequest) -> Result<Vec<Step>>;

    /// The pieces of `request`'s conditions in packed order, each with its rows, its draw and
    /// the media it reads.
    ///
    /// # Errors
    ///
    /// Fails when the network takes no condition the request states.
    fn condition_pieces(&self, request: &VideoRequest) -> Result<Vec<ConditionPiece>>;

    /// The trajectory row of each latent of `layout`'s clip, in the clip's order, as a `U32`
    /// tensor, when the clip's latents do not lie in the trajectory's own order; `None` when they
    /// do.
    ///
    /// # Errors
    ///
    /// Fails when the rules state no rows for the layout.
    fn latent_rows(&self, layout: &Layout) -> Result<Option<Tensor>>;

    /// The first latent frame of decode clip `clip` in the trajectory.
    ///
    /// # Errors
    ///
    /// Fails when the rules state no clip of that index.
    fn clip_start(&self, clip: u32) -> Result<u32>;

    /// The latent layout of a decode clip's raster.
    ///
    /// # Errors
    ///
    /// Fails when the rules state no layout for the clip.
    fn layout_of(&self, clip: Clip) -> Result<Layout>;

    /// The waveform a track of latents `audio` decodes to: its samples and its channels.
    ///
    /// # Errors
    ///
    /// Fails when the pipeline writes no waveform.
    fn pcm_window(&self, audio: &LatentShape) -> Result<(u64, u32)>;

    /// How a decoded raster's values relate to pixel intensities.
    fn pixel_norm(&self) -> PixelNorm;

    /// The splices of a `frames`-frame timeline: per decode clip, the frames it keeps and the
    /// frames it fades against its predecessor.
    ///
    /// # Errors
    ///
    /// Fails when `frames` is no legal timeline.
    fn splices(&self, frames: u32) -> Result<Vec<Splice>>;

    /// Computes the model's function `function` over what `lend` lends, under the execution
    /// context installed on the thread: the function writes the present halves it is lent and
    /// returns the named outputs it states beside them, which execution holds from then on.
    ///
    /// # Errors
    ///
    /// A function the model does not compute, inputs that do not describe what it reads, or
    /// what the model refuses.
    fn forward(&self, function: &str, lend: Lend<'_>) -> Result<Vec<(String, Tensor)>>;
}

#[cfg(test)]
mod tests {
    use processing::{ChatProfile, Serving};

    use super::*;

    const CHAT: Family = Family {
        request: processing::Family {
            id: "chat",
            root: processing::RootFile::Config,
            classes: &["ChatForCausalLM"],
            serving: Serving::Chat(ChatProfile {
                reasoning: None,
                tool_calls: None,
                images: None,
                checkpoint: processing::ChatCheckpoint {
                    context_length: &["max_position_embeddings"],
                    chat_template: processing::ChatTemplate::FileOrTokenizerConfig(
                        "chat_template.jinja",
                    ),
                },
            }),
        },
        model: Model::Text,
    };

    /// A checkpoint resolves to the numerical family whose request side claims its class.
    #[test]
    fn a_family_is_found_by_its_declared_class() {
        let registry = Registry::new([CHAT]).unwrap();
        assert_eq!(registry.by_class("ChatForCausalLM"), Some(CHAT));
        assert_eq!(registry.by_class("chat_model"), None);
    }

    /// Two families that claim one class are refused, as request processing refuses them.
    #[test]
    fn two_families_may_not_claim_one_class() {
        let second = Family {
            request: processing::Family {
                id: "second",
                ..CHAT.request
            },
            ..CHAT
        };
        let error = Registry::new([CHAT, second]).unwrap_err();
        assert!(error.to_string().contains("ChatForCausalLM"), "{error}");
    }

    #[test]
    fn video_family_drops_when_last_handle_is_released() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct Tracked(Arc<AtomicBool>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        impl VideoFamily for Tracked {
            fn open(
                &self,
                _: &Sources,
                _: &proto::config::Quantization,
            ) -> Result<(Checkpoint, Box<dyn VideoCheckpoint>)> {
                Err(crate::Error::Unsupported("tracked".to_owned()))
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let family = Family {
            request: CHAT.request,
            model: Model::Video(Arc::new(Tracked(Arc::clone(&dropped)))),
        };
        let cloned = family.clone();
        drop(family);
        assert!(!dropped.load(Ordering::Acquire));
        drop(cloned);
        assert!(dropped.load(Ordering::Acquire));
    }
}
