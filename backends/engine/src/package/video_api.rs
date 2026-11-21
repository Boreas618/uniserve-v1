//! Engine-local video pipeline contracts bridging Layer 3 Wasm video model packages
//! (`uniserve::video::Video` + `uniserve::model::Model`) to the engine's media runners and rank
//! loading pipeline.
//!
//! Kept strictly inside `engine` so `nn` stays free of model-family video capability traits.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use nn::collective::Split;
use nn::family::SequenceSplit;
use nn::{Checkpoint, PatchFormat, PixelNorm, Result, Sources, Step, WeightLoader};
use proto::config::Quantization;
use proto::video::{
    AudioFormat, Clip, ConditionPiece, ConditionShape, EncoderLayout, LatentShape, Layout, Splice,
    VideoRequest,
};
use tensor::{DType, Tensor};
use uniserve::video::{Phase, Pipeline};

pub(crate) use uniserve::video::{
    ConditionBounds, ConditionMediaKind, Description, LayoutCapacity, RequestKind, VisionTokens,
};

/// The rows the tensor a request's packed prefix is gathered from holds, for a request of
/// `layout`: the prompt's `text_rows` rows, then `condition_rows` condition rows, then one row of
/// zeros that every generated and padding row of the packed sequence gathers.
pub(crate) const fn prefix_rows(layout: &Layout) -> u32 {
    layout.text_rows + layout.condition_rows + 1
}

/// How a video pipeline's encoders read a request's condition media, which execution lays out
/// (`nn::PatchFormat` paired with the pixel and audio formats stated by the package's rules).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MediaFormat {
    /// How the image and video encoders read frame pixels.
    pub(crate) pixels: PixelNorm,
    /// How the text encoder's vision tower reads patch rows.
    pub(crate) patches: PatchFormat,
    /// How the audio encoder reads a soundtrack.
    pub(crate) audio: AudioFormat,
}

/// The collective axes of a partitioned denoiser's forward, in the order execution states their
/// groups (`ops::Context::set_axes`) and the denoiser addresses them (`nn::collective::along`):
/// the Ulysses group of a sequence split, its all-gather group, the tensor group and the stages
/// of the layer split.
pub(crate) const ULYSSES_AXIS: usize = 0;
/// The all-gather group of a denoiser's sequence split ([`ULYSSES_AXIS`]).
pub(crate) const GATHER_AXIS: usize = 1;
/// The tensor group of a denoiser's blocks ([`ULYSSES_AXIS`]).
pub(crate) const TENSOR_AXIS: usize = 2;
/// The stages of a denoiser's layer split ([`ULYSSES_AXIS`]).
pub(crate) const LAYER_AXIS: usize = 3;

/// How a deployment partitions a denoiser over the ranks of its block, and this rank's place:
/// one split per collective axis of its forward ([`ULYSSES_AXIS`] and after).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DenoiserSplit {
    /// The Ulysses split of an all-gather place's rows, and its head projection.
    pub(crate) ulysses: SequenceSplit,
    /// The all-gather split: the intervals the sequence's rows are cut into, one per Ulysses
    /// group, and the one this rank's group holds.
    pub(crate) gather: Split,
    /// The tensor split of every block's heads and feed-forward width.
    pub(crate) tensor: Split,
    /// The layer split: this rank's stage of the block stack.
    pub(crate) layers: Split,
}

impl DenoiserSplit {
    /// No partition: the whole denoiser on one rank.
    pub(crate) const WHOLE: Self = Self {
        ulysses: SequenceSplit::WHOLE,
        gather: Split::WHOLE,
        tensor: Split::WHOLE,
        layers: Split::WHOLE,
    };
}

/// How a deployment splits a video pipeline and sizes it, and this rank's place in the split.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VideoPlacement {
    /// The stages the deployment places on this rank's group; `None` places the whole
    /// pipeline.
    pub(crate) stages: Option<BTreeSet<String>>,
    /// The denoiser's partition and this rank's place in it.
    pub(crate) denoiser: DenoiserSplit,
    /// The text encoder's tensor split.
    pub(crate) tensor: Split,
    /// The element type the deployment computes in.
    pub(crate) dtype: DType,
    /// The rows execution sizes the denoiser's layouts for.
    pub(crate) capacity: LayoutCapacity,
}

/// The tensors one call of a video model's function is lent of one of the model's contexts: its
/// earlier half, what the call reads, and its present half, what it writes.
pub(crate) type Halves<'a> = (Option<&'a Tensor>, Option<&'a Tensor>);

/// What execution lends one call of a video model's function ([`VideoModel::forward`]).
#[derive(Clone, Copy, Default)]
pub(crate) struct Lend<'a> {
    /// The prompt's features, as the text encoder writes them.
    pub(crate) text: Halves<'a>,
    /// The rows the network reads of the request.
    pub(crate) conditioning: Halves<'a>,
    /// The video latents, or a clip's latents and its raster.
    pub(crate) video: Halves<'a>,
    /// The audio latents, or the track's latents and its waveform.
    pub(crate) audio: Halves<'a>,
    /// The batch's token ids, positions, offsets of its sequences, chosen rows and sampling
    /// parameters, those the function reads.
    pub(crate) inputs: [Option<&'a Tensor>; 5],
    /// The record of the call's request; `None` for a call that computes no request.
    pub(crate) record: Option<&'a Fields>,
}

/// The record of the request one call computes: named fields of what execution resolved of the
/// request and the layout it serves it in, and the steps it computed and those that wait.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Fields {
    /// The named fields, each a plain value in its decimal or listed text.
    pub(crate) extra: BTreeMap<String, String>,
    /// The steps of the request's function it computed.
    pub(crate) generated: u32,
    /// The steps that wait.
    pub(crate) pending: u32,
}

impl Fields {
    /// A record of `fields` and no step.
    pub(crate) fn of(fields: &[(&str, String)]) -> Self {
        Self {
            extra: fields
                .iter()
                .map(|(name, value)| ((*name).to_owned(), value.clone()))
                .collect(),
            ..Self::default()
        }
    }
}

/// A video generation pipeline family registered by a deployment package.
pub(crate) trait VideoFamily: Send + Sync {
    /// Composes the checkpoint a deployment names from `sources` and reads and normalizes its
    /// configuration, once, from its sidecars.
    fn open(
        &self,
        sources: &Sources,
        quantization: &Quantization,
    ) -> Result<(Checkpoint, Box<dyn VideoCheckpoint>)>;
}

/// A video generation checkpoint, read but not loaded.
pub(crate) trait VideoCheckpoint: Send + Sync {
    /// The checkpoint's pipeline as execution runs it.
    fn pipeline(&self) -> Pipeline;

    /// The condition rows a layout of the denoiser a rank placing `stages` loads holds when the
    /// deployment states no condition capacity.
    fn condition_rows(&self, stages: Option<&BTreeSet<String>>) -> Result<u32>;

    /// Loads the pipeline's share of `checkpoint` for `placement`, reaching weights through
    /// `loader`.
    fn load(
        &self,
        checkpoint: &Checkpoint,
        loader: &mut WeightLoader<'_>,
        placement: &VideoPlacement,
    ) -> Result<Arc<dyn VideoModel>>;
}

/// A loaded video generation pipeline, as execution sizes and serves it.
pub(crate) trait VideoModel: Send + Sync {
    fn serves(&self, phase: Phase) -> bool;
    /// The kernels the base's calls on the pipeline's behalf resolve in: what a computation with
    /// the pipeline enters (`ops::packages::enter`).
    fn packages(&self) -> std::sync::Arc<dyn ops::Packages>;
    fn capacity(&self) -> LayoutCapacity;
    fn text_width(&self) -> u32;
    fn conditioning_width(&self) -> Option<u32>;
    fn sample_type(&self) -> DType;
    fn raster_type(&self) -> DType;
    fn waveform_type(&self) -> DType;
    fn audio_rate(&self) -> u32;
    fn frame_rate(&self) -> u32;
    fn decode_window(&self) -> u32;
    fn format(&self) -> Result<MediaFormat>;
    fn timeline(&self, seconds: f64) -> Result<u32>;
    fn video_units(&self, frames: u32) -> Result<Vec<u32>>;
    fn condition_bounds(&self) -> ConditionBounds;
    fn resolutions(&self) -> Result<Vec<(u32, u32)>>;
    fn timelines(&self, seconds: f64) -> Result<Vec<u32>>;
    fn requests(&self) -> Vec<RequestKind>;
    fn capacity_unit(&self) -> Result<u32>;
    fn condition_rows(&self, conditions: &[ConditionShape], resolution: (u32, u32)) -> Result<u32>;
    fn largest_conditions(
        &self,
        resolution: (u32, u32),
        frames: u32,
        rows: u32,
    ) -> Result<Vec<ConditionShape>>;
    fn vision_tokens(&self) -> Result<VisionTokens>;
    fn vision_grid(&self, width: u32, height: u32) -> Result<[u32; 3]>;
    fn description(&self, sizes: &[(u32, u32)]) -> Result<Description>;
    fn encoder_layout(&self, tokens: u32, images: &[[u32; 3]]) -> Result<EncoderLayout>;
    fn layout(&self, request: &VideoRequest) -> Result<Layout>;
    fn schedule(&self, request: &VideoRequest) -> Result<Vec<Step>>;
    fn condition_pieces(&self, request: &VideoRequest) -> Result<Vec<ConditionPiece>>;
    fn latent_rows(&self, layout: &Layout) -> Result<Option<Tensor>>;
    fn clip_start(&self, clip: u32) -> Result<u32>;
    fn layout_of(&self, clip: Clip) -> Result<Layout>;
    fn pcm_window(&self, audio: &LatentShape) -> Result<(u64, u32)>;
    fn pixel_norm(&self) -> PixelNorm;
    fn splices(&self, frames: u32) -> Result<Vec<Splice>>;
    fn forward(&self, function: &str, lend: Lend<'_>) -> Result<Vec<(String, Tensor)>>;
    /// Kernel module keys requested while opening the pipeline on the meta backend.
    fn open_keys(&self) -> &crate::modules::kernels::Keys;
}
