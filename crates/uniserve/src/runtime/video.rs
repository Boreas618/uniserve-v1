//! Video generation: what a video model states beside its [`Model`](crate::model::Model)'s
//! functions, and the vocabulary the base serves a video request in.
//!
//! A video model's `forward` computes the functions of its pipeline (encode a prompt, prepare
//! the latents and the conditioning, denoise one step, decode a clip or a track, splice a clip
//! into its timeline). Everything the base decides before and between those calls is the
//! model's arithmetic too, and the model states it through [`Video`], registered beside its
//! model under the same architecture ([`crate::register::video`]):
//!
//! - **its checkpoint**: which source of the deployment holds each component of the pipeline
//!   ([`Video::compose`]: the checkpoint itself, the base release it continues, an adapter fused
//!   into one component), the pipeline's phases, products and blocks ([`Video::pipeline`]), and
//!   the condition rows a layout holds when the deployment states none
//!   ([`Video::condition_capacity`]);
//! - **its requests**: the resolutions it generates, the timelines a duration admits, the kinds
//!   of request its network serves, the rows a request's conditions take, the layout and the
//!   schedule of one request, the pieces its conditions are prepared in, and the description its
//!   request processing admits requests against;
//! - **its media**: how its encoders read a condition's media ([`MediaFormat`]), how a prompt
//!   presents a vision block, where a decode reads its latents and writes its frames, and how
//!   the decoded clips splice into one timeline.
//!
//! Every value here is a plain message: a rule takes and returns numbers, never a tensor, a
//! request identity or a runtime object. The base reads the configuration a rule needs once, in
//! [`Video::open`], and from then on calls the opened rules as often as it lays requests out.
//! The types below are the base's own: the engine's scheduler, runners and capture enumerate
//! requests in them, and its native modules re-export them.

use std::any::Any;
use std::marker::PhantomData;

use serde::{Deserialize, Serialize};

use crate::checkpoint::Checkpoint;
use crate::interface::{Interface, output, unknown};
use crate::options::Quantization;
use crate::tensor::DType;
use crate::{Error, Result, abi};

pub use crate::phase::Phase;
pub use media::{ConditionRole, Resolution};

/// Decoded condition media vocabulary shared across request processing, `proto::video`, and workers.
pub mod media {
    use serde::{Deserialize, Serialize};

    /// A video raster in pixels.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
    pub struct Resolution {
        /// Width in pixels.
        pub width: u32,
        /// Height in pixels.
        pub height: u32,
    }

    /// How a condition relates to the generated video.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ConditionRole {
        /// A keyframe anchoring the first generated frame.
        FirstFrame,
        /// A keyframe anchoring the last generated frame.
        LastFrame,
        /// A reference conditioning the generation as a whole.
        Reference,
    }

    impl ConditionRole {
        /// Whether the condition anchors a generated frame.
        pub const fn is_keyframe(self) -> bool {
            matches!(self, Self::FirstFrame | Self::LastFrame)
        }
    }

    /// A decoded still image put on a raster: resized with LANCZOS to `resized`,
    /// then the `size` window whose top-left corner is (`left`, `top`) kept.
    ///
    /// A stretched image is resized straight to its raster (`resized == size`,
    /// no offset); a cover-cropped keyframe is resized past the resolution and
    /// centred.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct ImageFit {
        /// Size the decoded image is resized to.
        pub resized: Resolution,
        /// Left edge of the kept window in the resized image.
        pub left: u32,
        /// Top edge of the kept window in the resized image.
        pub top: u32,
        /// The kept raster, which the video encoder encodes.
        pub size: Resolution,
    }

    /// The frames of a reference video the media reader produces.
    ///
    /// The video is resampled to the output frame rate and scaled onto `resolution`
    /// in one decoding pass; its first `start_frame` frames are skipped and the
    /// next `frames` kept. The conditioner samples the kept frames; the video encoder encodes
    /// their leading `vae_frames`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct VideoClip {
        /// The resolution of the video's own display aspect.
        pub resolution: Resolution,
        /// Frames of the output-rate timeline skipped at the start.
        pub start_frame: u32,
        /// Frames of the output-rate timeline kept after the start offset.
        pub frames: u32,
        /// The leading kept frames the video encoder encodes.
        pub vae_frames: u32,
    }

    /// The samples of a soundtrack or audio reference the media reader produces.
    ///
    /// The track is decoded at its native rate, its first `start_sample` samples
    /// skipped and the next `source_samples` kept, then resampled once to the
    /// model's audio rate, giving `samples` stereo samples.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct AudioClip {
        /// The track's native sample rate.
        pub sample_rate: u32,
        /// Native samples skipped at the start.
        pub start_sample: u64,
        /// Native samples kept after the start offset.
        pub source_samples: u64,
        /// Samples after resampling to the model's audio rate.
        pub samples: u64,
    }

    /// What the media reader decodes a condition's bytes into.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ConditionMedia {
        /// A keyframe or an image reference: one frame.
        Image(ImageFit),
        /// A reference video and, when the request conditions on it, its
        /// soundtrack.
        Video {
            /// The frames.
            clip: VideoClip,
            /// The soundtrack.
            soundtrack: Option<AudioClip>,
        },
        /// An audio reference.
        Audio(AudioClip),
    }

    impl ConditionMedia {
        /// The audio track the condition carries, if any.
        pub const fn audio(&self) -> Option<&AudioClip> {
            match self {
                Self::Image(_) => None,
                Self::Video { soundtrack, .. } => soundtrack.as_ref(),
                Self::Audio(clip) => Some(clip),
            }
        }

        /// The frame count and raster of the pixels the video encoder encodes,
        /// if the condition has any.
        pub const fn pixels(&self) -> Option<(u32, Resolution)> {
            match self {
                Self::Image(fit) => Some((1, fit.size)),
                Self::Video { clip, .. } => Some((clip.vae_frames, clip.resolution)),
                Self::Audio(_) => None,
            }
        }
    }

    /// A vision patch grid: `t` temporal patches of `h` by `w` spatial patches.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct VisionGrid {
        /// Temporal patches; 1 for an image.
        pub t: u32,
        /// Patch rows.
        pub h: u32,
        /// Patch columns.
        pub w: u32,
    }

    impl VisionGrid {
        /// Patches of the grid.
        pub const fn patches(&self) -> u64 {
            self.t as u64 * self.h as u64 * self.w as u64
        }
    }

    /// What the conditioner reads of a visual condition.
    #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct ConditionVision {
        /// The patch grid the condition's frames are resized to.
        pub grid: VisionGrid,
        /// Vision tokens the condition occupies in the presentation, which is
        /// the count of its vision placeholders.
        pub tokens: u32,
        /// The kept frames of a reference video the conditioner samples, in
        /// order; empty for an image.
        pub frame_indices: Vec<u32>,
    }
}

/// The deployment's sources of a checkpoint, as the base lends them to [`Video::compose`]: the
/// checkpoint the deployment names (`model`), the base release it continues (`base`) and an
/// adapter directory (`lora_path`). A model reads each source's files through its
/// [`Checkpoint`].
#[derive(Debug)]
pub struct Sources {
    pub checkpoint: Checkpoint,
    pub base: Option<Checkpoint>,
    pub adapter: Option<Checkpoint>,
}

/// One component of a pipeline as a model composes its checkpoint: where its files come from.
///
/// A component's directory is the one the checkpoint's pipeline index declares for it, under
/// the source that holds it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Component {
    /// The component's name in the pipeline index (`transformer`, `vae`, `scheduler`).
    pub name: String,
    /// Whether it holds weights (a shard set) rather than configuration alone.
    pub weights: bool,
    /// Whether the base release holds it rather than the checkpoint.
    pub base: bool,
    /// Whether the deployment's adapter is fused into its weights.
    pub adapted: bool,
    /// How the base reads its weights' projections.
    pub precision: Precision,
}

/// How the base reads a component's projections, which the model's products then compute with:
/// in the checkpoint's own floating-point representation, encoded from it as the component
/// loads, or packed and calibrated by the checkpoint's export.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Precision {
    /// The checkpoint's own representation.
    Dense,
    /// The projections of each module pattern (`*` stands for any run of characters, and a
    /// pattern matches a module's whole name, such as `transformer_blocks.*.ff.net.2`) encoded
    /// from the checkpoint's values as the component loads; every other weight dense.
    Converted(Vec<(String, Encoding)>),
    /// A ModelOpt export's packed NVFP4 projections, each calibrated by the export's manifest
    /// (`modelopt_manifest.json`): every path the manifest lists for the component, with the
    /// module the component stores it as.
    Calibrated(Vec<(String, String)>),
}

/// The encoding a projection converted at load takes, its products encoding each activation at
/// a scale measured from it on every call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Encoding {
    /// Per-tensor E4M3.
    Fp8,
    /// E2M1 codes with an E4M3 scale per sixteen elements under one tensor scale.
    Nvfp4,
}

/// What a video model states of its pipeline and its requests, beside its
/// [`Model`](crate::model::Model) (module documentation).
///
/// A rule that sizes a layout takes the deployment's capacity ([`LayoutCapacity`]); a rule of a
/// network refuses on rules opened for stages that place none.
pub trait Video: Sized + 'static {
    /// The components the deployment's `sources` compose to, each from the one source that
    /// holds it, as the checkpoint's own files (its pipeline index, a student's contract, an
    /// adapter's) declare it, and each read in the precision the deployment's policy
    /// `quantization` gives it or the checkpoint's export states.
    ///
    /// # Errors
    ///
    /// Sources that do not compose to a checkpoint the model serves: a base the checkpoint does
    /// not continue, a base it continues that the deployment does not state, an adapter the
    /// checkpoint does not take, a policy the model does not serve for the checkpoint.
    fn compose(sources: &Sources, quantization: &Quantization) -> Result<Vec<Component>>;

    /// The rules of the composed `checkpoint`, for a rank that places the blocks `stages` of the
    /// pipeline (`None` places the whole pipeline): its configuration, read once.
    ///
    /// # Errors
    ///
    /// A configuration the model cannot read or does not serve.
    fn open(checkpoint: &Checkpoint, stages: Option<&[String]>) -> Result<Self>;

    /// The pipeline's phases, products and blocks.
    fn pipeline(&self) -> Pipeline;

    /// The condition rows a layout of the placed network holds when the deployment states no
    /// condition capacity: the rows of the conditions its tasks are sized for at the largest
    /// resolution the checkpoint generates, in whole capacity units; one unit for a network
    /// whose requests carry none.
    ///
    /// # Errors
    ///
    /// Stages that place no network the checkpoint holds, or a whole pipeline of two networks,
    /// of which a deployment file chooses one.
    fn condition_capacity(&self) -> Result<u32>;

    /// The width of the rows the text encoder writes.
    fn text_width(&self) -> u32;

    /// The width of the conditioning rows the network reads, when it refines the text encoder's
    /// rows into rows of another width; `None` when it reads them as they are.
    fn conditioning_width(&self) -> Option<u32>;

    /// The element type a request's latents, its trajectory and its noise are kept in, which the
    /// decoders read.
    fn sample_type(&self) -> DType;

    /// The element type of a decoded clip's raster, which the splice blends in.
    fn raster_type(&self) -> DType;

    /// The element type of a decoded track's waveform.
    fn waveform_type(&self) -> DType;

    /// The soundtrack's sample rate, in samples per second.
    fn audio_rate(&self) -> u32;

    /// The output's frame rate, in frames per second.
    fn frame_rate(&self) -> u32;

    /// The frames one video decode produces: the decoder's window.
    fn decode_window(&self) -> u32;

    /// How the pipeline's encoders read a request's condition media.
    ///
    /// # Errors
    ///
    /// A checkpoint that states no rule to read one.
    fn format(&self) -> Result<MediaFormat>;

    /// The frames of the least legal timeline that lasts at least `seconds`; a duration shorter
    /// than the shortest timeline lasts the shortest.
    ///
    /// # Errors
    ///
    /// No positive duration.
    fn timeline(&self, seconds: f64) -> Result<u32>;

    /// The timelines a request lasting at most `seconds` may take, ascending.
    ///
    /// # Errors
    ///
    /// No positive duration.
    fn timelines(&self, seconds: f64) -> Result<Vec<u32>>;

    /// The frames of each decode unit of a `frames`-frame timeline, in order.
    ///
    /// # Errors
    ///
    /// No legal timeline.
    fn video_units(&self, frames: u32) -> Result<Vec<u32>>;

    /// The resolutions the pipeline generates, `(width, height)` in pixels.
    ///
    /// # Errors
    ///
    /// A resolution rule that states no raster of an aspect it names.
    fn resolutions(&self) -> Result<Vec<(u32, u32)>>;

    /// The kinds of request the placed network serves, in the checkpoint's order of its tasks;
    /// on stages that place no network, those of every network the checkpoint holds.
    ///
    /// # Errors
    ///
    /// Stages that place no network of the checkpoint's.
    fn requests(&self) -> Result<Vec<RequestKind>>;

    /// The rows a layout's text and condition capacities are whole multiples of.
    ///
    /// # Errors
    ///
    /// Stages that place no network.
    fn capacity_unit(&self) -> Result<u32>;

    /// The extents one request's conditions may reach in layouts of `capacity`.
    fn condition_bounds(&self, capacity: &LayoutCapacity) -> ConditionBounds;

    /// The denoiser rows `conditions` take in a layout of `capacity` of a request at `resolution`
    /// (`(width, height)` in pixels), as request processing packs them.
    ///
    /// # Errors
    ///
    /// Stages that place no network, or a condition of no rule to prepare.
    fn condition_rows(
        &self,
        conditions: &[ConditionShape],
        resolution: (u32, u32),
        capacity: &LayoutCapacity,
    ) -> Result<u32>;

    /// The largest conditions whose extents follow the client's media
    /// ([`ConditionMedia::Client`]) that `rows` condition rows of a layout of `capacity` hold,
    /// for a request at `resolution` lasting at most `frames` frames: one of each form the pipeline
    /// takes that the rows hold any of. Empty for a network whose requests carry none.
    ///
    /// # Errors
    ///
    /// Stages that place no network.
    fn largest_conditions(
        &self,
        resolution: (u32, u32),
        frames: u32,
        rows: u32,
        capacity: &LayoutCapacity,
    ) -> Result<Vec<ConditionShape>>;

    /// How a prompt presents a vision block to the text encoder.
    ///
    /// # Errors
    ///
    /// A text encoder without a vision tower, or no rule to size a vision block.
    fn vision_tokens(&self) -> Result<VisionTokens>;

    /// The patch grid `[time, rows, columns]` a frame of `width x height` pixels presents in a
    /// prompt.
    ///
    /// # Errors
    ///
    /// No rule to size a vision block, or a raster the processor refuses.
    fn vision_grid(&self, width: u32, height: u32) -> Result<[u32; 3]>;

    /// What the placed network serves at the deployment's `sizes` in layouts of `capacity`, as
    /// the deployment's request processing admits requests against it.
    ///
    /// # Errors
    ///
    /// Stages that place no network, or a size the pipeline does not generate.
    fn description(&self, sizes: &[(u32, u32)], capacity: &LayoutCapacity) -> Result<Description>;

    /// The shape of one encode of a prompt of `tokens` tokens that presents images of the patch
    /// grids `images`.
    fn encoder_layout(&self, tokens: u32, images: &[[u32; 3]]) -> EncoderLayout;

    /// The layout `request` is served in, in layouts of `capacity`.
    ///
    /// # Errors
    ///
    /// Stages that place no network, or a request the network cannot lay out.
    fn layout(&self, request: &VideoRequest, capacity: &LayoutCapacity) -> Result<Layout>;

    /// The steps of `request`'s fixed schedule.
    ///
    /// # Errors
    ///
    /// A request of a task the placed network does not serve.
    fn schedule(&self, request: &VideoRequest) -> Result<Vec<Step>>;

    /// The pieces of `request`'s conditions in the order the network packs them, in layouts of
    /// `capacity`.
    ///
    /// # Errors
    ///
    /// Stages that place no network, or conditions the layout does not hold.
    fn condition_pieces(
        &self,
        request: &VideoRequest,
        capacity: &LayoutCapacity,
    ) -> Result<Vec<ConditionPiece>>;

    /// The rows of a video trajectory of `layout` a decode reads, in the order the decoder
    /// gathers them, counted from a clip's first latent frame; `None` for a decoder that reads
    /// the trajectory as it lies.
    ///
    /// # Errors
    ///
    /// A layout the decoder does not tile.
    fn latent_rows(&self, layout: &Layout) -> Result<Option<Vec<u32>>>;

    /// The first latent frame clip `clip` of a timeline decodes.
    fn clip_start(&self, clip: u32) -> u32;

    /// The latent layout a clip of the decoded extent `clip` decodes from.
    ///
    /// # Errors
    ///
    /// An extent the decoder does not produce.
    fn layout_of(&self, clip: Clip) -> Result<Layout>;

    /// The samples and the channels of the waveform a track of the latents `audio` decodes to.
    ///
    /// # Errors
    ///
    /// A track the audio decoder cannot decode.
    fn pcm_window(&self, audio: &LatentShape) -> Result<(u64, u32)>;

    /// How a decoded raster's values relate to pixel intensities.
    fn pixel_norm(&self) -> PixelNorm;

    /// The splices of a `frames`-frame timeline's clips, one per clip in order.
    ///
    /// # Errors
    ///
    /// No legal timeline.
    fn splices(&self, frames: u32) -> Result<Vec<Splice>>;
}

/// The methods of [`Video`] in their declaration order, as the base calls them.
pub const METHODS: &[&str] = &[
    "compose",
    "open",
    "pipeline",
    "condition_capacity",
    "text_width",
    "conditioning_width",
    "sample_type",
    "raster_type",
    "waveform_type",
    "audio_rate",
    "frame_rate",
    "decode_window",
    "format",
    "timeline",
    "timelines",
    "video_units",
    "resolutions",
    "requests",
    "capacity_unit",
    "condition_bounds",
    "condition_rows",
    "largest_conditions",
    "vision_tokens",
    "vision_grid",
    "description",
    "encoder_layout",
    "layout",
    "schedule",
    "condition_pieces",
    "latent_rows",
    "clip_start",
    "layout_of",
    "pcm_window",
    "pixel_norm",
    "splices",
];

/// The index of the method `name` among [`METHODS`], which the base calls it by.
///
/// # Panics
///
/// For a name [`Video`] does not declare: a call the base's side states by a constant name.
pub const fn method(name: &str) -> u32 {
    let mut index = 0;
    while index < METHODS.len() {
        if equal(METHODS[index].as_bytes(), name.as_bytes()) {
            return index as u32;
        }
        index += 1;
    }
    panic!("Video declares no such method");
}

/// Whether two names are the same bytes, in a constant context.
const fn equal(first: &[u8], second: &[u8]) -> bool {
    if first.len() != second.len() {
        return false;
    }
    let mut index = 0;
    while index < first.len() {
        if first[index] != second[index] {
            return false;
        }
        index += 1;
    }
    true
}

/// A video model's rules as the base calls them: [`Video`] of one type, without the type.
pub(crate) trait Rules {
    /// Calls method `method` (an index into [`METHODS`]) on its arguments' message `input`.
    fn call(&self, method: u32, input: &[u8]) -> Result<Vec<u8>>;
}

impl Interface for dyn Rules {
    const NAME: &'static str = "Video";
    const METHODS: &'static [&'static str] = METHODS;
    const ACCESS: &'static [crate::interface::Access] = &[crate::interface::Access::Read; 25];

    fn dispatch(rules: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        rules.call(method, input)
    }
}

/// The rules of the type `V`.
pub(crate) struct Typed<V>(pub(crate) PhantomData<V>);

/// The rules `open` made, by the handle it returned.
fn opened<V: 'static>(handle: u64) -> Result<&'static V> {
    // SAFETY: the base passes back a handle `open` returned, a leaked `Box<Box<dyn Any>>` that
    // lives as long as the instance.
    let opened = unsafe { &**(handle as usize as *const Box<dyn Any>) };
    opened
        .downcast_ref::<V>()
        .ok_or_else(|| Error::new("the rules were opened by another architecture"))
}

impl<V: Video> Rules for Typed<V> {
    fn call(&self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        // Every method after `open` takes the handle of the opened rules first, then its own
        // arguments, as one tuple.
        macro_rules! rule {
            (|$rules:ident| $body:expr) => {{
                let handle: (u64,) = abi::decode(input)?;
                let $rules = opened::<V>(handle.0)?;
                output(&$body)
            }};
            (|$rules:ident, $($argument:ident: $kind:ty),+| $body:expr) => {{
                let (handle, $($argument,)+): (u64, $($kind,)+) = abi::decode(input)?;
                let $rules = opened::<V>(handle)?;
                output(&$body)
            }};
        }

        match method {
            0 => {
                type Composed = (u32, Option<u32>, Option<u32>, Quantization);
                let (checkpoint, base, adapter, quantization): Composed = abi::decode(input)?;
                let sources = Sources {
                    checkpoint: Checkpoint { id: checkpoint },
                    base: base.map(|id| Checkpoint { id }),
                    adapter: adapter.map(|id| Checkpoint { id }),
                };
                output(&V::compose(&sources, &quantization)?)
            }
            1 => {
                let (checkpoint, stages): (u32, Option<Vec<String>>) = abi::decode(input)?;
                let rules = V::open(&Checkpoint { id: checkpoint }, stages.as_deref())?;
                let boxed: Box<dyn Any> = Box::new(rules);
                output(&(Box::into_raw(Box::new(boxed)) as usize as u64))
            }
            2 => rule!(|rules| rules.pipeline()),
            3 => rule!(|rules| rules.condition_capacity()?),
            4 => rule!(|rules| rules.text_width()),
            5 => rule!(|rules| rules.conditioning_width()),
            6 => rule!(|rules| rules.sample_type()),
            7 => rule!(|rules| rules.raster_type()),
            8 => rule!(|rules| rules.waveform_type()),
            9 => rule!(|rules| rules.audio_rate()),
            10 => rule!(|rules| rules.frame_rate()),
            11 => rule!(|rules| rules.decode_window()),
            12 => rule!(|rules| rules.format()?),
            13 => rule!(|rules, seconds: f64| rules.timeline(seconds)?),
            14 => rule!(|rules, seconds: f64| rules.timelines(seconds)?),
            15 => rule!(|rules, frames: u32| rules.video_units(frames)?),
            16 => rule!(|rules| rules.resolutions()?),
            17 => rule!(|rules| rules.requests()?),
            18 => rule!(|rules| rules.capacity_unit()?),
            19 => rule!(|rules, capacity: LayoutCapacity| rules.condition_bounds(&capacity)),
            20 => rule!(|rules,
                         conditions: Vec<ConditionShape>,
                         resolution: (u32, u32),
                         capacity: LayoutCapacity| rules.condition_rows(
                &conditions,
                resolution,
                &capacity
            )?),
            21 => rule!(|rules,
                         resolution: (u32, u32),
                         frames: u32,
                         rows: u32,
                         capacity: LayoutCapacity| rules
                .largest_conditions(resolution, frames, rows, &capacity)?),
            22 => rule!(|rules| rules.vision_tokens()?),
            23 => rule!(|rules, width: u32, height: u32| rules.vision_grid(width, height)?),
            24 => rule!(
                |rules, sizes: Vec<(u32, u32)>, capacity: LayoutCapacity| rules
                    .description(&sizes, &capacity)?
            ),
            25 => {
                rule!(|rules, tokens: u32, images: Vec<[u32; 3]>| rules
                    .encoder_layout(tokens, &images))
            }
            26 => rule!(
                |rules, request: VideoRequest, capacity: LayoutCapacity| rules
                    .layout(&request, &capacity)?
            ),
            27 => rule!(|rules, request: VideoRequest| rules.schedule(&request)?),
            28 => rule!(
                |rules, request: VideoRequest, capacity: LayoutCapacity| rules
                    .condition_pieces(&request, &capacity)?
            ),
            29 => rule!(|rules, layout: Layout| rules.latent_rows(&layout)?),
            30 => rule!(|rules, clip: u32| rules.clip_start(clip)),
            31 => rule!(|rules, clip: Clip| rules.layout_of(clip)?),
            32 => rule!(|rules, audio: LatentShape| rules.pcm_window(&audio)?),
            33 => rule!(|rules| rules.pixel_norm()),
            34 => rule!(|rules, frames: u32| rules.splices(frames)?),
            other => Err(unknown(<dyn Rules as Interface>::NAME, other)),
        }
    }
}

/// How a video model's encoders read the media a request's conditions decode to.
///
/// The media reader decodes bytes into RGB frames and PCM, which are the media's own forms.
/// What an encoder reads is the model's arithmetic: the normalization of its pixels, its vision
/// tower's patch rows, the channels and padding of a track. The model declares that layout here
/// and the base performs the conversions on its host threads.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct MediaFormat {
    /// The normalization of a condition's pixels, which the video encoder reads as
    /// `[3, frames, height, width]` FP32, each byte `(byte / 255 - mean) / std`.
    pub pixels: PixelNorm,
    /// The patch rows a vision block presents to the text encoder.
    pub patches: PatchFormat,
    /// How the audio encoder reads a condition's track.
    pub audio: AudioFormat,
}

/// The patch rows of a vision tower, as its processor lays them out: each row one channel-major
/// tubelet of `channels × temporal × side × side` values, rows running over each temporal
/// patch's merge blocks of `merge × merge` patches, each value `(byte - 255 · mean) /
/// (255 · std)` in FP32 rounded once to `dtype`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PatchFormat {
    /// The pixels one patch spans along each side of a frame.
    pub side: u32,
    /// Frames one temporal patch spans.
    pub temporal: u32,
    /// Patches one merge block spans along each side.
    pub merge: u32,
    /// The raster's channels.
    pub channels: u32,
    /// The processor's normalization.
    pub norm: PixelNorm,
    /// The element type the rows are stored in: the tower's weights' own.
    pub dtype: DType,
}

// The pipeline a video model declares.

/// A product one phase's calls write for another's to read: one class of the session per product
/// a pipeline declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Product {
    /// The RGB24 pixels of every visual condition, `[pixels, 3]` bytes in request order, each
    /// condition's frames whole.
    ConditionPixels,
    /// The stereo PCM of every audio condition, `[samples, 2]` in request order.
    ConditionSamples,
    /// The vision processor patches of every vision block, `[patches, features]` in
    /// presentation order.
    VisionPixels,
    /// The text encoder's prompt features, one row per presentation token.
    Conditioning,
    /// The denoiser's final video latents.
    VideoLatents,
    /// The denoiser's final audio latents.
    AudioLatents,
    /// The video decoder's RGB media units.
    VideoUnits,
    /// The video decoder's splice tail of each media unit, `[3, overlap frames, rows, columns]`:
    /// the last frames of unit `n` the decode of unit `n + 1` splices onto.
    VideoTail,
    /// The video codec's encoded media units.
    EncodedUnits,
    /// The audio decoder's PCM track.
    AudioSamples,
}

impl Product {
    /// The product's name: what its encoder outputs are keyed under
    /// (`storage::key::encoder_output`) and what execution reports it by.
    pub const fn name(self) -> &'static str {
        match self {
            Self::ConditionPixels => "condition_pixels",
            Self::ConditionSamples => "condition_samples",
            Self::VisionPixels => "vision_pixels",
            Self::Conditioning => "conditioning",
            Self::VideoLatents => "video_latents",
            Self::AudioLatents => "audio_latents",
            Self::VideoUnits => "video_units",
            Self::VideoTail => "video_tail",
            Self::EncodedUnits => "encoded_units",
            Self::AudioSamples => "audio_samples",
        }
    }
}

/// How many blocks of a product one request holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Extent {
    /// One block per request: the calls of the writing phase write it, its last call or each
    /// call its slice.
    Request,
    /// One block per media unit of the request's timeline: each call of the writing phase writes
    /// the blocks of the units of its round, each call of the reading phase reads those of the
    /// round of the same index, and a product its own phase reads is the carry the round before
    /// left, the block of the unit before the round's first.
    Unit,
}

/// One product of a pipeline: who writes it, who reads it and how many blocks a request holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductSpec {
    pub product: Product,
    /// The phase whose calls write the product.
    pub writer: Phase,
    /// The phase whose calls read the product.
    pub reader: Phase,
    pub extent: Extent,
}

/// A part of the pipeline a deployment places on a worker group's ranks, under its name in the
/// deployment file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Block {
    /// The block's name in a deployment file: the checkpoint's stage of a network
    /// (`model_index.json`'s name).
    pub name: String,
    /// The phases of a request the block's ranks serve; none for a block that computes no phase
    /// of its own.
    pub phases: Vec<Phase>,
    /// How the block's work divides over its ranks, which states the forms of a deployment's
    /// block the block admits.
    pub partition: Partition,
    /// The checkpoint's components whose weights the block's ranks compute with: a rank reads
    /// the weights of the components of the blocks it places, and of no other.
    pub components: Vec<String>,
}

/// A media pipeline as its family declares it (module documentation).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pipeline {
    /// Every phase of a request, in the order a request offers the ones that are ready: the
    /// first is its next phase, which the scheduler reads.
    pub phases: Vec<Phase>,
    /// The products, in the order of their session classes.
    pub products: Vec<ProductSpec>,
    /// The blocks a deployment may place beside the whole model and the engine's host blocks.
    pub blocks: Vec<Block>,
}

impl Pipeline {
    /// The index of `product` among [`Self::products`], its kind: the place of its class among
    /// the session's product classes. `None` for a product the pipeline does not hold.
    pub fn kind(&self, product: Product) -> Option<usize> {
        self.products
            .iter()
            .position(|spec| spec.product == product)
    }

    /// The block a deployment names `name`; `None` for a name the pipeline declares no block of.
    pub fn block(&self, name: &str) -> Option<&Block> {
        self.blocks.iter().find(|block| block.name == name)
    }

    /// The blocks whose ranks serve `phase`, in declaration order.
    pub fn serving(&self, phase: Phase) -> impl Iterator<Item = &Block> {
        self.blocks
            .iter()
            .filter(move |block| block.phases.contains(&phase))
    }

    /// Checks that the declaration is one execution can run: each product written and read by
    /// phases the pipeline states and declared once, and each block's phases phases of the
    /// pipeline under a name declared once.
    ///
    /// # Errors
    ///
    /// An error naming the first product or block that breaks a rule.
    pub fn check(&self) -> Result<()> {
        let refuse = |problem: String| Err(Error::new(problem));
        for (kind, spec) in self.products.iter().enumerate() {
            for phase in [spec.writer, spec.reader] {
                if !self.phases.contains(&phase) {
                    return refuse(format!(
                        "product {} is written or read by {phase}, which the pipeline does not run",
                        spec.product.name()
                    ));
                }
            }
            if self.kind(spec.product) != Some(kind) {
                return refuse(format!(
                    "the pipeline declares product {} twice",
                    spec.product.name()
                ));
            }
        }
        for block in &self.blocks {
            if let Some(phase) = block
                .phases
                .iter()
                .find(|phase| !self.phases.contains(phase))
            {
                return refuse(format!(
                    "block {} serves {phase}, which the pipeline does not run",
                    block.name
                ));
            }
            if self
                .block(&block.name)
                .is_some_and(|first| !std::ptr::eq(first, block))
            {
                return refuse(format!("the pipeline declares block {} twice", block.name));
            }
        }
        Ok(())
    }
}

/// How a block's work divides over the ranks a deployment places it on, as the block's owner
/// declares it: a model for each part of its pipeline ([`Block`]), the engine for its host
/// work. It states the forms of a deployment's block the block admits and the collective groups
/// its ranks form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Partition {
    /// One model-parallel group of the block's tensor, sequence and pipeline degrees over its
    /// ranks; each axis of more than one rank forms a collective group. It takes no
    /// distribution.
    Group,
    /// An independent local copy on every rank, each dealt one unit of every round in rank order:
    /// a distribution of temporal units, one unit per rank. With `carries`, each unit hands the
    /// unit after it a carry (a video decoder's splice tail), which crosses between the ranks of
    /// consecutive units over a communicator of the block's ranks.
    Units {
        /// Whether consecutive units pass a carry between the block's ranks.
        carries: bool,
    },
    /// One unit of work per request, computed on the block's first rank.
    First,
    /// No work of its own: what the ranks that serve the phase compute with (a condition encoder
    /// a latent preparation runs), held by those ranks wherever the deployment places the block.
    With(Phase),
}

// A request, its layout and its conditions.

/// The latent layout a denoiser prepares for one request.
///
/// Ordered and hashed as a plain value of numbers: it is a bucket's extent
/// (`engine::batch::Extent`), and a captured graph is keyed by the bucket it holds. The model
/// states it ([`Video::layout`]), the worker captures a graph for it and the scheduler names it
/// back in the batch it submits.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct Layout {
    /// The video latent tensor.
    pub video: LatentShape,
    /// The audio latent tensor, when the task produces audio.
    pub audio: Option<LatentShape>,
    /// Text conditioning rows the layout reserves.
    pub text_rows: u32,
    /// Condition rows of the reference media.
    pub condition_rows: u32,
    /// Elements of every condition's initial-noise draw, in request order.
    ///
    /// The reference draws one chained stream — conditions, then video, then audio — and a model
    /// can derive the video and audio counts from [`Self::video`] and [`Self::audio`] but not the
    /// conditions': those are drawn at each condition's own unpacked latent shape before any
    /// packing, which is not what [`Self::condition_rows`] counts. Zero for a request with no
    /// conditions.
    pub condition_elements: u32,
}

/// The extents of one latent tensor.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct LatentShape {
    /// Channels of the latent space.
    pub channels: u32,
    /// Latent frames (or audio latent steps).
    pub frames: u32,
    /// Latent rows.
    pub height: u32,
    /// Latent columns.
    pub width: u32,
}

/// The shape of one encode: the rows it fills and the image grids it merges.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct EncoderLayout {
    /// The packed rows the encode fills.
    pub rows: u32,
    /// The token rows that feed it.
    pub tokens: u32,
    /// The patch grids, `[time, rows, columns]`, of the images it merges, in request order.
    pub images: Vec<[u32; 3]>,
}

/// A video request's numerical layout input: what the denoiser must lay out.
///
/// Every field is a request fact execution already holds (it decoded the media, encoded the
/// prompt and knows the resolution): the packed layout needs the resolution, the roles of its
/// conditions, the prompt's token count and each condition's raster. A deployment also states
/// one of these per layout it serves, before any request of the
/// layout arrives: a capture happens before the first request of a shape, and the bucket is
/// derived from the request ([`Video::layout`]), never stated beside it.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct VideoRequest {
    /// The resolution's width in pixels.
    pub width: u32,
    /// The resolution's height in pixels.
    pub height: u32,
    /// Frames of the request; the model snaps it to a legal count.
    pub frames: u32,
    /// Frames per second of the output.
    pub fps: u32,
    /// The role of each condition the request states, in request order: what the request
    /// conditions on, which decides its layout and its schedule. A request a deployment
    /// captures for states its roles and none of its conditions' rasters; a request that states
    /// [`Self::conditions`] states their roles here in the same order.
    pub roles: Vec<ConditionRole>,
    /// Prompt tokens the request presents, vision tokens included.
    ///
    /// The packed sequence's rotary clock starts at the prompt's length, so a layout cannot
    /// place a row without it.
    pub text_tokens: u32,
    /// The encoded condition media, in request order, each of the role [`Self::roles`] states
    /// at its place.
    pub conditions: Vec<ConditionShape>,
    /// Per-image prompt spans, in request order: the prompt rows a reference's own rows replace.
    ///
    /// Those rows take the image's rotary coordinates and not the text clock's, so a layout
    /// that placed them on the prompt's clock would be silently wrong.
    pub vision_spans: Vec<(u32, u32)>,
    /// The condition rows the request's layout holds, as one rung of the deployment's ladder;
    /// `None` is the deployment's whole capacity.
    ///
    /// A layout's rows are real rows of every projection, attention and feed-forward of every
    /// step, so the rung is what a step costs, and the conditions a request states fill it from
    /// its start. The caller chooses it, because a request a deployment captures for states no
    /// conditions to count.
    pub condition_rows: Option<u32>,
}

impl VideoRequest {
    /// The conditions of `role` the request states.
    pub fn count(&self, role: ConditionRole) -> u32 {
        let counted = self.roles.iter().filter(|stated| **stated == role).count();
        u32::try_from(counted).unwrap_or(u32::MAX)
    }
}

/// One condition's raster, as a layout needs it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ConditionShape {
    /// How the condition relates to the generated video.
    pub role: ConditionRole,
    /// Encoded frames; an image is one frame, and audio alone has none.
    pub frames: u32,
    /// Raster rows; zero without pixels.
    pub height: u32,
    /// Raster columns; zero without pixels.
    pub width: u32,
    /// Samples of the encoded track: a reference's soundtrack, zero without one.
    pub audio_samples: u32,
}

/// One piece of a request's conditions, as the packed conditioning holds it.
///
/// A request states its conditions in its own order; the model packs them in another (keyframes
/// first), and only the model knows how many rows each takes and where its draw sits in the
/// request's noise stream. So execution asks for this list ([`Video::condition_pieces`]) and
/// builds the media it encodes in this order.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ConditionPiece {
    /// The condition's place in the request, which is how the raw media is addressed.
    pub condition: u32,
    /// Where the piece anchors.
    pub role: ConditionRole,
    /// The packed rows of its visual condition; zero without pixels.
    pub rows: u32,
    /// The packed rows of its soundtrack; zero without one.
    pub audio_rows: u32,
    /// The extents of its pixels, `[3, frames, height, width]` FP32, `None` for a piece with no
    /// pixels.
    pub pixels: Option<Vec<usize>>,
    /// The extents of its track, `[channels, 1, padded]` FP32 ([`AudioFormat`]), `None` for a
    /// piece with no soundtrack.
    pub track: Option<Vec<usize>>,
    /// The shape of its anchoring draw, `None` for a piece with no pixels: an audio reference is
    /// conditioned at its posterior's mean and draws nothing.
    pub draw: Option<LatentShape>,
    /// The first element of the draw in the request's noise stream.
    pub draw_offset: u64,
}

/// How an audio encoder reads a track: the base lends it as
/// `[channels, 1, padded]` FP32 channel rows, each right-padded with zeros to a whole number of
/// latent hops.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct AudioFormat {
    /// The channels the encoder reads.
    pub channels: u32,
    /// Samples of one audio latent frame.
    pub hop: u64,
}

/// How an RGB raster's values relate to pixel intensities in `[0, 1]`: per channel, red, green,
/// blue, `value = (intensity - mean) / std`.
///
/// One declaration per model serves both directions: an encoder reads condition pixels
/// normalized by it, and a decoder's raster is de-normalized by it into the bytes a caller
/// receives. Execution performs both conversions.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PixelNorm {
    /// The per-channel means.
    pub mean: [f32; 3],
    /// The per-channel standard deviations.
    pub std: [f32; 3],
}

/// One denoising step's schedule values.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct Step {
    /// The zero-based index of the step.
    pub index: u32,
    /// How many steps the schedule has.
    pub count: u32,
    /// The noise level the step starts from.
    pub sigma: f32,
    /// The noise level the step ends at.
    pub sigma_next: f32,
}

/// One clip's decoded raster extent, as execution states it.
///
/// Frames, rows and columns of the **decoded** media, which is what a bucket of a decode is
/// keyed by. A decoder's tables are keyed by the latents the raster decodes from, and the ratios
/// between the two are the checkpoint's, so the map is the decoder's to state
/// ([`Video::layout_of`]).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct Clip {
    /// Frames of the decoded raster.
    pub frames: u32,
    /// Rows of one decoded frame.
    pub height: u32,
    /// Columns of one decoded frame.
    pub width: u32,
}

/// One clip's place on a timeline, as execution states it.
///
/// A decoder decodes one clip and stops; the clip's frames become the request's video only once
/// they are placed, faded where they overlap the clip before them. These three numbers are what
/// execution knows and the model does not: how many of the clip's frames the timeline keeps, how
/// many of those fade against the predecessor, and where the first kept frame goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct Splice {
    /// The frames of the clip's own decode the timeline keeps, counted from the clip's first
    /// frame.
    ///
    /// A clip a successor follows keeps the frames before its tail; the clip that ends the
    /// timeline keeps its tail too, so this is the larger number for the last clip.
    pub keep: u32,
    /// How many of the kept frames fade against the predecessor, counted at the end of `keep`.
    ///
    /// Zero for the timeline's first clip, which has nothing to fade against.
    pub overlap: u32,
    /// The destination frame index of the clip's first kept frame.
    pub first: u32,
}

/// The rows a deployment sizes its denoiser's layouts for, which execution chooses from what it
/// serves: the denoiser allocates its prompt refiner, its tables and its attention's key bound
/// for them, and lays every request out within them ([`Video::layout`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayoutCapacity {
    /// The text rows every layout holds: the longest prompt the deployment admits.
    pub text_rows: u32,
    /// The condition rows a layout holds at most; a request rides a condition rung of at most
    /// these rows ([`VideoRequest::condition_rows`]).
    pub condition_rows: u32,
    /// The longest timeline, in frames, the attention's key bound is taken over, at every
    /// resolution the checkpoint generates.
    pub frames: u32,
}

/// A kind of request a placed denoiser serves, by the conditions it carries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestKind {
    /// The roles of the conditions a request of the kind states, in request order: none for a
    /// request generated from its prompt alone.
    pub roles: Vec<ConditionRole>,
    /// How its conditions' extents are set.
    pub media: ConditionMedia,
    /// The most vision blocks one prompt of the kind presents to the text encoder.
    pub vision_blocks: u32,
}

/// How the extents of a kind of request's conditions are set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConditionMedia {
    /// The request carries no condition.
    None,
    /// One frame at the generated resolution per role: keyframes, of which a request anchors any
    /// non-empty subset of the kind's roles, each at most once.
    Resolution,
    /// The client's media's own extents: references, bounded by the largest conditions a
    /// layout's rows hold ([`Video::largest_conditions`]).
    Client,
}

/// How a prompt presents a vision block to the text encoder: one `placeholder` token per merged
/// row, a merged row being `merge · merge` patches of one time step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionTokens {
    /// The token id of each placeholder.
    pub placeholder: u32,
    /// The patches merged into one row along each spatial side.
    pub merge: u32,
}

impl VisionTokens {
    /// The merged rows, one placeholder each, a block of the `[time, rows, columns]` patch grid
    /// `grid` presents: every time step's rows and columns merged in `merge · merge` squares.
    pub const fn tokens(&self, grid: [u32; 3]) -> u32 {
        let [time, rows, columns] = grid;
        time * (rows * columns / (self.merge * self.merge))
    }
}

/// The extents one request's conditions may reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConditionBounds {
    /// Denoiser rows its conditions may take; zero when this rank encodes no condition.
    pub rows: u32,
    /// Decoded pixels of its condition media.
    pub pixels: u32,
    /// Decoded samples of its condition tracks.
    pub samples: u32,
    /// Vision patches of one prompt token that presents vision content.
    pub patches_per_token: u32,
}

/// What a placed denoiser serves.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Description {
    /// Whether its requests may carry conditions.
    pub takes_conditions: bool,
    /// The denoiser evaluations of every request's fixed schedule.
    pub denoise_steps: u32,
    /// The rest, as the family's own request processing reads it; execution reads none of it.
    pub details: Vec<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pipeline of a text encoder and a denoiser whose latents a decoder reads.
    fn pipeline() -> Pipeline {
        let spec = |product, writer, reader| ProductSpec {
            product,
            writer,
            reader,
            extent: Extent::Request,
        };
        Pipeline {
            phases: vec![Phase::TextEncode, Phase::Denoise, Phase::VideoDecode],
            products: vec![
                spec(Product::Conditioning, Phase::TextEncode, Phase::Denoise),
                spec(Product::VideoLatents, Phase::Denoise, Phase::VideoDecode),
            ],
            blocks: vec![
                Block {
                    name: "encoder".to_owned(),
                    phases: vec![Phase::TextEncode],
                    partition: Partition::Group,
                    components: vec!["text_encoder".to_owned()],
                },
                Block {
                    name: "decoder".to_owned(),
                    phases: vec![Phase::VideoDecode],
                    partition: Partition::Units { carries: false },
                    components: vec!["vae".to_owned()],
                },
            ],
        }
    }

    /// A product's kind is its place among the declared products, and a block is found by its
    /// name and by the phases it serves.
    #[test]
    fn a_pipeline_is_read_by_its_declaration() {
        let pipeline = pipeline();
        pipeline.check().unwrap();
        assert_eq!(pipeline.kind(Product::VideoLatents), Some(1));
        assert_eq!(pipeline.kind(Product::AudioLatents), None);
        assert_eq!(
            pipeline.block("decoder").map(|block| block.partition),
            Some(Partition::Units { carries: false })
        );
        assert!(pipeline.block("video_decoder").is_none());
        let serving: Vec<&str> = pipeline
            .serving(Phase::TextEncode)
            .map(|block| block.name.as_str())
            .collect();
        assert_eq!(serving, ["encoder"]);
    }

    /// A declaration whose products or blocks name phases it does not run, or name one product
    /// or block twice, is refused.
    #[test]
    fn a_declaration_of_phases_it_does_not_run_is_refused() {
        let mut stray = pipeline();
        stray.products[0].reader = Phase::Mux;
        assert!(stray.check().is_err());

        let mut twice = pipeline();
        twice.products.push(twice.products[0]);
        assert!(twice.check().is_err());

        let mut block = pipeline();
        block.blocks[0].phases.push(Phase::AudioDecode);
        assert!(block.check().is_err());

        let mut named = pipeline();
        named.blocks.push(named.blocks[0].clone());
        assert!(named.check().is_err());
    }
}
