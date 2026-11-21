//! Shared video vocabulary and pipeline wire types used across the SDK (`uniserve`, `proto`),
//! native request processing (`processing`), engine/nn, and video model packages (`minimax-h3`).
//!
//! Keeping these pure `serde` data types in `uniserve` gives native hosts and `wasm32` video
//! model packages a single authoritative wire schema without pulling native dependencies into
//! `proto` or duplicating manual struct mirrors in model packages.

use serde::{Deserialize, Serialize};

pub use crate::phase::Phase;
use crate::tensor::DType;
use crate::{Error, Result};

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
    /// A reference video and, when the request conditions on it, its soundtrack.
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

    /// The frame count and raster of the pixels the video encoder encodes, if any.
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
    /// Vision tokens the condition occupies in the presentation.
    pub tokens: u32,
    /// The kept frames of a reference video the conditioner samples, in order.
    pub frame_indices: Vec<u32>,
}

/// The methods of the `Video` package interface in declaration order.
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

/// The index of method `name` among [`METHODS`].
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

/// One component of a video pipeline as a model composes its checkpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Component {
    pub name: String,
    pub weights: bool,
    pub base: bool,
    pub adapted: bool,
    pub precision: Precision,
}

/// How the base reads a component's projections.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Precision {
    Dense,
    Converted(Vec<(String, Encoding)>),
    Calibrated(Vec<(String, String)>),
}

/// The encoding a projection converted at load takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Encoding {
    Fp8,
    Nvfp4,
}

/// Pixel, vision-patch, and audio formatting rules of a video pipeline.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct MediaFormat {
    pub pixels: PixelNorm,
    pub patches: PatchFormat,
    pub audio: AudioFormat,
}

/// Vision-encoder patch geometry and pixel normalization.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PatchFormat {
    pub side: u32,
    pub temporal: u32,
    pub merge: u32,
    pub channels: u32,
    pub norm: PixelNorm,
    pub dtype: DType,
}

/// Intermediate artifact kind produced and consumed between video pipeline phases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Product {
    ConditionPixels,
    ConditionSamples,
    VisionPixels,
    Conditioning,
    VideoLatents,
    AudioLatents,
    VideoUnits,
    VideoTail,
    EncodedUnits,
    AudioSamples,
}

impl Product {
    /// Canonical wire and diagnostic name of this product.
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

/// Granularity at which a [`Product`] is handed off between phases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Extent {
    Request,
    Unit,
}

/// Producer, consumer, and extent of one [`Product`] in a [`Pipeline`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductSpec {
    pub product: Product,
    pub writer: Phase,
    pub reader: Phase,
    pub extent: Extent,
}

/// A deployable placement block serving one or more pipeline phases.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Block {
    pub name: String,
    pub phases: Vec<Phase>,
    pub partition: Partition,
    pub components: Vec<String>,
}

/// Topology of phases, intermediate products, and placement blocks of a video pipeline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pipeline {
    pub phases: Vec<Phase>,
    pub products: Vec<ProductSpec>,
    pub blocks: Vec<Block>,
}

impl Pipeline {
    /// Index of `product` in [`Self::products`], if declared.
    pub fn kind(&self, product: Product) -> Option<usize> {
        self.products
            .iter()
            .position(|spec| spec.product == product)
    }

    /// Block named `name`, if declared.
    pub fn block(&self, name: &str) -> Option<&Block> {
        self.blocks.iter().find(|block| block.name == name)
    }

    /// Every block that serves `phase`.
    pub fn serving(&self, phase: Phase) -> impl Iterator<Item = &Block> {
        self.blocks
            .iter()
            .filter(move |block| block.phases.contains(&phase))
    }

    /// Validates that every product and block references declared phases with no duplicates.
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

/// How work is partitioned across worker groups serving a [`Block`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Partition {
    Group,
    Units { carries: bool },
    First,
    With(Phase),
}

/// Denoiser latent and conditioning layout for one video request.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct Layout {
    pub video: LatentShape,
    pub audio: Option<LatentShape>,
    pub text_rows: u32,
    pub condition_rows: u32,
    pub condition_elements: u32,
}

/// Four-dimensional latent extents `[channels, frames, height, width]`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct LatentShape {
    pub channels: u32,
    pub frames: u32,
    pub height: u32,
    pub width: u32,
}

/// Text/vision encoder input layout for one request.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct EncoderLayout {
    pub rows: u32,
    pub tokens: u32,
    pub images: Vec<[u32; 3]>,
}

/// Request shape presented to the `Video` pipeline rules interface.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct VideoRequest {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub roles: Vec<ConditionRole>,
    pub text_tokens: u32,
    pub conditions: Vec<ConditionShape>,
    pub vision_spans: Vec<(u32, u32)>,
    pub condition_rows: Option<u32>,
}

impl VideoRequest {
    /// Number of declared conditions with role `role`.
    pub fn count(&self, role: ConditionRole) -> u32 {
        let counted = self.roles.iter().filter(|stated| **stated == role).count();
        u32::try_from(counted).unwrap_or(u32::MAX)
    }
}

/// Dimensions of one condition passed into pipeline rules.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ConditionShape {
    pub role: ConditionRole,
    pub frames: u32,
    pub height: u32,
    pub width: u32,
    pub audio_samples: u32,
}

/// One condition slice scheduled for latent encoding and conditioning placement.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ConditionPiece {
    pub condition: u32,
    pub role: ConditionRole,
    pub rows: u32,
    pub audio_rows: u32,
    pub pixels: Option<Vec<usize>>,
    pub track: Option<Vec<usize>>,
    pub draw: Option<LatentShape>,
    pub draw_offset: u64,
}

/// Audio stream channel count and latent hop length.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct AudioFormat {
    pub channels: u32,
    pub hop: u64,
}

/// Per-channel RGB normalization `(mean, std)`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PixelNorm {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// One denoising step of a request's sigma schedule.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct Step {
    pub index: u32,
    pub count: u32,
    pub sigma: f32,
    pub sigma_next: f32,
}

/// Video clip dimensions `[frames, height, width]` for clip-level decode layouts.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct Clip {
    pub frames: u32,
    pub height: u32,
    pub width: u32,
}

/// Timeline splice rule for one decoded video clip.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct Splice {
    pub keep: u32,
    pub overlap: u32,
    pub first: u32,
}

/// Deployment capacity bounds used to size layouts and condition reservations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayoutCapacity {
    pub text_rows: u32,
    pub condition_rows: u32,
    pub frames: u32,
}

/// Supported request class advertised by a video pipeline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestKind {
    pub roles: Vec<ConditionRole>,
    pub media: ConditionMediaKind,
    pub vision_blocks: u32,
}

/// How condition media are sized for a [`RequestKind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConditionMediaKind {
    None,
    Resolution,
    Client,
}

/// Vision placeholder token id and spatial merge factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionTokens {
    pub placeholder: u32,
    pub merge: u32,
}

impl VisionTokens {
    /// Vision tokens occupied by a `[time, rows, columns]` patch grid.
    pub const fn tokens(&self, grid: [u32; 3]) -> u32 {
        let [time, rows, columns] = grid;
        time * (rows * columns / (self.merge * self.merge))
    }
}

/// Upper bounds on condition storage for one deployment capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConditionBounds {
    pub rows: u32,
    pub pixels: u32,
    pub samples: u32,
    pub patches_per_token: u32,
}

/// Pipeline capabilities advertised to request handlers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Description {
    pub takes_conditions: bool,
    pub denoise_steps: u32,
    pub details: Vec<u8>,
}

/// The packing of a decoded clip's frames into the 8-bit RGB the base muxes: each element of the
/// normalized raster de-normalized by its channel's mean and deviation, scaled to a byte, clamped
/// and rounded half to even.
///
/// ```text
/// out[f, r, c, ch] = rint(clamp((input[ch, f, r, c] · std[ch] + mean[ch]) · 255, 0, 255))
/// ```
pub struct RgbBytes;

/// The channels of a packed frame, the de-normalization's constants.
pub const RGB_CHANNELS: usize = 3;

/// The arguments of [`RgbBytes`].
pub struct RgbBytesArgs<'a> {
    /// `[channels, frames, rows, columns]` F16, BF16 or F32: the normalized raster, unit-strided
    /// along a row.
    pub input: &'a crate::tensor::Tensor,
    /// `[channels]` F32: each channel's mean, the addend.
    pub mean: &'a crate::tensor::Tensor,
    /// `[channels]` F32: each channel's deviation, the multiplier.
    pub std: &'a crate::tensor::Tensor,
    /// `[frames, rows, columns, channels]` U8, written: the packed bytes.
    pub out: &'a mut crate::tensor::Tensor,
}

impl crate::kernel::Op for RgbBytes {
    const NAME: &'static str = "rgb_bytes";
    type Args<'a> = RgbBytesArgs<'a>;

    fn arguments<'a>(arguments: &'a mut RgbBytesArgs<'_>) -> Vec<crate::kernel::Arg<'a>> {
        use crate::kernel::Arg;
        vec![
            Arg::Read(arguments.input),
            Arg::Read(arguments.mean),
            Arg::Read(arguments.std),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<crate::kernel::Arg<'a>>) -> Result<RgbBytesArgs<'a>> {
        let [input, mean, std, out] = crate::kernel::listed(Self::NAME, arguments)?;
        Ok(RgbBytesArgs {
            input: input.read()?,
            mean: mean.read()?,
            std: std.read()?,
            out: out.write()?,
        })
    }
}

/// The quantization of a decoded clip's two F32 channels into the interleaved 16-bit PCM the
/// base muxes: `rint(clamp(x, -1, 1) · 32767)`, each tie rounded to even.
pub struct PcmInterleave;

/// The arguments of [`PcmInterleave`].
pub struct PcmInterleaveArgs<'a> {
    /// `[samples]` F32: the left channel.
    pub left: &'a crate::tensor::Tensor,
    /// `[samples]` F32: the right channel.
    pub right: &'a crate::tensor::Tensor,
    /// `[samples, 2]` I16, written: the interleaved samples.
    pub out: &'a mut crate::tensor::Tensor,
    /// The samples of each channel.
    pub samples: usize,
}

impl crate::kernel::Op for PcmInterleave {
    const NAME: &'static str = "pcm_interleave";
    type Args<'a> = PcmInterleaveArgs<'a>;

    fn arguments<'a>(arguments: &'a mut PcmInterleaveArgs<'_>) -> Vec<crate::kernel::Arg<'a>> {
        use crate::kernel::Arg;
        vec![
            Arg::Read(arguments.left),
            Arg::Read(arguments.right),
            Arg::Write(arguments.out),
            Arg::from(arguments.samples),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::kernel::Arg<'a>>,
    ) -> Result<PcmInterleaveArgs<'a>> {
        let [left, right, out, samples] = crate::kernel::listed(Self::NAME, arguments)?;
        Ok(PcmInterleaveArgs {
            left: left.read()?,
            right: right.read()?,
            out: out.write()?,
            samples: samples.integer()?,
        })
    }
}
