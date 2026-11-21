//! The video request processor interface: host-side validation, capability advertisement, and
//! request lowering for video generation model packages.
//!
//! Registered via [`crate::register::video_processor`] on the host slice only, so edits to video
//! request rules take `Effect::Program` without touching device generations.

use std::fmt;
use std::marker::PhantomData;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::checkpoint::Checkpoint;
use crate::interface::{self, Interface, output, unknown};
use crate::video::{ConditionMedia, ConditionRole, ConditionVision, Resolution};
use crate::{Error, Result, abi, base};

/// Host-supplied tokenizer vocabulary handle lent during [`VideoProcessor::process`].
#[derive(Clone, Copy, Debug)]
pub struct Vocabulary {
    id: u32,
}

impl Vocabulary {
    /// Wraps a vocabulary handle from the instance's handle table.
    pub fn from_handle(id: u32) -> Self {
        Self { id }
    }

    /// The token id whose text is exactly `token`, if present.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        base::vocabulary_token_id(self.id, token)
    }

    /// Encodes `text` into token ids without adding special tokens.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        base::vocabulary_encode(self.id, text)
    }
}

/// What a deployment binds a video model's request processor with beside the checkpoint's files.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoBinding {
    /// The placed denoiser as the workers described it, encoded by the model package itself.
    pub description: Vec<u8>,
    /// The deployment's configured longest output in seconds; `None` lets the model apply its own.
    pub max_seconds: Option<f64>,
    /// The deployment's processor options (`mm_processor_kwargs`) serialized as a JSON object.
    pub processor_options_json: Vec<u8>,
}

impl VideoBinding {
    /// Decodes [`Self::processor_options_json`] into a JSON map (empty map when unset).
    pub fn processor_options(&self) -> Result<Map<String, Value>> {
        if self.processor_options_json.is_empty() {
            return Ok(Map::new());
        }
        serde_json::from_slice(&self.processor_options_json).map_err(Error::from)
    }
}

/// A model-agnostic video generation request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoSpec {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub size: Option<Resolution>,
    pub length: Option<Length>,
    pub fps: Option<u32>,
    pub seed: u64,
    pub num_inference_steps: Option<u32>,
    pub guidance_scale: Option<f64>,
    pub references: Vec<Reference>,
    /// Model-specific extra parameters serialized as a JSON object (`{}` or empty when none).
    pub extra_params_json: Vec<u8>,
}

impl VideoSpec {
    /// Decodes [`Self::extra_params_json`] into a JSON map.
    pub fn extra_params(&self) -> std::result::Result<Map<String, Value>, InputError> {
        if self.extra_params_json.is_empty() {
            return Ok(Map::new());
        }
        serde_json::from_slice(&self.extra_params_json)
            .map_err(|err| InputError::invalid("extra_params", format!("invalid JSON: {err}")))
    }
}

/// How long a generated video is.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Length {
    Frames(u32),
    Seconds(f64),
}

/// One reference medium of a video request.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Reference {
    pub kind: ReferenceKind,
    pub frame_index: Option<i64>,
    pub start_time_seconds: Option<f64>,
}

/// The kind of a reference medium.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceKind {
    Image,
    Video,
    Audio,
}

impl ReferenceKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
        }
    }

    pub fn named(name: &str) -> Option<Self> {
        [Self::Image, Self::Video, Self::Audio]
            .into_iter()
            .find(|kind| kind.name() == name)
    }
}

/// A request a video processor refuses, or an internal processing error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputError {
    Invalid {
        param: String,
        message: String,
    },
    Capacity {
        param: String,
        rows: u32,
        capacity: u32,
    },
    Internal(String),
}

impl InputError {
    pub fn invalid(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Invalid {
            param: param.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { param, message } => write!(f, "{param}: {message}"),
            Self::Capacity {
                param,
                rows,
                capacity,
            } => write!(
                f,
                "{param}: the references take {rows} denoiser rows, more than the {capacity} this deployment serves"
            ),
            Self::Internal(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for InputError {}

/// A processed condition, before its media bytes are published.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConditionInput {
    pub role: ConditionRole,
    pub media: ConditionMedia,
    pub vision: Option<ConditionVision>,
    pub latent_units: Vec<u32>,
    pub audio_rows: u32,
}

/// A lowered video request ready for engine scheduling and execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoInput {
    pub size: Resolution,
    pub num_frames: u32,
    pub fps: u32,
    pub seed: u64,
    pub prompt_token_ids: Vec<u32>,
    pub vision_spans: Vec<(u32, u32)>,
    pub conditions: Vec<ConditionInput>,
    pub video_units: u32,
    pub condition_rows: u32,
}

/// Probed metadata of one reference medium.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaMetadata {
    Image(ImageMetadata),
    Video(VideoMetadata),
    Audio(AudioMetadata),
}

/// Display dimensions of a decoded image after EXIF orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageMetadata {
    pub width: u32,
    pub height: u32,
}

/// Rational frame rate (`numerator / denominator` frames per second).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameRate {
    pub numerator: u32,
    pub denominator: u32,
}

/// Probed display size, frame rate, frame count, and optional soundtrack of a video.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoMetadata {
    pub display_width: u64,
    pub display_height: u64,
    pub width: u32,
    pub height: u32,
    pub frame_rate: FrameRate,
    pub frames: u64,
    pub soundtrack: Option<AudioMetadata>,
}

/// Native sample rate and decoded per-channel sample count of an audio stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioMetadata {
    pub sample_rate: u32,
    pub samples: u64,
}

/// A video model package's request processor, bound to one checkpoint and denoiser description.
pub trait VideoProcessor: Sized + 'static {
    /// Opens the video processor over `checkpoint` and `binding`.
    fn open(checkpoint: &Checkpoint, binding: &VideoBinding) -> Result<Self>;

    /// The model's part of `GET /v1/capabilities`, serialized as JSON bytes.
    fn capabilities(&self) -> Result<Vec<u8>>;

    /// Denoiser evaluations of every request's schedule.
    fn denoise_steps(&self) -> u32;

    /// Validates every request rule that does not require probing reference media.
    fn check(&self, request: &VideoSpec) -> std::result::Result<(), InputError>;

    /// Lowers `request` and probed reference `media` using `vocabulary` into a [`VideoInput`].
    fn process(
        &self,
        request: &VideoSpec,
        media: &[MediaMetadata],
        vocabulary: &Vocabulary,
    ) -> std::result::Result<VideoInput, InputError>;
}

/// A video processor as the base calls it without its concrete Rust type.
pub trait VideoProcessing {
    fn open(&self, checkpoint: &Checkpoint, binding: &VideoBinding) -> Result<u64>;
    fn capabilities(&self, processor: u64) -> Result<Vec<u8>>;
    fn denoise_steps(&self, processor: u64) -> Result<u32>;
    fn check(&self, processor: u64, request: &VideoSpec) -> Result<std::result::Result<(), InputError>>;
    fn process(
        &self,
        processor: u64,
        request: &VideoSpec,
        media: &[MediaMetadata],
        vocabulary: &Vocabulary,
    ) -> Result<std::result::Result<VideoInput, InputError>>;
}

impl Interface for dyn VideoProcessing {
    const NAME: &'static str = "VideoProcessor";
    const METHODS: &'static [&'static str] =
        &["open", "capabilities", "denoise_steps", "check", "process"];
    const ACCESS: &'static [interface::Access] = &[
        interface::Access::Read,
        interface::Access::Read,
        interface::Access::Read,
        interface::Access::Read,
        interface::Access::Read,
    ];

    fn dispatch(processing: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        match method {
            0 => {
                let (checkpoint, binding): (u32, VideoBinding) = abi::decode(input)?;
                let handle = processing.open(&Checkpoint::from_handle(checkpoint), &binding)?;
                output(&handle)
            }
            1 => {
                let processor: u64 = abi::decode(input)?;
                output(&processing.capabilities(processor)?)
            }
            2 => {
                let processor: u64 = abi::decode(input)?;
                output(&processing.denoise_steps(processor)?)
            }
            3 => {
                let (processor, request): (u64, VideoSpec) = abi::decode(input)?;
                output(&processing.check(processor, &request)?)
            }
            4 => {
                let (processor, request, media, vocabulary): (
                    u64,
                    VideoSpec,
                    Vec<MediaMetadata>,
                    u32,
                ) = abi::decode(input)?;
                let vocabulary = Vocabulary::from_handle(vocabulary);
                output(&processing.process(processor, &request, &media, &vocabulary)?)
            }
            other => Err(unknown(Self::NAME, other)),
        }
    }
}

#[repr(C)]
#[cfg_attr(uniserve_slice = "device", allow(dead_code))]
struct Opened<P> {
    name: &'static str,
    processor: P,
}

#[cfg_attr(uniserve_slice = "device", allow(dead_code))]
pub(crate) struct Typed<P>(PhantomData<P>);

#[cfg_attr(uniserve_slice = "device", allow(dead_code))]
impl<P> Typed<P> {
    pub(crate) const fn new() -> Self {
        Self(PhantomData)
    }
}

#[cfg_attr(uniserve_slice = "device", allow(dead_code))]
impl<P: VideoProcessor> Typed<P> {
    fn processor(handle: u64) -> Result<&'static P> {
        let ptr = handle as usize as *const &'static str;
        // SAFETY: `handle` was returned by `Typed::open` as a leaked `Box<Opened<P>>` whose
        // first `#[repr(C)]` field is `name: &'static str`.
        let name = unsafe { *ptr };
        if name != std::any::type_name::<P>() {
            return Err(Error::new(
                "the video processor was opened by another architecture",
            ));
        }
        // SAFETY: `name` matched `type_name::<P>()`, so `handle` points to `Opened<P>`.
        Ok(unsafe { &(*(handle as usize as *const Opened<P>)).processor })
    }
}

impl<P: VideoProcessor> VideoProcessing for Typed<P> {
    fn open(&self, checkpoint: &Checkpoint, binding: &VideoBinding) -> Result<u64> {
        let opened = Opened {
            name: std::any::type_name::<P>(),
            processor: P::open(checkpoint, binding)?,
        };
        Ok(Box::into_raw(Box::new(opened)) as usize as u64)
    }

    fn capabilities(&self, processor: u64) -> Result<Vec<u8>> {
        Self::processor(processor)?.capabilities()
    }

    fn denoise_steps(&self, processor: u64) -> Result<u32> {
        Ok(Self::processor(processor)?.denoise_steps())
    }

    fn check(
        &self,
        processor: u64,
        request: &VideoSpec,
    ) -> Result<std::result::Result<(), InputError>> {
        Ok(Self::processor(processor)?.check(request))
    }

    fn process(
        &self,
        processor: u64,
        request: &VideoSpec,
        media: &[MediaMetadata],
        vocabulary: &Vocabulary,
    ) -> Result<std::result::Result<VideoInput, InputError>> {
        Ok(Self::processor(processor)?.process(request, media, vocabulary))
    }
}
