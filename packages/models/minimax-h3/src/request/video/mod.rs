//! Video frame-clip, resolution, condition, and media-metadata types owned by the MiniMax-H3
//! model package.

pub mod frames;
pub mod media;
pub mod resolution;

use std::fmt;

use qwen3_vl::VisionGrid;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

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
    pub resized: Resolution,
    pub left: u32,
    pub top: u32,
    pub size: Resolution,
}

/// The frames of a reference video the media reader produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VideoClip {
    pub resolution: Resolution,
    pub start_frame: u32,
    pub frames: u32,
    pub vae_frames: u32,
}

/// The samples of a soundtrack or audio reference the media reader produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AudioClip {
    pub sample_rate: u32,
    pub start_sample: u64,
    pub source_samples: u64,
    pub samples: u64,
}

/// What the media reader decodes a condition's bytes into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConditionMedia {
    Image(ImageFit),
    Video {
        clip: VideoClip,
        soundtrack: Option<AudioClip>,
    },
    Audio(AudioClip),
}

impl ConditionMedia {
    pub const fn audio(&self) -> Option<&AudioClip> {
        match self {
            Self::Image(_) => None,
            Self::Video { soundtrack, .. } => soundtrack.as_ref(),
            Self::Audio(clip) => Some(clip),
        }
    }

    pub const fn pixels(&self) -> Option<(u32, Resolution)> {
        match self {
            Self::Image(fit) => Some((1, fit.size)),
            Self::Video { clip, .. } => Some((clip.vae_frames, clip.resolution)),
            Self::Audio(_) => None,
        }
    }
}

/// What the conditioner reads of a visual condition.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ConditionVision {
    pub grid: VisionGrid,
    pub tokens: u32,
    pub frame_indices: Vec<u32>,
}

/// A video generation request parsed by MiniMax-H3's request processor.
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
    pub extra_params_json: Vec<u8>,
}

impl VideoSpec {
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

/// A request MiniMax-H3 refuses, or an internal processing error.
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
    /// A prompt longer than the deployment's longest prompt capacity: `rows` prompt rows, the
    /// request's text and its references' vision tokens, against `capacity`.
    PromptCapacity {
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
                "{param}: the references take {rows} denoiser rows, more than the {capacity} this deployment serves (`video_config.max_condition_rows`)"
            ),
            Self::PromptCapacity {
                param,
                rows,
                capacity,
            } => write!(
                f,
                "{param}: the prompt and its references' vision tokens take {rows} prompt rows, more than the {capacity} of this deployment's longest prompt (`max_model_len`)"
            ),
            Self::Internal(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for InputError {}

/// A processed condition, before its media bytes are encoded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConditionInput {
    pub role: ConditionRole,
    pub media: ConditionMedia,
    pub vision: Option<ConditionVision>,
    pub latent_units: Vec<u32>,
    pub audio_rows: u32,
}

/// A lowered video request ready for model scheduling.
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
