//! Image and video payload shapes, decoded artifacts, and per-request modality attachments.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::{Value, json};

/// A video's raster in pixels, its frame count and its frame rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct VideoShape {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
}

impl VideoShape {
    /// The raster as the API spells it.
    pub fn size(&self) -> String {
        format!("{}x{}", self.width, self.height)
    }

    /// The duration the frames span at the frame rate.
    pub fn duration_s(&self) -> f64 {
        f64::from(self.frames) / f64::from(self.fps)
    }
}

/// A validated image: its bytes and what its content states. `mime` is the
/// detected format, and `sample_filename` the digest with the format's
/// extension.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub data: Vec<u8>,
    pub sha256: String,
    pub mime: String,
    pub width: u32,
    pub height: u32,
    pub sample_filename: String,
}

impl DecodedImage {
    /// What a record keeps of the image: everything but its bytes.
    pub fn metadata(&self) -> Value {
        json!({
            "sha256": self.sha256,
            "byte_size": self.data.len(),
            "mime": self.mime,
            "width": self.width,
            "height": self.height,
            "sample_filename": self.sample_filename,
        })
    }
}

/// A validated MP4 and what its streams state. The frame rate is the video
/// stream's average rate as an exact rational, and `audio_samples` counts
/// samples per channel.
#[derive(Debug, Clone)]
pub struct DecodedVideo {
    pub data: Vec<u8>,
    pub sha256: String,
    pub mime: String,
    pub width: u32,
    pub height: u32,
    pub frame_count: u64,
    pub fps_numerator: u64,
    pub fps_denominator: u64,
    pub video_codec: String,
    pub audio_codec: String,
    pub audio_channels: u32,
    pub audio_sample_rate: u32,
    pub audio_samples: u64,
    pub sample_filename: String,
    pub video_variance: f64,
    pub audio_rms: f64,
}

impl DecodedVideo {
    /// The frame rate.
    pub fn fps(&self) -> f64 {
        self.fps_numerator as f64 / self.fps_denominator as f64
    }

    /// The duration the decoded frames span.
    pub fn video_duration_s(&self) -> f64 {
        self.frame_count as f64 / self.fps()
    }

    /// The duration the decoded samples span.
    pub fn audio_duration_s(&self) -> f64 {
        self.audio_samples as f64 / f64::from(self.audio_sample_rate)
    }

    /// What a record keeps of the video: everything but its bytes.
    pub fn metadata(&self) -> Value {
        json!({
            "sha256": self.sha256,
            "byte_size": self.data.len(),
            "mime": self.mime,
            "width": self.width,
            "height": self.height,
            "frame_count": self.frame_count,
            "fps_numerator": self.fps_numerator,
            "fps_denominator": self.fps_denominator,
            "video_codec": self.video_codec,
            "audio_codec": self.audio_codec,
            "audio_channels": self.audio_channels,
            "audio_sample_rate": self.audio_sample_rate,
            "audio_samples": self.audio_samples,
            "video_variance": self.video_variance,
            "audio_rms": self.audio_rms,
            "video_duration_s": self.video_duration_s(),
            "audio_duration_s": self.audio_duration_s(),
            "sample_filename": self.sample_filename,
        })
    }
}

/// Image modality outputs and timings; absent for text-only and video requests.
#[derive(Debug, Clone, Default)]
pub(super) struct ImageData {
    pub(super) count: usize,
    pub(super) latencies: Vec<f64>,
    pub(super) first_latency: Option<f64>,
    pub(super) first_done_time: Option<f64>,
    pub(super) steps: Vec<u64>,
    pub(super) decoded: Vec<DecodedImage>,
}

/// Video modality outputs, server timings, and media check results; absent for
/// text and image requests.
#[derive(Debug, Clone, Default)]
pub(super) struct VideoData {
    pub(super) decoded: Option<DecodedVideo>,
    pub(super) body: Option<Vec<u8>>,
    pub(super) mime: String,
    pub(super) shape: Option<VideoShape>,
    pub(super) served_shape: Option<VideoShape>,
    pub(super) server_inference_s: Option<f64>,
    pub(super) server_stage_s: BTreeMap<String, f64>,
    pub(super) server_peak_storage_mib: Option<f64>,
    pub(super) media_checks: BTreeMap<String, bool>,
    pub(super) original_output: Option<Value>,
}

/// A finite floating-point value parsed from a JSON number or decimal string.
pub(super) fn finite_number(value: &Value) -> Option<f64> {
    let number = match value {
        Value::Number(number) => number.as_f64()?,
        Value::String(text) => text.trim().parse().ok()?,
        _ => return None,
    };
    number.is_finite().then_some(number)
}

/// The video shape a server reported as `"WxH"`, frame count, and frame rate.
pub(super) fn parse_served_shape(
    size: Option<&str>,
    frames: Option<&str>,
    fps: Option<&str>,
) -> Option<VideoShape> {
    let (width, height) = size?.split_once('x')?;
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    if !digits(width) || !digits(height) {
        return None;
    }
    let width: u32 = width.parse().ok()?;
    let height: u32 = height.parse().ok()?;
    let frames: u32 = frames?.trim().parse().ok()?;
    let fps: u32 = fps?.trim().parse().ok()?;
    (width > 0 && height > 0 && frames >= 1 && fps >= 1).then_some(VideoShape {
        width,
        height,
        frames,
        fps,
    })
}
