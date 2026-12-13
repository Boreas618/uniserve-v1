//! Duration alignment, start offsets, and soundtrack clip sizing rules for MiniMax-H3 requests.

use serde::Serialize;

use crate::request::video::frames::requested_frames;
use crate::request::video::media::{AudioMetadata, resampled_len};
use crate::request::video::{InputError, Length, VideoConfig};
use crate::request::{AUDIO_SAMPLE_RATE, FPS, FRAMES, MIN_SECONDS, audio_latents, track_rows};

/// The public request parameter that states the request's length: `num_frames` when it states a
/// frame count, `seconds` otherwise (a request that states none is refused for want of `seconds`).
fn length_param(request: &VideoConfig) -> &'static str {
    match request.length {
        Some(Length::Frames(_)) => "num_frames",
        Some(Length::Seconds(_)) | None => "seconds",
    }
}

/// The output frame count of an explicit duration: `seconds * FPS` rounded half to even
/// ([`requested_frames`]), extended upward to the next count of the frame rule
/// ([`FrameClips::align_up`](crate::request::video::frames::FrameClips::align_up)). The output may
/// therefore last longer than requested: 4 seconds yield 107 frames and 15 seconds 362.
///
/// # Errors
///
/// When `seconds` is not finite or lies outside `[MIN_SECONDS, max_seconds]`.
pub fn frame_count(seconds: f64, max_seconds: f64) -> Result<u32, String> {
    if !seconds.is_finite() || !(MIN_SECONDS..=max_seconds).contains(&seconds) {
        return Err(format!(
            "video duration must be a finite number of seconds in [{MIN_SECONDS}, {max_seconds}]"
        ));
    }
    Ok(FRAMES.align_up(requested_frames(seconds, FPS)))
}

/// Units of a `rate` timeline skipped by a start offset of `seconds`.
pub(crate) fn start_offset(seconds: f64, rate: f64) -> u64 {
    // Start offsets are validated finite and non-negative.
    (seconds * rate + 0.5).floor() as u64
}

/// The refusal of a request that states no length and cannot take one from a soundtrack: a
/// `ref2va` request exactly one of whose references carries audio lasts as long as that track
/// after its start offset, and every other request states its length. `known` counts the
/// references known to carry audio.
pub(crate) fn unstated_length(request: &VideoConfig, known: usize) -> InputError {
    InputError::invalid(
        length_param(request),
        format!(
            "is required unless a ref2va request has exactly one reference with audio, got {known}"
        ),
    )
}

/// The samples of a soundtrack the request conditions on: what the media reader decodes
/// ([`crate::request::video::AudioClip`]) and the latents it encodes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AudioClip {
    /// The native sample rate.
    pub sample_rate: u32,
    /// Native samples skipped at the start.
    pub start_sample: u64,
    /// Native samples kept after the start offset.
    pub source_samples: u64,
    /// Samples after resampling to [`AUDIO_SAMPLE_RATE`].
    pub samples: u64,
    /// Audio latents per channel.
    pub latents: u32,
}

impl AudioClip {
    /// Denoiser rows of the clip: one per latent per stereo channel ([`track_rows`]).
    pub const fn rows(&self) -> u32 {
        track_rows(self.latents)
    }

    /// What the media reader decodes.
    pub(super) const fn media(&self) -> crate::request::video::AudioClip {
        crate::request::video::AudioClip {
            sample_rate: self.sample_rate,
            start_sample: self.start_sample,
            source_samples: self.source_samples,
            samples: self.samples,
        }
    }
}

/// Sizes a soundtrack: start offset, truncation, resampling to [`AUDIO_SAMPLE_RATE`], latents.
///
/// The first `floor(s * rate + 0.5)` samples are skipped and the rest is truncated at the native
/// rate to the generated duration, `frames` at [`FPS`], as the reference does before it resamples
/// ([`resampled_len`]); the track encodes to one latent per audio hop, the last one padded
/// ([`audio_latents`]).
///
/// # Errors
///
/// When the offset lies past the end of the soundtrack, or its latents exceed `u32`.
pub fn audio_clip(
    media: &AudioMetadata,
    start_seconds: f64,
    frames: u32,
) -> Result<AudioClip, String> {
    let rate = media.sample_rate;
    let start_sample = start_offset(start_seconds, f64::from(rate));
    if start_sample >= media.samples {
        return Err("start_time_seconds lies past the end of the audio track".to_owned());
    }
    let available = media.samples - start_sample;
    // The reference truncates to `int(frames / fps * rate)` samples.
    let limit = (f64::from(frames) / f64::from(FPS) * f64::from(rate)).trunc() as u64;
    let source = available.min(limit);
    let samples = resampled_len(source, rate, AUDIO_SAMPLE_RATE);
    Ok(AudioClip {
        sample_rate: rate,
        start_sample,
        source_samples: source,
        samples,
        latents: u32::try_from(audio_latents(samples))
            .map_err(|_| "the audio track is too long".to_owned())?,
    })
}
