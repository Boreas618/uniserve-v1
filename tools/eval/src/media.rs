//! Generated media, decoded in full and described by what its content states.
//!
//! An image is held to its detected format; an MP4 must hold one video and one
//! audio stream, both of which decode. What the media must be for the point's
//! task (its codecs, raster, frame count and soundtrack) is the task's check,
//! not this module's.

use std::io::Write as _;
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::record::{DecodedImage, DecodedVideo, hex};

/// The formats a generated image may have: its media type and its sample's file
/// extension.
const IMAGE_FORMATS: &[(image::ImageFormat, &str, &str)] = &[
    (image::ImageFormat::Png, "image/png", "png"),
    (image::ImageFormat::Jpeg, "image/jpeg", "jpg"),
    (image::ImageFormat::WebP, "image/webp", "webp"),
    (image::ImageFormat::Gif, "image/gif", "gif"),
    (image::ImageFormat::Bmp, "image/bmp", "bmp"),
];

/// A declared image type in its canonical spelling.
fn canonical_mime(mime: &str) -> String {
    let mime = mime.trim().to_lowercase();
    match mime.as_str() {
        "image/jpg" => "image/jpeg".to_owned(),
        "image/x-png" => "image/png".to_owned(),
        _ => mime,
    }
}

/// Decodes an image fully; its sample is named by the digest of its bytes.
///
/// # Errors
///
/// The stable classifier `response_undecodable_image`,
/// `response_unsupported_image_format` or `response_image_mime_mismatch`.
pub fn inspect_image(data: Vec<u8>, declared: Option<&str>) -> Result<DecodedImage, &'static str> {
    let format = image::guess_format(&data).map_err(|_| "response_undecodable_image")?;
    let (_, mime, extension) = IMAGE_FORMATS
        .iter()
        .find(|(known, _, _)| *known == format)
        .ok_or("response_unsupported_image_format")?;
    let decoded = image::load_from_memory_with_format(&data, format)
        .map_err(|_| "response_undecodable_image")?;
    if decoded.width() == 0 || decoded.height() == 0 {
        return Err("response_undecodable_image");
    }
    if declared.is_some_and(|declared| canonical_mime(declared) != *mime) {
        return Err("response_image_mime_mismatch");
    }
    let sha256 = hex(&Sha256::digest(&data));
    Ok(DecodedImage {
        sample_filename: format!("{sha256}.{extension}"),
        sha256,
        mime: (*mime).to_owned(),
        width: decoded.width(),
        height: decoded.height(),
        data,
    })
}

/// Why an MP4 response is invalid: a stable classifier, which the summary
/// counts records by, and the detail.
#[derive(Debug)]
pub struct VideoError {
    pub classifier: &'static str,
    pub message: String,
}

impl VideoError {
    fn new(classifier: &'static str, message: impl Into<String>) -> Self {
        Self {
            classifier,
            message: message.into(),
        }
    }
}

/// How long the demuxer may take over one response.
const PROBE_TIMEOUT: Duration = Duration::from_secs(60);

/// Target byte budget for decoded RGB24 video chunks when computing streaming
/// Welford pixel variance, preventing full-clip OOM on high-resolution videos.
const VIDEO_CHUNK_BYTES: usize = 32 * 1024 * 1024;

/// Numerically stable, O(1)-memory Welford online population variance
/// accumulator.
#[derive(Default)]
struct Welford {
    count: u64,
    mean: f64,
    m2: f64,
}

impl Welford {
    fn push(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
    }

    fn extend_bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.push(f64::from(byte));
        }
    }

    fn variance(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            (self.m2 / self.count as f64).max(0.0)
        }
    }
}

/// Computes the RMS of interleaved PCM frames laid out with `layout_channels`
/// samples per frame, accumulating over the stream's actual `active_channels`
/// (e.g., 1 for a mono track that `media::read_audio` duplicated to stereo).
fn audio_rms(pcm: &[f32], active_channels: usize, layout_channels: usize) -> f64 {
    if pcm.is_empty() || active_channels == 0 || layout_channels == 0 {
        return 0.0;
    }
    let channels = active_channels.min(layout_channels);
    let mut sum_sq = 0.0f64;
    let mut count = 0u64;
    for frame in pcm.chunks_exact(layout_channels) {
        for &sample in &frame[..channels] {
            let value = f64::from(sample);
            sum_sq += value * value;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt()
    }
}

/// Exact floating-point FPS of a reduced rational `(numerator, denominator)`.
fn exact_fps(numerator: u32, denominator: u32) -> f64 {
    f64::from(numerator) / f64::from(denominator.max(1))
}

/// Decodes one MP4's video and audio streams fully and states what they hold:
/// frame and sample counts from the decode, the rational frame rate, the codecs,
/// the pixels' variance over every RGB value of every frame, and the soundtrack's
/// RMS over every sample of every channel.
///
/// # Errors
///
/// When the body is empty, its declared type is not `video/mp4` (parameters
/// after `;` aside), it does not hold exactly one video and one audio stream,
/// the video stream has no frame rate, or either stream decodes nothing.
pub fn inspect_video(data: &[u8], declared: &str) -> Result<DecodedVideo, VideoError> {
    if data.is_empty() {
        return Err(VideoError::new(
            "response_empty_video",
            "video response body is empty",
        ));
    }
    let mime = declared
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_lowercase();
    if mime != "video/mp4" {
        return Err(VideoError::new(
            "response_invalid_video_mime",
            format!("expected video/mp4, received {declared:?}"),
        ));
    }
    let undecodable = |error: &dyn std::fmt::Display| {
        VideoError::new(
            "response_undecodable_video",
            format!("MP4 decode failed: {error}"),
        )
    };
    let container = media::probe::probe_container(data, &["mov", "mp4"], PROBE_TIMEOUT)
        .map_err(|error| undecodable(&error))?;
    let (Some(video), Some(audio)) = (container.video, container.audio) else {
        return Err(VideoError::new(
            "response_invalid_media_streams",
            "the output must contain one video and one audio stream",
        ));
    };
    let (numerator, denominator) = video.frame_rate.ok_or_else(|| {
        VideoError::new(
            "response_missing_video_rate",
            "video stream has no average frame rate",
        )
    })?;
    // The rate as an exact rational in lowest terms and exact `f64`.
    let divisor = gcd(numerator, denominator);
    let (fps_numerator, fps_denominator) = (numerator / divisor, denominator / divisor);
    let fps = exact_fps(fps_numerator, fps_denominator);
    let track = media::probe::decoded_track(data).map_err(|error| undecodable(&error))?;
    if video.frames < 1 || track.samples < 1 {
        return Err(VideoError::new(
            "response_undecodable_video",
            "video or audio stream decoded no frames",
        ));
    }
    let max_channels = media::probe::readable::AUDIO_CHANNELS;
    if audio.channels == 0 || audio.channels > max_channels {
        return Err(VideoError::new(
            "response_undecodable_video",
            format!(
                "audio stream has {} channels (supported: 1..={max_channels})",
                audio.channels
            ),
        ));
    }

    // Stream frames in bounded RGB24 chunks and accumulate variance with
    // Welford's online algorithm to keep peak memory bounded and avoid
    // catastrophic cancellation.
    let frames = u32::try_from(video.frames).map_err(|error| undecodable(&error))?;
    let clip_rate = (fps.round() as u32).max(1);
    let frame_bytes = (video.width as usize)
        .checked_mul(video.height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| undecodable(&"video frame size overflow"))?;
    if frame_bytes == 0 {
        return Err(VideoError::new(
            "response_undecodable_video",
            "video frame has zero pixels",
        ));
    }
    let chunk_frames = (VIDEO_CHUNK_BYTES / frame_bytes)
        .max(1)
        .min(frames as usize) as u32;
    let mut file = tempfile::tempfile().map_err(|error| undecodable(&error))?;
    file.write_all(data).map_err(|error| undecodable(&error))?;
    let mut pixels = vec![0u8; chunk_frames as usize * frame_bytes];
    let mut welford = Welford::default();
    let mut start_frame = 0u32;
    while start_frame < frames {
        let count = (frames - start_frame).min(chunk_frames);
        let clip = media::read::VideoClip {
            frame_rate: clip_rate,
            resolution: (video.width, video.height),
            frames: count,
            vae_frames: count,
            start_frame,
        };
        let slice = &mut pixels[..count as usize * frame_bytes];
        media::read_video(&file, &clip, slice).map_err(|error| undecodable(&error))?;
        welford.extend_bytes(slice);
        start_frame += count;
    }
    let variance = welford.variance();

    // `media::read_audio` always outputs `AUDIO_CHANNELS` (stereo) interleaved
    // float32 samples per frame, duplicating mono tracks to both channels.
    // Allocate for its output layout and compute RMS over the track's actual
    // `audio.channels`.
    let layout_channels = max_channels as usize;
    let transform = media::read::AudioTransform {
        native_rate: track.rate,
        start: 0,
        source_samples: track.samples,
        samples: track.samples,
        rate: track.rate,
    };
    let pcm_len = track
        .samples
        .checked_mul(layout_channels)
        .ok_or_else(|| undecodable(&"audio buffer size overflow"))?;
    let mut pcm = vec![0f32; pcm_len];
    media::read_audio(data, &transform, &mut pcm).map_err(|error| undecodable(&error))?;
    let rms = audio_rms(&pcm, audio.channels as usize, layout_channels);

    let sha256 = hex(&Sha256::digest(data));
    Ok(DecodedVideo {
        data: data.to_vec(),
        sample_filename: format!("{sha256}.mp4"),
        sha256,
        mime,
        width: video.width,
        height: video.height,
        frame_count: video.frames,
        fps_numerator: u64::from(fps_numerator),
        fps_denominator: u64::from(fps_denominator),
        video_codec: video.codec,
        audio_codec: audio.codec,
        audio_channels: audio.channels,
        audio_sample_rate: track.rate,
        audio_samples: track.samples as u64,
        video_variance: variance,
        audio_rms: rms,
    })
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn welford_variance_is_stable_and_matches_bytes() {
        let mut welford = Welford::default();
        welford.extend_bytes(&[10, 20, 30]);
        // Population variance of [10, 20, 30] is ((10^2 + 0 + 10^2) / 3) = 200/3.
        assert!((welford.variance() - (200.0 / 3.0)).abs() < 1e-12);

        let mut constant = Welford::default();
        constant.extend_bytes(&[128; 64]);
        assert_eq!(constant.variance(), 0.0);
    }

    #[test]
    fn audio_rms_respects_active_channels_and_exact_fps() {
        // Stereo layout [L0, R0, L1, R1] with active_channels=1 uses only L0, L1.
        let pcm = [1.0f32, 0.0, 1.0, 0.0];
        assert!((audio_rms(&pcm, 1, 2) - 1.0).abs() < 1e-12);
        // With active_channels=2, RMS is sqrt((1 + 0 + 1 + 0) / 4) = sqrt(0.5).
        assert!((audio_rms(&pcm, 2, 2) - 0.5f64.sqrt()).abs() < 1e-12);

        // 24000/1001 ≈ 23.976 fps must not be rounded up via integer div_ceil.
        let fps = exact_fps(24000, 1001);
        assert!((fps - (24000.0 / 1001.0)).abs() < 1e-12);
        assert_eq!((fps.round() as u32).max(1), 24);
    }
}
