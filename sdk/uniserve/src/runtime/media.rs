//! Model-agnostic media container decoding, probing, resizing, encoding, and MP4 muxing
//! provided by the base (`backends/media`) to host-side packages (`Processor`, `Handler`).

use crate::Result;
use crate::base;

/// Decodes an image container (PNG, JPEG, WebP; EXIF orientation applied) into
/// `(width, height, rgb24)`.
pub fn decode_image(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    base::media_decode_image(bytes)
}

/// Probes an `"image"`, `"video"`, or `"audio"` container and returns JSON metadata bytes.
pub fn probe(kind: &str, bytes: &[u8]) -> Result<Vec<u8>> {
    base::media_probe(kind, bytes)
}

/// Resizes `rgb` (`src = (width, height)`) with LANCZOS to `resized = (width, height)` and keeps
/// the window `crop = (left, top, width, height)`.
pub fn resize_image(
    rgb: &[u8],
    src: (u32, u32),
    resized: (u32, u32),
    crop: (u32, u32, u32, u32),
) -> Result<Vec<u8>> {
    base::media_resize_image(rgb, src, resized, crop)
}

/// Resamples planar u8 channels (`[channels, src_h, src_w]`) to `(dst_w, dst_h)` with
/// antialiased bicubic filtering.
pub fn resample_bicubic(
    planes: &[u8],
    channels: u32,
    src: (u32, u32),
    dst: (u32, u32),
) -> Result<Vec<u8>> {
    base::media_resample_bicubic(planes, channels, src, dst)
}

/// Decodes a video container to RGB24 frames at `fps` scaled to `(width, height)`, keeping
/// `frames` frames from `start_frame`.
pub fn decode_video(
    bytes: &[u8],
    fps: u32,
    width: u32,
    height: u32,
    start_frame: u32,
    frames: u32,
) -> Result<Vec<u8>> {
    base::media_decode_video(bytes, fps, width, height, start_frame, frames)
}

/// Decodes an audio container to planar F32 stereo resampled from `native_rate` to `target_rate` Hz.
pub fn decode_audio(
    bytes: &[u8],
    native_rate: u32,
    target_rate: u32,
    start_sample: u64,
    source_samples: u64,
    samples: u64,
) -> Result<Vec<u8>> {
    base::media_decode_audio(
        bytes,
        native_rate,
        target_rate,
        start_sample,
        source_samples,
        samples,
    )
}

/// Encodes RGB24 frames (`[frames, height, width, 3]`) at `fps` into an H.264 MP4 unit.
pub fn encode_video(
    rgb: &[u8],
    width: u32,
    height: u32,
    frames: u32,
    fps: u32,
) -> Result<Vec<u8>> {
    base::media_encode_video(rgb, width, height, frames, fps)
}

/// Encodes interleaved stereo S16LE PCM samples at `sample_rate` into an AAC MP4 track.
pub fn encode_audio(pcm: &[u8], sample_rate: u32) -> Result<Vec<u8>> {
    base::media_encode_audio(pcm, sample_rate)
}

/// Muxes encoded H.264 video units and an AAC audio track into one MP4 container.
pub fn mux_mp4(
    units: &[Vec<u8>],
    audio: &[u8],
    frame_rate: u32,
    audio_rate: u32,
) -> Result<Vec<u8>> {
    base::media_mux_mp4(units, audio, frame_rate, audio_rate)
}
