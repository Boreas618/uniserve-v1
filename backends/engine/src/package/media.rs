//! Model-agnostic `MediaObject` host backend over `backends/media`.
//!
//! Exposes pure container decoding, probing, LANCZOS image resizing, H.264/AAC encoding, and MP4
//! muxing to host-side WebAssembly packages (`Processor`, `Handler`) with zero model knowledge.

use std::io::Write;
use std::time::Duration;

use media::codec::{Rgb24Frames, encode_audio_track, encode_video_unit};
use media::mux::Container;
use media::probe::{decoded_track, probe_container, probe_image, readable};
use media::read::{AudioTransform, ImageTransform, VideoClip, read_audio, read_image, read_video};
use media::resample::{bicubic_antialias_u8, lanczos_resize};
use serde_json::json;
use uniserve::objects::MediaObject;
use uniserve::{Error, Result};

/// Default timeout for container probes executed through `uniserve-media`.
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// Stateless host service implementing [`MediaObject`] over `backends/media`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HostMedia;

impl MediaObject for HostMedia {
    fn decode_image(&self, bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
        let facts = probe_image(bytes).map_err(|err| Error::new(err.to_string()))?;
        let transform = ImageTransform {
            resized: (facts.width, facts.height),
            window: (0, 0, facts.width, facts.height),
        };
        let len = (facts.width as usize)
            .checked_mul(facts.height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::new("decoded image exceeds host address space"))?;
        let mut rgb = vec![0_u8; len];
        read_image(bytes, &transform, &mut rgb).map_err(|err| Error::new(err.to_string()))?;
        Ok((facts.width, facts.height, rgb))
    }

    fn probe(&self, kind: &str, bytes: &[u8]) -> Result<Vec<u8>> {
        match kind {
            "image" => {
                let facts = probe_image(bytes).map_err(|err| Error::new(err.to_string()))?;
                serde_json::to_vec(&json!({
                    "kind": "image",
                    "width": facts.width,
                    "height": facts.height,
                }))
                .map_err(Error::from)
            }
            "audio" => {
                let track = decoded_track(bytes).map_err(|err| Error::new(err.to_string()))?;
                serde_json::to_vec(&json!({
                    "kind": "audio",
                    "sample_rate": track.rate,
                    "channels": track.channels,
                    "samples": track.samples,
                }))
                .map_err(Error::from)
            }
            "video" => {
                let container = probe_container(bytes, &readable::VIDEO_DEMUXERS, PROBE_TIMEOUT)
                    .map_err(|err| Error::new(err.to_string()))?;
                let video = container
                    .video
                    .ok_or_else(|| Error::new("container holds no video stream"))?;
                let displayed = video
                    .displayed()
                    .map_err(|err| Error::new(err.to_string()))?;
                let soundtrack = if container.audio.is_some() {
                    let track = decoded_track(bytes).map_err(|err| Error::new(err.to_string()))?;
                    Some(json!({
                        "sample_rate": track.rate,
                        "channels": track.channels,
                        "samples": track.samples,
                    }))
                } else {
                    None
                };
                let frame_rate = video.frame_rate.map(|(numerator, denominator)| {
                    json!({
                        "numerator": numerator,
                        "denominator": denominator,
                    })
                });
                serde_json::to_vec(&json!({
                    "kind": "video",
                    "display_width": displayed.width,
                    "display_height": displayed.height,
                    "width": video.width,
                    "height": video.height,
                    "frame_rate": frame_rate,
                    "frames": video.frames,
                    "soundtrack": soundtrack,
                }))
                .map_err(Error::from)
            }
            other => Err(Error::new(format!("unsupported media probe kind `{other}`"))),
        }
    }

    fn resize_image(
        &self,
        rgb: &[u8],
        (src_w, src_h): (u32, u32),
        (dst_w, dst_h): (u32, u32),
        (left, top, crop_w, crop_h): (u32, u32, u32, u32),
    ) -> Result<Vec<u8>> {
        let expected = src_w as usize * src_h as usize * 3;
        if rgb.len() != expected {
            return Err(Error::new(format!(
                "resize_image expected {expected} RGB24 bytes for {src_w}x{src_h}, got {}",
                rgb.len()
            )));
        }
        let resized = if (src_w, src_h) == (dst_w, dst_h) {
            rgb.to_vec()
        } else {
            lanczos_resize(rgb, src_w, src_h, dst_w, dst_h)
                .map_err(|err| Error::new(err.to_string()))?
        };
        if (left, top, crop_w, crop_h) == (0, 0, dst_w, dst_h) {
            return Ok(resized);
        }
        if left.saturating_add(crop_w) > dst_w || top.saturating_add(crop_h) > dst_h {
            return Err(Error::new(format!(
                "crop ({left},{top},{crop_w},{crop_h}) exceeds resized {dst_w}x{dst_h}"
            )));
        }
        let mut out = Vec::with_capacity(crop_w as usize * crop_h as usize * 3);
        let row_stride = dst_w as usize * 3;
        let x0 = left as usize * 3;
        let row_len = crop_w as usize * 3;
        for y in top as usize..(top + crop_h) as usize {
            let start = y * row_stride + x0;
            out.extend_from_slice(&resized[start..start + row_len]);
        }
        Ok(out)
    }

    fn resample_bicubic(
        &self,
        planes: &[u8],
        channels: u32,
        (src_w, src_h): (u32, u32),
        (dst_w, dst_h): (u32, u32),
    ) -> Result<Vec<u8>> {
        bicubic_antialias_u8(planes, channels as usize, src_h, src_w, dst_h, dst_w)
            .map_err(|err| Error::new(err.to_string()))
    }

    fn decode_video(
        &self,
        bytes: &[u8],
        fps: u32,
        width: u32,
        height: u32,
        start_frame: u32,
        frames: u32,
    ) -> Result<Vec<u8>> {
        let mut file = tempfile::tempfile().map_err(|err| Error::new(err.to_string()))?;
        file.write_all(bytes)
            .map_err(|err| Error::new(err.to_string()))?;
        let clip = VideoClip {
            frame_rate: fps,
            resolution: (width, height),
            frames,
            vae_frames: frames,
            start_frame,
        };
        let len = (frames as usize)
            .checked_mul(width as usize)
            .and_then(|n| n.checked_mul(height as usize))
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::new("decoded video clip exceeds host address space"))?;
        let mut out = vec![0_u8; len];
        read_video(&file, &clip, &mut out).map_err(|err| Error::new(err.to_string()))?;
        Ok(out)
    }

    fn decode_audio(
        &self,
        bytes: &[u8],
        native_rate: u32,
        target_rate: u32,
        start_sample: u64,
        source_samples: u64,
        samples: u64,
    ) -> Result<Vec<u8>> {
        let transform = AudioTransform {
            native_rate,
            start: start_sample as usize,
            source_samples: source_samples as usize,
            samples: samples as usize,
            rate: target_rate,
        };
        let total = (samples as usize)
            .checked_mul(2)
            .ok_or_else(|| Error::new("decoded audio exceeds host address space"))?;
        let mut planar = vec![0.0_f32; total];
        read_audio(bytes, &transform, &mut planar).map_err(|err| Error::new(err.to_string()))?;
        let mut out = Vec::with_capacity(planar.len() * std::mem::size_of::<f32>());
        for sample in planar {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        Ok(out)
    }

    fn encode_video(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        frames: u32,
        fps: u32,
    ) -> Result<Vec<u8>> {
        let expected = frames as usize * width as usize * height as usize * 3;
        if rgb.len() != expected {
            return Err(Error::new(format!(
                "encode_video expected {expected} bytes for {frames}x{height}x{width}x3, got {}",
                rgb.len()
            )));
        }
        encode_video_unit(
            Rgb24Frames {
                pixels: rgb,
                height,
                width,
            },
            fps,
        )
        .map_err(|err| Error::new(err.to_string()))
    }

    fn encode_audio(&self, pcm: &[u8], sample_rate: u32) -> Result<Vec<u8>> {
        if !pcm.len().is_multiple_of(4) {
            return Err(Error::new(
                "encode_audio requires interleaved stereo i16 PCM (multiple of 4 bytes)",
            ));
        }
        let samples = pcm.len() / 4;
        let interleaved: Vec<i16> = pcm
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        encode_audio_track(&interleaved, samples, sample_rate)
            .map_err(|err| Error::new(err.to_string()))
    }

    fn mux_mp4(
        &self,
        units: &[Vec<u8>],
        audio: &[u8],
        frame_rate: u32,
        audio_rate: u32,
    ) -> Result<Vec<u8>> {
        let first = units
            .first()
            .ok_or_else(|| Error::new("mux_mp4 requires at least one encoded video unit"))?;
        let mut container =
            Container::open(first, frame_rate, audio_rate).map_err(|err| Error::new(err.to_string()))?;
        let mut offset = 0i64;
        for unit in units {
            offset = container
                .append(unit, offset)
                .map_err(|err| Error::new(err.to_string()))?;
        }
        container
            .finish(audio)
            .map_err(|err| Error::new(err.to_string()))
    }
}
