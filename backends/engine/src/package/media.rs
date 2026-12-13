//! Model-agnostic `Media` host backend over `backends/media`.
//!
//! Exposes pure container decoding, probing, LANCZOS image resizing, H.264/AAC encoding, and MP4
//! muxing to host-side WebAssembly packages (`Processor`, `Handler`) with zero model knowledge,
//! and decodes the frame of an image a model's content function encodes
//! (`runner::step::stage`). Images are probed and decoded in this process
//! (`media::probe::probe_image`, `media::read::read_image`), so image inputs need no media
//! component; audio and video calls run in the `hlse-media` child.
//!
//! The extents a package passes are its own, so every result is sized with checked arithmetic
//! and refused before the host does the work when it exceeds [`PACKAGE_BYTES`], the most a
//! package's linear memory can receive. Each call is bounded in time too (an FFmpeg call by the
//! media child's deadline, a resize by its bounded raster), and the processors and handlers are
//! lent this object as a charged service (`registry::Objects::register_charged_service`), so the
//! time of all a package's calls counts against its call's deadline: a package cannot keep the
//! host working on its behalf beyond its deadline by calling repeatedly.

use std::io::Write;
use std::num::NonZeroUsize;
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use hlse::objects::Media;
use hlse::{Error, Result};
use media::codec::{Rgb24Frames, encode_audio_track, encode_video_unit};
use media::mux::Mp4Muxer;
use media::probe::{decoded_track, probe_container, probe_image, readable};
use media::read::{AudioTransform, ImageTransform, VideoClip, read_audio, read_image, read_video};
use media::resample::lanczos_resize;
use serde_json::json;
use service::span::{self, Stage};

/// The bound the deployment puts on media probes (`media_config.probe_timeout`,
/// `media_config.max_concurrent_probes`): how long a demuxer may read the streams of one audio or
/// video medium, and how many media are probed at once.
///
/// One bound holds for every probe of the process, whichever processor or handler of whichever
/// request asks for it ([`configure_probes`]): a probe waits for a free place before it starts
/// and frees it when it ends, so the probes of concurrent requests share the places.
#[derive(Debug)]
pub(crate) struct MediaProbeLimits {
    timeout: Duration,
    /// The probes that may start now; a probe waits on `freed` while none may.
    free: Mutex<usize>,
    freed: Condvar,
}

impl MediaProbeLimits {
    /// The bound `media` states: its `probe_timeout`, and `max_concurrent_probes` places, or as
    /// many as the process's available parallelism (its CPU set and quota) when it states none.
    pub(crate) fn new(media: &proto::config::MediaConfig) -> Self {
        let places = media.max_concurrent_probes.map_or_else(
            || std::thread::available_parallelism().map_or(1, NonZeroUsize::get),
            NonZeroUsize::get,
        );
        Self {
            timeout: media.probe_timeout,
            free: Mutex::new(places),
            freed: Condvar::new(),
        }
    }

    /// A place to probe one medium in, waiting until one is free; the place frees when the
    /// returned guard drops.
    pub(crate) fn place(&self) -> Permit<'_> {
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        while *free == 0 {
            free = self
                .freed
                .wait(free)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *free -= 1;
        Permit(self)
    }
}

/// A probe's place among the [`MediaProbeLimits`] places, held until it drops.
pub(crate) struct Permit<'a>(&'a MediaProbeLimits);

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        *self.0.free.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.0.freed.notify_one();
    }
}

/// The probe bound of this process: the one [`configure_probes`] stated, else the bound of a
/// deployment that states no media options.
static PROBES: OnceLock<MediaProbeLimits> = OnceLock::new();

/// States the probe bound of this process from its deployment's `media`. An engine process
/// serves the one deployment its launch states, so the bound is stated once, when the process
/// starts and before any package probes; a later statement changes nothing.
pub(crate) fn configure_probes(media: &proto::config::MediaConfig) {
    let _ = PROBES.set(MediaProbeLimits::new(media));
}

/// The probe bound of this process ([`PROBES`]).
fn probes() -> &'static MediaProbeLimits {
    PROBES.get_or_init(|| MediaProbeLimits::new(&proto::config::MediaConfig::default()))
}

/// The most bytes one media call returns to a package: the result is copied into the package's
/// linear memory, which its budget bounds (`registry::Budget::DAEMON`, the budget of the
/// processors and handlers this object serves), so a larger result could never be delivered.
const PACKAGE_BYTES: usize = registry::Budget::DAEMON.memory;

/// The bytes of a result `what` whose extents are `factors`.
///
/// # Errors
///
/// When the product overflows or exceeds [`PACKAGE_BYTES`].
fn result_bytes(what: &str, factors: &[u64]) -> Result<usize> {
    factors
        .iter()
        .try_fold(1u64, |product, &factor| product.checked_mul(factor))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .filter(|&bytes| bytes <= PACKAGE_BYTES)
        .ok_or_else(|| {
            Error::new(format!(
                "{what} of extents {factors:?} exceeds the {PACKAGE_BYTES} bytes a package can \
                 receive"
            ))
        })
}

/// Stateless host service implementing [`Media`] over `backends/media`.
///
/// A call made while a handler handles a request (the request attached to its thread,
/// `service::span::attach`) is a stage of that request: reading a medium (a probe or a decode)
/// its `fetch`, resizing an image for an encoder its `preprocess`. A call no request is attached
/// to records nothing.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HostMedia;

/// The stage `stage` of the request attached to the calling thread, until the guard drops.
fn stage(stage: Stage) -> Option<span::Guard> {
    span::request(stage, span::current())
}

impl Media for HostMedia {
    fn decode_image(&self, bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
        let _fetch = stage(Stage::Fetch);
        // The probe checks the format and the size the header states against the readers' pixel
        // bound before the result is allocated.
        let facts = probe_image(bytes).map_err(|err| Error::new(err.to_string()))?;
        let pixels = u64::from(facts.width) * u64::from(facts.height);
        let transform = ImageTransform {
            resized: (facts.width, facts.height),
            window: (0, 0, facts.width, facts.height),
        };
        let len = result_bytes("a decoded image", &[pixels, 3])?;
        let mut rgb = vec![0_u8; len];
        read_image(bytes, &transform, &mut rgb).map_err(|err| Error::new(err.to_string()))?;
        Ok((facts.width, facts.height, rgb))
    }

    fn probe(&self, kind: &str, bytes: &[u8]) -> Result<Vec<u8>> {
        let _fetch = stage(Stage::Fetch);
        let probes = probes();
        let _place = probes.place();
        match kind {
            "image" => {
                // An image the decoder would refuse (its format, its pixel bound) is refused when
                // it is probed, so a request whose image its processor sized decodes it when its
                // content is encoded.
                let facts = probe_image(bytes).map_err(|err| Error::new(err.to_string()))?;
                serde_json::to_vec(&json!({
                    "kind": "image",
                    "width": facts.width,
                    "height": facts.height,
                }))
                .map_err(Error::from)
            }
            "audio" => {
                // The demuxer reads the track's streams within the deployment's probe time,
                // through the demuxers the audio reader reads (an audio file's, or a video's
                // soundtrack); decoding the track for its extent then runs under the media
                // child's own call deadline.
                let demuxers =
                    [&readable::AUDIO_DEMUXERS[..], &readable::VIDEO_DEMUXERS[..]].concat();
                probe_container(bytes, &demuxers, probes.timeout)
                    .map_err(|err| Error::new(err.to_string()))?;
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
                let container = probe_container(bytes, &readable::VIDEO_DEMUXERS, probes.timeout)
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
            other => Err(Error::new(format!(
                "unsupported media probe kind `{other}`"
            ))),
        }
    }

    fn resize_image(
        &self,
        rgb: &[u8],
        (src_w, src_h): (u32, u32),
        (dst_w, dst_h): (u32, u32),
        (left, top, crop_w, crop_h): (u32, u32, u32, u32),
    ) -> Result<Vec<u8>> {
        let _preprocess = stage(Stage::Preprocess);
        // Two `u32` sides and three channels cannot overflow 128 bits.
        let expected = u128::from(src_w) * u128::from(src_h) * 3;
        if expected != rgb.len() as u128 {
            return Err(Error::new(format!(
                "resize_image expected {expected} RGB24 bytes for {src_w}x{src_h}, got {}",
                rgb.len()
            )));
        }
        result_bytes("a resized image", &[u64::from(dst_w), u64::from(dst_h), 3])?;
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

    fn decode_video(
        &self,
        bytes: &[u8],
        fps: u32,
        width: u32,
        height: u32,
        start_frame: u32,
        frames: u32,
    ) -> Result<Vec<u8>> {
        let _fetch = stage(Stage::Fetch);
        let len = result_bytes(
            "a decoded video clip",
            &[u64::from(frames), u64::from(width), u64::from(height), 3],
        )?;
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
        let _fetch = stage(Stage::Fetch);
        let size = std::mem::size_of::<f32>() as u64;
        let total = result_bytes("a decoded audio track", &[samples, 2, size])? / size as usize;
        let sample_count = |count: u64| {
            usize::try_from(count).map_err(|_| Error::new("an audio sample index exceeds the host"))
        };
        let transform = AudioTransform {
            native_rate,
            start: sample_count(start_sample)?,
            source_samples: sample_count(source_samples)?,
            samples: sample_count(samples)?,
            rate: target_rate,
        };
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
        // Three `u32` extents and three channels cannot overflow 128 bits.
        let expected = u128::from(frames) * u128::from(width) * u128::from(height) * 3;
        if rgb.len() as u128 != expected {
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
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| i16::from_le_bytes(pair))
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
        let mut container = Mp4Muxer::open(first, frame_rate, audio_rate)
            .map_err(|err| Error::new(err.to_string()))?;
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

/// What the base decodes of a media request's condition for a buffer that states `decoding`
/// (`hlse::model::Decoding`): the condition `conditions[index]` of the request's record decoded
/// from its container `container` as its `Decode` states, and the buffer's element type and
/// extents. The bytes lie in the buffer's row-major order, little-endian.
///
/// Its frames: `[frames, height, width, 3]` U8 RGB, an image's kept window or a video's frames.
/// Its soundtrack: `[2, samples]` F32, planar stereo at the model's sample rate.
///
/// Unlike the package's media object, the result is not bounded by a package's memory: it is
/// copied into the request's buffer on the device, which the deployment's profile sized.
///
/// # Errors
///
/// A condition the record does not hold, a decoding the condition has none of (the soundtrack of an
/// image), or a container the media child cannot decode as the record states.
pub(crate) fn condition_decoding(
    conditions: &[hlse::request::Condition],
    decoding: hlse::model::Decoding,
    container: &std::fs::File,
    bytes: &[u8],
) -> Result<(Vec<u8>, hlse::tensor::DType, Vec<usize>)> {
    use hlse::model::Decoding;
    use hlse::request::Decode;

    let (Decoding::Pixels(index) | Decoding::Samples(index)) = decoding;
    let condition = conditions.get(index as usize).ok_or_else(|| {
        Error::new(format!(
            "a buffer reads condition {index} of a record of {} conditions",
            conditions.len()
        ))
    })?;
    let failed =
        |error: media::error::Error| Error::new(format!("decoding condition {index}: {error}"));
    let count = |value: u64| {
        usize::try_from(value).map_err(|_| Error::new("an extent exceeds the host's address space"))
    };

    match (decoding, &condition.decode) {
        (Decoding::Pixels(_), Decode::Image { resized, crop }) => {
            let (_, _, width, height) = *crop;
            let bytes_len = u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|pixels| pixels.checked_mul(3))
                .ok_or_else(|| Error::new("image crop dimensions overflow"))?;
            let mut out = vec![0_u8; count(bytes_len)?];
            let transform = ImageTransform {
                resized: *resized,
                window: *crop,
            };
            read_image(bytes, &transform, &mut out).map_err(failed)?;
            Ok((
                out,
                hlse::tensor::DType::U8,
                vec![1, height as usize, width as usize, 3],
            ))
        }
        (
            Decoding::Pixels(_),
            Decode::Video {
                fps,
                width,
                height,
                start_frame,
                frames,
                ..
            },
        ) => {
            let clip = VideoClip {
                frame_rate: *fps,
                resolution: (*width, *height),
                frames: *frames,
                vae_frames: *frames,
                start_frame: *start_frame,
            };
            let elements = u64::from(*frames)
                .checked_mul(u64::from(*width))
                .and_then(|v| v.checked_mul(u64::from(*height)))
                .and_then(|v| v.checked_mul(3))
                .ok_or_else(|| Error::new("video dimensions overflow"))?;
            let mut out = vec![0_u8; count(elements)?];
            read_video(container, &clip, &mut out).map_err(failed)?;
            Ok((
                out,
                hlse::tensor::DType::U8,
                vec![*frames as usize, *height as usize, *width as usize, 3],
            ))
        }
        (
            Decoding::Samples(_),
            Decode::Audio(track)
            | Decode::Video {
                soundtrack: Some(track),
                ..
            },
        ) => {
            let transform = AudioTransform {
                native_rate: track.native_rate,
                start: count(track.start_sample)?,
                source_samples: count(track.source_samples)?,
                samples: count(track.samples)?,
                rate: track.target_rate,
            };
            let total_samples = transform
                .samples
                .checked_mul(2)
                .ok_or_else(|| Error::new("audio sample count overflows"))?;
            let mut planar = vec![0.0_f32; total_samples];
            read_audio(bytes, &transform, &mut planar).map_err(failed)?;
            let out = planar
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect();
            Ok((out, hlse::tensor::DType::F32, vec![2, transform.samples]))
        }
        (decoding, decode) => Err(Error::new(format!(
            "condition {index} decodes as {decode:?}, which holds no {decoding:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With every place of `max_concurrent_probes` held, a further probe waits, and starts once
    /// a place frees.
    #[test]
    fn a_probe_waits_while_every_place_is_held() {
        let media = proto::config::MediaConfig {
            max_concurrent_probes: NonZeroUsize::new(1),
            ..proto::config::MediaConfig::default()
        };
        let probes = std::sync::Arc::new(MediaProbeLimits::new(&media));
        let held = probes.place();

        let (started, start) = std::sync::mpsc::channel();
        let waiting = {
            let probes = std::sync::Arc::clone(&probes);
            std::thread::spawn(move || {
                let _place = probes.place();
                started.send(()).unwrap();
            })
        };
        assert!(
            start.recv_timeout(Duration::from_millis(200)).is_err(),
            "a second probe started while the only place was held"
        );

        drop(held);
        start
            .recv_timeout(Duration::from_secs(10))
            .expect("the waiting probe starts once the place frees");
        waiting.join().unwrap();
    }

    /// A result a package could not receive is refused before the host does its work: a resize
    /// or a decoded clip or track beyond the package's memory, and extents whose byte count
    /// overflows.
    #[test]
    fn results_beyond_a_package_memory_are_refused_before_the_work() {
        let media = HostMedia;
        assert!(
            media
                .resize_image(&[0; 3], (1, 1), (65_535, 65_535), (0, 0, 65_535, 65_535))
                .is_err()
        );
        assert!(
            media
                .resize_image(&[0; 3], (u32::MAX, u32::MAX), (1, 1), (0, 0, 1, 1))
                .is_err()
        );
        assert!(
            media
                .decode_video(b"", 24, u32::MAX, u32::MAX, 0, u32::MAX)
                .is_err()
        );
        assert!(
            media
                .decode_audio(b"", 16_000, 16_000, 0, 0, u64::MAX)
                .is_err()
        );
        assert!(
            media
                .encode_video(&[0; 3], u32::MAX, u32::MAX, u32::MAX, 24)
                .is_err()
        );
    }

    #[test]
    fn condition_decoding_rejects_overflowing_extents() {
        let file = tempfile::tempfile().unwrap();
        let conditions = vec![
            hlse::request::Condition {
                role: hlse::request::Role::Reference,
                frames: 0,
                height: 0,
                width: 0,
                audio_samples: 0,
                decode: hlse::request::Decode::Video {
                    fps: 24,
                    width: u32::MAX,
                    height: u32::MAX,
                    start_frame: 0,
                    frames: u32::MAX,
                    soundtrack: None,
                },
                vision: None,
            },
            hlse::request::Condition {
                role: hlse::request::Role::Reference,
                frames: 0,
                height: 0,
                width: 0,
                audio_samples: 0,
                decode: hlse::request::Decode::Audio(hlse::request::AudioDecode {
                    native_rate: 16_000,
                    target_rate: 16_000,
                    start_sample: 0,
                    source_samples: 1,
                    samples: usize::MAX as u64,
                }),
                vision: None,
            },
        ];

        assert!(
            condition_decoding(&conditions, hlse::model::Decoding::Pixels(0), &file, b"").is_err()
        );
        assert!(
            condition_decoding(&conditions, hlse::model::Decoding::Samples(1), &file, b"").is_err()
        );
    }
}
