//! Background H.264/AAC frame encoding and MP4 container muxing for media requests.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use hlse::processor::{Decoded, Muxing};
use platform::Stream;
use proto::MappedMedia;
use proto::request::RequestId;
use tensor::Tensor;

use super::captures::bytes;
use super::slots::Held;
use crate::batch::{MediaOutput, MediaRow};
use crate::error::{Error, Result};
use crate::package::processor::{Modules, Processors};

/// The buffers holding a media request's video and soundtrack once its last call ran.
const RGB: &str = "rgb";
const PCM: &str = "pcm";

/// The base's one container: H.264 video and AAC audio in MP4.
const MP4: &str = "video/mp4";

/// The units a video's frames are encoded in at once ([`mp4`]).
const ENCODE_UNITS: usize = 4;

/// A video unit encoding on a thread of its own: its first frame, its frames, and the thread
/// that returns its encoded bytes.
type Unit = (u32, u32, std::thread::JoinHandle<hlse::Result<Vec<u8>>>);

/// The soundtrack encoding on a thread of its own: the samples it encodes (`pcm` as read) and
/// the thread that returns its encoded bytes.
type Track = (Vec<u8>, std::thread::JoinHandle<hlse::Result<Vec<u8>>>);

/// The video units and the soundtrack of one request encoding beside its calls. Dropping an
/// unconsumed [`Encoding`] signals cancellation and joins every spawned encode thread so evicted
/// or failed requests never leave orphan threads.
struct Encoding {
    request: RequestId,
    /// How the container is written, as the model's processor stated it.
    muxing: Muxing,
    /// Cooperative cancel token observed before an encode thread enters the media codec.
    cancelled: Arc<AtomicBool>,
    /// Each unit's first frame, its frames and its encoding.
    units: Vec<Unit>,
    /// The soundtrack as the request's buffer held it when its first frames were finished, and
    /// its encoding; `None` for a request without one. The container takes it when its samples
    /// are still the buffer's at the mux, and encodes the buffer's then otherwise.
    track: Option<Track>,
}

impl Drop for Encoding {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        for (.., handle) in self.units.drain(..) {
            let _ = handle.join();
        }
        if let Some((_, handle)) = self.track.take() {
            let _ = handle.join();
        }
    }
}

/// Owns the model's processor modules and active background encode sessions per slot.
pub(super) struct MediaEncoder {
    processors: Arc<Processors>,
    modules: Modules,
    encoding: HashMap<u32, Encoding>,
}

impl MediaEncoder {
    pub(super) fn new(processors: Arc<Processors>, modules: Modules) -> Self {
        Self {
            processors,
            modules,
            encoding: HashMap::new(),
        }
    }

    /// Cancels and joins any active background encode session held for `slot`.
    pub(super) fn evict(&mut self, slot: u32) {
        self.encoding.remove(&slot);
    }

    /// Starts encoding the video frames `row`'s call finished (`Outputs::finishing` of `rgb`),
    /// each run a unit of its own on a thread, on the rank that writes the request's container.
    pub(super) fn encode_finished(
        &mut self,
        stream: Option<&Stream>,
        row: &MediaRow,
        held: &Held,
        finished: &[(String, u32, u32)],
    ) -> Result<()> {
        let frames: Vec<(u32, u32)> = finished
            .iter()
            .filter(|(buffer, ..)| buffer == RGB)
            .map(|(_, first, rows)| (*first, *rows))
            .collect();
        let Some(stream) = stream else {
            return Ok(());
        };
        if frames.is_empty() {
            return Ok(());
        }
        let Some(rgb) = held.buffer(RGB) else {
            return Ok(());
        };
        let &[total, height, width, _] = rgb.dims() else {
            return Err(Error::Invalid(format!(
                "a request's `rgb` is [frames, rows, columns, 3], not {:?}",
                rgb.dims()
            )));
        };

        let samples = held
            .buffer(PCM)
            .map_or(0, |pcm| pcm.dims().first().copied().unwrap_or(0));
        let decoded = Decoded {
            width: width as u32,
            height: height as u32,
            frames: total as u32,
            samples: u32::try_from(samples).unwrap_or(u32::MAX),
        };
        self.ensure_encoding(stream, row, held, &decoded)?;

        let frame_bytes = width * height * 3;
        for (first, count) in frames {
            let pixels = read_rows(
                stream,
                rgb,
                first as usize * frame_bytes,
                count as usize * frame_bytes,
            )?;
            let Some(encoding) = self.encoding.get_mut(&row.slot) else {
                break;
            };
            let unit = spawn_video_unit(
                pixels,
                (width as u32, height as u32),
                count,
                encoding.muxing.frame_rate,
                Arc::clone(&encoding.cancelled),
            )?;
            encoding.units.push((first, count, unit));
        }
        Ok(())
    }

    /// Initializes a slot's [`Encoding`] session on its first finished video frames, kicking off
    /// background soundtrack encoding alongside the remaining video calls.
    fn ensure_encoding(
        &mut self,
        stream: &Stream,
        row: &MediaRow,
        held: &Held,
        decoded: &Decoded,
    ) -> Result<()> {
        if self
            .encoding
            .get(&row.slot)
            .is_some_and(|encoding| encoding.request == row.request)
        {
            return Ok(());
        }
        let muxing = self.muxing(decoded)?;
        let cancelled = Arc::new(AtomicBool::new(false));
        let track = match held.buffer(PCM) {
            Some(pcm) => {
                let samples = read_tensor(stream, pcm)?;
                Some(spawn_audio_track(
                    samples,
                    muxing.sample_rate,
                    Arc::clone(&cancelled),
                )?)
            }
            None => None,
        };
        self.encoding.insert(
            row.slot,
            Encoding {
                request: row.request,
                muxing,
                cancelled,
                units: Vec::new(),
                track,
            },
        );
        Ok(())
    }

    /// Reads `rgb` and `pcm` from `held` and muxes the request's final MP4 container, joining
    /// any pre-encoded background units/audio when complete.
    pub(super) fn mux(
        &mut self,
        stream: Option<&Stream>,
        row: &MediaRow,
        held: &Held,
    ) -> Result<Option<MediaOutput>> {
        let Some(rgb) = held.buffer(RGB) else {
            return Ok(None);
        };
        let &[frames, height, width, _] = rgb.dims() else {
            return Err(Error::Invalid(format!(
                "a request's `rgb` is [frames, rows, columns, 3], not {:?}",
                rgb.dims()
            )));
        };
        let stream = stream.ok_or(Error::State(
            "a runner that holds no device reads no buffer",
        ))?;
        let pcm = match held.buffer(PCM) {
            Some(pcm) => read_tensor(stream, pcm)?,
            None => Vec::new(),
        };
        // Interleaved stereo 16-bit samples: four bytes a sample.
        let decoded = Decoded {
            width: width as u32,
            height: height as u32,
            frames: frames as u32,
            samples: u32::try_from(pcm.len() / 4).unwrap_or(u32::MAX),
        };
        let encoded = self.encoding.remove(&row.slot).filter(|encoding| {
            encoding.request == row.request && covers(&encoding.units, decoded.frames)
        });
        let (container, content_type) = match encoded {
            Some(mut encoding) => join_encoded_container(&mut encoding, &pcm)?,
            None => {
                let muxing = self.muxing(&decoded)?;
                let container = mp4(&decoded, &muxing, &read_tensor(stream, rgb)?, &pcm)?;
                (container, muxing.content_type)
            }
        };
        let medium = MappedMedia::copy(&container)
            .map_err(|error| Error::Invalid(format!("the muxed video is not kept: {error}")))?;
        Ok(Some(MediaOutput {
            media: Arc::new(medium),
            content_type,
        }))
    }

    /// How the model's processor writes the container of `decoded` (`Processor::mux`).
    fn muxing(&self, decoded: &Decoded) -> Result<Muxing> {
        self.processors
            .mux(&self.modules, decoded)
            .map_err(|error| {
                Error::Invalid(format!("the model's processor muxes no video: {error}"))
            })
    }
}

/// Joins all background-encoded video units and matching soundtrack into an MP4 container.
fn join_encoded_container(encoding: &mut Encoding, pcm: &[u8]) -> Result<(Vec<u8>, String)> {
    let units = encoding
        .units
        .drain(..)
        .map(|(.., unit)| {
            unit.join()
                .unwrap_or_else(|_| Err(hlse::Error::new("an encoding thread panicked")))
        })
        .collect::<hlse::Result<Vec<_>>>()
        .map_err(|error| Error::Invalid(format!("muxing the video: {error}")))?;
    // The soundtrack encoded early holds the samples the buffer holds now, or it is encoded again
    // from them.
    let track = match encoding.track.take() {
        Some((samples, thread)) if samples == pcm => Some(
            thread
                .join()
                .unwrap_or_else(|_| Err(hlse::Error::new("an encoding thread panicked"))),
        ),
        Some((_, thread)) => {
            encoding.cancelled.store(true, Ordering::Release);
            let _ = thread.join();
            None
        }
        None => None,
    };
    let container = mux_units(&encoding.muxing, units, (pcm, track))?;
    Ok((container, encoding.muxing.content_type.clone()))
}

fn spawn_audio_track(
    samples: Vec<u8>,
    sample_rate: u32,
    cancelled: Arc<AtomicBool>,
) -> Result<Track> {
    let input = samples.clone();
    let thread = std::thread::Builder::new()
        .name("media-encode-audio".to_owned())
        .spawn(move || {
            if cancelled.load(Ordering::Acquire) {
                return Err(hlse::Error::new("media encoding cancelled"));
            }
            use hlse::objects::Media as _;
            crate::package::media::HostMedia.encode_audio(&input, sample_rate)
        })
        .map_err(|error| Error::Invalid(format!("starting the soundtrack's encoding: {error}")))?;
    Ok((samples, thread))
}

fn spawn_video_unit(
    pixels: Vec<u8>,
    (width, height): (u32, u32),
    count: u32,
    frame_rate: u32,
    cancelled: Arc<AtomicBool>,
) -> Result<std::thread::JoinHandle<hlse::Result<Vec<u8>>>> {
    std::thread::Builder::new()
        .name("media-encode".to_owned())
        .spawn(move || {
            if cancelled.load(Ordering::Acquire) {
                return Err(hlse::Error::new("media encoding cancelled"));
            }
            use hlse::objects::Media as _;
            crate::package::media::HostMedia.encode_video(&pixels, width, height, count, frame_rate)
        })
        .map_err(|error| Error::Invalid(format!("starting a unit's encoding: {error}")))
}

/// `bytes` bytes of `tensor`, a contiguous buffer on the runner's device, from byte `offset`,
/// read to the host. A step reads them, so the copy stages through the page-locked memory the
/// rank reserved at its load for the runner's steps (`MediaRunner::host_staging`) and allocates
/// none.
fn read_rows(stream: &Stream, tensor: &Tensor, offset: usize, bytes: usize) -> Result<Vec<u8>> {
    let mut host = vec![0u8; bytes];
    let from =
        super::super::span(tensor, (offset + bytes) as u64)?.slice(offset as u64, bytes as u64)?;
    platform::trace::try_step_outputs(stream, &[&from])?;
    platform::copy_to_host_reserved(&mut host, &from, stream)?;
    Ok(host)
}

/// The bytes of `tensor`, a contiguous buffer on the runner's device, read to the host through
/// the reserved staging, as [`read_rows`] reads.
fn read_tensor(stream: &Stream, tensor: &Tensor) -> Result<Vec<u8>> {
    let size = bytes(tensor);
    let mut host = vec![0u8; size as usize];
    let from = super::super::span(tensor, size)?;
    platform::trace::try_step_outputs(stream, &[&from])?;
    platform::copy_to_host_reserved(&mut host, &from, stream)?;
    Ok(host)
}

/// The MP4 of `decoded`'s frames `rgb` and soundtrack `pcm` as `muxing` states: the frames
/// encoded to H.264 at its frame rate, the soundtrack to AAC at its sample rate, multiplexed by
/// the base's media child (`crate::package::media::HostMedia`).
fn mp4(decoded: &Decoded, muxing: &Muxing, rgb: &[u8], pcm: &[u8]) -> Result<Vec<u8>> {
    use hlse::objects::Media as _;

    if muxing.content_type != MP4 {
        return Err(Error::Unsupported(format!(
            "the model's processor muxes into `{}`, and the base writes `{MP4}` alone",
            muxing.content_type
        )));
    }
    let media = crate::package::media::HostMedia;
    let failed = |error: hlse::Error| Error::Invalid(format!("muxing the video: {error}"));

    // The frames encode as consecutive units of their own, each an H.264 session that starts
    // at a key frame, on threads of their own beside the soundtrack's.
    let frames = decoded.frames as usize;
    let frame_bytes = decoded.width as usize * decoded.height as usize * 3;
    let units = ENCODE_UNITS.min(frames.max(1));
    let per = frames.div_ceil(units);
    let (video, audio) = std::thread::scope(|scope| {
        let encodes: Vec<_> = (0..frames)
            .step_by(per.max(1))
            .map(|first| {
                let count = per.min(frames - first);
                let pixels = &rgb[first * frame_bytes..(first + count) * frame_bytes];
                scope.spawn(move || {
                    media.encode_video(
                        pixels,
                        decoded.width,
                        decoded.height,
                        count as u32,
                        muxing.frame_rate,
                    )
                })
            })
            .collect();
        let audio = media.encode_audio(pcm, muxing.sample_rate);
        let video: hlse::Result<Vec<Vec<u8>>> = encodes
            .into_iter()
            .map(|encode| {
                encode
                    .join()
                    .unwrap_or_else(|_| Err(hlse::Error::new("an encoding thread panicked")))
            })
            .collect();
        (video, audio)
    });
    media
        .mux_mp4(
            &video.map_err(failed)?,
            &audio.map_err(failed)?,
            muxing.frame_rate,
            muxing.sample_rate,
        )
        .map_err(failed)
}

/// Whether `units` (each its first frame and its frames) are every frame of a video of `frames`
/// frames, once each, in order.
fn covers(units: &[Unit], frames: u32) -> bool {
    let mut next = 0;
    for (first, count, _) in units {
        if *first != next {
            return false;
        }
        next += count;
    }
    next == frames
}

/// The MP4 of the encoded video `units`, in order, and the soundtrack `pcm` as `muxing` states:
/// `encoded`, its encoding when one ran beside the request's calls, or encoded now.
fn mux_units(
    muxing: &Muxing,
    units: Vec<Vec<u8>>,
    (pcm, encoded): (&[u8], Option<hlse::Result<Vec<u8>>>),
) -> Result<Vec<u8>> {
    use hlse::objects::Media as _;

    if muxing.content_type != MP4 {
        return Err(Error::Unsupported(format!(
            "the model's processor muxes into `{}`, and the base writes `{MP4}` alone",
            muxing.content_type
        )));
    }
    let media = crate::package::media::HostMedia;
    let failed = |error: hlse::Error| Error::Invalid(format!("muxing the video: {error}"));
    let audio = match encoded {
        Some(encoded) => encoded,
        None => media.encode_audio(pcm, muxing.sample_rate),
    }
    .map_err(failed)?;
    media
        .mux_mp4(&units, &audio, muxing.frame_rate, muxing.sample_rate)
        .map_err(failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropping_encoding_cancels_and_joins_encode_threads() {
        let cancelled = Arc::new(AtomicBool::new(false));
        let exited = Arc::new(AtomicBool::new(false));
        let (started_tx, started_rx) = crossbeam_channel::bounded(1);

        let thread_cancelled = Arc::clone(&cancelled);
        let thread_exited = Arc::clone(&exited);
        let handle = std::thread::spawn(move || {
            let _ = started_tx.send(());
            while !thread_cancelled.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            thread_exited.store(true, Ordering::Release);
            Ok(Vec::new())
        });
        started_rx.recv().unwrap();

        let encoding = Encoding {
            request: RequestId(1),
            muxing: Muxing {
                content_type: "video/mp4".to_owned(),
                frame_rate: 24,
                sample_rate: 0,
            },
            cancelled: Arc::clone(&cancelled),
            units: vec![(0, 1, handle)],
            track: None,
        };
        drop(encoding);

        assert!(cancelled.load(Ordering::Acquire));
        assert!(
            exited.load(Ordering::Acquire),
            "dropping Encoding must join all spawned encode threads before returning"
        );
    }
}
