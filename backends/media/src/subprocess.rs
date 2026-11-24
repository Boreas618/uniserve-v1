//! Typed subprocess IPC protocol for running FFmpeg codecs, probing, condition reading, and MP4
//! muxing inside a long-lived `evoserve-media` child process.
//!
//! Control envelopes ([`Request`] and [`Response`]) travel as MessagePack frames over a dedicated
//! Unix `socketpair` ([`service::Connection`]). Bulk media payloads (images, containers, RGB24
//! video frames, PCM audio, encoded units, and finalized MP4 artifacts) cross zero-copy as sealed
//! anonymous memory files (`memfd`, [`proto::MappedMedia`]) attached via `SCM_RIGHTS`.
//!
//! The child process is supervised by a Linux `pidfd`, a lifeline pipe (`--lifeline`), and an
//! exit-reason memory file (`service::exit_reason`), matching the workspace's supervision model.
//! [`SupervisedClient`] lazily spawns `evoserve-media` on first FFmpeg call and spawns a fresh one
//! for the next call once a child exited.
//!
//! The parent bounds every call and the child's resources ([`crate::limits`]): a call that is not
//! answered by its deadline ([`CALL_DEADLINE`], or a probe's own timeout, plus [`CALL_GRACE`])
//! ends the child, killed and reaped, before the call reports its failure; the child runs within
//! an address-space limit and a per-call CPU-time limit; and a request whose call failed in
//! transport (the child crashed, or was ended) is reported failed and never sent again.

#[cfg(feature = "ffmpeg")]
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Write as _};
use std::os::fd::{AsFd as _, AsRawFd as _, BorrowedFd, FromRawFd as _, OwnedFd, RawFd};
use std::os::unix::fs::FileExt as _;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
#[cfg(not(feature = "ffmpeg"))]
use std::sync::OnceLock;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use proto::MappedMedia;
use proto::media::ArtifactMedia as _;
use serde::{Deserialize, Serialize};
use service::{Connection, Message};

#[cfg(feature = "ffmpeg")]
use crate::codec;
use crate::codec::Rgb24Frames;
#[cfg(feature = "ffmpeg")]
use crate::limits::elements;
use crate::limits::{CALL_CPU, CALL_DEADLINE, CALL_GRACE, CHILD_ADDRESS_SPACE, CHILD_PROCESSES};
#[cfg(feature = "ffmpeg")]
use crate::mux::Container;
#[cfg(feature = "ffmpeg")]
use crate::probe;
#[cfg(feature = "ffmpeg")]
use crate::read;
use crate::read::{AudioTransform, ImageTransform, VideoClip};
#[cfg(feature = "ffmpeg")]
use crate::runner::MediaRunner;
use crate::{Error, Result};

/// Command-line option naming the inherited Unix socketpair descriptor.
pub const CHANNEL_OPTION: &str = "--channel";

/// Command-line option naming the inherited lifeline pipe read-end descriptor.
pub const LIFELINE_OPTION: &str = proto::LIFELINE_OPTION;

/// Upper bound on one media control frame (metadata only; bulk bytes travel in `memfd`s).
const MAX_MESSAGE_BYTES: usize = 16 << 20;

/// Probed image facts returned across the subprocess boundary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageFactsInfo {
    /// The encoded format's MIME type (`image/png`).
    pub format: String,
    pub width: u32,
    pub height: u32,
}

/// Probed video stream metadata returned across the subprocess boundary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoStreamInfo {
    pub codec: String,
    pub pixel_format: String,
    pub width: u32,
    pub height: u32,
    pub sample_aspect: Option<(u32, u32)>,
    pub frame_rate: Option<(u32, u32)>,
    pub rotation: Option<f64>,
    pub frames: u64,
}

/// Probed audio stream metadata returned across the subprocess boundary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioStreamInfo {
    pub codec: String,
    pub rate: u32,
    pub channels: u32,
    pub bit_rate: Option<u64>,
    pub duration_us: Option<u64>,
}

/// Probed container summary returned across the subprocess boundary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContainerInfo {
    pub format_name: String,
    pub video: Option<VideoStreamInfo>,
    pub audio: Option<AudioStreamInfo>,
}

/// Decoded audio track extent returned across the subprocess boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioTrackInfo {
    pub rate: u32,
    pub channels: usize,
    pub samples: usize,
}

/// Preserved error classification returned across the subprocess boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorKind {
    Invalid,
    Codec,
    MissingCodec,
}

/// One typed codec/probe/mux/read request sent over [`service::Connection`] to `evoserve-media`.
///
/// Every non-zero `bytes` length corresponds to one sealed `memfd` descriptor attached via
/// `SCM_RIGHTS` in declaration order. Zero-length inputs attach no descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Request {
    Ping,
    RequireCodecs,
    ProbeImage {
        bytes: u64,
    },
    ProbeContainer {
        bytes: u64,
        formats: Vec<String>,
        timeout_ms: u64,
    },
    DecodedTrack {
        bytes: u64,
    },
    EncodeVideoUnit {
        bytes: u64,
        frames: usize,
        width: u32,
        height: u32,
        frame_rate: u32,
    },
    EncodeAudioTrack {
        bytes: u64,
        samples: usize,
        rate: u32,
    },
    OpenMux {
        request: u64,
        width: u32,
        height: u32,
        frame_rate: u32,
        audio_rate: u32,
        unit_frames: Vec<u32>,
    },
    AppendUnits {
        request: u64,
        unit_bytes: Vec<u64>,
    },
    SetAudio {
        request: u64,
        bytes: u64,
    },
    FinishMux {
        request: u64,
    },
    CloseMux {
        request: u64,
    },
    OpenContainer {
        id: u64,
        first_unit_bytes: u64,
        frame_rate: u32,
        audio_rate: u32,
    },
    AppendContainer {
        id: u64,
        unit_bytes: u64,
        offset: i64,
    },
    FinishContainer {
        id: u64,
        audio_bytes: u64,
    },
    CloseContainer {
        id: u64,
    },
    ReadImage {
        bytes: u64,
        resized: (u32, u32),
        window: (u32, u32, u32, u32),
    },
    ReadAudio {
        bytes: u64,
        native_rate: u32,
        start: usize,
        source_samples: usize,
        samples: usize,
        rate: u32,
    },
    ReadVideo {
        bytes: u64,
        frame_rate: u32,
        resolution: (u32, u32),
        frames: u32,
        vae_frames: u32,
        start_frame: u32,
    },
}

/// One typed response sent over [`service::Connection`] by `evoserve-media`.
///
/// [`Response::Media`] carries one sealed `memfd` descriptor via `SCM_RIGHTS` whenever `bytes > 0`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Response {
    Pong,
    Ok,
    Offset { next: i64 },
    ImageFacts(ImageFactsInfo),
    Container(ContainerInfo),
    AudioTrack(AudioTrackInfo),
    Media { bytes: u64 },
    Error { kind: ErrorKind, message: String },
}

impl Request {
    /// The longest the child works on this request: its own timeout for a container probe, at
    /// most [`CALL_DEADLINE`].
    fn deadline(&self) -> Duration {
        match self {
            Self::ProbeContainer { timeout_ms, .. } => {
                Duration::from_millis(*timeout_ms).min(CALL_DEADLINE)
            }
            _ => CALL_DEADLINE,
        }
    }
}

impl Message for Request {
    const MAX_BYTES: usize = MAX_MESSAGE_BYTES;

    fn encode(&self) -> io::Result<Vec<u8>> {
        service::msgpack::encode(self)
    }

    fn decode(payload: &[u8]) -> io::Result<Self> {
        service::msgpack::decode(payload)
    }
}

impl Message for Response {
    const MAX_BYTES: usize = MAX_MESSAGE_BYTES;

    fn encode(&self) -> io::Result<Vec<u8>> {
        service::msgpack::encode(self)
    }

    fn decode(payload: &[u8]) -> io::Result<Self> {
        service::msgpack::decode(payload)
    }
}

/// Writes `bytes` into a physically backed anonymous `memfd` and seals it against mutation.
fn seal_to_memfd(bytes: &[u8]) -> Result<OwnedFd> {
    let mut file = proto::shared_memory::anonymous(bytes.len())
        .map_err(|error| Error::io("allocating media memfd", error))?;
    file.write_all(bytes)
        .map_err(|error| Error::io("writing media memfd", error))?;
    proto::shared_memory::seal(&file).map_err(|error| Error::io("sealing media memfd", error))?;
    Ok(file.into())
}

fn map_optional_payload(bytes: u64, descriptors: Vec<OwnedFd>) -> Result<Option<MappedMedia>> {
    if bytes == 0 {
        if !descriptors.is_empty() {
            return Err(Error::invalid(
                "unexpected descriptor attached to zero-length media payload",
            ));
        }
        return Ok(None);
    }
    let mut iter = descriptors.into_iter();
    let fd = iter.next().ok_or_else(|| {
        Error::invalid(format!(
            "expected sealed memfd descriptor for {bytes}-byte media payload"
        ))
    })?;
    if iter.next().is_some() {
        return Err(Error::invalid(
            "expected exactly one memfd descriptor for single media payload",
        ));
    }
    let mapped = MappedMedia::map(fd, bytes)
        .map_err(|error| Error::invalid(format!("mapping media memfd: {error}")))?;
    Ok(Some(mapped))
}

fn ensure_no_descriptors(descriptors: &[OwnedFd]) -> Result<()> {
    if !descriptors.is_empty() {
        return Err(Error::invalid(format!(
            "unexpected {} descriptor(s) attached to control-only media request",
            descriptors.len()
        )));
    }
    Ok(())
}

#[cfg(feature = "ffmpeg")]
fn error_response(error: Error) -> Response {
    let (kind, message) = match error {
        Error::Invalid(message) => (ErrorKind::Invalid, message),
        Error::MissingCodec(codec) => (ErrorKind::MissingCodec, codec),
        Error::Codec(message) => (ErrorKind::Codec, message),
        // The child spawns no media component of its own, so it reports no `Missing`; both are
        // the child's failure as the parent receives it.
        other @ (Error::Io { .. } | Error::Missing(_)) => (ErrorKind::Codec, other.to_string()),
    };
    Response::Error { kind, message }
}

fn response_error(kind: ErrorKind, message: String) -> Error {
    match kind {
        ErrorKind::Invalid => Error::Invalid(message),
        ErrorKind::Codec => Error::Codec(message),
        ErrorKind::MissingCodec => Error::MissingCodec(message),
    }
}

/// Stateful dispatcher executing [`Request`]s inside the long-lived `evoserve-media` process.
#[cfg(feature = "ffmpeg")]
#[derive(Default)]
pub struct Service {
    runner: MediaRunner,
    containers: Mutex<BTreeMap<u64, Container>>,
    /// The CPU time each request may use, armed before it runs; `None` arms nothing.
    cpu_per_call: Option<Duration>,
}

#[cfg(feature = "ffmpeg")]
impl Service {
    /// Creates a new media subprocess service with no open mux sessions.
    pub fn new() -> Self {
        Self::default()
    }

    /// Before each request, limits this process's CPU time (`RLIMIT_CPU`) to what earlier
    /// requests used plus `limit`, so one request that runs away is killed by the kernel
    /// (`SIGXCPU`) however its deadline fares. For the process the service owns: the
    /// `evoserve-media` binary arms [`CALL_CPU`].
    #[must_use]
    pub fn cpu_per_call(mut self, limit: Duration) -> Self {
        self.cpu_per_call = Some(limit);
        self
    }

    /// Dispatches one request and its attached `SCM_RIGHTS` `memfd` descriptors against the
    /// embedded [`MediaRunner`], returning the response envelope and any output `memfd` descriptors.
    pub fn dispatch(
        &self,
        request: Request,
        descriptors: Vec<OwnedFd>,
    ) -> (Response, Vec<OwnedFd>) {
        match self.dispatch_inner(request, descriptors) {
            Ok(reply) => reply,
            Err(error) => (error_response(error), Vec::new()),
        }
    }

    /// Serves requests on `connection` until the peer closes it or `stop` fires.
    ///
    /// # Errors
    ///
    /// Returns any unexpected socket or frame decoding failure.
    pub fn serve(
        &self,
        mut connection: Connection,
        stop: Option<BorrowedFd<'_>>,
    ) -> io::Result<()> {
        loop {
            let (request, descriptors) = match recv_request(&mut connection, stop) {
                Ok(Some(frame)) => frame,
                Ok(None) => return Ok(()),
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                Err(error) => return Err(error),
            };
            if let Some(limit) = self.cpu_per_call {
                arm_cpu_limit(limit)?;
            }
            let (response, out_fds) = self.dispatch(request, descriptors);
            if out_fds.is_empty() {
                connection.deliver(&response)?;
            } else {
                let borrowed: Vec<BorrowedFd<'_>> = out_fds.iter().map(OwnedFd::as_fd).collect();
                connection.send_with(&response, &borrowed)?;
                connection.flush()?;
            }
        }
    }

    fn dispatch_inner(
        &self,
        request: Request,
        descriptors: Vec<OwnedFd>,
    ) -> Result<(Response, Vec<OwnedFd>)> {
        match request {
            Request::Ping => {
                ensure_no_descriptors(&descriptors)?;
                Ok((Response::Pong, Vec::new()))
            }
            Request::RequireCodecs => {
                ensure_no_descriptors(&descriptors)?;
                self.runner.require_codecs()?;
                Ok((Response::Ok, Vec::new()))
            }
            Request::ProbeImage { bytes } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let facts = probe::probe_image(slice)?;
                Ok((
                    Response::ImageFacts(ImageFactsInfo {
                        format: facts.format.to_mime_type().to_owned(),
                        width: facts.width,
                        height: facts.height,
                    }),
                    Vec::new(),
                ))
            }
            Request::ProbeContainer {
                bytes,
                formats,
                timeout_ms,
            } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let refs: Vec<&str> = formats.iter().map(String::as_str).collect();
                let timeout = Duration::from_millis(timeout_ms).min(CALL_DEADLINE);
                let container = probe::probe_container(slice, &refs, timeout)?;
                Ok((
                    Response::Container(ContainerInfo {
                        format_name: container.format_name,
                        video: container.video.map(|video| VideoStreamInfo {
                            codec: video.codec,
                            pixel_format: video.pixel_format,
                            width: video.width,
                            height: video.height,
                            sample_aspect: video.sample_aspect,
                            frame_rate: video.frame_rate,
                            rotation: video.rotation,
                            frames: video.frames,
                        }),
                        audio: container.audio.map(|audio| AudioStreamInfo {
                            codec: audio.codec,
                            rate: audio.rate,
                            channels: audio.channels,
                            bit_rate: audio.bit_rate,
                            duration_us: audio
                                .duration
                                .and_then(|duration| u64::try_from(duration.as_micros()).ok()),
                        }),
                    }),
                    Vec::new(),
                ))
            }
            Request::DecodedTrack { bytes } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let track = probe::decoded_track(slice)?;
                Ok((
                    Response::AudioTrack(AudioTrackInfo {
                        rate: track.rate,
                        channels: track.channels,
                        samples: track.samples,
                    }),
                    Vec::new(),
                ))
            }
            Request::EncodeVideoUnit {
                bytes,
                frames: _,
                width,
                height,
                frame_rate,
            } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let pixels = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let unit = codec::encode_video_unit(
                    Rgb24Frames {
                        pixels,
                        width,
                        height,
                    },
                    frame_rate,
                )?;
                media_reply(&unit)
            }
            Request::EncodeAudioTrack {
                bytes,
                samples,
                rate,
            } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let raw = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                if !raw.len().is_multiple_of(2) {
                    return Err(Error::invalid("PCM byte length must be even"));
                }
                let pcm: Vec<i16> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&pair| i16::from_le_bytes(pair))
                    .collect();
                let track = self.runner.encode_audio(&pcm, samples, rate)?;
                media_reply(&track)
            }
            Request::OpenMux {
                request,
                width,
                height,
                frame_rate,
                audio_rate,
                unit_frames,
            } => {
                ensure_no_descriptors(&descriptors)?;
                self.runner.open_mux(
                    request,
                    width,
                    height,
                    frame_rate,
                    audio_rate,
                    &unit_frames,
                )?;
                Ok((Response::Ok, Vec::new()))
            }
            Request::AppendUnits {
                request,
                unit_bytes,
            } => {
                let mut fds = descriptors.into_iter();
                let mut units = Vec::with_capacity(unit_bytes.len());
                for len in unit_bytes {
                    if len == 0 {
                        units.push(Vec::new());
                    } else {
                        let fd = fds.next().ok_or_else(|| {
                            Error::invalid(format!(
                                "missing memfd descriptor for {len}-byte encoded unit"
                            ))
                        })?;
                        let mapped = MappedMedia::map(fd, len).map_err(|error| {
                            Error::invalid(format!("mapping unit memfd: {error}"))
                        })?;
                        units.push(mapped.bytes().to_vec());
                    }
                }
                if fds.next().is_some() {
                    return Err(Error::invalid(
                        "extra descriptors attached to append_units request",
                    ));
                }
                self.runner.append_units(request, &units)?;
                Ok((Response::Ok, Vec::new()))
            }
            Request::SetAudio { request, bytes } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let audio = mapped
                    .as_ref()
                    .map_or_else(Vec::new, |media| media.bytes().to_vec());
                self.runner.set_audio(request, audio)?;
                Ok((Response::Ok, Vec::new()))
            }
            Request::FinishMux { request } => {
                ensure_no_descriptors(&descriptors)?;
                let mp4 = self.runner.finish_mux(request)?;
                media_reply(&mp4)
            }
            Request::CloseMux { request } => {
                ensure_no_descriptors(&descriptors)?;
                self.runner.close_mux(request);
                Ok((Response::Ok, Vec::new()))
            }
            Request::OpenContainer {
                id,
                first_unit_bytes,
                frame_rate,
                audio_rate,
            } => {
                let mapped = map_optional_payload(first_unit_bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let container = Container::open(slice, frame_rate, audio_rate)?;
                let mut containers = self
                    .containers
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                if containers.contains_key(&id) {
                    return Err(Error::invalid(format!("container {id} is already open")));
                }
                containers.insert(id, container);
                Ok((Response::Ok, Vec::new()))
            }
            Request::AppendContainer {
                id,
                unit_bytes,
                offset,
            } => {
                let mapped = map_optional_payload(unit_bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let mut containers = self
                    .containers
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                let container = containers
                    .get_mut(&id)
                    .ok_or_else(|| Error::invalid(format!("container {id} is not open")))?;
                let next = container.append(slice, offset)?;
                Ok((Response::Offset { next }, Vec::new()))
            }
            Request::FinishContainer { id, audio_bytes } => {
                let mapped = map_optional_payload(audio_bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let container = self
                    .containers
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .remove(&id)
                    .ok_or_else(|| Error::invalid(format!("container {id} is not open")))?;
                let mp4 = container.finish(slice)?;
                media_reply(&mp4)
            }
            Request::CloseContainer { id } => {
                ensure_no_descriptors(&descriptors)?;
                self.containers
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .remove(&id);
                Ok((Response::Ok, Vec::new()))
            }
            Request::ReadImage {
                bytes,
                resized,
                window,
            } => {
                let out_bytes = elements::<u8>(
                    "an image window",
                    &[window.2 as usize, window.3 as usize, 3],
                )?;
                let mapped = map_optional_payload(bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let transform = ImageTransform { resized, window };
                let mut rgb = vec![0_u8; out_bytes];
                read::read_image(slice, &transform, &mut rgb)?;
                media_reply(&rgb)
            }
            Request::ReadAudio {
                bytes,
                native_rate,
                start,
                source_samples,
                samples,
                rate,
            } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let transform = AudioTransform {
                    native_rate,
                    start,
                    source_samples,
                    samples,
                    rate,
                };
                let out_samples = elements::<f32>("a stereo audio track", &[samples, 2])?;
                let mut pcm = vec![0.0_f32; out_samples];
                read::read_audio(slice, &transform, &mut pcm)?;
                let mut raw = Vec::with_capacity(pcm.len() * size_of::<f32>());
                for sample in pcm {
                    raw.extend_from_slice(&sample.to_le_bytes());
                }
                media_reply(&raw)
            }
            Request::ReadVideo {
                bytes,
                frame_rate,
                resolution,
                frames,
                vae_frames,
                start_frame,
            } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let mapped = mapped.ok_or_else(|| Error::invalid("reference video is empty"))?;
                let file_fd = mapped
                    .descriptor()
                    .ok_or_else(|| Error::invalid("mapped video missing descriptor"))?
                    .try_clone_to_owned()
                    .map_err(|error| Error::io("cloning video memfd", error))?;
                let file = File::from(file_fd);
                let clip = VideoClip {
                    frame_rate,
                    resolution,
                    frames,
                    vae_frames,
                    start_frame,
                };
                let out_bytes = elements::<u8>(
                    "a video clip",
                    &[
                        frames as usize,
                        resolution.0 as usize,
                        resolution.1 as usize,
                        3,
                    ],
                )?;
                let mut pixels = vec![0_u8; out_bytes];
                read::read_video(&file, &clip, &mut pixels)?;
                media_reply(&pixels)
            }
        }
    }
}

#[cfg(feature = "ffmpeg")]
fn media_reply(bytes: &[u8]) -> Result<(Response, Vec<OwnedFd>)> {
    if bytes.is_empty() {
        return Ok((Response::Media { bytes: 0 }, Vec::new()));
    }
    let fd = seal_to_memfd(bytes)?;
    Ok((
        Response::Media {
            bytes: bytes.len() as u64,
        },
        vec![fd],
    ))
}

/// Limits this process's CPU time (`RLIMIT_CPU`'s soft limit, which counts the process's whole
/// life) to what it used so far plus `limit`, within the hard limit its parent set.
#[cfg(feature = "ffmpeg")]
fn arm_cpu_limit(limit: Duration) -> io::Result<()> {
    // SAFETY: all-zero is a valid `rusage`, which `getrusage` fills.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a live, writable `rusage` for the call.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // Whole seconds used, rounded up, as the kernel compares them.
    let used = u64::try_from(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec)
        .unwrap_or(0)
        .saturating_add(1);
    let mut current = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `current` is a live, writable `rlimit` for the call.
    if unsafe { libc::getrlimit(libc::RLIMIT_CPU, &mut current) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let armed = libc::rlimit {
        rlim_cur: used.saturating_add(limit.as_secs()).min(current.rlim_max),
        rlim_max: current.rlim_max,
    };
    // SAFETY: `armed` is a valid `rlimit` that raises no hard limit.
    if unsafe { libc::setrlimit(libc::RLIMIT_CPU, &armed) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(feature = "ffmpeg")]
fn recv_request(
    connection: &mut Connection,
    stop: Option<BorrowedFd<'_>>,
) -> io::Result<Option<(Request, Vec<OwnedFd>)>> {
    loop {
        if let Some(frame) = connection.try_recv_with::<Request>()? {
            return Ok(Some(frame));
        }
        match stop {
            Some(interrupt) => {
                if connection.wait_or(interrupt, Duration::MAX)? {
                    return Ok(None);
                }
            }
            None => connection.wait(Duration::MAX)?,
        }
    }
}

/// Marks an inherited descriptor close-on-exec and wraps it as an [`OwnedFd`].
///
/// # Errors
///
/// Returns `InvalidInput` when `descriptor` is negative or `fcntl` fails.
pub fn take_inherited_fd(descriptor: RawFd) -> io::Result<OwnedFd> {
    if descriptor < 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("inherited descriptor {descriptor} is negative"),
        ));
    }
    // SAFETY: `fcntl(F_SETFD, FD_CLOEXEC)` inspects the fd table entry and fails with EBADF if
    // the descriptor is not open.
    if unsafe { libc::fcntl(descriptor, libc::F_SETFD, libc::FD_CLOEXEC) } == -1 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the supervisor passed ownership of this open descriptor to the child process.
    Ok(unsafe { OwnedFd::from_raw_fd(descriptor) })
}

/// Spawns a background watcher thread that terminates this process immediately once `lifeline`
/// reaches EOF (when the supervising parent closes its write end or dies).
pub fn follow_lifeline(lifeline: OwnedFd) -> io::Result<()> {
    std::thread::Builder::new()
        .name("lifeline".to_owned())
        .spawn(move || {
            let fd = lifeline.as_raw_fd();
            let mut byte = [0_u8; 1];
            loop {
                // SAFETY: reads one byte from the owned lifeline pipe descriptor into a stack buffer.
                let read = unsafe { libc::read(fd, byte.as_mut_ptr().cast(), 1) };
                if read == 0 {
                    // SAFETY: terminates immediately when the supervisor is gone, matching engine supervision.
                    unsafe { libc::_exit(1) };
                }
                if read < 0 && io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                    return;
                }
            }
        })
        .map(drop)
}

/// Pipe pair coupling the child process lifetime to its supervisor.
struct Lifeline {
    read: OwnedFd,
    write: OwnedFd,
}

impl Lifeline {
    fn new() -> io::Result<Self> {
        let mut ends = [0; 2];
        // SAFETY: `pipe2` initializes both pipe descriptors on success.
        if unsafe { libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `pipe2` created two newly owned descriptors.
        Ok(unsafe {
            Self {
                read: OwnedFd::from_raw_fd(ends[0]),
                write: OwnedFd::from_raw_fd(ends[1]),
            }
        })
    }
}

/// Opens a Linux `pidfd` referring to `pid` (close-on-exec by kernel default).
#[cfg(target_os = "linux")]
fn open_pidfd(pid: u32) -> io::Result<OwnedFd> {
    let pid = libc::pid_t::try_from(pid).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("process id {pid} exceeds pid_t"),
        )
    })?;
    // SAFETY: `SYS_pidfd_open` accepts a PID and flags (0) and returns a new close-on-exec fd.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0_u32) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `SYS_pidfd_open` returned a newly allocated descriptor owned exclusively here.
    Ok(unsafe { OwnedFd::from_raw_fd(fd as RawFd) })
}

/// Returns whether a Linux `pidfd` reports `POLLIN` (the referenced process has terminated).
#[cfg(target_os = "linux")]
fn pidfd_exited(pidfd: BorrowedFd<'_>) -> bool {
    let mut pollfd = libc::pollfd {
        fd: pidfd.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: `poll` inspects one valid stack `pollfd` with zero timeout (non-blocking).
    let ready = unsafe { libc::poll(&mut pollfd, 1, 0) };
    ready > 0 && (pollfd.revents & libc::POLLIN) != 0
}

/// Reusable handle to a long-lived, supervised `evoserve-media` child process speaking typed
/// MessagePack frames over a Unix socketpair with `SCM_RIGHTS` sealed `memfd` payloads.
pub struct Client {
    child: Child,
    #[cfg(target_os = "linux")]
    pidfd: OwnedFd,
    connection: Connection,
    lifeline: Option<OwnedFd>,
    reason: OwnedFd,
}

impl Client {
    /// Spawns `executable` (`evoserve-media`) with a Unix socketpair, Linux `pidfd`, lifeline
    /// pipe, and `service::exit_reason` memory file, limited to [`CHILD_ADDRESS_SPACE`] of address
    /// space and [`CALL_CPU`] of CPU time until it arms its own per-call limit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Codec`] if the socketpair, lifeline, exit-reason file, `pidfd`, or child
    /// process cannot be created.
    pub fn spawn(executable: &Path) -> Result<Self> {
        let (ours, theirs) = UnixStream::pair()
            .map_err(|error| Error::Codec(format!("creating media socketpair: {error}")))?;
        let lifeline = Lifeline::new()
            .map_err(|error| Error::Codec(format!("creating media lifeline: {error}")))?;
        let reason = service::exit_reason::create()
            .map_err(|error| Error::Codec(format!("creating media exit reason file: {error}")))?;

        let channel_fd = theirs.as_raw_fd();
        let lifeline_fd = lifeline.read.as_raw_fd();

        let mut command = Command::new(executable);
        command
            .arg(CHANNEL_OPTION)
            .arg(channel_fd.to_string())
            .arg(LIFELINE_OPTION)
            .arg(lifeline_fd.to_string())
            .args(service::logging::arguments())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        service::exit_reason::inherit(&mut command, &reason);
        let limits = child_limits()
            .map_err(|error| Error::Codec(format!("reading this process's limits: {error}")))?;

        // SAFETY: runs between fork and exec and only calls async-signal-safe `fcntl` and
        // `setrlimit` on descriptors held open in this parent across `spawn()` and on limits
        // computed before the fork.
        unsafe {
            command.pre_exec(move || {
                for fd in [channel_fd, lifeline_fd] {
                    if libc::fcntl(fd, libc::F_SETFD, 0) == -1 {
                        return Err(io::Error::last_os_error());
                    }
                }
                for (resource, limit) in &limits {
                    if libc::setrlimit(*resource, limit) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }

        let mut child = command
            .spawn()
            .map_err(|error| Error::Codec(format!("spawning {}: {error}", executable.display())))?;
        drop(theirs);
        drop(lifeline.read);

        #[cfg(target_os = "linux")]
        let pidfd = match open_pidfd(child.id()) {
            Ok(fd) => fd,
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Error::Codec(format!("opening media pidfd: {error}")));
            }
        };

        let connection = match Connection::new(ours) {
            Ok(connection) => connection,
            Err(error) => {
                // The child never gets a channel: end it and reap it rather than leave a zombie.
                let _ = child.kill();
                let _ = child.wait();
                return Err(Error::Codec(format!("wrapping media connection: {error}")));
            }
        };
        Ok(Self {
            child,
            #[cfg(target_os = "linux")]
            pidfd,
            connection,
            lifeline: Some(lifeline.write),
            reason,
        })
    }

    /// Spawns the installed media component, found by `service::program::MEDIA`: the path
    /// `EVOSERVE_MEDIA_BIN` names, else `evoserve-media` beside the current executable, else on
    /// `PATH`.
    ///
    /// # Errors
    ///
    /// [`Error::Missing`] when the media component is not installed there, and otherwise as
    /// [`Client::spawn`].
    pub fn spawn_installed() -> Result<Self> {
        let executable = service::program::MEDIA.locate().map_err(Error::Missing)?;
        Self::spawn(&executable)
    }

    /// Process ID of the running `evoserve-media` child.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Borrowed Linux `pidfd` for race-free process supervision.
    #[cfg(target_os = "linux")]
    pub fn pidfd(&self) -> BorrowedFd<'_> {
        self.pidfd.as_fd()
    }

    /// Returns whether the child process is still running.
    pub fn is_alive(&mut self) -> bool {
        #[cfg(target_os = "linux")]
        if pidfd_exited(self.pidfd.as_fd()) {
            let _ = self.child.try_wait();
            return false;
        }
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Exit reason recorded by the child process, if any.
    pub fn exit_reason(&self) -> String {
        service::exit_reason::read(&self.reason)
    }

    /// Sends one [`Request`] with optional `SCM_RIGHTS` descriptors and waits for its [`Response`]
    /// and any returned descriptors, at most the request's deadline plus [`CALL_GRACE`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Codec`] on IPC failure or unexpected EOF, enriched with the child's
    /// `service::exit_reason` when available, and when the child does not answer in time: it is
    /// then killed and reaped first, so the call has ended when it reports so.
    pub fn call(
        &mut self,
        request: &Request,
        descriptors: &[BorrowedFd<'_>],
    ) -> Result<(Response, Vec<OwnedFd>)> {
        self.call_transport(request, descriptors)
    }

    /// Low-level transport call that returns `Err` strictly on socket/channel failure or a missed
    /// deadline (never on domain-level [`Response::Error`]), allowing [`SupervisedClient`] to
    /// distinguish a child that crashed or was ended from a valid FFmpeg or input rejection.
    fn call_transport(
        &mut self,
        request: &Request,
        descriptors: &[BorrowedFd<'_>],
    ) -> std::result::Result<(Response, Vec<OwnedFd>), Error> {
        let send_result = if descriptors.is_empty() {
            self.connection.deliver(request)
        } else {
            self.connection
                .send_with(request, descriptors)
                .and_then(|()| self.connection.flush())
        };
        if let Err(error) = send_result {
            return Err(self.transport_error("sending request", error));
        }
        let deadline = request.deadline() + CALL_GRACE;
        let started = Instant::now();
        match self.connection.recv_with::<Response>(deadline) {
            Ok(Some(reply)) => Ok(reply),
            Ok(None) => {
                self.end();
                Err(Error::Codec(format!(
                    "evoserve-media did not answer within {:?}; it was ended",
                    started.elapsed()
                )))
            }
            Err(error) => Err(self.transport_error("receiving response", error)),
        }
    }

    /// Kills the child and reaps it: its exit is what proves its call ended.
    fn end(&mut self) {
        self.connection.shutdown();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// Health-check ping verifying the child process is responsive.
    pub fn ping(&mut self) -> Result<()> {
        expect_pong(self.call(&Request::Ping, &[])?)
    }

    /// Verifies that the child's FFmpeg runtime provides the serving encoders.
    pub fn require_codecs(&mut self) -> Result<()> {
        expect_ok(self.call(&Request::RequireCodecs, &[])?)
    }

    /// Probes an image's format and orientation-applied dimensions via `memfd`.
    pub fn probe_image(&mut self, data: &[u8]) -> Result<ImageFactsInfo> {
        let fd = (!data.is_empty())
            .then(|| seal_to_memfd(data))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        self.probe_image_raw(data.len() as u64, &borrowed)
    }

    /// Probes an already-mapped [`MappedMedia`] image without copying its bytes.
    pub fn probe_image_media(&mut self, media: &MappedMedia) -> Result<ImageFactsInfo> {
        let fd = media
            .descriptor()
            .ok_or_else(|| Error::invalid("mapped media missing descriptor"))?;
        self.probe_image_raw(media.bytes().len() as u64, &[fd])
    }

    fn probe_image_raw(&mut self, bytes: u64, fds: &[BorrowedFd<'_>]) -> Result<ImageFactsInfo> {
        expect_image_facts(self.call(&Request::ProbeImage { bytes }, fds)?)
    }

    /// Probes a container's demuxer and streams via `memfd`.
    pub fn probe_container(
        &mut self,
        data: &[u8],
        formats: &[&str],
        timeout: Duration,
    ) -> Result<ContainerInfo> {
        let fd = (!data.is_empty())
            .then(|| seal_to_memfd(data))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        self.probe_container_raw(data.len() as u64, &borrowed, formats, timeout)
    }

    /// Probes an already-mapped [`MappedMedia`] container without copying its bytes.
    pub fn probe_container_media(
        &mut self,
        media: &MappedMedia,
        formats: &[&str],
        timeout: Duration,
    ) -> Result<ContainerInfo> {
        let fd = media
            .descriptor()
            .ok_or_else(|| Error::invalid("mapped media missing descriptor"))?;
        self.probe_container_raw(media.bytes().len() as u64, &[fd], formats, timeout)
    }

    fn probe_container_raw(
        &mut self,
        bytes: u64,
        fds: &[BorrowedFd<'_>],
        formats: &[&str],
        timeout: Duration,
    ) -> Result<ContainerInfo> {
        let timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        expect_container(self.call(
            &Request::ProbeContainer {
                bytes,
                formats: formats.iter().map(|&format| format.to_owned()).collect(),
                timeout_ms,
            },
            fds,
        )?)
    }

    /// Probes the decoded extent of an audio container via `memfd`.
    pub fn decoded_track(&mut self, data: &[u8]) -> Result<AudioTrackInfo> {
        let fd = (!data.is_empty())
            .then(|| seal_to_memfd(data))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        self.decoded_track_raw(data.len() as u64, &borrowed)
    }

    /// Probes the decoded audio extent of an already-mapped [`MappedMedia`] without copying.
    pub fn decoded_track_media(&mut self, media: &MappedMedia) -> Result<AudioTrackInfo> {
        let fd = media
            .descriptor()
            .ok_or_else(|| Error::invalid("mapped media missing descriptor"))?;
        self.decoded_track_raw(media.bytes().len() as u64, &[fd])
    }

    fn decoded_track_raw(&mut self, bytes: u64, fds: &[BorrowedFd<'_>]) -> Result<AudioTrackInfo> {
        expect_audio_track(self.call(&Request::DecodedTrack { bytes }, fds)?)
    }

    /// Encodes one RGB24 video unit via `memfd`, returning the encoded H.264 MP4 unit as a sealed
    /// [`MappedMedia`] ready for zero-copy forwarding to [`Self::append_units`].
    pub fn encode_video_unit(
        &mut self,
        frames: Rgb24Frames<'_>,
        frame_rate: u32,
    ) -> Result<MappedMedia> {
        let fd = (!frames.pixels.is_empty())
            .then(|| seal_to_memfd(frames.pixels))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let request = Request::EncodeVideoUnit {
            bytes: frames.pixels.len() as u64,
            frames: frames.frames(),
            width: frames.width,
            height: frames.height,
            frame_rate,
        };
        expect_media(self.call(&request, &borrowed)?)
    }

    /// Encodes interleaved stereo int16 PCM via `memfd`, returning the AAC MP4 track as a sealed
    /// [`MappedMedia`].
    pub fn encode_audio_track(
        &mut self,
        pcm: &[i16],
        samples: usize,
        rate: u32,
    ) -> Result<MappedMedia> {
        let raw = pcm_to_le_bytes(pcm);
        let fd = (!raw.is_empty()).then(|| seal_to_memfd(&raw)).transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let request = Request::EncodeAudioTrack {
            bytes: raw.len() as u64,
            samples,
            rate,
        };
        expect_media(self.call(&request, &borrowed)?)
    }

    /// Opens an MP4 mux assembly session inside the child process.
    pub fn open_mux(
        &mut self,
        request: u64,
        width: u32,
        height: u32,
        frame_rate: u32,
        audio_rate: u32,
        unit_frames: &[u32],
    ) -> Result<()> {
        expect_ok(self.call(
            &Request::OpenMux {
                request,
                width,
                height,
                frame_rate,
                audio_rate,
                unit_frames: unit_frames.to_vec(),
            },
            &[],
        )?)
    }

    /// Appends already-mapped [`MappedMedia`] units to `request`'s mux session with zero copying.
    pub fn append_units(&mut self, request: u64, units: &[&MappedMedia]) -> Result<()> {
        let (unit_bytes, fds) = collect_mapped_units(units)?;
        expect_ok(self.call(
            &Request::AppendUnits {
                request,
                unit_bytes,
            },
            &fds,
        )?)
    }

    /// Appends raw unit byte slices by sealing each non-empty unit into a `memfd`.
    pub fn append_unit_bytes(&mut self, request: u64, units: &[&[u8]]) -> Result<()> {
        let (unit_bytes, owned) = seal_unit_slices(units)?;
        let borrowed: Vec<BorrowedFd<'_>> = owned.iter().map(OwnedFd::as_fd).collect();
        expect_ok(self.call(
            &Request::AppendUnits {
                request,
                unit_bytes,
            },
            &borrowed,
        )?)
    }

    /// Attaches an already-mapped [`MappedMedia`] audio track to `request`'s mux session with zero
    /// copying.
    pub fn set_audio(&mut self, request: u64, audio: &MappedMedia) -> Result<()> {
        let fd = audio
            .descriptor()
            .ok_or_else(|| Error::invalid("mapped audio missing descriptor"))?;
        expect_ok(self.call(
            &Request::SetAudio {
                request,
                bytes: audio.bytes().len() as u64,
            },
            &[fd],
        )?)
    }

    /// Attaches raw encoded audio bytes by sealing them into a `memfd`.
    pub fn set_audio_bytes(&mut self, request: u64, audio: &[u8]) -> Result<()> {
        let fd = (!audio.is_empty())
            .then(|| seal_to_memfd(audio))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        expect_ok(self.call(
            &Request::SetAudio {
                request,
                bytes: audio.len() as u64,
            },
            &borrowed,
        )?)
    }

    /// Finalizes `request`'s mux session and returns the completed MP4 as a sealed [`MappedMedia`].
    pub fn finish_mux(&mut self, request: u64) -> Result<MappedMedia> {
        expect_media(self.call(&Request::FinishMux { request }, &[])?)
    }

    /// Discards `request`'s unfinished mux session.
    pub fn close_mux(&mut self, request: u64) -> Result<()> {
        expect_ok(self.call(&Request::CloseMux { request }, &[])?)
    }

    /// Opens a standalone low-level MP4 [`crate::mux::Container`] session inside the child.
    pub fn open_container(
        &mut self,
        id: u64,
        first_unit: &[u8],
        frame_rate: u32,
        audio_rate: u32,
    ) -> Result<()> {
        let fd = (!first_unit.is_empty())
            .then(|| seal_to_memfd(first_unit))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        expect_ok(self.call(
            &Request::OpenContainer {
                id,
                first_unit_bytes: first_unit.len() as u64,
                frame_rate,
                audio_rate,
            },
            &borrowed,
        )?)
    }

    /// Appends one encoded unit to standalone container `id` at `offset`, returning the next offset.
    pub fn append_container(&mut self, id: u64, unit: &[u8], offset: i64) -> Result<i64> {
        let fd = (!unit.is_empty())
            .then(|| seal_to_memfd(unit))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        expect_offset(self.call(
            &Request::AppendContainer {
                id,
                unit_bytes: unit.len() as u64,
                offset,
            },
            &borrowed,
        )?)
    }

    /// Finalizes standalone container `id` with `audio`, returning the completed MP4 in a `memfd`.
    pub fn finish_container(&mut self, id: u64, audio: &[u8]) -> Result<MappedMedia> {
        let fd = (!audio.is_empty())
            .then(|| seal_to_memfd(audio))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        expect_media(self.call(
            &Request::FinishContainer {
                id,
                audio_bytes: audio.len() as u64,
            },
            &borrowed,
        )?)
    }

    /// Discards standalone container `id` without finalizing.
    pub fn close_container(&mut self, id: u64) -> Result<()> {
        expect_ok(self.call(&Request::CloseContainer { id }, &[])?)
    }

    /// Decodes, resizes, and crops a condition image via `memfd`, returning RGB24 pixels in a
    /// sealed [`MappedMedia`].
    pub fn read_image(&mut self, data: &[u8], transform: ImageTransform) -> Result<MappedMedia> {
        let fd = (!data.is_empty())
            .then(|| seal_to_memfd(data))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        expect_media(self.call(
            &Request::ReadImage {
                bytes: data.len() as u64,
                resized: transform.resized,
                window: transform.window,
            },
            &borrowed,
        )?)
    }

    /// Decodes, trims, and resamples a condition audio track via `memfd`, returning little-endian
    /// interleaved stereo `f32` samples in a sealed [`MappedMedia`].
    pub fn read_audio(&mut self, data: &[u8], transform: AudioTransform) -> Result<MappedMedia> {
        let fd = (!data.is_empty())
            .then(|| seal_to_memfd(data))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        expect_media(self.call(
            &Request::ReadAudio {
                bytes: data.len() as u64,
                native_rate: transform.native_rate,
                start: transform.start,
                source_samples: transform.source_samples,
                samples: transform.samples,
                rate: transform.rate,
            },
            &borrowed,
        )?)
    }

    /// Decodes a reference video clip from a [`MappedMedia`] descriptor without copying the
    /// container, returning packed RGB24 frames in a sealed [`MappedMedia`].
    pub fn read_video(&mut self, media: &MappedMedia, clip: VideoClip) -> Result<MappedMedia> {
        let fd = media
            .descriptor()
            .ok_or_else(|| Error::invalid("mapped video missing descriptor"))?;
        expect_media(self.call(
            &Request::ReadVideo {
                bytes: media.bytes().len() as u64,
                frame_rate: clip.frame_rate,
                resolution: clip.resolution,
                frames: clip.frames,
                vae_frames: clip.vae_frames,
                start_frame: clip.start_frame,
            },
            &[fd],
        )?)
    }

    /// Decodes a reference video clip from a seekable [`File`] without moving its offset.
    ///
    /// Already-sealed `memfd` files pass directly over `SCM_RIGHTS` with zero byte copying; other
    /// seekable files are copied from offset 0 into a sealed `memfd`.
    pub fn read_video_file(&mut self, file: &File, clip: VideoClip) -> Result<MappedMedia> {
        let (bytes, owned_memfd) = prepare_video_file(file)?;
        let borrowed: Vec<BorrowedFd<'_>> = match &owned_memfd {
            Some(fd) => vec![fd.as_fd()],
            None if bytes > 0 => vec![file.as_fd()],
            None => Vec::new(),
        };
        expect_media(self.call(
            &Request::ReadVideo {
                bytes,
                frame_rate: clip.frame_rate,
                resolution: clip.resolution,
                frames: clip.frames,
                vae_frames: clip.vae_frames,
                start_frame: clip.start_frame,
            },
            &borrowed,
        )?)
    }

    /// Gracefully closes the channel and waits for `evoserve-media` to exit cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Codec`] if waiting on the child fails.
    pub fn close(mut self) -> Result<ExitStatus> {
        self.connection.shutdown();
        let status = self
            .child
            .wait()
            .map_err(|error| Error::Codec(format!("waiting for media child: {error}")))?;
        self.lifeline.take();
        Ok(status)
    }

    fn transport_error(&mut self, action: &str, error: io::Error) -> Error {
        let status = self.child.try_wait().ok().flatten();
        let reason = self.exit_reason();
        let mut detail = format!("{action} on media channel: {error}");
        if let Some(status) = status {
            detail.push_str(&format!(" (child exited with {status})"));
        }
        if !reason.is_empty() {
            detail.push_str(&format!(": {reason}"));
        }
        Error::Codec(detail)
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.connection.shutdown();
        self.lifeline.take();
        if matches!(self.child.try_wait(), Ok(None) | Err(_)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// Thread-safe, lazily spawned supervisor of the resident `evoserve-media` children.
///
/// No child is spawned until the first FFmpeg-backed operation is invoked, so pure-text processes
/// incur zero process overhead. Stateless calls (probes, decodes, reads, encodes) each take a
/// child of their own from a pool of at most [`CHILD_PROCESSES`] children, spawning one when none
/// is idle, and run without holding any lock the supervisor's other calls need: a call that does
/// not end holds only its own child, until its deadline ([`Client::call`]) ends that child. Calls
/// that name a mux or container session go to the one child holding the sessions and take turns
/// on it, since a session lives in the child that opened it.
///
/// A call whose child crashed or was ended at its deadline (detected via `pidfd`, socket EOF or
/// the deadline) is reported failed and is not sent again: media that crashes the child would
/// crash the next one too. The supervisor drops the dead handle and spawns a fresh child for a
/// later call; mux and container sessions of a dead session child are gone with it.
#[derive(Default)]
pub struct SupervisedClient {
    executable: Option<PathBuf>,
    /// The children serving stateless calls.
    pool: Mutex<Pool>,
    /// Signalled whenever a pooled call ends, so a call waiting for a child can take one.
    returned: Condvar,
    /// The child holding the mux and container sessions.
    sessions: Mutex<Option<Client>>,
}

/// The children of [`SupervisedClient`] serving stateless calls: the idle ones, and how many
/// calls hold one (or are spawning one). `idle.len() + busy` never exceeds [`CHILD_PROCESSES`].
#[derive(Default)]
struct Pool {
    idle: Vec<Client>,
    busy: usize,
}

impl SupervisedClient {
    /// Creates a lazy supervisor of the installed media component ([`Client::spawn_installed`]),
    /// located each time it spawns a child: a call while the component is not installed fails
    /// with [`Error::Missing`], and a later call finds it once it is installed.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a lazy supervisor targeting an explicit `evoserve-media` executable path.
    pub fn with_executable(executable: impl Into<PathBuf>) -> Self {
        Self {
            executable: Some(executable.into()),
            ..Self::default()
        }
    }

    /// Returns the PID of a live `evoserve-media` child (the session child, else an idle pooled
    /// one), if one has been spawned. A pooled child a call holds is not reported.
    pub fn pid(&self) -> Option<u32> {
        let mut sessions = self
            .sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(client) = sessions.as_mut()
            && client.is_alive()
        {
            return Some(client.pid());
        }
        drop(sessions);

        let mut pool = self.pool.lock().unwrap_or_else(|error| error.into_inner());
        pool.idle
            .iter_mut()
            .find_map(|client| client.is_alive().then(|| client.pid()))
    }

    fn spawn_child(&self) -> Result<Client> {
        match &self.executable {
            Some(path) => Client::spawn(path),
            None => Client::spawn_installed(),
        }
    }

    /// Takes a live idle child from the pool, spawns one when none is idle and the pool has
    /// room, and otherwise waits until a pooled call ends. Each pooled call is bounded by its
    /// deadline, so the wait is too.
    fn checkout(&self) -> Result<Client> {
        let mut pool = self.pool.lock().unwrap_or_else(|error| error.into_inner());
        loop {
            while let Some(mut client) = pool.idle.pop() {
                if client.is_alive() {
                    pool.busy += 1;
                    return Ok(client);
                }
                let pid = client.pid();
                let reason = client.exit_reason();
                tracing::warn!(pid, %reason, "evoserve-media exited; spawning a fresh child");
            }
            if pool.busy < CHILD_PROCESSES {
                pool.busy += 1;
                drop(pool);
                return self.spawn_child().inspect_err(|_| self.checkin(None));
            }
            pool = self
                .returned
                .wait(pool)
                .unwrap_or_else(|error| error.into_inner());
        }
    }

    /// Ends a pooled call: its child, when it is still usable, becomes idle again.
    fn checkin(&self, client: Option<Client>) {
        let mut pool = self.pool.lock().unwrap_or_else(|error| error.into_inner());
        pool.busy -= 1;
        pool.idle.extend(client);
        drop(pool);
        self.returned.notify_one();
    }

    /// Runs one stateless call on a pooled child. A call that fails in transport ends its child
    /// (already killed and reaped when the failure came from the deadline); the call itself is
    /// not repeated.
    fn run<T>(
        &self,
        call: impl FnOnce(&mut Client) -> std::result::Result<Result<T>, Error>,
    ) -> Result<T> {
        let mut client = self.checkout()?;
        match call(&mut client) {
            Ok(domain_result) => {
                self.checkin(Some(client));
                domain_result
            }
            Err(transport_err) => {
                let pid = client.pid();
                let reason = client.exit_reason();
                tracing::warn!(
                    pid,
                    %reason,
                    error = %transport_err,
                    "evoserve-media call failed; a later call spawns a fresh child"
                );
                drop(client);
                self.checkin(None);
                Err(transport_err)
            }
        }
    }

    /// Runs one call naming a mux or container session on the session child, spawning it first
    /// when none is alive. A call that fails in transport drops the child's handle, so the next
    /// session call spawns afresh; the call itself is not repeated.
    fn run_session<T>(
        &self,
        call: impl FnOnce(&mut Client) -> std::result::Result<Result<T>, Error>,
    ) -> Result<T> {
        let mut guard = self
            .sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(client) = guard.as_mut()
            && !client.is_alive()
        {
            let pid = client.pid();
            let reason = client.exit_reason();
            tracing::warn!(pid, %reason, "evoserve-media exited; spawning a fresh child");
            *guard = None;
        }
        if guard.is_none() {
            *guard = Some(self.spawn_child()?);
        }
        let Some(client) = guard.as_mut() else {
            return Err(Error::Codec(
                "media subprocess handle unavailable".to_owned(),
            ));
        };
        match call(client) {
            Ok(domain_result) => domain_result,
            Err(transport_err) => {
                let pid = client.pid();
                let reason = client.exit_reason();
                tracing::warn!(
                    pid,
                    %reason,
                    error = %transport_err,
                    "evoserve-media call failed; the next session call spawns a fresh child"
                );
                *guard = None;
                Err(transport_err)
            }
        }
    }

    /// Health-check ping verifying the supervised child is alive (spawning one if needed).
    pub fn ping(&self) -> Result<()> {
        self.run(|client| client.call_transport(&Request::Ping, &[]).map(expect_pong))
    }

    /// Verifies that `evoserve-media`'s FFmpeg runtime provides the serving encoders.
    pub fn require_codecs(&self) -> Result<()> {
        self.run(|client| {
            client
                .call_transport(&Request::RequireCodecs, &[])
                .map(expect_ok)
        })
    }

    /// Probes an image's format and orientation-applied dimensions via `memfd`.
    pub fn probe_image(&self, data: &[u8]) -> Result<ImageFactsInfo> {
        let fd = (!data.is_empty())
            .then(|| seal_to_memfd(data))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let request = Request::ProbeImage {
            bytes: data.len() as u64,
        };
        self.run(|client| {
            client
                .call_transport(&request, &borrowed)
                .map(expect_image_facts)
        })
    }

    /// Probes a container's demuxer and streams via `memfd`.
    pub fn probe_container(
        &self,
        data: &[u8],
        formats: &[&str],
        timeout: Duration,
    ) -> Result<ContainerInfo> {
        let fd = (!data.is_empty())
            .then(|| seal_to_memfd(data))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        let request = Request::ProbeContainer {
            bytes: data.len() as u64,
            formats: formats.iter().map(|&format| format.to_owned()).collect(),
            timeout_ms,
        };
        self.run(|client| {
            client
                .call_transport(&request, &borrowed)
                .map(expect_container)
        })
    }

    /// Probes the decoded extent of an audio container via `memfd`.
    pub fn decoded_track(&self, data: &[u8]) -> Result<AudioTrackInfo> {
        let fd = (!data.is_empty())
            .then(|| seal_to_memfd(data))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let request = Request::DecodedTrack {
            bytes: data.len() as u64,
        };
        self.run(|client| {
            client
                .call_transport(&request, &borrowed)
                .map(expect_audio_track)
        })
    }

    /// Encodes one RGB24 video unit via `memfd`.
    pub fn encode_video_unit(
        &self,
        frames: Rgb24Frames<'_>,
        frame_rate: u32,
    ) -> Result<MappedMedia> {
        let fd = (!frames.pixels.is_empty())
            .then(|| seal_to_memfd(frames.pixels))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let request = Request::EncodeVideoUnit {
            bytes: frames.pixels.len() as u64,
            frames: frames.frames(),
            width: frames.width,
            height: frames.height,
            frame_rate,
        };
        self.run(|client| client.call_transport(&request, &borrowed).map(expect_media))
    }

    /// Encodes interleaved stereo int16 PCM via `memfd`.
    pub fn encode_audio_track(
        &self,
        pcm: &[i16],
        samples: usize,
        rate: u32,
    ) -> Result<MappedMedia> {
        let raw = pcm_to_le_bytes(pcm);
        let fd = (!raw.is_empty()).then(|| seal_to_memfd(&raw)).transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let request = Request::EncodeAudioTrack {
            bytes: raw.len() as u64,
            samples,
            rate,
        };
        self.run(|client| client.call_transport(&request, &borrowed).map(expect_media))
    }

    /// Opens an MP4 mux assembly session inside the supervised child.
    pub fn open_mux(
        &self,
        request: u64,
        width: u32,
        height: u32,
        frame_rate: u32,
        audio_rate: u32,
        unit_frames: &[u32],
    ) -> Result<()> {
        let msg = Request::OpenMux {
            request,
            width,
            height,
            frame_rate,
            audio_rate,
            unit_frames: unit_frames.to_vec(),
        };
        self.run_session(|client| client.call_transport(&msg, &[]).map(expect_ok))
    }

    /// Appends already-mapped [`MappedMedia`] units to `request`'s mux session with zero copying.
    pub fn append_units(&self, request: u64, units: &[&MappedMedia]) -> Result<()> {
        let (unit_bytes, fds) = collect_mapped_units(units)?;
        let msg = Request::AppendUnits {
            request,
            unit_bytes,
        };
        self.run_session(|client| client.call_transport(&msg, &fds).map(expect_ok))
    }

    /// Appends raw unit byte slices to `request`'s mux session via sealed `memfd`s.
    pub fn append_unit_bytes(&self, request: u64, units: &[&[u8]]) -> Result<()> {
        let (unit_bytes, owned) = seal_unit_slices(units)?;
        let borrowed: Vec<BorrowedFd<'_>> = owned.iter().map(OwnedFd::as_fd).collect();
        let msg = Request::AppendUnits {
            request,
            unit_bytes,
        };
        self.run_session(|client| client.call_transport(&msg, &borrowed).map(expect_ok))
    }

    /// Attaches an already-mapped [`MappedMedia`] audio track to `request`'s mux session.
    pub fn set_audio(&self, request: u64, audio: &MappedMedia) -> Result<()> {
        let fd = audio
            .descriptor()
            .ok_or_else(|| Error::invalid("mapped audio missing descriptor"))?;
        let msg = Request::SetAudio {
            request,
            bytes: audio.bytes().len() as u64,
        };
        self.run_session(|client| client.call_transport(&msg, &[fd]).map(expect_ok))
    }

    /// Attaches raw encoded audio bytes to `request`'s mux session via sealed `memfd`.
    pub fn set_audio_bytes(&self, request: u64, audio: &[u8]) -> Result<()> {
        let fd = (!audio.is_empty())
            .then(|| seal_to_memfd(audio))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let msg = Request::SetAudio {
            request,
            bytes: audio.len() as u64,
        };
        self.run_session(|client| client.call_transport(&msg, &borrowed).map(expect_ok))
    }

    /// Finalizes `request`'s mux session and returns the completed MP4 as a sealed [`MappedMedia`].
    pub fn finish_mux(&self, request: u64) -> Result<MappedMedia> {
        let msg = Request::FinishMux { request };
        self.run_session(|client| client.call_transport(&msg, &[]).map(expect_media))
    }

    /// Discards `request`'s unfinished mux session.
    pub fn close_mux(&self, request: u64) -> Result<()> {
        let msg = Request::CloseMux { request };
        self.run_session(|client| client.call_transport(&msg, &[]).map(expect_ok))
    }

    /// Opens a standalone low-level MP4 container session inside the supervised child.
    pub fn open_container(
        &self,
        id: u64,
        first_unit: &[u8],
        frame_rate: u32,
        audio_rate: u32,
    ) -> Result<()> {
        let fd = (!first_unit.is_empty())
            .then(|| seal_to_memfd(first_unit))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let msg = Request::OpenContainer {
            id,
            first_unit_bytes: first_unit.len() as u64,
            frame_rate,
            audio_rate,
        };
        self.run_session(|client| client.call_transport(&msg, &borrowed).map(expect_ok))
    }

    /// Appends one unit to standalone container `id` at `offset`, returning the next offset.
    pub fn append_container(&self, id: u64, unit: &[u8], offset: i64) -> Result<i64> {
        let fd = (!unit.is_empty())
            .then(|| seal_to_memfd(unit))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let msg = Request::AppendContainer {
            id,
            unit_bytes: unit.len() as u64,
            offset,
        };
        self.run_session(|client| client.call_transport(&msg, &borrowed).map(expect_offset))
    }

    /// Finalizes standalone container `id` with `audio`, returning the completed MP4 in a `memfd`.
    pub fn finish_container(&self, id: u64, audio: &[u8]) -> Result<MappedMedia> {
        let fd = (!audio.is_empty())
            .then(|| seal_to_memfd(audio))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let msg = Request::FinishContainer {
            id,
            audio_bytes: audio.len() as u64,
        };
        self.run_session(|client| client.call_transport(&msg, &borrowed).map(expect_media))
    }

    /// Discards standalone container `id` without finalizing.
    pub fn close_container(&self, id: u64) -> Result<()> {
        let msg = Request::CloseContainer { id };
        self.run_session(|client| client.call_transport(&msg, &[]).map(expect_ok))
    }

    /// Decodes, resizes, and crops a condition image via `memfd`.
    pub fn read_image(&self, data: &[u8], transform: ImageTransform) -> Result<MappedMedia> {
        let fd = (!data.is_empty())
            .then(|| seal_to_memfd(data))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let msg = Request::ReadImage {
            bytes: data.len() as u64,
            resized: transform.resized,
            window: transform.window,
        };
        self.run(|client| client.call_transport(&msg, &borrowed).map(expect_media))
    }

    /// Decodes, trims, and resamples a condition audio track via `memfd`.
    pub fn read_audio(&self, data: &[u8], transform: AudioTransform) -> Result<MappedMedia> {
        let fd = (!data.is_empty())
            .then(|| seal_to_memfd(data))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let msg = Request::ReadAudio {
            bytes: data.len() as u64,
            native_rate: transform.native_rate,
            start: transform.start,
            source_samples: transform.source_samples,
            samples: transform.samples,
            rate: transform.rate,
        };
        self.run(|client| client.call_transport(&msg, &borrowed).map(expect_media))
    }

    /// Decodes a reference video clip from a [`MappedMedia`] descriptor without copying.
    pub fn read_video(&self, media: &MappedMedia, clip: VideoClip) -> Result<MappedMedia> {
        let fd = media
            .descriptor()
            .ok_or_else(|| Error::invalid("mapped video missing descriptor"))?;
        let msg = Request::ReadVideo {
            bytes: media.bytes().len() as u64,
            frame_rate: clip.frame_rate,
            resolution: clip.resolution,
            frames: clip.frames,
            vae_frames: clip.vae_frames,
            start_frame: clip.start_frame,
        };
        self.run(|client| client.call_transport(&msg, &[fd]).map(expect_media))
    }

    /// Decodes a reference video clip from a seekable [`File`] without moving its offset.
    pub fn read_video_file(&self, file: &File, clip: VideoClip) -> Result<MappedMedia> {
        let (bytes, owned_memfd) = prepare_video_file(file)?;
        let borrowed: Vec<BorrowedFd<'_>> = match &owned_memfd {
            Some(fd) => vec![fd.as_fd()],
            None if bytes > 0 => vec![file.as_fd()],
            None => Vec::new(),
        };
        let msg = Request::ReadVideo {
            bytes,
            frame_rate: clip.frame_rate,
            resolution: clip.resolution,
            frames: clip.frames,
            vae_frames: clip.vae_frames,
            start_frame: clip.start_frame,
        };
        self.run(|client| client.call_transport(&msg, &borrowed).map(expect_media))
    }
}

/// Process-wide lazily spawned resident `evoserve-media` client used by free functions when the
/// crate is built without the `ffmpeg` feature.
#[cfg(not(feature = "ffmpeg"))]
pub(crate) fn shared_client() -> &'static SupervisedClient {
    static SHARED: OnceLock<SupervisedClient> = OnceLock::new();
    SHARED.get_or_init(SupervisedClient::new)
}

/// The resource limits a `evoserve-media` child starts with: [`CHILD_ADDRESS_SPACE`] of address
/// space and [`CALL_CPU`] of CPU time, each within the hard limit this process holds (which an
/// unprivileged child cannot exceed), the CPU limit's hard limit kept so the child can rearm it
/// for each call.
fn child_limits() -> io::Result<[(libc::__rlimit_resource_t, libc::rlimit); 2]> {
    let held = |resource| {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `limit` is a live, writable `rlimit` for the call.
        if unsafe { libc::getrlimit(resource, &mut limit) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(limit.rlim_max)
    };
    let address_space = held(libc::RLIMIT_AS)?;
    let cpu = held(libc::RLIMIT_CPU)?;
    let space = CHILD_ADDRESS_SPACE.min(address_space);
    Ok([
        (
            libc::RLIMIT_AS,
            libc::rlimit {
                rlim_cur: space,
                rlim_max: space,
            },
        ),
        (
            libc::RLIMIT_CPU,
            libc::rlimit {
                rlim_cur: CALL_CPU.as_secs().min(cpu),
                rlim_max: cpu,
            },
        ),
    ])
}

fn pcm_to_le_bytes(pcm: &[i16]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(pcm.len() * 2);
    for &sample in pcm {
        raw.extend_from_slice(&sample.to_le_bytes());
    }
    raw
}

fn collect_mapped_units<'a>(units: &[&'a MappedMedia]) -> Result<(Vec<u64>, Vec<BorrowedFd<'a>>)> {
    let mut unit_bytes = Vec::with_capacity(units.len());
    let mut fds = Vec::with_capacity(units.len());
    for unit in units {
        let len = unit.bytes().len() as u64;
        unit_bytes.push(len);
        if len > 0 {
            let fd = unit
                .descriptor()
                .ok_or_else(|| Error::invalid("mapped unit missing descriptor"))?;
            fds.push(fd);
        }
    }
    Ok((unit_bytes, fds))
}

fn seal_unit_slices(units: &[&[u8]]) -> Result<(Vec<u64>, Vec<OwnedFd>)> {
    let mut unit_bytes = Vec::with_capacity(units.len());
    let mut owned = Vec::with_capacity(units.len());
    for unit in units {
        unit_bytes.push(unit.len() as u64);
        if !unit.is_empty() {
            owned.push(seal_to_memfd(unit)?);
        }
    }
    Ok((unit_bytes, owned))
}

/// Prepares `file` for zero-copy `SCM_RIGHTS` transfer without changing its seek cursor.
///
/// Returns `(len, None)` when `file` is already a sealed `memfd` (the caller passes `file.as_fd()`
/// directly), or `(len, Some(memfd))` after copying from offset 0 into a new sealed `memfd`.
fn prepare_video_file(file: &File) -> Result<(u64, Option<OwnedFd>)> {
    let length = file
        .metadata()
        .map_err(|error| Error::io("reading reference video metadata", error))?
        .len();
    if length == 0 {
        return Ok((0, None));
    }
    if proto::shared_memory::sealed(file).unwrap_or(false) {
        return Ok((length, None));
    }
    let size = usize::try_from(length)
        .map_err(|_| Error::invalid("reference video exceeds the host's address space"))?;
    let mut bytes = vec![0_u8; size];
    file.read_exact_at(&mut bytes, 0)
        .map_err(|error| Error::io("reading reference video", error))?;
    let fd = seal_to_memfd(&bytes)?;
    Ok((length, Some(fd)))
}

fn expect_pong(reply: (Response, Vec<OwnedFd>)) -> Result<()> {
    match reply {
        (Response::Pong, fds) => {
            ensure_no_descriptors(&fds)?;
            Ok(())
        }
        (Response::Error { kind, message }, _) => Err(response_error(kind, message)),
        (other, _) => Err(Error::Codec(format!("unexpected ping reply: {other:?}"))),
    }
}

fn expect_ok(reply: (Response, Vec<OwnedFd>)) -> Result<()> {
    match reply {
        (Response::Ok, fds) => {
            ensure_no_descriptors(&fds)?;
            Ok(())
        }
        (Response::Error { kind, message }, _) => Err(response_error(kind, message)),
        (other, _) => Err(Error::Codec(format!("unexpected media reply: {other:?}"))),
    }
}

fn expect_offset(reply: (Response, Vec<OwnedFd>)) -> Result<i64> {
    match reply {
        (Response::Offset { next }, fds) => {
            ensure_no_descriptors(&fds)?;
            Ok(next)
        }
        (Response::Error { kind, message }, _) => Err(response_error(kind, message)),
        (other, _) => Err(Error::Codec(format!(
            "unexpected container offset reply: {other:?}"
        ))),
    }
}

fn expect_image_facts(reply: (Response, Vec<OwnedFd>)) -> Result<ImageFactsInfo> {
    match reply {
        (Response::ImageFacts(facts), out_fds) => {
            ensure_no_descriptors(&out_fds)?;
            Ok(facts)
        }
        (Response::Error { kind, message }, _) => Err(response_error(kind, message)),
        (other, _) => Err(Error::Codec(format!(
            "unexpected probe_image reply: {other:?}"
        ))),
    }
}

fn expect_container(reply: (Response, Vec<OwnedFd>)) -> Result<ContainerInfo> {
    match reply {
        (Response::Container(container), out_fds) => {
            ensure_no_descriptors(&out_fds)?;
            Ok(container)
        }
        (Response::Error { kind, message }, _) => Err(response_error(kind, message)),
        (other, _) => Err(Error::Codec(format!(
            "unexpected probe_container reply: {other:?}"
        ))),
    }
}

fn expect_audio_track(reply: (Response, Vec<OwnedFd>)) -> Result<AudioTrackInfo> {
    match reply {
        (Response::AudioTrack(track), out_fds) => {
            ensure_no_descriptors(&out_fds)?;
            Ok(track)
        }
        (Response::Error { kind, message }, _) => Err(response_error(kind, message)),
        (other, _) => Err(Error::Codec(format!(
            "unexpected decoded_track reply: {other:?}"
        ))),
    }
}

fn expect_media(reply: (Response, Vec<OwnedFd>)) -> Result<MappedMedia> {
    match reply {
        (Response::Media { bytes }, fds) => map_optional_payload(bytes, fds)?
            .ok_or_else(|| Error::Codec("media child returned empty payload".to_owned())),
        (Response::Error { kind, message }, _) => Err(response_error(kind, message)),
        (other, _) => Err(Error::Codec(format!(
            "unexpected media payload reply: {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1x1 RGB PNG bytes for deterministic image probe round-trip.
    fn one_by_one_png() -> Vec<u8> {
        let mut out = Vec::new();
        let img = image::RgbImage::from_pixel(1, 1, image::Rgb([12, 34, 56]));
        img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
            .unwrap();
        out
    }

    #[test]
    fn request_and_response_roundtrip_over_socketpair_with_memfd() {
        let (client_sock, server_sock) = UnixStream::pair().unwrap();
        let mut server_conn = Connection::new(server_sock).unwrap();
        let mut client_conn = Connection::new(client_sock).unwrap();

        let png = one_by_one_png();
        let input_fd = seal_to_memfd(&png).unwrap();
        let req = Request::ReadAudio {
            bytes: png.len() as u64,
            native_rate: 44_100,
            start: 0,
            source_samples: 100,
            samples: 100,
            rate: 16_000,
        };
        client_conn.send_with(&req, &[input_fd.as_fd()]).unwrap();
        client_conn.flush().unwrap();

        let (received_req, fds) = server_conn.recv_next_with::<Request>().unwrap();
        assert_eq!(received_req, req);
        let mapped = map_optional_payload(png.len() as u64, fds)
            .unwrap()
            .unwrap();
        assert_eq!(mapped.bytes(), png.as_slice());

        server_conn.deliver(&Response::Offset { next: 42 }).unwrap();
        let (reply, out_fds) = client_conn.recv_next_with::<Response>().unwrap();
        assert_eq!(expect_offset((reply, out_fds)).unwrap(), 42);
    }

    #[test]
    fn supervised_client_is_lazy_and_reports_missing_executable() {
        let client = SupervisedClient::with_executable("/nonexistent/evoserve-media-test-bin");
        assert!(client.pid().is_none());
        assert!(matches!(client.ping(), Err(Error::Codec(_))));
        assert!(client.pid().is_none());
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn subprocess_service_handles_ping_memfd_probe_and_errors() {
        let service = Service::new();
        assert_eq!(
            service.dispatch(Request::Ping, Vec::new()).0,
            Response::Pong
        );

        let png = one_by_one_png();
        let fd = seal_to_memfd(&png).unwrap();
        let (reply, out_fds) = service.dispatch(
            Request::ProbeImage {
                bytes: png.len() as u64,
            },
            vec![fd],
        );
        assert!(out_fds.is_empty());
        assert_eq!(
            reply,
            Response::ImageFacts(ImageFactsInfo {
                format: "image/png".to_owned(),
                width: 1,
                height: 1,
            })
        );

        let (bad, _) = service.dispatch(Request::FinishMux { request: 999 }, Vec::new());
        assert!(matches!(
            bad,
            Response::Error {
                kind: ErrorKind::Invalid,
                ..
            }
        ));
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn service_serves_memfd_roundtrip_over_socketpair() {
        let (client_sock, server_sock) = UnixStream::pair().unwrap();
        let server_conn = Connection::new(server_sock).unwrap();
        let mut client_conn = Connection::new(client_sock).unwrap();

        let server_thread = std::thread::spawn(move || {
            Service::new().serve(server_conn, None).unwrap();
        });

        let png = one_by_one_png();
        let input_fd = seal_to_memfd(&png).unwrap();
        client_conn
            .send_with(
                &Request::ReadImage {
                    bytes: png.len() as u64,
                    resized: (2, 2),
                    window: (0, 0, 2, 2),
                },
                &[input_fd.as_fd()],
            )
            .unwrap();
        client_conn.flush().unwrap();

        let (response, out_fds) = client_conn.recv_next_with::<Response>().unwrap();
        let mapped = expect_media((response, out_fds)).unwrap();
        assert_eq!(mapped.bytes().len(), 2 * 2 * 3);
        assert_eq!(&mapped.bytes()[..3], &[12, 34, 56]);

        client_conn.shutdown();
        server_thread.join().unwrap();
    }
}
