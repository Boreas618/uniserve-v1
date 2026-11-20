//! Typed subprocess IPC protocol for running FFmpeg codecs, probing, condition reading, and MP4
//! muxing inside a long-lived `uniserve-media` child process (`specs/core.md` §2.3, §8 C6).
//!
//! Control envelopes ([`Request`] and [`Response`]) travel as MessagePack frames over a dedicated
//! Unix `socketpair` ([`service::Connection`]). Bulk media payloads (images, containers, RGB24
//! video frames, PCM audio, encoded units, and finalized MP4 artifacts) cross zero-copy as sealed
//! anonymous memory files (`memfd`, [`proto::MappedMedia`]) attached via `SCM_RIGHTS`.
//!
//! The child process is supervised by a lifeline pipe (`--lifeline`) and an exit-reason memory
//! file (`service::exit_reason`), matching the workspace's supervision model.

use std::fs::File;
use std::io::{self, Write as _};
use std::os::fd::{AsFd as _, AsRawFd as _, BorrowedFd, FromRawFd as _, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::Duration;

use proto::MappedMedia;
use proto::media::ArtifactMedia as _;
use serde::{Deserialize, Serialize};
use service::{Connection, Message};

use crate::codec::{self, Rgb24Frames};
use crate::probe;
use crate::read::{self, ImageTransform, VideoClip};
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

/// One typed codec/probe/mux/read request sent over [`service::Connection`] to `uniserve-media`.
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
    ReadImage {
        bytes: u64,
        resized: (u32, u32),
        window: (u32, u32, u32, u32),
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

/// One typed response sent over [`service::Connection`] by `uniserve-media`.
///
/// [`Response::Media`] carries one sealed `memfd` descriptor via `SCM_RIGHTS` whenever `bytes > 0`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Response {
    Pong,
    Ok,
    ImageFacts(ImageFactsInfo),
    Container(ContainerInfo),
    AudioTrack(AudioTrackInfo),
    Media { bytes: u64 },
    Error { kind: ErrorKind, message: String },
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

fn error_response(error: Error) -> Response {
    let (kind, message) = match error {
        Error::Invalid(message) => (ErrorKind::Invalid, message),
        Error::MissingCodec(codec) => (ErrorKind::MissingCodec, codec),
        Error::Codec(message) => (ErrorKind::Codec, message),
        other @ Error::Io { .. } => (ErrorKind::Codec, other.to_string()),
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

/// Stateful dispatcher executing [`Request`]s inside the long-lived `uniserve-media` process.
#[derive(Default)]
pub struct Service {
    runner: MediaRunner,
}

impl Service {
    /// Creates a new media subprocess service with no open mux sessions.
    pub fn new() -> Self {
        Self::default()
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
                        format: format!("{:?}", facts.format),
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
                let container =
                    probe::probe_container(slice, &refs, Duration::from_millis(timeout_ms))?;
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
            Request::ReadImage {
                bytes,
                resized,
                window,
            } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let transform = ImageTransform { resized, window };
                let out_bytes = (window.2 as usize)
                    .checked_mul(window.3 as usize)
                    .and_then(|pixels| pixels.checked_mul(3))
                    .ok_or_else(|| Error::invalid("image output extent overflows usize"))?;
                let mut rgb = vec![0_u8; out_bytes];
                read::read_image(slice, &transform, &mut rgb)?;
                media_reply(&rgb)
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
                let out_bytes = (frames as usize)
                    .checked_mul(resolution.0 as usize)
                    .and_then(|value| value.checked_mul(resolution.1 as usize))
                    .and_then(|value| value.checked_mul(3))
                    .ok_or_else(|| Error::invalid("video output extent overflows usize"))?;
                let mut pixels = vec![0_u8; out_bytes];
                read::read_video(&file, &clip, &mut pixels)?;
                media_reply(&pixels)
            }
        }
    }
}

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

/// Reusable handle to a long-lived, supervised `uniserve-media` child process speaking typed
/// MessagePack frames over a Unix socketpair with `SCM_RIGHTS` sealed `memfd` payloads.
pub struct Client {
    child: Child,
    connection: Connection,
    lifeline: Option<OwnedFd>,
    reason: OwnedFd,
}

impl Client {
    /// Spawns `executable` (`uniserve-media`) with a Unix socketpair, lifeline pipe, and
    /// `service::exit_reason` memory file.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Codec`] if the socketpair, lifeline, exit-reason file, or child process
    /// cannot be created.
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

        // SAFETY: runs between fork and exec and only calls async-signal-safe `fcntl` on
        // descriptors held open in this parent across `spawn()`.
        unsafe {
            command.pre_exec(move || {
                for fd in [channel_fd, lifeline_fd] {
                    if libc::fcntl(fd, libc::F_SETFD, 0) == -1 {
                        return Err(io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }

        let child = command
            .spawn()
            .map_err(|error| Error::Codec(format!("spawning {}: {error}", executable.display())))?;
        drop(theirs);
        drop(lifeline.read);

        let connection = Connection::new(ours)
            .map_err(|error| Error::Codec(format!("wrapping media connection: {error}")))?;
        Ok(Self {
            child,
            connection,
            lifeline: Some(lifeline.write),
            reason,
        })
    }

    /// Spawns `uniserve-media` discovered via `UNISERVE_MEDIA_BIN`, as a sibling beside the
    /// current executable, or on `PATH`.
    ///
    /// # Errors
    ///
    /// As [`Client::spawn`].
    pub fn spawn_sibling() -> Result<Self> {
        let executable = std::env::var_os("UNISERVE_MEDIA_BIN")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::current_exe()
                    .ok()
                    .and_then(|exe| exe.parent().map(|dir| dir.join("uniserve-media")))
                    .filter(|path| path.is_file())
            })
            .unwrap_or_else(|| PathBuf::from("uniserve-media"));
        Self::spawn(&executable)
    }

    /// Process ID of the running `uniserve-media` child.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Returns whether the child process is still running.
    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Exit reason recorded by the child process, if any.
    pub fn exit_reason(&self) -> String {
        service::exit_reason::read(&self.reason)
    }

    /// Sends one [`Request`] with optional `SCM_RIGHTS` descriptors and waits for its [`Response`]
    /// and any returned descriptors.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Codec`] on IPC failure or unexpected EOF, enriched with the child's
    /// `service::exit_reason` when available.
    pub fn call(
        &mut self,
        request: &Request,
        descriptors: &[BorrowedFd<'_>],
    ) -> Result<(Response, Vec<OwnedFd>)> {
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
        self.connection
            .recv_next_with::<Response>()
            .map_err(|error| self.transport_error("receiving response", error))
    }

    /// Health-check ping verifying the child process is responsive.
    pub fn ping(&mut self) -> Result<()> {
        match self.call(&Request::Ping, &[])? {
            (Response::Pong, fds) => {
                ensure_no_descriptors(&fds)?;
                Ok(())
            }
            (Response::Error { kind, message }, _) => Err(response_error(kind, message)),
            (other, _) => Err(Error::Codec(format!("unexpected ping reply: {other:?}"))),
        }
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
        match self.call(&Request::ProbeImage { bytes }, fds)? {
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
        match self.call(
            &Request::ProbeContainer {
                bytes,
                formats: formats.iter().map(|&format| format.to_owned()).collect(),
                timeout_ms,
            },
            fds,
        )? {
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
        match self.call(&Request::DecodedTrack { bytes }, fds)? {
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
        let mut raw = Vec::with_capacity(pcm.len() * 2);
        for &sample in pcm {
            raw.extend_from_slice(&sample.to_le_bytes());
        }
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
        let mut unit_bytes = Vec::with_capacity(units.len());
        let mut owned = Vec::with_capacity(units.len());
        for unit in units {
            unit_bytes.push(unit.len() as u64);
            if !unit.is_empty() {
                owned.push(seal_to_memfd(unit)?);
            }
        }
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

    /// Gracefully closes the channel and waits for `uniserve-media` to exit cleanly.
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
                format: "Png".to_owned(),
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
