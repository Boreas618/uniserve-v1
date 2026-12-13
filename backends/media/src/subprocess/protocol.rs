//! Wire protocol envelopes (`Request`/`Response`), shared child CLI arguments, and `memfd`
//! descriptor helpers for `hlse-media` subprocess IPC.

use std::fs::File;
use std::io::{self, Write as _};
use std::num::NonZeroUsize;
use std::os::fd::{BorrowedFd, OwnedFd, RawFd};
use std::time::Duration;

use proto::MappedMedia;
use proto::media::ArtifactMedia as _;
use serde::{Deserialize, Serialize};
use service::Message;
use tracing::level_filters::LevelFilter;

use crate::limits::ChildLimits;
use crate::types::{AudioTransform, ContainerFormat, DecodedTrack, VideoClip};
use crate::{Error, Result};

/// Command-line option naming the inherited Unix socketpair descriptor.
pub const CHANNEL_OPTION: &str = "--channel";

/// Command-line option naming the inherited lifeline pipe read-end descriptor.
pub const LIFELINE_OPTION: &str = proto::LIFELINE_OPTION;

/// Command-line option forwarding the per-call CPU limit in seconds (`ChildLimits::cpu_limit`).
const CPU_LIMIT_OPTION: &str = "--cpu-limit-secs";

/// Command-line option forwarding the per-call wall-clock deadline in milliseconds
/// (`ChildLimits::call_deadline`).
const CALL_DEADLINE_OPTION: &str = "--call-deadline-ms";

/// Command-line option forwarding the maximum output buffer size in bytes
/// (`ChildLimits::output_bytes`).
const OUTPUT_BYTES_OPTION: &str = "--output-bytes";

/// Command-line option forwarding FFmpeg thread concurrency (`ChildLimits::decoder_threads`).
const DECODER_THREADS_OPTION: &str = "--decoder-threads";

/// Shared CLI contract between the parent supervisor (`Client::spawn_with_limits`) and the
/// `hlse-media` child binary (`src/bin/hlse_media.rs`).
#[derive(Clone, Debug, PartialEq, Eq, clap::Parser)]
#[command(name = "hlse-media")]
pub struct ChildArgs {
    /// Inherited Unix socketpair descriptor carrying MessagePack frames (`service::Connection`).
    #[arg(long, value_name = "FD")]
    pub channel: RawFd,
    /// Inherited read end of the supervisor's lifeline pipe (`--lifeline`).
    #[arg(long, value_name = "FD")]
    pub lifeline: RawFd,
    /// Log level forwarded by the supervisor (`--log-level`).
    #[arg(long, value_name = "LEVEL")]
    pub log_level: Option<LevelFilter>,
    /// Per-call CPU time limit in seconds forwarded from supervisor [`ChildLimits`].
    #[arg(long, value_name = "SECONDS")]
    pub cpu_limit_secs: Option<u64>,
    /// Per-call wall-clock deadline in milliseconds forwarded from supervisor [`ChildLimits`].
    #[arg(long, value_name = "MILLISECONDS")]
    pub call_deadline_ms: Option<u64>,
    /// Maximum single output buffer size in bytes forwarded from supervisor [`ChildLimits`].
    #[arg(long, value_name = "BYTES")]
    pub output_bytes: Option<usize>,
    /// FFmpeg encoder/decoder thread concurrency forwarded from supervisor [`ChildLimits`].
    #[arg(long, value_name = "THREADS")]
    pub decoder_threads: Option<NonZeroUsize>,
}

impl ChildArgs {
    /// Builds the child CLI arguments for spawning `hlse-media` under `limits`.
    pub(super) fn for_spawn(channel: RawFd, lifeline: RawFd, limits: &ChildLimits) -> Self {
        let call_deadline_ms = u64::try_from(limits.call_deadline.as_millis()).unwrap_or(u64::MAX);
        Self {
            channel,
            lifeline,
            log_level: None,
            cpu_limit_secs: Some(limits.cpu_limit().as_secs()),
            call_deadline_ms: Some(call_deadline_ms),
            output_bytes: Some(limits.output_bytes),
            decoder_threads: Some(limits.decoder_threads),
        }
    }

    /// Formats the arguments for `Command::args`, matching the clap definition above.
    pub(super) fn to_args(&self) -> Vec<String> {
        let mut args = vec![
            CHANNEL_OPTION.to_owned(),
            self.channel.to_string(),
            LIFELINE_OPTION.to_owned(),
            self.lifeline.to_string(),
        ];
        if let Some(secs) = self.cpu_limit_secs {
            args.push(CPU_LIMIT_OPTION.to_owned());
            args.push(secs.to_string());
        }
        if let Some(ms) = self.call_deadline_ms {
            args.push(CALL_DEADLINE_OPTION.to_owned());
            args.push(ms.to_string());
        }
        if let Some(bytes) = self.output_bytes {
            args.push(OUTPUT_BYTES_OPTION.to_owned());
            args.push(bytes.to_string());
        }
        if let Some(threads) = self.decoder_threads {
            args.push(DECODER_THREADS_OPTION.to_owned());
            args.push(threads.to_string());
        }
        args
    }
}

/// Upper bound on one media control frame (metadata only; bulk bytes travel in `memfd`s).
const MAX_MESSAGE_BYTES: usize = 16 << 20;

/// Preserved error classification returned across the subprocess boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorKind {
    Invalid,
    Codec,
    MissingCodec,
}

/// One typed codec/probe/mux/read request sent over [`service::Connection`] to `hlse-media`.
///
/// Every non-zero `bytes` length corresponds to one sealed `memfd` descriptor attached via
/// `SCM_RIGHTS` in declaration order. Zero-length inputs attach no descriptor. Each `hlse-media`
/// child holds at most one open MP4 container session at a time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Request {
    Ping,
    RequireCodecs,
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
        width: u32,
        height: u32,
        frame_rate: u32,
    },
    EncodeAudioTrack {
        bytes: u64,
        samples: u64,
        rate: u32,
    },
    OpenContainer {
        first_unit_bytes: u64,
        frame_rate: u32,
        audio_rate: u32,
    },
    AppendContainer {
        unit_bytes: u64,
        offset: i64,
    },
    FinishContainer {
        audio_bytes: u64,
    },
    CloseContainer,
    ReadAudio {
        bytes: u64,
        transform: AudioTransform,
    },
    ReadVideo {
        bytes: u64,
        clip: VideoClip,
    },
}

/// One typed response sent over [`service::Connection`] by `hlse-media`.
///
/// [`Response::Media`] carries one sealed `memfd` descriptor via `SCM_RIGHTS` whenever `bytes > 0`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Response {
    Pong,
    Ok,
    Offset { next: i64 },
    Container(ContainerFormat),
    AudioTrack(DecodedTrack),
    Media { bytes: u64 },
    Error { kind: ErrorKind, message: String },
}

impl Request {
    /// The longest the child works on this request: its own timeout for a container probe, at
    /// most `max_deadline`.
    pub(super) fn deadline(&self, max_deadline: Duration) -> Duration {
        match self {
            Self::ProbeContainer { timeout_ms, .. } => {
                Duration::from_millis(*timeout_ms).min(max_deadline)
            }
            _ => max_deadline,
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

/// Allocates a `len`-byte anonymous `memfd`, fills it with `write`, and seals it against mutation.
pub(crate) fn seal_from_writer(
    len: usize,
    write: impl FnOnce(&mut File) -> io::Result<()>,
) -> Result<OwnedFd> {
    let mut file = service::shm::anonymous(c"hlse-media", Some(len))
        .map_err(|error| Error::io("allocating media memfd", error))?;
    write(&mut file).map_err(|error| Error::io("writing media memfd", error))?;
    service::shm::seal(&file).map_err(|error| Error::io("sealing media memfd", error))?;
    Ok(file.into())
}

/// Writes `bytes` into a physically backed anonymous `memfd` and seals it against mutation.
pub(crate) fn seal_to_memfd(bytes: &[u8]) -> Result<OwnedFd> {
    seal_from_writer(bytes.len(), |file| file.write_all(bytes))
}

/// Returns the `memfd` descriptor of `media` when non-empty, or `None` when zero-length so
/// senders match the wire invariant that zero-byte payloads carry zero descriptors.
pub(crate) fn optional_fd(media: &MappedMedia) -> Result<Option<BorrowedFd<'_>>> {
    if media.bytes().is_empty() {
        return Ok(None);
    }
    let fd = media
        .descriptor()
        .ok_or_else(|| Error::invalid("mapped media missing descriptor"))?;
    Ok(Some(fd))
}

/// Validates descriptor cardinality for a single optional payload and returns the raw `OwnedFd`
/// without mapping it into the receiver's virtual address space.
pub(crate) fn extract_optional_fd(
    bytes: u64,
    descriptors: Vec<OwnedFd>,
) -> Result<Option<OwnedFd>> {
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
    Ok(Some(fd))
}

pub(crate) fn map_optional_payload(
    bytes: u64,
    descriptors: Vec<OwnedFd>,
) -> Result<Option<MappedMedia>> {
    let Some(fd) = extract_optional_fd(bytes, descriptors)? else {
        return Ok(None);
    };
    let mapped = MappedMedia::map(fd, bytes)
        .map_err(|error| Error::invalid(format!("mapping media memfd: {error}")))?;
    Ok(Some(mapped))
}

pub(crate) fn ensure_no_descriptors(descriptors: &[OwnedFd]) -> Result<()> {
    if !descriptors.is_empty() {
        return Err(Error::invalid(format!(
            "unexpected {} descriptor(s) attached to control-only media request",
            descriptors.len()
        )));
    }
    Ok(())
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn error_response(error: Error) -> Response {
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

pub(crate) fn response_error(kind: ErrorKind, message: String) -> Error {
    match kind {
        ErrorKind::Invalid => Error::Invalid(message),
        ErrorKind::Codec => Error::Codec(message),
        ErrorKind::MissingCodec => Error::MissingCodec(message),
    }
}
