//! Wire protocol envelopes (`Request`/`Response`) and `memfd` descriptor helpers for
//! `hlse-media` subprocess IPC.

use std::fs::File;
use std::io::{self, Write as _};
use std::os::fd::{BorrowedFd, OwnedFd};
use std::time::Duration;

use proto::MappedMedia;
use proto::media::ArtifactMedia as _;
use serde::{Deserialize, Serialize};
use service::Message;

use crate::types::{ContainerFormat, DecodedTrack};
use crate::{Error, Result};

/// Command-line option naming the inherited Unix socketpair descriptor.
pub const CHANNEL_OPTION: &str = "--channel";

/// Command-line option naming the inherited lifeline pipe read-end descriptor.
pub const LIFELINE_OPTION: &str = proto::LIFELINE_OPTION;

/// Command-line option forwarding the per-call CPU limit in seconds (`ChildLimits::cpu_limit`).
pub(super) const CPU_LIMIT_OPTION: &str = "--cpu-limit-secs";

/// Command-line option forwarding the per-call wall-clock deadline in milliseconds
/// (`ChildLimits::call_deadline`).
pub(super) const CALL_DEADLINE_OPTION: &str = "--call-deadline-ms";

/// Command-line option forwarding the maximum output buffer size in bytes (`ChildLimits::output_bytes`).
pub(super) const OUTPUT_BYTES_OPTION: &str = "--output-bytes";

/// Command-line option forwarding FFmpeg thread concurrency (`ChildLimits::decoder_threads`).
pub(super) const DECODER_THREADS_OPTION: &str = "--decoder-threads";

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
/// `SCM_RIGHTS` in declaration order. Zero-length inputs attach no descriptor.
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
        samples: usize,
        rate: u32,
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
