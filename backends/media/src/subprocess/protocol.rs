//! Wire protocol envelopes (`Request`/`Response`), `memfd` descriptor helpers, and child
//! lifeline/descriptor utilities for `evoserve-media` subprocess IPC.

use std::io::{self, Write as _};
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd, RawFd};
use std::time::Duration;

use proto::MappedMedia;
use serde::{Deserialize, Serialize};
use service::Message;

use crate::limits::CALL_DEADLINE;
use crate::types::{Container, DecodedTrack};
use crate::{Error, Result};

/// Command-line option naming the inherited Unix socketpair descriptor.
pub const CHANNEL_OPTION: &str = "--channel";

/// Command-line option naming the inherited lifeline pipe read-end descriptor.
pub const LIFELINE_OPTION: &str = proto::LIFELINE_OPTION;

/// Upper bound on one media control frame (metadata only; bulk bytes travel in `memfd`s).
const MAX_MESSAGE_BYTES: usize = 16 << 20;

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
    Container(Container),
    AudioTrack(DecodedTrack),
    Media { bytes: u64 },
    Error { kind: ErrorKind, message: String },
}

impl Request {
    /// The longest the child works on this request: its own timeout for a container probe, at
    /// most [`CALL_DEADLINE`].
    pub(super) fn deadline(&self) -> Duration {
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
pub(crate) fn seal_to_memfd(bytes: &[u8]) -> Result<OwnedFd> {
    let mut file = proto::shared_memory::anonymous(bytes.len())
        .map_err(|error| Error::io("allocating media memfd", error))?;
    file.write_all(bytes)
        .map_err(|error| Error::io("writing media memfd", error))?;
    proto::shared_memory::seal(&file).map_err(|error| Error::io("sealing media memfd", error))?;
    Ok(file.into())
}

pub(crate) fn map_optional_payload(
    bytes: u64,
    descriptors: Vec<OwnedFd>,
) -> Result<Option<MappedMedia>> {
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
