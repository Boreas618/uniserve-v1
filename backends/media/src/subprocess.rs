//! Typed subprocess IPC protocol for running FFmpeg codecs, container probing, audio and video
//! condition reading, and MP4 muxing inside a long-lived `hlse-media` child process. Images
//! decode in the calling process ([`crate::read::read_image`]) and never cross this boundary.
//!
//! Control envelopes ([`Request`] and [`Response`]) travel as MessagePack frames over a dedicated
//! Unix `socketpair` ([`service::Connection`]). Bulk media payloads (containers, RGB24
//! video frames, PCM audio, encoded units, and finalized MP4 artifacts) cross zero-copy as sealed
//! anonymous memory files (`memfd`, [`proto::MappedMedia`]) attached via `SCM_RIGHTS`.
//!
//! The child process is supervised by a Linux `pidfd`, a lifeline pipe (`--lifeline`), and an
//! exit-reason memory file (`service::exit_reason`), matching the workspace's supervision model.
//! [`SupervisedClient`] lazily spawns `hlse-media` on first FFmpeg call and spawns a fresh one
//! for the next call once a child exited.
//!
//! The parent bounds every call and the child's resources ([`crate::limits`]): a call that is not
//! answered by its deadline ([`crate::limits::CALL_DEADLINE`], or a probe's own timeout, plus
//! [`crate::limits::CALL_GRACE`])
//! ends the child, killed and reaped, before the call reports its failure; the child runs within
//! an address-space limit and a per-call CPU-time limit; and a request whose call failed in
//! transport (the child crashed, or was ended) is reported failed and never sent again.

mod client;
mod protocol;

#[cfg(not(feature = "ffmpeg"))]
pub use self::client::configure_shared_limits;
#[cfg(all(test, feature = "ffmpeg"))]
pub(crate) use self::client::expect_media;
#[cfg(not(feature = "ffmpeg"))]
pub(crate) use self::client::shared_client;
pub use self::client::{Client, SupervisedClient};
pub use self::protocol::{CHANNEL_OPTION, ErrorKind, LIFELINE_OPTION, Request, Response};
#[cfg(feature = "ffmpeg")]
pub(crate) use self::protocol::{
    ensure_no_descriptors, error_response, extract_optional_fd, map_optional_payload,
    seal_from_writer, seal_to_memfd,
};
