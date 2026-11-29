//! Parent-side supervised client for the long-lived `evoserve-media` child process.

use std::fs::File;
use std::io;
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
use service::Connection;

use super::protocol::{
    CHANNEL_OPTION, LIFELINE_OPTION, Request, Response, ensure_no_descriptors,
    map_optional_payload, response_error, seal_to_memfd,
};
use crate::limits::{CALL_CPU, CALL_GRACE, CHILD_ADDRESS_SPACE, CHILD_PROCESSES};
use crate::types::{AudioTransform, Container, DecodedTrack, Rgb24Frames, VideoClip};
use crate::{Error, Result};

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

    /// Probes a container's demuxer and streams via `memfd`.
    pub fn probe_container(
        &mut self,
        data: &[u8],
        formats: &[&str],
        timeout: Duration,
    ) -> Result<Container> {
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
    ) -> Result<Container> {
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
    ) -> Result<Container> {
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
    pub fn decoded_track(&mut self, data: &[u8]) -> Result<DecodedTrack> {
        let fd = (!data.is_empty())
            .then(|| seal_to_memfd(data))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        self.decoded_track_raw(data.len() as u64, &borrowed)
    }

    /// Probes the decoded audio extent of an already-mapped [`MappedMedia`] without copying.
    pub fn decoded_track_media(&mut self, media: &MappedMedia) -> Result<DecodedTrack> {
        let fd = media
            .descriptor()
            .ok_or_else(|| Error::invalid("mapped media missing descriptor"))?;
        self.decoded_track_raw(media.bytes().len() as u64, &[fd])
    }

    fn decoded_track_raw(&mut self, bytes: u64, fds: &[BorrowedFd<'_>]) -> Result<DecodedTrack> {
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

    /// Probes a container's demuxer and streams via `memfd`.
    pub fn probe_container(
        &self,
        data: &[u8],
        formats: &[&str],
        timeout: Duration,
    ) -> Result<Container> {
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
    pub fn decoded_track(&self, data: &[u8]) -> Result<DecodedTrack> {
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

fn expect_container(reply: (Response, Vec<OwnedFd>)) -> Result<Container> {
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

fn expect_audio_track(reply: (Response, Vec<OwnedFd>)) -> Result<DecodedTrack> {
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

pub(crate) fn expect_media(reply: (Response, Vec<OwnedFd>)) -> Result<MappedMedia> {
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

    /// A stereo 16-bit PCM WAV of `samples` samples at `rate`: the left channel's first sample
    /// is -16384 and the right's 16384, half of full scale.
    fn stereo_wav(rate: u32, samples: usize) -> Vec<u8> {
        // Two channels of two bytes: four bytes per sample.
        let data_bytes = u32::try_from(samples * 4).unwrap();
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        // The 16-byte PCM format chunk: format 1, channels, rate, byte rate, block alignment
        // and bits per sample.
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for sample in 0..samples {
            let value = ((sample % 64) as i16 - 32) * 512;
            wav.extend_from_slice(&value.to_le_bytes());
            wav.extend_from_slice(&(-value).to_le_bytes());
        }
        wav
    }

    #[test]
    fn request_and_response_roundtrip_over_socketpair_with_memfd() {
        let (client_sock, server_sock) = UnixStream::pair().unwrap();
        let mut server_conn = Connection::new(server_sock).unwrap();
        let mut client_conn = Connection::new(client_sock).unwrap();

        let wav = stereo_wav(44_100, 100);
        let input_fd = seal_to_memfd(&wav).unwrap();
        let req = Request::ReadAudio {
            bytes: wav.len() as u64,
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
        let mapped = map_optional_payload(wav.len() as u64, fds)
            .unwrap()
            .unwrap();
        assert_eq!(mapped.bytes(), wav.as_slice());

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
}
