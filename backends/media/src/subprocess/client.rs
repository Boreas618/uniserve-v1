//! Parent-side supervised client for the long-lived `hlse-media` child process.

use std::fs::File;
use std::io::{self, Read as _, Write as _};
use std::os::fd::{AsFd as _, AsRawFd as _, BorrowedFd, OwnedFd};
use std::os::unix::fs::FileExt as _;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, Command, ExitStatus, Stdio};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use proto::MappedMedia;
use proto::media::ArtifactMedia as _;
use service::{Connection, ParentDeathPipe};

use super::protocol::{
    CALL_DEADLINE_OPTION, CHANNEL_OPTION, CPU_LIMIT_OPTION, DECODER_THREADS_OPTION,
    LIFELINE_OPTION, OUTPUT_BYTES_OPTION, Request, Response, ensure_no_descriptors,
    map_optional_payload, optional_fd, response_error, seal_from_writer, seal_to_memfd,
};
use crate::limits::{ChildLimits, STREAM_CHUNK_BYTES};
use crate::types::{AudioTransform, ContainerFormat, DecodedTrack, Rgb24Frames, VideoClip};
use crate::{Error, Result};

/// Transport-layer call outcome separating channel/process failures (`Err`) from valid domain
/// responses (`Ok(Result<T>)`).
pub(crate) type TransportOutcome<T> = std::result::Result<Result<T>, Error>;

fn flatten_transport<T>(outcome: TransportOutcome<T>) -> Result<T> {
    match outcome {
        Ok(domain) => domain,
        Err(transport) => Err(transport),
    }
}

/// Maximum number of trailing bytes kept from `hlse-media`'s stderr for transport failure
/// diagnostics (such as dynamic-linker missing-library errors before `main()` runs).
const STDERR_TAIL_BYTES: usize = 4096;

/// Bounded window [`Client::transport_error`] waits for a child whose channel broke or closed to
/// finish exiting so `ExitStatus`, `exit_reason`, and trailing stderr are all captured.
const TRANSPORT_EXIT_WAIT: Duration = Duration::from_millis(250);

/// Background forwarder for one `hlse-media` child's piped stderr.
///
/// Forwards every byte written by the child to this process's stderr (preserving live logs) while
/// retaining the last [`STDERR_TAIL_BYTES`] bytes in memory so [`Client::transport_error`] surfaces
/// pre-`main()` linker or startup failures that never reach `service::exit_reason`.
struct StderrCapture {
    tail: Arc<Mutex<Vec<u8>>>,
    reader: Option<JoinHandle<()>>,
}

impl StderrCapture {
    fn spawn(mut pipe: ChildStderr) -> io::Result<Self> {
        let tail = Arc::new(Mutex::new(Vec::new()));
        let shared = Arc::clone(&tail);
        let reader = std::thread::Builder::new()
            .name("media-stderr".to_owned())
            .spawn(move || {
                let mut chunk = [0_u8; 1024];
                let mut parent = io::stderr();
                loop {
                    match pipe.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => {
                            let bytes = &chunk[..n];
                            let _ = parent.write_all(bytes);
                            let _ = parent.flush();
                            let mut guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
                            guard.extend_from_slice(bytes);
                            if guard.len() > STDERR_TAIL_BYTES {
                                let excess = guard.len() - STDERR_TAIL_BYTES;
                                guard.drain(..excess);
                            }
                        }
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
            })?;
        Ok(Self {
            tail,
            reader: Some(reader),
        })
    }

    /// Joins the reader thread once the child has exited (closing the pipe's write end) and
    /// returns the trimmed trailing stderr text.
    fn finish(&mut self) -> String {
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
        self.snapshot()
    }

    /// Returns the trimmed trailing stderr bytes captured so far without waiting for EOF.
    fn snapshot(&self) -> String {
        let guard = self.tail.lock().unwrap_or_else(PoisonError::into_inner);
        String::from_utf8_lossy(&guard).trim().to_owned()
    }
}

/// Owns a newly spawned child process during setup and kills and reaps it on drop unless
/// ownership transfers into [`Client`] via [`PendingChild::into_child`].
struct PendingChild(Option<Child>);

impl PendingChild {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    #[cfg(target_os = "linux")]
    fn id(&self) -> u32 {
        self.0.as_ref().map_or(0, Child::id)
    }

    fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.0.as_mut().and_then(|child| child.stderr.take())
    }

    fn into_child(mut self) -> Result<Child> {
        self.0
            .take()
            .ok_or_else(|| Error::Codec("pending media child was already taken".to_owned()))
    }
}

impl Drop for PendingChild {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            // The child never finished setup: end and reap it rather than leave a zombie.
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Reusable handle to a long-lived, supervised `hlse-media` child process speaking typed
/// MessagePack frames over a Unix socketpair with `SCM_RIGHTS` sealed `memfd` payloads.
pub struct Client {
    child: Child,
    #[cfg(target_os = "linux")]
    pidfd: OwnedFd,
    connection: Connection,
    lifeline: Option<OwnedFd>,
    reason: OwnedFd,
    stderr: Option<StderrCapture>,
    limits: ChildLimits,
}

impl Client {
    /// Spawns `executable` (`hlse-media`) using the default [`ChildLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Codec`] if the socketpair, lifeline, exit-reason file, `pidfd`, or child
    /// process cannot be created.
    pub fn spawn(executable: &Path) -> Result<Self> {
        Self::spawn_with_limits(executable, ChildLimits::default())
    }

    /// Spawns `executable` (`hlse-media`) with a Unix socketpair, Linux `pidfd`, lifeline
    /// pipe, and `service::exit_reason` memory file, bounded by `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Codec`] if the socketpair, lifeline, exit-reason file, `pidfd`, or child
    /// process cannot be created.
    pub fn spawn_with_limits(executable: &Path, limits: ChildLimits) -> Result<Self> {
        let (ours, theirs) = UnixStream::pair()
            .map_err(|error| Error::Codec(format!("creating media socketpair: {error}")))?;
        let lifeline = ParentDeathPipe::new()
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
            .arg(CPU_LIMIT_OPTION)
            .arg(limits.cpu_limit().as_secs().to_string())
            .arg(CALL_DEADLINE_OPTION)
            .arg(limits.call_deadline.as_millis().to_string())
            .arg(OUTPUT_BYTES_OPTION)
            .arg(limits.output_bytes.to_string())
            .arg(DECODER_THREADS_OPTION)
            .arg(limits.effective_threads().to_string())
            .args(service::logging::arguments())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        service::exit_reason::inherit(&mut command, &reason);
        let rlimits = child_limits(&limits)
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
                for (resource, limit) in &rlimits {
                    if libc::setrlimit(*resource, limit) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }

        let mut child = PendingChild::new(command.spawn().map_err(|error| {
            Error::Codec(format!("spawning {}: {error}", executable.display()))
        })?);
        drop(theirs);
        drop(lifeline.read);

        #[cfg(target_os = "linux")]
        let pidfd = service::pidfd_open(child.id())
            .map_err(|error| Error::Codec(format!("opening media pidfd: {error}")))?;

        let connection = Connection::new(ours)
            .map_err(|error| Error::Codec(format!("wrapping media connection: {error}")))?;
        let stderr = child
            .take_stderr()
            .map(StderrCapture::spawn)
            .transpose()
            .map_err(|error| Error::Codec(format!("starting media stderr reader: {error}")))?;
        Ok(Self {
            child: child.into_child()?,
            #[cfg(target_os = "linux")]
            pidfd,
            connection,
            lifeline: Some(lifeline.write),
            reason,
            stderr,
            limits,
        })
    }

    /// Spawns the installed media component with default [`ChildLimits`].
    ///
    /// # Errors
    ///
    /// [`Error::Missing`] when the media component is not installed there, and otherwise as
    /// [`Client::spawn`].
    pub fn spawn_installed() -> Result<Self> {
        Self::spawn_installed_with_limits(ChildLimits::default())
    }

    /// Spawns the installed media component, found by `service::program::MEDIA`, bounded by
    /// `limits`.
    ///
    /// # Errors
    ///
    /// [`Error::Missing`] when the media component is not installed there, and otherwise as
    /// [`Client::spawn_with_limits`].
    pub fn spawn_installed_with_limits(limits: ChildLimits) -> Result<Self> {
        let executable = service::program::MEDIA.locate().map_err(Error::Missing)?;
        Self::spawn_with_limits(&executable, limits)
    }

    /// Process ID of the running `hlse-media` child.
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
        if service::pidfd_exited(self.pidfd.as_fd()) {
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
    /// Returns [`Error::Codec`] on IPC failure, unexpected EOF, or missed deadline; in every
    /// transport failure the child is killed and reaped so subsequent calls can never observe
    /// desynchronized frames.
    pub fn call(
        &mut self,
        request: &Request,
        descriptors: &[BorrowedFd<'_>],
    ) -> Result<(Response, Vec<OwnedFd>)> {
        self.call_transport(request, descriptors)
    }

    /// Low-level transport call that returns `Err` strictly on socket/channel failure or a missed
    /// deadline (never on domain-level [`Response::Error`]). Any transport failure ends and reaps
    /// the child so frame boundaries can never desynchronize.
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
            let detail = self.transport_error("sending request", error);
            self.end();
            return Err(detail);
        }
        let deadline = request.deadline(self.limits.call_deadline) + self.limits.call_grace;
        let started = Instant::now();
        match self.connection.recv_with::<Response>(deadline) {
            Ok(Some(reply)) => Ok(reply),
            Ok(None) => {
                self.end();
                Err(Error::Codec(format!(
                    "hlse-media did not answer within {:?}; it was ended",
                    started.elapsed()
                )))
            }
            Err(error) => {
                let detail = self.transport_error("receiving response", error);
                self.end();
                Err(detail)
            }
        }
    }

    /// Kills the child and reaps it: its exit is what proves its call ended.
    fn end(&mut self) {
        self.connection.shutdown();
        self.lifeline.take();
        if matches!(self.child.try_wait(), Ok(None) | Err(_)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        if let Some(mut capture) = self.stderr.take() {
            let _ = capture.finish();
        }
    }

    /// Helper for calls carrying one optional sealed payload slice.
    fn call_with_bytes<T>(
        &mut self,
        data: &[u8],
        build: impl FnOnce(u64) -> Request,
        decode: impl FnOnce((Response, Vec<OwnedFd>)) -> Result<T>,
    ) -> TransportOutcome<T> {
        let fd = match (!data.is_empty()).then(|| seal_to_memfd(data)).transpose() {
            Ok(fd) => fd,
            Err(error) => return Ok(Err(error)),
        };
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let request = build(data.len() as u64);
        self.call_transport(&request, &borrowed).map(decode)
    }

    pub(crate) fn ping_transport(&mut self) -> TransportOutcome<()> {
        self.call_transport(&Request::Ping, &[]).map(expect_pong)
    }

    pub(crate) fn require_codecs_transport(&mut self) -> TransportOutcome<()> {
        self.call_transport(&Request::RequireCodecs, &[])
            .map(expect_ok)
    }

    pub(crate) fn probe_container_transport(
        &mut self,
        data: &[u8],
        formats: &[&str],
        timeout: Duration,
    ) -> TransportOutcome<ContainerFormat> {
        let timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        self.call_with_bytes(
            data,
            |bytes| Request::ProbeContainer {
                bytes,
                formats: formats.iter().map(|&format| format.to_owned()).collect(),
                timeout_ms,
            },
            expect_container,
        )
    }

    pub(crate) fn decoded_track_transport(
        &mut self,
        data: &[u8],
    ) -> TransportOutcome<DecodedTrack> {
        self.call_with_bytes(
            data,
            |bytes| Request::DecodedTrack { bytes },
            expect_audio_track,
        )
    }

    pub(crate) fn encode_video_unit_transport(
        &mut self,
        frames: Rgb24Frames<'_>,
        frame_rate: u32,
    ) -> TransportOutcome<MappedMedia> {
        self.call_with_bytes(
            frames.pixels,
            |bytes| Request::EncodeVideoUnit {
                bytes,
                width: frames.width,
                height: frames.height,
                frame_rate,
            },
            expect_media,
        )
    }

    pub(crate) fn encode_audio_track_transport(
        &mut self,
        pcm: &[i16],
        samples: usize,
        rate: u32,
    ) -> TransportOutcome<MappedMedia> {
        let (bytes, fd) = match seal_i16_memfd(pcm, self.limits.output_bytes) {
            Ok(pair) => pair,
            Err(error) => return Ok(Err(error)),
        };
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let request = Request::EncodeAudioTrack {
            bytes,
            samples,
            rate,
        };
        self.call_transport(&request, &borrowed).map(expect_media)
    }

    pub(crate) fn open_container_transport(
        &mut self,
        id: u64,
        first_unit: &[u8],
        frame_rate: u32,
        audio_rate: u32,
    ) -> TransportOutcome<()> {
        self.call_with_bytes(
            first_unit,
            |first_unit_bytes| Request::OpenContainer {
                id,
                first_unit_bytes,
                frame_rate,
                audio_rate,
            },
            expect_ok,
        )
    }

    pub(crate) fn append_container_transport(
        &mut self,
        id: u64,
        unit: &[u8],
        offset: i64,
    ) -> TransportOutcome<i64> {
        self.call_with_bytes(
            unit,
            |unit_bytes| Request::AppendContainer {
                id,
                unit_bytes,
                offset,
            },
            expect_offset,
        )
    }

    pub(crate) fn finish_container_transport(
        &mut self,
        id: u64,
        audio: &[u8],
    ) -> TransportOutcome<MappedMedia> {
        self.call_with_bytes(
            audio,
            |audio_bytes| Request::FinishContainer { id, audio_bytes },
            expect_media,
        )
    }

    pub(crate) fn close_container_transport(&mut self, id: u64) -> TransportOutcome<()> {
        self.call_transport(&Request::CloseContainer { id }, &[])
            .map(expect_ok)
    }

    pub(crate) fn read_audio_transport(
        &mut self,
        data: &[u8],
        transform: AudioTransform,
    ) -> TransportOutcome<MappedMedia> {
        self.call_with_bytes(
            data,
            |bytes| Request::ReadAudio {
                bytes,
                native_rate: transform.native_rate,
                start: transform.start,
                source_samples: transform.source_samples,
                samples: transform.samples,
                rate: transform.rate,
            },
            expect_media,
        )
    }

    pub(crate) fn read_video_transport(
        &mut self,
        media: &MappedMedia,
        clip: VideoClip,
    ) -> TransportOutcome<MappedMedia> {
        let fd = match optional_fd(media) {
            Ok(fd) => fd,
            Err(error) => return Ok(Err(error)),
        };
        let borrowed: Vec<BorrowedFd<'_>> = fd.into_iter().collect();
        let request = Request::ReadVideo {
            bytes: media.bytes().len() as u64,
            frame_rate: clip.frame_rate,
            resolution: clip.resolution,
            frames: clip.frames,
            vae_frames: clip.vae_frames,
            start_frame: clip.start_frame,
        };
        self.call_transport(&request, &borrowed).map(expect_media)
    }

    pub(crate) fn read_video_file_transport(
        &mut self,
        file: &File,
        clip: VideoClip,
    ) -> TransportOutcome<MappedMedia> {
        let (bytes, owned_memfd) = match prepare_video_file(file, self.limits.output_bytes) {
            Ok(pair) => pair,
            Err(error) => return Ok(Err(error)),
        };
        let borrowed: Vec<BorrowedFd<'_>> = match &owned_memfd {
            Some(fd) => vec![fd.as_fd()],
            None if bytes > 0 => vec![file.as_fd()],
            None => Vec::new(),
        };
        let request = Request::ReadVideo {
            bytes,
            frame_rate: clip.frame_rate,
            resolution: clip.resolution,
            frames: clip.frames,
            vae_frames: clip.vae_frames,
            start_frame: clip.start_frame,
        };
        self.call_transport(&request, &borrowed).map(expect_media)
    }

    /// Health-check ping verifying the child process is responsive.
    pub fn ping(&mut self) -> Result<()> {
        flatten_transport(self.ping_transport())
    }

    /// Verifies that the child's FFmpeg runtime provides the serving encoders.
    pub fn require_codecs(&mut self) -> Result<()> {
        flatten_transport(self.require_codecs_transport())
    }

    /// Probes a container's demuxer and streams via `memfd`.
    pub fn probe_container(
        &mut self,
        data: &[u8],
        formats: &[&str],
        timeout: Duration,
    ) -> Result<ContainerFormat> {
        flatten_transport(self.probe_container_transport(data, formats, timeout))
    }

    /// Probes the decoded extent of an audio container via `memfd`.
    pub fn decoded_track(&mut self, data: &[u8]) -> Result<DecodedTrack> {
        flatten_transport(self.decoded_track_transport(data))
    }

    /// Encodes one RGB24 video unit via `memfd`, returning the encoded H.264 MP4 unit as a sealed
    /// [`MappedMedia`].
    pub fn encode_video_unit(
        &mut self,
        frames: Rgb24Frames<'_>,
        frame_rate: u32,
    ) -> Result<MappedMedia> {
        flatten_transport(self.encode_video_unit_transport(frames, frame_rate))
    }

    /// Encodes interleaved stereo int16 PCM via `memfd`, returning the AAC MP4 track as a sealed
    /// [`MappedMedia`].
    pub fn encode_audio_track(
        &mut self,
        pcm: &[i16],
        samples: usize,
        rate: u32,
    ) -> Result<MappedMedia> {
        flatten_transport(self.encode_audio_track_transport(pcm, samples, rate))
    }

    /// Opens a standalone low-level MP4 [`crate::mux::Mp4Muxer`] session inside the child.
    pub fn open_container(
        &mut self,
        id: u64,
        first_unit: &[u8],
        frame_rate: u32,
        audio_rate: u32,
    ) -> Result<()> {
        flatten_transport(self.open_container_transport(id, first_unit, frame_rate, audio_rate))
    }

    /// Appends one encoded unit to standalone container `id` at `offset`, returning the next offset.
    pub fn append_container(&mut self, id: u64, unit: &[u8], offset: i64) -> Result<i64> {
        flatten_transport(self.append_container_transport(id, unit, offset))
    }

    /// Finalizes standalone container `id` with `audio`, returning the completed MP4 in a `memfd`.
    pub fn finish_container(&mut self, id: u64, audio: &[u8]) -> Result<MappedMedia> {
        flatten_transport(self.finish_container_transport(id, audio))
    }

    /// Discards standalone container `id` without finalizing.
    pub fn close_container(&mut self, id: u64) -> Result<()> {
        flatten_transport(self.close_container_transport(id))
    }

    /// Decodes, trims, and resamples a condition audio track via `memfd`, returning little-endian
    /// interleaved stereo `f32` samples in a sealed [`MappedMedia`].
    pub fn read_audio(&mut self, data: &[u8], transform: AudioTransform) -> Result<MappedMedia> {
        flatten_transport(self.read_audio_transport(data, transform))
    }

    /// Decodes a reference video clip from a [`MappedMedia`] descriptor without copying the
    /// container, returning packed RGB24 frames in a sealed [`MappedMedia`].
    pub fn read_video(&mut self, media: &MappedMedia, clip: VideoClip) -> Result<MappedMedia> {
        flatten_transport(self.read_video_transport(media, clip))
    }

    /// Decodes a reference video clip from a seekable [`File`] without moving its offset.
    pub fn read_video_file(&mut self, file: &File, clip: VideoClip) -> Result<MappedMedia> {
        flatten_transport(self.read_video_file_transport(file, clip))
    }

    /// Gracefully closes the channel and waits up to [`CALL_GRACE`] for `hlse-media` to exit
    /// cleanly, killing and reaping it if it does not exit within the grace window.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Codec`] if waiting on the child fails.
    pub fn close(mut self) -> Result<ExitStatus> {
        self.connection.shutdown();
        let exited = self.wait_for_exit(self.limits.call_grace);
        if !exited {
            let _ = self.child.kill();
        }
        let status = self
            .child
            .wait()
            .map_err(|error| Error::Codec(format!("waiting for media child: {error}")))?;
        self.lifeline.take();
        if let Some(mut capture) = self.stderr.take() {
            let _ = capture.finish();
        }
        Ok(status)
    }

    fn wait_for_exit(&mut self, timeout: Duration) -> bool {
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            return true;
        }
        #[cfg(target_os = "linux")]
        {
            let deadline = Instant::now() + timeout;
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return matches!(self.child.try_wait(), Ok(Some(_)));
                }
                let ts = libc::timespec {
                    tv_sec: libc::time_t::try_from(remaining.as_secs())
                        .unwrap_or(libc::time_t::MAX),
                    tv_nsec: From::from(remaining.subsec_nanos()),
                };
                let mut fds = libc::pollfd {
                    fd: self.pidfd.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                };
                // SAFETY: `fds` and `ts` are valid initialized structs for the duration of `ppoll`.
                let rc = unsafe { libc::ppoll(&mut fds, 1, &ts, std::ptr::null()) };
                if rc > 0 {
                    return (fds.revents & libc::POLLIN) != 0;
                }
                if rc == 0 {
                    return matches!(self.child.try_wait(), Ok(Some(_)));
                }
                if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                    return false;
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            // Poll the parent's write end of the lifeline pipe with `events = 0`: the kernel
            // reports `POLLERR` only once the child's read end closes at process exit, avoiding
            // unread-byte `POLLIN` or hung-up socket `POLLHUP` spin loops.
            let Some(lifeline) = self.lifeline.as_ref() else {
                return matches!(self.child.try_wait(), Ok(Some(_)));
            };
            let deadline = Instant::now() + timeout;
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return matches!(self.child.try_wait(), Ok(Some(_)));
                }
                // Round sub-millisecond remainders up to 1 ms so `poll(2)` never degenerates into
                // a zero-timeout spin loop during the final millisecond.
                let timeout_ms = i32::try_from(remaining.as_nanos().div_ceil(1_000_000).max(1))
                    .unwrap_or(i32::MAX);
                let mut fds = libc::pollfd {
                    fd: lifeline.as_raw_fd(),
                    events: 0,
                    revents: 0,
                };
                // SAFETY: `fds` points to one initialized `pollfd` referencing our open lifeline.
                let rc = unsafe { libc::poll(&mut fds, 1, timeout_ms) };
                if rc > 0 {
                    // Never re-poll a hung-up/broken pipe descriptor.
                    return matches!(self.child.try_wait(), Ok(Some(_)));
                }
                if rc == 0 {
                    return matches!(self.child.try_wait(), Ok(Some(_)));
                }
                if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                    return false;
                }
            }
        }
    }

    fn transport_error(&mut self, action: &str, error: io::Error) -> Error {
        self.connection.shutdown();
        let status = match self.child.try_wait() {
            Ok(Some(status)) => Some(status),
            Ok(None) => {
                // The channel just failed; wait briefly for a dying child (such as `ld.so`
                // aborting with exit 127 before `main()`) so its status and stderr flush.
                let _ = self.wait_for_exit(TRANSPORT_EXIT_WAIT);
                self.child.try_wait().ok().flatten()
            }
            Err(_) => None,
        };
        let reason = self.exit_reason();
        let stderr = match (&mut self.stderr, status.is_some()) {
            (Some(capture), true) => capture.finish(),
            (Some(capture), false) => capture.snapshot(),
            (None, _) => String::new(),
        };
        let mut detail = format!("{action} on media channel: {error}");
        if let Some(status) = status {
            detail.push_str(&format!(" (child exited with {status})"));
        }
        if !reason.is_empty() {
            detail.push_str(&format!(": {reason}"));
        }
        if !stderr.is_empty() && !reason.contains(&stderr) {
            detail.push_str(&format!("; stderr: {stderr}"));
        }
        Error::Codec(detail)
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.end();
    }
}

/// Thread-safe, lazily spawned supervisor of the resident `hlse-media` children.
///
/// No child is spawned until the first FFmpeg-backed operation is invoked, so pure-text processes
/// incur zero process overhead. Stateless calls (probes, decodes, reads, encodes) each take a
/// child of their own from a pool of at most [`ChildLimits::pool_capacity`] children, spawning one when none
/// is idle, and run without holding any lock the supervisor's other calls need: a call that does
/// not end holds only its own child, until its deadline ([`Client::call`]) ends that child.
///
/// Stateful MP4 container sessions ([`crate::mux::Mp4Muxer`]) each take a dedicated child handle
/// rather than sharing a single global session process, eliminating cross-request head-of-line
/// blocking and crash contagion.
///
/// A call whose child crashed or was ended at its deadline (detected via `pidfd`, socket EOF or
/// the deadline) is reported failed and is not sent again: media that crashes the child would
/// crash the next one too. The supervisor drops the dead handle and spawns a fresh child for a
/// later call.
#[derive(Default)]
pub struct SupervisedClient {
    executable: Option<PathBuf>,
    limits: ChildLimits,
    /// Bounded `rayon` thread pool lazily built with `limits.effective_threads()` for host
    /// LANCZOS image resampling, keeping host resample threads inside the client's thread budget
    /// and releasing them cleanly when the client drops.
    resample_pool: OnceLock<Option<rayon::ThreadPool>>,
    /// The children serving stateless calls.
    pool: Mutex<Pool>,
    /// Signalled whenever a pooled call ends, so a call waiting for a child can take one.
    returned: Condvar,
}

/// The children of [`SupervisedClient`] serving stateless calls: the idle ones, and how many
/// calls hold one (or are spawning one). `idle.len() + busy` never exceeds [`ChildLimits::pool_capacity`].
#[derive(Default)]
struct Pool {
    idle: Vec<Client>,
    busy: usize,
}

/// RAII lease of one pool slot (`Pool.busy` increment). Guarantees that even if a call panics,
/// `busy` is decremented and a waiter is woken rather than permanently deadlocking the pool.
struct CheckoutGuard<'a> {
    supervisor: &'a SupervisedClient,
    client: Option<Client>,
    healthy: bool,
}

impl<'a> CheckoutGuard<'a> {
    fn new(supervisor: &'a SupervisedClient, client: Option<Client>) -> Self {
        Self {
            supervisor,
            client,
            healthy: false,
        }
    }

    fn set_client(&mut self, client: Client) {
        self.client = Some(client);
    }

    fn client_mut(&mut self) -> Option<&mut Client> {
        self.client.as_mut()
    }

    fn mark_healthy(&mut self) {
        self.healthy = true;
    }

    fn discard(&mut self) -> Option<Client> {
        self.healthy = false;
        self.client.take()
    }
}

impl Drop for CheckoutGuard<'_> {
    fn drop(&mut self) {
        let returned_client = if self.healthy {
            self.client.take()
        } else {
            // Drop an unhealthy/panicked child outside the pool mutex so reaping never blocks
            // other threads checking in or out.
            drop(self.client.take());
            None
        };
        let mut pool = self
            .supervisor
            .pool
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        pool.busy = pool.busy.saturating_sub(1);
        if let Some(client) = returned_client {
            pool.idle.push(client);
        }
        drop(pool);
        self.supervisor.returned.notify_one();
    }
}

impl SupervisedClient {
    /// Creates a lazy supervisor of the installed media component ([`Client::spawn_installed`]),
    /// located each time it spawns a child: a call while the component is not installed fails
    /// with [`Error::Missing`], and a later call finds it once it is installed.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a lazy supervisor targeting an explicit `hlse-media` executable path.
    pub fn with_executable(executable: impl Into<PathBuf>) -> Self {
        Self {
            executable: Some(executable.into()),
            ..Self::default()
        }
    }

    /// Configures custom [`ChildLimits`] applied to host resampling and to children spawned by
    /// this supervisor.
    #[must_use]
    pub fn with_limits(mut self, limits: ChildLimits) -> Self {
        self.limits = limits;
        self.resample_pool = OnceLock::new();
        self
    }

    /// Returns the [`ChildLimits`] configured on this client.
    pub const fn limits(&self) -> ChildLimits {
        self.limits
    }

    /// Lazily builds the bounded `rayon` pool for host image resampling when
    /// `limits.effective_threads() > 1`.
    fn resample_pool(&self) -> Option<&rayon::ThreadPool> {
        self.resample_pool
            .get_or_init(|| {
                let threads = self.limits.effective_threads();
                if threads <= 1 {
                    return None;
                }
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .thread_name(|index| format!("hlse-media-resample-{index}"))
                    .build()
                    .ok()
            })
            .as_ref()
    }

    /// Returns the PID of a live idle `hlse-media` child, if one has been spawned. A pooled child
    /// a call currently holds is not reported.
    pub fn pid(&self) -> Option<u32> {
        let mut pool = self.pool.lock().unwrap_or_else(|error| error.into_inner());
        pool.idle
            .iter_mut()
            .find_map(|client| client.is_alive().then(|| client.pid()))
    }

    fn spawn_child(&self) -> Result<Client> {
        match &self.executable {
            Some(path) => Client::spawn_with_limits(path, self.limits),
            None => Client::spawn_installed_with_limits(self.limits),
        }
    }

    /// Takes a live idle child from the pool, or spawns a dedicated one for a stateful container
    /// muxer without blocking on or starving the stateless pool.
    #[cfg(not(feature = "ffmpeg"))]
    pub(crate) fn take_container_client(&self) -> Result<Client> {
        let mut pool = self.pool.lock().unwrap_or_else(|error| error.into_inner());
        while let Some(mut client) = pool.idle.pop() {
            if client.is_alive() {
                return Ok(client);
            }
            let pid = client.pid();
            let reason = client.exit_reason();
            tracing::warn!(pid, %reason, "hlse-media exited; spawning a fresh child");
        }
        drop(pool);
        self.spawn_child()
    }

    /// Returns a healthy container child to the idle pool if below [`ChildLimits::pool_capacity`], or drops
    /// it cleanly otherwise.
    #[cfg(not(feature = "ffmpeg"))]
    pub(crate) fn return_container_client(&self, mut client: Client) {
        if !client.is_alive() {
            return;
        }
        let mut pool = self.pool.lock().unwrap_or_else(|error| error.into_inner());
        if pool.idle.len() + pool.busy < self.limits.pool_capacity() {
            pool.idle.push(client);
            drop(pool);
            self.returned.notify_one();
        } else {
            drop(pool);
            drop(client);
        }
    }

    /// Takes a live idle child from the pool, spawns one when none is idle and the pool has
    /// room, and otherwise waits until a pooled call ends. Each pooled call is bounded by its
    /// deadline, so the wait is too.
    fn checkout(&self) -> Result<CheckoutGuard<'_>> {
        let mut pool = self.pool.lock().unwrap_or_else(|error| error.into_inner());
        loop {
            while let Some(mut client) = pool.idle.pop() {
                if client.is_alive() {
                    pool.busy += 1;
                    return Ok(CheckoutGuard::new(self, Some(client)));
                }
                let pid = client.pid();
                let reason = client.exit_reason();
                tracing::warn!(pid, %reason, "hlse-media exited; spawning a fresh child");
            }
            if pool.busy < self.limits.pool_capacity() {
                pool.busy += 1;
                drop(pool);
                let mut guard = CheckoutGuard::new(self, None);
                let client = self.spawn_child()?;
                guard.set_client(client);
                return Ok(guard);
            }
            pool = self
                .returned
                .wait(pool)
                .unwrap_or_else(|error| error.into_inner());
        }
    }

    /// Runs one stateless call on a pooled child. A call that fails in transport ends its child
    /// (already killed and reaped inside [`Client::call_transport`]); the call itself is not
    /// repeated.
    fn run<T>(&self, call: impl FnOnce(&mut Client) -> TransportOutcome<T>) -> Result<T> {
        let mut guard = self.checkout()?;
        let Some(client) = guard.client_mut() else {
            return Err(Error::Codec(
                "media subprocess handle unavailable".to_owned(),
            ));
        };
        match call(client) {
            Ok(domain_result) => {
                guard.mark_healthy();
                domain_result
            }
            Err(transport_err) => {
                if let Some(dead) = guard.discard() {
                    let pid = dead.pid();
                    let reason = dead.exit_reason();
                    tracing::warn!(
                        pid,
                        %reason,
                        error = %transport_err,
                        "hlse-media call failed; a later call spawns a fresh child"
                    );
                    drop(dead);
                }
                Err(transport_err)
            }
        }
    }

    /// Health-check ping verifying the supervised child is alive (spawning one if needed).
    pub fn ping(&self) -> Result<()> {
        self.run(Client::ping_transport)
    }

    /// Verifies that `hlse-media`'s FFmpeg runtime provides the serving encoders.
    pub fn require_codecs(&self) -> Result<()> {
        self.run(Client::require_codecs_transport)
    }

    /// Probes a container's demuxer and streams via `memfd`.
    pub fn probe_container(
        &self,
        data: &[u8],
        formats: &[&str],
        timeout: Duration,
    ) -> Result<ContainerFormat> {
        self.run(|client| client.probe_container_transport(data, formats, timeout))
    }

    /// Probes the decoded extent of an audio container via `memfd`.
    pub fn decoded_track(&self, data: &[u8]) -> Result<DecodedTrack> {
        self.run(|client| client.decoded_track_transport(data))
    }

    /// Encodes one RGB24 video unit via `memfd`.
    pub fn encode_video_unit(
        &self,
        frames: Rgb24Frames<'_>,
        frame_rate: u32,
    ) -> Result<MappedMedia> {
        self.run(|client| client.encode_video_unit_transport(frames, frame_rate))
    }

    /// Encodes interleaved stereo int16 PCM via `memfd`.
    pub fn encode_audio_track(
        &self,
        pcm: &[i16],
        samples: usize,
        rate: u32,
    ) -> Result<MappedMedia> {
        self.run(|client| client.encode_audio_track_transport(pcm, samples, rate))
    }

    /// Decodes, trims, and resamples a condition audio track via `memfd`.
    pub fn read_audio(&self, data: &[u8], transform: AudioTransform) -> Result<MappedMedia> {
        self.run(|client| client.read_audio_transport(data, transform))
    }

    /// Decodes a reference video clip from a [`MappedMedia`] descriptor without copying.
    pub fn read_video(&self, media: &MappedMedia, clip: VideoClip) -> Result<MappedMedia> {
        self.run(|client| client.read_video_transport(media, clip))
    }

    /// Decodes a reference video clip from a seekable [`File`] without moving its offset.
    pub fn read_video_file(&self, file: &File, clip: VideoClip) -> Result<MappedMedia> {
        self.run(|client| client.read_video_file_transport(file, clip))
    }

    /// Resizes an RGB24 image with Pillow's LANCZOS filter using this client's configured
    /// [`ChildLimits`] (`output_bytes` and `effective_threads()`).
    pub fn lanczos_resize(
        &self,
        src: &[u8],
        width: u32,
        height: u32,
        out_width: u32,
        out_height: u32,
    ) -> Result<Vec<u8>> {
        crate::resample::lanczos_resize_in_pool(
            src,
            width,
            height,
            out_width,
            out_height,
            &self.limits,
            self.resample_pool(),
        )
    }

    /// Decodes, resizes, and crops a condition image using this client's configured
    /// [`ChildLimits`] (`output_bytes` and `effective_threads()`).
    pub fn read_image(
        &self,
        encoded: &[u8],
        transform: &crate::read::ImageTransform,
        out: &mut [u8],
    ) -> Result<()> {
        crate::read::read_image_in_pool(encoded, transform, out, &self.limits, self.resample_pool())
    }
}

#[cfg(not(feature = "ffmpeg"))]
static SHARED: OnceLock<SupervisedClient> = OnceLock::new();

/// Process-wide lazily spawned resident `hlse-media` client used by default free functions when
/// the crate is built without the `ffmpeg` feature. Callers requiring custom [`ChildLimits`]
/// should construct and hold a [`SupervisedClient`].
#[cfg(not(feature = "ffmpeg"))]
pub(crate) fn shared_client() -> &'static SupervisedClient {
    SHARED.get_or_init(|| SupervisedClient::new().with_limits(ChildLimits::for_host()))
}

/// The resource limits a `hlse-media` child starts with: `limits.address_space` of address
/// space and `limits.cpu_limit()` of CPU time, each within the hard limit this process holds
/// (which an unprivileged child cannot exceed), the CPU limit's hard limit kept so the child can
/// rearm it for each call.
fn child_limits(
    limits: &ChildLimits,
) -> io::Result<[(libc::__rlimit_resource_t, libc::rlimit); 2]> {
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
    let space = limits.address_space.min(address_space);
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
                rlim_cur: limits.cpu_limit().as_secs().min(cpu),
                rlim_max: cpu,
            },
        ),
    ])
}

/// Streams little-endian `i16` PCM samples directly into a sealed `memfd` in fixed-size stack
/// chunks without allocating an intermediate `Vec<u8>`.
fn seal_i16_memfd(pcm: &[i16], max_bytes: usize) -> Result<(u64, Option<OwnedFd>)> {
    if pcm.is_empty() {
        return Ok((0, None));
    }
    let byte_len = pcm
        .len()
        .checked_mul(size_of::<i16>())
        .filter(|&bytes| bytes <= max_bytes)
        .ok_or_else(|| {
            Error::invalid(format!(
                "audio PCM payload exceeds the {max_bytes}-byte limit"
            ))
        })?;
    let fd = seal_from_writer(byte_len, |file| {
        const CHUNK_SAMPLES: usize = STREAM_CHUNK_BYTES / size_of::<i16>();
        let mut scratch = [0_u8; STREAM_CHUNK_BYTES];
        for chunk in pcm.chunks(CHUNK_SAMPLES) {
            for (slot, &sample) in scratch
                .as_chunks_mut::<{ size_of::<i16>() }>()
                .0
                .iter_mut()
                .zip(chunk.iter())
            {
                *slot = sample.to_le_bytes();
            }
            file.write_all(&scratch[..std::mem::size_of_val(chunk)])?;
        }
        Ok(())
    })?;
    Ok((byte_len as u64, Some(fd)))
}

/// Prepares `file` for zero-copy `SCM_RIGHTS` transfer without changing its seek cursor.
///
/// Returns `(len, None)` when `file` is already a sealed `memfd` (the caller passes `file.as_fd()`
/// directly), or `(len, Some(memfd))` after streaming from offset 0 into a new sealed `memfd`
/// bounded by `max_bytes`.
fn prepare_video_file(file: &File, max_bytes: usize) -> Result<(u64, Option<OwnedFd>)> {
    let length = file
        .metadata()
        .map_err(|error| Error::io("reading reference video metadata", error))?
        .len();
    if length == 0 {
        return Ok((0, None));
    }
    if service::shm::sealed(file).unwrap_or(false) {
        return Ok((length, None));
    }
    let size = usize::try_from(length)
        .ok()
        .filter(|&bytes| bytes <= max_bytes)
        .ok_or_else(|| {
            Error::invalid(format!(
                "reference video of {length} bytes exceeds the {max_bytes}-byte limit"
            ))
        })?;
    let fd = seal_from_writer(size, |out| {
        let mut buf = [0_u8; STREAM_CHUNK_BYTES];
        let mut offset = 0_u64;
        let mut remaining = size;
        while remaining > 0 {
            let take = remaining.min(buf.len());
            file.read_exact_at(&mut buf[..take], offset)?;
            out.write_all(&buf[..take])?;
            offset += take as u64;
            remaining -= take;
        }
        Ok(())
    })?;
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

fn expect_container(reply: (Response, Vec<OwnedFd>)) -> Result<ContainerFormat> {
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

    #[test]
    fn request_and_response_roundtrip_over_socketpair_with_memfd() {
        let (client_sock, server_sock) = UnixStream::pair().unwrap();
        let mut server_conn = Connection::new(server_sock).unwrap();
        let mut client_conn = Connection::new(client_sock).unwrap();

        let wav = crate::stereo_wav(44_100, 100);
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
        let client = SupervisedClient::with_executable("/nonexistent/hlse-media-test-bin");
        assert!(client.pid().is_none());
        assert!(matches!(client.ping(), Err(Error::Codec(_))));
        assert!(client.pid().is_none());
    }

    #[test]
    fn checkout_guard_releases_pool_slot_on_panic() {
        let supervisor = SupervisedClient::new();
        {
            let mut pool = supervisor.pool.lock().unwrap();
            pool.busy = 1;
        }
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = CheckoutGuard::new(&supervisor, None);
            panic!("simulated callback panic");
        }));
        assert!(panicked.is_err());
        let pool = supervisor.pool.lock().unwrap();
        assert_eq!(
            pool.busy, 0,
            "CheckoutGuard must release pool slot on unwind"
        );
    }

    #[test]
    fn pending_child_kills_and_reaps_on_drop_and_preserves_when_transferred() {
        // Dropping without transferring kills and reaps the child cleanly.
        let sleeper = Command::new("/bin/sleep").arg("60").spawn().unwrap();
        let pid = sleeper.id();
        #[cfg(target_os = "linux")]
        let pidfd = service::pidfd_open(pid).unwrap();
        drop(PendingChild::new(sleeper));
        #[cfg(target_os = "linux")]
        assert!(service::pidfd_exited(pidfd.as_fd()));

        // Transferring ownership leaves the child alive for the caller to reap.
        let mut owned = PendingChild::new(Command::new("/bin/sleep").arg("60").spawn().unwrap())
            .into_child()
            .unwrap();
        assert!(matches!(owned.try_wait(), Ok(None)));
        let _ = owned.kill();
        let _ = owned.wait();
    }
}
