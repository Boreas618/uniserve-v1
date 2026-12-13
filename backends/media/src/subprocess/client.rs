//! Parent-side supervised client for the long-lived `hlse-media` child process.

use std::fs::File;
use std::io::{self, Read as _, Write as _};
use std::os::fd::{AsFd as _, AsRawFd as _, BorrowedFd, OwnedFd};
use std::os::unix::fs::FileExt as _;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, Command, ExitStatus, Stdio};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use proto::MappedMedia;
use proto::media::ArtifactMedia as _;
use service::{Connection, ParentDeathPipe};

use super::protocol::{
    ChildArgs, Request, Response, ensure_no_descriptors, map_optional_payload, optional_fd,
    response_error, seal_from_writer, seal_to_memfd,
};
use crate::limits::{ChildLimits, STREAM_CHUNK_BYTES};
use crate::types::{AudioTransform, ContainerFormat, DecodedTrack, Rgb24Frames, VideoClip};
use crate::{Error, Result};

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
                            let mut guard = service::lock(&shared);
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
        let guard = service::lock(&self.tail);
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
    pidfd: OwnedFd,
    connection: Connection,
    lifeline: Option<OwnedFd>,
    reason: OwnedFd,
    stderr: Option<StderrCapture>,
    limits: ChildLimits,
    /// Set once `end()` has terminated the child after a transport or deadline failure.
    ended: bool,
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
            .args(ChildArgs::for_spawn(channel_fd, lifeline_fd, &limits).to_args())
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
            pidfd,
            connection,
            lifeline: Some(lifeline.write),
            reason,
            stderr,
            limits,
            ended: false,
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

    /// Whether the client's transport channel has not failed or been ended.
    pub(crate) fn is_healthy(&self) -> bool {
        !self.ended
    }

    /// Returns whether the child process is still running.
    pub fn is_alive(&mut self) -> bool {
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
    /// and any returned descriptors, at most the request's deadline plus `call_grace`.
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
        self.ended = true;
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
    ) -> Result<T> {
        let fd = (!data.is_empty())
            .then(|| seal_to_memfd(data))
            .transpose()?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let request = build(data.len() as u64);
        decode(self.call(&request, &borrowed)?)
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
    ) -> Result<ContainerFormat> {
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

    /// Probes the decoded extent of an audio container via `memfd`.
    pub fn decoded_track(&mut self, data: &[u8]) -> Result<DecodedTrack> {
        self.call_with_bytes(
            data,
            |bytes| Request::DecodedTrack { bytes },
            expect_audio_track,
        )
    }

    /// Encodes one RGB24 video unit via `memfd`, returning the encoded H.264 MP4 unit as a sealed
    /// [`MappedMedia`].
    pub fn encode_video_unit(
        &mut self,
        frames: Rgb24Frames<'_>,
        frame_rate: u32,
    ) -> Result<MappedMedia> {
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

    /// Encodes interleaved stereo int16 PCM via `memfd`, returning the AAC MP4 track as a sealed
    /// [`MappedMedia`].
    pub fn encode_audio_track(
        &mut self,
        pcm: &[i16],
        samples: usize,
        rate: u32,
    ) -> Result<MappedMedia> {
        let (bytes, fd) = seal_i16_memfd(pcm, self.limits.output_bytes)?;
        let samples =
            u64::try_from(samples).map_err(|_| Error::invalid("audio sample count exceeds u64"))?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.iter().map(OwnedFd::as_fd).collect();
        let request = Request::EncodeAudioTrack {
            bytes,
            samples,
            rate,
        };
        expect_media(self.call(&request, &borrowed)?)
    }

    /// Opens the single MP4 [`crate::mux::Mp4Muxer`] session inside this child.
    pub fn open_container(
        &mut self,
        first_unit: &[u8],
        frame_rate: u32,
        audio_rate: u32,
    ) -> Result<()> {
        self.call_with_bytes(
            first_unit,
            |first_unit_bytes| Request::OpenContainer {
                first_unit_bytes,
                frame_rate,
                audio_rate,
            },
            expect_ok,
        )
    }

    /// Appends one encoded unit to the open container session at `offset`, returning the next
    /// offset.
    pub fn append_container(&mut self, unit: &[u8], offset: i64) -> Result<i64> {
        self.call_with_bytes(
            unit,
            |unit_bytes| Request::AppendContainer { unit_bytes, offset },
            expect_offset,
        )
    }

    /// Finalizes the open container session with `audio`, returning the completed MP4 in a
    /// `memfd`.
    pub fn finish_container(&mut self, audio: &[u8]) -> Result<MappedMedia> {
        self.call_with_bytes(
            audio,
            |audio_bytes| Request::FinishContainer { audio_bytes },
            expect_media,
        )
    }

    /// Discards any open container session without finalizing.
    pub fn close_container(&mut self) -> Result<()> {
        expect_ok(self.call(&Request::CloseContainer, &[])?)
    }

    /// Decodes, trims, and resamples a condition audio track via `memfd`, returning little-endian
    /// interleaved stereo `f32` samples in a sealed [`MappedMedia`].
    pub fn read_audio(&mut self, data: &[u8], transform: AudioTransform) -> Result<MappedMedia> {
        self.call_with_bytes(
            data,
            |bytes| Request::ReadAudio { bytes, transform },
            expect_media,
        )
    }

    /// Decodes a reference video clip from a [`MappedMedia`] descriptor without copying the
    /// container, returning packed RGB24 frames in a sealed [`MappedMedia`].
    pub fn read_video(&mut self, media: &MappedMedia, clip: VideoClip) -> Result<MappedMedia> {
        let fd = optional_fd(media)?;
        let borrowed: Vec<BorrowedFd<'_>> = fd.into_iter().collect();
        let request = Request::ReadVideo {
            bytes: media.bytes().len() as u64,
            clip,
        };
        expect_media(self.call(&request, &borrowed)?)
    }

    /// Decodes a reference video clip from a seekable [`File`] without moving its offset.
    pub fn read_video_file(&mut self, file: &File, clip: VideoClip) -> Result<MappedMedia> {
        let (bytes, owned_memfd) = prepare_video_file(file, self.limits.output_bytes)?;
        let borrowed: Vec<BorrowedFd<'_>> = match &owned_memfd {
            Some(fd) => vec![fd.as_fd()],
            None if bytes > 0 => vec![file.as_fd()],
            None => Vec::new(),
        };
        let request = Request::ReadVideo { bytes, clip };
        expect_media(self.call(&request, &borrowed)?)
    }

    /// Gracefully closes the channel and waits up to `call_grace` for `hlse-media` to exit
    /// cleanly, killing and reaping it if it does not exit within the grace window.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Codec`] if waiting on the child fails.
    pub fn close(mut self) -> Result<ExitStatus> {
        self.ended = true;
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
        let deadline = Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return matches!(self.child.try_wait(), Ok(Some(_)));
            }
            let ts = libc::timespec {
                tv_sec: libc::time_t::try_from(remaining.as_secs()).unwrap_or(libc::time_t::MAX),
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
/// incur zero process overhead. Both stateless calls (probes, decodes, reads, encodes) and
/// stateful MP4 container sessions ([`crate::mux::Mp4Muxer`]) lease a child from the same bounded
/// pool of at most `ChildLimits::max_processes` children, spawning one when none is idle, and run
/// without holding any lock the supervisor's other calls need: a call that does not end holds
/// only its own child, until its deadline ([`Client::call`]) ends that child.
///
/// A call whose child crashed or was ended at its deadline (detected via `pidfd`, socket EOF or
/// the deadline) is reported failed and is not sent again: media that crashes the child would
/// crash the next one too. The supervisor drops the dead handle and spawns a fresh child for a
/// later call.
#[derive(Default)]
pub struct SupervisedClient {
    executable: Option<PathBuf>,
    limits: ChildLimits,
    /// Bounded `rayon` thread pool lazily built with `limits.decoder_threads` for host LANCZOS
    /// image resampling, keeping host resample threads inside the client's thread budget and
    /// releasing them cleanly when the client drops.
    resample_pool: OnceLock<Option<rayon::ThreadPool>>,
    /// The children serving stateless and container calls.
    pool: Mutex<Pool>,
    /// Signalled whenever a leased child is returned or discarded, so a waiter can take a slot.
    returned: Condvar,
}

/// The children of [`SupervisedClient`]: the idle ones, and how many calls or container sessions
/// hold one (or are spawning one). `idle.len() + busy` never exceeds `ChildLimits::max_processes`.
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
        let mut pool = service::lock(&self.supervisor.pool);
        pool.busy = pool.busy.saturating_sub(1);
        if let Some(client) = returned_client {
            pool.idle.push(client);
        }
        drop(pool);
        self.supervisor.returned.notify_one();
    }
}

/// Pooled lease held by an [`crate::mux::Mp4Muxer`] session in non-`ffmpeg` builds so container
/// sessions share the supervisor's `max_processes` budget and return/reap children identically to
/// stateless calls.
#[cfg(not(feature = "ffmpeg"))]
pub(crate) struct ContainerLease(CheckoutGuard<'static>);

#[cfg(not(feature = "ffmpeg"))]
impl ContainerLease {
    pub(crate) fn client_mut(&mut self) -> Result<&mut Client> {
        self.0
            .client_mut()
            .ok_or_else(|| Error::Codec("media subprocess handle unavailable".to_owned()))
    }

    pub(crate) fn is_client_healthy(&self) -> bool {
        self.0.client.as_ref().is_some_and(Client::is_healthy)
    }

    pub(crate) fn mark_healthy(&mut self) {
        self.0.mark_healthy();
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
    /// `limits.decoder_threads > 1`.
    fn resample_pool(&self) -> Option<&rayon::ThreadPool> {
        self.resample_pool
            .get_or_init(|| {
                let threads = self.limits.decoder_threads.get();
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
        let mut pool = service::lock(&self.pool);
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

    /// Leases a child from this supervisor's bounded pool for a stateful [`crate::mux::Mp4Muxer`]
    /// session, counted against `ChildLimits::max_processes`.
    #[cfg(not(feature = "ffmpeg"))]
    pub(crate) fn checkout_container(&'static self) -> Result<ContainerLease> {
        self.checkout().map(ContainerLease)
    }

    /// Takes a live idle child from the pool, spawns one when none is idle and the pool has
    /// room, and otherwise waits until a leased child is returned. Each call is bounded by its
    /// deadline, so the wait is too.
    fn checkout(&self) -> Result<CheckoutGuard<'_>> {
        let mut pool = service::lock(&self.pool);
        let capacity = self.limits.max_processes.get();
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
            if pool.busy < capacity {
                pool.busy += 1;
                drop(pool);
                let mut guard = CheckoutGuard::new(self, None);
                let client = self.spawn_child()?;
                guard.set_client(client);
                return Ok(guard);
            }
            pool = service::wait(&self.returned, pool);
        }
    }

    /// Runs one stateless call on a pooled child. A call that fails in transport ends its child
    /// (already killed and reaped inside [`Client::call`]); the call itself is not repeated.
    fn run<T>(&self, call: impl FnOnce(&mut Client) -> Result<T>) -> Result<T> {
        let mut guard = self.checkout()?;
        let Some(client) = guard.client_mut() else {
            return Err(Error::Codec(
                "media subprocess handle unavailable".to_owned(),
            ));
        };
        let outcome = call(client);
        if client.is_healthy() {
            guard.mark_healthy();
        } else if let Err(error) = &outcome
            && let Some(dead) = guard.discard()
        {
            let pid = dead.pid();
            let reason = dead.exit_reason();
            tracing::warn!(
                pid,
                %reason,
                %error,
                "hlse-media call failed; a later call spawns a fresh child"
            );
            drop(dead);
        }
        outcome
    }

    /// Health-check ping verifying the supervised child is alive (spawning one if needed).
    pub fn ping(&self) -> Result<()> {
        self.run(Client::ping)
    }

    /// Verifies that `hlse-media`'s FFmpeg runtime provides the serving encoders.
    pub fn require_codecs(&self) -> Result<()> {
        self.run(Client::require_codecs)
    }

    /// Probes a container's demuxer and streams via `memfd`.
    pub fn probe_container(
        &self,
        data: &[u8],
        formats: &[&str],
        timeout: Duration,
    ) -> Result<ContainerFormat> {
        self.run(|client| client.probe_container(data, formats, timeout))
    }

    /// Probes the decoded extent of an audio container via `memfd`.
    pub fn decoded_track(&self, data: &[u8]) -> Result<DecodedTrack> {
        self.run(|client| client.decoded_track(data))
    }

    /// Encodes one RGB24 video unit via `memfd`.
    pub fn encode_video_unit(
        &self,
        frames: Rgb24Frames<'_>,
        frame_rate: u32,
    ) -> Result<MappedMedia> {
        self.run(|client| client.encode_video_unit(frames, frame_rate))
    }

    /// Encodes interleaved stereo int16 PCM via `memfd`.
    pub fn encode_audio_track(
        &self,
        pcm: &[i16],
        samples: usize,
        rate: u32,
    ) -> Result<MappedMedia> {
        self.run(|client| client.encode_audio_track(pcm, samples, rate))
    }

    /// Decodes, trims, and resamples a condition audio track via `memfd`.
    pub fn read_audio(&self, data: &[u8], transform: AudioTransform) -> Result<MappedMedia> {
        self.run(|client| client.read_audio(data, transform))
    }

    /// Decodes a reference video clip from a [`MappedMedia`] descriptor without copying.
    pub fn read_video(&self, media: &MappedMedia, clip: VideoClip) -> Result<MappedMedia> {
        self.run(|client| client.read_video(media, clip))
    }

    /// Decodes a reference video clip from a seekable [`File`] without moving its offset.
    pub fn read_video_file(&self, file: &File, clip: VideoClip) -> Result<MappedMedia> {
        self.run(|client| client.read_video_file(file, clip))
    }

    /// Resizes an RGB24 image with Pillow's LANCZOS filter using this client's configured
    /// [`ChildLimits`] (`output_bytes` and `decoder_threads`).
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
    /// [`ChildLimits`] (`output_bytes` and `decoder_threads`).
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
            transform: AudioTransform {
                native_rate: 44_100,
                start: 0,
                source_samples: 100,
                samples: 100,
                rate: 16_000,
            },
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
    fn child_args_roundtrip_between_spawn_and_parser() {
        use clap::Parser as _;

        let limits = ChildLimits::for_host();
        let expected = ChildArgs::for_spawn(7, 8, &limits);
        let argv = std::iter::once("hlse-media".to_owned()).chain(expected.to_args());
        let parsed = ChildArgs::try_parse_from(argv).expect("generated child args parse cleanly");
        assert_eq!(parsed, expected);
    }

    #[test]
    fn supervised_client_is_lazy_and_reports_missing_executable() {
        let client = SupervisedClient::with_executable("/nonexistent/hlse-media-test-bin");
        assert!(client.pid().is_none());
        assert!(matches!(client.ping(), Err(Error::Codec(_))));
        assert!(client.pid().is_none());
    }
}
