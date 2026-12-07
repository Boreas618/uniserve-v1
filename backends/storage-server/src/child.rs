//! The server's child processes, its Mooncake connector and its Transfer Server, and the
//! executable the server runs them from.
//!
//! Each child runs in a process of its own so that a fault in it (Mooncake's client, a CUDA
//! context) ends that process and never the server. The server makes the child's connection
//! itself: one end of a socket pair stays the server's, admitted as that child's client, and the
//! child inherits the other at its own descriptor number, which its command line names
//! (`storage-server child --channel FD`, [`CHANNEL_OPTION`]). The first message on the channel is
//! the child's [`Launch`]: which child it is, with its typed settings. A child's role is
//! therefore never claimed over the server's public socket, and no setting round-trips through
//! the command line.
//!
//! The server watches each child's pidfd, reaps it when it ends and starts it again after the
//! wait its settings state (`child_restart_s`), which doubles with every process in a row that
//! ended before it connected, up to `child_restart_max_s` ([`Backoff`]). What the server does when a child's
//! connection closes (failing the tasks it held) is the owner's business.
//!
//! A child runs the server's [`Program`]: the executable image the server opened when it
//! started, so a binary replaced on disk meanwhile never gives the server a child of another
//! build. After an exec of the process the server opens its new image, whose children are of
//! the new build.

use std::ffi::{CString, OsStr, OsString};
use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt as _;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::timer::Timer;

use ::storage::protocol::{Child, ChildListing};
use rustix::event::{PollFd, PollFlags, poll};
use rustix::time::Timespec;
use serde::{Deserialize, Serialize};
use service::Connection;

/// How long a connected child must stay alive after its hello before its restart backoff
/// failure streak resets. A child that crashes right after handshake still backs off exponentially.
const STABILITY_WINDOW: Duration = Duration::from_secs(30);

/// Maximum time a failed spawn's cleanup polls for the killed child to exit so
/// an uninterruptible (`D`-state) child cannot block the server's single-threaded event loop.
const STOP_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

/// The option of a child's command line that names its channel's descriptor.
pub(crate) const CHANNEL_OPTION: &str = "channel";

/// What a child is told when it starts: the first message on its channel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum Launch {
    /// The Mooncake connector, with its settings, on the node `node` names: the address the
    /// other nodes' Mooncake clients reach this node's segment at.
    Connector {
        node: String,
        settings: ::storage::connector::Settings,
    },
    /// The Transfer Server, with its options.
    Transfer(crate::transfer::Options),
}

impl Launch {
    /// Which child the launch starts.
    pub(crate) fn child(&self) -> Child {
        match self {
            Self::Connector { .. } => Child::Connector,
            Self::Transfer(_) => Child::TransferServer,
        }
    }
}

/// A launch crosses the channel in the storage protocol's encoding and the workspace's frames.
impl service::Message for Launch {
    fn encode(&self) -> io::Result<Vec<u8>> {
        ::storage::protocol::encode(self)
    }

    fn decode(payload: &[u8]) -> io::Result<Self> {
        ::storage::protocol::decode(payload)
    }
}

/// An executable the server starts its children from, opened once.
#[derive(Clone)]
pub struct Program {
    /// The executable's image, opened for execution.
    image: Arc<OwnedFd>,
    /// The process name a started process sees as its first argument.
    name: OsString,
    /// The arguments before an entry's own, which select the executable's `storage-server`
    /// command: the executable's global options (its log levels) and the command's path.
    prefix: Vec<String>,
}

impl std::fmt::Debug for Program {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Program")
            .field("name", &self.name)
            .field("prefix", &self.prefix)
            .finish_non_exhaustive()
    }
}

impl Program {
    /// This process's own executable, as the kernel names the image the process runs
    /// (`/proc/self/exe`, proc(5)), whose `storage-server` command `prefix` selects.
    ///
    /// # Errors
    ///
    /// Fails when the image cannot be opened.
    pub fn running(prefix: Vec<String>) -> io::Result<Self> {
        let name = std::env::args_os()
            .next()
            .unwrap_or_else(|| OsString::from("storage-server"));
        Ok(Self {
            image: Arc::new(open_image(Path::new("/proc/self/exe"))?),
            name,
            prefix,
        })
    }

    /// The executable at `path`, whose `storage-server` command `prefix` selects.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be opened.
    pub fn open(path: &Path, prefix: Vec<String>) -> io::Result<Self> {
        Ok(Self {
            image: Arc::new(open_image(path)?),
            name: path.as_os_str().to_owned(),
            prefix,
        })
    }

    /// Has this process's supervisor shell (`service::shell`) start a process of the image with
    /// `entry` after the prefix, which inherits each of `inherited` at its own descriptor number,
    /// reads nothing as its standard input, and runs in this process's environment with the
    /// settings [`stated_settings`] names: the process is the shell's child, so it outlives the
    /// serving process that asked for it.
    ///
    /// # Errors
    ///
    /// Fails when this process runs under no shell, or the shell cannot start the process.
    pub(crate) fn spawn(
        &self,
        entry: &[OsString],
        inherited: &[BorrowedFd<'_>],
    ) -> io::Result<Spawned> {
        let shell = service::shell::get()?;
        let mut command = service::shell::Command::new(self.name.clone());
        command
            .args(self.prefix.iter().map(OsString::from))
            .args(entry.iter().cloned())
            .envs(stated_settings())
            .stdin(OwnedFd::from(std::fs::File::open("/dev/null")?));
        for &descriptor in inherited {
            command.inherit(descriptor);
        }
        let (pid, pidfd) = shell.spawn(self.image.as_fd(), command)?;
        Ok(Spawned {
            pid,
            pidfd: Arc::new(pidfd),
        })
    }
}

/// A process a [`Program`] started, a child of the supervisor shell: seen to end through its
/// pidfd, and reaped by the shell on request.
pub(crate) struct Spawned {
    pid: u32,
    /// Readable once the process ended.
    pidfd: Arc<OwnedFd>,
}

impl Spawned {
    /// The process's id.
    pub(crate) fn id(&self) -> u32 {
        self.pid
    }

    /// Has the shell reap the process once it ended: how it ended, `None` while it runs.
    ///
    /// # Errors
    ///
    /// Fails when the shell cannot be asked or does not supervise the process.
    pub(crate) fn try_wait(&self) -> io::Result<Option<std::process::ExitStatus>> {
        if !service::pidfd_exited(self.pidfd.as_fd()) {
            return Ok(None);
        }
        service::shell::get()?.reap(self.pid)
    }

    /// Waits until the process ended, and has the shell reap it.
    ///
    /// # Errors
    ///
    /// Fails when the pidfd cannot be waited on or the shell cannot reap the process.
    pub(crate) fn wait(&self) -> io::Result<std::process::ExitStatus> {
        loop {
            let mut fds = [PollFd::new(&*self.pidfd, PollFlags::IN)];
            match poll(&mut fds, None) {
                Ok(_) | Err(rustix::io::Errno::INTR) => {}
                Err(error) => return Err(error.into()),
            }
            if let Some(status) = self.try_wait()? {
                return Ok(status);
            }
        }
    }
}

/// Whether this process's environment states every setting of
/// [`crate::transfer::mooncake::ENVIRONMENT`] with its value.
pub(crate) fn environment_stated() -> bool {
    crate::transfer::mooncake::ENVIRONMENT
        .iter()
        .all(|(name, value)| std::env::var_os(name).is_some_and(|stated| stated == *value))
}

/// Re-executes this process (`fexecve(3)` of `/proc/self/exe`, proc(5)) with its own arguments
/// and [`environment`]: the same process, of the same image, whose environment states the
/// Transfer Engine's settings from its start. The descriptors it holds stay open across the exec
/// unless they are close-on-exec.
///
/// Returns only when the exec fails, with the reason.
pub(crate) fn reexec() -> io::Error {
    let image = match open_image(Path::new("/proc/self/exe")) {
        Ok(image) => image,
        Err(error) => return error,
    };
    let arguments = std::env::args_os()
        .map(|argument| c_string(&argument))
        .collect::<io::Result<Vec<_>>>();
    let exec = match (arguments, environment()) {
        (Ok(arguments), Ok(environment)) => Exec::new(arguments, environment),
        (Err(error), _) | (_, Err(error)) => return error,
    };

    // SAFETY: the vectors are NUL-terminated arrays of pointers into C strings `exec` owns and
    // keeps alive across the call; `fexecve` returns only when it fails, leaving the process as
    // it was.
    unsafe { libc::fexecve(image.as_raw_fd(), exec.arguments(), exec.environment()) };
    io::Error::last_os_error()
}

/// The environment a process of this image is executed with: this process's own, with
/// [`crate::transfer::mooncake::ENVIRONMENT`] stated over it, and, when this process is shown no
/// GPU, [`crate::transfer::nixl::NO_GPU_ENVIRONMENT`], so that no child loads UCX's CUDA
/// modules. The Transfer Engine and UCX read their settings from the environment of their process
/// once, when their library loads or their first engine starts; a process of this image never
/// changes its own environment (another thread may read it), so the settings are stated to each
/// process at its exec.
fn environment() -> io::Result<Vec<CString>> {
    let mut pairs: std::collections::BTreeMap<OsString, OsString> = std::env::vars_os().collect();
    for (name, value) in stated_settings() {
        pairs.insert(OsString::from(name), OsString::from(value));
    }

    pairs
        .into_iter()
        .map(|(name, value)| {
            let mut pair = name;
            pair.push("=");
            pair.push(value);
            c_string(&pair)
        })
        .collect()
}

/// The settings a process of this image is executed with over this process's environment:
/// [`crate::transfer::mooncake::ENVIRONMENT`], and, when this process is shown no GPU,
/// [`crate::transfer::nixl::NO_GPU_ENVIRONMENT`] ([`environment`]).
fn stated_settings() -> Vec<(&'static str, &'static str)> {
    let mut settings = crate::transfer::mooncake::ENVIRONMENT.to_vec();
    if platform::DeviceId::none_visible() {
        settings.extend(crate::transfer::nixl::NO_GPU_ENVIRONMENT);
    }
    settings
}

/// Kills `process` through its pidfd and polls for its end up to `timeout`, so an
/// uninterruptible (`D`-state) child cannot block the caller indefinitely; the shell reaps it
/// once it ended. Returns `true` if the child was reaped before `timeout`.
fn reap_child(process: &Spawned, timeout: Duration) -> bool {
    if matches!(process.try_wait(), Ok(Some(_))) {
        return true;
    }
    let _ =
        rustix::process::pidfd_send_signal(process.pidfd.as_fd(), rustix::process::Signal::KILL);

    let deadline = Instant::now() + timeout;
    loop {
        if matches!(process.try_wait(), Ok(Some(_))) {
            return true;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let slice = remaining.min(Duration::from_millis(50));
        let spec = Timespec::try_from(slice).unwrap_or_default();
        let mut fds = [PollFd::new(&*process.pidfd, PollFlags::IN)];
        let _ = poll(&mut fds, Some(&spec));
    }

    if matches!(process.try_wait(), Ok(Some(_))) {
        return true;
    }
    tracing::error!(
        pid = process.id(),
        ?timeout,
        "child process did not exit within stop timeout; detaching without blocking event loop"
    );
    false
}

/// `path` opened as an executable image, close-on-exec.
fn open_image(path: &Path) -> io::Result<OwnedFd> {
    use rustix::fs::{Mode, OFlags};

    Ok(rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::CLOEXEC,
        Mode::empty(),
    )?)
}

/// `text` as a C string; an argument or an environment entry holds no NUL.
fn c_string(text: &OsStr) -> io::Result<CString> {
    CString::new(text.as_bytes()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} holds a NUL byte", text.to_string_lossy()),
        )
    })
}

/// The argument and environment vectors of an exec, built before the fork: NUL-terminated
/// arrays of pointers into the strings they own.
struct Exec {
    _strings: Vec<CString>,
    arguments: Vec<*const libc::c_char>,
    environment: Vec<*const libc::c_char>,
}

// SAFETY: the pointers point into the strings `Exec` owns, which nothing mutates; a forked child
// reads them once, before it executes the image.
unsafe impl Send for Exec {}
// SAFETY: as above; the vectors are only read.
unsafe impl Sync for Exec {}

impl Exec {
    fn new(arguments: Vec<CString>, environment: Vec<CString>) -> Self {
        let pointers = |strings: &[CString]| {
            strings
                .iter()
                .map(|string| string.as_ptr())
                .chain(std::iter::once(std::ptr::null()))
                .collect::<Vec<_>>()
        };
        let argument_pointers = pointers(&arguments);
        let environment_pointers = pointers(&environment);
        let mut strings = arguments;
        strings.extend(environment);
        Self {
            _strings: strings,
            arguments: argument_pointers,
            environment: environment_pointers,
        }
    }

    fn arguments(&self) -> *const *const libc::c_char {
        self.arguments.as_ptr()
    }

    fn environment(&self) -> *const *const libc::c_char {
        self.environment.as_ptr()
    }
}

/// The children a server runs, and the executable it runs them from.
#[derive(Debug, Clone)]
pub struct Children {
    pub program: Program,
    /// The node the server serves, by its name in the deployment (an entry of its `hosts`, or
    /// this host's name for a deployment of one node), which the connector states to Mooncake.
    pub node: String,
    /// The Mooncake connector's settings; no connector when `None`.
    pub connector: Option<::storage::connector::Settings>,
    /// The Transfer Server's options.
    pub transfer: crate::transfer::Options,
}

impl Children {
    /// The children of a server serving the node `node` with `settings`, run from `program`: the
    /// connector the settings state, and the Transfer Server, the server's allocator of device
    /// storage, which copies by the host's calibration: the record the settings name, measured
    /// again first when it is stale ([`crate::transfer::Calibration::current`]), else the host's
    /// own at `host_record`, recorded first when absent or stale while the host's paths are
    /// quiet, a start that cannot write it copying by a measurement it is not written from
    /// ([`crate::transfer::Calibration::host`]). A server that goes on after the daemon's exec
    /// (`running`, the calibration the previous image's Transfer Server copied by) measures none
    /// of this: it copies by the record when it is current, else by `running`, timing only a
    /// path from other hosts the deployment now copies over that neither times
    /// ([`crate::transfer::Calibration::resumed`]). A server whose `CUDA_VISIBLE_DEVICES` names
    /// no GPU records nothing and measures host storage alone. Every calibration times the paths
    /// from other hosts the deployment copies over
    /// ([`crate::transfer::Calibration::required`]).
    ///
    /// # Errors
    ///
    /// Fails when the calibration cannot be read, does not hold together, or cannot be
    /// measured: a server never copies by a cost it did not measure.
    pub fn of(
        program: Program,
        node: &str,
        settings: &::storage::Settings,
        host_record: Option<&Path>,
        running: Option<crate::transfer::Calibration>,
    ) -> Result<Self, crate::Error> {
        let chunk = settings.server.transfer_chunk();
        let required = crate::transfer::Calibration::required(&settings.server);
        // A server given no GPU starts no step that loads the driver or NVML.
        let gpus = !platform::DeviceId::none_visible();
        let named = settings.server.transfer_calibration.as_deref();
        let calibration = match (running, named) {
            (Some(running), _) => crate::transfer::Calibration::resumed(
                named.or(host_record),
                &program,
                chunk,
                &required,
                running,
                gpus,
            )?,
            (None, Some(path)) => {
                crate::transfer::Calibration::current(path, &program, chunk, &required)?
            }
            (None, None) => {
                crate::transfer::Calibration::host(host_record, &program, chunk, &required, gpus)?
            }
        };
        Ok(Self {
            program,
            node: node.to_owned(),
            connector: settings.connector.clone(),
            transfer: crate::transfer::Options::of(&settings.server, node, calibration),
        })
    }
}

/// The supervisors of `children` with the waits `settings` state (the connector's, then the
/// Transfer Server's), and the program they run; supervisors that run nothing without children.
///
/// # Errors
///
/// Fails when a supervisor's restart timer cannot be created.
pub(super) fn supervisors(
    children: Option<Children>,
    settings: &::storage::ServerSettings,
) -> io::Result<(Option<Program>, Process, Process)> {
    let backoff = Backoff::of(settings);
    let Some(children) = children else {
        return Ok((
            None,
            Process::new(None, backoff)?,
            Process::new(None, backoff)?,
        ));
    };
    Ok((
        Some(children.program),
        Process::new(
            children.connector.map(|settings| Launch::Connector {
                node: children.node,
                settings,
            }),
            backoff,
        )?,
        Process::new(Some(Launch::Transfer(children.transfer)), backoff)?,
    ))
}

/// The entry arguments of a child of `channel` (`storage-server child --channel FD`), as the
/// `storage-server` command reads them ([`crate::command::Command::Child`]).
pub(crate) fn child_entry(channel: RawFd) -> Vec<OsString> {
    vec![
        "child".into(),
        format!("--{CHANNEL_OPTION}").into(),
        channel.to_string().into(),
    ]
}

/// One child process the server keeps running.
pub(super) struct Process {
    /// What the child is told when it starts; `None` once the server stopped it.
    launch: Option<Launch>,
    /// The waits before a start again.
    restart_after: Backoff,
    /// The running process.
    running: Option<Spawned>,
    /// Fires when a process is to start again, while none runs; armed only then.
    restart: Timer,
    /// How many processes in a row ended before running past the stability window.
    failures: u32,
    /// When the running process said hello on its channel, if it has connected.
    connected_at: Option<Instant>,
    /// How the last process ended.
    ended: Option<String>,
    /// Whether an exited child may be restarted; cleared once the owning daemon enters shutdown.
    allow_restart: bool,
}

/// Snapshot of a child process supervisor crossing a server checkpoint/restore boundary: the
/// child keeps running and the successor supervises it via its pidfd slot index.
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct ProcessSnapshot {
    launch: Option<Launch>,
    /// The running process's id and its pidfd slot index.
    running: Option<(u32, usize)>,
    failures: u32,
    /// Whether the running process said hello on its channel; the successor counts its
    /// stability window again from the boundary.
    connected: bool,
    ended: Option<String>,
    /// While no process runs, the wait left before the next start; `None` once it is due.
    restart_in: Option<Duration>,
}

/// How long a supervisor waits before it starts a child again.
#[derive(Debug, Clone, Copy)]
pub(super) struct Backoff {
    first: Duration,
    longest: Duration,
    /// How long a connected child must stay alive before its failure streak resets.
    stability: Duration,
}

impl Backoff {
    /// The waits `settings` state.
    pub(super) fn of(settings: &::storage::ServerSettings) -> Self {
        Self {
            first: Duration::from_secs(settings.child_restart_s),
            longest: Duration::from_secs(settings.child_restart_max_s),
            stability: STABILITY_WINDOW,
        }
    }

    /// The wait after `failures` processes in a row ended without surviving the stability window:
    /// the first wait doubled per failure, at most the longest.
    fn after(self, failures: u32) -> Duration {
        self.first
            .checked_mul(1_u32.checked_shl(failures).unwrap_or(u32::MAX))
            .map_or(self.longest, |wait| wait.min(self.longest))
    }
}

impl Process {
    /// A child of `launch`, due at once; none without a launch.
    ///
    /// # Errors
    ///
    /// Fails when its restart timer cannot be created.
    pub(super) fn new(launch: Option<Launch>, restart_after: Backoff) -> io::Result<Self> {
        let restart = Timer::new()?;
        if launch.is_some() {
            restart.arm(Duration::ZERO)?;
        }
        Ok(Self {
            launch,
            restart_after,
            running: None,
            restart,
            failures: 0,
            connected_at: None,
            ended: None,
            allow_restart: true,
        })
    }

    /// Waits as `settings` state before the child starts again from now on, and starts a
    /// Transfer Server again with the chunk time and progress period they state, which the
    /// running one is told apart ([`::storage::protocol::Event::Pace`]).
    pub(super) fn configure(&mut self, settings: &::storage::ServerSettings) {
        self.restart_after = Backoff::of(settings);
        if let Some(Launch::Transfer(options)) = &mut self.launch {
            options.chunk = settings.transfer_chunk();
            options.progress = settings.transfer_progress();
        }
    }

    /// The calibration the Transfer Server copies by, for a supervisor that runs one.
    pub(super) fn calibration(&self) -> Option<&crate::transfer::Calibration> {
        match &self.launch {
            Some(Launch::Transfer(options)) => Some(&options.calibration),
            _ => None,
        }
    }

    /// The child the supervisor runs, while it runs one.
    pub(super) fn child(&self) -> Option<Child> {
        self.launch.as_ref().map(Launch::child)
    }

    /// The running process's id.
    pub(super) fn pid(&self) -> Option<u32> {
        self.running.as_ref().map(Spawned::id)
    }

    /// The running process's pidfd, readable once it ended.
    pub(super) fn pidfd(&self) -> Option<&Arc<OwnedFd>> {
        self.running.as_ref().map(|process| &process.pidfd)
    }

    /// Ends the running process without waiting for it via its pidfd, as the server does to a
    /// Transfer Server whose connection closed: what it still copies stops with it, and its end
    /// is reaped ([`Self::reap`]) like any other, after which the next one starts.
    pub(super) fn kill(&mut self) {
        if let Some(process) = &self.running {
            let _ = rustix::process::pidfd_send_signal(
                process.pidfd.as_fd(),
                rustix::process::Signal::KILL,
            );
        }
    }

    /// Whether the running process said hello on its channel.
    #[cfg(feature = "verification")]
    pub(super) fn has_connected(&self) -> bool {
        self.connected_at.is_some()
    }

    /// Whether the child is configured and its initial start after server launch or exec is still
    /// under way: it has not yet connected and no process of it has ended or failed to start.
    pub(super) fn starting(&self) -> bool {
        self.launch.is_some()
            && self.connected_at.is_none()
            && self.failures == 0
            && self.ended.is_none()
    }

    /// Records that the running process said hello on its channel. Its failure streak resets only
    /// once it stays alive for [`Backoff::stability`], so post-handshake crash loops still back
    /// off exponentially.
    pub(super) fn connected(&mut self) {
        self.connected_at = Some(Instant::now());
    }

    /// Whether the running child has remained connected for at least the stability window at `now`.
    fn is_stable(&self, now: Instant) -> bool {
        self.connected_at
            .is_some_and(|at| now.saturating_duration_since(at) >= self.restart_after.stability)
    }

    /// Starts a process of `program` when a start is due, with a new channel; returns the
    /// server's end of the channel, with the launch queued on it. The process is then the
    /// running one ([`Self::pid`], [`Self::pidfd`]). Kills and reaps the spawned child if
    /// setting up the channel or sending the launch fails.
    pub(super) fn start_due(&mut self, program: &Program) -> Option<Connection> {
        if !self.allow_restart {
            return None;
        }
        let launch = self.launch.as_ref()?;
        if self.running.is_some() || !self.restart.fired() {
            return None;
        }
        let child = launch.child();
        let started = UnixStream::pair().and_then(|(ours, theirs)| {
            let process = program.spawn(&child_entry(theirs.as_raw_fd()), &[theirs.as_fd()])?;
            drop(theirs);
            let setup = Connection::new(ours).and_then(|mut connection| {
                connection.send(launch)?;
                Ok(connection)
            });
            match setup {
                Ok(connection) => Ok((process, connection)),
                Err(error) => {
                    reap_child(&process, STOP_WAIT_TIMEOUT);
                    Err(error)
                }
            }
        });
        match started {
            Ok((process, connection)) => {
                tracing::info!(pid = process.id(), "started the {child}");
                self.running = Some(process);
                self.connected_at = None;
                Some(connection)
            }
            Err(error) => {
                tracing::warn!(%error, "the {child} could not be started");
                self.note_end(error.to_string());
                None
            }
        }
    }

    /// Reaps the process when it ended, and schedules the next.
    pub(super) fn reap(&mut self) {
        let Some(process) = &self.running else {
            return;
        };
        if let Ok(Some(status)) = process.try_wait() {
            tracing::warn!(%status, child = ?self.child(), "a child process ended");
            self.running = None;
            self.note_end(status.to_string());
        }
    }

    /// A process ended as `how`, or could not be started: resets the failure streak if it stayed
    /// connected past [`Backoff::stability`], otherwise increments it and schedules the next
    /// restart with exponential backoff.
    fn note_end(&mut self, how: String) {
        let now = Instant::now();
        if self.is_stable(now) {
            self.failures = 0;
        } else {
            self.failures = self.failures.saturating_add(1);
        }
        self.connected_at = None;
        if self.allow_restart {
            let wait = self.restart_after.after(self.failures.saturating_sub(1));
            if let Err(error) = self.restart.arm(wait) {
                tracing::error!(%error, "the next start of a child cannot be scheduled");
            }
        }
        self.ended = Some(how);
    }

    /// Disarms any pending restart and prevents future restarts after the running child exits,
    /// without terminating a currently running child until [`Self::stop`] runs.
    pub(super) fn suppress_restarts(&mut self) {
        self.allow_restart = false;
        self.restart.disarm();
    }

    /// Captures a serializable [`ProcessSnapshot`], registering any running child's pidfd through
    /// `pidfd`.
    pub(super) fn checkpoint_ref(
        &self,
        pidfd: impl FnOnce(&Arc<OwnedFd>) -> usize,
    ) -> ProcessSnapshot {
        ProcessSnapshot {
            launch: self.launch.clone(),
            running: self
                .running
                .as_ref()
                .map(|process| (process.pid, pidfd(&process.pidfd))),
            failures: self.failures,
            connected: self.connected_at.is_some(),
            ended: self.ended.clone(),
            restart_in: self.restart.remaining(),
        }
    }

    /// Lets go of the child once the successor supervises it: the running process goes on, and
    /// this supervisor neither signals nor reaps it, nor starts another.
    pub(super) fn let_go(&mut self) {
        self.launch = None;
        self.running = None;
        self.restart.disarm();
    }

    /// Restores a child supervisor from [`ProcessSnapshot`], reattaching any running child's
    /// pidfd via `pidfd`.
    ///
    /// # Errors
    ///
    /// Fails when the pidfd slot is out of range or the restart timer cannot be created.
    pub(super) fn restore(
        snap: ProcessSnapshot,
        restart_after: Backoff,
        pidfd: impl FnOnce(usize) -> io::Result<Arc<OwnedFd>>,
    ) -> io::Result<Self> {
        let running = match snap.running {
            Some((pid, index)) => Some(Spawned {
                pid,
                pidfd: pidfd(index)?,
            }),
            None => None,
        };
        let restart = Timer::new()?;
        if snap.launch.is_some() && running.is_none() {
            restart.arm(snap.restart_in.unwrap_or(Duration::ZERO))?;
        }
        Ok(Self {
            launch: snap.launch,
            restart_after,
            running,
            restart,
            failures: snap.failures,
            connected_at: snap.connected.then(Instant::now),
            ended: snap.ended,
            allow_restart: true,
        })
    }

    /// The timer the loop waits on while a start of the child is due later: readable once it
    /// is due.
    pub(super) fn restart_timer(&self) -> Option<BorrowedFd<'_>> {
        (self.allow_restart && self.launch.is_some() && self.running.is_none())
            .then(|| self.restart.as_fd())
    }

    /// The child in a listing, while the server runs one.
    pub(super) fn listed(&self) -> Option<ChildListing> {
        let launch = self.launch.as_ref()?;
        let failures = if self.running.is_some() && self.is_stable(Instant::now()) {
            0
        } else {
            self.failures
        };
        Some(ChildListing {
            child: launch.child(),
            pid: self.pid(),
            failures,
            ended: self.ended.clone(),
            restart_in_ms: self
                .restart_timer()
                .and(self.restart.remaining())
                .map(|wait| u64::try_from(wait.as_millis()).unwrap_or(u64::MAX)),
        })
    }
}

/// Runs the child a server started on the channel at `channel` until the server closes it: reads
/// the launch, which says which child this process is, and runs that child over the channel.
///
/// # Errors
///
/// Fails when the channel yields no launch, or the child fails.
pub(crate) fn run(channel: OwnedFd, levels: &service::logging::Levels) -> anyhow::Result<()> {
    use anyhow::Context as _;

    let mut connection =
        Connection::new(UnixStream::from(channel)).context("taking the channel the server made")?;
    let launch = connection
        .recv::<Launch>(Duration::MAX)
        .context("reading the launch")?
        .context("the server closed the channel before it sent the launch")?;
    let (name, ran) = match launch {
        Launch::Connector { node, settings } => {
            service::logging::init(
                "MooncakeConnector",
                levels,
                service::logging::Output::Stderr,
            );
            let ran =
                crate::mooncake::run(connection, &node, &settings).map_err(anyhow::Error::from);
            ("the Mooncake connector", ran)
        }
        Launch::Transfer(options) => {
            service::logging::init("TransferServer", levels, service::logging::Output::Stderr);
            let ran = crate::transfer::run(connection, &options).map_err(anyhow::Error::from);
            ("the Transfer Server", ran)
        }
    };
    if let Err(error) = &ran {
        tracing::error!("{name} failed: {error:#}");
    }
    ran
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The body of this test binary's supervisor shell (`service::shell::testing`).
    #[test]
    fn supervisor_shell() {
        service::shell::testing::entry();
    }

    /// Runs this test process under its supervisor shell, which starts every child a
    /// [`Program`] starts.
    pub(crate) fn shell() -> &'static service::shell::Shell {
        service::shell::testing::install("child::tests::supervisor_shell")
    }

    fn test_launch() -> Launch {
        Launch::Connector {
            node: "node".to_owned(),
            settings: ::storage::connector::Settings {
                master: "127.0.0.1:1".parse().unwrap(),
                metadata: ::storage::connector::Metadata::P2pHandshake,
                transport: ::storage::connector::Transport::Tcp,
                device: String::new(),
                segment_gib: 0,
                events: None,
            },
        }
    }

    /// The waits double from the first with each failure in a row, up to the longest.
    #[test]
    fn a_child_that_keeps_failing_waits_longer_up_to_the_longest() {
        let backoff = Backoff {
            first: Duration::from_secs(5),
            longest: Duration::from_secs(300),
            stability: STABILITY_WINDOW,
        };
        let waits: Vec<u64> = (0..8)
            .map(|failures| backoff.after(failures).as_secs())
            .collect();
        assert_eq!(waits, [5, 10, 20, 40, 80, 160, 300, 300]);
        assert_eq!(backoff.after(u32::MAX), Duration::from_secs(300));
    }

    /// Post-handshake rapid crashes do not reset backoff; only staying connected across the
    /// stability window resets the failure counter.
    #[test]
    fn post_handshake_crash_loop_still_backs_off_until_stability_window_elapses() {
        let backoff = Backoff {
            first: Duration::from_millis(50),
            longest: Duration::from_secs(10),
            stability: Duration::from_millis(80),
        };
        let mut process = Process::new(Some(test_launch()), backoff).unwrap();

        // Two rapid post-hello crashes keep incrementing failures and doubling wait.
        process.connected();
        process.note_end("crash 1".into());
        assert_eq!(process.failures, 1);

        process.connected();
        process.note_end("crash 2".into());
        assert_eq!(process.failures, 2);
        let remaining = process.restart.remaining().unwrap();
        assert!(
            remaining > Duration::from_millis(55),
            "second rapid post-hello crash must back off beyond first wait, got {remaining:?}"
        );

        // Staying connected past the stability window resets the failure streak.
        process.connected();
        std::thread::sleep(Duration::from_millis(90));
        process.note_end("late exit".into());
        assert_eq!(process.failures, 0);
    }

    /// A supervisor handed over leaves its child running: the predecessor lets go of it without
    /// a signal, and the successor supervises the same process, seeing it end through the pidfd
    /// the handover passed and having the shell reap it.
    #[test]
    fn a_handed_over_child_runs_on_under_the_successor() {
        let _shell = shell();
        let program = Program::open(Path::new("/bin/sleep"), Vec::new()).unwrap();
        let child = program.spawn(&["60".into()], &[]).unwrap();
        let pid = child.id();
        let backoff = Backoff {
            first: Duration::from_secs(1),
            longest: Duration::from_secs(10),
            stability: STABILITY_WINDOW,
        };
        let mut predecessor = Process::new(Some(test_launch()), backoff).unwrap();
        predecessor.running = Some(child);
        predecessor.connected();

        // The pidfd travels apart, by its index; here the only one.
        let mut passed = None;
        let snap = predecessor.checkpoint_ref(|pidfd| {
            passed = Some(Arc::clone(pidfd));
            0
        });
        predecessor.let_go();
        drop(predecessor);
        let pidfd = passed.unwrap();
        assert!(
            !service::pidfd_exited(pidfd.as_fd()),
            "the child ended at the switchover"
        );

        let mut successor = Process::restore(snap, backoff, |index| {
            assert_eq!(index, 0);
            Ok(Arc::clone(&pidfd))
        })
        .unwrap();
        assert_eq!(successor.pid(), Some(pid));
        assert!(
            !successor.starting(),
            "the successor would start another child"
        );
        assert!(successor.restart_timer().is_none());

        // The successor sees the child end and has it reaped; the next start is then due.
        successor.kill();
        let deadline = Instant::now() + Duration::from_secs(5);
        while successor.pid().is_some() {
            assert!(
                Instant::now() < deadline,
                "the successor did not reap its child"
            );
            std::thread::sleep(Duration::from_millis(10));
            successor.reap();
        }
        assert!(successor.restart_timer().is_some());
    }

    /// Once restarts are suppressed during daemon shutdown, an exited child is reaped cleanly
    /// without arming a restart timer or starting another process.
    #[test]
    fn suppressed_child_never_restarts_after_exit() {
        let backoff = Backoff {
            first: Duration::from_millis(10),
            longest: Duration::from_secs(1),
            stability: STABILITY_WINDOW,
        };
        let mut process = Process::new(Some(test_launch()), backoff).unwrap();
        assert!(process.restart_timer().is_some());

        process.suppress_restarts();
        assert!(
            process.restart_timer().is_none(),
            "suppressing restarts must disarm the pending restart timer"
        );

        let program = Program::open(Path::new("/bin/true"), Vec::new()).unwrap();
        assert!(
            process.start_due(&program).is_none(),
            "start_due must not spawn a child after restarts are suppressed"
        );

        process.note_end("signal: 15 (SIGTERM)".into());
        assert!(
            process.restart_timer().is_none(),
            "exiting after suppression must not re-arm the restart timer"
        );
        assert!(
            process.start_due(&program).is_none(),
            "start_due must remain disabled after child exit during shutdown"
        );
    }
}
