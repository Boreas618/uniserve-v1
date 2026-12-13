//! The supervisor shell: the foreground process of a node's daemon, which never serves.
//!
//! `hlse serve` that becomes a node's daemon runs as two processes. The foreground process is the
//! shell ([`run`]): it keeps the process id the operator started, is the child subreaper of
//! everything below it (`PR_SET_CHILD_SUBREAPER`), holds the write end of the lifeline every
//! supervised process follows, and starts the serving process, its child, which runs the
//! deployment. The shell holds no state of the deployment; what it holds is:
//!
//! - **Its links**, Unix socket pairs whose end a process the shell serves names by
//!   [`ENVIRONMENT`] together with the shell's id and the lifeline's read end ([`inherit`]): the
//!   serving process's, and the link of each process started to serve after it
//!   ([`Shell::spawn_successor`]). A process asks on its link, one request at a time, and the
//!   shell answers each on that link before it reads the next; a link ends when its process
//!   closed it.
//! - **The processes it started on request** ([`Shell::spawn`]): the serving process's engines and
//!   its storage server's children. Each is a child of the shell, so it outlives the serving
//!   process that asked for it. The shell never reaps one on its own, only when the serving
//!   process asks ([`Shell::reap`]), because an unreaped process keeps its id, and with it the id
//!   of the session it leads, from naming another process while its supervisor still ends that
//!   session. The serving process sees such a process exit through its pidfd, which turns
//!   readable for any holder once the process exited.
//! - **Orphans**: every other process that ends up its child, reparented to it as the subreaper
//!   (a process whose parent, a serving process or an engine, ended first). On each `SIGCHLD` the
//!   shell lists its children and reaps every exited one that is neither the serving process nor
//!   one it started, so nothing else waits on it.
//!
//! The shell forwards `SIGINT` and `SIGTERM` to the serving process, which leads a session of its
//! own so that a terminal's interrupt reaches it once, through the shell. Once the serving
//! process exited, the shell reaps it and ends the way it ended; the lifeline's write end closes
//! with the shell, and every supervised process follows its lifeline to its end.
//!
//! The serving process hands the deployment over to a successor process the shell started for it
//! with a link of its own ([`Shell::spawn_successor`]); once the successor serves, the serving
//! process passes the role to it ([`Shell::pass`]) and ends. From then on the shell forwards
//! signals to the successor and ends the way the successor ends; the previous serving process,
//! an orphan of the shell then, is reaped as one. Whenever the serving process runs another image
//! than the shell's, it has the shell run that image too ([`Shell::follow`]): the shell executes
//! it in place as `serve --shell FD`, with what it holds written to the file at that descriptor
//! ([`resume`]). No stream passes through the shell, so nothing waits while it executes; its
//! children stay its children, an exited one stays unreaped, and the blocked signals stay blocked
//! across the exec.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::{CString, OsStr, OsString};
use std::io::{self, Read as _, Seek as _, Write as _};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd as _, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt as _;
use std::os::unix::net::UnixStream;
use std::os::unix::process::ExitStatusExt as _;
use std::process::ExitStatus;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::frame;

/// The environment variable through which the shell names to the serving process its link's
/// descriptor, the lifeline's read end and its own process id, as `LINK,LIFELINE,PID`.
pub const ENVIRONMENT: &str = "HLSE_SHELL";

/// The option a shell that follows another image runs as, with the descriptor of what it holds
/// (`serve --shell FD`).
pub const OPTION: &str = "shell";

/// What the serving process asks of its shell, one request at a time.
#[derive(Debug, Serialize, Deserialize)]
enum Request {
    /// Start a supervised process of the image the frame's first descriptor opens, with `args`
    /// (its `argv`, the program's name first) and exactly `environment`; each further descriptor
    /// of the frame is installed at the number of `inherit` at its position, and with `session`
    /// the process leads a session of its own.
    Spawn {
        args: Vec<OsString>,
        environment: Vec<OsString>,
        inherit: Vec<RawFd>,
        session: bool,
        /// Whether the frame's last descriptor is the shell's end of a link of the process's
        /// own, which the shell serves from then on ([`Shell::spawn_successor`]).
        link: bool,
    },
    /// Make the supervised process `pid` the serving process: the shell forwards signals to it
    /// and ends the way it ends.
    Pass { pid: u32 },
    /// Reap the supervised process `pid`, which the serving process saw exit.
    Reap { pid: u32 },
    /// Execute the image the frame's descriptor opens in place of the shell's, with `args` and
    /// `environment`; the shell appends the descriptor of what it holds to `args`.
    Follow {
        args: Vec<OsString>,
        environment: Vec<OsString>,
    },
}

/// The shell's answer to a [`Request`].
#[derive(Debug, Serialize, Deserialize)]
enum Reply {
    /// The process started, with this id; its pidfd travels with the reply.
    Spawned { pid: u32 },
    /// The process was reaped and ended with this raw wait status.
    Reaped { status: i32 },
    /// The process has not exited.
    Running,
    /// The shell runs the image it was asked to follow.
    Followed,
    /// The process is the serving process from now on.
    Passed,
    /// The request failed, for this reason; nothing changed.
    Failed { error: String },
}

/// What a shell holds as it executes the image it follows, by the descriptor numbers it keeps
/// open across the exec ([`resume`]).
#[derive(Debug, Serialize, Deserialize)]
struct Held {
    links: Vec<RawFd>,
    lifeline: RawFd,
    /// The serving process, by id and pidfd; `None` for a shell that serves a test process.
    serving: Option<(u32, RawFd)>,
    /// Every process the shell started and has not reaped, by id and pidfd.
    spawned: Vec<(u32, RawFd)>,
}

/// Bytes and descriptors received on a link and not yet taken as a frame.
#[derive(Default)]
struct Inbox {
    bytes: Vec<u8>,
    descriptors: VecDeque<OwnedFd>,
}

impl Inbox {
    /// Receives what `socket` holds once into the inbox: `false` once the peer closed.
    fn receive(&mut self, socket: BorrowedFd<'_>) -> io::Result<bool> {
        let mut buffer = [0_u8; 16 * 1024];
        let received = frame::receive_with_descriptors(socket, &mut buffer, &mut self.descriptors)?;
        self.bytes.extend_from_slice(&buffer[..received]);
        Ok(received > 0)
    }

    /// The next whole frame's payload and descriptors, once it arrived.
    fn take(&mut self) -> Option<(Vec<u8>, Vec<OwnedFd>)> {
        frame::take(&mut self.bytes, &mut self.descriptors)
    }
}

/// Upper bound on waiting for a peer socket to accept one outbound shell frame before failing
/// with [`io::ErrorKind::TimedOut`] instead of holding [`Shell::link`] indefinitely.
const SEND_FRAME_TIMEOUT: Duration = Duration::from_secs(30);

/// Writes one frame of `payload` with `descriptors` to the blocking or non-blocking `socket`,
/// polling both socket writability and an optional supervising `lifeline` with a bounded timeout
/// so a dead or stalled shell never hangs callers indefinitely.
fn send_frame(
    socket: BorrowedFd<'_>,
    lifeline: Option<BorrowedFd<'_>>,
    payload: &[u8],
    descriptors: Vec<OwnedFd>,
) -> io::Result<()> {
    let deadline = Instant::now() + SEND_FRAME_TIMEOUT;
    for mut segment in frame::segments(payload, descriptors)? {
        while !segment.sent() {
            match segment.send(socket) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "timed out waiting for supervisor shell link to accept frame",
                        ));
                    }
                    let timeout = rustix::time::Timespec {
                        tv_sec: i64::try_from(remaining.as_secs()).unwrap_or(i64::MAX),
                        tv_nsec: i64::from(remaining.subsec_nanos()),
                    };
                    if let Some(lifeline) = lifeline {
                        let mut fds = [
                            rustix::event::PollFd::new(&socket, rustix::event::PollFlags::OUT),
                            rustix::event::PollFd::new(
                                &lifeline,
                                rustix::event::PollFlags::HUP | rustix::event::PollFlags::ERR,
                            ),
                        ];
                        match rustix::event::poll(&mut fds, Some(&timeout)) {
                            Ok(_) => {
                                if !fds[1].revents().is_empty() {
                                    return Err(io::Error::new(
                                        io::ErrorKind::BrokenPipe,
                                        "supervisor shell exited while sending frame",
                                    ));
                                }
                            }
                            Err(rustix::io::Errno::INTR) => {}
                            Err(error) => return Err(error.into()),
                        }
                    } else {
                        let mut fds = [rustix::event::PollFd::new(
                            &socket,
                            rustix::event::PollFlags::OUT,
                        )];
                        match rustix::event::poll(&mut fds, Some(&timeout)) {
                            Ok(_) | Err(rustix::io::Errno::INTR) => {}
                            Err(error) => return Err(error.into()),
                        }
                    }
                }
                Err(error) => return Err(error),
            }
        }
    }
    Ok(())
}

/// A supervised process started by a [`Shell`]: seen to end through its pidfd, and reaped by the
/// shell on request.
#[derive(Debug)]
pub struct Child {
    pid: u32,
    /// Readable once the process ended.
    pidfd: Arc<OwnedFd>,
}

impl Child {
    /// Reattaches a supervised process started earlier (for example across a server checkpoint),
    /// using its `pid` and shared `pidfd`.
    #[must_use]
    pub fn from_shared(pid: u32, pidfd: Arc<OwnedFd>) -> Self {
        Self { pid, pidfd }
    }

    /// The process's id.
    #[must_use]
    pub fn id(&self) -> u32 {
        self.pid
    }

    /// The process's pidfd, readable once it ended.
    #[must_use]
    pub fn pidfd(&self) -> BorrowedFd<'_> {
        self.pidfd.as_fd()
    }

    /// The process's shared pidfd handle.
    #[must_use]
    pub fn pidfd_arc(&self) -> &Arc<OwnedFd> {
        &self.pidfd
    }

    /// Consumes this handle into its `(pid, pidfd)`.
    ///
    /// # Errors
    ///
    /// Fails only if the pidfd was cloned elsewhere and duplicating the descriptor fails.
    pub fn into_parts(self) -> io::Result<(u32, OwnedFd)> {
        let pidfd = match Arc::try_unwrap(self.pidfd) {
            Ok(fd) => fd,
            Err(shared) => shared.try_clone()?,
        };
        Ok((self.pid, pidfd))
    }

    /// Whether the process has exited (its pidfd is readable).
    #[must_use]
    pub fn has_exited(&self) -> bool {
        crate::pidfd_exited(self.pidfd.as_fd())
    }

    /// Sends `SIGKILL` to the process through its pidfd.
    ///
    /// # Errors
    ///
    /// Fails if the kernel refuses the signal (for example after the process was already reaped).
    pub fn kill(&self) -> io::Result<()> {
        rustix::process::pidfd_send_signal(self.pidfd.as_fd(), rustix::process::Signal::KILL)?;
        Ok(())
    }

    /// Has the shell reap the process once it ended: how it ended, `None` while it runs.
    ///
    /// # Errors
    ///
    /// Fails when the shell cannot be asked or does not supervise the process.
    pub fn try_wait(&self) -> io::Result<Option<ExitStatus>> {
        if !self.has_exited() {
            return Ok(None);
        }
        get()?.reap(self.pid)
    }

    /// Waits until the process ended, and has the shell reap it.
    ///
    /// # Errors
    ///
    /// Fails when the pidfd cannot be waited on or the shell cannot reap the process.
    pub fn wait(&self) -> io::Result<ExitStatus> {
        loop {
            let mut fds = [rustix::event::PollFd::new(
                &*self.pidfd,
                rustix::event::PollFlags::IN,
            )];
            match rustix::event::poll(&mut fds, None) {
                Ok(_) | Err(rustix::io::Errno::INTR) => {}
                Err(error) => return Err(error.into()),
            }
            if let Some(status) = self.try_wait()? {
                return Ok(status);
            }
        }
    }
}

/// The serving process's side of its shell.
pub struct Shell {
    pid: u32,
    /// The link, with what it received and did not take; a request holds it until its reply.
    link: Mutex<(UnixStream, Inbox)>,
    /// The lifeline's read end, which every supervised process inherits.
    lifeline: OwnedFd,
}

static SHELL: OnceLock<Shell> = OnceLock::new();

/// Takes this serving process's shell from what [`ENVIRONMENT`] names, marks its descriptors
/// close-on-exec and removes the variable, so no process this one starts reads it, and follows
/// the lifeline: the serving process ends at once when its shell ended, however it ended, as
/// every process the shell supervises does ([`crate::follow_lifeline`]). `None` when
/// the variable is unset, for a process that runs under no shell (an image a daemon of an earlier
/// handoff format executed, which refuses that handoff). Call it once, while the process is
/// single-threaded.
///
/// # Errors
///
/// Fails when the variable does not name the shell's descriptors and id, or they are not open.
pub fn inherit() -> io::Result<Option<&'static Shell>> {
    let Some(named) = std::env::var_os(ENVIRONMENT) else {
        return Ok(None);
    };
    let named = named.to_string_lossy().into_owned();
    let malformed = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{ENVIRONMENT}={named} does not name LINK,LIFELINE,PID"),
        )
    };
    let fields: Vec<&str> = named.split(',').collect();
    let [link, lifeline, pid] = fields.as_slice() else {
        return Err(malformed());
    };
    let link: RawFd = link.parse().map_err(|_| malformed())?;
    let lifeline: RawFd = lifeline.parse().map_err(|_| malformed())?;
    let pid: u32 = pid.parse().map_err(|_| malformed())?;
    let link = UnixStream::from(crate::take_inherited_fd(link)?);
    let lifeline = crate::take_inherited_fd(lifeline)?;
    crate::os::remove_env_if_single_threaded(ENVIRONMENT);
    crate::follow_lifeline(lifeline.try_clone()?)?;
    install(Shell {
        pid,
        link: Mutex::new((link, Inbox::default())),
        lifeline,
    })
    .map(Some)
}

/// Makes `shell` this process's shell.
fn install(shell: Shell) -> io::Result<&'static Shell> {
    SHELL
        .set(shell)
        .map_err(|_| io::Error::other("this process has its shell already"))?;
    get()
}

/// This process's shell ([`inherit`]).
///
/// # Errors
///
/// Fails when this process took no shell.
pub fn get() -> io::Result<&'static Shell> {
    SHELL.get().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "this process runs under no supervisor shell",
        )
    })
}

/// The id of the process the operator knows this service by: its shell's when it runs under one,
/// which keeps its id across every image the serving process runs, and its own otherwise.
pub fn process_id() -> u32 {
    SHELL.get().map_or_else(std::process::id, |shell| shell.pid)
}

impl Shell {
    /// The shell's process id: the foreground `hlse serve`.
    pub fn pid(&self) -> u32 {
        self.pid
    }

    /// The lifeline's read end, which every supervised process inherits and follows.
    pub fn lifeline(&self) -> BorrowedFd<'_> {
        self.lifeline.as_fd()
    }

    /// Has the shell start `command` of the executable `image` opens, as a supervised [`Child`]:
    /// its id and its pidfd, which turns readable once it exited ([`Child::try_wait`],
    /// [`Shell::reap`]).
    ///
    /// # Errors
    ///
    /// Fails when the link fails or the shell cannot start the process, with its reason.
    pub fn spawn(&self, image: BorrowedFd<'_>, command: Command) -> io::Result<Child> {
        let mut descriptors = vec![image.try_clone_to_owned()?];
        let mut inherit = Vec::with_capacity(command.inherit.len());
        for (inherited, number) in command.inherit {
            // The process gets each descriptor at the number the command states, which is what
            // the caller named to it; the copy that travels to the shell has a number of its own.
            let descriptor = match inherited {
                Inherited::Owned(descriptor) => descriptor,
                Inherited::Borrowed(number) => {
                    // SAFETY: the caller keeps a borrowed descriptor open until the spawn
                    // returned (`Command::inherit`), and this is the spawn.
                    let borrowed = unsafe { BorrowedFd::borrow_raw(number) };
                    borrowed.try_clone_to_owned()?
                }
            };
            inherit.push(number);
            descriptors.push(descriptor);
        }
        let link = command.link.is_some();
        descriptors.extend(command.link);
        let request = Request::Spawn {
            args: command.args,
            environment: environment(command.environment),
            inherit,
            session: command.session,
            link,
        };
        match self.call(&request, descriptors)? {
            (Reply::Spawned { pid }, mut descriptors) if descriptors.len() == 1 => Ok(Child {
                pid,
                pidfd: Arc::new(descriptors.remove(0)),
            }),
            (reply, _) => Err(refused(reply)),
        }
    }

    /// Has the shell reap the supervised process `pid`: how it ended, or `None` while it runs.
    ///
    /// # Errors
    ///
    /// Fails when the link fails or the shell started no such process or reaped it already.
    pub fn reap(&self, pid: u32) -> io::Result<Option<ExitStatus>> {
        match self.call(&Request::Reap { pid }, Vec::new())? {
            (Reply::Reaped { status }, _) => Ok(Some(ExitStatus::from_raw(status))),
            (Reply::Running, _) => Ok(None),
            (reply, _) => Err(refused(reply)),
        }
    }

    /// Has the shell start `command` of the executable `image` opens as a process that may serve
    /// after this one: a supervised process ([`Shell::spawn`]) with a link of its own to the
    /// shell and the lifeline's read end, which [`ENVIRONMENT`] names to it, so it takes this
    /// shell with [`inherit`] as the serving process does. It asks on its link from its start;
    /// it becomes the serving process once this one passes the role to it ([`Shell::pass`]).
    ///
    /// # Errors
    ///
    /// Fails when the link cannot be made, the link to the shell fails or the shell cannot start
    /// the process.
    pub fn spawn_successor(
        &self,
        image: BorrowedFd<'_>,
        mut command: Command,
    ) -> io::Result<Child> {
        let (shells, theirs) = UnixStream::pair()?;
        let named = format!(
            "{},{},{}",
            theirs.as_raw_fd(),
            self.lifeline.as_raw_fd(),
            self.pid
        );
        command
            .env(ENVIRONMENT, named)
            .inherit(self.lifeline.as_fd())
            .inherit_owned(OwnedFd::from(theirs));
        command.link = Some(OwnedFd::from(shells));
        self.spawn(image, command)
    }

    /// Makes the supervised process `pid`, which this serving process started with
    /// [`Shell::spawn_successor`], the serving process: the shell forwards its signals to it and
    /// ends the way it ends. This process serves nothing afterwards and ends; the shell reaps it
    /// as an orphan.
    ///
    /// # Errors
    ///
    /// Fails when the link fails or the shell started no such process.
    pub fn pass(&self, pid: u32) -> io::Result<()> {
        match self.call(&Request::Pass { pid }, Vec::new())? {
            (Reply::Passed, _) => Ok(()),
            (reply, _) => Err(refused(reply)),
        }
    }

    /// Has the shell execute `args` of the image `image` opens in place of its own, keeping
    /// everything it holds; `args` name the program and the options before `--shell` ([`OPTION`]),
    /// which the shell appends with the descriptor of what it holds, for the image to go on as
    /// the shell ([`resume`]). Returns once the new image runs.
    ///
    /// # Errors
    ///
    /// Fails when the link fails or the shell cannot execute the image; the shell goes on with
    /// its own image then.
    pub fn follow(&self, image: BorrowedFd<'_>, args: Vec<OsString>) -> io::Result<()> {
        let request = Request::Follow {
            args,
            environment: environment(BTreeMap::new()),
        };
        match self.call(&request, vec![image.try_clone_to_owned()?])? {
            (Reply::Followed, _) => Ok(()),
            (reply, _) => Err(refused(reply)),
        }
    }

    /// Sends `request` with `descriptors` and waits for its reply.
    fn call(
        &self,
        request: &Request,
        descriptors: Vec<OwnedFd>,
    ) -> io::Result<(Reply, Vec<OwnedFd>)> {
        let payload = crate::msgpack::encode(request)?;
        let mut guard = crate::lock(&self.link);
        let (link, inbox) = &mut *guard;
        send_frame(
            link.as_fd(),
            Some(self.lifeline.as_fd()),
            &payload,
            descriptors,
        )?;
        loop {
            if let Some((payload, descriptors)) = inbox.take() {
                return Ok((crate::msgpack::decode(&payload)?, descriptors));
            }
            if !inbox.receive(link.as_fd())? {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "the supervisor shell closed its link",
                ));
            }
        }
    }
}

/// The error a reply other than the one asked for states.
fn refused(reply: Reply) -> io::Error {
    match reply {
        Reply::Failed { error } => io::Error::other(error),
        other => io::Error::other(format!("the supervisor shell replied {other:?}")),
    }
}

/// This process's environment with `overrides` applied (a value of `None` removes the variable),
/// as `NAME=VALUE` entries.
fn environment(overrides: BTreeMap<OsString, Option<OsString>>) -> Vec<OsString> {
    let mut variables: BTreeMap<OsString, OsString> = std::env::vars_os().collect();
    variables.remove(OsStr::new(ENVIRONMENT));
    for (name, value) in overrides {
        match value {
            Some(value) => variables.insert(name, value),
            None => variables.remove(&name),
        };
    }
    variables
        .into_iter()
        .map(|(name, value)| {
            let mut entry = name;
            entry.push("=");
            entry.push(value);
            entry
        })
        .collect()
}

/// A supervised process for the shell to start ([`Shell::spawn`]): its arguments, its
/// environment (the serving process's, with the changes stated), the descriptors it inherits at
/// their numbers, and whether it leads a session of its own. Its standard streams are the
/// shell's unless the command states one.
pub struct Command {
    args: Vec<OsString>,
    environment: BTreeMap<OsString, Option<OsString>>,
    /// Each descriptor with the number the process gets it at.
    inherit: Vec<(Inherited, RawFd)>,
    session: bool,
    /// The shell's end of the process's own link ([`Shell::spawn_successor`]).
    link: Option<OwnedFd>,
}

/// A descriptor a [`Command`] has its process inherit.
enum Inherited {
    /// One the caller keeps open until the spawn returned.
    Borrowed(RawFd),
    /// One the command owns, which closes once the request carried it to the shell.
    Owned(OwnedFd),
}

impl Command {
    /// A process run as `program`, its `argv[0]`.
    pub fn new(program: impl Into<OsString>) -> Self {
        Self {
            args: vec![program.into()],
            environment: BTreeMap::new(),
            inherit: Vec::new(),
            session: false,
            link: None,
        }
    }

    /// Appends an argument.
    pub fn arg(&mut self, arg: impl Into<OsString>) -> &mut Self {
        self.args.push(arg.into());
        self
    }

    /// Appends arguments.
    pub fn args<I, S>(&mut self, args: I) -> &mut Self
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        self.args.extend(args.into_iter().map(Into::into));
        self
    }

    /// Sets an environment variable of the process.
    pub fn env(&mut self, name: impl Into<OsString>, value: impl Into<OsString>) -> &mut Self {
        self.environment.insert(name.into(), Some(value.into()));
        self
    }

    /// Sets environment variables of the process.
    pub fn envs<I, K, V>(&mut self, variables: I) -> &mut Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<OsString>,
        V: Into<OsString>,
    {
        for (name, value) in variables {
            self.env(name, value);
        }
        self
    }

    /// Removes an environment variable from the process's environment.
    pub fn env_remove(&mut self, name: impl Into<OsString>) -> &mut Self {
        self.environment.insert(name.into(), None);
        self
    }

    /// Has the process inherit `descriptor` at this process's number of it, which the caller
    /// names to the process on its command line or in its environment; the caller keeps it open
    /// until the spawn returned.
    pub fn inherit(&mut self, descriptor: BorrowedFd<'_>) -> &mut Self {
        let number = descriptor.as_raw_fd();
        self.inherit.push((Inherited::Borrowed(number), number));
        self
    }

    /// Has the process inherit `descriptor` at its own number, which the caller names to the
    /// process; this process's copy closes once the request was sent.
    pub fn inherit_owned(&mut self, descriptor: OwnedFd) -> &mut Self {
        let number = descriptor.as_raw_fd();
        self.inherit.push((Inherited::Owned(descriptor), number));
        self
    }

    /// Has the process read `file` as its standard input.
    pub fn stdin(&mut self, file: OwnedFd) -> &mut Self {
        self.inherit.push((Inherited::Owned(file), 0));
        self
    }

    /// Has the process lead a session, and so a process group, of its own.
    pub fn session(&mut self) -> &mut Self {
        self.session = true;
        self
    }
}

impl crate::ProcessCommand for Command {
    fn arg(&mut self, arg: &OsStr) -> &mut Self {
        Command::arg(self, arg)
    }

    fn env(&mut self, name: &OsStr, value: &OsStr) -> &mut Self {
        Command::env(self, name, value)
    }

    fn env_remove(&mut self, name: &OsStr) -> &mut Self {
        Command::env_remove(self, name)
    }

    fn inherit(&mut self, descriptor: BorrowedFd<'_>) -> &mut Self {
        Command::inherit(self, descriptor)
    }

    fn inherit_owned(&mut self, descriptor: OwnedFd) -> &mut Self {
        Command::inherit_owned(self, descriptor)
    }
}

/// `clone3`'s arguments (`struct clone_args` of `linux/sched.h`, the size of version 2), which
/// the `libc` crate does not bind.
#[repr(C)]
#[derive(Default)]
struct CloneArgs {
    flags: u64,
    pidfd: u64,
    child_tid: u64,
    parent_tid: u64,
    exit_signal: u64,
    stack: u64,
    stack_size: u64,
    tls: u64,
    set_tid: u64,
    set_tid_size: u64,
    cgroup: u64,
}

/// `CLONE_PIDFD` of `linux/sched.h`.
const CLONE_PIDFD: u64 = 0x1000;

/// Starts `args` of the executable `image` opens with exactly `environment` as a child of this
/// process, each descriptor of `inherit` installed at its number and leading
/// a session of its own with `session`: its id and pidfd.
///
/// The child is a copy of this single-threaded process; until it executes the image it only
/// makes system calls, on memory prepared before the copy.
fn spawn_child(
    image: &OwnedFd,
    args: &[OsString],
    environment: &[OsString],
    inherit: &[(OwnedFd, RawFd)],
    session: bool,
) -> io::Result<(u32, OwnedFd)> {
    let cstrings = |values: &[OsString]| {
        values
            .iter()
            .map(|value| CString::new(value.as_bytes()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "an argument holds a NUL"))
    };
    let argv = cstrings(args)?;
    let envp = cstrings(environment)?;
    let mut argv_pointers: Vec<*const libc::c_char> = argv.iter().map(|arg| arg.as_ptr()).collect();
    argv_pointers.push(std::ptr::null());
    let mut envp_pointers: Vec<*const libc::c_char> =
        envp.iter().map(|entry| entry.as_ptr()).collect();
    envp_pointers.push(std::ptr::null());

    // The child reports a failure before its image runs as its errno on this pipe; an image that
    // runs closes it (close-on-exec), which the parent reads as success.
    let (failure_read, failure_write) = crate::pipe_cloexec()?;
    // Every descriptor the child moves goes above every number it uses first, so installing one
    // never overwrites another that is still to be installed.
    let floor = inherit
        .iter()
        .flat_map(|(descriptor, number)| [descriptor.as_raw_fd(), *number])
        .chain([image.as_raw_fd(), failure_write.as_raw_fd()])
        .max()
        .unwrap_or(2)
        + 1;
    // A script's interpreter opens the script through the descriptor the kernel names to it
    // (`/dev/fd/N`), so a script image stays open across the exec; a binary image is closed by it.
    let script = is_script(image);
    let sources: Vec<RawFd> = inherit
        .iter()
        .map(|(descriptor, _)| descriptor.as_raw_fd())
        .collect();
    let targets: Vec<RawFd> = inherit.iter().map(|(_, number)| *number).collect();
    let mut moved: Vec<RawFd> = vec![-1; inherit.len()];

    let mut pidfd: RawFd = -1;
    let mut clone = CloneArgs {
        flags: CLONE_PIDFD,
        pidfd: std::ptr::from_mut(&mut pidfd) as u64,
        exit_signal: libc::SIGCHLD as u64,
        ..CloneArgs::default()
    };
    // SAFETY: `clone3` with no `CLONE_VM` copies this single-threaded process; the arguments are
    // a valid `clone_args` of the size passed.
    let pid = unsafe {
        libc::syscall(
            libc::SYS_clone3,
            std::ptr::from_mut(&mut clone),
            std::mem::size_of::<CloneArgs>(),
        )
    };
    if pid == -1 {
        return Err(io::Error::last_os_error());
    }
    if pid == 0 {
        // SAFETY: this is the copy, which runs `child` until the image replaces it.
        unsafe {
            child(
                image.as_raw_fd(),
                script,
                failure_write.as_raw_fd(),
                floor,
                &sources,
                &targets,
                &mut moved,
                session,
                argv_pointers.as_ptr(),
                envp_pointers.as_ptr(),
            )
        }
    }
    drop(failure_write);
    // SAFETY: `clone3` returned the new process's pidfd at `pidfd`, which this process owns.
    let pidfd = unsafe { OwnedFd::from_raw_fd(pidfd) };
    let pid = u32::try_from(pid).map_err(|_| io::Error::other("clone3 returned no process id"))?;

    let mut errno = [0_u8; 4];
    let mut failure = std::fs::File::from(failure_read);
    let read = loop {
        match failure.read(&mut errno) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            read => break read?,
        }
    };
    if read == errno.len() {
        // The child failed before its image ran and exited at once: reap it here.
        let _ = wait(&pidfd, 0);
        return Err(io::Error::from_raw_os_error(i32::from_ne_bytes(errno)));
    }
    Ok((pid, pidfd))
}

/// The child's side of [`spawn_child`]: unblocks every signal, installs the inherited
/// descriptors, leads a session when asked, and executes the image, or reports its errno on
/// `failure` and exits.
///
/// # Safety
///
/// Call only in the copy `clone3` made of this single-threaded process, with pointers to memory
/// prepared before the copy; it makes only async-signal-safe system calls.
#[expect(
    clippy::too_many_arguments,
    reason = "every value is prepared before the copy"
)]
unsafe fn child(
    image: RawFd,
    script: bool,
    failure: RawFd,
    floor: RawFd,
    sources: &[RawFd],
    targets: &[RawFd],
    moved: &mut [RawFd],
    session: bool,
    argv: *const *const libc::c_char,
    envp: *const *const libc::c_char,
) -> ! {
    let fail = |failure: RawFd| -> ! {
        // SAFETY: `__errno_location` is the calling thread's errno; `write` and `_exit` are
        // async-signal-safe.
        unsafe {
            let errno = *libc::__errno_location();
            let bytes = errno.to_ne_bytes();
            libc::write(failure, bytes.as_ptr().cast(), bytes.len());
            libc::_exit(127)
        }
    };
    // SAFETY: every call below is async-signal-safe and takes descriptors of this process or
    // memory prepared before the copy.
    unsafe {
        // The shell blocks the signals it reads from its signalfd; the process starts with none
        // blocked.
        let mut none: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut none);
        libc::sigprocmask(libc::SIG_SETMASK, &none, std::ptr::null_mut());

        let duplicate = if script {
            libc::F_DUPFD
        } else {
            libc::F_DUPFD_CLOEXEC
        };
        let image = libc::fcntl(image, duplicate, floor);
        let failure = match libc::fcntl(failure, libc::F_DUPFD_CLOEXEC, floor) {
            -1 => failure,
            moved => moved,
        };
        if image == -1 {
            fail(failure);
        }
        for (slot, &source) in moved.iter_mut().zip(sources) {
            *slot = libc::fcntl(source, libc::F_DUPFD_CLOEXEC, floor);
            if *slot == -1 {
                fail(failure);
            }
        }
        // `dup2` leaves the installed descriptor open across the exec.
        for (&source, &target) in moved.iter().zip(targets) {
            if libc::dup2(source, target) == -1 {
                fail(failure);
            }
        }
        if session && libc::setsid() == -1 {
            fail(failure);
        }
        libc::fexecve(image, argv, envp);
        fail(failure)
    }
}

/// Whether the executable `image` opens is a script (`#!`), which the kernel runs by its
/// interpreter; read without moving the descriptor's offset.
fn is_script(image: &OwnedFd) -> bool {
    let mut magic = [0_u8; 2];
    matches!(rustix::io::pread(image, &mut magic, 0), Ok(2)) && magic == *b"#!"
}

/// Waits for the child `pidfd` names, reaping it unless
/// `options` holds `WNOWAIT`: its raw wait status, or `None` while it runs. Never blocks.
fn wait(pidfd: &OwnedFd, options: libc::c_int) -> io::Result<Option<i32>> {
    loop {
        // SAFETY: a zeroed siginfo is valid; `waitid` fills it when the child changed state.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: the call takes a pidfd of a child of this process and the siginfo above.
        let waited = unsafe {
            libc::waitid(
                libc::P_PIDFD,
                pidfd.as_raw_fd() as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOHANG | options,
            )
        };
        if waited == -1 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error);
        }
        // SAFETY: `waitid` filled the child fields, or left them zero when it had not exited.
        let (pid, status) = unsafe { (info.si_pid(), info.si_status()) };
        if pid == 0 {
            return Ok(None);
        }
        return Ok(Some(raw_status(info.si_code, status)));
    }
}

/// The raw wait status the kernel encodes for a child that ended as `code` states with `status`:
/// the exit code in the second byte, or the terminating signal in the low seven bits with the
/// core flag beside them.
fn raw_status(code: libc::c_int, status: libc::c_int) -> i32 {
    match code {
        libc::CLD_EXITED => (status & 0xff) << 8,
        libc::CLD_DUMPED => (status & 0x7f) | 0x80,
        _ => status & 0x7f,
    }
}

/// Reaps every orphan that exited: each child of the shell other than the serving process and
/// the processes it started on request, which are left for the serving process to reap. The
/// shell's children are listed by every task of the shell (`/proc/self/task/*/children`); a child
/// still running is left alone.
fn reap_orphans(serving: Option<u32>, spawned: &BTreeMap<u32, OwnedFd>) {
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
        return;
    };
    for task in tasks.flatten() {
        let Ok(children) = std::fs::read_to_string(task.path().join("children")) else {
            continue;
        };
        for pid in children
            .split_whitespace()
            .filter_map(|pid| pid.parse::<u32>().ok())
        {
            if Some(pid) == serving || spawned.contains_key(&pid) {
                continue;
            }
            // SAFETY: a zeroed siginfo is valid; `waitid` fills it when the child exited.
            let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
            // SAFETY: the call names a child of this process by its id, which no other process
            // takes while it is unreaped, and takes the siginfo above.
            unsafe {
                libc::waitid(
                    libc::P_PID,
                    pid as libc::id_t,
                    &mut info,
                    libc::WEXITED | libc::WNOHANG,
                )
            };
        }
    }
}

/// The signals the shell takes through its signalfd, blocked for every other way.
fn shell_signals() -> libc::sigset_t {
    // SAFETY: a zeroed sigset is valid storage for `sigemptyset`.
    let mut set: libc::sigset_t = unsafe { std::mem::zeroed() };
    // SAFETY: `set` is a sigset this function owns.
    unsafe {
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGCHLD);
        libc::sigaddset(&mut set, libc::SIGINT);
        libc::sigaddset(&mut set, libc::SIGTERM);
    }
    set
}

/// Blocks the shell's signals and opens the signalfd it reads them from.
fn signal_descriptor() -> io::Result<OwnedFd> {
    let set = shell_signals();
    // SAFETY: `set` is a valid sigset; blocking signals changes no memory.
    if unsafe { libc::sigprocmask(libc::SIG_BLOCK, &set, std::ptr::null_mut()) } == -1 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a new signalfd of a valid sigset.
    let descriptor = unsafe { libc::signalfd(-1, &set, libc::SFD_CLOEXEC | libc::SFD_NONBLOCK) };
    if descriptor == -1 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `signalfd` returned a new descriptor this process owns.
    Ok(unsafe { OwnedFd::from_raw_fd(descriptor) })
}

/// The shell's state while it supervises.
struct Supervising {
    /// Every link the shell serves, the serving process's and its successors'.
    links: Vec<Link>,
    /// The lifeline's write end, which closes with the shell.
    lifeline: OwnedFd,
    serving: Option<(u32, OwnedFd)>,
    spawned: BTreeMap<u32, OwnedFd>,
    signals: OwnedFd,
}

/// A link the shell serves: its end, and what it received and did not take yet.
struct Link {
    stream: UnixStream,
    inbox: Inbox,
}

impl Link {
    /// The shell's end `stream` of a link, made non-blocking.
    fn new(stream: UnixStream) -> io::Result<Self> {
        stream.set_nonblocking(true)?;
        Ok(Self {
            stream,
            inbox: Inbox::default(),
        })
    }
}

/// How a shell's supervision ended.
pub enum Ended {
    /// The serving process ended, the way this status states; the shell ends the same way
    /// ([`end_like`]).
    Serving(ExitStatus),
    /// The test process that held the link closed it.
    Closed,
}

/// Runs as the foreground process of a node's daemon: makes this process the subreaper of what it
/// starts and the holder of the lifeline's write end, starts `args` of this process's own image
/// as the serving process, which inherits each descriptor of `inherit` at its number and reads
/// its link from [`ENVIRONMENT`], and supervises until the serving process ended ([`Ended`]).
///
/// # Errors
///
/// Fails when the shell cannot set itself up or start the serving process.
pub fn run(args: Vec<OsString>, inherit: Vec<RawFd>) -> io::Result<Ended> {
    // SAFETY: `prctl(PR_SET_CHILD_SUBREAPER)` changes this process's attribute only.
    if unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) } == -1 {
        return Err(io::Error::last_os_error());
    }
    let signals = signal_descriptor()?;
    let lifeline = crate::ParentDeathPipe::new()?;
    let (link, serving_link) = UnixStream::pair()?;
    let image = std::fs::File::open("/proc/self/exe")?;

    let named = format!(
        "{},{},{}",
        serving_link.as_raw_fd(),
        lifeline.read.as_raw_fd(),
        std::process::id()
    );
    let mut environment = BTreeMap::new();
    environment.insert(OsString::from(ENVIRONMENT), Some(OsString::from(named)));
    // The serving process gets its link and the lifeline's read end at the numbers the variable
    // names, which are the shell's own numbers of them, and each inherited descriptor at its
    // number; the shell keeps none of them.
    let mut installed: Vec<(OwnedFd, RawFd)> = Vec::with_capacity(2 + inherit.len());
    let link_number = serving_link.as_raw_fd();
    installed.push((OwnedFd::from(serving_link), link_number));
    let lifeline_number = lifeline.read.as_raw_fd();
    installed.push((lifeline.read, lifeline_number));
    for number in inherit {
        installed.push((crate::take_inherited_fd(number)?, number));
    }
    let (pid, pidfd) = spawn_child(
        &OwnedFd::from(image),
        &args,
        &self::environment(environment),
        &installed,
        true,
    )?;
    drop(installed);
    supervise(Supervising {
        links: vec![Link::new(link)?],
        lifeline: lifeline.write,
        serving: Some((pid, pidfd)),
        spawned: BTreeMap::new(),
        signals,
    })
}

/// Goes on as the shell whose previous image wrote what it holds to the file at `held`
/// ([`Shell::follow`]), and tells the serving process it runs this image.
///
/// # Errors
///
/// Fails when the file does not read as what a shell holds.
pub fn resume(held: RawFd) -> io::Result<Ended> {
    let mut file = std::fs::File::from(crate::take_inherited_fd(held)?);
    file.rewind()?;
    let mut encoded = Vec::new();
    file.read_to_end(&mut encoded)?;
    let held: Held = crate::msgpack::decode(&encoded)?;
    let take = |number: RawFd| crate::take_inherited_fd(number);
    let links = held
        .links
        .iter()
        .map(|&number| Link::new(UnixStream::from(take(number)?)))
        .collect::<io::Result<Vec<_>>>()?;
    let mut supervising = Supervising {
        links,
        lifeline: take(held.lifeline)?,
        serving: held
            .serving
            .map(|(pid, pidfd)| take(pidfd).map(|pidfd| (pid, pidfd)))
            .transpose()?,
        spawned: held
            .spawned
            .into_iter()
            .map(|(pid, pidfd)| take(pidfd).map(|pidfd| (pid, pidfd)))
            .collect::<io::Result<_>>()?,
        signals: signal_descriptor()?,
    };
    // The follow was asked on the serving process's link, the first.
    supervising.reply(0, &Reply::Followed, Vec::new())?;
    supervise(supervising)
}

/// Supervises until the serving process ended, or the link closed for a shell with no serving
/// process.
fn supervise(mut shell: Supervising) -> io::Result<Ended> {
    use rustix::event::{PollFd, PollFlags, poll};

    loop {
        let (signals, ready, serving) = {
            let mut fds = vec![PollFd::new(&shell.signals, PollFlags::IN)];
            fds.extend(
                shell
                    .links
                    .iter()
                    .map(|link| PollFd::new(&link.stream, PollFlags::IN)),
            );
            if let Some((_, pidfd)) = &shell.serving {
                fds.push(PollFd::new(pidfd, PollFlags::IN));
            }
            match poll(&mut fds, None) {
                Ok(_) | Err(rustix::io::Errno::INTR) => {}
                Err(error) => return Err(error.into()),
            }
            let ready = |index: usize| fds.get(index).is_some_and(|fd| !fd.revents().is_empty());
            let links: Vec<usize> = (0..shell.links.len())
                .filter(|index| ready(1 + index))
                .collect();
            (ready(0), links, ready(1 + shell.links.len()))
        };
        if signals {
            shell.take_signals();
        }
        // Served from the last, so a link that closed leaves without moving the ones before it.
        for index in ready.into_iter().rev() {
            if !shell.serve_link(index)? {
                shell.links.remove(index);
            }
        }
        if shell.links.is_empty() && shell.serving.is_none() {
            return Ok(Ended::Closed);
        }
        if serving
            && let Some((_, pidfd)) = &shell.serving
            && let Some(status) = wait(pidfd, 0)?
        {
            return Ok(Ended::Serving(ExitStatus::from_raw(status)));
        }
    }
}

impl Supervising {
    /// Reads every pending signal: reaps orphans on `SIGCHLD` and forwards `SIGINT` and
    /// `SIGTERM` to the serving process.
    fn take_signals(&mut self) {
        loop {
            // SAFETY: a zeroed siginfo record is valid storage for a read.
            let mut info: libc::signalfd_siginfo = unsafe { std::mem::zeroed() };
            let size = std::mem::size_of::<libc::signalfd_siginfo>();
            // SAFETY: the read fills at most `size` bytes of `info`.
            let read = unsafe {
                libc::read(
                    self.signals.as_raw_fd(),
                    std::ptr::from_mut(&mut info).cast(),
                    size,
                )
            };
            if read != size as isize {
                return;
            }
            let signal = info.ssi_signo as libc::c_int;
            if signal == libc::SIGCHLD {
                reap_orphans(self.serving.as_ref().map(|(pid, _)| *pid), &self.spawned);
            } else if let Some((_, pidfd)) = &self.serving {
                // SAFETY: a signal to the process the pidfd names, a child of this process.
                unsafe {
                    libc::syscall(
                        libc::SYS_pidfd_send_signal,
                        pidfd.as_raw_fd(),
                        signal,
                        std::ptr::null::<libc::siginfo_t>(),
                        0,
                    );
                }
            }
        }
    }

    /// Reads the link at `index` and answers every whole request on it: `false` once it closed.
    fn serve_link(&mut self, index: usize) -> io::Result<bool> {
        let open = loop {
            let link = &mut self.links[index];
            match link.inbox.receive(link.stream.as_fd()) {
                Ok(true) => {}
                Ok(false) => break false,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break true,
                Err(error) => return Err(error),
            }
        };
        while let Some((payload, descriptors)) = self.links[index].inbox.take() {
            let request: Request = crate::msgpack::decode(&payload)?;
            self.answer(index, request, descriptors)?;
        }
        Ok(open)
    }

    /// Replies `reply` with `descriptors` on the link at `index`.
    fn reply(&mut self, index: usize, reply: &Reply, descriptors: Vec<OwnedFd>) -> io::Result<()> {
        send_frame(
            self.links[index].stream.as_fd(),
            None,
            &crate::msgpack::encode(reply)?,
            descriptors,
        )
    }

    /// Carries out `request`, whose frame carried `descriptors` on the link at `index`, and
    /// replies on that link.
    fn answer(
        &mut self,
        index: usize,
        request: Request,
        mut descriptors: Vec<OwnedFd>,
    ) -> io::Result<()> {
        let failed = |error: String| Reply::Failed { error };
        match request {
            Request::Spawn {
                args,
                environment,
                inherit,
                session,
                link,
            } => {
                if descriptors.len() != inherit.len() + 1 + usize::from(link) {
                    let error = "a spawn's descriptors do not match its numbers".to_owned();
                    return self.reply(index, &failed(error), Vec::new());
                }
                let image = descriptors.remove(0);
                let own_link = if link { descriptors.pop() } else { None };
                let installed: Vec<(OwnedFd, RawFd)> =
                    descriptors.into_iter().zip(inherit).collect();
                match spawn_child(&image, &args, &environment, &installed, session) {
                    Ok((pid, pidfd)) => {
                        let theirs = pidfd.try_clone()?;
                        self.spawned.insert(pid, pidfd);
                        if let Some(own_link) = own_link {
                            self.links.push(Link::new(UnixStream::from(own_link))?);
                        }
                        self.reply(index, &Reply::Spawned { pid }, vec![theirs])
                    }
                    Err(error) => {
                        let error = format!("starting {:?}: {error}", args.first());
                        self.reply(index, &failed(error), Vec::new())
                    }
                }
            }
            Request::Pass { pid } => {
                let reply = match self.spawned.remove(&pid) {
                    Some(pidfd) => {
                        // The previous serving process is an orphan from now on, reaped as one
                        // once it exited.
                        self.serving = Some((pid, pidfd));
                        Reply::Passed
                    }
                    None => failed(format!("the shell started no unreaped process {pid}")),
                };
                self.reply(index, &reply, Vec::new())
            }
            Request::Reap { pid } => {
                let reply = match self.spawned.get(&pid).map(|pidfd| wait(pidfd, 0)) {
                    Some(Ok(Some(status))) => {
                        self.spawned.remove(&pid);
                        Reply::Reaped { status }
                    }
                    Some(Ok(None)) => Reply::Running,
                    Some(Err(error)) => Reply::Failed {
                        error: format!("reaping process {pid}: {error}"),
                    },
                    None => Reply::Failed {
                        error: format!("the shell started no unreaped process {pid}"),
                    },
                };
                self.reply(index, &reply, Vec::new())
            }
            Request::Follow { args, environment } => {
                let Some(image) = descriptors.pop() else {
                    let error = "a follow carries no image".to_owned();
                    return self.reply(index, &failed(error), Vec::new());
                };
                let error = self.follow(index, &image, args, &environment);
                let error = format!("executing the image to follow: {error}");
                self.reply(index, &failed(error), Vec::new())
            }
        }
    }

    /// Executes `args` of `image` in place of this image with what the shell holds written to a
    /// file whose descriptor it appends to `args`; returns only the failure, after which the
    /// shell goes on as it was.
    /// The link at `index` asked for the follow; the followed image replies on it, so it is the
    /// first link the image holds ([`resume`]).
    fn follow(
        &self,
        index: usize,
        image: &OwnedFd,
        mut args: Vec<OsString>,
        environment: &[OsString],
    ) -> io::Error {
        let asking = self.links[index].stream.as_raw_fd();
        let links = std::iter::once(asking)
            .chain(
                self.links
                    .iter()
                    .map(|link| link.stream.as_raw_fd())
                    .filter(|&number| number != asking),
            )
            .collect();
        let held = Held {
            links,
            lifeline: self.lifeline.as_raw_fd(),
            serving: self
                .serving
                .as_ref()
                .map(|(pid, pidfd)| (*pid, pidfd.as_raw_fd())),
            spawned: self
                .spawned
                .iter()
                .map(|(pid, pidfd)| (*pid, pidfd.as_raw_fd()))
                .collect(),
        };
        let written = (|| -> io::Result<OwnedFd> {
            let file = crate::memfd(c"hlse-shell")?;
            let mut writer = std::fs::File::from(file);
            writer.write_all(&crate::msgpack::encode(&held)?)?;
            Ok(OwnedFd::from(writer))
        })();
        let file = match written {
            Ok(file) => file,
            Err(error) => return error,
        };
        args.push(OsString::from(format!("--{OPTION}")));
        args.push(OsString::from(file.as_raw_fd().to_string()));
        let mut kept: Vec<RawFd> = held.links.clone();
        kept.extend([held.lifeline, file.as_raw_fd()]);
        kept.extend(held.serving.map(|(_, pidfd)| pidfd));
        kept.extend(held.spawned.iter().map(|(_, pidfd)| *pidfd));
        let set_cloexec = |on: bool| {
            for &number in &kept {
                // SAFETY: each number is a descriptor this shell holds open.
                unsafe {
                    libc::fcntl(number, libc::F_SETFD, if on { libc::FD_CLOEXEC } else { 0 })
                };
            }
        };
        let cstrings = |values: &[OsString]| -> io::Result<Vec<CString>> {
            values
                .iter()
                .map(|value| CString::new(value.as_bytes()))
                .collect::<Result<_, _>>()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "an argument holds a NUL"))
        };
        let (argv, envp) = match (cstrings(&args), cstrings(environment)) {
            (Ok(argv), Ok(envp)) => (argv, envp),
            (Err(error), _) | (_, Err(error)) => return error,
        };
        let mut argv_pointers: Vec<*const libc::c_char> =
            argv.iter().map(|arg| arg.as_ptr()).collect();
        argv_pointers.push(std::ptr::null());
        let mut envp_pointers: Vec<*const libc::c_char> =
            envp.iter().map(|entry| entry.as_ptr()).collect();
        envp_pointers.push(std::ptr::null());
        set_cloexec(false);
        // SAFETY: `fexecve` with null-terminated argument and environment arrays; it returns only
        // on failure.
        unsafe {
            libc::fexecve(
                image.as_raw_fd(),
                argv_pointers.as_ptr(),
                envp_pointers.as_ptr(),
            )
        };
        let error = io::Error::last_os_error();
        set_cloexec(true);
        error
    }
}

/// Ends this process the way `status` states a process ended: with its exit code, or by its
/// terminating signal.
pub fn end_like(status: ExitStatus) -> ! {
    if let Some(signal) = status.signal() {
        // SAFETY: restoring a signal's default action, unblocking it and raising it ends this
        // process by that signal.
        unsafe {
            libc::signal(signal, libc::SIG_DFL);
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, signal);
            libc::sigprocmask(libc::SIG_UNBLOCK, &set, std::ptr::null_mut());
            libc::raise(signal);
        }
    }
    std::process::exit(status.code().unwrap_or(1))
}

/// A shell for a test process: a test binary runs one by executing itself with a test of its own
/// that serves as the shell ([`entry`](testing::entry)), the way a test forks a process of its own binary.
pub mod testing {
    use std::os::fd::AsRawFd as _;
    use std::os::unix::net::UnixStream;

    use super::{Inbox, Shell, Supervising};

    /// The variable a test shell reads its link and the lifeline's write end from: `LINK,LIFELINE`.
    const TEST_ENVIRONMENT: &str = "HLSE_TEST_SHELL";

    /// The shell of this test process, started once: this test binary run with only the test
    /// named `entry` (a full test path without the crate's name, whose body calls [`entry`]),
    /// which serves as the shell. Every process the test spawns through it is the shell's child,
    /// and the shell ends with this process's link.
    ///
    /// # Panics
    ///
    /// Panics when the shell cannot start.
    pub fn install(entry: &str) -> &'static Shell {
        static STARTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        STARTED.get_or_init(|| {
            let lifeline =
                crate::ParentDeathPipe::new().unwrap_or_else(|error| panic!("lifeline: {error}"));
            let (ours, theirs) = UnixStream::pair().unwrap_or_else(|error| panic!("link: {error}"));
            let mut command = std::process::Command::new(
                std::env::current_exe().unwrap_or_else(|error| panic!("test binary: {error}")),
            );
            command
                .args(["--exact", entry, "--nocapture", "--test-threads=1", "-q"])
                .stdout(std::process::Stdio::null())
                .env(
                    TEST_ENVIRONMENT,
                    format!("{},{}", theirs.as_raw_fd(), lifeline.write.as_raw_fd()),
                );
            crate::inherit(
                &mut command,
                [
                    std::os::fd::AsFd::as_fd(&theirs),
                    std::os::fd::AsFd::as_fd(&lifeline.write),
                ],
            );
            #[expect(
                clippy::zombie_processes,
                reason = "the test shell ends only once this test process ended and closed its \
                          link, so this process is never there to reap it"
            )]
            let child = command
                .spawn()
                .unwrap_or_else(|error| panic!("starting the test shell: {error}"));
            drop(theirs);
            drop(lifeline.write);
            super::install(Shell {
                pid: child.id(),
                link: std::sync::Mutex::new((ours, Inbox::default())),
                lifeline: lifeline.read,
            })
            .unwrap_or_else(|error| panic!("installing the test shell: {error}"));
        });
        super::get().unwrap_or_else(|error| panic!("{error}"))
    }

    /// The body of the test [`install`] names: serves as the shell when this process was started
    /// as one, and returns at once otherwise.
    ///
    /// # Panics
    ///
    /// Panics when the shell fails.
    pub fn entry() {
        let Ok(named) = std::env::var(TEST_ENVIRONMENT) else {
            return;
        };
        let numbers: Vec<i32> = named
            .split(',')
            .map(|number| number.parse().unwrap_or_else(|_| panic!("{named}")))
            .collect();
        let [link, lifeline] = numbers.as_slice() else {
            panic!("{TEST_ENVIRONMENT}={named}");
        };
        let shell = (|| -> std::io::Result<Supervising> {
            // SAFETY: `prctl(PR_SET_CHILD_SUBREAPER)` changes this process's attribute only.
            unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) };
            let link = UnixStream::from(crate::take_inherited_fd(*link)?);
            Ok(Supervising {
                links: vec![super::Link::new(link)?],
                lifeline: crate::take_inherited_fd(*lifeline)?,
                serving: None,
                spawned: std::collections::BTreeMap::new(),
                signals: super::signal_descriptor()?,
            })
        })()
        .unwrap_or_else(|error| panic!("setting up the test shell: {error}"));
        match super::supervise(shell) {
            Ok(_) => std::process::exit(0),
            Err(error) => panic!("the test shell failed: {error}"),
        }
    }

    /// The body of a test a test shell follows into ([`Shell::follow`] of this test binary with
    /// that test selected after `--`): goes on as the shell when this process was executed as one,
    /// with `--shell FD` among its arguments ([`super::resume`]), and returns at once otherwise.
    ///
    /// # Panics
    ///
    /// Panics when the shell fails.
    pub fn followed_entry() {
        let args: Vec<String> = std::env::args().collect();
        let option = format!("--{}", super::OPTION);
        let Some(at) = args.iter().position(|arg| *arg == option) else {
            return;
        };
        let held = args
            .get(at + 1)
            .and_then(|held| held.parse().ok())
            .unwrap_or_else(|| panic!("{option} names no descriptor: {args:?}"));
        match super::resume(held) {
            Ok(_) => std::process::exit(0),
            Err(error) => panic!("the followed test shell failed: {error}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn supervisor_shell() {
        testing::entry();
    }

    #[test]
    fn followed_shell() {
        testing::followed_entry();
    }

    fn shell() -> &'static Shell {
        testing::install("shell::tests::supervisor_shell")
    }

    fn image(path: &str) -> OwnedFd {
        OwnedFd::from(std::fs::File::open(path).unwrap())
    }

    /// Waits until the pidfd turns readable: the process exited.
    fn exited(pidfd: BorrowedFd<'_>) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !crate::pidfd_exited(pidfd) {
            assert!(Instant::now() < deadline, "the process did not exit");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A process the shell started is the shell's child, stays unreaped once it exited until the
    /// serving process asks, and is reaped with its exit status once.
    #[test]
    fn a_spawned_process_is_reaped_on_request_with_its_status() {
        let shell = shell();
        let mut command = Command::new("sh");
        command.args(["-c", "exit 7"]);
        let child = shell.spawn(image("/bin/sh").as_fd(), command).unwrap();
        let pid = child.id();
        exited(child.pidfd());

        // Exited and unreaped: its id still names it, as the shell's child.
        let status = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
        let fields: Vec<&str> = status
            .rsplit(')')
            .next()
            .unwrap()
            .split_whitespace()
            .collect();
        assert_eq!(fields[0], "Z", "{status}");
        assert_eq!(fields[1], shell.pid().to_string(), "{status}");

        let status = child.try_wait().unwrap().unwrap();
        assert_eq!(status.code(), Some(7));
        assert!(shell.reap(pid).is_err(), "a process is reaped once");
    }

    /// A process still running is not reaped, and a terminating signal is its status.
    #[test]
    fn a_running_process_is_not_reaped_and_a_signal_is_its_status() {
        let shell = shell();
        let mut command = Command::new("sleep");
        command.arg("30");
        let child = shell.spawn(image("/bin/sleep").as_fd(), command).unwrap();
        assert!(child.try_wait().unwrap().is_none());

        child.kill().unwrap();
        assert_eq!(child.wait().unwrap().signal(), Some(libc::SIGKILL));
    }

    /// The process gets the descriptors it inherits at the numbers named, its environment as
    /// stated, and leads a session of its own when asked.
    #[test]
    fn a_spawned_process_inherits_its_descriptors_environment_and_session() {
        let shell = shell();
        let (read, write) = crate::pipe_cloexec().unwrap();
        let number = write.as_raw_fd();
        let mut command = Command::new("sh");
        command
            .args([
                "-c".to_owned(),
                format!(
                    "echo \"$HLSE_SHELL_TEST_VALUE $(cut -d' ' -f6 /proc/self/stat) $$\" >&{number}"
                ),
            ])
            .env("HLSE_SHELL_TEST_VALUE", "stated")
            .inherit_owned(write)
            .session();
        let child = shell.spawn(image("/bin/sh").as_fd(), command).unwrap();
        let mut said = String::new();
        std::fs::File::from(read).read_to_string(&mut said).unwrap();
        assert_eq!(child.wait().unwrap().code(), Some(0));

        let fields: Vec<&str> = said.split_whitespace().collect();
        assert_eq!(fields[0], "stated", "{said}");
        // The process leads its session: its session id is its own id.
        assert_eq!(fields[1], fields[2], "{said}");
    }

    /// The shell executes the image it is asked to follow in place of its own: it keeps its
    /// process id and the processes it started, an exited one unreaped until asked, and goes on
    /// starting and reaping processes.
    #[test]
    fn a_shell_that_follows_an_image_keeps_its_id_and_its_processes() {
        let shell = shell();
        let mut command = Command::new("sh");
        command.args(["-c", "exit 5"]);
        let exited_child = shell.spawn(image("/bin/sh").as_fd(), command).unwrap();
        exited(exited_child.pidfd());

        // This test binary with only `followed_shell` selected, which goes on as the shell.
        let binary = std::env::current_exe().unwrap();
        let args = ["--exact", "--nocapture", "--test-threads=1", "-q", "--"]
            .into_iter()
            .map(OsString::from)
            .chain([OsString::from("shell::tests::followed_shell")]);
        let args = std::iter::once(binary.clone().into_os_string())
            .chain(args)
            .collect();
        let binary = OwnedFd::from(std::fs::File::open(&binary).unwrap());
        shell.follow(binary.as_fd(), args).unwrap();

        // The process the operator knows runs the followed image now.
        let line = std::fs::read(format!("/proc/{}/cmdline", shell.pid())).unwrap();
        let line = String::from_utf8_lossy(&line).replace('\0', " ");
        assert!(line.contains("followed_shell --shell"), "{line}");

        assert_eq!(exited_child.wait().unwrap().code(), Some(5));
        let mut command = Command::new("sh");
        command.args(["-c", "exit 6"]);
        let child = shell.spawn(image("/bin/sh").as_fd(), command).unwrap();
        assert_eq!(child.wait().unwrap().code(), Some(6));
    }

    /// The body of the successor [`a_successor_asks_the_shell_on_a_link_of_its_own`] starts:
    /// takes the shell [`ENVIRONMENT`] names, has it start and reap a process over its own link,
    /// and ends with that process's exit code plus ten. Returns at once in any other run.
    #[test]
    fn successor() {
        if std::env::var_os(ENVIRONMENT).is_none() {
            return;
        }
        let shell = inherit().unwrap().unwrap();
        let mut command = Command::new("sh");
        command.args(["-c", "exit 3"]);
        let child = shell.spawn(image("/bin/sh").as_fd(), command).unwrap();
        let code = child.wait().unwrap().code().unwrap();
        std::process::exit(code + 10);
    }

    /// A process started to serve after this one asks the shell on a link of its own, which the
    /// shell serves beside the serving process's: it starts and reaps a process of its own.
    #[test]
    fn a_successor_asks_the_shell_on_a_link_of_its_own() {
        let shell = shell();
        let binary = std::env::current_exe().unwrap();
        let mut command = Command::new(binary.clone().into_os_string());
        command.args(["--exact", "shell::tests::successor", "--nocapture", "-q"]);
        let binary = OwnedFd::from(std::fs::File::open(&binary).unwrap());
        let child = shell.spawn_successor(binary.as_fd(), command).unwrap();
        assert_eq!(child.wait().unwrap().code(), Some(13));
    }

    /// A script image starts by its interpreter, which reads the script through the descriptor
    /// the image was passed as.
    #[test]
    fn a_script_image_runs_by_its_interpreter() {
        use std::os::unix::fs::PermissionsExt as _;

        let shell = shell();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("script");
        std::fs::write(&path, "#!/bin/sh\nexit 4\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        let child = shell
            .spawn(
                image(path.to_str().unwrap()).as_fd(),
                Command::new("script"),
            )
            .unwrap();
        assert_eq!(child.wait().unwrap().code(), Some(4));
    }

    /// A process that cannot start is refused with the reason, and nothing is left to reap.
    #[test]
    fn a_process_that_cannot_start_is_refused() {
        let shell = shell();
        let (_, write) = crate::pipe_cloexec().unwrap();
        // A descriptor of a pipe is no executable image.
        let error = shell
            .spawn(write.as_fd(), Command::new("nothing"))
            .unwrap_err();
        assert!(error.to_string().contains("starting"), "{error}");
    }
}
