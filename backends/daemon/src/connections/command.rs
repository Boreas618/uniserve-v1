//! The command's socket: how a run of `hlse serve <address>` reaches the daemon that serves
//! the package's name on this node.
//!
//! Every daemon binds `daemon.sock` in its deployment's runtime directory
//! (`$XDG_RUNTIME_DIR/hlse/deployments/<name>/`) once its listeners are bound. A command
//! that finds the socket of its package's name accepting is the deployment's next package: it
//! sends one [`Submit`] line and reads [`Report`] lines until the change ended. A command that
//! reads the deployment's time series (`hlse stats`) sends a [`Submit::Stats`] line and
//! reads one [`Report::Series`].
//!
//! A submitted package is applied as the command's executable serves it, in the sysroot that
//! executable locates in the command's environment (`builder::sysroot::Named`). The socket is
//! its owner's alone, so the command is a process of the daemon's user, and the daemon reads what
//! its environment names of the sysroot from the process the socket's peer credentials name
//! ([`stated_sysroot`]), which every command states whatever its version.

use std::os::fd::{AsFd as _, IntoRawFd as _, OwnedFd, RawFd};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::net::UnixStream;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::leader::replay_buffer::TrafficWait;
use crate::node::serve::Node;
use crate::package::revision::Record;

/// The service name of the socket in the deployment's runtime directory: `daemon.sock`.
const SERVICE: &str = "daemon";

/// The socket's file mode: its owner alone.
const MODE: u32 = 0o600;

/// What a command sends: one line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "submit", rename_all = "snake_case", deny_unknown_fields)]
pub enum Submit {
    /// The next package: its address, which the daemon reads itself, and the executable the
    /// command runs, which is the slow path when it is not the daemon's own.
    Package { address: String, image: PathBuf },
    /// The deployment's time series (`hlse stats`): the metrics `names`, every metric the
    /// probes wrote when it is empty, over the last `last_s` seconds in intervals of `every_s`.
    Stats {
        #[serde(default)]
        names: Vec<String>,
        last_s: f64,
        every_s: f64,
    },
    /// Roll the serving deployment back to a previously converged revision (`hlse rollback`):
    /// `revision` names a specific stored revision number, or `None` for the most recent earlier
    /// converged revision not marked unavailable.
    Rollback {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revision: Option<u64>,
    },
}

/// What the daemon responds: lines until [`Report::Ended`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "report", rename_all = "snake_case")]
pub enum Report {
    /// The change's update entered `phase`.
    Phase { phase: String },
    /// One line a second from the switch on: what the probes measured in the second before.
    Metrics { line: String },
    /// Before the end, once the change switched: each probe metric before and after the switch.
    Comparison { lines: Vec<String> },
    /// The time series a [`Submit::Stats`] asked for, one line each.
    Series { lines: Vec<String> },
    /// How the change ended: its revision's record, or why it was refused before a revision
    /// was written.
    Ended {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        record: Option<Box<Record>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refused: Option<String>,
    },
}

/// The socket of the daemon that serves `deployment` on this node.
///
/// # Errors
///
/// Fails when the user has no runtime directory or `deployment` is no directory name.
pub fn socket(deployment: &str) -> anyhow::Result<PathBuf> {
    let runtime =
        service::RuntimeDirectory::of_user().context("finding the user's runtime directory")?;
    let directory = runtime
        .deployment(deployment)
        .with_context(|| format!("the runtime directory of {deployment}"))?;
    Ok(directory.socket(SERVICE))
}

/// Exclusive `flock(2)` guard on `<runtime>/<deployment>/start.lock` serializing concurrent
/// `hlse serve` startup and connect-or-start probes for one deployment.
///
/// Dropping the guard releases the lock; if the holding process exits before binding
/// `daemon.sock`, the kernel releases it automatically.
#[derive(Debug)]
pub struct StartLock(std::fs::File);

impl StartLock {
    /// Acquires the exclusive startup lock for `deployment`.
    ///
    /// # Errors
    ///
    /// Fails when the deployment runtime directory cannot be created or the lock file cannot be
    /// opened or locked.
    pub fn acquire(deployment: &str) -> anyhow::Result<Self> {
        let socket_path = socket(deployment)?;
        let dir = socket_path.parent().with_context(|| {
            format!(
                "command socket {} has no parent directory",
                socket_path.display()
            )
        })?;
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating deployment runtime directory {}", dir.display()))?;
        let lock_path = dir.join("start.lock");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("opening startup lock {}", lock_path.display()))?;
        file.lock()
            .with_context(|| format!("locking {}", lock_path.display()))?;
        Ok(Self(file))
    }

    /// Consumes the lock and returns its raw descriptor for handoff to a child process via
    /// `service::shell::run`.
    pub fn into_raw_fd(self) -> RawFd {
        self.0.into_raw_fd()
    }

    /// Adopts an inherited startup lock descriptor received from the parent shell.
    ///
    /// # Errors
    ///
    /// Fails when `fd` is not a valid open descriptor.
    pub fn inherit(fd: RawFd) -> anyhow::Result<Self> {
        let owned =
            service::take_inherited_fd(fd).context("taking the daemon startup lock descriptor")?;
        Ok(Self(std::fs::File::from(owned)))
    }
}

/// The bound socket, served by [`serve`] or [`serve_member`].
pub(crate) struct Listener {
    listener: super::listener::Listener,
    path: PathBuf,
}

impl Listener {
    /// Binds the socket of `deployment`, taking its path over from whoever holds it.
    pub(crate) fn bind(deployment: &str) -> anyhow::Result<Self> {
        let path = socket(deployment)?;
        let listener = super::listener::Listener::bind_over(&path, MODE)
            .with_context(|| format!("binding the command's socket {}", path.display()))?;
        Ok(Self { listener, path })
    }

    /// Restores the command socket of `deployment` from its [`super::listener::ListenerSnapshot`],
    /// whose file stays the predecessor's until `inheritance` is this process's.
    pub(crate) fn restore(
        snap: super::listener::ListenerSnapshot,
        fds: &mut service::FdTable,
        deployment: &str,
        inheritance: &service::Inheritance,
    ) -> anyhow::Result<Self> {
        let listener = <super::listener::Listener as service::Checkpointable>::restore(
            snap,
            fds,
            inheritance,
        )?;
        Ok(Self {
            listener,
            path: socket(deployment)?,
        })
    }

    /// Captures a non-destructive [`super::listener::ListenerSnapshot`] into `fds`.
    pub(crate) fn checkpoint_ref(
        &self,
        fds: &mut service::FdTable,
    ) -> std::io::Result<super::listener::ListenerSnapshot> {
        self.listener.checkpoint_ref(fds)
    }

    /// Accepts the next connection.
    async fn accept(&self) -> std::io::Result<UnixStream> {
        match &self.listener {
            super::listener::Listener::Unix { listener, .. } => {
                listener.accept().await.map(|(stream, _)| stream)
            }
            super::listener::Listener::Tcp(_) => Err(std::io::Error::other(
                "the command's socket is a Unix socket",
            )),
        }
    }
}

/// Serves the leader's socket until `shutdown`: each connection submits a package to `node` or
/// reads time series.
pub(crate) fn serve(listener: Listener, node: Arc<Node>, shutdown: &CancellationToken) {
    info!(socket = %listener.path.display(), "accepting the deployment's next packages");
    let stopped = shutdown.clone();
    tokio::spawn(async move {
        loop {
            let stream = tokio::select! {
                () = stopped.cancelled() => return,
                accepted = listener.accept() => accepted,
            };
            match stream {
                Ok(stream) => {
                    tokio::spawn(respond(stream, Arc::clone(&node)));
                }
                Err(error) => {
                    warn!(%error, "accepting on the command's socket failed");
                    return;
                }
            }
        }
    });
}

/// Serves a member's socket until `shutdown`: every submission is refused, naming the leader.
/// Returns the still-bound [`Listener`] when stopped so a member promoted to leader keeps the
/// exact socket without unlinking `daemon.sock`.
pub(crate) fn serve_member(
    listener: Listener,
    leader: String,
    shutdown: &CancellationToken,
) -> tokio::task::JoinHandle<Listener> {
    let stopped = shutdown.clone();
    tokio::spawn(async move {
        loop {
            let stream = tokio::select! {
                () = stopped.cancelled() => return listener,
                accepted = listener.accept() => accepted,
            };
            let Ok(mut stream) = stream else {
                return listener;
            };
            let refused = Report::Ended {
                record: None,
                refused: Some(format!(
                    "this node serves the deployment beside its leader {leader}, whose daemon \
                     takes the deployment's next package: run the command there"
                )),
            };
            let _ = write(&mut stream, &refused).await;
        }
    })
}

async fn write<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    report: &Report,
) -> anyhow::Result<()> {
    let mut line = serde_json::to_vec(report).context("encoding a report")?;
    line.push(b'\n');
    writer.write_all(&line).await.context("writing a report")?;
    writer.flush().await.context("writing a report")
}

/// What the environment of the process `pid`, a command of this daemon's user, names of the
/// sysroot: its `HLSE_SYSROOT`, a relative path resolved against the process's working
/// directory, as that process's executable resolves it.
///
/// # Errors
///
/// The process's environment or working directory cannot be read (it ended), or the path cannot
/// be made absolute.
pub(crate) fn stated_sysroot(pid: u32) -> anyhow::Result<builder::sysroot::Named> {
    use std::os::unix::ffi::OsStrExt as _;

    let process = PathBuf::from(format!("/proc/{pid}"));
    let environment = std::fs::read(process.join("environ"))
        .with_context(|| format!("reading the environment of process {pid}"))?;
    let directory = std::fs::read_link(process.join("cwd"))
        .with_context(|| format!("reading the working directory of process {pid}"))?;
    // `environ` holds the process's initial environment, each `NAME=value` ended by a NUL.
    let prefix = format!("{}=", builder::sysroot::VARIABLE);
    let value = environment
        .split(|&byte| byte == 0)
        .find_map(|entry| entry.strip_prefix(prefix.as_bytes()))
        .map(std::ffi::OsStr::from_bytes);
    builder::sysroot::Named::stated(value, &directory)
}

/// The sysroot stated by the process connected to `descriptor` (the CLI command socket), read
/// through `SO_PEERCRED` and `/proc/<pid>/{environ,cwd}`. Returns `None` when peer credentials or
/// the peer's environment cannot be read.
pub(crate) fn peer_sysroot(descriptor: &OwnedFd) -> Option<builder::sysroot::Named> {
    let credentials = rustix::net::sockopt::socket_peercred(descriptor)
        .inspect_err(|error| warn!(%error, "reading the command's credentials failed"))
        .ok()?;
    let pid = credentials.pid.as_raw_nonzero().get();
    u32::try_from(pid)
        .map_err(anyhow::Error::from)
        .and_then(stated_sysroot)
        .inspect_err(|error| warn!("reading the command's sysroot failed: {error:#}"))
        .ok()
}

async fn respond(stream: UnixStream, node: Arc<Node>) {
    // What the command's environment names of the sysroot, read while the command waits on the
    // connection for its reports. A command whose process cannot be read is applied in this
    // daemon's sysroot.
    let sysroot = match stream.peer_cred().map(|credentials| credentials.pid()) {
        Ok(Some(pid)) => u32::try_from(pid)
            .map_err(anyhow::Error::from)
            .and_then(stated_sysroot)
            .inspect_err(|error| warn!("reading the command's sysroot failed: {error:#}"))
            .ok(),
        Ok(None) => None,
        Err(error) => {
            warn!(%error, "reading the command's credentials failed");
            None
        }
    };
    let (reader, mut writer) = stream.into_split();
    let mut reader = BufReader::new(reader);
    let mut line = String::new();
    let submit = match reader.read_line(&mut line).await {
        Ok(0) => return,
        Ok(_) => serde_json::from_str::<Submit>(&line).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    };
    let connection = writer.as_ref().as_fd().try_clone_to_owned().ok();
    let ended = match submit {
        Err(error) => Report::Ended {
            record: None,
            refused: Some(format!("the submission does not read: {error}")),
        },
        Ok(Submit::Stats {
            names,
            last_s,
            every_s,
        }) => {
            let seconds = |value: f64| {
                Duration::try_from_secs_f64(value)
                    .ok()
                    .filter(|span| !span.is_zero())
            };
            match (seconds(last_s), seconds(every_s)) {
                (Some(last), Some(every)) => Report::Series {
                    lines: node.series(&names, last, every),
                },
                _ => Report::Ended {
                    record: None,
                    refused: Some(format!(
                        "a series is read over a span and in intervals of more than zero \
                         seconds, not {last_s} and {every_s}"
                    )),
                },
            }
        }
        Ok(Submit::Package { address, image }) => {
            follow_submission(&node, reader, &mut writer, |held| {
                node.submit_package(address, image, sysroot, held, connection)
            })
            .await
        }
        Ok(Submit::Rollback { revision }) => {
            follow_submission(&node, reader, &mut writer, |held| {
                node.submit_rollback(revision, held, connection)
            })
            .await
        }
    };
    let _ = write(&mut writer, &ended).await;
    node.on_ended();
}

/// Streams update phases, probe readings, and before/after comparison lines to `writer` while
/// driving `run` to completion, cancelling `held` if the command disconnects first.
async fn follow_submission<F>(
    node: &Arc<Node>,
    mut reader: BufReader<tokio::net::unix::OwnedReadHalf>,
    writer: &mut tokio::net::unix::OwnedWriteHalf,
    run: impl FnOnce(CancellationToken) -> F,
) -> Report
where
    F: std::future::Future<Output = Result<Record, String>>,
{
    let held = CancellationToken::new();
    let watched = held.clone();
    let watcher = tokio::spawn(async move {
        let mut rest = Vec::new();
        let _ = tokio::io::AsyncReadExt::read_to_end(&mut reader, &mut rest).await;
        watched.cancel();
    });
    let submitted = run(held);
    tokio::pin!(submitted);
    let mut phases = node.phases();
    let mut traffic = node.traffic();
    let mut last = None;
    let mut switched: Option<(std::time::Instant, i64)> = None;
    let mut second = tokio::time::interval(Duration::from_secs(1));
    let ended = loop {
        let changed = async {
            match phases.as_mut() {
                Some(phases) => phases.changed().await.is_ok(),
                None => std::future::pending().await,
            }
        };
        let waited = async {
            match traffic.as_mut() {
                Some(traffic) => traffic.changed().await.is_ok(),
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            ended = &mut submitted => break ended,
            alive = waited => {
                if !alive {
                    traffic = None;
                    continue;
                }
                let wait = traffic.as_mut().map(|traffic| *traffic.borrow_and_update());
                if let Some(phase) = wait.and_then(traffic_line) {
                    let _ = write(writer, &Report::Phase { phase }).await;
                }
            }
            _ = second.tick() => {
                if switched.is_some()
                    && let Some(line) = node.probe_line_completed(Duration::from_secs(1))
                {
                    let _ = write(writer, &Report::Metrics { line }).await;
                }
            }
            alive = changed => {
                if !alive {
                    phases = None;
                    continue;
                }
                let phase = phases
                    .as_mut()
                    .and_then(|phases| *phases.borrow_and_update())
                    .map(|(_, phase)| phase);
                if let Some(phase) = phase && last != Some(phase) {
                    last = Some(phase);
                    if phase == proto::admin::Stage::Switching && switched.is_none() {
                        let at = i64::try_from(crate::clock::now_unix_nanos())
                            .unwrap_or(i64::MAX);
                        switched = Some((std::time::Instant::now(), at));
                    }
                    let report = Report::Phase {
                        phase: phase.name().to_owned(),
                    };
                    let _ = write(writer, &report).await;
                }
            }
        }
    };
    watcher.abort();
    if let Some((at, nanos)) = switched {
        let lines = node.probe_comparison(nanos, at.elapsed() * 2);
        if !lines.is_empty() {
            let _ = write(writer, &Report::Comparison { lines }).await;
        }
    }
    match ended {
        Ok(record) => Report::Ended {
            record: Some(Box::new(record)),
            refused: None,
        },
        Err(refused) => Report::Ended {
            record: None,
            refused: Some(refused),
        },
    }
}

/// The line a command reports for an update's wait for real traffic ([`TrafficWait`]): that the
/// update waits and for how long at most, or that the request it waited for arrived. A wait that
/// ran out reports nothing here: the refusal that follows states it.
fn traffic_line(wait: TrafficWait) -> Option<String> {
    match wait {
        TrafficWait::Waiting(timeout) => Some(format!(
            "waiting up to {} s for a real request: the sanitizer verifies an update only on real \
             traffic, and the replay buffer holds no real request yet",
            timeout.as_secs()
        )),
        TrafficWait::Arrived(after) => Some(format!(
            "a real request arrived after {:.1} s: the update goes on",
            after.as_secs_f64()
        )),
        TrafficWait::Idle | TrafficWait::TimedOut => None,
    }
}

/// A command's connection the process's previous image passed on with the change it follows.
pub(crate) struct Connection {
    writer: Arc<tokio::sync::Mutex<tokio::net::unix::OwnedWriteHalf>>,
    held: CancellationToken,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl Connection {
    /// Goes on with the command's connection at `descriptor`, reporting each stage `phases`
    /// states from now on.
    pub(crate) fn resume(
        descriptor: OwnedFd,
        phases: Option<tokio::sync::watch::Receiver<Option<(u64, proto::admin::Stage)>>>,
        traffic: Option<tokio::sync::watch::Receiver<TrafficWait>>,
    ) -> anyhow::Result<Self> {
        let stream = std::os::unix::net::UnixStream::from(descriptor);
        stream.set_nonblocking(true)?;
        let (mut reader, writer) = UnixStream::from_std(stream)?.into_split();
        let writer = Arc::new(tokio::sync::Mutex::new(writer));
        let held = CancellationToken::new();
        let watched = held.clone();
        let mut tasks = vec![tokio::spawn(async move {
            let mut rest = Vec::new();
            let _ = tokio::io::AsyncReadExt::read_to_end(&mut reader, &mut rest).await;
            watched.cancel();
        })];
        if let Some(mut phases) = phases {
            let writer = Arc::clone(&writer);
            tasks.push(tokio::spawn(async move {
                let mut last = None;
                while phases.changed().await.is_ok() {
                    let phase = (*phases.borrow_and_update()).map(|(_, phase)| phase);
                    if let Some(phase) = phase
                        && last != Some(phase)
                    {
                        last = Some(phase);
                        let report = Report::Phase {
                            phase: phase.name().to_owned(),
                        };
                        let _ = write(&mut *writer.lock().await, &report).await;
                    }
                }
            }));
        }
        if let Some(mut traffic) = traffic {
            let writer = Arc::clone(&writer);
            tasks.push(tokio::spawn(async move {
                while traffic.changed().await.is_ok() {
                    let wait = *traffic.borrow_and_update();
                    if let Some(phase) = traffic_line(wait) {
                        let _ = write(&mut *writer.lock().await, &Report::Phase { phase }).await;
                    }
                }
            }));
        }
        Ok(Self {
            writer,
            held,
            tasks,
        })
    }

    /// What the command's end cancels.
    pub(crate) fn held(&self) -> CancellationToken {
        self.held.clone()
    }

    /// Reports how the change ended, and lets go of the connection.
    pub(crate) async fn ended(self, ended: Result<Record, String>) {
        for task in &self.tasks {
            task.abort();
        }
        let report = match ended {
            Ok(record) => Report::Ended {
                record: Some(Box::new(record)),
                refused: None,
            },
            Err(refused) => Report::Ended {
                record: None,
                refused: Some(refused),
            },
        };
        let _ = write(&mut *self.writer.lock().await, &report).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sysroot a command states is what its process's environment names, a relative path
    /// resolved against the command's working directory, or nothing when the variable is unset.
    #[test]
    fn a_commands_environment_states_its_sysroot() {
        let directory = tempfile::tempdir().unwrap();
        let stated = |named: Option<&str>| {
            let mut command = std::process::Command::new("sleep");
            command.arg("30").current_dir(directory.path());
            match named {
                Some(named) => command.env(builder::sysroot::VARIABLE, named),
                None => command.env_remove(builder::sysroot::VARIABLE),
            };
            let mut child = command.spawn().unwrap();
            // A command connects once its executable runs; until the child's exec its
            // environment is still this process's.
            let cmdline = format!("/proc/{}/cmdline", child.id());
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while !std::fs::read(&cmdline)
                .unwrap_or_default()
                .starts_with(b"sleep\0")
            {
                assert!(std::time::Instant::now() < deadline, "the child runs sleep");
                std::thread::sleep(Duration::from_millis(1));
            }
            let stated = stated_sysroot(child.id());
            child.kill().unwrap();
            child.wait().unwrap();
            stated.unwrap()
        };

        assert_eq!(
            stated(Some("sysroot")),
            builder::sysroot::Named::Path(directory.path().canonicalize().unwrap().join("sysroot"))
        );
        assert_eq!(
            stated(Some("/srv/sysroot")),
            builder::sysroot::Named::Path(PathBuf::from("/srv/sysroot"))
        );
        assert_eq!(stated(None), builder::sysroot::Named::Unset);
        assert_eq!(stated(Some("")), builder::sysroot::Named::Unset);
    }
}
