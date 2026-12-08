//! The processes of a deployment, from their launch until they and everything
//! they started have ended.
//!
//! Each process runs as the leader of its own session, so every process group
//! in its session is signalled when it stops. Every process of a deployment
//! runs with `XDG_RUNTIME_DIR` set to a private temporary directory the
//! deployment creates, so every descendant and helper process (including
//! `setsid` engine, transfer, and connector children) inherits ownership of
//! that runtime directory; remaining processes owned by that runtime directory
//! are stopped after the leaders, their logs kept beside the first process's,
//! and the directory removed.
//!
//! A process whose profile states `ready_fd` is passed the write end of a pipe
//! as `--ready-fd N` and reports its readiness records on it
//! ([`service::Readiness`]): it is ready once a record states that it serves,
//! that record's admin endpoint is its admin socket and its client endpoint the
//! origin its requests are sent to.
//!
//! A process is started with exactly the environment its launch states
//! ([`Launch::process_environment`]): nothing reaches it that the launch does not
//! hold.

use std::fs::File;
use std::os::fd::{AsFd as _, AsRawFd as _, OwnedFd};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::spec::{Launch, Server};

/// How long a stopped session, or remaining runtime-owned processes, may take
/// to exit after SIGTERM before SIGKILL is sent.
const STOP_GRACE: Duration = Duration::from_secs(60);

/// Poll interval for the bounded readiness-pipe reader thread so stop/cancel
/// joins promptly without leaking a thread blocked for `Duration::MAX`.
const READY_POLL: Duration = Duration::from_millis(200);

/// Bounded background reader for a process's `--ready-fd` pipe.
struct ReadyStream {
    receiver: mpsc::Receiver<Result<Record, String>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ReadyStream {
    fn spawn(read: OwnedFd) -> Result<Self> {
        let (sender, receiver) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("eval-ready-fd".to_owned())
            .spawn(move || {
                let mut reader = service::ReadyReader::new(read);
                while !stop_flag.load(Ordering::Acquire) {
                    match reader.next::<serde_json::Value>(READY_POLL) {
                        Ok(Some(record)) => {
                            let serving = record.state == service::State::Serving;
                            if sender.send(Ok(record)).is_err() || serving {
                                break;
                            }
                        }
                        Ok(None) => break,
                        Err(error) if error.kind() == std::io::ErrorKind::TimedOut => continue,
                        Err(error) => {
                            let _ = sender.send(Err(error.to_string()));
                            break;
                        }
                    }
                }
            })
            .context("starting readiness reader thread")?;
        Ok(Self {
            receiver,
            stop,
            thread: Some(thread),
        })
    }

    fn stop_sync(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }

    async fn stop_async(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = tokio::task::spawn_blocking(move || {
                let _ = thread.join();
            })
            .await;
        }
    }
}

impl Drop for ReadyStream {
    fn drop(&mut self) {
        self.stop_sync();
    }
}

/// One server process.
struct Process {
    profile: Server,
    launch: Launch,
    log: PathBuf,
    child: Option<Child>,
    exit_status: Option<ExitStatus>,
    started: Option<Instant>,
    /// Seconds from the launch until the process was first found ready.
    startup_s: Option<f64>,
    /// The readiness records of a process that reports them, as they arrive.
    records: Option<ReadyStream>,
    /// The admin socket the record that states it serves names.
    admin: Option<PathBuf>,
    /// The client endpoint the record that states it serves names, as an HTTP
    /// origin.
    client: Option<String>,
}

/// A readiness record, its settings kept as the server wrote them.
type Record = service::Readiness<serde_json::Value>;

impl Process {
    fn start(&mut self) -> Result<()> {
        if let Some(parent) = self.log.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let log =
            File::create(&self.log).with_context(|| format!("creating {}", self.log.display()))?;
        let mut command = Command::new(&self.launch.command[0]);
        command
            .args(&self.launch.command[1..])
            .current_dir(&self.launch.working_directory)
            .env_clear()
            .envs(self.launch.process_environment())
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log);
        let ready = if self.profile.ready_fd {
            let (read, write) = service::pipe_cloexec().context("creating readiness pipe")?;
            command.args(["--ready-fd", &write.as_raw_fd().to_string()]);
            Some((read, write))
        } else {
            None
        };
        // A new session makes the process the leader of its own session/group,
        // and the child alone inherits the readiness pipe's write end.
        service::lead_session(&mut command);
        if let Some((_, write)) = &ready {
            service::inherit(&mut command, [write.as_fd()]);
        }
        self.started = Some(Instant::now());
        self.exit_status = None;
        self.child = Some(
            command
                .spawn()
                .with_context(|| format!("launching {}", self.launch.command[0]))?,
        );
        // The write end is the child's alone now, so its exit ends the reader.
        if let Some((read, write)) = ready {
            drop(write);
            self.records = Some(ReadyStream::spawn(read)?);
        }
        Ok(())
    }

    async fn finish_ready_reader(&mut self) {
        if let Some(mut records) = self.records.take() {
            records.stop_async().await;
        }
    }

    /// Ready: a process that reports readiness records has reported that it
    /// serves; any other's listener accepts a connection and, when the profile
    /// names a readiness path, that path responds 200 (a server that listens
    /// before it can serve responds to an error status there until it can).
    ///
    /// # Errors
    ///
    /// Immediately when a `ready_fd` process closes its readiness pipe or sends
    /// a malformed record before reporting `serving`.
    async fn ready(&mut self, client: &reqwest::Client) -> Result<bool> {
        if self.records.is_some() {
            loop {
                let recv = self
                    .records
                    .as_ref()
                    .map(|stream| stream.receiver.try_recv());
                match recv {
                    Some(Ok(Ok(record))) => {
                        if record.state == service::State::Serving {
                            self.admin = record
                                .endpoints
                                .admin
                                .as_ref()
                                .and_then(|endpoint| endpoint.path())
                                .map(Path::to_path_buf);
                            self.client = record
                                .endpoints
                                .client
                                .as_ref()
                                .and_then(|endpoint| origin(endpoint, &self.profile.host));
                            self.finish_ready_reader().await;
                            return Ok(true);
                        }
                    }
                    Some(Ok(Err(error))) => {
                        self.finish_ready_reader().await;
                        bail!(
                            "reading readiness record failed ({error}); see {}",
                            self.log.display()
                        );
                    }
                    Some(Err(mpsc::TryRecvError::Empty)) => return Ok(false),
                    Some(Err(mpsc::TryRecvError::Disconnected)) | None => {
                        self.finish_ready_reader().await;
                        if let Some(status) = self.poll_exit() {
                            bail!(
                                "server exited with {status} before serving; see {}",
                                self.log.display()
                            );
                        }
                        bail!(
                            "server closed its readiness descriptor before serving; see {}",
                            self.log.display()
                        );
                    }
                }
            }
        }
        if self.profile.ready_fd {
            // Its serving record was read before.
            return Ok(true);
        }
        let address = format!("{}:{}", self.profile.host, self.profile.port);
        let connected = tokio::time::timeout(
            Duration::from_secs(1),
            tokio::net::TcpStream::connect(&address),
        )
        .await;
        if !matches!(connected, Ok(Ok(_))) {
            return Ok(false);
        }
        let Some(path) = &self.profile.ready_path else {
            return Ok(true);
        };
        Ok(matches!(
            client
                .get(format!("http://{address}{path}"))
                .timeout(Duration::from_secs(5))
                .send()
                .await,
            Ok(response) if response.status().as_u16() == 200
        ))
    }

    fn poll_exit(&mut self) -> Option<ExitStatus> {
        if self.exit_status.is_some() {
            return self.exit_status;
        }
        let status = self.child.as_mut()?.try_wait().ok().flatten()?;
        self.exit_status = Some(status);
        Some(status)
    }

    fn exited(&mut self) -> bool {
        if self.child.is_none() {
            return true;
        }
        self.poll_exit().is_some()
    }

    /// Stops every process group in the process's session asynchronously:
    /// SIGTERM, then SIGKILL to what remains after the grace period.
    async fn stop_async(&mut self) {
        if let Some(mut child) = self.child.take() {
            let leader = child.id() as libc::pid_t;
            let mut reaped = self.exit_status.is_some();
            if !reaped {
                service::session::signal(leader, libc::SIGTERM);
                let deadline = Instant::now() + STOP_GRACE;
                loop {
                    if !reaped && let Ok(Some(status)) = child.try_wait() {
                        self.exit_status = Some(status);
                        reaped = true;
                    }
                    if reaped && service::session::members(leader).is_empty() {
                        break;
                    }
                    if Instant::now() >= deadline {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                if !reaped || !service::session::members(leader).is_empty() {
                    service::session::signal(leader, libc::SIGKILL);
                }
                if !reaped {
                    let _ = tokio::task::spawn_blocking(move || child.wait()).await;
                }
            }
        }
        self.finish_ready_reader().await;
    }

    /// Emergency synchronous stop used only by [`Drop`] outside a multi-thread
    /// Tokio runtime when a caller drops [`Deployment`] without awaiting
    /// [`Deployment::stop`].
    fn force_stop_on_drop(&mut self) {
        if let Some(mut child) = self.child.take()
            && self.exit_status.is_none()
        {
            let leader = child.id() as libc::pid_t;
            service::session::signal(leader, libc::SIGKILL);
            let _ = child.wait();
        }
        if let Some(mut records) = self.records.take() {
            records.stop_sync();
        }
    }
}

/// The HTTP origin of a reported client endpoint. A listener bound on every
/// interface reports the unspecified address, which names no destination: its
/// port is reached at the profile's `host`. A Unix socket is no HTTP origin.
fn origin(endpoint: &service::Endpoint, profile_host: &str) -> Option<String> {
    let service::Endpoint::Tcp { host, port } = endpoint else {
        return None;
    };
    let unspecified = host
        .parse::<std::net::IpAddr>()
        .is_ok_and(|address| address.is_unspecified());
    let host = if unspecified { profile_host } else { host };
    Some(if host.contains(':') {
        format!("http://[{host}]:{port}")
    } else {
        format!("http://{host}:{port}")
    })
}

/// Every process of one deployment: replicas launch together so their loading
/// overlaps, and the deployment is ready once all are. A failure to launch or to
/// become ready stops all of them, as does dropping the deployment.
pub struct Deployment {
    processes: Vec<Process>,
    runtime: Option<tempfile::TempDir>,
}

impl Deployment {
    /// Launches every process and waits until all are ready, within `timeout`.
    ///
    /// # Errors
    ///
    /// When a process exits before it is ready, or one is not ready in time;
    /// every process is stopped first.
    pub async fn start(
        processes: Vec<(Server, Launch, PathBuf)>,
        timeout: Duration,
    ) -> Result<Self> {
        // A short directory under the system's temporary directory keeps the
        // services' Unix socket paths within the kernel's limit.
        let runtime = tempfile::Builder::new().prefix("hlse-eval-").tempdir()?;
        let mut deployment = Self {
            processes: processes
                .into_iter()
                .map(|(profile, mut launch, log)| {
                    launch.environment.insert(
                        "XDG_RUNTIME_DIR".into(),
                        runtime.path().display().to_string(),
                    );
                    Process {
                        profile,
                        launch,
                        log,
                        child: None,
                        exit_status: None,
                        started: None,
                        startup_s: None,
                        records: None,
                        admin: None,
                        client: None,
                    }
                })
                .collect(),
            runtime: Some(runtime),
        };
        if let Err(error) = deployment.ready(timeout).await {
            deployment.stop().await?;
            return Err(error);
        }
        Ok(deployment)
    }

    async fn ready(&mut self, timeout: Duration) -> Result<()> {
        for process in &mut self.processes {
            process.start()?;
        }
        let client = reqwest::Client::new();
        let deadline = Instant::now() + timeout;
        for process in &mut self.processes {
            loop {
                if process.exited() {
                    let code = process.exit_status;
                    bail!(
                        "server exited with {}; see {}",
                        code.map_or("an unknown status".into(), |status| status.to_string()),
                        process.log.display()
                    );
                }
                if process.ready(&client).await? {
                    process.startup_s = process
                        .started
                        .map(|started| started.elapsed().as_secs_f64());
                    break;
                }
                if Instant::now() >= deadline {
                    bail!(
                        "server was not ready on {}:{} within {}s",
                        process.profile.host,
                        process.profile.port,
                        timeout.as_secs_f64()
                    );
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        }
        Ok(())
    }

    /// Seconds from the launch until every process was ready: the slowest's.
    pub fn startup_s(&self) -> Option<f64> {
        self.processes
            .iter()
            .map(|process| process.startup_s)
            .collect::<Option<Vec<f64>>>()
            .map(|times| times.into_iter().fold(0.0, f64::max))
    }

    /// Each process's admin socket, as its readiness record named it; `None`
    /// for a process that reports no records.
    pub fn admin_sockets(&self) -> Vec<Option<PathBuf>> {
        self.processes
            .iter()
            .map(|process| process.admin.clone())
            .collect()
    }

    /// Each process's HTTP origin: the client endpoint its readiness record
    /// named, else the profile's `host` and `port`.
    pub fn base_urls(&self) -> Vec<String> {
        self.processes
            .iter()
            .map(|process| {
                process
                    .client
                    .clone()
                    .unwrap_or_else(|| process.profile.base_url())
            })
            .collect()
    }

    /// The first process's working directory and environment, which a change's
    /// command runs with.
    pub fn launch(&self) -> Option<&Launch> {
        self.processes.first().map(|process| &process.launch)
    }

    /// The logs of the processes that no longer run.
    pub fn exited(&mut self) -> Vec<PathBuf> {
        self.processes
            .iter_mut()
            .filter_map(|process| process.exited().then(|| process.log.clone()))
            .collect()
    }

    /// The deployment's processes in increasing order: the members of each
    /// server's group or session, every descendant of a server, and every
    /// process owned by the deployment's temporary runtime directory.
    pub fn pids(&self) -> Vec<u32> {
        let roots: Vec<u32> = self
            .processes
            .iter()
            .filter_map(|process| process.child.as_ref().map(Child::id))
            .collect();
        let runtime = self.runtime.as_ref().map(tempfile::TempDir::path);
        deployment_pids(&roots, runtime)
    }

    /// A reader of [`Deployment::pids`] that a timeline's changes call at their
    /// time, when the deployment's processes are the ones running then.
    pub fn pid_reader(&self) -> impl Fn() -> Vec<u32> + Send + Sync + 'static {
        let roots: Vec<u32> = self
            .processes
            .iter()
            .filter_map(|process| process.child.as_ref().map(Child::id))
            .collect();
        let runtime = self
            .runtime
            .as_ref()
            .map(|runtime| runtime.path().to_path_buf());
        move || deployment_pids(&roots, runtime.as_deref())
    }

    /// Stops every server session asynchronously, then any remaining processes
    /// owned by the deployment's runtime directory (such as orphaned `setsid`
    /// engine, transfer, or connector helpers), keeping service logs beside the
    /// first process's as `<log stem>.<name>`.
    ///
    /// # Errors
    ///
    /// When a runtime-owned process still runs after SIGKILL: it may still hold
    /// device storage, so no later point may start on this host.
    pub async fn stop(&mut self) -> Result<()> {
        for process in &mut self.processes {
            process.stop_async().await;
        }
        let Some(runtime) = self.runtime.take() else {
            return Ok(());
        };
        let stopped = stop_runtime_processes_async(runtime.path()).await;
        self.keep_service_logs(runtime.path());
        drop(runtime);
        stopped
    }

    fn force_stop_on_drop(&mut self) {
        for process in &mut self.processes {
            process.force_stop_on_drop();
        }
        let Some(runtime) = self.runtime.take() else {
            return;
        };
        for pid in runtime_pids(runtime.path()) {
            let _ = super::load::send_signal(pid, libc::SIGKILL);
        }
        self.keep_service_logs(runtime.path());
        drop(runtime);
    }

    fn keep_service_logs(&self, runtime_dir: &Path) {
        let services = runtime_dir.join("hlse");
        if let Some(first) = self.processes.first()
            && let Ok(entries) = std::fs::read_dir(&services)
        {
            let stem = first
                .log
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_default();
            let mut logs: Vec<PathBuf> = entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.extension().is_some_and(|extension| extension == "log"))
                .collect();
            logs.sort();
            for log in logs {
                let name = log
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default();
                // A service log that cannot be kept is reported, not fatal: the stop itself
                // succeeded, and the point's other evidence stands.
                let kept = first.log.with_file_name(format!("{stem}.{name}"));
                if let Err(error) = std::fs::copy(&log, &kept) {
                    eprintln!(
                        "hlse-eval: keeping {} as {}: {error}",
                        log.display(),
                        kept.display()
                    );
                }
            }
        }
    }
}

impl Drop for Deployment {
    fn drop(&mut self) {
        let active = self.runtime.is_some()
            || self
                .processes
                .iter()
                .any(|process| process.child.is_some() || process.records.is_some());
        if !active {
            return;
        }
        if let Ok(handle) = tokio::runtime::Handle::try_current()
            && handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread
        {
            let _ = tokio::task::block_in_place(|| handle.block_on(self.stop()));
        } else {
            self.force_stop_on_drop();
        }
    }
}

/// One `/proc/<pid>/stat`'s parent, process group, session, and state.
fn stat(pid: u32) -> Option<(u32, u32, u32, char)> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // After the parenthesized command name: state, ppid, pgrp, session.
    let fields: Vec<&str> = text.rsplit_once(')')?.1.split_whitespace().collect();
    Some((
        fields.get(1)?.parse().ok()?,
        fields.get(2)?.parse().ok()?,
        fields.get(3)?.parse().ok()?,
        fields.first()?.chars().next()?,
    ))
}

fn processes() -> Vec<u32> {
    std::fs::read_dir("/proc")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| entry.file_name().to_str()?.parse().ok())
        .collect()
}

fn deployment_pids(roots: &[u32], runtime_dir: Option<&Path>) -> Vec<u32> {
    let mut parents = std::collections::BTreeMap::new();
    let mut members = std::collections::BTreeSet::new();
    for pid in processes() {
        let Some((parent, group, session, state)) = stat(pid) else {
            continue;
        };
        if matches!(state, 'Z' | 'X') {
            continue;
        }
        parents.insert(pid, parent);
        if roots.contains(&group) || roots.contains(&session) {
            members.insert(pid);
        }
    }
    // A process belongs to the deployment when a server is among its ancestors;
    // the traversal stops at the first known response.
    let mut known: std::collections::BTreeMap<u32, bool> =
        roots.iter().map(|root| (*root, true)).collect();
    for pid in parents.keys().copied().collect::<Vec<_>>() {
        let mut chain = Vec::new();
        let mut current = pid;
        while !known.contains_key(&current) {
            let Some(parent) = parents.get(&current) else {
                break;
            };
            chain.push(current);
            current = *parent;
        }
        let belongs = known.get(&current).copied().unwrap_or(false);
        for member in chain {
            known.insert(member, belongs);
        }
        if belongs {
            members.insert(pid);
        }
    }
    if let Some(runtime_dir) = runtime_dir {
        members.extend(runtime_pids(runtime_dir));
    }
    members.into_iter().collect()
}

/// Live processes belonging to this deployment's private temporary
/// `XDG_RUNTIME_DIR`: any process (other than this evaluator) inheriting
/// `XDG_RUNTIME_DIR=<runtime_dir>` or referencing a path inside
/// `<runtime_dir>/hlse/` on its command line. This catches orphaned `setsid`
/// children (engine, transfer server, Mooncake connector, media helper)
/// without matching legacy `serve --socket` command lines.
fn runtime_pids(runtime_dir: &Path) -> Vec<u32> {
    let own = std::process::id();
    let env_entry = format!("XDG_RUNTIME_DIR={}", runtime_dir.display());
    let hlse_prefix = format!("{}/", runtime_dir.join("hlse").display());
    processes()
        .into_iter()
        .filter(|&pid| pid != own && alive(pid))
        .filter(|&pid| {
            let owns_env = std::fs::read(format!("/proc/{pid}/environ"))
                .map(|bytes| {
                    bytes
                        .split(|byte| *byte == 0)
                        .any(|entry| entry == env_entry.as_bytes())
                })
                .unwrap_or(false);
            if owns_env {
                return true;
            }
            std::fs::read(format!("/proc/{pid}/cmdline"))
                .map(|bytes| {
                    bytes
                        .split(|byte| *byte == 0)
                        .any(|arg| arg.starts_with(hlse_prefix.as_bytes()))
                })
                .unwrap_or(false)
        })
        .collect()
}

fn alive(pid: u32) -> bool {
    stat(pid).is_some_and(|(_, _, _, state)| !matches!(state, 'Z' | 'X'))
}

/// Stops every remaining process owned by `runtime_dir` asynchronously:
/// SIGTERM, then SIGKILL to any process still running after [`STOP_GRACE`].
async fn stop_runtime_processes_async(runtime_dir: &Path) -> Result<()> {
    for signal in [libc::SIGTERM, libc::SIGKILL] {
        let mut pids = runtime_pids(runtime_dir);
        if pids.is_empty() {
            return Ok(());
        }
        for &pid in &pids {
            let _ = super::load::send_signal(pid, signal);
        }
        let deadline = Instant::now() + STOP_GRACE;
        while !pids.is_empty() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
            pids.retain(|pid| alive(*pid));
        }
        if pids.is_empty() {
            return Ok(());
        }
    }
    let remaining = runtime_pids(runtime_dir);
    if remaining.is_empty() {
        return Ok(());
    }
    bail!(
        "deployment processes {remaining:?} of {} did not exit after SIGKILL",
        runtime_dir.display()
    )
}
