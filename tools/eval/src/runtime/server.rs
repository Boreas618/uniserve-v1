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
use std::io::{BufRead as _, BufReader};
use std::os::fd::{AsFd as _, AsRawFd as _, OwnedFd};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tokio::sync::{mpsc, oneshot};

use crate::spec::{Launch, Server};

/// Opens Linux `pidfd` handles for every live PID in `pids`.
///
/// Returns `(fds, unwatchable)` where `unwatchable` is `true` if any `pidfd_open`
/// call failed with a non-`ESRCH` error (such as `EPERM` or `EMFILE`), separating
/// processes that already exited from ones that cannot be watched via `pidfd`.
fn open_pidfds(pids: impl IntoIterator<Item = u32>) -> (Vec<OwnedFd>, bool) {
    let mut fds = Vec::new();
    let mut unwatchable = false;
    for pid in pids {
        match service::pidfd_open(pid) {
            Ok(fd) => fds.push(fd),
            Err(error) if error.raw_os_error() == Some(libc::ESRCH) => {}
            Err(_) => unwatchable = true,
        }
    }
    (fds, unwatchable)
}

/// Event-driven exit watcher for one child process backed by Linux `pidfd_open(2)`
/// and [`service::Cancel`]; dropping the watcher wakes and ends the kernel `poll(2)`
/// immediately without leaking a blocking thread.
struct PidExitWatch {
    _cancel: service::Cancel,
    rx: oneshot::Receiver<()>,
}

impl PidExitWatch {
    fn spawn(pid: u32) -> Option<Self> {
        let fd = service::pidfd_open(pid).ok()?;
        let (cancel, cancellation) = service::Cancel::new().ok()?;
        let (tx, rx) = oneshot::channel();
        tokio::task::spawn_blocking(move || {
            let mut fds = [service::readable_fd(fd.as_raw_fd()), cancellation.poll_fd()];
            while !cancellation.is_cancelled() {
                if service::pidfd_exited(fd.as_fd()) {
                    let _ = tx.send(());
                    return;
                }
                if service::wait_until(&mut fds, None).is_err() {
                    return;
                }
            }
        });
        Some(Self {
            _cancel: cancel,
            rx,
        })
    }
}

/// Waits for `watch` to report process exit, or pends forever when `None`.
async fn wait_pid_watch(watch: Option<&mut PidExitWatch>) {
    match watch {
        Some(watcher) => {
            let _ = (&mut watcher.rx).await;
        }
        None => std::future::pending::<()>().await,
    }
}

/// Waits until every `pidfd` in `fds` reports process exit (`POLLIN`) or `deadline`
/// elapses, using a single event-driven kernel `poll(2)` loop (zero polling sleeps).
async fn wait_all_pidfds(mut fds: Vec<OwnedFd>, deadline: Instant) -> bool {
    if fds.is_empty() {
        return true;
    }
    tokio::task::spawn_blocking(move || {
        while !fds.is_empty() {
            fds.retain(|fd| !service::pidfd_exited(fd.as_fd()));
            if fds.is_empty() {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            let mut pollfds: Vec<libc::pollfd> = fds
                .iter()
                .map(|fd| service::readable_fd(fd.as_raw_fd()))
                .collect();
            if service::wait_until(&mut pollfds, Some(deadline)).is_err() {
                return false;
            }
        }
        true
    })
    .await
    .unwrap_or(false)
}

/// Event-driven background reader for a process's `--ready-fd` pipe.
///
/// Blocks in a single kernel `poll(2)` on the readiness pipe and a [`service::Cancel`]
/// descriptor (zero polling interval), waking immediately when bytes arrive, the
/// writer closes the pipe, or the reader is stopped.
struct ReadyStream {
    receiver: mpsc::UnboundedReceiver<Result<Record, String>>,
    cancel: service::Cancel,
    thread: Option<JoinHandle<()>>,
}

impl ReadyStream {
    fn spawn(read: OwnedFd) -> Result<Self> {
        let (sender, receiver) = mpsc::unbounded_channel();
        let (cancel, cancellation) =
            service::Cancel::new().context("creating readiness cancellation pipe")?;
        let thread = std::thread::Builder::new()
            .name("eval-ready-fd".to_owned())
            .spawn(move || {
                let mut reader = BufReader::new(File::from(read));
                let mut line = Vec::new();
                while !cancellation.is_cancelled() {
                    if reader.buffer().is_empty() {
                        let mut fds = [
                            service::readable_fd(reader.get_ref().as_raw_fd()),
                            cancellation.poll_fd(),
                        ];
                        if let Err(error) = service::wait_until(&mut fds, None) {
                            let _ = sender.send(Err(error.to_string()));
                            break;
                        }
                        if cancellation.is_cancelled() {
                            break;
                        }
                    }
                    match reader.fill_buf() {
                        Ok([]) => {
                            if !line.is_empty() {
                                let _ = sender
                                    .send(Err("the readiness descriptor closed inside a record"
                                        .to_owned()));
                            }
                            break;
                        }
                        Ok(available) => {
                            if let Some(end) = available.iter().position(|byte| *byte == b'\n') {
                                line.extend_from_slice(&available[..end]);
                                reader.consume(end + 1);
                                match service::Readiness::parse(&line) {
                                    Ok(record) => {
                                        let serving = record.state == service::State::Serving;
                                        if sender.send(Ok(record)).is_err() || serving {
                                            break;
                                        }
                                    }
                                    Err(error) => {
                                        let _ = sender.send(Err(error.to_string()));
                                        break;
                                    }
                                }
                                line.clear();
                            } else {
                                let length = available.len();
                                line.extend_from_slice(available);
                                reader.consume(length);
                            }
                        }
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
            cancel,
            thread: Some(thread),
        })
    }

    fn stop_sync(&mut self) {
        self.cancel.cancel();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }

    async fn stop_async(&mut self) {
        self.cancel.cancel();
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

    /// Probes a non-`ready_fd` server's TCP listener and optional HTTP readiness path.
    async fn probe_tcp_ready(&self, client: &reqwest::Client) -> bool {
        let address = format!("{}:{}", self.profile.host, self.profile.port);
        let connect_timeout = Duration::from_secs_f64(self.profile.ready_connect_timeout_s);
        let connected =
            tokio::time::timeout(connect_timeout, tokio::net::TcpStream::connect(&address)).await;
        if !matches!(connected, Ok(Ok(_))) {
            return false;
        }
        let Some(path) = &self.profile.ready_path else {
            return true;
        };
        let probe_timeout = Duration::from_secs_f64(self.profile.ready_probe_timeout_s);
        matches!(
            client
                .get(format!("http://{address}{path}"))
                .timeout(probe_timeout)
                .send()
                .await,
            Ok(response) if response.status().as_u16() == 200
        )
    }

    /// Waits until this process is ready or exits, bounded by `deadline`.
    ///
    /// For `ready_fd` processes this is purely event-driven (`tokio::select!` on the
    /// readiness channel and the child's `pidfd`); for TCP/HTTP-only processes it races
    /// listener probes and bounded exponential retry backoff against the child's `pidfd`.
    async fn wait_ready(
        &mut self,
        client: &reqwest::Client,
        deadline: tokio::time::Instant,
        timeout: Duration,
    ) -> Result<()> {
        let mut exit_watch = self
            .child
            .as_ref()
            .and_then(|child| PidExitWatch::spawn(child.id()));
        if self.exited() {
            let code = self.exit_status;
            bail!(
                "server exited with {}; see {}",
                code.map_or("an unknown status".into(), |status| status.to_string()),
                self.log.display()
            );
        }

        if self.profile.ready_fd {
            if self.records.is_none() {
                return Ok(());
            }
            let result = tokio::time::timeout_at(deadline, async {
                loop {
                    let next = {
                        let Some(records) = self.records.as_mut() else {
                            return Ok(());
                        };
                        tokio::select! {
                            biased;
                            item = records.receiver.recv() => Some(item),
                            () = wait_pid_watch(exit_watch.as_mut()) => None,
                        }
                    };
                    match next {
                        Some(Some(Ok(record))) => {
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
                                self.startup_s =
                                    self.started.map(|started| started.elapsed().as_secs_f64());
                                return Ok(());
                            }
                        }
                        Some(Some(Err(error))) => {
                            self.finish_ready_reader().await;
                            bail!(
                                "reading readiness record failed ({error}); see {}",
                                self.log.display()
                            );
                        }
                        Some(None) => {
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
                        None => {
                            self.finish_ready_reader().await;
                            let code = self.poll_exit();
                            bail!(
                                "server exited with {} before serving; see {}",
                                code.map_or("an unknown status".into(), |status| status
                                    .to_string()),
                                self.log.display()
                            );
                        }
                    }
                }
            })
            .await;
            return match result {
                Ok(inner) => inner,
                Err(_) => bail!(
                    "server was not ready on {}:{} within {}s",
                    self.profile.host,
                    self.profile.port,
                    timeout.as_secs_f64()
                ),
            };
        }

        let retry_interval = Duration::from_secs_f64(self.profile.ready_retry_interval_s);
        let result = tokio::time::timeout_at(deadline, async {
            loop {
                let probe = tokio::select! {
                    biased;
                    ready = self.probe_tcp_ready(client) => Some(ready),
                    () = wait_pid_watch(exit_watch.as_mut()) => None,
                };
                match probe {
                    Some(true) => {
                        self.startup_s =
                            self.started.map(|started| started.elapsed().as_secs_f64());
                        return Ok(());
                    }
                    None => {
                        let code = self.poll_exit();
                        bail!(
                            "server exited with {}; see {}",
                            code.map_or("an unknown status".into(), |status| status.to_string()),
                            self.log.display()
                        );
                    }
                    Some(false) => {}
                }
                let exited = tokio::select! {
                    biased;
                    () = wait_pid_watch(exit_watch.as_mut()) => true,
                    () = tokio::time::sleep(retry_interval) => false,
                };
                if exited {
                    let code = self.poll_exit();
                    bail!(
                        "server exited with {}; see {}",
                        code.map_or("an unknown status".into(), |status| status.to_string()),
                        self.log.display()
                    );
                }
            }
        })
        .await;
        match result {
            Ok(inner) => inner,
            Err(_) => bail!(
                "server was not ready on {}:{} within {}s",
                self.profile.host,
                self.profile.port,
                timeout.as_secs_f64()
            ),
        }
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

    /// Stops every process group in the process's session asynchronously using
    /// event-driven Linux `pidfd` waits: SIGTERM, then SIGKILL to what remains
    /// after `self.profile.stop_grace_s`. The leader stays unreaped until every
    /// session member has exited (or SIGKILL is sent) so its session ID cannot
    /// be recycled.
    async fn stop_async(&mut self) {
        let stop_grace = Duration::from_secs_f64(self.profile.stop_grace_s);
        if let Some(mut child) = self.child.take() {
            let leader_u32 = child.id();
            let leader = leader_u32 as libc::pid_t;
            if self.exit_status.is_none() {
                let leader_fd = service::pidfd_open(leader_u32).ok();
                let initial_members = service::session::members(leader);
                let (mut fds, _) = open_pidfds(
                    initial_members
                        .iter()
                        .filter_map(|member| u32::try_from(member.pid).ok()),
                );
                if let Some(fd) = leader_fd {
                    fds.push(fd);
                }
                service::session::signal_groups(leader, &initial_members, libc::SIGTERM);

                let deadline = Instant::now() + stop_grace;
                let mut graceful = wait_all_pidfds(fds, deadline).await;
                while graceful {
                    let remaining = service::session::members(leader);
                    if remaining.is_empty() {
                        break;
                    }
                    let (next_fds, unwatchable) = open_pidfds(
                        remaining
                            .iter()
                            .filter_map(|member| u32::try_from(member.pid).ok()),
                    );
                    service::session::signal_groups(leader, &remaining, libc::SIGTERM);
                    if next_fds.is_empty() {
                        if unwatchable || Instant::now() >= deadline {
                            graceful = false;
                            break;
                        }
                        // Every listed member returned ESRCH (already exited); re-scan /proc.
                        continue;
                    }
                    graceful = wait_all_pidfds(next_fds, deadline).await;
                }

                if !graceful || !service::session::members(leader).is_empty() {
                    let remaining = service::session::members(leader);
                    let (kill_fds, _) = open_pidfds(
                        remaining
                            .iter()
                            .filter_map(|member| u32::try_from(member.pid).ok()),
                    );
                    service::session::signal_groups(leader, &remaining, libc::SIGKILL);
                    let _ = wait_all_pidfds(kill_fds, Instant::now() + stop_grace).await;
                }

                if let Ok(Ok(status)) = tokio::task::spawn_blocking(move || child.wait()).await {
                    self.exit_status = Some(status);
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
        let deadline = tokio::time::Instant::now() + timeout;
        futures::future::try_join_all(
            self.processes
                .iter_mut()
                .map(|process| process.wait_ready(&client, deadline, timeout)),
        )
        .await?;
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
        let stop_grace = Duration::from_secs_f64(
            self.processes
                .iter()
                .map(|process| process.profile.stop_grace_s)
                .fold(0.0_f64, f64::max),
        );
        for process in &mut self.processes {
            process.stop_async().await;
        }
        let Some(runtime) = self.runtime.take() else {
            return Ok(());
        };
        let stopped = stop_runtime_processes_async(runtime.path(), stop_grace).await;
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

/// Stops every remaining process owned by `runtime_dir` asynchronously using
/// event-driven Linux `pidfd` waits: SIGTERM, then SIGKILL to any process still
/// running after `stop_grace`.
async fn stop_runtime_processes_async(runtime_dir: &Path, stop_grace: Duration) -> Result<()> {
    for signal in [libc::SIGTERM, libc::SIGKILL] {
        let deadline = Instant::now() + stop_grace;
        loop {
            let pids = runtime_pids(runtime_dir);
            if pids.is_empty() {
                return Ok(());
            }
            // Open pidfds before signalling so processes cannot exit unseen
            // or recycle their PIDs before wait registration.
            let (fds, unwatchable) = open_pidfds(pids.iter().copied());
            for &pid in &pids {
                let _ = super::load::send_signal(pid, signal);
            }
            if fds.is_empty() {
                if unwatchable || Instant::now() >= deadline {
                    break;
                }
                // Every listed PID returned ESRCH (already exited); re-scan /proc.
                continue;
            }
            if !wait_all_pidfds(fds, deadline).await {
                break;
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[tokio::test]
    async fn early_exit_fails_startup_promptly() {
        let dir = tempfile::tempdir().unwrap();
        let server = Server {
            name: "exiting".to_owned(),
            command: vec!["/bin/sh".to_owned(), "-c".to_owned(), "exit 7".to_owned()],
            published_command: vec!["/bin/sh".to_owned(), "-c".to_owned(), "exit 7".to_owned()],
            host: "127.0.0.1".to_owned(),
            port: 1,
            environment: BTreeMap::new(),
            published: BTreeSet::new(),
            replicas: Vec::new(),
            ready_path: None,
            ready_fd: true,
            stop_grace_s: 60.0,
            ready_connect_timeout_s: 1.0,
            ready_probe_timeout_s: 5.0,
            ready_retry_interval_s: 0.1,
        };
        let launch = Launch {
            command: server.command.clone(),
            published_command: server.published_command.clone(),
            working_directory: dir.path().to_path_buf(),
            environment: BTreeMap::new(),
            inherited: BTreeMap::new(),
            published: BTreeSet::new(),
        };
        let log = dir.path().join("server.log");
        let start = Instant::now();
        let err = match Deployment::start(vec![(server, launch, log)], Duration::from_secs(5)).await
        {
            Ok(_) => panic!("exiting process must fail startup"),
            Err(err) => err,
        };
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "startup failure should be event-driven, took {:?}",
            start.elapsed()
        );
        let msg = format!("{err:#}");
        assert!(
            msg.contains("exited") || msg.contains("closed its readiness descriptor"),
            "unexpected error: {msg}"
        );
    }
}
