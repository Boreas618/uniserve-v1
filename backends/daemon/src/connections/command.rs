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
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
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

/// Upper bound on a single `/admin/query` JSON response body (64 MiB).
const MAX_ADMIN_QUERY_BYTES: usize = 64 << 20;

/// Issues a read-only SQL statement against `/admin/query` on the leader's Unix `admin.sock`,
/// bounding every I/O operation (using [`crate::config::AdminConfig`]'s `node_lease` per attempt,
/// capped by any remaining `wait` budget) and retrying HTTP `503` responses according to the
/// server's RFC 9110 `Retry-After` header until `wait` elapses.
///
/// When `wait` is zero, performs a single bounded request without retrying HTTP `503`.
///
/// # Errors
///
/// Returns a human-readable message if connecting, reading, decoding JSON, or waiting past
/// `wait` fails, or if an HTTP `503` response omits a valid `Retry-After` delay.
pub fn query_admin(
    admin: &Path,
    statement: &str,
    wait: Duration,
) -> Result<Vec<serde_json::Value>, String> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("starting admin query runtime: {error}"))?;
    let cancel = CancellationToken::new();
    runtime.block_on(query_admin_async(admin, statement, wait, &cancel))
}

/// Async cancellable variant of [`query_admin`]: uses native async Unix-socket I/O and
/// `tokio::time::sleep` selected against `cancel` for RFC 9110 `Retry-After` waits.
///
/// # Errors
///
/// As [`query_admin`], plus early cancellation if `cancel` is triggered.
pub async fn query_admin_async(
    admin: &Path,
    statement: &str,
    wait: Duration,
    cancel: &CancellationToken,
) -> Result<Vec<serde_json::Value>, String> {
    query_admin_with_attempt_timeout(
        admin,
        statement,
        wait,
        crate::config::AdminConfig::default().node_lease,
        cancel,
    )
    .await
}

async fn query_admin_with_attempt_timeout(
    admin: &Path,
    statement: &str,
    wait: Duration,
    attempt_timeout: Duration,
    cancel: &CancellationToken,
) -> Result<Vec<serde_json::Value>, String> {
    let deadline = (!wait.is_zero()).then(|| Instant::now() + wait);
    let target = format!("/admin/query?q={}", percent_encode(statement));

    loop {
        if cancel.is_cancelled() {
            return Err("/admin/query cancelled".to_owned());
        }
        let io_timeout = match deadline {
            Some(limit) => {
                let remaining = limit.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(format!(
                        "/admin/query timed out after {:.3} s",
                        wait.as_secs_f64()
                    ));
                }
                remaining.min(attempt_timeout)
            }
            // `--wait 0` disables retries (single attempt), never socket I/O timeouts.
            None => attempt_timeout,
        };
        let response = unix_http_get_async(admin, &target, io_timeout, cancel).await?;
        if response.status == 200 {
            let value: serde_json::Value = serde_json::from_slice(&response.body)
                .map_err(|error| format!("decoding /admin/query JSON: {error}"))?;
            return value
                .as_array()
                .cloned()
                .ok_or_else(|| "expected JSON array from /admin/query".to_owned());
        }

        if response.status == 503
            && let Some(limit) = deadline
            && let Some(retry_secs) = response
                .retry_after
                .as_deref()
                .and_then(|value| value.trim().parse::<f64>().ok())
                .filter(|secs| secs.is_finite() && *secs >= 0.0)
        {
            let remaining = limit.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(format!(
                    "/admin/query timed out after {:.3} s",
                    wait.as_secs_f64()
                ));
            }
            let delay = Duration::from_secs_f64(retry_secs).min(remaining);
            if !delay.is_zero() {
                tokio::select! {
                    () = cancel.cancelled() => {
                        return Err("/admin/query cancelled".to_owned());
                    }
                    () = tokio::time::sleep(delay) => {}
                }
            }
            if Instant::now() < limit {
                continue;
            }
        }

        let text = String::from_utf8_lossy(&response.body);
        return Err(format!("/admin/query answered {}: {text}", response.status));
    }
}

struct AdminHttpResponse {
    status: u16,
    retry_after: Option<String>,
    body: Vec<u8>,
}

async fn unix_http_get_async(
    admin: &Path,
    target: &str,
    io_timeout: Duration,
    cancel: &CancellationToken,
) -> Result<AdminHttpResponse, String> {
    let io_future = async {
        let mut stream = UnixStream::connect(admin)
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;

        let request = format!("GET {target} HTTP/1.1\r\nHost: admin\r\nConnection: close\r\n\r\n");
        stream
            .write_all(request.as_bytes())
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;
        stream
            .flush()
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader
            .read_line(&mut status_line)
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse::<u16>().ok())
            .ok_or_else(|| format!("malformed HTTP status line: {:?}", status_line.trim()))?;

        let mut content_length: Option<usize> = None;
        let mut chunked = false;
        let mut retry_after = None;
        loop {
            let mut header = String::new();
            let read = reader
                .read_line(&mut header)
                .await
                .map_err(|error| format!("{}: {error}", admin.display()))?;
            if read == 0 {
                break;
            }
            let trimmed = header.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some((name, value)) = trimmed.split_once(':') {
                let value = value.trim();
                if name.eq_ignore_ascii_case("content-length") {
                    content_length = value.parse::<usize>().ok();
                } else if name.eq_ignore_ascii_case("transfer-encoding")
                    && value.to_ascii_lowercase().contains("chunked")
                {
                    chunked = true;
                } else if name.eq_ignore_ascii_case("retry-after") {
                    retry_after = Some(value.to_owned());
                }
            }
        }

        let body = if chunked {
            read_chunked_body_async(&mut reader, admin).await?
        } else if let Some(len) = content_length {
            if len > MAX_ADMIN_QUERY_BYTES {
                return Err(format!(
                    "/admin/query response of {len} bytes exceeds {MAX_ADMIN_QUERY_BYTES}-byte limit"
                ));
            }
            let mut body = vec![0_u8; len];
            reader
                .read_exact(&mut body)
                .await
                .map_err(|error| format!("{}: {error}", admin.display()))?;
            body
        } else {
            let mut body = Vec::new();
            reader
                .take((MAX_ADMIN_QUERY_BYTES + 1) as u64)
                .read_to_end(&mut body)
                .await
                .map_err(|error| format!("{}: {error}", admin.display()))?;
            if body.len() > MAX_ADMIN_QUERY_BYTES {
                return Err(format!(
                    "/admin/query response exceeds {MAX_ADMIN_QUERY_BYTES}-byte limit"
                ));
            }
            body
        };

        Ok(AdminHttpResponse {
            status,
            retry_after,
            body,
        })
    };

    tokio::select! {
        () = cancel.cancelled() => Err("/admin/query cancelled".to_owned()),
        outcome = tokio::time::timeout(io_timeout, io_future) => {
            outcome.map_err(|_| {
                format!(
                    "{}: /admin/query I/O timed out after {:.3} s",
                    admin.display(),
                    io_timeout.as_secs_f64()
                )
            })?
        }
    }
}

async fn read_chunked_body_async(
    reader: &mut BufReader<UnixStream>,
    admin: &Path,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let read = reader
            .read_line(&mut size_line)
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;
        if read == 0 {
            return Err("unexpected EOF while reading chunked HTTP body".to_owned());
        }
        let size_hex = size_line
            .trim()
            .split(';')
            .next()
            .unwrap_or_default()
            .trim();
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|error| format!("invalid chunk size '{size_hex}': {error}"))?;
        if chunk_len == 0 {
            break;
        }
        if out.len().saturating_add(chunk_len) > MAX_ADMIN_QUERY_BYTES {
            return Err(format!(
                "/admin/query chunked response exceeds {MAX_ADMIN_QUERY_BYTES}-byte limit"
            ));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader
            .read_exact(&mut out[start..])
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;
        let mut crlf = [0_u8; 2];
        reader
            .read_exact(&mut crlf)
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;
    }
    Ok(out)
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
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
            let held = CancellationToken::new();
            let watched = held.clone();
            let watcher = tokio::spawn(async move {
                let mut rest = Vec::new();
                let _ = tokio::io::AsyncReadExt::read_to_end(&mut reader, &mut rest).await;
                watched.cancel();
            });
            let submitted = node.submit_package(address, image, sysroot, held.clone(), connection);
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
                            let _ = write(&mut writer, &Report::Phase { phase }).await;
                        }
                    }
                    _ = second.tick() => {
                        if switched.is_some()
                            && let Some(line) = node.probe_line_completed(Duration::from_secs(1))
                        {
                            let _ = write(&mut writer, &Report::Metrics { line }).await;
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
                            let _ = write(&mut writer, &report).await;
                        }
                    }
                }
            };
            watcher.abort();
            if let Some((at, nanos)) = switched {
                let lines = node.probe_comparison(nanos, at.elapsed() * 2);
                if !lines.is_empty() {
                    let _ = write(&mut writer, &Report::Comparison { lines }).await;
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
    };
    let _ = write(&mut writer, &ended).await;
    node.on_ended();
}

/// The line a command reports for an update's wait for real traffic ([`TrafficWait`]): that the
/// update waits and for how long at most, or that the request it waited for arrived. A wait that
/// ran out reports nothing here: the refusal that follows states it.
fn traffic_line(wait: TrafficWait) -> Option<String> {
    match wait {
        TrafficWait::Waiting(timeout) => Some(format!(
            "waiting up to {} s for real requests: the sanitizer verifies an update only on real \
             traffic, and the replay buffer holds no batch of {} or more concurrent requests to \
             calibrate on",
            timeout.as_secs(),
            crate::leader::replay_buffer::TARGET_CALIBRATION_ROWS
        )),
        TrafficWait::Arrived(after) => Some(format!(
            "real requests arrived after {:.1} s: the update goes on",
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

    #[test]
    fn query_admin_retries_503_and_decodes_chunked_json_over_unix_socket() {
        use std::io::{BufRead as _, BufReader as StdBufReader, Write as _};
        use std::os::unix::net::UnixListener;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("admin.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let server_calls = Arc::clone(&calls);
        let server = std::thread::spawn(move || {
            for stream in listener.incoming().flatten().take(3) {
                let mut reader = StdBufReader::new(stream);
                let mut line = String::new();
                let _ = reader.read_line(&mut line);
                loop {
                    let mut header = String::new();
                    if reader.read_line(&mut header).unwrap_or(0) == 0
                        || header == "\r\n"
                        || header == "\n"
                    {
                        break;
                    }
                }
                let idx = server_calls.fetch_add(1, Ordering::Relaxed);
                let mut stream = reader.into_inner();
                let response = if idx == 0 {
                    // RFC 9110 `Retry-After: 0` is valid and must retry immediately.
                    "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy".to_owned()
                } else if idx == 1 {
                    "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0.01\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy".to_owned()
                } else {
                    let body = r#"[{"replica":"0","value":3}]"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:X}\r\n{body}\r\n0\r\n\r\n",
                        body.len()
                    )
                };
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            }
        });

        let rows = query_admin(&sock, "SELECT 1", Duration::from_secs(5)).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["replica"], "0");
        assert_eq!(rows[0]["value"], 3);
        server.join().unwrap();
    }

    #[test]
    fn query_admin_bounds_io_timeout_by_wait_and_rejects_503_without_retry_after() {
        use std::io::{Read as _, Write as _};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("admin.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        // 1. Server sends 503 without Retry-After: caller fails immediately without inventing a
        //    hardcoded retry delay.
        // 2. Server stalls on second connection: bounded by `wait`.
        // 3. Server stalls on third connection with `wait == Duration::ZERO`: still bounded by
        //    per-attempt timeout (never infinite).
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let mut buf = [0_u8; 256];
            let _ = s1.read(&mut buf);
            let _ = s1.write_all(
                b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy",
            );
            let _ = s1.flush();

            let (_s2, _) = listener.accept().unwrap();
            let (_s3, _) = listener.accept().unwrap();
            let _ = done_rx.recv();
        });

        let err = query_admin(&sock, "SELECT 1", Duration::from_secs(5)).unwrap_err();
        assert!(err.contains("503"), "{err}");

        let started = Instant::now();
        let err = query_admin(&sock, "SELECT 1", Duration::from_millis(80)).unwrap_err();
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(2),
            "socket read must be bounded by `wait`, elapsed {elapsed:?}, err={err}"
        );

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let cancel = CancellationToken::new();
        let started = Instant::now();
        let err = runtime
            .block_on(query_admin_with_attempt_timeout(
                &sock,
                "SELECT 1",
                Duration::ZERO,
                Duration::from_millis(80),
                &cancel,
            ))
            .unwrap_err();
        assert!(
            started.elapsed() < Duration::from_secs(2) && err.contains("timed out"),
            "wait == 0 must keep finite per-attempt I/O timeout, err={err}"
        );
        let _ = done_tx.send(());
        server.join().unwrap();
    }

    #[tokio::test]
    async fn query_admin_async_cancels_during_retry_after_wait() {
        use tokio::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("admin.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let (replied_tx, replied_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = [0_u8; 256];
            let _ = stream.read(&mut buf).await;
            let _ = stream
                .write_all(
                    b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 60\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy",
                )
                .await;
            let _ = stream.flush().await;
            let _ = replied_tx.send(());
        });

        let cancel = CancellationToken::new();
        let cancel_bg = cancel.clone();
        tokio::spawn(async move {
            let _ = replied_rx.await;
            cancel_bg.cancel();
        });

        let started = Instant::now();
        let err = query_admin_async(&sock, "SELECT 1", Duration::from_secs(60), &cancel)
            .await
            .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "cancel must abort Retry-After immediately, elapsed {:?}",
            started.elapsed()
        );
        server.await.unwrap();
    }
}
