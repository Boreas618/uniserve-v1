//! The command's socket: how a run of `uniserve serve <address>` reaches the daemon that serves
//! the package's name on this node (`specs/design.md` §3.1, §8).
//!
//! Every daemon binds `daemon.sock` in its deployment's runtime directory
//! (`$XDG_RUNTIME_DIR/uniserve/deployments/<name>/`) once its listeners are bound. A command
//! that finds the socket of its package's name accepting is the deployment's next package: it
//! sends one [`Submit`] line and reads [`Report`] lines until the change ended. A command that
//! finds no daemon there starts serving. A command that reads the deployment's time series
//! (`uniserve stats`) sends a [`Submit::Stats`] line and reads one [`Report::Series`].
//!
//! The change is on trial while the command lives: the daemon rolls it back when the
//! connection ends before the change converged, and the command's normal end follows the commit.
//! The messages are JSON, one per line.
//!
//! A change that takes the daemon's exec keeps the socket and the command's connection open
//! across it: the next image goes on reporting the change on the same connection
//! ([`Connection`]), and the command never notices the exec but by its phases.

use std::os::fd::{AsFd as _, OwnedFd};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context as _;
use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::net::UnixStream;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::package::revision::Record;

/// The service name of the socket in the deployment's runtime directory: `daemon.sock`.
const SERVICE: &str = "daemon";

/// The socket's file mode: its owner alone, as the admin socket's.
const MODE: u32 = 0o600;

/// What a command sends: one line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "submit", rename_all = "snake_case", deny_unknown_fields)]
pub enum Submit {
    /// The next package: its address, which the daemon reads itself, and the executable the
    /// command runs, which is the slow path when it is not the daemon's own.
    Package { address: String, image: PathBuf },
    /// The deployment's time series (`uniserve stats`): the metrics `names`, every metric the
    /// probes wrote when it is empty, over the last `last_s` seconds in intervals of `every_s`.
    /// The daemon responds with one [`Report::Series`].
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
    /// The change's update entered `phase` (`preparing`, `switching`, `trial`, `committed`,
    /// `rolled_back`, `abandoned`).
    Phase { phase: String },
    /// One line a second from the switch on: what the probes measured in the second before
    /// (`specs/design.md` §9), each metric's reading.
    Metrics { line: String },
    /// Before the end, once the change switched: each probe metric before and after the switch,
    /// side by side.
    Comparison { lines: Vec<String> },
    /// The time series a [`Submit::Stats`] asked for, one line each
    /// (`crate::observation::probes::series`).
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

/// What the command listener asks of the node serving the deployment.
pub(crate) trait CommandService: Send + Sync + 'static {
    /// Submits the package at `address` from executable `image`, held on trial until `held` is
    /// cancelled, carrying `connection` across an exec if one occurs.
    fn submit(
        &self,
        address: String,
        image: PathBuf,
        held: CancellationToken,
        connection: Option<OwnedFd>,
    ) -> BoxFuture<'_, Result<Record, String>>;

    /// Watches update phase transitions while the deployment serves.
    fn phases(&self) -> Option<tokio::sync::watch::Receiver<Option<(u64, proto::admin::Phase)>>>;

    /// Returns the root package of the revision currently serving.
    fn serving_package(&self) -> Option<proto::config::Package>;

    /// Reloads the daemon's probes from `package`'s module.
    fn load_probes(&self, package: Option<&proto::config::Package>);

    /// Formats one summary line of probe metrics over the last `span`.
    fn probe_line(&self, span: Duration) -> Option<String>;

    /// Formats before/after probe metric comparisons around `switched` (UNIX ns) over `span`.
    fn probe_comparison(&self, switched: i64, span: Duration) -> Vec<String>;

    /// Formats time-series lines for `names` over `last` sampled every `every`.
    fn series(&self, names: &[String], last: Duration, every: Duration) -> Vec<String>;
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

/// The bound socket, served by [`serve`] or [`serve_member`].
pub(crate) struct Listener {
    listener: super::listener::Listener,
    path: PathBuf,
}

impl Listener {
    /// Binds the socket of `deployment`, taking its path over from whoever holds it.
    ///
    /// # Errors
    ///
    /// Fails when the path cannot be found or bound.
    pub(crate) fn bind(deployment: &str) -> anyhow::Result<Self> {
        let path = socket(deployment)?;
        let listener = super::listener::Listener::bind_over(&path, MODE)
            .with_context(|| format!("binding the command's socket {}", path.display()))?;
        Ok(Self { listener, path })
    }

    /// Goes on with the socket of `deployment` the process's previous image passed on.
    ///
    /// # Errors
    ///
    /// Fails when the socket's path cannot be found.
    pub(crate) fn resume(
        listener: super::listener::Listener,
        deployment: &str,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            listener,
            path: socket(deployment)?,
        })
    }

    /// Duplicates of the listening socket and what the next image needs of it.
    ///
    /// # Errors
    ///
    /// Fails when the socket cannot be duplicated.
    pub(crate) fn hand_over(
        &mut self,
    ) -> std::io::Result<(super::listener::ListenerHandoff, Vec<OwnedFd>)> {
        self.listener.hand_over()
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

/// Serves the leader's socket until `shutdown`: each connection submits a package to `service` or
/// reads time series.
pub(crate) fn serve(
    listener: Listener,
    service: Arc<dyn CommandService>,
    shutdown: &CancellationToken,
) {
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
                    tokio::spawn(respond(stream, Arc::clone(&service)));
                }
                Err(error) => {
                    warn!(%error, "accepting on the command's socket failed");
                    return;
                }
            }
        }
    });
}

/// Serves a member's socket until `shutdown`: every submission is refused, naming the leader,
/// whose daemon applies the deployment's packages.
pub(crate) fn serve_member(listener: Listener, leader: String, shutdown: &CancellationToken) {
    let stopped = shutdown.clone();
    tokio::spawn(async move {
        loop {
            let stream = tokio::select! {
                () = stopped.cancelled() => return,
                accepted = listener.accept() => accepted,
            };
            let Ok(mut stream) = stream else { return };
            let refused = Report::Ended {
                record: None,
                refused: Some(format!(
                    "this node serves the deployment beside its leader {leader}, whose daemon \
                     takes the deployment's next package: run the command there"
                )),
            };
            let _ = write(&mut stream, &refused).await;
        }
    });
}

/// Writes `report` as one line.
async fn write<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    report: &Report,
) -> anyhow::Result<()> {
    let mut line = serde_json::to_vec(report).context("encoding a report")?;
    line.push(b'\n');
    writer.write_all(&line).await.context("writing a report")?;
    writer.flush().await.context("writing a report")
}

/// Responds one connection.
async fn respond(stream: UnixStream, service: Arc<dyn CommandService>) {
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
                    lines: service.series(&names, last, every),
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
            let target = crate::package::Package::read(&address)
                .ok()
                .and_then(|package| package.config.package);
            let serving = service.serving_package();
            let submitted = service.submit(address, image, held.clone(), connection);
            tokio::pin!(submitted);
            let mut phases = service.phases();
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
                tokio::select! {
                    ended = &mut submitted => break ended,
                    _ = second.tick() => {
                        if switched.is_some()
                            && let Some(line) = service.probe_line(Duration::from_secs(1))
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
                            if phase == proto::admin::Phase::Switching && switched.is_none() {
                                switched = Some((std::time::Instant::now(), now_nanos()));
                                service.load_probes(target.as_ref());
                            }
                            if phase == proto::admin::Phase::RolledBack {
                                service.load_probes(serving.as_ref());
                            }
                            let report = Report::Phase { phase: phase_name(phase) };
                            let _ = write(&mut writer, &report).await;
                        }
                    }
                }
            };
            watcher.abort();
            if let Some((at, nanos)) = switched {
                let lines = service.probe_comparison(nanos, at.elapsed() * 2);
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
}

/// Nanoseconds since the UNIX epoch now.
fn now_nanos() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::SystemTime::UNIX_EPOCH)
        .map_or(0, |since| {
            i64::try_from(since.as_nanos()).unwrap_or(i64::MAX)
        })
}

/// The name of an update's phase as a report states it.
fn phase_name(phase: proto::admin::Phase) -> String {
    serde_json::to_value(phase)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{phase:?}").to_lowercase())
}

/// A command's connection the process's previous image passed on with the change it follows.
pub(crate) struct Connection {
    writer: Arc<tokio::sync::Mutex<tokio::net::unix::OwnedWriteHalf>>,
    held: CancellationToken,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl Connection {
    /// Goes on with the command's connection at `descriptor`, reporting each phase `phases`
    /// states from now on.
    ///
    /// # Errors
    ///
    /// Fails when the descriptor is no Unix socket this runtime can take.
    pub(crate) fn resume(
        descriptor: OwnedFd,
        phases: Option<tokio::sync::watch::Receiver<Option<(u64, proto::admin::Phase)>>>,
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
                            phase: phase_name(phase),
                        };
                        let _ = write(&mut *writer.lock().await, &report).await;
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
