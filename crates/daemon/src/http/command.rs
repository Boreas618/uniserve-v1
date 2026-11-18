//! The command's socket: how a run of `uniserve serve <address>` reaches the daemon that serves
//! the package's name on this node (`specs/design.md` §3.1, §8).
//!
//! Every daemon binds `daemon.sock` in its deployment's runtime directory
//! (`$XDG_RUNTIME_DIR/uniserve/deployments/<name>/`) once its listeners are bound. A command
//! that finds the socket of its package's name accepting is the deployment's next package: it
//! sends one [`Submit`] line and reads [`Report`] lines until the change ended. A command that
//! finds no daemon there starts serving.
//!
//! The change is on trial while the command lives: the daemon rolls it back when the
//! connection ends before the change converged (`super::node::Submission`), and the command's
//! normal end follows the commit. The messages are JSON, one per line.
//!
//! A hot restart's successor converges a change whose daemon options it took
//! ([`Report::Ended`] with a converging record): the command then asks the successor, which
//! bound the same socket, for the end of that revision ([`Submit::Revision`]).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::net::UnixStream;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::package::revision::{Outcome, Record};

/// The service name of the socket in the deployment's runtime directory: `daemon.sock`.
const SERVICE: &str = "daemon";

/// The socket's file mode: its owner alone, as the admin socket's.
const MODE: u32 = 0o600;

/// How often the end of a revision a successor converges is read again.
const POLL: Duration = Duration::from_millis(250);

/// What a command sends: one line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "submit", rename_all = "snake_case", deny_unknown_fields)]
pub enum Submit {
    /// The next package: its address, which the daemon reads itself, and the executable the
    /// command runs, which is the slow path when it is not the daemon's own.
    Package { address: String, image: PathBuf },
    /// The end of revision `revision`, which a hot restart's successor converges.
    Revision { revision: u64 },
}

/// What the daemon answers: lines until [`Report::Ended`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "report", rename_all = "snake_case")]
pub enum Report {
    /// The change's update entered `phase` (`preparing`, `switching`, `trial`, `committed`,
    /// `rolled_back`, `abandoned`).
    Phase { phase: String },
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

/// The bound socket, served by [`serve`] or [`serve_member`].
pub(crate) struct Listener {
    listener: super::listener::Listener,
    path: PathBuf,
}

impl Listener {
    /// Binds the socket of `deployment`, taking its path over from whoever holds it (a hot
    /// restart's predecessor).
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
/// waits for the end of a revision.
pub(crate) fn serve(
    listener: Listener,
    node: Arc<super::node::Node>,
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
                    tokio::spawn(answer(stream, Arc::clone(&node)));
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

/// Answers one connection.
async fn answer(stream: UnixStream, node: Arc<super::node::Node>) {
    let (reader, mut writer) = stream.into_split();
    let mut reader = BufReader::new(reader);
    let mut line = String::new();
    let submit = match reader.read_line(&mut line).await {
        Ok(0) => return,
        Ok(_) => serde_json::from_str::<Submit>(&line).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    };
    let ended = match submit {
        Err(error) => Report::Ended {
            record: None,
            refused: Some(format!("the submission does not read: {error}")),
        },
        Ok(Submit::Revision { revision }) => ended_revision(&node, revision).await,
        Ok(Submit::Package { address, image }) => {
            // The command's end, before the change converged, rolls it back: its connection
            // reads end of file, or fails.
            let held = CancellationToken::new();
            let watched = held.clone();
            let watcher = tokio::spawn(async move {
                let mut rest = Vec::new();
                let _ = tokio::io::AsyncReadExt::read_to_end(&mut reader, &mut rest).await;
                watched.cancel();
            });
            let submitted = node.submit(address, image, held.clone());
            tokio::pin!(submitted);
            let mut phases = node.phases();
            let mut last = None;
            let ended = loop {
                let changed = async {
                    match phases.as_mut() {
                        Some(phases) => phases.changed().await.is_ok(),
                        None => std::future::pending().await,
                    }
                };
                tokio::select! {
                    ended = &mut submitted => break ended,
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
                            let report = Report::Phase { phase: phase_name(phase) };
                            let _ = write(&mut writer, &report).await;
                        }
                    }
                }
            };
            watcher.abort();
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

/// The name of an update's phase as a report states it.
fn phase_name(phase: proto::admin::Phase) -> String {
    serde_json::to_value(phase)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{phase:?}").to_lowercase())
}

/// The end of revision `revision`: its record once it no longer converges.
async fn ended_revision(node: &super::node::Node, revision: u64) -> Report {
    loop {
        match node.revision(revision) {
            Ok(record) if record.result != Outcome::Converging => {
                return Report::Ended {
                    record: Some(Box::new(record)),
                    refused: None,
                };
            }
            Ok(_) => tokio::time::sleep(POLL).await,
            Err(error) => {
                return Report::Ended {
                    record: None,
                    refused: Some(format!("{error:#}")),
                };
            }
        }
    }
}
