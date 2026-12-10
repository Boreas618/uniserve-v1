//! The helper's side of the `hlse-download` interface ([`service::download`]): the service
//! that answers its requests, and the descriptors and lifeline the helper takes from its
//! supervisor.
//!
//! While a request is resolved the service sends [`Response::Resolving`] every [`HEARTBEAT`], so
//! its supervisor bounds its wait by the helper's silence rather than by the transfer. The
//! helper's own requests to the Hub are bounded by the timeouts of
//! [`HubSettings`], which it reads from its environment.

use std::future::Future;
use std::io;
use std::os::fd::{AsFd as _, BorrowedFd};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use service::Connection;
use service::download::{Checkpoint, HEARTBEAT, Lookup, Request, Response};
use tokio::net::unix::pipe::Receiver as PipeReceiver;

use crate::Progress;
use crate::error::{Error, Result};
use crate::hub::{Hub, HubAsset, HubSettings};

/// Dispatcher executing [`Request`]s inside `hlse-download` against local directories and a
/// cached [`Hub`] client.
#[derive(Default)]
pub struct Service {
    settings: Option<HubSettings>,
    hub: Mutex<Option<Arc<Hub>>>,
}

impl Service {
    /// Creates a service resolving local directories and Hugging Face Hub checkpoints using
    /// `HF_*` environment settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a service bound to explicit [`HubSettings`].
    pub fn with_hub(settings: HubSettings) -> Self {
        Self {
            settings: Some(settings),
            hub: Mutex::new(None),
        }
    }

    /// Returns the cached [`Hub`] client, constructing it once on first use so connection pools
    /// and TLS sessions are reused across requests.
    fn hub(&self) -> Result<Arc<Hub>> {
        let mut slot = self.hub.lock().unwrap_or_else(|poison| poison.into_inner());
        if let Some(hub) = slot.as_ref() {
            return Ok(Arc::clone(hub));
        }
        let hub = match &self.settings {
            Some(settings) => Hub::new(settings.clone())?,
            None => Hub::from_env()?,
        };
        let hub = Arc::new(hub);
        *slot = Some(Arc::clone(&hub));
        Ok(hub)
    }

    /// Dispatches one typed request.
    pub async fn dispatch(&self, request: Request) -> Response {
        let progress = Progress::new();
        self.dispatch_with_progress(request, &progress).await
    }

    async fn dispatch_with_progress(&self, request: Request, progress: &Progress) -> Response {
        match self.dispatch_inner(request, progress).await {
            Ok(response) => response,
            Err(error) => Response::Error {
                message: error.to_string(),
            },
        }
    }

    async fn dispatch_inner(&self, request: Request, progress: &Progress) -> Result<Response> {
        let (locator, files, lookup) = match request {
            Request::Ping => return Ok(Response::Pong),
            // A medium answers with its memory file beside the frame, which `serve` sends.
            Request::FetchMedia(_) => {
                return Ok(Response::Error {
                    message: "a medium is fetched only on a channel (`Service::serve`)".to_owned(),
                });
            }
            Request::ResolveCheckpoint {
                locator,
                files,
                lookup,
            } => (locator, files, lookup),
        };

        let resolved = match lookup {
            Lookup::Cached => self.resolve_cached(&locator)?,
            Lookup::Fetched => Some(
                self.resolve_fetched(&locator, files.as_deref(), progress)
                    .await?,
            ),
            // A pinned release is resolved through the Hub alone, never as a local path.
            Lookup::Pinned => {
                let asset = HubAsset::parse_pin(&locator)?;
                let hub = self.hub()?;
                let snapshot = hub
                    .snapshot_with_progress(&asset, files.as_deref(), progress)
                    .await?;
                Some(Checkpoint {
                    directory: snapshot.directory().to_path_buf(),
                    files: snapshot.files().to_vec(),
                    locked: Some(asset.locked(snapshot.commit())),
                })
            }
        };

        Ok(match resolved {
            Some(checkpoint) => Response::Checkpoint(checkpoint),
            None => Response::NotFound,
        })
    }

    fn resolve_cached(&self, locator: &str) -> Result<Option<Checkpoint>> {
        if let Some(path) = local_path(locator) {
            return Ok(path.is_dir().then(|| Checkpoint {
                directory: path.to_path_buf(),
                files: Vec::new(),
                locked: None,
            }));
        }
        if is_hub_locator(locator) {
            let asset = HubAsset::parse_locator(locator)?;
            let hub = self.hub()?;
            return Ok(hub.try_cached_snapshot(&asset)?.map(|snapshot| Checkpoint {
                directory: snapshot.directory().to_path_buf(),
                files: snapshot.files().to_vec(),
                locked: Some(asset.locked(snapshot.commit())),
            }));
        }
        if let Some(scheme) = uri_scheme(locator) {
            return Err(Error::UnsupportedSource {
                scheme: scheme.to_owned(),
                locator: locator.to_owned(),
            });
        }
        Ok(None)
    }

    async fn resolve_fetched(
        &self,
        locator: &str,
        files: Option<&[String]>,
        progress: &Progress,
    ) -> Result<Checkpoint> {
        if let Some(path) = local_path(locator) {
            if !path.is_dir() {
                return Err(Error::invalid(format!(
                    "checkpoint directory {} does not exist",
                    path.display()
                )));
            }
            return Ok(Checkpoint {
                directory: path.to_path_buf(),
                files: Vec::new(),
                locked: None,
            });
        }
        if is_hub_locator(locator) {
            let asset = HubAsset::parse_locator(locator)?;
            let hub = self.hub()?;
            let snapshot = hub.snapshot_with_progress(&asset, files, progress).await?;
            return Ok(Checkpoint {
                directory: snapshot.directory().to_path_buf(),
                files: snapshot.files().to_vec(),
                locked: Some(asset.locked(snapshot.commit())),
            });
        }
        if let Some(scheme) = uri_scheme(locator) {
            return Err(Error::UnsupportedSource {
                scheme: scheme.to_owned(),
                locator: locator.to_owned(),
            });
        }
        Err(Error::invalid(format!(
            "checkpoint locator `{locator}` matched no supported source"
        )))
    }

    /// Serves requests on `connection` until the peer closes it or `stop` fires.
    ///
    /// # Errors
    ///
    /// Returns any unexpected socket or frame decoding failure.
    pub fn serve(
        &self,
        mut connection: Connection,
        stop: Option<BorrowedFd<'_>>,
        runtime: &tokio::runtime::Runtime,
    ) -> io::Result<()> {
        loop {
            let request = match recv_request(&mut connection, stop) {
                Ok(Some(request)) => request,
                Ok(None) => return Ok(()),
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                Err(error) => return Err(error),
            };
            match request {
                Request::FetchMedia(fetch) => {
                    let progress = Progress::new();
                    let Some(fetched) = runtime.block_on(heartbeating(
                        crate::media::fetch_with_progress(&fetch, &progress),
                        &progress,
                        &mut connection,
                        stop,
                    ))?
                    else {
                        return Ok(());
                    };
                    match fetched {
                        Ok(fetched) => {
                            let response = Response::Media {
                                bytes: fetched.bytes,
                            };
                            connection.send_with(&response, &[fetched.file.as_fd()])?;
                            connection.flush()?;
                        }
                        Err(message) => connection.deliver(&Response::Error { message })?,
                    }
                }
                request => {
                    let progress = Progress::new();
                    let Some(response) = runtime.block_on(heartbeating(
                        self.dispatch_with_progress(request, &progress),
                        &progress,
                        &mut connection,
                        stop,
                    ))?
                    else {
                        return Ok(());
                    };
                    connection.deliver(&response)?;
                }
            }
        }
    }
}

/// Extracts a local filesystem path when `locator` explicitly names one (`file://`, absolute or
/// dot-relative path, or an existing local directory).
fn local_path(locator: &str) -> Option<&Path> {
    if let Some(rest) = locator.strip_prefix("file://") {
        return Some(Path::new(rest));
    }
    let path = Path::new(locator);
    if path.is_dir()
        || locator.starts_with('/')
        || locator.starts_with("./")
        || locator.starts_with("../")
        || locator == "."
        || locator == ".."
    {
        return Some(path);
    }
    None
}

/// Whether `locator` is a valid Hugging Face Hub locator (`hf://...` or bare `<owner>/<name>`).
fn is_hub_locator(locator: &str) -> bool {
    if let Some(rest) = locator.strip_prefix("hf://") {
        return HubAsset::parse(rest).is_ok();
    }
    if uri_scheme(locator).is_some() {
        return false;
    }
    !Path::new(locator).is_dir() && HubAsset::parse(locator).is_ok()
}

/// Returns the URI scheme before `"://"` when `locator` is a valid URI.
fn uri_scheme(locator: &str) -> Option<&str> {
    let (scheme, _) = locator.split_once("://")?;
    let valid = !scheme.is_empty()
        && scheme
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'));
    valid.then_some(scheme)
}

/// Runs `work`, reporting [`Response::Resolving`] on `connection` on each [`HEARTBEAT`] tick
/// where `progress` advanced (so stalled transfers remain silent and trigger the client's silence
/// detector while active transfers stay alive indefinitely), or returning `Ok(None)` immediately
/// when `stop` becomes readable.
async fn heartbeating<T>(
    work: impl Future<Output = T>,
    progress: &Progress,
    connection: &mut Connection,
    stop: Option<BorrowedFd<'_>>,
) -> io::Result<Option<T>> {
    tokio::pin!(work);
    let stop_pipe = match stop {
        Some(fd) => Some(PipeReceiver::from_owned_fd(fd.try_clone_to_owned()?)?),
        None => None,
    };
    let mut last_progress = progress.load();
    let start = tokio::time::Instant::now() + HEARTBEAT;
    let mut heartbeat = tokio::time::interval_at(start, HEARTBEAT);
    loop {
        tokio::select! {
            answer = &mut work => return Ok(Some(answer)),
            _ = heartbeat.tick() => {
                let current = progress.load();
                if current != last_progress {
                    last_progress = current;
                    connection.deliver(&Response::Resolving)?;
                }
            }
            ready = async {
                match &stop_pipe {
                    Some(pipe) => pipe.readable().await,
                    None => std::future::pending().await,
                }
            } => {
                ready?;
                return Ok(None);
            }
        }
    }
}

fn recv_request(
    connection: &mut Connection,
    stop: Option<BorrowedFd<'_>>,
) -> io::Result<Option<Request>> {
    loop {
        if let Some(request) = connection.try_recv::<Request>()? {
            return Ok(Some(request));
        }
        match stop {
            Some(interrupt) => {
                if connection.wait_or(interrupt, Duration::MAX)? {
                    return Ok(None);
                }
            }
            None => connection.wait(Duration::MAX)?,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::os::unix::net::UnixStream;
    use std::path::{Path, PathBuf};

    use super::*;

    #[tokio::test]
    async fn dispatch_handles_ping_local_and_rejects_invalid_locators() {
        let service = Service::new();
        assert_eq!(service.dispatch(Request::Ping).await, Response::Pong);

        let dir = tempfile::tempdir().unwrap();
        let resp = service
            .dispatch(Request::ResolveCheckpoint {
                locator: dir.path().display().to_string(),
                files: None,
                lookup: Lookup::Fetched,
            })
            .await;
        assert_eq!(
            resp,
            Response::Checkpoint(Checkpoint {
                directory: dir.path().to_path_buf(),
                files: Vec::new(),
                locked: None,
            })
        );

        let resp = service
            .dispatch(Request::ResolveCheckpoint {
                locator: "bad/../asset".to_owned(),
                files: None,
                lookup: Lookup::Fetched,
            })
            .await;
        assert!(matches!(resp, Response::Error { .. }));

        let resp = service
            .dispatch(Request::ResolveCheckpoint {
                locator: "s3://unregistered-bucket/model".to_owned(),
                files: None,
                lookup: Lookup::Fetched,
            })
            .await;
        assert!(matches!(resp, Response::Error { .. }));
    }

    /// A pinned locator resolves only as a Hub release at a stated revision: a local directory
    /// or an unpinned repository is refused.
    #[tokio::test]
    async fn a_pinned_locator_resolves_only_as_a_hub_revision() {
        let service = Service::new();
        let dir = tempfile::tempdir().unwrap();
        for locator in [
            dir.path().display().to_string(),
            format!("file://{}", dir.path().display()),
            "hf://org/model".to_owned(),
            "org/model@main".to_owned(),
        ] {
            let resp = service
                .dispatch(Request::ResolveCheckpoint {
                    locator: locator.clone(),
                    files: None,
                    lookup: Lookup::Pinned,
                })
                .await;
            assert!(
                matches!(resp, Response::Error { .. }),
                "{locator}: {resp:?}"
            );
        }
    }

    /// A Hugging Face repository `models--Org--Model` in the cache `hub` whose `refs/main` names
    /// `commit`, a snapshot of it holding `sub/config.json`; returns that folder.
    fn snapshot_of(hub: &Path, commit: &str) -> PathBuf {
        let repository = hub.join("models--Org--Model");
        let folder = repository.join("snapshots").join(commit).join("sub");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("config.json"), "{}").unwrap();
        std::fs::create_dir_all(repository.join("refs")).unwrap();
        std::fs::write(repository.join("refs/main"), commit).unwrap();
        folder
    }

    /// The service's answer to resolving `locator` as `lookup` states.
    async fn resolved(service: &Service, locator: &str, lookup: Lookup) -> Response {
        service
            .dispatch(Request::ResolveCheckpoint {
                locator: locator.to_owned(),
                files: None,
                lookup,
            })
            .await
    }

    /// A repository's folder resolves, at the commit its branch names, from the user's default
    /// Hub cache when `XDG_CACHE_HOME` moves the primary one elsewhere, and the answer locks the
    /// locator at that commit and folder. The lock resolves to the same snapshot after the branch
    /// moves on, while the locator as stated follows the branch.
    #[tokio::test]
    async fn a_resolution_locks_the_commit_and_folder_it_read() {
        let home = tempfile::tempdir().unwrap();
        let xdg = tempfile::tempdir().unwrap();
        let variables = [
            ("HOME", home.path().display().to_string()),
            ("XDG_CACHE_HOME", xdg.path().display().to_string()),
            ("HF_HUB_OFFLINE", "1".to_owned()),
        ];
        let settings = HubSettings::from_variables(|name| {
            variables
                .iter()
                .find(|(variable, _)| *variable == name)
                .map(|(_, value)| value.clone())
        })
        .unwrap();
        assert_eq!(settings.cache, xdg.path().join("huggingface/hub"));
        let fallback = home.path().join(".cache/huggingface/hub");
        let first = "1111111111111111111111111111111111111111";
        let read = snapshot_of(&fallback, first);
        let service = Service::with_hub(settings);

        let locked = format!("hf://Org/Model@{first}/sub");
        assert_eq!(
            resolved(&service, "Org/Model/sub", Lookup::Cached).await,
            Response::Checkpoint(Checkpoint {
                directory: read.clone(),
                files: Vec::new(),
                locked: Some(locked.clone()),
            })
        );

        let second = "2222222222222222222222222222222222222222";
        let moved = snapshot_of(&fallback, second);
        assert!(matches!(
            resolved(&service, "Org/Model/sub", Lookup::Cached).await,
            Response::Checkpoint(Checkpoint { directory, .. }) if directory == moved
        ));
        assert_eq!(
            resolved(&service, &locked, Lookup::Pinned).await,
            Response::Checkpoint(Checkpoint {
                directory: read,
                files: Vec::new(),
                locked: Some(locked.clone()),
            })
        );
    }

    /// While a resolution advances `progress`, `heartbeating` reports `Response::Resolving` on
    /// each heartbeat and then delivers the answer; a stalled resolution with zero progress emits
    /// no fake heartbeats; when `stop` fires mid-operation, it cancels promptly.
    #[test]
    fn heartbeating_reports_progress_and_cancels_on_stop_fd() {
        let (client_sock, server_sock) = UnixStream::pair().unwrap();
        let mut server_conn = Connection::new(server_sock).unwrap();
        let mut client_conn = Connection::new(client_sock).unwrap();

        let server_thread = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let progress = Progress::new();
            let worker_progress = progress.clone();
            let answer = runtime
                .block_on(heartbeating(
                    async move {
                        worker_progress.advance(1024);
                        tokio::time::sleep(HEARTBEAT * 5 / 4).await;
                        worker_progress.advance(1024);
                        tokio::time::sleep(HEARTBEAT * 5 / 4).await;
                        Response::Pong
                    },
                    &progress,
                    &mut server_conn,
                    None,
                ))
                .unwrap()
                .unwrap();
            server_conn.deliver(&answer).unwrap();
        });

        let mut reports = 0;
        let answer = loop {
            match client_conn.recv_next::<Response>().unwrap() {
                Response::Resolving => reports += 1,
                other => break other,
            }
        };
        assert_eq!(answer, Response::Pong);
        assert_eq!(reports, 2, "one report per heartbeat with byte progress");
        server_thread.join().unwrap();

        // Zero progress emits zero Resolving frames so a stalled download triggers client silence.
        let (stalled_client, stalled_server) = UnixStream::pair().unwrap();
        let mut stalled_server_conn = Connection::new(stalled_server).unwrap();
        let mut stalled_client_conn = Connection::new(stalled_client).unwrap();
        let stalled_thread = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let progress = Progress::new();
            let answer = runtime
                .block_on(heartbeating(
                    async {
                        tokio::time::sleep(HEARTBEAT * 3 / 2).await;
                        Response::Pong
                    },
                    &progress,
                    &mut stalled_server_conn,
                    None,
                ))
                .unwrap()
                .unwrap();
            stalled_server_conn.deliver(&answer).unwrap();
        });
        assert_eq!(
            stalled_client_conn.recv_next::<Response>().unwrap(),
            Response::Pong,
            "stalled zero-progress work must not emit fake Resolving heartbeats"
        );
        stalled_thread.join().unwrap();

        // Stop descriptor immediately cancels an in-flight future.
        let (stop_read, mut stop_write) = std::io::pipe().unwrap();
        let (_c2, s2) = UnixStream::pair().unwrap();
        let mut s2_conn = Connection::new(s2).unwrap();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            let _ = stop_write.write_all(b"x");
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let started = std::time::Instant::now();
        let progress = Progress::new();
        let stopped = runtime
            .block_on(heartbeating(
                std::future::pending::<()>(),
                &progress,
                &mut s2_conn,
                Some(stop_read.as_fd()),
            ))
            .unwrap();
        assert!(stopped.is_none(), "stop fd should cancel in-flight work");
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn service_serves_typed_msgpack_frames_over_socketpair() {
        let (client_sock, server_sock) = UnixStream::pair().unwrap();
        let server_conn = Connection::new(server_sock).unwrap();
        let mut client_conn = Connection::new(client_sock).unwrap();

        let server_thread = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            Service::new().serve(server_conn, None, &runtime).unwrap();
        });

        client_conn.deliver(&Request::Ping).unwrap();
        assert_eq!(client_conn.recv_next::<Response>().unwrap(), Response::Pong);

        let dir = tempfile::tempdir().unwrap();
        client_conn
            .deliver(&Request::ResolveCheckpoint {
                locator: dir.path().display().to_string(),
                files: None,
                lookup: Lookup::Cached,
            })
            .unwrap();
        assert_eq!(
            client_conn.recv_next::<Response>().unwrap(),
            Response::Checkpoint(Checkpoint {
                directory: dir.path().to_path_buf(),
                files: Vec::new(),
                locked: None,
            })
        );

        client_conn.shutdown();
        server_thread.join().unwrap();
    }
}
