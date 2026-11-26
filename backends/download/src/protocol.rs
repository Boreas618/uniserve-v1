//! The helper's side of the `evoserve-download` interface ([`service::download`]): the service
//! that answers its requests, and the descriptors and lifeline the helper takes from its
//! supervisor.
//!
//! While a request is resolved the service sends [`Response::Resolving`] every [`HEARTBEAT`], so
//! its supervisor bounds its wait by the helper's silence rather than by the transfer. The
//! helper's own requests to the Hub are bounded by the timeouts of
//! [`HubSettings`](crate::HubSettings), which it reads from its environment.

use std::future::Future;
use std::io;
use std::os::fd::{AsFd as _, AsRawFd as _, BorrowedFd, FromRawFd as _, OwnedFd, RawFd};
use std::time::Duration;

use service::Connection;
use service::download::{Checkpoint, HEARTBEAT, Lookup, Request, Response};

use crate::error::Result;
use crate::hub::{HubAsset, HubSettings};
use crate::source::{CheckpointResolver, HubSource, LocalSource, ResolvedCheckpoint};

/// Dispatcher executing [`Request`]s against a [`CheckpointResolver`] inside `evoserve-download`,
/// and pinned requests against its Hugging Face Hub source.
#[derive(Default)]
pub struct Service {
    resolver: CheckpointResolver,
    /// The Hub a pinned request resolves through when it names no settings of its own.
    hub: HubSource,
}

impl Service {
    /// Creates a service with the default checkpoint sources (`local` and `hf`), reading the Hub's
    /// settings from the environment.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a service backed by a custom [`CheckpointResolver`], whose pinned requests read the
    /// Hub's settings from the environment.
    pub fn with_resolver(resolver: CheckpointResolver) -> Self {
        Self {
            resolver,
            hub: HubSource::from_env(),
        }
    }

    /// Creates a service whose checkpoint sources are a local directory and the Hub of
    /// `settings`, which its pinned requests resolve through too.
    pub fn with_hub(settings: HubSettings) -> Self {
        let resolver = CheckpointResolver::new(vec![
            Box::new(LocalSource),
            Box::new(HubSource::with_settings(settings.clone())),
        ]);
        Self {
            resolver,
            hub: HubSource::with_settings(settings),
        }
    }

    /// Dispatches one typed request.
    pub async fn dispatch(&self, request: Request) -> Response {
        match self.dispatch_inner(request).await {
            Ok(response) => response,
            Err(error) => Response::Error {
                message: error.to_string(),
            },
        }
    }

    async fn dispatch_inner(&self, request: Request) -> Result<Response> {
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
            Lookup::Cached => self.resolver.resolve_cached(&locator)?,
            Lookup::Fetched => Some(self.resolver.resolve(&locator, files.as_deref()).await?),
            // A pinned release is resolved through the Hub alone, never as a local path or
            // through another source.
            Lookup::Pinned => {
                let asset = HubAsset::parse_pin(&locator)?;
                Some(self.hub.fetch(&asset, files.as_deref()).await?)
            }
        };

        Ok(match resolved {
            Some(ResolvedCheckpoint {
                directory,
                files,
                locked,
            }) => Response::Checkpoint(Checkpoint {
                directory,
                files,
                locked,
            }),
            None => Response::NotFound,
        })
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
                    let fetched = runtime
                        .block_on(heartbeating(crate::media::fetch(&fetch), &mut connection))?;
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
                    let response =
                        runtime.block_on(heartbeating(self.dispatch(request), &mut connection))?;
                    connection.deliver(&response)?;
                }
            }
        }
    }
}

/// Runs `work`, reporting [`Response::Resolving`] on `connection` every [`HEARTBEAT`] until its
/// answer is ready.
async fn heartbeating<T>(
    work: impl Future<Output = T>,
    connection: &mut Connection,
) -> io::Result<T> {
    tokio::pin!(work);
    let start = tokio::time::Instant::now() + HEARTBEAT;
    let mut heartbeat = tokio::time::interval_at(start, HEARTBEAT);
    loop {
        tokio::select! {
            answer = &mut work => return Ok(answer),
            _ = heartbeat.tick() => connection.deliver(&Response::Resolving)?,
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

/// Marks an inherited descriptor close-on-exec and wraps it as an [`OwnedFd`].
///
/// # Errors
///
/// Returns `InvalidInput` when `descriptor` is negative or `fcntl` fails.
pub fn take_inherited_fd(descriptor: RawFd) -> io::Result<OwnedFd> {
    if descriptor < 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("inherited descriptor {descriptor} is negative"),
        ));
    }
    // SAFETY: `fcntl(F_SETFD, FD_CLOEXEC)` only inspects the integer fd table entry and fails
    // with EBADF if the descriptor is not open.
    if unsafe { libc::fcntl(descriptor, libc::F_SETFD, libc::FD_CLOEXEC) } == -1 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the supervisor passed ownership of this open descriptor to the child process.
    Ok(unsafe { OwnedFd::from_raw_fd(descriptor) })
}

/// Spawns a background watcher thread that terminates this process immediately once `lifeline`
/// reaches EOF (when the supervising parent closes its write end or dies).
pub fn follow_lifeline(lifeline: OwnedFd) -> io::Result<()> {
    std::thread::Builder::new()
        .name("lifeline".to_owned())
        .spawn(move || {
            let fd = lifeline.as_raw_fd();
            let mut byte = [0_u8; 1];
            loop {
                // SAFETY: reads one byte from the owned lifeline pipe descriptor into a stack buffer.
                let read = unsafe { libc::read(fd, byte.as_mut_ptr().cast(), 1) };
                if read == 0 {
                    // SAFETY: terminates immediately when the supervisor is gone, matching engine supervision.
                    unsafe { libc::_exit(1) };
                }
                if read < 0 && io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                    return;
                }
            }
        })
        .map(drop)
}

#[cfg(test)]
mod tests {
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
            assert!(matches!(resp, Response::Error { .. }), "{locator}: {resp:?}");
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

    /// A source that takes `delay` to resolve any locator to `directory`.
    struct Slow {
        delay: Duration,
        directory: PathBuf,
    }

    #[async_trait::async_trait]
    impl crate::CheckpointSource for Slow {
        fn name(&self) -> &'static str {
            "slow"
        }

        fn matches(&self, _locator: &str) -> bool {
            true
        }

        fn resolve_cached(&self, _locator: &str) -> Result<Option<ResolvedCheckpoint>> {
            Ok(None)
        }

        async fn resolve(
            &self,
            _locator: &str,
            _files: Option<&[String]>,
        ) -> Result<ResolvedCheckpoint> {
            tokio::time::sleep(self.delay).await;
            Ok(ResolvedCheckpoint {
                directory: self.directory.clone(),
                files: Vec::new(),
                locked: None,
            })
        }
    }

    /// While a resolution runs, the child reports every heartbeat that it is resolving, and then
    /// answers.
    #[test]
    fn a_long_resolution_reports_it_is_resolving_until_it_answers() {
        let (client_sock, server_sock) = UnixStream::pair().unwrap();
        let server_conn = Connection::new(server_sock).unwrap();
        let mut client_conn = Connection::new(client_sock).unwrap();
        let directory = PathBuf::from("/resolved");
        let resolver = CheckpointResolver::new(vec![Box::new(Slow {
            delay: HEARTBEAT * 5 / 2,
            directory: directory.clone(),
        })]);
        let server_thread = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            Service::with_resolver(resolver)
                .serve(server_conn, None, &runtime)
                .unwrap();
        });

        client_conn
            .deliver(&Request::ResolveCheckpoint {
                locator: "org/model".to_owned(),
                files: None,
                lookup: Lookup::Fetched,
            })
            .unwrap();
        let mut reports = 0;
        let answer = loop {
            match client_conn.recv_next::<Response>().unwrap() {
                Response::Resolving => reports += 1,
                other => break other,
            }
        };
        assert_eq!(
            answer,
            Response::Checkpoint(Checkpoint {
                directory,
                files: Vec::new(),
                locked: None,
            })
        );
        assert_eq!(reports, 2, "one report per heartbeat while it resolved");

        client_conn.shutdown();
        server_thread.join().unwrap();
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
