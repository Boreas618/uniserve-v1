//! Typed subprocess IPC protocol for `evoserve-download`.
//!
//! The supervisor spawns `evoserve-download` over a dedicated Unix `socketpair` carrying
//! MessagePack-encoded [`Request`] and [`Response`] frames on [`service::Connection`], paired with
//! a lifeline pipe (`--lifeline`) and an exit-reason memory file (`service::exit_reason`).
//!
//! A resolution may download for a long time, so while it runs the child sends
//! [`Response::Resolving`] every [`HEARTBEAT`]: a caller bounds its wait by the child's silence
//! ([`SILENCE`]) rather than by the transfer's length, and a child silent that long is wedged and
//! is ended (killed and reaped) before the call reports its failure. The child's own requests to
//! the Hub are bounded by the timeouts of [`HubSettings`].

use std::io;
use std::os::fd::{AsRawFd as _, BorrowedFd, FromRawFd as _, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use service::{Connection, Message};

use crate::error::{Error, Result};
use crate::hub::{HubAsset, HubSettings};
use crate::source::{
    CheckpointResolver, CheckpointSource as _, HubSource, LocalSource, ResolvedCheckpoint,
};

/// Command-line option naming the inherited Unix socketpair descriptor.
pub const CHANNEL_OPTION: &str = "--channel";

/// Command-line option naming the inherited lifeline pipe read-end descriptor.
pub const LIFELINE_OPTION: &str = "--lifeline";

/// Upper bound on one download control frame (paths and file lists only).
const MAX_MESSAGE_BYTES: usize = 16 << 20;

/// How often the child reports that a request is still being resolved.
pub const HEARTBEAT: Duration = Duration::from_secs(1);

/// The longest a caller waits without any frame from the child: many [`HEARTBEAT`]s, so a child
/// this silent is wedged rather than slow.
pub const SILENCE: Duration = Duration::from_secs(60);

/// One typed request sent over [`service::Connection`] to `evoserve-download`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Request {
    /// Health check verifying the child process is alive.
    Ping,
    /// Resolves a checkpoint locator (local path, Hugging Face Hub, or registered source).
    ResolveCheckpoint {
        locator: String,
        #[serde(default)]
        files: Option<Vec<String>>,
        #[serde(default)]
        settings: Option<HubSettings>,
        #[serde(default)]
        cache_only: bool,
        /// The locator must pin a Hub revision (`hf://<owner>/<name>@<revision>[/<folder>]`,
        /// [`HubAsset::parse_pin`]) and is resolved through the Hub alone: never a local path or
        /// another source.
        #[serde(default)]
        pinned: bool,
    },
}

/// One typed response sent over [`service::Connection`] by `evoserve-download`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Response {
    Pong,
    /// The request is still being resolved; sent every [`HEARTBEAT`] until its answer.
    Resolving,
    Checkpoint {
        directory: PathBuf,
        files: Vec<String>,
        /// The locator locked at the commit the resolution read
        /// ([`ResolvedCheckpoint::locked`]): what resolves to `directory` whatever the requested
        /// locator's revision names later.
        #[serde(default)]
        locked: Option<String>,
    },
    NotFound,
    Error {
        message: String,
    },
}

impl Message for Request {
    const MAX_BYTES: usize = MAX_MESSAGE_BYTES;

    fn encode(&self) -> io::Result<Vec<u8>> {
        service::msgpack::encode(self)
    }

    fn decode(payload: &[u8]) -> io::Result<Self> {
        service::msgpack::decode(payload)
    }
}

impl Message for Response {
    const MAX_BYTES: usize = MAX_MESSAGE_BYTES;

    fn encode(&self) -> io::Result<Vec<u8>> {
        service::msgpack::encode(self)
    }

    fn decode(payload: &[u8]) -> io::Result<Self> {
        service::msgpack::decode(payload)
    }
}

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
        match request {
            Request::Ping => Ok(Response::Pong),
            Request::ResolveCheckpoint {
                locator,
                files,
                settings,
                cache_only,
                pinned: true,
            } => {
                let asset = HubAsset::parse_pin(&locator)?;
                let source = match settings {
                    Some(settings) => HubSource::with_settings(settings),
                    None => self.hub.clone(),
                };
                let resolved = if cache_only {
                    source.cached(&asset)?
                } else {
                    Some(source.fetch(&asset, files.as_deref()).await?)
                };
                Ok(match resolved {
                    Some(ResolvedCheckpoint {
                        directory,
                        files,
                        locked,
                    }) => Response::Checkpoint {
                        directory,
                        files,
                        locked,
                    },
                    None => Response::NotFound,
                })
            }
            Request::ResolveCheckpoint {
                locator,
                files,
                settings,
                cache_only,
                pinned: false,
            } => {
                let resolved = match settings {
                    Some(settings) => {
                        let source = HubSource::with_settings(settings);
                        if cache_only {
                            source.resolve_cached(&locator)?
                        } else {
                            Some(source.resolve(&locator, files.as_deref()).await?)
                        }
                    }
                    None if cache_only => self.resolver.resolve_cached(&locator)?,
                    None => Some(self.resolver.resolve(&locator, files.as_deref()).await?),
                };
                Ok(match resolved {
                    Some(ResolvedCheckpoint {
                        directory,
                        files,
                        locked,
                    }) => Response::Checkpoint {
                        directory,
                        files,
                        locked,
                    },
                    None => Response::NotFound,
                })
            }
        }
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
            let response = runtime.block_on(self.answer(request, &mut connection))?;
            connection.deliver(&response)?;
        }
    }

    /// Dispatches `request`, reporting [`Response::Resolving`] on `connection` every
    /// [`HEARTBEAT`] until its answer is ready.
    async fn answer(&self, request: Request, connection: &mut Connection) -> io::Result<Response> {
        let dispatch = self.dispatch(request);
        tokio::pin!(dispatch);
        let start = tokio::time::Instant::now() + HEARTBEAT;
        let mut heartbeat = tokio::time::interval_at(start, HEARTBEAT);
        loop {
            tokio::select! {
                response = &mut dispatch => return Ok(response),
                _ = heartbeat.tick() => connection.deliver(&Response::Resolving)?,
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

/// Pipe pair used to couple a child process lifetime to its supervisor.
struct Lifeline {
    read: OwnedFd,
    write: OwnedFd,
}

impl Lifeline {
    fn new() -> io::Result<Self> {
        let mut ends = [0; 2];
        // SAFETY: `pipe2` initializes both elements of `ends` on success.
        if unsafe { libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `pipe2` created two new descriptors owned exclusively by this struct.
        Ok(unsafe {
            Self {
                read: OwnedFd::from_raw_fd(ends[0]),
                write: OwnedFd::from_raw_fd(ends[1]),
            }
        })
    }
}

/// Reusable handle to a supervised `evoserve-download` child process speaking typed MessagePack
/// frames over a Unix socketpair.
pub struct Client {
    child: Child,
    connection: Connection,
    lifeline: Option<OwnedFd>,
    reason: OwnedFd,
}

impl Client {
    /// Spawns `executable` (`evoserve-download`) with a Unix socketpair, lifeline pipe, and
    /// `service::exit_reason` memory file.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Protocol`] if the socketpair, lifeline, exit-reason file, or child
    /// process cannot be created.
    pub fn spawn(executable: &Path) -> Result<Self> {
        let (ours, theirs) = UnixStream::pair()
            .map_err(|error| Error::Protocol(format!("creating download socketpair: {error}")))?;
        let lifeline = Lifeline::new()
            .map_err(|error| Error::Protocol(format!("creating download lifeline: {error}")))?;
        let reason = service::exit_reason::create().map_err(|error| {
            Error::Protocol(format!("creating download exit reason file: {error}"))
        })?;

        let channel_fd = theirs.as_raw_fd();
        let lifeline_fd = lifeline.read.as_raw_fd();

        let mut command = Command::new(executable);
        command
            .arg(CHANNEL_OPTION)
            .arg(channel_fd.to_string())
            .arg(LIFELINE_OPTION)
            .arg(lifeline_fd.to_string())
            .args(service::logging::arguments())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        service::exit_reason::inherit(&mut command, &reason);

        // SAFETY: runs between fork and exec and only calls async-signal-safe `fcntl` on
        // descriptors kept alive in the parent across `spawn()`.
        unsafe {
            command.pre_exec(move || {
                for fd in [channel_fd, lifeline_fd] {
                    if libc::fcntl(fd, libc::F_SETFD, 0) == -1 {
                        return Err(io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }

        let mut child = command.spawn().map_err(|error| {
            Error::Protocol(format!("spawning {}: {error}", executable.display()))
        })?;
        drop(theirs);
        drop(lifeline.read);

        let connection = match Connection::new(ours) {
            Ok(connection) => connection,
            Err(error) => {
                // The child never gets a channel: end it and reap it rather than leave a zombie.
                let _ = child.kill();
                let _ = child.wait();
                return Err(Error::Protocol(format!(
                    "wrapping download connection: {error}"
                )));
            }
        };
        Ok(Self {
            child,
            connection,
            lifeline: Some(lifeline.write),
            reason,
        })
    }

    /// Process ID of the running `evoserve-download` child.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Exit reason recorded by the child process, if any.
    pub fn exit_reason(&self) -> String {
        service::exit_reason::read(&self.reason)
    }

    /// Sends one [`Request`] and waits for its [`Response`], skipping the child's
    /// [`Response::Resolving`] reports.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Protocol`] on transport or codec failure, enriched with the child's
    /// `service::exit_reason` when available, and when the child sends nothing for [`SILENCE`]:
    /// it is then killed and reaped first, so the call has ended when it reports so.
    pub fn call(&mut self, request: &Request) -> Result<Response> {
        if let Err(error) = self.connection.deliver(request) {
            return Err(self.transport_error("sending request", error));
        }
        let mut deadline = Instant::now() + SILENCE;
        loop {
            match self.connection.try_recv::<Response>() {
                Ok(Some(Response::Resolving)) => deadline = Instant::now() + SILENCE,
                Ok(Some(response)) => return Ok(response),
                Ok(None) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        self.end();
                        return Err(Error::Protocol(format!(
                            "evoserve-download sent nothing for {SILENCE:?}; it was ended"
                        )));
                    }
                    if let Err(error) = self.connection.wait(remaining) {
                        return Err(self.transport_error("receiving response", error));
                    }
                }
                Err(error) => return Err(self.transport_error("receiving response", error)),
            }
        }
    }

    /// Kills the child and reaps it: its exit is what proves its request ended.
    fn end(&mut self) {
        self.connection.shutdown();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// Sends a health-check ping and verifies the child responds with [`Response::Pong`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Protocol`] if the child does not reply with [`Response::Pong`].
    pub fn ping(&mut self) -> Result<()> {
        match self.call(&Request::Ping)? {
            Response::Pong => Ok(()),
            Response::Error { message } => Err(Error::Protocol(message)),
            other => Err(Error::Protocol(format!("unexpected ping reply: {other:?}"))),
        }
    }

    /// Resolves `locator` through the child process's checkpoint sources.
    ///
    /// Returns `Ok(None)` when `cache_only` is `true` and the checkpoint is not cached locally.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Protocol`] on transport errors or when the child reports an error.
    pub fn resolve_checkpoint(
        &mut self,
        locator: &str,
        files: Option<Vec<String>>,
        settings: Option<HubSettings>,
        cache_only: bool,
    ) -> Result<Option<ResolvedCheckpoint>> {
        match self.call(&Request::ResolveCheckpoint {
            locator: locator.to_owned(),
            files,
            settings,
            cache_only,
            pinned: false,
        })? {
            Response::Checkpoint {
                directory,
                files,
                locked,
            } => Ok(Some(ResolvedCheckpoint {
                directory,
                files,
                locked,
            })),
            Response::NotFound => Ok(None),
            Response::Error { message } => Err(Error::Protocol(message)),
            other => Err(Error::Protocol(format!(
                "unexpected checkpoint reply: {other:?}"
            ))),
        }
    }

    /// Gracefully closes the channel and waits for the child process to exit cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Protocol`] if waiting on the child fails.
    pub fn close(mut self) -> Result<ExitStatus> {
        self.connection.shutdown();
        let status = self
            .child
            .wait()
            .map_err(|error| Error::Protocol(format!("waiting for download child: {error}")))?;
        self.lifeline.take();
        Ok(status)
    }

    fn transport_error(&mut self, action: &str, error: io::Error) -> Error {
        let status = self.child.try_wait().ok().flatten();
        let reason = self.exit_reason();
        let mut detail = format!("{action} on download channel: {error}");
        if let Some(status) = status {
            detail.push_str(&format!(" (child exited with {status})"));
        }
        if !reason.is_empty() {
            detail.push_str(&format!(": {reason}"));
        }
        Error::Protocol(detail)
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.connection.shutdown();
        self.lifeline.take();
        if matches!(self.child.try_wait(), Ok(None) | Err(_)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

#[cfg(test)]
mod tests {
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
                settings: None,
                cache_only: false,
                pinned: false,
            })
            .await;
        assert_eq!(
            resp,
            Response::Checkpoint {
                directory: dir.path().to_path_buf(),
                files: Vec::new(),
                locked: None,
            }
        );

        let resp = service
            .dispatch(Request::ResolveCheckpoint {
                locator: "bad/../asset".to_owned(),
                files: None,
                settings: None,
                cache_only: false,
                pinned: false,
            })
            .await;
        assert!(matches!(resp, Response::Error { .. }));

        let resp = service
            .dispatch(Request::ResolveCheckpoint {
                locator: "s3://unregistered-bucket/model".to_owned(),
                files: None,
                settings: None,
                cache_only: false,
                pinned: false,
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
                    settings: None,
                    cache_only: true,
                    pinned: true,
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

    /// The service's answer to resolving `locator` from the cache alone, `pinned` or not.
    async fn resolved(service: &Service, locator: &str, pinned: bool) -> Response {
        service
            .dispatch(Request::ResolveCheckpoint {
                locator: locator.to_owned(),
                files: None,
                settings: None,
                cache_only: true,
                pinned,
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
            resolved(&service, "Org/Model/sub", false).await,
            Response::Checkpoint {
                directory: read.clone(),
                files: Vec::new(),
                locked: Some(locked.clone()),
            }
        );

        let second = "2222222222222222222222222222222222222222";
        let moved = snapshot_of(&fallback, second);
        assert!(matches!(
            resolved(&service, "Org/Model/sub", false).await,
            Response::Checkpoint { directory, .. } if directory == moved
        ));
        assert_eq!(
            resolved(&service, &locked, true).await,
            Response::Checkpoint {
                directory: read,
                files: Vec::new(),
                locked: Some(locked.clone()),
            }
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
                settings: None,
                cache_only: false,
                pinned: false,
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
            Response::Checkpoint {
                directory,
                files: Vec::new(),
                locked: None,
            }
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
                settings: None,
                cache_only: true,
                pinned: false,
            })
            .unwrap();
        assert_eq!(
            client_conn.recv_next::<Response>().unwrap(),
            Response::Checkpoint {
                directory: dir.path().to_path_buf(),
                files: Vec::new(),
                locked: None,
            }
        );

        client_conn.shutdown();
        server_thread.join().unwrap();
    }
}
