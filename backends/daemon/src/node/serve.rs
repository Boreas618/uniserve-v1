//! The node server: supervises engine processes, binds client & command sockets through
//! [`ConnectionManager`], and converges deployment policy revisions.
//!
//! Zero protocol parsing, zero HTTP framework, and zero wasm execution live here: the daemon
//! owns OS sockets, shared-memory byte buffers, supervision, and the observation time-series
//! store.

use std::collections::BTreeMap;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use futures::future::BoxFuture;
use proto::admin::Phase;
use proto::checkpoint::Locks;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use super::choices::{ChoiceHandoff, Choices};
use super::handoff::{self, Change, ExecContext, Next, Resumed, StreamHandoff, Submitted};
use super::status::{self, NodeState};
use crate::config::{AdminConfig, Config, ServerConfig, Stated};
use crate::connections::command::{self, CommandService};
use crate::connections::listener::{Listener, ListenerHandoff};
use crate::connections::ready::{Ready, create_instance};
use crate::connections::{ByteDecision, ConnectionManager, Consumer};
use crate::leader::{DeploymentSpans, Leader};
use crate::observation::Kind;
use crate::observation::format;
use crate::observation::record::{self, Recorder};
use crate::package::Package;
use crate::package::revision::{KEPT, Record, Revisions, Status};
use crate::package::trace::Trace;
use crate::supervision::{Daemon, Starting};
use crate::updates::change::Convergence;
use crate::updates::controllers::{self, Proposal};
use crate::updates::observe::tuned_config;
use crate::updates::steer;
use crate::updates::{Updater, spawn_advancer};

/// The submitter a revision records for the package a node started with.
pub(super) const START: &str = "start";

/// The submitter a revision records for a package a command submitted.
const OPERATOR: &str = "operator";

/// Why a change ended when the command that submitted it ended first.
const INTERRUPTED: &str = "the command that submitted the change ended before it converged";

enum Serving {
    Idle,
    Starting,
    Deployment(Arc<LiveDeployment>),
    Stopping,
}

/// Active deployment owned by a serving leader node.
struct LiveDeployment {
    leader: Arc<Leader>,
    daemon: Arc<Mutex<Option<Daemon>>>,
    stated: Stated,
    status_stop: CancellationToken,
}

type PauseTx = tokio::sync::oneshot::Sender<tokio::sync::oneshot::Sender<Option<StreamHandoff>>>;
type PauseRx = tokio::sync::oneshot::Receiver<tokio::sync::oneshot::Sender<Option<StreamHandoff>>>;

/// How long an exec waits for each compute response to reach a clean event boundary and hand
/// itself over; one that does not by then is stopped and ended with an error response.
const PAUSE_GRACE: Duration = Duration::from_secs(2);

/// Resumes in this image a response an exec that did not happen had handed over.
pub(crate) type Resume = Arc<dyn Fn(&Arc<ActiveStreams>, StreamHandoff) + Send + Sync>;

/// One in-flight compute response: its connection, whether it streams (its head left with its
/// request's commit), where an exec's pause reaches it, and its task.
struct ActiveStream {
    conn_id: evoserve_core::connections::ConnId,
    streamed: bool,
    pause: PauseTx,
    task: tokio::task::JoinHandle<()>,
}

#[derive(Default)]
struct ActiveStreamsState {
    paused: bool,
    /// The identity the next response takes: responses are keyed by their own identity, so two
    /// responses of one connection (a pipelined request's after another's) never collide.
    next: u64,
    entries: BTreeMap<u64, ActiveStream>,
}

/// Registry of in-flight compute response tasks that can pause at a clean event boundary and
/// serialize their state across an in-place daemon `exec`.
#[derive(Default)]
pub(crate) struct ActiveStreams {
    state: Mutex<ActiveStreamsState>,
    /// What resumes the responses a failed exec had handed over; installed while a deployment
    /// serves.
    resume: Mutex<Option<Resume>>,
}

/// The responses paused for a daemon `exec` ([`ActiveStreams::pause_all`]). A successful exec
/// replaces the process and drops nothing; dropping it means the exec did not happen: the
/// registry takes responses again, and every response handed over goes on in this image.
pub(crate) struct ActiveStreamsPauseGuard {
    streams: Arc<ActiveStreams>,
    handed: Vec<StreamHandoff>,
}

impl Drop for ActiveStreamsPauseGuard {
    fn drop(&mut self) {
        service::lock(&self.streams.state).paused = false;
        let resume = service::lock(&self.streams.resume).clone();
        let handed = std::mem::take(&mut self.handed);
        match resume {
            Some(resume) => {
                for stream in handed {
                    resume(&self.streams, stream);
                }
            }
            None => {
                if !handed.is_empty() {
                    warn!(
                        responses = handed.len(),
                        "responses handed over to an exec that did not happen have no deployment to go on in"
                    );
                }
            }
        }
    }
}

impl ActiveStreams {
    /// Starts the response `task` makes for `conn_id`, registered so that an exec's pause
    /// reaches it; `streamed` says whether its head already left. Returns `false`, starting
    /// nothing, once [`Self::pause_all`] froze the registry for an exec.
    fn spawn<F, Fut>(
        self: &Arc<Self>,
        conn_id: evoserve_core::connections::ConnId,
        streamed: bool,
        task: F,
    ) -> bool
    where
        F: FnOnce(PauseRx, ActiveStreamGuard) -> Fut,
        Fut: std::future::Future<Output = ()> + Send + 'static,
    {
        let id = {
            let mut state = service::lock(&self.state);
            if state.paused {
                return false;
            }
            state.next += 1;
            state.next - 1
        };
        let (pause, pause_rx) = tokio::sync::oneshot::channel();
        // Made outside the lock: a task that drops its registration at once removes it then.
        let future = task(
            pause_rx,
            ActiveStreamGuard {
                streams: Arc::clone(self),
                id,
            },
        );
        let mut state = service::lock(&self.state);
        if state.paused {
            // An exec's pause came meanwhile: the response does not start.
            drop(state);
            drop(future);
            return false;
        }
        // Spawned under the lock: the task's registration, which its end removes, is in place
        // before it can end.
        let task = tokio::spawn(future);
        state.entries.insert(
            id,
            ActiveStream {
                conn_id,
                streamed,
                pause,
                task,
            },
        );
        true
    }

    /// Installs what resumes the responses a failed exec had handed over.
    pub(crate) fn set_resume(&self, resume: Option<Resume>) {
        *service::lock(&self.resume) = resume;
    }

    /// Signals every active compute task to pause at its next clean event boundary, detach its
    /// engine streams without cancelling them, and return its serializable [`StreamHandoff`].
    ///
    /// Every response whose request bytes were committed is accounted for: it is handed over,
    /// or it ended its own response, or, when it does not reach a boundary within
    /// [`PAUSE_GRACE`], it is stopped before it writes again and ended here with an error
    /// response (or, when its head already left, with the connection's close).
    pub(crate) async fn pause_all(
        self: &Arc<Self>,
        conns: &Arc<ConnectionManager>,
    ) -> (Vec<StreamHandoff>, ActiveStreamsPauseGuard) {
        let pending: Vec<ActiveStream> = {
            let mut state = service::lock(&self.state);
            state.paused = true;
            std::mem::take(&mut state.entries).into_values().collect()
        };
        let paused = pending.into_iter().map(|stream| async move {
            let ActiveStream {
                conn_id,
                streamed,
                pause,
                mut task,
            } = stream;
            let (reply_tx, mut reply_rx) = tokio::sync::oneshot::channel();
            // A task that no longer listens for the pause has the grace to end by itself.
            let listening = pause.send(reply_tx).is_ok();
            let answered = tokio::time::timeout(PAUSE_GRACE, async {
                if listening {
                    (&mut reply_rx).await.ok()
                } else {
                    let _ = (&mut task).await;
                    None
                }
            })
            .await;
            match answered {
                Ok(Some(handoff)) => handoff,
                // The task ended its response without handing it over.
                Ok(None) if listening || task.is_finished() => None,
                Ok(None) | Err(_) => {
                    // Past the grace: the task stops at its next await, before it writes again,
                    // unless it handed itself over meanwhile.
                    task.abort();
                    let ended = (&mut task).await.is_ok();
                    match reply_rx.try_recv() {
                        Ok(handoff) => handoff,
                        Err(_) if ended => None,
                        Err(_) => {
                            end_unfinished(conns, conn_id, streamed);
                            None
                        }
                    }
                }
            }
        });
        let handed: Vec<StreamHandoff> = futures::future::join_all(paused)
            .await
            .into_iter()
            .flatten()
            .collect();
        let guard = ActiveStreamsPauseGuard {
            streams: Arc::clone(self),
            handed: handed.clone(),
        };
        (handed, guard)
    }
}

/// Ends a compute response that cannot go on, whose request bytes were committed: a response
/// whose head has not left is answered with a 503 its client retries; one that streams, whose
/// head left, ends with its connection's close.
fn end_unfinished(
    conns: &ConnectionManager,
    conn_id: evoserve_core::connections::ConnId,
    streamed: bool,
) {
    if !streamed {
        let response = http_error_response(
            503,
            "Service Unavailable",
            "server_restarting",
            "The server restarted before the response was ready; retry the request",
            Some(1),
            true,
        );
        conns.respond_current(conn_id, response);
    }
    conns.close_connection(conn_id);
    crate::observation::record::REQUESTS.record_completed(true);
}

struct ActiveStreamGuard {
    streams: Arc<ActiveStreams>,
    id: u64,
}

impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        service::lock(&self.streams.state).entries.remove(&self.id);
    }
}

/// A deployment brought up and not yet served.
pub(crate) struct Deployment {
    pub(crate) config: Config,
    pub(crate) stated: Stated,
    pub(crate) leader: Arc<Leader>,
    pub(crate) daemon: Option<Daemon>,
    pub(crate) streams: Vec<StreamHandoff>,
    pub(crate) token: CancellationToken,
    pub(crate) next: Next,
    pub(crate) refused: Option<String>,
    pub(crate) commanded: Option<OwnedFd>,
    pub(crate) previous: Option<handoff::Previous>,
}

/// What a node serves first.
pub(crate) enum First {
    Package {
        package: Box<Package>,
        join: Option<(::service::Listener, ::service::Endpoint)>,
    },
    Serving(Box<Deployment>),
}

/// What a node is started with.
pub(crate) struct Start {
    pub(crate) options: Config,
    pub(crate) deployment: String,
    pub(crate) revisions: Arc<Revisions>,
    pub(crate) recorder: Recorder,
    pub(crate) instance: service::Instance,
    pub(crate) ready: Ready,
    pub(crate) connections: Arc<ConnectionManager>,
    pub(crate) shutdown: CancellationToken,
}

/// The node's state.
struct Node {
    server: ServerConfig,
    address: AdminConfig,
    deployment: String,
    revisions: Arc<Revisions>,
    recorder: Recorder,
    instance: PathBuf,
    ready: Mutex<Ready>,
    connections: Arc<ConnectionManager>,
    active_streams: Arc<ActiveStreams>,
    #[expect(
        clippy::type_complexity,
        reason = "client, admin, and command listener handoffs beside their descriptors"
    )]
    listeners: Mutex<Option<[(ListenerHandoff, Vec<OwnedFd>); 3]>>,
    accepting: CancellationToken,
    shutdown: CancellationToken,
    serving: Mutex<Serving>,
    applying: tokio::sync::Mutex<()>,
    trace: std::sync::OnceLock<Option<Arc<Trace>>>,
}

struct ChangeError {
    message: String,
}

impl ChangeError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    fn state(error: anyhow::Error) -> Self {
        Self::new(format!("{error:#}"))
    }
}

/// `work`, a read or a synced write of the deployment's revisions, run on a thread of the runtime's
/// blocking pool: a sync costs a network file system's round trip, which no runtime worker, each
/// the relay of streams in flight, waits for.
///
/// # Errors
///
/// What `work` returns, or a thread that panicked.
async fn revised<T: Send + 'static>(
    work: impl FnOnce() -> anyhow::Result<T> + Send + 'static,
) -> Result<T, ChangeError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| ChangeError::new(format!("the revisions' work did not complete: {error}")))?
        .map_err(ChangeError::state)
}

/// A change a command submitted: what interrupts it, the command's connection, which an exec
/// hands to the next image, and whether this image was executed for it.
struct Submission {
    held: CancellationToken,
    connection: Option<OwnedFd>,
    executed: bool,
}

/// Whether `image`, the executable a command ran, is another image than this daemon's.
fn other_image(image: &std::path::Path) -> bool {
    match crate::package::image_digest(image) {
        Ok(digest) => digest != crate::package::own_image(),
        Err(error) => {
            warn!("reading the command's executable failed: {error:#}");
            false
        }
    }
}

/// Runs this node of `package`'s deployment until `shutdown` is cancelled.
pub async fn serve(
    package: Package,
    ready: Option<service::ReadyFd>,
    shutdown: CancellationToken,
) -> Result<()> {
    let deployment = package.name.clone();
    crate::config::validate(&package.config, &package.stated)
        .context("invalid serving configuration")?;
    let identity = crate::config::identity(&package.config)?;
    if !identity.leads() {
        return member(package.config, deployment, identity, ready, shutdown).await;
    }

    let revisions = Revisions::open(crate::package::revision::directory(&deployment)?)?;
    revisions.abandon()?;
    let revisions = Arc::new(revisions);
    let instance = create_instance()?;
    let mut ready = Ready::new(ready, instance.path());
    let listener = Listener::bind(&package.config.admin_config)
        .await
        .context("failed to bind the daemon's client listener")?;
    let admin_path = instance.path().join("admin.sock");
    let admin = Listener::bind_over(&admin_path, 0o600)
        .with_context(|| format!("binding the admin socket {}", admin_path.display()))?;
    let command = command::Listener::bind(&deployment)?;
    let join = identity.join.as_ref().map(Daemon::bind_join).transpose()?;
    ready.set_endpoints(
        Some(listener.endpoint()?),
        // Use the renamed path directly because `getsockname` on Linux keeps the pre-rename
        // temporary path bound by `Listener::bind_over`.
        Some(service::Endpoint::unix(&admin_path)),
        join.as_ref().map(|(_, endpoint)| endpoint.clone()),
    );
    ready.report(service::State::Listening);
    crate::package::copy::keep(&package).context("keeping the source of the package's module")?;

    let max_buffer_bytes = proto::config::request_buffer_bytes(
        &package.config.server_config,
        &package.config.media_config,
    );
    let connections = ConnectionManager::new(max_buffer_bytes);
    let start = Start {
        options: package.config.clone(),
        deployment,
        recorder: Recorder::new(
            crate::observation::Store::new(
                Arc::new(crate::observation::System),
                crate::observation::Retention::default(),
            )
            .context("creating the observation store")?,
            revisions.current()?.unwrap_or(0),
        ),
        revisions,
        instance,
        ready,
        connections,
        shutdown,
    };
    let first = First::Package {
        package: Box::new(package),
        join,
    };
    run_with_admin(start, listener, admin, command, first).await
}

/// Runs a member node whose daemon joins the leader's and supervises this node's processes.
async fn member(
    config: Config,
    deployment: String,
    identity: crate::config::Identity,
    ready: Option<service::ReadyFd>,
    shutdown: CancellationToken,
) -> Result<()> {
    let instance = create_instance()?;
    let mut ready = Ready::new(ready, instance.path());
    ready.report(service::State::Listening);
    let runtime =
        service::RuntimeDirectory::of_user().context("finding the user's runtime directory")?;
    let options = crate::supervision::daemon_options(
        &config,
        &identity,
        instance.path(),
        runtime,
        &deployment,
    );
    let command = command::Listener::bind(&deployment)?;
    command::serve_member(command, crate::config::leader_host(&config), &shutdown);
    let start = Starting::new(options, None).context("failed to start this node's daemon")?;
    let Some(daemon) = start_daemon(start, &shutdown)
        .await
        .context("failed to start this node's daemon")?
    else {
        return Ok(());
    };
    ready.report(service::State::Serving);
    info!(
        node_rank = identity.rank,
        host = %identity.host,
        "serving this node's processes for the leader"
    );
    let stopper = daemon.stopper();
    let mut ended = tokio::task::spawn_blocking(move || daemon.wait());
    tokio::select! {
        ended = &mut ended => return ended.context("the daemon's service did not complete")?,
        () = shutdown.cancelled() => stopper.stop(),
    }
    ended
        .await
        .context("the daemon's service did not complete")?
}

/// Runs a deployment restored across an in-place exec.
pub(crate) async fn run_resumed(resumed: Resumed, shutdown: CancellationToken) -> Result<()> {
    let Resumed {
        config,
        stated,
        deployment,
        revisions,
        recorder,
        instance,
        ready,
        leader,
        connections,
        streams,
        daemon,
        listener,
        admin,
        command,
        next,
        refused,
        commanded,
        previous,
    } = resumed;
    let token = shutdown.clone();
    let start = Start {
        options: config.clone(),
        deployment,
        revisions,
        recorder,
        instance,
        ready,
        connections,
        shutdown,
    };
    let brought = Deployment {
        config,
        stated,
        leader,
        daemon: Some(daemon),
        streams,
        token,
        next,
        refused,
        commanded,
        previous,
    };
    run_with_admin(
        start,
        listener,
        admin,
        command,
        First::Serving(Box::new(brought)),
    )
    .await
}

/// Runs a node started with `start` on `listener` and `command`, binding its admin Unix socket in
/// `start.instance`, and serving `first`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "test helper binding the admin socket in the instance dir"
    )
)]
pub(crate) async fn run(
    start: Start,
    listener: Listener,
    command: command::Listener,
    first: First,
) -> Result<()> {
    let admin_path = start.instance.path().join("admin.sock");
    let admin = Listener::bind_over(&admin_path, 0o600)
        .with_context(|| format!("binding the admin socket {}", admin_path.display()))?;
    run_with_admin(start, listener, admin, command, first).await
}

/// Runs a node started with `start` on `listener`, `admin`, and `command`, serving `first`.
pub(crate) async fn run_with_admin(
    start: Start,
    mut listener: Listener,
    mut admin: Listener,
    mut command: command::Listener,
    first: First,
) -> Result<()> {
    let Start {
        options,
        deployment,
        revisions,
        recorder,
        instance,
        ready,
        connections,
        shutdown,
    } = start;
    let listeners = [
        listener
            .hand_over()
            .context("duplicating the client listener")?,
        admin.hand_over().context("duplicating the admin socket")?,
        command
            .hand_over()
            .context("duplicating the command's socket")?,
    ];
    let node = Arc::new(Node {
        server: options.server_config.clone(),
        address: options.admin_config.clone(),
        deployment,
        revisions,
        recorder,
        instance: instance.path().to_owned(),
        ready: Mutex::new(ready),
        connections: Arc::clone(&connections),
        active_streams: Arc::new(ActiveStreams::default()),
        listeners: Mutex::new(Some(listeners)),
        accepting: CancellationToken::new(),
        shutdown,
        serving: Mutex::new(Serving::Idle),
        applying: tokio::sync::Mutex::new(()),
        trace: std::sync::OnceLock::new(),
    });
    // Until a deployment's engines serve (`Node::serve`), the node answers by itself.
    {
        let connections = Arc::downgrade(&node.connections);
        node.connections
            .set_consumer(Consumer::Sync(Arc::new(move |conn_id, _gen, bytes| {
                service_unavailable(&connections, conn_id, bytes)
            })));
    }

    command::serve(
        command,
        Arc::clone(&node) as Arc<dyn CommandService>,
        &node.shutdown,
    );
    let (routed, routes) = tokio::sync::oneshot::channel();
    let mut own = Some(match first {
        First::Package { package, join } => {
            let _ = routed.send(());
            tokio::spawn(Arc::clone(&node).start(*package, join))
        }
        First::Serving(brought) => tokio::spawn(Arc::clone(&node).serve(*brought, Some(routed))),
    });
    let _ = routes.await;
    let mut server = tokio::spawn(Arc::clone(&connections).serve_on(
        crate::connections::CLIENT_LISTENER,
        listener,
        node.accepting.clone(),
    ));
    let mut admin_server = tokio::spawn(connections.serve_on(
        crate::connections::ADMIN_LISTENER,
        admin,
        node.accepting.clone(),
    ));

    let own_ended = async {
        match own.as_mut() {
            Some(task) => task.await,
            None => std::future::pending().await,
        }
    };
    let failed = tokio::select! {
        () = node.shutdown.cancelled() => None,
        ended = own_ended => {
            own = None;
            match ended.context("the node's deployment task did not complete") {
                Ok(Ok(())) => None,
                Ok(Err(error)) | Err(error) => Some(error),
            }
        }
    };

    drop(service::lock(&node.listeners).take());
    let shutdown_timeout = node.live().map_or(node.server.shutdown_timeout, |live| {
        live.leader.server_config().shutdown_timeout
    });
    let deadline = tokio::time::Instant::now() + shutdown_timeout;
    node.accepting.cancel();
    node.shutdown.cancel();
    if let Some(task) = own.take()
        && let Err(error) = task
            .await
            .context("the node's deployment task did not complete")
            .and_then(|ended| ended)
    {
        warn!("the node's deployment did not come down cleanly: {error:#}");
    }
    let served = match tokio::time::timeout_at(deadline, &mut server).await {
        Ok(served) => served
            .context("the connection server's task did not complete")?
            .context("connection server failed"),
        Err(_) => {
            warn!(
                timeout = ?shutdown_timeout,
                "graceful shutdown deadline elapsed; remaining connections close"
            );
            server.abort();
            Ok(())
        }
    };
    match tokio::time::timeout_at(deadline, &mut admin_server).await {
        Ok(Ok(Ok(()))) => {}
        Ok(Ok(Err(error))) => warn!(%error, "admin connection server failed"),
        Ok(Err(error)) => warn!(%error, "admin connection server task did not complete"),
        Err(_) => {
            warn!(
                timeout = ?shutdown_timeout,
                "graceful shutdown deadline elapsed; remaining admin connections close"
            );
            admin_server.abort();
        }
    }
    if let Some(error) = failed {
        return Err(error);
    }
    served
}

impl CommandService for Node {
    fn submit(
        &self,
        address: String,
        image: PathBuf,
        held: CancellationToken,
        connection: Option<OwnedFd>,
    ) -> BoxFuture<'_, Result<Record, String>> {
        Box::pin(self.submit_package(address, image, held, connection))
    }

    fn phases(&self) -> Option<tokio::sync::watch::Receiver<Option<(u64, Phase)>>> {
        self.phases()
    }

    fn probe_line(&self, span: Duration) -> Option<String> {
        self.probe_line_inner(span)
    }

    fn probe_comparison(&self, switched: i64, span: Duration) -> Vec<String> {
        format::comparison(
            &self.recorder.store().stats(),
            &self.recorder.probed(),
            switched,
            span,
        )
    }

    fn series(&self, names: &[String], last: Duration, every: Duration) -> Vec<String> {
        let names = match names {
            [] => self.recorder.probed(),
            names => names.to_vec(),
        };
        format::series(&self.recorder.store().stats(), &names, last, every)
    }
}

impl Node {
    fn trace(&self, config: &Config) -> Option<Arc<Trace>> {
        self.trace
            .get_or_init(|| {
                let directory = config.update_config.trace.as_ref()?;
                match Trace::open(directory, &self.deployment) {
                    Ok(trace) => {
                        self.revisions.trace_to(Arc::clone(&trace));
                        Some(trace)
                    }
                    Err(error) => {
                        warn!(
                            directory = %directory.display(),
                            "the convergence trace did not open: {error}"
                        );
                        None
                    }
                }
            })
            .clone()
    }

    fn set(&self, serving: Serving) {
        *service::lock(&self.serving) = serving;
    }

    fn phases(&self) -> Option<tokio::sync::watch::Receiver<Option<(u64, Phase)>>> {
        self.live().map(|live| live.leader.update_watch())
    }

    fn probe_line_inner(&self, span: Duration) -> Option<String> {
        format::line(
            &self.recorder.store().stats(),
            &self.recorder.probed(),
            span,
        )
    }

    /// Applies the package at `address`, which a command running `image` submitted. When `image`
    /// is another executable than this daemon's, the package is that image's to read: this daemon
    /// hands the address to it through an exec ([`Next::Apply`]), and the image reads, validates
    /// and applies it, so an option it adds is never interpreted by a configuration that lacks
    /// it. Otherwise this daemon reads and applies it.
    async fn submit_package(
        &self,
        address: String,
        image: PathBuf,
        held: CancellationToken,
        connection: Option<OwnedFd>,
    ) -> Result<Record, String> {
        if other_image(&image) {
            return Err(self.hand_submission(address, image, connection).await);
        }
        let submission = Submission {
            held,
            connection,
            executed: false,
        };
        self.apply_address(address, true, &submission).await
    }

    /// Reads the package at `address` with this image's configuration, checks it names this
    /// daemon's deployment and validates it, and applies it for `submission`.
    async fn apply_address(
        &self,
        address: String,
        force: bool,
        submission: &Submission,
    ) -> Result<Record, String> {
        let package = tokio::task::spawn_blocking(move || {
            service::logging::timed("read", || Package::read_and_keep(&address))
        })
        .await
        .map_err(|error| format!("reading the package did not complete: {error}"))?
        .map_err(|error| format!("{error:#}"))?;
        if package.name != self.deployment {
            return Err(format!(
                "the package is named {}, and this daemon serves {}",
                package.name, self.deployment
            ));
        }
        crate::config::validate(&package.config, &package.stated)
            .map_err(|error| format!("{error:#}"))?;
        Box::pin(self.apply(package, OPERATOR, None, force, Some(submission)))
            .await
            .map_err(|refused| refused.message)
    }

    /// Executes `image` with the deployment handed over and the submission of the package at
    /// `address` for it to apply ([`Next::Apply`]), this daemon's own image kept for the next
    /// one to execute again if the change does not converge, and the command's `connection`
    /// handed over with it. Returns only why the exec did not happen.
    async fn hand_submission(
        &self,
        address: String,
        image: PathBuf,
        connection: Option<OwnedFd>,
    ) -> String {
        let _turn = self.applying.lock().await;
        let Some(live) = self.live() else {
            return "the deployment does not serve: no change applies until it does".to_owned();
        };
        let prepared = std::fs::File::open(&image)
            .with_context(|| format!("opening the image {}", image.display()))
            .and_then(|image| {
                let own = std::fs::File::open(crate::supervision::RUNNING_IMAGE)
                    .context("opening this daemon's own image")?;
                let ctx = self.exec_context(&live)?;
                Ok((ctx, OwnedFd::from(image), OwnedFd::from(own)))
            });
        let executed = match prepared {
            Ok((ctx, image, own)) => {
                let submitted = Submitted {
                    address,
                    force: true,
                };
                Box::pin(handoff::exec(
                    ctx,
                    None,
                    Next::Apply(submitted),
                    image,
                    Some(own),
                    connection,
                ))
                .await
            }
            Err(error) => Err(error),
        };
        match executed {
            Ok(never) => match never {},
            Err(error) => format!("the daemon could not execute the submitted image: {error:#}"),
        }
    }

    fn live(&self) -> Option<Arc<LiveDeployment>> {
        match &*service::lock(&self.serving) {
            Serving::Deployment(live) => Some(Arc::clone(live)),
            Serving::Idle | Serving::Starting | Serving::Stopping => None,
        }
    }

    fn exec_context(&self, live: &LiveDeployment) -> anyhow::Result<ExecContext> {
        Ok(ExecContext {
            address: self.address.clone(),
            deployment: self.deployment.clone(),
            instance: self.instance.clone(),
            connections: Arc::clone(&self.connections),
            active_streams: Arc::clone(&self.active_streams),
            listeners: self.listeners()?,
            leader: Arc::clone(&live.leader),
            daemon: Arc::clone(&live.daemon),
            stated: live.stated.clone(),
            status_stop: live.status_stop.clone(),
        })
    }

    async fn start(
        self: Arc<Self>,
        package: Package,
        join: Option<(::service::Listener, ::service::Endpoint)>,
    ) -> Result<()> {
        if self.shutdown.is_cancelled() {
            info!("the node stopped before its deployment started");
            return Ok(());
        }
        let began = Instant::now();
        self.trace(&package.config);
        let current = self.revisions.current()?;
        let stored = current
            .map(|number| self.revisions.load(number))
            .transpose()?;
        if let Some((serving, record)) = &stored
            && crate::package::same(serving, &package)
        {
            info!(
                revision = record.revision,
                "the package is the current revision, which starts as its apply fixed it"
            );
            self.revisions.started(record.revision);
            return Arc::clone(&self).restart(serving, record, join).await;
        }

        // A new revision records the checkpoints its package resolves to, so its checkpoints
        // resolve before it begins: a package that does not resolve writes no revision.
        let checkpoints = match self.resolving(&package.config, &Locks::default()).await {
            Ok(Some(checkpoints)) => checkpoints,
            Ok(None) => return Ok(()),
            Err(error) => {
                let Some((serving, record)) = stored else {
                    return Err(error);
                };
                warn!(
                    revision = record.revision,
                    "the package's checkpoints did not resolve ({error:#}); the current revision \
                     starts"
                );
                self.revisions.started(record.revision);
                return Arc::clone(&self).restart(&serving, &record, join).await;
            }
        };
        let previous = stored.as_ref().map(|(previous, _)| previous);
        let changes =
            proto::reload::changes(previous.map(|previous| &previous.config), &package.config);
        let number = self.revisions.begin(
            &package,
            START,
            previous,
            &changes,
            false,
            &checkpoints.locks(),
        )?;
        info!(
            revision = number,
            "the deployment starts with a new revision"
        );
        match Box::pin(self.bring(&package, &checkpoints, number, join)).await {
            Ok(Some(brought)) => {
                self.revisions
                    .converged(number, began.elapsed().as_secs_f64(), false)?;
                self.revisions.prune(KEPT)?;
                self.recorder.serve(number, brought.leader.replicas().len());
                self.observe_revision(number);
                self.serve(brought, None).await
            }
            Ok(None) => {
                self.revisions.ended(
                    number,
                    Status::Abandoned,
                    "the node stopped before the deployment came up".to_owned(),
                    began.elapsed().as_secs_f64(),
                )?;
                Ok(())
            }
            Err(error) => {
                self.revisions.ended(
                    number,
                    Status::RolledBack,
                    format!("{error:#}"),
                    began.elapsed().as_secs_f64(),
                )?;
                self.observe_revision(number);
                let Some((serving, record)) = stored else {
                    return Err(error);
                };
                warn!(
                    revision = record.revision,
                    "the package did not come up ({error:#}); the current revision starts"
                );
                self.revisions.started(record.revision);
                Arc::clone(&self).restart(&serving, &record, None).await
            }
        }
    }

    /// Starts the stored revision `record` of `package` again, from the checkpoints it resolved
    /// to: each through the lock its record states, never through the reference its package
    /// states, which may name other weights by now.
    async fn restart(
        self: Arc<Self>,
        package: &Package,
        record: &Record,
        join: Option<(::service::Listener, ::service::Endpoint)>,
    ) -> Result<()> {
        let Some(checkpoints) = self.resolving(&package.config, &record.checkpoints).await? else {
            return Ok(());
        };
        match Box::pin(self.bring(package, &checkpoints, record.revision, join)).await? {
            Some(brought) => self.serve(brought, None).await,
            None => Ok(()),
        }
    }

    /// The checkpoints `config` names, resolved through `locks` where they state one
    /// (`leader::prepare::resolve_checkpoints`), while the node states that its deployment
    /// starts; `None` when the node stopped first.
    async fn resolving(
        &self,
        config: &Config,
        locks: &Locks,
    ) -> Result<Option<crate::leader::prepare::Checkpoints>> {
        let name = crate::config::served_model_name(config).to_owned();
        self.set(Serving::Starting);
        status::node(&self.recorder, NodeState::Starting, &name, None);
        let resolving = crate::leader::prepare::resolve_checkpoints(
            config,
            locks,
            crate::leader::prepare::FETCH_DEADLINE,
        );
        tokio::select! {
            resolved = resolving => match resolved {
                Ok(checkpoints) => Ok(Some(checkpoints)),
                Err(error) => {
                    self.set(Serving::Idle);
                    status::node(
                        &self.recorder,
                        NodeState::Idle,
                        &name,
                        Some(&format!("its checkpoints did not resolve: {error:#}")),
                    );
                    Err(error.context("resolving the deployment's checkpoints"))
                }
            },
            () = self.shutdown.cancelled() => {
                info!("the node stopped before the deployment's checkpoints resolved");
                self.set(Serving::Idle);
                status::node(
                    &self.recorder,
                    NodeState::Idle,
                    &name,
                    Some("the node stopped before it came up"),
                );
                Ok(None)
            }
        }
    }

    async fn bring(
        &self,
        package: &Package,
        checkpoints: &crate::leader::prepare::Checkpoints,
        revision: u64,
        join: Option<(::service::Listener, ::service::Endpoint)>,
    ) -> Result<Option<Deployment>> {
        let config = package.config.clone();
        let stated = package.stated.clone();
        let name = crate::config::served_model_name(&config).to_owned();
        self.set(Serving::Starting);
        status::node(&self.recorder, NodeState::Starting, &name, None);
        let brought = Box::pin(self.bring_up(config, stated, checkpoints, revision, join)).await;
        match &brought {
            Ok(Some(_)) => {}
            Ok(None) => {
                self.set(Serving::Idle);
                status::node(
                    &self.recorder,
                    NodeState::Idle,
                    &name,
                    Some("the node stopped before it came up"),
                );
            }
            Err(error) => {
                warn!(
                    deployment = name,
                    "the deployment did not come up: {error:#}"
                );
                self.set(Serving::Idle);
                status::node(
                    &self.recorder,
                    NodeState::Idle,
                    &name,
                    Some(&format!("it did not come up: {error:#}")),
                );
            }
        }
        brought
    }

    async fn bring_up(
        &self,
        config: Config,
        stated: Stated,
        checkpoints: &crate::leader::prepare::Checkpoints,
        revision: u64,
        join: Option<(::service::Listener, ::service::Endpoint)>,
    ) -> Result<Option<Deployment>> {
        let token = self.shutdown.clone();
        let identity = crate::config::identity(&config)?;
        let runtime =
            service::RuntimeDirectory::of_user().context("finding the user's runtime directory")?;
        let mut options = crate::supervision::daemon_options(
            &config,
            &identity,
            &self.instance,
            runtime,
            &self.deployment,
        );
        let join = match (join, &identity.join) {
            (Some(join), _) => Some(join),
            (None, Some(endpoint)) => Some(Daemon::bind_join(endpoint)?),
            (None, None) => None,
        };
        let join = join.map(|(listener, endpoint)| {
            service::lock(&self.ready).set_join_endpoint(endpoint.clone());
            options.dist_init_addr = Some(endpoint);
            listener
        });
        let start =
            Starting::new(options, join).context("failed to start the deployment's daemon")?;
        let Some(daemon) = start_daemon(start, &token)
            .await
            .context("failed to start the deployment's daemon")?
        else {
            return Ok(None);
        };
        let address = daemon
            .address()
            .context("the node's daemon leads no deployment")?
            .to_owned();
        let (updates, epochs, awake) =
            Updater::from_daemon(&daemon, self.deployment.clone(), self.recorder.clone())
                .context("the leader's daemon commands no engine")?;
        spawn_advancer(Arc::clone(&updates), awake).context("starting the updater's thread")?;
        let leader = tokio::select! {
            leader = Leader::start(
                &config,
                &stated,
                checkpoints,
                address,
                &self.instance,
                updates,
                epochs,
                self.recorder.clone(),
                revision,
            ) => leader,
            () = token.cancelled() => {
                stop_daemon(Some(daemon)).await?;
                return Ok(None);
            }
        };
        let leader = match leader {
            Ok(leader) => Arc::new(leader),
            Err(error) => {
                if let Err(stopped) = stop_daemon(Some(daemon)).await {
                    warn!("the daemon did not stop after the engine failed to start: {stopped:#}");
                }
                return Err(error);
            }
        };
        if let Err(error) = Box::pin(leader.take_start(&config)).await {
            let error = anyhow::Error::from(error)
                .context("taking the package's own options at the deployment's start");
            let stopped = leader.shutdown().await.and(stop_daemon(Some(daemon)).await);
            if let Err(stopped) = stopped {
                warn!("the deployment did not come down after its start failed: {stopped:#}");
            }
            return Err(error);
        }
        Ok(Some(Deployment {
            config,
            stated,
            leader,
            daemon: Some(daemon),
            streams: Vec::new(),
            token,
            next: Next::Serve,
            refused: None,
            commanded: None,
            previous: None,
        }))
    }

    async fn serve(
        self: Arc<Self>,
        brought: Deployment,
        routed: Option<tokio::sync::oneshot::Sender<()>>,
    ) -> Result<()> {
        let Deployment {
            config,
            stated,
            leader,
            daemon,
            streams,
            token,
            next,
            refused,
            commanded,
            previous,
        } = brought;
        if let Some(trace) = self.trace(&config) {
            leader.trace_updates(trace);
        }
        let name = leader.served_model_name().to_string();
        // The leader carries its engines' outbound connection asks over this node's connections.
        if let Some(link) = daemon.as_ref().and_then(Daemon::egress_link) {
            super::egress::serve(
                link,
                Arc::clone(&self.connections),
                Arc::clone(&leader),
                token.clone(),
            );
        }
        let daemon = Arc::new(Mutex::new(daemon));
        let status_stop = token.child_token();
        status::watch(&leader, self.recorder.clone(), &status_stop);
        leader.spawn_room_maker(&token);
        tokio::spawn(Arc::clone(&self).control(Arc::clone(&leader), status_stop.clone()));
        self.recorder
            .store()
            .read_spans(Some(Arc::new(DeploymentSpans(Arc::downgrade(&leader)))));
        self.set(Serving::Deployment(Arc::new(LiveDeployment {
            leader: Arc::clone(&leader),
            daemon: Arc::clone(&daemon),
            stated,
            status_stop,
        })));
        // Bridge daemon OS sockets (`ConnectionManager`) to the serving engine's wasm `HandlerHost`
        // over `EngineOp::HandleBytes` + `Leader::submit_routed` + `EngineOp::FormatEvents` so the
        // daemon never parses HTTP or executes package code while preserving live streaming,
        // multi-replica routing, prefill/decode handoff, and transparent epoch migration.
        // The unread buffer holds the largest request any route takes (a video submission's
        // media allowance included); the engine's HTTP framing holds each route to its own limit.
        self.connections
            .set_max_buffer_bytes(proto::config::request_buffer_bytes(
                &config.server_config,
                &config.media_config,
            ));
        let in_flight = Arc::new(InFlightTracker::default());
        // The bridge handles the connections' bytes from the next engine generation on, which
        // refuses whatever the node's own consumer decided meanwhile (`service_unavailable`).
        {
            let bridge_leader = Arc::clone(&leader);
            let bridge_recorder = self.recorder.clone();
            let bridge_connections = Arc::downgrade(&self.connections);
            let bridge_streams = Arc::clone(&self.active_streams);
            let bridge_in_flight = Arc::clone(&in_flight);
            self.connections.set_consumer(Consumer::Async(Arc::new(
                move |conn_id, _gen, bytes| {
                    let bridge_leader = Arc::clone(&bridge_leader);
                    let bridge_recorder = bridge_recorder.clone();
                    let bridge_connections = std::sync::Weak::clone(&bridge_connections);
                    let bridge_streams = Arc::clone(&bridge_streams);
                    let bridge_in_flight = Arc::clone(&bridge_in_flight);
                    Box::pin(async move {
                        // When the request arrived, as the `request` events of the engine
                        // requests it lowers to state it (`record::Request`).
                        let arrived = std::time::SystemTime::now();
                        // No engine serves now (between two epochs, or while a crashed engine
                        // is replaced): the node answers by itself.
                        let Some(client) = bridge_leader
                            .any_client()
                            .filter(|candidate| candidate.is_alive())
                        else {
                            return service_unavailable(&bridge_connections, conn_id, &bytes);
                        };
                        let conns_opt = bridge_connections.upgrade();
                        let is_admin = conns_opt
                            .as_ref()
                            .and_then(|conns| conns.listener_of(conn_id))
                            == Some(crate::connections::ADMIN_LISTENER);
                        let server_cfg = bridge_leader.server_config();
                        if let Some(conns) = conns_opt.as_ref() {
                            conns.set_max_buffer_bytes(proto::config::request_buffer_bytes(
                                &server_cfg,
                                &bridge_leader.media_config(),
                            ));
                        }
                        let target_path = request_path_prefix(&bytes);
                        let is_admin_route = is_admin && target_path.is_some_and(is_admin_target);
                        let is_metrics_route = target_path.is_some_and(is_metrics_target);
                        let needs_slots = target_path.is_none_or(might_compute_target);

                        struct BridgeOpInputs {
                            slot_coords: Vec<(u32, u32)>,
                            models: Vec<String>,
                            capabilities: Vec<u8>,
                            stats_json: Vec<u8>,
                            /// The store whose `stats` an admin request's handler fetches.
                            store: Option<crate::observation::Store>,
                            /// The `events` rows an admin request reads; `None` for another route.
                            events: Option<AdminEventFetch>,
                            slots: Vec<proto::request::wire::ReplicaSlot>,
                            input: Vec<u8>,
                        }
                        let build_op = |input: Vec<u8>,
                                        target: &crate::engine::client::EngineClient|
                         -> BridgeOpInputs {
                            let mut models = vec![bridge_leader.served_model_name().to_string()];
                            models.extend(bridge_leader.adapter_names());
                            let capabilities = bridge_leader.capabilities();
                            // Only `/admin*` requests accepted on the admin Unix socket read the
                            // store, and only the tables their statement reads. Their handler
                            // fetches the tables' rows a message at a time; an engine of an
                            // earlier interface takes them whole within the request, which a
                            // table larger than a message cannot cross.
                            let reads = is_admin_route.then(|| admin_reads(&input));
                            let fetches = target
                                .interface()
                                .is_none_or(|version| version >= proto::FETCH);
                            let store = (reads.is_some() && fetches)
                                .then(|| bridge_recorder.store().clone());
                            let stats_json = match &reads {
                                Some(AdminReads { stats: true, .. }) if !fetches => {
                                    bridge_recorder.store().stats_snapshot_json(&[])
                                }
                                Some(_) => Vec::new(),
                                None if is_metrics_route => {
                                    bridge_recorder.store().prometheus_snapshot_json()
                                }
                                None => Vec::new(),
                            };
                            let slots = if needs_slots {
                                bridge_leader.routing_slots()
                            } else {
                                Vec::new()
                            };
                            let slot_coords = slots
                                .iter()
                                .map(|slot| (slot.replica, slot.scheduler))
                                .collect();
                            BridgeOpInputs {
                                slot_coords,
                                models,
                                capabilities,
                                stats_json,
                                store,
                                // An engine that fetches reads `events` through its cursors
                                // too; one of an earlier interface takes them with the request.
                                events: reads.filter(|_| !fetches).map(|reads| reads.events),
                                slots,
                                input,
                            }
                        };

                        let max_request_body =
                            u64::try_from(server_cfg.max_request_body).unwrap_or(u64::MAX);
                        let max_request_head =
                            u64::try_from(server_cfg.max_request_head).unwrap_or(u64::MAX);
                        // One deadline bounds the request until its response head: acceptance,
                        // a retry on a replacement engine, and the compute after it all spend
                        // the same `request_timeout`, counted from the request's arrival.
                        let accept_deadline = (!is_admin)
                            .then(|| response_head_deadline(arrived, server_cfg.request_timeout))
                            .flatten();

                        let run_once = |target: Arc<crate::engine::client::EngineClient>,
                                        input: Vec<u8>| {
                            let BridgeOpInputs {
                                slot_coords,
                                models,
                                capabilities,
                                stats_json,
                                store: rows,
                                events,
                                slots,
                                input,
                            } = build_op(input, &target);
                            let store = bridge_recorder.store().clone();
                            let api_key = server_cfg.api_key.clone();
                            async move {
                                let work = async {
                                    // Public client traffic and admin statements that read no
                                    // events gather none, so they pay no span read across the
                                    // deployment's processes; a statement filtered to one
                                    // non-span kind (`kind = 'revision'`) fetches no spans and
                                    // hands WASM `sql-query` no unrelated rows.
                                    let events_json = match events {
                                        None | Some(AdminEventFetch::Skip) => Vec::new(),
                                        Some(AdminEventFetch::Kinds(kinds)) => {
                                            store
                                                .events_with_spans_snapshot_json(&kinds, 0, 65_536)
                                                .await
                                        }
                                        Some(AdminEventFetch::All) => {
                                            store
                                                .events_with_spans_snapshot_json(&[], 0, 65_536)
                                                .await
                                        }
                                    };
                                    target
                                        .operate(crate::engine::client::EngineOp::HandleBytes {
                                            connection: conn_id,
                                            input,
                                            models,
                                            capabilities,
                                            stats_json,
                                            events_json,
                                            slots,
                                            is_admin,
                                            api_key,
                                            max_request_body,
                                            max_request_head,
                                            store: rows,
                                        })
                                        .await
                                };
                                let result = match accept_deadline {
                                    Some(deadline) => tokio::time::timeout_at(deadline, work)
                                        .await
                                        .map_err(|_| ()),
                                    None => Ok(work.await),
                                };
                                (slot_coords, result)
                            }
                        };

                        let mut active_client = client;
                        let mut status_changes = bridge_leader.status_changes();
                        let watched_client = Arc::clone(&active_client);
                        let watched_leader = Arc::clone(&bridge_leader);
                        let wait_replacement = async move {
                            loop {
                                if let Some(replacement) = watched_leader
                                    .any_client()
                                    .filter(|c| c.is_alive() && !Arc::ptr_eq(c, &watched_client))
                                {
                                    return replacement;
                                }
                                status_changes.changed().await;
                            }
                        };
                        let (mut slot_coords, mut reply) = tokio::select! {
                            res = run_once(Arc::clone(&active_client), bytes) => res,
                            replacement = wait_replacement => {
                                let Some(retry_bytes) = conns_opt
                                    .as_ref()
                                    .map(|conns| conns.unread_bytes(conn_id))
                                    .filter(|buf| !buf.is_empty())
                                else {
                                    return crate::connections::ByteDecision::NeedMore;
                                };
                                active_client = replacement;
                                run_once(Arc::clone(&active_client), retry_bytes).await
                            }
                        };

                        // If the engine died or switched mid-call and a replacement is already live,
                        // re-read the still-uncommitted bytes from `ConnectionManager` and retry once
                        // without having cloned the input on the happy path.
                        if let Ok(Err(_)) = &reply
                            && let Some(replacement) = bridge_leader
                                .any_client()
                                .filter(|c| c.is_alive() && !Arc::ptr_eq(c, &active_client))
                            && let Some(retry_bytes) = conns_opt
                                .as_ref()
                                .map(|conns| conns.unread_bytes(conn_id))
                                .filter(|buf| !buf.is_empty())
                        {
                            active_client = replacement;
                            let (coords, retry_reply) =
                                run_once(Arc::clone(&active_client), retry_bytes).await;
                            slot_coords = coords;
                            reply = retry_reply;
                        }

                        let client = active_client;
                        let reply = match reply {
                            Ok(res) => res,
                            Err(()) => {
                                warn!(conn_id, "HandleBytes timed out before response head");
                                crate::observation::record::REQUESTS.record_completed(true);
                                return crate::connections::ByteDecision::Close {
                                    response: http_error_response(
                                        504,
                                        "Gateway Timeout",
                                        "request_timeout",
                                        "Request timed out before response head was sent",
                                        None,
                                        true,
                                    ),
                                };
                            }
                        };

                        match reply {
                            Ok(crate::engine::client::EngineReply::HandledBytes {
                                need_more: true,
                                need_bytes,
                                ..
                            }) => match need_bytes {
                                0 => crate::connections::ByteDecision::NeedMore,
                                total => crate::connections::ByteDecision::NeedBytes { total },
                            },
                            Ok(crate::engine::client::EngineReply::HandledBytes {
                                need_more: false,
                                consumed,
                                response,
                                subscription: Some(subscription),
                                ..
                            }) => {
                                let Some(conns) = conns_opt else {
                                    return crate::connections::ByteDecision::NeedMore;
                                };
                                // The subscription starts once the machine committed its request
                                // bytes and queued its head, registered as a compute response
                                // is, so that an exec's pause reaches it.
                                let task_leader = Arc::clone(&bridge_leader);
                                let task_recorder = bridge_recorder.clone();
                                let start: crate::connections::StreamStart =
                                    Box::new(move |_delivered| {
                                        let started = bridge_streams.spawn(
                                            conn_id,
                                            true,
                                            |pause_rx, guard| {
                                                drive_subscription(
                                                    conn_id,
                                                    task_leader,
                                                    task_recorder,
                                                    Arc::clone(&conns),
                                                    pause_rx,
                                                    guard,
                                                    subscription,
                                                )
                                            },
                                        );
                                        if !started {
                                            end_unfinished(&conns, conn_id, true);
                                        }
                                    });
                                crate::connections::ByteDecision::Stream {
                                    consumed,
                                    initial: response,
                                    start,
                                }
                            }
                            Ok(crate::engine::client::EngineReply::HandledBytes {
                                need_more: false,
                                consumed,
                                job: Some(job),
                                ..
                            }) => {
                                let Some(conns) = conns_opt else {
                                    return crate::connections::ByteDecision::NeedMore;
                                };
                                // Served once the machine committed the request's bytes, as a
                                // subscription is, so that an exec's pause reaches it.
                                let task_leader = Arc::clone(&bridge_leader);
                                let task_recorder = bridge_recorder.clone();
                                let start: crate::connections::StreamStart =
                                    Box::new(move |_delivered| {
                                        let started = bridge_streams.spawn(
                                            conn_id,
                                            false,
                                            |pause_rx, guard| {
                                                serve_job(
                                                    conn_id,
                                                    task_leader,
                                                    task_recorder,
                                                    Arc::clone(&conns),
                                                    pause_rx,
                                                    guard,
                                                    job,
                                                    slot_coords,
                                                )
                                            },
                                        );
                                        if !started {
                                            end_unfinished(&conns, conn_id, false);
                                        }
                                    });
                                crate::connections::ByteDecision::Stream {
                                    consumed,
                                    initial: Vec::new(),
                                    start,
                                }
                            }
                            Ok(crate::engine::client::EngineReply::HandledBytes {
                                need_more: false,
                                consumed: 0,
                                response,
                                close_after: true,
                                compute: None,
                                subscription: None,
                                job: None,
                                ..
                            }) => {
                                crate::observation::record::REQUESTS.record_http_reply(&response);
                                crate::connections::ByteDecision::Close { response }
                            }
                            Ok(crate::engine::client::EngineReply::HandledBytes {
                                need_more: false,
                                consumed,
                                response,
                                close_after,
                                compute: None,
                                subscription: None,
                                job: None,
                                ..
                            }) => {
                                crate::observation::record::REQUESTS.record_http_reply(&response);
                                crate::connections::ByteDecision::Commit {
                                    consumed,
                                    response,
                                    close_after,
                                }
                            }
                            Ok(crate::engine::client::EngineReply::HandledBytes {
                                need_more: false,
                                consumed,
                                response,
                                compute: Some(task),
                                ..
                            }) => {
                                let max_inflight = server_cfg
                                    .max_concurrent_requests
                                    .map_or(usize::MAX, |limit| {
                                        usize::try_from(limit.get()).unwrap_or(usize::MAX)
                                    });
                                let Some(permit) = bridge_in_flight.try_acquire(max_inflight)
                                else {
                                    let retry_secs = server_cfg.retry_after.as_secs().max(1);
                                    crate::observation::record::REQUESTS.record_completed(true);
                                    return crate::connections::ByteDecision::Commit {
                                        consumed,
                                        response: http_error_response(
                                            503,
                                            "Service Unavailable",
                                            "server_overloaded",
                                            "Too many concurrent requests",
                                            Some(retry_secs),
                                            false,
                                        ),
                                        close_after: false,
                                    };
                                };
                                // Each choice's route, from the slots `HandleBytes` stated.
                                let target = |slot: Option<u32>| {
                                    slot.and_then(|idx| slot_coords.get(idx as usize).copied())
                                };
                                let routes =
                                    std::iter::once((task.prefill_slot, task.decode_slot))
                                        .chain(task.choices.iter().map(|choice| {
                                            (choice.prefill_slot, choice.decode_slot)
                                        }))
                                        .map(|(prefill, decode)| (target(prefill), target(decode)))
                                        .collect();
                                let Some(conns) = conns_opt else {
                                    return crate::connections::ByteDecision::NeedMore;
                                };
                                // The response starts only once the machine committed its request
                                // bytes and queued its head; it is registered then, within the
                                // accept call an exec waits for before it pauses the responses, so
                                // the pause reaches every response whose bytes were committed.
                                let task_leader = Arc::clone(&bridge_leader);
                                let task_recorder = bridge_recorder.clone();
                                let request_timeout = server_cfg.request_timeout;
                                let start: crate::connections::StreamStart =
                                    Box::new(move |_delivered| {
                                        let streamed = task.streamed;
                                        let started = bridge_streams.spawn(
                                            conn_id,
                                            streamed,
                                            |pause_rx, guard| {
                                                drive_compute_request(
                                                    conn_id,
                                                    task_leader,
                                                    task_recorder,
                                                    Arc::clone(&conns),
                                                    pause_rx,
                                                    guard,
                                                    task,
                                                    routes,
                                                    permit,
                                                    request_timeout,
                                                    arrived,
                                                )
                                            },
                                        );
                                        if !started {
                                            end_unfinished(&conns, conn_id, streamed);
                                        }
                                    });
                                crate::connections::ByteDecision::Stream {
                                    consumed,
                                    initial: response,
                                    start,
                                }
                            }
                            Ok(other) => {
                                warn!(?other, conn_id, "unexpected engine reply to HandleBytes");
                                crate::observation::record::REQUESTS.record_completed(true);
                                crate::connections::ByteDecision::Close {
                                    response: http_error_response(
                                        500,
                                        "Internal Server Error",
                                        "internal_error",
                                        "Unexpected engine response",
                                        None,
                                        true,
                                    ),
                                }
                            }
                            Err(error) => {
                                warn!(%error, conn_id, "engine HandleBytes failed");
                                let engine_lost = !client.is_alive()
                                    || !bridge_leader
                                        .any_client()
                                        .filter(|current| current.is_alive())
                                        .is_some_and(|current| Arc::ptr_eq(&current, &client));
                                if engine_lost {
                                    crate::connections::ByteDecision::NeedMore
                                } else {
                                    crate::observation::record::REQUESTS.record_completed(true);
                                    crate::connections::ByteDecision::Close {
                                        response: http_error_response(
                                            500,
                                            "Internal Server Error",
                                            "internal_error",
                                            &error,
                                            None,
                                            true,
                                        ),
                                    }
                                }
                            }
                        }
                    })
                },
            )));
        }
        let resume: Resume = {
            let leader = Arc::clone(&leader);
            let recorder = self.recorder.clone();
            let conns = Arc::clone(&self.connections);
            let in_flight = Arc::clone(&in_flight);
            Arc::new(move |streams: &Arc<ActiveStreams>, stream: StreamHandoff| {
                let conn_id = stream.conn_id;
                let streamed = stream.streamed;
                let task_leader = Arc::clone(&leader);
                let task_recorder = recorder.clone();
                let task_conns = Arc::clone(&conns);
                let permit = in_flight.acquire_unbounded();
                let request_timeout = leader.server_config().request_timeout;
                let started = streams.spawn(conn_id, streamed, |pause_rx, guard| {
                    resume_compute_request(
                        stream,
                        task_leader,
                        task_recorder,
                        task_conns,
                        pause_rx,
                        guard,
                        permit,
                        request_timeout,
                    )
                });
                if !started {
                    end_unfinished(&conns, conn_id, streamed);
                }
            })
        };
        for stream in streams {
            resume(&self.active_streams, stream);
        }
        self.active_streams.set_resume(Some(resume));
        // The running jobs an exec handed over take their streams over too.
        crate::leader::jobs::resume(&leader);
        // Wake buffered connections whenever a replica recovers from an engine crash or switches
        // to a newly serving engine client, and start the next engine generation whenever the
        // engine processes the bridge hands bytes to change.
        let recovery_watcher = {
            let mut changes = leader.status_changes();
            let weak_leader = Arc::downgrade(&leader);
            let weak_connections = Arc::downgrade(&self.connections);
            let token = token.clone();
            let live_clients =
                |l: &Leader| -> Vec<std::sync::Weak<crate::engine::client::EngineClient>> {
                    l.replicas()
                        .into_iter()
                        .filter_map(|replica| replica.client())
                        .filter(|client| client.is_alive())
                        .map(|client| Arc::downgrade(&client))
                        .collect()
                };
            let mut previous = live_clients(&leader);
            tokio::spawn(async move {
                loop {
                    tokio::select! {
                        () = token.cancelled() => break,
                        () = changes.changed() => {}
                    }
                    let (Some(leader), Some(connections)) =
                        (weak_leader.upgrade(), weak_connections.upgrade())
                    else {
                        break;
                    };
                    // The machine's engine generation is the set of serving engine processes:
                    // a process that left ends it (its handler calls and the responses it
                    // formatted are refused from then on), and the processes serving then
                    // start the next. While none serves, the bridge answers by itself
                    // (`service_unavailable`) under a generation of its own, which the first
                    // process that serves again ends: a call the bridge answered meanwhile, one
                    // that left a client's request unread among them, is refused, and its bytes
                    // are handed to the engine.
                    let current = live_clients(&leader);
                    let had_serving = !previous.is_empty();
                    let departed = previous
                        .iter()
                        .any(|old| !current.iter().any(|now| old.ptr_eq(now)));
                    let arrived = current
                        .iter()
                        .any(|now| !previous.iter().any(|old| old.ptr_eq(now)));
                    if departed || (arrived && !had_serving) {
                        connections.restart_engine();
                    } else if arrived {
                        connections.drive_pending();
                    }
                    previous = current;
                }
            })
        };
        if let Some(routed) = routed {
            let _ = routed.send(());
        }
        {
            let mut ready = service::lock(&self.ready);
            ready.add_storage(&self.deployment);
            ready.report(service::State::Serving);
        }
        info!(deployment = name, "the node serves the deployment");
        status::node(&self.recorder, NodeState::Serving, &name, None);
        let served = Instant::now();
        let printer = {
            let node = Arc::clone(&self);
            let token = token.clone();
            tokio::spawn(async move {
                let mut second = tokio::time::interval(Duration::from_secs(1));
                loop {
                    tokio::select! {
                        () = token.cancelled() => break,
                        _ = second.tick() => {
                            if let Some(line) = node.probe_line_inner(Duration::from_secs(1)) {
                                info!("probes: {line}");
                            }
                        }
                    }
                }
            })
        };
        match next {
            Next::Serve => {}
            Next::Converge(change) => {
                let node = Arc::clone(&self);
                tokio::spawn(async move {
                    Box::pin(node.resume(change, refused, commanded, previous)).await;
                });
            }
            Next::Apply(submitted) => {
                let node = Arc::clone(&self);
                tokio::spawn(async move {
                    Box::pin(node.apply_submitted(submitted, refused, commanded, previous)).await;
                });
            }
        }

        token.cancelled().await;
        printer.abort();
        recovery_watcher.abort();
        if let Some(line) = self.probe_line_inner(served.elapsed()) {
            info!("probes over the run: {line}");
        }
        self.set(Serving::Stopping);
        self.active_streams.set_resume(None);
        // The deployment's engines take no more requests: the node answers by itself as it comes
        // down. The responses in flight go on, each formatted under the generation this starts.
        let connections = Arc::downgrade(&self.connections);
        self.connections
            .set_consumer(Consumer::Sync(Arc::new(move |conn_id, _gen, bytes| {
                service_unavailable(&connections, conn_id, bytes)
            })));
        status::node(&self.recorder, NodeState::Stopping, &name, None);
        let drained = tokio::time::timeout(leader.server_config().shutdown_timeout, async {
            leader.drained().await;
            in_flight.drained().await;
            self.connections.flush_outbound().await;
        })
        .await;
        if drained.is_err() {
            warn!(
                deployment = name,
                in_flight = in_flight.count(),
                "the shutdown budget ran out; requests in flight abort"
            );
        }
        let ended = finish(&leader, daemon).await;
        match &ended {
            Ok(()) => status::node(&self.recorder, NodeState::Idle, &name, None),
            Err(error) => status::node(
                &self.recorder,
                NodeState::Idle,
                &name,
                Some(&format!("it did not come down cleanly: {error:#}")),
            ),
        }
        self.set(Serving::Idle);
        self.recorder.store().read_spans(None);
        info!(deployment = name, "the node serves no deployment");
        ended
    }

    /// Calls the deployment's controllers while it serves, until `stop`
    /// ([`controllers::run`]), and submits what each proposes ([`Self::submit_tuned`]), one
    /// proposal after another, each after the previous ended.
    ///
    /// A proposal made while an update is in flight changes nothing: the controller reads at its
    /// next call what the update did.
    async fn control(self: Arc<Self>, leader: Arc<Leader>, stop: CancellationToken) {
        let (proposals, mut proposed) = tokio::sync::mpsc::unbounded_channel::<Proposal>();
        // The engines keep the deployment's series their packages read, whatever controllers
        // the deployment registers.
        tokio::spawn(crate::leader::series::run(
            Arc::clone(&leader),
            self.recorder.store().stats(),
            stop.clone(),
        ));
        tokio::spawn(controllers::run(
            Arc::clone(&leader),
            self.recorder.store().clone(),
            proposals,
            stop.clone(),
        ));
        loop {
            let proposal = tokio::select! {
                () = stop.cancelled() => return,
                proposal = proposed.recv() => match proposal {
                    Some(proposal) => proposal,
                    None => return,
                },
            };
            if let Some((number, _)) = leader.updater().in_flight() {
                // During an update, an answer that changes the update's own step options alone
                // steers it; any other is not submitted.
                if let Some(package) = self.update_tuned(number, &proposal).await
                    && let Ok(Some(_)) = self.steer_update(&package, &proposal.controller).await
                {
                    continue;
                }
                info!(
                    controller = proposal.controller,
                    "a controller's options are not submitted while an update is in flight"
                );
                continue;
            }
            self.submit_tuned(&proposal.controller, &proposal.read, &proposal.proposed)
                .await;
        }
    }

    /// The package of update `number`'s revision with the options a controller's `proposal`
    /// changed ([`tuned_config`]), or `None` when it cannot be stated: what the proposal steers the
    /// update in flight to, if it changes the update's step options alone.
    async fn update_tuned(&self, number: u64, proposal: &Proposal) -> Option<Package> {
        let revisions = Arc::clone(&self.revisions);
        let (updating, _) = revised(move || revisions.load(number)).await.ok()?;
        let config = tuned_config(&updating.config, &proposal.read, &proposal.proposed).ok()?;
        crate::package::with_config(&updating, config).ok()
    }

    /// Submits the options `proposed` a controller named `controller` returned when called with
    /// `read`, as the next package: the serving revision's package with the options the
    /// controller changed ([`tuned_config`]), on trial as any update, its revision naming the
    /// controller as its submitter. An answer the configuration cannot state, or a change the
    /// deployment refuses, writes no revision and is logged; so is a revision applied meanwhile,
    /// which the controller reads at its next call.
    async fn submit_tuned(
        &self,
        controller: &str,
        read: &evoserve::options::Options,
        proposed: &evoserve::options::Options,
    ) {
        let next = (|| -> Result<(u64, Package)> {
            let current = self
                .revisions
                .current()?
                .context("the deployment has no revision")?;
            let (serving, _) = self.revisions.load(current)?;
            let config =
                tuned_config(&serving.config, read, proposed).map_err(anyhow::Error::msg)?;
            Ok((current, crate::package::with_config(&serving, config)?))
        })();
        let (current, package) = match next {
            Ok(next) => next,
            Err(error) => {
                warn!(
                    controller,
                    "a controller's options are not submitted: {error:#}"
                );
                return;
            }
        };
        match Box::pin(self.apply(package, controller, Some(current), false, None)).await {
            Ok(record) => info!(
                controller,
                revision = record.revision,
                result = ?record.result,
                "a controller's options were applied"
            ),
            Err(error) => warn!(
                controller,
                "a controller's options were not applied: {}", error.message
            ),
        }
    }

    async fn apply(
        &self,
        package: Package,
        submitter: &str,
        expected: Option<u64>,
        force: bool,
        submission: Option<&Submission>,
    ) -> Result<Record, ChangeError> {
        // The package's checkpoints resolve, downloading what the cache lacks, before the change
        // takes the deployment's turn, so no other change, and no replica's replacement, waits on
        // a download; the resolution is bounded and cancelled with this future. The revision
        // records what they resolved to, and every engine the change launches opens it.
        let checkpoints = crate::leader::prepare::resolve_checkpoints(
            &package.config,
            &Locks::default(),
            crate::leader::prepare::FETCH_DEADLINE,
        )
        .await
        .map_err(ChangeError::state)?;
        // A package that steers the epoch update in flight is an input of that update: it takes
        // no turn of its own, which the update's change holds until the update ended.
        if let Some(record) = Box::pin(self.steer(&package, submitter)).await? {
            return Ok(record);
        }
        let _turn = self.applying.lock().await;
        let live = self.live().ok_or_else(|| {
            ChangeError::new("the deployment does not serve: no change applies until it does")
        })?;
        // The revisions are files the daemon reads and syncs: every access of them runs beside
        // the runtime's workers ([`revised`]), which relay the streams in flight.
        let revisions = Arc::clone(&self.revisions);
        let (current, stored) = revised(move || {
            let current = revisions.current()?;
            let stored = current.map(|number| revisions.load(number)).transpose()?;
            Ok((current, stored))
        })
        .await?;
        if expected.is_some_and(|expected| Some(expected) != current) {
            return Err(ChangeError::new(format!(
                "the deployment changed since revision {}: read it again",
                expected.unwrap_or_default()
            )));
        }
        if let Some((serving, record)) = &stored
            && crate::package::same(serving, &package)
            && !live.leader.runs_other_build()
        {
            return Ok(record.clone());
        }
        let previous = stored.as_ref().map(|(previous, _)| previous);
        let changes =
            proto::reload::changes(previous.map(|previous| &previous.config), &package.config);
        // A submission this image was executed for changed the daemon's image with it.
        let executed = submission.is_some_and(|submission| submission.executed);
        // A change's time counts from its begin, which its record's time states.
        let began = Instant::now();
        let number = {
            let revisions = Arc::clone(&self.revisions);
            let (begun, submitter, previous) =
                (package.clone(), submitter.to_owned(), previous.cloned());
            let locks = checkpoints.locks();
            revised(move || {
                service::logging::timed("begin", || {
                    revisions.begin(
                        &begun,
                        &submitter,
                        previous.as_ref(),
                        &changes,
                        executed,
                        &locks,
                    )
                })
            })
            .await?
        };
        Box::pin(self.converge(
            &live,
            (number, began),
            (package, &checkpoints),
            force,
            submission,
        ))
        .await
    }

    /// Steers the epoch update in flight with `package` when it is the update's package but for
    /// the update's step options ([`steer::steering`]), and follows the update to its end: the
    /// record of the update's revision once its change recorded how it ended. `None` when no
    /// update is in flight, when the one in flight committed (a change waits for it to end), or
    /// when `package` is a change of its own, which then takes its turn.
    ///
    /// # Errors
    ///
    /// When the update in flight is no epoch update that may still be steered (a generation's,
    /// or one that turned back), or its revision cannot be read.
    async fn steer(
        &self,
        package: &Package,
        submitter: &str,
    ) -> Result<Option<Record>, ChangeError> {
        let Some(number) = self.steer_update(package, submitter).await? else {
            return Ok(None);
        };
        let Some(live) = self.live() else {
            return Err(ChangeError::new("the deployment stopped serving"));
        };
        // The update's change records how it ended while it holds the deployment's turn: once the
        // update ended, the turn's release means its revision's record is written.
        let leader = &live.leader;
        let mut phases = leader.update_watch();
        while leader
            .update_phase(number)
            .is_some_and(|phase| !phase.ended())
        {
            if phases.changed().await.is_err() {
                break;
            }
        }
        let _turn = self.applying.lock().await;
        let revisions = Arc::clone(&self.revisions);
        revised(move || revisions.record(number)).await.map(Some)
    }

    /// Steers the epoch update in flight with `package` ([`Self::steer`]) without following it:
    /// the update's number once steered, `None` when `package` steers no update in flight.
    async fn steer_update(
        &self,
        package: &Package,
        submitter: &str,
    ) -> Result<Option<u64>, ChangeError> {
        let Some(live) = self.live() else {
            return Ok(None);
        };
        let leader = Arc::clone(&live.leader);
        let Some((number, phase)) = leader.updater().in_flight() else {
            return Ok(None);
        };
        if phase.ended() || phase == Phase::Committed {
            return Ok(None);
        }
        let revisions = Arc::clone(&self.revisions);
        let updating = match revised(move || revisions.load(number)).await {
            Ok((updating, _)) => updating,
            // An update no revision started (a recovery) is steered by none.
            Err(_) => return Ok(None),
        };
        let Some(options) = steer::steering(&updating, package) else {
            return Ok(None);
        };
        if leader.steer_update(&options) != Some(number) {
            return Err(ChangeError::new(format!(
                "update {number} is in flight and takes no step options: only an epoch update \
                 that has not turned back is steered"
            )));
        }
        info!(
            update = number,
            submitter,
            share = options.share,
            previous_epoch = ?options.previous_epoch,
            in_flight = ?options.in_flight,
            drain_s = options.drain_s,
            "the update in flight was steered"
        );
        Ok(Some(number))
    }

    /// Converges the deployment to revision `number`, begun at `began`, of `package`, whose
    /// checkpoints resolved to `checkpoints`, and records how it ended.
    async fn converge(
        &self,
        live: &LiveDeployment,
        (number, began): (u64, Instant),
        (package, checkpoints): (Package, &crate::leader::prepare::Checkpoints),
        force: bool,
        submission: Option<&Submission>,
    ) -> Result<Record, ChangeError> {
        let id = number;
        // Whether the change committed as a program, which its record states.
        let mut program = false;
        let leader = &live.leader;
        let mut phases = leader.update_watch();
        let serving_storage = leader.storage_settings();
        let target_storage = crate::supervision::storage_settings(&package.config);
        let storage_changed = serving_storage != target_storage;
        let executed = submission.is_some_and(|submission| submission.executed);
        let storage_execs = !executed && serving_storage.restarts(&target_storage);
        let configured = if storage_changed {
            leader.configure_storage(target_storage).await
        } else {
            Ok(())
        };
        let applied = match configured {
            Ok(()) if storage_execs => {
                let mut next = leader.serving_config();
                proto::reload::Reload::take(
                    &mut next,
                    &package.config,
                    proto::reload::Effect::Daemon,
                );
                Ok(Convergence::Daemon {
                    config: Box::new(next),
                })
            }
            Ok(()) => {
                Box::pin(leader.apply(
                    package.config.clone(),
                    package.stated.clone(),
                    checkpoints,
                    force,
                    id,
                    number,
                ))
                .await
            }
            Err(error) => Err(crate::updates::UpdateError::Refused(format!("{error:#}"))),
        };
        let held = submission.map(|submission| submission.held.clone());
        let ended = match applied {
            Ok(Convergence::Unchanged | Convergence::InPlace) => Ok(()),
            Ok(Convergence::Update(_)) => loop {
                phases.borrow_and_update();
                match leader.update_phase(id) {
                    Some(Phase::Committed) => {
                        // A program update that committed in its program form swapped the
                        // modules' host code alone: its revision's change is a program's.
                        program = leader.update_status().is_some_and(|update| {
                            update.update == id
                                && update.change == proto::admin::ChangeForm::Program
                        });
                        break Ok(());
                    }
                    Some(Phase::RolledBack | Phase::Abandoned) | None => {
                        let reason = leader
                            .update_status()
                            .and_then(|update| update.failure)
                            .map_or_else(
                                || "the update did not commit".to_owned(),
                                |failure| format!("{}: {}", failure.kind, failure.reason),
                            );
                        break Err(ChangeError::new(reason));
                    }
                    Some(Phase::Preparing | Phase::Switching | Phase::Trial) => {}
                }
                let interrupted = async {
                    match &held {
                        Some(held) => held.cancelled().await,
                        None => std::future::pending().await,
                    }
                };
                tokio::select! {
                    changed = phases.changed() => if changed.is_err() {
                        break Err(ChangeError::new("the updater ended before the update did"));
                    },
                    () = interrupted => {
                        leader.rollback_update(proto::admin::Failure::new(
                            proto::admin::FailureKind::Decision,
                            INTERRUPTED.to_owned(),
                        ));
                        break Err(ChangeError::new(INTERRUPTED));
                    }
                }
            },
            Ok(Convergence::Daemon { config }) => {
                // The storage servers restart with the daemon's own image, which converges the
                // revision once it goes on with the deployment.
                let image = PathBuf::from(crate::supervision::RUNNING_IMAGE);
                let connection = submission
                    .and_then(|submission| submission.connection.as_ref())
                    .map(OwnedFd::try_clone)
                    .transpose();
                let executed = match connection {
                    Ok(connection) => {
                        let prepared = std::fs::File::open(&image)
                            .with_context(|| format!("opening the image {}", image.display()))
                            .and_then(|image| {
                                let own = std::fs::File::open(crate::supervision::RUNNING_IMAGE)
                                    .context("opening this daemon's own image")?;
                                let ctx = self.exec_context(live)?;
                                Ok((ctx, OwnedFd::from(image), OwnedFd::from(own)))
                            });
                        match prepared {
                            Ok((ctx, image, own)) => {
                                Box::pin(handoff::exec(
                                    ctx,
                                    Some(*config),
                                    Next::Converge(Change {
                                        revision: number,
                                        force,
                                    }),
                                    image,
                                    Some(own),
                                    connection,
                                ))
                                .await
                            }
                            Err(error) => Err(error),
                        }
                    }
                    Err(error) => {
                        Err(anyhow::Error::new(error)
                            .context("duplicating the command's connection"))
                    }
                };
                match executed {
                    Ok(never) => match never {},
                    Err(error) => Err(ChangeError::new(format!(
                        "the daemon could not execute its next image: {error:#}"
                    ))),
                }
            }
            Err(error) => Err(ChangeError::new(format!(
                "{:#}",
                anyhow::Error::from(error)
            ))),
        };
        if storage_changed
            && ended.is_err()
            && let Err(error) = leader.configure_storage(serving_storage).await
        {
            warn!(
                "the storage servers keep the settings of the change that did not converge: {error:#}"
            );
        }
        let seconds = began.elapsed().as_secs_f64();
        let revisions = Arc::clone(&self.revisions);
        let refused = ended.as_ref().err().map(|refused| refused.message.clone());
        revised(move || match refused {
            None => service::logging::timed("converged", || {
                revisions.converged(number, seconds, program)
            }),
            Some(reason) => revisions.ended(number, Status::RolledBack, reason, seconds),
        })
        .await?;
        match &ended {
            Ok(()) => {
                // The daemon's own samples and the engines' reports carry the converged
                // revision from here on, which `/metrics` reads as the active one.
                self.recorder.serve(number, leader.replicas().len());
                leader.serve_revision(number).await;
                self.observe_revision(number);
                // Old revisions are removed beside the reply, which waits for none of it.
                let revisions = Arc::clone(&self.revisions);
                tokio::task::spawn_blocking(move || {
                    if let Err(error) = revisions.prune(KEPT) {
                        warn!("removing the revisions beyond the newest kept failed: {error:#}");
                    }
                });
            }
            Err(_) => self.observe_revision(number),
        }
        ended?;
        let revisions = Arc::clone(&self.revisions);
        revised(move || revisions.record(number)).await
    }

    fn listeners(&self) -> anyhow::Result<[(ListenerHandoff, Vec<OwnedFd>); 3]> {
        let held = service::lock(&self.listeners);
        let held = held
            .as_ref()
            .context("the node stopped accepting before the exec")?;
        let duplicate = |(handoff, fds): &(ListenerHandoff, Vec<OwnedFd>)| {
            let fds = fds
                .iter()
                .map(OwnedFd::try_clone)
                .collect::<std::io::Result<Vec<_>>>()?;
            Ok::<_, std::io::Error>((handoff.clone(), fds))
        };
        Ok([
            duplicate(&held[0])?,
            duplicate(&held[1])?,
            duplicate(&held[2])?,
        ])
    }

    async fn resume(
        self: Arc<Self>,
        change: Change,
        refused: Option<String>,
        commanded: Option<OwnedFd>,
        previous: Option<handoff::Previous>,
    ) {
        let Change {
            revision: number,
            force,
        } = change;
        let _turn = self.applying.lock().await;
        let mut command = commanded.and_then(|descriptor| {
            command::Connection::resume(descriptor, self.phases())
                .inspect_err(|error| warn!("the command's connection does not go on: {error:#}"))
                .ok()
        });
        let began = Instant::now();
        let ended: Result<Record, ChangeError> = match refused {
            Some(reason) => {
                let message = format!("the next image refused the deployment: {reason}");
                let recorded = self
                    .revisions
                    .ended(
                        number,
                        Status::RolledBack,
                        message.clone(),
                        began.elapsed().as_secs_f64(),
                    )
                    .map_err(ChangeError::state);
                self.observe_revision(number);
                recorded.and(Err(ChangeError::new(message)))
            }
            None => {
                let converged = self.converge_after_exec(number, force, command.as_ref());
                Box::pin(converged).await
            }
        };
        match &ended {
            Ok(record) => {
                info!(revision = number, result = ?record.result, "the change after the exec ended");
            }
            Err(refused) => warn!(
                revision = number,
                "the change after the exec did not converge: {}", refused.message
            ),
        }
        let rolled_back = ended.is_err();
        if let Some(command) = command.take() {
            command
                .ended(ended.map_err(|refused| refused.message))
                .await;
        }
        if let (true, Some(previous)) = (rolled_back, previous) {
            self.execute_previous(previous).await;
        }
    }

    /// Goes on with a submission an image executed this one for ([`Next::Apply`]): reads the
    /// package at its address with this image's configuration, validates it and applies it, as
    /// [`Node::submit_package`] does for a submission of this image's own executable, the
    /// command's connection resumed from `commanded` hearing how the change ended. `refused`
    /// states why this image did not take the deployment over, when the exec failed and the image
    /// that executed it goes on instead. A change that does not converge here has the image
    /// `previous` executed again, which serves the current revision.
    async fn apply_submitted(
        self: Arc<Self>,
        submitted: Submitted,
        refused: Option<String>,
        commanded: Option<OwnedFd>,
        previous: Option<handoff::Previous>,
    ) {
        let mut command = commanded.and_then(|descriptor| {
            command::Connection::resume(descriptor, self.phases())
                .inspect_err(|error| warn!("the command's connection does not go on: {error:#}"))
                .ok()
        });
        let ended = match refused {
            Some(reason) => Err(format!(
                "the submitted image refused the deployment: {reason}"
            )),
            None => {
                // The standby the handed-over epoch keeps starts as the change begins, as after
                // the exec of a change this image's predecessor began.
                if let Some(live) = self.live() {
                    live.leader.replicas()[0].start_standby();
                }
                let held = command
                    .as_ref()
                    .map_or_else(CancellationToken::new, command::Connection::held);
                let submission = Submission {
                    held,
                    connection: None,
                    executed: true,
                };
                let applied = self.apply_address(submitted.address, submitted.force, &submission);
                Box::pin(applied).await
            }
        };
        match &ended {
            Ok(record) => info!(
                revision = record.revision,
                result = ?record.result,
                "the submission this image was executed for ended"
            ),
            Err(reason) => {
                warn!("the submission this image was executed for did not converge: {reason}")
            }
        }
        let rolled_back = ended.is_err();
        if let Some(command) = command.take() {
            command.ended(ended).await;
        }
        if let (true, Some(previous)) = (rolled_back, previous) {
            self.execute_previous(previous).await;
        }
    }

    /// Executes `previous`, the image that executed this one, again with the current revision's
    /// configuration, after a change this image was executed for did not converge. This image is
    /// the one the handoff goes back to should `previous` refuse it, so the deployment goes on
    /// either way.
    async fn execute_previous(&self, previous: handoff::Previous) {
        let (previous, _within) = previous.into_parts();
        let current = self
            .revisions
            .current()
            .and_then(|current| current.context("the deployment has no current revision"))
            .and_then(|current| self.revisions.load(current));
        let (Some(live), Ok((current, record))) = (self.live(), current) else {
            warn!("the previous image cannot be executed again: the deployment does not serve");
            return;
        };
        info!(
            revision = record.revision,
            "the change rolled back: the daemon executes its previous image again"
        );
        let prepared = std::fs::File::open(crate::supervision::RUNNING_IMAGE)
            .context("opening this daemon's own image")
            .and_then(|own| Ok((self.exec_context(&live)?, OwnedFd::from(own))));
        let executed = match prepared {
            Ok((ctx, own)) => {
                Box::pin(handoff::exec(
                    ctx,
                    Some(current.config),
                    Next::Serve,
                    previous,
                    Some(own),
                    None,
                ))
                .await
            }
            Err(error) => Err(error),
        };
        match executed {
            Ok(never) => match never {},
            Err(error) => warn!("the previous image could not be executed again: {error:#}"),
        }
    }

    async fn converge_after_exec(
        &self,
        number: u64,
        force: bool,
        command: Option<&command::Connection>,
    ) -> Result<Record, ChangeError> {
        let live = self
            .live()
            .ok_or_else(|| ChangeError::new("the deployment does not serve"))?;
        live.leader.replicas()[0].start_standby();
        // The revision is served with this image's built-in packages (`Revisions::load_for_image`),
        // and from the checkpoints its begin resolved, through the locks it records.
        let (stored, record) = self
            .revisions
            .load_for_image(number)
            .map_err(ChangeError::state)?;
        let checkpoints = crate::leader::prepare::resolve_checkpoints(
            &stored.config,
            &record.checkpoints,
            crate::leader::prepare::FETCH_DEADLINE,
        )
        .await
        .map_err(ChangeError::state)?;
        let held = command.map_or_else(CancellationToken::new, command::Connection::held);
        let submission = Submission {
            held,
            connection: None,
            executed: true,
        };
        Box::pin(self.converge(
            &live,
            (number, Instant::now()),
            (stored, &checkpoints),
            force,
            Some(&submission),
        ))
        .await
    }

    fn observe_revision(&self, number: u64) {
        let record = match self.revisions.record(number) {
            Ok(record) => record,
            Err(error) => {
                warn!(
                    revision = number,
                    "reading the revision's record failed: {error:#}"
                );
                return;
            }
        };
        let fields = match serde_json::to_value(&record) {
            Ok(serde_json::Value::Object(fields)) => fields,
            _ => serde_json::Map::new(),
        };
        let labels = [(
            crate::observation::SUBMITTER.to_owned(),
            record.submitter.clone(),
        )]
        .into();
        self.recorder
            .store()
            .append(Kind::Revision, labels, fields, number);
    }
}

async fn finish(leader: &Arc<Leader>, daemon: Arc<Mutex<Option<Daemon>>>) -> Result<()> {
    let stopped = leader.shutdown().await;
    let daemon = service::lock(&daemon).take();
    stopped.and(stop_daemon(daemon).await)
}

/// Runs the daemon's `start` until its service runs, or until `token` is cancelled.
pub(crate) async fn start_daemon(
    start: Starting,
    token: &CancellationToken,
) -> Result<Option<Daemon>> {
    let stopper = start.stopper();
    let mut starting = tokio::task::spawn_blocking(move || start.run());
    tokio::select! {
        started = &mut starting => started.context("the daemon's start did not complete")?,
        () = token.cancelled() => {
            stopper.stop();
            match starting.await.context("the daemon's start did not complete")? {
                Ok(daemon) => stop_daemon(daemon).await?,
                Err(error) => warn!("the daemon's start ended at the node's stop: {error:#}"),
            }
            Ok(None)
        }
    }
}

async fn stop_daemon(daemon: Option<Daemon>) -> Result<()> {
    tokio::task::spawn_blocking(move || match daemon {
        Some(mut daemon) => daemon.stop(),
        None => Ok(()),
    })
    .await
    .context("the daemon's stop did not complete")?
}

fn now_unix_ns() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::SystemTime::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
}

struct FormatResult {
    session: Vec<u8>,
    finished: bool,
    failed: bool,
    live: bool,
}

/// Formats a response's next bytes with `op` (`EngineOp::FormatEvents` of a compute response's
/// events, or `EngineOp::Notify` of a subscription's batch) on a serving engine and writes them
/// to `conn_id`; `None` when no engine formats them.
async fn send_format(
    leader: &Arc<Leader>,
    recorder: &Recorder,
    conns: &Arc<ConnectionManager>,
    conn_id: evoserve_core::connections::ConnId,
    op: crate::engine::client::EngineOp,
) -> Option<FormatResult> {
    send_format_with(leader, recorder, conns, conn_id, op, None).await
}

/// [`send_format`], writing `body` after the formatted bytes in the same write when the
/// response did not fail: the media a handler's response announces (`Output::Media`), whose
/// bytes the daemon holds and the engine never reads.
async fn send_format_with(
    leader: &Arc<Leader>,
    recorder: &Recorder,
    conns: &Arc<ConnectionManager>,
    conn_id: evoserve_core::connections::ConnId,
    op: crate::engine::client::EngineOp,
    body: Option<&[u8]>,
) -> Option<FormatResult> {
    // Retry across transient engine deaths (such as trial rollback or standby promotion/relaunch)
    // by awaiting a live serving client via `leader.wait_client()`. The response is written under
    // the engine generation the connections machine stated when the formatting began: when the
    // serving engines changed meanwhile the machine refuses it, nothing is written, and the same
    // events are formatted again under the engines serving now.
    let mut attempt = 0u32;
    loop {
        let generation = conns.serving_generation().await;
        let client = match leader.wait_client().await {
            Ok(client) => client,
            Err(error) => {
                warn!(conn_id, %error, "no serving engine available to format a response");
                return None;
            }
        };
        match client.operate(op.clone()).await {
            Ok(crate::engine::client::EngineReply::FormattedEvents {
                session: next_session,
                mut response,
                finished,
                failed,
                samples,
            }) => {
                if let Some(body) = body.filter(|_| !failed) {
                    response.extend_from_slice(body);
                }
                let live = if response.is_empty() {
                    conns.is_live(conn_id)
                } else {
                    match conns.respond(conn_id, generation, response) {
                        Ok(()) => true,
                        Err(
                            evoserve_core::connections::ConnectionFault::StaleGeneration { .. }
                            | evoserve_core::connections::ConnectionFault::EngineNotAlive,
                        ) if attempt < 8 => {
                            attempt += 1;
                            continue;
                        }
                        Err(fault) => {
                            if conns.is_live(conn_id) {
                                warn!(conn_id, %fault, "a formatted response was refused");
                            }
                            false
                        }
                    }
                };
                if !samples.is_empty() {
                    recorder.samples(
                        &crate::observation::Labels::new(),
                        recorder.revision(),
                        &samples,
                    );
                }
                return Some(FormatResult {
                    session: next_session,
                    finished,
                    failed,
                    live,
                });
            }
            Err(error)
                if attempt < 8
                    && (!client.is_serving()
                        || leader
                            .any_client()
                            .is_none_or(|c| !Arc::ptr_eq(&c, &client))) =>
            {
                warn!(conn_id, attempt, %error, "formatting hit a replaced or ended engine; waiting for a live engine");
                attempt += 1;
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            Err(error) => {
                warn!(conn_id, %error, "formatting failed on the serving engine");
                return None;
            }
            Ok(other) => {
                warn!(conn_id, ?other, "unexpected engine reply to a formatting");
                return None;
            }
        }
    }
}

/// Unconditional in-flight compute-task tracker enforcing optional concurrency limits and
/// signalling graceful shutdown once all active responder tasks finish.
#[derive(Default)]
struct InFlightTracker {
    count: std::sync::atomic::AtomicUsize,
    drained: tokio::sync::Notify,
}

impl InFlightTracker {
    fn count(&self) -> usize {
        self.count.load(std::sync::atomic::Ordering::Acquire)
    }

    fn try_acquire(self: &Arc<Self>, limit: usize) -> Option<InFlightGuard> {
        let mut current = self.count.load(std::sync::atomic::Ordering::Acquire);
        loop {
            if current >= limit {
                return None;
            }
            match self.count.compare_exchange_weak(
                current,
                current + 1,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            ) {
                Ok(_) => return Some(InFlightGuard(Arc::clone(self))),
                Err(observed) => current = observed,
            }
        }
    }

    fn acquire_unbounded(self: &Arc<Self>) -> InFlightGuard {
        self.count.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        InFlightGuard(Arc::clone(self))
    }

    async fn drained(&self) {
        loop {
            let notified = self.drained.notified();
            if self.count() == 0 {
                return;
            }
            notified.await;
        }
    }
}

struct InFlightGuard(Arc<InFlightTracker>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self
            .0
            .count
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            == 1
        {
            self.0.drained.notify_waiters();
        }
    }
}

/// Extracts the HTTP request target path from the first line when complete enough to inspect
/// routing hints without parsing headers or body in the daemon.
fn request_path_prefix(bytes: &[u8]) -> Option<&str> {
    let line_end = bytes
        .iter()
        .position(|&b| b == b'\r' || b == b'\n')
        .unwrap_or(bytes.len().min(256));
    let line = std::str::from_utf8(&bytes[..line_end]).ok()?;
    let mut parts = line.split(' ');
    let _method = parts.next()?;
    let target = parts.next()?;
    if !target.starts_with('/') {
        return None;
    }
    Some(target.split_once('?').map_or(target, |(path, _)| path))
}

fn is_admin_target(path: &str) -> bool {
    path == "/admin" || path.starts_with("/admin/")
}

/// Which events an `/admin/query` statement reads ([`events_read`]).
#[derive(Debug, PartialEq, Eq)]
enum AdminEventFetch {
    Skip,
    Kinds(Vec<String>),
    All,
}

fn percent_decode_lossy(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hi = (bytes[i + 1] as char).to_digit(16);
                let lo = (bytes[i + 2] as char).to_digit(16);
                if let (Some(h), Some(l)) = (hi, lo) {
                    out.push(((h << 4) | l) as u8);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// What an admin request reads of the deployment's observation store, as an engine of an
/// interface before `proto::FETCH` takes it: the store is the daemon's and the request's handler
/// runs in the engine, so the rows the handler may read cross with the request, in its one
/// `HandleBytes` message of the request interface (64 MiB at most), and rows a request cannot
/// read are not sent. An engine of `proto::FETCH` or later fetches the rows of both tables
/// through cursors, a message at a time, and takes none with the request.
struct AdminReads {
    /// Whether the request may read the `stats` table: what an engine of an interface before
    /// `proto::FETCH` is handed.
    stats: bool,
    /// Which rows of the `events` table it may read.
    events: AdminEventFetch,
}

/// What the admin request `input` reads of the observation store: a statement of `/admin/query`
/// reads a table only when it names it, and a request whose statement has not arrived or another
/// admin route (a deployment's own handler) may read every row of both.
fn admin_reads(input: &[u8]) -> AdminReads {
    let Some(sql) = admin_query_statement(input) else {
        return AdminReads {
            stats: true,
            events: AdminEventFetch::All,
        };
    };
    let lower = sql.to_ascii_lowercase();
    AdminReads {
        stats: lower.contains("stats"),
        events: events_read(&lower),
    }
}

/// The SQL statement of the `/admin/query` request `input`, decoded as the query handler reads it
/// (`packages/protocols/sql-query`, `extract_sql`): its query parameter `q`, else its body by its
/// content type (a form's field `q`, a JSON object's `q`, or the body itself). `None` for another
/// path or a request without a statement yet.
fn admin_query_statement(input: &[u8]) -> Option<String> {
    let head_end = input
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or(input.len());
    let head = std::str::from_utf8(&input[..head_end]).ok()?;
    let mut lines = head.lines();
    let mut parts = lines.next()?.split_whitespace();
    let _method = parts.next();
    let target = parts.next()?;
    let (path, query_str) = target.split_once('?').unwrap_or((target, ""));
    if path != "/admin/query" {
        return None;
    }

    let field = |pairs: &str| {
        pairs.split('&').find_map(|pair| {
            let (name, value) = pair.split_once('=')?;
            (percent_decode_lossy(name) == "q").then(|| percent_decode_lossy(value))
        })
    };
    let mut sql = field(query_str).unwrap_or_default();
    if sql.is_empty() && head_end + 4 <= input.len() {
        let content_type = lines
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.trim()
                    .eq_ignore_ascii_case("content-type")
                    .then(|| value.trim().to_ascii_lowercase())
            })
            .unwrap_or_default();
        let body = std::str::from_utf8(&input[head_end + 4..])
            .unwrap_or("")
            .trim();
        let json_statement = || {
            serde_json::from_str::<serde_json::Value>(body)
                .ok()?
                .get("q")?
                .as_str()
                .map(str::to_owned)
        };
        sql = if content_type.starts_with("application/x-www-form-urlencoded") {
            field(body).unwrap_or_default()
        } else if content_type.starts_with("application/json")
            && let Some(statement) = json_statement()
        {
            statement
        } else {
            body.to_owned()
        };
    }
    (!sql.is_empty()).then_some(sql)
}

/// Which `events` rows the lowercased statement `lower` reads: none when it does not name the
/// table, and the kinds its `kind` predicates state (`kind = 'log'`, `kind IN ('revision',
/// 'log')`) when every read of `events` has one, so it fetches distributed spans only when it reads
/// `span` events and hands the WASM SQL evaluator no unrelated rows: the predicates are pushed
/// down to the events the daemon hands over. A statement the pushdown cannot prove restricted (a
/// disjunction, a negation, a read of `events` without a kind predicate of its own, an unknown
/// kind) is handed every event.
fn events_read(lower: &str) -> AdminEventFetch {
    if !lower.contains("events") {
        return AdminEventFetch::Skip;
    }
    let compact: String = lower.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let has_negation_or_or = lower.contains(" or ")
        || lower.contains("not ")
        || compact.contains("!=")
        || compact.contains("<>");
    if has_negation_or_or {
        return AdminEventFetch::All;
    }

    // The union of the kinds holds every row the statement reads only when each read of `events`
    // has a kind predicate of its own.
    let reads = compact.matches("fromevents").count() + compact.matches("joinevents").count();
    let mut predicates = 0;
    let mut kinds: Vec<String> = Vec::new();
    let mut rest = lower;
    while let Some(at) = rest.find("kind") {
        // The `kind` column, not a part of another name or a quoted key (`labels['kind']`).
        let column = !rest[..at]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '\'' | '"' | '['));
        rest = &rest[at + "kind".len()..];
        if !column {
            continue;
        }
        let after: String = rest.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        let quoted = |literal: &str| {
            literal
                .strip_prefix('\'')
                .and_then(|literal| literal.strip_suffix('\''))
                .map(str::to_owned)
        };
        let literals = if let Some(value) = after.strip_prefix('=') {
            value
                .strip_prefix('\'')
                .and_then(|value| value.split_once('\''))
                .map(|(kind, _)| vec![kind.to_owned()])
        } else if let Some(list) = after.strip_prefix("in(") {
            list.split_once(')')
                .and_then(|(items, _)| items.split(',').map(quoted).collect::<Option<Vec<_>>>())
        } else {
            continue;
        };
        let Some(literals) = literals else {
            return AdminEventFetch::All;
        };
        predicates += 1;
        for kind in literals {
            if kind.parse::<Kind>().is_err() {
                return AdminEventFetch::All;
            }
            if !kinds.contains(&kind) {
                kinds.push(kind);
            }
        }
    }
    if predicates == 0 || predicates != reads {
        return AdminEventFetch::All;
    }
    AdminEventFetch::Kinds(kinds)
}

fn is_metrics_target(path: &str) -> bool {
    path == "/metrics"
}

fn might_compute_target(path: &str) -> bool {
    !matches!(
        path,
        "/health" | "/version" | "/metrics" | "/v1/models" | "/v1/capabilities"
    ) && !is_admin_target(path)
}

/// The `Retry-After` delay-seconds (RFC 9110, section 10.2.3) of the node's own `503`: how soon a
/// client asks again while no engine of the deployment serves, an engine's start or the switch
/// between two epochs being seconds away.
const RETRY_AFTER: u64 = 1;

/// The node's own answer to `bytes`, the unread bytes of connection `conn_id` of `connections`,
/// while no engine of its deployment serves them: as the deployment comes up, between two epochs
/// and as it comes down.
///
/// Every response comes from a package of the deployment (the client API's from its protocol
/// packages, `/admin/query`'s from its query package, `sql-query`), which only a serving engine
/// runs, so a request is answered at once, once its head arrived, with `503 Service Unavailable`
/// (RFC 9110, section 15.6.4) and a `Retry-After` of [`RETRY_AFTER`]: on the admin socket with an
/// error naming the reason, on the client listener with the error code `no_deployment`. Its
/// connection then closes, which leaves the daemon no request body to frame. Until the head
/// arrived the bytes stay unread.
fn service_unavailable(
    connections: &std::sync::Weak<ConnectionManager>,
    conn_id: evoserve_core::connections::ConnId,
    bytes: &[u8],
) -> ByteDecision {
    let Some(head) = bytes.windows(4).position(|window| window == b"\r\n\r\n") else {
        return ByteDecision::NeedMore;
    };
    let admin = connections
        .upgrade()
        .and_then(|connections| connections.listener_of(conn_id))
        == Some(crate::connections::ADMIN_LISTENER);

    let (code, message) = if admin {
        let message = match request_path_prefix(bytes) {
            Some("/admin/query") => "the deployment's query package (sql-query) is not serving: \
                                     no engine of the deployment serves now"
                .to_owned(),
            Some(path) => {
                format!("no engine of the deployment serves now, so no package answers {path}")
            }
            None => "no engine of the deployment serves now".to_owned(),
        };
        ("service_unavailable", message)
    } else {
        (
            "no_deployment",
            "no deployment serves this node now: no engine of the deployment serves".to_owned(),
        )
    };
    ByteDecision::Commit {
        consumed: head + 4,
        response: http_error_response(
            503,
            "Service Unavailable",
            code,
            &message,
            Some(RETRY_AFTER),
            true,
        ),
        close_after: true,
    }
}

fn http_error_response(
    status: u16,
    reason: &str,
    code: &str,
    message: &str,
    retry_after_secs: Option<u64>,
    close: bool,
) -> Vec<u8> {
    let body = serde_json::json!({
        "error": {
            "message": message,
            "type": "server_error",
            "param": serde_json::Value::Null,
            "code": code,
        }
    })
    .to_string();
    let retry_hdr = retry_after_secs
        .map(|secs| format!("retry-after: {secs}\r\n"))
        .unwrap_or_default();
    let close_hdr = if close { "connection: close\r\n" } else { "" };
    format!(
        "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\n{retry_hdr}{close_hdr}content-length: {}\r\n\r\n{body}",
        body.len(),
    )
    .into_bytes()
}

/// The most events one batch of a subscription carries to the engine: as many as an admin
/// request's statement reads at once.
const BATCH_EVENTS: usize = 65_536;

/// Notifies `subscription`, whose head left on `conn_id`, of the events the observation store
/// appends: each batch is the events of its kinds appended after the previous batch (the first
/// after the event the client named in `Last-Event-ID`, or from the oldest event the store
/// keeps), which the engine's handler formats into one message, or none for no rows
/// (`EngineOp::Notify`), written as it comes; between two batches it waits for the store's next
/// append.
///
/// It ends when the client closes the connection, when the handler ends the stream (a statement
/// that failed over a batch), or, closing the connection, when no engine formats a batch. An
/// exec's pause ends it too, closing the connection: the next image's store issues identities
/// of its own, so the client reconnects naming the last event it read, which starts the stream
/// over from the oldest event that store keeps.
async fn drive_subscription(
    conn_id: evoserve_core::connections::ConnId,
    leader: Arc<Leader>,
    recorder: Recorder,
    conns: Arc<ConnectionManager>,
    mut pause_rx: PauseRx,
    _guard: ActiveStreamGuard,
    subscription: proto::request::wire::Subscription,
) {
    let proto::request::wire::Subscription {
        mut session,
        after,
        kinds,
    } = subscription;
    let store = recorder.store().clone();
    // Subscribed before the first read, so that an append after the read wakes the wait.
    let mut appended = store.subscribe();
    let mut after = store.position(after);
    let closed = conns.closed(conn_id);
    tokio::pin!(closed);

    loop {
        if let Ok(reply) = pause_rx.try_recv() {
            let _ = reply.send(None);
            conns.close_connection(conn_id);
            return;
        }
        if let Some(batch) = store.batch_after(&kinds, after, BATCH_EVENTS) {
            after = batch.last;
            // A batch of none of the subscription's kinds has no rows to format.
            let Some(rows) = batch.rows else {
                continue;
            };
            let op = crate::engine::client::EngineOp::Notify {
                session,
                events_json: rows,
            };
            let Some(formatted) = send_format(&leader, &recorder, &conns, conn_id, op).await else {
                conns.close_connection(conn_id);
                return;
            };
            session = formatted.session;
            if formatted.finished {
                if formatted.live {
                    conns.drive_if_pending(conn_id);
                }
                return;
            }
            if !formatted.live {
                return;
            }
            continue;
        }

        tokio::select! {
            biased;
            Ok(reply) = &mut pause_rx => {
                let _ = reply.send(None);
                conns.close_connection(conn_id);
                return;
            }
            () = &mut closed => return,
            changed = appended.changed() => {
                // The store is gone with the node: nothing appends again.
                if changed.is_err() {
                    return;
                }
            }
        }
    }
}

/// Serves the operation on the leader's job records `job` asked for on `conn_id`, and has the
/// handler that accepted it respond (`EngineOp::FormatJob`): with the records it concerns, the
/// media whose bytes follow the response (`content`), or the refusal of the records.
///
/// A creation (`JobCreate`) records the job, submits its request on the route its task names
/// among `slot_coords`, and leaves a driver that records the request's progress and outcome
/// (`jobs::drive`) apart from the connection; a request the leader cannot submit removes the
/// record and refuses the creation. An exec's pause before the response is written closes the
/// connection; a job created before it lives in this image's records alone.
#[expect(
    clippy::too_many_arguments,
    reason = "carries the connection, leader, recorder, registration, operation and routes"
)]
async fn serve_job(
    conn_id: evoserve_core::connections::ConnId,
    leader: Arc<Leader>,
    recorder: Recorder,
    conns: Arc<ConnectionManager>,
    mut pause_rx: PauseRx,
    _guard: ActiveStreamGuard,
    job: proto::request::wire::JobRequest,
    slot_coords: Vec<(u32, u32)>,
) {
    use crate::leader::jobs;
    use proto::request::wire::job_request::Kind;

    let proto::request::wire::JobRequest { session, kind } = job;
    let records = Arc::clone(leader.jobs());
    let limits = leader.server_config().video_jobs;
    let now = jobs::unix_now();

    let answered = match kind {
        Some(Kind::Create(create)) => {
            let served = tokio::select! {
                biased;
                Ok(reply) = &mut pause_rx => {
                    let _ = reply.send(None);
                    conns.close_connection(conn_id);
                    return;
                }
                created = create_job(&leader, create, &slot_coords, &limits, now) => created,
            };
            served.map(|record| (vec![record], None))
        }
        Some(Kind::Retrieve(id)) => records
            .retrieve(&id, now)
            .map(|record| (vec![record], None)),
        Some(Kind::List(_)) => Ok((records.list(now), None)),
        Some(Kind::Cancel(id)) => records.cancel(&id, now).map(|record| (vec![record], None)),
        Some(Kind::Content(id)) => records
            .content(&id, now)
            .map(|(record, media)| (vec![record], Some(media))),
        None => Err(proto::request::wire::JobFailure {
            status: 500,
            code: "server_error".to_owned(),
            message: "the handler asked for no operation on the job records".to_owned(),
            param: None,
        }),
    };
    let (op, body) = match answered {
        Ok((jobs, media)) => {
            let head = media.as_ref().map(|media| proto::request::wire::JobMedia {
                content_type: media.content_type.clone(),
                length: media.bytes.bytes().len() as u64,
            });
            let op = crate::engine::client::EngineOp::FormatJob {
                session,
                jobs,
                media: head,
                failure: None,
            };
            (op, media)
        }
        Err(failure) => {
            let op = crate::engine::client::EngineOp::FormatJob {
                session,
                jobs: Vec::new(),
                media: None,
                failure: Some(failure),
            };
            (op, None)
        }
    };

    if let Ok(reply) = pause_rx.try_recv() {
        let _ = reply.send(None);
        conns.close_connection(conn_id);
        return;
    }
    let body = body.as_ref().map(|media| media.bytes.bytes());
    match send_format_with(&leader, &recorder, &conns, conn_id, op, body).await {
        Some(formatted) => {
            crate::observation::record::REQUESTS.record_completed(formatted.failed);
            if formatted.live {
                conns.drive_if_pending(conn_id);
            }
        }
        None => {
            conns.close_connection(conn_id);
            crate::observation::record::REQUESTS.record_completed(true);
        }
    }
}

/// Records the job `create` states and submits its request on its route among `slot_coords`,
/// leaving its driver to record what the request computes: the job's record as created.
///
/// # Errors
///
/// The refusal of the records (`max_jobs`), of a request that does not decode (400), or of a
/// request the leader cannot submit (503), whose record is removed.
pub(crate) async fn create_job(
    leader: &Arc<Leader>,
    create: proto::request::wire::JobCreate,
    slot_coords: &[(u32, u32)],
    limits: &proto::config::VideoJobs,
    now: u64,
) -> Result<proto::request::wire::JobRecord, proto::request::wire::JobFailure> {
    use crate::leader::jobs;
    use proto::request::Request as EngineRequest;
    use proto::request::wire::JobFailure;

    let refused = |status: u32, code: &str, message: String| JobFailure {
        status,
        code: code.to_owned(),
        message,
        param: None,
    };
    let proto::request::wire::JobCreate { task, record } = create;
    let (Some(task), Some(record)) = (task, record) else {
        return Err(refused(
            500,
            "server_error",
            "a job's creation states no request or no record".to_owned(),
        ));
    };
    let request = prost::Message::decode(&task.request[..])
        .map_err(|error| error.to_string())
        .and_then(|wire| EngineRequest::from_wire(wire).map_err(|error| error.to_string()))
        .map_err(|error| refused(400, "invalid_request_error", error))?;

    let records = Arc::clone(leader.jobs());
    let (record, cancel) = records.create(record, limits, now)?;
    let target =
        |slot: Option<u32>| slot.and_then(|index| slot_coords.get(index as usize).copied());
    let submitted = leader
        .submit_routed(request, target(task.prefill_slot), target(task.decode_slot))
        .await;
    let events = match submitted {
        Ok((events, (replica, _))) => (events, replica as usize),
        Err(error) => {
            let _ = records.cancel(&record.id, now);
            return Err(refused(503, "server_overloaded", error.to_string()));
        }
    };

    // The driver reads the bounds as they stand when the job ends.
    let bounds = Arc::clone(leader);
    tokio::spawn(jobs::drive(
        records,
        record.id.clone(),
        events,
        cancel,
        move || bounds.server_config().video_jobs,
    ));
    Ok(record)
}

/// Where one choice of a compute response is computed: the prefill and decode schedulers its
/// route names, as `(replica, scheduler)` coordinates; none where the schedule placed it nowhere,
/// and the leader has the schedule route it again.
type ChoiceRoute = (Option<(u32, u32)>, Option<(u32, u32)>);

/// Executes one lowered compute request through `Leader::submit_routed` (preserving multi-replica
/// routing, prefill/decode KV handoff, and mid-stream epoch migration) and streams formatted wire
/// chunks back to `conn_id` via `EngineOp::FormatEvents`.
///
/// Each choice of the response (`ComputeTask::request`, then `ComputeTask::choices`) is an
/// engine request of its own, submitted in index order on its route (`routes`); a choice that is
/// refused refuses the response. Each choice's request is recorded when it ends, from `arrived`,
/// when the response's request arrived.
#[expect(
    clippy::too_many_arguments,
    reason = "carries connection, leader, recorder, streams registry, task, routes, concurrency permit, timeout, and arrival"
)]
async fn drive_compute_request(
    conn_id: evoserve_core::connections::ConnId,
    leader: Arc<Leader>,
    recorder: Recorder,
    conns: Arc<ConnectionManager>,
    pause_rx: PauseRx,
    _guard: ActiveStreamGuard,
    task: proto::request::wire::ComputeTask,
    routes: Vec<ChoiceRoute>,
    _permit: InFlightGuard,
    request_timeout: Option<Duration>,
    arrived: std::time::SystemTime,
) {
    use proto::request::{Event, RejectionKind, Request as EngineRequest, RequestId, wire};

    // Per `ServerConfig::request_timeout`, timeout bounds time until response head is sent,
    // counted from the request's arrival, so the time its acceptance took is spent; streamed
    // requests have already sent their HTTP response head during `HandleBytes`.
    let head_deadline = (!task.streamed)
        .then(|| response_head_deadline(arrived, request_timeout))
        .flatten();
    let send_timeout_504 = |conns: &ConnectionManager| {
        let response = http_error_response(
            504,
            "Gateway Timeout",
            "request_timeout",
            "Request timed out before response head was sent",
            None,
            true,
        );
        conns.respond_current(conn_id, response);
        conns.close_connection(conn_id);
        crate::observation::record::REQUESTS.record_completed(true);
    };

    let wire::ComputeTask {
        request,
        session,
        streamed,
        return_logprobs,
        choices: further,
        ..
    } = task;
    // A refusal fails the response as its first choice's event: the engine formats it as the
    // request's failure.
    let refuse = |session: Vec<u8>, kind: RejectionKind, message: String| {
        let (ev, _) = Event::Rejected { kind, message }.to_wire(RequestId(0));
        let leader = Arc::clone(&leader);
        let recorder = recorder.clone();
        let conns = Arc::clone(&conns);
        async move {
            let op = crate::engine::client::EngineOp::FormatEvents {
                session,
                events: vec![wire::TimedEvent {
                    at_ns: now_unix_ns(),
                    event: Some(ev),
                    choice: 0,
                }],
            };
            let _ = send_format(&leader, &recorder, &conns, conn_id, op).await;
            crate::observation::record::REQUESTS.record_completed(true);
        }
    };

    let mut streams = Vec::with_capacity(1 + further.len());
    let requests = std::iter::once(request).chain(further.into_iter().map(|choice| choice.request));
    for (bytes, (prefill_target, decode_target)) in requests.zip(routes) {
        let wire_request: wire::Request = match prost::Message::decode(&bytes[..]) {
            Ok(req) => req,
            Err(error) => {
                warn!(%error, "decoding ComputeTask wire request failed");
                conns.close_connection(conn_id);
                crate::observation::record::REQUESTS.record_completed(true);
                return;
            }
        };
        let request = match EngineRequest::from_wire(wire_request) {
            Ok(request) => request,
            Err(error) => {
                refuse(session, RejectionKind::Invalid, error.to_string()).await;
                return;
            }
        };

        let submit = leader.submit_routed(request, prefill_target, decode_target);
        let submitted = match head_deadline {
            Some(deadline) => match tokio::time::timeout_at(deadline, submit).await {
                Ok(result) => result,
                Err(_) => {
                    send_timeout_504(&conns);
                    return;
                }
            },
            None => submit.await,
        };
        match submitted {
            Ok((events, served)) => {
                let replica = prefill_target.map_or(0, |(r, _)| r as usize);
                let request = record::Request::new(recorder.clone(), served, arrived);
                streams.push((Some(events), replica, Some(request)));
            }
            Err(error) => {
                // The choices submitted before it are cancelled as their streams drop.
                refuse(session, RejectionKind::Overloaded, error.to_string()).await;
                return;
            }
        }
    }

    run_compute_loop(
        conn_id,
        leader,
        recorder,
        conns,
        Choices::new(streams),
        session,
        streamed,
        return_logprobs,
        Vec::new(),
        head_deadline,
        pause_rx,
        arrived,
    )
    .await;
}

/// Resumes an in-flight compute response handed across daemon `exec` by taking over each of its
/// choices' engine streams at the position the response consumed, and continuing formatting
/// onto `stream.conn_id`.
#[expect(
    clippy::too_many_arguments,
    reason = "carries the handoff, leader, recorder, connections, pause, registration, concurrency permit, and timeout"
)]
async fn resume_compute_request(
    stream: StreamHandoff,
    leader: Arc<Leader>,
    recorder: Recorder,
    conns: Arc<ConnectionManager>,
    pause_rx: PauseRx,
    _guard: ActiveStreamGuard,
    _permit: InFlightGuard,
    request_timeout: Option<Duration>,
) {
    use proto::request::{Request as EngineRequest, RequestId, wire};

    let conn_id = stream.conn_id;
    let arrived = std::time::UNIX_EPOCH + Duration::from_nanos(stream.arrival);

    // A response of one choice states its stream in the handoff's own fields.
    let handoffs = if stream.choices.is_empty() {
        vec![ChoiceHandoff {
            replica: stream.replica,
            engine_request: stream.engine_request,
            consumed: stream.consumed,
            record: stream.record.clone(),
            ended: false,
        }]
    } else {
        stream.choices.clone()
    };
    let mut streams = Vec::with_capacity(handoffs.len());
    for handoff in handoffs {
        if handoff.ended {
            streams.push((None, handoff.replica, None));
            continue;
        }
        let record = handoff.record.as_deref().and_then(|bytes| {
            let wire_req: wire::Request = prost::Message::decode(bytes).ok()?;
            EngineRequest::from_wire(wire_req).ok()
        });
        match leader.take_over(
            handoff.replica,
            RequestId(handoff.engine_request),
            handoff.consumed,
            record,
        ) {
            Ok(events) => {
                // The previous image handed the request over unrecorded; this one records it.
                let at = (u32::try_from(handoff.replica).unwrap_or(u32::MAX), None);
                let request = record::Request::new(recorder.clone(), at, arrived);
                streams.push((Some(events), handoff.replica, Some(request)));
            }
            Err(error) => {
                warn!(
                    conn_id,
                    engine_request = handoff.engine_request,
                    %error,
                    "taking over in-flight compute stream after exec failed"
                );
                conns.close_connection(conn_id);
                crate::observation::record::REQUESTS.record_completed(true);
                return;
            }
        }
    }
    let buffered: Vec<wire::TimedEvent> = stream
        .buffered_events
        .iter()
        .filter_map(|bytes| prost::Message::decode(&bytes[..]).ok())
        .collect();
    // The previous image's deadline goes on: the time the request spent before the exec is
    // spent.
    let head_deadline = (!stream.streamed)
        .then(|| response_head_deadline(arrived, request_timeout))
        .flatten();

    run_compute_loop(
        conn_id,
        leader,
        recorder,
        conns,
        Choices::new(streams),
        stream.session,
        stream.streamed,
        stream.return_logprobs,
        buffered,
        head_deadline,
        pause_rx,
        arrived,
    )
    .await;
}

/// Formats a compute response's `choices`' events onto `conn_id` until the response ends: each
/// batch of events of one choice as it comes when the response streams, every choice's events at
/// once otherwise; and hands the response over at an exec's pause, with `arrived`, when its
/// request arrived.
#[expect(
    clippy::too_many_arguments,
    reason = "drives both fresh and resumed compute event loops with exec-pause handoff support"
)]
async fn run_compute_loop(
    conn_id: evoserve_core::connections::ConnId,
    leader: Arc<Leader>,
    recorder: Recorder,
    conns: Arc<ConnectionManager>,
    mut choices: Choices,
    mut session: Vec<u8>,
    streamed: bool,
    return_logprobs: bool,
    mut buffered: Vec<proto::request::wire::TimedEvent>,
    head_deadline: Option<tokio::time::Instant>,
    mut pause_rx: tokio::sync::oneshot::Receiver<
        tokio::sync::oneshot::Sender<Option<StreamHandoff>>,
    >,
    arrived: std::time::SystemTime,
) {
    use proto::request::{Event, RequestId, wire};

    let send_timeout_504 = |conns: &ConnectionManager| {
        let response = http_error_response(
            504,
            "Gateway Timeout",
            "request_timeout",
            "Request timed out before response head was sent",
            None,
            true,
        );
        conns.respond_current(conn_id, response);
        conns.close_connection(conn_id);
        crate::observation::record::REQUESTS.record_completed(true);
    };
    let timed = |choice: u32, at_ns: u64, ev: Event| wire::TimedEvent {
        at_ns,
        event: Some(ev.to_wire(RequestId(0)).0),
        choice,
    };
    // The handoff of the response at an exec's pause: its choices' streams, its session, and the
    // events read but not formatted yet. A response of several choices states every choice; one
    // of one states its stream in the handoff's own fields.
    let build_handoff = |choices: &mut Choices,
                         session: Vec<u8>,
                         pending: Vec<wire::TimedEvent>|
     -> Option<StreamHandoff> {
        let mut handoffs = choices.hand_over()?;
        let buffered_events = pending.iter().map(prost::Message::encode_to_vec).collect();
        let first = if handoffs.len() == 1 {
            handoffs.pop().unwrap_or_default()
        } else {
            ChoiceHandoff::default()
        };
        Some(StreamHandoff {
            conn_id,
            arrival: arrived
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |since| {
                    u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
                }),
            replica: first.replica,
            engine_request: first.engine_request,
            consumed: first.consumed,
            record: first.record,
            session,
            streamed,
            return_logprobs,
            buffered_events,
            choices: handoffs,
        })
    };

    if streamed {
        let mut lookahead: Option<(u32, u64, Event)> =
            buffered.drain(..).next().and_then(|timed| {
                let choice = timed.choice;
                let (_, ev) = timed.event.and_then(|ev| Event::from_wire(ev, None).ok())?;
                Some((choice, timed.at_ns, ev))
            });
        loop {
            if !conns.is_live(conn_id) {
                choices.cancel();
                return;
            }
            // Check whether a daemon `exec` requested a clean boundary before pulling more events.
            if let Ok(reply_tx) = pause_rx.try_recv() {
                let pending = lookahead
                    .take()
                    .map(|(choice, at_ns, ev)| timed(choice, at_ns, ev))
                    .into_iter()
                    .collect();
                let _ = reply_tx.send(build_handoff(&mut choices, session, pending));
                return;
            }
            let (choice, at_ns, ev) = match lookahead.take() {
                Some(next) => next,
                None => {
                    let next = match head_deadline {
                        Some(deadline) => {
                            tokio::select! {
                                biased;
                                Ok(reply_tx) = &mut pause_rx => {
                                    let _ = reply_tx.send(build_handoff(&mut choices, session, Vec::new()));
                                    return;
                                }
                                next = tokio::time::timeout_at(deadline, choices.recv()) => match next {
                                    Ok(next) => next,
                                    Err(_) => {
                                        choices.cancel();
                                        send_timeout_504(&conns);
                                        return;
                                    }
                                }
                            }
                        }
                        None => {
                            tokio::select! {
                                biased;
                                Ok(reply_tx) = &mut pause_rx => {
                                    let _ = reply_tx.send(build_handoff(&mut choices, session, Vec::new()));
                                    return;
                                }
                                next = choices.recv() => next,
                            }
                        }
                    };
                    match next {
                        Some((choice, ev)) => (choice, now_unix_ns(), ev),
                        None => return,
                    }
                }
            };
            // A batch holds events of one choice, which a stop string or an acknowledgement then
            // concerns.
            let mut terminal = ev.is_terminal();
            let mut batch = vec![(at_ns, ev)];
            // Drain any additional events of the choice already buffered in its channel (e.g.
            // all accepted tokens emitted together by one speculative verification step) so they
            // share a single `EngineOp::FormatEvents` IPC round-trip.
            const MAX_COALESCED_EVENTS: usize = 64;
            while !terminal && batch.len() < MAX_COALESCED_EVENTS {
                if let Some(next_ev) = choices.try_recv(choice) {
                    terminal = next_ev.is_terminal();
                    batch.push((now_unix_ns(), next_ev));
                } else {
                    break;
                }
            }
            // Pair a trailing `TextToken` with its immediately following `TokenLogprobs` so
            // streamed OpenAI chunks include both `delta` and `logprobs` in one SSE event.
            if return_logprobs && let Some((_, Event::TextToken { id, .. })) = batch.last() {
                let id = *id;
                if let Some(next_ev) = choices.recv_from(choice).await {
                    let next_ns = now_unix_ns();
                    if matches!(&next_ev, Event::TokenLogprobs { id: lid, .. } if *lid == id) {
                        batch.push((next_ns, next_ev));
                    } else {
                        lookahead = Some((choice, next_ns, next_ev));
                    }
                }
            }
            let wire_events: Vec<wire::TimedEvent> = batch
                .into_iter()
                .map(|(at_ns, ev)| timed(choice, at_ns, ev))
                .collect();
            let op = crate::engine::client::EngineOp::FormatEvents {
                session,
                events: wire_events,
            };
            let Some(formatted) = send_format(&leader, &recorder, &conns, conn_id, op).await else {
                choices.cancel();
                conns.close_connection(conn_id);
                crate::observation::record::REQUESTS.record_completed(true);
                return;
            };
            session = formatted.session;
            if formatted.finished {
                // End every open choice when the handler finishes the response (whether normally,
                // early on a protocol stop condition, or on failure).
                choices.finish(if formatted.failed { "error" } else { "stop" });
                crate::observation::record::REQUESTS.record_completed(formatted.failed);
                if formatted.live {
                    conns.drive_if_pending(conn_id);
                }
                return;
            }
            if !formatted.live {
                choices.cancel();
                return;
            }
        }
    } else {
        // Every choice's events, until every choice ended or one failed.
        let mut collected = buffered;
        loop {
            let next = match head_deadline {
                Some(deadline) => {
                    tokio::select! {
                        biased;
                        Ok(reply_tx) = &mut pause_rx => {
                            let _ = reply_tx.send(build_handoff(&mut choices, session, collected));
                            return;
                        }
                        next = tokio::time::timeout_at(deadline, choices.recv()) => match next {
                            Ok(next) => next,
                            Err(_) => {
                                choices.cancel();
                                send_timeout_504(&conns);
                                return;
                            }
                        }
                    }
                }
                None => {
                    tokio::select! {
                        biased;
                        Ok(reply_tx) = &mut pause_rx => {
                            let _ = reply_tx.send(build_handoff(&mut choices, session, collected));
                            return;
                        }
                        next = choices.recv() => next,
                    }
                }
            };
            let Some((choice, ev)) = next else {
                break;
            };
            if !conns.is_live(conn_id) {
                choices.cancel();
                return;
            }
            let failed = matches!(
                ev,
                Event::Rejected { .. }
                    | Event::Error { .. }
                    | Event::Finished {
                        reason: proto::request::FinishReason::Error,
                        ..
                    }
            );
            collected.push(timed(choice, now_unix_ns(), ev));
            if failed {
                // The response fails with its choice: the others end with it.
                choices.finish("error");
                break;
            }
        }
        if collected.is_empty() {
            return;
        }
        let op = crate::engine::client::EngineOp::FormatEvents {
            session,
            events: collected,
        };
        if let Some(formatted) = send_format(&leader, &recorder, &conns, conn_id, op).await {
            crate::observation::record::REQUESTS.record_completed(formatted.failed);
            if formatted.live {
                conns.drive_if_pending(conn_id);
            }
        } else {
            conns.close_connection(conn_id);
            crate::observation::record::REQUESTS.record_completed(true);
        }
    }
}

/// When the response head of a request that `arrived` is due under `request_timeout`
/// (`server_config.request_timeout`): the timeout after the arrival, on the runtime's clock, so
/// every stage until the head (acceptance, compute, a resumption after an exec) spends one
/// deadline; now when the timeout already elapsed. `None` when the deployment states no timeout.
fn response_head_deadline(
    arrived: std::time::SystemTime,
    request_timeout: Option<Duration>,
) -> Option<tokio::time::Instant> {
    let timeout = request_timeout?;
    // The arrival is wall-clock time, which a successor image reads from the handoff; a clock
    // set back counts no time as elapsed.
    let elapsed = std::time::SystemTime::now()
        .duration_since(arrived)
        .unwrap_or_default();
    Some(tokio::time::Instant::now() + timeout.saturating_sub(elapsed))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::io::AsyncReadExt as _;
    use tokio::net::UnixStream;
    use tokio_util::either::Either;

    use super::*;

    /// A request's response head is due `request_timeout` after its arrival whichever stage
    /// asks: what its acceptance (or the image before an exec) spent is spent, and a request
    /// past its timeout is due at once.
    #[tokio::test]
    async fn the_response_head_deadline_counts_from_the_arrival() {
        let timeout = Some(Duration::from_secs(5));
        let now = std::time::SystemTime::now();

        let accepted_late =
            response_head_deadline(now - Duration::from_secs(3), timeout).expect("a deadline");
        let left = accepted_late - tokio::time::Instant::now();
        assert!(left <= Duration::from_secs(2), "{left:?}");
        assert!(left > Duration::from_millis(1500), "{left:?}");

        let expired =
            response_head_deadline(now - Duration::from_secs(10), timeout).expect("a deadline");
        assert!(expired <= tokio::time::Instant::now());

        assert_eq!(response_head_deadline(now, None), None);
    }

    /// The handoff of a response on `conn_id`.
    fn handoff(conn_id: evoserve_core::connections::ConnId) -> StreamHandoff {
        StreamHandoff {
            conn_id,
            arrival: 0,
            replica: 0,
            engine_request: 7,
            consumed: 3,
            record: None,
            session: b"session".to_vec(),
            streamed: true,
            return_logprobs: false,
            buffered_events: Vec::new(),
            choices: Vec::new(),
        }
    }

    /// A response that answers an exec's pause with its handoff.
    async fn handing_over(
        conn_id: evoserve_core::connections::ConnId,
        pause: PauseRx,
        _guard: ActiveStreamGuard,
    ) {
        if let Ok(reply) = pause.await {
            let _ = reply.send(Some(handoff(conn_id)));
        }
    }

    /// A connection served by `conns`, and its client.
    fn connection(
        conns: &Arc<ConnectionManager>,
        shutdown: &CancellationToken,
    ) -> (evoserve_core::connections::ConnId, UnixStream) {
        let (server, client) = UnixStream::pair().unwrap();
        let id = conns
            .accept_stream(Either::Right(server), shutdown.clone())
            .unwrap();
        (id, client)
    }

    /// Every response whose request bytes were committed is accounted for at an exec's pause:
    /// one that hands itself over is in the handover, and one that reaches no clean boundary
    /// within the grace is stopped and ended with an error response, never left without one.
    #[tokio::test]
    async fn a_response_that_does_not_pause_is_ended_with_an_error() {
        let shutdown = CancellationToken::new();
        let conns = ConnectionManager::new(64 * 1024);
        let streams = Arc::new(ActiveStreams::default());
        let (slow, mut slow_client) = connection(&conns, &shutdown);
        let (quick, _quick_client) = connection(&conns, &shutdown);

        // Its response waits on something that never ends (a submission or a formatting
        // call), never reaching a boundary at which it reads the pause.
        assert!(streams.spawn(slow, false, |pause, guard| async move {
            let _held = (pause, guard);
            std::future::pending::<()>().await;
        }));
        assert!(streams.spawn(quick, true, move |pause, guard| {
            handing_over(quick, pause, guard)
        }));
        let (handed, paused) = streams.pause_all(&conns).await;

        assert_eq!(handed.len(), 1);
        assert_eq!(handed[0].conn_id, quick);
        let mut response = Vec::new();
        tokio::time::timeout(
            Duration::from_secs(5),
            slow_client.read_to_end(&mut response),
        )
        .await
        .expect("the stopped response's connection closes")
        .unwrap();
        let response = String::from_utf8_lossy(&response);
        assert!(
            response.starts_with("HTTP/1.1 503 Service Unavailable"),
            "{response}"
        );
        assert!(!conns.is_live(slow));
        assert!(conns.is_live(quick));
        // The exec replaces this image: nothing is resumed here.
        let _replaced = std::mem::ManuallyDrop::new(paused);
        shutdown.cancel();
    }

    /// An exec that does not happen gives the responses it paused back: the registry takes
    /// responses again, and each one handed over goes on in this image.
    #[tokio::test]
    async fn a_failed_exec_resumes_the_responses_it_handed_over() {
        let shutdown = CancellationToken::new();
        let conns = ConnectionManager::new(64 * 1024);
        let streams = Arc::new(ActiveStreams::default());
        let (id, _client) = connection(&conns, &shutdown);
        let resumed = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&resumed);
        streams.set_resume(Some(Arc::new(
            move |_streams: &Arc<ActiveStreams>, stream: StreamHandoff| {
                service::lock(&seen).push(stream.conn_id);
            },
        )));

        assert!(streams.spawn(id, true, move |pause, guard| handing_over(id, pause, guard)));
        let (handed, paused) = streams.pause_all(&conns).await;
        assert_eq!(handed.len(), 1);
        assert!(!streams.spawn(id, true, |_pause, _guard| async {}));

        drop(paused);
        assert_eq!(*service::lock(&resumed), vec![id]);
        assert!(streams.spawn(id, true, |_pause, _guard| async {}));
        shutdown.cancel();
    }

    /// The event kinds a statement's `kind` predicates state reach the events the daemon hands
    /// the query package (predicate pushdown), whether as `=` or `IN`, in the query string or a
    /// form-encoded body; a statement they cannot be proven to restrict is handed every event.
    #[test]
    fn kind_predicates_push_down_to_the_events_read() {
        let get = |sql: &str| {
            let encoded: String = sql
                .bytes()
                .map(|byte| match byte {
                    b' ' => "%20".to_owned(),
                    b'\'' => "%27".to_owned(),
                    byte => (byte as char).to_string(),
                })
                .collect();
            admin_reads(
                format!("GET /admin/query?q={encoded} HTTP/1.1\r\nhost: admin\r\n\r\n").as_bytes(),
            )
            .events
        };
        let kinds = |kinds: &[&str]| {
            AdminEventFetch::Kinds(kinds.iter().map(|kind| (*kind).to_owned()).collect())
        };

        assert_eq!(
            get("SELECT * FROM events WHERE kind = 'log'"),
            kinds(&["log"])
        );
        assert_eq!(
            get("SELECT * FROM events WHERE kind IN ('revision', 'log') ORDER BY 1"),
            kinds(&["revision", "log"])
        );
        assert_eq!(
            admin_reads(
                b"POST /admin/query HTTP/1.1\r\ncontent-type: application/x-www-form-urlencoded\r\n\r\nq=SELECT+*+FROM+events+WHERE+kind+IN+(%27span%27)"
            )
            .events,
            kinds(&["span"])
        );
        assert_eq!(get("SELECT name FROM stats"), AdminEventFetch::Skip);

        // A disjunction, a read of `events` without a predicate of its own, a key named `kind`
        // and an unknown kind are each handed every event.
        for sql in [
            "SELECT * FROM events WHERE kind = 'log' OR kind = 'span'",
            "SELECT * FROM events WHERE kind = 'log' AND time > (SELECT max(time) FROM events)",
            "SELECT * FROM events WHERE labels['kind'] = 'log'",
            "SELECT * FROM events WHERE kind IN ('log', 'other')",
        ] {
            assert_eq!(get(sql), AdminEventFetch::All, "{sql}");
        }
    }

    /// Two responses of one connection (a pipelined request's after another's) are two
    /// registrations: an exec's pause reaches both.
    #[tokio::test]
    async fn responses_of_one_connection_do_not_collide() {
        let shutdown = CancellationToken::new();
        let conns = ConnectionManager::new(64 * 1024);
        let streams = Arc::new(ActiveStreams::default());
        let (id, _client) = connection(&conns, &shutdown);

        assert!(streams.spawn(id, true, move |pause, guard| handing_over(id, pause, guard)));
        assert!(streams.spawn(id, true, move |pause, guard| handing_over(id, pause, guard)));
        let (handed, paused) = streams.pause_all(&conns).await;
        assert_eq!(handed.len(), 2);
        let _replaced = std::mem::ManuallyDrop::new(paused);
        shutdown.cancel();
    }

    /// An admin request carries the `stats` rows exactly when its statement may read them, in
    /// every form the query handler takes a statement: a statement that reads no `stats` carries
    /// none of a store that outgrew a message, and one that reads them, however encoded, carries
    /// them all. A route other than `/admin/query` may be a deployment's handler and carries both
    /// tables whole.
    #[test]
    fn an_admin_request_carries_the_tables_its_statement_reads() {
        // Every byte percent-encoded, as a client may encode any of them.
        let encode =
            |sql: &str| -> String { sql.bytes().map(|byte| format!("%{byte:02X}")).collect() };
        let get = |sql: &str| {
            format!(
                "GET /admin/query?q={} HTTP/1.1\r\nhost: admin\r\n\r\n",
                encode(sql)
            )
            .into_bytes()
        };
        let post = |content_type: &str, body: &str| {
            format!(
                "POST /admin/query HTTP/1.1\r\nhost: admin\r\nContent-Type: {content_type}\r\n\
                 content-length: {}\r\n\r\n{body}",
                body.len()
            )
            .into_bytes()
        };
        let reads_stats = |input: Vec<u8>| admin_reads(&input).stats;

        let select_one = admin_reads(&get("SELECT 1"));
        assert!(!select_one.stats);
        assert!(matches!(select_one.events, AdminEventFetch::Skip));
        let revisions = admin_reads(&get("SELECT * FROM events WHERE kind = 'revision'"));
        assert!(!revisions.stats);
        assert!(matches!(revisions.events, AdminEventFetch::Kinds(kinds) if kinds == ["revision"]));

        let totals = "SELECT name, sum(value) AS total FROM stats GROUP BY name";
        assert!(reads_stats(get(totals)));
        assert!(reads_stats(get(&totals.to_uppercase())));
        assert!(reads_stats(post(
            "application/x-www-form-urlencoded",
            &format!("q={}", encode(totals))
        )));
        assert!(reads_stats(post(
            "application/json",
            &serde_json::json!({ "q": totals }).to_string()
        )));
        assert!(reads_stats(post("text/plain", totals)));
        // A raw statement is its body whole, a `q=` within it included.
        assert!(reads_stats(post(
            "text/plain",
            "SELECT * FROM stats WHERE name = 'a&q=1'"
        )));

        let other = admin_reads(b"GET /admin/status HTTP/1.1\r\nhost: admin\r\n\r\n");
        assert!(other.stats);
        assert!(matches!(other.events, AdminEventFetch::All));
    }
}
