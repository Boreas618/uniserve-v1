//! The node server: supervises engine processes, binds client & command sockets through
//! [`ConnectionManager`] (`specs/core.md` C6), and converges deployment policy revisions.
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
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use super::handoff::{self, AcknowledgementHandoff, Change, ExecContext, Resumed, StreamHandoff};
use super::status::{self, NodeState};
use crate::config::{AdminConfig, Config, ServerConfig, Stated};
use crate::connections::ConnectionManager;
use crate::connections::command::{self, CommandService};
use crate::connections::listener::{Listener, ListenerHandoff};
use crate::connections::ready::{Ready, create_instance};
use crate::leader::{DeploymentSpans, Leader};
use crate::observation::Kind;
use crate::observation::format;
use crate::observation::record::Recorder;
use crate::package::Package;
use crate::package::revision::{KEPT, Record, Revisions, Status};
use crate::package::trace::Trace;
use crate::supervision::{Daemon, Starting};
use crate::updates::change::Convergence;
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
}

/// Registry of in-flight compute response tasks that can pause at a clean event boundary and
/// serialize their state across an in-place daemon `exec`.
#[derive(Default)]
pub(crate) struct ActiveStreams {
    entries: Mutex<
        BTreeMap<
            uniserve_core::connections::ConnId,
            tokio::sync::oneshot::Sender<tokio::sync::oneshot::Sender<Option<StreamHandoff>>>,
        >,
    >,
}

impl ActiveStreams {
    fn register(
        self: &Arc<Self>,
        conn_id: uniserve_core::connections::ConnId,
    ) -> (
        tokio::sync::oneshot::Receiver<tokio::sync::oneshot::Sender<Option<StreamHandoff>>>,
        ActiveStreamGuard,
    ) {
        let (tx, rx) = tokio::sync::oneshot::channel();
        service::lock(&self.entries).insert(conn_id, tx);
        (
            rx,
            ActiveStreamGuard {
                streams: Arc::clone(self),
                conn_id,
            },
        )
    }

    /// Signals every active compute task to pause at its next clean event boundary, detach its
    /// engine stream without cancelling it, and return its serializable [`StreamHandoff`].
    pub(crate) async fn pause_all(&self) -> Vec<StreamHandoff> {
        let pending: Vec<_> = {
            let mut entries = service::lock(&self.entries);
            std::mem::take(&mut *entries).into_values().collect()
        };
        let mut replies = Vec::with_capacity(pending.len());
        for trigger in pending {
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            if trigger.send(reply_tx).is_ok() {
                replies.push(reply_rx);
            }
        }
        let mut handed = Vec::new();
        for reply_rx in replies {
            if let Ok(Ok(Some(stream))) =
                tokio::time::timeout(Duration::from_secs(5), reply_rx).await
            {
                handed.push(stream);
            }
        }
        handed
    }
}

struct ActiveStreamGuard {
    streams: Arc<ActiveStreams>,
    conn_id: uniserve_core::connections::ConnId,
}

impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        service::lock(&self.streams.entries).remove(&self.conn_id);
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
    pub(crate) change: Option<Change>,
    pub(crate) refused: Option<String>,
    pub(crate) commanded: Option<OwnedFd>,
    pub(crate) previous: Option<OwnedFd>,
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

struct Submission {
    held: CancellationToken,
    image: Option<PathBuf>,
    connection: Option<OwnedFd>,
    executed: bool,
}

impl Submission {
    fn other_image(&self) -> Option<&PathBuf> {
        let image = self.image.as_ref()?;
        let digest = match crate::package::image_digest(image) {
            Ok(digest) => digest,
            Err(error) => {
                warn!("reading the command's executable failed: {error:#}");
                return None;
            }
        };
        (digest != crate::package::own_image()).then_some(image)
    }
}

/// Runs this node of `deployment`, whose package `package` is, until `shutdown` is cancelled.
pub async fn serve(
    package: Package,
    deployment: String,
    ready: Option<service::ReadyFd>,
    shutdown: CancellationToken,
) -> Result<()> {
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

    let max_buffer_bytes = package
        .config
        .server_config
        .max_request_body
        .saturating_add(package.config.server_config.max_request_head);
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
        change,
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
        change,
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
    allow(dead_code, reason = "test helper binding the admin socket in the instance dir")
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
        admin
            .hand_over()
            .context("duplicating the admin socket")?,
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
    let deadline = tokio::time::Instant::now() + node.server.shutdown_timeout;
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
                timeout = ?node.server.shutdown_timeout,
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
                timeout = ?node.server.shutdown_timeout,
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

    async fn submit_package(
        &self,
        address: String,
        image: PathBuf,
        held: CancellationToken,
        connection: Option<OwnedFd>,
    ) -> Result<Record, String> {
        let package = tokio::task::spawn_blocking(move || {
            let package = Package::read(&address)?;
            crate::package::copy::keep(&package)
                .context("keeping the source of the package's module")?;
            anyhow::Ok(package)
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
        let submission = Submission {
            held,
            image: Some(image),
            connection,
            executed: false,
        };
        Box::pin(self.apply(package, OPERATOR, None, true, Some(&submission)))
            .await
            .map_err(|refused| refused.message)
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
            return match Box::pin(self.bring(serving, record.revision, join)).await? {
                Some(brought) => self.serve(brought, None).await,
                None => Ok(()),
            };
        }

        let previous = stored.as_ref().map(|(previous, _)| previous);
        let changes =
            proto::reload::changes(previous.map(|previous| &previous.config), &package.config);
        let number = self
            .revisions
            .begin(&package, START, previous, &changes, false)?;
        info!(
            revision = number,
            "the deployment starts with a new revision"
        );
        match Box::pin(self.bring(&package, number, join)).await {
            Ok(Some(brought)) => {
                self.revisions
                    .converged(number, began.elapsed().as_secs_f64(), KEPT)?;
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
                match Box::pin(self.bring(&serving, record.revision, None)).await? {
                    Some(brought) => self.serve(brought, None).await,
                    None => Ok(()),
                }
            }
        }
    }

    async fn bring(
        &self,
        package: &Package,
        revision: u64,
        join: Option<(::service::Listener, ::service::Endpoint)>,
    ) -> Result<Option<Deployment>> {
        let config = package.config.clone();
        let stated = package.stated.clone();
        let name = crate::config::served_model_name(&config).to_owned();
        self.set(Serving::Starting);
        status::node(&self.recorder, NodeState::Starting, &name, None);
        let brought = Box::pin(self.bring_up(config, stated, revision, join)).await;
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
            change: None,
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
            change,
            refused,
            commanded,
            previous,
        } = brought;
        if let Some(trace) = self.trace(&config) {
            leader.trace_updates(trace);
        }
        let name = leader.served_model_name().to_string();
        let daemon = Arc::new(Mutex::new(daemon));
        status::watch(&leader, self.recorder.clone(), &token);
        leader.spawn_room_maker(&token);
        self.recorder
            .store()
            .read_spans(Some(Arc::new(DeploymentSpans(Arc::downgrade(&leader)))));
        self.set(Serving::Deployment(Arc::new(LiveDeployment {
            leader: Arc::clone(&leader),
            daemon: Arc::clone(&daemon),
            stated,
        })));
        // Bridge daemon OS sockets (`ConnectionManager`) to the serving engine's wasm `HandlerHost`
        // over `EngineOp::HandleBytes` + `Leader::submit_routed` + `EngineOp::FormatEvents` so the
        // daemon never parses HTTP or executes package code while preserving live streaming,
        // multi-replica routing, prefill/decode handoff, and transparent epoch migration.
        self.connections.set_max_buffer_bytes(
            config
                .server_config
                .max_request_body
                .saturating_add(config.server_config.max_request_head),
        );
        let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let installed_bridge = !self.connections.has_consumer();
        if installed_bridge {
            let bridge_leader = Arc::clone(&leader);
            let bridge_recorder = self.recorder.clone();
            let bridge_connections = Arc::downgrade(&self.connections);
            let bridge_streams = Arc::clone(&self.active_streams);
            let bridge_in_flight = Arc::clone(&in_flight);
            let handle = tokio::runtime::Handle::current();
            self.connections.set_consumer(Some(Arc::new(move |conn_id, _gen, bytes| {
                let Some(client) = bridge_leader
                    .any_client()
                    .filter(|candidate| candidate.is_serving())
                else {
                    return crate::connections::ByteDecision::NeedMore;
                };
                let is_admin = bridge_connections
                    .upgrade()
                    .and_then(|conns| conns.listener_of(conn_id))
                    == Some(crate::connections::ADMIN_LISTENER);
                let server_cfg = bridge_leader.serving_config().server_config;
                if let Some(conns) = bridge_connections.upgrade() {
                    conns.set_max_buffer_bytes(
                        server_cfg
                            .max_request_body
                            .saturating_add(server_cfg.max_request_head),
                    );
                }
                let mut models = vec![bridge_leader.served_model_name().to_string()];
                models.extend(bridge_leader.adapter_names());
                let capabilities = serde_json::to_vec(&serde_json::json!({
                    "models": &models,
                }))
                .unwrap_or_default();
                let needs_stats = is_admin
                    || bytes.starts_with(b"GET /metrics ")
                    || bytes.starts_with(b"GET /metrics?");
                let stats_json = if needs_stats {
                    bridge_recorder.store().stats_snapshot_json(&[])
                } else {
                    Vec::new()
                };
                let slots = bridge_leader.routing_slots();
                let input = bytes.to_vec();
                let wire_slots = slots.clone();
                let bridge_store = bridge_recorder.store().clone();
                let api_key = server_cfg.api_key.clone();
                let max_request_body = u64::try_from(server_cfg.max_request_body).unwrap_or(u64::MAX);
                let max_request_head = u64::try_from(server_cfg.max_request_head).unwrap_or(u64::MAX);
                let accept_timeout = (!is_admin).then_some(server_cfg.request_timeout).flatten();
                let run_handle_bytes = |target: Arc<crate::engine::client::EngineClient>| {
                    let input = input.clone();
                    let models = models.clone();
                    let capabilities = capabilities.clone();
                    let stats_json = stats_json.clone();
                    let wire_slots = wire_slots.clone();
                    let api_key = api_key.clone();
                    let bridge_store = bridge_store.clone();
                    tokio::task::block_in_place(|| {
                        handle.block_on(async {
                            let work = async {
                                // Only connections accepted on the admin Unix socket collect events and
                                // distributed spans so public client traffic pays zero RPC/serialization
                                // overhead and never receives cluster events.
                                let events_json = if is_admin {
                                    bridge_store
                                        .events_with_spans_snapshot_json(&[], 0, 65_536)
                                        .await
                                } else {
                                    Vec::new()
                                };
                                target
                                    .operate(crate::engine::client::EngineOp::HandleBytes {
                                        connection: conn_id,
                                        input,
                                        models,
                                        capabilities,
                                        stats_json,
                                        events_json,
                                        slots: wire_slots,
                                        is_admin,
                                        api_key,
                                        max_request_body,
                                        max_request_head,
                                    })
                                    .await
                            };
                            match accept_timeout {
                                Some(timeout) => match tokio::time::timeout(timeout, work).await {
                                    Ok(res) => Ok(res),
                                    Err(_) => Err(()),
                                },
                                None => Ok(work.await),
                            }
                        })
                    })
                };
                let mut active_client = client;
                let mut reply = run_handle_bytes(Arc::clone(&active_client));
                // If the engine died or was switched out mid-call and a different serving engine
                // is already live (e.g., trial rollback or standby promotion already completed),
                // retry immediately on the new engine so we never miss a `status_changes` wakeup.
                if let Ok(Err(_)) = &reply
                    && let Some(replacement) = bridge_leader
                        .any_client()
                        .filter(|c| c.is_serving() && !Arc::ptr_eq(c, &active_client))
                {
                    active_client = replacement;
                    reply = run_handle_bytes(Arc::clone(&active_client));
                }
                let client = active_client;
                let reply = match reply {
                    Ok(res) => res,
                    Err(()) => {
                        warn!(conn_id, "HandleBytes timed out before response head");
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
                        need_more: true, ..
                    }) => crate::connections::ByteDecision::NeedMore,
                    Ok(crate::engine::client::EngineReply::HandledBytes {
                        need_more: false,
                        consumed: 0,
                        response,
                        close_after: true,
                        compute: None,
                    }) => crate::connections::ByteDecision::Close { response },
                    Ok(crate::engine::client::EngineReply::HandledBytes {
                        need_more: false,
                        consumed,
                        response,
                        close_after,
                        compute: None,
                    }) => crate::connections::ByteDecision::Commit {
                        consumed,
                        response,
                        close_after,
                    },
                    Ok(crate::engine::client::EngineReply::HandledBytes {
                        need_more: false,
                        consumed,
                        response,
                        compute: Some(task),
                        ..
                    }) => {
                        let permit = if let Some(limit) = server_cfg.max_concurrent_requests {
                            let max_inflight =
                                usize::try_from(limit.get()).unwrap_or(usize::MAX);
                            match try_acquire_in_flight(&bridge_in_flight, max_inflight) {
                                Some(guard) => Some(guard),
                                None => {
                                    let retry_secs = server_cfg.retry_after.as_secs().max(1);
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
                                }
                            }
                        } else {
                            None
                        };
                        let prefill_target = task
                            .prefill_slot
                            .and_then(|idx| slots.get(idx as usize))
                            .map(|slot| (slot.replica, slot.scheduler));
                        let decode_target = task
                            .decode_slot
                            .and_then(|idx| slots.get(idx as usize))
                            .map(|slot| (slot.replica, slot.scheduler));
                        if let Some(conns) = bridge_connections.upgrade() {
                            let task_leader = Arc::clone(&bridge_leader);
                            let task_recorder = bridge_recorder.clone();
                            let task_streams = Arc::clone(&bridge_streams);
                            handle.spawn(drive_compute_request(
                                conn_id,
                                task_leader,
                                task_recorder,
                                conns,
                                task_streams,
                                task,
                                prefill_target,
                                decode_target,
                                permit,
                                server_cfg.request_timeout,
                            ));
                        }
                        crate::connections::ByteDecision::Stream {
                            consumed,
                            initial: response,
                        }
                    }
                    Ok(other) => {
                        warn!(?other, conn_id, "unexpected engine reply to HandleBytes");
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
                        // Distinguish transient engine death or epoch switch (keep unread bytes
                        // buffered for seamless replay after `restart_engine()`) from a fault on a
                        // still-serving engine (reply 500 + close).
                        let engine_lost = !client.is_serving()
                            || !bridge_leader
                                .any_client()
                                .filter(|current| current.is_serving())
                                .is_some_and(|current| Arc::ptr_eq(&current, &client));
                        if engine_lost {
                            crate::connections::ByteDecision::NeedMore
                        } else {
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
            })));
            self.connections.restart_engine();
        }
        for stream in streams {
            let task_leader = Arc::clone(&leader);
            let task_recorder = self.recorder.clone();
            let task_conns = Arc::clone(&self.connections);
            let task_streams = Arc::clone(&self.active_streams);
            let request_timeout = config.server_config.request_timeout;
            tokio::spawn(resume_compute_request(
                stream,
                task_leader,
                task_recorder,
                task_conns,
                task_streams,
                request_timeout,
            ));
        }
        // Wake buffered connections whenever a replica recovers from an engine crash or switches
        // to a newly serving engine client, and mark engine loss when no replica serves.
        let recovery_watcher = {
            let mut changes = leader.status_changes();
            let weak_leader = Arc::downgrade(&leader);
            let weak_connections = Arc::downgrade(&self.connections);
            let token = token.clone();
            let serving_clients = |l: &Leader| -> Vec<std::sync::Weak<crate::engine::client::EngineClient>> {
                l.replicas()
                    .into_iter()
                    .filter_map(|replica| replica.client())
                    .filter(|client| client.is_serving())
                    .map(|client| Arc::downgrade(&client))
                    .collect()
            };
            let mut previous = serving_clients(&leader);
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
                    let current = serving_clients(&leader);
                    let had_serving = !previous.is_empty();
                    let has_new_serving = current
                        .iter()
                        .any(|candidate| !previous.iter().any(|old| old.ptr_eq(candidate)));
                    if current.is_empty() && had_serving {
                        connections.lose_engine();
                    } else if has_new_serving {
                        connections.restart_engine();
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
        if let Some(change) = change {
            let node = Arc::clone(&self);
            tokio::spawn(async move {
                Box::pin(node.resume(change, refused, commanded, previous)).await;
            });
        }

        token.cancelled().await;
        printer.abort();
        recovery_watcher.abort();
        if let Some(line) = self.probe_line_inner(served.elapsed()) {
            info!("probes over the run: {line}");
        }
        self.set(Serving::Stopping);
        self.connections.lose_engine();
        if installed_bridge {
            self.connections.set_consumer(None);
        }
        status::node(&self.recorder, NodeState::Stopping, &name, None);
        let drained =
            tokio::time::timeout(config.server_config.shutdown_timeout, leader.drained()).await;
        if drained.is_err() {
            warn!(
                deployment = name,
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

    async fn apply(
        &self,
        package: Package,
        submitter: &str,
        expected: Option<u64>,
        force: bool,
        submission: Option<&Submission>,
    ) -> Result<Record, ChangeError> {
        let _turn = self.applying.lock().await;
        let live = self
            .live()
            .ok_or_else(|| ChangeError::new("the deployment does not serve: no change applies until it does"))?;
        let current = self.revisions.current().map_err(ChangeError::state)?;
        if expected.is_some_and(|expected| Some(expected) != current) {
            return Err(ChangeError::new(format!(
                "the deployment changed since revision {}: read it again",
                expected.unwrap_or_default()
            )));
        }
        let stored = current
            .map(|number| self.revisions.load(number))
            .transpose()
            .map_err(ChangeError::state)?;
        let image = submission.and_then(Submission::other_image).cloned();
        if let Some((serving, record)) = &stored
            && crate::package::same(serving, &package)
            && image.is_none()
            && !live.leader.runs_other_build()
        {
            return Ok(record.clone());
        }
        let previous = stored.as_ref().map(|(previous, _)| previous);
        let changes =
            proto::reload::changes(previous.map(|previous| &previous.config), &package.config);
        let number = self
            .revisions
            .begin(&package, submitter, previous, &changes, image.is_some())
            .map_err(ChangeError::state)?;
        Box::pin(self.converge(&live, number, package, force, submission, image)).await
    }

    async fn converge(
        &self,
        live: &LiveDeployment,
        number: u64,
        package: Package,
        force: bool,
        submission: Option<&Submission>,
        image: Option<PathBuf>,
    ) -> Result<Record, ChangeError> {
        let began = Instant::now();
        let id = number;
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
            Ok(()) if image.is_some() || storage_execs => {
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
            Ok(Convergence::Unchanged) => Ok(()),
            Ok(Convergence::InPlace) => match &held {
                Some(held) => Box::pin(self.hold(live, &package, number, held)).await,
                None => Ok(()),
            },
            Ok(Convergence::Update(_)) => loop {
                phases.borrow_and_update();
                match leader.update_phase(id) {
                    Some(Phase::Committed) => break Ok(()),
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
                let image =
                    image.unwrap_or_else(|| PathBuf::from(crate::supervision::RUNNING_IMAGE));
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
                                    Some(Change {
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
            Err(error) => Err(ChangeError::new(format!("{:#}", anyhow::Error::from(error)))),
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
        let recorded = match &ended {
            Ok(()) => self.revisions.converged(number, seconds, KEPT),
            Err(refused) => {
                self.revisions
                    .ended(number, Status::RolledBack, refused.message.clone(), seconds)
            }
        };
        recorded.map_err(ChangeError::state)?;
        match &ended {
            Ok(()) => {
                self.recorder.serve(number, leader.replicas().len());
                self.observe_revision(number);
            }
            Err(_) => self.observe_revision(number),
        }
        ended?;
        self.revisions.record(number).map_err(ChangeError::state)
    }

    async fn hold(
        &self,
        live: &LiveDeployment,
        package: &Package,
        number: u64,
        held: &CancellationToken,
    ) -> Result<(), ChangeError> {
        let trial = package.config.update_config.trial;
        tokio::select! {
            () = tokio::time::sleep(trial) => return Ok(()),
            () = held.cancelled() => {}
        }
        let current = self.revisions.current().map_err(ChangeError::state)?;
        if let Some(current) = current {
            let (serving, _) = self.revisions.load(current).map_err(ChangeError::state)?;
            let restored = Box::pin(live.leader.apply(
                serving.config,
                serving.stated,
                true,
                number,
                current,
            ))
            .await;
            if let Err(error) = restored {
                warn!(
                    revision = current,
                    "setting the current revision's options back failed: {:#}",
                    anyhow::Error::from(error)
                );
            }
        }
        Err(ChangeError::new(INTERRUPTED))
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
        previous: Option<OwnedFd>,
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
        let (true, Some(previous)) = (rolled_back, previous) else {
            return;
        };
        let current = self
            .revisions
            .current()
            .and_then(|current| current.context("the deployment has no current revision"))
            .and_then(|current| self.revisions.load(current));
        let (Some(live), Ok((current, _))) = (self.live(), current) else {
            warn!("the previous image cannot be executed again: the deployment does not serve");
            return;
        };
        info!(
            revision = number,
            "the change rolled back: the daemon executes its previous image again"
        );
        let executed = match self.exec_context(&live) {
            Ok(ctx) => {
                Box::pin(handoff::exec(
                    ctx,
                    Some(current.config),
                    None,
                    previous,
                    None,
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
        let began = Instant::now();
        live.leader.replicas()[0].start_standby();
        let (stored, _) = self.revisions.load(number).map_err(ChangeError::state)?;
        let held = command.map_or_else(CancellationToken::new, command::Connection::held);
        let submission = Submission {
            held: held.clone(),
            image: None,
            connection: None,
            executed: true,
        };
        let trial = stored.config.update_config.trial;
        let converged =
            Box::pin(self.converge(&live, number, stored, force, Some(&submission), None)).await;
        let record = converged?;
        if live.leader.update_phase(number).is_none() {
            tokio::select! {
                () = tokio::time::sleep(trial) => {}
                () = held.cancelled() => {
                    let seconds = began.elapsed().as_secs_f64();
                    self.revisions
                        .ended(number, Status::RolledBack, INTERRUPTED.to_owned(), seconds)
                        .map_err(ChangeError::state)?;
                    self.observe_revision(number);
                    return Err(ChangeError::new(INTERRUPTED));
                }
            }
        }
        Ok(record)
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
    stop_matched: bool,
    ack_tokens: Option<u32>,
    finished: bool,
    failed: bool,
    live: bool,
}

async fn send_format(
    leader: &Arc<Leader>,
    recorder: &Recorder,
    conns: &Arc<ConnectionManager>,
    conn_id: uniserve_core::connections::ConnId,
    session: Vec<u8>,
    events: Vec<proto::request::wire::TimedEvent>,
) -> Option<FormatResult> {
    // Retry across transient engine deaths (such as trial rollback or standby promotion/relaunch)
    // by awaiting a live serving client via `leader.wait_client()`.
    let mut attempt = 0u32;
    let reply = loop {
        let client = match leader.wait_client().await {
            Ok(client) => client,
            Err(error) => {
                warn!(conn_id, %error, "no serving engine available for FormatEvents");
                return None;
            }
        };
        match client
            .operate(crate::engine::client::EngineOp::FormatEvents {
                session: session.clone(),
                events: events.clone(),
            })
            .await
        {
            Ok(crate::engine::client::EngineReply::FormattedEvents {
                session,
                response,
                stop_matched,
                ack_tokens,
                finished,
                failed,
                samples,
            }) => {
                break (
                    session,
                    response,
                    stop_matched,
                    ack_tokens,
                    finished,
                    failed,
                    samples,
                );
            }
            Err(error) if attempt < 8 && (!client.is_serving() || leader.any_client().is_none_or(|c| !Arc::ptr_eq(&c, &client))) => {
                warn!(conn_id, attempt, %error, "FormatEvents hit replaced/ended engine; waiting for live engine");
                attempt += 1;
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            Err(error) => {
                warn!(conn_id, %error, "FormatEvents failed on serving engine");
                return None;
            }
            Ok(other) => {
                warn!(conn_id, ?other, "unexpected engine reply to FormatEvents");
                return None;
            }
        }
    };
    let (next_session, response, stop_matched, ack_tokens, finished, failed, samples) = reply;
    if !samples.is_empty() {
        recorder.samples(
            &crate::observation::Labels::new(),
            recorder.revision(),
            &samples,
        );
    }
    let live = if response.is_empty() {
        conns.is_live(conn_id)
    } else {
        conns.send_response_current(conn_id, response)
    };
    Some(FormatResult {
        session: next_session,
        stop_matched,
        ack_tokens,
        finished,
        failed,
        live,
    })
}

struct InFlightGuard(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

fn try_acquire_in_flight(
    counter: &Arc<std::sync::atomic::AtomicUsize>,
    limit: usize,
) -> Option<InFlightGuard> {
    let mut current = counter.load(std::sync::atomic::Ordering::Acquire);
    loop {
        if current >= limit {
            return None;
        }
        match counter.compare_exchange_weak(
            current,
            current + 1,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        ) {
            Ok(_) => return Some(InFlightGuard(Arc::clone(counter))),
            Err(observed) => current = observed,
        }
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

/// Executes one lowered compute request through `Leader::submit_routed` (preserving multi-replica
/// routing, prefill/decode KV handoff, and mid-stream epoch migration) and streams formatted wire
/// chunks back to `conn_id` via `EngineOp::FormatEvents`.
#[expect(
    clippy::too_many_arguments,
    reason = "carries connection, leader, recorder, streams registry, task, routing targets, concurrency permit, and timeout"
)]
async fn drive_compute_request(
    conn_id: uniserve_core::connections::ConnId,
    leader: Arc<Leader>,
    recorder: Recorder,
    conns: Arc<ConnectionManager>,
    active_streams: Arc<ActiveStreams>,
    task: proto::request::wire::ComputeTask,
    prefill_target: Option<(u32, u32)>,
    decode_target: Option<(u32, u32)>,
    _permit: Option<InFlightGuard>,
    request_timeout: Option<Duration>,
) {
    use std::sync::atomic::Ordering;
    use proto::request::{Event, RejectionKind, Request as EngineRequest, RequestId, wire};

    let (pause_rx, _guard) = active_streams.register(conn_id);
    // Per `ServerConfig::request_timeout`, timeout bounds time until response head is sent;
    // streamed requests have already sent their HTTP response head during `HandleBytes`.
    let head_deadline = (!task.streamed)
        .then_some(request_timeout)
        .flatten()
        .map(|timeout| tokio::time::Instant::now() + timeout);
    let send_timeout_504 = |conns: &ConnectionManager| {
        let response = http_error_response(
            504,
            "Gateway Timeout",
            "request_timeout",
            "Request timed out before response head was sent",
            None,
            true,
        );
        conns.send_response(conn_id, conns.engine_generation(), response);
        conns.close_connection(conn_id);
        crate::observation::record::REQUESTS
            .ended
            .fetch_add(1, Ordering::Relaxed);
        crate::observation::record::REQUESTS
            .failed
            .fetch_add(1, Ordering::Relaxed);
    };

    let session = task.session;
    let wire_request: wire::Request = match prost::Message::decode(&task.request[..]) {
        Ok(req) => req,
        Err(error) => {
            warn!(%error, "decoding ComputeTask wire request failed");
            return;
        }
    };
    let request = match EngineRequest::from_wire(wire_request) {
        Ok(request) => request,
        Err(error) => {
            let (ev, _) = Event::Rejected {
                kind: RejectionKind::Invalid,
                message: error.to_string(),
            }
            .to_wire(RequestId(0));
            let _ = send_format(
                &leader,
                &recorder,
                &conns,
                conn_id,
                session,
                vec![wire::TimedEvent {
                    at_ns: now_unix_ns(),
                    event: Some(ev),
                }],
            )
            .await;
            crate::observation::record::REQUESTS
                .ended
                .fetch_add(1, Ordering::Relaxed);
            crate::observation::record::REQUESTS
                .failed
                .fetch_add(1, Ordering::Relaxed);
            return;
        }
    };

    let submitted = match head_deadline {
        Some(deadline) => match tokio::time::timeout_at(
            deadline,
            leader.submit_routed(request, prefill_target, decode_target),
        )
        .await
        {
            Ok(result) => result,
            Err(_) => {
                send_timeout_504(&conns);
                return;
            }
        },
        None => leader
            .submit_routed(request, prefill_target, decode_target)
            .await,
    };
    let events = match submitted {
        Ok((events, _served)) => events,
        Err(error) => {
            let (ev, _) = Event::Rejected {
                kind: RejectionKind::Overloaded,
                message: error.to_string(),
            }
            .to_wire(RequestId(0));
            let _ = send_format(
                &leader,
                &recorder,
                &conns,
                conn_id,
                session,
                vec![wire::TimedEvent {
                    at_ns: now_unix_ns(),
                    event: Some(ev),
                }],
            )
            .await;
            crate::observation::record::REQUESTS
                .ended
                .fetch_add(1, Ordering::Relaxed);
            crate::observation::record::REQUESTS
                .failed
                .fetch_add(1, Ordering::Relaxed);
            return;
        }
    };

    let replica = prefill_target.map_or(0, |(r, _)| r as usize);
    run_compute_loop(
        conn_id,
        replica,
        leader,
        recorder,
        conns,
        events,
        session,
        task.streamed,
        task.has_stop_strings,
        task.return_logprobs,
        Vec::new(),
        head_deadline,
        pause_rx,
    )
    .await;
}

/// Resumes an in-flight compute response handed across daemon `exec` by taking over the
/// engine's event stream at `stream.consumed` and continuing formatting onto `stream.conn_id`.
async fn resume_compute_request(
    stream: StreamHandoff,
    leader: Arc<Leader>,
    recorder: Recorder,
    conns: Arc<ConnectionManager>,
    active_streams: Arc<ActiveStreams>,
    request_timeout: Option<Duration>,
) {
    use proto::request::{Request as EngineRequest, RequestId, wire};

    let conn_id = stream.conn_id;
    let (pause_rx, _guard) = active_streams.register(conn_id);
    let record = stream.record.as_deref().and_then(|bytes| {
        let wire_req: wire::Request = prost::Message::decode(bytes).ok()?;
        EngineRequest::from_wire(wire_req).ok()
    });
    let ack: Option<proto::handoff::Acknowledgement> = stream.acknowledgement.map(Into::into);
    let events = match leader.take_over(
        stream.replica,
        RequestId(stream.engine_request),
        stream.consumed,
        ack.as_ref(),
        record,
    ) {
        Ok(events) => events,
        Err(error) => {
            warn!(
                conn_id,
                engine_request = stream.engine_request,
                %error,
                "taking over in-flight compute stream after exec failed"
            );
            conns.close_connection(conn_id);
            return;
        }
    };
    let buffered: Vec<wire::TimedEvent> = stream
        .buffered_events
        .iter()
        .filter_map(|bytes| prost::Message::decode(&bytes[..]).ok())
        .collect();
    let head_deadline = (!stream.streamed)
        .then_some(request_timeout)
        .flatten()
        .map(|timeout| tokio::time::Instant::now() + timeout);

    run_compute_loop(
        conn_id,
        stream.replica,
        leader,
        recorder,
        conns,
        events,
        stream.session,
        stream.streamed,
        stream.has_stop_strings,
        stream.return_logprobs,
        buffered,
        head_deadline,
        pause_rx,
    )
    .await;
}

#[expect(
    clippy::too_many_arguments,
    reason = "drives both fresh and resumed compute event loops with exec-pause handoff support"
)]
async fn run_compute_loop(
    conn_id: uniserve_core::connections::ConnId,
    replica: usize,
    leader: Arc<Leader>,
    recorder: Recorder,
    conns: Arc<ConnectionManager>,
    mut events: crate::leader::migration::RequestEvents,
    mut session: Vec<u8>,
    streamed: bool,
    has_stop_strings: bool,
    return_logprobs: bool,
    mut buffered: Vec<proto::request::wire::TimedEvent>,
    head_deadline: Option<tokio::time::Instant>,
    mut pause_rx: tokio::sync::oneshot::Receiver<
        tokio::sync::oneshot::Sender<Option<StreamHandoff>>,
    >,
) {
    use std::sync::atomic::Ordering;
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
        conns.send_response(conn_id, conns.engine_generation(), response);
        conns.close_connection(conn_id);
        crate::observation::record::REQUESTS
            .ended
            .fetch_add(1, Ordering::Relaxed);
        crate::observation::record::REQUESTS
            .failed
            .fetch_add(1, Ordering::Relaxed);
    };
    let build_handoff = |events: &mut crate::leader::migration::RequestEvents,
                         session: Vec<u8>,
                         pending: Vec<wire::TimedEvent>|
     -> Option<StreamHandoff> {
        let engine_request = events.engine_request_id()?;
        let (consumed, _) = events.progress();
        let acknowledgement = events.acknowledgement().map(AcknowledgementHandoff::from);
        let record = events.record();
        events.hand_over();
        let buffered_events = pending
            .iter()
            .map(prost::Message::encode_to_vec)
            .collect();
        Some(StreamHandoff {
            conn_id,
            replica,
            engine_request: engine_request.0,
            consumed,
            acknowledgement,
            record,
            session,
            streamed,
            has_stop_strings,
            return_logprobs,
            buffered_events,
        })
    };

    let incremental = streamed || has_stop_strings;
    if incremental {
        let mut lookahead: Option<(u64, Event)> = buffered.drain(..).next().and_then(|timed| {
            let (_, ev) = timed.event.and_then(|ev| Event::from_wire(ev, None).ok())?;
            Some((timed.at_ns, ev))
        });
        loop {
            if !conns.is_live(conn_id) {
                events.cancel();
                return;
            }
            // Check whether a daemon `exec` requested a clean boundary before pulling more events.
            if let Ok(reply_tx) = pause_rx.try_recv() {
                let pending = lookahead
                    .take()
                    .map(|(at_ns, ev)| wire::TimedEvent {
                        at_ns,
                        event: Some(ev.to_wire(RequestId(0)).0),
                    })
                    .into_iter()
                    .collect();
                let _ = reply_tx.send(build_handoff(&mut events, session, pending));
                return;
            }
            let (at_ns, ev) = match lookahead.take() {
                Some(pair) => pair,
                None => {
                    let next = match head_deadline {
                        Some(deadline) => {
                            tokio::select! {
                                biased;
                                Ok(reply_tx) = &mut pause_rx => {
                                    let _ = reply_tx.send(build_handoff(&mut events, session, Vec::new()));
                                    return;
                                }
                                timed = tokio::time::timeout_at(deadline, events.recv()) => match timed {
                                    Ok(ev) => ev,
                                    Err(_) => {
                                        events.cancel();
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
                                    let _ = reply_tx.send(build_handoff(&mut events, session, Vec::new()));
                                    return;
                                }
                                ev = events.recv() => ev,
                            }
                        }
                    };
                    match next {
                        Some(ev) => (now_unix_ns(), ev),
                        None => return,
                    }
                }
            };
            let mut batch = vec![(at_ns, ev)];
            // Pair each `TextToken` with its immediately following `TokenLogprobs` so streamed
            // OpenAI chunks include both `delta` and `logprobs` in one SSE event.
            if return_logprobs
                && let Event::TextToken { id, .. } = batch[0].1
                && let Some(next_ev) = events.recv().await
            {
                let next_ns = now_unix_ns();
                if matches!(&next_ev, Event::TokenLogprobs { id: lid, .. } if *lid == id) {
                    batch.push((next_ns, next_ev));
                } else {
                    lookahead = Some((next_ns, next_ev));
                }
            }
            let wire_events: Vec<wire::TimedEvent> = batch
                .into_iter()
                .map(|(at_ns, ev)| wire::TimedEvent {
                    at_ns,
                    event: Some(ev.to_wire(RequestId(0)).0),
                })
                .collect();
            let Some(formatted) = send_format(
                &leader,
                &recorder,
                &conns,
                conn_id,
                session,
                wire_events,
            )
            .await
            else {
                events.cancel();
                conns.close_connection(conn_id);
                return;
            };
            session = formatted.session;
            if formatted.stop_matched {
                events.stop_at_consumed_prefix();
            } else if formatted.ack_tokens.is_some() && has_stop_strings {
                events.acknowledge_consumed_prefix();
            }
            if formatted.finished {
                crate::observation::record::REQUESTS
                    .ended
                    .fetch_add(1, Ordering::Relaxed);
                if formatted.failed {
                    crate::observation::record::REQUESTS
                        .failed
                        .fetch_add(1, Ordering::Relaxed);
                }
                return;
            }
            if !formatted.live {
                events.cancel();
                return;
            }
        }
    } else {
        let mut collected = buffered;
        loop {
            let next = match head_deadline {
                Some(deadline) => {
                    tokio::select! {
                        biased;
                        Ok(reply_tx) = &mut pause_rx => {
                            let _ = reply_tx.send(build_handoff(&mut events, session, collected));
                            return;
                        }
                        timed = tokio::time::timeout_at(deadline, events.recv()) => match timed {
                            Ok(ev) => ev,
                            Err(_) => {
                                events.cancel();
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
                            let _ = reply_tx.send(build_handoff(&mut events, session, collected));
                            return;
                        }
                        ev = events.recv() => ev,
                    }
                }
            };
            let Some(ev) = next else {
                break;
            };
            if !conns.is_live(conn_id) {
                events.cancel();
                return;
            }
            let terminal = ev.is_terminal();
            collected.push(wire::TimedEvent {
                at_ns: now_unix_ns(),
                event: Some(ev.to_wire(RequestId(0)).0),
            });
            if terminal {
                break;
            }
        }
        if collected.is_empty() {
            return;
        }
        if let Some(formatted) =
            send_format(&leader, &recorder, &conns, conn_id, session, collected).await
        {
            crate::observation::record::REQUESTS
                .ended
                .fetch_add(1, Ordering::Relaxed);
            if formatted.failed {
                crate::observation::record::REQUESTS
                    .failed
                    .fetch_add(1, Ordering::Relaxed);
            }
        } else {
            conns.close_connection(conn_id);
        }
    }
}
