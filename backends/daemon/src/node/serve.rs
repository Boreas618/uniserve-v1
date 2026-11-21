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
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use super::choices::{ChoiceHandoff, Choices};
use super::handoff::{self, Change, ExecContext, Next, Resumed, StreamHandoff, Submitted};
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
    status_stop: CancellationToken,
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
        let results = futures::future::join_all(
            replies
                .into_iter()
                .map(|reply_rx| tokio::time::timeout(Duration::from_millis(500), reply_rx)),
        )
        .await;
        results
            .into_iter()
            .filter_map(|outcome| outcome.ok()?.ok()?)
            .collect()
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
        let package = tokio::task::spawn_blocking(move || Package::read_and_keep(&address))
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
        let daemon = Arc::new(Mutex::new(daemon));
        let status_stop = token.child_token();
        status::watch(&leader, self.recorder.clone(), &status_stop);
        leader.spawn_room_maker(&token);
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
        self.connections.set_max_buffer_bytes(
            config
                .server_config
                .max_request_body
                .saturating_add(config.server_config.max_request_head),
        );
        let in_flight = Arc::new(InFlightTracker::default());
        let video_jobs = Arc::new(VideoJobs::new(
            DEFAULT_VIDEO_JOB_RETENTION,
            DEFAULT_VIDEO_JOB_MAX_BYTES,
        ));
        let installed_bridge = !self.connections.has_consumer();
        if installed_bridge {
            let bridge_leader = Arc::clone(&leader);
            let bridge_recorder = self.recorder.clone();
            let bridge_connections = Arc::downgrade(&self.connections);
            let bridge_streams = Arc::clone(&self.active_streams);
            let bridge_in_flight = Arc::clone(&in_flight);
            let bridge_videos = Arc::clone(&video_jobs);
            self.connections
                .set_async_consumer(Some(Arc::new(move |conn_id, _gen, bytes| {
                    let bridge_leader = Arc::clone(&bridge_leader);
                    let bridge_recorder = bridge_recorder.clone();
                    let bridge_connections = std::sync::Weak::clone(&bridge_connections);
                    let bridge_streams = Arc::clone(&bridge_streams);
                    let bridge_in_flight = Arc::clone(&bridge_in_flight);
                    let bridge_videos = Arc::clone(&bridge_videos);
                    Box::pin(async move {
                        let Some(client) = bridge_leader
                            .any_client()
                            .filter(|candidate| candidate.is_alive())
                        else {
                            return crate::connections::ByteDecision::NeedMore;
                        };
                        let conns_opt = bridge_connections.upgrade();
                        let is_admin = conns_opt
                            .as_ref()
                            .and_then(|conns| conns.listener_of(conn_id))
                            == Some(crate::connections::ADMIN_LISTENER);
                        let server_cfg = bridge_leader.server_config();
                        if let Some(conns) = conns_opt.as_ref() {
                            conns.set_max_buffer_bytes(
                                server_cfg
                                    .max_request_body
                                    .saturating_add(server_cfg.max_request_head),
                            );
                        }
                        let target_path = request_path_prefix(&bytes);
                        let is_admin_route = is_admin && target_path.is_some_and(is_admin_target);
                        let is_metrics_route = target_path.is_some_and(is_metrics_target);
                        let needs_events = is_admin_route;
                        let is_video_route =
                            target_path.is_some_and(is_video_or_capabilities_target);
                        let needs_slots = target_path.is_none_or(might_compute_target);

                        struct BridgeOpInputs {
                            slot_coords: Vec<(u32, u32)>,
                            models: Vec<String>,
                            capabilities: Vec<u8>,
                            stats_json: Vec<u8>,
                            slots: Vec<proto::request::wire::ReplicaSlot>,
                            input: Vec<u8>,
                        }
                        let build_op = |input: Vec<u8>,
                                        target: &crate::engine::client::EngineClient|
                         -> BridgeOpInputs {
                            let mut models = vec![bridge_leader.served_model_name().to_string()];
                            models.extend(bridge_leader.adapter_names());
                            let capabilities = if is_video_route {
                                build_video_bridge_capabilities(
                                    &bridge_leader,
                                    target,
                                    &bridge_videos,
                                )
                            } else {
                                Vec::new()
                            };
                            let stats_json = if is_admin_route {
                                bridge_recorder.store().stats_snapshot_json(&[])
                            } else if is_metrics_route {
                                bridge_recorder.store().prometheus_snapshot_json()
                            } else {
                                Vec::new()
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
                                slots,
                                input,
                            }
                        };

                        let max_request_body =
                            u64::try_from(server_cfg.max_request_body).unwrap_or(u64::MAX);
                        let max_request_head =
                            u64::try_from(server_cfg.max_request_head).unwrap_or(u64::MAX);
                        let accept_timeout =
                            (!is_admin).then_some(server_cfg.request_timeout).flatten();

                        let run_once = |target: Arc<crate::engine::client::EngineClient>,
                                        input: Vec<u8>| {
                            let BridgeOpInputs {
                                slot_coords,
                                models,
                                capabilities,
                                stats_json,
                                slots,
                                input,
                            } = build_op(input, &target);
                            let store = bridge_recorder.store().clone();
                            let api_key = server_cfg.api_key.clone();
                            async move {
                                let work = async {
                                    // Only `/admin*` requests accepted on the admin Unix socket gather
                                    // events and distributed spans so public client traffic and
                                    // non-admin probes pay zero RPC/serialization overhead. When a
                                    // `/admin/query` SQL statement only touches `stats` or filters
                                    // non-span event kinds (e.g. `kind = 'revision'`), skip fetching
                                    // distributed spans and unrelated log rows so WASM `sql-query`
                                    // never stalls parsing tens of megabytes of unused rows.
                                    let events_json = if needs_events {
                                        match admin_query_events_filter(&input) {
                                            AdminEventFetch::Skip => Vec::new(),
                                            AdminEventFetch::Kinds(kinds) => {
                                                store
                                                    .events_with_spans_snapshot_json(
                                                        &kinds, 0, 65_536,
                                                    )
                                                    .await
                                            }
                                            AdminEventFetch::All => {
                                                store
                                                    .events_with_spans_snapshot_json(&[], 0, 65_536)
                                                    .await
                                            }
                                        }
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
                                            slots,
                                            is_admin,
                                            api_key,
                                            max_request_body,
                                            max_request_head,
                                        })
                                        .await
                                };
                                let result = match accept_timeout {
                                    Some(timeout) => {
                                        match tokio::time::timeout(timeout, work).await {
                                            Ok(res) => Ok(res),
                                            Err(_) => Err(()),
                                        }
                                    }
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
                                ..
                            }) => crate::connections::ByteDecision::NeedMore,
                            Ok(crate::engine::client::EngineReply::HandledBytes {
                                need_more: false,
                                consumed: 0,
                                response,
                                close_after: true,
                                compute: None,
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
                            }) => {
                                if let Some(payload) = response.strip_prefix(VIDEO_DISPATCH_MAGIC) {
                                    return handle_video_dispatch(
                                        conn_id,
                                        consumed,
                                        payload,
                                        &bridge_leader,
                                        &bridge_videos,
                                        &bridge_in_flight,
                                        conns_opt,
                                        &server_cfg,
                                    );
                                }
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
                                if let Some(conns) = conns_opt {
                                    let commit_seq = conns.commit_seq(conn_id).unwrap_or(0);
                                    let task_leader = Arc::clone(&bridge_leader);
                                    let task_recorder = bridge_recorder.clone();
                                    let task_streams = Arc::clone(&bridge_streams);
                                    tokio::spawn(drive_compute_request(
                                        conn_id,
                                        commit_seq,
                                        task_leader,
                                        task_recorder,
                                        conns,
                                        task_streams,
                                        task,
                                        routes,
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
                })));
            // Drive any already-buffered bytes (for example connections resumed across `exec`)
            // without emitting a redundant `Input::RestartEngine` when the engine is already live.
            self.connections.drive_pending();
        }
        for stream in streams {
            let task_leader = Arc::clone(&leader);
            let task_recorder = self.recorder.clone();
            let task_conns = Arc::clone(&self.connections);
            let task_streams = Arc::clone(&self.active_streams);
            let permit = in_flight.acquire_unbounded();
            let request_timeout = leader.server_config().request_timeout;
            tokio::spawn(resume_compute_request(
                stream,
                task_leader,
                task_recorder,
                task_conns,
                task_streams,
                permit,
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
                    let current = live_clients(&leader);
                    let had_serving = !previous.is_empty();
                    let has_new_serving = current
                        .iter()
                        .any(|candidate| !previous.iter().any(|old| old.ptr_eq(candidate)));
                    if current.is_empty() && had_serving {
                        connections.lose_engine();
                    } else if !had_serving && !current.is_empty() {
                        connections.restart_engine();
                    } else if has_new_serving {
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
        self.connections.lose_engine();
        if installed_bridge {
            self.connections.set_consumer(None);
        }
        video_jobs.cancel_all();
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

    async fn apply(
        &self,
        package: Package,
        submitter: &str,
        expected: Option<u64>,
        force: bool,
        submission: Option<&Submission>,
    ) -> Result<Record, ChangeError> {
        let _turn = self.applying.lock().await;
        let live = self.live().ok_or_else(|| {
            ChangeError::new("the deployment does not serve: no change applies until it does")
        })?;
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
        let number = self
            .revisions
            .begin(&package, submitter, previous, &changes, executed)
            .map_err(ChangeError::state)?;
        Box::pin(self.converge(&live, number, package, force, submission)).await
    }

    async fn converge(
        &self,
        live: &LiveDeployment,
        number: u64,
        package: Package,
        force: bool,
        submission: Option<&Submission>,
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
            Ok(Convergence::Program) => {
                self.revisions
                    .mark_program_effect(number)
                    .map_err(ChangeError::state)?;
                Ok(())
            }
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
        // The revision is served with this image's built-in packages (`Revisions::load_for_image`).
        let (stored, _) = self
            .revisions
            .load_for_image(number)
            .map_err(ChangeError::state)?;
        let held = command.map_or_else(CancellationToken::new, command::Connection::held);
        let submission = Submission {
            held,
            connection: None,
            executed: true,
        };
        Box::pin(self.converge(&live, number, stored, force, Some(&submission))).await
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
            Err(error)
                if attempt < 8
                    && (!client.is_serving()
                        || leader
                            .any_client()
                            .is_none_or(|c| !Arc::ptr_eq(&c, &client))) =>
            {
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

/// Default time a finished asynchronous video job stays retrievable (1 hour).
const DEFAULT_VIDEO_JOB_RETENTION: Duration = Duration::from_secs(3600);

/// Default shared-memory byte budget for retained asynchronous video jobs (1 GiB).
const DEFAULT_VIDEO_JOB_MAX_BYTES: usize = 1 << 30;

/// Binary magic prefix matching `engine::process::handlers::VIDEO_DISPATCH_MAGIC`.
const VIDEO_DISPATCH_MAGIC: &[u8] = b"\0UNISERVE_VIDEO_OP\0";

/// Chunk size used when streaming `MappedMedia` bytes over `ConnectionManager` so large videos
/// never duplicate into a single contiguous `Vec<u8>`.
const MEDIA_STREAM_CHUNK_BYTES: usize = 256 * 1024;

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

/// Wire mirror of `uniserve::handler::JobStatus` for daemon video job tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum VideoJobStatus {
    Queued,
    InProgress,
    Completed,
    Failed,
}

/// Wire mirror of `uniserve::handler::Failure` for daemon video job tracking.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct VideoFailure {
    status: u16,
    code: String,
    message: String,
    param: Option<String>,
}

/// Wire mirror of `uniserve::handler::Job` for daemon video job tracking.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct VideoJob {
    id: String,
    model: String,
    created_at: u64,
    completed_at: Option<u64>,
    expires_at: Option<u64>,
    seconds: String,
    num_frames: u32,
    fps: u32,
    size: String,
    status: VideoJobStatus,
    phase: Option<String>,
    completed_steps: u32,
    total_steps: u32,
    inference_time_s: Option<f64>,
    stage_durations: Option<BTreeMap<String, f64>>,
    error: Option<VideoFailure>,
}

/// Internal action envelope received from `engine::process::handlers` for `/v1/videos*` ops.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum VideoDispatch {
    Submit {
        background: bool,
        job: Box<VideoJob>,
        diffusion_request: Vec<u8>,
        queued_response: Vec<u8>,
        close_after: bool,
    },
    Cancel {
        id: String,
        response: Vec<u8>,
        close_after: bool,
    },
    Content {
        id: String,
        head: Vec<u8>,
        close_after: bool,
    },
}

struct StoredVideoJob {
    job: VideoJob,
    cancel: CancellationToken,
    content_type: Option<String>,
    media: Option<Arc<dyn proto::request::ArtifactMedia>>,
}

/// In-memory background video job store owned by the daemon (`video_job_config`).
struct VideoJobs {
    retention: Duration,
    max_bytes: usize,
    entries: Mutex<BTreeMap<String, StoredVideoJob>>,
}

impl VideoJobs {
    fn new(retention: Duration, max_bytes: usize) -> Self {
        Self {
            retention,
            max_bytes,
            entries: Mutex::new(BTreeMap::new()),
        }
    }

    fn evict_expired_locked(entries: &mut BTreeMap<String, StoredVideoJob>, now_secs: u64) {
        entries.retain(|_, entry| {
            entry
                .job
                .expires_at
                .is_none_or(|expires| expires > now_secs)
        });
    }

    fn enforce_budget_locked(entries: &mut BTreeMap<String, StoredVideoJob>, max_bytes: usize) {
        let mut total: usize = entries
            .values()
            .filter_map(|e| e.media.as_ref().map(|m| m.bytes().len()))
            .sum();
        if total <= max_bytes {
            return;
        }
        // Evict oldest completed jobs first while preserving in-progress/queued jobs.
        let mut completed: Vec<(u64, String)> = entries
            .iter()
            .filter(|(_, e)| e.media.is_some())
            .map(|(id, e)| (e.job.completed_at.unwrap_or(e.job.created_at), id.clone()))
            .collect();
        completed.sort_by_key(|(ts, _)| *ts);
        for (_, id) in completed {
            if total <= max_bytes {
                break;
            }
            if let Some(removed) = entries.remove(&id)
                && let Some(media) = removed.media
            {
                total = total.saturating_sub(media.bytes().len());
            }
        }
    }

    fn insert(&self, job: VideoJob) -> CancellationToken {
        let cancel = CancellationToken::new();
        let mut entries = service::lock(&self.entries);
        Self::evict_expired_locked(&mut entries, now_unix_secs());
        entries.insert(
            job.id.clone(),
            StoredVideoJob {
                job,
                cancel: cancel.clone(),
                content_type: None,
                media: None,
            },
        );
        cancel
    }

    fn update_progress(&self, id: &str, phase: String, completed_steps: Option<u32>) {
        let mut entries = service::lock(&self.entries);
        if let Some(entry) = entries.get_mut(id) {
            entry.job.status = VideoJobStatus::InProgress;
            entry.job.phase = Some(phase);
            if let Some(steps) = completed_steps {
                entry.job.completed_steps = steps;
            }
        }
    }

    fn complete(
        &self,
        id: &str,
        content_type: String,
        media: Arc<dyn proto::request::ArtifactMedia>,
        inference_time_s: f64,
        stage_durations: BTreeMap<String, f64>,
    ) {
        let now = now_unix_secs();
        let expires = now.saturating_add(self.retention.as_secs());
        let mut entries = service::lock(&self.entries);
        if let Some(entry) = entries.get_mut(id) {
            entry.job.status = VideoJobStatus::Completed;
            entry.job.phase = None;
            entry.job.completed_steps = entry.job.total_steps;
            entry.job.completed_at = Some(now);
            entry.job.expires_at = Some(expires);
            entry.job.inference_time_s = Some(inference_time_s);
            if !stage_durations.is_empty() {
                entry.job.stage_durations = Some(stage_durations);
            }
            entry.content_type = Some(content_type);
            entry.media = Some(media);
        }
        Self::enforce_budget_locked(&mut entries, self.max_bytes);
    }

    fn fail(&self, id: &str, status: u16, code: &str, message: String) {
        let now = now_unix_secs();
        let expires = now.saturating_add(self.retention.as_secs());
        let mut entries = service::lock(&self.entries);
        if let Some(entry) = entries.get_mut(id) {
            entry.job.status = VideoJobStatus::Failed;
            entry.job.phase = None;
            entry.job.completed_at = Some(now);
            entry.job.expires_at = Some(expires);
            entry.job.error = Some(VideoFailure {
                status,
                code: code.to_owned(),
                message,
                param: None,
            });
        }
    }

    fn cancel(&self, id: &str) {
        let removed = service::lock(&self.entries).remove(id);
        if let Some(entry) = removed {
            entry.cancel.cancel();
        }
    }

    fn cancel_all(&self) {
        let all = std::mem::take(&mut *service::lock(&self.entries));
        for entry in all.into_values() {
            entry.cancel.cancel();
        }
    }

    fn content(&self, id: &str) -> Option<Arc<dyn proto::request::ArtifactMedia>> {
        let mut entries = service::lock(&self.entries);
        Self::evict_expired_locked(&mut entries, now_unix_secs());
        entries.get(id).and_then(|e| e.media.clone())
    }

    fn snapshot_json(&self) -> Vec<serde_json::Value> {
        let mut entries = service::lock(&self.entries);
        Self::evict_expired_locked(&mut entries, now_unix_secs());
        entries
            .values()
            .map(|entry| {
                serde_json::json!({
                    "job": &entry.job,
                    "content_type": &entry.content_type,
                    "content_length": entry.media.as_ref().map(|m| m.bytes().len() as u64),
                })
            })
            .collect()
    }
}

fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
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

/// Inspects an `/admin/query` HTTP request so queries over `stats` alone or single non-span event
/// kinds (`kind = 'revision'`, `kind = 'log'`) do not fetch distributed spans or serialize tens of
/// thousands of unrelated rows into the WASM SQL evaluator.
fn admin_query_events_filter(input: &[u8]) -> AdminEventFetch {
    let head_end = input
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or(input.len());
    let head = std::str::from_utf8(&input[..head_end]).unwrap_or("");
    let Some(first_line) = head.lines().next() else {
        return AdminEventFetch::All;
    };
    let mut parts = first_line.split_whitespace();
    let _method = parts.next();
    let Some(target) = parts.next() else {
        return AdminEventFetch::All;
    };
    let (path, query_str) = target.split_once('?').unwrap_or((target, ""));
    if path != "/admin/query" {
        return AdminEventFetch::All;
    }

    let mut sql = String::new();
    for pair in query_str.split('&') {
        if let Some(val) = pair.strip_prefix("q=") {
            sql = percent_decode_lossy(val);
            break;
        }
    }
    if sql.is_empty() && head_end + 4 <= input.len() {
        let body = std::str::from_utf8(&input[head_end + 4..])
            .unwrap_or("")
            .trim();
        if let Ok(json) = serde_json::from_str::<serde_json::Value>(body)
            && let Some(q) = json.get("q").and_then(|v| v.as_str())
        {
            sql = q.to_owned();
        } else {
            sql = body.to_owned();
        }
    }
    if sql.is_empty() {
        return AdminEventFetch::All;
    }
    let lower = sql.to_ascii_lowercase();
    if !lower.contains("events") {
        return AdminEventFetch::Skip;
    }
    let compact: String = lower.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let has_negation_or_or = lower.contains(" or ")
        || lower.contains("not ")
        || compact.contains("!=")
        || compact.contains("<>");
    if !has_negation_or_or && !lower.contains("span") {
        if compact.contains("kind='revision'") {
            return AdminEventFetch::Kinds(vec!["revision".to_owned()]);
        }
        if compact.contains("kind='log'") {
            return AdminEventFetch::Kinds(vec!["log".to_owned()]);
        }
    }
    AdminEventFetch::All
}

fn is_metrics_target(path: &str) -> bool {
    path == "/metrics"
}

fn is_video_or_capabilities_target(path: &str) -> bool {
    path == "/v1/capabilities" || path == "/v1/videos" || path.starts_with("/v1/videos/")
}

fn might_compute_target(path: &str) -> bool {
    !matches!(
        path,
        "/health" | "/version" | "/metrics" | "/v1/models" | "/v1/capabilities"
    ) && !is_admin_target(path)
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn build_video_bridge_capabilities(
    leader: &Leader,
    client: &crate::engine::client::EngineClient,
    video_jobs: &VideoJobs,
) -> Vec<u8> {
    let serves_video = leader
        .supported_tasks()
        .contains(&crate::leader::Task::VideoGeneration);
    let video_cfg = leader.video_config();
    let denoiser = client.capabilities().video_denoiser;
    let video_denoiser_b64 = (!denoiser.is_empty()).then(|| encode_base64(&denoiser));
    serde_json::to_vec(&serde_json::json!({
        "video_jobs": {
            "retention_seconds": video_jobs.retention.as_secs(),
            "max_bytes": video_jobs.max_bytes,
        },
        "video_bridge": {
            "serves_video": serves_video,
            "model": leader.served_model_name().as_ref(),
            "sizes": video_cfg.sizes.unwrap_or_default(),
            "max_seconds": video_cfg.max_seconds,
            "video_denoiser_b64": video_denoiser_b64,
            "jobs": if serves_video { video_jobs.snapshot_json() } else { Vec::new() },
        },
    }))
    .unwrap_or_default()
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches video submit, cancel, and content operations onto leader, job store, and connection manager"
)]
fn handle_video_dispatch(
    conn_id: uniserve_core::connections::ConnId,
    consumed: usize,
    payload: &[u8],
    leader: &Arc<Leader>,
    video_jobs: &Arc<VideoJobs>,
    in_flight: &Arc<InFlightTracker>,
    conns: Option<Arc<ConnectionManager>>,
    server_cfg: &ServerConfig,
) -> crate::connections::ByteDecision {
    let dispatch: VideoDispatch = match serde_json::from_slice(payload) {
        Ok(dispatch) => dispatch,
        Err(error) => {
            warn!(conn_id, %error, "decoding internal video dispatch envelope failed");
            crate::observation::record::REQUESTS.record_completed(true);
            return crate::connections::ByteDecision::Close {
                response: http_error_response(
                    500,
                    "Internal Server Error",
                    "internal_error",
                    "Malformed video dispatch payload",
                    None,
                    true,
                ),
            };
        }
    };

    match dispatch {
        VideoDispatch::Cancel {
            id,
            response,
            close_after,
        } => {
            video_jobs.cancel(&id);
            crate::observation::record::REQUESTS.record_http_reply(&response);
            crate::connections::ByteDecision::Commit {
                consumed,
                response,
                close_after,
            }
        }
        VideoDispatch::Content {
            id,
            head,
            close_after,
        } => {
            let Some(media) = video_jobs.content(&id) else {
                let response = http_error_response(
                    404,
                    "Not Found",
                    "video_not_found",
                    &format!("video job {id:?} was not found"),
                    None,
                    close_after,
                );
                crate::observation::record::REQUESTS.record_http_reply(&response);
                return crate::connections::ByteDecision::Commit {
                    consumed,
                    response,
                    close_after,
                };
            };
            if let Some(conns) = conns {
                let commit_seq = conns.commit_seq(conn_id).unwrap_or(0);
                let permit = in_flight.acquire_unbounded();
                tokio::spawn(stream_media_response(
                    conn_id,
                    commit_seq,
                    conns,
                    media,
                    close_after,
                    permit,
                ));
            }
            crate::observation::record::REQUESTS.record_completed(false);
            crate::connections::ByteDecision::Stream {
                consumed,
                initial: head,
            }
        }
        VideoDispatch::Submit {
            background,
            job,
            diffusion_request,
            queued_response,
            close_after,
        } => {
            let wire_req: proto::request::wire::Request = match prost::Message::decode(
                &diffusion_request[..],
            ) {
                Ok(req) => req,
                Err(error) => {
                    warn!(conn_id, %error, "decoding video DiffusionRequest wire payload failed");
                    crate::observation::record::REQUESTS.record_completed(true);
                    return crate::connections::ByteDecision::Commit {
                        consumed,
                        response: http_error_response(
                            500,
                            "Internal Server Error",
                            "internal_error",
                            "Failed to decode lowered video request",
                            None,
                            close_after,
                        ),
                        close_after,
                    };
                }
            };
            let engine_req = match proto::request::Request::from_wire(wire_req) {
                Ok(req) => req,
                Err(error) => {
                    crate::observation::record::REQUESTS.record_completed(false);
                    return crate::connections::ByteDecision::Commit {
                        consumed,
                        response: http_error_response(
                            400,
                            "Bad Request",
                            "invalid_request_error",
                            &error.to_string(),
                            None,
                            close_after,
                        ),
                        close_after,
                    };
                }
            };

            if background {
                let job_id = job.id.clone();
                let cancel = video_jobs.insert(*job);
                let task_leader = Arc::clone(leader);
                let task_jobs = Arc::clone(video_jobs);
                tokio::spawn(drive_background_video_job(
                    job_id,
                    cancel,
                    engine_req,
                    task_leader,
                    task_jobs,
                ));
                crate::observation::record::REQUESTS.record_http_reply(&queued_response);
                crate::connections::ByteDecision::Commit {
                    consumed,
                    response: queued_response,
                    close_after,
                }
            } else {
                let max_inflight = server_cfg
                    .max_concurrent_requests
                    .map_or(usize::MAX, |limit| {
                        usize::try_from(limit.get()).unwrap_or(usize::MAX)
                    });
                let Some(permit) = in_flight.try_acquire(max_inflight) else {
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
                if let Some(conns) = conns {
                    let commit_seq = conns.commit_seq(conn_id).unwrap_or(0);
                    let task_leader = Arc::clone(leader);
                    tokio::spawn(drive_sync_video_request(
                        conn_id,
                        commit_seq,
                        *job,
                        engine_req,
                        task_leader,
                        conns,
                        permit,
                        close_after,
                        server_cfg.request_timeout,
                    ));
                }
                crate::connections::ByteDecision::Stream {
                    consumed,
                    initial: Vec::new(),
                }
            }
        }
    }
}

/// Streams mapped artifact bytes in bounded chunks after the HTTP response head has been
/// committed on `conn_id`.
async fn stream_media_response(
    conn_id: uniserve_core::connections::ConnId,
    commit_seq: u64,
    conns: Arc<ConnectionManager>,
    media: Arc<dyn proto::request::ArtifactMedia>,
    close_after: bool,
    _permit: InFlightGuard,
) {
    conns.wait_commit_after(conn_id, commit_seq).await;
    for chunk in media.bytes().chunks(MEDIA_STREAM_CHUNK_BYTES) {
        if !conns.send_response_current(conn_id, chunk.to_vec()) {
            return;
        }
    }
    if close_after {
        conns.close_connection(conn_id);
    } else {
        conns.drive_if_pending(conn_id);
    }
}

/// Phase name recorded from scheduling until the engine reports the first pipeline phase.
const SCHEDULED_PHASE: &str = "scheduled";

/// Times one video generation's wall clock and per-phase durations from runtime events.
///
/// Scheduling opens [`SCHEDULED_PHASE`]; each subsequent `MediaProgress` phase opens a new
/// segment. `finish` closes the final segment and returns `(inference_time_s, stage_durations)`
/// whose values tile `inference_time_s`.
#[derive(Default)]
struct StageClock {
    scheduled: Option<Instant>,
    phases: Vec<(String, Instant)>,
}

impl StageClock {
    /// Records one event and returns `(phase, completed_steps)` for job-status updates.
    ///
    /// A re-scheduled migrated request preserves its previously recorded completed steps by
    /// returning `None` for `completed_steps`.
    fn observe<'a>(&mut self, event: &'a proto::request::Event) -> Option<(&'a str, Option<u32>)> {
        let now = Instant::now();
        match event {
            proto::request::Event::Scheduled { .. } => {
                if self.scheduled.is_none() {
                    self.scheduled = Some(now);
                    self.phases.push((SCHEDULED_PHASE.to_owned(), now));
                    Some((SCHEDULED_PHASE, Some(0)))
                } else {
                    Some((SCHEDULED_PHASE, None))
                }
            }
            proto::request::Event::MediaProgress {
                phase,
                completed_steps,
            } => {
                if self.scheduled.is_some()
                    && self
                        .phases
                        .last()
                        .is_some_and(|(current, _)| current != phase)
                {
                    self.phases.push((phase.clone(), now));
                }
                Some((phase.as_str(), Some(*completed_steps)))
            }
            _ => None,
        }
    }

    fn finish(&self) -> Option<(f64, BTreeMap<String, f64>)> {
        let scheduled = self.scheduled?;
        let end = Instant::now();
        let mut stage_durations = BTreeMap::new();
        for (index, (phase, start)) in self.phases.iter().enumerate() {
            let stop = self.phases.get(index + 1).map_or(end, |(_, next)| *next);
            *stage_durations.entry(phase.clone()).or_insert(0.0) +=
                stop.duration_since(*start).as_secs_f64();
        }
        Some((end.duration_since(scheduled).as_secs_f64(), stage_durations))
    }
}

async fn drive_background_video_job(
    job_id: String,
    cancel: CancellationToken,
    request: proto::request::Request,
    leader: Arc<Leader>,
    video_jobs: Arc<VideoJobs>,
) {
    use proto::request::{Event, FinishReason, RejectionKind};

    let submitted = tokio::select! {
        biased;
        () = cancel.cancelled() => return,
        res = leader.submit_routed(request, None, None) => res,
    };
    let mut events = match submitted {
        Ok((events, _)) => events,
        Err(error) => {
            video_jobs.fail(&job_id, 503, "server_overloaded", error.to_string());
            crate::observation::record::REQUESTS.record_completed(true);
            return;
        }
    };

    let started = Instant::now();
    let mut clock = StageClock::default();
    let mut artifact: Option<(String, Arc<dyn proto::request::ArtifactMedia>)> = None;

    loop {
        let next = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                events.cancel();
                return;
            }
            ev = events.recv() => ev,
        };
        let Some(ev) = next else {
            break;
        };
        if let Some((phase, completed_steps)) = clock.observe(&ev) {
            video_jobs.update_progress(&job_id, phase.to_owned(), completed_steps);
            continue;
        }
        match ev {
            Event::Artifact(ev) => {
                artifact = Some((ev.content_type, ev.media));
            }
            Event::Finished { reason, .. } => {
                let (elapsed_s, stage_durations) = clock
                    .finish()
                    .unwrap_or_else(|| (started.elapsed().as_secs_f64(), BTreeMap::new()));
                if reason == FinishReason::Error {
                    video_jobs.fail(
                        &job_id,
                        500,
                        "server_error",
                        "video generation failed".to_owned(),
                    );
                    crate::observation::record::REQUESTS.record_completed(true);
                } else if let Some((content_type, media)) = artifact.take() {
                    video_jobs.complete(&job_id, content_type, media, elapsed_s, stage_durations);
                    crate::observation::record::REQUESTS.record_completed(false);
                } else {
                    video_jobs.fail(
                        &job_id,
                        500,
                        "server_error",
                        "video generation completed without producing an artifact".to_owned(),
                    );
                    crate::observation::record::REQUESTS.record_completed(true);
                }
                return;
            }
            Event::Rejected { kind, message } => {
                let (status, code) = match kind {
                    RejectionKind::Invalid => (400, "invalid_request_error"),
                    RejectionKind::Overloaded => (503, "server_overloaded"),
                };
                video_jobs.fail(&job_id, status, code, message);
                crate::observation::record::REQUESTS.record_completed(status >= 500);
                return;
            }
            Event::Error { message } => {
                video_jobs.fail(&job_id, 500, "server_error", message);
                crate::observation::record::REQUESTS.record_completed(true);
                return;
            }
            _ => {}
        }
    }
    video_jobs.fail(
        &job_id,
        500,
        "server_error",
        "video generation stream ended unexpectedly".to_owned(),
    );
    crate::observation::record::REQUESTS.record_completed(true);
}

#[expect(
    clippy::too_many_arguments,
    reason = "drives synchronous video generation and streams MappedMedia back to conn_id"
)]
async fn drive_sync_video_request(
    conn_id: uniserve_core::connections::ConnId,
    commit_seq: u64,
    job: VideoJob,
    request: proto::request::Request,
    leader: Arc<Leader>,
    conns: Arc<ConnectionManager>,
    _permit: InFlightGuard,
    close_after: bool,
    request_timeout: Option<Duration>,
) {
    use proto::request::{Event, FinishReason, RejectionKind};

    conns.wait_commit_after(conn_id, commit_seq).await;
    if !conns.is_live(conn_id) {
        return;
    }
    let deadline = request_timeout.map(|timeout| tokio::time::Instant::now() + timeout);
    let submit_fut = leader.submit_routed(request, None, None);
    let submitted = match deadline {
        Some(dl) => tokio::select! {
            biased;
            () = conns.wait_closed(conn_id) => return,
            res = tokio::time::timeout_at(dl, submit_fut) => match res {
                Ok(res) => res,
                Err(_) => {
                    let response = http_error_response(
                        504,
                        "Gateway Timeout",
                        "request_timeout",
                        "Video request timed out before response head was sent",
                        None,
                        true,
                    );
                    conns.send_response_current(conn_id, response);
                    conns.close_connection(conn_id);
                    crate::observation::record::REQUESTS.record_completed(true);
                    return;
                }
            },
        },
        None => tokio::select! {
            biased;
            () = conns.wait_closed(conn_id) => return,
            res = submit_fut => res,
        },
    };

    let mut events = match submitted {
        Ok((events, _)) => events,
        Err(error) => {
            let response = http_error_response(
                503,
                "Service Unavailable",
                "server_overloaded",
                &error.to_string(),
                None,
                close_after,
            );
            conns.send_response_current(conn_id, response);
            if close_after {
                conns.close_connection(conn_id);
            } else {
                conns.drive_if_pending(conn_id);
            }
            crate::observation::record::REQUESTS.record_completed(true);
            return;
        }
    };

    let started = Instant::now();
    let mut clock = StageClock::default();
    let mut artifact: Option<(String, Arc<dyn proto::request::ArtifactMedia>)> = None;

    loop {
        if !conns.is_live(conn_id) {
            events.cancel();
            return;
        }
        let next = match deadline {
            Some(dl) => tokio::select! {
                biased;
                () = conns.wait_closed(conn_id) => {
                    events.cancel();
                    return;
                }
                res = tokio::time::timeout_at(dl, events.recv()) => match res {
                    Ok(ev) => ev,
                    Err(_) => {
                        events.cancel();
                        let response = http_error_response(
                            504,
                            "Gateway Timeout",
                            "request_timeout",
                            "Video request timed out before completion",
                            None,
                            true,
                        );
                        conns.send_response_current(conn_id, response);
                        conns.close_connection(conn_id);
                        crate::observation::record::REQUESTS.record_completed(true);
                        return;
                    }
                },
            },
            None => tokio::select! {
                biased;
                () = conns.wait_closed(conn_id) => {
                    events.cancel();
                    return;
                }
                ev = events.recv() => ev,
            },
        };
        let Some(ev) = next else {
            break;
        };
        if clock.observe(&ev).is_some() {
            continue;
        }
        match ev {
            Event::Artifact(ev) => {
                artifact = Some((ev.content_type, ev.media));
            }
            Event::Finished { reason, .. } => {
                if reason != FinishReason::Error
                    && let Some((content_type, media)) = artifact.take()
                {
                    let (elapsed_s, stage_durations) = clock
                        .finish()
                        .unwrap_or_else(|| (started.elapsed().as_secs_f64(), BTreeMap::new()));
                    let stage_hdr = if stage_durations.is_empty() {
                        String::new()
                    } else {
                        format!(
                            "x-stage-durations: {}\r\n",
                            serde_json::json!(stage_durations)
                        )
                    };
                    let close_hdr = if close_after {
                        "connection: close\r\n"
                    } else {
                        ""
                    };
                    let head = format!(
                        "HTTP/1.1 200 OK\r\n\
                         content-type: {content_type}\r\n\
                         content-length: {}\r\n\
                         x-video-size: {}\r\n\
                         x-video-num-frames: {}\r\n\
                         x-video-fps: {}\r\n\
                         server-timing: generation;dur={:.1}\r\n\
                         x-inference-time-s: {elapsed_s:.3}\r\n\
                         {stage_hdr}{close_hdr}\r\n",
                        media.bytes().len(),
                        job.size,
                        job.num_frames,
                        job.fps,
                        elapsed_s * 1e3,
                    )
                    .into_bytes();
                    if conns.send_response_current(conn_id, head) {
                        for chunk in media.bytes().chunks(MEDIA_STREAM_CHUNK_BYTES) {
                            if !conns.send_response_current(conn_id, chunk.to_vec()) {
                                crate::observation::record::REQUESTS.record_completed(false);
                                return;
                            }
                        }
                    }
                    crate::observation::record::REQUESTS.record_completed(false);
                    if close_after {
                        conns.close_connection(conn_id);
                    } else {
                        conns.drive_if_pending(conn_id);
                    }
                    return;
                }
                let response = http_error_response(
                    500,
                    "Internal Server Error",
                    "server_error",
                    "Video generation failed without producing an artifact",
                    None,
                    close_after,
                );
                conns.send_response_current(conn_id, response);
                if close_after {
                    conns.close_connection(conn_id);
                } else {
                    conns.drive_if_pending(conn_id);
                }
                crate::observation::record::REQUESTS.record_completed(true);
                return;
            }
            Event::Rejected { kind, message } => {
                let (status, reason, code) = match kind {
                    RejectionKind::Invalid => (400, "Bad Request", "invalid_request_error"),
                    RejectionKind::Overloaded => (503, "Service Unavailable", "server_overloaded"),
                };
                let response =
                    http_error_response(status, reason, code, &message, None, close_after);
                conns.send_response_current(conn_id, response);
                if close_after {
                    conns.close_connection(conn_id);
                } else {
                    conns.drive_if_pending(conn_id);
                }
                crate::observation::record::REQUESTS.record_completed(status >= 500);
                return;
            }
            Event::Error { message } => {
                let response = http_error_response(
                    500,
                    "Internal Server Error",
                    "server_error",
                    &message,
                    None,
                    close_after,
                );
                conns.send_response_current(conn_id, response);
                if close_after {
                    conns.close_connection(conn_id);
                } else {
                    conns.drive_if_pending(conn_id);
                }
                crate::observation::record::REQUESTS.record_completed(true);
                return;
            }
            _ => {}
        }
    }
    let response = http_error_response(
        500,
        "Internal Server Error",
        "server_error",
        "Video generation stream ended unexpectedly",
        None,
        true,
    );
    conns.send_response_current(conn_id, response);
    conns.close_connection(conn_id);
    crate::observation::record::REQUESTS.record_completed(true);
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

/// Where one choice of a compute response is computed: the prefill and decode schedulers its
/// route names, as `(replica, scheduler)` coordinates; none for the least loaded.
type ChoiceRoute = (Option<(u32, u32)>, Option<(u32, u32)>);

/// Executes one lowered compute request through `Leader::submit_routed` (preserving multi-replica
/// routing, prefill/decode KV handoff, and mid-stream epoch migration) and streams formatted wire
/// chunks back to `conn_id` via `EngineOp::FormatEvents`.
///
/// Each choice of the response (`ComputeTask::request`, then `ComputeTask::choices`) is an
/// engine request of its own, submitted in index order on its route (`routes`); a choice that is
/// refused refuses the response.
#[expect(
    clippy::too_many_arguments,
    reason = "carries connection, commit sequence, leader, recorder, streams registry, task, routes, concurrency permit, and timeout"
)]
async fn drive_compute_request(
    conn_id: uniserve_core::connections::ConnId,
    commit_seq: u64,
    leader: Arc<Leader>,
    recorder: Recorder,
    conns: Arc<ConnectionManager>,
    active_streams: Arc<ActiveStreams>,
    task: proto::request::wire::ComputeTask,
    routes: Vec<ChoiceRoute>,
    _permit: InFlightGuard,
    request_timeout: Option<Duration>,
) {
    use proto::request::{Event, RejectionKind, Request as EngineRequest, RequestId, wire};

    let (pause_rx, _guard) = active_streams.register(conn_id);
    // Ensure `ByteDecision::Stream`'s initial response head has been committed and enqueued onto
    // `conn_id`'s outbound queue before any chunk or error response is written.
    conns.wait_commit_after(conn_id, commit_seq).await;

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
        conns.send_response_current(conn_id, response);
        conns.close_connection(conn_id);
        crate::observation::record::REQUESTS.record_completed(true);
    };

    let wire::ComputeTask {
        request,
        session,
        streamed,
        has_stop_strings,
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
            let _ = send_format(
                &leader,
                &recorder,
                &conns,
                conn_id,
                session,
                vec![wire::TimedEvent {
                    at_ns: now_unix_ns(),
                    event: Some(ev),
                    choice: 0,
                }],
            )
            .await;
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
            Ok((events, _served)) => {
                let replica = prefill_target.map_or(0, |(r, _)| r as usize);
                streams.push((Some(events), replica));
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
        has_stop_strings,
        return_logprobs,
        Vec::new(),
        head_deadline,
        pause_rx,
    )
    .await;
}

/// Resumes an in-flight compute response handed across daemon `exec` by taking over each of its
/// choices' engine streams at the position the response consumed, and continuing formatting
/// onto `stream.conn_id`.
async fn resume_compute_request(
    stream: StreamHandoff,
    leader: Arc<Leader>,
    recorder: Recorder,
    conns: Arc<ConnectionManager>,
    active_streams: Arc<ActiveStreams>,
    _permit: InFlightGuard,
    request_timeout: Option<Duration>,
) {
    use proto::request::{Request as EngineRequest, RequestId, wire};

    let conn_id = stream.conn_id;
    let (pause_rx, _guard) = active_streams.register(conn_id);

    // A response of one choice states its stream in the handoff's own fields.
    let handoffs = if stream.choices.is_empty() {
        vec![ChoiceHandoff {
            replica: stream.replica,
            engine_request: stream.engine_request,
            consumed: stream.consumed,
            acknowledgement: stream.acknowledgement,
            record: stream.record.clone(),
            ended: false,
        }]
    } else {
        stream.choices.clone()
    };
    let mut streams = Vec::with_capacity(handoffs.len());
    for handoff in handoffs {
        if handoff.ended {
            streams.push((None, handoff.replica));
            continue;
        }
        let record = handoff.record.as_deref().and_then(|bytes| {
            let wire_req: wire::Request = prost::Message::decode(bytes).ok()?;
            EngineRequest::from_wire(wire_req).ok()
        });
        let ack: Option<proto::handoff::Acknowledgement> = handoff.acknowledgement.map(Into::into);
        match leader.take_over(
            handoff.replica,
            RequestId(handoff.engine_request),
            handoff.consumed,
            ack.as_ref(),
            record,
        ) {
            Ok(events) => streams.push((Some(events), handoff.replica)),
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
    let head_deadline = (!stream.streamed)
        .then_some(request_timeout)
        .flatten()
        .map(|timeout| tokio::time::Instant::now() + timeout);

    run_compute_loop(
        conn_id,
        leader,
        recorder,
        conns,
        Choices::new(streams),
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

/// Formats a compute response's `choices`' events onto `conn_id` until the response ends: each
/// batch of events of one choice as it comes when the response streams or matches stop
/// strings, every choice's events at once otherwise; and hands the response over at an exec's
/// pause.
#[expect(
    clippy::too_many_arguments,
    reason = "drives both fresh and resumed compute event loops with exec-pause handoff support"
)]
async fn run_compute_loop(
    conn_id: uniserve_core::connections::ConnId,
    leader: Arc<Leader>,
    recorder: Recorder,
    conns: Arc<ConnectionManager>,
    mut choices: Choices,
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
        conns.send_response_current(conn_id, response);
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
            replica: first.replica,
            engine_request: first.engine_request,
            consumed: first.consumed,
            acknowledgement: first.acknowledgement,
            record: first.record,
            session,
            streamed,
            has_stop_strings,
            return_logprobs,
            buffered_events,
            choices: handoffs,
        })
    };

    let incremental = streamed || has_stop_strings;
    if incremental {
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
            let Some(formatted) =
                send_format(&leader, &recorder, &conns, conn_id, session, wire_events).await
            else {
                choices.cancel();
                conns.close_connection(conn_id);
                crate::observation::record::REQUESTS.record_completed(true);
                return;
            };
            session = formatted.session;
            if formatted.stop_matched {
                choices.stop_at_consumed_prefix(choice);
            } else if formatted.ack_tokens.is_some() && has_stop_strings {
                choices.acknowledge_consumed_prefix(choice);
            }
            if formatted.finished {
                // A failed choice ends the response, and the choices still computing with it.
                choices.cancel();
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
                choices.cancel();
                break;
            }
        }
        if collected.is_empty() {
            return;
        }
        if let Some(formatted) =
            send_format(&leader, &recorder, &conns, conn_id, session, collected).await
        {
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
