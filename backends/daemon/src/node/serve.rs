//! The node server: supervises engine processes, binds client & command sockets through
//! [`ConnectionManager`], and converges deployment policy revisions.
//!
//! Zero protocol parsing, zero HTTP framework, and zero wasm execution live here: the daemon
//! owns OS sockets, shared-memory byte buffers, supervision, and the observation time-series
//! store.

use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use futures::future::BoxFuture;
use proto::admin::Phase;
use proto::checkpoint::Locks;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use super::bridge::{Bridge, InFlightTracker, service_unavailable};
use super::handoff::{self, Change, ExecContext, Next, Resumed, StreamHandoff, Submitted};
use super::responses::ActiveStreams;
use super::status::{self, NodeState};
use crate::config::{AdminConfig, Config, ServerConfig, Stated};
use crate::connections::command::{self, CommandService};
use crate::connections::listener::{Listener, ListenerHandoff};
use crate::connections::ready::{Ready, create_instance};
use crate::connections::{ConnectionManager, Consumer};
use crate::leader::{DeploymentSpans, Leader};
use crate::observation::Kind;
use crate::observation::format;
use crate::observation::record::Recorder;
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
        .map_err(|error| {
            ChangeError::new(format!("the revisions' work did not complete: {error}"))
        })?
        .map_err(ChangeError::state)
}

/// A change a command submitted: what interrupts it, the command's connection, which an exec
/// hands to the next image, and whether this image was executed for it.
struct Submission {
    held: CancellationToken,
    connection: Option<OwnedFd>,
    executed: bool,
}

/// Whether this daemon's image locates another sysroot in an environment that states `named`
/// than the one it serves with: a command of the same executable that names another sysroot,
/// or none where this daemon's environment names one.
///
/// # Errors
///
/// The command's environment names a directory that is no sysroot, which its executable refuses
/// too, or this daemon locates none.
fn other_sysroot(named: &compile::sysroot::Named) -> Result<bool, String> {
    let stated = named.locate().map_err(|error| format!("{error:#}"))?;
    let own = compile::sysroot::locate().map_err(|error| format!("{error:#}"))?;
    let canonical =
        |path: &std::path::Path| std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    Ok(canonical(stated.path()) != canonical(own.path()))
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

/// Runs this node of `package`'s deployment until `shutdown` is cancelled: the entry of the
/// package's `hosts` named `node` when the node is started as one, else the entry that resolves
/// to an address of this host ([`crate::config::identity`]).
pub async fn serve(
    package: Package,
    node: Option<String>,
    ready: Option<service::ReadyFd>,
    shutdown: CancellationToken,
) -> Result<()> {
    let deployment = package.name.clone();
    crate::config::validate(&package.config, &package.stated)
        .context("invalid serving configuration")?;
    let identity = crate::config::identity(&package.config, node.as_deref())?;
    if !identity.leads() {
        return member(package.config, deployment, identity, ready, shutdown).await;
    }
    // The leader resolves the media requests name by URL: a media directory it cannot read as
    // stated fails the start rather than every request that names a file.
    crate::media::Connector::new(&package.config.media_config)
        .context("invalid serving configuration")?;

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
        sysroot: Option<compile::sysroot::Named>,
        held: CancellationToken,
        connection: Option<OwnedFd>,
    ) -> BoxFuture<'_, Result<Record, String>> {
        Box::pin(self.submit_package(address, image, sysroot, held, connection))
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

    /// Applies the package at `address`, which a command running `image` in an environment that
    /// states `sysroot` submitted. When `image` is another executable than this daemon's, or this
    /// daemon's image locates another sysroot than this daemon's in that environment, the package
    /// is that image's to read in that sysroot: this daemon hands the address to it through an
    /// exec ([`Next::Apply`]) with the sysroot the command states, and the image reads, validates
    /// and applies it, so an option it adds is never interpreted by a configuration that lacks
    /// it and the deployment serves the built-in packages, compile environment and engines of the
    /// command's sysroot. Otherwise this daemon reads and applies it. A command whose environment
    /// could not be read (`None`) states this daemon's sysroot.
    async fn submit_package(
        &self,
        address: String,
        image: PathBuf,
        sysroot: Option<compile::sysroot::Named>,
        held: CancellationToken,
        connection: Option<OwnedFd>,
    ) -> Result<Record, String> {
        let moves = match &sysroot {
            Some(named) => other_sysroot(named)?,
            None => false,
        };
        if other_image(&image) || moves {
            let next = sysroot.map_or_else(compile::sysroot::Named::of_process, Ok);
            return Err(match next {
                Ok(next) => self.hand_submission(address, image, next, connection).await,
                Err(error) => format!("{error:#}"),
            });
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
        sysroot: compile::sysroot::Named,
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
                    Some(sysroot),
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
        // The node that brings the deployment up serves its API: the leader, its first host.
        let identity = crate::config::leader_identity(&config)?;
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
        // The deployment's status sampler and controllers (`status_stop`), and the outbound
        // connections they and the engines' packages dial (`egress_stop`), outlive the node's
        // stop signal: as the node comes down the controllers are lent its `stopping` event and
        // answer it (a controller leaves a discovery service then) before the engines stop. Both
        // end once that call answered or the shutdown budget ran out, or when this future is
        // dropped; an exec's handoff stops the sampler and the controllers before it quiesces.
        let status_stop = CancellationToken::new();
        let _status_stop = status_stop.clone().drop_guard();
        let egress_stop = CancellationToken::new();
        let _egress_stop = egress_stop.clone().drop_guard();
        // The leader carries its engines' outbound connection asks over this node's connections.
        if let Some(link) = daemon.as_ref().and_then(Daemon::egress_link) {
            super::egress::serve(
                link,
                Arc::clone(&self.connections),
                Arc::clone(&leader),
                egress_stop.clone(),
            );
        }
        let daemon = Arc::new(Mutex::new(daemon));
        status::watch(&leader, self.recorder.clone(), &status_stop);
        leader.spawn_room_maker(&token);
        // The last lifecycle event the controllers were lent. They are lent the events after
        // `from`, the last one recorded before the deployment serves, so the `serving` event
        // recorded below reaches them however late their loop's task first runs.
        let (lent_to, lent) = tokio::sync::watch::channel(0);
        let from = *self.recorder.store().subscribe().borrow();
        tokio::spawn(Arc::clone(&self).control(
            Arc::clone(&leader),
            from,
            lent_to,
            status_stop.clone(),
        ));
        self.recorder
            .store()
            .read_spans(Some(Arc::new(DeploymentSpans(Arc::downgrade(&leader)))));
        self.set(Serving::Deployment(Arc::new(LiveDeployment {
            leader: Arc::clone(&leader),
            daemon: Arc::clone(&daemon),
            stated,
            status_stop: status_stop.clone(),
        })));
        // The socket bridge hands the connections' bytes to the serving engines' handlers
        // (`super::bridge`). The unread buffer holds the largest request any route takes (a video
        // submission's media allowance included); the engine's HTTP framing holds each route to
        // its own limit.
        self.connections
            .set_max_buffer_bytes(proto::config::request_buffer_bytes(
                &config.server_config,
                &config.media_config,
            ));
        let in_flight = Arc::new(InFlightTracker::default());
        // The media the deployment's video requests name by URL resolve under its policy here,
        // on the leader, where its media directory lies.
        let media = Arc::new(
            crate::media::Connector::new(&config.media_config)
                .context("the deployment's media policy")?,
        );
        // The bridge handles the connections' bytes from the next engine generation on, which
        // refuses whatever the node's own consumer decided meanwhile (`service_unavailable`).
        let bridge = Bridge::new(
            Arc::clone(&leader),
            self.recorder.clone(),
            &self.connections,
            Arc::clone(&self.active_streams),
            Arc::clone(&in_flight),
            egress_stop.clone(),
            media,
        );
        self.connections.set_consumer(bridge.consumer());
        let resume = bridge.resume();
        for stream in streams {
            resume(&self.active_streams, stream);
        }
        self.active_streams.set_resume(Some(resume));
        // The running jobs an exec handed over take their streams over too.
        crate::leader::jobs::resume(&leader);
        let generations = bridge.follow_engines(token.clone());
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
        generations.abort();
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
        // The `stopping` event is the last the store appended, or before it.
        let stopping = *self.recorder.store().subscribe().borrow();
        let mut answered = lent.clone();
        let drained = tokio::time::timeout(leader.server_config().shutdown_timeout, async {
            tokio::join!(
                // The controllers are lent the `stopping` event; a loop that ended lends no more.
                async {
                    let _ = answered.wait_for(|lent| *lent >= stopping).await;
                },
                async {
                    leader.drained().await;
                    in_flight.drained().await;
                },
            );
            self.connections.flush_outbound().await;
        })
        .await;
        status_stop.cancel();
        egress_stop.cancel();
        if drained.is_err() {
            warn!(
                deployment = name,
                in_flight = in_flight.count(),
                controllers_lent_stopping = *lent.borrow() >= stopping,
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

    /// Calls the deployment's controllers while it serves, until `stop`, lending them the
    /// lifecycle events after the event `from` ([`controllers::run`], which states in `lent_to`
    /// the last event they were lent), and submits what each proposes
    /// ([`Self::submit_tuned`]), one proposal after another, each after the previous ended.
    ///
    /// A proposal made while an update is in flight changes nothing: the controller reads at its
    /// next call what the update did. Nor does one made as the node comes down.
    async fn control(
        self: Arc<Self>,
        leader: Arc<Leader>,
        from: u64,
        lent_to: tokio::sync::watch::Sender<u64>,
        stop: CancellationToken,
    ) {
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
            from,
            proposals,
            lent_to,
            stop.clone(),
        ));
        // Each controller's last refused proposal, with the revision that served when it was
        // refused.
        let mut refused: std::collections::HashMap<
            String,
            (Option<u64>, evoserve::options::Options),
        > = std::collections::HashMap::new();
        loop {
            let proposal = tokio::select! {
                () = stop.cancelled() => return,
                proposal = proposed.recv() => match proposal {
                    Some(proposal) => proposal,
                    None => return,
                },
            };
            if matches!(*service::lock(&self.serving), Serving::Stopping) {
                info!(
                    controller = proposal.controller,
                    "a controller's options are not submitted as the node comes down"
                );
                continue;
            }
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
            // A proposal the deployment refused is not submitted again while the same revision
            // serves: the controller was lent the refusal, and the same change would be refused
            // again.
            let serving = self.revisions.current().ok().flatten();
            if refused
                .get(&proposal.controller)
                .is_some_and(|(revision, options)| {
                    *revision == serving && *options == proposal.proposed
                })
            {
                debug!(
                    controller = proposal.controller,
                    "a controller's refused options are not submitted again"
                );
                continue;
            }
            match self
                .submit_tuned(&proposal.controller, &proposal.read, &proposal.proposed)
                .await
            {
                Ok(()) => {
                    refused.remove(&proposal.controller);
                }
                Err(()) => {
                    refused.insert(proposal.controller, (serving, proposal.proposed));
                }
            }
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
    /// deployment refuses, writes no revision: it is logged and recorded as a `revision` event
    /// of result `refused` naming the controller as its submitter and the refusal's `reason`,
    /// which the controllers are lent, and `Err` is returned; a revision applied meanwhile,
    /// which the controller reads at its next call, is logged.
    async fn submit_tuned(
        &self,
        controller: &str,
        read: &evoserve::options::Options,
        proposed: &evoserve::options::Options,
    ) -> Result<(), ()> {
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
                self.observe_refusal(controller, &format!("{error:#}"));
                return Err(());
            }
        };
        match Box::pin(self.apply(package, controller, Some(current), false, None)).await {
            Ok(record) => {
                info!(
                    controller,
                    revision = record.revision,
                    result = ?record.result,
                    "a controller's options were applied"
                );
                Ok(())
            }
            Err(error) => {
                warn!(
                    controller,
                    "a controller's options were not applied: {}", error.message
                );
                self.observe_refusal(controller, &error.message);
                Err(())
            }
        }
    }

    /// Records that the deployment refused the options the controller `controller` proposed,
    /// for `reason`: a `revision` event of result `refused`, under the serving revision, which
    /// the controllers are lent (`controller::events()`, kind `refused`, labelled by `submitter`
    /// and `reason`).
    fn observe_refusal(&self, controller: &str, reason: &str) {
        let serving = self.revisions.current().ok().flatten().unwrap_or(0);
        let mut fields = crate::observation::Fields::new();
        fields.insert("result".to_owned(), "refused".into());
        fields.insert("reason".to_owned(), reason.into());
        fields.insert(
            "message".to_owned(),
            format!("the options {controller} proposed were refused: {reason}").into(),
        );
        let labels = [(
            crate::observation::SUBMITTER.to_owned(),
            controller.to_owned(),
        )]
        .into();
        self.recorder
            .store()
            .append(Kind::Revision, labels, fields, serving);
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
        if let Some(previous) = previous {
            crate::config::check_hosts_change(&previous.config.hosts, &package.config.hosts)
                .map_err(ChangeError::state)?;
        }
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
            Ok(Convergence::Update(_)) => {
                match Self::follow_update(leader, id, &mut phases, held.as_ref()).await {
                    Ok(as_program) => {
                        program = as_program;
                        Ok(())
                    }
                    Err(refused) => Err(refused),
                }
            }
            Ok(Convergence::Daemon { config }) => {
                // The storage servers restart with the daemon's own image, which converges the
                // revision once it goes on with the deployment.
                let change = Change {
                    revision: number,
                    force,
                };
                Err(self
                    .exec_to_converge(live, *config, change, submission)
                    .await)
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

    /// Waits for the update `id` a change started to end, following its phases (`phases`): `Ok`
    /// with whether it committed in its program form (a swap of the modules' host code alone), or
    /// why it did not commit. When the command that submitted the change ends first (`held`), the
    /// update rolls back.
    async fn follow_update(
        leader: &Leader,
        id: u64,
        phases: &mut tokio::sync::watch::Receiver<Option<(u64, Phase)>>,
        held: Option<&CancellationToken>,
    ) -> Result<bool, ChangeError> {
        loop {
            phases.borrow_and_update();
            match leader.update_phase(id) {
                Some(Phase::Committed) => {
                    return Ok(leader.update_status().is_some_and(|update| {
                        update.update == id && update.change == proto::admin::ChangeForm::Program
                    }));
                }
                Some(Phase::RolledBack | Phase::Abandoned) | None => {
                    let reason = leader
                        .update_status()
                        .and_then(|update| update.failure)
                        .map_or_else(
                            || "the update did not commit".to_owned(),
                            |failure| format!("{}: {}", failure.kind, failure.reason),
                        );
                    return Err(ChangeError::new(reason));
                }
                Some(Phase::Preparing | Phase::Switching | Phase::Trial) => {}
            }
            let interrupted = async {
                match held {
                    Some(held) => held.cancelled().await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                changed = phases.changed() => if changed.is_err() {
                    return Err(ChangeError::new("the updater ended before the update did"));
                },
                () = interrupted => {
                    leader.rollback_update(proto::admin::Failure::new(
                        proto::admin::FailureKind::Decision,
                        INTERRUPTED.to_owned(),
                    ));
                    return Err(ChangeError::new(INTERRUPTED));
                }
            }
        }
    }

    /// Executes this daemon's own image with `config` to converge `change` there, handing it the
    /// connection of the command that submitted the change; returns only why it could not.
    async fn exec_to_converge(
        &self,
        live: &LiveDeployment,
        config: Config,
        change: Change,
        submission: Option<&Submission>,
    ) -> ChangeError {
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
                            Some(config),
                            Next::Converge(change),
                            image,
                            None,
                            Some(own),
                            connection,
                        ))
                        .await
                    }
                    Err(error) => Err(error),
                }
            }
            Err(error) => {
                Err(anyhow::Error::new(error).context("duplicating the command's connection"))
            }
        };
        match executed {
            Ok(never) => match never {},
            Err(error) => ChangeError::new(format!(
                "the daemon could not execute its next image: {error:#}"
            )),
        }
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
        let (previous, sysroot, _within) = previous.into_parts();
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
                    sysroot,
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
