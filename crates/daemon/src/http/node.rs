//! The node: what one daemon process serves on its listeners, through one path whether it
//! serves the deployment of the package it started with or a deployment the process's previous
//! image handed it across an exec (`crate::exec`).
//!
//! The node binds its listeners when it starts ([`super::serve`]): the client API's address and
//! the admin API's Unix socket in its instance directory. It serves them for its whole life,
//! dispatching every client request to the deployment that serves, `503` while none serves. The
//! node itself answers the admin API's two endpoints: the deployment's policy
//! (`/admin/policy`), the one way it changes, and its observation store (`/admin/query`), the
//! one way its state is read.
//!
//! Every change of the deployment goes through one entry, [`Node::apply`]: a package, compared
//! option by option with the current revision ([`proto::reload`]), written as the next revision
//! of the deployment's persistent state ([`crate::package::revision`]), executed, and made current
//! once the deployment converged to it. A start is the first apply, from nothing
//! ([`Node::start`]); a node that starts with the package its current revision holds starts
//! that revision as its apply fixed it. `PUT /admin/policy` is every later one.
//!
//! Where the deployment is in its life (coming up, serving, coming down, failed) is a `log`
//! event of source `node` of the observation store (`crate::status`), and what it executes and
//! owns the gauges its leader samples.
//!
//! A deployment, however it came up, is served the same way ([`Node::serve`]): its routes, its
//! readiness, its execs, and its end at the node's stop signal, which drains its requests within
//! the shutdown budget, shuts its engines down and stops its daemon, whose storage server
//! releases the deployment's storage with it. The node ends with its deployment.

use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context as _, Result};
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::{Next, from_fn};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use proto::admin::Phase;
use serde::Deserialize;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt as _;
use tracing::{info, warn};

use super::handoff::Handoff;
use super::listener::{Listener, ListenerHandoff};
use super::{Ready, middleware, router, video_body_limit};
use crate::api::openai::ApiError;
use crate::api::openai::video_jobs::VideoJobs;
use crate::config::{Config, ServerConfig, Stated};
use crate::leader::Leader;
use crate::observation::record::Recorder;
use crate::observation::{Format, Kind};
use crate::package::Package;
use crate::package::revision::{KEPT, Outcome, Record, Revisions};
use crate::programs::{Current, Output, Programs, States};
use crate::status::{self, NodeState};
use crate::supervision::{Daemon, Starting};
use crate::updates::change::Applied;

/// The writer a revision records for the package a node started with.
const START: &str = "start";

/// The writer a revision records for a package a command submitted.
const OPERATOR: &str = "operator";

/// Why a change ended when the command that submitted it ended first.
const INTERRUPTED: &str = "the command that submitted the change ended before it converged";

/// How often the leader reads what the Storage Servers recorded of the KV program.
const KV_RECORDS: std::time::Duration = std::time::Duration::from_secs(2);

/// What the node serves.
enum Serving {
    /// No deployment: before the first comes up, and after it came down.
    Idle,
    /// A deployment is coming up.
    Starting,
    /// A deployment serves through its routes.
    Deployment(Arc<Routes>),
    /// A deployment is coming down.
    Stopping,
}

/// A serving deployment: its client API's routes and what applies a change to it.
struct Routes {
    client: Router,
    leader: Arc<Leader>,
    jobs: Arc<VideoJobs>,
    /// The daemon's service, which an exec hands over.
    daemon: Arc<Mutex<Option<Daemon>>>,
    stated: Stated,
    /// The policy package's programs the leader runs.
    programs: Arc<Programs>,
}

/// A deployment brought up and not yet served: what [`Node::serve`] serves, whether the node's
/// own start made it ([`Node::start`]) or the process's previous image handed it over.
pub(crate) struct Brought {
    /// The deployment's configuration and the paths it stated.
    pub(crate) config: Config,
    pub(crate) stated: Stated,
    pub(crate) leader: Arc<Leader>,
    pub(crate) jobs: Arc<VideoJobs>,
    /// The responses the previous image handed over, which the deployment goes on with; none
    /// for a deployment the node brought up.
    pub(crate) adopted: Vec<crate::exec::streams::Adopted>,
    /// The connections the previous image handed over between two requests: each socket and
    /// the request bytes it read ahead.
    pub(crate) idle: Vec<(OwnedFd, Vec<u8>)>,
    /// The deployment's daemon service; `None` for a deployment served without one (the tests'
    /// in-process engines).
    pub(crate) daemon: Option<Daemon>,
    /// The deployment's end: the node's stop.
    pub(crate) token: CancellationToken,
    /// The change the exec that handed the deployment over serves, which this image ends.
    pub(crate) then: Option<Then>,
}

/// The change an exec serves, as the image that goes on after it ends it.
pub(crate) struct Then {
    /// Its revision, and whether its writer forced it.
    pub(crate) then: crate::exec::Then,
    /// Why the image the exec executed refused the handoff, which this image, the one before it,
    /// went on after: the change ends rolled back.
    pub(crate) refused: Option<String>,
    /// The connection of the command that submitted the change, which follows it to its end.
    pub(crate) commanded: Option<OwnedFd>,
    /// The image the process ran before the exec, which a rollback of the change executes
    /// again.
    pub(crate) previous: Option<OwnedFd>,
}

/// What a node serves first.
pub(crate) enum First {
    /// The package the node started with, applied as the deployment's start; `join` is the join
    /// listener the leader bound at start for the deployment's other nodes, with the endpoint it
    /// reported.
    Package {
        package: Box<Package>,
        join: Option<(::service::Listener, ::service::Endpoint)>,
    },
    /// A deployment the process's previous image handed over.
    Serving(Box<Brought>),
}

/// What a node is started with: its own options, its deployment's name and persistent state, its
/// instance directory and readiness, and the stop signal that ends it.
pub(crate) struct Start {
    /// The node's own options: its HTTP server's (`server_config`) and its admin API's
    /// (`admin_config`), whose listeners it bound.
    pub(crate) options: Config,
    /// The deployment's name, which names its persistent state.
    pub(crate) deployment: String,
    /// The deployment's revisions on this node.
    pub(crate) revisions: Arc<Revisions>,
    /// The deployment's writer of its observation store, which `/admin/query` reads.
    pub(crate) recorder: Recorder,
    pub(crate) instance: service::Instance,
    pub(crate) ready: Ready,
    pub(crate) shutdown: CancellationToken,
}

/// The node's state.
pub(crate) struct Node {
    server: ServerConfig,
    deployment: String,
    revisions: Arc<Revisions>,
    recorder: Recorder,
    instance: PathBuf,
    ready: Mutex<Ready>,
    /// The connections and responses in flight an exec pauses and hands over, and the gate that
    /// admits requests until it does: the node's, since an exec hands the whole node over.
    handoff: Arc<Handoff>,
    /// The descriptors of the client listener, the admin socket and the command's socket, and
    /// what the next image needs of them, which an exec hands over; `None` once the node stopped
    /// accepting, so that no descriptor keeps a listener open past the node's end.
    listeners: Mutex<Option<[HandedListener; 3]>>,
    /// Cancelled once the node ends: the node stops accepting connections.
    accepting: CancellationToken,
    /// Cancelled when the node ends.
    shutdown: CancellationToken,
    serving: Mutex<Serving>,
    /// Held by the change that converges: changes converge one after another, a change that
    /// arrives meanwhile converging once the one before it ended.
    applying: tokio::sync::Mutex<()>,
    /// The modules each replica runs, as `uniserve_replica_module` last stated them.
    origins: Arc<crate::origins::Origins>,
    /// The trace of convergence the deployment's `update_config.trace` names, opened once for the
    /// node's life ([`Node::trace`]); `None` inside when it names none.
    trace: std::sync::OnceLock<Option<Arc<crate::updates::trace::Trace>>>,
}

/// Why a change of the deployment did not converge, with the status its request is answered
/// with.
struct Refused {
    status: StatusCode,
    message: String,
}

impl Refused {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    /// A failure of the node's own state directory.
    fn state(error: anyhow::Error) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, format!("{error:#}"))
    }
}

/// A listener's duplicate descriptors and what the next image of an exec needs of them.
type HandedListener = (ListenerHandoff, Vec<OwnedFd>);

/// What a run of `uniserve serve` submits beside its package: the trial lasts while its command
/// lives, and the `uniserve` executable it runs, which is the slow path when it is not the
/// daemon's own.
pub(crate) struct Submission {
    /// Cancelled when the command ends before the change converged: the change rolls back.
    pub(crate) held: CancellationToken,
    /// The command's own executable.
    pub(crate) image: Option<PathBuf>,
    /// A descriptor of the command's connection, which an exec the change takes hands to the
    /// next image, which follows the change to its end on it.
    pub(crate) connection: Option<OwnedFd>,
    /// Whether the exec the change takes happened already: the image after it converges the
    /// rest, and its storage servers serve the target's settings since.
    pub(crate) executed: bool,
}

impl Submission {
    /// The command's executable when it is another than the daemon's own: the slow path.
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

impl IntoResponse for Refused {
    fn into_response(self) -> Response {
        let body = serde_json::json!({ "error": { "message": self.message } });
        (self.status, Json(body)).into_response()
    }
}

/// Runs a node started with `start` on `listener`, `admin` and `command`, serving `first`,
/// until it ends: at its stop signal, or with its deployment. An exec of the process does not
/// end it: the next image goes on with the node.
///
/// At a stop, the node stops accepting connections, its deployment drains its requests within
/// the shutdown budget (`server_config.shutdown_timeout`) and comes down, and the node waits for
/// its connections for what is left of the budget.
///
/// # Errors
///
/// Fails when a listener cannot be duplicated for an exec, the deployment fails to come up or
/// to come down, or the HTTP server fails.
pub(crate) async fn run(
    start: Start,
    mut listener: Listener,
    mut admin: super::admin::Listener,
    mut command: super::command::Listener,
    first: First,
) -> Result<()> {
    let Start {
        options,
        deployment,
        revisions,
        recorder,
        instance,
        ready,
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
        deployment,
        revisions,
        recorder,
        instance: instance.path().to_owned(),
        ready: Mutex::new(ready),
        handoff: Arc::new(Handoff::new()),
        listeners: Mutex::new(Some(listeners)),
        accepting: CancellationToken::new(),
        shutdown,
        serving: Mutex::new(Serving::Idle),
        applying: tokio::sync::Mutex::new(()),
        origins: Arc::default(),
        trace: std::sync::OnceLock::new(),
    });

    super::admin::serve(admin, node.admin_routes(), &node.shutdown);
    // The deployment's next packages arrive on the command's socket of its name, for the node's
    // life, which an exec carries on.
    super::command::serve(command, Arc::clone(&node), &node.shutdown);
    // The push of the observation store to a collector, for the node's life: the options a
    // daemon starts with are its `export_config`, which a change takes at an exec.
    tokio::spawn(crate::observation::export::run(
        node.recorder.store().clone(),
        options.export_config.clone(),
        node.deployment.clone(),
        node.shutdown.clone(),
    ));
    let mut server = tokio::spawn(super::conn::serve(
        listener,
        node.connections(),
        node.accepting.clone(),
    ));
    // The node's deployment, whose end is the node's.
    let mut own = Some(match first {
        First::Package { package, join } => tokio::spawn(Arc::clone(&node).start(*package, join)),
        First::Serving(brought) => tokio::spawn(Arc::clone(&node).serve(*brought)),
    });

    // The node ends at its stop, or with its deployment.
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

    // The node accepts no connection from here on: its own copies of the listeners close, and
    // the server's closes as the server ends.
    drop(service::lock(&node.listeners).take());
    let deadline = tokio::time::Instant::now() + node.server.shutdown_timeout;
    node.accepting.cancel();
    node.shutdown.cancel();
    // The deployment drains within the same budget before its engines come down.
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
            .context("the HTTP server's task did not complete")?
            .context("HTTP server failed"),
        Err(_) => {
            warn!(
                timeout = ?node.server.shutdown_timeout,
                "graceful shutdown deadline elapsed; the connections still open close"
            );
            server.abort();
            Ok(())
        }
    };
    if let Some(error) = failed {
        return Err(error);
    }
    served
}

impl Node {
    /// The trace of convergence `config` names (`update_config.trace`), opened the first time a
    /// configuration is read, after which the node's revisions record into it; a trace that does
    /// not open is warned of and the node records nothing.
    fn trace(&self, config: &Config) -> Option<Arc<crate::updates::trace::Trace>> {
        self.trace
            .get_or_init(|| {
                let directory = config.update_config.trace.as_ref()?;
                match crate::updates::trace::Trace::open(directory, &self.deployment) {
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

    /// The deployment's routes while it serves.
    /// Submits the package at `address`, which a command running the executable `image`
    /// named, as the deployment's next package, on trial while `held` is not cancelled
    /// ([`Submission`]), the command's connection `connection` crossing an exec the change takes:
    /// its revision's record once the change ended, or why it was refused.
    pub(crate) async fn submit(
        &self,
        address: String,
        image: PathBuf,
        held: CancellationToken,
        connection: Option<OwnedFd>,
    ) -> Result<Record, String> {
        let package = tokio::task::spawn_blocking(move || Package::read(&address))
            .await
            .map_err(|error| format!("reading the package did not complete: {error}"))?
            .map_err(|error| format!("{error:#}"))?;
        if package.name != self.deployment {
            return Err(format!(
                "the package is named {}, and this daemon serves {}",
                package.name, self.deployment
            ));
        }
        // The same check a start makes: a target is refused while serving exactly when a start
        // with it would be.
        package
            .config
            .validate(&package.stated)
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

    /// The phases of the serving deployment's updates, `None` while it does not serve.
    pub(crate) fn phases(&self) -> Option<tokio::sync::watch::Receiver<Option<(u64, Phase)>>> {
        self.routes().map(|routes| routes.leader.updates.watch())
    }

    fn routes(&self) -> Option<Arc<Routes>> {
        match &*service::lock(&self.serving) {
            Serving::Deployment(routes) => Some(Arc::clone(routes)),
            Serving::Idle | Serving::Starting | Serving::Stopping => None,
        }
    }

    /// The deployment's start, its first apply: the start from nothing to `package`
    /// (`specs/configuration.md` §8).
    ///
    /// A package equal to the one the current revision holds starts that revision as its apply
    /// fixed it, module revisions included, and writes no revision. Any other package is the
    /// next revision: the deployment starts with it directly, and it becomes current once the
    /// deployment serves it; when it does not come up, the revision records why and the
    /// deployment starts with the current revision instead, so a start never makes current a
    /// package that did not serve.
    ///
    /// # Errors
    ///
    /// Fails when the state directory cannot be read or written, when neither the package nor
    /// the current revision comes up, or when the deployment fails to come down.
    async fn start(
        self: Arc<Self>,
        package: Package,
        join: Option<(::service::Listener, ::service::Endpoint)>,
    ) -> Result<()> {
        // A node stopped before its deployment's start began starts nothing and writes no
        // revision; one stopped later abandons the start where it is (`Node::bring_up`).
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
        if let Some(stored) = &stored
            && stored.package.same(&package)
        {
            info!(
                revision = stored.record.revision,
                "the package is the current revision, which starts as its apply fixed it"
            );
            self.revisions
                .started(stored.record.revision, stored.lock.is_some());
            return match Box::pin(self.bring(
                &stored.package,
                stored.record.revision,
                join,
                stored.lock.clone(),
            ))
            .await?
            {
                Some(brought) => self.serve(brought).await,
                None => Ok(()),
            };
        }

        let previous = stored.as_ref().map(|stored| &stored.package);
        let changes =
            proto::reload::changes(previous.map(|previous| &previous.config), &package.config);
        let number = self
            .revisions
            .begin(&package, START, previous, &changes, false)?;
        info!(
            revision = number,
            "the deployment starts with a new revision"
        );
        match Box::pin(self.bring(&package, number, join, None)).await {
            Ok(Some(brought)) => {
                if let Some(modules) = brought.leader.modules() {
                    self.revisions.lock(number, &modules)?;
                }
                self.revisions
                    .converged(number, began.elapsed().as_secs_f64(), KEPT)?;
                self.recorder.serve(number, brought.leader.replicas().len());
                self.observe_revision(number);
                self.serve(brought).await
            }
            Ok(None) => {
                self.revisions.ended(
                    number,
                    Outcome::Abandoned,
                    "the node stopped before the deployment came up".to_owned(),
                    began.elapsed().as_secs_f64(),
                )?;
                Ok(())
            }
            Err(error) => {
                self.revisions.ended(
                    number,
                    Outcome::RolledBack,
                    format!("{error:#}"),
                    began.elapsed().as_secs_f64(),
                )?;
                self.observe_revision(number);
                let Some(stored) = stored else {
                    return Err(error);
                };
                warn!(
                    revision = stored.record.revision,
                    "the package did not come up ({error:#}); the current revision starts"
                );
                self.revisions
                    .started(stored.record.revision, stored.lock.is_some());
                match Box::pin(self.bring(
                    &stored.package,
                    stored.record.revision,
                    None,
                    stored.lock.clone(),
                ))
                .await?
                {
                    Some(brought) => self.serve(brought).await,
                    None => Ok(()),
                }
            }
        }
    }

    /// Brings the deployment of `package`, revision `revision`, up, as its start: its daemon, its
    /// engines (with the module revisions `lock` fixed, or those its apply fixes now), its admin
    /// state and video jobs; `None` when the node stopped first. `join` is the join listener the node bound at
    /// start, or `None` to bind one now for a deployment of several nodes.
    ///
    /// The deployment's daemon starts first and, on a deployment of several nodes, waits until
    /// every other node's daemon joined; its engines and first epoch follow.
    ///
    /// # Errors
    ///
    /// Fails when the daemon or the engines cannot start.
    async fn bring(
        &self,
        package: &Package,
        revision: u64,
        join: Option<(::service::Listener, ::service::Endpoint)>,
        lock: Option<crate::epoch::ModuleSet>,
    ) -> Result<Option<Brought>> {
        let config = package.config.clone();
        let stated = package.stated.clone();
        let name = config.served_model_name().to_owned();
        self.set(Serving::Starting);
        status::node(&self.recorder, NodeState::Starting, &name, None);
        let brought = async {
            // The package's programs are fixed before the rest of the module set, of which the
            // scheduling program is the engines' policy.
            let named = self.named(package, lock).await?;
            Box::pin(self.bring_up(config, stated, revision, join, Some(named))).await
        };
        let brought = Box::pin(brought).await;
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

    /// The module set `package` names, with its programs fixed at the deployment's Build Server
    /// on this node ([`crate::programs::fix`]): `lock`, the set a revision's apply fixed, when the
    /// revision starts again, whose programs keep the revisions it recorded.
    ///
    /// # Errors
    ///
    /// Fails when the Build Server cannot be started or reached, or a program cannot be fixed.
    async fn named(
        &self,
        package: &Package,
        lock: Option<crate::epoch::ModuleSet>,
    ) -> Result<crate::epoch::ModuleSet> {
        // The deployment comes up with the package's options, so the daemon that serves it
        // serves with the package's Build Server settings.
        let fixed = self
            .fix_programs(package, &package.config.build_config, lock.as_ref())
            .await?;
        let named = lock.unwrap_or_else(|| crate::epoch::modules_of(&package.config));
        Ok(crate::epoch::with_programs(
            named,
            &package.config,
            fixed.programs,
        ))
    }

    /// The programs of `package` fixed at the deployment's Build Server on this node, which
    /// serves with `settings`, the settings of the daemon that serves the node, and is started
    /// with them when none serves there (`ensure_build_server`); those `lock` records keep their
    /// revisions. A package of no program needs no Build Server for them.
    ///
    /// # Errors
    ///
    /// As [`Node::named`].
    async fn fix_programs(
        &self,
        package: &Package,
        settings: &build_server::command::Settings,
        lock: Option<&crate::epoch::ModuleSet>,
    ) -> Result<crate::programs::fix::Fixed> {
        if package.config.programs.is_empty() {
            return Ok(crate::programs::fix::Fixed::default());
        }
        let runtime =
            service::RuntimeDirectory::of_user().context("finding the user's runtime directory")?;
        let deployment = self.deployment.clone();
        let package = package.clone();
        let settings = settings.clone();
        let locked = lock.map(|lock| lock.programs.clone()).unwrap_or_default();
        tokio::task::spawn_blocking(move || {
            let socket =
                crate::engine::control::ensure_build_server(&runtime, &deployment, &settings)?;
            crate::programs::fix::fix(&socket, &package, &locked)
                .context("fixing the package's programs")
        })
        .await
        .context("fixing the package's programs did not complete")?
    }

    /// The bring-up of [`Node::bring`].
    async fn bring_up(
        &self,
        config: Config,
        stated: Stated,
        revision: u64,
        join: Option<(::service::Listener, ::service::Endpoint)>,
        lock: Option<crate::epoch::ModuleSet>,
    ) -> Result<Option<Brought>> {
        let token = self.shutdown.clone();
        let identity = config.identity()?;
        let runtime =
            service::RuntimeDirectory::of_user().context("finding the user's runtime directory")?;
        let mut options =
            config.daemon_options(&identity, &self.instance, runtime, &self.deployment);
        let join = match (join, &identity.join) {
            (Some(join), _) => Some(join),
            (None, Some(endpoint)) => Some(Daemon::bind_join(endpoint)?),
            (None, None) => None,
        };
        let join = join.map(|(listener, endpoint)| {
            service::lock(&self.ready).endpoints().join = Some(endpoint.clone());
            options.dist_init_addr = Some(endpoint);
            listener
        });
        // The leader's start waits for the other nodes to join, which blocks.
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
        let (updates, awake) = daemon
            .updater(self.deployment.clone(), self.recorder.clone())
            .context("the leader's daemon commands no engine")?;
        Daemon::advance_updates(Arc::clone(&updates), awake)
            .context("starting the updater's thread")?;
        let leader = tokio::select! {
            leader = Leader::start(&config, &stated, address, &self.instance, updates, self.recorder.clone(), revision, lock) => leader,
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
        // What the daemon itself executes of the package comes up with the engines.
        if let Err(error) = Box::pin(leader.take_start(&config)).await {
            let error = anyhow::Error::from(error)
                .context("taking the package's own options at the deployment's start");
            let stopped = leader.shutdown().await.and(stop_daemon(Some(daemon)).await);
            if let Err(stopped) = stopped {
                warn!("the deployment did not come down after its start failed: {stopped:#}");
            }
            return Err(error);
        }
        let jobs = Arc::new(VideoJobs::new(
            config.video_job_config.clone(),
            token.child_token(),
        ));
        Ok(Some(Brought {
            config,
            stated,
            leader,
            jobs,
            adopted: Vec::new(),
            idle: Vec::new(),
            daemon: Some(daemon),
            token,
            then: None,
        }))
    }

    /// The server every client connection of the node is served by: the client routes, the
    /// limits the node reads requests under, and the registry an exec pauses.
    fn connections(self: &Arc<Self>) -> super::conn::Server {
        super::conn::Server {
            app: self.client_routes(),
            limits: super::conn::Limits::of(&self.server),
            handoff: (*self.handoff).clone(),
        }
    }

    /// Serves the brought-up deployment until it ends: its routes take the node's requests and
    /// its readiness is the node's; an exec hands it to the process's next image. At its end it
    /// drains and comes down; the node then serves no deployment. A deployment handed over in
    /// the middle of a change ends that change first ([`Brought::then`]).
    ///
    /// # Errors
    ///
    /// Fails when the deployment fails to come down.
    async fn serve(self: Arc<Self>, brought: Brought) -> Result<()> {
        let Brought {
            config,
            stated,
            leader,
            jobs,
            adopted,
            idle,
            daemon,
            token,
            then,
        } = brought;
        if let Some(trace) = self.trace(&config) {
            leader.updates.trace_to(trace);
        }
        let name = leader.served_model_name().to_string();
        let programs = Arc::clone(&self).run_programs(&leader);
        // The deployment's registration in Dynamo, when its package states one.
        let sidecar = crate::sidecar::Sidecar::start(
            &config.dynamo_config,
            Arc::clone(&leader),
            Arc::clone(&programs),
        );
        let daemon = Arc::new(Mutex::new(daemon));
        status::watch(&leader, &token);
        crate::updates::entry::make_rooms(&leader, &token);
        // A query of the `span` events reads them from the rings of the deployment's processes.
        self.recorder
            .store()
            .read_spans(Some(Arc::new(crate::leader::DeploymentSpans(
                Arc::downgrade(&leader),
            ))));
        let client = router(
            Arc::clone(&leader),
            Arc::clone(&jobs),
            &config.server_config,
            video_body_limit(&config.media_config, &config.server_config),
            Arc::clone(&self.handoff),
        );
        self.set(Serving::Deployment(Arc::new(Routes {
            client: client.clone(),
            leader: Arc::clone(&leader),
            jobs: Arc::clone(&jobs),
            daemon: Arc::clone(&daemon),
            stated,
            programs: Arc::clone(&programs),
        })));
        {
            let mut ready = service::lock(&self.ready);
            ready.add_storage(&self.deployment);
            ready.report(service::State::Serving);
        }
        info!(deployment = name, "the node serves the deployment");
        status::node(&self.recorder, NodeState::Serving, &name, None);
        let connections = super::conn::Server {
            app: client.clone(),
            limits: super::conn::Limits::of(&config.server_config),
            handoff: (*self.handoff).clone(),
        };
        adopt_streams(adopted, &connections);
        for (descriptor, read_ahead) in idle {
            let connections = connections.clone();
            tokio::spawn(async move {
                if let Err(error) = super::conn::resume(descriptor, read_ahead, connections).await {
                    warn!("a connection handed over by the exec failed: {error:#}");
                }
            });
        }
        if let Some(then) = then {
            let node = Arc::clone(&self);
            tokio::spawn(async move { Box::pin(node.resume(then)).await });
        }

        token.cancelled().await;
        // New requests find no deployment; the requests in flight end within the budget.
        self.set(Serving::Stopping);
        status::node(&self.recorder, NodeState::Stopping, &name, None);
        let drained =
            tokio::time::timeout(config.server_config.shutdown_timeout, leader.drained()).await;
        if drained.is_err() {
            warn!(
                deployment = name,
                "the shutdown budget ran out; requests in flight abort"
            );
        }
        jobs.wait().await;
        let ended = finish(&leader, daemon).await;
        // Dynamo reaches the deployment's workers no more, and the programs end with their
        // states saved, which the next start's instances restore.
        if let Some(sidecar) = sidecar {
            sidecar.stop().await;
        }
        programs.stop().await;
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

    /// Changes the serving deployment to `package`, which `writer` wrote, as one change: the
    /// next revision, executed by its effects and made current once the deployment converged to
    /// it (module documentation). `expected` is the revision the writer read the deployment at
    /// (`If-Match`): a change since refuses this one. `force` applies a target a rollback marked
    /// unavailable.
    ///
    /// Changes converge one after another: one that arrives while another converges waits for
    /// it, and is then compared with what it converged to.
    ///
    /// Returns the revision's record as the change left it: converged or rolled back. A change
    /// that takes an exec does not return to this image: the next image ends it.
    async fn apply(
        &self,
        package: Package,
        writer: &str,
        expected: Option<u64>,
        force: bool,
        submission: Option<&Submission>,
    ) -> Result<Record, Refused> {
        let _turn = self.applying.lock().await;
        let routes = self.routes().ok_or_else(|| {
            Refused::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "the deployment does not serve: no change applies until it does",
            )
        })?;
        let current = self.revisions.current().map_err(Refused::state)?;
        if expected.is_some_and(|expected| Some(expected) != current) {
            return Err(Refused::new(
                StatusCode::PRECONDITION_FAILED,
                format!(
                    "the deployment changed since revision {}: read it again",
                    expected.unwrap_or_default()
                ),
            ));
        }
        let stored = current
            .map(|number| self.revisions.load(number))
            .transpose()
            .map_err(Refused::state)?;
        // The current package again changes nothing unless a kernel or program `latest` now
        // resolves to another revision: every write resolves it anew, and an exec never does.
        // An engine or processing revision it leaves unset stays the serving epoch's.
        let image = submission.and_then(Submission::other_image).cloned();
        if let Some(stored) = &stored
            && stored.package.same(&package)
            && image.is_none()
        {
            // A program installed at the Build Server may have a later revision too.
            let fixed = self
                .fix_programs(&package, &routes.leader.build_settings(), None)
                .await
                .map_err(|error| Refused::new(StatusCode::CONFLICT, format!("{error:#}")))?;
            let locked = stored.lock.as_ref().map(|lock| &lock.programs);
            let reselects = locked != Some(&fixed.programs)
                || routes
                    .leader
                    .reselects(&package.config, fixed.programs)
                    .await
                    .map_err(|error| {
                        Refused::new(
                            super::admin::update_status(&error),
                            format!("{:#}", anyhow::Error::from(error)),
                        )
                    })?;
            if !reselects {
                return Ok(stored.record.clone());
            }
        }
        let previous = stored.as_ref().map(|stored| &stored.package);
        // The revision records what the change does to the deployment as it runs: stating the
        // engine or processing revision the serving epoch runs, or no longer stating it, changes
        // nothing (`Epochs::changes`).
        let changes = routes
            .leader
            .updates
            .epochs()
            .changes(previous.map(|previous| &previous.config), &package.config);
        let number = self
            .revisions
            .begin(&package, writer, previous, &changes, image.is_some())
            .map_err(Refused::state)?;
        Box::pin(self.converge(&routes, number, package, force, submission, image)).await
    }

    /// Converges the deployment to revision `number`, which holds `package`, and records how it
    /// ended.
    ///
    /// A change a command submitted (`submission`) is on trial while the command lives: an
    /// update in flight rolls back when the command ends before it committed, and options that
    /// took effect in place are held for `update_config.trial` and set back to the current
    /// revision's when the command ends meanwhile. With `image`, the command's executable, which
    /// is not the daemon's own, the change takes the slow path: the daemon executes that image
    /// in place ([`crate::exec`]), which converges the rest, its engines of its own build an epoch
    /// beside the serving ones. A change of the daemon's own options, or of storage settings the
    /// storage server takes only at its start, executes the daemon's own image.
    async fn converge(
        &self,
        routes: &Routes,
        number: u64,
        package: Package,
        force: bool,
        submission: Option<&Submission>,
        image: Option<PathBuf>,
    ) -> Result<Record, Refused> {
        let began = Instant::now();
        // The update a change starts is numbered by its revision, which its `log` events of
        // source `update` are labelled by.
        let id = number;
        let leader = &routes.leader;
        let mut phases = leader.updates.watch();
        // The deployment's storage servers take a change of their settings before the engines
        // follow it: a running server takes what it reads when it acts at once, and the rest
        // across the daemons' exec, so the epoch that follows claims servers that serve with the
        // target's settings.
        let serving_storage = leader.storage_settings();
        let target_storage = package.config.storage_settings();
        let storage_changed = serving_storage != target_storage;
        // Once the change's exec happened, the storage servers serve the target's settings.
        let executed = submission.is_some_and(|submission| submission.executed);
        let storage_execs = !executed && serving_storage.restarts(&target_storage);
        let configured = if storage_changed {
            leader.configure_storage(target_storage).await
        } else {
            Ok(())
        };
        // The package's programs are fixed first: the scheduling program among them is the
        // engines' policy, and the others' instances are replaced once the change converged.
        // They are fixed at the Build Server the daemon serves with. A package of other Build
        // Server settings executes the daemon again, whose next image fixes them at the server
        // of those settings once it took the deployment over.
        let serving_build = leader.build_settings();
        let fixed = match configured {
            Ok(()) if package.config.build_config != serving_build => {
                Ok(crate::programs::fix::Fixed::default())
            }
            Ok(()) => self
                .fix_programs(&package, &serving_build, None)
                .await
                .map_err(|error| crate::leader::UpdateError::Refused(format!("{error:#}"))),
            Err(error) => Err(crate::leader::UpdateError::Refused(format!("{error:#}"))),
        };
        let applied = match &fixed {
            // The slow path: the image the change names takes the daemon's options of the target
            // first and converges the rest.
            Ok(_) if image.is_some() || storage_execs => {
                let mut next = service::lock(&leader.replicas()[0].config).clone();
                proto::reload::Reload::take(
                    &mut next,
                    &package.config,
                    proto::reload::Effect::Daemon,
                );
                Ok(Applied::Daemon {
                    config: Box::new(next),
                })
            }
            Ok(fixed) => {
                Box::pin(leader.apply(
                    package.config.clone(),
                    package.stated.clone(),
                    force,
                    id,
                    number,
                    fixed.programs.clone(),
                ))
                .await
            }
            Err(error) => Err(crate::leader::UpdateError::Refused(error.to_string())),
        };
        let held = submission.map(|submission| submission.held.clone());
        let ended = match applied {
            Ok(Applied::Unchanged) => Ok(()),
            Ok(Applied::InPlace) => match &held {
                Some(held) => Box::pin(self.hold(routes, &package, number, held)).await,
                None => Ok(()),
            },
            Ok(Applied::Update(_)) => {
                // The update runs on by itself and commits at its trial's end, or rolls back;
                // the end of the command that submitted it rolls it back.
                loop {
                    phases.borrow_and_update();
                    match leader.updates.phase_of(id) {
                        Some(Phase::Committed) => break Ok(()),
                        Some(Phase::RolledBack | Phase::Abandoned) | None => {
                            let reason = leader
                                .updates
                                .status()
                                .and_then(|update| update.failure)
                                .map_or_else(
                                    || "the update did not commit".to_owned(),
                                    |failure| format!("{}: {}", failure.kind, failure.reason),
                                );
                            break Err(Refused::new(StatusCode::CONFLICT, reason));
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
                            break Err(Refused::new(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "the updater ended before the update did",
                            ));
                        },
                        () = interrupted => {
                            leader.updates.rollback(proto::admin::Failure::new(
                                proto::admin::FailureKind::Decision,
                                INTERRUPTED.to_owned(),
                            ));
                            break Err(Refused::new(StatusCode::CONFLICT, INTERRUPTED));
                        }
                    }
                }
            }
            // The daemon's own options: the next image serves them and ends the change. An exec
            // that could not start leaves the deployment as it was.
            Ok(Applied::Daemon { config }) => {
                let image = crate::exec::Image::Path(
                    image.unwrap_or_else(|| PathBuf::from(crate::supervision::RUNNING_IMAGE)),
                );
                let connection = submission
                    .and_then(|submission| submission.connection.as_ref())
                    .map(OwnedFd::try_clone)
                    .transpose();
                let executed =
                    match connection {
                        Ok(connection) => {
                            Box::pin(self.exec(
                                routes,
                                Some(*config),
                                Some(crate::exec::Then {
                                    revision: number,
                                    force,
                                }),
                                image,
                                connection,
                            ))
                            .await
                        }
                        Err(error) => Err(anyhow::Error::new(error)
                            .context("duplicating the command's connection")),
                    };
                match executed {
                    Ok(never) => match never {},
                    Err(error) => Err(Refused::new(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("the daemon could not execute its next image: {error:#}"),
                    )),
                }
            }
            Err(error) => Err(Refused::new(
                super::admin::update_status(&error),
                format!("{:#}", anyhow::Error::from(error)),
            )),
        };
        // A change that did not converge leaves the storage servers with the serving settings.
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
            Ok(()) => {
                let fixed = fixed.unwrap_or_default();
                if let Some(mut modules) = leader.modules() {
                    // A change of the leader's programs alone moves no engine.
                    modules.programs = fixed.programs.clone();
                    self.revisions
                        .lock(number, &modules)
                        .map_err(Refused::state)?;
                }
                routes.programs.set_current(Current {
                    revision: number,
                    package: package.clone(),
                });
                routes.programs.replace(&fixed.loaded).await;
                Self::run_kv(leader, &fixed.loaded).await;
                self.observe_modules(leader, number).await;
                self.revisions.converged(number, seconds, KEPT)
            }
            Err(refused) => self.revisions.ended(
                number,
                Outcome::RolledBack,
                refused.message.clone(),
                seconds,
            ),
        };
        recorded.map_err(Refused::state)?;
        match &ended {
            Ok(()) => {
                self.recorder.serve(number, leader.replicas().len());
                self.observe_revision(number);
            }
            Err(_) => self.observe_revision(number),
        }
        ended?;
        self.revisions.record(number).map_err(Refused::state)
    }

    /// Holds options `package` took in place on trial while the command that submitted them
    /// lives, for `update_config.trial`: `Ok` once the trial passed; once the command ended
    /// first, the current revision's options are applied again in place and the change did not
    /// converge.
    async fn hold(
        &self,
        routes: &Routes,
        package: &Package,
        number: u64,
        held: &CancellationToken,
    ) -> Result<(), Refused> {
        let trial = package.config.update_config.trial;
        tokio::select! {
            () = tokio::time::sleep(trial) => return Ok(()),
            () = held.cancelled() => {}
        }
        let current = self.revisions.current().map_err(Refused::state)?;
        if let Some(current) = current {
            let stored = self.revisions.load(current).map_err(Refused::state)?;
            let programs = stored.lock.map(|lock| lock.programs).unwrap_or_default();
            let restored = Box::pin(routes.leader.apply(
                stored.package.config,
                stored.package.stated,
                true,
                number,
                current,
                programs,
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
        Err(Refused::new(StatusCode::CONFLICT, INTERRUPTED))
    }

    /// Executes `image` with the deployment handed over ([`crate::exec::exec`]): the next image
    /// serves with `config`, or the serving options when unset, and ends `then`, following it on
    /// the command's connection `commanded`. A forward exec keeps this process's own image open
    /// for the next image, which executes it again on a refusal or a rollback.
    ///
    /// Returns only when the exec could not start, before anything stopped.
    ///
    /// # Errors
    ///
    /// Why the exec could not start.
    async fn exec(
        &self,
        routes: &Routes,
        config: Option<Config>,
        then: Option<crate::exec::Then>,
        image: crate::exec::Image,
        commanded: Option<OwnedFd>,
    ) -> anyhow::Result<std::convert::Infallible> {
        let listeners = {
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
            [
                duplicate(&held[0])?,
                duplicate(&held[1])?,
                duplicate(&held[2])?,
            ]
        };
        let previous = match &image {
            crate::exec::Image::Path(_) => Some(OwnedFd::from(
                std::fs::File::open(crate::supervision::RUNNING_IMAGE)
                    .context("opening this daemon's own image")?,
            )),
            crate::exec::Image::Previous(_) => None,
        };
        let node = crate::exec::Node {
            daemon: Arc::clone(&routes.daemon),
            handoff: Arc::clone(&self.handoff),
            listeners,
            commanded,
            instance: self.instance.clone(),
            deployment: self.deployment.clone(),
            stated: routes.stated.clone(),
        };
        crate::exec::exec(
            node,
            &routes.leader,
            &routes.jobs,
            config,
            then,
            image,
            previous,
        )
        .await
    }

    /// Ends the change the exec that handed the deployment to this image serves, following it
    /// on the connection of the command that submitted it when that crossed the exec.
    ///
    /// - The image the exec executed refused the handoff, and this image, the one before it,
    ///   went on as it was: the change ends rolled back, naming why.
    /// - Otherwise this image serves the change's daemon options. The deployment's Build Server
    ///   serves with this image's settings first ([`Node::serve_build_server`]), the replica's
    ///   standby starts, and the rest of the change converges, on trial while the command lives:
    ///   on the slow path an epoch update to engines of this image's build. A change that
    ///   needed no update of the engines is held on trial for `update_config.trial`.
    /// - A change that converged commits: the previous image is released. One that did not
    ///   executes the previous image again with the current revision's options, which adopts the
    ///   earlier engines.
    async fn resume(self: Arc<Self>, then: Then) {
        let Then {
            then:
                crate::exec::Then {
                    revision: number,
                    force,
                },
            refused,
            commanded,
            previous,
        } = then;
        let _turn = self.applying.lock().await;
        let mut command = commanded.and_then(|descriptor| {
            super::command::Following::resume(descriptor, self.phases())
                .inspect_err(|error| warn!("the command's connection does not go on: {error:#}"))
                .ok()
        });
        let began = Instant::now();
        let ended: Result<Record, Refused> = match refused {
            Some(reason) => {
                let message = format!("the next image refused the deployment: {reason}");
                let recorded = self
                    .revisions
                    .ended(
                        number,
                        Outcome::RolledBack,
                        message.clone(),
                        began.elapsed().as_secs_f64(),
                    )
                    .map_err(Refused::state);
                self.observe_revision(number);
                recorded.and(Err(Refused::new(StatusCode::CONFLICT, message)))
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
        // The commit releases the previous image; a rollback executes it again.
        let (true, Some(previous)) = (rolled_back, previous) else {
            return;
        };
        let current = self
            .revisions
            .current()
            .and_then(|current| current.context("the deployment has no current revision"))
            .and_then(|current| self.revisions.load(current));
        let (Some(routes), Ok(current)) = (self.routes(), current) else {
            warn!("the previous image cannot be executed again: the deployment does not serve");
            return;
        };
        info!(
            revision = number,
            "the change rolled back: the daemon executes its previous image again"
        );
        let executed = Box::pin(self.exec(
            &routes,
            Some(current.package.config),
            None,
            crate::exec::Image::Previous(previous),
            None,
        ))
        .await;
        match executed {
            Ok(never) => match never {},
            Err(error) => warn!("the previous image could not be executed again: {error:#}"),
        }
    }

    /// The convergence [`Node::resume`] runs for revision `number`, forced as its writer forced
    /// it, on trial while `command` lives.
    async fn converge_after_exec(
        &self,
        number: u64,
        force: bool,
        command: Option<&super::command::Following>,
    ) -> Result<Record, Refused> {
        let routes = self.routes().ok_or_else(|| {
            Refused::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "the deployment does not serve",
            )
        })?;
        let began = Instant::now();
        if let Err(error) = self.serve_build_server(&routes.leader).await {
            let message = format!(
                "the deployment's Build Server does not serve with this daemon's settings: \
                 {error:#}"
            );
            self.revisions
                .ended(
                    number,
                    Outcome::RolledBack,
                    message.clone(),
                    began.elapsed().as_secs_f64(),
                )
                .map_err(Refused::state)?;
            self.observe_revision(number);
            return Err(Refused::new(StatusCode::INTERNAL_SERVER_ERROR, message));
        }
        // The standby resolves its engine at the server of this image's settings.
        routes.leader.replicas()[0].start_standby();
        let stored = self.revisions.load(number).map_err(Refused::state)?;
        let held = command.map_or_else(CancellationToken::new, super::command::Following::held);
        let submission = Submission {
            held: held.clone(),
            image: None,
            connection: None,
            executed: true,
        };
        let trial = stored.package.config.update_config.trial;
        let converged = Box::pin(self.converge(
            &routes,
            number,
            stored.package,
            force,
            Some(&submission),
            None,
        ))
        .await;
        let record = converged?;
        // A change that needed no update of the engines is the exec alone: it is held on trial
        // while the command lives, as options taken in place are.
        if routes.leader.updates.phase_of(number).is_none() {
            tokio::select! {
                () = tokio::time::sleep(trial) => {}
                () = held.cancelled() => {
                    let seconds = began.elapsed().as_secs_f64();
                    self.revisions
                        .ended(number, Outcome::RolledBack, INTERRUPTED.to_owned(), seconds)
                        .map_err(Refused::state)?;
                    self.observe_revision(number);
                    return Err(Refused::new(StatusCode::CONFLICT, INTERRUPTED));
                }
            }
        }
        Ok(record)
    }

    /// Has the deployment's Build Server on this node serve with the settings this daemon serves
    /// with ([`Leader::build_settings`]), stopping a server of other settings and starting it
    /// again with them (`ensure_build_server`): what the image after an exec does once it
    /// serves, since the server served the image before it until the exec. A start from a
    /// `source` tree installs the tree's packages before the server serves, which takes minutes
    /// while the deployment serves on.
    ///
    /// # Errors
    ///
    /// Fails when the server cannot be stopped or started.
    async fn serve_build_server(&self, leader: &Leader) -> Result<()> {
        let settings = leader.build_settings();
        let deployment = self.deployment.clone();
        tokio::task::spawn_blocking(move || {
            let runtime = service::RuntimeDirectory::of_user()
                .context("finding the user's runtime directory")?;
            crate::engine::control::ensure_build_server(&runtime, &deployment, &settings).map(drop)
        })
        .await
        .context("starting the deployment's Build Server did not complete")?
    }

    /// The programs of the revision that serves, which start in the background
    /// ([`Node::start_programs`]) so the deployment serves at once, and the task that writes
    /// their outputs through [`Node::apply`].
    fn run_programs(self: Arc<Self>, leader: &Arc<Leader>) -> Arc<Programs> {
        let (outputs, written) = tokio::sync::mpsc::unbounded_channel();
        let states = States::new(self.revisions.program_state());
        let stored = self.revisions.current().and_then(|current| {
            current
                .map(|number| self.revisions.load(number))
                .transpose()
        });
        let (current, lock) = match stored {
            Ok(Some(stored)) => {
                let current = Current {
                    revision: stored.record.revision,
                    package: stored.package,
                };
                (current, stored.lock)
            }
            Ok(None) | Err(_) => {
                if let Err(error) = &stored {
                    warn!("the current revision does not read, so no program runs: {error:#}");
                }
                let package = Package::of(&self.deployment, crate::config::Config::default())
                    .unwrap_or_else(|_| unreachable!("the default configuration prints"));
                let current = Current {
                    revision: 0,
                    package,
                };
                (current, None)
            }
        };
        let package = current.package.clone();
        // A control program steps on a blocking thread, which waits here while the engines
        // measure what a kernel generation would take of their devices.
        let measuring = Arc::clone(leader);
        let measure: crate::programs::Measure = Arc::new(move |target| {
            let rooms = tokio::runtime::Handle::current()
                .block_on(measuring.rooms(target))
                .map_err(|error| format!("{:#}", anyhow::Error::from(error)))?;
            Ok(rooms
                .into_iter()
                .map(|room| program::Room {
                    gpu: room.gpu.iter().map(|byte| format!("{byte:02x}")).collect(),
                    extra_bytes: room.extra,
                    room_bytes: room.room,
                    kv_pages: room.kv_units,
                })
                .collect())
        });
        let programs = Arc::new(Programs::new(
            self.recorder.store().clone(),
            states,
            current,
            outputs,
            Arc::clone(leader.router()),
            measure,
            Arc::clone(leader.updates.epochs()),
        ));
        tokio::spawn(Arc::clone(&self).start_programs(
            Arc::clone(leader),
            Arc::clone(&programs),
            package,
            lock,
        ));
        tokio::spawn(Self::read_kv(Arc::clone(leader), Arc::clone(&programs)));
        tokio::spawn(self.write_outputs(written));
        programs
    }

    /// Starts `package`'s programs with the revisions `lock` recorded: the control and routing
    /// programs here, the KV program at the Storage Servers; then states the replicas' modules.
    /// It holds the turn of a change, so a change that arrives meanwhile replaces the programs
    /// after they started. A program that cannot be fixed or started is recorded, and the
    /// deployment serves without it.
    async fn start_programs(
        self: Arc<Self>,
        leader: Arc<Leader>,
        programs: Arc<Programs>,
        package: Package,
        lock: Option<crate::epoch::ModuleSet>,
    ) {
        let _turn = self.applying.lock().await;
        // A deployment that came down meanwhile starts no program.
        if programs.ended().is_cancelled() {
            return;
        }
        // The programs run at the Build Server the daemon serves with, which after an exec is the
        // next image's own, whatever the current revision's package states.
        let fixed = match self
            .fix_programs(&package, &leader.build_settings(), lock.as_ref())
            .await
        {
            Ok(fixed) => fixed,
            Err(error) => {
                warn!("the deployment's programs do not run: {error:#}");
                crate::programs::fix::Fixed::default()
            }
        };
        programs.replace(&fixed.loaded).await;
        Self::run_kv(&leader, &fixed.loaded).await;
        self.observe_modules(&leader, programs.current().revision)
            .await;
    }

    /// Has every node's Storage Server run the KV program among `loaded`, or none; a failure is
    /// logged, the deployment serves on with the servers' default rules.
    async fn run_kv(leader: &Leader, loaded: &[crate::programs::Loaded]) {
        if let Err(error) = leader.set_kv_program(Programs::kv(loaded)).await {
            warn!("the Storage Servers do not run the KV program: {error:#}");
        }
    }

    /// Reads what the Storage Servers recorded of the KV program into the observation store,
    /// every [`KV_RECORDS`], until the programs end.
    async fn read_kv(leader: Arc<Leader>, programs: Arc<Programs>) {
        let ended = programs.ended();
        loop {
            tokio::select! {
                () = ended.cancelled() => return,
                () = tokio::time::sleep(KV_RECORDS) => {}
            }
            match leader.kv_records().await {
                Ok(records) => {
                    for (host, record) in records {
                        programs.record(&host, record);
                    }
                }
                Err(error) => warn!("reading the KV program's records failed: {error:#}"),
            }
        }
    }

    /// States the modules each replica of `leader` runs at revision `revision`, with where they
    /// came from (`crate::origins`); a failure is logged, the deployment serves on.
    async fn observe_modules(&self, leader: &Leader, revision: u64) {
        let replicas: Vec<(usize, crate::epoch::ModuleSet)> = leader
            .replicas()
            .iter()
            .filter_map(|replica| {
                service::lock(&replica.served)
                    .as_ref()
                    .map(|served| (replica.ordinal, served.modules.clone()))
            })
            .collect();
        let store = self.recorder.store().clone();
        let origins = Arc::clone(&self.origins);
        let deployment = self.deployment.clone();
        let recorded = tokio::task::spawn_blocking(move || {
            let runtime = service::RuntimeDirectory::of_user()
                .context("finding the user's runtime directory")?;
            let socket = build_server::socket(&runtime, &deployment)
                .context("finding the deployment's Build Server")?;
            origins.record(&store, revision, &socket, &replicas)
        })
        .await;
        match recorded {
            Ok(Ok(())) => {}
            Ok(Err(error)) => warn!("the replicas' modules are not recorded: {error:#}"),
            Err(error) => warn!("recording the replicas' modules did not complete: {error}"),
        }
    }

    /// Writes the control programs' outputs, each as a change [`Node::apply`] makes with the
    /// program as its writer, until no program writes any more. An output is merged option by
    /// option into the revision that serves when it is applied ([`crate::programs::merge`]), and
    /// refused without a revision when it does not validate; the program learns either way.
    async fn write_outputs(
        self: Arc<Self>,
        mut written: tokio::sync::mpsc::UnboundedReceiver<Output>,
    ) {
        while let Some(output) = written.recv().await {
            let result = Box::pin(self.write_output(&output)).await;
            let _ = output.done.send(result);
        }
    }

    /// One output's change: the revision it converged to, or why it was refused or did not
    /// converge.
    async fn write_output(&self, output: &Output) -> Result<u64, String> {
        // Another writer may move the deployment between the merge and the apply, which refuses
        // the change as written against a stale revision: it is merged again with the new one.
        loop {
            let current = self
                .revisions
                .current()
                .map_err(|error| format!("{error:#}"))?;
            let stored = current
                .map(|number| self.revisions.load(number))
                .transpose()
                .map_err(|error| format!("{error:#}"))?
                .ok_or("the deployment has no revision to change")?;
            let merged =
                crate::programs::merge(&output.input, &output.output, &stored.package.config)
                    .map_err(|error| format!("the output does not merge: {error:#}"))?;
            let current_state = Current {
                revision: stored.record.revision,
                package: stored.package.clone(),
            };
            let json = serde_json::to_value(&merged)
                .map_err(|error| format!("the output has no JSON form: {error}"))?;
            // Refused by the validation a start runs, the output writes no revision.
            let epochs = self
                .routes()
                .map(|routes| Arc::clone(routes.leader.updates.epochs()))
                .unwrap_or_default();
            crate::programs::validate(&current_state, &epochs, &program::Config(json), None)?;
            let package = stored
                .package
                .with_config(merged)
                .map_err(|error| format!("{error:#}"))?;
            match self
                .apply(package, &output.writer, current, false, None)
                .await
            {
                Ok(record) => return Ok(record.revision),
                Err(refused) if refused.status == StatusCode::PRECONDITION_FAILED => continue,
                Err(refused) => return Err(refused.message),
            }
        }
    }

    /// Records how revision `number`'s change ended as a `revision` event of the observation
    /// store: its writer as a label, and its record's fields (the changed options, their effect,
    /// its result, reason and duration), so a program reads whether its write held.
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
        let labels = [(crate::observation::WRITER.to_owned(), record.writer.clone())].into();
        self.recorder
            .store()
            .append(Kind::Revision, labels, fields, number);
    }

    /// The client API: the serving deployment's routes, or `503` while none serves.
    fn client_routes(self: &Arc<Self>) -> Router {
        let mut routes = Router::new()
            .fallback(dispatch_client)
            .with_state(Arc::clone(self));
        if let Some(key) = &self.server.api_key {
            let key: Arc<str> = Arc::from(key.as_str());
            // A deployment's own routes check the key themselves.
            routes = routes.route_layer(from_fn(move |request: Request, next: Next| {
                middleware::require_api_key(Arc::clone(&key), request, next)
            }));
        }
        routes
    }

    /// The admin socket's two endpoints: the deployment's policy, and its observation store.
    /// Any other path is not found.
    fn admin_routes(self: &Arc<Self>) -> Router {
        Router::new()
            .route("/admin/query", get(query).post(query))
            .with_state(Arc::clone(self))
    }
}

/// `/admin/query`'s parameters: the SQL statement, over the tables `stats` and `events`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryParameters {
    q: String,
}

/// `GET /admin/query?q=<SQL>`, or `POST` with the same parameter form-encoded in the body (as the
/// Prometheus HTTP API takes a long query): the statement's rows over the observation store,
/// as JSON by default, as an Arrow IPC stream for `Accept: application/vnd.apache.arrow.stream`,
/// or, for `Accept: text/event-stream`, as a stream of the statement's rows over every `events`
/// row appended from now on, resumed after `Last-Event-ID`. A statement that does not plan is
/// answered `400`.
async fn query(State(node): State<Arc<Node>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let accept = parts
        .headers
        .get(header::ACCEPT)
        .and_then(|value| value.to_str().ok());
    let format = Format::negotiate(accept);
    let after = parts
        .headers
        .get("last-event-id")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok());
    let parameters = if parts.method == axum::http::Method::POST {
        let body = match axum::body::to_bytes(body, node.server.max_request_body).await {
            Ok(body) => body,
            Err(error) => {
                return Refused::new(StatusCode::BAD_REQUEST, error.to_string()).into_response();
            }
        };
        serde_urlencoded::from_bytes::<QueryParameters>(&body).map_err(|error| error.to_string())
    } else {
        serde_urlencoded::from_str::<QueryParameters>(parts.uri.query().unwrap_or_default())
            .map_err(|error| error.to_string())
    };
    let sql = match parameters {
        Ok(parameters) => parameters.q,
        Err(error) => {
            return Refused::new(
                StatusCode::BAD_REQUEST,
                format!("`/admin/query` takes the statement as `q`: {error}"),
            )
            .into_response();
        }
    };
    let content = [(
        header::CONTENT_TYPE,
        HeaderValue::from_static(format.media()),
    )];
    match format {
        Format::Sse => match node.recorder.store().subscribe(&sql, after).await {
            Ok(stream) => (content, axum::body::Body::from_stream(stream)).into_response(),
            Err(error) => Refused::new(StatusCode::BAD_REQUEST, error.to_string()).into_response(),
        },
        Format::Json | Format::Ipc => {
            let encoded = match node.recorder.store().query(&sql).await {
                Ok(rows) if format == Format::Json => rows.json(),
                Ok(rows) => rows.ipc(),
                Err(error) => {
                    return Refused::new(StatusCode::BAD_REQUEST, error.to_string())
                        .into_response();
                }
            };
            match encoded {
                Ok(bytes) => (content, bytes).into_response(),
                Err(error) => Refused::state(anyhow::Error::new(error)).into_response(),
            }
        }
    }
}

/// Serves the responses the process's previous image handed over: each connection writes the
/// bytes the previous image did not write and goes on with the resumed body, through the
/// deployment's client routes.
fn adopt_streams(adopted: Vec<crate::exec::streams::Adopted>, server: &super::conn::Server) {
    for stream in adopted {
        let server = server.clone();
        tokio::spawn(async move {
            let request_id = stream.request_id.clone();
            let frozen_at_ns = stream.frozen_at_ns;
            let adopted = request_id.clone();
            let ended = request_id.clone();
            // The adoption is recorded here and nowhere else: this process serves the response,
            // and the moment it records is the one before its first frame of its own. The
            // record of the response's end names the response, not the connection this process
            // may go on serving.
            let error = super::conn::adopt(
                stream.descriptor,
                stream.http,
                stream.body,
                server,
                move || crate::exec::streams::adopted(&adopted, frozen_at_ns),
                move || crate::exec::streams::finished(&ended),
            )
            .await
            .err();
            if let Some(error) = error {
                warn!(%request_id, %error, "a connection of the handoff ended");
            }
        });
    }
}

/// Ends the serving of the deployment: shuts its engines down and stops its daemon, whose
/// storage server releases the deployment's storage on this node with it.
///
/// # Errors
///
/// The first failure of the steps.
async fn finish(leader: &Arc<Leader>, daemon: Arc<Mutex<Option<Daemon>>>) -> Result<()> {
    let stopped = leader.shutdown().await;
    let daemon = service::lock(&daemon).take();
    stopped.and(stop_daemon(daemon).await)
}

/// Runs the daemon's `start` until its service runs, or until `token` is cancelled: the stop
/// then ends the start where it waits (for the deployment's other nodes on the leader, for the
/// leader's welcome on a member), and this returns `None` once the start's thread ended, after a
/// daemon that came up meanwhile stopped. Waiting for the thread keeps a stopped node from
/// leaving a blocked start behind, which its runtime's end would wait for.
///
/// # Errors
///
/// Fails with the start's failure, or when a daemon that came up does not stop.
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

/// Stops a deployment's daemon, ending every process it supervises.
async fn stop_daemon(daemon: Option<Daemon>) -> Result<()> {
    tokio::task::spawn_blocking(move || match daemon {
        Some(mut daemon) => daemon.stop(),
        None => Ok(()),
    })
    .await
    .context("the daemon's stop did not complete")?
}

/// The client API: the serving deployment's routes, or `503` while none serves.
async fn dispatch_client(State(node): State<Arc<Node>>, request: Request) -> Response {
    let routes = node.routes().map(|routes| routes.client.clone());
    serve_routes(routes, request).await
}

/// `request` through `routes`, or `503` while no deployment serves.
async fn serve_routes(routes: Option<Router>, request: Request) -> Response {
    match routes {
        Some(routes) => match routes.oneshot(request).await {
            Ok(response) => response,
            Err(never) => match never {},
        },
        None => ApiError::service_unavailable(
            "no_deployment",
            "the node serves no deployment: it starts or stops its deployment",
        )
        .into_response(),
    }
}

#[cfg(test)]
mod tests {

    use tokio::io::{AsyncRead, AsyncReadExt as _, AsyncWrite, AsyncWriteExt as _};

    use super::*;

    /// Sends `head` and `body` on `stream` and reads the whole response, which the server ends
    /// by closing the connection the request asked it to close.
    async fn exchange(
        mut stream: impl AsyncRead + AsyncWrite + Unpin,
        head: &str,
        body: &[u8],
    ) -> (String, Vec<u8>) {
        stream.write_all(head.as_bytes()).await.unwrap();
        stream.write_all(body).await.unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .unwrap();
        let head = String::from_utf8(response[..split].to_vec()).unwrap();
        (head, response[split + 4..].to_vec())
    }

    /// A node serves its admin API and the command's socket: a package a start would refuse,
    /// or one of another name, is refused there and writes no revision; the observation store
    /// answers SQL.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_refuses_what_a_start_refuses() {
        let leader = Arc::new(crate::test_support::served_engine(
            crate::test_support::CHAT,
        ));
        let config = service::lock(&leader.replicas()[0].config).clone();
        let package = Package::of("sim", config.clone()).unwrap();

        let state = tempfile::tempdir().unwrap();
        let revisions = Arc::new(Revisions::open(state.path().join("sim")).unwrap());
        let changes = proto::reload::changes(None, &package.config);
        let first = revisions
            .begin(&package, START, None, &changes, false)
            .unwrap();
        revisions.converged(first, 0.0, KEPT).unwrap();

        let runtime = tempfile::tempdir().unwrap();
        let runtime = service::RuntimeDirectory::within(runtime.path()).unwrap();
        let instance = service::Instance::create(&runtime, "daemon").unwrap();
        let listener = Listener::bind(&crate::config::AdminConfig::default())
            .await
            .unwrap();
        let admin = super::super::admin::Listener::bind(instance.path()).unwrap();
        let socket = instance.path().join("admin.sock");
        let shutdown = CancellationToken::new();
        let jobs = Arc::new(VideoJobs::new(
            config.video_job_config.clone(),
            shutdown.child_token(),
        ));
        let recorder = leader.recorder().clone();
        let brought = Brought {
            config: config.clone(),
            stated: package.stated.clone(),
            leader,
            jobs,
            adopted: Vec::new(),
            idle: Vec::new(),
            daemon: None,
            token: shutdown.clone(),
            then: None,
        };
        let start = Start {
            options: config.clone(),
            deployment: "sim".to_owned(),
            revisions: Arc::clone(&revisions),
            recorder: recorder.clone(),
            ready: Ready::new(None, instance.path()),
            instance,
            shutdown: shutdown.clone(),
        };
        let deployment = crate::test_support::unique_deployment();
        let command = crate::http::command::Listener::bind(&deployment).unwrap();
        let node = tokio::spawn(run(
            start,
            listener,
            admin,
            command,
            First::Serving(Box::new(brought)),
        ));
        let connect = || async {
            loop {
                if let Ok(stream) = tokio::net::UnixStream::connect(&socket).await {
                    break stream;
                }
                tokio::task::yield_now().await;
            }
        };

        // The node's deployment serving is a `log` event of the node's, which the observation
        // store answers once the deployment serves.
        loop {
            let (head, body) = exchange(
                connect().await,
                "GET /admin/query?q=SELECT%20fields%5B'state'%5D%20AS%20state%20FROM%20events%20\
                 WHERE%20kind%20%3D%20'log'%20AND%20labels%5B'source'%5D%20%3D%20'node' \
                 HTTP/1.1\r\nhost: node\r\nconnection: close\r\n\r\n",
                b"",
            )
            .await;
            assert!(head.starts_with("HTTP/1.1 200"), "{head}");
            let rows: serde_json::Value = serde_json::from_slice(&body).unwrap();
            if rows == serde_json::json!([{ "state": "serving" }]) {
                break;
            }
            assert_eq!(rows, serde_json::json!([]), "{rows}");
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        // A package a start refuses is refused while serving, through the command's socket,
        // and writes no revision; so is a package of another name.
        let mut invalid = config.clone();
        invalid.mem_fraction_static = 2.0;
        let crates = tempfile::tempdir().unwrap();
        for (name, options) in [("sim", &invalid), ("other", &config)] {
            let directory = crates.path().join(name);
            Package::of(name, options.clone())
                .unwrap()
                .write(&directory)
                .unwrap();
            std::fs::create_dir_all(directory.join("src")).unwrap();
            std::fs::write(directory.join("src/main.rs"), "fn main() {}\n").unwrap();
            let mut manifest = std::fs::read_to_string(directory.join("Cargo.toml")).unwrap();
            manifest.push_str("\n[workspace]\n");
            std::fs::write(directory.join("Cargo.toml"), manifest).unwrap();

            let stream = tokio::net::UnixStream::connect(
                super::super::command::socket(&deployment).unwrap(),
            )
            .await
            .unwrap();
            let (reader, mut writer) = stream.into_split();
            let submit = super::super::command::Submit::Package {
                address: directory.to_string_lossy().into_owned(),
                image: std::path::PathBuf::from("/proc/self/exe"),
            };
            let mut line = serde_json::to_vec(&submit).unwrap();
            line.push(b'\n');
            writer.write_all(&line).await.unwrap();
            let mut answer = String::new();
            tokio::io::AsyncBufReadExt::read_line(
                &mut tokio::io::BufReader::new(reader),
                &mut answer,
            )
            .await
            .unwrap();
            let report: super::super::command::Report = serde_json::from_str(&answer).unwrap();
            let super::super::command::Report::Ended {
                record: None,
                refused: Some(refused),
            } = report
            else {
                panic!("{name}: {report:?}");
            };
            let named = if name == "sim" {
                "mem_fraction_static"
            } else {
                "named other"
            };
            assert!(refused.contains(named), "{name}: {refused}");
        }
        assert_eq!(revisions.current().unwrap(), Some(1));

        // The observation store answers SQL over its two tables, in a GET's query or a POST's
        // form; a statement that does not plan is refused.
        let form = b"q=SELECT+name+FROM+stats";
        let (head, _) = exchange(
            connect().await,
            &format!(
                "POST /admin/query HTTP/1.1\r\nhost: node\r\nconnection: close\r\n\
                 content-type: application/x-www-form-urlencoded\r\ncontent-length: {}\r\n\r\n",
                form.len()
            ),
            form,
        )
        .await;
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        let (head, _) = exchange(
            connect().await,
            "GET /admin/query?q=SELECT%20nothing%20FROM%20nowhere HTTP/1.1\r\n\
             host: node\r\nconnection: close\r\n\r\n",
            b"",
        )
        .await;
        assert!(head.starts_with("HTTP/1.1 400"), "{head}");

        // The admin socket serves those two endpoints alone: the routes they replace are not
        // found, the deployment serving or not.
        for route in [
            "GET /admin/status",
            "GET /admin/events",
            "POST /admin/pause_generation",
            "POST /admin/restart",
            "POST /admin/profile",
            "GET /metrics",
        ] {
            let (head, _) = exchange(
                connect().await,
                &format!("{route} HTTP/1.1\r\nhost: node\r\nconnection: close\r\n\r\n"),
                b"",
            )
            .await;
            assert!(head.starts_with("HTTP/1.1 404"), "{route}: {head}");
        }

        shutdown.cancel();
        node.await.unwrap().unwrap();
    }
}
