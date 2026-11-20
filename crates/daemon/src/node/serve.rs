//! The node server: what one daemon process serves on its listeners, whether it starts a
//! package directly or adopts a deployment handed across an exec (`super::handoff`).

use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::{Next, from_fn};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use futures::future::BoxFuture;
use proto::admin::Phase;
use serde::Deserialize;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt as _;
use tracing::{info, warn};

use super::handoff::{self, Change, ExecContext, Resumed};
use super::status::{self, NodeState};
use super::streams::{self, Takeover};
use crate::api::openai::ApiError;
use crate::config::{AdminConfig, Config, ServerConfig, Stated};
use crate::controllers::{Controllers, Output};
use crate::http::command::CommandService;
use crate::http::handlers::video_jobs::VideoJobs;
use crate::http::handoff::Handoff;
use crate::http::listener::{Listener, ListenerHandoff};
use crate::http::{Ready, create_instance, middleware, router, video_body_limit};
use crate::leader::{DeploymentSpans, Leader};
use crate::observation::probes;
use crate::observation::record::Recorder;
use crate::observation::{Format, Kind};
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

/// What the node serves.
enum Serving {
    Idle,
    Starting,
    Deployment(Arc<Routes>),
    Stopping,
}

/// A serving deployment: its client API's routes and what applies a change to it.
pub(crate) struct Routes {
    client: Router,
    leader: Arc<Leader>,
    jobs: Arc<VideoJobs>,
    daemon: Arc<Mutex<Option<Daemon>>>,
    stated: Stated,
    controllers: Arc<Controllers>,
}

/// A deployment brought up and not yet served.
pub(crate) struct Deployment {
    pub(crate) config: Config,
    pub(crate) stated: Stated,
    pub(crate) leader: Arc<Leader>,
    pub(crate) jobs: Arc<VideoJobs>,
    pub(crate) adopted: Vec<Takeover>,
    pub(crate) idle: Vec<(OwnedFd, Vec<u8>)>,
    pub(crate) daemon: Option<Daemon>,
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
    pub(crate) shutdown: CancellationToken,
}

/// The node's state.
pub(crate) struct Node {
    server: ServerConfig,
    address: AdminConfig,
    deployment: String,
    revisions: Arc<Revisions>,
    recorder: Recorder,
    instance: PathBuf,
    ready: Mutex<Ready>,
    handoff: Arc<Handoff>,
    #[expect(
        clippy::type_complexity,
        reason = "each listener's handoff beside its descriptors, as an exec takes them"
    )]
    listeners: Mutex<Option<[(ListenerHandoff, Vec<OwnedFd>); 3]>>,
    accepting: CancellationToken,
    shutdown: CancellationToken,
    serving: Mutex<Serving>,
    applying: tokio::sync::Mutex<()>,
    trace: std::sync::OnceLock<Option<Arc<Trace>>>,
}

/// Why a change of the deployment did not converge, with the status its request is responded to
/// with.
struct ChangeError {
    status: StatusCode,
    message: String,
}

impl ChangeError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    fn state(error: anyhow::Error) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, format!("{error:#}"))
    }
}

impl IntoResponse for ChangeError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({ "error": { "message": self.message } });
        (self.status, Json(body)).into_response()
    }
}

/// What a run of `uniserve serve` submits beside its package.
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
        .context("failed to bind the daemon's listener")?;
    let admin = crate::http::admin::Listener::bind(instance.path())?;
    let command = crate::http::command::Listener::bind(&deployment)?;
    let join = identity.join.as_ref().map(Daemon::bind_join).transpose()?;
    ready.set_endpoints(
        Some(listener.endpoint()?),
        Some(admin.endpoint()),
        join.as_ref().map(|(_, endpoint)| endpoint.clone()),
    );
    ready.report(service::State::Listening);
    crate::package::copy::keep(&package).context("keeping the source of the package's module")?;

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
        shutdown,
    };
    let first = First::Package {
        package: Box::new(package),
        join,
    };
    run(start, listener, admin, command, first).await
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
    let command = crate::http::command::Listener::bind(&deployment)?;
    crate::http::command::serve_member(command, crate::config::leader_host(&config), &shutdown);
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
        jobs,
        adopted,
        idle,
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
        shutdown,
    };
    let brought = Deployment {
        config,
        stated,
        leader,
        jobs,
        adopted,
        idle,
        daemon: Some(daemon),
        token,
        change,
        refused,
        commanded,
        previous,
    };
    run(
        start,
        listener,
        admin,
        command,
        First::Serving(Box::new(brought)),
    )
    .await
}

/// Runs a node started with `start` on `listener`, `admin` and `command`, serving `first`.
pub(crate) async fn run(
    start: Start,
    mut listener: Listener,
    mut admin: crate::http::admin::Listener,
    mut command: crate::http::command::Listener,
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
        address: options.admin_config.clone(),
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
        trace: std::sync::OnceLock::new(),
    });

    crate::http::admin::serve(admin, node.admin_routes(), &node.shutdown);
    crate::http::command::serve(
        command,
        Arc::clone(&node) as Arc<dyn CommandService>,
        &node.shutdown,
    );
    tokio::spawn(crate::observation::export::run(
        node.recorder.store().clone(),
        options.export_config.clone(),
        node.deployment.clone(),
        node.shutdown.clone(),
    ));
    let (routed, routes) = tokio::sync::oneshot::channel();
    let mut own = Some(match first {
        First::Package { package, join } => {
            let _ = routed.send(());
            tokio::spawn(Arc::clone(&node).start(*package, join))
        }
        First::Serving(brought) => tokio::spawn(Arc::clone(&node).serve(*brought, Some(routed))),
    });
    let _ = routes.await;
    let mut server = tokio::spawn(crate::http::conn::serve(
        listener,
        node.connections(),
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

    fn serving_package(&self) -> Option<proto::config::Package> {
        self.routes()
            .and_then(|routes| routes.controllers.current().config.package.clone())
    }

    fn load_probes(&self, package: Option<&proto::config::Package>) {
        if let Some(probes) = self.recorder.probes() {
            probes.load(package);
        }
    }

    fn probe_line(&self, span: Duration) -> Option<String> {
        self.probe_line_inner(span)
    }

    fn probe_comparison(&self, switched: i64, span: Duration) -> Vec<String> {
        probes::comparison(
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
        probes::series(&self.recorder.store().stats(), &names, last, every)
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
        self.routes().map(|routes| routes.leader.update_watch())
    }

    fn probe_line_inner(&self, span: Duration) -> Option<String> {
        probes::line(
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

    fn routes(&self) -> Option<Arc<Routes>> {
        match &*service::lock(&self.serving) {
            Serving::Deployment(routes) => Some(Arc::clone(routes)),
            Serving::Idle | Serving::Starting | Serving::Stopping => None,
        }
    }

    /// Snapshots node state for [`handoff::exec`].
    fn exec_context(&self, routes: &Routes) -> anyhow::Result<ExecContext> {
        Ok(ExecContext {
            address: self.address.clone(),
            deployment: self.deployment.clone(),
            instance: self.instance.clone(),
            handoff: Arc::clone(&self.handoff),
            listeners: self.listeners()?,
            leader: Arc::clone(&routes.leader),
            jobs: Arc::clone(&routes.jobs),
            daemon: Arc::clone(&routes.daemon),
            stated: routes.stated.clone(),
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
        let jobs = Arc::new(VideoJobs::new(
            config.video_job_config.clone(),
            token.child_token(),
        ));
        Ok(Some(Deployment {
            config,
            stated,
            leader,
            jobs,
            adopted: Vec::new(),
            idle: Vec::new(),
            daemon: Some(daemon),
            token,
            change: None,
            refused: None,
            commanded: None,
            previous: None,
        }))
    }

    fn connections(self: &Arc<Self>) -> crate::http::conn::Server {
        crate::http::conn::Server {
            app: self.client_routes(),
            limits: crate::http::conn::Limits::of(&self.server),
            handoff: (*self.handoff).clone(),
        }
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
            jobs,
            adopted,
            idle,
            daemon,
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
        let controllers = Arc::clone(&self).run_controllers();
        let sidecar = crate::sidecar::Sidecar::start(
            &config.dynamo_config,
            Arc::clone(&leader),
            Arc::clone(&controllers),
            self.recorder.clone(),
        );
        let daemon = Arc::new(Mutex::new(daemon));
        status::watch(&leader, self.recorder.clone(), &token);
        leader.spawn_room_maker(&token);
        self.recorder
            .store()
            .read_spans(Some(Arc::new(DeploymentSpans(Arc::downgrade(&leader)))));
        let client = router(
            Arc::clone(&leader),
            Arc::clone(&jobs),
            self.recorder.clone(),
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
            controllers: Arc::clone(&controllers),
        })));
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
        let connections = crate::http::conn::Server {
            app: client.clone(),
            limits: crate::http::conn::Limits::of(&config.server_config),
            handoff: (*self.handoff).clone(),
        };
        adopt_streams(adopted, &connections);
        for (descriptor, read_ahead) in idle {
            let connections = connections.clone();
            tokio::spawn(async move {
                if let Err(error) =
                    crate::http::conn::resume(descriptor, read_ahead, connections).await
                {
                    warn!("a connection passed on by the exec failed: {error:#}");
                }
            });
        }
        if let Some(change) = change {
            let node = Arc::clone(&self);
            tokio::spawn(async move {
                Box::pin(node.resume(change, refused, commanded, previous)).await;
            });
        }

        token.cancelled().await;
        printer.abort();
        if let Some(line) = self.probe_line_inner(served.elapsed()) {
            info!("probes over the run: {line}");
        }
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
        if let Some(sidecar) = sidecar {
            sidecar.stop().await;
        }
        controllers.stop().await;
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
        let routes = self.routes().ok_or_else(|| {
            ChangeError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "the deployment does not serve: no change applies until it does",
            )
        })?;
        let current = self.revisions.current().map_err(ChangeError::state)?;
        if expected.is_some_and(|expected| Some(expected) != current) {
            return Err(ChangeError::new(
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
            .map_err(ChangeError::state)?;
        let image = submission.and_then(Submission::other_image).cloned();
        if let Some((serving, record)) = &stored
            && crate::package::same(serving, &package)
            && image.is_none()
            && !routes.leader.runs_other_build()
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
        Box::pin(self.converge(&routes, number, package, force, submission, image)).await
    }

    async fn converge(
        &self,
        routes: &Routes,
        number: u64,
        package: Package,
        force: bool,
        submission: Option<&Submission>,
        image: Option<PathBuf>,
    ) -> Result<Record, ChangeError> {
        let began = Instant::now();
        let id = number;
        let leader = &routes.leader;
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
                Some(held) => Box::pin(self.hold(routes, &package, number, held)).await,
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
                        break Err(ChangeError::new(StatusCode::CONFLICT, reason));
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
                        break Err(ChangeError::new(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "the updater ended before the update did",
                        ));
                    },
                    () = interrupted => {
                        leader.rollback_update(proto::admin::Failure::new(
                            proto::admin::FailureKind::Decision,
                            INTERRUPTED.to_owned(),
                        ));
                        break Err(ChangeError::new(StatusCode::CONFLICT, INTERRUPTED));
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
                                let ctx = self.exec_context(routes)?;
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
                    Err(error) => Err(ChangeError::new(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("the daemon could not execute its next image: {error:#}"),
                    )),
                }
            }
            Err(error) => Err(ChangeError::new(
                crate::http::admin::update_status(&error),
                format!("{:#}", anyhow::Error::from(error)),
            )),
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
            Ok(()) => {
                let previous = routes.controllers.current();
                if previous.config.package != package.config.package
                    && let Err(error) = leader.reprocess(&package.config, &package.stated).await
                {
                    warn!("the deployment's processors are not reloaded: {error:#}");
                }
                if let Some(probes) = self.recorder.probes() {
                    probes.load(package.config.package.as_ref());
                }
                routes.controllers.replace(package.clone()).await;
                self.revisions.converged(number, seconds, KEPT)
            }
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
        routes: &Routes,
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
            let restored = Box::pin(routes.leader.apply(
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
        Err(ChangeError::new(StatusCode::CONFLICT, INTERRUPTED))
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
            crate::http::command::Connection::resume(descriptor, self.phases())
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
                recorded.and(Err(ChangeError::new(StatusCode::CONFLICT, message)))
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
        let (Some(routes), Ok((current, _))) = (self.routes(), current) else {
            warn!("the previous image cannot be executed again: the deployment does not serve");
            return;
        };
        info!(
            revision = number,
            "the change rolled back: the daemon executes its previous image again"
        );
        let executed = match self.exec_context(&routes) {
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
        command: Option<&crate::http::command::Connection>,
    ) -> Result<Record, ChangeError> {
        let routes = self.routes().ok_or_else(|| {
            ChangeError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "the deployment does not serve",
            )
        })?;
        let began = Instant::now();
        routes.leader.replicas()[0].start_standby();
        let (stored, _) = self.revisions.load(number).map_err(ChangeError::state)?;
        let held = command.map_or_else(
            CancellationToken::new,
            crate::http::command::Connection::held,
        );
        let submission = Submission {
            held: held.clone(),
            image: None,
            connection: None,
            executed: true,
        };
        let trial = stored.config.update_config.trial;
        let converged =
            Box::pin(self.converge(&routes, number, stored, force, Some(&submission), None)).await;
        let record = converged?;
        if routes.leader.update_phase(number).is_none() {
            tokio::select! {
                () = tokio::time::sleep(trial) => {}
                () = held.cancelled() => {
                    let seconds = began.elapsed().as_secs_f64();
                    self.revisions
                        .ended(number, Status::RolledBack, INTERRUPTED.to_owned(), seconds)
                        .map_err(ChangeError::state)?;
                    self.observe_revision(number);
                    return Err(ChangeError::new(StatusCode::CONFLICT, INTERRUPTED));
                }
            }
        }
        Ok(record)
    }

    fn run_controllers(self: Arc<Self>) -> Arc<Controllers> {
        let (outputs, written) = tokio::sync::mpsc::unbounded_channel();
        let stored = self.revisions.current().and_then(|current| {
            current
                .map(|number| self.revisions.load(number))
                .transpose()
        });
        let current = match stored {
            Ok(Some((package, _))) => package,
            Ok(None) | Err(_) => {
                if let Err(error) = &stored {
                    warn!("the current revision does not read, so no controller runs: {error:#}");
                }
                Package::of(&self.deployment, Config::default())
                    .unwrap_or_else(|_| unreachable!("the default configuration prints"))
            }
        };
        let controllers = Arc::new(Controllers::new(
            self.recorder.store().clone(),
            current.clone(),
            outputs,
        ));
        tokio::spawn(Arc::clone(&self).start_controllers(Arc::clone(&controllers), current));
        tokio::spawn(self.write_outputs(written));
        controllers
    }

    async fn start_controllers(self: Arc<Self>, controllers: Arc<Controllers>, current: Package) {
        let _turn = self.applying.lock().await;
        if let Some(probes) = self.recorder.probes() {
            probes.load(current.config.package.as_ref());
        }
        controllers.replace(current).await;
    }

    async fn write_outputs(
        self: Arc<Self>,
        mut written: tokio::sync::mpsc::UnboundedReceiver<Output>,
    ) {
        while let Some(output) = written.recv().await {
            let result = Box::pin(self.write_output(&output)).await;
            let _ = output.done.send(result);
        }
    }

    async fn write_output(&self, output: &Output) -> Result<u64, String> {
        loop {
            let current = self
                .revisions
                .current()
                .map_err(|error| format!("{error:#}"))?;
            let stored = current
                .map(|number| self.revisions.load(number))
                .transpose()
                .map_err(|error| format!("{error:#}"))?
                .ok_or("the deployment has no revision to change")?
                .0;
            let merged = crate::controllers::merge(&output.input, &output.output, &stored.config)
                .map_err(|error| format!("the output does not merge: {error:#}"))?;
            let package = crate::package::with_config(&stored, merged)
                .map_err(|error| format!("{error:#}"))?;
            crate::config::validate(&package.config, &package.stated)
                .and_then(|()| crate::config::engine_config(&package.config).map(drop))
                .map_err(|error| format!("{error:#}"))?;
            match self
                .apply(package, &output.submitter, current, false, None)
                .await
            {
                Ok(record) => return Ok(record.revision),
                Err(refused) if refused.status == StatusCode::PRECONDITION_FAILED => continue,
                Err(refused) => return Err(refused.message),
            }
        }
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

    /// Serves a client API request through the active deployment's router, or 503 while idle.
    async fn dispatch_client(&self, request: Request) -> Response {
        let routes = self.routes().map(|routes| routes.client.clone());
        serve_routes(routes, request).await
    }

    /// Serves `GET`/`POST /admin/query` over this node's observation store.
    async fn query(&self, request: Request) -> Response {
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
            let body = match axum::body::to_bytes(body, self.server.max_request_body).await {
                Ok(body) => body,
                Err(error) => {
                    return ChangeError::new(StatusCode::BAD_REQUEST, error.to_string())
                        .into_response();
                }
            };
            serde_urlencoded::from_bytes::<QueryParameters>(&body)
                .map_err(|error| error.to_string())
        } else {
            serde_urlencoded::from_str::<QueryParameters>(parts.uri.query().unwrap_or_default())
                .map_err(|error| error.to_string())
        };
        let sql = match parameters {
            Ok(parameters) => parameters.q,
            Err(error) => {
                return ChangeError::new(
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
            Format::Sse => match self.recorder.store().subscribe(&sql, after).await {
                Ok(stream) => (content, axum::body::Body::from_stream(stream)).into_response(),
                Err(error) => {
                    ChangeError::new(StatusCode::BAD_REQUEST, error.to_string()).into_response()
                }
            },
            Format::Json | Format::Ipc => {
                let encoded = match self.recorder.store().query(&sql).await {
                    Ok(rows) if format == Format::Json => rows.json(),
                    Ok(rows) => rows.ipc(),
                    Err(error) => {
                        return ChangeError::new(StatusCode::BAD_REQUEST, error.to_string())
                            .into_response();
                    }
                };
                match encoded {
                    Ok(bytes) => (content, bytes).into_response(),
                    Err(error) => ChangeError::state(anyhow::Error::new(error)).into_response(),
                }
            }
        }
    }

    fn client_routes(self: &Arc<Self>) -> Router {
        let mut routes = Router::new()
            .fallback(
                |State(node): State<Arc<Node>>, request: Request| async move {
                    node.dispatch_client(request).await
                },
            )
            .with_state(Arc::clone(self));
        if let Some(key) = &self.server.api_key {
            let key: Arc<str> = Arc::from(key.as_str());
            routes = routes.route_layer(from_fn(move |request: Request, next: Next| {
                middleware::require_api_key(Arc::clone(&key), request, next)
            }));
        }
        routes
    }

    fn admin_routes(self: &Arc<Self>) -> Router {
        let handle = |State(node): State<Arc<Node>>, request: Request| async move {
            node.query(request).await
        };
        Router::new()
            .route("/admin/query", get(handle).post(handle))
            .with_state(Arc::clone(self))
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryParameters {
    q: String,
}

fn adopt_streams(adopted: Vec<Takeover>, server: &crate::http::conn::Server) {
    for stream in adopted {
        let server = server.clone();
        tokio::spawn(async move {
            let request_id = stream.request_id.clone();
            let stopped_ns = stream.stopped_ns;
            let adopted = request_id.clone();
            let ended = request_id.clone();
            let error = crate::http::conn::adopt(
                stream.descriptor,
                stream.http,
                stream.body,
                server,
                move || streams::adopted(&adopted, stopped_ns),
                move || streams::finished(&ended),
            )
            .await
            .err();
            if let Some(error) = error {
                warn!(%request_id, %error, "a connection of the handoff ended");
            }
        });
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
