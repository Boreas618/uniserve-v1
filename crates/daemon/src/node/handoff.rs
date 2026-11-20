//! In-place exec handoff: freezing a running daemon's sockets, responses, engines, and
//! supervision state into an anonymous file, executing the next image via `fexecve`, and
//! restoring that state on the next image before the node resumes serving.

use std::io::{Read as _, Seek as _, Write as _};
use std::os::fd::{AsRawFd, FromRawFd as _, OwnedFd, RawFd};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::Context as _;
use prost::Message as _;
use serde::{Deserialize, Serialize};
use service::SocketHandoff;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};
use uniserve::handler::Job;

use super::streams::{self, Takeover};
use crate::config::{AdminConfig, Config, Stated};
use crate::engine::control::EngineControl;
use crate::http::Ready;
use crate::http::handlers::video_jobs::{RetainedMedia, VideoJobs};
use crate::http::handoff::{Decision, Handoff as ConnectionHandoff};
use crate::http::listener::{Listener, ListenerHandoff};
use crate::leader::prepare::{prepare, processors, stats_sink};
use crate::leader::{Adapter, Leader};
use crate::observation::record::Recorder;
use crate::package::revision::Revisions;
use crate::supervision::{Daemon, ServiceHandoff};
use crate::updates::observe::{Observer, span as observe_span};
use crate::updates::{Updater, spawn_advancer};

/// The formats of the handoff this build writes and reads.
pub(crate) const FORMATS: service::Versions = service::Versions::one(1);

/// The option of `uniserve serve` that names the handoff's descriptor in the next image.
pub const OPTION: &str = "exec";

/// The change an exec serves, which the next image converges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Change {
    pub(crate) revision: u64,
    pub(crate) force: bool,
}

/// Plain snapshot of the live node state passed into [`exec`], keeping handoff free of any
/// dependency on the node server type.
pub(crate) struct ExecContext {
    pub(crate) address: AdminConfig,
    pub(crate) deployment: String,
    pub(crate) instance: PathBuf,
    pub(crate) handoff: Arc<ConnectionHandoff>,
    pub(crate) listeners: [(ListenerHandoff, Vec<OwnedFd>); 3],
    pub(crate) leader: Arc<Leader>,
    pub(crate) jobs: Arc<VideoJobs>,
    pub(crate) daemon: Arc<Mutex<Option<Daemon>>>,
    pub(crate) stated: Stated,
}

/// Everything the next image restored from a handoff file, ready for the node loop to serve.
pub(crate) struct Resumed {
    pub(crate) config: Config,
    pub(crate) stated: Stated,
    pub(crate) deployment: String,
    pub(crate) revisions: Arc<Revisions>,
    pub(crate) recorder: Recorder,
    pub(crate) instance: service::Instance,
    pub(crate) ready: Ready,
    pub(crate) leader: Arc<Leader>,
    pub(crate) jobs: Arc<VideoJobs>,
    pub(crate) adopted: Vec<Takeover>,
    pub(crate) idle: Vec<(OwnedFd, Vec<u8>)>,
    pub(crate) daemon: Daemon,
    pub(crate) listener: Listener,
    pub(crate) admin: crate::http::admin::Listener,
    pub(crate) command: crate::http::command::Listener,
    pub(crate) change: Option<Change>,
    pub(crate) refused: Option<String>,
    pub(crate) commanded: Option<OwnedFd>,
    pub(crate) previous: Option<OwnedFd>,
}

/// What an exec hands the next image: the daemon's state, beside the descriptors it names by
/// their index in [`Handoff::descriptors`].
#[derive(Debug, Serialize, Deserialize)]
struct Handoff {
    format: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    refused: Option<String>,
    config: String,
    serving: String,
    stated: Vec<String>,
    api_key: Option<String>,
    processes: String,
    instance: PathBuf,
    deployment: String,
    versions: service::Versions,
    spoken: Vec<u32>,
    storage: Option<u32>,
    requests: Indexed<String>,
    replicas: Vec<ReplicaHandoff>,
    adapters: std::collections::BTreeMap<String, Adapter>,
    service: ServiceHandoff,
    service_descriptors: Vec<usize>,
    listener: Indexed<(ListenerHandoff, usize)>,
    #[serde(default)]
    address: AdminConfig,
    admin: Indexed<(ListenerHandoff, usize)>,
    command: Indexed<(ListenerHandoff, usize)>,
    commanded: Option<usize>,
    streams: Vec<Indexed<Vec<u8>>>,
    idle: Vec<Indexed<Vec<u8>>>,
    jobs: Vec<(Job, Option<(u64, usize)>)>,
    then: Option<Change>,
    admissions_paused: bool,
    previous: Option<usize>,
    descriptors: Vec<RawFd>,
}

/// A value of the handoff and the index of its first descriptor.
#[derive(Debug, Serialize, Deserialize)]
struct Indexed<T> {
    value: T,
    at: usize,
}

/// One replica's control connection and executing epoch.
#[derive(Debug, Serialize, Deserialize)]
struct ReplicaHandoff {
    control: Option<(usize, bool, Vec<u8>)>,
    engine: u64,
    next_engine: u64,
    served: proto::config::EngineArgs,
    config: String,
    paused: bool,
    asleep: bool,
    sleep_paused: bool,
    unavailable: Vec<proto::admin::Unavailable>,
}

/// The descriptors a handoff names, in order.
#[derive(Default)]
struct Descriptors(Vec<OwnedFd>);

impl Descriptors {
    fn push(&mut self, descriptor: OwnedFd) -> usize {
        self.0.push(descriptor);
        self.0.len() - 1
    }

    fn extend(&mut self, descriptors: Vec<OwnedFd>) -> Vec<usize> {
        descriptors
            .into_iter()
            .map(|descriptor| self.push(descriptor))
            .collect()
    }
}

fn take(taken: &mut [Option<OwnedFd>], index: usize) -> anyhow::Result<OwnedFd> {
    taken
        .get_mut(index)
        .and_then(Option::take)
        .with_context(|| format!("the handoff lacks its descriptor {index}"))
}

fn replica_options(printed: &str, daemon: &Config) -> anyhow::Result<Config> {
    let mut options = read_config(printed)?;
    proto::reload::Reload::take(&mut options, daemon, proto::reload::Effect::Daemon);
    Ok(options)
}

fn read_config(printed: &str) -> anyhow::Result<Config> {
    let (mut options, _) = crate::config::parse(printed)?;
    let directory = options
        .model_dir
        .as_deref()
        .and_then(std::path::Path::to_str);
    if directory.is_some() && options.model.as_deref() == directory {
        options.model = None;
    }
    Ok(options)
}

/// Executes `image` in place with the deployment captured in `ctx`.
pub(crate) async fn exec(
    ctx: ExecContext,
    config: Option<Config>,
    then: Option<Change>,
    image: OwnedFd,
    previous: Option<OwnedFd>,
    commanded: Option<OwnedFd>,
) -> anyhow::Result<std::convert::Infallible> {
    let ExecContext {
        address,
        deployment,
        instance,
        handoff,
        listeners,
        leader,
        jobs,
        daemon,
        stated,
    } = ctx;

    let _quiet = leader.quiesce().await;
    leader.end_standbys().await;
    let engines = leader.engine_handoff()?;
    let serving = engines[0].config.clone();
    let options = config.unwrap_or_else(|| serving.clone());
    let processes = service::lock(&daemon)
        .as_ref()
        .and_then(Daemon::address)
        .context("this daemon serves no process socket")?
        .to_owned();
    let spoken = service::lock(&daemon)
        .as_ref()
        .map(Daemon::spoken)
        .unwrap_or_default();
    let versions: std::collections::BTreeSet<u32> = spoken
        .engine
        .iter()
        .copied()
        .chain(
            engines
                .iter()
                .flat_map(|replica| replica.client.interfaces().collect::<Vec<_>>()),
        )
        .collect();
    let control = leader
        .control()
        .context("this leader starts no engine of its own")?;
    let config_printed = crate::config::printed(&options)?;
    let serving_printed = crate::config::printed(&serving)?;
    info!(
        image = image.as_raw_fd(),
        "the daemon executes its next image: the deployment stops at a boundary"
    );

    let mut descriptors = Descriptors::default();
    let (streams, idle) = handoff.pause().await;
    let (service, service_descriptors) = {
        let mut daemon = service::lock(&daemon);
        daemon
            .as_mut()
            .context("the daemon's service is not running")?
            .hand_over()?
    };
    let service_descriptors = descriptors.extend(service_descriptors);
    let mut replicas = Vec::new();
    for replica in &engines {
        let control = match replica.client.take_control() {
            Some(control) => {
                let control = control
                    .hand_over()
                    .context("handing over an engine's control connection")?;
                let at = descriptors.push(control.descriptor);
                Some((at, control.unix, control.received))
            }
            None => None,
        };
        replicas.push(ReplicaHandoff {
            control,
            engine: replica.engine,
            next_engine: replica.next_engine,
            served: replica.served.clone(),
            config: crate::config::printed(&replica.config)?,
            paused: replica.paused,
            asleep: replica.asleep,
            sleep_paused: replica.sleep_paused,
            unavailable: replica.unavailable.clone(),
        });
    }
    let [client, admin, command] = listeners;
    let mut listener = |(handoff, fds): (ListenerHandoff, Vec<OwnedFd>)| {
        let count = fds.len();
        let at = descriptors.0.len();
        descriptors.extend(fds);
        Indexed {
            value: (handoff, count),
            at,
        }
    };
    let listener_at = listener(client);
    let admin_at = listener(admin);
    let command_at = listener(command);
    let commanded = commanded.map(|fd| descriptors.push(fd));
    let requests = Indexed {
        value: control.request_address().to_owned(),
        at: descriptors.push(control.duplicate_requests()?),
    };
    let mut stream_records = Vec::with_capacity(streams.len());
    for stream in &streams {
        let at = descriptors.push(
            stream
                .descriptor
                .try_clone()
                .context("duplicating a response's socket")?,
        );
        stream_records.push(Indexed {
            value: stream.state.encode_to_vec(),
            at,
        });
    }
    let idle = idle
        .into_iter()
        .map(|(descriptor, read_ahead)| Indexed {
            at: descriptors.push(descriptor),
            value: read_ahead,
        })
        .collect();
    let mut job_records = Vec::new();
    for (record, media) in jobs.hand_over(Box::new(|_, _| {})) {
        let artifact = match media {
            Some(media) => {
                let length = media.len() as u64;
                Some((length, descriptors.push(artifact_descriptor(&media)?)))
            }
            None => None,
        };
        job_records.push((record, artifact));
    }
    for replica in &engines {
        replica.client.attach(&requests.value);
    }
    let previous = previous.map(|previous| descriptors.push(previous));
    let handoff = Handoff {
        format: FORMATS.newest(),
        refused: None,
        config: config_printed,
        serving: serving_printed,
        stated: stated.paths(),
        api_key: options.server_config.api_key.clone(),
        processes,
        instance,
        address,
        deployment,
        versions: proto::ENGINE_INTERFACE,
        spoken: versions.into_iter().collect(),
        storage: spoken.storage,
        requests,
        replicas,
        adapters: leader.adapters_snapshot(),
        service,
        service_descriptors,
        listener: listener_at,
        admin: admin_at,
        command: command_at,
        commanded,
        streams: stream_records,
        idle,
        jobs: job_records,
        then,
        admissions_paused: leader.paused(),
        previous,
        descriptors: Vec::new(),
    };
    for stream in streams {
        stream.decide(Decision::Adopt);
    }
    Err(execute(handoff, descriptors, &image))
}

fn execute(mut handoff: Handoff, descriptors: Descriptors, image: &OwnedFd) -> anyhow::Error {
    handoff.descriptors = descriptors.0.iter().map(AsRawFd::as_raw_fd).collect();
    let error = match exec_with(&handoff, &descriptors, image) {
        Ok(never) => match never {},
        Err(error) => error,
    };
    warn!("executing the next image failed: {error:#}");
    handoff.refused = Some(format!("{error:#}"));
    let own = match std::fs::File::open("/proc/self/exe") {
        Ok(own) => OwnedFd::from(own),
        Err(own) => return anyhow::Error::new(own).context(error),
    };
    match exec_with(&handoff, &descriptors, &own) {
        Ok(never) => match never {},
        Err(again) => again.context(error),
    }
}

fn exec_with(
    handoff: &Handoff,
    descriptors: &Descriptors,
    image: &OwnedFd,
) -> anyhow::Result<std::convert::Infallible> {
    let encoded = service::msgpack::encode(handoff).context("encoding the handoff")?;
    let mut file =
        proto::shared_memory::anonymous(encoded.len()).context("creating the handoff's file")?;
    file.write_all(&encoded).context("writing the handoff")?;
    file.rewind().context("writing the handoff")?;
    let file = OwnedFd::from(file);
    for descriptor in descriptors.0.iter().chain(std::iter::once(&file)) {
        inherit(descriptor).context("keeping a descriptor across the exec")?;
    }
    let mut arguments = vec![
        std::env::args_os()
            .next()
            .unwrap_or_else(|| "uniserve".into()),
    ];
    arguments.extend(service::logging::arguments().into_iter().map(Into::into));
    arguments.extend(
        [
            "serve".to_owned(),
            format!("--{OPTION}"),
            file.as_raw_fd().to_string(),
        ]
        .map(Into::into),
    );
    let arguments = c_strings(arguments.iter().map(std::ffi::OsString::as_os_str))?;
    let environment = c_strings(
        std::env::vars_os()
            .map(|(name, value)| {
                let mut pair = name;
                pair.push("=");
                pair.push(value);
                pair
            })
            .collect::<Vec<_>>()
            .iter()
            .map(std::ffi::OsString::as_os_str),
    )?;
    let pointers = |strings: &[std::ffi::CString]| {
        strings
            .iter()
            .map(|string| string.as_ptr())
            .chain(std::iter::once(std::ptr::null()))
            .collect::<Vec<_>>()
    };
    let (argv, envp) = (pointers(&arguments), pointers(&environment));
    info!(
        descriptors = descriptors.0.len(),
        handoff = file.as_raw_fd(),
        "executing the next image"
    );
    // SAFETY: `argv` and `envp` are null-terminated arrays of pointers to NUL-terminated strings
    // that outlive the call, and `image` is an open descriptor of the executable. `fexecve`
    // returns only on failure.
    unsafe { libc::fexecve(image.as_raw_fd(), argv.as_ptr(), envp.as_ptr()) };
    Err(std::io::Error::last_os_error()).context("fexecve")
}

fn inherit(descriptor: &OwnedFd) -> std::io::Result<()> {
    // SAFETY: an `fcntl` on a descriptor this process owns.
    if unsafe { libc::fcntl(descriptor.as_raw_fd(), libc::F_SETFD, 0) } == -1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

fn c_strings<'a>(
    strings: impl Iterator<Item = &'a std::ffi::OsStr>,
) -> anyhow::Result<Vec<std::ffi::CString>> {
    use std::os::unix::ffi::OsStrExt as _;

    strings
        .map(|string| {
            std::ffi::CString::new(string.as_bytes())
                .with_context(|| format!("{} holds a NUL byte", string.to_string_lossy()))
        })
        .collect()
}

fn artifact_descriptor(media: &Arc<RetainedMedia>) -> anyhow::Result<OwnedFd> {
    if let Some(descriptor) = media.descriptor() {
        return Ok(descriptor.try_clone_to_owned()?);
    }
    let mut file = proto::shared_memory::anonymous(media.len())
        .context("creating shared memory for a video artifact")?;
    std::io::Write::write_all(&mut file, media)?;
    proto::shared_memory::seal(&file).context("sealing a video artifact")?;
    Ok(OwnedFd::from(file))
}

/// Reads the handoff at `descriptor`, validates compatibility (re-executing the previous image
/// on refusal), and rebuilds the live leader, daemon, listeners, and adopted streams.
pub(crate) async fn resume_handoff(
    descriptor: RawFd,
    shutdown: &CancellationToken,
) -> anyhow::Result<Resumed> {
    // SAFETY: the previous image placed the handoff's file at this descriptor exclusively.
    let mut file = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(descriptor) });
    let mut encoded = Vec::new();
    file.read_to_end(&mut encoded)
        .context("reading the handoff")?;
    drop(file);
    let handoff: Handoff = service::msgpack::decode(&encoded).context("decoding the handoff")?;
    let taken: Vec<Option<OwnedFd>> = handoff
        .descriptors
        .iter()
        .map(|&number| {
            // SAFETY: the previous image kept these descriptors open across the exec exclusively.
            let descriptor = unsafe { OwnedFd::from_raw_fd(number) };
            // SAFETY: an `fcntl` on a descriptor this process owns.
            unsafe { libc::fcntl(number, libc::F_SETFD, libc::FD_CLOEXEC) };
            Some(descriptor)
        })
        .collect();
    if let Some(reason) = handoff.refused.clone() {
        warn!(%reason, "the next image refused the handoff; this image goes on as it was");
        return Box::pin(restore(handoff, taken, shutdown, Some(reason))).await;
    }
    if let Err(reason) = accepts(&handoff).await {
        warn!("this image refuses the handoff: {reason:#}");
        let previous = handoff
            .previous
            .and_then(|at| taken.get(at).and_then(Option::as_ref))
            .map(OwnedFd::try_clone)
            .transpose()
            .context("duplicating the previous image's descriptor")?;
        let Some(previous) = previous else {
            return Err(reason.context("the handoff names no image to go back to"));
        };
        let mut handoff = handoff;
        handoff.refused = Some(format!("{reason:#}"));
        handoff.previous = None;
        let descriptors = Descriptors(taken.into_iter().flatten().collect());
        return Err(execute(handoff, descriptors, &previous));
    }
    Box::pin(restore(handoff, taken, shutdown, None)).await
}

async fn accepts(handoff: &Handoff) -> anyhow::Result<()> {
    anyhow::ensure!(
        FORMATS.speaks(handoff.format),
        "the handoff is of format {}; this image reads formats {FORMATS}",
        handoff.format
    );
    proto::ENGINE_INTERFACE
        .agree(handoff.versions)
        .with_context(|| {
            format!(
                "the previous image speaks versions {} of the engine interface and this one {}, \
                 which share none",
                handoff.versions,
                proto::ENGINE_INTERFACE
            )
        })?;
    if let Some(unspoken) = handoff
        .spoken
        .iter()
        .find(|version| !proto::ENGINE_INTERFACE.speaks(**version))
    {
        anyhow::bail!(
            "the deployment's connections speak version {unspoken} of the engine interface, which \
             this image (versions {}) does not speak",
            proto::ENGINE_INTERFACE
        );
    }
    if let Some(claim) = handoff.storage
        && !storage::protocol::VERSIONS.speaks(claim)
    {
        anyhow::bail!(
            "the claim speaks version {claim} of the storage protocol, which this image \
             (versions {}) does not speak",
            storage::protocol::VERSIONS
        );
    }
    let config = read_config(&handoff.config)?;
    for (index, replica) in handoff.replicas.iter().enumerate() {
        let options = replica_options(&replica.config, &config)
            .with_context(|| format!("reading the configuration of replica {index}"))?;
        crate::epoch::Epoch::of(options)
            .with_context(|| format!("resolving the configuration of replica {index}"))?;
    }
    if let Some(state) = handoff.service.storage_state() {
        storage_server::Handoff::speaks(state).map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

async fn restore(
    handoff: Handoff,
    mut taken: Vec<Option<OwnedFd>>,
    shutdown: &CancellationToken,
    refused: Option<String>,
) -> anyhow::Result<Resumed> {
    let Handoff {
        config,
        serving,
        stated,
        api_key,
        processes,
        instance,
        deployment,
        requests,
        replicas,
        adapters,
        service,
        service_descriptors,
        listener,
        address,
        admin,
        command,
        commanded,
        streams,
        idle,
        jobs,
        then,
        admissions_paused,
        previous,
        ..
    } = handoff;
    let mut config = read_config(if refused.is_some() { &serving } else { &config })?;
    config.server_config.api_key = api_key;
    let stated = Stated::from_paths(stated);
    let previous = match previous {
        Some(at) if refused.is_none() => Some(take(&mut taken, at)?),
        _ => None,
    };

    let mut listener_resumed =
        resume_listener(listener, &mut taken).context("resuming the client listener")?;
    let bound = |admin: &AdminConfig| (admin.host.clone(), admin.port, admin.uds.clone());
    if bound(&address) != bound(&config.admin_config) {
        drop(listener_resumed);
        listener_resumed = Listener::bind(&config.admin_config)
            .await
            .with_context(|| {
                format!(
                    "binding the client listener at {:?}",
                    bound(&config.admin_config)
                )
            })?;
        info!(
            host = config.admin_config.host,
            port = config.admin_config.port,
            "the client listener moved to the address the options state"
        );
    }
    let admin = crate::http::admin::Listener::resume(
        resume_listener(admin, &mut taken).context("resuming the admin socket")?,
        &instance,
    );
    let command = crate::http::command::Listener::resume(
        resume_listener(command, &mut taken).context("resuming the command's socket")?,
        &deployment,
    )?;
    let commanded = commanded.map(|at| take(&mut taken, at)).transpose()?;
    let control = EngineControl::resume(
        take(&mut taken, requests.at)?,
        &requests.value,
        processes.clone(),
        crate::config::leader_host(&config),
        deployment.clone(),
    )?;
    let active_processors = processors(&config).await?;
    let (model, _) = prepare(&active_processors, &config, &stated).await?;

    let replicas = replicas
        .into_iter()
        .map(|replica| {
            let connection = replica
                .control
                .as_ref()
                .map(|(at, unix, received)| {
                    service::Connection::resume(SocketHandoff {
                        descriptor: take(&mut taken, *at)?,
                        unix: *unix,
                        received: received.clone(),
                    })
                    .context("resuming a replica's engine control connection")
                })
                .transpose()?;
            Ok((replica, connection))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let service_fds = service_descriptors
        .into_iter()
        .map(|at| take(&mut taken, at))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let adopted_pids: std::collections::BTreeMap<u64, u32> = replicas
        .iter()
        .filter_map(|(replica, _)| {
            let pid = service.pid(crate::engine::control::ENGINE_GROUP, 0, replica.engine)?;
            Some((replica.engine, pid))
        })
        .collect();
    let daemon = Daemon::resume(
        crate::config::leader_host(&config),
        Some(processes.clone()),
        service,
        service_fds,
    )
    .context("resuming the node's daemon service")?;
    let revisions = Arc::new(Revisions::open(crate::package::revision::directory(
        &deployment,
    )?)?);
    let recorder = Recorder::new(
        crate::observation::Store::new(
            Arc::new(crate::observation::System),
            crate::observation::Retention::default(),
        )
        .context("creating the observation store")?,
        revisions.current()?.unwrap_or(0),
    );
    let (updates, epoch_records, awake) =
        Updater::from_daemon(&daemon, deployment.clone(), recorder.clone())
            .context("the leader's daemon commands no engine")?;
    spawn_advancer(Arc::clone(&updates), awake).context("starting the updater's thread")?;
    let control = Arc::new(control);
    let adopting = Arc::clone(&control);
    let daemon_options = config.clone();
    let reporting = recorder.clone();
    let adopted = tokio::task::spawn_blocking(move || {
        replicas
            .into_iter()
            .enumerate()
            .map(|(index, (replica, connection))| {
                let options = replica_options(&replica.config, &daemon_options)?;
                let served = replica.served.clone();
                let observer = Arc::new(Observer::new(observe_span(&options.update_config)));
                let sink = stats_sink(Arc::clone(&observer), reporting.clone(), index);
                let client = adopting.adopt(
                    replica.engine,
                    replica.next_engine,
                    served.epoch,
                    connection,
                    sink,
                    None,
                )?;
                Ok((replica, options, served, observer, client))
            })
            .collect::<anyhow::Result<Vec<_>>>()
    })
    .await
    .context("the engines' adoption did not complete")??;
    let mut adopted = adopted.into_iter();
    let (first_handoff, options, served, observer, client) =
        adopted.next().context("the handoff names no replicas")?;
    let served_epoch = served.epoch;
    let interface = client.interface();
    let build = client.build().map(str::to_owned);
    let leader = Arc::new(
        Leader::finish(
            &config,
            model,
            active_processors,
            Arc::clone(&control),
            client,
            served,
            observer,
            updates,
            Arc::clone(&epoch_records),
            recorder.clone(),
        )
        .context("finishing the deployment the handoff names")?,
    );
    {
        let (record, process) = adopted_epoch(
            served_epoch,
            (first_handoff.engine, interface, build.as_deref()),
            adopted_pids.get(&first_handoff.engine).copied(),
            &options,
        )?;
        epoch_records.record(served_epoch, record);
        recorder.process(&crate::config::leader_host(&options), &process);
        epoch_records.adopt_process(process);
    }
    if admissions_paused {
        leader.pause_all();
        info!("admissions stay closed across the exec");
    }
    leader.adopt_first(
        options,
        first_handoff.paused,
        first_handoff.asleep,
        first_handoff.sleep_paused,
        first_handoff.unavailable,
        then.is_none() || refused.is_some(),
    );
    for (index, (handoff, options, served, observer, client)) in adopted.enumerate() {
        let interface = client.interface();
        let build = client.build().map(str::to_owned);
        if epoch_records.recorded(served.epoch).is_none() {
            let (record, process) = adopted_epoch(
                served.epoch,
                (handoff.engine, interface, build.as_deref()),
                adopted_pids.get(&handoff.engine).copied(),
                &options,
            )?;
            epoch_records.record(served.epoch, record);
            recorder.process(&crate::config::leader_host(&options), &process);
            epoch_records.adopt_process(process);
        }
        leader.adopt_replica(
            index + 1,
            &options,
            client,
            Arc::clone(&control),
            served,
            observer,
            handoff.paused,
            handoff.asleep,
            handoff.sleep_paused,
            handoff.unavailable,
        );
    }
    leader.restore_adapters(adapters);

    let instance = service::Instance::resume(instance);
    let mut ready = Ready::new(None, instance.path());
    ready.set_endpoints(
        Some(listener_resumed.endpoint()?),
        Some(admin.endpoint()),
        None,
    );
    let video_jobs = Arc::new(VideoJobs::new(
        config.video_job_config.clone(),
        shutdown.child_token(),
    ));
    for (record, artifact) in jobs {
        let media = match artifact {
            Some((length, at)) => Some(proto::MappedMedia::map(take(&mut taken, at)?, length)?),
            None => None,
        };
        video_jobs.adopt(
            record,
            media.map(|media| Arc::new(media) as Arc<dyn proto::request::ArtifactMedia>),
        );
    }
    let mut records = Vec::with_capacity(streams.len());
    let mut sockets = Vec::with_capacity(streams.len());
    for stream in streams {
        sockets.push(take(&mut taken, stream.at)?);
        records.push(stream.value);
    }
    let mut sockets = sockets.into_iter();
    let adopted = streams::adopt(
        &leader,
        &records,
        &video_jobs,
        config.server_config.stream_keep_alive,
        &mut || {
            sockets
                .next()
                .context("the handoff lacks a response's socket")
        },
    )?;
    let idle = idle
        .into_iter()
        .map(|idle| Ok((take(&mut taken, idle.at)?, idle.value)))
        .collect::<anyhow::Result<Vec<_>>>()?;
    info!(
        pid = std::process::id(),
        build = proto::BUILD,
        responses = adopted.len(),
        connections = idle.len(),
        "this image goes on with the deployment the exec handed over"
    );

    Ok(Resumed {
        config,
        stated,
        deployment,
        revisions,
        recorder,
        instance,
        ready,
        leader,
        jobs: video_jobs,
        adopted,
        idle,
        daemon,
        listener: listener_resumed,
        admin,
        command,
        change: then,
        refused,
        commanded,
        previous,
    })
}

fn resume_listener(
    indexed: Indexed<(ListenerHandoff, usize)>,
    taken: &mut [Option<OwnedFd>],
) -> anyhow::Result<Listener> {
    let Indexed {
        value: (handoff, count),
        at,
    } = indexed;
    let mut next = at..at + count;
    Listener::resume(handoff, &mut || {
        let index = next
            .next()
            .context("the listener's handoff lacks a descriptor")?;
        take(taken, index)
    })
}

fn adopted_epoch(
    epoch: u64,
    (engine, interface, build): (u64, Option<u32>, Option<&str>),
    pid: Option<u32>,
    options: &Config,
) -> anyhow::Result<(crate::epoch::EpochRecord, proto::admin::ManagedProcess)> {
    let mut deployment = crate::epoch::Epoch::of(options.clone())?;
    if let Some(build) = build {
        build.clone_into(&mut deployment.engine.executable);
    }
    let record = crate::epoch::EpochRecord {
        config: deployment.engine.clone(),
        previous: None,
        status: proto::admin::EpochState::Serving,
        generation: None,
    };
    let process = proto::admin::ManagedProcess {
        group: crate::engine::control::ENGINE_GROUP.to_owned(),
        rank: 0,
        pid,
        epoch: Some(epoch),
        build: deployment.engine.executable.clone(),
        generation: engine,
        state: proto::admin::ProcessState::Serving,
        interface,
    };
    Ok((record, process))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_update_report_crosses_the_handoff() {
        use proto::admin::{ChangeForm, Phase, UpdateReport};

        let report = UpdateReport {
            change: ChangeForm::Epoch,
            update: 3,
            phase: Phase::Trial,
            epoch: 2,
            rollback: false,
            switch_ms: Some(1_234),
            trial_s: Some(4.5),
            deadline_s: None,
            failure: None,
            uncompared: Vec::new(),
            claim_failed: None,
            generation: None,
            epoch_form: None,
            trial: None,
            transfers: None,
        };
        let encoded = service::msgpack::encode(&report).expect("the report encodes");
        let decoded: UpdateReport = service::msgpack::decode(&encoded).expect("the report decodes");
        assert_eq!(decoded, report);
    }

    #[test]
    fn an_adopted_epoch_records_the_build_it_serves_and_the_generation_it_runs_at() {
        let options = Config::default();
        let earlier = "1.0.0+0123456789abcdef";
        let (record, process) =
            adopted_epoch(7, (12, Some(14), Some(earlier)), Some(4321), &options)
                .expect("the configuration resolves");
        assert_eq!(record.config.executable, earlier);
        assert_eq!(process.build, earlier);
        assert_eq!(record.status, proto::admin::EpochState::Serving);
        assert_eq!(record.generation, None);
        assert_eq!(process.generation, 12);
        assert_eq!(process.pid, Some(4321));
        assert_eq!(process.interface, Some(14));
    }

    #[test]
    fn a_kept_descriptor_crosses_the_exec_at_its_number() {
        use std::os::fd::AsFd as _;

        let file = OwnedFd::from(tempfile::tempfile().expect("a file"));
        let number = file.as_raw_fd();
        inherit(&file).expect("the descriptor is kept");
        // SAFETY: an `fcntl` on a descriptor this test owns.
        let flags = unsafe { libc::fcntl(number, libc::F_GETFD) };
        assert_eq!(flags & libc::FD_CLOEXEC, 0);
        assert_eq!(file.as_fd().as_raw_fd(), number);
    }
}
