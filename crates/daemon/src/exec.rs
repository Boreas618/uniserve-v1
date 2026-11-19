//! The daemon, the node's state-holding process, executes an image in place (`specs/design.md`
//! §8.3, §11): `exec` keeps the process id, every connection, the request records and every
//! block's descriptor, and the next image goes on with them.
//!
//! An exec is the slow path of a change and the daemon's own replacement: a run of the command
//! with another `uniserve` executable than the daemon's, a change of the daemon's own options
//! (`proto::reload::Effect::Daemon`), and a change of the storage settings the storage server
//! takes only at its start. It runs in four steps:
//!
//! 1. **Stop at a boundary.** No epoch change, rollback or relaunch replaces an engine meanwhile
//!    (`Leader::quiesce`) and the parked standbys end. Admissions close, every response in
//!    flight stops at its next engine event boundary and every connection between two requests
//!    stops there ([`crate::http::handoff`]). The node's service stops between two rounds and
//!    hands over its process socket, its members' and engines' connections, its processes and
//!    the storage server, which passes itself on once nothing is in flight
//!    (`storage_server::exec`). Each engine is told to dial the request socket again
//!    (`EngineCommand::Attach`), which crosses the exec listening, so the dial waits in its
//!    backlog for the next image.
//! 2. **Write the handoff.** What the next image goes on with is one [`Handoff`] in an anonymous
//!    file, and every descriptor it names loses close-on-exec at its own number: the client
//!    listener and every accepted connection, the admin socket, the command's socket and the
//!    connection of the command the exec serves, the request socket, the process socket and its
//!    connections, the processes' pidfds, the claim and the storage server's listening sockets,
//!    connections, block descriptors and queue pairs, and the responses' sockets. Every other
//!    descriptor of the process is close-on-exec and closes with the exec: the engines' request
//!    links among them, whose streams the engines keep for the takeover.
//! 3. **Execute** the image (`fexecve`), as `uniserve serve --exec FD`, with the process's
//!    arguments and environment.
//! 4. **Go on** ([`resume`]). The next image reads the handoff, checks that it speaks every
//!    version the handoff's connections agreed on and reads the storage server's state, and
//!    loads the model's files; until then it changed nothing. An image that refuses the handoff
//!    executes the image the process ran before, which it holds open, with the same handoff and
//!    its reason: that image goes on as it was, and the change ends rolled back. An image that
//!    accepts goes on with the storage server and the service, adopts each engine once it dialled,
//!    takes each response's engine stream over from the position it consumed, serves every
//!    connection on, and converges the rest of the change: on the slow path an epoch update to
//!    engines of its own image, started beside the serving ones, on trial while the change's
//!    command lives. A change that rolls back after the exec executes the previous image again,
//!    which adopts the earlier engines.
//!
//! The handoff is versioned ([`FORMATS`]) and changes only by additions; the engine interface and
//! the storage protocol are each spoken in their windows, so an image of another build goes on
//! when its windows hold every version the connections agreed on.

pub(crate) mod streams;

use std::io::{Read as _, Seek as _, Write as _};
use std::os::fd::{AsRawFd, FromRawFd as _, OwnedFd, RawFd};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use service::Handed;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::api::openai::video_jobs::{VideoJob, VideoJobs};
use crate::config::Stated;
use crate::engine::control::EngineControl;
use crate::http::listener::{Listener, ListenerHandoff};
use crate::leader::{Leader, stats_sink};
use crate::supervision::{Daemon, ServiceHandoff};

/// The formats of the handoff this build writes and reads.
pub(crate) const FORMATS: service::Versions = service::Versions::one(1);

/// The option of `uniserve serve` that names the handoff's descriptor in the next image.
pub const OPTION: &str = "exec";

/// The change an exec serves, which the next image converges: its revision, and whether its
/// writer forced a target a rollback marked unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Then {
    pub(crate) revision: u64,
    pub(crate) force: bool,
}

/// What an exec hands the next image: the daemon's state, beside the descriptors it names by
/// their index in [`Handoff::descriptors`].
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Handoff {
    /// The format this handoff is written in ([`FORMATS`]).
    format: u32,
    /// Why the image this handoff was written for refused it: set when that image executes the
    /// image it replaced again, which goes on as it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    refused: Option<String>,
    /// The options the next image serves with, as the revision's `config.toml` prints them.
    config: String,
    /// The options the writing image served with: what an image that goes on after a refusal
    /// serves with.
    serving: String,
    stated: Vec<String>,
    /// The API key, which printing leaves out.
    api_key: Option<String>,
    /// The daemon's process socket, which its engines and members connect to.
    processes: String,
    /// The daemon's instance directory.
    instance: PathBuf,
    /// The deployment's name, which names its persistent state.
    deployment: String,
    /// The window of versions of the engine interface the writing image speaks.
    versions: service::Versions,
    /// The versions of the engine interface the connections the handoff carries agreed on: the
    /// engines' links, their workers', the members' and the daemon's own clients'.
    spoken: Vec<u32>,
    /// The version of the storage protocol the claim's connection agreed on, once an engine
    /// claimed the node.
    storage: Option<u32>,
    /// The processing program the serving epoch processes requests through, which the next image
    /// loads from the deployment's Build Server.
    processing: proto::module::PackageRevision,
    /// The request socket's address, whose listening descriptor travels.
    requests: Indexed<String>,
    replicas: Vec<ReplicaHandoff>,
    adapters: std::collections::BTreeMap<String, crate::leader::Adapter>,
    service: ServiceHandoff,
    /// The service's descriptors, in its order.
    service_descriptors: Vec<usize>,
    listener: Indexed<(ListenerHandoff, usize)>,
    admin: Indexed<(ListenerHandoff, usize)>,
    command: Indexed<(ListenerHandoff, usize)>,
    /// The connection of the command whose change the exec serves.
    commanded: Option<usize>,
    streams: Vec<Indexed<streams::StreamHandoff>>,
    idle: Vec<Indexed<Vec<u8>>>,
    jobs: Vec<(VideoJob, Option<(u64, usize)>)>,
    /// The change the next image converges.
    then: Option<Then>,
    /// Whether the leader's admissions were paused (new requests waited).
    admissions_paused: bool,
    /// The modules the serving epoch runs.
    modules: Option<proto::module::ModuleSet>,
    /// The image the process ran before, which a refusal or a rollback executes again.
    previous: Option<usize>,
    /// Each descriptor's number in the next image: they keep their numbers across the exec.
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
    /// The connection the engine's process lives under, by its descriptor's index, with the
    /// bytes it received and had not taken. A process an epoch switch started has none: it lives
    /// under the node's supervision, which the service hands over.
    control: Option<(usize, bool, Vec<u8>)>,
    engine: u64,
    next_engine: u64,
    /// The arguments the replica's engine process serves with.
    served: proto::config::EngineArgs,
    /// The replica's configuration, as the revision's `config.toml` prints it.
    config: String,
    paused: bool,
    asleep: bool,
    sleep_paused: bool,
    unavailable: Vec<proto::admin::Unavailable>,
}

/// The descriptors a handoff names, in order.
#[derive(Default)]
pub(crate) struct Descriptors(Vec<OwnedFd>);

impl Descriptors {
    /// Adds `descriptor` and returns its index.
    pub(crate) fn push(&mut self, descriptor: OwnedFd) -> usize {
        self.0.push(descriptor);
        self.0.len() - 1
    }

    /// Adds every one of `descriptors` and returns the index of each.
    pub(crate) fn extend(&mut self, descriptors: Vec<OwnedFd>) -> Vec<usize> {
        descriptors
            .into_iter()
            .map(|descriptor| self.push(descriptor))
            .collect()
    }
}

/// The descriptors of a handoff the next image reads, each taken once.
struct Taken(Vec<Option<OwnedFd>>);

impl Taken {
    fn take(&mut self, index: usize) -> anyhow::Result<OwnedFd> {
        self.0
            .get_mut(index)
            .and_then(Option::take)
            .with_context(|| format!("the handoff lacks its descriptor {index}"))
    }
}

/// What the node hands an exec: everything it serves that is not the deployment's.
pub(crate) struct Node {
    /// The daemon's service, which the exec stops and hands over.
    pub(crate) daemon: Arc<std::sync::Mutex<Option<Daemon>>>,
    /// The responses and connections in flight.
    pub(crate) handoff: Arc<crate::http::handoff::Handoff>,
    /// The client listener, the admin socket and the command's socket, each as its handoff and
    /// descriptors.
    pub(crate) listeners: [(ListenerHandoff, Vec<OwnedFd>); 3],
    /// The connection of the command whose change the exec serves.
    pub(crate) commanded: Option<OwnedFd>,
    pub(crate) instance: PathBuf,
    pub(crate) deployment: String,
    pub(crate) stated: Stated,
}

/// Which image an exec executes.
pub(crate) enum Image {
    /// The executable at a path: a command's, or this process's own (`/proc/self/exe`).
    Path(PathBuf),
    /// The image the process ran before its last exec, open since: a refusal's or a rollback's.
    Previous(OwnedFd),
}

/// The options a replica serves with in the next image: its configuration `printed` as the
/// handoff states it, with the next image's own daemon options `daemon`.
///
/// # Errors
///
/// When this build cannot read the configuration.
fn replica_options(
    printed: &str,
    daemon: &crate::config::Config,
) -> anyhow::Result<crate::config::Config> {
    let mut options = read_config(printed)?;
    proto::reload::Reload::take(&mut options, daemon, proto::reload::Effect::Daemon);
    Ok(options)
}

/// A configuration the handoff states, `printed` as the writing image prints its options, read
/// as a package's options are, with its checkpoint stated once: a `model` that names the
/// deployment's `model_dir` again is the leader's name of the directory, and is dropped.
///
/// # Errors
///
/// As [`crate::config::parse`].
fn read_config(printed: &str) -> anyhow::Result<crate::config::Config> {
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

/// Executes `image` with the deployment of `leader`, which `node` serves, handed over: the
/// next image serves with `config`, or the options the serving engine runs with when unset,
/// and converges `then`. `previous` is the image the next image executes again on a refusal or
/// a rollback; `None` when the exec is itself the rollback.
///
/// Returns only when the exec could not start, before anything was stopped: the deployment
/// serves on as it was. Past the stop at a boundary a failure executes this process's own image
/// with the handoff and the reason, which goes on as it was.
///
/// # Errors
///
/// Fails when the deployment cannot be stopped at a boundary: an update is in flight, or no
/// engine of this daemon serves.
pub(crate) async fn exec(
    node: Node,
    leader: &Arc<Leader>,
    jobs: &Arc<VideoJobs>,
    config: Option<crate::config::Config>,
    then: Option<Then>,
    image: Image,
    previous: Option<OwnedFd>,
) -> anyhow::Result<std::convert::Infallible> {
    // No epoch change, rollback or relaunch replaces the engine meanwhile.
    let _quiet = leader.quiesce().await;
    // The parked standbys end: the next image numbers and starts its own once it adopted the
    // engines, so no second engine's memory stays on the device across the exec.
    leader.end_standbys().await;
    let engines = leader.engine_handoff()?;
    let serving = engines[0].config.clone();
    let options = config.unwrap_or_else(|| serving.clone());
    let image = match image {
        Image::Path(path) => std::fs::File::open(&path)
            .map(OwnedFd::from)
            .with_context(|| format!("opening the image {}", path.display()))?,
        Image::Previous(descriptor) => descriptor,
    };
    let processes = ::service::lock(&node.daemon)
        .as_ref()
        .and_then(Daemon::address)
        .context("this daemon serves no process socket")?
        .to_owned();
    // No epoch change runs meanwhile (`quiesce`), so the serving processor's program is the one
    // every response in flight parses in, and the versions of what crosses hold until the exec.
    let processing = leader.processor().program().revision().clone();
    let spoken = ::service::lock(&node.daemon)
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
    let control = Arc::clone(
        leader.replicas()[0]
            .control
            .get()
            .context("this leader starts no engine of its own")?,
    );
    let config_printed = crate::config::printed(&options)?;
    let serving_printed = crate::config::printed(&serving)?;
    info!(
        image = image.as_raw_fd(),
        "the daemon executes its next image: the deployment stops at a boundary"
    );

    // From here every failure executes this image again with the handoff.
    let mut descriptors = Descriptors::default();
    let paused = node.handoff.pause().await;
    let (service, service_descriptors) = {
        let mut daemon = ::service::lock(&node.daemon);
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
    let [client, admin, command] = node.listeners;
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
    let commanded = node.commanded.map(|fd| descriptors.push(fd));
    let requests = Indexed {
        value: control.request_address().to_owned(),
        at: descriptors.push(control.duplicate_requests()?),
    };
    let mut stream_records = Vec::with_capacity(paused.streams.len());
    for stream in &paused.streams {
        let at = descriptors.push(
            stream
                .descriptor
                .try_clone()
                .context("duplicating a response's socket")?,
        );
        stream_records.push(Indexed {
            value: streams::StreamHandoff::of(stream),
            at,
        });
    }
    let idle = paused
        .idle
        .into_iter()
        .map(|idle| Indexed {
            at: descriptors.push(idle.descriptor),
            value: idle.read_ahead,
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
    // The engines dial the request socket again; their dials wait in its backlog for the next
    // image, which welcomes them. Their current links close with this image, and the streams on
    // them wait for the takeover.
    for replica in &engines {
        replica.client.attach(&requests.value);
    }
    let previous = previous.map(|previous| descriptors.push(previous));
    let handoff = Handoff {
        format: FORMATS.newest(),
        refused: None,
        config: config_printed,
        serving: serving_printed,
        stated: node.stated.paths(),
        api_key: options.server_config.api_key.clone(),
        processes,
        instance: node.instance,
        deployment: node.deployment,
        versions: proto::ENGINE_INTERFACE,
        spoken: versions.into_iter().collect(),
        storage: spoken.storage,
        processing,
        requests,
        replicas,
        adapters: service::lock(&leader.replicas.adapters).clone(),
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
        modules: leader
            .epochs()
            .serving()
            .map(|(_, record)| proto::module::ModuleSet {
                kernels: record.kernels,
                policy: record.policy,
                programs: Default::default(),
                processing: record.processing,
            }),
        previous,
        descriptors: Vec::new(),
    };
    // The responses this image froze are the next image's.
    for stream in paused.streams {
        stream.decide(crate::http::handoff::Decision::Adopt);
    }
    let error = execute(handoff, descriptors, &image);
    Err(error)
}

/// Writes `handoff` with `descriptors` for the next image and executes `image`; returns only
/// when the exec failed, with why, after this image's own image was tried with the reason.
fn execute(mut handoff: Handoff, descriptors: Descriptors, image: &OwnedFd) -> anyhow::Error {
    handoff.descriptors = descriptors.0.iter().map(AsRawFd::as_raw_fd).collect();
    let error = match exec_with(&handoff, &descriptors, image) {
        Ok(never) => match never {},
        Err(error) => error,
    };
    // The image could not be executed: this process's own image goes on with the handoff.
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

/// Writes `handoff` into an anonymous file, has it and every descriptor of `descriptors` cross
/// the exec at its number, and executes `image` as `uniserve serve --exec FD` with this process's
/// global options and environment.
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

/// Clears close-on-exec on `descriptor`, so it keeps its number in the next image.
fn inherit(descriptor: &OwnedFd) -> std::io::Result<()> {
    // SAFETY: an `fcntl` on a descriptor this process owns.
    if unsafe { libc::fcntl(descriptor.as_raw_fd(), libc::F_SETFD, 0) } == -1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Each of `strings` as a C string.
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

/// A descriptor of shared memory holding `media`'s bytes: the artifact's own when it has one,
/// else a new one they are copied into.
fn artifact_descriptor(
    media: &Arc<crate::api::openai::video_jobs::RetainedMedia>,
) -> anyhow::Result<OwnedFd> {
    if let Some(descriptor) = media.descriptor() {
        return Ok(descriptor.try_clone_to_owned()?);
    }
    let mut file = proto::shared_memory::anonymous(media.len())
        .context("creating shared memory for a video artifact")?;
    std::io::Write::write_all(&mut file, media)?;
    // The next image maps it as a medium, which is sealed against writes and size changes.
    proto::shared_memory::seal(&file).context("sealing a video artifact")?;
    Ok(OwnedFd::from(file))
}

/// The next image's side: goes on with the deployment the handoff at descriptor `descriptor`
/// states, serving it until `shutdown` is cancelled, as [`crate::http::serve`] serves a
/// deployment it started.
///
/// # Errors
///
/// Fails when the handoff does not read, or the deployment fails once this image went on with
/// it.
pub async fn resume(descriptor: RawFd, shutdown: CancellationToken) -> anyhow::Result<()> {
    // SAFETY: the image before this one placed the handoff's file at this descriptor, which
    // nothing else in this process owns.
    let mut file = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(descriptor) });
    let mut encoded = Vec::new();
    file.read_to_end(&mut encoded)
        .context("reading the handoff")?;
    drop(file);
    let handoff: Handoff = service::msgpack::decode(&encoded).context("decoding the handoff")?;
    // Every descriptor the handoff names is this image's from here, close-on-exec again.
    let taken = Taken(
        handoff
            .descriptors
            .iter()
            .map(|&number| {
                // SAFETY: the image before this one kept these descriptors open across the exec
                // for this image, which owns each of them once.
                let descriptor = unsafe { OwnedFd::from_raw_fd(number) };
                // SAFETY: an `fcntl` on a descriptor this process owns.
                unsafe { libc::fcntl(number, libc::F_SETFD, libc::FD_CLOEXEC) };
                Some(descriptor)
            })
            .collect(),
    );
    if let Some(reason) = handoff.refused.clone() {
        warn!(%reason, "the next image refused the handoff; this image goes on as it was");
        return Box::pin(go_on(handoff, taken, shutdown, Some(reason))).await;
    }
    if let Err(reason) = accepts(&handoff).await {
        warn!("this image refuses the handoff: {reason:#}");
        // The previous image goes on with the same handoff and descriptors, told why.
        let previous = handoff
            .previous
            .and_then(|at| taken.0.get(at).and_then(Option::as_ref))
            .map(OwnedFd::try_clone)
            .transpose()
            .context("duplicating the previous image's descriptor")?;
        let Some(previous) = previous else {
            return Err(reason.context("the handoff names no image to go back to"));
        };
        let mut handoff = handoff;
        handoff.refused = Some(format!("{reason:#}"));
        handoff.previous = None;
        let descriptors = Descriptors(taken.0.into_iter().flatten().collect());
        return Err(execute(handoff, descriptors, &previous));
    }
    Box::pin(go_on(handoff, taken, shutdown, None)).await
}

/// Whether this image goes on with `handoff`: it reads its format, speaks every version its
/// connections agreed on, reads its options and each replica's, and reads the storage server's
/// state. Changes nothing.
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
        storage_server::Frozen::speaks(state).map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

/// Goes on with the deployment `handoff` states, its descriptors in `taken`, until `shutdown`;
/// `refused` is why the image this handoff was written for refused it, when it did.
async fn go_on(
    handoff: Handoff,
    mut taken: Taken,
    shutdown: CancellationToken,
    refused: Option<String>,
) -> anyhow::Result<()> {
    let Handoff {
        config,
        serving,
        stated,
        api_key,
        processes,
        instance,
        deployment,
        processing,
        requests,
        replicas,
        adapters,
        service,
        service_descriptors,
        listener,
        admin,
        command,
        commanded,
        streams,
        idle,
        jobs,
        then,
        admissions_paused,
        modules,
        previous,
        ..
    } = handoff;
    // An image that goes on after a refusal serves as it did before.
    let mut config = read_config(if refused.is_some() { &serving } else { &config })?;
    config.server_config.api_key = api_key;
    let stated = Stated::from_paths(stated);
    let previous = match previous {
        Some(at) if refused.is_none() => Some(taken.take(at)?),
        _ => None,
    };

    let listener_resumed =
        resume_listener(listener, &mut taken).context("resuming the client listener")?;
    let admin = crate::http::admin::Listener::resume(
        resume_listener(admin, &mut taken).context("resuming the admin socket")?,
        &instance,
    );
    let command = crate::http::command::Listener::resume(
        resume_listener(command, &mut taken).context("resuming the command's socket")?,
        &deployment,
    )?;
    let commanded = commanded.map(|at| taken.take(at)).transpose()?;
    let control = EngineControl::resume(
        taken.take(requests.at)?,
        &requests.value,
        processes.clone(),
        config.leader_host(),
        deployment.clone(),
        build_server::socket(&service::RuntimeDirectory::of_user()?, &deployment)
            .with_context(|| format!("finding the Build Server socket of {deployment}"))?,
    )?;
    let socket = control.build_server().to_owned();
    let program =
        tokio::task::spawn_blocking(move || crate::api::program::fetch(&socket, &processing))
            .await
            .context("loading the processing program did not complete")??;
    let prepared = crate::leader::Leader::prepare(&program, &config, &stated).await?;

    let replicas = replicas
        .into_iter()
        .map(|replica| {
            let connection = replica
                .control
                .as_ref()
                .map(|(at, unix, received)| {
                    service::Connection::resume(Handed {
                        descriptor: taken.take(*at)?,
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
        .map(|at| taken.take(at))
        .collect::<anyhow::Result<Vec<_>>>()?;
    // The process id of each engine this image adopts, which its `process` event states.
    let adopted_pids: std::collections::BTreeMap<u64, u32> = replicas
        .iter()
        .filter_map(|(replica, _)| {
            let pid = service.pid(crate::engine::control::ENGINE_GROUP, 0, replica.engine)?;
            Some((replica.engine, pid))
        })
        .collect();
    let daemon = Daemon::resume(
        config.leader_host(),
        Some(processes.clone()),
        config.build_config.clone(),
        service,
        service_fds,
    )
    .context("resuming the node's daemon service")?;
    let revisions = Arc::new(crate::package::revision::Revisions::open(
        crate::package::revision::directory(&deployment)?,
    )?);
    let recorder = crate::observation::record::Recorder::new(
        crate::observation::Store::new(
            Arc::new(crate::observation::System),
            crate::observation::Retention::default(),
        )
        .context("creating the observation store")?,
        revisions.current()?.unwrap_or(0),
    );
    let (updates, awake) = daemon
        .updater(deployment.clone(), recorder.clone())
        .context("the leader's daemon commands no engine")?;
    let epoch_records = Arc::clone(updates.epochs());
    Daemon::advance_updates(Arc::clone(&updates), awake)
        .context("starting the updater's thread")?;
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
                let observer = Arc::new(crate::observe::Observer::new(crate::observe::span(
                    &options.update_config,
                )));
                let sink = stats_sink(Arc::clone(&observer), reporting.clone(), index);
                // The engine dials the request socket the exec kept listening: it was told to
                // before the exec, and its dial waited in the socket's backlog.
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
            prepared,
            Arc::clone(&control),
            client,
            served,
            observer,
            updates,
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
            modules.clone(),
        )?;
        epoch_records.record(served_epoch, record);
        recorder.process(&options.leader_host(), &process);
        epoch_records.adopt_process(process);
    }
    if admissions_paused {
        for replica in leader.replicas() {
            replica.pause();
        }
        info!("admissions stay closed across the exec");
    }
    let first = Arc::clone(&leader.replicas()[0]);
    *service::lock(&first.config) = options;
    first.adopt_pause(
        first_handoff.paused,
        first_handoff.asleep,
        first_handoff.sleep_paused,
    );
    leader.updates.adopt_unavailable(first_handoff.unavailable);
    if then.is_none() || refused.is_some() {
        first.start_standby();
    }
    for (index, (handoff, options, served, observer, client)) in adopted.enumerate() {
        let interface = client.interface();
        let build = client.build().map(str::to_owned);
        let replica = crate::leader::Replica::new(
            &options,
            Arc::new(client),
            observer,
            recorder.clone(),
            index + 1,
            Arc::downgrade(&leader.replicas),
            Arc::clone(&leader.replicas.adapters),
        );
        let _ = replica.control.set(Arc::clone(&control));
        if epoch_records.recorded(served.epoch).is_none() {
            let (record, process) = adopted_epoch(
                served.epoch,
                (handoff.engine, interface, build.as_deref()),
                adopted_pids.get(&handoff.engine).copied(),
                &options,
                modules.clone(),
            )?;
            epoch_records.record(served.epoch, record);
            recorder.process(&options.leader_host(), &process);
            epoch_records.adopt_process(process);
        }
        *service::lock(&replica.served) = Some(served);
        replica.adopt_pause(handoff.paused, handoff.asleep, handoff.sleep_paused);
        leader.updates.adopt_unavailable(handoff.unavailable);
        replica.monitor();
        leader
            .replicas
            .serving
            .send_modify(|replicas| replicas.push(replica));
    }
    *service::lock(&leader.replicas.adapters) = adapters;

    let token = shutdown.clone();
    let instance = service::Instance::resume(instance);
    let mut ready = crate::http::Ready::new(None, instance.path());
    {
        let endpoints = ready.endpoints();
        endpoints.client = Some(listener_resumed.endpoint()?);
        endpoints.admin = Some(admin.endpoint());
    }
    let video_jobs = Arc::new(VideoJobs::new(
        config.video_job_config.clone(),
        token.child_token(),
    ));
    for (record, artifact) in jobs {
        let media = match artifact {
            Some((length, at)) => Some(proto::MappedMedia::map(taken.take(at)?, length)?),
            None => None,
        };
        video_jobs.adopt(
            record,
            media.map(|media| Arc::new(media) as Arc<dyn proto::request::ArtifactMedia>),
        );
    }
    // Each response goes on once its engine stream does.
    let mut records = Vec::with_capacity(streams.len());
    let mut sockets = Vec::with_capacity(streams.len());
    for stream in streams {
        sockets.push(taken.take(stream.at)?);
        records.push(stream.value);
    }
    let mut sockets = sockets.into_iter();
    let adopted = streams::adopt(
        &leader,
        records,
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
        .map(|idle| Ok((taken.take(idle.at)?, idle.value)))
        .collect::<anyhow::Result<Vec<_>>>()?;
    info!(
        pid = std::process::id(),
        build = proto::BUILD,
        responses = adopted.len(),
        connections = idle.len(),
        "this image goes on with the deployment the exec handed over"
    );

    let start = crate::http::node::Start {
        options: config.clone(),
        deployment,
        revisions,
        recorder,
        instance,
        ready,
        shutdown,
    };
    let brought = crate::http::node::Brought {
        config,
        stated,
        leader,
        jobs: video_jobs,
        adopted,
        idle,
        daemon: Some(daemon),
        token,
        then: then.map(|then| crate::http::node::Then {
            then,
            refused,
            commanded,
            previous,
        }),
    };
    crate::http::node::run(
        start,
        listener_resumed,
        admin,
        command,
        crate::http::node::First::Serving(Box::new(brought)),
    )
    .await
    .map(drop)
}

/// The listener a handoff names, its descriptors taken from `taken`.
fn resume_listener(
    indexed: Indexed<(ListenerHandoff, usize)>,
    taken: &mut Taken,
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
        taken.take(index)
    })
}

/// The epoch record and the process row of an epoch the next image adopts, `(engine,
/// interface, build)` its engine's launch generation, the version of the engine interface it
/// attached in and the build its hello stated, with the process id `pid` the service handed over
/// for it. The record states the engine's build, so the next update of the deployment to engines
/// of this image's build is an epoch. The record's own generation stays `None`: that is the model
/// generation the engine numbers its modules by, which this image never saw.
fn adopted_epoch(
    epoch: u64,
    (engine, interface, build): (u64, Option<u32>, Option<&str>),
    pid: Option<u32>,
    options: &crate::config::Config,
    modules: Option<proto::module::ModuleSet>,
) -> anyhow::Result<(crate::epoch::EpochRecord, proto::admin::ManagedProcess)> {
    let mut deployment = crate::epoch::Epoch::of(options.clone())?;
    if let Some(build) = build {
        build.clone_into(&mut deployment.engine.executable);
    }
    let modules = modules.unwrap_or_else(|| deployment.modules.clone());
    let record = crate::epoch::EpochRecord {
        config: deployment.engine.clone(),
        kernels: modules.kernels,
        policy: modules.policy,
        processing: modules.processing,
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

    /// An update's report crosses the handoff's MessagePack whole: the codec has no 128-bit
    /// integers, so a field of one would fail every exec taken after an update.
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

    /// The adopted epoch states the build its engine runs, and its process row the launch
    /// generation its engine reported; the record's generation is the model generation, which
    /// the adopting image did not see and does not invent.
    #[test]
    fn an_adopted_epoch_records_the_build_it_serves_and_the_generation_it_runs_at() {
        let options = crate::config::Config::default();
        let earlier = "1.0.0+0123456789abcdef";
        let (record, process) =
            adopted_epoch(7, (12, Some(14), Some(earlier)), Some(4321), &options, None)
                .expect("the configuration resolves");
        assert_eq!(record.config.executable, earlier);
        assert_eq!(process.build, earlier);
        assert_eq!(record.status, proto::admin::EpochState::Serving);
        assert_eq!(record.generation, None);
        assert_eq!(process.generation, 12);
        assert_eq!(process.pid, Some(4321));
        assert_eq!(process.interface, Some(14));
    }

    /// A descriptor kept for the next image loses close-on-exec, and keeps its number.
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
