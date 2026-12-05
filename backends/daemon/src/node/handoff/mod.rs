//! In-place exec handoff: freezing a running daemon's listeners, OS connections + shared-memory
//! buffers (`ConnectionsHandoff`), engines, and supervision state into an anonymous file,
//! executing the next image via `fexecve`, and restoring that state on the next image before
//! the node resumes serving.

use std::io::{Read as _, Seek as _, Write as _};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd as _, OwnedFd, RawFd};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::Context as _;
use compile::sysroot::Named;
use serde::{Deserialize, Serialize};
use service::SocketHandoff;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::config::{AdminConfig, Config, Stated};
use crate::connections::listener::{Listener, ListenerHandoff};
use crate::connections::ready::Ready;
use crate::connections::{ConnectionManager, ConnectionsHandoff};
use crate::engine::control::{EngineControl, WorldControls};
use crate::leader::{Adapter, Leader};
use crate::observation::record::Recorder;
use crate::package::revision::Revisions;
use crate::supervision::processes::LaunchRecord;
use crate::supervision::{self, Daemon, ServiceHandoff};
use crate::updates::{Updater, spawn_advancer};

pub(crate) use super::handover::{
    FORMATS, HandoverPayload, HandoverReplica, adopt_handover_replicas, build_adopted_leader,
    decode_and_validate_handover, encode_handover, restore_handover_jobs, serialize_handover_jobs,
};
#[cfg(test)]
use super::handover::{HandoverJob, adopted_epoch, resolved_adopted_processes};
use super::handover::{ReplicaHandoff, adopt_replicas, read_config, replica_options};

/// The option of `hlse serve` that names the handoff's descriptor in the next image.
pub const OPTION: &str = "exec";

/// The option of `hlse serve` under which an image reads a handoff from its standard input
/// as the next image would and exits, successfully when it would go on with it ([`reads`]):
/// how an exec learns that an image it may not be newer than reads what it writes
/// ([`Reading::Confirmed`]).
pub const READ_OPTION: &str = "read-handoff";

/// How long an image may take to state whether it reads a handoff ([`confirm`]): reading one
/// decodes it and parses the configurations it names, which takes milliseconds.
const CONFIRM_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// The image an exec executes.
pub(crate) struct Target {
    /// The image's executable.
    pub(crate) image: OwnedFd,
    /// The sysroot the image's environment states ([`environment`]); `None` keeps this image's.
    pub(crate) sysroot: Option<Named>,
    /// How the exec learns that the image reads the handoff.
    pub(crate) reading: Reading,
    /// What the exec does with the member daemons before it executes the image.
    pub(crate) members: Members,
}

/// What a leader's exec does with its member daemons once the deployment stopped at a boundary.
#[derive(Debug, Clone)]
pub(crate) enum Members {
    /// They go on with their images: the members of a change execute their next images apart
    /// from this exec.
    Stay,
    /// They return to the images they kept before their last exec, the rollback of a change.
    /// They do so only once the deployment stopped at the boundary, right before this image
    /// executes its previous one, so no engine starts between the two and no world is launched
    /// across images of two builds. The token ends the members' wait when the leader stops. An
    /// exec that then fails leaves the members on their previous images under this image.
    RollBack(CancellationToken),
}

/// How an exec learns that the image it executes reads the handoff it writes.
///
/// An image that cannot read a handoff it is executed with ends, and the deployment with it,
/// unless it refuses the handoff and executes the image that wrote it again ([`resume_handoff`]).
/// An image newer than the writer does that; an image older than the refusal does not, and
/// may not know every field the writer states (a configuration option the writer added).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reading {
    /// The image is executed at once: the next image of a change, which is newer than this one
    /// and refuses a handoff it cannot read.
    Refused,
    /// The image is first asked to read a copy of the handoff in a child process
    /// ([`confirm`]), and executed only once it states that it reads it: an image this one
    /// replaced, executed again on a rollback, which may be older than the refusal. An image
    /// that does not state it (it refuses the handoff, cannot read it, or predates
    /// [`READ_OPTION`]) is not executed, and this image goes on serving.
    Confirmed,
}

/// Magic prefix distinguishing a member-daemon handoff payload from a leader msgpack `Handoff`.
/// Msgpack structs always begin with a map/array tag (`0x80..`), never ASCII `'E'` (`0x45`), so
/// leader handoffs remain byte-for-byte compatible with earlier daemon images.
const MEMBER_HANDOFF_MAGIC: &[u8; 8] = b"EVOMHND1";

/// The change an exec serves, which the next image converges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Change {
    pub(crate) revision: u64,
    pub(crate) force: bool,
}

/// A submission whose executable is another image, which the next image reads, validates and
/// applies: the package's address, which this image did not read. A package is its executable's
/// to interpret, since an option the next image adds is one this image's configuration refuses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Submitted {
    pub(crate) address: String,
    pub(crate) force: bool,
}

/// What the next image does once it goes on with the deployment an exec handed it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Next {
    /// It serves the deployment as it was handed over.
    Serve,
    /// It converges a revision this image began ([`Change`]).
    Converge(Change),
    /// It reads and applies a package this image did not read ([`Submitted`]).
    Apply(Submitted),
}

/// One in-flight compute response (streaming SSE or accumulated JSON body) preserved across
/// daemon `exec` so the next image takes over the engine request stream and finishes writing to
/// the inherited client connection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct StreamHandoff {
    pub(crate) conn_id: u64,
    /// When the response's request arrived, in nanoseconds since the Unix epoch: the `arrival`
    /// of the `request` events of its choices, which the next image records when they end.
    #[serde(default)]
    pub(crate) arrival: u64,
    pub(crate) replica: usize,
    pub(crate) engine_request: u64,
    pub(crate) consumed: u64,
    pub(crate) record: Option<Vec<u8>>,
    /// What the stream's events carry across the exec beside the stream and the record, for a
    /// response of one choice.
    #[serde(default)]
    pub(crate) continuity: crate::leader::migration::Continuity,
    pub(crate) session: Vec<u8>,
    pub(crate) streamed: bool,
    pub(crate) return_logprobs: bool,
    /// Prost-encoded `wire::TimedEvent`s already consumed from the engine before `exec` (for
    /// non-streaming responses accumulating events or a lookahead event from logprob pairing).
    #[serde(default)]
    pub(crate) buffered_events: Vec<Vec<u8>>,
    /// Every choice of a response of several, in index order, each with its own engine stream;
    /// empty for a response of one, whose stream the fields above state.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) choices: Vec<super::choices::ChoiceHandoff>,
}

/// Environment variable carrying the monotonic nanosecond timestamp right before `fexecve`, so
/// the next image logs the exact kernel `fexecve` + startup latency (`exec_to_resume_ms`) without
/// altering the serialized [`Handoff`] format.
const EXEC_MONO_NS_ENV: &str = "HLSE_EXEC_MONO_NS";

fn monotonic_ns() -> u64 {
    let ts = rustix::time::clock_gettime(rustix::time::ClockId::Monotonic);
    u64::try_from(ts.tv_sec)
        .unwrap_or(0)
        .saturating_mul(1_000_000_000)
        .saturating_add(u64::try_from(ts.tv_nsec).unwrap_or(0))
}

/// Pauses active response streams during daemon `exec` once inbound accepts have drained and
/// before outbound sockets flush; dropping the returned guard resumes paused streams if `exec`
/// fails before replacing the process.
pub(crate) trait StreamPauser: Send + Sync {
    fn pause<'a>(
        self: Arc<Self>,
        connections: &'a Arc<ConnectionManager>,
    ) -> futures::future::BoxFuture<'a, (Vec<StreamHandoff>, Box<dyn Send + Sync>)>;
}

/// Plain snapshot of the live node state passed into [`exec`].
pub(crate) struct ExecContext {
    pub(crate) address: AdminConfig,
    pub(crate) deployment: String,
    pub(crate) instance: PathBuf,
    pub(crate) connections: Arc<ConnectionManager>,
    pub(crate) active_streams: Arc<dyn StreamPauser>,
    pub(crate) listeners: [(ListenerHandoff, Vec<OwnedFd>); 3],
    pub(crate) leader: Arc<Leader>,
    pub(crate) daemon: Arc<Mutex<Option<Daemon>>>,
    pub(crate) stated: Stated,
    pub(crate) status_stop: CancellationToken,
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
    pub(crate) connections: Arc<ConnectionManager>,
    pub(crate) streams: Vec<StreamHandoff>,
    pub(crate) daemon: Daemon,
    pub(crate) listener: Listener,
    pub(crate) admin: Listener,
    pub(crate) command: crate::connections::command::Listener,
    pub(crate) next: Next,
    pub(crate) refused: Option<String>,
    pub(crate) commanded: Option<OwnedFd>,
    pub(crate) previous: Option<Previous>,
}

/// Everything the next image restored from a member handoff file, ready to continue serving.
pub(crate) struct ResumedMember {
    pub(crate) config: Config,
    pub(crate) deployment: String,
    pub(crate) identity: crate::config::Identity,
    pub(crate) instance: service::Instance,
    pub(crate) ready: Ready,
    pub(crate) command: crate::connections::command::Listener,
    pub(crate) daemon: Daemon,
    pub(crate) previous: Option<Previous>,
}

/// Which node role an in-place exec handoff restored.
pub(crate) enum ResumedNode {
    Leader(Box<Resumed>),
    Member(Box<ResumedMember>),
}

/// Plain snapshot of live member state passed into [`exec_member`].
pub(crate) struct MemberExecContext {
    pub(crate) config: Config,
    pub(crate) deployment: String,
    pub(crate) identity: crate::config::Identity,
    pub(crate) instance: PathBuf,
    pub(crate) command: crate::connections::command::Listener,
    pub(crate) state: supervision::MemberState,
}

/// The image that executed this one for a change, which this daemon executes again with every
/// connection should the change not converge. While it is held the daemon greets every
/// connection within the versions that image speaks too ([`supervision::Within`]), so the image
/// takes each connection back; dropping it, once the change converged, widens the window again.
#[derive(Debug)]
pub(crate) struct Previous {
    image: OwnedFd,
    sysroot: Option<Named>,
    build: Option<String>,
    within: supervision::Within,
}

impl Previous {
    /// The image `image`, which served with the sysroot its environment stated as `sysroot`
    /// (`None` for an image that handed over none), engine build `build` (when stated by the
    /// handoff or inferred from adopted launches), and speaks the engine interface's `versions`.
    pub(crate) fn new(
        image: OwnedFd,
        sysroot: Option<Named>,
        build: Option<String>,
        versions: service::Versions,
    ) -> Self {
        Self {
            image,
            sysroot,
            build,
            within: supervision::Within::window(versions),
        }
    }

    /// Clones the held previous executable descriptor, sysroot, and build identity so a chained
    /// daemon exec preserves the original rollback target and the supervisor can restart adopted
    /// engines of that build.
    pub(crate) fn clone_backup(&self) -> std::io::Result<supervision::PreviousImage> {
        Ok(supervision::PreviousImage {
            build: self.build.clone(),
            image: self.image.try_clone()?,
            sysroot: self.sysroot.clone(),
        })
    }

    /// The image's descriptor, the sysroot it is executed with again, and the narrowed window,
    /// which the caller keeps until the exec of the image either replaced this process or failed.
    pub(crate) fn into_parts(self) -> (OwnedFd, Option<Named>, supervision::Within) {
        (self.image, self.sysroot, self.within)
    }
}

/// What a member daemon's in-place exec hands the next image.
#[derive(Debug, Serialize, Deserialize)]
struct MemberHandoff {
    format: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    refused: Option<String>,
    deployment: String,
    config: String,
    host: String,
    rank: u32,
    nodes: u32,
    join: Option<String>,
    address: Option<std::net::IpAddr>,
    instance: PathBuf,
    versions: service::Versions,
    storage: Option<u32>,
    service: ServiceHandoff,
    service_descriptors: Vec<usize>,
    command: Indexed<(ListenerHandoff, usize)>,
    exec_id: u64,
    previous: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sysroot: Option<Named>,
    /// The `compile::sysroot::engine_build()` identity of the `previous` executable, carried so
    /// the resumed member supervisor matches adopted old-epoch relaunches to that image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    previous_build: Option<String>,
    descriptors: Vec<RawFd>,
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
    connections: ConnectionsHandoff,
    /// Three descriptor indices `(socket_fd, rx_memfd, tx_memfd)` per connection in
    /// `connections.connections`. Buffered socket payloads live exclusively in the inherited
    /// `rx_memfd` and `tx_memfd` files rather than being duplicated in `connections.machine`.
    connection_fds: Vec<[usize; 3]>,
    #[serde(default)]
    streams: Vec<StreamHandoff>,
    /// The leader's job records, in creation order; an image that writes none hands over none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    jobs: Vec<JobHandoff>,
    then: Option<Change>,
    /// The submission the next image reads and applies ([`Next::Apply`]); an image that writes
    /// none hands over a revision it began, in `then`, or nothing to converge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    submitted: Option<Submitted>,
    admissions_paused: bool,
    previous: Option<usize>,
    /// What the environment of the image that wrote the handoff states of the sysroot, which an
    /// exec of that image again restores; absent from a handoff an image that kept no sysroot
    /// of its own wrote, whose next images keep the environment as it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sysroot: Option<Named>,
    /// The `compile::sysroot::engine_build()` identity of the `previous` executable, carried so
    /// the resumed leader supervisor matches adopted old-epoch relaunches to that image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    previous_build: Option<String>,
    /// Monotonic high-water mark of every epoch number issued or observed by this deployment,
    /// preserved across daemon `exec` so rolled-back/discarded epoch numbers are never reused.
    #[serde(default)]
    highest_epoch: u64,
    /// Every launch the leader's updater knows ([`Updater::launch_records`]), so the next
    /// image's retention of a closed epoch still proves the engines this image saw end.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    launches: Vec<LaunchRecord>,
    descriptors: Vec<RawFd>,
}

/// One job record as an exec hands it over ([`crate::leader::jobs::SavedJob`]): the record, the
/// media it holds by the index of its shared memory's descriptor, and where a running job's
/// stream stopped.
#[derive(Debug, Serialize, Deserialize)]
struct JobHandoff {
    /// The record, as the request interface's `JobRecord` message.
    record: Vec<u8>,
    #[serde(default)]
    media: Option<MediaHandoff>,
    #[serde(default)]
    started_ns: Option<u64>,
    #[serde(default)]
    stream: Option<crate::leader::jobs::ResumeToken>,
}

/// A medium handed over by descriptor: its media type, its descriptor's index and its length.
#[derive(Debug, Serialize, Deserialize)]
struct MediaHandoff {
    content_type: String,
    at: usize,
    length: u64,
}

/// The job records `kept` as the next image reads them, each medium's shared memory passed by a
/// descriptor of its own in `descriptors`: the descriptor the medium maps, or, for bytes no
/// descriptor holds, a sealed copy of them.
fn hand_jobs(
    kept: Vec<crate::leader::jobs::SavedJob>,
    descriptors: &mut Descriptors,
) -> anyhow::Result<Vec<JobHandoff>> {
    use proto::request::ArtifactMedia as _;

    kept.into_iter()
        .map(|job| {
            let media = match job.media {
                Some(media) => {
                    let bytes = media.bytes.bytes();
                    let descriptor = match media.bytes.descriptor() {
                        Some(descriptor) => descriptor.try_clone_to_owned(),
                        None => proto::media::MappedMedia::copy(bytes).and_then(|copy| {
                            copy.descriptor()
                                .context("a copied medium has no descriptor")
                                .map_err(std::io::Error::other)?
                                .try_clone_to_owned()
                        }),
                    }
                    .context("passing a job's media to the next image")?;
                    Some(MediaHandoff {
                        content_type: media.content_type,
                        at: descriptors.push(descriptor),
                        length: bytes.len() as u64,
                    })
                }
                None => None,
            };
            Ok(JobHandoff {
                record: prost::Message::encode_to_vec(&job.record),
                media,
                started_ns: job.started_ns,
                stream: job.stream,
            })
        })
        .collect()
}

/// The job records `handed` as the previous image kept them, each medium mapped from its
/// descriptor in `taken`.
fn taken_jobs(
    handed: Vec<JobHandoff>,
    taken: &mut [Option<OwnedFd>],
) -> anyhow::Result<Vec<crate::leader::jobs::SavedJob>> {
    handed
        .into_iter()
        .map(|job| {
            let record: proto::request::wire::JobRecord =
                prost::Message::decode(&job.record[..]).context("reading a handed job record")?;
            let media = match job.media {
                Some(media) => {
                    let descriptor = take(taken, media.at)?;
                    let mapped = proto::media::MappedMedia::map(descriptor, media.length)
                        .with_context(|| format!("mapping the media of job `{}`", record.id))?;
                    Some(crate::leader::jobs::Media {
                        content_type: media.content_type,
                        bytes: Arc::new(mapped),
                    })
                }
                None => None,
            };
            Ok(crate::leader::jobs::SavedJob {
                record,
                media,
                started_ns: job.started_ns,
                stream: job.stream,
            })
        })
        .collect()
}

/// Resumes the jobs an exec's pause stopped when the exec does not replace this image.
pub(crate) struct JobsPaused(Option<Arc<Leader>>);

impl JobsPaused {
    pub(crate) fn new(leader: Arc<Leader>) -> Self {
        Self(Some(leader))
    }

    /// Disarms job resumption once a leader handover has been taken by the target host.
    pub(crate) fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for JobsPaused {
    fn drop(&mut self) {
        if let Some(leader) = self.0.take() {
            crate::leader::jobs::resume(&leader);
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Indexed<T> {
    value: T,
    at: usize,
}

#[derive(Default)]
struct Descriptors(Vec<Option<OwnedFd>>);

impl Descriptors {
    fn push(&mut self, descriptor: OwnedFd) -> usize {
        self.0.push(Some(descriptor));
        self.0.len() - 1
    }

    fn extend(&mut self, descriptors: Vec<OwnedFd>) -> Vec<usize> {
        descriptors
            .into_iter()
            .map(|descriptor| self.push(descriptor))
            .collect()
    }

    /// The descriptor at `index`, taken back when the exec did not happen: closed on the next
    /// exec again unless that exec names it.
    fn take(&mut self, index: usize) -> Option<OwnedFd> {
        let descriptor = self.0.get_mut(index).and_then(Option::take)?;
        let _ = rustix::io::fcntl_setfd(&descriptor, rustix::io::FdFlags::CLOEXEC);
        Some(descriptor)
    }

    fn iter(&self) -> impl Iterator<Item = &OwnedFd> {
        self.0.iter().flatten()
    }
}

fn take(taken: &mut [Option<OwnedFd>], index: usize) -> anyhow::Result<OwnedFd> {
    taken
        .get_mut(index)
        .and_then(Option::take)
        .with_context(|| format!("the handoff lacks its descriptor {index}"))
}

/// Executes `target`'s image in place with the deployment captured in `ctx`.
///
/// Everything the exec hands over is given back to this image when the exec does not replace
/// it, in the reverse order it was taken: the engines' control connections and the daemon's
/// service (whose thread goes on from its handoff), then the connections ([`crate::connections::Held`]),
/// the paused responses (which go on in this image), accept driving, the listeners' intake, and
/// the leader's admissions; so a failed exec leaves every engine supervised and every client
/// served.
///
/// The target's `sysroot` states the sysroot the next image serves with, as its environment's
/// `HLSE_SYSROOT` names it ([`Named`]): the command's for a submission, the image's own for an
/// exec of an image again; `None` keeps this image's environment. An image its `reading` asks to
/// confirm that it reads the handoff and that does not is not executed ([`Reading::Confirmed`]):
/// this image executes itself again with the handoff, refused, and goes on serving.
pub(crate) async fn exec(
    ctx: ExecContext,
    config: Option<Config>,
    next: Next,
    target: Target,
    previous: Option<supervision::PreviousImage>,
    commanded: Option<OwnedFd>,
) -> anyhow::Result<std::convert::Infallible> {
    let Target {
        image,
        sysroot,
        reading,
        members,
    } = target;
    let (then, submitted) = match next {
        Next::Serve => (None, None),
        Next::Converge(change) => (Some(change), None),
        Next::Apply(submitted) => (None, Some(submitted)),
    };
    let ExecContext {
        address,
        deployment,
        instance,
        connections,
        active_streams,
        listeners,
        leader,
        daemon,
        stated,
        status_stop,
    } = ctx;

    // Stop the background status sampler OS thread before `fexecve` so it does not initiate new
    // process-socket probes or delay kernel `de_thread`.
    status_stop.cancel();
    let _quiet = leader.quiesce().await;
    leader.end_standbys().await;
    // From here on a client that connects waits in a listener's backlog for the next image, and
    // no new `drive_accept` cycles begin while in-flight `HandleBytes` calls finish so
    // `Connections::accept_flight` is empty and every accepted compute request is registered.
    let _accepting = connections.stop_accepting().await;
    let _driving = connections.stop_driving_accepts().await;
    // Pause in-flight compute streams at clean event boundaries while engines and sockets are
    // still live, then flush any outbound socket writes before freezing `Connections`.
    let (streams, _streams_paused) = active_streams.pause(&connections).await;
    connections.flush_outbound().await;
    // Then the drivers of the running jobs, whose records go over with their streams.
    let jobs = leader.jobs().save().await;
    let _jobs_paused = JobsPaused::new(Arc::clone(&leader));

    // What can fail without having handed anything over.
    let own_sysroot = Named::of_process()?;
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
        .chain(engines.iter().flat_map(|replica| {
            replica
                .client
                .as_ref()
                .into_iter()
                .flat_map(|client| client.interfaces().collect::<Vec<_>>())
        }))
        .collect();
    let control = leader
        .control()
        .context("this leader starts no engine of its own")?;
    let config_printed = crate::config::printed(&options)?;
    let serving_printed = crate::config::printed(&serving)?;
    let replica_configs = engines
        .iter()
        .map(|replica| crate::config::printed(&replica.config))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let requests_descriptor = control.duplicate_requests()?;
    info!(
        image = image.as_raw_fd(),
        "the daemon executes its next image: the deployment stops at a boundary"
    );
    if let Members::RollBack(shutdown) = &members {
        crate::node::serve::roll_back_members(&daemon, None, shutdown).await;
    }

    let mut descriptors = Descriptors::default();
    let (connections_handoff, conn_fd_triples, _held) = connections
        .hand_over()
        .await
        .context("handing over live connections and shared-memory buffers")?;
    let connection_fds: Vec<[usize; 3]> = conn_fd_triples
        .into_iter()
        .map(|(sock, rx, tx)| {
            [
                descriptors.push(sock),
                descriptors.push(rx),
                descriptors.push(tx),
            ]
        })
        .collect();
    let jobs = hand_jobs(jobs, &mut descriptors)?;

    // The engines' control connections: each is given back to its client unless the exec
    // replaces the image.
    let (replicas, controlled) = hand_controls(&engines, replica_configs, &mut descriptors)?;

    let service_handover = service::lock(&daemon)
        .as_mut()
        .context("the daemon's service is not running")
        .and_then(Daemon::hand_over);
    let (service, service_descriptors) = match service_handover {
        Ok(handed) => handed,
        Err(error) => {
            give_back_controls(&mut descriptors, &replicas, controlled);
            return Err(error);
        }
    };
    let service_descriptors = descriptors.extend(service_descriptors);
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
        at: descriptors.push(requests_descriptor),
    };
    let (previous, previous_sysroot, previous_build) = match previous {
        Some(prev) => (Some(descriptors.push(prev.image)), prev.sysroot, prev.build),
        None => (None, None, None),
    };
    let mut handoff = Handoff {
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
        connections: connections_handoff,
        connection_fds,
        streams,
        jobs,
        then,
        submitted,
        admissions_paused: leader.paused(),
        previous,
        sysroot: Some(previous_sysroot.unwrap_or(own_sysroot)),
        previous_build,
        highest_epoch: leader.epochs().highest_epoch(),
        launches: leader.updater().launch_records(),
        descriptors: Vec::new(),
    };
    // The engines dial the request socket again once the next image runs; the dial waits in its
    // backlog until the image accepts it.
    for replica in &engines {
        if let Some(client) = &replica.client {
            client.attach(&handoff.requests.value);
        }
    }
    let error = execute(
        &mut handoff,
        &descriptors,
        &image,
        reading,
        sysroot.as_ref(),
    );

    // The exec did not replace this image: it goes on with what it handed over.
    take_back(&daemon, &serving, handoff, &mut descriptors, controlled);
    Err(error)
}

/// Takes back, after an exec that did not replace this image, what it handed over in `handoff`:
/// the engines' control connections (`controlled`) and the daemon's service, whose thread goes on
/// from its handoff on the host `serving` names. A service that cannot go on is logged.
fn take_back(
    daemon: &Mutex<Option<Daemon>>,
    serving: &Config,
    handoff: Handoff,
    descriptors: &mut Descriptors,
    controlled: Controlled,
) {
    let Handoff {
        service,
        service_descriptors,
        replicas,
        ..
    } = handoff;
    give_back_controls(descriptors, &replicas, controlled);

    let service_fds: Option<Vec<OwnedFd>> = service_descriptors
        .iter()
        .map(|&at| descriptors.take(at))
        .collect();
    let host = crate::config::leader_host(serving);
    let taken_back = match (service::lock(daemon).as_mut(), service_fds) {
        (Some(daemon), Some(fds)) => daemon.take_back(host, service, fds),
        _ => Err(anyhow::anyhow!(
            "the daemon's service handoff lacks its descriptors"
        )),
    };
    if let Err(again) = taken_back {
        warn!("the daemon's service did not go on after the exec failed: {again:#}");
    }
}

/// The clients whose engines' control connections an exec took, by their replica's index.
type Controlled = Vec<(usize, Arc<crate::engine::client::EngineClient>)>;

/// A control connection as a handoff states it: its descriptor's index, whether it is a Unix
/// socket, and the bytes it received and did not read yet.
type ControlHandoff = (usize, bool, Vec<u8>);

/// The engines whose control connections an exec hands over: the replica handoffs of `engines`
/// (with their printed configurations `configs`), each control connection's descriptor pushed
/// onto `descriptors`, and the clients whose connections were taken, which
/// [`give_back_controls`] returns them to when the exec does not replace the image.
///
/// Every engine of a replica's world goes over under its own connection, the scheduler's and each
/// peer's: the node that runs an engine ends it when the connection that asked for its launch
/// closes, so a peer's connection left behind would end the peer, and its world, with this image.
///
/// # Errors
///
/// A control connection that cannot be handed over, or has frames still to write; every
/// connection taken before it is given back first.
fn hand_controls(
    engines: &[crate::leader::replica::EngineHandoff],
    configs: Vec<String>,
    descriptors: &mut Descriptors,
) -> anyhow::Result<(Vec<ReplicaHandoff>, Controlled)> {
    let mut controlled = Vec::new();
    let mut replicas = Vec::new();
    for (index, (replica, config)) in engines.iter().zip(configs).enumerate() {
        let mut handoff = ReplicaHandoff {
            control: None,
            peer_controls: Vec::new(),
            engine: replica.engine,
            next_engine: replica.next_engine,
            processes: replica.processes.clone(),
            served: replica.served.clone(),
            config,
            paused: replica.paused,
            asleep: replica.asleep,
            sleep_paused: replica.sleep_paused,
            unavailable: replica.unavailable.clone(),
            relaunch: replica.relaunch,
        };
        let taken = match replica.client.as_ref() {
            Some(client) => {
                controlled.push((index, Arc::clone(client)));
                take_world_controls(client, &mut handoff, descriptors)
            }
            None => Ok(()),
        };
        // The handoff states what was taken even when a later connection failed, so that every
        // connection taken so far is given back before the exec gives up.
        replicas.push(handoff);
        if let Err(error) = taken {
            give_back_controls(descriptors, &replicas, controlled);
            return Err(error);
        }
    }
    Ok((replicas, controlled))
}

/// Takes the control connections of `client`'s world, the scheduler's then each peer's, into
/// `handoff`, stopping at the first that cannot pass on.
fn take_world_controls(
    client: &crate::engine::client::EngineClient,
    handoff: &mut ReplicaHandoff,
    descriptors: &mut Descriptors,
) -> anyhow::Result<()> {
    handoff.control = take_control(client, descriptors)?;
    for peer in client.peers() {
        let control = take_control(peer, descriptors)?;
        handoff.peer_controls.push(control);
    }
    Ok(())
}

/// Takes one engine's control connection for the exec, its descriptor pushed onto `descriptors`;
/// `None` when `client` holds none (an engine whose process another connection supervises).
fn take_control(
    client: &crate::engine::client::EngineClient,
    descriptors: &mut Descriptors,
) -> anyhow::Result<Option<ControlHandoff>> {
    let Some(control) = client.take_control() else {
        return Ok(None);
    };
    if !control.passes_on() {
        client.restore_control(control);
        anyhow::bail!("an engine's control connection has frames to write: it is not handed over");
    }
    let control = control.hand_over().map_err(|error| {
        anyhow::Error::new(error).context("handing over an engine's control connection")
    })?;
    let at = descriptors.push(control.descriptor);
    Ok(Some((at, control.unix, control.received)))
}

/// Gives each engine's control connection the exec took back to its client, the scheduler's and
/// each peer's: its process lives under it again.
fn give_back_controls(
    descriptors: &mut Descriptors,
    replicas: &[ReplicaHandoff],
    controlled: Controlled,
) {
    for (index, client) in controlled {
        let Some(replica) = replicas.get(index) else {
            continue;
        };
        give_back_control(descriptors, &client, replica.control.as_ref());
        for (peer, control) in client.peers().iter().zip(&replica.peer_controls) {
            give_back_control(descriptors, peer, control.as_ref());
        }
    }
}

/// Gives the control connection `control` states back to `client`.
fn give_back_control(
    descriptors: &mut Descriptors,
    client: &crate::engine::client::EngineClient,
    control: Option<&ControlHandoff>,
) {
    let Some((at, unix, received)) = control.cloned() else {
        return;
    };
    let Some(descriptor) = descriptors.take(at) else {
        return;
    };
    match service::Connection::resume(SocketHandoff {
        descriptor,
        unix,
        received,
    }) {
        Ok(connection) => client.restore_control(connection),
        Err(error) => warn!(%error, "an engine's control connection could not be given back"),
    }
}

/// Executes `image` with `handoff` in an environment that states `sysroot` ([`environment`]),
/// once it confirmed it reads the handoff when `reading` asks it to; then this daemon's own image
/// in its own environment when `image` was not executed, with the refusal stated, so the image
/// that wrote the handoff goes on with it; returns why neither replaced the process.
fn execute(
    handoff: &mut Handoff,
    descriptors: &Descriptors,
    image: &OwnedFd,
    reading: Reading,
    sysroot: Option<&Named>,
) -> anyhow::Error {
    handoff.descriptors = descriptors
        .0
        .iter()
        .map(|descriptor| descriptor.as_ref().map_or(-1, AsRawFd::as_raw_fd))
        .collect();
    let executed = service::msgpack::encode(&*handoff)
        .context("encoding the handoff")
        .and_then(|encoded| {
            if reading == Reading::Confirmed {
                confirm(&encoded, image, sysroot)?;
            }
            exec_bytes(&encoded, descriptors, image, sysroot)
        });
    let error = match executed {
        Ok(never) => match never {},
        Err(error) => error,
    };
    warn!("executing the next image failed: {error:#}");
    handoff.refused = Some(format!("{error:#}"));
    // This image again, from a resident copy as every exec runs ([`service::image::resident`]).
    let own = match service::image::resident_running() {
        Ok(own) => own,
        Err(own) => return anyhow::Error::new(own).context(error),
    };
    match exec_with(handoff, descriptors, &own, None) {
        Ok(never) => match never {},
        Err(again) => again.context(error),
    }
}

/// Returned when [`exec_member`] does not replace the running process image.
pub(crate) struct MemberExecFailure {
    pub(crate) state: Option<supervision::MemberState>,
    pub(crate) command: crate::connections::command::Listener,
    pub(crate) error: anyhow::Error,
}

/// Executes `image` for a member daemon in place, preserving its Storage Server, GPU claims,
/// supervised engines, leader connection, and command listener. On a pre-handoff failure returns
/// `state: Some(...)` so the member can reply and keep serving untouched.
pub(crate) fn exec_member(
    ctx: MemberExecContext,
    exec_id: u64,
    image: OwnedFd,
    reading: Reading,
    sysroot: Option<Named>,
    previous: Option<supervision::PreviousImage>,
) -> Result<std::convert::Infallible, Box<MemberExecFailure>> {
    let MemberExecContext {
        config,
        deployment,
        identity,
        instance,
        mut command,
        state,
    } = ctx;
    let (previous, previous_sysroot, previous_build) = match previous {
        Some(supervision::PreviousImage {
            image: fd,
            sysroot: Some(saved),
            build,
        }) => (Some(fd), Some(saved), build),
        Some(supervision::PreviousImage {
            image: fd,
            sysroot: None,
            build,
        }) => match Named::of_process() {
            Ok(saved) => (Some(fd), Some(saved), build),
            Err(error) => {
                return Err(Box::new(MemberExecFailure {
                    state: Some(state),
                    command,
                    error,
                }));
            }
        },
        None => (None, None, None),
    };
    let config_printed = match crate::config::printed(&config) {
        Ok(printed) => printed,
        Err(error) => {
            return Err(Box::new(MemberExecFailure {
                state: Some(state),
                command,
                error,
            }));
        }
    };
    let (cmd_handoff, cmd_fds) = match command.hand_over() {
        Ok(handed) => handed,
        Err(error) => {
            return Err(Box::new(MemberExecFailure {
                state: Some(state),
                command,
                error: anyhow::Error::new(error)
                    .context("handing over the member command listener"),
            }));
        }
    };
    let storage = state.storage_version();
    let (service, service_fds) = match state.hand_over() {
        Ok(handed) => handed,
        Err(failure) => {
            return Err(Box::new(MemberExecFailure {
                state: failure.state.map(|s| *s),
                command,
                error: failure.error,
            }));
        }
    };
    let mut descriptors = Descriptors::default();
    let service_descriptors = descriptors.extend(service_fds);
    let command_at = Indexed {
        value: (cmd_handoff, cmd_fds.len()),
        at: descriptors.0.len(),
    };
    descriptors.extend(cmd_fds);
    let previous = previous.map(|fd| descriptors.push(fd));
    let mut handoff = MemberHandoff {
        format: FORMATS.newest(),
        refused: None,
        deployment,
        config: config_printed,
        host: identity.host.clone(),
        rank: identity.rank,
        nodes: identity.nodes,
        join: identity.join.as_ref().map(ToString::to_string),
        address: identity.address,
        instance,
        versions: proto::ENGINE_INTERFACE,
        storage,
        service,
        service_descriptors,
        command: command_at,
        exec_id,
        previous,
        sysroot: previous_sysroot,
        previous_build,
        descriptors: Vec::new(),
    };
    let error = execute_member(
        &mut handoff,
        &descriptors,
        &image,
        reading,
        sysroot.as_ref(),
    );
    // Both target exec and self-fallback failed: restore the member service in-process if possible.
    let service_fds: Option<Vec<OwnedFd>> = handoff
        .service_descriptors
        .iter()
        .map(|&at| descriptors.take(at))
        .collect();
    let restored = service_fds
        .context("the member service handoff lacks its descriptors")
        .and_then(|fds| supervision::MemberState::adopt(identity.host, handoff.service, fds, None));
    match restored {
        Ok(state) => Err(Box::new(MemberExecFailure {
            state: Some(state),
            command,
            error,
        })),
        Err(restore_err) => Err(Box::new(MemberExecFailure {
            state: None,
            command,
            error: restore_err.context(format!("member exec failed ({error:#})")),
        })),
    }
}

/// As [`execute`], for a member's handoff.
fn execute_member(
    handoff: &mut MemberHandoff,
    descriptors: &Descriptors,
    image: &OwnedFd,
    reading: Reading,
    sysroot: Option<&Named>,
) -> anyhow::Error {
    handoff.descriptors = descriptors
        .0
        .iter()
        .map(|descriptor| descriptor.as_ref().map_or(-1, AsRawFd::as_raw_fd))
        .collect();
    let executed = encode_member(handoff).and_then(|encoded| {
        if reading == Reading::Confirmed {
            confirm(&encoded, image, sysroot)?;
        }
        exec_bytes(&encoded, descriptors, image, sysroot)
    });
    let error = match executed {
        Ok(never) => match never {},
        Err(error) => error,
    };
    warn!("executing the member's next image failed: {error:#}");
    handoff.refused = Some(format!("{error:#}"));
    // This image again, from a resident copy as every exec runs ([`service::image::resident`]).
    let own = match service::image::resident_running() {
        Ok(own) => own,
        Err(own) => return anyhow::Error::new(own).context(error),
    };
    match exec_member_with(handoff, descriptors, &own, None) {
        Ok(never) => match never {},
        Err(again) => again.context(error),
    }
}

fn exec_member_with(
    handoff: &MemberHandoff,
    descriptors: &Descriptors,
    image: &OwnedFd,
    sysroot: Option<&Named>,
) -> anyhow::Result<std::convert::Infallible> {
    exec_bytes(&encode_member(handoff)?, descriptors, image, sysroot)
}

/// The bytes of a member's handoff: [`MEMBER_HANDOFF_MAGIC`], then the handoff.
fn encode_member(handoff: &MemberHandoff) -> anyhow::Result<Vec<u8>> {
    let payload = service::msgpack::encode(handoff).context("encoding the member handoff")?;
    let mut encoded = Vec::with_capacity(MEMBER_HANDOFF_MAGIC.len() + payload.len());
    encoded.extend_from_slice(MEMBER_HANDOFF_MAGIC);
    encoded.extend_from_slice(&payload);
    Ok(encoded)
}

fn exec_with(
    handoff: &Handoff,
    descriptors: &Descriptors,
    image: &OwnedFd,
    sysroot: Option<&Named>,
) -> anyhow::Result<std::convert::Infallible> {
    let encoded = service::msgpack::encode(handoff).context("encoding the handoff")?;
    exec_bytes(&encoded, descriptors, image, sysroot)
}

/// The program name an exec of `image` gives the next image (its `argv[0]`): the path `image`
/// was installed at, as the kernel states it for the descriptor, also for a copy of the image
/// resident in memory ([`service::image::installed_path_of`]). A process listing then names the
/// executable that runs, not the one the process was first started from.
///
/// # Errors
///
/// The kernel states no path for the descriptor.
fn image_name(image: &OwnedFd) -> anyhow::Result<std::ffi::OsString> {
    let link = format!("/proc/self/fd/{}", image.as_raw_fd());
    let path = std::fs::read_link(&link).with_context(|| format!("reading {link}"))?;
    Ok(service::image::installed_path_of(&path).into_os_string())
}

fn exec_bytes(
    encoded: &[u8],
    descriptors: &Descriptors,
    image: &OwnedFd,
    sysroot: Option<&Named>,
) -> anyhow::Result<std::convert::Infallible> {
    let mut file =
        proto::shared_memory::anonymous(encoded.len()).context("creating the handoff's file")?;
    file.write_all(encoded).context("writing the handoff")?;
    file.rewind().context("writing the handoff")?;
    let file = OwnedFd::from(file);
    // The next image goes on under this process's supervisor shell: it keeps the shell's link and
    // the lifeline's read end, which the shell's variable names to it. No request to the shell is
    // in flight from here until the exec.
    let shell = service::shell::get()
        .ok()
        .map(service::shell::Shell::exec_inheritance);
    let mut inherited = CloexecGuard::new();
    let kept = descriptors
        .iter()
        .chain(std::iter::once(&file))
        .map(AsFd::as_fd)
        .chain(
            shell
                .iter()
                .flat_map(service::shell::Inheritance::descriptors),
        );
    for descriptor in kept {
        inherited
            .inherit(descriptor)
            .context("keeping a descriptor across the exec")?;
    }
    let mut arguments = vec![image_name(image)?];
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
    let mut env_pairs = environment(std::env::vars_os(), sysroot);
    env_pairs.extend(shell.as_ref().map(service::shell::Inheritance::variable));
    env_pairs.push(format!("{EXEC_MONO_NS_ENV}={}", monotonic_ns()).into());
    let environment = c_strings(env_pairs.iter().map(std::ffi::OsString::as_os_str))?;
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

/// Has this process's supervisor shell execute this process's image in place of its own
/// (`service::shell::Shell::follow`), after an exec that this image went on from: the shell runs
/// the build the serving process runs from then on. A shell that cannot follow goes on with its
/// image, which is logged; the serving process goes on either way.
pub(crate) fn follow_shell() {
    let followed = (|| -> anyhow::Result<()> {
        let shell = service::shell::get()?;
        let image = std::fs::File::open("/proc/self/exe").context("opening this image")?;
        let program = std::env::args_os().next().unwrap_or_else(|| "hlse".into());
        shell.follow(image.as_fd(), vec![program, "serve".into()])?;
        Ok(())
    })();
    match followed {
        Ok(()) => info!("the supervisor shell runs this image"),
        Err(error) => warn!("the supervisor shell goes on with its previous image: {error:#}"),
    }
}

/// Asks `image`, run as a child process in an environment that states `sysroot`
/// ([`environment`]), to read `encoded` as the next image would ([`READ_OPTION`]); returns why it
/// does not state that it reads it: the child refuses the handoff, cannot read it, does not know
/// the option (an image older than it), cannot be run, or runs past [`CONFIRM_TIMEOUT`].
///
/// The child takes nothing over: it reads the handoff from its standard input, and none of the
/// descriptors the handoff names is passed to it.
fn confirm(encoded: &[u8], image: &OwnedFd, sysroot: Option<&Named>) -> anyhow::Result<()> {
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::process::CommandExt as _;

    // The image is run by its descriptor, which names the executable it was opened at even when
    // that path now holds another build. The kernel resolves the path before the exec closes
    // the descriptor in the child.
    let program = format!("/proc/self/fd/{}", image.as_raw_fd());
    let name = image_name(image)?;
    let variables = environment(std::env::vars_os(), sysroot);
    let variables = variables.iter().filter_map(|pair| {
        let bytes = pair.as_bytes();
        let at = bytes.iter().position(|&byte| byte == b'=')?;
        Some((
            std::ffi::OsStr::from_bytes(&bytes[..at]),
            std::ffi::OsStr::from_bytes(&bytes[at + 1..]),
        ))
    });
    let mut child = std::process::Command::new(&program)
        .arg0(name)
        .args(["serve", &format!("--{READ_OPTION}")])
        .env_clear()
        .envs(variables)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .context("running the image to read the handoff")?;

    // The handoff is written and the child's error read on threads of their own, so a child
    // that stops reading (one that exits on an option it does not know) or writes a long error
    // blocks neither. A write the child does not read fails, which its status then explains.
    let mut input = child.stdin.take().context("the child's standard input")?;
    let handoff = encoded.to_vec();
    let writer = std::thread::spawn(move || input.write_all(&handoff));
    let mut output = child.stderr.take().context("the child's standard error")?;
    let reader = std::thread::spawn(move || {
        let mut said = Vec::new();
        let _ = output.read_to_end(&mut said);
        said
    });

    let deadline = std::time::Instant::now() + CONFIRM_TIMEOUT;
    let status = loop {
        if let Some(status) = child
            .try_wait()
            .context("waiting for the image to read the handoff")?
        {
            break Some(status);
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    let _ = writer.join();
    let said = reader.join().unwrap_or_default();
    let said = String::from_utf8_lossy(&said);
    let said = said.trim();
    match status {
        Some(status) if status.success() => Ok(()),
        Some(status) => {
            anyhow::bail!("the image does not state that it reads the handoff ({status}): {said}")
        }
        None => anyhow::bail!(
            "the image did not state whether it reads the handoff within {CONFIRM_TIMEOUT:?}: \
             {said}"
        ),
    }
}

/// The environment the next image runs in, each variable as `NAME=value`: this image's
/// `variables` but the exec's own time stamp, with `HLSE_SYSROOT` as `sysroot` states it (set
/// to its directory, or removed so the image serves its own sysroot); `None` keeps it as it is.
fn environment(
    variables: impl Iterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
    sysroot: Option<&Named>,
) -> Vec<std::ffi::OsString> {
    let pair = |name: &std::ffi::OsStr, value: &std::ffi::OsStr| {
        let mut pair = name.to_owned();
        pair.push("=");
        pair.push(value);
        pair
    };
    let mut pairs: Vec<std::ffi::OsString> = variables
        .filter(|(name, _)| name != EXEC_MONO_NS_ENV)
        .filter(|(name, _)| sysroot.is_none() || name != compile::sysroot::VARIABLE)
        .map(|(name, value)| pair(&name, &value))
        .collect();
    if let Some(Named::Path(path)) = sysroot {
        pairs.push(pair(compile::sysroot::VARIABLE.as_ref(), path.as_os_str()));
    }
    pairs
}

/// RAII guard that clears `FD_CLOEXEC` for descriptors crossing `fexecve` and restores
/// `FD_CLOEXEC` on every modified descriptor if preparation or `fexecve` returns an error.
struct CloexecGuard<'a>(Vec<BorrowedFd<'a>>);

impl<'a> CloexecGuard<'a> {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn inherit(&mut self, descriptor: BorrowedFd<'a>) -> std::io::Result<()> {
        rustix::io::fcntl_setfd(descriptor, rustix::io::FdFlags::empty())?;
        self.0.push(descriptor);
        Ok(())
    }
}

impl Drop for CloexecGuard<'_> {
    fn drop(&mut self) {
        for descriptor in &self.0 {
            let _ = rustix::io::fcntl_setfd(descriptor, rustix::io::FdFlags::CLOEXEC);
        }
    }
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

/// Reads the handoff at `descriptor`, validates compatibility, and rebuilds the live leader,
/// daemon, listeners, and adopted connections. A handoff this image cannot read whole or does
/// not accept is refused: the previous image is executed again with its own handoff, the refusal
/// stated in it ([`refusal`]), and goes on serving.
pub(crate) async fn resume_handoff(
    descriptor: RawFd,
    shutdown: &CancellationToken,
) -> anyhow::Result<ResumedNode> {
    // The resumption's phases are logged with the time since this image began reading.
    let began = std::time::Instant::now();
    let exec_to_resume_ms = std::env::var(EXEC_MONO_NS_ENV)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|&sent| sent > 0)
        .map(|sent| monotonic_ns().saturating_sub(sent) / 1_000_000);
    info!(
        exec_to_resume_ms,
        "this image reads the handoff the previous one wrote"
    );
    // SAFETY: the previous image placed the handoff's file at this descriptor exclusively.
    let mut file = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(descriptor) });
    let mut encoded = Vec::new();
    file.read_to_end(&mut encoded)
        .context("reading the handoff")?;
    drop(file);
    if let Some(member_payload) = encoded.strip_prefix(MEMBER_HANDOFF_MAGIC) {
        return resume_member_handoff(member_payload, began)
            .map(|resumed| ResumedNode::Member(Box::new(resumed)));
    }
    let envelope: refusal::Envelope =
        service::msgpack::decode_lenient(&encoded).context("decoding the handoff's descriptors")?;
    let taken = take_descriptors(&envelope.descriptors);
    if let Some(reason) = envelope.refused.clone() {
        warn!(%reason, "the next image refused the handoff; this image goes on as it was");
        let handoff: Handoff =
            service::msgpack::decode_lenient(&encoded).context("decoding the handoff")?;
        let bound = Bound {
            network: None,
            moved: None,
        };
        return Box::pin(restore(
            handoff,
            taken,
            shutdown,
            Some(reason),
            began,
            bound,
        ))
        .await
        .map(|resumed| ResumedNode::Leader(Box::new(resumed)));
    }
    // A handoff this image cannot read whole is refused as one it reads and does not accept, so
    // the previous image goes on serving in either case.
    let admitted = async {
        let handoff: Handoff =
            service::msgpack::decode_lenient(&encoded).context("decoding the handoff")?;
        accepts(&handoff)?;
        let network = bind_network(&handoff)?;
        let moved = bind_moved_client_listener(&handoff.address, &handoff.config).await?;
        anyhow::Ok((handoff, network, moved))
    }
    .await;
    match admitted {
        Ok((handoff, network, moved)) => {
            info!(
                elapsed_ms = began.elapsed().as_millis() as u64,
                "this image accepts the handoff"
            );
            let bound = Bound { network, moved };
            Box::pin(restore(handoff, taken, shutdown, None, began, bound))
                .await
                .map(|resumed| ResumedNode::Leader(Box::new(resumed)))
        }
        Err(reason) => {
            warn!("this image refuses the handoff: {reason:#}");
            Err(refuse(&encoded, b"", &envelope, taken, reason))
        }
    }
}

/// The descriptors a handoff names, at the numbers the exec kept them at, closed on a later exec
/// unless one keeps them again.
fn take_descriptors(numbers: &[RawFd]) -> Vec<Option<OwnedFd>> {
    numbers
        .iter()
        .map(|&number| {
            // SAFETY: the previous image kept these descriptors open across the exec exclusively.
            let descriptor = unsafe { OwnedFd::from_raw_fd(number) };
            let _ = rustix::io::fcntl_setfd(&descriptor, rustix::io::FdFlags::CLOEXEC);
            Some(descriptor)
        })
        .collect()
}

/// Hands the handoff `payload` back to the previous image its `envelope` names, after the
/// `prefix` that tells its kind and refused for `reason`, with every descriptor the exec kept;
/// returns why that image did not replace this process.
fn refuse(
    payload: &[u8],
    prefix: &[u8],
    envelope: &refusal::Envelope,
    taken: Vec<Option<OwnedFd>>,
    reason: anyhow::Error,
) -> anyhow::Error {
    let previous = envelope
        .previous
        .and_then(|at| taken.get(at).and_then(Option::as_ref));
    let Some(previous) = previous else {
        return reason.context("the handoff names no image to go back to");
    };
    let previous = match previous.try_clone() {
        Ok(previous) => previous,
        Err(error) => {
            return reason.context(format!(
                "duplicating the previous image's descriptor failed: {error}"
            ));
        }
    };
    let payload = match refusal::refused(payload, &format!("{reason:#}")) {
        Ok(payload) => payload,
        Err(error) => {
            return reason.context(format!(
                "stating the refusal in the handoff failed: {error:#}"
            ));
        }
    };
    let given_back = [prefix, &payload].concat();
    let descriptors = Descriptors(taken);
    match exec_bytes(
        &given_back,
        &descriptors,
        &previous,
        envelope.sysroot.as_ref(),
    ) {
        Ok(never) => match never {},
        Err(error) => reason.context(format!("executing the previous image failed: {error:#}")),
    }
}

fn accepts_member(handoff: &MemberHandoff) -> anyhow::Result<()> {
    anyhow::ensure!(
        FORMATS.speaks(handoff.format),
        "the member handoff is of format {}; this image reads formats {FORMATS}",
        handoff.format
    );
    proto::ENGINE_INTERFACE
        .agree(handoff.versions)
        .with_context(|| {
            format!(
                "the previous member image speaks versions {} of the engine interface and this \
                 one {}, which share none",
                handoff.versions,
                proto::ENGINE_INTERFACE
            )
        })?;
    if let Some(claim) = handoff.storage
        && !storage::protocol::VERSIONS.speaks(claim)
    {
        anyhow::bail!(
            "the claim speaks version {claim} of the storage protocol, which this image \
             (versions {}) does not speak",
            storage::protocol::VERSIONS
        );
    }
    if let Some(state) = handoff.service.storage_state() {
        storage_server::Handoff::speaks(state).map_err(anyhow::Error::msg)?;
    }
    read_config(&handoff.config).context("reading the member's configuration")?;
    Ok(())
}

fn resume_member_handoff(
    encoded: &[u8],
    began: std::time::Instant,
) -> anyhow::Result<ResumedMember> {
    let envelope: refusal::Envelope = service::msgpack::decode_lenient(encoded)
        .context("decoding the member handoff's descriptors")?;
    let mut taken = take_descriptors(&envelope.descriptors);
    let decoded = service::msgpack::decode_lenient::<MemberHandoff>(encoded)
        .context("decoding the member handoff");
    let handoff = if envelope.refused.is_some() {
        // The previous image reads back the handoff it wrote.
        decoded?
    } else {
        // A handoff this image cannot read whole is refused as one it reads and does not accept.
        match decoded.and_then(|handoff| accepts_member(&handoff).map(|()| handoff)) {
            Ok(handoff) => handoff,
            Err(reason) => {
                warn!("this image refuses the member handoff: {reason:#}");
                return Err(refuse(
                    encoded,
                    MEMBER_HANDOFF_MAGIC,
                    &envelope,
                    taken,
                    reason,
                ));
            }
        }
    };
    let MemberHandoff {
        refused,
        deployment,
        config,
        host,
        rank,
        nodes,
        join,
        address,
        instance,
        versions,
        service,
        service_descriptors,
        command,
        exec_id,
        previous,
        sysroot,
        previous_build,
        ..
    } = handoff;
    let config = read_config(&config)?;
    let join = join
        .map(|endpoint| {
            endpoint
                .parse::<service::Endpoint>()
                .with_context(|| format!("parsing member join endpoint `{endpoint}`"))
        })
        .transpose()?;
    let identity = crate::config::Identity {
        host: host.clone(),
        rank,
        nodes,
        join,
        address,
    };
    let previous = match previous {
        Some(at) if refused.is_none() => {
            let image = take(&mut taken, at)?;
            Some(Previous::new(image, sysroot, previous_build, versions))
        }
        _ => None,
    };
    let supervisor_previous = previous
        .as_ref()
        .map(Previous::clone_backup)
        .transpose()
        .context("duplicating the previous member executable for supervision")?;
    let command = crate::connections::command::Listener::resume(
        resume_listener(command, &mut taken).context("resuming the member command socket")?,
        &deployment,
    )?;
    let service_fds: Vec<OwnedFd> = service_descriptors
        .into_iter()
        .map(|at| take(&mut taken, at))
        .collect::<anyhow::Result<_>>()?;
    let mut state =
        supervision::MemberState::adopt(host.clone(), service, service_fds, supervisor_previous)?;
    let (ok, error) = match refused {
        Some(reason) => (false, reason),
        None => (true, String::new()),
    };
    if let Err(reply_err) = state.reply_member_exec(exec_id, ok, error) {
        warn!(exec_id, host = %host, "sending member exec reply after resume failed: {reply_err:#}");
    }
    let daemon = Daemon::resume_member_state(state)?;
    let instance = service::Instance::resume(instance);
    let mut ready = Ready::new(None, instance.path());
    ready.report(service::State::Serving);
    info!(
        host = %host,
        exec_id,
        ok,
        elapsed_ms = began.elapsed().as_millis() as u64,
        "member daemon resumed across in-place exec"
    );
    Ok(ResumedMember {
        config,
        deployment,
        identity,
        instance,
        ready,
        command,
        daemon,
        previous,
    })
}

/// The sockets the other nodes reach this node at, bound when the configuration this image serves
/// with makes a leader that accepted no other node the leader of several: an update that lists
/// several `hosts` where the deployment was one node takes the daemon's exec
/// (`config::hosts_effect`), and this image binds, as a leader of several binds at its start, the
/// join listener at `admin_config.join` and the process socket on the address its entry, the
/// first of `hosts`, resolves to ([`supervision::Network`]). Returned with the endpoint members
/// join at; `None` for any other handoff. They are bound before this image takes anything over,
/// so one that cannot be bound refuses the handoff and the previous image goes on as it was.
///
/// # Errors
///
/// Fails when the configuration does not read, the first host resolves to no address, or a
/// socket cannot be bound.
fn bind_network(
    handoff: &Handoff,
) -> anyhow::Result<Option<(supervision::Network, service::Endpoint)>> {
    if !handoff.service.leads_alone() {
        return Ok(None);
    }
    let config = read_config(&handoff.config)?;
    let identity = crate::config::leader_identity(&config)?;
    let (Some(join), Some(address)) = (&identity.join, identity.address) else {
        return Ok(None);
    };
    let bound = supervision::Network::bind(address, join).with_context(|| {
        format!(
            "this node leads the deployment's {} nodes as {}, the first of `hosts`, and binds the \
             sockets the other nodes reach it at",
            identity.nodes, identity.host
        )
    })?;
    Ok(Some(bound))
}

/// Reads the handoff `encoded` (a leader's or a member's) as an image executed with it would
/// before taking anything over, and returns why this image would refuse it: it cannot read it
/// whole, or does not accept it. What the exec passes beside the handoff (its descriptors, the
/// addresses its listeners bind) is not read.
///
/// # Errors
///
/// Why this image would refuse the handoff.
pub(crate) fn reads(encoded: &[u8]) -> anyhow::Result<()> {
    if let Some(payload) = encoded.strip_prefix(MEMBER_HANDOFF_MAGIC) {
        let handoff: MemberHandoff =
            service::msgpack::decode_lenient(payload).context("decoding the member handoff")?;
        return accepts_member(&handoff);
    }
    let handoff: Handoff =
        service::msgpack::decode_lenient(encoded).context("decoding the handoff")?;
    accepts(&handoff)
}

fn accepts(handoff: &Handoff) -> anyhow::Result<()> {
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

/// The sockets this image bound while it accepted the handoff, before it took any descriptor, so
/// a socket that cannot be bound refuses the handoff and the previous image goes on serving.
struct Bound {
    /// The sockets a leader that began to lead several nodes bound for them, with the endpoint
    /// members join at ([`bind_network`]).
    network: Option<(supervision::Network, service::Endpoint)>,
    /// The client listener at the address the options this image serves with state, when they
    /// state another than the one the exec handed over ([`bind_moved_client_listener`]).
    moved: Option<Listener>,
}

/// Goes on with what `handoff` passed on, with the sockets this image `bound` as it accepted it.
async fn restore(
    handoff: Handoff,
    mut taken: Vec<Option<OwnedFd>>,
    shutdown: &CancellationToken,
    refused: Option<String>,
    began: std::time::Instant,
    bound: Bound,
) -> anyhow::Result<Resumed> {
    let Bound { network, moved } = bound;
    let elapsed_ms = || began.elapsed().as_millis() as u64;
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
        admin,
        command,
        commanded,
        connections,
        connection_fds,
        streams,
        jobs,
        then,
        submitted,
        admissions_paused,
        previous,
        versions,
        sysroot,
        previous_build,
        highest_epoch,
        launches,
        ..
    } = handoff;
    let jobs = taken_jobs(jobs, &mut taken)?;
    let next = match (then, submitted) {
        (_, Some(submitted)) => Next::Apply(submitted),
        (Some(change), None) => Next::Converge(change),
        (None, None) => Next::Serve,
    };
    let mut config = read_config(if refused.is_some() { &serving } else { &config })?;
    config.server_config.api_key = api_key;
    let stated = Stated::from_paths(stated);
    // An older daemon image that predates `previous_build` still records each replica's engine
    // build in `served.engine_config.executable`; infer the previous build from adopted replicas
    // when omitted so the supervisor strictly matches old-epoch restarts to the previous image.
    let current_build = compile::sysroot::engine_build();
    let previous_build =
        previous_build.or_else(|| inferred_previous_build(&replicas, &current_build));
    // The image that executed this one is held while a change it was executed for may still
    // roll back to it; an image executed to serve, or one that refused this image, is not.
    let previous = match previous {
        Some(at) if refused.is_none() => {
            let image = take(&mut taken, at)?;
            (next != Next::Serve).then(|| Previous::new(image, sysroot, previous_build, versions))
        }
        _ => None,
    };
    let supervisor_previous = previous
        .as_ref()
        .map(Previous::clone_backup)
        .transpose()
        .context("duplicating the previous leader executable for supervision")?;

    let listener_resumed = resume_client_listener(listener, moved, &mut taken)?;
    let admin = resume_listener(admin, &mut taken).context("resuming the admin socket")?;
    let command = crate::connections::command::Listener::resume(
        resume_listener(command, &mut taken).context("resuming the command's socket")?,
        &deployment,
    )?;
    let commanded = commanded.map(|at| take(&mut taken, at)).transpose()?;
    // A leader that leads several nodes from now on serves its process socket on its address,
    // where every node's engines reach it; members join it at its join listener, which its
    // readiness record states as one that accepted nodes before does.
    let (network, join) = match network {
        Some((network, join)) => (Some(network), Some(join)),
        None => (
            None,
            service.join_port().map(|port| service::Endpoint::Tcp {
                host: crate::config::leader_host(&config),
                port,
            }),
        ),
    };
    let processes = network.as_ref().map_or(processes, |network| {
        network.processes.endpoint().to_string()
    });
    let control = EngineControl::resume(
        take(&mut taken, requests.at)?,
        &requests.value,
        processes.clone(),
        crate::config::leader_host(&config),
        deployment.clone(),
    )?;

    let mut replicas = resume_controls(replicas, &mut taken)?;
    let leader_host = crate::config::leader_host(&config);
    if network.is_some() || !config.hosts.is_empty() {
        // When a single-node deployment grows to several nodes (or retries after an earlier
        // grow's rollback), the resumed leader adopts `hosts[0]` as its host identity. Rewrite
        // adopted single-node launches whose recorded host is not in `config.hosts` so
        // `serving_nodes_of` and GPU-claim reconstruction match the resumed host name without
        // touching replicas already placed on a member host.
        for (replica, _) in &mut replicas {
            rename_single_node_launch(&mut replica.served, &config.hosts, &leader_host);
        }
    }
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
    info!(
        elapsed_ms = elapsed_ms(),
        "this image goes on with the listeners and the engines' links"
    );
    let adopted_launches: Vec<proto::config::EngineArgs> = replicas
        .iter()
        .filter(|(replica, _)| replica.engine != 0)
        .map(|(replica, _)| replica.served.clone())
        .collect();
    // Pre-fix daemon images did not carry `highest_epoch` in `Handoff`; recover the deployment's
    // highest known epoch (including discarded trial epochs) from the Storage Server handoff so
    // the next epoch allocation never reuses a discarded epoch number.
    let highest_epoch = if highest_epoch > 0 {
        highest_epoch
    } else {
        service
            .storage_state()
            .and_then(|state| storage_server::Handoff::highest_epoch(state, &deployment))
            .unwrap_or(0)
    };
    let daemon = Daemon::resume(
        leader_host,
        Some(processes.clone()),
        service,
        service_fds,
        config.admin_config.node_lease,
        network,
        adopted_launches,
        supervisor_previous,
    )
    .context("resuming the node's daemon service")?;
    info!(
        elapsed_ms = elapsed_ms(),
        "this image goes on with the node's daemon service"
    );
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
    if highest_epoch > 0 {
        epoch_records.observe_epoch(highest_epoch);
    }
    // The launches are taken before the updater's thread reads the first event: the exit of an
    // engine the supervisor adopted alive finds its launch, and proves its end, here.
    updates.adopt_launches(launches);
    spawn_advancer(Arc::clone(&updates), awake).context("starting the updater's thread")?;
    let control = Arc::new(control);
    let adopted = adopt_replicas(&control, replicas, &config, &recorder).await?;
    let leader = build_adopted_leader(
        &config,
        &control,
        adopted,
        &adopted_pids,
        updates,
        &epoch_records,
        &recorder,
        jobs,
        adapters,
        admissions_paused,
        next == Next::Serve || refused.is_some(),
    )?;

    let instance = service::Instance::resume(instance);
    let mut ready = Ready::new(None, instance.path());
    ready.set_endpoints(
        Some(listener_resumed.endpoint()?),
        Some(service::Endpoint::unix(instance.path().join("admin.sock"))),
        join,
    );

    let conn_fds = connection_fds
        .into_iter()
        .map(|[socket, rx, tx]| {
            Ok((
                take(&mut taken, socket)?,
                take(&mut taken, rx)?,
                take(&mut taken, tx)?,
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let conn_count = conn_fds.len();
    let connections = ConnectionManager::resume(connections, conn_fds, shutdown.clone())?;
    info!(
        pid = std::process::id(),
        build = proto::BUILD,
        connections = conn_count,
        streams = streams.len(),
        elapsed_ms = elapsed_ms(),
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
        connections,
        streams,
        daemon,
        listener: listener_resumed,
        admin,
        command,
        next,
        refused,
        commanded,
        previous,
    })
}

/// The client listener the exec handed over; or `moved`, the one this image bound at the address
/// its options state, in its place, closing the handed-over one.
fn resume_client_listener(
    listener: Indexed<(ListenerHandoff, usize)>,
    moved: Option<Listener>,
    taken: &mut [Option<OwnedFd>],
) -> anyhow::Result<Listener> {
    let resumed = resume_listener(listener, taken).context("resuming the client listener")?;
    Ok(moved.unwrap_or(resumed))
}

/// The client listener bound at the address the configuration `printed` states, when it states
/// another than `bound_at`, the one the exec handed over; `None` when they are the same.
///
/// The handed-over listener stays open while this one binds, so an address that overlaps it,
/// such as the same port on another host address, cannot be bound and refuses the handoff: such a
/// move takes two updates, through a port no listener holds.
///
/// # Errors
///
/// Fails when the configuration does not read or the stated address cannot be bound.
async fn bind_moved_client_listener(
    bound_at: &AdminConfig,
    printed: &str,
) -> anyhow::Result<Option<Listener>> {
    let stated = read_config(printed)?.admin_config;
    let address = |admin: &AdminConfig| (admin.host.clone(), admin.port, admin.uds.clone());
    if address(bound_at) == address(&stated) {
        return Ok(None);
    }

    let moved = Listener::bind(&stated)
        .await
        .with_context(|| format!("binding the client listener at {:?}", address(&stated)))?;
    info!(
        host = stated.host,
        port = stated.port,
        "the client listener moves to the address the options state"
    );
    Ok(Some(moved))
}

/// Each replica the exec handed over with its engines' control connections, the scheduler's and
/// each peer's, resumed from the descriptors `taken`; none for an engine whose connection was not
/// handed over.
fn resume_controls(
    replicas: Vec<ReplicaHandoff>,
    taken: &mut [Option<OwnedFd>],
) -> anyhow::Result<Vec<(ReplicaHandoff, WorldControls)>> {
    let mut resume = |control: &Option<ControlHandoff>| {
        control
            .as_ref()
            .map(|(at, unix, received)| {
                service::Connection::resume(SocketHandoff {
                    descriptor: take(taken, *at)?,
                    unix: *unix,
                    received: received.clone(),
                })
                .context("resuming an engine's control connection")
            })
            .transpose()
    };
    replicas
        .into_iter()
        .map(|replica| {
            let head = resume(&replica.control)?;
            let peers = replica
                .peer_controls
                .iter()
                .map(&mut resume)
                .collect::<anyhow::Result<Vec<_>>>()?;
            Ok((replica, WorldControls { head, peers }))
        })
        .collect()
}

/// Infers the previous daemon's engine build from adopted replicas when resuming a handoff written
/// by an older daemon that did not record `previous_build`.
fn inferred_previous_build(replicas: &[ReplicaHandoff], current_build: &str) -> Option<String> {
    replicas
        .iter()
        .map(|replica| replica.served.engine_config.executable.as_str())
        .find(|build| !build.is_empty() && *build != current_build)
        .map(str::to_owned)
}

/// Rewrites a single-node launch's recorded host identity (`host`, `engine_host`, and matching
/// worker-group rank hosts) to `leader_host` when a deployment grows from one node to several.
/// Leaves multi-node worlds and launches already placed on a member of `hosts` untouched.
fn rename_single_node_launch(
    served: &mut proto::config::EngineArgs,
    hosts: &[String],
    leader_host: &str,
) {
    if served.world.is_some() {
        return;
    }
    let old_host = if !served.host.is_empty() {
        served.host.clone()
    } else {
        served.engine_config.parallel.engine_host.clone()
    };
    if old_host.is_empty() || old_host == leader_host || hosts.iter().any(|h| h == &old_host) {
        return;
    }
    if served.host == old_host {
        served.host = leader_host.to_owned();
    }
    if served.engine_config.parallel.engine_host == old_host {
        served.engine_config.parallel.engine_host = leader_host.to_owned();
    }
    for group in &mut served.engine_config.parallel.worker_groups {
        for rank in &mut group.ranks {
            if rank.host == old_host {
                rank.host = leader_host.to_owned();
            }
        }
    }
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

mod refusal;
#[cfg(test)]
mod tests;
