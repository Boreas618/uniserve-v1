//! A daemon's succession: handing a running daemon's listeners, OS connections and their
//! shared-memory buffers (`ConnectionsHandoff`), engines, storage server and supervision state to
//! a successor process of the next image while the deployment serves, and going on with them
//! there ([`succession`]).
//!
//! The successor checks what it would go on with before anything crosses, takes the storage
//! server over while the daemon serves on, and takes the rest at one boundary at which the
//! deployment stops for as long as the daemon's state takes to cross. The daemon goes on serving
//! with everything it held whenever the successor does not serve.

use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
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
pub use succession::OPTION;
use succession::{OrRefuse as _, Predecessor, Refusal, Sent, Successor};

/// The image a succession starts as the daemon's successor.
pub(crate) struct Target {
    /// The image's executable.
    pub(crate) image: OwnedFd,
    /// The sysroot the successor's environment states; `None` keeps this process's.
    pub(crate) sysroot: Option<Named>,
    /// What the succession does with the member daemons before the boundary.
    pub(crate) members: Members,
}

/// What a leader's succession does with its member daemons once the deployment stopped at a
/// boundary.
#[derive(Debug, Clone)]
pub(crate) enum Members {
    /// They go on with their images: the members of a change pass their deployments on to
    /// successors of their next images apart from this succession.
    Stay,
    /// They return to the images they kept before their last succession, the rollback of a
    /// change. They do so only once the deployment stopped at the boundary, right before this
    /// daemon's state crosses to a successor of its previous image, so no engine starts between
    /// the two and no world is launched across images of two builds. The token ends the members'
    /// wait when the leader stops. A succession that then does not happen leaves the members on
    /// their previous images under this image.
    RollBack(CancellationToken),
}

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

/// Serde helper encoding `Option<Vec<u8>>` as MessagePack binary rather than an integer array.
pub(crate) mod option_bytes {
    use serde::{Deserialize as _, Deserializer, Serializer};

    pub(crate) fn serialize<S: Serializer>(
        value: &Option<Vec<u8>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            Some(bytes) => serializer.serialize_some(serde_bytes::Bytes::new(bytes)),
            None => serializer.serialize_none(),
        }
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Vec<u8>>, D::Error> {
        Option::<serde_bytes::ByteBuf>::deserialize(deserializer)
            .map(|opt| opt.map(serde_bytes::ByteBuf::into_vec))
    }
}

/// Serde helper encoding `Vec<Vec<u8>>` as MessagePack binary elements rather than nested arrays.
mod vec_bytes {
    use serde::ser::SerializeSeq as _;
    use serde::{Deserialize as _, Deserializer, Serializer};

    pub(crate) fn serialize<S: Serializer>(
        value: &[Vec<u8>],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(value.len()))?;
        for item in value {
            seq.serialize_element(serde_bytes::Bytes::new(item))?;
        }
        seq.end()
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Vec<u8>>, D::Error> {
        Vec::<serde_bytes::ByteBuf>::deserialize(deserializer).map(|items| {
            items
                .into_iter()
                .map(serde_bytes::ByteBuf::into_vec)
                .collect()
        })
    }
}

/// One in-flight compute response (streaming SSE or accumulated JSON body) preserved across the
/// daemon's succession so the successor takes over the engine request stream and finishes
/// writing to the inherited client connection.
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
    #[serde(default, with = "option_bytes")]
    pub(crate) record: Option<Vec<u8>>,
    /// What the stream's events carry across the succession beside the stream and the record,
    /// for a response of one choice.
    #[serde(default)]
    pub(crate) continuity: crate::leader::migration::Continuity,
    #[serde(with = "serde_bytes")]
    pub(crate) session: Vec<u8>,
    pub(crate) streamed: bool,
    pub(crate) return_logprobs: bool,
    /// Prost-encoded `wire::TimedEvent`s already consumed from the engine before the boundary
    /// (for non-streaming responses accumulating events or a lookahead event from logprob
    /// pairing).
    #[serde(default, with = "vec_bytes")]
    pub(crate) buffered_events: Vec<Vec<u8>>,
    /// Every choice of a response of several, in index order, each with its own engine stream;
    /// empty for a response of one, whose stream the fields above state.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) choices: Vec<super::choices::ChoiceHandoff>,
}

/// Pauses active response streams at the succession's boundary once inbound accepts have drained
/// and before outbound sockets flush; dropping the returned guard resumes paused streams if the
/// successor does not serve.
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
}

/// Everything the successor restored from its predecessor's boundary, ready for the node loop to
/// serve.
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
    pub(crate) commanded: Option<OwnedFd>,
    pub(crate) previous: Option<Previous>,
}

/// Everything a member's successor restored from its predecessor's boundary, ready to continue
/// serving.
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

/// Which node role a succession restored.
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

/// The image whose daemon passed the deployment on to this one for a change, which this daemon
/// passes it back to, in a successor of that image, should the change not converge. While it is
/// held the daemon greets every connection within the versions that image speaks too
/// ([`supervision::Within`]), so the image takes each connection back; dropping it, once the
/// change converged, widens the window again.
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
    /// succession preserves the original rollback target and the supervisor can restart adopted
    /// engines of that build.
    pub(crate) fn clone_backup(&self) -> std::io::Result<supervision::PreviousImage> {
        Ok(supervision::PreviousImage {
            build: self.build.clone(),
            image: self.image.try_clone()?,
            sysroot: self.sysroot.clone(),
        })
    }

    /// The image's descriptor, the sysroot its successor starts with, and the narrowed window,
    /// which the caller keeps until a successor of the image either served or did not.
    pub(crate) fn into_parts(self) -> (OwnedFd, Option<Named>, supervision::Within) {
        (self.image, self.sysroot, self.within)
    }
}

/// What a daemon proposes to its successor before anything crosses: everything the successor
/// checks it goes on with, so that one that would not refuses while the daemon serves on.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum Proposal {
    Leader(LeaderProposal),
    Member(MemberProposal),
}

/// A leader's proposal ([`Proposal`]).
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct LeaderProposal {
    /// The format of the boundary's handoff ([`Handoff`]).
    format: u32,
    /// The versions of the engine interface this image speaks.
    versions: service::Versions,
    /// The versions the deployment's connections agreed on, which the successor must speak.
    spoken: Vec<u32>,
    /// The version of the storage protocol the node's claim agreed on.
    storage: Option<u32>,
    /// The configuration the successor serves with, printed.
    config: String,
    /// Each replica's configuration, printed.
    replicas: Vec<String>,
    /// The address the client listener this daemon hands over is bound at.
    address: AdminConfig,
}

/// A member's proposal ([`Proposal`]).
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct MemberProposal {
    /// The format of the boundary's handoff ([`MemberHandoff`]).
    format: u32,
    /// The versions of the engine interface this image speaks.
    versions: service::Versions,
    /// The version of the storage protocol the node's claim agreed on.
    storage: Option<u32>,
    /// The member's configuration, printed.
    config: String,
    /// The member's node in the deployment, which its storage server serves the node as.
    host: String,
}

/// What a member daemon hands its successor at its boundary, beside the descriptors it names by
/// their index in the boundary's frame.
#[derive(Debug, Serialize, Deserialize)]
struct MemberHandoff {
    deployment: String,
    host: String,
    rank: u32,
    nodes: u32,
    join: Option<String>,
    address: Option<std::net::IpAddr>,
    instance: PathBuf,
    versions: service::Versions,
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
}

/// What a leader daemon hands its successor at its boundary, beside the descriptors it names by
/// their index in the boundary's frame. The configuration it serves with is the proposal's
/// ([`LeaderProposal`]), which the successor read before.
#[derive(Debug, Serialize, Deserialize)]
struct Handoff {
    stated: Vec<String>,
    api_key: Option<String>,
    processes: String,
    instance: PathBuf,
    deployment: String,
    versions: service::Versions,
    /// The versions the deployment's connections agreed on at the boundary, which the successor
    /// checks again: a connection may have greeted since the proposal.
    spoken: Vec<u32>,
    /// The version of the storage protocol the node's claim agreed on at the boundary.
    storage: Option<u32>,
    requests: Indexed<String>,
    replicas: Vec<ReplicaHandoff>,
    adapters: std::collections::BTreeMap<String, Adapter>,
    service: ServiceHandoff,
    service_descriptors: Vec<usize>,
    listener: Indexed<(ListenerHandoff, usize)>,
    admin: Indexed<(ListenerHandoff, usize)>,
    command: Indexed<(ListenerHandoff, usize)>,
    commanded: Option<usize>,
    connections: ConnectionsHandoff,
    /// Three descriptor indices `(socket_fd, rx_memfd, tx_memfd)` per connection in
    /// `connections.connections`. Buffered socket payloads live exclusively in the inherited
    /// `rx_memfd` and `tx_memfd` files rather than being duplicated in `connections.machine`.
    connection_fds: Vec<[usize; 3]>,
    streams: Vec<StreamHandoff>,
    /// The leader's job records, in creation order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    jobs: Vec<JobHandoff>,
    then: Option<Change>,
    /// The submission the successor reads and applies ([`Next::Apply`]); a handoff that states
    /// none hands over a revision this daemon began, in `then`, or nothing to converge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    submitted: Option<Submitted>,
    admissions_paused: bool,
    previous: Option<usize>,
    /// What the environment of this daemon's image states of the sysroot, which a successor of
    /// that image again restores.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sysroot: Option<Named>,
    /// The `compile::sysroot::engine_build()` identity of the `previous` executable, carried so
    /// the resumed leader supervisor matches adopted old-epoch relaunches to that image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    previous_build: Option<String>,
    /// Monotonic high-water mark of every epoch number issued or observed by this deployment,
    /// so rolled-back/discarded epoch numbers are never reused.
    highest_epoch: u64,
    /// Every launch the leader's updater knows ([`Updater::launch_records`]), so the successor's
    /// retention of a closed epoch still proves the engines this daemon saw end.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    launches: Vec<LaunchRecord>,
}

/// One job record as a boundary hands it over ([`crate::leader::jobs::SavedJob`]): the record, the
/// media it holds by the index of its shared memory's descriptor, and where a running job's
/// stream stopped.
#[derive(Debug, Serialize, Deserialize)]
struct JobHandoff {
    /// The record, as the request interface's `JobRecord` message.
    #[serde(with = "serde_bytes")]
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

/// The job records `kept` as the successor reads them, each medium's shared memory passed by a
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
                    .context("passing a job's media to the successor")?;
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

/// The job records `handed` as the predecessor kept them, each medium mapped from its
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

/// Resumes the jobs a boundary's pause stopped when the successor does not serve.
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

/// The descriptors a boundary hands over, by their index in the handoff, each taken back when
/// the successor does not serve.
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

    /// The descriptor at `index`, taken back when the successor did not serve.
    fn take(&mut self, index: usize) -> Option<OwnedFd> {
        self.0.get_mut(index).and_then(Option::take)
    }

    /// Every descriptor in index order, as the boundary's frame carries them. Each index holds
    /// one until the successor's answer.
    fn borrowed(&self) -> anyhow::Result<Vec<BorrowedFd<'_>>> {
        self.0
            .iter()
            .enumerate()
            .map(|(index, descriptor)| {
                descriptor
                    .as_ref()
                    .map(AsFd::as_fd)
                    .with_context(|| format!("the boundary's descriptor {index} was taken"))
            })
            .collect()
    }
}

fn take(taken: &mut [Option<OwnedFd>], index: usize) -> anyhow::Result<OwnedFd> {
    taken
        .get_mut(index)
        .and_then(Option::take)
        .with_context(|| format!("the handoff lacks its descriptor {index}"))
}

/// Passes the deployment captured in `ctx` on to a successor process of `target`'s image, and
/// ends this process once the successor serves it.
///
/// The successor first checks the proposal ([`LeaderProposal`]) and takes the storage server over
/// while the deployment serves ([`succession`]). Then the deployment stops at a boundary, and its
/// state crosses: everything handed over is given back to this daemon when the successor does
/// not serve, in the reverse order it was taken: the storage server, the engines' control
/// connections and the daemon's service (whose thread goes on from its handoff), then the
/// connections ([`crate::connections::Held`]), the paused responses (which go on in this
/// daemon), accept driving, the listeners' intake, and the leader's admissions; so a succession
/// that does not happen leaves every engine supervised and every client served.
///
/// The target's `sysroot` states the sysroot the successor serves with, as its environment's
/// `HLSE_SYSROOT` names it ([`Named`]): the command's for a submission, the image's own for a
/// successor of an image again; `None` keeps this process's environment.
///
/// # Errors
///
/// Why the successor did not serve; this daemon serves on.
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
    } = ctx;

    // What the successor would go on with, which it checks while the deployment serves.
    let own_sysroot = Named::of_process()?;
    let engines = leader.engine_handoff()?;
    let serving = engines[0].config.clone();
    let node = crate::config::leader_host(&serving);
    let options = config.unwrap_or_else(|| serving.clone());
    let proposal = Proposal::Leader(LeaderProposal {
        format: FORMATS.newest(),
        versions: proto::ENGINE_INTERFACE,
        spoken: spoken_versions(&daemon, &engines),
        storage: storage_version(&daemon),
        config: crate::config::printed(&options)?,
        replicas: engines
            .iter()
            .map(|replica| crate::config::printed(&replica.config))
            .collect::<anyhow::Result<Vec<_>>>()?,
        address,
    });
    let began = std::time::Instant::now();
    let mut successor = {
        let daemon = Arc::clone(&daemon);
        tokio::task::spawn_blocking(move || -> anyhow::Result<Successor> {
            let mut successor = Successor::start(&image, sysroot.as_ref())?;
            successor.propose(proposal)?;
            let told = successor.hand_storage(|channel| {
                service::lock(&daemon)
                    .as_ref()
                    .context("the daemon's service is not running")?
                    .hand_storage(channel)
            })?;
            if let Some(told) = told {
                let handing = std::time::Instant::now();
                successor.storage_handed(told.recv())?;
                info!(
                    elapsed_ms = handing.elapsed().as_millis() as u64,
                    "the storage server passed itself on while the deployment served"
                );
            }
            Ok(successor)
        })
        .await
        .context("starting the successor panicked")??
    };
    info!(
        elapsed_ms = began.elapsed().as_millis() as u64,
        "the successor accepted the deployment: it stops at a boundary"
    );

    // From here on the storage server may serve in the successor: a succession that stops before
    // the boundary leaves takes it back first ([`abandon`]).
    let stopped = std::time::Instant::now();
    let _quiet = leader.quiesce().await;
    leader.end_standbys().await;
    // From here on a client that connects waits in a listener's backlog for the successor, and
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
    let pause_ms = stopped.elapsed().as_secs_f64() * 1e3;

    // What can fail without having handed anything over.
    let prepared = (|| {
        let engines = leader.engine_handoff()?;
        let processes = service::lock(&daemon)
            .as_ref()
            .and_then(Daemon::address)
            .context("this daemon serves no process socket")?
            .to_owned();
        let control = leader
            .control()
            .context("this leader starts no engine of its own")?;
        let replica_configs = engines
            .iter()
            .map(|replica| crate::config::printed(&replica.config))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let requests_descriptor = control.duplicate_requests()?;
        anyhow::Ok((
            engines,
            processes,
            control,
            replica_configs,
            requests_descriptor,
        ))
    })();
    let (engines, processes, control, replica_configs, requests_descriptor) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => return Err(abandon(successor, &daemon, &node, error)),
    };
    if let Members::RollBack(shutdown) = &members {
        crate::node::serve::roll_back_members(&daemon, None, shutdown).await;
    }

    let t_connections = std::time::Instant::now();
    let mut descriptors = Descriptors::default();
    let (connections_handoff, conn_fd_triples, _held) = match connections.hand_over().await {
        Ok(handed) => handed,
        Err(error) => {
            let error = anyhow::Error::new(error)
                .context("handing over live connections and shared-memory buffers");
            return Err(abandon(successor, &daemon, &node, error));
        }
    };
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
    let jobs = match hand_jobs(jobs, &mut descriptors) {
        Ok(jobs) => jobs,
        Err(error) => return Err(abandon(successor, &daemon, &node, error)),
    };

    // The engines' control connections: each is given back to its client unless the successor
    // serves.
    let (replicas, controlled) = match hand_controls(&engines, replica_configs, &mut descriptors) {
        Ok(handed) => handed,
        Err(error) => return Err(abandon(successor, &daemon, &node, error)),
    };
    let connections_ms = t_connections.elapsed().as_secs_f64() * 1e3;

    let t_service = std::time::Instant::now();
    let service_handover = service::lock(&daemon)
        .as_mut()
        .context("the daemon's service is not running")
        .and_then(Daemon::hand_over);
    let (service, service_descriptors) = match service_handover {
        Ok(handed) => handed,
        Err(error) => {
            give_back_controls(&mut descriptors, &replicas, controlled);
            return Err(abandon(successor, &daemon, &node, error));
        }
    };
    let service_ms = t_service.elapsed().as_secs_f64() * 1e3;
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
    let handoff = Handoff {
        stated: stated.paths(),
        api_key: options.server_config.api_key.clone(),
        processes,
        instance,
        deployment,
        versions: proto::ENGINE_INTERFACE,
        spoken: spoken_versions(&daemon, &engines),
        storage: storage_version(&daemon),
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
    };
    // The engines dial the request socket again once the successor goes on; the dial waits in
    // its backlog until the successor accepts it.
    for replica in &engines {
        if let Some(client) = &replica.client {
            client.attach(&handoff.requests.value);
        }
    }
    let t_encode = std::time::Instant::now();
    let mut handoff_bytes = 0usize;
    let mut encode_ms = 0.0_f64;
    let mut cross_ms = 0.0_f64;
    let crossed = service::msgpack::encode(&handoff)
        .context("encoding the handoff")
        .and_then(|encoded| {
            handoff_bytes = encoded.len();
            encode_ms = t_encode.elapsed().as_secs_f64() * 1e3;
            Ok((encoded, descriptors.borrowed()?))
        })
        .map_err(|error| Refusal {
            error,
            storage: None,
        })
        .and_then(|(encoded, borrowed)| {
            let t_cross = std::time::Instant::now();
            let result = successor.cross(encoded, &borrowed, &node);
            cross_ms = t_cross.elapsed().as_secs_f64() * 1e3;
            result
        });
    match crossed {
        Ok(()) => {
            info!(
                boundary_ms = stopped.elapsed().as_millis() as u64,
                pause_ms,
                connections_ms,
                service_ms,
                encode_ms,
                cross_ms,
                handoff_bytes,
                "the successor serves the deployment"
            );
            if let Err(error) = successor.pass() {
                warn!("the successor serves, not as the shell's serving process: {error:#}");
            }
            succession::end(0)
        }
        Err(Refusal { error, storage }) => {
            // A boundary that never left leaves the storage server in the successor, which gives
            // it back once told this daemon goes on.
            let storage = storage.map(|s| *s).or_else(|| successor.abandon(&node));
            take_back(
                &daemon,
                &serving,
                handoff,
                &mut descriptors,
                controlled,
                storage,
            );
            Err(error)
        }
    }
}

/// The versions of the engine interface the deployment's connections agreed on: those the
/// daemon's service keeps (`Daemon::spoken`) and those of `engines`' request links.
fn spoken_versions(
    daemon: &Mutex<Option<Daemon>>,
    engines: &[crate::leader::replica::EngineHandoff],
) -> Vec<u32> {
    let spoken = service::lock(daemon)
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
    versions.into_iter().collect()
}

/// The version of the storage protocol the node's claim agreed on.
fn storage_version(daemon: &Mutex<Option<Daemon>>) -> Option<u32> {
    service::lock(daemon)
        .as_ref()
        .map(Daemon::spoken)
        .unwrap_or_default()
        .storage
}

/// Stops a succession before its boundary left, for `error`: the successor gives back the
/// storage server it took over, as the node `node`'s, which the daemon's service goes on with.
fn abandon(
    successor: Successor,
    daemon: &Mutex<Option<Daemon>>,
    node: &str,
    error: anyhow::Error,
) -> anyhow::Error {
    warn!("the succession stops before its boundary: {error:#}");
    if let Some(storage) = successor.abandon(node) {
        match service::lock(daemon).as_ref() {
            Some(daemon) => daemon.take_storage_back(storage),
            None => {
                warn!("the daemon's service does not run: the storage server handed back stops")
            }
        }
    }
    error
}

/// Takes back, after a successor that did not serve, what the boundary handed over in
/// `handoff`: the engines' control connections (`controlled`) and the daemon's service, whose
/// thread goes on from its handoff on the host `serving` names with `storage`, the storage
/// server the successor handed back. A service that cannot go on is logged.
fn take_back(
    daemon: &Mutex<Option<Daemon>>,
    serving: &Config,
    handoff: Handoff,
    descriptors: &mut Descriptors,
    controlled: Controlled,
    storage: Option<storage_server::Storage>,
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
        (Some(daemon), Some(fds)) => daemon.take_back(host, service, fds, storage),
        _ => Err(anyhow::anyhow!(
            "the daemon's service handoff lacks its descriptors"
        )),
    };
    if let Err(again) = taken_back {
        warn!("the daemon's service did not go on after its successor did not serve: {again:#}");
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

/// Returned when [`exec_member`] did not pass the member on.
pub(crate) struct MemberExecFailure {
    pub(crate) state: Option<supervision::MemberState>,
    pub(crate) command: crate::connections::command::Listener,
    pub(crate) error: anyhow::Error,
}

/// Passes a member daemon on to a successor process of `image`, preserving its storage server,
/// GPU claims, supervised engines, leader connection and command listener, and ends this
/// process once the successor serves; the successor answers the leader's exec `exec_id`. A
/// member that does not pass on returns `state: Some(...)`, with everything it held, so it
/// replies and keeps serving untouched.
pub(crate) fn exec_member(
    ctx: MemberExecContext,
    exec_id: u64,
    image: OwnedFd,
    sysroot: Option<Named>,
    previous: Option<supervision::PreviousImage>,
) -> Result<std::convert::Infallible, Box<MemberExecFailure>> {
    let MemberExecContext {
        config,
        deployment,
        identity,
        instance,
        mut command,
        mut state,
    } = ctx;
    let failed = |state, command, error| {
        Err(Box::new(MemberExecFailure {
            state: Some(state),
            command,
            error,
        }))
    };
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
            Err(error) => return failed(state, command, error),
        },
        None => (None, None, None),
    };
    let config_printed = match crate::config::printed(&config) {
        Ok(printed) => printed,
        Err(error) => return failed(state, command, error),
    };
    let node = identity.host.clone();
    let proposal = Proposal::Member(MemberProposal {
        format: FORMATS.newest(),
        versions: proto::ENGINE_INTERFACE,
        storage: state.storage_version(),
        config: config_printed,
        host: node.clone(),
    });
    let started = Successor::start(&image, sysroot.as_ref()).and_then(|mut successor| {
        successor.propose(proposal)?;
        Ok(successor)
    });
    let mut successor = match started {
        Ok(successor) => successor,
        Err(error) => return failed(state, command, error),
    };

    // The storage server passes itself on while the member's lease goes on: its service loop
    // has ended for the exec.
    let told = successor.hand_storage(|channel| state.local.claims.hand_storage(channel));
    let handed = match told {
        Ok(Some(told)) => successor.storage_handed(state.beating(move || told.recv())),
        Ok(None) => Ok(()),
        Err(error) => Err(error),
    };
    if let Err(error) = handed {
        return failed(state, command, error);
    }
    // From here on the storage server may serve in the successor: a member that stops before the
    // boundary left takes it back first.
    let abandon = |successor: Successor, state: &mut supervision::MemberState| {
        if let Some(storage) = successor.abandon(&node) {
            state.local.claims.take_storage_back(storage);
        }
    };

    let (cmd_handoff, cmd_fds) = match command.hand_over() {
        Ok(handed) => handed,
        Err(error) => {
            abandon(successor, &mut state);
            let error =
                anyhow::Error::new(error).context("handing over the member command listener");
            return failed(state, command, error);
        }
    };
    let (service, service_fds) = match state.hand_over() {
        Ok(handed) => handed,
        Err(failure) => {
            // A service that handed nothing over is given back the storage server; one whose
            // leader connection failed after its local part crossed holds nothing to go on with.
            let storage = successor.abandon(&node);
            let state = failure.state.map(|mut state| {
                if let Some(storage) = storage {
                    state.local.claims.take_storage_back(storage);
                }
                *state
            });
            return Err(Box::new(MemberExecFailure {
                state,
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
    let handoff = MemberHandoff {
        deployment,
        host: identity.host.clone(),
        rank: identity.rank,
        nodes: identity.nodes,
        join: identity.join.as_ref().map(ToString::to_string),
        address: identity.address,
        instance,
        versions: proto::ENGINE_INTERFACE,
        service,
        service_descriptors,
        command: command_at,
        exec_id,
        previous,
        sysroot: previous_sysroot,
        previous_build,
    };
    let stopped = std::time::Instant::now();
    let crossed = service::msgpack::encode(&handoff)
        .context("encoding the member handoff")
        .and_then(|encoded| Ok((encoded, descriptors.borrowed()?)))
        .map_err(|error| Refusal {
            error,
            storage: None,
        })
        .and_then(|(encoded, borrowed)| successor.cross(encoded, &borrowed, &node));
    let (error, storage) = match crossed {
        Ok(()) => {
            info!(
                exec_id,
                boundary_ms = stopped.elapsed().as_millis() as u64,
                "the member's successor serves"
            );
            if let Err(error) = successor.pass() {
                warn!("the successor serves, not as the shell's serving process: {error:#}");
            }
            succession::end(0)
        }
        Err(Refusal { error, storage }) => (
            error,
            storage.map(|s| *s).or_else(|| successor.abandon(&node)),
        ),
    };
    // The successor did not serve: the member's service goes on from its own handoff.
    let service_fds: Option<Vec<OwnedFd>> = handoff
        .service_descriptors
        .iter()
        .map(|&at| descriptors.take(at))
        .collect();
    let restored = service_fds
        .context("the member service handoff lacks its descriptors")
        .and_then(|fds| {
            supervision::MemberState::adopt(identity.host, handoff.service, fds, storage, None)
        });
    match restored {
        Ok(state) => failed(state, command, error),
        Err(restore_err) => Err(Box::new(MemberExecFailure {
            state: None,
            command,
            error: restore_err.context(format!("the member's successor did not serve ({error:#})")),
        })),
    }
}

/// The program name a successor of `image` is started with (its `argv[0]`): the path `image`
/// was installed at, as the kernel states it for the descriptor, also for a copy of the image
/// resident in memory ([`service::image::installed_path_of`]). A process listing then names the
/// executable that runs, not the one the process was first started from.
///
/// # Errors
///
/// The kernel states no path for the descriptor.
fn image_name(image: &OwnedFd) -> anyhow::Result<std::ffi::OsString> {
    let link = format!("/proc/self/fd/{}", std::os::fd::AsRawFd::as_raw_fd(image));
    let path = std::fs::read_link(&link).with_context(|| format!("reading {link}"))?;
    Ok(service::image::installed_path_of(&path).into_os_string())
}

/// Has this process's supervisor shell execute this process's image in place of its own
/// (`service::shell::Shell::follow`), once this process serves as the successor of a daemon:
/// the shell runs the build the serving process runs from then on. A shell that cannot follow
/// goes on with its image, which is logged; the serving process goes on either way.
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

/// Succeeds the daemon at the other end of `channel` ([`succession`]): checks its proposal,
/// takes its storage server over, restores what its boundary hands over and serves it. Every
/// failure after the proposal arrived refuses the succession, which ends this process and leaves
/// the predecessor serving ([`Predecessor::refuse`]).
///
/// # Errors
///
/// Fails, before anything was taken over, when `channel` is not the predecessor's.
pub(crate) async fn succeed(
    channel: OwnedFd,
    shutdown: &CancellationToken,
) -> anyhow::Result<ResumedNode> {
    let began = std::time::Instant::now();
    let mut predecessor = Predecessor::new(channel)?;
    let proposal = predecessor.proposal().or_refuse(&mut predecessor);
    match proposal {
        Proposal::Leader(proposal) => {
            let accepted = async {
                let config = accepts(&proposal)?;
                let moved = bind_moved_client_listener(&proposal.address, &config).await?;
                anyhow::Ok((config, moved))
            }
            .await;
            let (config, moved) = accepted.or_refuse(&mut predecessor);
            predecessor.accept().or_refuse(&mut predecessor);
            info!(
                elapsed_ms = began.elapsed().as_millis() as u64,
                "this process accepts the deployment"
            );
            let node = crate::config::leader_host(&config);
            let Sent::Boundary {
                handoff,
                descriptors,
            } = predecessor.wait(&node).or_refuse(&mut predecessor)
            else {
                predecessor.refuse(&anyhow::anyhow!("the predecessor goes on serving"));
            };
            let boundary = std::time::Instant::now();
            let handoff_bytes = handoff.len();
            let handoff: Handoff = service::msgpack::decode_lenient(&handoff)
                .context("decoding the handoff")
                .or_refuse(&mut predecessor);
            let decode_ms = boundary.elapsed().as_secs_f64() * 1e3;
            accepts_boundary(&handoff, &proposal).or_refuse(&mut predecessor);
            let storage = predecessor.take_storage();
            let resumed = Box::pin(restore(
                handoff,
                config,
                descriptors,
                shutdown,
                moved,
                storage,
                &mut predecessor,
            ))
            .await;
            info!(
                restore_ms = boundary.elapsed().as_millis() as u64,
                decode_ms,
                handoff_bytes,
                "this process serves the deployment the boundary handed over"
            );
            predecessor.serve();
            Ok(ResumedNode::Leader(Box::new(resumed)))
        }
        Proposal::Member(proposal) => {
            let config = accepts_member(&proposal).or_refuse(&mut predecessor);
            predecessor.accept().or_refuse(&mut predecessor);
            let Sent::Boundary {
                handoff,
                descriptors,
            } = predecessor.wait(&proposal.host).or_refuse(&mut predecessor)
            else {
                predecessor.refuse(&anyhow::anyhow!("the predecessor goes on serving"));
            };
            let boundary = std::time::Instant::now();
            let handoff: MemberHandoff = service::msgpack::decode_lenient(&handoff)
                .context("decoding the member handoff")
                .or_refuse(&mut predecessor);
            let storage = predecessor.take_storage();
            let mut restored =
                restore_member(handoff, config, descriptors, storage, &mut predecessor);
            info!(
                exec_id = restored.exec_id,
                restore_ms = boundary.elapsed().as_millis() as u64,
                "this process serves the member the boundary handed over"
            );
            predecessor.serve();
            if let Err(error) =
                restored
                    .state
                    .reply_member_exec(restored.exec_id, true, String::new())
            {
                warn!(
                    exec_id = restored.exec_id,
                    "answering the leader's exec failed: {error:#}"
                );
            }
            let RestoredMember {
                config,
                deployment,
                identity,
                instance,
                ready,
                command,
                previous,
                state,
                ..
            } = restored;
            let daemon = Daemon::resume_member_state(state)?;
            Ok(ResumedNode::Member(Box::new(ResumedMember {
                config,
                deployment,
                identity,
                instance,
                ready,
                command,
                daemon,
                previous,
            })))
        }
    }
}

/// Checks a member's proposal: its configuration, which is returned, read, and its formats and
/// versions spoken.
fn accepts_member(proposal: &MemberProposal) -> anyhow::Result<Config> {
    anyhow::ensure!(
        FORMATS.speaks(proposal.format),
        "the member handoff is of format {}; this image reads formats {FORMATS}",
        proposal.format
    );
    proto::ENGINE_INTERFACE
        .agree(proposal.versions)
        .with_context(|| {
            format!(
                "the member's daemon speaks versions {} of the engine interface and this image \
                 {}, which share none",
                proposal.versions,
                proto::ENGINE_INTERFACE
            )
        })?;
    speaks_storage(proposal.storage)?;
    read_config(&proposal.config).context("reading the member's configuration")
}

/// A member restored from its predecessor's boundary, whose daemon goes on from `state` once it
/// answered the leader's exec `exec_id`.
struct RestoredMember {
    config: Config,
    deployment: String,
    identity: crate::config::Identity,
    instance: service::Instance,
    ready: Ready,
    command: crate::connections::command::Listener,
    previous: Option<Previous>,
    state: supervision::MemberState,
    exec_id: u64,
}

/// Goes on with the member `handoff` passed on, with the descriptors its boundary carried, the
/// configuration its proposal stated, and `storage`, the storage server it passed on before.
/// Every failure refuses the succession ([`Predecessor::refuse`]).
fn restore_member(
    handoff: MemberHandoff,
    config: Config,
    descriptors: Vec<OwnedFd>,
    storage: Option<(storage_server::Storage, Vec<(String, u64)>)>,
    predecessor: &mut Predecessor,
) -> RestoredMember {
    let mut taken: Vec<Option<OwnedFd>> = descriptors.into_iter().map(Some).collect();
    let MemberHandoff {
        deployment,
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
    } = handoff;
    let join = join
        .map(|endpoint| {
            endpoint
                .parse::<service::Endpoint>()
                .with_context(|| format!("parsing member join endpoint `{endpoint}`"))
        })
        .transpose()
        .or_refuse(predecessor);
    let identity = crate::config::Identity {
        host: host.clone(),
        rank,
        nodes,
        join,
        address,
    };
    let previous = previous
        .map(|at| {
            take(&mut taken, at)
                .map(|image| Previous::new(image, sysroot, previous_build, versions))
        })
        .transpose()
        .or_refuse(predecessor);
    let supervisor_previous = previous
        .as_ref()
        .map(Previous::clone_backup)
        .transpose()
        .context("duplicating the previous member executable for supervision")
        .or_refuse(predecessor);
    let command = resume_listener(command, &mut taken)
        .context("resuming the member command socket")
        .and_then(|listener| crate::connections::command::Listener::resume(listener, &deployment))
        .or_refuse(predecessor);
    let service_fds: Vec<OwnedFd> = service_descriptors
        .into_iter()
        .map(|at| take(&mut taken, at))
        .collect::<anyhow::Result<_>>()
        .or_refuse(predecessor);
    let state = supervision::MemberState::adopt(
        host,
        service,
        service_fds,
        storage.map(|(storage, _)| storage),
        supervisor_previous,
    )
    .or_refuse(predecessor);
    let instance = service::Instance::resume(instance);
    let mut ready = Ready::new(None, instance.path());
    ready.report(service::State::Serving);
    RestoredMember {
        config,
        deployment,
        identity,
        instance,
        ready,
        command,
        previous,
        state,
        exec_id,
    }
}

/// The sockets the other nodes reach this node at, bound when the configuration this image serves
/// with makes a leader that accepted no other node the leader of several: an update that lists
/// several `hosts` where the deployment was one node takes the daemon's succession
/// (`config::hosts_effect`), and this image binds, as a leader of several binds at its start, the
/// join listener at `admin_config.join` and the process socket on the address its entry, the
/// first of `hosts`, resolves to ([`supervision::Network`]). Returned with the endpoint members
/// join at; `None` for any other service. They are bound before this image takes anything over,
/// so one that cannot be bound refuses the succession and the predecessor goes on as it was.
///
/// # Errors
///
/// Fails when the first host resolves to no address, or a socket cannot be bound.
fn bind_network(
    service: &ServiceHandoff,
    config: &Config,
) -> anyhow::Result<Option<(supervision::Network, service::Endpoint)>> {
    if !service.leads_alone() {
        return Ok(None);
    }
    let identity = crate::config::leader_identity(config)?;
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

/// Fails when the storage protocol version `claim` the node's claim agreed on is one this image
/// does not speak.
fn speaks_storage(claim: Option<u32>) -> anyhow::Result<()> {
    if let Some(claim) = claim
        && !storage::protocol::VERSIONS.speaks(claim)
    {
        anyhow::bail!(
            "the claim speaks version {claim} of the storage protocol, which this image \
             (versions {}) does not speak",
            storage::protocol::VERSIONS
        );
    }
    Ok(())
}

/// Fails when the deployment's connections agreed on a version of the engine interface in
/// `spoken` that this image does not speak.
fn speaks_spoken(spoken: &[u32]) -> anyhow::Result<()> {
    if let Some(unspoken) = spoken
        .iter()
        .find(|version| !proto::ENGINE_INTERFACE.speaks(**version))
    {
        anyhow::bail!(
            "the deployment's connections speak version {unspoken} of the engine interface, which \
             this image (versions {}) does not speak",
            proto::ENGINE_INTERFACE
        );
    }
    Ok(())
}

/// Checks a leader's proposal: its configuration, which is returned, read, every replica's
/// configuration resolved, and its formats and versions spoken.
fn accepts(proposal: &LeaderProposal) -> anyhow::Result<Config> {
    anyhow::ensure!(
        FORMATS.speaks(proposal.format),
        "the handoff is of format {}; this image reads formats {FORMATS}",
        proposal.format
    );
    proto::ENGINE_INTERFACE
        .agree(proposal.versions)
        .with_context(|| {
            format!(
                "the daemon speaks versions {} of the engine interface and this image {}, which \
                 share none",
                proposal.versions,
                proto::ENGINE_INTERFACE
            )
        })?;
    speaks_spoken(&proposal.spoken)?;
    speaks_storage(proposal.storage)?;
    let config = read_config(&proposal.config)?;
    for (index, replica) in proposal.replicas.iter().enumerate() {
        resolves(index, replica, &config)?;
    }
    Ok(config)
}

/// Fails when replica `index`'s printed configuration `replica` does not read or resolve with the
/// deployment's `config`.
fn resolves(index: usize, replica: &str, config: &Config) -> anyhow::Result<()> {
    let options = replica_options(replica, config)
        .with_context(|| format!("reading the configuration of replica {index}"))?;
    crate::epoch::Epoch::of(options)
        .with_context(|| format!("resolving the configuration of replica {index}"))?;
    Ok(())
}

/// Checks what changed in the boundary's `handoff` since the `proposal`: versions connections
/// agreed on since, and replicas whose configuration the proposal did not state.
fn accepts_boundary(handoff: &Handoff, proposal: &LeaderProposal) -> anyhow::Result<()> {
    speaks_spoken(&handoff.spoken)?;
    speaks_storage(handoff.storage)?;
    for (index, replica) in handoff.replicas.iter().enumerate() {
        if !proposal.replicas.contains(&replica.config) {
            resolves(index, &replica.config, &read_config(&proposal.config)?)?;
        }
    }
    Ok(())
}

/// Goes on with what `handoff` passed on, with the descriptors its boundary carried, the
/// configuration its proposal stated, the client listener this image bound at a new address
/// (`moved`), and `storage`, the storage server the predecessor passed on before, with the
/// highest epoch its ledger names of each deployment. Every failure refuses the succession
/// ([`Predecessor::refuse`]).
#[expect(
    clippy::too_many_lines,
    reason = "one restore of every part a boundary hands over, in the order each needs the last"
)]
async fn restore(
    handoff: Handoff,
    mut config: Config,
    descriptors: Vec<OwnedFd>,
    shutdown: &CancellationToken,
    moved: Option<Listener>,
    storage: Option<(storage_server::Storage, Vec<(String, u64)>)>,
    predecessor: &mut Predecessor,
) -> Resumed {
    let began = std::time::Instant::now();
    let elapsed_ms = || began.elapsed().as_millis() as u64;
    let mut taken: Vec<Option<OwnedFd>> = descriptors.into_iter().map(Some).collect();
    let Handoff {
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
    // The sockets of a leader that begins to lead several nodes are bound before anything is
    // taken over.
    let network = bind_network(&service, &config).or_refuse(predecessor);
    let jobs = taken_jobs(jobs, &mut taken).or_refuse(predecessor);
    let next = match (then, submitted) {
        (_, Some(submitted)) => Next::Apply(submitted),
        (Some(change), None) => Next::Converge(change),
        (None, None) => Next::Serve,
    };
    config.server_config.api_key = api_key;
    let stated = Stated::from_paths(stated);
    // An older daemon image that predates `previous_build` still records each replica's engine
    // build in `served.engine_config.executable`; infer the previous build from adopted replicas
    // when omitted so the supervisor strictly matches old-epoch restarts to the previous image.
    let current_build = compile::sysroot::engine_build();
    let previous_build =
        previous_build.or_else(|| inferred_previous_build(&replicas, &current_build));
    // The image whose daemon passed the deployment on is held while a change it was passed on
    // for may still roll back to it; one passed on to serve is not.
    let previous = previous
        .map(|at| take(&mut taken, at))
        .transpose()
        .or_refuse(predecessor)
        .and_then(|image| {
            (next != Next::Serve).then(|| Previous::new(image, sysroot, previous_build, versions))
        });
    let supervisor_previous = previous
        .as_ref()
        .map(Previous::clone_backup)
        .transpose()
        .context("duplicating the previous leader executable for supervision")
        .or_refuse(predecessor);

    let listener_resumed =
        resume_client_listener(listener, moved, &mut taken).or_refuse(predecessor);
    let admin = resume_listener(admin, &mut taken)
        .context("resuming the admin socket")
        .or_refuse(predecessor);
    let command = resume_listener(command, &mut taken)
        .context("resuming the command's socket")
        .and_then(|listener| crate::connections::command::Listener::resume(listener, &deployment))
        .or_refuse(predecessor);
    let commanded = commanded
        .map(|at| take(&mut taken, at))
        .transpose()
        .or_refuse(predecessor);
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
    let control = take(&mut taken, requests.at)
        .and_then(|requests_fd| {
            EngineControl::resume(
                requests_fd,
                &requests.value,
                processes.clone(),
                crate::config::leader_host(&config),
                deployment.clone(),
            )
        })
        .or_refuse(predecessor);

    let mut replicas = resume_controls(replicas, &mut taken).or_refuse(predecessor);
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
        .collect::<anyhow::Result<Vec<_>>>()
        .or_refuse(predecessor);
    let adopted_pids: std::collections::BTreeMap<u64, u32> = replicas
        .iter()
        .filter_map(|(replica, _)| {
            let pid = service.pid(crate::engine::control::ENGINE_GROUP, 0, replica.engine)?;
            Some((replica.engine, pid))
        })
        .collect();
    info!(
        elapsed_ms = elapsed_ms(),
        "this process goes on with the listeners and the engines' links"
    );
    let adopted_launches: Vec<proto::config::EngineArgs> = replicas
        .iter()
        .filter(|(replica, _)| replica.engine != 0)
        .map(|(replica, _)| replica.served.clone())
        .collect();
    // The deployment's highest known epoch, including discarded trial epochs, so the next epoch
    // allocation never reuses a discarded number: the predecessor's, or the highest the storage
    // server's ledger names, when that is higher.
    let (storage, storage_highest) = match storage {
        Some((storage, highest)) => (
            Some(storage),
            highest
                .into_iter()
                .filter(|(named, _)| *named == deployment)
                .map(|(_, epoch)| epoch)
                .max()
                .unwrap_or(0),
        ),
        None => (None, 0),
    };
    let highest_epoch = highest_epoch.max(storage_highest);
    // What the deployment's revisions and observations are read from, before the daemon's
    // service goes on with the processes.
    let revisions = crate::package::revision::directory(&deployment)
        .and_then(Revisions::open)
        .map(Arc::new)
        .or_refuse(predecessor);
    let recorder = crate::observation::Store::new(
        Arc::new(crate::observation::System),
        crate::observation::Retention::default(),
    )
    .context("creating the observation store")
    .and_then(|store| Ok(Recorder::new(store, revisions.current()?.unwrap_or(0))))
    .or_refuse(predecessor);
    let daemon = Daemon::resume(
        leader_host,
        Some(processes.clone()),
        supervision::AdoptedService {
            state: service,
            descriptors: service_fds,
            storage,
            previous: supervisor_previous,
        },
        config.admin_config.node_lease,
        network,
        adopted_launches,
    )
    .context("resuming the node's daemon service")
    .or_refuse(predecessor);
    info!(
        elapsed_ms = elapsed_ms(),
        "this process goes on with the node's daemon service"
    );
    let (updates, epoch_records, awake) =
        Updater::from_daemon(&daemon, deployment.clone(), recorder.clone())
            .context("the leader's daemon commands no engine")
            .or_refuse(predecessor);
    if highest_epoch > 0 {
        epoch_records.observe_epoch(highest_epoch);
    }
    // The launches are taken before the updater's thread reads the first event: the exit of an
    // engine the supervisor adopted alive finds its launch, and proves its end, here.
    updates.adopt_launches(launches);
    spawn_advancer(Arc::clone(&updates), awake)
        .context("starting the updater's thread")
        .or_refuse(predecessor);
    let control = Arc::new(control);
    let adopted = adopt_replicas(&control, replicas, &config, &recorder)
        .await
        .or_refuse(predecessor);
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
        next == Next::Serve,
    )
    .or_refuse(predecessor);

    let instance = service::Instance::resume(instance);
    let mut ready = Ready::new(None, instance.path());
    let endpoint = listener_resumed.endpoint().or_refuse(predecessor);
    ready.set_endpoints(
        Some(endpoint),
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
        .collect::<anyhow::Result<Vec<_>>>()
        .or_refuse(predecessor);
    let conn_count = conn_fds.len();
    let connections =
        ConnectionManager::resume(connections, conn_fds, shutdown.clone()).or_refuse(predecessor);
    info!(
        pid = std::process::id(),
        build = proto::BUILD,
        connections = conn_count,
        streams = streams.len(),
        elapsed_ms = elapsed_ms(),
        "this process goes on with the deployment the boundary handed over"
    );

    Resumed {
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
        commanded,
        previous,
    }
}

/// The client listener the boundary handed over; or `moved`, the one this image bound at the
/// address its options state, in its place, closing the handed-over one.
fn resume_client_listener(
    listener: Indexed<(ListenerHandoff, usize)>,
    moved: Option<Listener>,
    taken: &mut [Option<OwnedFd>],
) -> anyhow::Result<Listener> {
    let resumed = resume_listener(listener, taken).context("resuming the client listener")?;
    Ok(moved.unwrap_or(resumed))
}

/// The client listener bound at the address the configuration `config` states, when it states
/// another than `bound_at`, the one the predecessor hands over; `None` when they are the same.
///
/// The handed-over listener stays open while this one binds, so an address that overlaps it,
/// such as the same port on another host address, cannot be bound and refuses the succession:
/// such a move takes two updates, through a port no listener holds.
///
/// # Errors
///
/// Fails when the stated address cannot be bound.
async fn bind_moved_client_listener(
    bound_at: &AdminConfig,
    config: &Config,
) -> anyhow::Result<Option<Listener>> {
    let stated = &config.admin_config;
    let address = |admin: &AdminConfig| (admin.host.clone(), admin.port, admin.uds.clone());
    if address(bound_at) == address(stated) {
        return Ok(None);
    }

    let moved = Listener::bind(stated)
        .await
        .with_context(|| format!("binding the client listener at {:?}", address(stated)))?;
    info!(
        host = stated.host,
        port = stated.port,
        "the client listener moves to the address the options state"
    );
    Ok(Some(moved))
}

/// Each replica the boundary handed over with its engines' control connections, the scheduler's
/// and each peer's, resumed from the descriptors `taken`; none for an engine whose connection was
/// not handed over.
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

mod succession;
#[cfg(test)]
mod tests;
