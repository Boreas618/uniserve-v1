//! A daemon's succession: checkpointing a running daemon's listeners, OS connections and their
//! shared-memory buffers (`ConnectionsSnapshot`), engines, storage server and supervision state to
//! a successor process of the next image while the deployment serves, and restoring them there
//! ([`succession`]).
//!
//! The successor checks what it would go on with before anything crosses, takes the storage
//! server over while the daemon serves on, and takes the rest at one boundary at which the
//! deployment stops for as long as the daemon's state takes to cross. The daemon goes on serving
//! with everything it held whenever the successor does not serve.

use std::os::fd::{AsFd, OwnedFd};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::Context as _;
use builder::sysroot::Named;
use serde::{Deserialize, Serialize};
use service::{Checkpointable as _, FdTable};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::config::{AdminConfig, Config, ExplicitKeys};
use crate::connections::listener::{Listener, ListenerSnapshot};
use crate::connections::ready::Ready;
use crate::connections::{ConnectionManager, ConnectionsSnapshot};
use crate::engine::control::{EngineControl, WorldControls};
use crate::leader::{Adapter, Leader};
use crate::observation::record::Recorder;
use crate::package::revision::Revisions;
use crate::supervision::processes::Launch;
use crate::supervision::{self, Daemon, ServiceSnapshot};
use crate::updates::{Carried, Updater, spawn_advancer};

pub(crate) use super::switchover::{
    FORMATS, ReplicaSnapshot, SwitchoverPayload, adopt_switchover_replicas, build_adopted_leader,
    decode_and_validate_switchover, encode_switchover,
};
use super::switchover::{adopt_replicas, read_config, replica_options};
#[cfg(test)]
use super::switchover::{adopted_epoch, resolved_adopted_processes};
pub use succession::OPTION;
use succession::{CheckpointError, Predecessor, Sent, Successor};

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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
/// daemon's succession so the successor takes over each choice's engine request stream and
/// finishes writing to the inherited client connection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct StreamSnapshot {
    pub(crate) conn_id: u64,
    /// When the response's request arrived, in nanoseconds since the Unix epoch: the `arrival`
    /// of the `request` events of its choices, which the next image records when they end.
    #[serde(default)]
    pub(crate) arrival: u64,
    #[serde(with = "serde_bytes")]
    pub(crate) session: Vec<u8>,
    pub(crate) streamed: bool,
    pub(crate) return_logprobs: bool,
    /// Prost-encoded `wire::TimedEvent`s already consumed from the engine before the boundary
    /// (for non-streaming responses accumulating events or a lookahead event from logprob
    /// pairing).
    #[serde(default, with = "vec_bytes")]
    pub(crate) buffered_events: Vec<Vec<u8>>,
    /// Every choice of the response, in index order, each with its own engine stream (one entry
    /// for a single-choice response).
    pub(crate) choices: Vec<super::choices::ChoiceSnapshot>,
}

/// Plain snapshot of the live node state passed into [`exec`].
pub(crate) struct ExecContext {
    pub(crate) address: AdminConfig,
    pub(crate) deployment: String,
    pub(crate) instance: PathBuf,
    pub(crate) connections: Arc<ConnectionManager>,
    pub(crate) active_streams: Arc<super::responses::ActiveStreams>,
    pub(crate) listeners: [ListenerSnapshot; 3],
    pub(crate) fds: FdTable,
    pub(crate) leader: Arc<Leader>,
    pub(crate) daemon: Arc<Mutex<Option<Daemon>>>,
    pub(crate) stated: ExplicitKeys,
}

/// Everything a member's successor restored from its predecessor's boundary, ready to continue
/// serving.
pub(crate) struct RestoredMember {
    pub(crate) config: Config,
    pub(crate) deployment: String,
    pub(crate) identity: crate::config::Identity,
    pub(crate) instance: service::Instance,
    pub(crate) ready: Ready,
    pub(crate) command: crate::connections::command::Listener,
    pub(crate) daemon: Daemon,
    pub(crate) previous: Option<(supervision::PreviousImage, supervision::Within)>,
}

/// Which node role a succession restored.
pub(crate) enum ResumedNode {
    Leader(
        Box<(
            super::serve::Start,
            super::serve::Deployment,
            Listener,
            Listener,
            crate::connections::command::Listener,
        )>,
    ),
    Member(Box<RestoredMember>),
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

/// Duplicates `previous` so chained successions and supervisor restoration share the same
/// rollback executable descriptor, sysroot, and build identity.
pub(crate) fn clone_previous_image(
    previous: &supervision::PreviousImage,
) -> std::io::Result<supervision::PreviousImage> {
    Ok(supervision::PreviousImage {
        build: previous.build.clone(),
        image: previous.image.try_clone()?,
        sysroot: previous.sysroot.clone(),
    })
}

/// What a daemon proposes to its successor before anything crosses: everything the successor
/// checks it goes on with, so that one that would not refuses while the daemon serves on.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum CheckpointOffer {
    Leader(LeaderProposal),
    Member(MemberProposal),
}

/// A leader's proposal ([`CheckpointOffer`]).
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

/// A member's proposal ([`CheckpointOffer`]).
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

/// Checkpointed rollback executable descriptor, sysroot, and build identity bundled together so
/// no retained previous image can ever omit its build tag.
#[derive(Debug, Serialize, Deserialize)]
struct PreviousSnapshot {
    image: usize,
    sysroot: Named,
    build: String,
}

/// What a member daemon checkpoints for its successor at its boundary, beside the descriptors
/// indexed in the boundary's [`FdTable`].
#[derive(Debug, Serialize, Deserialize)]
struct MemberCheckpoint {
    deployment: String,
    host: String,
    rank: u32,
    nodes: u32,
    join: Option<String>,
    address: Option<std::net::IpAddr>,
    instance: PathBuf,
    versions: service::Versions,
    service: ServiceSnapshot,
    command: ListenerSnapshot,
    exec_id: u64,
    previous: Option<PreviousSnapshot>,
}

/// What a leader daemon checkpoints for its successor at its boundary, beside the descriptors
/// indexed in the boundary's [`FdTable`], grouped into five ownership sections. The configuration
/// it serves with is the proposal's ([`LeaderProposal`]), which the successor read before.
#[derive(Debug, Serialize, Deserialize)]
struct LeaderCheckpoint {
    /// Deployment identity, runtime paths, stated options, and negotiated protocol versions.
    identity: DeploymentIdentity,
    /// Serving engine replicas, adapters, epoch high-water mark, launch history, and pause state.
    serving: ServingState,
    /// Supervised process table, descriptor slots, and previous-image rollback state.
    supervision: SupervisionState,
    /// Client/admin/command listeners, OS connections, active streams, and retained job records.
    ingress: IngressState,
    /// Pending revision convergence or deferred submission carried across the exec boundary.
    pending: Next,
}

/// Deployment identity, runtime paths, and agreed interface versions at the checkpoint boundary.
#[derive(Debug, Serialize, Deserialize)]
struct DeploymentIdentity {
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
}

/// Engine control links, replicas, adapters, and epoch tracking state carried across succession.
#[derive(Debug, Serialize, Deserialize)]
struct ServingState {
    requests: service::ListenerSnapshot,
    replicas: Vec<ReplicaSnapshot>,
    adapters: std::collections::BTreeMap<String, Adapter>,
    admissions_paused: bool,
    /// Monotonic high-water mark of every epoch number issued or observed by this deployment,
    /// so rolled-back/discarded epoch numbers are never reused.
    highest_epoch: u64,
    /// Every launch the leader's updater knows ([`Updater::carried`]), so the successor's
    /// retention of a closed epoch still proves the engines this daemon saw end.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    launches: Vec<Launch>,
    /// The epochs awaiting retirement in the leader's updater ([`Updater::carried`]); empty
    /// from a predecessor that states none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    retire: Vec<u64>,
    /// Each `(epoch, launch)` whose epoch's storage the leader's updater holds until the engine
    /// of `launch` is proven ended ([`Updater::carried`]); empty from a predecessor that states
    /// none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    held: Vec<(u64, u64)>,
    /// Daemon-owned [`hlse::Checkpointable`] soft states across all four policy interfaces
    /// (`Schedule`, `Allocator`, `KvConnector`, `Controller`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    policy_states: Vec<proto::config::PolicyState>,
    /// The replay ring's batches, which the sanitizer verifies updates with, saved before the
    /// boundary ([`save_replay`]); `None` when the ring held none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    replay: Option<ReplaySnapshot>,
}

/// Where a boundary passes the replay ring's batches ([`crate::leader::replay_buffer::SavedReplay`],
/// encoded): a sealed shared-memory file by its slot in the boundary's [`FdTable`].
#[derive(Debug, Serialize, Deserialize)]
struct ReplaySnapshot {
    fd: usize,
    length: u64,
    /// How many batches it holds, whose sequence numbers the successor sets apart before it
    /// serves ([`crate::leader::replay_buffer::ReplayBuffer::reserve`]).
    batches: u64,
}

/// Saves the leader's replay ring into a sealed shared-memory file whose descriptor the
/// boundary passes in `fds`; `None` when the ring holds no batch.
///
/// Runs while the deployment serves, before its boundary: the tokens are copied and encoded on a
/// blocking thread, and only the descriptor crosses at the boundary, so the pause does not grow
/// with the ring. Batches recorded after the copy stay with this daemon.
///
/// # Errors
///
/// When the ring cannot be encoded or the kernel refuses the memory file.
async fn save_replay(
    leader: &Arc<Leader>,
    fds: &mut FdTable,
) -> anyhow::Result<Option<ReplaySnapshot>> {
    use proto::media::ArtifactMedia as _;

    let began = std::time::Instant::now();
    let Some(ReplayBytes {
        batches,
        bytes: encoded,
    }) = encode_replay(leader).await?
    else {
        return Ok(None);
    };
    let medium = proto::media::MappedMedia::copy(&encoded)
        .context("copying the replay ring into shared memory")?;
    let descriptor = medium
        .descriptor()
        .context("the replay ring's memory file has no descriptor")?
        .try_clone_to_owned()
        .context("passing the replay ring to the successor")?;
    info!(
        batches,
        bytes = encoded.len(),
        elapsed_ms = began.elapsed().as_millis() as u64,
        "the replay ring goes to the successor"
    );
    Ok(Some(ReplaySnapshot {
        fd: fds.push(descriptor),
        length: encoded.len() as u64,
        batches,
    }))
}

/// The replay ring's batches, encoded ([`crate::leader::replay_buffer::SavedReplay`]), as a
/// leader switchover carries them inline to the member that leads next.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ReplayBytes {
    /// How many batches `bytes` holds, whose sequence numbers the receiver sets apart before it
    /// serves ([`crate::leader::replay_buffer::ReplayBuffer::reserve`]).
    pub(crate) batches: u64,
    #[serde(with = "serde_bytes")]
    pub(crate) bytes: Vec<u8>,
}

/// Saves and encodes the leader's replay ring on a blocking thread, while the deployment serves:
/// the tokens are copied outside the ring's lock. `None` when the ring holds no batch.
///
/// # Errors
///
/// When the ring cannot be encoded.
pub(crate) async fn encode_replay(leader: &Arc<Leader>) -> anyhow::Result<Option<ReplayBytes>> {
    let buffer = Arc::clone(leader.replay_buffer());
    let (bytes, batches) = tokio::task::spawn_blocking(move || {
        let saved = buffer.save();
        let batches = saved.batches();
        service::msgpack::encode(&saved).map(|encoded| (encoded, batches))
    })
    .await
    .context("saving the replay ring panicked")?
    .context("encoding the replay ring")?;
    Ok((batches > 0).then_some(ReplayBytes {
        batches: batches as u64,
        bytes,
    }))
}

/// Gives the successor's leader its predecessor's replay batches: sets their sequence numbers
/// apart now, before the successor serves, and decodes and places them on a blocking thread, so
/// the boundary does not wait for them. A batch recorded meanwhile stays newer than all of them.
fn restore_replay(leader: &Arc<Leader>, replay: ReplaySnapshot, fds: &mut FdTable) {
    use proto::media::ArtifactMedia as _;

    let descriptor = match fds.take(replay.fd) {
        Ok(descriptor) => descriptor,
        Err(error) => {
            warn!(%error, "the predecessor's replay batches are not restored");
            return;
        }
    };
    place_replay(leader, replay.batches, move || {
        let medium = proto::media::MappedMedia::map(descriptor, replay.length)
            .context("mapping the predecessor's replay batches")?;
        service::msgpack::decode(medium.bytes())
            .context("decoding the predecessor's replay batches")
    });
}

/// Gives a leader the replay batches its predecessor saved, which `load` reads: sets their
/// `batches` sequence numbers apart now, before the leader serves, and reads and places them on a
/// blocking thread, so the handover does not wait for them. A batch recorded meanwhile stays
/// newer than all of them, and an update's snapshot settles on the restore
/// ([`crate::leader::replay_buffer::ReplayBuffer::settle`]).
pub(crate) fn place_replay(
    leader: &Arc<Leader>,
    batches: u64,
    load: impl FnOnce() -> anyhow::Result<crate::leader::replay_buffer::SavedReplay> + Send + 'static,
) {
    let buffer = Arc::clone(leader.replay_buffer());
    buffer.reserve(usize::try_from(batches).unwrap_or(usize::MAX));
    // The guard gives the restore up should the thread end without placing the batches, so no
    // update waits on it forever.
    struct Restoring(Arc<crate::leader::replay_buffer::ReplayBuffer>);
    impl Drop for Restoring {
        fn drop(&mut self) {
            self.0.abandon_restore();
        }
    }
    tokio::task::spawn_blocking(move || {
        let _restoring = Restoring(Arc::clone(&buffer));
        let began = std::time::Instant::now();
        match load() {
            Ok(saved) => {
                let placed = buffer.restore(saved);
                info!(
                    batches,
                    placed,
                    elapsed_ms = began.elapsed().as_millis() as u64,
                    "the predecessor's replay batches are restored"
                );
            }
            Err(error) => {
                buffer.abandon_restore();
                warn!("the predecessor's replay batches are not restored: {error:#}");
            }
        }
    });
}

/// Node supervision snapshot and predecessor-image rollback metadata carried across succession.
#[derive(Debug, Serialize, Deserialize)]
struct SupervisionState {
    service: ServiceSnapshot,
    /// Outer [`FdTable`] slot indices belonging to `service`'s inner [`FdTable`].
    service_fds: Vec<usize>,
    /// Retained previous daemon image, sysroot, and build identity for rollback and old-epoch
    /// relaunches.
    previous: Option<PreviousSnapshot>,
}

/// Client/admin/command listeners, live OS connections, active streams, and retained job records.
#[derive(Debug, Serialize, Deserialize)]
struct IngressState {
    listener: ListenerSnapshot,
    admin: ListenerSnapshot,
    command: ListenerSnapshot,
    commanded: Option<usize>,
    connections: ConnectionsSnapshot,
    streams: Vec<StreamSnapshot>,
    /// The leader's job records, in creation order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    jobs: Vec<JobSnapshot>,
}

/// One polled background job record carried across either an in-place daemon succession or a
/// cross-host leader switchover ([`crate::leader::jobs::SavedJob`]): the record, its optional
/// artifact medium (by [`FdTable`] descriptor slot on the same host or inline bytes across hosts),
/// and where a running job's stream stopped.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct JobSnapshot {
    /// The record, as the request interface's `JobRecord` message.
    #[serde(with = "serde_bytes")]
    pub(crate) record: Vec<u8>,
    #[serde(default)]
    pub(crate) media: Option<MediaSnapshot>,
    #[serde(default)]
    pub(crate) stream: Option<crate::leader::jobs::ResumeToken>,
}

/// A job's artifact medium serialized either by shared-memory [`FdTable`] descriptor slot
/// (in-place daemon succession) or by inline bytes (cross-host leader switchover).
#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum MediaSnapshot {
    /// Descriptor slot inside the boundary's [`FdTable`] and byte length.
    Descriptor {
        content_type: String,
        fd: usize,
        length: u64,
    },
    /// Inline artifact bytes carried directly across hosts.
    Bytes {
        content_type: String,
        #[serde(with = "serde_bytes")]
        bytes: Vec<u8>,
    },
}

/// Serializes `kept` job records into [`JobSnapshot`] entries.
///
/// When `fds` is `Some`, each medium's shared-memory descriptor is pushed into `fds`
/// ([`MediaSnapshot::Descriptor`]) for zero-copy in-place daemon succession; when `fds` is `None`,
/// the medium's bytes are embedded inline ([`MediaSnapshot::Bytes`]) for cross-host leader
/// switchover.
pub(crate) fn save_jobs(
    kept: Vec<crate::leader::jobs::SavedJob>,
    mut fds: Option<&mut FdTable>,
) -> anyhow::Result<Vec<JobSnapshot>> {
    use proto::request::ArtifactMedia as _;

    kept.into_iter()
        .map(|job| {
            let media = match job.media {
                Some(media) => {
                    let bytes = media.bytes.bytes();
                    if let Some(fds) = fds.as_deref_mut() {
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
                        Some(MediaSnapshot::Descriptor {
                            content_type: media.content_type,
                            fd: fds.push(descriptor),
                            length: bytes.len() as u64,
                        })
                    } else {
                        Some(MediaSnapshot::Bytes {
                            content_type: media.content_type,
                            bytes: bytes.to_vec(),
                        })
                    }
                }
                None => None,
            };
            Ok(JobSnapshot {
                record: prost::Message::encode_to_vec(&job.record),
                media,
                stream: job.stream,
            })
        })
        .collect()
}

/// Restores [`crate::leader::jobs::SavedJob`] records from [`JobSnapshot`] entries, mapping
/// descriptor-backed media from `fds` and copying inline-byte media into shared memory.
pub(crate) fn restore_jobs(
    jobs: Vec<JobSnapshot>,
    mut fds: Option<&mut FdTable>,
) -> anyhow::Result<Vec<crate::leader::jobs::SavedJob>> {
    jobs.into_iter()
        .map(|job| {
            let record: proto::request::wire::JobRecord =
                prost::Message::decode(&job.record[..])
                    .context("reading a serialized job record")?;
            let media = match job.media {
                Some(MediaSnapshot::Descriptor {
                    content_type,
                    fd,
                    length,
                }) => {
                    let table = fds
                        .as_deref_mut()
                        .context("job media references a descriptor without a descriptor table")?;
                    let descriptor = table.take(fd)?;
                    let mapped = proto::media::MappedMedia::map(descriptor, length)
                        .with_context(|| format!("mapping the media of job `{}`", record.id))?;
                    Some(crate::leader::jobs::Media {
                        content_type,
                        bytes: Arc::new(mapped),
                    })
                }
                Some(MediaSnapshot::Bytes {
                    content_type,
                    bytes,
                }) => {
                    let mapped = proto::media::MappedMedia::copy(&bytes)
                        .with_context(|| format!("copying media of job `{}`", record.id))?;
                    Some(crate::leader::jobs::Media {
                        content_type,
                        bytes: Arc::new(mapped),
                    })
                }
                None => None,
            };
            Ok(crate::leader::jobs::SavedJob {
                record,
                media,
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

    /// Disarms job resumption once a leader switchover has been taken by the target host.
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

/// Passes the deployment captured in `ctx` on to a successor process of `target`'s image, and
/// ends this process once the successor serves it.
///
/// The successor first checks the proposal ([`LeaderProposal`]) and takes the storage server over
/// while the deployment serves ([`succession`]). Then the deployment stops at a boundary, and its
/// state crosses: everything handed over is given back to this daemon when the successor does
/// not serve, in the reverse order it was taken: the storage server, the engines' control
/// connections and the daemon's service (whose thread goes on from its handoff), then the
/// connections ([`crate::connections::FrozenConnections`]), the paused responses (which go on in this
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
    let ExecContext {
        address,
        deployment,
        instance,
        connections,
        active_streams,
        listeners: [client_listener, admin_listener, command_listener],
        mut fds,
        leader,
        daemon,
        stated,
    } = ctx;

    // What the successor would go on with, which it checks while the deployment serves.
    let own_sysroot = Named::of_process()?;
    let engines = leader.engine_snapshot()?;
    let serving = leader.serving_config();
    let node = crate::config::leader_host(&serving);
    let options = config.unwrap_or_else(|| serving.clone());
    let proposal = CheckpointOffer::Leader(LeaderProposal {
        format: FORMATS.newest(),
        versions: proto::ENGINE_INTERFACE,
        spoken: spoken_versions(&daemon, &engines),
        storage: storage_version(&daemon),
        config: crate::config::printed(&options)?,
        replicas: engines
            .iter()
            .map(|(replica, _)| replica.config.clone())
            .collect(),
        address,
    });
    let began = std::time::Instant::now();
    let mut successor = {
        let daemon = Arc::clone(&daemon);
        tokio::task::spawn_blocking(move || -> anyhow::Result<Successor> {
            let mut successor = Successor::start(&image, sysroot.as_ref())?;
            successor.propose(proposal)?;
            let told = successor.switch_storage(|channel| {
                service::lock(&daemon)
                    .as_ref()
                    .context("the daemon's service is not running")?
                    .switch_storage(channel)
            })?;
            if let Some(told) = told {
                let switching = std::time::Instant::now();
                successor.storage_switched(told.recv())?;
                info!(
                    elapsed_ms = switching.elapsed().as_millis() as u64,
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
    let replay = match save_replay(&leader, &mut fds).await {
        Ok(replay) => replay,
        Err(error) => return Err(abandon(successor, &daemon, &node, error)),
    };
    let stopped = std::time::Instant::now();
    let _quiet = leader.quiesce().await;
    leader.end_standbys().await;
    // From here on a client that connects waits in a listener's backlog for the successor, and
    // no new `drive_accept` cycles begin while in-flight `HandleBytes` calls finish so every
    // accepted compute request is registered before pausing active streams.
    let _accepting = connections.stop_accepting().await;
    // Pause in-flight compute streams at clean event boundaries while engines and sockets are
    // still live, wrapped in an RAII guard so any early failure or cancellation resumes them
    // automatically unless disarmed once the successor takes over.
    let mut pause_guard = Some(active_streams.pause_guard().await);
    let streams = pause_guard
        .as_ref()
        .map(|guard| guard.snapshots().to_vec())
        .unwrap_or_default();
    let outcome = async {
        connections.flush_outbound().await;
        // Then the drivers of the running jobs, whose records go over with their streams, and
        // live `Checkpointable` policy soft states captured before engine controls freeze.
        let jobs = leader.jobs().save().await;
        // The responses and job drivers cancelled what they did not hand over; their
        // cancellations reach the engines before this process can exit, which runs no
        // destructors.
        let flushing = Arc::clone(&leader);
        let _ = tokio::task::spawn_blocking(move || flushing.flush_engines()).await;
        let policy_states = leader.snapshot_live_policy_states(None).await;
        let _jobs_paused = JobsPaused::new(Arc::clone(&leader));
        let pause_ms = stopped.elapsed().as_secs_f64() * 1e3;

        // What can fail without having checkpointed anything.
        let prepared = (|| {
            let engines = leader.engine_snapshot()?;
            let processes = service::lock(&daemon)
                .as_ref()
                .and_then(Daemon::address)
                .context("this daemon serves no process socket")?
                .to_owned();
            let control = leader
                .control()
                .context("this leader starts no engine of its own")?;
            let requests = control.checkpoint_requests(&mut fds)?;
            anyhow::Ok((engines, processes, control, requests))
        })();
        let (engines, processes, control, requests) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => return Err(abandon(successor, &daemon, &node, error)),
        };
        if let Members::RollBack(shutdown) = &members {
            crate::node::serve::roll_back_members(&daemon, None, shutdown).await;
        }

        let t_connections = std::time::Instant::now();
        let (connections_snapshot, _held) =
            match connections.checkpoint(&_accepting, &mut fds).await {
                Ok(checkpointed) => checkpointed,
                Err(error) => {
                    let error = anyhow::Error::new(error)
                        .context("checkpointing live connections and shared-memory buffers");
                    return Err(abandon(successor, &daemon, &node, error));
                }
            };
        let jobs = match save_jobs(jobs, Some(&mut fds)) {
            Ok(jobs) => jobs,
            Err(error) => return Err(abandon(successor, &daemon, &node, error)),
        };

        // Capture spoken interface versions before moving snapshots into `checkpoint_controls`.
        let spoken = spoken_versions(&daemon, &engines);

        // The engines' control connections: each is given back to its client unless the successor
        // serves.
        let (replicas, controlled) = match checkpoint_controls(engines, &mut fds) {
            Ok(checkpointed) => checkpointed,
            Err(error) => return Err(abandon(successor, &daemon, &node, error)),
        };
        let connections_ms = t_connections.elapsed().as_secs_f64() * 1e3;

        let t_service = std::time::Instant::now();
        let service_checkpoint = service::lock(&daemon)
            .as_mut()
            .context("the daemon's service is not running")
            .and_then(Daemon::checkpoint);
        let (service, service_fd_table) = match service_checkpoint {
            Ok(checkpointed) => checkpointed,
            Err(error) => {
                give_back_controls(&mut fds, &replicas, controlled);
                return Err(abandon(successor, &daemon, &node, error));
            }
        };
        let service_ms = t_service.elapsed().as_secs_f64() * 1e3;
        let service_fds = match service_fd_table.into_fds() {
            Ok(raw) => fds.extend(raw),
            Err(error) => {
                give_back_controls(&mut fds, &replicas, controlled);
                return Err(abandon(
                    successor,
                    &daemon,
                    &node,
                    anyhow::Error::new(error).context("collecting service checkpoint descriptors"),
                ));
            }
        };
        let commanded = commanded.map(|fd| fds.push(fd));
        let previous = previous.map(|prev| PreviousSnapshot {
            image: fds.push(prev.image),
            sysroot: prev.sysroot.unwrap_or(own_sysroot),
            build: prev.build,
        });
        // Taken once the service stopped reaping: every exit it reaped reached the updater's
        // supervision link, and the updater takes it before its state is carried.
        let Carried {
            launches,
            retire,
            held,
        } = leader.updater().carried();
        let checkpoint = LeaderCheckpoint {
            identity: DeploymentIdentity {
                stated: stated.paths(),
                api_key: options.service.server.api_key.clone(),
                processes,
                instance,
                deployment,
                versions: proto::ENGINE_INTERFACE,
                spoken,
                storage: storage_version(&daemon),
            },
            serving: ServingState {
                requests,
                replicas,
                adapters: leader.adapters_snapshot(),
                admissions_paused: leader.paused(),
                highest_epoch: leader.epochs().highest_epoch(),
                launches,
                retire,
                held,
                policy_states,
                replay,
            },
            supervision: SupervisionState {
                service,
                service_fds,
                previous,
            },
            ingress: IngressState {
                listener: client_listener,
                admin: admin_listener,
                command: command_listener,
                commanded,
                connections: connections_snapshot,
                streams,
                jobs,
            },
            pending: next,
        };
        // The engines dial the request socket again once the successor goes on; the dial waits in
        // its backlog until the successor accepts it.
        let request_address = control.request_address();
        for (_, client) in &controlled {
            client.attach_to_async(request_address, None).await;
        }
        let t_encode = std::time::Instant::now();
        let mut checkpoint_bytes = 0usize;
        let mut encode_ms = 0.0_f64;
        let mut cross_ms = 0.0_f64;
        let crossed = service::msgpack::encode(&checkpoint)
            .context("encoding the checkpoint")
            .and_then(|encoded| {
                checkpoint_bytes = encoded.len();
                encode_ms = t_encode.elapsed().as_secs_f64() * 1e3;
                Ok((encoded, fds.borrowed()?))
            })
            .map_err(|error| CheckpointError {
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
                    checkpoint_bytes,
                    "the successor serves the deployment"
                );
                if let Err(error) = successor.pass() {
                    warn!("the successor serves, not as the shell's serving process: {error:#}");
                }
                if let Some(guard) = pause_guard.take() {
                    let _ = guard.disarm();
                }
                succession::end(0)
            }
            Err(CheckpointError { error, storage }) => {
                // A boundary that never left leaves the storage server in the successor, which gives
                // it back once told this daemon goes on.
                let storage = storage.map(|s| *s).or_else(|| successor.abandon(&node));
                take_back(&daemon, &serving, checkpoint, &mut fds, controlled, storage);
                Err(error)
            }
        }
    }
    .await;
    drop(pause_guard);
    outcome
}

/// The versions of the engine interface the deployment's connections agreed on: those the
/// daemon's service keeps (`Daemon::spoken`) and those of `engines`' request links.
fn spoken_versions(
    daemon: &Mutex<Option<Daemon>>,
    engines: &[(
        ReplicaSnapshot,
        Option<Arc<crate::engine::client::EngineClient>>,
    )],
) -> Vec<u32> {
    let spoken = service::lock(daemon)
        .as_ref()
        .map(Daemon::spoken)
        .unwrap_or_default();
    let versions: std::collections::BTreeSet<u32> = spoken
        .engine
        .iter()
        .copied()
        .chain(engines.iter().flat_map(|(_, client)| {
            client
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

/// Takes back, after a successor that did not serve, what the boundary checkpointed in
/// `checkpoint`: the engines' control connections (`controlled`) and the daemon's service, whose
/// thread goes on from its checkpoint on the host `serving` names with `storage`, the storage
/// server the successor returned. A service that cannot go on is logged.
fn take_back(
    daemon: &Mutex<Option<Daemon>>,
    serving: &Config,
    checkpoint: LeaderCheckpoint,
    fds: &mut FdTable,
    controlled: Controlled,
    storage: Option<storage_server::Storage>,
) {
    let LeaderCheckpoint {
        supervision:
            SupervisionState {
                service,
                service_fds,
                ..
            },
        serving: ServingState { replicas, .. },
        ..
    } = checkpoint;
    give_back_controls(fds, &replicas, controlled);

    let service_fds = service_fds
        .into_iter()
        .map(|slot| fds.take(slot))
        .collect::<std::io::Result<Vec<_>>>()
        .map(FdTable::from_fds);
    let host = crate::config::leader_host(serving);
    let taken_back = match (service::lock(daemon).as_mut(), service_fds) {
        (Some(daemon), Ok(service_fds)) => daemon.take_back(host, service, service_fds, storage),
        (_, Err(error)) => Err(anyhow::Error::new(error)
            .context("the daemon's service checkpoint lacks its descriptors")),
        (None, _) => Err(anyhow::anyhow!("the daemon's service is not running")),
    };
    if let Err(again) = taken_back {
        warn!("the daemon's service did not go on after its successor did not serve: {again:#}");
    }
}

/// The clients whose engines' control connections an exec took, by their replica's index.
type Controlled = Vec<(usize, Arc<crate::engine::client::EngineClient>)>;

/// Checkpoints the engines' control connections into `fds`, returning each replica's
/// [`ReplicaSnapshot`] and the clients whose connections were taken, which [`give_back_controls`]
/// returns them to when the exec does not replace the image.
///
/// Every engine of a replica's world goes over under its own connection, the scheduler's and each
/// peer's: the node that runs an engine ends it when the connection that asked for its launch
/// closes, so a peer's connection left behind would end the peer, and its world, with this image.
///
/// # Errors
///
/// A control connection that cannot be checkpointed, or has frames still to write; every
/// connection taken before it is given back first.
fn checkpoint_controls(
    engines: Vec<(
        ReplicaSnapshot,
        Option<Arc<crate::engine::client::EngineClient>>,
    )>,
    fds: &mut FdTable,
) -> anyhow::Result<(Vec<ReplicaSnapshot>, Controlled)> {
    let mut controlled = Vec::new();
    let mut replicas = Vec::with_capacity(engines.len());
    for (index, (mut snapshot, client)) in engines.into_iter().enumerate() {
        let taken = match client {
            Some(client) => {
                let result = take_world_controls(&client, &mut snapshot, fds);
                controlled.push((index, client));
                result
            }
            None => Ok(()),
        };
        // The snapshot states what was taken even when a later connection failed, so that every
        // connection taken so far is given back before the exec gives up.
        replicas.push(snapshot);
        if let Err(error) = taken {
            give_back_controls(fds, &replicas, controlled);
            return Err(error);
        }
    }
    Ok((replicas, controlled))
}

/// Takes the control connections of `client`'s world, the scheduler's then each peer's, into
/// `snapshot`, stopping at the first that cannot checkpoint.
fn take_world_controls(
    client: &crate::engine::client::EngineClient,
    snapshot: &mut ReplicaSnapshot,
    fds: &mut FdTable,
) -> anyhow::Result<()> {
    snapshot.control = take_control(client, fds)?;
    for peer in client.peers() {
        let control = take_control(peer, fds)?;
        snapshot.peer_controls.push(control);
    }
    Ok(())
}

/// Takes one engine's control connection for the exec, pushing its descriptor into `fds`;
/// `None` when `client` holds none (an engine whose process another connection supervises).
fn take_control(
    client: &crate::engine::client::EngineClient,
    fds: &mut FdTable,
) -> anyhow::Result<Option<service::ConnectionSnapshot>> {
    let Some(control) = client.take_control() else {
        return Ok(None);
    };
    if !control.can_checkpoint() {
        client.restore_control(control);
        anyhow::bail!("an engine's control connection has frames to write: it cannot checkpoint");
    }
    let snapshot = control.checkpoint(fds).map_err(|error| {
        anyhow::Error::new(error).context("checkpointing an engine's control connection")
    })?;
    Ok(Some(snapshot))
}

/// Gives each engine's control connection the exec took back to its client, the scheduler's and
/// each peer's: its process lives under it again.
fn give_back_controls(fds: &mut FdTable, replicas: &[ReplicaSnapshot], controlled: Controlled) {
    for (index, client) in controlled {
        let Some(replica) = replicas.get(index) else {
            continue;
        };
        give_back_control(fds, &client, replica.control.as_ref());
        for (peer, control) in client.peers().iter().zip(&replica.peer_controls) {
            give_back_control(fds, peer, control.as_ref());
        }
    }
}

/// Gives the control connection `control` states back to `client`.
fn give_back_control(
    fds: &mut FdTable,
    client: &crate::engine::client::EngineClient,
    control: Option<&service::ConnectionSnapshot>,
) {
    let Some(snapshot) = control.cloned() else {
        return;
    };
    match service::Connection::restore(snapshot, fds, &()) {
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
        command,
        state,
    } = ctx;
    // Start an independent lease-renewal thread BEFORE spawning the successor, proposing,
    // switching the Storage Server, or checkpointing the command listener so none of those
    // unbounded steps can lapse the member's `L / 3` lease window.
    let (mut local, version, renewer) = state.into_renewing();
    let failed_renewing = |local, renewer: supervision::LeaseRenewer, command, error| {
        let (leader, lease) = renewer.stop();
        Err(Box::new(MemberExecFailure {
            state: Some(supervision::MemberState::from_parts(
                local, leader, version, lease,
            )),
            command,
            error,
        }))
    };
    let previous = match previous {
        Some(supervision::PreviousImage {
            image: fd,
            sysroot: Some(saved),
            build,
        }) => Some((fd, saved, build)),
        Some(supervision::PreviousImage {
            image: fd,
            sysroot: None,
            build,
        }) => match Named::of_process() {
            Ok(saved) => Some((fd, saved, build)),
            Err(error) => return failed_renewing(local, renewer, command, error),
        },
        None => None,
    };
    let config_printed = match crate::config::printed(&config) {
        Ok(printed) => printed,
        Err(error) => return failed_renewing(local, renewer, command, error),
    };
    let node = identity.host.clone();
    let proposal = CheckpointOffer::Member(MemberProposal {
        format: FORMATS.newest(),
        versions: proto::ENGINE_INTERFACE,
        storage: local.storage_version(),
        config: config_printed,
        host: node.clone(),
    });
    let started = Successor::start(&image, sysroot.as_ref()).and_then(|mut successor| {
        successor.propose(proposal)?;
        Ok(successor)
    });
    let mut successor = match started {
        Ok(successor) => successor,
        Err(error) => return failed_renewing(local, renewer, command, error),
    };

    // The storage server passes itself on while the independent renewal thread holds the member's
    // lease continuously.
    let told = successor.switch_storage(|channel| local.switch_storage(channel));
    let switched = match told {
        Ok(Some(told)) => successor.storage_switched(told.recv()),
        Ok(None) => Ok(()),
        Err(error) => Err(error),
    };
    if let Err(error) = switched {
        return failed_renewing(local, renewer, command, error);
    }
    // From here on the storage server may serve in the successor: a member that stops before the
    // boundary left takes it back first.
    let abandon = |successor: Successor, local: &mut crate::supervision::Local| {
        if let Some(storage) = successor.abandon(&node) {
            local.take_storage_back(storage);
        }
    };

    let mut fds = FdTable::new();
    let command_snapshot = match command.checkpoint_ref(&mut fds) {
        Ok(snap) => snap,
        Err(error) => {
            abandon(successor, &mut local);
            let error =
                anyhow::Error::new(error).context("checkpointing the member command listener");
            return failed_renewing(local, renewer, command, error);
        }
    };
    // Refresh the lease once more before stopping the renewal thread so the checkpointed boundary
    // enters `cross()` with a fresh full `L / 3` margin.
    let (leader, lease) = renewer.refresh_and_stop();
    let state = supervision::MemberState::from_parts(local, leader, version, lease);
    let service = match state.checkpoint(&mut fds) {
        Ok(snap) => snap,
        Err(failure) => {
            // A service that checkpointed nothing is given back the storage server; one whose
            // leader connection failed after its local part crossed holds nothing to go on with.
            let storage = successor.abandon(&node);
            let state = failure.state.map(|mut state| {
                if let Some(storage) = storage {
                    state.local.take_storage_back(storage);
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
    let previous = previous.map(|(fd, sysroot, build)| PreviousSnapshot {
        image: fds.push(fd),
        sysroot,
        build,
    });
    let checkpoint = MemberCheckpoint {
        deployment,
        host: identity.host.clone(),
        rank: identity.rank,
        nodes: identity.nodes,
        join: identity.join.as_ref().map(ToString::to_string),
        address: identity.address,
        instance,
        versions: proto::ENGINE_INTERFACE,
        service,
        command: command_snapshot,
        exec_id,
        previous,
    };
    let stopped = std::time::Instant::now();
    let crossed = service::msgpack::encode(&checkpoint)
        .context("encoding the member checkpoint")
        .and_then(|encoded| Ok((encoded, fds.borrowed()?)))
        .map_err(|error| CheckpointError {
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
        Err(CheckpointError { error, storage }) => (
            error,
            storage.map(|s| *s).or_else(|| successor.abandon(&node)),
        ),
    };
    // The successor did not serve: the member's service goes on from its own checkpoint.
    let restored = supervision::MemberState::restore(
        identity.host,
        checkpoint.service,
        &mut fds,
        storage,
        None,
        supervision::VersionWindow::new(),
    );
    match restored {
        Ok(state) => Err(Box::new(MemberExecFailure {
            state: Some(state),
            command,
            error,
        })),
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
    shutdown: CancellationToken,
) -> anyhow::Result<ResumedNode> {
    let began = std::time::Instant::now();
    let mut predecessor = Predecessor::new(channel)?;
    let proposal = predecessor.proposal();
    let proposal = predecessor.require(proposal);
    match proposal {
        CheckpointOffer::Leader(proposal) => {
            let accepted = async {
                let config = accepts(&proposal)?;
                let moved = bind_moved_client_listener(&proposal.address, &config).await?;
                anyhow::Ok((config, moved))
            }
            .await;
            let (config, moved) = predecessor.require(accepted);
            let accepted_reply = predecessor.accept();
            predecessor.require(accepted_reply);
            info!(
                elapsed_ms = began.elapsed().as_millis() as u64,
                "this process accepts the deployment"
            );
            let node = crate::config::leader_host(&config);
            let waited = predecessor.wait(&node);
            let Sent::Boundary { checkpoint, fds } = predecessor.require(waited) else {
                predecessor.refuse(&anyhow::anyhow!("the predecessor goes on serving"));
            };
            let boundary = std::time::Instant::now();
            let checkpoint_bytes = checkpoint.len();
            let checkpoint: LeaderCheckpoint = predecessor.require(
                service::msgpack::decode_lenient(&checkpoint).context("decoding the checkpoint"),
            );
            let decode_ms = boundary.elapsed().as_secs_f64() * 1e3;
            predecessor.require(accepts_boundary(&checkpoint, &proposal));
            let storage = predecessor.take_storage();
            let resumed = Box::pin(restore(
                checkpoint,
                config,
                fds,
                shutdown,
                moved,
                storage,
                &mut predecessor,
            ))
            .await;
            info!(
                restore_ms = boundary.elapsed().as_millis() as u64,
                decode_ms,
                checkpoint_bytes,
                "this process serves the deployment the boundary checkpointed"
            );
            predecessor.serve();
            Ok(ResumedNode::Leader(Box::new(resumed)))
        }
        CheckpointOffer::Member(proposal) => {
            let config = predecessor.require(accepts_member(&proposal));
            let accepted_reply = predecessor.accept();
            predecessor.require(accepted_reply);
            let waited = predecessor.wait(&proposal.host);
            let Sent::Boundary { checkpoint, fds } = predecessor.require(waited) else {
                predecessor.refuse(&anyhow::anyhow!("the predecessor goes on serving"));
            };
            let boundary = std::time::Instant::now();
            let checkpoint: MemberCheckpoint = predecessor.require(
                service::msgpack::decode_lenient(&checkpoint)
                    .context("decoding the member checkpoint"),
            );
            let storage = predecessor.take_storage();
            let restored = restore_member(checkpoint, config, fds, storage, boundary, predecessor)?;
            Ok(ResumedNode::Member(Box::new(restored)))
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

/// Restores the member checkpointed in `checkpoint` with its descriptor table `fds`, the
/// configuration its proposal stated, and `storage`, the storage server switched over before.
/// Every failure before `predecessor.serve()` refuses the succession ([`Predecessor::refuse`]).
fn restore_member(
    checkpoint: MemberCheckpoint,
    config: Config,
    mut fds: FdTable,
    storage: Option<(storage_server::Storage, Vec<(String, u64)>)>,
    boundary: std::time::Instant,
    mut predecessor: Predecessor,
) -> anyhow::Result<RestoredMember> {
    let MemberCheckpoint {
        deployment,
        host,
        rank,
        nodes,
        join,
        address,
        instance,
        versions,
        service,
        command,
        exec_id,
        previous,
    } = checkpoint;
    let join = predecessor.require(
        join.map(|endpoint| {
            endpoint
                .parse::<service::Endpoint>()
                .with_context(|| format!("parsing member join endpoint `{endpoint}`"))
        })
        .transpose(),
    );
    let identity = crate::config::Identity {
        host: host.clone(),
        rank,
        nodes,
        join,
        address,
    };
    let window = supervision::VersionWindow::new();
    let previous = predecessor.require(
        previous
            .map(|prev| {
                fds.take(prev.image).map(|image| {
                    (
                        supervision::PreviousImage {
                            build: prev.build,
                            image,
                            sysroot: Some(prev.sysroot),
                        },
                        window.narrow(versions),
                    )
                })
            })
            .transpose(),
    );
    let supervisor_previous = predecessor.require(
        previous
            .as_ref()
            .map(|(held, _)| clone_previous_image(held))
            .transpose()
            .context("duplicating the previous member executable for supervision"),
    );
    let inheritance = predecessor.inheritance().clone();
    let command = predecessor.require(
        crate::connections::command::Listener::restore(
            command,
            &mut fds,
            &deployment,
            &inheritance,
        )
        .context("restoring the member command socket"),
    );
    let mut state = predecessor.require(supervision::MemberState::restore(
        host,
        service,
        &mut fds,
        storage.map(|(storage, _)| storage),
        supervisor_previous,
        window,
    ));
    let Ok(instance) = service::Instance::restore(instance, &mut fds, &());
    let mut ready = Ready::new(None, instance.path());
    ready.report(service::State::Serving);
    info!(
        exec_id,
        restore_ms = boundary.elapsed().as_millis() as u64,
        "this process serves the member the boundary checkpointed"
    );
    predecessor.serve();
    if let Err(error) = state.reply_member_exec(exec_id, true, String::new()) {
        warn!(exec_id, "answering the leader's exec failed: {error:#}");
    }
    let daemon = Daemon::resume_member_state(state)?;
    Ok(RestoredMember {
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
    service: &ServiceSnapshot,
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

/// Checks what changed in the boundary's `checkpoint` since the `proposal`: versions connections
/// agreed on since, and replicas whose configuration the proposal did not state.
fn accepts_boundary(
    checkpoint: &LeaderCheckpoint,
    proposal: &LeaderProposal,
) -> anyhow::Result<()> {
    speaks_spoken(&checkpoint.identity.spoken)?;
    speaks_storage(checkpoint.identity.storage)?;
    for (index, replica) in checkpoint.serving.replicas.iter().enumerate() {
        if !proposal.replicas.contains(&replica.config) {
            resolves(index, &replica.config, &read_config(&proposal.config)?)?;
        }
    }
    Ok(())
}

/// Restored ingress listeners, active command descriptor, connections, streams, and job records
/// produced from [`IngressState`].
struct RestoredIngress {
    listener: Listener,
    admin: Listener,
    command: crate::connections::command::Listener,
    commanded: Option<OwnedFd>,
    connections: ConnectionsSnapshot,
    streams: Vec<StreamSnapshot>,
    jobs: Vec<crate::leader::jobs::SavedJob>,
}

/// Supervision service snapshot, descriptor slots, and optional rollback images restored from
/// [`SupervisionState`].
struct RestoredSupervision {
    service: ServiceSnapshot,
    service_fds: Vec<usize>,
    previous: Option<(supervision::PreviousImage, supervision::Within)>,
    supervisor_previous: Option<supervision::PreviousImage>,
}

/// Restores the previous daemon image held for rollback (and its duplicate for supervision) when
/// the resumed leader is converging or applying a change, returning the supervision service
/// snapshot and descriptor slot indices alongside it.
fn restore_previous_image(
    supervision: SupervisionState,
    versions: service::Versions,
    next: &Next,
    window: &supervision::VersionWindow,
    fds: &mut FdTable,
) -> anyhow::Result<RestoredSupervision> {
    let SupervisionState {
        service,
        service_fds,
        previous: previous_snap,
    } = supervision;
    // The image whose daemon passed the deployment on is held while a change it was passed on
    // for may still roll back to it; one passed on to serve is not.
    let previous = previous_snap
        .map(|prev| {
            let image = fds.take(prev.image)?;
            Ok::<_, anyhow::Error>((*next != Next::Serve).then(|| {
                (
                    supervision::PreviousImage {
                        build: prev.build,
                        image,
                        sysroot: Some(prev.sysroot),
                    },
                    window.narrow(versions),
                )
            }))
        })
        .transpose()?
        .flatten();
    let supervisor_previous = previous
        .as_ref()
        .map(|(held, _)| clone_previous_image(held))
        .transpose()
        .context("duplicating the previous leader executable for supervision")?;
    Ok(RestoredSupervision {
        service,
        service_fds,
        previous,
        supervisor_previous,
    })
}

/// Restores the client, admin, and command listeners, active command descriptor, and retained jobs
/// from [`IngressState`].
fn restore_ingress_handles(
    ingress: IngressState,
    deployment: &str,
    moved: Option<Listener>,
    fds: &mut FdTable,
    inheritance: &service::Inheritance,
) -> anyhow::Result<RestoredIngress> {
    let IngressState {
        listener,
        admin,
        command,
        commanded,
        connections,
        streams,
        jobs,
    } = ingress;
    let jobs = restore_jobs(jobs, Some(fds))?;
    let listener = restore_client_listener(listener, moved, fds, inheritance)?;
    let admin = Listener::restore(admin, fds, inheritance).context("restoring the admin socket")?;
    let command =
        crate::connections::command::Listener::restore(command, fds, deployment, inheritance)
            .context("restoring the command's socket")?;
    let commanded = commanded.map(|slot| fds.take(slot)).transpose()?;
    Ok(RestoredIngress {
        listener,
        admin,
        command,
        commanded,
        connections,
        streams,
        jobs,
    })
}

/// Extracts the highest known epoch across the checkpointed watermark and the storage server
/// ledger for `deployment`.
fn resolve_storage_and_epoch(
    storage: Option<(storage_server::Storage, Vec<(String, u64)>)>,
    deployment: &str,
    highest_epoch: u64,
) -> (Option<storage_server::Storage>, u64) {
    match storage {
        Some((storage, highest)) => {
            let storage_highest = highest
                .into_iter()
                .filter(|(named, _)| named == deployment)
                .map(|(_, epoch)| epoch)
                .max()
                .unwrap_or(0);
            (Some(storage), highest_epoch.max(storage_highest))
        }
        None => (None, highest_epoch),
    }
}

/// Restores what `checkpoint` captured, with its descriptor table `fds`, the configuration its
/// proposal stated, the client listener this image bound at a new address (`moved`), and
/// `storage`, the storage server switched over before, with the highest epoch its ledger names of
/// each deployment. Every failure refuses the succession ([`Predecessor::refuse`]).
async fn restore(
    checkpoint: LeaderCheckpoint,
    mut config: Config,
    mut fds: FdTable,
    shutdown: CancellationToken,
    moved: Option<Listener>,
    storage: Option<(storage_server::Storage, Vec<(String, u64)>)>,
    predecessor: &mut Predecessor,
) -> (
    super::serve::Start,
    super::serve::Deployment,
    Listener,
    Listener,
    crate::connections::command::Listener,
) {
    let began = std::time::Instant::now();
    let elapsed_ms = || began.elapsed().as_millis() as u64;
    let LeaderCheckpoint {
        identity:
            DeploymentIdentity {
                stated,
                api_key,
                processes,
                instance,
                deployment,
                versions,
                ..
            },
        serving:
            ServingState {
                requests,
                replicas,
                adapters,
                admissions_paused,
                highest_epoch,
                launches,
                retire,
                held,
                policy_states,
                replay,
            },
        supervision,
        ingress,
        pending: next,
    } = checkpoint;

    // The sockets of a leader that begins to lead several nodes are bound before anything is
    // taken over.
    let network = predecessor.require(bind_network(&supervision.service, &config));
    config.service.server.api_key = api_key;
    let stated = ExplicitKeys::from_paths(stated);
    let window = supervision::VersionWindow::new();
    let RestoredSupervision {
        service,
        service_fds,
        previous,
        supervisor_previous,
    } = predecessor.require(restore_previous_image(
        supervision,
        versions,
        &next,
        &window,
        &mut fds,
    ));
    let inheritance = predecessor.inheritance().clone();
    let restored_ingress = predecessor.require(restore_ingress_handles(
        ingress,
        &deployment,
        moved,
        &mut fds,
        &inheritance,
    ));

    // A leader that leads several nodes from now on serves its process socket on its address,
    // where every node's engines reach it; members join it at its join listener, which its
    // readiness record states as one that accepted nodes before does.
    let leader_host = crate::config::leader_host(&config);
    let (network, join) = match network {
        Some((network, join)) => (Some(network), Some(join)),
        None => (
            None,
            service.join_port().map(|port| service::Endpoint::Tcp {
                host: leader_host.clone(),
                port,
            }),
        ),
    };
    let processes = network.as_ref().map_or(processes, |network| {
        network.processes.endpoint().to_string()
    });
    let control = predecessor
        .require(EngineControl::restore(
            requests,
            &mut fds,
            processes.clone(),
            leader_host.clone(),
            deployment.clone(),
            &inheritance,
        ))
        .with_window(window.clone());

    let mut replicas = predecessor.require(restore_controls(replicas, &mut fds));
    if network.is_some() || !config.placement.hosts.is_empty() {
        for (replica, _) in &mut replicas {
            rename_single_node_launch(&mut replica.served, &config.placement.hosts, &leader_host);
        }
    }
    let service_fds = predecessor.require(
        service_fds
            .into_iter()
            .map(|slot| fds.take(slot))
            .collect::<std::io::Result<Vec<_>>>()
            .map(FdTable::from_fds),
    );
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
    let (storage, highest_epoch) = resolve_storage_and_epoch(storage, &deployment, highest_epoch);
    let revisions = predecessor.require(
        crate::package::revision::directory(&deployment)
            .and_then(Revisions::open)
            .map(Arc::new),
    );
    let recorder = predecessor.require(
        crate::observation::Store::new(
            Arc::new(crate::observation::System),
            crate::observation::Retention::default(),
        )
        .context("creating the observation store")
        .and_then(|store| Ok(Recorder::new(store, revisions.current()?.unwrap_or(0)))),
    );
    let daemon = predecessor.require(
        Daemon::restore(
            leader_host,
            Some(processes),
            supervision::AdoptedService {
                snapshot: service,
                fds: service_fds,
                storage,
                previous: supervisor_previous,
                window,
                inheritance,
            },
            config.service.admin.node_lease,
            network,
        )
        .context("restoring the node's daemon service"),
    );
    info!(
        elapsed_ms = elapsed_ms(),
        "this process goes on with the node's daemon service"
    );
    let (updates, epoch_records, awake) = predecessor.require(
        Updater::from_daemon(&daemon, deployment.clone(), recorder.clone())
            .context("the leader's daemon commands no engine"),
    );
    if highest_epoch > 0 {
        epoch_records.observe_epoch(highest_epoch);
    }
    // The launches and the storage awaiting retirement are taken before the updater's thread
    // reads the first event: the exit of an engine the supervisor adopted alive finds its launch,
    // and proves its end and frees the storage held for it, here.
    updates.take_over(Carried {
        launches,
        retire,
        held,
    });
    predecessor.require(
        spawn_advancer(Arc::clone(&updates), awake).context("starting the updater's thread"),
    );
    let control = Arc::new(control);
    let adopted = adopt_replicas(&control, replicas, &config, &recorder).await;
    let adopted = predecessor.require(adopted);
    let leader = predecessor.require(build_adopted_leader(
        &config,
        &control,
        adopted,
        &adopted_pids,
        updates,
        &epoch_records,
        &recorder,
        restored_ingress.jobs,
        adapters,
        admissions_paused,
        next == Next::Serve,
    ));
    leader.restore_policy_states(policy_states);
    if let Some(replay) = replay {
        restore_replay(&leader, replay, &mut fds);
    }

    let Ok(instance) = service::Instance::restore(instance, &mut fds, &());
    let mut ready = Ready::new(None, instance.path());
    let endpoint = predecessor.require(restored_ingress.listener.endpoint());
    ready.set_endpoints(
        Some(endpoint),
        Some(service::Endpoint::unix(instance.path().join("admin.sock"))),
        join,
    );

    let conn_count = restored_ingress.connections.connections.len();
    let connections = predecessor.require(ConnectionManager::restore(
        restored_ingress.connections,
        &mut fds,
        shutdown.clone(),
    ));
    info!(
        pid = std::process::id(),
        build = proto::BUILD,
        connections = conn_count,
        streams = restored_ingress.streams.len(),
        elapsed_ms = elapsed_ms(),
        "this process goes on with the deployment the boundary checkpointed"
    );

    let token = shutdown.clone();
    let start = super::serve::Start {
        options: config.clone(),
        deployment,
        revisions,
        recorder,
        instance,
        ready,
        connections,
        shutdown,
    };
    let deployment = super::serve::Deployment {
        config,
        stated,
        leader,
        daemon: Some(daemon),
        streams: restored_ingress.streams,
        token,
        next,
        commanded: restored_ingress.commanded,
        previous,
    };
    (
        start,
        deployment,
        restored_ingress.listener,
        restored_ingress.admin,
        restored_ingress.command,
    )
}

/// The client listener the boundary checkpointed; or `moved`, the one this image bound at the
/// address its options state, in its place, closing the checkpointed one.
fn restore_client_listener(
    listener: ListenerSnapshot,
    moved: Option<Listener>,
    fds: &mut FdTable,
    inheritance: &service::Inheritance,
) -> anyhow::Result<Listener> {
    let restored =
        Listener::restore(listener, fds, inheritance).context("restoring the client listener")?;
    Ok(moved.unwrap_or(restored))
}

/// The client listener bound at the address the configuration `config` states, when it states
/// another than `bound_at`, the one the predecessor passed on; `None` when they are the same.
///
/// The passed-on listener stays open while this one binds, so an address that overlaps it,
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
    let stated = &config.service.admin;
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

/// Each replica the boundary checkpointed with its engines' control connections, the scheduler's
/// and each peer's, restored from `fds`; none for an engine whose connection was not checkpointed.
fn restore_controls(
    replicas: Vec<ReplicaSnapshot>,
    fds: &mut FdTable,
) -> anyhow::Result<Vec<(ReplicaSnapshot, WorldControls)>> {
    let mut restore_conn = |control: &Option<service::ConnectionSnapshot>| {
        control
            .as_ref()
            .cloned()
            .map(|snap| {
                service::Connection::restore(snap, fds, &())
                    .context("restoring an engine's control connection")
            })
            .transpose()
    };
    replicas
        .into_iter()
        .map(|replica| {
            let head = restore_conn(&replica.control)?;
            let peers = replica
                .peer_controls
                .iter()
                .map(&mut restore_conn)
                .collect::<anyhow::Result<Vec<_>>>()?;
            Ok((replica, WorldControls { head, peers }))
        })
        .collect()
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

mod succession;
#[cfg(test)]
mod tests;
