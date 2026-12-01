//! In-place exec handoff: freezing a running daemon's listeners, OS connections + shared-memory
//! buffers (`ConnectionsHandoff`), engines, and supervision state into an anonymous file,
//! executing the next image via `fexecve`, and restoring that state on the next image before
//! the node resumes serving.

use std::io::{Read as _, Seek as _, Write as _};
use std::os::fd::{AsRawFd, FromRawFd as _, OwnedFd, RawFd};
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
use crate::engine::control::EngineControl;
use crate::leader::prepare::stats_sink;
use crate::leader::{Adapter, Leader};
use crate::observation::record::Recorder;
use crate::package::revision::Revisions;
use crate::supervision::{self, Daemon, ServiceHandoff};
use crate::updates::observe::{Observer, span as observe_span};
use crate::updates::{Updater, spawn_advancer};

/// The formats of the handoff this build writes and reads.
pub(crate) const FORMATS: service::Versions = service::Versions::one(2);

/// The option of `evoserve serve` that names the handoff's descriptor in the next image.
pub const OPTION: &str = "exec";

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
const EXEC_MONO_NS_ENV: &str = "EVOSERVE_EXEC_MONO_NS";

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
    within: supervision::Within,
}

impl Previous {
    /// The image `image`, which served with the sysroot its environment stated as `sysroot`
    /// (`None` for an image that handed over none) and speaks the engine interface's `versions`.
    pub(crate) fn new(image: OwnedFd, sysroot: Option<Named>, versions: service::Versions) -> Self {
        Self {
            image,
            sysroot,
            within: supervision::Within::window(versions),
        }
    }

    /// Clones the held previous executable descriptor and sysroot so a chained daemon exec can
    /// preserve the original rollback target.
    pub(crate) fn clone_backup(&self) -> std::io::Result<(OwnedFd, Option<Named>)> {
        Ok((self.image.try_clone()?, self.sysroot.clone()))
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
    /// Monotonic high-water mark of every epoch number issued or observed by this deployment,
    /// preserved across daemon `exec` so rolled-back/discarded epoch numbers are never reused.
    #[serde(default)]
    highest_epoch: u64,
    descriptors: Vec<RawFd>,
}

// NAME-PENDING: `JobHandoff`, `MediaHandoff`.
/// One job record as an exec hands it over ([`crate::leader::jobs::Kept`]): the record, the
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
    stream: Option<crate::leader::jobs::JobStream>,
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
    kept: Vec<crate::leader::jobs::Kept>,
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
) -> anyhow::Result<Vec<crate::leader::jobs::Kept>> {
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
            Ok(crate::leader::jobs::Kept {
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

/// Wire payload sent from the old leader to the target member during a planned leader handover
/// (`Leadership.tla`, `Handover.tla`).
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct HandoverPayload {
    pub(crate) format: u32,
    pub(crate) deployment: String,
    pub(crate) revision: u64,
    pub(crate) elapsed_s: f64,
    /// Printed target configuration (`hosts[0] == target`).
    pub(crate) config: String,
    pub(crate) stated: Vec<String>,
    pub(crate) api_key: Option<String>,
    /// Exported revisions directory including the converging `revision`.
    pub(crate) revisions: crate::package::revision::ExportedRevisions,
    /// Serving replicas and their worlds (`(host, engine_id)` pairs).
    pub(crate) replicas: Vec<HandoverReplica>,
    pub(crate) adapters: std::collections::BTreeMap<String, Adapter>,
    pub(crate) admissions_paused: bool,
    /// Polled background jobs carried across the host move (`Handover.tla`).
    pub(crate) jobs: Vec<HandoverJob>,
    /// Deployment Storage Server peer secret, if issued.
    pub(crate) peer_secret: Option<[u8; 32]>,
    /// Engine interface versions spoken by the active engines.
    pub(crate) spoken: Vec<u32>,
    /// Monotonic high-water mark of every epoch number issued or observed by this deployment.
    #[serde(default)]
    pub(crate) highest_epoch: u64,
}

/// One replica's state inside [`HandoverPayload`].
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct HandoverReplica {
    pub(crate) engine: u64,
    pub(crate) next_engine: u64,
    pub(crate) processes: Vec<(String, u64)>,
    pub(crate) served: proto::config::EngineArgs,
    pub(crate) config: String,
    pub(crate) paused: bool,
    pub(crate) asleep: bool,
    pub(crate) sleep_paused: bool,
    pub(crate) unavailable: Vec<proto::admin::Unavailable>,
}

/// One polled background job carried by value across hosts inside [`HandoverPayload`].
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct HandoverJob {
    pub(crate) record: Vec<u8>,
    pub(crate) media: Option<(String, Vec<u8>)>,
    pub(crate) started_ns: Option<u64>,
    pub(crate) stream: Option<crate::leader::jobs::JobStream>,
}

/// Serializes `jobs` for cross-host leader handover by copying their media bytes.
pub(crate) fn serialize_handover_jobs(kept: Vec<crate::leader::jobs::Kept>) -> Vec<HandoverJob> {
    kept.into_iter()
        .map(|job| HandoverJob {
            record: prost::Message::encode_to_vec(&job.record),
            media: job
                .media
                .map(|media| (media.content_type, media.bytes.bytes().to_vec())),
            started_ns: job.started_ns,
            stream: job.stream,
        })
        .collect()
}

/// Rebuilds [`crate::leader::jobs::Kept`] records from a cross-host [`HandoverPayload`].
pub(crate) fn restore_handover_jobs(
    handed: Vec<HandoverJob>,
) -> anyhow::Result<Vec<crate::leader::jobs::Kept>> {
    handed
        .into_iter()
        .map(|job| {
            let record: proto::request::wire::JobRecord =
                prost::Message::decode(&job.record[..]).context("reading a handed job record")?;
            let media = match job.media {
                Some((content_type, bytes)) => {
                    let mapped = proto::media::MappedMedia::copy(&bytes)
                        .with_context(|| format!("copying media of job `{}`", record.id))?;
                    Some(crate::leader::jobs::Media {
                        content_type,
                        bytes: Arc::new(mapped),
                    })
                }
                None => None,
            };
            Ok(crate::leader::jobs::Kept {
                record,
                media,
                started_ns: job.started_ns,
                stream: job.stream,
            })
        })
        .collect()
}

/// Encodes a [`HandoverPayload`] as MessagePack bytes.
pub(crate) fn encode_handover(payload: &HandoverPayload) -> anyhow::Result<Vec<u8>> {
    service::msgpack::encode(payload).context("encoding the leader handover payload")
}

/// Decodes and validates a [`HandoverPayload`] before staging or binding anything on the target.
pub(crate) fn decode_and_validate_handover(
    bytes: &[u8],
    expected_deployment: &str,
    expected_host: &str,
) -> anyhow::Result<(HandoverPayload, Config)> {
    let payload: HandoverPayload =
        service::msgpack::decode(bytes).context("decoding the leader handover payload")?;
    anyhow::ensure!(
        FORMATS.speaks(payload.format),
        "the handover is of format {}; this image reads formats {FORMATS}",
        payload.format
    );
    anyhow::ensure!(
        payload.deployment == expected_deployment,
        "handover names deployment {}, not {expected_deployment}",
        payload.deployment
    );
    if let Some(unspoken) = payload
        .spoken
        .iter()
        .find(|version| !proto::ENGINE_INTERFACE.speaks(**version))
    {
        anyhow::bail!(
            "the deployment's engines speak interface v{unspoken}, which this image ({}) does not",
            proto::ENGINE_INTERFACE
        );
    }
    let mut config = read_config(&payload.config)?;
    config.server_config.api_key = payload.api_key.clone();
    anyhow::ensure!(
        crate::config::leader_host(&config) == expected_host,
        "handover package names leader {}, not this node ({expected_host})",
        crate::config::leader_host(&config)
    );
    let stated = Stated::from_paths(payload.stated.clone());
    crate::config::validate(&config, &stated).context("invalid target serving configuration")?;
    crate::media::Connector::new(&config.media_config)
        .context("invalid target media configuration")?;
    for (index, replica) in payload.replicas.iter().enumerate() {
        let options = replica_options(&replica.config, &config)
            .with_context(|| format!("reading the configuration of replica {index}"))?;
        crate::epoch::Epoch::of(options)
            .with_context(|| format!("resolving the configuration of replica {index}"))?;
    }
    Ok((payload, config))
}

/// Adopts every replica of a planned leader handover on the new leader, waiting for each engine
/// world to attach to `control` (bounded by `timeout` so a crashed old leader never wedges the
/// committed new leader: any engine that did not attach is left `None` for automatic recovery).
pub(crate) async fn adopt_handover_replicas(
    control: &Arc<EngineControl>,
    replicas: Vec<HandoverReplica>,
    config: &Config,
    recorder: &Recorder,
    timeout: std::time::Duration,
) -> anyhow::Result<Vec<Adopted>> {
    let adopting = Arc::clone(control);
    let daemon_options = config.clone();
    let reporting = recorder.clone();
    let (cancel, abandoned) = service::Cancel::new()?;
    let timer = tokio::spawn(async move {
        tokio::time::sleep(timeout).await;
        cancel.cancel();
    });
    let result = tokio::task::spawn_blocking(move || {
        std::thread::scope(|scope| {
            let handles: Vec<_> = replicas
                .into_iter()
                .enumerate()
                .map(|(index, replica)| {
                    let adopting = &adopting;
                    let daemon_options = &daemon_options;
                    let reporting = &reporting;
                    let abandoned = &abandoned;
                    scope.spawn(move || -> anyhow::Result<Adopted> {
                        let options = replica_options(&replica.config, daemon_options)?;
                        let served = replica.served.clone();
                        let observer =
                            Arc::new(Observer::new(observe_span(&options.update_config)));
                        let sink = stats_sink(Arc::clone(&observer), reporting.clone(), index);
                        let client = if replica.engine == 0 {
                            None
                        } else {
                            let processes = if replica.processes.is_empty() {
                                vec![(served.host.clone(), replica.engine)]
                            } else {
                                replica.processes.clone()
                            };
                            match adopting.adopt_world(
                                &processes,
                                replica.next_engine,
                                served.epoch,
                                None,
                                sink,
                                Some(abandoned),
                            ) {
                                Ok(client) => Some(client),
                                Err(error) => {
                                    warn!(
                                        replica = index,
                                        engine = replica.engine,
                                        "engine did not attach across leader handover ({error:#}); \
                                         replica will recover on this leader"
                                    );
                                    None
                                }
                            }
                        };
                        Ok(Adopted {
                            handoff: ReplicaHandoff {
                                control: None,
                                engine: replica.engine,
                                next_engine: replica.next_engine,
                                processes: replica.processes,
                                served: replica.served,
                                config: replica.config,
                                paused: replica.paused,
                                asleep: replica.asleep,
                                sleep_paused: replica.sleep_paused,
                                unavailable: replica.unavailable,
                            },
                            options,
                            served,
                            observer,
                            client,
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("replica handover adopt thread panicked"))?
                })
                .collect::<anyhow::Result<Vec<_>>>()
        })
    })
    .await
    .context("the handover engines' adoption did not complete")?;
    timer.abort();
    result
}

/// Builds a serving [`Leader`] from already-adopted replicas (shared by in-place exec restoration
/// and planned cross-host leader handover).
#[expect(
    clippy::too_many_arguments,
    reason = "shared leader assembly across exec restore and cross-host leader handover"
)]
pub(crate) fn build_adopted_leader(
    config: &Config,
    control: &Arc<EngineControl>,
    adopted: Vec<Adopted>,
    adopted_pids: &std::collections::BTreeMap<u64, u32>,
    updates: Arc<Updater>,
    epoch_records: &Arc<crate::epoch::Epochs>,
    recorder: &Recorder,
    jobs: Vec<crate::leader::jobs::Kept>,
    adapters: std::collections::BTreeMap<String, Adapter>,
    admissions_paused: bool,
    start_monitoring: bool,
) -> anyhow::Result<Arc<Leader>> {
    let mut adopted = adopted.into_iter();
    let Adopted {
        handoff: first_handoff,
        options,
        served,
        observer,
        client,
    } = adopted.next().context("the handoff names no replicas")?;
    let served_epoch = served.epoch;
    let first_meta = client
        .as_ref()
        .map(|c| (c.interface(), c.build().map(str::to_owned)));
    let first_served = served.engine_config.clone();
    let leader = Arc::new(
        Leader::finish_optional(
            config,
            Arc::clone(control),
            client,
            served,
            observer,
            updates,
            Arc::clone(epoch_records),
            recorder.clone(),
        )
        .context("finishing the deployment the handoff names")?,
    );
    leader.jobs().restore(
        jobs,
        &config.server_config.video_jobs,
        crate::leader::jobs::unix_now(),
    );
    if let Some((interface, build)) = first_meta {
        record_adopted(
            epoch_records,
            recorder,
            served_epoch,
            (first_handoff.engine, interface, build.as_deref()),
            adopted_pids.get(&first_handoff.engine).copied(),
            (&options, &first_served),
        )?;
    }
    if admissions_paused {
        leader.pause_all();
        info!("admissions stay closed across the handover");
    }
    leader.adopt_first(
        options,
        first_handoff.paused,
        first_handoff.asleep,
        first_handoff.sleep_paused,
        first_handoff.unavailable,
        start_monitoring,
    );
    for (index, adopted) in adopted.enumerate() {
        let Adopted {
            handoff,
            options,
            served,
            observer,
            client,
        } = adopted;
        if let Some(client) = &client
            && epoch_records.recorded(served.epoch).is_none()
        {
            record_adopted(
                epoch_records,
                recorder,
                served.epoch,
                (handoff.engine, client.interface(), client.build()),
                adopted_pids.get(&handoff.engine).copied(),
                (&options, &served.engine_config),
            )?;
        }
        leader.adopt_replica(
            index + 1,
            &options,
            client,
            Arc::clone(control),
            served,
            observer,
            handoff.paused,
            handoff.asleep,
            handoff.sleep_paused,
            handoff.unavailable,
        );
    }
    leader.restore_adapters(adapters);
    Ok(leader)
}

#[derive(Debug, Serialize, Deserialize)]
struct Indexed<T> {
    value: T,
    at: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct ReplicaHandoff {
    control: Option<(usize, bool, Vec<u8>)>,
    engine: u64,
    next_engine: u64,
    #[serde(default)]
    processes: Vec<(String, u64)>,
    served: proto::config::EngineArgs,
    config: String,
    paused: bool,
    asleep: bool,
    sleep_paused: bool,
    unavailable: Vec<proto::admin::Unavailable>,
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
///
/// Everything the exec hands over is given back to this image when the exec does not replace
/// it, in the reverse order it was taken: the engines' control connections and the daemon's
/// service (whose thread goes on from its handoff), then the connections ([`crate::connections::Held`]),
/// the paused responses (which go on in this image), accept driving, the listeners' intake, and
/// the leader's admissions; so a failed exec leaves every engine supervised and every client
/// served.
///
/// `sysroot` states the sysroot the next image serves with, as its environment's
/// `EVOSERVE_SYSROOT` names it ([`Named`]): the command's for a submission, the image's own for an
/// exec of an image again; `None` keeps this image's environment.
pub(crate) async fn exec(
    ctx: ExecContext,
    config: Option<Config>,
    next: Next,
    image: OwnedFd,
    sysroot: Option<Named>,
    previous: Option<(OwnedFd, Option<Named>)>,
    commanded: Option<OwnedFd>,
) -> anyhow::Result<std::convert::Infallible> {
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
    let jobs = leader.jobs().pause().await;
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
    let (previous, previous_sysroot) = match previous {
        Some((fd, prev_sysroot)) => (Some(descriptors.push(fd)), prev_sysroot),
        None => (None, None),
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
        highest_epoch: leader.epochs().highest_epoch(),
        descriptors: Vec::new(),
    };
    // The engines dial the request socket again once the next image runs; the dial waits in its
    // backlog until the image accepts it.
    for replica in &engines {
        if let Some(client) = &replica.client {
            client.attach(&handoff.requests.value);
        }
    }
    let error = execute(&mut handoff, &descriptors, &image, sysroot.as_ref());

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

/// The engines whose control connections an exec hands over: the replica handoffs of `engines`
/// (with their printed configurations `configs`), each control connection's descriptor pushed
/// onto `descriptors`, and the clients whose connections were taken, which
/// [`give_back_controls`] returns them to when the exec does not replace the image.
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
        let control = match replica.client.as_ref() {
            Some(client) => match client.take_control() {
                Some(control) if control.passes_on() => {
                    // A connection that can pass on hands over; were it to fail, the controls
                    // taken so far are given back before the exec gives up.
                    let control = match control.hand_over() {
                        Ok(control) => control,
                        Err(error) => {
                            give_back_controls(descriptors, &replicas, controlled);
                            return Err(anyhow::Error::new(error)
                                .context("handing over an engine's control connection"));
                        }
                    };
                    controlled.push((index, Arc::clone(client)));
                    let at = descriptors.push(control.descriptor);
                    Some((at, control.unix, control.received))
                }
                Some(control) => {
                    client.restore_control(control);
                    give_back_controls(descriptors, &replicas, controlled);
                    anyhow::bail!(
                        "an engine's control connection has frames to write: it is not handed over"
                    );
                }
                None => None,
            },
            None => None,
        };
        replicas.push(ReplicaHandoff {
            control,
            engine: replica.engine,
            next_engine: replica.next_engine,
            processes: replica.processes.clone(),
            served: replica.served.clone(),
            config,
            paused: replica.paused,
            asleep: replica.asleep,
            sleep_paused: replica.sleep_paused,
            unavailable: replica.unavailable.clone(),
        });
    }
    Ok((replicas, controlled))
}

/// Gives each engine's control connection the exec took back to its client: its process lives
/// under it again.
fn give_back_controls(
    descriptors: &mut Descriptors,
    replicas: &[ReplicaHandoff],
    controlled: Controlled,
) {
    for (index, client) in controlled {
        let Some((at, unix, received)) = replicas.get(index).and_then(|r| r.control.clone()) else {
            continue;
        };
        let Some(descriptor) = descriptors.take(at) else {
            continue;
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
}

/// Executes `image` with `handoff` in an environment that states `sysroot` ([`environment`]),
/// then this daemon's own image in its own environment when `image` cannot be executed, with the
/// refusal stated; returns why neither replaced the process.
fn execute(
    handoff: &mut Handoff,
    descriptors: &Descriptors,
    image: &OwnedFd,
    sysroot: Option<&Named>,
) -> anyhow::Error {
    handoff.descriptors = descriptors
        .0
        .iter()
        .map(|descriptor| descriptor.as_ref().map_or(-1, AsRawFd::as_raw_fd))
        .collect();
    let error = match exec_with(handoff, descriptors, image, sysroot) {
        Ok(never) => match never {},
        Err(error) => error,
    };
    warn!("executing the next image failed: {error:#}");
    handoff.refused = Some(format!("{error:#}"));
    let own = match std::fs::File::open("/proc/self/exe") {
        Ok(own) => OwnedFd::from(own),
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
    sysroot: Option<Named>,
    previous: Option<(OwnedFd, Option<Named>)>,
) -> Result<std::convert::Infallible, Box<MemberExecFailure>> {
    let MemberExecContext {
        config,
        deployment,
        identity,
        instance,
        mut command,
        state,
    } = ctx;
    let (previous, previous_sysroot) = match previous {
        Some((fd, Some(saved))) => (Some(fd), Some(saved)),
        Some((fd, None)) => match Named::of_process() {
            Ok(saved) => (Some(fd), Some(saved)),
            Err(error) => {
                return Err(Box::new(MemberExecFailure {
                    state: Some(state),
                    command,
                    error,
                }));
            }
        },
        None => (None, None),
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
        descriptors: Vec::new(),
    };
    let error = execute_member(&mut handoff, &descriptors, &image, sysroot.as_ref());
    // Both target exec and self-fallback failed: restore the member service in-process if possible.
    let service_fds: Option<Vec<OwnedFd>> = handoff
        .service_descriptors
        .iter()
        .map(|&at| descriptors.take(at))
        .collect();
    let restored = service_fds
        .context("the member service handoff lacks its descriptors")
        .and_then(|fds| supervision::MemberState::adopt(identity.host, handoff.service, fds));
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

fn execute_member(
    handoff: &mut MemberHandoff,
    descriptors: &Descriptors,
    image: &OwnedFd,
    sysroot: Option<&Named>,
) -> anyhow::Error {
    handoff.descriptors = descriptors
        .0
        .iter()
        .map(|descriptor| descriptor.as_ref().map_or(-1, AsRawFd::as_raw_fd))
        .collect();
    let error = match exec_member_with(handoff, descriptors, image, sysroot) {
        Ok(never) => match never {},
        Err(error) => error,
    };
    warn!("executing the member's next image failed: {error:#}");
    handoff.refused = Some(format!("{error:#}"));
    let own = match std::fs::File::open("/proc/self/exe") {
        Ok(own) => OwnedFd::from(own),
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
    let payload = service::msgpack::encode(handoff).context("encoding the member handoff")?;
    let mut encoded = Vec::with_capacity(MEMBER_HANDOFF_MAGIC.len() + payload.len());
    encoded.extend_from_slice(MEMBER_HANDOFF_MAGIC);
    encoded.extend_from_slice(&payload);
    exec_bytes(&encoded, descriptors, image, sysroot)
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
    let mut inherited = CloexecGuard::new();
    for descriptor in descriptors.iter().chain(std::iter::once(&file)) {
        inherited
            .inherit(descriptor)
            .context("keeping a descriptor across the exec")?;
    }
    let mut arguments = vec![
        std::env::args_os()
            .next()
            .unwrap_or_else(|| "evoserve".into()),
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
    let mut env_pairs = environment(std::env::vars_os(), sysroot);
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

/// The environment the next image runs in, each variable as `NAME=value`: this image's
/// `variables` but the exec's own time stamp, with `EVOSERVE_SYSROOT` as `sysroot` states it (set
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
struct CloexecGuard<'a>(Vec<&'a OwnedFd>);

impl<'a> CloexecGuard<'a> {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn inherit(&mut self, descriptor: &'a OwnedFd) -> std::io::Result<()> {
        inherit(descriptor)?;
        self.0.push(descriptor);
        Ok(())
    }
}

impl Drop for CloexecGuard<'_> {
    fn drop(&mut self) {
        for descriptor in &self.0 {
            let _ = rustix::io::fcntl_setfd(*descriptor, rustix::io::FdFlags::CLOEXEC);
        }
    }
}

fn inherit(descriptor: &OwnedFd) -> std::io::Result<()> {
    rustix::io::fcntl_setfd(descriptor, rustix::io::FdFlags::empty())
        .map_err(std::io::Error::from)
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

/// Reads the handoff at `descriptor`, validates compatibility (re-executing the previous image
/// on refusal), and rebuilds the live leader, daemon, listeners, and adopted connections.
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
    let handoff: Handoff = service::msgpack::decode(&encoded).context("decoding the handoff")?;
    let taken: Vec<Option<OwnedFd>> = handoff
        .descriptors
        .iter()
        .map(|&number| {
            // SAFETY: the previous image kept these descriptors open across the exec exclusively.
            let descriptor = unsafe { OwnedFd::from_raw_fd(number) };
            let _ = rustix::io::fcntl_setfd(&descriptor, rustix::io::FdFlags::CLOEXEC);
            Some(descriptor)
        })
        .collect();
    if let Some(reason) = handoff.refused.clone() {
        warn!(%reason, "the next image refused the handoff; this image goes on as it was");
        return Box::pin(restore(handoff, taken, shutdown, Some(reason), began, None))
            .await
            .map(|resumed| ResumedNode::Leader(Box::new(resumed)));
    }
    let reason = match accepts(&handoff).and_then(|()| bind_network(&handoff)) {
        Ok(network) => {
            info!(
                elapsed_ms = began.elapsed().as_millis() as u64,
                "this image accepts the handoff"
            );
            return Box::pin(restore(handoff, taken, shutdown, None, began, network))
                .await
                .map(|resumed| ResumedNode::Leader(Box::new(resumed)));
        }
        Err(reason) => reason,
    };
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
    let descriptors = Descriptors(taken);
    let sysroot = handoff.sysroot.clone();
    Err(execute(
        &mut handoff,
        &descriptors,
        &previous,
        sysroot.as_ref(),
    ))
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
    Ok(())
}

fn resume_member_handoff(
    encoded: &[u8],
    began: std::time::Instant,
) -> anyhow::Result<ResumedMember> {
    let handoff: MemberHandoff =
        service::msgpack::decode(encoded).context("decoding the member handoff")?;
    let mut taken: Vec<Option<OwnedFd>> = handoff
        .descriptors
        .iter()
        .map(|&number| {
            // SAFETY: the previous image kept these descriptors open across the exec exclusively.
            let descriptor = unsafe { OwnedFd::from_raw_fd(number) };
            let _ = rustix::io::fcntl_setfd(&descriptor, rustix::io::FdFlags::CLOEXEC);
            Some(descriptor)
        })
        .collect();
    if handoff.refused.is_none()
        && let Err(reason) = accepts_member(&handoff)
    {
        warn!("this image refuses the member handoff: {reason:#}");
        let previous = handoff
            .previous
            .and_then(|at| taken.get(at).and_then(Option::as_ref))
            .map(OwnedFd::try_clone)
            .transpose()
            .context("duplicating the previous member image's descriptor")?;
        let Some(previous) = previous else {
            return Err(reason.context("the member handoff names no image to go back to"));
        };
        let mut handoff = handoff;
        handoff.refused = Some(format!("{reason:#}"));
        handoff.previous = None;
        let descriptors = Descriptors(taken);
        let sysroot = handoff.sysroot.clone();
        return Err(execute_member(
            &mut handoff,
            &descriptors,
            &previous,
            sysroot.as_ref(),
        ));
    }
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
            Some(Previous::new(image, sysroot, versions))
        }
        _ => None,
    };
    let command = crate::connections::command::Listener::resume(
        resume_listener(command, &mut taken).context("resuming the member command socket")?,
        &deployment,
    )?;
    let service_fds: Vec<OwnedFd> = service_descriptors
        .into_iter()
        .map(|at| take(&mut taken, at))
        .collect::<anyhow::Result<_>>()?;
    let mut state = supervision::MemberState::adopt(host.clone(), service, service_fds)?;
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

/// Goes on with what `handoff` passed on: `network` is the sockets a leader that began to lead
/// several nodes bound for them ([`bind_network`]), with the endpoint members join at.
async fn restore(
    handoff: Handoff,
    mut taken: Vec<Option<OwnedFd>>,
    shutdown: &CancellationToken,
    refused: Option<String>,
    began: std::time::Instant,
    network: Option<(supervision::Network, service::Endpoint)>,
) -> anyhow::Result<Resumed> {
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
        address,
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
        highest_epoch,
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
    // The image that executed this one is held while a change it was executed for may still
    // roll back to it; an image executed to serve, or one that refused this image, is not.
    let previous = match previous {
        Some(at) if refused.is_none() => {
            let image = take(&mut taken, at)?;
            (next != Next::Serve).then(|| Previous::new(image, sysroot, versions))
        }
        _ => None,
    };

    let listener_resumed =
        resume_client_listener(listener, &address, &config.admin_config, &mut taken).await?;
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

/// The client listener the exec handed over, bound at `bound_at`; or, when the options this image
/// serves with state another address (`stated`), a listener bound there instead.
async fn resume_client_listener(
    listener: Indexed<(ListenerHandoff, usize)>,
    bound_at: &AdminConfig,
    stated: &AdminConfig,
    taken: &mut [Option<OwnedFd>],
) -> anyhow::Result<Listener> {
    let resumed = resume_listener(listener, taken).context("resuming the client listener")?;
    let address = |admin: &AdminConfig| (admin.host.clone(), admin.port, admin.uds.clone());
    if address(bound_at) == address(stated) {
        return Ok(resumed);
    }

    drop(resumed);
    let moved = Listener::bind(stated)
        .await
        .with_context(|| format!("binding the client listener at {:?}", address(stated)))?;
    info!(
        host = stated.host,
        port = stated.port,
        "the client listener moved to the address the options state"
    );
    Ok(moved)
}

/// Each replica the exec handed over with its engine's control connection resumed from the
/// descriptors `taken`; none for a replica whose connection was not handed over.
fn resume_controls(
    replicas: Vec<ReplicaHandoff>,
    taken: &mut [Option<OwnedFd>],
) -> anyhow::Result<Vec<(ReplicaHandoff, Option<service::Connection>)>> {
    replicas
        .into_iter()
        .map(|replica| {
            let connection = replica
                .control
                .as_ref()
                .map(|(at, unix, received)| {
                    service::Connection::resume(SocketHandoff {
                        descriptor: take(taken, *at)?,
                        unix: *unix,
                        received: received.clone(),
                    })
                    .context("resuming a replica's engine control connection")
                })
                .transpose()?;
            Ok((replica, connection))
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

/// A replica the exec handed over, adopted by this image: its handoff, the options it serves
/// with, the launch it serves, its observer and its engine's client (none for a replica that
/// had no engine).
pub(crate) struct Adopted {
    handoff: ReplicaHandoff,
    options: Config,
    served: proto::config::EngineArgs,
    observer: Arc<Observer>,
    client: Option<crate::engine::client::EngineClient>,
}

/// Resolves the `(host, engine)` process list to adopt across a daemon `exec`:
/// - Uses the serialized `replica_processes` when present and consistent with `served`.
/// - When resuming from an older daemon image (which did not serialize `processes`) or when a
///   previous exec left a single-host member replica tagged with `leader_host`, derives the
///   single host from `world_hosts(&served.engine_config)` so member-hosted replicas keep or
///   recover their actual host identity without restarting.
fn resolved_adopted_processes(
    replica_processes: &[(String, u64)],
    engine: u64,
    served: &proto::config::EngineArgs,
    leader_host: &str,
) -> Vec<(String, u64)> {
    if let Ok(world) = crate::engine::control::world_hosts(&served.engine_config)
        && world.len() == 1
    {
        let placed = &world[0].host;
        if replica_processes.is_empty()
            || (replica_processes.len() == 1
                && replica_processes[0].1 == engine
                && replica_processes[0].0 != *placed)
        {
            return vec![(placed.clone(), engine)];
        }
    }
    if !replica_processes.is_empty() {
        return replica_processes.to_vec();
    }
    vec![(leader_host.to_owned(), engine)]
}

/// Adopts the engine of every replica the exec handed over (`replicas`, each with its engine's
/// control connection), in handoff order. Each adoption waits for its engine to dial the request
/// socket again and greet, so the replicas are adopted on threads of their own, at once.
async fn adopt_replicas(
    control: &Arc<EngineControl>,
    replicas: Vec<(ReplicaHandoff, Option<service::Connection>)>,
    config: &Config,
    recorder: &Recorder,
) -> anyhow::Result<Vec<Adopted>> {
    let adopting = Arc::clone(control);
    let daemon_options = config.clone();
    let leader_host = crate::config::leader_host(config);
    let reporting = recorder.clone();
    tokio::task::spawn_blocking(move || {
        std::thread::scope(|scope| {
            let handles: Vec<_> = replicas
                .into_iter()
                .enumerate()
                .map(|(index, (replica, connection))| {
                    let adopting = &adopting;
                    let daemon_options = &daemon_options;
                    let leader_host = &leader_host;
                    let reporting = &reporting;
                    scope.spawn(move || -> anyhow::Result<_> {
                        let options = replica_options(&replica.config, daemon_options)?;
                        let served = replica.served.clone();
                        let observer =
                            Arc::new(Observer::new(observe_span(&options.update_config)));
                        let sink = stats_sink(Arc::clone(&observer), reporting.clone(), index);
                        let client = if replica.engine == 0 {
                            None
                        } else {
                            let processes = resolved_adopted_processes(
                                &replica.processes,
                                replica.engine,
                                &served,
                                leader_host,
                            );
                            Some(adopting.adopt_world(
                                &processes,
                                replica.next_engine,
                                served.epoch,
                                connection,
                                sink,
                                None,
                            )?)
                        };
                        Ok(Adopted {
                            handoff: replica,
                            options,
                            served,
                            observer,
                            client,
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("replica adopt thread panicked"))?
                })
                .collect::<anyhow::Result<Vec<_>>>()
        })
    })
    .await
    .context("the engines' adoption did not complete")?
}

/// Records the epoch `epoch` a replica's adopted engine serves, as the engine `engine` (its launch,
/// interface and build) of process `pid` states it, of the configuration `options` and the engine
/// configuration `served` it was launched with, and adopts that process into the epochs' table.
fn record_adopted(
    epochs: &crate::epoch::Epochs,
    recorder: &Recorder,
    epoch: u64,
    engine: (u64, Option<u32>, Option<&str>),
    pid: Option<u32>,
    (options, served): (&Config, &proto::config::EngineConfig),
) -> anyhow::Result<()> {
    let (record, process) = adopted_epoch(epoch, engine, pid, (options, served))?;
    epochs.record(epoch, record);
    recorder.process(&crate::config::leader_host(options), &process);
    epochs.adopt_process(process);
    Ok(())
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
    (options, served): (&Config, &proto::config::EngineConfig),
) -> anyhow::Result<(crate::epoch::EpochRecord, proto::admin::ManagedProcess)> {
    let mut deployment = crate::epoch::Epoch::of(options.clone())?;
    if let Some(build) = build {
        build.clone_into(&mut deployment.engine.executable);
    }
    // The record names the drafter's directory the engine opened, as the leader that launched it
    // resolved it (`Checkpoints::resolve_drafter`), so the next change compares with it.
    if let Some(drafter) = served.speculative.drafter() {
        deployment
            .engine
            .speculative
            .resolve_drafter(drafter.to_path_buf());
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

    /// A daemon's hot restart hands its job records to the next image: a completed job keeps
    /// its record and its video, which crosses by its shared memory's descriptor, and a running
    /// job, stopped at an event boundary, is taken over where it stopped on the engine that
    /// computes it, without being cancelled there, and completes in the next image.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_survives_the_daemons_exec() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        use proto::request::wire::{self as wire, JobStatus};
        use proto::request::{Event, FinishReason};

        use crate::leader::jobs::{resume, unix_now};
        use crate::test_support::{
            Arrival, SERVED_MODEL, leader_over, scripted_client, video_jobs,
        };

        let finished = || Event::Finished {
            reason: FinishReason::Completed,
            stop_reason: None,
            prompt_tokens: 4,
            completion_tokens: 0,
        };
        let progress = |completed_steps| Event::MediaProgress {
            phase: "denoising".to_owned(),
            completed_steps,
        };
        let kept_video = vec![3_u8; 5000];
        let made_video = vec![9_u8; 7000];

        // The engine as this image reaches it: the first job completes, the second runs on.
        let submitted = AtomicUsize::new(0);
        let first_video = kept_video.clone();
        let (client, before) = scripted_client(1, move |arrival| match arrival {
            Arrival::Submitted(_) if submitted.fetch_add(1, Ordering::Relaxed) == 0 => {
                vec![video_jobs::artifact(first_video.clone()), finished()]
            }
            Arrival::Submitted(_) => vec![progress(3)],
            Arrival::TakenOver(_) => Vec::new(),
        });
        let leader = Arc::new(leader_over(SERVED_MODEL.to_owned(), vec![Arc::new(client)]));
        let limits = leader.server_config().video_jobs;
        let create = || wire::JobCreate {
            task: Some(wire::ComputeTask {
                request: video_jobs::request().encode_wire(),
                ..Default::default()
            }),
            record: Some(wire::JobRecord {
                total_steps: video_jobs::TOTAL_STEPS,
                ..Default::default()
            }),
        };
        let until = |id: String, holds: fn(&wire::JobRecord) -> bool, jobs| async move {
            let jobs: Arc<crate::leader::jobs::Jobs> = jobs;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
            loop {
                let record = jobs.retrieve(&id, unix_now()).unwrap();
                if holds(&record) {
                    return record;
                }
                assert!(tokio::time::Instant::now() < deadline, "{record:?}");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        let now = unix_now();
        let kept = crate::node::responses::create_job(&leader, create(), &[], &limits, now)
            .await
            .unwrap();
        let completed = until(
            kept.id.clone(),
            |record| record.status == JobStatus::Completed as i32,
            Arc::clone(leader.jobs()),
        )
        .await;
        let running = crate::node::responses::create_job(&leader, create(), &[], &limits, now)
            .await
            .unwrap();
        until(
            running.id.clone(),
            |record| record.completed_steps == 3,
            Arc::clone(leader.jobs()),
        )
        .await;

        // The exec's pause, and the records as the handoff carries them.
        let mut descriptors = Descriptors::default();
        let handed = hand_jobs(leader.jobs().pause().await, &mut descriptors).unwrap();
        let encoded = service::msgpack::encode(&handed).unwrap();
        drop(leader);
        let handed: Vec<JobHandoff> = service::msgpack::decode(&encoded).unwrap();
        let mut taken = descriptors.0;

        // The next image reaches the same engine, which continues the running request.
        let rest = made_video.clone();
        let (client, after) = scripted_client(1, move |arrival| match arrival {
            Arrival::TakenOver(_) => vec![
                progress(video_jobs::TOTAL_STEPS),
                video_jobs::artifact(rest.clone()),
                finished(),
            ],
            Arrival::Submitted(_) => Vec::new(),
        });
        let next = Arc::new(leader_over(SERVED_MODEL.to_owned(), vec![Arc::new(client)]));
        let jobs = taken_jobs(handed, &mut taken).unwrap();
        next.jobs().restore(jobs, &limits, unix_now());
        resume(&next);

        let (record, media) = next.jobs().content(&kept.id, unix_now()).unwrap();
        assert_eq!(record, completed);
        assert_eq!(media.bytes.bytes(), &kept_video[..]);

        let done = until(
            running.id.clone(),
            |record| record.status == JobStatus::Completed as i32,
            Arc::clone(next.jobs()),
        )
        .await;
        assert_eq!(done.created_at, running.created_at);
        assert_eq!(done.completed_steps, video_jobs::TOTAL_STEPS);
        let (_, media) = next.jobs().content(&running.id, unix_now()).unwrap();
        assert_eq!(media.bytes.bytes(), &made_video[..]);

        let took_over = after
            .commands
            .try_iter()
            .any(|command| matches!(command.kind, Some(wire::command::Kind::Takeover(_))));
        assert!(
            took_over,
            "the next image takes the running request's stream over"
        );
        let cancelled = before
            .commands
            .try_iter()
            .any(|command| matches!(command.kind, Some(wire::command::Kind::Cancel(_))));
        assert!(
            !cancelled,
            "the handed request is not cancelled on its engine"
        );
    }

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
            unserved: vec!["launch generation 4: the engine did not start again".to_owned()],
            storage_kept: vec!["epoch 1: the stop was not proven".to_owned()],
            publish_failed: vec!["host-1: no claim of the deployment".to_owned()],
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
        let served = crate::config::engine_config(&options).expect("the configuration resolves");
        let (record, process) = adopted_epoch(
            7,
            (12, Some(14), Some(earlier)),
            Some(4321),
            (&options, &served),
        )
        .expect("the configuration resolves");
        assert_eq!(record.config.executable, earlier);
        assert_eq!(process.build, earlier);
        assert_eq!(record.status, proto::admin::EpochState::Serving);
        assert_eq!(record.generation, None);
        assert_eq!(process.generation, 12);
        assert_eq!(process.pid, Some(4321));
        assert_eq!(process.interface, Some(14));
    }

    /// The next image runs in this image's environment but for the sysroot the exec states: a
    /// named directory replaces `EVOSERVE_SYSROOT`, an unset one removes it so the image serves
    /// its own sysroot, and none keeps it; the exec's time stamp is the exec's own.
    #[test]
    fn the_next_image_runs_with_the_sysroot_the_exec_states() {
        let variables = || {
            [
                ("PATH", "/bin"),
                (compile::sysroot::VARIABLE, "/srv/serving"),
                (EXEC_MONO_NS_ENV, "1"),
            ]
            .into_iter()
            .map(|(name, value)| (name.into(), value.into()))
        };
        let values = |pairs: &[std::ffi::OsString], name: &str| -> Vec<String> {
            let prefix = format!("{name}=");
            pairs
                .iter()
                .filter_map(|pair| pair.to_str()?.strip_prefix(&prefix).map(str::to_owned))
                .collect()
        };

        let moved = environment(
            variables(),
            Some(&Named::Path(PathBuf::from("/srv/submitted"))),
        );
        assert_eq!(
            values(&moved, compile::sysroot::VARIABLE),
            ["/srv/submitted"]
        );
        assert_eq!(values(&moved, "PATH"), ["/bin"]);
        assert!(values(&moved, EXEC_MONO_NS_ENV).is_empty());

        let own = environment(variables(), Some(&Named::Unset));
        assert!(values(&own, compile::sysroot::VARIABLE).is_empty());

        let kept = environment(variables(), None);
        assert_eq!(values(&kept, compile::sysroot::VARIABLE), ["/srv/serving"]);
    }

    #[test]
    fn a_kept_descriptor_crosses_the_exec_at_its_number() {
        use std::os::fd::AsFd as _;

        let file = OwnedFd::from(tempfile::tempfile().expect("a file"));
        let number = file.as_raw_fd();
        inherit(&file).expect("the descriptor is kept");
        let flags = rustix::io::fcntl_getfd(&file).expect("getfd");
        assert!(!flags.contains(rustix::io::FdFlags::CLOEXEC));
        assert_eq!(file.as_fd().as_raw_fd(), number);
    }

    #[test]
    fn cloexec_guard_restores_cloexec_on_failed_exec() {
        let first = OwnedFd::from(tempfile::tempfile().expect("first file"));
        let second = OwnedFd::from(tempfile::tempfile().expect("second file"));
        {
            let mut guard = CloexecGuard::new();
            guard.inherit(&first).expect("clear first");
            guard.inherit(&second).expect("clear second");
            assert!(
                !rustix::io::fcntl_getfd(&first)
                    .expect("getfd")
                    .contains(rustix::io::FdFlags::CLOEXEC)
            );
            assert!(
                !rustix::io::fcntl_getfd(&second)
                    .expect("getfd")
                    .contains(rustix::io::FdFlags::CLOEXEC)
            );
        }
        assert!(
            rustix::io::fcntl_getfd(&first)
                .expect("getfd")
                .contains(rustix::io::FdFlags::CLOEXEC)
        );
        assert!(
            rustix::io::fcntl_getfd(&second)
                .expect("getfd")
                .contains(rustix::io::FdFlags::CLOEXEC)
        );
    }

    #[tokio::test]
    async fn connections_handoff_msgpack_does_not_duplicate_buffered_socket_bytes() {
        use tokio::io::AsyncWriteExt as _;
        use tokio::net::UnixStream;
        use tokio_util::either::Either;

        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        let shutdown = CancellationToken::new();
        // No consumer is set, so the payload stays unread for the handover.
        let manager = ConnectionManager::new(128 * 1024);
        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();

        let payload = vec![b'A'; 16 * 1024];
        client_sock.write_all(&payload).await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;

        // An exec stops the listeners' intake and the handler calls before its handover.
        let stopped = manager.stop_accepting().await;
        let driving = manager.stop_driving_accepts().await;
        let (connections_handoff, fds, held) = manager.hand_over().await.unwrap();
        shutdown.cancel();
        // The exec replaces this image: nothing it held is given back.
        let _replaced = std::mem::ManuallyDrop::new((held, driving, stopped));

        let encoded = service::msgpack::encode(&connections_handoff)
            .expect("ConnectionsHandoff encodes cleanly");
        assert!(
            encoded.len() < payload.len(),
            "encoded ConnectionsHandoff ({} B) must not duplicate {} B of rx_memfd payload",
            encoded.len(),
            payload.len()
        );
        let decoded: ConnectionsHandoff = service::msgpack::decode(&encoded).unwrap();
        let next_shutdown = CancellationToken::new();
        let resumed = ConnectionManager::resume(decoded, fds, next_shutdown.clone()).unwrap();
        assert_eq!(resumed.open_count(), 1);
        next_shutdown.cancel();
    }

    /// Growing a single-node deployment into a multi-node deployment renames the adopted
    /// single-node launch's host, engine_host, and worker-group rank hosts to the leader's
    /// `hosts[0]` entry so subsequent updates find the serving engine's ranks.
    #[test]
    fn a_single_node_launch_renames_its_host_when_growing_to_several_nodes() {
        let config = Config {
            engine_host: Some("rank-0".to_owned()),
            ..Config::default()
        };
        let engine_config = crate::config::engine_config(&config).unwrap();
        let mut served = proto::config::EngineArgs::new(engine_config.clone());
        served.host = "rank-0".to_owned();

        let hosts = vec!["10.0.0.1".to_owned(), "10.0.0.2".to_owned()];

        rename_single_node_launch(&mut served, &hosts, "10.0.0.1");
        assert_eq!(served.host, "10.0.0.1");
        assert_eq!(served.engine_config.parallel.engine_host, "10.0.0.1");
        let placed = crate::engine::control::world_hosts(&served.engine_config).unwrap();
        assert_eq!(placed.len(), 1);
        assert_eq!(placed[0].host, "10.0.0.1");

        // `epoch_launches` stores `EngineArgs::new(...)` with `host == ""`; only `engine_host`
        // and the worker-group ranks carry the old local hostname.
        let mut unplaced = proto::config::EngineArgs::new(engine_config);
        assert!(unplaced.host.is_empty());
        rename_single_node_launch(&mut unplaced, &hosts, "10.0.0.1");
        assert_eq!(unplaced.engine_config.parallel.engine_host, "10.0.0.1");
        let placed = crate::engine::control::world_hosts(&unplaced.engine_config).unwrap();
        assert_eq!(placed.len(), 1);
        assert_eq!(placed[0].host, "10.0.0.1");

        // A launch already placed on a joined member host must not be rewritten to the leader.
        let member_cfg = Config {
            engine_host: Some("10.0.0.2".to_owned()),
            ..Config::default()
        };
        let mut on_member =
            proto::config::EngineArgs::new(crate::config::engine_config(&member_cfg).unwrap());
        rename_single_node_launch(&mut on_member, &hosts, "10.0.0.1");
        assert_eq!(on_member.engine_config.parallel.engine_host, "10.0.0.2");
        let placed = crate::engine::control::world_hosts(&on_member.engine_config).unwrap();
        assert_eq!(placed.len(), 1);
        assert_eq!(placed[0].host, "10.0.0.2");
    }

    #[test]
    fn adopted_processes_preserves_and_self_heals_member_hosted_replicas() {
        let member_cfg = Config {
            hosts: vec!["10.0.0.1".to_owned(), "10.0.0.2".to_owned()],
            engine_host: Some("10.0.0.2".to_owned()),
            ..Config::default()
        };
        let served =
            proto::config::EngineArgs::new(crate::config::engine_config(&member_cfg).unwrap());

        // Serialized member host is preserved.
        assert_eq!(
            resolved_adopted_processes(&[("10.0.0.2".to_owned(), 7)], 7, &served, "10.0.0.1"),
            vec![("10.0.0.2".to_owned(), 7)]
        );
        // Older handoff without `processes` derives the member host from `served.engine_config`.
        assert_eq!(
            resolved_adopted_processes(&[], 7, &served, "10.0.0.1"),
            vec![("10.0.0.2".to_owned(), 7)]
        );
        // A prior exec that mistagged a member-hosted replica as the leader self-heals.
        assert_eq!(
            resolved_adopted_processes(&[("10.0.0.1".to_owned(), 7)], 7, &served, "10.0.0.1"),
            vec![("10.0.0.2".to_owned(), 7)]
        );
    }

    /// Planned cross-host handover carries the monotonic `highest_epoch` watermark while
    /// accepting pre-fix payloads that omitted the field (defaulting to `0`).
    #[test]
    fn handover_payload_preserves_highest_epoch_and_defaults_for_pre_fix_images() {
        let config = Config {
            model: Some("org/model".to_owned()),
            hosts: vec!["10.0.0.2".to_owned()],
            ..Config::default()
        };
        let payload = HandoverPayload {
            format: FORMATS.newest(),
            deployment: "model".to_owned(),
            revision: 9,
            elapsed_s: 1.5,
            config: crate::config::printed(&config).unwrap(),
            stated: Vec::new(),
            api_key: None,
            revisions: crate::package::revision::ExportedRevisions {
                current: None,
                revisions: Vec::new(),
            },
            replicas: Vec::new(),
            adapters: std::collections::BTreeMap::new(),
            admissions_paused: false,
            jobs: Vec::new(),
            peer_secret: None,
            spoken: Vec::new(),
            highest_epoch: 7,
        };
        let encoded = encode_handover(&payload).unwrap();
        let (decoded, _) = decode_and_validate_handover(&encoded, "model", "10.0.0.2").unwrap();
        assert_eq!(decoded.highest_epoch, 7);

        // Encode a payload without `highest_epoch` to simulate a pre-fix leader image.
        #[derive(Serialize)]
        struct PreFixHandoverPayload {
            format: u32,
            deployment: String,
            revision: u64,
            elapsed_s: f64,
            config: String,
            stated: Vec<String>,
            api_key: Option<String>,
            revisions: crate::package::revision::ExportedRevisions,
            replicas: Vec<HandoverReplica>,
            adapters: std::collections::BTreeMap<String, Adapter>,
            admissions_paused: bool,
            jobs: Vec<HandoverJob>,
            peer_secret: Option<[u8; 32]>,
            spoken: Vec<u32>,
        }
        let pre_fix = service::msgpack::encode(&PreFixHandoverPayload {
            format: payload.format,
            deployment: payload.deployment,
            revision: payload.revision,
            elapsed_s: payload.elapsed_s,
            config: payload.config,
            stated: payload.stated,
            api_key: payload.api_key,
            revisions: payload.revisions,
            replicas: payload.replicas,
            adapters: payload.adapters,
            admissions_paused: payload.admissions_paused,
            jobs: payload.jobs,
            peer_secret: payload.peer_secret,
            spoken: payload.spoken,
        })
        .unwrap();
        let (decoded_old, _) = decode_and_validate_handover(&pre_fix, "model", "10.0.0.2").unwrap();
        assert_eq!(decoded_old.highest_epoch, 0);
    }
}
