//! The daemon's client of the request interface: one engine process, the
//! requests submitted to it and their events.
//!
//! An [`EngineClient`] holds the connection to an engine process that has
//! reported itself ready. Its reader thread files every frame the engine
//! sends: a request's acceptance and events go to the request's
//! [`EventStream`], an artifact's descriptor is mapped into its event, each
//! scheduler's statistics go to the client's statistics sink, and the
//! engine's state changes to the client's state.
//!
//! The link ending proves nothing of the engine: an engine whose link closed, failed or broke
//! the request interface may still run, computing its requests. Its client then stops the
//! engine's process through the daemon's supervision, and the requests still in flight migrate
//! only once the stop reported the process gone, or once the engine itself reported that it
//! stopped before its link closed.

use std::collections::HashMap;
use std::os::fd::BorrowedFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use proto::report::SchedulerStats;
use proto::request::wire::{self, from_engine, to_engine};
use proto::request::{
    ArtifactMedia as _, Event, GenerationLimits, RejectionKind, Request, RequestId,
};
use proto::{MappedMedia, MediaReceiver};
use service::{Connection, lock};
use tokio::sync::{mpsc, oneshot, watch};

use crate::engine::control::{ENGINE_GROUP, ProcessSocket};
use crate::observation::{Cursor, Store};

/// One engine process on a node, by the engine number its process link is
/// registered under, which a command names and a report carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochProcess {
    /// The node the engine runs on.
    pub host: String,
    /// The engine number its process connection is registered under, which a
    /// command names and a report carries.
    pub engine: u64,
}

/// What a ready engine serves, as callers outside `daemon::engine` inspect it.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineCapabilities {
    /// The limits every request is checked against.
    pub limits: GenerationLimits,
    /// The engine's schedulers, one per DP rank.
    pub schedulers: u32,
    /// The largest KV cache segment unit count across worker groups, if reported.
    pub max_segment_units: Option<u32>,
}

/// A command-response operation sent to an engine over its request connection
/// ([`EngineClient::operate`]).
#[derive(Debug, Clone)]
pub enum EngineOp {
    /// Prepares routed-expert redistribution copies on every rank.
    PrepareExperts(std::collections::HashMap<String, wire::ExpertOrder>),
    /// Runs the prepared expert redistribution copies beside batches.
    StartExperts,
    /// Abandons the prepared or copying expert redistribution.
    AbortExperts,
    /// Commits completed expert copies and records the order.
    CommitExperts(std::collections::HashMap<String, wire::ExpertOrder>),
    /// Loads the LoRA adapter at `path` into `slot` on every rank.
    LoadAdapter { slot: u32, path: String },
    /// Releases `slot`'s LoRA adapter on every rank.
    UnloadAdapter { slot: u32 },
    /// Replaces the step values every scheduler reads from its next step on.
    Tune(proto::config::Tuning),
    /// Measures what a generation update would take beside the serving graphs.
    MeasureRoom {
        recapture: bool,
        graphs: Option<proto::config::GraphOptions>,
    },
    /// Reads every process's ring spans ending at or after `since` (ns).
    ReadSpans { since: u64 },
    /// Asks the engine's controllers what a target engine lost once an epoch update's switch
    /// began makes of the update (`Controller::target_lost`); an engine of a version before
    /// `TARGET_LOST` is not asked and answers `Rollback`.
    ReadTargetLost,
    /// Gives back or restores the KV cache device storage.
    ResizeCache(wire::CacheChange),
    /// Gives back the tail of the KV cache until the quota of each named GPU holds its bytes.
    ReserveStorage(std::collections::BTreeMap<storage::manifest::Gpu, u64>),
    /// Lowers every rank's GPU share to `deployment` and per-group shares.
    LowerFractions {
        deployment: f64,
        groups: std::collections::BTreeMap<String, f64>,
    },
    /// Forwards raw connection bytes to the engine's wasm protocol `Handler`. `store` is the
    /// observation store whose tables the handler fetches through cursors (`wire::Fetch`): the
    /// ones the request's listener admits ([`readable`]); `None` for a daemon that holds no
    /// store, whose handler's fetches fail. `stats_json` carries the exported series with a
    /// `/metrics` request on a connection whose agreed version is before `proto::METRICS`.
    HandleBytes {
        connection: u64,
        input: Vec<u8>,
        models: Vec<String>,
        capabilities: Vec<u8>,
        stats_json: Vec<u8>,
        slots: Vec<wire::ReplicaSlot>,
        is_admin: bool,
        api_key: Option<String>,
        max_request_body: u64,
        max_request_head: u64,
        /// The trace id the daemon gave the request the bytes may complete
        /// (`wire::HandleBytes::trace`).
        trace: u64,
        store: Option<Store>,
        /// What resolves the media a video request's handler names by URL (`wire::FetchMedia`)
        /// under the deployment's `media_config`; `None` for a daemon that resolves none, whose
        /// handler's asks are refused.
        media: Option<Arc<crate::media::Connector>>,
    },
    /// Formats one or more timestamped scheduler events for a compute request through the engine's
    /// `ChatEngine`, `Handler::respond` probes, and wasm protocol `Handler`.
    FormatEvents {
        session: Vec<u8>,
        events: Vec<wire::TimedEvent>,
    },
    /// Responds to one batch of a subscription's events (`events_json`, the batch's JSON rows of
    /// the `events` table) through the wasm protocol `Handler` that accepted the subscription,
    /// whose state `session` carries.
    Notify {
        session: Vec<u8>,
        events_json: Vec<u8>,
    },
    /// Responds to an operation on the job records (`HandledBytes::job`) through the wasm
    /// protocol `Handler` that accepted it, whose state `session` carries: with the records it
    /// concerns and the media whose bytes the daemon writes after the response, or with why the
    /// daemon refused it. Sent to an engine of version `proto::JOBS` or later.
    FormatJob {
        session: Vec<u8>,
        jobs: Vec<wire::JobRecord>,
        media: Option<wire::JobMedia>,
        failure: Option<wire::JobFailure>,
    },
    /// Evaluates registered wasm `Controller` packages with current options, optional active
    /// update trial context and lifecycle events: with a trial or events
    /// every controller (an update's judgment, an event every controller observes), otherwise
    /// the controllers whose period has elapsed at `now_ns` (nanoseconds since the UNIX epoch).
    /// An engine of a version before `CONTROLLER_EVENTS` is lent no events.
    TuneControllers {
        options: Vec<u8>,
        trial: Option<Vec<u8>>,
        now_ns: u64,
        events: Vec<wire::ControllerEvent>,
    },
    /// Hands the engine the buckets of the deployment's time series (`wire::Series`, its `id`
    /// the command's own), which its packages read; sent to an engine of version `SERIES` or
    /// later.
    Series(Vec<wire::SeriesMetric>),
    /// Routes `request` (prost-encoded `wire::Request` bytes) over the serving `slots` by the
    /// deployment's `Schedule::pick`, as `HandleBytes` routes a request it lowers; `waiter` is
    /// the leader's number for the request while it asks again (`wire::Route::waiter`).
    Route {
        request: Vec<u8>,
        slots: Vec<wire::ReplicaSlot>,
        waiter: u64,
    },
}

/// A generation's packages as a program replaces them ([`EngineClient::take_program`]): the
/// built-in packages and the deployment's package.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub builtins: proto::config::Package,
    pub package: Option<proto::config::Package>,
    /// The modules a replica built of the packages, the built-in packages' and the deployment's,
    /// which the receiving engine installs instead of building them; `None` for an engine that
    /// builds or holds them itself.
    pub built: Option<Built>,
}

/// The modules a replica's engine built of a program's packages, the built-in packages' and the
/// deployment's (none for a deployment the built-in packages serve alone).
pub type Built = (wire::BuiltModule, Option<wire::BuiltModule>);

impl Program {
    /// The packages `config` serves with, to be built by the engine that receives them.
    pub fn of(config: &proto::config::EngineConfig) -> Self {
        Self {
            builtins: config.builtins.clone(),
            package: config.package.clone(),
            built: None,
        }
    }

    /// This program with the modules `built` a replica's engine made of it.
    pub fn built(self, built: Built) -> Self {
        Self {
            built: Some(built),
            ..self
        }
    }

    /// Whether `config` serves with this program's packages.
    pub fn serves(&self, config: &proto::config::EngineConfig) -> bool {
        self.builtins == config.builtins && self.package == config.package
    }
}

/// The payload returned by [`EngineClient::operate`].
#[derive(Debug)]
pub enum EngineReply {
    Empty,
    ExpertAllocations(Vec<wire::ExpertAllocation>),
    AdapterReports(Vec<wire::AdapterReport>),
    Rooms(Vec<wire::DeviceRoom>),
    Spans {
        epoch: u64,
        spans: Vec<service::span::Span>,
    },
    WeightReports(Vec<wire::WeightReport>),
    HandledBytes {
        need_more: bool,
        /// When `need_more`: the unread bytes the frame needs at least, 0 when unknown
        /// (`HandledBytes::need_bytes`).
        need_bytes: usize,
        consumed: usize,
        response: Vec<u8>,
        close_after: bool,
        compute: Option<wire::ComputeTask>,
        subscription: Option<wire::Subscription>,
        /// Boxed: a job request is several times the size of every other reply.
        job: Option<Box<wire::JobRequest>>,
    },
    FormattedEvents {
        session: Vec<u8>,
        response: Vec<u8>,
        finished: bool,
        failed: bool,
        samples: Vec<proto::report::Sample>,
    },
    ProgramApplied {
        swapped: bool,
        built: Built,
    },
    /// What the engine's controllers state of a target lost once an epoch update's switch began
    /// ([`EngineOp::ReadTargetLost`]).
    TargetLostStated(wire::TargetLost),
    /// What the controllers a [`EngineOp::TuneControllers`] asked answered: each one's key and
    /// the postcard-encoded `evoserve::options::Options` it returned (`None` changes nothing), in
    /// key order, and when the next controller is due on the clock of the call's `now_ns`.
    ControllerDecision {
        answers: Vec<(String, Option<Vec<u8>>)>,
        next_ns: Option<u64>,
    },
    /// The slots, by their index in the [`EngineOp::Route`] that asked, the request's prompt and
    /// its tokens are computed on; `None` when the schedule placed it nowhere.
    Routed {
        prefill: Option<u32>,
        decode: Option<u32>,
    },
}

/// The seeds of the state the requests migrating out of epoch `epoch` continue with,
/// although the epoch that serves next computes other numerics: an epoch
/// change's `in_flight = keep`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StateSeeds {
    pub epoch: u64,
    /// The prefix seeds of the pages a request continues with
    /// (`CachePolicy::state_seeds`), when the epochs' pages differ.
    pub prefix_seeds: Option<Vec<[u8; 32]>>,
}

impl StateSeeds {
    /// What the requests leaving `previous`'s engine keep when `next`'s
    /// engine serves them on: the state they reached, keyed by what
    /// `previous` computes wherever `next` computes otherwise. `None` when the
    /// two compute the same pages, whose state `next` reads as its own.
    pub fn between(previous: &EngineClient, next: &EngineClient) -> Option<Self> {
        let kept = previous.prefix_seeds();
        let prefix_seeds = (kept != next.prefix_seeds()).then_some(kept);
        prefix_seeds.map(|seeds| Self {
            epoch: previous.epoch(),
            prefix_seeds: Some(seeds),
        })
    }
}

/// What a ready engine reported it serves.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineInfo {
    /// The limits every request is checked against.
    pub limits: GenerationLimits,
    /// The engine's schedulers, one per DP rank.
    pub schedulers: u32,
    /// Each worker group's KV cache segments as the engine started with
    /// them.
    pub segments: Vec<wire::CacheSegments>,
    /// The batch the workers were started for, within which the schedulers
    /// take scheduling limits in place.
    pub capacity: wire::BatchCapacity,
    /// The page seeds of the page chains the engine's workers compute
    /// (`storage::key::page_seed`): equal between epochs whose models,
    /// numerics and page layouts agree.
    pub prefix_seeds: Vec<[u8; 32]>,
    /// How often each scheduler reports its statistics: the period whose
    /// interval each report covers, which the readers of the reports (the
    /// metrics, an epoch's observer and trial) take as the reports' cadence.
    pub stats_period: std::time::Duration,
}

/// Why an engine's report of what it serves is refused: it leaves out a part
/// the request interface requires, or states one in another form.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum InfoError {
    /// It states no generation limits.
    #[error("the engine stated no generation limits")]
    Limits,
    /// It states no batch capacity.
    #[error("the engine stated no batch capacity")]
    Capacity,
    /// A page seed is not a 32-byte key.
    #[error("the engine stated a page seed of {0} bytes, not 32")]
    Seed(usize),
}

impl TryFrom<wire::EngineInfo> for EngineInfo {
    type Error = InfoError;

    fn try_from(info: wire::EngineInfo) -> Result<Self, InfoError> {
        let prefix_seeds = info
            .prefix_seeds
            .iter()
            .map(|seed| {
                <[u8; 32]>::try_from(seed.as_slice()).map_err(|_| InfoError::Seed(seed.len()))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            limits: info
                .limits
                .map(GenerationLimits::from)
                .ok_or(InfoError::Limits)?,
            schedulers: info.schedulers,
            segments: info.segments,
            capacity: info.capacity.ok_or(InfoError::Capacity)?,
            prefix_seeds,
            stats_period: std::time::Duration::from_millis(u64::from(info.stats_period_ms)),
        })
    }
}

/// Where an engine is in its life, as its client knows it: the lifecycle
/// the engine announces on its request link, and `Failed` once the link ended
/// without the engine's report that it stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineState {
    /// It loads its ranks, resolves its modules and captures its graphs.
    Starting,
    /// It executes and admits nothing, with its storage mapped and its
    /// graphs captured: an update's target or a standby before its
    /// promotion, or an engine that drained.
    Parked,
    /// It admits and executes requests.
    Serving,
    /// It admits nothing more; its requests end as migratable at their step
    /// boundaries.
    Draining,
    /// It reported that it shut down, every request it held having ended before the report, or
    /// its client let go of its link ([`EngineClient::detach`]).
    Stopped,
    /// It serves nothing more: its start failed, its ranks are lost, or its request link ended
    /// without its report that it stopped, a fault of the engine whose process the client then
    /// stops.
    Failed(String),
}

/// The process of the engine a client serves, as this daemon's supervision knows it.
pub struct EngineProcess {
    /// The launch number the process is supervised under in the engine group, which its hello
    /// states, a command names and its exit report carries.
    pub(crate) engine: u64,
    /// The daemon's process socket, which stops the process when its request link ends without
    /// its report that it stopped.
    pub(crate) processes: ProcessSocket,
    /// The daemon connection the process lives under, when this daemon's engine control started
    /// it or the previous image passed it on: the process ends with it.
    pub(crate) control: Option<Connection>,
}

/// Why a request could not be submitted to an engine.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SubmitError {
    /// The engine serves no requests.
    #[error("the engine is unavailable: {0}")]
    Unavailable(String),
}

/// What an engine reports of itself at its report period
/// (`EngineInfo::report_period`), which the client hands its [`StatsSink`].
pub enum Stats {
    /// One scheduler's statistics of the last interval, in the epoch the
    /// engine serves.
    Scheduler {
        /// The epoch the engine serves.
        epoch: u64,
        /// The scheduler's index in the engine.
        scheduler: u32,
        /// The interval's snapshot.
        stats: Box<SchedulerStats>,
    },
    /// The main process's allocators: each device's budget and the bytes each
    /// of its pools has mapped now.
    Memory(Vec<wire::DeviceMemory>),
    /// Where each of the main process's ranks took its weights from since it started.
    Weights(Vec<wire::WeightLoad>),
    /// The routing answers of the deployment's schedule the main process
    /// refused since its previous report.
    RoutingRefusals(u64),
    /// The engine's request link ended, and every request it carried was answered: the engine
    /// reports nothing more, and what it reported no longer stands. The last report a sink
    /// receives.
    Ended,
}

/// Receives what the engine reports of itself.
pub type StatsSink = Box<dyn Fn(Stats) + Send + Sync>;

/// Why the consumer of a request's events closes them before the end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamCancelCause {
    /// The consumer dropped or explicitly closed the event stream.
    #[default]
    DroppedStream,
    /// Incremental decoding matched a configured stop string.
    StopStringMatched,
}

/// A request in flight, as the reader files its frames.
struct Pending {
    events: mpsc::UnboundedSender<Event>,
    /// Sent the request's admission once the engine accepts it, or `None`
    /// when the request ends first.
    accepted: Option<oneshot::Sender<Option<Admission>>>,
    /// The scheduler that serves it, once the engine accepted it.
    scheduler: Option<u32>,
}

/// How an engine admitted a request: the scheduler that serves it, and the
/// engine's own identity of it (`wire::Accepted::engine_request`).
type Admission = (u32, RequestId);

/// The requests in flight on the engine's request link, and whether the link takes more.
#[derive(Default)]
struct Requests {
    /// Each request in flight, by the identity this connection gave it.
    pending: HashMap<RequestId, Pending>,
    /// Why the link takes no request any more, once its reader ended. The reader's end sets it
    /// under the lock every registration takes ([`EngineClient::register`]), so a request either
    /// registers before the end, which then answers it, or is refused: none lands in the table
    /// after the end took the requests it answers.
    closed: Option<String>,
}

/// The connection's state shared between the client, its streams and its
/// reader.
struct Shared {
    writer: Mutex<Connection>,
    requests: Mutex<Requests>,
    /// Notified whenever the last request in flight ends ([`EngineClient::drained`]).
    drained: tokio::sync::Notify,
    state: watch::Sender<EngineState>,
    next_id: AtomicU64,
    /// The engine commands awaiting their response, by identity.
    responses: Mutex<HashMap<u64, Responder>>,
    /// The epoch the engine executes, which its statistics are recorded
    /// under.
    epoch: u64,
    /// What the engine serves, as it last stated it: at its start, and again whenever a state it
    /// announces describes it (a generation's switch or rollback that changes its numerics, its
    /// page seeds with them, or its graphs' bounds).
    info: Mutex<EngineInfo>,
    /// Set once the client let go of the link without shutting the engine down
    /// ([`EngineClient::detach`]): the link's close is then the client's, not the engine's.
    detached: std::sync::atomic::AtomicBool,
    /// Whether the engine's end is proven, once its link ended ([`end_link`]): `Ok` once the
    /// engine reported that it stopped or the daemon's supervision reaped its process, `Err` with
    /// why the end is not proven. `None` while the link is read.
    ended: watch::Sender<Option<Ended>>,
}

/// Whether an engine whose link ended is proven to compute nothing more: `Ok` by its own report
/// that it stopped or by its process's reaping, `Err` with why neither proves it.
pub type Ended = Result<(), String>;

/// Where an engine command's response goes: each worker's result, or why the
/// command failed.
type Responder = oneshot::Sender<Result<Response, String>>;

/// What the engine responded to a command with: the reports of an `Operated` response, `None` for
/// a command that reports nothing.
type Response = Option<wire::operated::Reports>;

impl Shared {
    /// Sends one frame to the engine, waiting until the socket took all of it,
    /// and says whether it was taken; a closed connection is ordinarily the
    /// reader's to report, so a caller that has nowhere else to learn of it
    /// reads the result instead.
    fn write(&self, kind: to_engine::Kind) -> std::io::Result<()> {
        self.write_with(kind, &[])
    }

    /// Writes one frame with `media`, waiting until the socket took all of it. An engine on this
    /// host maps each medium's memory file, whose descriptors ride the frame itself in order; an
    /// engine on another host takes each medium as bounded parts ahead of the frame, each part
    /// written whole before the next is encoded, so a medium is never held twice. The writer's
    /// lock is held throughout, so no other frame comes between the parts and their frame.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the connection refused the frame whole and goes on carrying the next
    /// one (a frame longer than a message of the interface takes, `Connection::send`); any other
    /// error is the connection's failure, which its reader reports to every request in flight.
    fn write_with(&self, kind: to_engine::Kind, media: &[Arc<MappedMedia>]) -> std::io::Result<()> {
        let frame = wire::ToEngine { kind: Some(kind) };
        let mut writer = lock(&self.writer);
        let sent = if writer.peer_addr().is_none() {
            let descriptors: Vec<BorrowedFd<'_>> = media
                .iter()
                .filter_map(|medium| medium.descriptor())
                .collect();
            writer.send_with(&frame, &descriptors)
        } else {
            media
                .iter()
                .try_for_each(|medium| {
                    let bytes = medium.bytes();
                    bytes.chunks(proto::media::PART_BYTES).try_for_each(|data| {
                        writer.deliver(&wire::ToEngine {
                            kind: Some(to_engine::Kind::ConditionPart(wire::MediaPart {
                                size: bytes.len() as u64,
                                data: data.to_vec(),
                            })),
                        })
                    })
                })
                .and_then(|()| writer.send(&frame))
        };
        sent.and_then(|()| writer.flush())
    }

    /// Sends one frame to the engine; a closed connection is the reader's to
    /// report.
    fn send(&self, kind: to_engine::Kind) {
        if let Err(error) = self.write(kind) {
            tracing::debug!(%error, "the engine's connection refused a frame");
        }
    }

    /// Submits `request` with the containers of its conditions (a media request's
    /// `MediaRequest::containers`, in condition order), waiting until the socket took all of it,
    /// and says whether it was taken ([`Self::write_with`]). `scheduler` is the engine's
    /// scheduler the request names, the one the leader's routing program chose.
    ///
    /// # Errors
    ///
    /// As [`Self::write_with`].
    fn submit(&self, request: &Request, scheduler: Option<u32>) -> std::io::Result<()> {
        let media: &[Arc<MappedMedia>] = match request {
            Request::Media(media) => &media.containers,
            Request::Generation(_) => &[],
        };
        let submit = to_engine::Kind::Submit(wire::Submit {
            requests: vec![wire::Request {
                scheduler,
                ..request.to_wire()
            }],
        });
        self.write_with(submit, media)
    }

    /// Sends `command`, built with the identity its response matches, and awaits the response.
    ///
    /// # Errors
    ///
    /// Fails at once when the connection refuses the command's frame: a command longer than a
    /// message of the interface takes is refused whole while the connection goes on (the
    /// connection's `InvalidInput`), so the engine never receives it and nothing would ever
    /// respond to it. Fails when the engine ends before it responds.
    async fn ask(
        &self,
        command: impl FnOnce(u64) -> wire::engine_command::Kind,
    ) -> Result<Response, String> {
        self.ask_with(command, &[]).await
    }

    /// [`Self::ask`], with `media` beside the command's frame ([`Self::write_with`]).
    async fn ask_with(
        &self,
        command: impl FnOnce(u64) -> wire::engine_command::Kind,
        media: &[Arc<MappedMedia>],
    ) -> Result<Response, String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (responder, response) = oneshot::channel();
        // Registered before the frame is written, so a response that arrives at once finds it.
        lock(&self.responses).insert(id, responder);
        let sent = self.write_with(
            to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(command(id)),
            }),
            media,
        );
        if let Err(error) = sent {
            lock(&self.responses).remove(&id);
            return Err(format!(
                "the engine's connection refused the command: {error}"
            ));
        }
        // The reader marks the engine closed before it drops the responses it holds, so a responder
        // registered after that finds the mark here and no reader ever drops it.
        if matches!(
            *self.state.borrow(),
            EngineState::Stopped | EngineState::Failed(_)
        ) {
            lock(&self.responses).remove(&id);
            return Err("the engine ended before it responded".to_owned());
        }
        response
            .await
            .unwrap_or_else(|_| Err("the engine ended before it responded".to_owned()))
    }

    /// Sends a command for one request.
    fn command(&self, request: RequestId, kind: wire::command::Kind) {
        self.send(to_engine::Kind::Command(wire::Command {
            request: request.0,
            kind: Some(kind),
        }));
    }
}

/// The client of one engine process that serves requests.
pub struct EngineClient {
    shared: Arc<Shared>,
    reader: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// The daemon connection the engine's process lives under, which reports
    /// its exit; `None` for an engine whose process another connection
    /// supervises (an update's target), or once passed to a daemon's next image
    /// ([`Self::take_control`]).
    control: Mutex<Option<Connection>>,
    /// The launch number the engine's process is supervised under.
    engine: u64,
    /// The host the engine runs on, when this daemon's engine
    /// control started it.
    host: Option<String>,
    /// The engines on the other hosts, when the worker group has ranks on
    /// other hosts: one client per peer, which this client holds so that they
    /// end with it.
    peers: Vec<EngineClient>,
    /// The version of the engine interface the engine's request link agreed on, which the
    /// engine speaks on every link; `None` for a client made without a hello.
    interface: Option<u32>,
    /// The build the engine runs, as its hello stated it, when this daemon adopted it: an engine
    /// a daemon of another image started runs that image's build.
    build: Option<String>,
}

impl EngineClient {
    /// A client of the engine of epoch `epoch` that runs as `process`, read through `reader` and
    /// written through `writer`, two ends of one connection, over which the engine reported
    /// itself in `state` (ready or standing by) with `info`; frames `reader` already holds are
    /// filed first. `stats` receives the schedulers' statistics. The client keeps the control
    /// connection the process lives under, if it has one; the process ends with it.
    ///
    /// # Errors
    ///
    /// Fails when the reader thread cannot start.
    pub fn new(
        reader: Connection,
        writer: Connection,
        epoch: u64,
        info: EngineInfo,
        state: EngineState,
        stats: StatsSink,
        process: EngineProcess,
    ) -> anyhow::Result<Self> {
        let EngineProcess {
            engine,
            processes,
            control,
        } = process;
        let (state, _) = watch::channel(state);
        let shared = Arc::new(Shared {
            writer: Mutex::new(writer),
            requests: Mutex::default(),
            drained: tokio::sync::Notify::new(),
            state,
            next_id: AtomicU64::new(1),
            responses: Mutex::default(),
            epoch,
            info: Mutex::new(info),
            detached: std::sync::atomic::AtomicBool::new(false),
            ended: watch::channel(None).0,
        });
        let thread = {
            let shared = Arc::clone(&shared);
            std::thread::Builder::new()
                .name("engine-reader".into())
                .spawn(move || read_frames(reader, &shared, &stats, &processes, engine))?
        };
        Ok(Self {
            shared,
            reader: Mutex::new(Some(thread)),
            control: Mutex::new(control),
            engine,
            host: None,
            peers: Vec::new(),
            interface: None,
            build: None,
        })
    }

    /// The client of an engine that runs on `host`.
    #[must_use]
    pub(super) fn on_host(mut self, host: &str) -> Self {
        self.host = Some(host.to_owned());
        self
    }

    /// The client of an engine whose request link agreed on version `version` of the engine
    /// interface.
    #[must_use]
    pub(super) fn speaking(mut self, version: u32) -> Self {
        self.interface = Some(version);
        self
    }

    /// The version of the engine interface the engine speaks, when its hello was responded to here.
    pub fn interface(&self) -> Option<u32> {
        self.interface
    }

    /// The client of an engine whose hello stated that it runs build `build`.
    #[must_use]
    pub(super) fn built(mut self, build: &str) -> Self {
        self.build = Some(build.to_owned());
        self
    }

    /// The build the engine runs, when this daemon adopted it.
    pub fn build(&self) -> Option<&str> {
        self.build.as_deref()
    }

    /// The versions of the engine interface this engine and its peers speak: what a hot
    /// exec's next image must speak to go on with them.
    pub fn interfaces(&self) -> impl Iterator<Item = u32> + '_ {
        std::iter::once(self)
            .chain(&self.peers)
            .filter_map(|client| client.interface)
    }

    /// The scheduler node's client of a deployment whose other engines `peers` are: they end
    /// with it, and a promotion promotes them with it.
    #[must_use]
    pub(super) fn with_peers(mut self, peers: Vec<EngineClient>) -> Self {
        self.peers = peers;
        self
    }

    /// Every engine process as the updater commands it, the scheduler node's
    /// first: its host and its number. Empty for an engine whose host this client was not told.
    pub fn processes(&self) -> Vec<EpochProcess> {
        std::iter::once(self)
            .chain(&self.peers)
            .filter_map(|client| {
                Some(EpochProcess {
                    host: client.host.clone()?,
                    engine: client.engine,
                })
            })
            .collect()
    }

    /// The launch number the engine's process is supervised under.
    pub fn engine(&self) -> Option<u64> {
        Some(self.engine)
    }

    /// The epoch the engine executes.
    pub fn epoch(&self) -> u64 {
        self.shared.epoch
    }

    /// Summarizes what this engine serves for callers outside `daemon::engine`.
    pub fn capabilities(&self) -> EngineCapabilities {
        let info = lock(&self.shared.info);
        EngineCapabilities {
            limits: info.limits.clone(),
            schedulers: info.schedulers,
            max_segment_units: info.segments.iter().map(|group| group.units).max(),
        }
    }

    /// The page seeds of the page chains the engine computes, as it last stated them
    /// ([`EngineInfo::prefix_seeds`]).
    pub fn prefix_seeds(&self) -> Vec<[u8; 32]> {
        lock(&self.shared.info).prefix_seeds.clone()
    }

    /// The engine's state as of now.
    pub fn state(&self) -> EngineState {
        self.shared.state.borrow().clone()
    }

    /// Whether the engine is currently in [`EngineState::Serving`].
    pub fn is_serving(&self) -> bool {
        self.state() == EngineState::Serving
    }

    /// Whether the engine process is still connected and able to service protocol/control
    /// operations (including while parked/asleep or draining).
    pub fn is_alive(&self) -> bool {
        !matches!(self.state(), EngineState::Stopped | EngineState::Failed(_))
    }

    /// The engine's state, observed as it changes.
    pub fn states(&self) -> watch::Receiver<EngineState> {
        self.shared.state.subscribe()
    }

    /// Whether the engine's end is proven, observed as it changes: `None` while its link is read,
    /// then what the link's end established ([`Ended`]). A state of `Failed` or `Stopped` says
    /// only that the engine serves no more; this says whether it still computes.
    pub fn ends(&self) -> watch::Receiver<Option<Ended>> {
        self.shared.ended.subscribe()
    }

    /// Ends the engine and returns once its end is established: shuts its request link down, so
    /// its reader ends the link as for any other end ([`end_link`]), which stops the engine's
    /// process through the daemon's supervision unless the engine reported that it stopped. An
    /// engine whose link ended already is not stopped again; its established end returns.
    ///
    /// # Errors
    ///
    /// Fails, with why, when the engine's end is not proven: its process was not stopped, or this
    /// client let go of the link ([`Self::detach`]) and another connection supervises the engine.
    pub async fn terminate(&self) -> Ended {
        let mut ends = self.ends();
        if ends.borrow_and_update().is_none() {
            lock(&self.shared.writer).shutdown();
        }
        loop {
            if let Some(ended) = ends.borrow_and_update().clone() {
                return ended;
            }
            if ends.changed().await.is_err() {
                return Err("the engine's client closed before its end was established".to_owned());
            }
        }
    }

    /// Submits `request` under an identity of the client's choosing, which
    /// this connection's requests alone are numbered in, to the engine's
    /// scheduler `scheduler` (the one the leader's routing program chose; the
    /// engine's least loaded when `None` or when it has no such scheduler),
    /// and returns its events and the scheduler serving it; the scheduler is
    /// `None` when the request ended at submission, whose terminal event the
    /// stream holds: the engine ended it, or the connection refused its frame
    /// (a request longer than a message of the interface takes), which ends it
    /// at once as `Rejected` (`Invalid`) with the refusal.
    ///
    /// # Errors
    ///
    /// Fails when the engine serves no requests.
    pub async fn submit(
        &self,
        mut request: Request,
        scheduler: Option<u32>,
    ) -> Result<(EventStream, Option<u32>), SubmitError> {
        let id = RequestId(self.shared.next_id.fetch_add(1, Ordering::Relaxed));
        request.set_request_id(id);
        let (events, receiver) = mpsc::unbounded_channel();
        let (accepted, acceptance) = oneshot::channel();
        self.register(
            id,
            Pending {
                events,
                accepted: Some(accepted),
                scheduler: None,
            },
        )?;
        // The stream exists before the acceptance arrives, so that dropping
        // the submission while it waits cancels the request.
        let mut stream = EventStream {
            id,
            engine: None,
            events: receiver,
            shared: Arc::clone(&self.shared),
            consumed: 0,
            reported: 0,
            open: true,
        };
        match self.shared.submit(&request, scheduler) {
            Ok(()) => {}
            // The connection refused the frame whole and goes on: the engine never receives the
            // request, so nothing would ever accept or end it. It ends here, at its submission,
            // with the refusal, which also answers its acceptance with none.
            Err(error) if error.kind() == std::io::ErrorKind::InvalidInput => file(
                &self.shared,
                id,
                Event::Rejected {
                    kind: RejectionKind::Invalid,
                    message: format!("the engine's connection refused the request: {error}"),
                },
            ),
            // A failed connection is its reader's to report: it ends every request in flight,
            // this one included, as the link's end decides (`end_link`).
            Err(error) => {
                tracing::debug!(%error, "the engine's connection failed during a submission");
            }
        }
        // A closed connection drops the acceptance with the request, whose
        // stream then holds the connection's error event.
        let admission = match acceptance.await {
            Ok(admission) => admission,
            Err(_) => {
                // Nothing took the sender out of `Pending`, so no event of this
                // request ever arrived and no scheduler was named: the engine
                // forgot the request before admitting it. Named here because a
                // response otherwise cannot tell this from a request that was
                // admitted and then abandoned - both end the event stream.
                tracing::warn!(
                    request = id.0,
                    "an engine dropped a request before accepting it"
                );
                None
            }
        };
        stream.engine = admission.map(|(_, engine)| engine);
        Ok((stream, admission.map(|(scheduler, _)| scheduler)))
    }

    /// Takes the event stream of the request the engine knows as `engine`
    /// over from the connection that consumed it, going on after the
    /// `consumed` events that response took: the daemon's next image
    /// attaches to a request the engine kept running, which is neither
    /// cancelled nor submitted again. This connection gives the request an
    /// identity of its own, which the stream's events and commands carry.
    ///
    /// `acknowledgement` is where the previous consumer's stop-string
    /// acknowledgements stood, for a request whose tokens await the decoder
    /// ([`EventStream::acknowledgement`]): the stream counts its text tokens on
    /// from what that consumer received, and states what it acknowledged on
    /// this connection right after the takeover. The previous consumer's own
    /// last acknowledgement travels on its connection, which the engine reads
    /// in no order with this one, and one that arrives after the takeover
    /// names an identity the stream no longer carries; the engine keeps the
    /// highest count it is told, so stating it again is harmless.
    ///
    /// The local receiver is registered before the command is sent, so the
    /// engine's replay of the events after `consumed` reaches the returned
    /// stream even if it arrives first. The engine sends no acceptance for a
    /// takeover: the request is already admitted.
    ///
    /// # Errors
    ///
    /// Fails when the engine serves no requests.
    pub fn take_over(&self, engine: RequestId, consumed: u64) -> Result<EventStream, SubmitError> {
        let request = RequestId(self.shared.next_id.fetch_add(1, Ordering::Relaxed));
        let (events, receiver) = mpsc::unbounded_channel();
        self.register(
            request,
            Pending {
                events,
                accepted: None,
                scheduler: None,
            },
        )?;
        let stream = EventStream {
            id: request,
            engine: Some(engine),
            events: receiver,
            shared: Arc::clone(&self.shared),
            consumed,
            reported: consumed,
            open: true,
        };
        self.shared.command(
            request,
            wire::command::Kind::Takeover(wire::Takeover {
                events: consumed,
                engine_request: engine.0,
            }),
        );
        Ok(stream)
    }

    /// Files request `id` among the requests in flight, so the reader routes its frames to it,
    /// unless the engine takes no request: its link ended, or it stated that it failed or
    /// stopped.
    ///
    /// The check and the insertion hold the lock the reader's end takes to close the table and
    /// take its requests, so the reader answers every request this files, and none it refuses.
    ///
    /// # Errors
    ///
    /// Fails when the engine takes no request, with the reason.
    fn register(&self, id: RequestId, pending: Pending) -> Result<(), SubmitError> {
        let mut requests = lock(&self.shared.requests);
        if let Some(reason) = &requests.closed {
            return Err(SubmitError::Unavailable(reason.clone()));
        }
        match self.state() {
            EngineState::Failed(reason) => return Err(SubmitError::Unavailable(reason)),
            EngineState::Stopped => {
                return Err(SubmitError::Unavailable("its process ended".to_owned()));
            }
            EngineState::Starting
            | EngineState::Parked
            | EngineState::Serving
            | EngineState::Draining => {}
        }
        requests.pending.insert(id, pending);
        Ok(())
    }

    /// Waits until this parked engine, and every peer of its world, serves:
    /// its promotion travels on its process link, and it announces here that
    /// it took effect.
    ///
    /// # Errors
    ///
    /// Fails when an engine reports that it failed, as when its cache cannot
    /// hold the requests passed to it, or its connection closes first.
    pub async fn await_serving(&self) -> Result<(), SubmitError> {
        for peer in &self.peers {
            Box::pin(peer.await_serving()).await?;
        }
        let mut states = self.states();
        loop {
            match states.borrow_and_update().clone() {
                EngineState::Serving => return Ok(()),
                EngineState::Failed(reason) => return Err(SubmitError::Unavailable(reason)),
                EngineState::Stopped | EngineState::Draining => {
                    return Err(SubmitError::Unavailable(
                        "the engine ended before it served".to_owned(),
                    ));
                }
                EngineState::Starting | EngineState::Parked => {}
            }
            if states.changed().await.is_err() {
                return Err(SubmitError::Unavailable(
                    "the engine's client closed".to_owned(),
                ));
            }
        }
    }

    /// Waits for the engine's process to exit, as the daemon that started it reports on the
    /// control connection the process lives under, and returns its exit status; `None` for an
    /// engine whose process this client did not start. The daemon reports every exit of a
    /// process it supervises, so the wait ends with the report or with the connection's end.
    ///
    /// # Errors
    ///
    /// Fails when the control connection ends before the exit's report.
    pub fn await_exit(&self) -> anyhow::Result<Option<String>> {
        use proto::process::{Downstream, Event as ProcessEvent, downstream, event};

        let mut control = lock(&self.control);
        let Some(control) = control.as_mut() else {
            return Ok(None);
        };
        loop {
            let message: Downstream = control.recv_next()?;
            if let Some(downstream::Kind::Event(ProcessEvent {
                kind: Some(event::Kind::Exit(exit)),
            })) = message.kind
            {
                return Ok(Some(exit.status));
            }
        }
    }

    /// The requests in flight on each of the engine's schedulers, by its index: those the engine
    /// accepted and that have not ended.
    pub fn in_flight_by_scheduler(&self) -> Vec<u32> {
        let mut counts = vec![0_u32; lock(&self.shared.info).schedulers as usize];
        for pending in lock(&self.shared.requests).pending.values() {
            if let Some(count) = pending
                .scheduler
                .and_then(|scheduler| counts.get_mut(scheduler as usize))
            {
                *count = count.saturating_add(1);
            }
        }
        counts
    }

    /// The requests submitted to the engine that have not ended.
    pub fn in_flight(&self) -> usize {
        lock(&self.shared.requests).pending.len()
    }

    /// Resolves once no request submitted to the engine is in flight: at once when none is, else
    /// when the last one ends, by its terminal event or the engine's loss.
    pub async fn drained(&self) {
        loop {
            // Registered before the count is read, so an end between the two is not missed.
            let ended = self.shared.drained.notified();
            tokio::pin!(ended);
            ended.as_mut().enable();
            if self.in_flight() == 0 {
                return;
            }
            ended.await;
        }
    }

    /// Sends `command`, built with the identity its response matches, and awaits the response
    /// ([`Shared::ask`]).
    async fn ask(
        &self,
        command: impl FnOnce(u64) -> wire::engine_command::Kind,
    ) -> Result<Response, String> {
        self.shared.ask(command).await
    }

    /// Executes a command-response operation (`op`) on the engine and returns its reply.
    ///
    /// # Errors
    ///
    /// Fails with the engine's refusal reason, an unexpected response kind, a span decoding
    /// error, or when the engine ends before responding.
    pub async fn operate(&self, op: EngineOp) -> Result<EngineReply, String> {
        match op {
            EngineOp::PrepareExperts(order) => self.prepare_experts(order).await,
            EngineOp::StartExperts => self
                .ask(|id| wire::engine_command::Kind::StartExperts(wire::StartExperts { id }))
                .await
                .map(|_| EngineReply::Empty),
            EngineOp::AbortExperts => self
                .ask(|id| wire::engine_command::Kind::AbortExperts(wire::AbortExperts { id }))
                .await
                .map(|_| EngineReply::Empty),
            EngineOp::CommitExperts(order) => self.commit_experts(order).await,
            EngineOp::LoadAdapter { slot, path } => self.load_adapter(slot, path).await,
            EngineOp::UnloadAdapter { slot } => self.unload_adapter(slot).await,
            EngineOp::Tune(tuning) => self.tune(&tuning).await,
            EngineOp::MeasureRoom { recapture, graphs } => {
                self.measure_room(recapture, graphs.as_ref()).await
            }
            EngineOp::ReadSpans { since } => self.read_spans(since).await,
            EngineOp::ReadTargetLost => self.read_target_lost().await,
            EngineOp::ResizeCache(change) => self.resize_cache(change).await,
            EngineOp::ReserveStorage(devices) => self.reserve_storage(devices).await,
            EngineOp::LowerFractions { deployment, groups } => {
                self.lower_fractions(deployment, groups).await
            }
            EngineOp::HandleBytes {
                connection,
                input,
                models,
                capabilities,
                stats_json,
                slots,
                is_admin,
                api_key,
                max_request_body,
                max_request_head,
                trace,
                store,
                media,
            } => {
                let handle = wire::HandleBytes {
                    id: 0,
                    connection,
                    input,
                    models,
                    capabilities,
                    stats_json,
                    slots,
                    is_admin,
                    api_key,
                    max_request_body,
                    max_request_head,
                    trace,
                };
                self.handle_bytes(handle, store, media).await
            }
            EngineOp::FormatEvents { session, events } => self.format_events(session, events).await,
            EngineOp::Route {
                request,
                slots,
                waiter,
            } => self.route(request, slots, waiter).await,
            EngineOp::Notify {
                session,
                events_json,
            } => self.notify(session, events_json).await,
            EngineOp::FormatJob {
                session,
                jobs,
                media,
                failure,
            } => self.format_job(session, jobs, media, failure).await,
            EngineOp::Series(metrics) => self.series(metrics).await,
            EngineOp::TuneControllers {
                options,
                trial,
                now_ns,
                events,
            } => {
                self.tune_controllers_op(options, trial, now_ns, events)
                    .await
            }
        }
    }

    /// Hands `handle` (its `id` the command's own) to the engine's handler and returns what the
    /// handler made of the bytes, answering each `Fetch` the handler reports on the way with the
    /// next rows of its cursor over `store` ([`fetch_session`]).
    ///
    /// The handler of an admin request may fetch, and a handler that fetched waits in the engine
    /// until its fetch is answered: such an exchange runs to its end on a task of its own,
    /// whether or not the caller still waits for it, so the handler always resumes and the
    /// engine's handler thread is never left waiting.
    async fn handle_bytes(
        &self,
        handle: wire::HandleBytes,
        store: Option<Store>,
        media: Option<Arc<crate::media::Connector>>,
    ) -> Result<EngineReply, String> {
        // Every handler may fetch: the exchange runs to the handler's response on a task of its
        // own, so a caller that stops waiting never leaves the handler waiting for a fetch.
        let exchange = fetch_session(Arc::clone(&self.shared), handle, store, media);
        let response = tokio::spawn(exchange)
            .await
            .map_err(|error| format!("the request's exchange with its handler ended: {error}"))??;
        match response {
            Some(wire::operated::Reports::HandledBytes(handled)) => Ok(EngineReply::HandledBytes {
                need_more: handled.need_more,
                need_bytes: usize::try_from(handled.need_bytes).unwrap_or(usize::MAX),
                consumed: usize::try_from(handled.consumed).unwrap_or(0),
                response: handled.response,
                close_after: handled.close_after,
                compute: handled.compute,
                subscription: handled.subscription,
                job: handled.job.map(Box::new),
            }),
            other => Err(unexpected("handle_bytes", other)),
        }
    }

    async fn route(
        &self,
        request: Vec<u8>,
        slots: Vec<wire::ReplicaSlot>,
        waiter: u64,
    ) -> Result<EngineReply, String> {
        match self
            .ask(move |id| {
                wire::engine_command::Kind::Route(wire::Route {
                    id,
                    request,
                    slots,
                    waiter,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::Routed(routed)) => Ok(EngineReply::Routed {
                prefill: routed.prefill_slot,
                decode: routed.decode_slot,
            }),
            other => Err(unexpected("route", other)),
        }
    }

    async fn format_events(
        &self,
        session: Vec<u8>,
        events: Vec<wire::TimedEvent>,
    ) -> Result<EngineReply, String> {
        match self
            .ask(move |id| {
                wire::engine_command::Kind::FormatEvents(wire::FormatEvents {
                    id,
                    session,
                    events,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::FormattedEvents(formatted)) => {
                let samples = formatted
                    .samples
                    .into_iter()
                    .map(|sample| proto::report::Sample {
                        kind: sample.kind,
                        name: sample.name,
                        labels: sample.labels.into_iter().collect(),
                        value: sample.value,
                    })
                    .collect();
                Ok(EngineReply::FormattedEvents {
                    session: formatted.session,
                    response: formatted.response,
                    finished: formatted.finished,
                    failed: formatted.failed,
                    samples,
                })
            }
            other => Err(unexpected("format_events", other)),
        }
    }

    async fn notify(&self, session: Vec<u8>, events_json: Vec<u8>) -> Result<EngineReply, String> {
        match self
            .ask(move |id| {
                wire::engine_command::Kind::Notify(wire::Notify {
                    id,
                    session,
                    events_json,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::FormattedEvents(formatted)) => {
                Ok(EngineReply::FormattedEvents {
                    session: formatted.session,
                    response: formatted.response,
                    finished: formatted.finished,
                    failed: formatted.failed,
                    samples: Vec::new(),
                })
            }
            other => Err(unexpected("notify", other)),
        }
    }

    async fn format_job(
        &self,
        session: Vec<u8>,
        jobs: Vec<wire::JobRecord>,
        media: Option<wire::JobMedia>,
        failure: Option<wire::JobFailure>,
    ) -> Result<EngineReply, String> {
        if self.interface.is_some_and(|version| version < proto::JOBS) {
            return Err("the engine's interface formats no job records".to_owned());
        }
        match self
            .ask(move |id| {
                wire::engine_command::Kind::FormatJob(wire::FormatJob {
                    id,
                    session,
                    jobs,
                    media,
                    failure,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::FormattedEvents(formatted)) => {
                Ok(EngineReply::FormattedEvents {
                    session: formatted.session,
                    response: formatted.response,
                    finished: formatted.finished,
                    failed: formatted.failed,
                    samples: Vec::new(),
                })
            }
            other => Err(unexpected("format_job", other)),
        }
    }

    async fn prepare_experts(
        &self,
        order: std::collections::HashMap<String, wire::ExpertOrder>,
    ) -> Result<EngineReply, String> {
        match self
            .ask(|id| {
                wire::engine_command::Kind::PrepareExperts(wire::PrepareExperts { id, order })
            })
            .await?
        {
            Some(wire::operated::Reports::ExpertAllocations(allocations)) => {
                Ok(EngineReply::ExpertAllocations(allocations.ranks))
            }
            other => Err(unexpected("prepare_experts", other)),
        }
    }

    async fn load_adapter(&self, slot: u32, path: String) -> Result<EngineReply, String> {
        match self
            .ask(|id| wire::engine_command::Kind::LoadAdapter(wire::LoadAdapter { id, slot, path }))
            .await?
        {
            Some(wire::operated::Reports::AdapterReports(reports)) => {
                Ok(EngineReply::AdapterReports(reports.ranks))
            }
            other => Err(unexpected("load_adapter", other)),
        }
    }

    async fn unload_adapter(&self, slot: u32) -> Result<EngineReply, String> {
        match self
            .ask(|id| wire::engine_command::Kind::UnloadAdapter(wire::UnloadAdapter { id, slot }))
            .await?
        {
            Some(wire::operated::Reports::AdapterReports(reports)) => {
                Ok(EngineReply::AdapterReports(reports.ranks))
            }
            other => Err(unexpected("unload_adapter", other)),
        }
    }

    async fn series(&self, metrics: Vec<wire::SeriesMetric>) -> Result<EngineReply, String> {
        match self
            .ask(|id| wire::engine_command::Kind::Series(wire::Series { id, metrics }))
            .await?
        {
            None => Ok(EngineReply::Empty),
            other => Err(unexpected("series", other)),
        }
    }

    async fn tune(&self, tuning: &proto::config::Tuning) -> Result<EngineReply, String> {
        match self
            .ask(|id| wire::engine_command::Kind::Tune(tuning.command(id)))
            .await?
        {
            None => Ok(EngineReply::Empty),
            other => Err(unexpected("tune", other)),
        }
    }

    /// Has the engine replace the serving generation's packages with `taken`'s at its next step
    /// boundary when their modules differ in host code alone, or report that a module's device
    /// slice or the device probes differ (`swapped = false`), a generation's change; as the
    /// updater's `program` asks of this engine. An engine takes a program only for one the
    /// updater asked for: the effect is handed back with the engine's reply, or with why none
    /// came within `bound`, and its end is made by consuming it.
    ///
    /// A program the updater did not ask for cannot be sent:
    ///
    /// ```compile_fail,E0061
    /// use daemon::engine::client::{EngineClient, Program};
    ///
    /// async fn swap(client: &EngineClient, taken: Program) {
    ///     let _ = client.take_program(taken, std::time::Duration::from_secs(1)).await;
    /// }
    /// ```
    ///
    /// Nor is there an operation of the daemon's own that carries one:
    ///
    /// ```compile_fail,E0599
    /// use daemon::engine::client::{EngineOp, Program};
    ///
    /// fn swap(taken: Program) -> EngineOp {
    ///     EngineOp::ApplyProgram(taken)
    /// }
    /// ```
    pub async fn take_program(
        &self,
        program: evoserve_core::updater::Program,
        taken: Program,
        bound: std::time::Duration,
    ) -> (evoserve_core::updater::Program, Result<EngineReply, String>) {
        let reply = match tokio::time::timeout(bound, self.apply_program(taken)).await {
            Ok(reply) => reply,
            Err(_) => Err(format!(
                "the engine did not answer within {}s",
                bound.as_secs()
            )),
        };
        (program, reply)
    }

    async fn apply_program(&self, program: Program) -> Result<EngineReply, String> {
        let Program {
            builtins,
            package,
            built,
        } = program;
        let (built_builtins, built) = match built {
            Some((builtins, package)) => (Some(builtins), package),
            None => (None, None),
        };
        let (directory, digest, kernels) = match package {
            Some(package) => {
                let kernels = package.wire_kernels();
                (Some(package.directory), package.digest, kernels)
            }
            None => (None, String::new(), Vec::new()),
        };
        let builtins_kernels = builtins.wire_kernels();
        match self
            .ask(move |id| {
                wire::engine_command::Kind::ApplyProgram(wire::ApplyProgram {
                    id,
                    directory,
                    digest,
                    kernels,
                    builtins: builtins.directory,
                    builtins_digest: builtins.digest,
                    builtins_kernels,
                    built_builtins,
                    built,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::ProgramApplied(applied)) => {
                Ok(EngineReply::ProgramApplied {
                    swapped: applied.swapped,
                    built: (applied.builtins.unwrap_or_default(), applied.package),
                })
            }
            other => Err(unexpected("apply_program", other)),
        }
    }

    async fn tune_controllers_op(
        &self,
        options: Vec<u8>,
        trial: Option<Vec<u8>>,
        now_ns: u64,
        events: Vec<wire::ControllerEvent>,
    ) -> Result<EngineReply, String> {
        let events = if self
            .interface()
            .is_some_and(|version| version < proto::CONTROLLER_EVENTS)
        {
            Vec::new()
        } else {
            events
        };
        match self
            .ask(move |id| {
                wire::engine_command::Kind::TuneControllers(wire::TuneControllers {
                    id,
                    options,
                    trial,
                    now_ns,
                    events,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::ControllerDecision(decision)) => {
                // An engine of a version before `CONTROLLER_ANSWERS` names the first controller
                // that returned options, and no other answer.
                if self
                    .interface()
                    .is_some_and(|version| version < proto::CONTROLLER_ANSWERS)
                {
                    let answers = (!decision.controller.is_empty())
                        .then_some((decision.controller, decision.proposed))
                        .into_iter()
                        .collect();
                    return Ok(EngineReply::ControllerDecision {
                        answers,
                        next_ns: None,
                    });
                }
                Ok(EngineReply::ControllerDecision {
                    answers: decision
                        .answers
                        .into_iter()
                        .map(|answer| (answer.controller, answer.proposed))
                        .collect(),
                    next_ns: decision.next_ns,
                })
            }
            other => Err(unexpected("tune_controllers", other)),
        }
    }

    async fn measure_room(
        &self,
        recapture: bool,
        graphs: Option<&proto::config::GraphOptions>,
    ) -> Result<EngineReply, String> {
        let graphs = graphs.map(wire::GraphOptions::from);
        match self
            .ask(move |id| {
                wire::engine_command::Kind::MeasureRoom(wire::MeasureRoom {
                    id,
                    recapture,
                    graphs,
                })
            })
            .await?
        {
            Some(wire::operated::Reports::Rooms(rooms)) => Ok(EngineReply::Rooms(rooms.devices)),
            other => Err(unexpected("measure_room", other)),
        }
    }

    /// What the engine's controllers state of a target lost once an epoch update's switch began:
    /// `Rollback` from an engine of a version before `TARGET_LOST`, which is not asked.
    async fn read_target_lost(&self) -> Result<EngineReply, String> {
        if self
            .interface()
            .is_some_and(|version| version < proto::TARGET_LOST)
        {
            return Ok(EngineReply::TargetLostStated(wire::TargetLost::Rollback));
        }
        match self
            .ask(|id| wire::engine_command::Kind::ReadTargetLost(wire::ReadTargetLost { id }))
            .await?
        {
            Some(wire::operated::Reports::TargetLostStated(stated)) => {
                Ok(EngineReply::TargetLostStated(stated.target_lost()))
            }
            other => Err(unexpected("read_target_lost", other)),
        }
    }

    async fn read_spans(&self, since: u64) -> Result<EngineReply, String> {
        let mut read = Vec::new();
        let mut start = since;
        loop {
            let page = match self
                .ask(|id| {
                    wire::engine_command::Kind::ReadSpans(wire::ReadSpans { id, since: start })
                })
                .await?
            {
                Some(wire::operated::Reports::Spans(page)) => page,
                other => return Err(unexpected("read_spans", other)),
            };
            let spans: Vec<service::span::Span> =
                service::msgpack::decode(&page.spans).map_err(|error| {
                    format!("a page of the engine's spans does not decode: {error}")
                })?;
            read.extend(spans);
            match page.next {
                Some(next) => start = next,
                None => {
                    return Ok(EngineReply::Spans {
                        epoch: page.epoch,
                        spans: read,
                    });
                }
            }
        }
    }

    async fn commit_experts(
        &self,
        order: std::collections::HashMap<String, wire::ExpertOrder>,
    ) -> Result<EngineReply, String> {
        match self
            .ask(|id| wire::engine_command::Kind::CommitExperts(wire::CommitExperts { id, order }))
            .await?
        {
            Some(wire::operated::Reports::WeightReports(reports)) => {
                Ok(EngineReply::WeightReports(reports.ranks))
            }
            other => Err(unexpected("commit_experts", other)),
        }
    }

    async fn resize_cache(&self, change: wire::CacheChange) -> Result<EngineReply, String> {
        self.ask(|id| {
            wire::engine_command::Kind::ResizeCache(wire::ResizeCache {
                id,
                change: change as i32,
                ..wire::ResizeCache::default()
            })
        })
        .await
        .map(|_| EngineReply::Empty)
    }

    /// Has the engine give back the tail of its KV cache until the quota of each GPU of
    /// `devices` holds the bytes stated for it.
    async fn reserve_storage(
        &self,
        devices: std::collections::BTreeMap<storage::manifest::Gpu, u64>,
    ) -> Result<EngineReply, String> {
        let device_bytes = devices
            .into_iter()
            .map(|(gpu, bytes)| wire::DeviceBytes {
                gpu: gpu.to_vec(),
                bytes,
            })
            .collect();
        self.ask(|id| {
            wire::engine_command::Kind::ResizeCache(wire::ResizeCache {
                id,
                change: wire::CacheChange::MakeRoom as i32,
                device_bytes,
                ..wire::ResizeCache::default()
            })
        })
        .await
        .map(|_| EngineReply::Empty)
    }

    async fn lower_fractions(
        &self,
        deployment: f64,
        groups: std::collections::BTreeMap<String, f64>,
    ) -> Result<EngineReply, String> {
        self.ask(move |id| {
            wire::engine_command::Kind::ResizeCache(wire::ResizeCache {
                id,
                change: wire::CacheChange::Fraction as i32,
                deployment_fraction: deployment,
                group_fractions: groups.into_iter().collect(),
                ..wire::ResizeCache::default()
            })
        })
        .await
        .map(|_| EngineReply::Empty)
    }

    /// Commands the engine to revoke every cached prefix page; requests in
    /// flight keep their pages.
    pub fn flush_cache(&self) {
        self.shared
            .send(to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::FlushCache(wire::FlushCache {})),
            }));
    }

    /// Commands the engine to dial the request socket `requests` again, which it then serves as
    /// well: the socket an exec of the daemon keeps listening for its next image.
    ///
    /// The next image has no front on this engine until the dial arrives, so whether the engine
    /// was told is the difference between an exec whose engines go on and one whose engines are
    /// never adopted. Everywhere else a refused frame is the reader's to report, and at an exec
    /// the reader may already be gone — so the write states its own result, at the level an
    /// exec's failure deserves.
    pub fn attach(&self, requests: &str) {
        self.attach_to(requests, None);
    }

    /// Asks this engine (and any peer engines of its multi-host world) to attach to `requests`,
    /// and when `process` is `Some`, also re-attach its process link to the new leader's process
    /// socket before attaching its request front.
    pub fn attach_to(&self, requests: &str, process: Option<&str>) {
        let command = to_engine::Kind::Engine(wire::EngineCommand {
            kind: Some(wire::engine_command::Kind::Attach(wire::Attach {
                requests: requests.to_owned(),
                process: process.unwrap_or_default().to_owned(),
            })),
        });
        match self.shared.write(command) {
            Ok(()) => tracing::info!(
                engine = self.engine,
                daemon = requests,
                process = process.unwrap_or(""),
                "asked the engine to dial the attaching daemon"
            ),
            Err(error) => tracing::warn!(
                engine = self.engine,
                daemon = requests,
                %error,
                "the engine was not asked to dial the attaching daemon: the request \
                 connection refused the command, so the successor waits for a front that will \
                 not come"
            ),
        }
        for peer in &self.peers {
            peer.attach_to(requests, process);
        }
    }

    /// The daemon connection the engine's process lives under, for the daemon's next image to
    /// keep across an exec; this client reports no exit afterwards.
    pub fn take_control(&self) -> Option<Connection> {
        lock(&self.control).take()
    }

    /// Drops control ownership of this engine and all its multi-host peers without terminating
    /// them, then closes their request links (used after a planned leader handover).
    pub fn detach_world(&self) {
        let _ = lock(&self.control).take();
        for peer in &self.peers {
            peer.detach_world();
        }
        self.detach();
    }

    /// Gives back the connection [`Self::take_control`] took for an exec that did not replace
    /// the daemon: the engine's process lives under it again.
    pub fn restore_control(&self, control: Connection) {
        *lock(&self.control) = Some(control);
    }

    /// Closes the connection without shutting the engine down, as a client of an engine whose
    /// process another connection supervises does when it is dropped. Waits until the reader
    /// ended.
    pub fn detach(&self) {
        self.shared.detached.store(true, Ordering::Release);
        lock(&self.shared.writer).shutdown();
        let reader = lock(&self.reader).take();
        if let Some(reader) = reader
            && reader.join().is_err()
        {
            tracing::warn!("the engine's reader panicked");
        }
    }

    /// Commands the engine to shut down, finishing every request in flight
    /// as aborted, and waits until its connection closes.
    pub fn shutdown(&self) {
        if self.shared.detached.load(Ordering::Acquire) {
            return;
        }
        self.shared
            .send(to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::Shutdown(wire::Shutdown {})),
            }));
        let reader = lock(&self.reader).take();
        if let Some(reader) = reader
            && reader.join().is_err()
        {
            tracing::warn!("the engine's reader panicked");
        }
    }
}

impl Drop for EngineClient {
    fn drop(&mut self) {
        // A front of a handoff or a borrowed front owns only its requests. Closing
        // it must not terminate the engine another daemon controls.
        if lock(&self.control).is_some() {
            self.shutdown();
        } else {
            self.detach();
        }
    }
}

/// Why a response to `command` that carries `reports` of another kind is refused: the engine
/// responded another command under its identity.
/// Hands `handle` to the engine's handler and answers each ask the handler reports on the way,
/// until the handler responds otherwise, and returns that response:
///
/// - a `Fetch` with the next rows of its cursor over `store` (declared at its first fetch), a
///   batch of at most `proto::FETCH_MAX_BYTES`. A fetch of a table the request's listener does
///   not admit ([`readable`]), and each fetch without a store, is answered with why it reads
///   nothing. A batch is read on a blocking thread: a cursor takes the store's lock for each
///   series it reads, and writes as many rows as the batch holds.
/// - a `FetchMedia` with the media its URLs name, which `media` resolves under the deployment's
///   `media_config` ([`crate::media`]) and which ride the `MediaFetched` frame, or with the
///   refusal of the first URL it could not resolve.
///
/// # Errors
///
/// As [`Shared::ask`], and when a blocking read could not run.
async fn fetch_session(
    shared: Arc<Shared>,
    handle: wire::HandleBytes,
    store: Option<Store>,
    media: Option<Arc<crate::media::Connector>>,
) -> Result<Response, String> {
    use wire::operated::Reports;

    // The command whose response the handler's next ask is: the `HandleBytes`, then each answer.
    let mut correlation_id = 0;
    let admin = handle.is_admin;
    let mut response = shared
        .ask(|id| {
            correlation_id = id;
            wire::engine_command::Kind::HandleBytes(wire::HandleBytes { id, ..handle })
        })
        .await?;
    // The handler's cursors, by the numbers it gave them; they end with the exchange.
    let mut cursors: HashMap<u32, Cursor> = HashMap::new();
    loop {
        let answered = correlation_id;
        response = match response {
            Some(Reports::Fetch(fetch)) => {
                let (rows, error) = rows(&store, &mut cursors, &fetch, admin).await?;
                shared
                    .ask(|id| {
                        correlation_id = id;
                        wire::engine_command::Kind::FetchResponse(wire::FetchResponse {
                            id,
                            correlation_id: answered,
                            rows,
                            error,
                        })
                    })
                    .await?
            }
            Some(Reports::FetchMedia(fetch)) => {
                let resolved = match &media {
                    Some(media) => media.resolve(&fetch.urls, fetch.inline_bytes).await,
                    None => Err(crate::media::Refusal {
                        position: 0,
                        message: "this daemon resolves no media by URL".to_owned(),
                    }),
                };
                let (fetched, error, refused) = match resolved {
                    Ok(fetched) => (fetched, String::new(), 0),
                    Err(refusal) => (
                        Vec::new(),
                        refusal.message,
                        u32::try_from(refusal.position).unwrap_or(u32::MAX),
                    ),
                };
                shared
                    .ask_with(
                        |id| {
                            correlation_id = id;
                            wire::engine_command::Kind::MediaFetched(wire::MediaFetched {
                                id,
                                correlation_id: answered,
                                error,
                                refused,
                            })
                        },
                        &fetched,
                    )
                    .await?
            }
            other => return Ok(other),
        };
    }
}

/// The next rows of the cursor `fetch` reads, declared over `store` at its first fetch, and why
/// none could be read when none could.
///
/// # Errors
///
/// When the blocking read could not run.
async fn rows(
    store: &Option<Store>,
    cursors: &mut HashMap<u32, Cursor>,
    fetch: &wire::Fetch,
    admin: bool,
) -> Result<(Vec<u8>, String), String> {
    let declared = match (store, cursors.remove(&fetch.cursor)) {
        (_, Some(cursor)) => Ok(cursor),
        _ if !readable(&fetch.table, admin) => Err(format!(
            "a request on this listener reads no table `{}`",
            fetch.table
        )),
        (Some(store), None) => store.cursor(&fetch.table, &fetch.names).await,
        (None, None) => Err("this request reads no observation store".to_owned()),
    };
    Ok(match declared {
        Ok(mut cursor) => {
            // Keep each `FetchResponse` bounded to 1 MiB so bulk `/admin/query` transfers do not
            // monopolize the shared front socket or block live `Submit` / `FormatEvents` frames.
            const FETCH_STREAM_BYTES: usize = 1 << 20;
            let (cursor, rows) = tokio::task::spawn_blocking(move || {
                let rows = cursor.fetch(
                    FETCH_STREAM_BYTES.min(proto::FETCH_MAX_BYTES),
                    proto::FETCH_MAX_ROWS,
                );
                (cursor, rows)
            })
            .await
            .map_err(|error| format!("a read of the observation store failed: {error}"))?;
            cursors.insert(fetch.cursor, cursor);
            (rows, String::new())
        }
        Err(error) => (Vec::new(), error),
    })
}

/// Whether a request's handler reads `table` of the observation store: the series the deployment
/// exports at `/metrics` (`metrics`) on every listener, and every table on the admin socket
/// (`admin`), which only the deployment's operator reaches.
fn readable(table: &str, admin: bool) -> bool {
    admin || table == "metrics"
}

fn unexpected(command: &str, reports: Response) -> String {
    format!("the engine responded {command} with {reports:?}")
}

/// Files the engine's frames until its request link ends, then ends what the link carried
/// ([`end_link`]): `processes` stops the engine's process `engine` when the link ended without
/// the engine's report that it stopped.
///
/// The read blocks: it ends with the link, when the engine closes it, when it breaks the request
/// interface, or when the client shuts its socket down ([`EngineClient::detach`]).
fn read_frames(
    mut reader: Connection,
    shared: &Shared,
    stats: &StatsSink,
    processes: &ProcessSocket,
    engine: u64,
) {
    let mut artifact_transfer: Option<MediaReceiver> = None;
    // The leading parts of each response that arrives in parts, by the command it answers.
    let mut response_parts: HashMap<u64, Vec<u8>> = HashMap::new();
    let ended = loop {
        let (message, descriptors) = match reader.recv_next_with::<wire::FromEngine>() {
            Ok(received) => received,
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                break "the engine's request link closed".to_owned();
            }
            Err(error) => break format!("the engine's request link failed: {error}"),
        };
        if let Err(refused) = handle_frame(
            message.kind,
            descriptors,
            &mut artifact_transfer,
            &mut response_parts,
            shared,
            stats,
        ) {
            break format!("the engine broke the request interface: {refused}");
        }
    };
    // The link is read no more, whatever ended it: shut both of its directions, so an engine
    // that still runs reads its front closed and its writes fail rather than wait on a link
    // nobody reads, and a write of this client's that waits on a full socket returns.
    reader.shutdown();
    end_link(shared, &ended, processes, engine);
    stats(Stats::Ended);
}

/// Processes one frame from the engine.
///
/// # Errors
///
/// Fails, with what the frame broke, when the frame breaks the request interface: the link then
/// ends, and the engine with it.
fn handle_frame(
    kind: Option<from_engine::Kind>,
    descriptors: Vec<std::os::fd::OwnedFd>,
    artifact_transfer: &mut Option<MediaReceiver>,
    response_parts: &mut HashMap<u64, Vec<u8>>,
    shared: &Shared,
    stats: &StatsSink,
) -> Result<(), String> {
    match kind {
        Some(from_engine::Kind::ResponsePart(part)) => {
            response_parts
                .entry(part.id)
                .or_default()
                .extend_from_slice(&part.data);
            Ok(())
        }
        Some(from_engine::Kind::ArtifactPart(part)) => {
            append_artifact_part(artifact_transfer, &part)
        }
        Some(from_engine::Kind::Event(event)) => {
            file_event_frame(shared, event, descriptors, artifact_transfer)
        }
        Some(from_engine::Kind::Accepted(accepted)) => {
            file_accepted(shared, accepted);
            Ok(())
        }
        Some(from_engine::Kind::Metrics(metrics)) => {
            stats(Stats::Memory(metrics.memory));
            stats(Stats::Weights(metrics.weights));
            if metrics.schedule_refusals > 0 {
                stats(Stats::RoutingRefusals(metrics.schedule_refusals));
            }
            Ok(())
        }
        Some(from_engine::Kind::Stats(report)) => {
            forward_scheduler_stats(shared, stats, report);
            Ok(())
        }
        Some(from_engine::Kind::State(state)) => apply_announced_state(shared, state),
        Some(from_engine::Kind::Operated(mut operated)) => {
            // A response that arrived in parts is its parts, then the rest the `Operated` holds.
            if let Some(mut response) = response_parts.remove(&operated.id)
                && let Some(wire::operated::Reports::HandledBytes(handled)) = &mut operated.reports
            {
                response.append(&mut handled.response);
                handled.response = response;
            }
            deliver_operated(shared, operated);
            Ok(())
        }
        None => Ok(()),
    }
}

/// Appends one chunk of a remote artifact transfer.
///
/// # Errors
///
/// Fails when the chunk cannot be received.
fn append_artifact_part(
    artifact_transfer: &mut Option<MediaReceiver>,
    part: &wire::MediaPart,
) -> Result<(), String> {
    let received = (|| -> std::io::Result<()> {
        let transfer = match artifact_transfer.as_mut() {
            Some(transfer) => transfer,
            None => artifact_transfer.insert(MediaReceiver::new(part.size)?),
        };
        transfer.append(part.size, &part.data)
    })();
    received.map_err(|error| format!("receiving an artifact failed: {error}"))
}

/// Resolves any local or remote artifact media attached to `event` and files it.
///
/// # Errors
///
/// Fails when the parts of a remote artifact do not make it, or are not followed by its event.
fn file_event_frame(
    shared: &Shared,
    event: wire::Event,
    mut descriptors: Vec<std::os::fd::OwnedFd>,
    artifact_transfer: &mut Option<MediaReceiver>,
) -> Result<(), String> {
    let media = match (&event.kind, artifact_transfer.take()) {
        (Some(wire::event::Kind::Artifact(artifact)), Some(transfer)) => {
            match transfer.finish(artifact.bytes) {
                Ok(media) => Some(Arc::new(media) as Arc<dyn proto::request::ArtifactMedia>),
                Err(error) => return Err(format!("receiving an artifact failed: {error}")),
            }
        }
        (Some(wire::event::Kind::Artifact(artifact)), None) => descriptors
            .pop()
            .and_then(|descriptor| {
                MappedMedia::map(descriptor, artifact.bytes)
                    .inspect_err(|error| {
                        tracing::error!(%error, "an artifact does not map");
                    })
                    .ok()
            })
            .map(|media| Arc::new(media) as Arc<dyn proto::request::ArtifactMedia>),
        (_, Some(_)) => return Err("artifact parts were not followed by their event".to_owned()),
        (_, None) => None,
    };
    match Event::from_wire(event, media) {
        Ok((id, event)) => file(shared, id, event),
        Err(error) => tracing::error!(%error, "the engine sent an unreadable event"),
    }
    Ok(())
}

/// Records the engine's acceptance of a submitted request.
fn file_accepted(shared: &Shared, accepted: wire::Accepted) {
    let mut requests = lock(&shared.requests);
    if let Some(pending) = requests.pending.get_mut(&RequestId(accepted.request)) {
        pending.scheduler = Some(accepted.scheduler);
        if let Some(responder) = pending.accepted.take() {
            let engine = RequestId(accepted.engine_request);
            let _ = responder.send(Some((accepted.scheduler, engine)));
        }
    }
}

/// Forwards a scheduler's interval statistics snapshot to `stats`.
fn forward_scheduler_stats(shared: &Shared, stats: &StatsSink, report: wire::Stats) {
    match report.snapshot {
        Some(snapshot) => stats(Stats::Scheduler {
            epoch: shared.epoch,
            scheduler: report.scheduler,
            stats: Box::new(SchedulerStats::from(snapshot)),
        }),
        None => tracing::warn!(
            scheduler = report.scheduler,
            "the engine sent statistics without a snapshot"
        ),
    }
}

/// Applies an engine lifecycle announcement, and what it serves when the announcement describes
/// it: the engine states its page seeds again whenever a generation's switch or rollback changes
/// the numerics its pages are keyed by, so the recorded seeds follow the generation it serves.
/// The engine states no cache segments after its start, so the ones it started with are kept.
///
/// # Errors
///
/// Fails on a state value the request interface does not define, and on a description that
/// leaves out what the interface requires.
fn apply_announced_state(shared: &Shared, state: wire::State) -> Result<(), String> {
    if let Some(info) = state.info.clone() {
        let mut stated = EngineInfo::try_from(info)
            .map_err(|error| format!("the engine stated what it serves wrongly: {error}"))?;
        let mut recorded = lock(&shared.info);
        if stated.segments.is_empty() {
            stated.segments = std::mem::take(&mut recorded.segments);
        }
        *recorded = stated;
    }
    let announced = match wire::EngineState::try_from(state.state) {
        Ok(wire::EngineState::Starting) => EngineState::Starting,
        Ok(wire::EngineState::Parked) => EngineState::Parked,
        Ok(wire::EngineState::Serving) => EngineState::Serving,
        Ok(wire::EngineState::Draining) => EngineState::Draining,
        Ok(wire::EngineState::Stopped) => EngineState::Stopped,
        Ok(wire::EngineState::Failed) => {
            tracing::error!(error = %state.error, "the engine failed");
            EngineState::Failed(state.error)
        }
        Ok(wire::EngineState::Unspecified) | Err(_) => {
            return Err(format!(
                "the engine announced the state {}, which the request interface does not define",
                state.state
            ));
        }
    };
    shared.state.send_if_modified(|current| {
        let changes = *current != announced;
        if changes {
            *current = announced;
        }
        changes
    });
    Ok(())
}

/// Completes the waiter for a command-response operation.
fn deliver_operated(shared: &Shared, operated: wire::Operated) {
    // When the reader takes a program's reply, which the updater's `program` phase then ends
    // with: the engine logs when it left (`replied`).
    if matches!(
        operated.reports,
        Some(wire::operated::Reports::ProgramApplied(_))
    ) {
        service::logging::phase("delivered", std::time::Instant::now());
    }
    if let Some(responder) = lock(&shared.responses).remove(&operated.id) {
        let _ = responder.send(if operated.error.is_empty() {
            Ok(operated.reports)
        } else {
            Err(operated.error)
        });
    }
}

/// Ends what the engine's request link carried once the link ended for the reason `ended`.
///
/// A link's end says only that the link went: an engine whose link closed, failed or broke the
/// request interface may still run and compute its requests. Two facts prove that it computes
/// nothing more: its own report that it stopped, stated before its link closed, and the end of
/// its process, which the daemon's supervision reports as it responds to the stop this asks for
/// through `processes` ([`ProcessSocket::stop`]). Only on one of them do the requests still in
/// flight migrate, as lost (`MigrationCause::Loss`); a stop that fails leaves the end unproven,
/// and each request ends with an error instead, answered once and computed nowhere else. A
/// client that let go of the link itself ([`EngineClient::detach`]) leaves the engine running
/// under the connection that supervises it, and its requests end with an error too.
///
/// The engine's state reads its end before the stop, so the hold sends the engine nothing more
/// and whoever watches it begins to replace it meanwhile; the requests stay in flight until
/// they are answered, so [`EngineClient::drained`] waits for their answer.
fn end_link(shared: &Shared, ended: &str, processes: &ProcessSocket, engine: u64) {
    let reported = *shared.state.borrow() == EngineState::Stopped;
    let detached = shared.detached.load(Ordering::Acquire);
    if !reported {
        let state = if detached {
            EngineState::Stopped
        } else {
            EngineState::Failed(ended.to_owned())
        };
        shared.state.send_if_modified(|current| {
            // An engine that stated its failure keeps the reason it stated.
            if matches!(current, EngineState::Failed(_)) {
                return false;
            }
            *current = state;
            true
        });
    }

    // The table closes under the lock every registration takes: a request registered before
    // this is answered below, and a later one is refused. A submission still awaiting its
    // acceptance has it answered at once, with none.
    {
        let mut requests = lock(&shared.requests);
        requests.closed = Some(ended.to_owned());
        for pending in requests.pending.values_mut() {
            if let Some(responder) = pending.accepted.take() {
                let _ = responder.send(None);
            }
        }
    }
    // The state reads the end already, so a command registering its responder after this
    // finds it there ([`EngineClient::ask`]).
    lock(&shared.responses).clear();

    let gone = if reported {
        Ok(())
    } else if detached {
        Err(
            "this daemon let go of the engine's link, and the engine runs on under the connection \
             that supervises it"
                .to_owned(),
        )
    } else {
        stop_process(processes, engine, ended)
    };

    let pending: Vec<Pending> = lock(&shared.requests)
        .pending
        .drain()
        .map(|(_, pending)| pending)
        .collect();
    shared.drained.notify_waiters();
    for request in pending {
        let event = match &gone {
            Ok(()) => Event::Migratable {
                cause: proto::request::MigrationCause::Loss,
                denoised_steps: 0,
                stored_layout: Vec::new(),
                lend: None,
            },
            Err(unproven) => Event::Error {
                message: format!(
                    "the request's engine faulted and its end is not proven, so the request does \
                     not migrate: {unproven}"
                ),
            },
        };
        let _ = request.events.send(event);
    }
    shared.ended.send_replace(Some(gone));
}

/// Stops engine process `engine`, whose request link ended for the reason `ended` without the
/// engine's report that it stopped, through the daemon's supervision at `processes`, and returns
/// once the supervision reported it gone.
///
/// # Errors
///
/// Fails, with why, when the stop does not report the process gone.
fn stop_process(processes: &ProcessSocket, engine: u64, ended: &str) -> Result<(), String> {
    tracing::warn!(
        engine,
        reason = ended,
        "the engine's request link ended without its report that it stopped; stopping its process"
    );
    match processes.stop(ENGINE_GROUP, engine) {
        Ok(()) => {
            tracing::info!(
                engine,
                "the daemon stopped the engine's process; its requests migrate"
            );
            Ok(())
        }
        Err(error) => {
            let error = format!("{error:#}");
            tracing::error!(
                engine,
                %error,
                "the engine's process was not stopped; its requests end without migrating"
            );
            Err(format!(
                "its request link ended ({ended}) and its process was not stopped: {error}"
            ))
        }
    }
}

/// Hands one event to its request's stream; a terminal event ends the
/// request.
fn file(shared: &Shared, id: RequestId, event: Event) {
    let terminal = event.is_terminal();
    let mut requests = lock(&shared.requests);
    let Some(pending) = requests.pending.get_mut(&id) else {
        return;
    };
    // The engine accepts a request before any of its scheduler's events; an
    // event before the acceptance ended the request at submission.
    if let Some(responder) = pending.accepted.take() {
        let _ = responder.send(None);
    }
    let _ = pending.events.send(event);
    if terminal {
        requests.pending.remove(&id);
        if requests.pending.is_empty() {
            shared.drained.notify_waiters();
        }
    }
}

/// The events of one request this daemon takes ahead of its `Consumed` reports, which it states
/// to every engine in its welcome (`wire::Welcome::event_window`): a request's events queue in its
/// stream unboundedly, so the window bounds what a slow consumer leaves queued while giving
/// speculative decoding enough credit headroom to never stall the scheduler on bursts.
pub(crate) const EVENT_WINDOW: u32 = 256;

/// The events a consumer takes between two `Consumed` reports while its request streams: half the
/// window, so the engine always holds at least half a window of credit for a consumer that keeps
/// up and never waits on a report. The end of a stream reports what was taken since the last
/// report ([`EventStream::report_consumed`]). The window and this cadence are the request
/// interface's flow control as this daemon runs it.
const REPORT_EVERY: u64 = EVENT_WINDOW as u64 / 2;

/// One request's events, as the engine sends them.
///
/// The stream reports to the engine how many events its consumer took, which
/// lets the engine send more ([`EVENT_WINDOW`]). Dropping the stream before
/// its terminal event cancels the request.
pub struct EventStream {
    /// The identity this connection gave the request, which its events and
    /// commands carry here.
    id: RequestId,
    /// The engine's own identity of the request, which a takeover names and
    /// its private cache pages are kept under; `None` for a request the
    /// engine did not admit.
    engine: Option<RequestId>,
    events: mpsc::UnboundedReceiver<Event>,
    /// The engine's connection.
    shared: Arc<Shared>,
    /// Events received, and the count last reported to the engine.
    consumed: u64,
    reported: u64,
    /// Whether the request may still be cancelled: neither ended nor
    /// cancelled.
    open: bool,
}

impl EventStream {
    /// Provenance of private cache pages when this request resumes elsewhere:
    /// the epoch and the engine's identity of the request; `None` for a
    /// request the engine did not admit, which computed no page.
    pub fn cache_resume(&self) -> Option<proto::request::CacheResume> {
        self.engine.map(|engine| proto::request::CacheResume {
            epoch: self.epoch(),
            request_id: engine.0,
            num_computed_tokens: 0,
        })
    }

    /// The epoch of the engine that feeds the stream.
    pub fn epoch(&self) -> u64 {
        self.shared.epoch
    }

    /// The identity this connection gave the request.
    pub fn id(&self) -> RequestId {
        self.id
    }

    /// The engine's own identity of the request, which the next image takes its
    /// stream over by; `None` for a request the engine did not admit.
    pub fn engine_id(&self) -> Option<RequestId> {
        self.engine
    }

    /// The events its consumer took in all, as the engine counts them.
    pub fn consumed(&self) -> u64 {
        self.consumed
    }

    /// Gives the request's event stream up without cancelling the request:
    /// the engine's next consumer takes it over from the position this one
    /// reached.
    pub fn hand_over(&mut self) {
        self.open = false;
    }

    /// Receives the next event; `None` once the request ended.
    pub async fn recv(&mut self) -> Option<Event> {
        let event = self.events.recv().await;
        match &event {
            Some(event) => self.observe(event),
            None => self.finish(),
        }
        event
    }

    /// Receives the next event if one is already buffered in the stream channel without blocking.
    pub fn try_recv(&mut self) -> Option<Event> {
        match self.events.try_recv() {
            Ok(event) => {
                self.observe(&event);
                Some(event)
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                self.finish();
                None
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => None,
        }
    }

    /// Polls the next event, registering `cx`'s waker; the same stream
    /// [`Self::recv`] offers.
    ///
    /// A response driven from a poll loop reads its request's events one at a
    /// time this way: it must not hold a future across a pause.
    pub fn poll_recv(&mut self, cx: &mut std::task::Context<'_>) -> std::task::Poll<Option<Event>> {
        let event = std::task::ready!(self.events.poll_recv(cx));
        match &event {
            Some(event) => self.observe(event),
            None => self.finish(),
        }
        std::task::Poll::Ready(event)
    }

    /// Counts a received event, reports consumption to the engine, and
    /// finishes the stream on a terminal event.
    ///
    /// The terminal event is one the consumer took, and the engine counts it
    /// in the position a takeover replays from. Positions are reported
    /// whether or not the request is still open: the engine owns the
    /// request's retirement, and a position for a request it retired is a
    /// command it ignores.
    fn observe(&mut self, event: &Event) {
        self.consumed += 1;
        if event.is_terminal() {
            self.finish();
            return;
        }
        if self.consumed - self.reported >= REPORT_EVERY {
            self.report_consumed();
        }
    }

    /// Reports the position the consumer has reached, when it moved since the
    /// last report.
    ///
    /// The window's turnover is the ordinary reason to report; the end of the
    /// stream is the other one. A short request never turns the window over, and
    /// an engine that keeps a request until its consumer has taken every event —
    /// the forwarder whose join holds an epoch's shutdown, and a takeover's
    /// replay — would wait for a report that only a long request ever sends.
    fn report_consumed(&mut self) {
        if self.consumed > self.reported {
            self.shared.command(
                self.id,
                wire::command::Kind::Consumed(wire::Consumed {
                    events: self.consumed,
                }),
            );
            self.reported = self.consumed;
        }
    }

    /// Cancels the request.
    pub fn cancel(&mut self) {
        self.cancel_at_consumed_prefix(StreamCancelCause::DroppedStream);
    }

    /// Closes generation after the tokens received: `DroppedStream` cancels
    /// the request, `StopStringMatched` finishes it with `Stop`. Only the
    /// first cancellation of an open request sends a command.
    pub fn cancel_at_consumed_prefix(&mut self, cause: StreamCancelCause) {
        if !std::mem::replace(&mut self.open, false) {
            return;
        }
        let command = match cause {
            StreamCancelCause::DroppedStream => wire::command::Kind::Cancel(wire::Cancel {}),
            StreamCancelCause::StopStringMatched => wire::command::Kind::Stop(wire::StopRequest {}),
        };
        self.shared.command(self.id, command);
    }

    /// Ends the stream's request on its side.
    fn finish(&mut self) {
        self.open = false;
        self.report_consumed();
    }
}

impl Drop for EventStream {
    /// Reports the position the consumer reached and cancels a request that has
    /// not ended.
    ///
    /// The report goes out on the way out even though the request is about to be
    /// cancelled: the engine's forwarder holds a request until its consumer has
    /// taken what it sent, and a dropped stream is exactly the case where the
    /// last position would otherwise never be stated.
    fn drop(&mut self) {
        self.report_consumed();
        self.cancel();
    }
}

#[cfg(test)]
mod tests {
    use proto::request::{FinishReason, GenerationRequest, SamplingParams};

    use super::*;
    use crate::test_support::{Arrival, ScriptedEngine, Supervision, engine_info, scripted_client};

    /// A text request that generates `max_tokens` tokens.
    fn request(max_tokens: usize) -> Request {
        GenerationRequest {
            trace: 0,
            request_id: Default::default(),
            prompt_token_ids: vec![1, 2, 3, 4],
            multimodal_inputs: Default::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: max_tokens,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
        }
        .into()
    }

    /// An engine that responds to each token request with as many tokens as it may generate and a
    /// finish.
    fn generating() -> (EngineClient, ScriptedEngine) {
        scripted_client(1, |arrival| match arrival {
            Arrival::Submitted(Request::Generation(request)) => {
                let tokens = request.max_und_tokens;
                (0..tokens)
                    .map(|_| Event::TextToken {
                        id: u32::from(b'a'),
                        logprob: None,
                    })
                    .chain([Event::Finished {
                        reason: FinishReason::MaxTokens,
                        stop_reason: None,
                        prompt_tokens: 4,
                        completion_tokens: tokens,
                    }])
                    .collect()
            }
            Arrival::Submitted(Request::Media(_)) | Arrival::TakenOver(_) => Vec::new(),
        })
    }

    /// The commands the engine received, in order, up to and including the first one `last`
    /// accepts.
    ///
    /// The client's writer delivers commands to the scripted engine's thread asynchronously, so
    /// a command sent before the stream ended may still be in flight when the test reads; the
    /// read waits for the command the test expects last instead of taking what has arrived.
    /// It stops early when the engine's thread ends or nothing arrives for ten seconds, and the
    /// caller's assertion then reports what did arrive.
    fn commands_until(
        engine: &ScriptedEngine,
        last: impl Fn(&wire::command::Kind) -> bool,
    ) -> Vec<wire::command::Kind> {
        let mut commands = Vec::new();
        while let Ok(command) = engine
            .commands
            .recv_timeout(std::time::Duration::from_secs(10))
        {
            let Some(kind) = command.kind else {
                continue;
            };
            let done = last(&kind);
            commands.push(kind);
            if done {
                break;
            }
        }
        commands
    }

    /// The positions the engine was told, in order, up to the report of position `last`.
    fn positions(engine: &ScriptedEngine, last: u64) -> Vec<u64> {
        commands_until(engine, |kind| {
            matches!(kind, wire::command::Kind::Consumed(consumed) if consumed.events == last)
        })
        .into_iter()
        .filter_map(|kind| match kind {
            wire::command::Kind::Consumed(consumed) => Some(consumed.events),
            _ => None,
        })
        .collect()
    }

    /// A stream reports the position its consumer reached every half window and at its end,
    /// the terminal event included, so the engine holds the request for no event nobody is
    /// behind.
    #[tokio::test]
    async fn a_stream_reports_its_position_every_half_window_and_at_its_end() {
        let (client, engine) = generating();
        let tokens = EVENT_WINDOW as usize;
        let (mut stream, scheduler) = client.submit(request(tokens), None).await.unwrap();
        assert_eq!(scheduler, Some(0));
        while stream.recv().await.is_some() {}
        drop(stream);
        drop(client);
        // The window's two halves, then the terminal event.
        assert_eq!(
            positions(&engine, tokens as u64 + 1),
            [REPORT_EVERY, 2 * REPORT_EVERY, tokens as u64 + 1]
        );
    }

    /// A request whose frame is longer than a message of the request interface takes never
    /// reaches the engine, so nothing would accept or end it: its submission returns at once,
    /// its stream ending as `Rejected` (`Invalid`) with the refusal, which names the bound, while
    /// the link goes on and the engine serves the next request whole.
    #[tokio::test]
    async fn a_request_longer_than_a_message_ends_at_its_submission_and_the_link_serves_the_next() {
        let (client, engine) = generating();
        let bound = <wire::ToEngine as service::Message>::MAX_BYTES;
        // Each token of `u32::MAX` takes five bytes of the frame's varints.
        let mut oversized = request(1);
        let Request::Generation(generation) = &mut oversized else {
            unreachable!("a token request")
        };
        generation.prompt_token_ids = vec![u32::MAX; bound / 5 + 1];
        let within = std::time::Duration::from_secs(10);

        let (mut refused, scheduler) = tokio::time::timeout(within, client.submit(oversized, None))
            .await
            .expect("a refused request ends at its submission")
            .expect("the engine serves requests");
        assert_eq!(scheduler, None);
        let events = until_end(&mut refused).await;
        assert!(
            matches!(
                events.as_slice(),
                [Event::Rejected { kind: RejectionKind::Invalid, message }]
                    if message.contains(&bound.to_string())
            ),
            "{events:?}"
        );

        let (mut served, scheduler) = tokio::time::timeout(within, client.submit(request(2), None))
            .await
            .expect("the engine accepts the next request")
            .expect("the engine serves requests");
        assert_eq!(scheduler, Some(0));
        let events = until_end(&mut served).await;
        assert!(
            matches!(
                events.last(),
                Some(Event::Finished {
                    completion_tokens: 2,
                    ..
                })
            ),
            "{events:?}"
        );
        // The engine received the second request alone.
        let Request::Generation(received) = engine.submitted.recv_timeout(within).unwrap() else {
            panic!("the engine received a token request")
        };
        assert_eq!(received.prompt_token_ids, [1, 2, 3, 4]);
        assert!(engine.submitted.try_recv().is_err());
    }

    /// A cancelled request's stream goes on reporting the positions its consumer reaches: the
    /// engine owns the request's retirement and ignores a position it no longer files.
    #[tokio::test]
    async fn a_cancelled_stream_still_reports_its_position() {
        let (client, engine) = generating();
        let tokens = EVENT_WINDOW as usize;
        let (mut stream, _) = client.submit(request(tokens), None).await.unwrap();
        assert!(stream.recv().await.is_some());
        stream.cancel();
        while stream.recv().await.is_some() {}
        drop(stream);
        // The link stays open until the engine has read every command: the engine answers the
        // cancellation with an event, and an engine whose link this client already closed fails
        // that write and reads nothing after it, however many commands the client sent first.
        let commands = commands_until(
            &engine,
            |kind| matches!(kind, wire::command::Kind::Consumed(consumed) if consumed.events == tokens as u64 + 1),
        );
        drop(client);
        let cancelled = commands
            .iter()
            .position(|kind| matches!(kind, wire::command::Kind::Cancel(_)))
            .expect("the request was cancelled");
        assert!(
            commands[cancelled..].iter().any(|kind| matches!(
                kind,
                wire::command::Kind::Consumed(consumed) if consumed.events == tokens as u64 + 1
            )),
            "{commands:?}"
        );
    }

    /// The next image takes a request's stream over by the engine's identity of the request, and
    /// gives it an identity among this connection's own requests, which the replayed events
    /// carry here; a submitted request learns the engine's identity from its acceptance.
    #[tokio::test]
    async fn a_takeover_names_the_engine_s_identity_and_numbers_the_request_here() {
        let (client, engine) = scripted_client(1, |arrival| match arrival {
            Arrival::TakenOver(RequestId(42)) => vec![Event::Finished {
                reason: FinishReason::Stop,
                stop_reason: None,
                prompt_tokens: 4,
                completion_tokens: 3,
            }],
            Arrival::TakenOver(_) | Arrival::Submitted(_) => Vec::new(),
        });
        let mut stream = client.take_over(RequestId(42), 3).unwrap();
        assert_eq!(stream.engine_id(), Some(RequestId(42)));
        assert!(matches!(stream.recv().await, Some(Event::Finished { .. })));
        let takeover = engine.commands.recv().unwrap();
        assert_eq!(takeover.request, stream.id().0);
        assert!(matches!(
            takeover.kind,
            Some(wire::command::Kind::Takeover(wire::Takeover {
                events: 3,
                engine_request: 42,
            }))
        ));

        // The scripted engine states the connection's own identity as its own.
        let (submitted, _) = client.submit(request(0), None).await.unwrap();
        assert_eq!(submitted.engine_id(), Some(submitted.id()));
        assert_ne!(submitted.id(), stream.id());
    }

    /// A client of serving engine process `process` over a socket pair, and the engine's end of
    /// the request link.
    fn linked(process: EngineProcess) -> (EngineClient, Connection) {
        let (daemon, engine) = std::os::unix::net::UnixStream::pair().unwrap();
        let reader = Connection::new(daemon).unwrap();
        let writer = reader.writer().unwrap();
        let client = EngineClient::new(
            reader,
            writer,
            1,
            engine_info(),
            EngineState::Serving,
            Box::new(|_| {}),
            process,
        )
        .unwrap();
        (client, Connection::new(engine).unwrap())
    }

    /// Engine process `engine` under `supervision`.
    fn supervised(engine: u64, supervision: &Supervision) -> EngineProcess {
        EngineProcess {
            engine,
            processes: supervision.processes.clone(),
            control: None,
        }
    }

    /// Plays an engine on `link` that accepts the first request submitted, sends one token of
    /// it, then sends `refused`, a frame the request interface does not define, and goes on
    /// running with its link open until its process is stopped (`stopped` fires). Returns the
    /// engine's process: joining it reaps it.
    fn faulting(
        mut link: Connection,
        refused: wire::from_engine::Kind,
        stopped: std::sync::mpsc::Receiver<()>,
    ) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            let (frame, _) = link.recv_next_with::<wire::ToEngine>().unwrap();
            let Some(wire::to_engine::Kind::Submit(submit)) = frame.kind else {
                panic!("the daemon submits first");
            };
            let id = submit.requests[0].id;
            let token = Event::TextToken {
                id: u32::from(b'a'),
                logprob: None,
            };
            for kind in [
                wire::from_engine::Kind::Accepted(wire::Accepted {
                    request: id,
                    scheduler: 0,
                    engine_request: id,
                }),
                wire::from_engine::Kind::Event(token.to_wire(RequestId(id)).0),
                refused,
            ] {
                link.deliver(&wire::FromEngine { kind: Some(kind) })
                    .unwrap();
            }
            // The process runs until it is stopped, whatever its link does meanwhile.
            let _ = stopped.recv();
        })
    }

    /// A lifecycle state value the request interface does not define.
    fn undefined_state() -> wire::from_engine::Kind {
        wire::from_engine::Kind::State(wire::State {
            state: 99,
            info: None,
            error: String::new(),
        })
    }

    /// The events of `stream` up to and including the first that ends it here.
    async fn until_end(stream: &mut EventStream) -> Vec<Event> {
        let mut events = Vec::new();
        while let Some(event) = stream.recv().await {
            let ends = event.is_terminal() || matches!(event, Event::Migratable { .. });
            events.push(event);
            if ends {
                break;
            }
        }
        events
    }

    /// A frame the client refuses is a fault of the engine that sent it, which may still run and
    /// compute its requests: the client stops the engine's process through the daemon's
    /// supervision, and the requests in flight migrate as lost only once the stop reported the
    /// process gone.
    #[tokio::test]
    async fn a_refused_frame_stops_the_engine_before_its_requests_migrate() {
        let (stopping, stopped) = std::sync::mpsc::channel();
        let process: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> = Arc::default();
        let reaped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stops = Arc::new(Mutex::new(Vec::new()));
        let supervision = {
            let (process, reaped, stops) = (
                Arc::clone(&process),
                Arc::clone(&reaped),
                Arc::clone(&stops),
            );
            Supervision::serve(move |engine| {
                lock(&stops).push(engine);
                // The daemon signals the process and responds once it reaped it.
                let _ = stopping.send(());
                if let Some(process) = lock(&process).take() {
                    process.join().unwrap();
                }
                reaped.store(true, Ordering::SeqCst);
                Ok(())
            })
        };
        let (client, link) = linked(supervised(7, &supervision));
        *lock(&process) = Some(faulting(link, undefined_state(), stopped));

        let (mut stream, _) = client.submit(request(8), None).await.unwrap();
        let events = until_end(&mut stream).await;
        assert!(
            reaped.load(Ordering::SeqCst),
            "the requests migrated before the engine's process was reaped"
        );
        assert!(
            matches!(
                events.as_slice(),
                [
                    Event::TextToken { .. },
                    Event::Migratable {
                        cause: proto::request::MigrationCause::Loss,
                        ..
                    }
                ]
            ),
            "{events:?}"
        );
        assert_eq!(*lock(&stops), [7], "the engine's process was stopped once");
        assert!(
            matches!(client.state(), EngineState::Failed(reason) if reason.contains("99")),
            "{:?}",
            client.state()
        );
        assert_eq!(client.in_flight(), 0);
    }

    /// An engine whose stop fails is not proven gone, so its requests do not migrate, which
    /// could compute them twice: each ends with an error.
    #[tokio::test]
    async fn the_requests_of_an_engine_whose_stop_failed_end_without_migrating() {
        let supervision = Supervision::serve(|_| Err("the node is unreachable".to_owned()));
        let (client, link) = linked(supervised(7, &supervision));
        let (_stopping, stopped) = std::sync::mpsc::channel();
        let _process = faulting(link, undefined_state(), stopped);

        let (mut stream, _) = client.submit(request(8), None).await.unwrap();
        let events = until_end(&mut stream).await;
        assert!(
            matches!(
                events.as_slice(),
                [Event::TextToken { .. }, Event::Error { message }]
                    if message.contains("the node is unreachable")
            ),
            "{events:?}"
        );
        assert_eq!(client.in_flight(), 0);
    }

    /// An engine that states its failure while its link stays open may still run: it serves no
    /// more, but its end is not established until it is terminated, and `terminate` returns only
    /// once the daemon's supervision stopped and reaped its process, which it asks for once.
    #[tokio::test]
    async fn an_engine_that_states_its_failure_has_ended_only_once_its_process_was_reaped() {
        let (stopping, stopped) = std::sync::mpsc::channel::<()>();
        let reaped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stops = Arc::new(Mutex::new(Vec::new()));
        let process: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> = Arc::default();
        let supervision = {
            let (reaped, stops, process) = (
                Arc::clone(&reaped),
                Arc::clone(&stops),
                Arc::clone(&process),
            );
            Supervision::serve(move |engine| {
                lock(&stops).push(engine);
                let _ = stopping.send(());
                if let Some(process) = lock(&process).take() {
                    process.join().unwrap();
                }
                reaped.store(true, Ordering::SeqCst);
                Ok(())
            })
        };
        let (client, mut link) = linked(supervised(7, &supervision));
        *lock(&process) = Some(std::thread::spawn(move || {
            let failed = wire::State {
                state: wire::EngineState::Failed as i32,
                info: None,
                error: "a fatal worker error".to_owned(),
            };
            link.deliver(&wire::FromEngine {
                kind: Some(wire::from_engine::Kind::State(failed)),
            })
            .unwrap();
            // The process runs, its link open, until it is stopped.
            let _ = stopped.recv();
            drop(link);
        }));

        let mut states = client.states();
        states
            .wait_for(|state| matches!(state, EngineState::Failed(_)))
            .await
            .unwrap();
        assert_eq!(
            *client.ends().borrow(),
            None,
            "the failure alone ends nothing"
        );

        assert_eq!(client.terminate().await, Ok(()));
        assert!(
            reaped.load(Ordering::SeqCst),
            "the end was established before the process was reaped"
        );
        assert_eq!(
            client.terminate().await,
            Ok(()),
            "a second terminate stops nothing"
        );
        assert_eq!(*lock(&stops), [7], "the engine's process was stopped once");
    }

    /// An engine whose process the daemon's supervision did not stop has no established end:
    /// `terminate` says why.
    #[tokio::test]
    async fn an_engine_whose_stop_failed_has_no_established_end() {
        let supervision = Supervision::serve(|_| Err("the node is unreachable".to_owned()));
        let (client, link) = linked(supervised(7, &supervision));
        let ended = client.terminate().await;
        drop(link);
        assert!(
            matches!(&ended, Err(why) if why.contains("the node is unreachable")),
            "{ended:?}"
        );
    }

    /// The last report an engine's sink receives is that the engine ended, once its request link
    /// ended and its requests were answered: what it reported before no longer stands.
    #[tokio::test]
    async fn an_engines_sink_is_told_last_that_the_engine_ended() {
        let supervision = Supervision::serve(|_| Ok(()));
        let (reports, reported) = std::sync::mpsc::channel();
        let (daemon, engine) = std::os::unix::net::UnixStream::pair().unwrap();
        let reader = Connection::new(daemon).unwrap();
        let writer = reader.writer().unwrap();
        let reports = Mutex::new(reports);
        let client = EngineClient::new(
            reader,
            writer,
            1,
            engine_info(),
            EngineState::Serving,
            Box::new(move |report| {
                let _ = lock(&reports).send(matches!(report, Stats::Ended));
            }),
            supervised(7, &supervision),
        )
        .unwrap();
        let mut link = Connection::new(engine).unwrap();
        link.deliver(&wire::FromEngine {
            kind: Some(wire::from_engine::Kind::Metrics(wire::Metrics::default())),
        })
        .unwrap();
        drop(link);

        // The metrics' reports (each of its statistics), then the end, which comes last.
        let within = std::time::Duration::from_secs(10);
        let mut ended = Vec::new();
        while ended.last() != Some(&true) {
            ended.push(reported.recv_timeout(within).unwrap());
        }
        assert!(
            ended.len() > 1,
            "the metrics reported nothing before the end"
        );
        assert!(
            reported
                .recv_timeout(std::time::Duration::from_millis(100))
                .is_err()
        );
        assert!(!client.is_serving());
    }

    /// An engine states its page seeds again when a generation it switches to keys its pages by
    /// other numerics: the client records what it last stated, so the requests leaving it keep
    /// the state that generation computed, keyed by the seeds it computes now.
    #[tokio::test]
    async fn the_page_seeds_an_engine_states_again_replace_the_ones_it_started_with() {
        let supervision = Supervision::serve(|_| Ok(()));
        let (previous, mut link) = linked(supervised(7, &supervision));
        let (next, _next_link) = linked(supervised(8, &supervision));
        assert_eq!(StateSeeds::between(&previous, &next), None);

        let info = engine_info();
        let switched = wire::State {
            state: wire::EngineState::Serving as i32,
            info: Some(wire::EngineInfo {
                limits: Some((&info.limits).into()),
                schedulers: info.schedulers,
                capacity: Some(info.capacity),
                prefix_seeds: vec![vec![3; 32]],
                ..wire::EngineInfo::default()
            }),
            error: String::new(),
        };
        link.deliver(&wire::FromEngine {
            kind: Some(wire::from_engine::Kind::State(switched)),
        })
        .unwrap();

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while previous.prefix_seeds().is_empty() {
            assert!(
                std::time::Instant::now() < deadline,
                "the stated seeds were not recorded"
            );
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(
            StateSeeds::between(&previous, &next),
            Some(StateSeeds {
                epoch: 1,
                prefix_seeds: Some(vec![[3; 32]]),
            })
        );
        assert!(previous.is_serving());
        drop(link);
    }

    /// Once the engine's link ended, the client takes no request: a submission and a takeover
    /// are refused, and nothing is left in flight.
    #[tokio::test]
    async fn a_client_whose_link_ended_refuses_every_request() {
        let supervision = Supervision::serve(|_| Ok(()));
        let (client, engine) = linked(supervised(7, &supervision));
        drop(engine);
        let mut states = client.states();
        states
            .wait_for(|state| !matches!(state, EngineState::Serving))
            .await
            .unwrap();

        assert!(matches!(
            client.submit(request(8), None).await,
            Err(SubmitError::Unavailable(_))
        ));
        assert!(matches!(
            client.take_over(RequestId(7), 0),
            Err(SubmitError::Unavailable(_))
        ));
        assert_eq!(client.in_flight(), 0);
        tokio::time::timeout(std::time::Duration::from_secs(1), client.drained())
            .await
            .expect("the client drains");
    }

    /// A command longer than a message of the request interface takes never reaches the engine,
    /// so no response to it will come: it fails at once, naming the bound, while the link goes
    /// on and carries the next command, which the engine answers.
    #[tokio::test]
    async fn a_command_longer_than_a_message_fails_and_the_link_answers_the_next() {
        let supervision = Supervision::serve(|_| Ok(()));
        let (client, mut engine) = linked(supervised(7, &supervision));

        // The engine answers the first `HandleBytes` it receives with the bytes it was handed.
        let answering = std::thread::spawn(move || {
            let (frame, _) = engine.recv_next_with::<wire::ToEngine>().unwrap();
            let Some(to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::HandleBytes(handle)),
            })) = frame.kind
            else {
                panic!("the engine receives HandleBytes, not {frame:?}");
            };
            let handled = wire::HandledBytes {
                consumed: handle.input.len() as u64,
                response: handle.input,
                ..wire::HandledBytes::default()
            };
            engine
                .deliver(&wire::FromEngine {
                    kind: Some(from_engine::Kind::Operated(wire::Operated {
                        id: handle.id,
                        error: String::new(),
                        reports: Some(wire::operated::Reports::HandledBytes(handled)),
                    })),
                })
                .unwrap();
            engine
        });

        let query = b"GET /admin/query?q=SELECT%201 HTTP/1.1\r\nhost: admin\r\n\r\n".to_vec();
        let handle = |stats_json: Vec<u8>| EngineOp::HandleBytes {
            connection: 1,
            input: query.clone(),
            models: Vec::new(),
            capabilities: Vec::new(),
            stats_json,
            slots: Vec::new(),
            is_admin: true,
            api_key: None,
            max_request_body: 0,
            max_request_head: 0,
            trace: 0,
            store: None,
            media: None,
        };
        let bound = <wire::ToEngine as service::Message>::MAX_BYTES;
        let within = std::time::Duration::from_secs(10);

        // A snapshot as long as the bound alone: with the rest of the command, the frame exceeds it.
        let refused = tokio::time::timeout(within, client.operate(handle(vec![b' '; bound])))
            .await
            .expect("a refused command fails instead of awaiting a response");
        let error = refused.expect_err("a command the link refused has no reply");
        assert!(error.contains(&bound.to_string()), "{error}");

        let answered = tokio::time::timeout(within, client.operate(handle(Vec::new())))
            .await
            .expect("the engine answers the next command")
            .expect("the next command is answered");
        assert!(
            matches!(
                &answered,
                EngineReply::HandledBytes { response, consumed, .. }
                    if *response == query && *consumed == query.len()
            ),
            "{answered:?}"
        );
        answering.join().unwrap();
    }

    /// An admin request's handler reads the store's tables through its cursors: each fetch
    /// answers the command whose response it was with the cursor's next rows, a cursor declared at
    /// its first fetch over the table and the metrics or event kinds it names, and read on until
    /// it answers none. The exchange
    /// runs to the handler's response even when the caller stopped waiting for it, so the
    /// engine's handler is never left waiting for a fetch.
    #[tokio::test]
    async fn a_handler_s_fetches_read_its_cursors_even_after_the_caller_left() {
        let supervision = Supervision::serve(|_| Ok(()));
        let (client, mut engine) = linked(supervised(7, &supervision));
        let store = Store::new(
            Arc::new(crate::observation::System),
            crate::observation::Retention::default(),
        )
        .unwrap();
        for (name, series) in [("a_total", 3), ("b_total", 2)] {
            for index in 0..series {
                let labels = [("index".to_owned(), index.to_string())].into();
                store.add(name, &labels, 1, 1.0).unwrap();
            }
        }
        // Three log events, a revision event among them.
        for n in 0..3 {
            let fields = [("n".to_owned(), n.to_string().into())]
                .into_iter()
                .collect();
            store.append(crate::observation::Kind::Log, Default::default(), fields, 1);
            if n == 1 {
                let none = crate::observation::Fields::new();
                store.append(
                    crate::observation::Kind::Revision,
                    Default::default(),
                    none,
                    1,
                );
            }
        }

        /// The next engine command the engine receives.
        fn command(engine: &mut Connection) -> wire::engine_command::Kind {
            let (frame, _) = engine.recv_next_with::<wire::ToEngine>().unwrap();
            let Some(to_engine::Kind::Engine(wire::EngineCommand { kind: Some(kind) })) =
                frame.kind
            else {
                panic!("the engine receives an engine command, not {frame:?}");
            };
            kind
        }
        /// Responds to command `id` with `reports`.
        fn respond(engine: &mut Connection, id: u64, reports: wire::operated::Reports) {
            engine
                .deliver(&wire::FromEngine {
                    kind: Some(from_engine::Kind::Operated(wire::Operated {
                        id,
                        error: String::new(),
                        reports: Some(reports),
                    })),
                })
                .unwrap();
        }
        /// Fetches every row of cursor `cursor` over `table` and `names`, its first fetch the
        /// response to command `asked`, which then names the command the next response answers.
        fn read(
            engine: &mut Connection,
            asked: &mut u64,
            cursor: u32,
            table: &str,
            names: &[&str],
        ) -> Vec<serde_json::Value> {
            let mut rows = Vec::new();
            loop {
                let fetch = wire::Fetch {
                    cursor,
                    names: names.iter().map(ToString::to_string).collect(),
                    table: table.to_owned(),
                };
                respond(engine, *asked, wire::operated::Reports::Fetch(fetch));
                let wire::engine_command::Kind::FetchResponse(response) = command(engine) else {
                    panic!("a fetch is answered with rows");
                };
                assert_eq!(response.correlation_id, *asked);
                assert_eq!(response.error, "");
                *asked = response.id;
                let batch: Vec<serde_json::Value> = serde_json::from_slice(&response.rows).unwrap();
                if batch.is_empty() {
                    return rows;
                }
                rows.extend(batch);
            }
        }

        // The engine states that the request arrived and begins its fetches only once the caller
        // left, so the caller leaves before the handler responds whatever the threads' timing.
        let (arrived, request_arrived) = tokio::sync::oneshot::channel();
        let (caller_left, left) = std::sync::mpsc::channel::<()>();
        // The engine fetches every row of a cursor over `a_total`, then of one over every
        // metric, and responds to the request.
        let answering = std::thread::spawn(move || {
            let wire::engine_command::Kind::HandleBytes(handle) = command(&mut engine) else {
                panic!("the engine receives the request first");
            };
            arrived.send(()).unwrap();
            left.recv().unwrap();
            let mut asked = handle.id;
            let named = read(&mut engine, &mut asked, 0, "stats", &["a_total"]);
            let every = read(&mut engine, &mut asked, 1, "stats", &[]);
            let logs = read(&mut engine, &mut asked, 2, "events", &["log"]);
            let handled = wire::HandledBytes {
                response: b"read".to_vec(),
                ..wire::HandledBytes::default()
            };
            respond(
                &mut engine,
                asked,
                wire::operated::Reports::HandledBytes(handled),
            );
            (named, every, logs)
        });
        // The caller stops waiting as soon as the request went out.
        let request = client.operate(EngineOp::HandleBytes {
            connection: 1,
            input: b"GET /admin/query?q=SELECT%201 HTTP/1.1\r\n\r\n".to_vec(),
            models: Vec::new(),
            capabilities: Vec::new(),
            stats_json: Vec::new(),
            slots: Vec::new(),
            is_admin: true,
            api_key: None,
            max_request_body: 0,
            max_request_head: 0,
            trace: 0,
            store: Some(store),
            media: None,
        });
        // The request's future, dropped here, is the caller that leaves.
        tokio::select! {
            biased;
            arrived = request_arrived => arrived.unwrap(),
            responded = request => {
                panic!("the handler responded before the caller left: {responded:?}")
            }
        }
        caller_left.send(()).unwrap();

        let (named, every, logs) = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            tokio::task::spawn_blocking(move || answering.join().unwrap()),
        )
        .await
        .expect("every fetch is answered")
        .unwrap();
        let names = |rows: &[serde_json::Value]| {
            let mut names: Vec<String> = rows
                .iter()
                .map(|row| row["name"].as_str().unwrap().to_owned())
                .collect();
            names.sort();
            names
        };
        assert_eq!(names(&named), ["a_total"; 3]);
        assert_eq!(
            names(&every),
            ["a_total", "a_total", "a_total", "b_total", "b_total"]
        );
        let sequence: Vec<&str> = logs
            .iter()
            .map(|row| {
                assert_eq!(row["kind"], "log");
                row["fields"]["n"].as_str().unwrap()
            })
            .collect();
        assert_eq!(sequence, ["0", "1", "2"]);
    }

    /// A request accepted on the client listener reads the series the deployment exports at
    /// `/metrics` through a cursor over `metrics`, and no other table of the store: its fetch of
    /// `stats` or `events` is answered with why it reads none.
    #[tokio::test]
    async fn a_client_request_s_handler_reads_the_exported_series_and_no_other_table() {
        let supervision = Supervision::serve(|_| Ok(()));
        let (client, mut engine) = linked(supervised(7, &supervision));
        let store = Store::new(
            Arc::new(crate::observation::System),
            crate::observation::Retention::default(),
        )
        .unwrap();
        store
            .add("requests_total", &Default::default(), 1, 3.0)
            .unwrap();

        // Each fetch's response: the rows, and the error.
        let answering = std::thread::spawn(move || {
            let receive = |engine: &mut Connection| {
                let (frame, _) = engine.recv_next_with::<wire::ToEngine>().unwrap();
                let Some(to_engine::Kind::Engine(wire::EngineCommand { kind: Some(kind) })) =
                    frame.kind
                else {
                    panic!("the engine receives an engine command, not {frame:?}");
                };
                kind
            };
            let respond = |engine: &mut Connection, id: u64, reports| {
                engine
                    .deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id,
                            error: String::new(),
                            reports: Some(reports),
                        })),
                    })
                    .unwrap();
            };

            let wire::engine_command::Kind::HandleBytes(handle) = receive(&mut engine) else {
                panic!("the engine receives the request first");
            };
            let mut asked = handle.id;
            let mut answers = Vec::new();
            for (cursor, table) in [(0, "stats"), (1, "events"), (2, "metrics")] {
                let fetch = wire::Fetch {
                    cursor,
                    names: Vec::new(),
                    table: table.to_owned(),
                };
                respond(&mut engine, asked, wire::operated::Reports::Fetch(fetch));
                let wire::engine_command::Kind::FetchResponse(response) = receive(&mut engine)
                else {
                    panic!("a fetch is answered");
                };
                asked = response.id;
                answers.push((response.rows, response.error));
            }
            let handled = wire::HandledBytes::default();
            respond(
                &mut engine,
                asked,
                wire::operated::Reports::HandledBytes(handled),
            );
            answers
        });

        client
            .operate(EngineOp::HandleBytes {
                connection: 1,
                input: b"GET /metrics HTTP/1.1\r\n\r\n".to_vec(),
                models: Vec::new(),
                capabilities: Vec::new(),
                stats_json: Vec::new(),
                slots: Vec::new(),
                is_admin: false,
                api_key: None,
                max_request_body: 0,
                max_request_head: 0,
                trace: 0,
                store: Some(store),
                media: None,
            })
            .await
            .expect("the request is answered");
        let answers = tokio::task::spawn_blocking(move || answering.join().unwrap())
            .await
            .unwrap();

        for (rows, error) in &answers[..2] {
            assert!(rows.is_empty(), "{rows:?}");
            assert!(error.contains("reads no table"), "{error}");
        }
        let (rows, error) = &answers[2];
        assert_eq!(error, "");
        let rows: Vec<serde_json::Value> = serde_json::from_slice(rows).unwrap();
        assert!(
            rows.iter().any(|row| row["name"] == "requests_total"),
            "{rows:?}"
        );
    }

    /// A response longer than a message arrives as its parts, then the `Operated` holding the
    /// rest: the command is answered with the whole response, its parts in order.
    #[tokio::test]
    async fn a_response_in_parts_answers_its_command_whole() {
        let supervision = Supervision::serve(|_| Ok(()));
        let (client, mut engine) = linked(supervised(7, &supervision));
        let answering = std::thread::spawn(move || {
            let (frame, _) = engine.recv_next_with::<wire::ToEngine>().unwrap();
            let Some(to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::HandleBytes(handle)),
            })) = frame.kind
            else {
                panic!("the engine receives HandleBytes, not {frame:?}");
            };
            for data in [&b"first "[..], b"second "] {
                let part = wire::ResponsePart {
                    id: handle.id,
                    data: data.to_vec(),
                };
                engine
                    .deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::ResponsePart(part)),
                    })
                    .unwrap();
            }
            let handled = wire::HandledBytes {
                response: b"rest".to_vec(),
                consumed: 3,
                ..wire::HandledBytes::default()
            };
            engine
                .deliver(&wire::FromEngine {
                    kind: Some(from_engine::Kind::Operated(wire::Operated {
                        id: handle.id,
                        error: String::new(),
                        reports: Some(wire::operated::Reports::HandledBytes(handled)),
                    })),
                })
                .unwrap();
            engine
        });
        let answered = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            client.operate(EngineOp::HandleBytes {
                connection: 1,
                input: b"GET /health HTTP/1.1\r\n\r\n".to_vec(),
                models: Vec::new(),
                capabilities: Vec::new(),
                stats_json: Vec::new(),
                slots: Vec::new(),
                is_admin: false,
                api_key: None,
                max_request_body: 0,
                max_request_head: 0,
                trace: 0,
                store: None,
                media: None,
            }),
        )
        .await
        .expect("the engine answers")
        .expect("the command is answered");
        assert!(
            matches!(
                &answered,
                EngineReply::HandledBytes { response, consumed: 3, .. }
                    if response.as_slice() == b"first second rest"
            ),
            "{answered:?}"
        );
        answering.join().unwrap();
    }

    /// An engine's report of what it serves leaves out none of what the request interface
    /// requires, and states every page seed as a 32-byte key.
    #[test]
    fn an_engine_report_without_its_limits_capacity_or_whole_seeds_is_refused() {
        let info = engine_info();
        let reported = wire::EngineInfo {
            limits: Some((&info.limits).into()),
            capacity: Some(info.capacity),
            prefix_seeds: vec![vec![1; 32]],
            ..wire::EngineInfo::default()
        };
        let read = EngineInfo::try_from(reported.clone()).expect("a whole report");
        assert_eq!(read.prefix_seeds, [[1; 32]]);
        assert_eq!(
            EngineInfo::try_from(wire::EngineInfo {
                limits: None,
                ..reported.clone()
            }),
            Err(InfoError::Limits)
        );
        assert_eq!(
            EngineInfo::try_from(wire::EngineInfo {
                capacity: None,
                ..reported.clone()
            }),
            Err(InfoError::Capacity)
        );
        assert_eq!(
            EngineInfo::try_from(wire::EngineInfo {
                prefix_seeds: vec![vec![1; 31]],
                ..reported
            }),
            Err(InfoError::Seed(31))
        );
    }

    /// A media request of two image keyframes, which states no container of its own.
    fn keyframed() -> Request {
        use evoserve::request::{Condition, Decode, Media, Role};

        let condition = |role| Condition {
            role,
            frames: 1,
            height: 8,
            width: 8,
            audio_samples: 0,
            decode: Decode::Image {
                resized: (8, 8),
                crop: (0, 0, 8, 8),
            },
            vision: None,
        };
        proto::request::MediaRequest {
            request_id: RequestId(0),
            trace: 0,
            priority: 0,
            media: Media {
                conditions: vec![condition(Role::FirstFrame), condition(Role::LastFrame)],
                ..Media::default()
            },
            cache: Default::default(),
            containers: Vec::new(),
        }
        .into()
    }

    /// The containers a media request's handler lowered with it ride its submission, one memory
    /// file per condition in condition order, as the engine's admission takes them; containers
    /// that do not match its conditions in number are refused before it is submitted.
    #[tokio::test]
    async fn a_media_request_s_containers_ride_its_submission() {
        let (client, engine) = scripted_client(1, |_| Vec::new());
        let mut request = keyframed();
        assert!(
            crate::node::responses::hold_conditions(&mut request, vec![b"first".to_vec()]).is_err()
        );
        crate::node::responses::hold_conditions(
            &mut request,
            vec![b"first".to_vec(), b"last".to_vec()],
        )
        .unwrap();

        let (_stream, _) = client.submit(request, None).await.unwrap();
        let carried = engine
            .media
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap();
        assert_eq!(carried, [b"first".to_vec(), b"last".to_vec()]);
    }

    /// A handler's ask for the media its request names by URL is answered with them, one memory
    /// file per URL in order beside the answer, or with the refusal of the first URL at fault,
    /// naming its position.
    #[tokio::test]
    async fn a_handler_s_media_ask_is_answered_with_the_media_beside_it() {
        let scratch = tempfile::tempdir().unwrap();
        let directory = std::fs::canonicalize(scratch.path()).unwrap();
        std::fs::write(directory.join("first.png"), b"first").unwrap();
        std::fs::write(directory.join("voice.mp3"), b"voice").unwrap();
        let media = Arc::new(
            crate::media::Connector::new(&proto::config::MediaConfig {
                directory: Some(directory.clone()),
                ..proto::config::MediaConfig::default()
            })
            .unwrap(),
        );
        let (client, _engine) = scripted_client(1, |_| Vec::new());
        let ask = |urls: [String; 2]| {
            let mut input = crate::test_support::MEDIA.to_vec();
            for url in urls {
                input.extend_from_slice(url.as_bytes());
                input.push(b'\n');
            }
            client.operate(EngineOp::HandleBytes {
                connection: 1,
                input,
                models: Vec::new(),
                capabilities: Vec::new(),
                stats_json: Vec::new(),
                slots: Vec::new(),
                is_admin: false,
                api_key: None,
                max_request_body: 0,
                max_request_head: 0,
                trace: 0,
                store: None,
                media: Some(Arc::clone(&media)),
            })
        };
        let response = |reply: Result<EngineReply, String>| match reply {
            Ok(EngineReply::HandledBytes { response, .. }) => response,
            other => panic!("the handler responds, not {other:?}"),
        };
        let shown = directory.display();

        let resolved = ask([
            format!("file://{shown}/first.png"),
            format!("file://{shown}/voice.mp3"),
        ])
        .await;
        assert_eq!(response(resolved), b"firstvoice");

        let refused = ask([
            format!("file://{shown}/first.png"),
            format!("file://{shown}/../secret"),
        ])
        .await;
        let refused = String::from_utf8(response(refused)).unwrap();
        assert!(
            refused.starts_with("REFUSED 1 ")
                && refused.ends_with("lies outside the media directory"),
            "{refused}"
        );
    }
}
