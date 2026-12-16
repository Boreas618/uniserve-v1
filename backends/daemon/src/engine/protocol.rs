//! Wire-level request/control protocol types shared between [`super::client::EngineClient`]
//! and callers across the daemon.

use std::sync::Arc;

use proto::report::SchedulerStats;
use proto::request::{GenerationLimits, wire};
use service::Connection;

use super::ProcessSocket;
use crate::observation::Store;

/// One engine process on a node, by the launch number its process link is
/// registered under, which a command names and a report carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochProcess {
    /// The node the engine runs on.
    pub host: String,
    /// The launch number its process connection is registered under, which a
    /// command names and a report carries.
    pub launch: u64,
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
/// ([`super::client::EngineClient::operate`]).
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
    /// Reads every process's ring spans ending at or after `since` (ns).
    ReadSpans { since: u64 },
    /// Asks the engine's controllers what a target engine lost once an epoch update's switch
    /// began makes of the update (`Controller::target_lost`).
    ReadTargetLost,
    /// Holds the engine's sanitizer ended while an epoch update prepares (`held`), answered once
    /// its verification run settles, or releases the hold (`wire::HoldSanitizer`).
    HoldSanitizer { held: bool, replay_batches: Vec<u8> },
    /// Gives back or restores the KV cache device storage.
    ResizeCache(wire::CacheChange),
    /// Sets every rank's GPU share to `deployment` and per-group shares.
    LowerFractions {
        deployment: f64,
        groups: std::collections::BTreeMap<String, f64>,
    },
    /// Forwards raw connection bytes to the engine's wasm protocol `Handler`. `store` is the
    /// observation store whose tables the handler fetches through cursors (`wire::Fetch`): the ones
    /// the request's listener admits (`engine::client::readable`); `None` for a daemon that holds
    /// no store, whose handler's fetches fail. `stats_json` is empty on normal connections (legacy
    /// test/fallback payload only).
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
        /// The longest client `X-Request-Id` the request's handler reads
        /// (`server_config.max_request_id`, `wire::HandleBytes::max_request_id`).
        max_request_id: u64,
        /// Whether every response head states the ID the request runs under
        /// (`server_config.request_id_headers`, `wire::HandleBytes::request_id_headers`).
        request_id_headers: bool,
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
    /// daemon refused it.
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
    TuneControllers {
        options: Vec<u8>,
        trial: Option<Vec<u8>>,
        now_ns: u64,
        events: Vec<wire::ControllerEvent>,
        policy_states: Vec<proto::config::PolicyState>,
        snapshot_only: bool,
    },
    /// Hands the engine the buckets of the deployment's time series (`wire::Series`, its `id`
    /// the command's own), which its packages read.
    Series(Vec<wire::SeriesMetric>),
    /// Routes `request` (prost-encoded `wire::Request` bytes) over the serving `slots` by the
    /// deployment's `Schedule::pick`, as `HandleBytes` routes a request it lowers; `waiter` is
    /// the leader's number for the request while it asks again (`wire::Route::waiter`). When
    /// `held` is `Some(slot)`, evaluates the decode-phase destination of a live request already
    /// held on `slots[slot]` without waiter starvation or prefix-table mutation; an engine of a
    /// version before `proto::LIVE_TRANSFER` is not asked with `held` and answers `(None, None)`.
    Route {
        request: Vec<u8>,
        slots: Vec<wire::ReplicaSlot>,
        waiter: u64,
        held: Option<u32>,
    },
    /// Updates `transfer` on active engine requests after a committed program swap: requests in
    /// `handoff` transfer via `Input::Lend` once past their prompt; requests in `keep` stay
    /// resident. An engine of a version before `proto::LIVE_TRANSFER` is not asked and answers
    /// at once.
    SetTransfer { handoff: Vec<u64>, keep: Vec<u64> },
    /// Sequentially re-evaluates a batch of live held generation requests over `slots` in one
    /// `Schedule::pick` checkout, accumulating slot loads across items without double-counting
    /// the held slot. An engine of a version before `proto::LIVE_TRANSFER` is not asked and
    /// answers `vec![None; items.len()]`.
    RouteBatch {
        slots: Vec<wire::ReplicaSlot>,
        items: Vec<wire::HeldRouteItem>,
    },
    /// Asks which weights the model computed by the built-in packages `builtins` and the
    /// deployment's `package` reads, on every rank of every host of the engine, that the serving
    /// ranks do not hold (`wire::ReadAddedWeights`). An engine of a version before
    /// `proto::ADDED_WEIGHTS` is not asked, and the operation fails.
    ReadAddedWeights {
        builtins: proto::config::Package,
        package: Option<proto::config::Package>,
    },
}

/// A generation's packages as a program replaces them
/// ([`super::client::EngineClient::take_program`]): the built-in packages and the deployment's
/// package.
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
            builtins: (*config.builtins).clone(),
            package: config.package.as_deref().cloned(),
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
        self.builtins == *config.builtins && self.package.as_ref() == config.package.as_deref()
    }
}

/// The payload returned by [`super::client::EngineClient::operate`].
#[derive(Debug)]
pub enum EngineReply {
    Empty,
    ExpertAllocations(Vec<wire::ExpertAllocation>),
    AdapterReports(Vec<wire::AdapterReport>),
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
    /// the postcard-encoded `hlse::options::Options` it returned (`None` changes nothing), in
    /// key order, and when the next controller is due on the clock of the call's `now_ns`.
    ControllerDecision {
        answers: Vec<(String, Option<Vec<u8>>)>,
        next_ns: Option<u64>,
        policy_states: Vec<proto::config::PolicyState>,
    },
    /// The slots, by their index in the [`EngineOp::Route`] that asked, the request's prompt and
    /// its tokens are computed on; `None` when the schedule placed it nowhere.
    Routed {
        prefill: Option<u32>,
        decode: Option<u32>,
    },
    /// Sequential decode slot indices corresponding 1:1 to [`EngineOp::RouteBatch::items`].
    RoutedBatch(Vec<Option<u32>>),
    /// The weights the model of the modules [`EngineOp::ReadAddedWeights`] named reads that the
    /// serving ranks do not hold.
    AddedWeights(wire::AddedWeights),
}

/// Only sources with retained blocks on this storage server can guide a drain.
#[derive(Debug, Clone, PartialEq)]
pub struct Precopied {
    pub endpoint: Option<String>,
    pub owners: std::collections::BTreeMap<(u32, u64), u32>,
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
    pub precopied: Option<Precopied>,
    /// How often each scheduler reports its statistics: the period whose
    /// interval each report covers, which the readers of the reports (the
    /// metrics, an epoch's observer and trial) take as the reports' cadence.
    pub stats_period: std::time::Duration,
    /// Protocol-owned host response templates exported by the engine's registered
    /// `Handler::declare()` packages (`None` when the engine did not report them).
    pub host_responses: Option<std::sync::Arc<hlse::handler::HostResponses>>,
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
    /// The encoded `host_responses` JSON could not be decoded.
    #[error("the engine stated malformed host_responses: {0}")]
    HostResponses(String),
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
        let host_responses = if info.host_responses.is_empty() {
            None
        } else {
            Some(std::sync::Arc::new(
                serde_json::from_slice(&info.host_responses)
                    .map_err(|error| InfoError::HostResponses(error.to_string()))?,
            ))
        };
        Ok(Self {
            limits: info
                .limits
                .map(GenerationLimits::from)
                .ok_or(InfoError::Limits)?,
            schedulers: info.schedulers,
            segments: info.segments,
            capacity: info.capacity.ok_or(InfoError::Capacity)?,
            prefix_seeds,
            precopied: info.precopy.map(|copy| Precopied {
                endpoint: copy.endpoint,
                owners: copy
                    .sources
                    .into_iter()
                    .filter_map(|source| {
                        let ordinal = source.target(&copy.targets)?;
                        Some(((source.session, source.owner), ordinal))
                    })
                    .collect(),
            }),
            stats_period: std::time::Duration::from_millis(u64::from(info.stats_period_ms)),
            host_responses,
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
    /// It admits nothing more: a request sent to it ends at once as migratable, stored nothing,
    /// for the engine that serves now, and its requests in flight end as migratable at their step
    /// boundaries.
    Draining,
    /// It reported that it shut down, every request it held having ended before the report, or
    /// its client let go of its link ([`super::client::EngineClient::detach`]).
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
    Memory {
        /// The epoch the engine serves.
        epoch: u64,
        /// The node host that reported this device memory snapshot (stamped by `EngineControl`).
        host: String,
        /// Per-device budget and pool mappings.
        devices: Vec<wire::DeviceMemory>,
    },
    /// Where each of the main process's ranks took its weights from since it started.
    Weights {
        /// The epoch the engine serves.
        epoch: u64,
        /// The node host that reported these ranks' weight loads (stamped by `EngineControl`).
        host: String,
        /// Per-rank weight loading byte breakdown.
        ranks: Vec<wire::WeightLoad>,
    },
    /// The routing answers of the deployment's schedule the main process
    /// refused since its previous report.
    RoutingRefusals {
        /// The epoch the engine serves.
        epoch: u64,
        /// Number of schedule routing refusals in this interval.
        refusals: u64,
    },
    /// What each checker of the device interface the main process runs checked and refused
    /// since the process started: the region permission map always, the device ledger with
    /// `worker_config.device_check`.
    Conformance {
        /// The epoch the engine serves.
        epoch: u64,
        /// The node host that ran these conformance checks (stamped by `EngineControl`).
        host: String,
        /// One entry per checker the process runs.
        checked: Vec<wire::Conformance>,
    },
    /// Shared-memory lock-free atomic counter pages attached by a local engine's schedulers,
    /// in scheduler index order (`0..schedulers`).
    LivePages {
        /// The epoch the engine serves.
        epoch: u64,
        /// Scheduler shared-memory atomic counter pages in scheduler-index order.
        pages: Vec<std::sync::Arc<service::AtomicPage>>,
    },
    /// The engine's request link ended, and every request it carried was answered: the engine
    /// reports nothing more, and what it reported no longer stands. The last report a sink
    /// receives.
    Ended {
        /// The epoch the engine served.
        epoch: u64,
    },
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

/// Whether an engine whose link ended is proven to compute nothing more: `Ok` by its own report
/// that it stopped or by its process's reaping, `Err` with why neither proves it.
pub type Ended = Result<(), String>;
