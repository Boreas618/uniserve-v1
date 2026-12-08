//! HLSE's interfaces across builds.
//!
//! A deployment's daemons outlive its engines: an epoch change replaces the
//! engine with one of another build while the daemons serve on. The
//! interfaces between them are therefore Protobuf schemas that change only by
//! additions (`process.proto`, `request.proto`), compiled into this crate:
//!
//! - [`process`]: how daemons and engine processes start, stop and supervise
//!   the processes of a deployment.
//! - [`request`]: what the leader daemon submits to an engine process and the
//!   events it receives back, as the Rust values both ends work with.
//! - [`report`]: the schedulers' statistics an engine reports to its daemon.
//! - [`checkpoint`]: the root file that states a checkpoint's format and architecture, which
//!   the leader classifies a launch by and its engines open it by, and the locks of the sources a
//!   deployment's checkpoints resolved to, which a launch carries and a revision records.
//! - [`admin`]: the fields of the observation rows a node's admin API responds, JSON, which
//!   the daemon writes and its clients (an operator's tools, a harness) read.
//!
//! Each connection opens with a hello exchange in which the peer states the
//! window of versions of the engine interface it speaks, the daemon agrees on
//! the newest version both speak ([`ENGINE_INTERFACE`], [`agree`]) and states
//! it in its welcome, and a peer whose window shares no version with the
//! daemon's is refused with a typed refusal that names both windows. The
//! workspace's one connection (`service::Connection`) carries the messages,
//! one frame each, over a Unix socket on one node or TCP
//! between nodes: every envelope of the interfaces implements
//! `service::Message` here.

// The reload derive names its trait by the crate's path (`::proto::reload`), which this crate's own
// configuration structures reach through this alias.
extern crate self as proto;

pub mod admin;
pub mod buckets;
pub mod checkpoint;
pub mod config;
pub mod histogram;
pub mod media;
pub mod reload;
pub mod replay;
pub mod report;
pub mod request;
pub mod series;
mod storage_settings;
pub mod tensor;

pub use media::{MappedMedia, MediaReceiver};

/// Shared wire messages imported by `process.proto` and `request.proto` (`common.proto`).
#[allow(clippy::all, reason = "code generated from the schema")]
pub mod common {
    include!(concat!(env!("OUT_DIR"), "/hlse.common.rs"));
}

/// The messages of the process interface (`process.proto`).
#[allow(clippy::all, reason = "code generated from the schema")]
pub mod process {
    include!(concat!(env!("OUT_DIR"), "/hlse.process.rs"));
    pub use crate::common::{GraphOptions, VersionRefusal};
}

/// The versions of the engine interface this build speaks: the process and request messages an
/// engine exchanges with its daemon and a daemon with its members (this crate's schemas), and
/// those a daemon's hot restart hands its successor inside its handoff (the records and events of
/// the responses in flight, `backends/daemon/src/node/handoff/`).
///
/// A peer states the window in its hello and the daemon serves it in the newest version both
/// speak ([`agree`]), refusing a peer whose window shares none with a typed refusal that names
/// both windows (`process::refusal::Reason::Version`, `request::wire::refusal::Reason::Version`).
/// An engine process speaks the version its first hello agreed on every link for its whole life
/// ([`Version`]), so a hot restart's successor that speaks it serves on with the same processes.
/// A daemon starts its engines from its own image, so an engine it starts speaks its window; an
/// engine a daemon of an earlier image started goes on speaking the version its hello agreed,
/// which a daemon that moved to a new image must speak to serve on with it.
///
/// The window's versions are one schema: every version changes the messages only by additions,
/// as Protobuf's rules for compatible changes state them (a new field number, oneof member or
/// enum value; never a renumbered, retyped or reused one). The newest version is raised by each
/// change of the messages a receiver must act on; a sender uses what a version added only on a
/// connection whose agreed version has it. The window holds at least the previous release's
/// version and the current one: raising the newest keeps the oldest, and a later change raises
/// the oldest past a version once no release that serves needs it, removing every handling of
/// the versions it passes (a version check `agreed >= V` whose `V` is the new oldest, a handler
/// of a message the window no longer holds).
///
/// The engine's other interfaces have windows of their own, each agreed at that interface's
/// hello: the Storage Server's protocol (`storage::protocol::VERSIONS`) at the Storage Server,
/// the buffer pool's runtime interface (`storage::runtime::VERSIONS`) when a session opens.
pub const ENGINE_INTERFACE: service::Versions = service::Versions::new(FETCH, EPOCH_SLOTS);

/// The version of the engine interface in which the handler of an admin request reads the
/// observation store's tables through cursors, a message of rows at a time (`Fetch`,
/// `FetchResponse`), instead of whole within its `HandleBytes`, which a table larger than a
/// message cannot cross; and in which a handler's response longer than a message crosses in parts
/// (`ResponsePart`). On a connection that agreed on an earlier version the request carries the
/// tables (`HandleBytes::stats_json`, `HandleBytes::events_json`), and a response longer than a
/// message is refused.
pub const FETCH: u32 = 20;

/// The version of the engine interface in which `TuneControllers` answers with what every
/// controller it asked returned (`ControllerDecision::answers`) and when the next is due
/// (`ControllerDecision::next_ns`), and asks, without a trial, only the controllers whose period
/// has elapsed. An engine whose connection agreed on an earlier version asks every controller
/// and answers with the first one, in key order, that returned options
/// (`ControllerDecision::controller`, `proposed`).
pub const CONTROLLER_ANSWERS: u32 = 21;

/// The version of the engine interface in which `TuneControllers` lends the controllers the
/// deployment's lifecycle events recorded since the previous call that lent events
/// (`TuneControllers::events`, which `controller::events()` returns), and a call that lends events
/// asks every controller. An engine whose connection agreed on an earlier version is lent no
/// events.
pub const CONTROLLER_EVENTS: u32 = 22;

/// The version of the engine interface in which a program's modules are named by their digests
/// alone on an engine's request link: `ProgramApplied` and `ApplyProgram` carry each module's
/// device slice and no bytes (`BuiltModule::wasm` empty), and an engine handed a program loads
/// each module by its digest from its host's sealed module cache, or builds it from its node's
/// copy of the source, and refuses the program when its node holds neither. A module of several
/// megabytes then never shares the link that carries the engine's token events. An engine whose
/// connection agreed on an earlier version answers with the bytes, and an engine of an earlier
/// version that is handed none builds the module as it builds one it is not handed.
pub const MODULES_BY_DIGEST: u32 = 23;

/// The version of the engine interface in which the leader daemon hands each engine the buckets
/// of the deployment's time series its observation store holds (`EngineCommand::series`,
/// `Series`), which the engine keeps and lends its packages (`hlse::stats`). An engine whose
/// connection agreed on an earlier version is handed no series, and its packages read none.
pub const SERIES: u32 = 24;

/// The version of the engine interface in which the leader daemon holds the records of background
/// requests (video jobs): a handler's response may ask for an operation on them
/// (`HandledBytes::job`: create, retrieve, list, cancel, content), which the daemon serves from
/// its records and has the handler respond to through `FormatJob`. An engine whose connection
/// agreed on an earlier version answers a background request and every operation on a record
/// `501`.
pub const JOBS: u32 = 25;

/// The version of the engine interface in which an engine's packages dial outbound connections
/// through the leader daemon (`process::Report::dial`, `send`, `receive`, `hangup`, answered by
/// `process::Command::dialed`, `sent`, `received`, `hung_up`), which carries them over its
/// `Connections` machine to the addresses of `server_config.egress`. An engine whose process link
/// agreed on an earlier version asks for none, and its packages' dials fail.
pub const CONNECTIONS: u32 = 26;

/// The version of the engine interface in which every generation command names the update that
/// sends it (`Prepare`, `Switch`, `Commit`, `Rollback`: `update`) and every report such a command
/// causes echoes it (`Prepared`, `PrepareFailed`, `Switched`, `RolledBack`: `update`), so that an
/// update takes no report an earlier update's command caused. An engine whose connection agreed
/// on an earlier version states no update (0), and its reports are taken as the update's in
/// flight.
pub const UPDATE_TAGS: u32 = 27;

/// The version of the engine interface in which a request may be a media generation request
/// (`Request::media`, `MediaRequest`): the record a model's processor lowered from a video
/// request, its conditions' containers carried with its `Submit` as descriptors (one host) or
/// `condition_part`s (another host), in condition order. The leader daemon submits a media
/// request only to an engine whose connection agreed on this version; an engine of an earlier one
/// answers every video request `501`.
pub const MEDIA_REQUESTS: u32 = 28;

/// The version of the engine interface in which the daemon hands a `HandleBytes` no rows of its
/// observation store and reads none of its request: the handler of every request reads what it
/// needs through cursors (`Fetch`), over the tables the request's listener admits (`stats` and
/// `events` on the admin socket, `metrics`, the series the deployment exports at `/metrics`, on
/// every listener). On a connection that agreed on an earlier version the daemon hands a request
/// whose target is `/metrics` the exported series (`HandleBytes::stats_json`).
///
/// The window's oldest version is [`FETCH`]: no release serves an engine of an earlier one, so
/// the store's rows never cross whole within a request (`HandleBytes::events_json`, reserved).
pub const METRICS: u32 = 29;

/// The version of the engine interface in which an update's trial thresholds and comparison
/// tolerance are the `trial` controller package's own parameters (`packages/controllers/trial`):
/// the leader daemon publishes a trial's readings as the deployment's series
/// (`hlse::controller::TRIAL_*`, handed over as [`SERIES`] states), `TuneControllers` lends
/// no series of its own (its field 5 reserved), and `Tune` carries no comparison tolerance (its
/// field 28 reserved). An engine whose connection agreed on an earlier version reads its trial's
/// thresholds from controller options the daemon no longer states and its readings from a field
/// the daemon no longer sends: its trial controller judges a trial by a lost target alone, and a
/// preparation's comparison by its default tolerance.
pub const TRIAL_SERIES: u32 = 30;

/// The version of the engine interface in which a member daemon runs the deployment's processes
/// under a lease the leader grants it (Gray and Cheriton's leases): the leader's welcome states the
/// lease (`process::Welcome::lease_ms`), the member sends a heartbeat every tenth of it
/// (`process::Heartbeat`), which the leader renews (`process::Renewal`), and a member a third of
/// whose lease passed since it sent its last renewed heartbeat ends every process it runs. A
/// lost member's launches are therefore ended once the whole lease has passed since the leader
/// last heard it, and a stop of them is replied to as their end then. The launches of a member
/// whose connection agreed on an earlier version stay in doubt for as long as the leader serves.
pub const LEASES: u32 = 31;

/// The version of the engine interface in which the leader daemon asks an engine's controllers
/// what a target engine lost once an epoch update's switch began makes of the update
/// (`ReadTargetLost`, answered by `TargetLostStated`: `hlse::controller::TargetLost`), as it
/// applies the update, and the updater starts a lost target again only when they state
/// `Relaunch`. An engine whose connection agreed on an earlier version is not asked, and a lost
/// target rolls its update back.
pub const TARGET_LOST: u32 = 32;

/// The version of the engine interface in which the daemon numbers the generation a `Prepare`
/// asks for (`process::Prepare::generation`): one past the number of the update that sends it,
/// the same for every engine of the update. Updates are numbered in increasing order and never
/// twice, so no generation number is used twice, a rolled-back generation's included, and a
/// rollback's record of the generations it rolled back names none a later preparation uses. An
/// engine prepares the number it is given and refuses one not above every number it prepared or
/// executes. An engine of an earlier version ignores the number and numbers the generation one
/// past the one it executes, as its reports state; an engine given none, by a daemon of an
/// earlier version, numbers it one past every number it prepared or executes.
pub const GENERATIONS: u32 = 33;

/// The version of the engine interface in which an engine's spans may be of the `handler`
/// process (`service::span::Process::Handler`): the stages its protocol handlers and processors
/// run for a request (`parse`, `fetch`, `template`, `tokenize`, `preprocess`, `detokenize`,
/// `assemble`), named by the trace id the daemon hands with the request's bytes
/// (`HandleBytes::trace`). An engine whose connection agreed on an earlier version leaves them
/// out of every page of `ReadSpans`, whose reader could not decode them.
pub const HANDLER_SPANS: u32 = 34;

/// The version of the engine interface in which a video request's handler asks the leader daemon
/// for the references its request names by URL (`file://` under `media_config.directory`,
/// `http(s)://`), which the daemon resolves under the deployment's media policy
/// (`media_config`) while the handler waits: the handler reports `FetchMedia` as the response to
/// the command it answers, and the daemon answers with `MediaFetched`, whose media ride its frame
/// as descriptors (one host) or precede it as `condition_part`s (another host). On a connection
/// that agreed on an earlier version a reference named by URL is refused `501`, and only `data:`
/// references are read.
pub const MEDIA_URLS: u32 = 35;

/// The version of the engine interface in which the graph options state block verification
/// (`GraphOptions::rejection_sample_method` 2) and how the drafter chooses its drafts
/// (`GraphOptions::draft_sample_method`). An engine of an earlier version refuses a generation
/// that states block verification, which rolls the update back, and reads no draft sample
/// method, so its drafter proposes its argmax, whose verification keeps the target's
/// distribution.
pub const SAMPLED_DRAFTS: u32 = 36;

/// The version of the engine interface in which the request slots keep the distributions their
/// proposed drafts were drawn from, where the deployment's drafter draws its drafts
/// (`GraphOptions::draft_sample_method` probabilistic) under a rule that judges them by those
/// distributions: a model states them with its proposal (`hlse::model::Proposal::drawn_from`),
/// the commit installs them beside the proposal in the slot, and the next verification's forward
/// is lent them in place with each token's row of them (`hlse::model::Batch::draft`,
/// `draft_rows`). They come out of the memory the engine gives its cache. A model package built
/// for an engine of an earlier version is lent neither and states none.
pub const DRAFT_DISTRIBUTIONS: u32 = 37;

/// The version of the engine interface in which the graph options name the drafter released as a
/// checkpoint of its own (`GraphOptions::drafter`, `speculative_config.model` and `model_dir`),
/// which a kernel generation's model opens as its checkpoint's `drafter` component. A leader
/// sends a generation only to engines of its own build, which speak this version; an engine of
/// an earlier version reads no drafter and drafts with the one its checkpoint carries.
pub const DRAFTER_CHECKPOINTS: u32 = 38;

/// The version of the engine interface in which a leader hands leadership of a deployment over to
/// another joined node (`process::ToMember::handover_part`, `process::ToMember::redirect`,
/// `process::FromMember::handover_reply`, `process::FromMember::handover_done`,
/// `process::Hello::handover_query`, `process::Welcome::handover_status`) and an engine re-attaches
/// its process interface alongside its request interface (`request::wire::Attach::process`).
pub const HANDOVER: u32 = 39;

/// The version of the engine interface in which an engine's packages listen for inbound
/// connections on the leader's node (`process::Report::listen`, `accept`, `unlisten`, answered by
/// `process::Command::listened`, `accepted`, `unlistened`): a publisher that binds its socket, as
/// a ZMQ PUB or ROUTER that subscribers dial does. An engine whose process link agreed on an
/// earlier version asks for none, and its packages' listens fail.
pub const LISTENERS: u32 = 40;

/// The version of the engine interface in which a leader daemon states its exec to its members
/// before it executes its next image (`process::ToMember::leader_exec`, `process::LeaderExec`),
/// with the exec's deadline: the member holds its lease through the exec, which renews none of
/// its heartbeats, and still ends its processes once the deadline passes with no renewal from
/// the next image. A member whose connection agreed on an earlier version is stated nothing, and
/// its lease runs out a third of the lease after the exec began unless the next image renewed it
/// by then.
pub const LEADER_EXEC: u32 = 41;

/// The version of the engine interface in which an engine writes the events one scheduler output
/// produced for one request as one frame (`request::wire::from_engine::Kind::Events`), which the
/// daemon hands that request's consumer as one unit: a decode step's tokens, their scores and a
/// terminal that follows them reach the response together, and the response formats them as one
/// event. An engine whose request link agreed on an earlier version writes each event as a frame
/// of its own (`Kind::Event`), which the daemon takes as a unit of one event.
pub const STEP_EVENTS: u32 = 42;

/// The version of the engine interface in which the leader daemon holds a serving engine's shadow
/// sanitizer ended while an epoch update prepares (`request::wire::HoldSanitizer`): before any target
/// of the update starts, every serving engine ends its sandbox and answers once its processes
/// exited, so the target's sandbox and start take device memory the predecessor's sandbox no
/// longer holds; an update that ends with the serving engines serving on (abandoned or rolled
/// back) releases the hold, and each engine starts its sandbox again. An engine whose link agreed
/// on an earlier version is not asked, and its sandbox stays resident through the update.
pub const SANITIZER_HOLDS: u32 = 43;

/// The version of the engine interface in which each node's supervisor keeps one resident
/// `hlse engine` host process per build and multiplexes same-build epochs inside it over a local
/// Unix socketpair (`HOST_CONTROL_OPTION`, `process::ToHost`, `process::FromHost`), passing
/// `EngineArgs` sealed memfds and optional reserved world listeners by `SCM_RIGHTS`. Cross-build
/// upgrades and earlier engine builds that do not speak this version continue to start in
/// separate OS processes.
pub const EPOCH_SLOTS: u32 = 44;

/// The version of the engine interface a peer of the window `spoken` agrees on with a peer
/// whose hello states `oldest` and `newest` ([`process::Hello`], [`request::wire::Hello`]): the
/// newest both speak.
///
/// # Errors
///
/// [`Disagreement`] when the windows share no version (a hello that states no version at all
/// shares none).
pub fn agree(oldest: u32, newest: u32, spoken: service::Versions) -> Result<u32, Disagreement> {
    service::Versions::stated(oldest, newest)
        .and_then(|offered| offered.agree(spoken))
        .ok_or(Disagreement {
            oldest,
            newest,
            spoken,
        })
}

/// A hello whose window shares no version of the engine interface with the window a daemon
/// speaks: the hello's versions as it stated them, and the daemon's window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Disagreement {
    oldest: u32,
    newest: u32,
    spoken: service::Versions,
}

/// The version of the engine interface a peer that offered `offered` in its hello speaks with
/// the daemon whose welcome states `version` ([`process::Welcome::version`],
/// [`request::wire::Welcome::version`]): that version, or the offer's oldest when the welcome
/// states none, as a daemon of one version accepts it.
///
/// # Errors
///
/// When the welcome states a version the offer does not hold: the daemon broke the agreement.
pub fn agreed(offered: service::Versions, version: u32) -> Result<u32, String> {
    match version {
        0 => Ok(offered.oldest()),
        version if offered.speaks(version) => Ok(version),
        version => Err(format!(
            "the daemon welcomed versions {offered} of the engine interface in version {version}"
        )),
    }
}

/// The one version of the engine interface an engine process speaks once its first hello agreed
/// on it: every later hello of the process (its process link, an attachment to a hot restart's
/// successor) offers it alone, so the process speaks one version on all its links, whichever
/// daemon serves them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Version(pub u32);

impl Version {
    /// The window a later hello of the process offers: its agreed version alone.
    pub fn offer(self) -> service::Versions {
        service::Versions::one(self.0)
    }
}

impl From<Disagreement> for common::VersionRefusal {
    fn from(disagreement: Disagreement) -> Self {
        Self {
            offered: disagreement.oldest,
            spoken: disagreement.spoken.newest(),
            offered_newest: disagreement.newest,
            spoken_oldest: disagreement.spoken.oldest(),
        }
    }
}

impl common::VersionRefusal {
    /// Formats this refusal naming the peer role (`"peer"` or `"engine"`).
    fn write_for(&self, role: &str, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let window = |oldest: u32, newest: u32| match service::Versions::stated(oldest, newest) {
            Some(window) => window.to_string(),
            None => format!("{oldest} to {newest}"),
        };
        let spoken_oldest = if self.spoken_oldest == 0 {
            self.spoken
        } else {
            self.spoken_oldest
        };
        let offered = window(self.offered, self.offered_newest);
        let spoken = window(spoken_oldest, self.spoken);
        write!(
            formatter,
            "the {role} speaks versions {offered} of the engine interface and the daemon \
             {spoken}, which share none"
        )
    }
}

impl process::Refusal {
    /// The refusal of a peer whose hello's window shares no version with the daemon's.
    pub fn of_versions(disagreement: Disagreement) -> Self {
        Self {
            reason: Some(process::refusal::Reason::Version(disagreement.into())),
        }
    }

    /// A refusal for `reason`.
    pub fn because(reason: process::refusal::Reason) -> Self {
        Self {
            reason: Some(reason),
        }
    }
}

/// The longest hello or welcome a peer may send: one states versions, a build and the identity
/// of the peer, a few hundred bytes, and a longer one is a corrupt stream.
const HANDSHAKE_BYTES: usize = 64 << 10;

/// The longest other message a peer of the interfaces may send. The largest are a submission,
/// which carries a request as the daemon's HTTP server admitted it (its body limit is 64 MiB),
/// and a launch, which carries a deployment's configuration; media cross by descriptor or in
/// parts. A longer length is a corrupt stream.
const MESSAGE_BYTES: usize = 64 << 20;

/// The bytes of the spans one reply of a read of spans carries (`service::span::page`): an
/// engine's `Spans` and a node's `NodeSpans`, half of what a message takes, which leaves the rest
/// to the envelope. A read takes as many pages as its spans fill.
pub const SPAN_PAGE_BYTES: usize = MESSAGE_BYTES / 2;

/// The bytes of rows one response to a fetch of a cursor carries (`FetchResponse::rows`): half of
/// what a message takes, which leaves the rest to the envelope. A row longer than that still goes
/// alone, so a cursor always moves on.
pub const FETCH_MAX_BYTES: usize = MESSAGE_BYTES / 2;

/// The rows one response to a fetch of a cursor carries at most (`FetchResponse::rows`), as SQL's
/// `FETCH FORWARD n` and JDBC's fetch size bound a cursor's batch by rows. The handler that reads a
/// cursor gets its whole budget back with each batch (`registry::replenish_budget`), so what it may
/// do with one batch is bounded per row: at the 20 billion instructions of a model module's call
/// (`registry::Budget::MODEL`), a batch of this many rows leaves each row about 600,000, eight
/// times what a `GROUP BY name, labels` over the per-expert counter's rows takes (about 70,000 a
/// row).
/// [`FETCH_MAX_BYTES`] alone would let a batch of narrow rows hold several times as many.
pub const FETCH_MAX_ROWS: usize = 32_768;

impl std::fmt::Display for process::Refusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use process::refusal::Reason;

        match &self.reason {
            Some(Reason::Version(version)) => version.write_for("peer", formatter),
            Some(Reason::Unserved(_)) => {
                formatter.write_str("the peer is not one this socket serves")
            }
            Some(Reason::RankTaken(rank)) => write!(formatter, "node rank {rank} is taken"),
            Some(Reason::Unnumbered(_)) => formatter.write_str(
                "a process link states no engine number: no command could be addressed to it",
            ),
            Some(Reason::Linked(engine)) => write!(
                formatter,
                "engine {engine} already has the link this connection states"
            ),
            None => formatter.write_str("the daemon refused the peer and stated no reason"),
        }
    }
}

impl std::error::Error for process::Refusal {}

impl request::wire::Refusal {
    /// The refusal of an engine whose hello's window shares no version with the daemon's.
    pub fn of_versions(disagreement: Disagreement) -> Self {
        Self {
            reason: Some(request::wire::refusal::Reason::Version(disagreement.into())),
        }
    }
}

impl std::fmt::Display for request::wire::Refusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use request::wire::refusal::Reason;

        match &self.reason {
            Some(Reason::Version(version)) => version.write_for("engine", formatter),
            Some(Reason::Engine(engine)) => write!(
                formatter,
                "engine {} connected on the link of engine {}",
                engine.stated, engine.expected
            ),
            None => formatter.write_str("the daemon refused the engine and stated no reason"),
        }
    }
}

impl std::error::Error for request::wire::Refusal {}

/// Implements the workspace's connection codec for each envelope of the
/// interfaces: its Protobuf encoding as one frame's payload, of at most
/// `$bytes` bytes.
macro_rules! envelopes {
    ($bytes:expr => $($message:ty),* $(,)?) => {
        $(
            impl service::Message for $message {
                const MAX_BYTES: usize = $bytes;

                fn encode(&self) -> std::io::Result<Vec<u8>> {
                    Ok(prost::Message::encode_to_vec(self))
                }

                fn decode(payload: &[u8]) -> std::io::Result<Self> {
                    <Self as prost::Message>::decode(payload).map_err(|error| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("undecodable message: {error}"),
                        )
                    })
                }
            }
        )*
    };
}

envelopes!(
    HANDSHAKE_BYTES =>
    process::Hello,
    process::Welcome,
    request::wire::Hello,
    request::wire::Welcome,
);

envelopes!(
    MESSAGE_BYTES =>
    process::Upstream,
    process::Downstream,
    process::ToMember,
    process::FromMember,
    process::ToHost,
    process::FromHost,
    request::wire::ToEngine,
    request::wire::FromEngine,
    request::wire::Artifact,
    request::wire::MediaPart,
);

/// Default host address an admin listener binds when none is configured.
pub const DEFAULT_ADMIN_HOST: &str = "127.0.0.1";

/// Environment settings inherited by every engine process the daemon spawns, before CUDA or NCCL
/// initializes in the child:
///
/// - `CUDA_MODULE_LOADING=EAGER`: avoids lazy context synchronization during concurrent collectives.
/// - `NCCL_RUNTIME_CONNECT=0`: connects peers up front before device storage is reserved.
/// - `NCCL_GRAPH_REGISTER=0`: routes captured collectives through NCCL buffers so graph-pool
///   sleep/wake remapping stays valid.
pub const ENGINE_RUNTIME_ENV: [(&str, &str); 3] = [
    ("CUDA_MODULE_LOADING", "EAGER"),
    ("NCCL_RUNTIME_CONNECT", "0"),
    ("NCCL_GRAPH_REGISTER", "0"),
];

/// The command of the `hlse` executable that serves an engine process: a node's daemon starts
/// every engine as this command of its own image, followed by the engine's launch
/// ([`LAUNCH_OPTION`]) and its lifeline ([`LIFELINE_OPTION`]).
pub const ENGINE_COMMAND: &str = "engine";

/// The command-line option that names a supervised process's lifeline: the
/// descriptor number, inherited from the daemon that supervises the process, of
/// the read end of a pipe whose write end that daemon holds. The daemon appends
/// it to every process's command line; an engine ends once the pipe does.
pub const LIFELINE_OPTION: &str = "--lifeline";

/// The command-line option that names an engine process's launch: the descriptor number,
/// inherited from the daemon that starts the process, of a sealed anonymous file that holds the
/// process's [`config::EngineArgs`] (JSON). The process reads it whole as it starts.
pub const LAUNCH_OPTION: &str = "--launch";

/// The command-line option that names a resident engine host's local Unix socketpair with its
/// supervising daemon (`process::ToHost` / `process::FromHost`), used to multiplex same-build
/// `EpochSlot`s inside one `hlse engine` OS process via `SpawnEpoch` and `StopEpoch`.
pub const HOST_CONTROL_OPTION: &str = "--host-control";

/// The worker group of the Storage Server scope under which an engine's shadow sandbox publishes
/// its baseline on a host, for the epoch that succeeds the engine's: the scope's rank is the
/// first rank the epoch places on the host. A claim of the epoch names it beside its ranks'
/// scopes, so the baseline is retained as long as the epoch is on the host. A `.` keeps it apart
/// from every worker group's identity (`config::WorkerGroupId`).
pub const SANITIZER_BASELINE_GROUP: &str = "sanitizer.baseline";

/// The build this crate is compiled in: the package version, then `+` and a
/// digest of the workspace sources every artifact of the build is compiled
/// from, as a daemon's registration states it.
pub const BUILD: &str = concat!(env!("CARGO_PKG_VERSION"), "+", env!("HLSE_SOURCE_DIGEST"));

/// The build of the engine processes this crate's executable starts: the package version, then
/// `+` and a digest of the sources an engine runs, the workspace's crates but the daemon's, the
/// command line's and the packages, which the engines build into modules from their sources. An
/// engine states it at its hello and an epoch records it (`config::EngineConfig::executable`):
/// an executable whose engine code is unchanged starts engines of the serving epoch's build, so
/// a change of the daemon alone, or of a package alone, starts no epoch.
pub const ENGINE_BUILD: &str = concat!(env!("CARGO_PKG_VERSION"), "+", env!("HLSE_ENGINE_DIGEST"));

/// The workspace this crate is compiled in, as Cargo locates it: the root the
/// build's digest covers. Tests that read files another package of the
/// workspace owns, such as the deployment files under `configs/`, join their
/// paths to it, and a development build serves it as its sysroot's live source
/// (`builder::sysroot`); an installed executable never reads it.
pub const WORKSPACE: &str = env!("HLSE_WORKSPACE");
