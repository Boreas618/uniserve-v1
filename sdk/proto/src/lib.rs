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
    pub use crate::common::{Fault, FaultKind, GraphOptions, VersionRefusal};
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
pub const ENGINE_INTERFACE: service::Versions =
    service::Versions::new(EPOCH_SLOTS, COLLECTIVE_LEASE);

/// The version of the engine interface in which each node's supervisor keeps one resident
/// `hlse engine` host process per build and multiplexes same-build epochs inside it over a local
/// Unix socketpair (`HOST_CONTROL_OPTION`, `process::ToHost`, `process::FromHost`), passing
/// `EngineArgs` sealed memfds and optional reserved world listeners by `SCM_RIGHTS`. Cross-build
/// upgrades and earlier engine builds that do not speak this version continue to start in
/// separate OS processes.
pub const EPOCH_SLOTS: u32 = 44;

/// The version of the engine interface in which the leader daemon re-evaluates active generation
/// requests after a committed `UpdateKind::Program` swap through `request::wire::Route::held` and
/// updates their `transfer` handoff policy on the serving engines through
/// `request::wire::SetTransfer` (`EngineCommand::set_transfer`). An engine whose request link
/// agreed on an earlier version is sent neither `Route::held` nor `SetTransfer`.
pub const LIVE_TRANSFER: u32 = 45;

/// The version of the engine interface in which the leader daemon asks the serving engine, before
/// it plans an update whose modules change, which weights the model of the target's modules reads
/// that the serving ranks do not hold (`request::wire::ReadAddedWeights`,
/// `request::wire::AddedWeights`): modules that read other weights change the epoch's weights,
/// and the update is planned as an epoch. An engine whose request link agreed on an earlier
/// version is not asked: the daemon cannot tell whether the modules keep the epoch's weights, and
/// plans the update as an epoch, which is right for any change.
pub const ADDED_WEIGHTS: u32 = 46;

/// The version of the engine interface in which engines and the leader daemon exchange
/// cluster-wide GPU collective execution leases (`process::Upstream::collective_lease` /
/// `process::Downstream::collective_lease`) over the process link, backed by the Verus-verified
/// `hlse_core::graph_lease::CollectiveLease` arbiter so overlapping multi-GPU collective groups
/// across epochs, hosts, processes, and cross-process sanitizers never enter GPU AB-BA deadlock.
pub const COLLECTIVE_LEASE: u32 = 47;

/// The version of the engine interface a peer of the window `spoken` agrees on with a peer
/// whose hello states `oldest` and `newest` ([`process::Hello`], [`request::wire::Hello`]): the
/// newest both speak.
///
/// # Errors
///
/// [`VersionMismatch`] when the windows share no version (a hello that states no version at all
/// shares none).
pub fn agree(oldest: u32, newest: u32, spoken: service::Versions) -> Result<u32, VersionMismatch> {
    service::Versions::stated(oldest, newest)
        .and_then(|offered| offered.agree(spoken))
        .ok_or(VersionMismatch {
            oldest,
            newest,
            spoken,
        })
}

/// A hello whose window shares no version of the engine interface with the window a daemon
/// speaks: the hello's versions as it stated them, and the daemon's window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VersionMismatch {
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

impl From<VersionMismatch> for common::VersionRefusal {
    fn from(disagreement: VersionMismatch) -> Self {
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
    pub fn of_versions(disagreement: VersionMismatch) -> Self {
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
pub const MESSAGE_BYTES: usize = 64 << 20;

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
    pub fn of_versions(disagreement: VersionMismatch) -> Self {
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

/// The command-line option that names a resident engine process's local Unix socketpair with its
/// supervising daemon (`process::ToHost` / `process::FromHost`), used to multiplex same-build
/// epochs inside one `hlse engine` OS process via `SpawnEpoch` and `StopEpoch`.
pub const HOST_CONTROL_OPTION: &str = "--host-control";

/// The worker group of the Storage Server scope under which an engine's Sanitizer publishes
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
/// workspace owns join their paths to it, and a development build serves it as
/// its sysroot's live source (`builder::sysroot`); an installed executable
/// never reads it.
pub const WORKSPACE: &str = env!("HLSE_WORKSPACE");

#[cfg(test)]
mod tests {
    use super::*;

    /// The versions of the engine interface that the crate names, each of which a version check
    /// or a message handler uses.
    const NAMED: [u32; 4] = [EPOCH_SLOTS, LIVE_TRANSFER, ADDED_WEIGHTS, COLLECTIVE_LEASE];

    /// The window holds at least the previous release's version and the current one
    /// ([`ENGINE_INTERFACE`]), and it holds every version the crate names: raising the oldest past
    /// a version removes every handling of that version, so a named version outside the window
    /// would name a version that no peer is served in.
    #[test]
    fn engine_interface_window_holds_two_versions_and_every_named_one() {
        assert!(
            ENGINE_INTERFACE.oldest() < ENGINE_INTERFACE.newest(),
            "the window {ENGINE_INTERFACE} holds a single version"
        );
        for version in NAMED {
            assert!(
                ENGINE_INTERFACE.speaks(version),
                "the named version {version} lies outside the window {ENGINE_INTERFACE}"
            );
        }
    }

    /// A peer that speaks any one version of the window is served in it, a peer that speaks the
    /// whole window and more is served in the newest, and a peer that speaks only versions outside
    /// the window is refused ([`agree`]).
    #[test]
    fn a_peer_agrees_on_the_newest_version_both_speak() {
        let (oldest, newest) = (ENGINE_INTERFACE.oldest(), ENGINE_INTERFACE.newest());

        for version in NAMED {
            assert_eq!(agree(version, version, ENGINE_INTERFACE), Ok(version));
        }
        assert_eq!(agree(oldest - 1, newest + 1, ENGINE_INTERFACE), Ok(newest));
        assert!(agree(oldest - 1, oldest - 1, ENGINE_INTERFACE).is_err());
        assert!(agree(newest + 1, newest + 1, ENGINE_INTERFACE).is_err());
    }
}
