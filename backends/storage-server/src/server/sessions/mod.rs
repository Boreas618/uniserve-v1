//! The server's side of the buffer pools: the sessions of engine epochs.
//!
//! The pools and their queue pairs live on a thread of their own
//! ([`polling`]); the main loop responds to what travels on the socket and runs
//! the pools' tasks on its children.
//!
//! - **Sessions.** An engine's main process, a head of its epoch, opens the
//!   epoch's session ([`Request::Open`]) and gets one queue pair per
//!   scheduler. It opens it only on the host and under its deployment's
//!   current claim, whose token it states in its hello as its workers do,
//!   for an epoch the claim holds; the session is then the opening
//!   connection's, and only that connection grants, withdraws, places remote
//!   ranks of and closes it. The session speaks the server's version of the interface
//!   (`storage::runtime::VERSIONS`), whose window its `Open` states; the pool
//!   refuses any other. The engine closes it ([`Request::Close`]) once its
//!   workers stopped.
//!   When its connection closes first, the session closes only once the
//!   engine's processes have exited and no GPU lists them, the
//!   evidence a shoot-down gathers, never on the connection's close alone:
//!   the processes are the main process and every worker of the epoch the
//!   server knows.
//! - **Where units lie.** A rank states where its part of a device region's
//!   units lies ([`Request::Place`]); the head states it for a rank of
//!   another host, whose tensors that host's Storage Server retains
//!   ([`Request::PlaceRemote`]). A part is named by the rank's index in its
//!   worker group: the ranks of one index, in every group and replica of a
//!   deployment, hold the same share of every unit, so a task matches the
//!   ranks of two memories by it. A host region is one memfd per part,
//!   which the server creates on the host's huge pages when it has them and
//!   admits with the host's storage part by part, as each rank of this host
//!   takes its part ([`Request::HostPart`]): a region whose ranks lie on
//!   several hosts holds on each host only that host's parts, so `Open`
//!   admits nothing of it. A rank of another host has its part on its own
//!   host, which the head's [`Request::PlaceRemote`] for that rank names.
//!   The part of one index on each host is a
//!   host part of its own, which holds the host copies written there: a
//!   rank states the host its part lies on as it would a memory, and the
//!   head states it for a rank of another host, and a task reaches a host
//!   part only where such a place states it. With them a task's runs turn
//!   into the Transfer Server's spans and the connector's pages.
//!
//!   A part is mapped writable by every process that takes it: each rank of
//!   its index, in every epoch that names the region, stores the blocks the
//!   pool hands it device to host into its part and loads them back through
//!   one registration of the whole part with its device, and the Transfer
//!   Server and the connector fill and drain it. A unit that holds a
//!   published block's host copy is therefore writable by each of those
//!   processes as far as memory protection goes; what keeps it unwritten is
//!   the pool's accounting, which hands a rank a unit to store into only
//!   while the unit's block is that rank's private block. Protection does not
//!   reach finer than a registration: a device's copies write a registered
//!   range whatever the process's own mapping allows, so making published
//!   units read-only takes a registration per unit (a unit is one group's page,
//!   no multiple of the huge page the part may lie on) whose protection
//!   follows its block's state in every process that maps the part, on
//!   devices that support read-only host-memory registration at all, or
//!   stores that only the server's Transfer Server writes. Neither exists. The
//!   whole storages that hold published content alone, the host copies of an
//!   epoch's weights, are sealed read-only ([`super::moves`]).
//! - **Segments.** The head grants a device region's memory space the
//!   segments the engine's ranks created, a run of consecutive ones at once
//!   ([`Request::Grant`]), and withdraws one before they release it
//!   ([`Request::Withdraw`]); `Open`'s response states each region's segment
//!   table.
//! - **Tasks.** A transfer between worker groups goes to the Transfer
//!   Server as one task of spans, field by field and rank by rank, from each
//!   rank of the memory the content is in to the rank of the same index of
//!   the target memory; a region no rank placed (slot rows, product
//!   buffers) is memory of the ranks' own processes, whose copies move no
//!   bytes. A crossing (`Replicate`) is such a task too, from the run its
//!   block's writer wrote in one main process's product buffer to the
//!   block's run in another's. The spans into a rank of another host run on
//!   that host's Transfer Server, and a source on another host is read from
//!   there ([`hosts`]). A prefetch from the remote store and a put to it go
//!   to the connector as the pages of each part of the host region, a block
//!   of `n` units being `n` pages under keys derived from its key
//!   ([`unit_key`]): a prefetch's into the host parts it fills, a put's from
//!   a host part of each index that holds the copy; the pages of a part on
//!   another host go to that host's connector ([`Request::Pages`]). A task
//!   that cannot reach every part of a unit moves none of it. A child's
//!   report ends the task; a child's loss ends its tasks as failed once its
//!   process has exited, so an end is reported only when nothing touches
//!   the blocks any more. A part on another host ends with that host's
//!   report alone: a part whose helper's connection failed is lost, as is a
//!   part whose Transfer Server, here or there, did not see its copies with
//!   another host end (`TaskStatus::Lost`). A lost part fails its task in
//!   the pool at once, and the task, quarantined once no other part can
//!   report, keeps its blocks held for as long as this process serves, and
//!   across its execs.

mod arena;
mod hosts;
mod imports;
mod placement;
mod polling;
pub(in crate::server) use polling::Grant;
use polling::{HelperNotice, Notice, SessionNotice};
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::os::fd::{AsFd as _, BorrowedFd};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use storage::ServerSettings;
use storage::protocol::{
    Bandwidths, BufferPoolListing, ErrorKind, Event, HOST_RESERVATIONS, Key, PageShape, PeerSecret,
    Priority, RemoteTaskKind, Response, RetainedWeights, Segment, Span, UnitLayout, UnitRun,
};
use storage::runtime::{Medium, Open, RequestId};

use super::holders::SegmentHolders;
use super::succession::{EmptyWitness, MustBeEmpty, Outbox};
use super::{Handling, StorageId, invalid, resource};
use crate::ClientId;
use crate::Secrets;
use crate::buffer_pool::{ClientId as PoolSession, NamedPage, NamedRun, QueueId, Reserved, Revoke};
use crate::timer::Timer;
use hosts::Here;
use placement::{PartHost, Place, one_of_each, part_shape, unit_key};
use polling::HostPart;

#[cfg(doc)]
use storage::protocol::Request;

/// What this host's Transfer Server measured ([`storage::protocol::Request::Measured`]) and the
/// fixed cost of one of its tasks the server timed: what a copy manifest of an import plans by,
/// copying a byte only over a measured link (a lender of another host is reached at the READ
/// rate timed into each importing GPU). Empty while no Transfer Server reported, when no import
/// has a link to copy over.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct CopyCosts {
    pub(super) bandwidths: Bandwidths,
    /// No fixed cost is charged until the transfer service has timed a task.
    pub(super) task_ns: Option<u64>,
}

impl CopyCosts {
    /// Merges the real measured bandwidths a peer Storage Server's `TransferListing` states,
    /// keeping this host's own measurement of any entry both state.
    pub(in crate::server::sessions) fn merge_peer(&mut self, peer: &Bandwidths) {
        let own = &mut self.bandwidths;
        for link in &peer.links {
            if !own.links.iter().any(|existing| existing.link == link.link) {
                own.links.push(link.clone());
            }
        }
        for end in &peer.ends {
            if !own.ends.iter().any(|existing| existing.end == end.end) {
                own.ends.push(end.clone());
            }
        }
        for read in &peer.reads {
            if !own
                .reads
                .iter()
                .any(|existing| existing.destination == read.destination)
            {
                own.reads.push(read.clone());
            }
        }
        for pool in &peer.pools {
            if !own.pools.iter().any(|existing| existing.pool == pool.pool) {
                own.pools.push(pool.clone());
            }
        }
        for row in &peer.rows {
            if !own.rows.iter().any(|existing| existing.class == row.class) {
                own.rows.push(row.clone());
            }
        }
    }
}

/// A task of a pool: the session's queue pair and the request that started it.
pub(super) type PoolTask = (QueueId, RequestId);

/// A session: its deployment and its epoch.
pub(super) type Session = (String, u64);

/// An engine's session: its deployment, its epoch and the launch generation of the engine that
/// opened it. An epoch has a session per engine of it on the host: the serving engine's, its
/// standby's, a lost engine's beside its relaunch's.
pub(super) type Engine = (String, u64, u64);

/// Result of detaching a host region: whether it is now retired, and any host parts released.
pub(super) type DetachedHost = (bool, Vec<(StorageId, u64)>);

/// How [`Sessions::reserve_host`] went on.
pub(super) enum HostReservation {
    /// The reservation stands: the response to the head.
    Reserved(Handling),
    /// The region holds fewer unreserved free units than asked: growing it by the `units` it
    /// lacks adds `bytes` of host memory on this host, which the server admits before it asks
    /// again with those units admitted.
    Grows { units: u32, bytes: u64 },
}

/// The pages of a part of a host region a connector task moves, with the
/// copy of the pool's task each page is of.
type Pages = (Vec<(Key, u32)>, Vec<usize>);

/// Where the parts of a host region lie ([`Sessions::part_hosts`]): how many
/// parts a unit has, and each part known.
type PartHosts = (u32, Vec<PartHost>);

/// An opaque pending notice taken from the buffer pool's thread or a cross-host helper for
/// [`Sessions::prepare_notice`].
pub(super) struct Pending(SessionNotice);

/// Opaque remote transfer spans carried back into [`Sessions::finish_transfer_start`].
pub(super) struct RemoteTransfers(Vec<(String, Vec<(Span, Here)>)>);

/// One local connector pool's pages and copy indices for a buffer pool task.
pub(super) type LocalPages = (u64, Vec<(Key, u32)>, Vec<usize>);

/// The placed device-region runs as a pre-copied ledger snapshot carries them.
pub(in crate::server) type Places = Vec<(Place, placement::Rank)>;

/// The indexed map of placed device-region runs prepared before the switchover boundary.
pub(in crate::server) type PlacesMap = BTreeMap<Place, placement::Rank>;

/// Local child-process work a buffer pool notice asks the server's main loop to execute.
pub(super) enum Dispatch {
    ReclaimSegments(String),
    CancelTransfer(u64),
    Pages {
        number: u64,
        upload: bool,
        local: Vec<LocalPages>,
    },
    Transfer {
        session: Session,
        number: u64,
        priority: Priority,
        local: Option<Vec<Span>>,
        remote: RemoteTransfers,
        /// `(destination_head_client, lender_head_client)` for local buffer-pool imports whose
        /// heads may share one OS `hlse engine` host process (`Event::LocalCopy`).
        local_heads: Option<(ClientId, ClientId)>,
    },
    /// The parts of a retired host region, each as its storage and the pool number the connector
    /// maps it under: the main loop releases them ([`Sessions::make_host_room`]).
    Release(Vec<(StorageId, u64)>),
    /// A helper thread finished reading another host's retained weights and manifests for a
    /// waiting local worker ([`storage::protocol::Request::PeerWeights`]).
    PeerWeights {
        client: ClientId,
        request: u64,
        result: Result<RetainedWeights, (ErrorKind, String)>,
    },
    /// The buffer pool's thread finished a non-blocking head RPC (`Request::Segments`,
    /// `Request::Grant`, `Request::Withdraw`) and delivers its response without having stalled the
    /// server's main `poll(2)` loop.
    PoolReply {
        client: ClientId,
        request: u64,
        response: Response,
    },
    /// The buffer pool lifted an active-writer peer cap for the open engine session `engine`.
    RegionCapLifted {
        engine: Engine,
    },
    /// An unsolicited event pushed to a connected peer Storage Server (`Event::FollowBatch` /
    /// `Event::FollowEnded`).
    PeerEvent {
        peer: ClientId,
        event: Event,
    },
}

/// Connection lifecycle of an engine's buffer-pool session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::server) enum SessionLifecycle {
    /// The opening head connection is still connected.
    Open { head: ClientId },
    /// The opening head disconnected; waiting for the engine's processes to exit and clear all GPUs.
    Closing,
}

/// Unified authoritative state of one engine's buffer-pool session (consolidating open/closing
/// lifecycle, negotiated runtime version, named host regions, and remote rank placements into one
/// record so every engine session is created, transitioned, serialized, and removed atomically).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::server) struct EngineSession {
    pub(in crate::server) pool: PoolSession,
    /// Negotiated buffer-pool runtime interface version (`storage::runtime::VERSIONS`), if any.
    pub(in crate::server) version: Option<u32>,
    pub(in crate::server) lifecycle: SessionLifecycle,
    /// Host regions named by this engine's session.
    pub(in crate::server) host_regions: Vec<String>,
    /// `(part, peer_endpoint)` pairs for this engine's ranks on other hosts
    /// (`Request::PlaceRemote`).
    pub(in crate::server) remote_parts: BTreeSet<(u32, String)>,
}

/// Unified authoritative state of one deployment host region (consolidating unit limits, per-rank
/// backing parts, and pending retirement into one record).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::server) struct HostRegionRecord {
    pub(in crate::server) limit: u32,
    pub(in crate::server) unit_bytes: u64,
    pub(in crate::server) part_bytes: u64,
    /// Retirement was requested while blocks were still held (`Notice::HostRegionRetired`).
    pub(in crate::server) retiring: bool,
    /// Local rank parts created on this host (`Request::HostPart`), indexed by part index.
    pub(in crate::server) parts: BTreeMap<u32, Part>,
    /// Local heads reserve disjoint space in the same active prefix.
    /// The engine's list of region names also includes steady and
    /// remote attachments, neither of which allocates a share here.
    #[serde(default)]
    reservations: BTreeMap<PoolSession, u32>,
    /// The units of a switch-time region's active prefix, as its last attachment left it: the
    /// host memory its parts promise is this prefix, while their address range (`limit`) is
    /// reserved whole. `None` for a region a session's layout opened, whose parts promise their
    /// whole range.
    #[serde(default)]
    active: Option<u32>,
    /// Epoch that newly created this host region before it was committed (`Request::Publish`) or
    /// named by another epoch. Cleared once committed or shared; if that epoch rolls back or fails
    /// host-part admission before any other session names it, the region is retired and released
    /// immediately instead of lingering in `unnamed_host_regions` and poisoning the region name's
    /// unit limit.
    #[serde(default)]
    pub(in crate::server) created_by_epoch: Option<u64>,
    /// Set in memory when `Request::HostPart` admission fails on a newly created uncommitted
    /// region so closing the failed session purges the half-admitted region immediately.
    #[serde(skip)]
    pub(in crate::server) admission_failed: bool,
}

impl HostRegionRecord {
    /// The units whose host memory the region's parts promise: its active prefix, or its whole
    /// range when it states none.
    fn promised_units(&self) -> u32 {
        self.active
            .map_or(self.limit, |active| active.min(self.limit))
    }
}

/// Identity of one lost remote transfer or connector-pages part needed to query explicit peer stop
/// proof (`Request::ConfirmStopped`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::server) struct LostRemotePart {
    pub(in crate::server) endpoint: String,
    pub(in crate::server) epoch: u64,
    pub(in crate::server) kind: RemoteTaskKind,
    /// Peer-assigned task number when `Response::Submitted` arrived before disconnect; `None` if
    /// the connection failed before the peer answered `Submit`/`Pages`.
    pub(in crate::server) task: Option<u64>,
    /// 128-bit unpredictable submission token stamped on the original `Submit`/`Pages` request so
    /// `ConfirmStopped` can reject a delayed submission before its task number is known.
    pub(in crate::server) token: [u8; 16],
}

/// Durable record of a quarantined pool task whose blocks stay held until every lost remote part
/// receives explicit peer stop proof (`Response::TaskStopped { stopped: true }`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::server) struct QuarantinedRecord {
    pub(in crate::server) lost_parts: Vec<LostRemotePart>,
}

/// Complete persistent state of [`Sessions`], serialized as a single whole struct across live
/// switchover.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(in crate::server) struct SessionsState {
    pub(in crate::server) engines: BTreeMap<Engine, EngineSession>,
    pub(in crate::server) host_regions: BTreeMap<(String, String), HostRegionRecord>,
    /// Bytes of one rank's part of a unit of every region (device or host) stated by a session.
    pub(in crate::server) region_part_bytes: BTreeMap<(String, String), u64>,
    /// Host regions no session currently names, oldest first, which retire when new host
    /// storage does not fit what the host admits ([`Sessions::make_host_room`]).
    pub(in crate::server) unnamed_host_regions: Vec<(String, String)>,
    pub(in crate::server) next_task: u64,
    /// Quarantined pool tasks awaiting explicit peer stop proof (`Request::ConfirmStopped`).
    pub(in crate::server) quarantined: BTreeMap<(String, PoolTask), QuarantinedRecord>,
    /// Trial epochs rolled back while a session of theirs was open.
    pub(in crate::server) rolled: BTreeSet<(String, u64)>,
    /// Lender-side borrows opened via `Request::Follow` rather than `Request::Borrow`.
    pub(in crate::server) peer_follow_borrows: BTreeSet<(ClientId, String, u32, u64)>,
    /// Per lend transferred to the session that imports it, by its deployment, lending session
    /// and owner ([`Sessions::transfer_host_lends`]): its importing session and the lender's
    /// ranks of each host region its blocks lie in, as the lender's epoch described their pages
    /// at the transfer. The import of a transferred lend reads them, the lender's epoch having
    /// retired; the record ends with the transfer, when the importer gives the lend back or its
    /// session closes. A record stands only while its transfer does, which no image of a format
    /// before transfers states, so a predecessor's format leaves the table out.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(in crate::server) transferred: BTreeMap<(String, PoolSession, u64), TransferredLend>,
}

/// A lend transferred to the session that imports it, as its import reads it once the lender's
/// epoch retired: the importing session, and per host region the lent blocks lie in, the
/// lender's ranks of that region by part ([`arena::host_rank`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::server) struct TransferredLend {
    pub(in crate::server) importer: PoolSession,
    pub(in crate::server) regions: BTreeMap<String, BTreeMap<u32, placement::Rank>>,
}

impl Default for SessionsState {
    fn default() -> Self {
        Self {
            engines: BTreeMap::new(),
            host_regions: BTreeMap::new(),
            region_part_bytes: BTreeMap::new(),
            unnamed_host_regions: Vec::new(),
            next_task: 1,
            quarantined: BTreeMap::new(),
            rolled: BTreeSet::new(),
            peer_follow_borrows: BTreeSet::new(),
            transferred: BTreeMap::new(),
        }
    }
}

/// Whole-struct switchover boundary payload for [`Sessions`].
#[derive(Serialize, Deserialize)]
pub(in crate::server) struct SessionsBoundary {
    pub(in crate::server) pools: PoolBoundaries,
    pub(in crate::server) state: SessionsState,
    pub(in crate::server) secrets: Vec<(String, PeerSecret)>,
}

/// Transient in-flight work of [`Sessions`] that must be completely empty at a switchover boundary
/// (enforced at compile time via [`MustBeEmpty`] and [`EmptyWitness`]).
#[derive(Default)]
pub(in crate::server) struct SessionsInFlight {
    /// Pool tasks currently running on a child or on another host, by server task number.
    pub(super) running: BTreeMap<u64, Running>,
    /// Tasks of a child whose connection closed, with the child's PID: settled once it exits.
    lost: Vec<(u32, u64)>,
    /// Parts reported `TaskStatus::Lost` by this host's Transfer Server, with its PID.
    lost_here: Vec<(u32, u64)>,
    /// Active imports awaiting peer calibration or off-main-loop copy-manifest planning.
    pending_plans: BTreeMap<u64, imports::PendingImportPlan>,
    /// Peer endpoints currently queried by a `peer-calibration` helper thread.
    pub(super) measuring_peers: BTreeSet<String>,
    /// In-flight `peer-weights` helper threads delivering via [`Sessions::notifier`].
    peer_weights: usize,
    /// In-flight asynchronous buffer-pool RPCs (`Request::Segments`, `Request::Grant`,
    /// `Request::Withdraw`) delivering via [`Notice::PoolReply`].
    pool_queries: usize,
    /// Active receiver-side cross-host streaming follow streams (`Output::FollowRemote`).
    remote_follows: BTreeMap<(String, PoolTask), imports::RemoteFollowState>,
    /// Active `"quarantine-probe"` helper threads awaiting peer `ConfirmStopped` replies.
    probing_quarantined: BTreeMap<(String, PoolTask), hosts::Stop>,
}

impl MustBeEmpty for SessionsInFlight {
    fn is_empty(&self) -> bool {
        let Self {
            running,
            lost,
            lost_here,
            pending_plans,
            measuring_peers,
            peer_weights,
            pool_queries,
            remote_follows,
            probing_quarantined,
        } = self;
        running.is_empty()
            && lost.is_empty()
            && lost_here.is_empty()
            && pending_plans.is_empty()
            && measuring_peers.is_empty()
            && *peer_weights == 0
            && *pool_queries == 0
            && remote_follows.is_empty()
            && probing_quarantined.is_empty()
    }
}

impl SessionsInFlight {
    /// Read-only diagnostic listing every non-empty in-flight sub-table blocking switchover
    /// quiescence, or `None` when completely empty.
    fn summary(&self) -> Option<String> {
        let Self {
            running,
            lost,
            lost_here,
            pending_plans,
            measuring_peers,
            peer_weights,
            pool_queries,
            remote_follows,
            probing_quarantined,
        } = self;
        let mut parts = Vec::new();
        if !running.is_empty() {
            parts.push(format!("running={}", running.len()));
        }
        if !lost.is_empty() {
            parts.push(format!("lost={}", lost.len()));
        }
        if !lost_here.is_empty() {
            parts.push(format!("lost_here={}", lost_here.len()));
        }
        if !pending_plans.is_empty() {
            parts.push(format!("pending_plans={}", pending_plans.len()));
        }
        if !measuring_peers.is_empty() {
            parts.push(format!("measuring_peers={}", measuring_peers.len()));
        }
        if *peer_weights > 0 {
            parts.push(format!("peer_weights={peer_weights}"));
        }
        if *pool_queries > 0 {
            parts.push(format!("pool_queries={pool_queries}"));
        }
        if !remote_follows.is_empty() {
            parts.push(format!("remote_follows={}", remote_follows.len()));
        }
        if !probing_quarantined.is_empty() {
            parts.push(format!("probing_quarantined={}", probing_quarantined.len()));
        }
        (!parts.is_empty()).then(|| format!("sessions({})", parts.join(",")))
    }
}

/// Process-local helper release handles retained for a quarantined task so its remote borrow
/// or `lend-follow` helper releases cleanly (`Request::Return`) once peer stop proof confirms
/// every lost remote part stopped.
struct QuarantineHandles {
    borrow_release: Option<imports::BorrowHandle>,
    follow_stop: Option<hosts::Stop>,
}

/// The server's sessions and what it keeps for the buffer pools.
pub(crate) struct Sessions {
    thread: polling::Thread,
    /// Persistent session, host-region, and quarantine state carried whole-struct across switchover.
    persistent: SessionsState,
    /// Transient in-flight work that must be empty before placing a switchover boundary.
    in_flight: SessionsInFlight,
    /// Process-local helper release handles for quarantined cross-host imports/follows.
    quarantine_handles: BTreeMap<(String, PoolTask), QuarantineHandles>,
    /// Monotonic timer driving periodic `ConfirmStopped` probes for quarantined tasks.
    quarantine_timer: Timer,
    /// A first probe is due immediately. A failed probe waits one configured transfer deadline.
    quarantine_schedule: BTreeMap<(String, PoolTask), Instant>,
    /// The pool number the connector maps the next part under (recomputed on restore above every
    /// restored part's pool number).
    next_pool: u64,
    /// Where the units of the device regions lie, carried in the pre-copy ledger snapshot.
    places: BTreeMap<Place, Arc<placement::Rank>>,
    /// Incremented whenever `places` changes, so pre-copy detects stale snapshots.
    places_version: u64,
    /// Configured transfer deadline for remote helpers.
    transfer_deadline: Duration,
    /// Configured cross-host handoff transports (`storage_config.handoff_transports`).
    transports: Vec<hlse::kv::Transport>,
    /// Deployments' peer secrets shared with admission and remote helpers.
    secrets: Secrets,
    /// Cached peer Transfer Server bandwidth calibrations (ephemeral process-local cache).
    peer_calibrations: BTreeMap<String, Bandwidths>,
    /// Set while a live switchover is converging so active remote follows and quarantine probes
    /// drain gracefully without spawning new helpers.
    draining_remote_follows: bool,
    /// Last `(memory, places_version)` sent to each active lender-side peer follow
    /// `(peer, deployment, session, owner)` so [`Event::FollowBatch`] refreshes `ranks` only when
    /// `places_version` advances (ephemeral process-local cache; empty after switchover forces one
    /// refresh on the next batch).
    follow_rank_versions: BTreeMap<(ClientId, String, u32, u64), (String, u64)>,
    /// Persistent per-`(endpoint, deployment)` multiplexed TCP peer borrow channels (process-local;
    /// cleanly torn down on drop so any remaining quarantined borrows revoke on the lender).
    peer_borrows: imports::PeerBorrowPool,
}

impl Drop for Sessions {
    fn drop(&mut self) {
        for stop in self.in_flight.probing_quarantined.values() {
            stop.stop();
        }
    }
}

/// One rank's part of a host region: the storage that holds it, its bytes
/// of a unit, and the pool number the connector maps it under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::server) struct Part {
    storage: StorageId,
    bytes: u64,
    pool: u64,
}

/// Polling thread boundary payload: each deployment's boundary and its queue-pair [`service::FdTable`]
/// descriptor slot indices.
pub(in crate::server) type PoolBoundaries = (Vec<(String, polling::Boundary)>, Vec<usize>);

/// A pool's task that runs on a child or on another host: its session and
/// the pool's task; the keys of its copies in their order, each with
/// whether every page of it moved so far; and its parts that have not
/// reported, the connector's tasks or the transfers here and on other
/// hosts, with whether every part that reported ended well.
pub(super) struct Running {
    pub(super) session: Session,
    pub(super) task: PoolTask,
    /// `(key, block_tokens, all_parts_moved)` per copy of a connector prefetch/store task;
    /// `block_tokens` comes directly from the class's `Context::Appended { positions }`.
    keys: Vec<(Key, u16, bool)>,
    waiting: usize,
    /// Of the parts `waiting`, those lost on another host with their stop-evidence identities.
    lost_parts: Vec<LostRemotePart>,
    ok: bool,
    /// The task was told to stop: what it has not started, it does not.
    pub(super) stopped: bool,
    /// What stops its transfers on other hosts' Transfer Servers.
    cancels: Vec<hosts::Stop>,
    /// For an import from a lend of another host: returns the lend over its persistent multiplexed
    /// peer borrow channel once the import settles.
    release: Option<imports::BorrowHandle>,
    /// For an import from a lend of this host, the lender's session and owner, whose lend
    /// ends with the task.
    pub(super) lend: Option<(PoolSession, storage::runtime::OwnerId)>,
    /// For an import, when each of its stages ended, which its logs state.
    import: Option<imports::ImportClock>,
}

impl Running {
    pub(super) fn new(session: Session, task: PoolTask, keys: Vec<(Key, u16, bool)>) -> Self {
        Self {
            session,
            task,
            keys,
            waiting: 0,
            lost_parts: Vec::new(),
            ok: true,
            stopped: false,
            cancels: Vec::new(),
            release: None,
            lend: None,
            import: None,
        }
    }
}

/// The buffer pools' thread of a switchover's successor before the boundary: it restores the
/// predecessor's pools from their snapshots and replays their logs as they arrive, and serves
/// them once the sessions restore over it ([`Sessions::restore`]).
pub(crate) struct Restoring {
    thread: polling::Thread,
}

impl Restoring {
    /// The successor's thread, its tasks bounded as `settings` state.
    ///
    /// # Errors
    ///
    /// Fails when the thread cannot start.
    pub(crate) fn start(settings: &ServerSettings) -> io::Result<Self> {
        let limits = crate::buffer_pool::limits(settings);
        Ok(Self {
            thread: polling::Thread::start(limits, settings.transfer_chunk())?,
        })
    }

    /// Restores `deployment`'s pool from the predecessor's snapshot `image` in format `format`.
    ///
    /// # Errors
    ///
    /// Fails when the image does not read as a pool's, or the thread ended.
    pub(crate) fn restore(
        &self,
        deployment: String,
        format: u32,
        image: Vec<u8>,
    ) -> io::Result<()> {
        self.thread
            .call(move |pools| pools.restore(deployment, format, &image))?
    }

    /// Replays a batch of `deployment`'s log.
    ///
    /// # Errors
    ///
    /// Fails when a record does not replay, or the thread ended.
    pub(crate) fn replay(&self, deployment: String, records: Vec<u8>) -> io::Result<()> {
        self.thread
            .call(move |pools| pools.replay(&deployment, &records))?
    }
}

impl Sessions {
    /// No session, and the buffer pool's thread started, its transfers between worker groups
    /// and its puts to the remote store bounded as `settings` states
    /// (`transfer_deadline_s`, `put_deadline_s`).
    pub(crate) fn new(settings: &ServerSettings) -> io::Result<Self> {
        let limits = crate::buffer_pool::limits(settings);
        Self::with(
            polling::Thread::start(limits, settings.transfer_chunk())?,
            settings,
        )
    }

    /// From now on, records the trace of every buffer pool's inputs in the
    /// directory `trace`.
    pub(crate) fn watch_pools(&self, trace: Option<PathBuf>) {
        self.thread.send(move |pools| pools.watch(trace));
    }

    /// Bounds the transfers and puts that start from now on as `settings` state
    /// (`transfer_deadline_s`, `put_deadline_s`): the pools' tasks, and the waits of the helpers
    /// that run them on other hosts.
    pub(crate) fn configure(&mut self, settings: &ServerSettings) {
        self.transfer_deadline = settings.transfer_deadline();
        self.transports = settings.handoff_transports.clone();
        let limits = crate::buffer_pool::limits(settings);
        let maintenance_slice = settings.transfer_chunk();
        self.thread
            .send(move |pools| pools.limit(limits, maintenance_slice));
    }

    /// The descriptor that becomes readable when notices wait from the pool thread or helpers.
    pub(super) fn wake(&self) -> BorrowedFd<'_> {
        self.thread.wake()
    }

    /// The operator's listing of every deployment's buffer pool.
    pub(super) fn listing(&self) -> Vec<BufferPoolListing> {
        self.thread
            .call(|pools| pools.listing())
            .unwrap_or_default()
    }

    /// A peer connection closed: its borrows in every deployment's pool are held from now on by
    /// their revocations, which the returned [`Revoke`]s ask for, by deployment. A closed
    /// connection is no end of the reads its host may still run, so no borrow ends here.
    pub(super) fn peer_gone(&mut self, peer: ClientId) -> Vec<(String, Revoke)> {
        self.persistent
            .peer_follow_borrows
            .retain(|(client, ..)| *client != peer);
        self.follow_rank_versions
            .retain(|(client, ..), _| *client != peer);
        match self.thread.call(move |pools| pools.peer_gone(peer)) {
            Ok(asked) => asked,
            Err(error) => {
                tracing::error!(%error, "the buffer pools' thread ended; no borrow is revoked");
                Vec::new()
            }
        }
    }

    /// The revocation `revoke` of a borrow of `deployment`'s pool is done: nothing can read the
    /// borrowed blocks any more, and the pool releases them.
    pub(super) fn revoked(&self, deployment: &str, revoke: Revoke) {
        let named = deployment.to_owned();
        self.thread.send(move |pools| pools.revoked(&named, revoke));
    }

    /// The deployments' peer secrets, which the server's admission checks and every
    /// conversation of the sessions with another host proves ([`super::peers`]).
    pub(super) fn secrets(&self) -> Secrets {
        self.secrets.clone()
    }

    /// A notifier that wakes the server's main loop with a [`Notice`].
    pub(super) fn notifier(&self) -> polling::Notifier {
        self.thread.notifier()
    }

    /// The units of its region the page `page` of `deployment` covers, as the region's ranks
    /// place them ([`placement::Rank`]): its first unit and its count, of the bytes of one rank's
    /// part of a unit. A page that does not start and end on a unit's boundary covers no whole
    /// units, and the ranks place no bytes of it apart from its neighbours'.
    ///
    /// # Errors
    ///
    /// A region no session of the deployment stated, or a page that covers no whole units.
    pub(super) fn units(&self, deployment: &str, page: &NamedPage) -> Result<NamedRun, String> {
        placement::units(&self.persistent.region_part_bytes, deployment, page)
    }

    /// The tensor byte ranges, on this host, of the pages `pages` of `deployment`'s regions in
    /// the memories `memories` (every memory that maps a region, for none named): per local rank
    /// of each, every field's bytes of the units the page covers, as `(tensor key, location,
    /// first byte, end)` with bytes counted from the tensor's first.
    pub(super) fn run_bytes(
        &self,
        deployment: &str,
        memories: &[String],
        pages: &[NamedPage],
    ) -> Vec<(Key, storage::Location, u64, u64)> {
        placement::run_bytes(
            &self.persistent.region_part_bytes,
            &self.places,
            deployment,
            memories,
            pages,
        )
    }

    /// The head published `epochs` of `deployment`: their updates are committed synchronously on
    /// the buffer-pool thread before `Request::Publish` replies, so every block they committed on
    /// trial is atomically visible to every epoch when the publish returns.
    pub(super) fn commit_updates(&mut self, deployment: &str, epochs: Vec<u64>) {
        if epochs.is_empty() {
            return;
        }
        for ((dep, _), record) in &mut self.persistent.host_regions {
            if dep == deployment
                && record
                    .created_by_epoch
                    .is_some_and(|created| epochs.contains(&created))
            {
                record.created_by_epoch = None;
                record.admission_failed = false;
            }
        }
        let named = deployment.to_owned();
        if let Err(error) = self
            .thread
            .call(move |pools| pools.commit_updates(&named, &epochs))
        {
            tracing::error!(%error, "the buffer pools' thread committed no published epochs");
        }
    }

    /// The head retired `epoch` of `deployment` on trial: its update is
    /// rolled back, and what it made in the buffer pool is evicted once its
    /// last session is closed. Returns any host-region parts of unnamed regions
    /// newly created by `epoch` that were immediately retired and released.
    pub(super) fn roll_back(&mut self, deployment: &str, epoch: u64) -> Vec<(StorageId, u64)> {
        let session = (deployment.to_owned(), epoch);
        let held = self
            .persistent
            .engines
            .keys()
            .any(|(of, at, _)| of == deployment && *at == epoch);
        if held {
            self.persistent.rolled.insert(session);
            return Vec::new();
        }
        let named = deployment.to_owned();
        self.thread
            .send(move |pools| pools.roll_back(&named, epoch));
        self.purge_failed_unnamed_regions(deployment, Some(epoch))
    }

    /// Marks a newly created, uncommitted host region as having failed `Request::HostPart` host
    /// memory admission so closing its session retires and releases its partial parts immediately
    /// instead of parking an oversized limit in `unnamed_host_regions`.
    pub(super) fn mark_host_admission_failed(&mut self, deployment: &str, region: &str) {
        if let Some(record) = self
            .persistent
            .host_regions
            .get_mut(&(deployment.to_owned(), region.to_owned()))
            && record.created_by_epoch.is_some()
        {
            record.admission_failed = true;
        }
    }

    /// Retires and releases unnamed host regions of `deployment` that either failed admission
    /// while uncommitted or were newly created by `rolled_epoch` (a rolled-back candidate epoch),
    /// returning their `(StorageId, pool_id)` pairs for asynchronous `memfd` release.
    fn purge_failed_unnamed_regions(
        &mut self,
        deployment: &str,
        rolled_epoch: Option<u64>,
    ) -> Vec<(StorageId, u64)> {
        let candidates: Vec<String> = self
            .persistent
            .host_regions
            .iter()
            .filter_map(|((dep, region), record)| {
                if dep != deployment || record.retiring {
                    return None;
                }
                let failed = record.admission_failed
                    || (rolled_epoch.is_some() && record.created_by_epoch == rolled_epoch);
                if !failed {
                    return None;
                }
                let still_named = self.persistent.engines.iter().any(|((of, ..), session)| {
                    of == deployment && session.host_regions.contains(region)
                });
                (!still_named).then(|| region.clone())
            })
            .collect();

        let mut released = Vec::new();
        for region in candidates {
            let key = (deployment.to_owned(), region.clone());
            self.persistent
                .unnamed_host_regions
                .retain(|held| *held != key);
            let (named, name) = (deployment.to_owned(), region.clone());
            match self
                .thread
                .call(move |pools| pools.retire_region(&named, &name))
            {
                Ok(true) => {
                    tracing::info!(
                        deployment,
                        region,
                        ?rolled_epoch,
                        "retiring and releasing failed/uncommitted host region immediately"
                    );
                    released.extend(self.release_region(deployment, &region));
                }
                Ok(false) => {
                    if let Some(record) = self.persistent.host_regions.get_mut(&key) {
                        record.retiring = true;
                    }
                }
                Err(error) => {
                    tracing::error!(
                        deployment,
                        region,
                        %error,
                        "the buffer pools' thread did not retire a failed host region"
                    );
                }
            }
        }
        released
    }

    /// Transfers to epoch `to` of `deployment` every lend of epoch `from` that lies in host memory
    /// as a whole and that nothing reads yet ([`polling::Pools::transfer_host_lends`]): the
    /// importing epoch holds those blocks from now on, and `from` no longer waits for the lends
    /// to end. Returns how many lends were transferred.
    ///
    /// Each transferred lend's import reads its blocks after epoch `from` retired, so what
    /// describes their pages is recorded now, while the epoch's places stand: the lender's ranks
    /// of each host region the blocks lie in ([`Self::host_lender_ranks`]), kept with the
    /// transfer ([`SessionsState::transferred`]).
    pub(super) fn transfer_host_lends(&mut self, deployment: &str, from: u64, to: u64) -> usize {
        // Multi-host epochs hold worker ranks' host-region parts on peer Storage Servers whose
        // pools hold no transferred borrow of their own: transferring lends away from `from`
        // would allow `from` to drain and detach peer host parts while importers still need them.
        let spans_peers = self.places.iter().any(|((dep, epoch, ..), rank)| {
            dep == deployment && *epoch == Some(from) && rank.endpoint.is_some()
        });
        if spans_peers {
            return 0;
        }
        let named = deployment.to_owned();
        let moved = match self
            .thread
            .call(move |pools| pools.transfer_host_lends(&named, from, to))
        {
            Ok(moved) => moved,
            Err(error) => {
                tracing::error!(%error, "the buffer pools' thread transferred no lend");
                return 0;
            }
        };
        self.record_transferred(deployment, from, &moved);
        moved.len()
    }

    /// Records, for each lend of epoch `from` of `deployment` transferred to the session that
    /// imports it (`moved`), what its import reads once `from` retired
    /// ([`SessionsState::transferred`]): the lender's ranks of each host region its blocks lie in,
    /// as `from` describes their pages now.
    fn record_transferred(&mut self, deployment: &str, from: u64, moved: &[polling::Transferred]) {
        for lend in moved {
            let key = (deployment.to_owned(), lend.lender, lend.owner.0);
            match self.transferred_layout(deployment, from, lend) {
                Ok(regions) => {
                    let record = TransferredLend {
                        importer: lend.importer,
                        regions,
                    };
                    self.persistent.transferred.insert(key, record);
                }
                // The lend stands transferred, and its import is refused with this reason: the
                // request it hands over computes again in the importing epoch.
                Err(reason) => tracing::error!(
                    deployment,
                    session = lend.lender,
                    owner = lend.owner.0,
                    %reason,
                    "a transferred lend's pages are described by no rank of its lender's epoch"
                ),
            }
        }
    }

    /// The lender's ranks of each host region the blocks of the transferred lend `lend` lie in,
    /// its epoch `epoch` describing their pages in the memory its group addresses.
    fn transferred_layout(
        &self,
        deployment: &str,
        epoch: u64,
        lend: &polling::Transferred,
    ) -> std::result::Result<BTreeMap<String, BTreeMap<u32, placement::Rank>>, String> {
        let memory = lend
            .memory
            .as_deref()
            .ok_or_else(|| "the lend named no memory before its transfer".to_owned())?;
        let mut classes: BTreeMap<&str, BTreeSet<u8>> = BTreeMap::new();
        for (region, class) in &lend.hosted {
            classes.entry(region.as_str()).or_default().insert(*class);
        }
        classes
            .into_iter()
            .map(|(region, classes)| {
                let ranks =
                    self.host_lender_ranks(deployment, (epoch, memory), region, &classes)?;
                Ok((region.to_owned(), ranks))
            })
            .collect()
    }

    /// Withdraws from `deployment`'s pool every table entry that is held by nothing live
    /// ([`polling::Pools::reclaim`]): its granter is not among `holders`' live epochs, and no
    /// live epoch holds storage for its segment. Called whenever the live epochs or the storage
    /// they hold may have shrunk: at a claim, which retires epochs and rolls trials back, and
    /// when a session closes, whose epoch may have been retired while it was open.
    pub(super) fn reclaim(&mut self, deployment: &str, holders: SegmentHolders) {
        let named = deployment.to_owned();
        let reclaimed = self
            .thread
            .call(move |pools| pools.reclaim(&named, &holders.read()));
        if let Err(error) = reclaimed {
            tracing::error!(%error, "the buffer pools' thread reclaimed no table entry");
        }
    }

    /// The epochs of `deployment` with a session of its pool open or waiting for its engine's
    /// processes.
    pub(super) fn session_epochs(&self, deployment: &str) -> BTreeSet<u64> {
        self.persistent
            .engines
            .keys()
            .filter(|(of, ..)| of == deployment)
            .map(|(_, epoch, _)| *epoch)
            .collect()
    }

    fn with(thread: polling::Thread, settings: &ServerSettings) -> io::Result<Self> {
        Ok(Self {
            thread,
            persistent: SessionsState::default(),
            in_flight: SessionsInFlight::default(),
            quarantine_handles: BTreeMap::new(),
            quarantine_timer: Timer::new()?,
            quarantine_schedule: BTreeMap::new(),
            next_pool: 1,
            places: BTreeMap::new(),
            places_version: 0,
            transfer_deadline: settings.transfer_deadline(),
            transports: settings.handoff_transports.clone(),
            secrets: Secrets::default(),
            peer_calibrations: BTreeMap::new(),
            draining_remote_follows: false,
            follow_rank_versions: BTreeMap::new(),
            peer_borrows: imports::PeerBorrowPool::default(),
        })
    }

    /// Records a newly spawned `peer-weights` helper thread delivering via [`Self::notifier`].
    pub(super) fn note_peer_weights_started(&mut self) {
        self.in_flight.peer_weights += 1;
    }

    /// Records completion of one `peer-weights` helper thread.
    pub(super) fn note_peer_weights_finished(&mut self) {
        self.in_flight.peer_weights = self.in_flight.peer_weights.saturating_sub(1);
    }

    /// Records completion of one asynchronous buffer-pool RPC delivered via [`Notice::PoolReply`].
    pub(super) fn note_pool_query_finished(&mut self) {
        self.in_flight.pool_queries = self.in_flight.pool_queries.saturating_sub(1);
    }

    /// Enqueues a pure buffer-pool RPC onto the pool's thread without blocking the server's main
    /// `poll(2)` loop. The result arrives in strict pool-thread FIFO order as [`Notice::PoolReply`]
    /// and is accounted in [`SessionsInFlight::pool_queries`] for live handover quiescence.
    #[track_caller]
    fn dispatch_pool_rpc(
        &mut self,
        (client, request): (ClientId, u64),
        work: impl FnOnce(&mut polling::Pools) -> Response + Send + 'static,
    ) -> Result<Handling, (ErrorKind, String)> {
        let notifier = self.thread.notifier();
        self.thread
            .try_send(move |pools| {
                let response = work(pools);
                notifier.send(Notice::PoolReply {
                    client,
                    request,
                    response,
                });
            })
            .map_err(resource)?;
        self.in_flight.pool_queries += 1;
        Ok(Handling::Held)
    }

    /// Whether no off-main-loop peer helper threads or import planning jobs are currently in
    /// flight.
    #[cfg(test)]
    pub(super) fn peer_weights_idle(&self) -> bool {
        self.in_flight.peer_weights == 0
            && self.in_flight.measuring_peers.is_empty()
            && self.in_flight.pending_plans.is_empty()
    }

    /// Runs `work` on the buffer-pool thread so unit tests can deterministically hold the pool
    /// thread mid-turn while asserting non-blocking main-loop behavior.
    #[cfg(test)]
    pub(in crate::server) fn send_test_pool_work(&self, work: impl FnOnce() + Send + 'static) {
        self.thread.send(move |_| work());
    }

    /// Proves that every transient in-flight table of [`Sessions`] is empty for a switchover
    /// boundary.
    pub(in crate::server) fn prove_empty(&self) -> Option<EmptyWitness<SessionsInFlight>> {
        self.in_flight.prove_empty()
    }

    /// Read-only diagnostic naming which [`SessionsInFlight`] fields are currently non-empty.
    pub(in crate::server) fn in_flight_summary(&self) -> Option<String> {
        self.in_flight.summary()
    }

    /// Descriptor of the quarantine stop-proof probe timer when at least one quarantined task is
    /// waiting for peer stop proof and no switchover drain is active.
    pub(super) fn quarantine_timer(&self) -> Option<BorrowedFd<'_>> {
        (!self.persistent.quarantined.is_empty() && !self.draining_remote_follows)
            .then(|| self.quarantine_timer.as_fd())
    }

    /// Arms or disarms `self.quarantine_timer` to the earliest pending probe time.
    fn arm_quarantine_timer(&self) {
        if self.draining_remote_follows || self.persistent.quarantined.is_empty() {
            self.quarantine_timer.disarm();
            return;
        }
        let next = self
            .quarantine_schedule
            .iter()
            .filter(|(key, _)| !self.in_flight.probing_quarantined.contains_key(*key))
            .map(|(_, due)| *due)
            .min();
        match next {
            Some(due) => {
                let after = due.saturating_duration_since(Instant::now());
                let _ = self.quarantine_timer.arm(after);
            }
            None => self.quarantine_timer.disarm(),
        }
    }

    /// Launches off-main-loop `ConfirmStopped` probe threads for every quarantined task whose
    /// next check is due. Called from `Server::turn` when no switchover is active.
    pub(super) fn probe_due_quarantined(&mut self) {
        if self.draining_remote_follows || self.persistent.quarantined.is_empty() {
            return;
        }
        let fired = self.quarantine_timer.fired();
        let now = Instant::now();
        let due: Vec<(String, PoolTask)> = self
            .quarantine_schedule
            .iter()
            .filter(|(key, due)| {
                **due <= now && !self.in_flight.probing_quarantined.contains_key(*key)
            })
            .map(|(key, _)| key.clone())
            .collect();
        if due.is_empty() {
            if fired {
                self.arm_quarantine_timer();
            }
            return;
        }
        for key in due {
            let Some(record) = self.persistent.quarantined.get(&key) else {
                self.quarantine_schedule.remove(&key);
                continue;
            };
            if record.lost_parts.is_empty() {
                self.reclaim_quarantined(&key);
                continue;
            }
            let parts = record.lost_parts.clone();
            let started = hosts::Stop::new().and_then(|(stop, stop_fd)| {
                hosts::probe_stopped_at(
                    (self.thread.notifier(), self.secrets.clone()),
                    key.clone(),
                    parts,
                    stop_fd,
                    self.transfer_deadline,
                )
                .map(|()| stop)
            });
            match started {
                Ok(stop) => {
                    self.in_flight.probing_quarantined.insert(key, stop);
                }
                Err(error) => {
                    tracing::warn!(
                        deployment = key.0,
                        %error,
                        "cannot start quarantine stop-proof probe thread; retrying later"
                    );
                    self.quarantine_schedule
                        .insert(key, Instant::now() + self.transfer_deadline);
                }
            }
        }
        self.arm_quarantine_timer();
    }

    /// Processes the result of an off-main-loop quarantine stop-proof probe: strips explicitly
    /// confirmed tokens from the task's `lost_parts`, reclaims its pool blocks and helper handles
    /// once every lost remote part proved stopped, or checks the remaining parts after the configured deadline.
    fn quarantine_probed(&mut self, deployment: String, task: PoolTask, confirmed: Vec<[u8; 16]>) {
        let key = (deployment, task);
        self.in_flight.probing_quarantined.remove(&key);
        let Some(record) = self.persistent.quarantined.get_mut(&key) else {
            self.quarantine_schedule.remove(&key);
            self.arm_quarantine_timer();
            return;
        };
        if !confirmed.is_empty() {
            record
                .lost_parts
                .retain(|part| !confirmed.contains(&part.token));
        }
        if record.lost_parts.is_empty() {
            self.reclaim_quarantined(&key);
        } else {
            self.quarantine_schedule
                .insert(key, Instant::now() + self.transfer_deadline);
        }
        self.arm_quarantine_timer();
    }

    /// Releases a quarantined task's local buffer-pool blocks and returns any held remote borrow /
    /// follow helper once explicit peer stop proof confirmed every lost part stopped.
    fn reclaim_quarantined(&mut self, key: &(String, PoolTask)) {
        self.persistent.quarantined.remove(key);
        self.quarantine_schedule.remove(key);
        if let Some(handles) = self.quarantine_handles.remove(key) {
            if let Some(release) = handles.borrow_release {
                release.release(imports::BorrowRelease::Reclaimed);
            }
            if let Some(stop) = handles.follow_stop {
                stop.stop();
            }
        }
        let (deployment, task) = key.clone();
        tracing::info!(
            deployment,
            session = task.0.0,
            request = task.1.0,
            "peer confirmed every lost remote part stopped; reclaiming quarantined buffer pool blocks"
        );
        self.thread
            .send(move |pools| pools.ended(&deployment, task, false));
    }

    /// The current mutation version of `places`, tracked by a handover's pre-copy phase.
    pub(in crate::server) fn places_version(&self) -> u64 {
        self.places_version
    }

    /// A snapshot of every placed device-region rank for a handover's pre-copy phase.
    pub(in crate::server) fn places_snapshot(&self) -> Places {
        self.places
            .iter()
            .map(|(place, rank)| (place.clone(), (**rank).clone()))
            .collect()
    }

    /// Starts carrying the pools to a handover's successor through `outbox`, in image format
    /// `format`, which the successor reads ([`polling::Pools::snapshot`]).
    ///
    /// # Errors
    ///
    /// Fails when a pool has no image or the pools' thread ended.
    pub(crate) fn precopy(&self, outbox: Outbox, format: u32) -> io::Result<()> {
        self.thread
            .call(move |pools| pools.snapshot(outbox, format))?
    }

    /// Gracefully drains all receiver-side cross-host follow helpers and aborts any in-flight
    /// quarantine probes during switchover convergence so no helper thread crosses the boundary
    /// orphaned or stalls boundary placement.
    pub(in crate::server) fn drain_remote_follows(&mut self) {
        if self.draining_remote_follows {
            return;
        }
        self.draining_remote_follows = true;
        self.quarantine_timer.disarm();
        for stop in self.in_flight.probing_quarantined.values() {
            stop.stop();
        }
        self.thread.send(polling::Pools::close_remote_follows);
    }

    /// Re-enables receiver-side cross-host follow helpers and quarantine probes after a refused
    /// switchover.
    pub(in crate::server) fn resume_remote_follows(&mut self) {
        self.draining_remote_follows = false;
        self.arm_quarantine_timer();
    }

    /// Stops the buffer pools' thread at a switchover boundary once [`SessionsInFlight`] is proved
    /// empty (`_empty`), returning the whole-struct [`SessionsBoundary`] (pools, queue-pair fd
    /// slots, persistent session state, and peer secrets); returns `None` while the pool thread
    /// still has active tasks or maintenance.
    ///
    /// # Errors
    ///
    /// Fails when the pools' thread ended or a pool's boundary cannot be placed.
    pub(in crate::server) fn checkpoint_boundary(
        &self,
        _empty: &EmptyWitness<SessionsInFlight>,
        fds: &mut service::FdTable,
    ) -> io::Result<Option<SessionsBoundary>> {
        // Exhaustively destructure every field of `Sessions` so adding a new field forces an
        // explicit switchover classification (serialized in `persistent`, checked in `in_flight`,
        // pre-copied in `places`, or deliberately process-local).
        let Self {
            thread,
            persistent,
            in_flight: _,
            quarantine_handles: _,
            quarantine_timer: _,
            quarantine_schedule: _,
            next_pool: _,
            places: _,
            places_version: _,
            transfer_deadline: _,
            transports: _,
            secrets,
            peer_calibrations: _,
            draining_remote_follows: _,
            follow_rank_versions: _,
            peer_borrows: _,
        } = self;
        let quarantined: BTreeSet<(String, PoolTask)> =
            persistent.quarantined.keys().cloned().collect();
        let transferred: Vec<(String, PoolSession, u64)> =
            persistent.transferred.keys().cloned().collect();
        let Some(((pools, descriptors), standing)) =
            thread.call(move |pools| pools.boundary(&quarantined, &transferred))??
        else {
            return Ok(None);
        };
        let queue_fds = descriptors.into_iter().map(|fd| fds.push(fd)).collect();
        let mut state = persistent.clone();
        // A transferred lend that ended on the pool thread (zero-page or deduplicated import)
        // stands no more: drop its layout record so the carried table stays empty when no
        // transfer stands.
        state.transferred.retain(|key, _| standing.contains(key));
        Ok(Some(SessionsBoundary {
            pools: (pools, queue_fds),
            state,
            secrets: secrets.all(),
        }))
    }

    /// Read-only diagnostic describing any buffer pools that are not yet quiet for switchover.
    pub(in crate::server) fn busy_pools_summary(&self) -> Vec<String> {
        let quarantined: BTreeSet<(String, PoolTask)> =
            self.persistent.quarantined.keys().cloned().collect();
        self.thread
            .call(move |pools| pools.busy_summary(&quarantined))
            .unwrap_or_else(|error| vec![format!("pool_thread_error={error}")])
    }

    /// The switchover that carried the pools ended before a boundary: their snapshots and logs
    /// leave no more.
    pub(crate) fn end_precopy(&self) {
        self.thread.send(polling::Pools::end_precopy);
    }

    /// The successor refused the boundary: the pools' thread serves the pools again.
    pub(crate) fn resume_serving(&self) {
        self.thread.send(polling::Pools::resume_serving);
    }

    /// The successor serves the sessions: the pools' thread lets go of its pools without
    /// another ring operation ([`polling::Pools::retire`]).
    ///
    /// # Errors
    ///
    /// Fails when the pools' thread ended.
    pub(crate) fn retire(&self) -> io::Result<()> {
        self.thread.call(polling::Pools::retire)
    }

    /// The versions of the runtime interface the sessions agreed on: each one a switchover's
    /// successor must speak to go on with them.
    pub(crate) fn versions(&self) -> BTreeSet<u32> {
        self.persistent
            .engines
            .values()
            .filter_map(|session| session.version)
            .collect()
    }

    /// Restores [`Sessions`] from a predecessor's whole-struct [`SessionsBoundary`] and queue-pair
    /// descriptors in `fds`, taking over `restoring`, recomputing `next_pool`, and arming
    /// quarantine probing for any restored quarantined tasks.
    ///
    /// # Errors
    ///
    /// Fails when a queue descriptor slot is invalid or the thread cannot take the pools over
    /// ([`polling::Pools::take_over`]).
    pub(in crate::server) fn restore(
        boundary: SessionsBoundary,
        fds: &mut service::FdTable,
        places: PlacesMap,
        restoring: Restoring,
        settings: &ServerSettings,
    ) -> io::Result<Self> {
        let SessionsBoundary {
            pools: (pools, queue_fds),
            state,
            secrets,
        } = boundary;
        let queues = queue_fds
            .into_iter()
            .map(|slot| fds.take(slot))
            .collect::<io::Result<Vec<_>>>()?;
        restoring
            .thread
            .call(move |thread| thread.take_over(pools, queues))??;
        let mut sessions = Self::with(restoring.thread, settings)?;
        sessions.places = places
            .into_iter()
            .map(|(place, rank)| (place, Arc::new(rank)))
            .collect();
        sessions.persistent = state;
        sessions.secrets = Secrets::of(secrets);
        sessions.next_pool = sessions
            .persistent
            .host_regions
            .values()
            .flat_map(|region| region.parts.values())
            .map(|part| part.pool + 1)
            .max()
            .unwrap_or(1);
        if !sessions.persistent.quarantined.is_empty() {
            let now = Instant::now();
            for key in sessions.persistent.quarantined.keys() {
                sessions.quarantine_schedule.insert(key.clone(), now);
            }
            sessions.arm_quarantine_timer();
        }
        Ok(sessions)
    }

    /// See [`Request::Open`], from the local head `id` of `epoch` of `deployment`, the main
    /// process of the engine of launch `generation`.
    pub(super) fn open_pool(
        &mut self,
        id: ClientId,
        (deployment, epoch, generation): (&str, u64, u64),
        open: &Open,
    ) -> Result<Handling, (ErrorKind, String)> {
        if open.epoch != epoch {
            return Err(invalid(&format!(
                "a head of epoch {epoch} opens no session of epoch {}",
                open.epoch
            )));
        }
        // One session per engine: another engine of the epoch (its standby, a relaunch beside a
        // lost engine) opens one of its own.
        let engine = (deployment.to_owned(), epoch, generation);
        if self.persistent.engines.contains_key(&engine) {
            return Err((
                ErrorKind::Held,
                format!(
                    "the session of engine {generation} of epoch {epoch} of {deployment} is \
                     open, or its engine's processes have not left yet"
                ),
            ));
        }

        // The host regions new to the deployment: the server creates and admits their parts as
        // the ranks of this host ask (`Request::HostPart`). Keep each region's index so we adopt
        // the pool's authoritative `opened.limits[idx]` (`BufferPool::limit_of`), which preserves
        // the pool's existing `span.1` if a previously retired host region is reopened with a
        // smaller caller `region.limit`.
        let new: Vec<_> = open
            .regions
            .iter()
            .enumerate()
            .filter(|(_, region)| region.tier == Medium::Host)
            .filter(|(_, region)| {
                !self
                    .persistent
                    .host_regions
                    .contains_key(&(deployment.to_owned(), region.name.clone()))
            })
            .collect();

        let (named, layout) = (deployment.to_owned(), open.clone());
        let opened = self
            .thread
            .call(move |pools| pools.open(&named, &layout))
            .map_err(resource)?;
        let (pool, mut opened, descriptors) = opened.map_err(|refusal| invalid(&refusal))?;
        // The session's scheduler names its imports' transport from these.
        opened.transports = self
            .transports
            .iter()
            .map(|transport| storage::runtime::transport_code(*transport))
            .collect();
        for (idx, region) in new {
            let pool_limit = opened
                .limits
                .get(idx)
                .copied()
                .filter(|&limit| limit > 0)
                .unwrap_or(region.limit);
            let effective_limit = if open.groups.is_empty() {
                pool_limit.max(region.limit)
            } else {
                pool_limit
            };
            self.persistent.host_regions.insert(
                (deployment.to_owned(), region.name.clone()),
                HostRegionRecord {
                    limit: effective_limit,
                    unit_bytes: region.unit_bytes,
                    part_bytes: region.part_bytes,
                    retiring: false,
                    parts: BTreeMap::new(),
                    reservations: BTreeMap::new(),
                    active: None,
                    created_by_epoch: Some(epoch),
                    admission_failed: false,
                },
            );
        }
        for region in &open.regions {
            self.persistent.region_part_bytes.insert(
                (deployment.to_owned(), region.name.clone()),
                region.part_bytes,
            );
        }
        // The host regions the session names are in use: none of them retires, and one that was
        // retiring keeps its parts, the pool having reopened it.
        let names: Vec<String> = open
            .regions
            .iter()
            .filter(|region| region.tier == Medium::Host)
            .map(|region| region.name.clone())
            .collect();
        let named = |(of, region): &(String, String)| of == deployment && names.contains(region);
        self.persistent
            .unnamed_host_regions
            .retain(|held| !named(held));
        for region_name in &names {
            if let Some(record) = self
                .persistent
                .host_regions
                .get_mut(&(deployment.to_owned(), region_name.clone()))
            {
                record.retiring = false;
                if record
                    .created_by_epoch
                    .is_some_and(|created| created != epoch)
                {
                    record.created_by_epoch = None;
                    record.admission_failed = false;
                }
            }
        }
        self.persistent.engines.insert(
            engine,
            EngineSession {
                pool,
                version: opened.version,
                lifecycle: SessionLifecycle::Open { head: id },
                host_regions: names,
                remote_parts: BTreeSet::new(),
            },
        );
        Ok(Handling::Descriptors(Response::Opened(opened), descriptors))
    }

    /// The engine whose session the local head `id` of `epoch` of `deployment` holds open.
    fn session_head(
        &self,
        id: ClientId,
        deployment: &str,
        epoch: u64,
    ) -> Result<Engine, (ErrorKind, String)> {
        let held = self
            .persistent
            .engines
            .iter()
            .find(|((of, at, _), session)| {
                of == deployment
                    && *at == epoch
                    && session.lifecycle == SessionLifecycle::Open { head: id }
            });
        let Some((engine, _)) = held else {
            return Err(invalid(&format!(
                "no session of epoch {epoch} of {deployment} is open"
            )));
        };
        Ok(engine.clone())
    }

    /// What the end of `engine`'s session leaves of its epoch, the server
    /// holding it open no more: when it was its epoch's last session, removes that epoch's
    /// device-region placements and returns whether the epoch's update was rolled back while it
    /// was open, which the pool then rolls back. An epoch's other sessions (its engine's standby)
    /// keep both.
    fn epoch_ends(&mut self, engine: &Engine) -> bool {
        let (deployment, epoch, _) = engine;
        let others = self
            .persistent
            .engines
            .keys()
            .any(|(of, at, _)| of == deployment && at == epoch);
        if others {
            return false;
        }
        let places_before = self.places.len();
        self.places
            .retain(|(of, at_epoch, ..), _| !(of == deployment && *at_epoch == Some(*epoch)));
        if self.places.len() != places_before {
            self.places_version += 1;
        }
        let session = (deployment.clone(), *epoch);
        self.persistent.rolled.remove(&session)
    }

    /// Resolves the engine epoch owning buffer-pool session `pool` of `deployment`, while open or
    /// waiting for its engine's processes to exit.
    pub(super) fn session_epoch(&self, deployment: &str, pool: PoolSession) -> Option<u64> {
        self.persistent
            .engines
            .iter()
            .find(|((of, ..), session)| of == deployment && session.pool == pool)
            .map(|((_, epoch, _), _)| *epoch)
    }

    /// Resolves the currently connected head [`ClientId`] owning buffer-pool session `pool` of
    /// `deployment`, if that head is still connected.
    pub(super) fn session_head_client(
        &self,
        deployment: &str,
        pool: PoolSession,
    ) -> Option<ClientId> {
        self.persistent
            .engines
            .iter()
            .find_map(|((of, ..), session)| {
                if of == deployment && session.pool == pool {
                    match session.lifecycle {
                        SessionLifecycle::Open { head } => Some(head),
                        SessionLifecycle::Closing => None,
                    }
                } else {
                    None
                }
            })
    }

    /// See [`Request::Grant`], from the local head `id` of `epoch` of `deployment`: the run of
    /// consecutive segments from unit `first`, each with its units. Dispatched asynchronously onto
    /// the buffer-pool thread so long pool turns never stall the server's main loop.
    pub(super) fn grant(
        &mut self,
        (id, request_id): (ClientId, u64),
        (deployment, epoch): (&str, u64),
        region: &str,
        (first, run): (u32, Vec<(Segment, u32)>),
        holders: SegmentHolders,
    ) -> Result<Handling, (ErrorKind, String)> {
        self.session_head(id, deployment, epoch)?;
        let (named, region_name) = (deployment.to_owned(), region.to_owned());
        let segments = run.len();
        let granted = Grant { epoch, first, run };
        self.dispatch_pool_rpc((id, request_id), move |pools| {
            match pools.grant(&named, &region_name, granted, &holders.read()) {
                Ok(()) => {
                    tracing::debug!(
                        deployment = %named,
                        region = %region_name,
                        epoch,
                        first,
                        segments,
                        "a run of segments joined a memory space"
                    );
                    Response::Granted
                }
                Err(refusal) => {
                    let (kind, message) = invalid(&format!("{region_name}: {refusal}"));
                    Response::Error { kind, message }
                }
            }
        })
    }

    /// See [`Request::Withdraw`], from the local head `id` of `epoch` of `deployment`. Dispatched
    /// asynchronously onto the buffer-pool thread so long pool turns never stall the main loop.
    pub(super) fn withdraw(
        &mut self,
        (id, request_id): (ClientId, u64),
        (deployment, epoch): (&str, u64),
        region: &str,
        segment: Segment,
    ) -> Result<Handling, (ErrorKind, String)> {
        self.session_head(id, deployment, epoch)?;
        let (named, region_name) = (deployment.to_owned(), region.to_owned());
        self.dispatch_pool_rpc((id, request_id), move |pools| {
            match pools.withdraw(&named, &region_name, segment, Some(epoch)) {
                Ok(()) => {
                    tracing::debug!(
                        deployment = %named,
                        region = %region_name,
                        epoch = segment.epoch,
                        ordinal = segment.ordinal,
                        "a segment left a memory space"
                    );
                    Response::Withdrawn
                }
                Err(refusal) => {
                    let (kind, message) = invalid(&format!("{region_name}: {refusal}"));
                    Response::Error { kind, message }
                }
            }
        })
    }

    /// Only the session's own head may resolve its device pages. Enqueued in O(1) onto the
    /// buffer-pool thread and advanced in `maintenance_slice`-bounded quanta interleaved with live
    /// ring turns so multi-GPU handover tail queries never starve hot `Grow`/`Commit`/`Release`.
    pub(super) fn cached_blocks(
        &mut self,
        (id, request_id): (ClientId, u64),
        (deployment, epoch): (&str, u64),
        pages: storage::protocol::TailPages,
    ) -> Result<Handling, (ErrorKind, String)> {
        let engine = self.session_head(id, deployment, epoch)?;
        let session = self
            .persistent
            .engines
            .get(&engine)
            .ok_or_else(|| invalid("the engine holds no open session"))?
            .pool;
        let named = deployment.to_owned();
        let notifier = self.thread.notifier();
        self.thread
            .try_send(move |pools| {
                pools.enqueue_cached_blocks(named, session, (id, request_id), pages, notifier);
            })
            .map_err(resource)?;
        self.in_flight.pool_queries += 1;
        Ok(Handling::Held)
    }

    /// See [`Request::Segments`], from the local head `id` of `epoch` of `deployment`. Dispatched
    /// asynchronously onto the buffer-pool thread so concurrent retiring-epoch polls never block
    /// main-loop switchover `LocalCopy` dispatch during busy pool turns.
    pub(super) fn segments(
        &mut self,
        (id, request_id): (ClientId, u64),
        (deployment, epoch): (&str, u64),
        region: &str,
    ) -> Result<Handling, (ErrorKind, String)> {
        let engine = self.session_head(id, deployment, epoch)?;
        let caller = self
            .persistent
            .engines
            .get(&engine)
            .map(|session| session.pool);
        let (named, region_name) = (deployment.to_owned(), region.to_owned());
        self.dispatch_pool_rpc((id, request_id), move |pools| {
            match pools.segments(&named, &region_name, caller, epoch) {
                Ok((segments, peer_mapped_units, sessions)) => Response::Segments {
                    segments,
                    peer_mapped_units,
                    sessions: Some(sessions),
                },
                Err(refusal) => {
                    let (kind, message) = invalid(&format!("{region_name}: {refusal}"));
                    Response::Error { kind, message }
                }
            }
        })
    }

    /// The session `pool` of the local head `id` of `epoch` of `deployment`, and `attach` as
    /// its buffer pool takes it from a connection of protocol `version`
    /// ([`Self::pool_attachment`]), with the units the other sessions reserve in the region.
    fn attachment_of(
        &self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        attach: &::storage::runtime::HostAttachment,
        version: u32,
    ) -> Result<(Engine, PoolSession, ::storage::runtime::HostAttachment, u32), (ErrorKind, String)>
    {
        let engine = self.session_head(id, deployment, epoch)?;
        let Some(pool) = self
            .persistent
            .engines
            .get(&engine)
            .map(|session| session.pool)
        else {
            return Err(invalid("the engine holds no open session"));
        };
        let (payload, others) = self.pool_attachment(deployment, pool, attach, version)?;
        Ok((engine, pool, payload, others))
    }

    /// `attach` as the buffer pool of `deployment` takes it from session `pool` of a connection
    /// of protocol `version`, with the units the other sessions reserve in the region.
    ///
    /// A head's attachment (one that states its parts) grows the region by nothing from version
    /// 63 ([`HOST_RESERVATIONS`]): the units its stores take are those it reserves
    /// ([`Self::reserve_host`]). Before version 63 every local head stores different blocks in
    /// the same region, so a local head's request for its own units is stated over the other
    /// sessions' reservations, within the region's address range, and a repeated attach replaces
    /// that session's demand. A remote part already carries the active prefix its head reported.
    fn pool_attachment(
        &self,
        deployment: &str,
        pool: PoolSession,
        attach: &::storage::runtime::HostAttachment,
        version: u32,
    ) -> Result<(::storage::runtime::HostAttachment, u32), (ErrorKind, String)> {
        let mut payload = attach.clone();
        let key = (deployment.to_owned(), attach.region.name.clone());
        let mut others = 0u32;
        if !attach.parts.is_empty() && version >= HOST_RESERVATIONS {
            payload.region.units = 0;
            if let Some(record) = self.persistent.host_regions.get(&key) {
                payload.region.limit = record.limit;
            }
            return Ok((payload, others));
        }
        if !attach.parts.is_empty()
            && let Some(record) = self.persistent.host_regions.get(&key)
        {
            for (peer, units) in &record.reservations {
                if *peer != pool {
                    others = others.checked_add(*units).ok_or_else(|| {
                        invalid("shared host reservations exceed the region's unit numbering")
                    })?;
                }
            }
            let requested = others.checked_add(attach.region.units).ok_or_else(|| {
                invalid("the requested host prefix exceeds the region's unit numbering")
            })?;
            let limit = record.limit;
            payload.region.units = requested.min(limit.saturating_sub(attach.region.reserved));
            payload.region.limit = limit;
        }
        Ok((payload, others))
    }

    /// The host memory [`Request::AttachHost`] `attach` of the local head `id` of `epoch` of
    /// `deployment`, of a connection of protocol `version`, adds to the parts this host holds
    /// ([`Self::growth_bytes`]), which the server admits before it attaches
    /// ([`Self::attach_host`]).
    pub(super) fn attach_growth(
        &self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        attach: &::storage::runtime::HostAttachment,
        version: u32,
    ) -> Result<u64, (ErrorKind, String)> {
        let (_, _, payload, _) = self.attachment_of(id, (deployment, epoch), attach, version)?;
        Ok(self.growth_bytes(deployment, &attach.region.name, payload.region.units))
    }

    /// See [`Request::AttachHost`], from the local head `id` of `epoch` of `deployment`, whose
    /// connection agreed on protocol `version` ([`Self::pool_attachment`]). The caller has
    /// admitted the host memory the attachment's growth of the region's active prefix promises
    /// ([`Self::attach_growth`]).
    pub(super) fn attach_host(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        attach: &::storage::runtime::HostAttachment,
        version: u32,
    ) -> Result<Handling, (ErrorKind, String)> {
        let (engine, pool, payload, others) =
            self.attachment_of(id, (deployment, epoch), attach, version)?;
        let named = deployment.to_owned();
        let key = (deployment.to_owned(), attach.region.name.clone());
        // Before version 63 a local head's units are its demand in the region, which the server
        // records past the other heads' demands; from version 63 its reservations state them.
        let local = !attach.parts.is_empty() && version < HOST_RESERVATIONS;
        let (region, units, pool_limit) = self
            .thread
            .call(move |pools| pools.attach_host(&named, pool, &payload))
            .map_err(resource)?
            .map_err(|refusal| invalid(&refusal))?;
        // On a head session (`!attach.parts.is_empty()`), this host's `BufferPool` allocates up to
        // `pool_limit` (`regions[region].span().1`, preserved across retire+reopen even when a
        // later caller states a smaller `attach.region.limit`). On a cross-node peer host-only
        // session (`attach.parts.is_empty()`), the remote head's `BufferPool` may allocate up to
        // `attach.region.limit`, so cover the max of both limits.
        let authoritative_limit = if attach.parts.is_empty() {
            pool_limit.max(attach.region.limit)
        } else if pool_limit > 0 {
            pool_limit
        } else {
            attach.region.limit
        };
        let record = match self.persistent.host_regions.entry(key.clone()) {
            std::collections::btree_map::Entry::Occupied(mut occupied) => {
                let record = occupied.get_mut();
                record.retiring = false;
                // Keep the stored host limit aligned with `authoritative_limit` while no backing
                // memfd has been created yet; once any part exists, preserve its immutable length.
                if record.parts.is_empty() && authoritative_limit > record.limit {
                    record.limit = authoritative_limit;
                }
                occupied.into_mut()
            }
            std::collections::btree_map::Entry::Vacant(vacant) => vacant.insert(HostRegionRecord {
                limit: authoritative_limit,
                unit_bytes: attach.region.unit_bytes,
                part_bytes: attach.region.part_bytes,
                retiring: false,
                parts: BTreeMap::new(),
                reservations: BTreeMap::new(),
                active: None,
                created_by_epoch: None,
                admission_failed: false,
            }),
        };
        record.active = Some(units);
        // What this session was granted: the region's units past the other sessions'
        // reservations. A grant short of the request is refused below with the units it lacks,
        // so the engine never stores past what it holds.
        let mut short = None;
        if local {
            let reserved = attach.region.units.min(units.saturating_sub(others));
            record.reservations.insert(pool, reserved);
            if reserved < attach.region.units {
                short = Some((reserved, others));
            }
        }
        let effective_limit = record.limit;
        self.persistent
            .region_part_bytes
            .insert(key.clone(), attach.region.part_bytes);
        self.persistent
            .unnamed_host_regions
            .retain(|held| *held != key);
        if let Some(session) = self.persistent.engines.get_mut(&engine)
            && !session.host_regions.contains(&attach.region.name)
        {
            session.host_regions.push(attach.region.name.clone());
        }
        if let Some((granted, others)) = short {
            let lacking = attach.region.units - granted;
            return Err(invalid(&format!(
                "host region {} grants {granted} of the {} units this session asks for and \
                 lacks {lacking} units ({} bytes): it holds {units} units within an address \
                 range of {effective_limit}, {others} of them reserved by other sessions",
                attach.region.name,
                attach.region.units,
                u64::from(lacking).saturating_mul(attach.region.unit_bytes),
            )));
        }
        Ok(Handling::Response(
            Response::HostAttached {
                region,
                units,
                limit: effective_limit,
            },
            Vec::new(),
        ))
    }

    /// See [`Request::ReserveHost`], from the local head `id` of `epoch` of `deployment`.
    ///
    /// The pool answers with the exact free units no reservation holds ([`Reserved`]). When they
    /// are fewer than `units`, the region grows by exactly the units the reservation lacks, to at
    /// most `limit` active units within its address range: with `admitted` `None` this returns
    /// [`HostReservation::Grows`], those units and the host memory they add on this host, for the
    /// server to admit ([`Server::admit_host`]); with `admitted` the units whose memory the server
    /// admitted, the pool grows the region by the units it lacks, at most those, and reserves
    /// them, in one turn. A reservation the limit or the range cannot hold, or whose lacking
    /// units outgrew the admitted ones meanwhile, is answered with [`Response::HostShort`],
    /// reserving and growing nothing.
    ///
    /// [`Server::admit_host`]: super::Server::admit_host
    pub(super) fn reserve_host(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        (region, units, limit): (&str, u32, u32),
        admitted: Option<u32>,
    ) -> Result<HostReservation, (ErrorKind, String)> {
        let engine = self.session_head(id, deployment, epoch)?;
        let Some(session) = self.persistent.engines.get(&engine) else {
            return Err(invalid("the engine holds no open session"));
        };
        if !session.host_regions.iter().any(|name| name == region) {
            return Err(invalid(&format!(
                "the session attached no host region {region} to reserve units of"
            )));
        }
        let pool = session.pool;
        let key = (deployment.to_owned(), region.to_owned());
        let Some(record) = self.persistent.host_regions.get(&key) else {
            return Err(invalid(&format!("no host region {region} is attached")));
        };
        // The bytes of one unit on this host: the greater of realized local parts and the local
        // share declared by the region's total parts minus remote peers. Checking declared local
        // parts ensures a first `ReserveHost` issued before ranks finish `Request::HostPart`
        // still enforces host admission rather than admitting 0 bytes blindly.
        let realized_here: u64 = record.parts.values().map(|part| part.bytes).sum();
        let declared_here: u64 = record
            .unit_bytes
            .checked_div(record.part_bytes)
            .and_then(|count| u32::try_from(count).ok())
            .map(|count| {
                let remote_count = session
                    .remote_parts
                    .iter()
                    .map(|(part, _)| *part)
                    .filter(|part| *part < count)
                    .collect::<BTreeSet<u32>>()
                    .len() as u32;
                u64::from(count.saturating_sub(remote_count)).saturating_mul(record.part_bytes)
            })
            .unwrap_or(0);
        let unit_here = realized_here.max(declared_here);
        let (active, range) = (record.promised_units(), record.limit);
        let in_range = range.min(limit).saturating_sub(active);
        let grow = admitted.map_or(0, |units| in_range.min(units));
        let (named, name) = (deployment.to_owned(), region.to_owned());
        let (reserved, units_after) = self
            .thread
            .call(move |pools| pools.reserve_host(&named, pool, &name, (units, grow)))
            .map_err(resource)?
            .map_err(|refusal| invalid(&refusal))?;
        if let Some(record) = self.persistent.host_regions.get_mut(&key) {
            record.active = Some(units_after);
        }
        let unreserved = match reserved {
            Reserved::Granted(reservation) => {
                return Ok(HostReservation::Reserved(Handling::Response(
                    Response::HostReserved {
                        reservation,
                        units: units_after,
                    },
                    Vec::new(),
                )));
            }
            Reserved::Short(unreserved) => unreserved,
        };
        let lacking = units - unreserved;
        let already_admitted = admitted.unwrap_or(0);
        if lacking > already_admitted && lacking <= in_range {
            return Ok(HostReservation::Grows {
                units: lacking,
                bytes: u64::from(lacking).saturating_mul(unit_here),
            });
        }
        // The units past the growth the limit and the range allow.
        let short = lacking.saturating_sub(in_range);
        tracing::info!(
            deployment,
            region,
            units,
            unreserved,
            active,
            range,
            limit,
            admitted,
            lacking,
            short,
            "a reservation of host region units lacks units the region cannot grow by"
        );
        Ok(HostReservation::Reserved(Handling::Response(
            Response::HostShort {
                units: short,
                bytes: 0,
            },
            Vec::new(),
        )))
    }

    /// See [`Request::EndReservation`], from the local head `id` of `epoch` of `deployment`.
    pub(super) fn end_reservation(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        reservation: u64,
    ) -> Result<Handling, (ErrorKind, String)> {
        let engine = self.session_head(id, deployment, epoch)?;
        let Some(pool) = self
            .persistent
            .engines
            .get(&engine)
            .map(|session| session.pool)
        else {
            return Err(invalid("the engine holds no open session"));
        };
        let named = deployment.to_owned();
        self.thread
            .call(move |pools| pools.end_reservation(&named, pool, reservation))
            .map_err(resource)?;
        Ok(Handling::ok(Response::ReservationEnded))
    }

    /// See [`Request::DetachHost`], from the local head `id` of `epoch` of `deployment`.
    /// Returns `(retired, released_parts)` so the main loop releases retired host memfds at once.
    pub(super) fn detach_host(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        region: &str,
    ) -> Result<DetachedHost, (ErrorKind, String)> {
        let engine = self.session_head(id, deployment, epoch)?;
        let Some(pool) = self
            .persistent
            .engines
            .get(&engine)
            .map(|session| session.pool)
        else {
            return Err(invalid("the engine holds no open session"));
        };
        let (named, reg_name) = (deployment.to_owned(), region.to_owned());
        let (retired, unnamed) = self
            .thread
            .call(move |pools| pools.detach_host(&named, pool, &reg_name))
            .map_err(resource)?;
        if let Some(session) = self.persistent.engines.get_mut(&engine) {
            session.host_regions.retain(|name| name != region);
        }
        if let Some(record) = self
            .persistent
            .host_regions
            .get_mut(&(deployment.to_owned(), region.to_owned()))
        {
            record.reservations.remove(&pool);
        }
        let released = if unnamed {
            if retired {
                self.release_region(deployment, region)
            } else {
                if let Some(record) = self
                    .persistent
                    .host_regions
                    .get_mut(&(deployment.to_owned(), region.to_owned()))
                {
                    record.retiring = true;
                }
                Vec::new()
            }
        } else {
            Vec::new()
        };
        Ok((retired, released))
    }

    /// Closes the session of `engine` in its buffer pool, open or waiting for its engine's
    /// processes: the server's ledger closed it, at its opener's [`Request::Close`] or once the
    /// processes of an engine whose opener's connection closed are out, so no worker of the
    /// engine still writes its blocks. Returns once the pool closed it.
    pub(super) fn close_engine(&mut self, engine: &Engine) -> Vec<(StorageId, u64)> {
        let Some(session) = self.persistent.engines.remove(engine) else {
            return Vec::new();
        };
        let pool = session.pool;
        // The host regions the session named that no other session names become unnamed, after
        // those unnamed before them.
        for region in session.host_regions {
            let deployment = &engine.0;
            let named =
                self.persistent.engines.iter().any(|((of, ..), other)| {
                    of == deployment && other.host_regions.contains(&region)
                });
            let held = (deployment.clone(), region);
            if let Some(record) = self.persistent.host_regions.get_mut(&held) {
                record.reservations.remove(&pool);
            }
            let is_retiring = self
                .persistent
                .host_regions
                .get(&held)
                .is_some_and(|record| record.retiring);
            if !named && !self.persistent.unnamed_host_regions.contains(&held) && !is_retiring {
                self.persistent.unnamed_host_regions.push(held);
            }
        }
        // Lends transferred to an epoch stay alive until the epoch's last session closes: if
        // another session of the same epoch remains open (e.g. DP4's sibling groups), re-home the
        // recorded importer to it; otherwise drop the closing epoch's transferred layouts.
        let sibling_pool = self
            .persistent
            .engines
            .iter()
            .find(|((of, ep, _), _)| of == &engine.0 && *ep == engine.1)
            .map(|(_, other)| other.pool);
        if let Some(replacement) = sibling_pool {
            for ((of, ..), lend) in &mut self.persistent.transferred {
                if of == &engine.0 && lend.importer == pool {
                    lend.importer = replacement;
                }
            }
        } else {
            self.persistent
                .transferred
                .retain(|(of, ..), lend| of != &engine.0 || lend.importer != pool);
        }
        let rolled = self.epoch_ends(engine);
        let (named, epoch, _) = engine.clone();
        let closed = self.thread.call(move |pools| {
            pools.close(&named, pool);
            if rolled {
                pools.roll_back(&named, epoch);
            }
        });
        if let Err(error) = closed {
            tracing::error!(%error, "the buffer pools' thread did not close a session");
        }
        self.purge_failed_unnamed_regions(&engine.0, rolled.then_some(engine.1))
    }

    /// See [`Request::Place`], after verifying the worker holds a current claim.
    pub(super) fn place(
        &mut self,
        (deployment, epoch): (&str, u64),
        (region, memory, part): (&str, &str, u32),
        runs: &[UnitRun],
        layout: Option<UnitLayout>,
    ) -> Result<Handling, (ErrorKind, String)> {
        if let Some(run) = runs.iter().find(|run| run.count == 0 || run.bytes == 0) {
            return Err(invalid(&format!(
                "a run of {} holds no unit or no byte",
                run.field
            )));
        }
        let host_record = self
            .persistent
            .host_regions
            .get(&(deployment.to_owned(), region.to_owned()));
        let hosted = host_record.is_some();
        let held = host_record.is_some_and(|record| record.parts.contains_key(&part));
        if hosted && (memory.is_empty() || !runs.is_empty() || !held) {
            return Err(invalid(&format!(
                "a place of the host region {region} names the host of a part this host holds, \
                 and no run"
            )));
        }
        let place = (
            deployment.to_owned(),
            (!hosted).then_some(epoch),
            region.to_owned(),
            memory.to_owned(),
            part,
        );
        let rank = placement::Rank {
            endpoint: None,
            runs: runs.to_vec(),
            layout,
            host_part: None,
        };
        self.places.insert(place, Arc::new(rank));
        self.places_version += 1;
        Ok(Handling::Response(Response::Placed, Vec::new()))
    }

    /// See [`Request::PlaceRemote`], from the local head `id` of `epoch` of `deployment`.
    pub(super) fn place_remote(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        (region, memory, part): (&str, &str, u32),
        (endpoint, layout): (&str, Option<UnitLayout>),
        runs: &[UnitRun],
    ) -> Result<Handling, (ErrorKind, String)> {
        let engine = self.session_head(id, deployment, epoch)?;
        if endpoint.is_empty() {
            return Err(invalid(
                "a rank of another host names the endpoint of its host's Storage Server",
            ));
        }
        if let Some(run) = runs.iter().find(|run| run.count == 0 || run.bytes == 0) {
            return Err(invalid(&format!(
                "a run of {} holds no unit or no byte",
                run.field
            )));
        }
        let hosted = self
            .persistent
            .host_regions
            .contains_key(&(deployment.to_owned(), region.to_owned()));
        if hosted && (memory.is_empty() || !runs.is_empty()) {
            return Err(invalid(&format!(
                "a place of the host region {region} names the host of its part, and no run"
            )));
        }
        let place = (
            deployment.to_owned(),
            (!hosted).then_some(epoch),
            region.to_owned(),
            memory.to_owned(),
            part,
        );
        let rank = placement::Rank {
            endpoint: Some(endpoint.to_owned()),
            runs: runs.to_vec(),
            layout,
            host_part: None,
        };
        self.places.insert(place, Arc::new(rank));
        self.places_version += 1;
        if let Some(session) = self.persistent.engines.get_mut(&engine) {
            session.remote_parts.insert((part, endpoint.to_owned()));
        }
        Ok(Handling::Response(Response::Placed, Vec::new()))
    }

    /// The bytes the parts of the host region `region` of `deployment` take on this host: each
    /// part's bytes of a unit over the region's numbering.
    fn region_bytes(&self, deployment: &str, region: &str) -> u64 {
        let Some(record) = self
            .persistent
            .host_regions
            .get(&(deployment.to_owned(), region.to_owned()))
        else {
            return 0;
        };
        let promised = u64::from(record.promised_units());
        record
            .parts
            .values()
            .map(|part| promised.saturating_mul(part.bytes))
            .sum()
    }

    /// The host memory each part of a host region on this host promises, by its storage: its
    /// region's active prefix of units ([`HostRegionRecord::promised_units`]) at the part's bytes
    /// of a unit. A part's backing spans the region's whole address range, of which the host
    /// allocates only the pages that are written.
    pub(super) fn part_promises(&self) -> BTreeMap<StorageId, u64> {
        self.persistent
            .host_regions
            .values()
            .flat_map(|record| {
                let promised = u64::from(record.promised_units());
                record
                    .parts
                    .values()
                    .map(move |part| (part.storage, promised.saturating_mul(part.bytes)))
            })
            .collect()
    }

    /// The units of `region` of `deployment` whose host memory a new part of `bytes` a unit
    /// promises ([`HostRegionRecord::promised_units`]); none for a region no session stated.
    pub(super) fn promised_units(&self, deployment: &str, region: &str) -> Option<u32> {
        self.persistent
            .host_regions
            .get(&(deployment.to_owned(), region.to_owned()))
            .map(HostRegionRecord::promised_units)
    }

    /// The host memory an attachment that leaves `region` of `deployment` with `units` active
    /// units adds to the parts this host already holds: their bytes of a unit for every unit
    /// past the prefix they promise now.
    pub(super) fn growth_bytes(&self, deployment: &str, region: &str, units: u32) -> u64 {
        let Some(record) = self
            .persistent
            .host_regions
            .get(&(deployment.to_owned(), region.to_owned()))
        else {
            return 0;
        };
        let added = u64::from(
            units
                .min(record.limit)
                .saturating_sub(record.promised_units()),
        );
        record
            .parts
            .values()
            .map(|part| added.saturating_mul(part.bytes))
            .sum()
    }

    /// The bytes the host regions no session names return to the host as they retire for new
    /// host storage ([`Self::make_host_room`]): those of the regions already retiring and of the
    /// regions still unnamed, each what its parts promise ([`Self::region_bytes`]). A region is
    /// never both: one retires as it leaves the unnamed regions, and one named again is neither.
    pub(super) fn unnamed_bytes(&self) -> u64 {
        let retiring = self
            .persistent
            .host_regions
            .iter()
            .filter(|(_, record)| record.retiring)
            .map(|((deployment, region), _)| self.region_bytes(deployment, region));
        let unnamed = self
            .persistent
            .unnamed_host_regions
            .iter()
            .map(|(deployment, region)| self.region_bytes(deployment, region));
        retiring.chain(unnamed).fold(0, u64::saturating_add)
    }

    /// Makes `short` more bytes of host memory available to new host storage by retiring host
    /// regions no session names, the one unnamed longest first
    /// ([`polling::Pools::retire_region`]). Returns the parts of the regions retired at once, for
    /// the main loop to release (a region still held is released on its
    /// [`Notice::HostRegionRetired`]), and the bytes the regions leaving the host return to it.
    ///
    /// A region no session names serves no request: it keeps the cached copies a later session
    /// of its layout finds, as after a restart. It therefore keeps its parts until host storage
    /// that an exact demand states (a part of a named region, a growth of a region's active
    /// prefix, a host copy of weights, a move to the host) does not fit what the host admits,
    /// and then the oldest unnamed regions retire until their bytes cover the shortfall, and no
    /// more. A region returns the bytes its parts promise ([`Self::region_bytes`]): the pages it
    /// allocated return to the host as its parts are released, and what it has yet to allocate
    /// leaves the server's account of retained storage. A region already retiring, whose blocks
    /// a transfer still holds, returns its bytes once the holders let go, and counts as
    /// returning them: the storage admitted against them is counted in what retained storage
    /// has yet to allocate, so a later admission does not count them again.
    ///
    /// When the retiring regions and every unnamed region together return less than `short`,
    /// the demand is refused whatever retires, so none retires: the unnamed regions keep their
    /// copies, and the bytes returned are the most they would return.
    pub(super) fn make_host_room(&mut self, short: u64) -> (Vec<(StorageId, u64)>, u64) {
        let mut returned: u64 = self
            .persistent
            .host_regions
            .iter()
            .filter(|(_, record)| record.retiring)
            .map(|((deployment, region), _)| self.region_bytes(deployment, region))
            .sum();

        // The oldest unnamed regions whose bytes, with those already returning, cover `short`.
        let mut covered = returned;
        let mut retiring = 0;
        for (deployment, region) in &self.persistent.unnamed_host_regions {
            if covered >= short {
                break;
            }
            covered = covered.saturating_add(self.region_bytes(deployment, region));
            retiring += 1;
        }
        if covered < short {
            return (Vec::new(), covered);
        }

        let mut released = Vec::new();
        for _ in 0..retiring {
            let (deployment, region) = self.persistent.unnamed_host_regions.remove(0);
            let bytes = self.region_bytes(&deployment, &region);
            let (named, name) = (deployment.clone(), region.clone());
            let retired = match self
                .thread
                .call(move |pools| pools.retire_region(&named, &name))
            {
                Ok(retired) => retired,
                Err(error) => {
                    tracing::error!(%error, "the buffer pools' thread retired no host region");
                    self.persistent
                        .unnamed_host_regions
                        .insert(0, (deployment, region));
                    break;
                }
            };
            tracing::info!(
                deployment,
                region,
                bytes,
                short,
                retired,
                "new host storage does not fit what the host admits; the host region unnamed \
                 longest retires"
            );
            if retired {
                released.extend(self.release_region(&deployment, &region));
            } else if let Some(record) = self.persistent.host_regions.get_mut(&(deployment, region))
            {
                record.retiring = true;
            }
            returned = returned.saturating_add(bytes);
        }
        (released, returned)
    }

    /// Forgets the retired host region `region` of `deployment` and returns its parts on this
    /// host, each as its storage and the pool number the connector maps it under, for the main
    /// loop to release: a session that names the region again creates its parts anew.
    fn release_region(&mut self, deployment: &str, region: &str) -> Vec<(StorageId, u64)> {
        let key = (deployment.to_owned(), region.to_owned());
        let removed = self.persistent.host_regions.remove(&key);
        self.persistent.region_part_bytes.remove(&key);
        self.persistent
            .unnamed_host_regions
            .retain(|held| *held != key);
        let places_before = self.places.len();
        self.places
            .retain(|(of, _, name, ..), _| !(of == deployment && name == region));
        if self.places.len() != places_before {
            self.places_version += 1;
        }
        let released: Vec<(StorageId, u64)> = removed
            .map(|record| {
                record
                    .parts
                    .into_values()
                    .map(|part| (part.storage, part.pool))
                    .collect()
            })
            .unwrap_or_default();
        tracing::info!(
            deployment,
            region,
            parts = released.len(),
            "a retired host region's parts are released"
        );
        released
    }

    /// The pool reported the retiring host region `region` of `deployment` retired: its parts
    /// are released, unless a session named it again meanwhile.
    fn host_region_retired(&mut self, deployment: &str, region: &str) -> Option<Dispatch> {
        let key = (deployment.to_owned(), region.to_owned());
        if !self
            .persistent
            .host_regions
            .get(&key)
            .is_some_and(|record| record.retiring)
        {
            return None;
        }
        // The main loop takes the notice after the thread sent it: a session that opened
        // meanwhile reopened the region, and its parts stay.
        let (named, name) = key.clone();
        let retired = self
            .thread
            .call(move |pools| pools.still_retired(&named, &name))
            .unwrap_or(false);
        if !retired {
            if let Some(record) = self.persistent.host_regions.get_mut(&key) {
                record.retiring = false;
            }
            return None;
        }
        Some(Dispatch::Release(self.release_region(deployment, region)))
    }

    /// Validates a `Request::HostPart` against known host regions and parts. Returns
    /// `Ok(Ok((limit, storage)))` if the part already exists, or `Ok(Err(limit))` if the caller
    /// should allocate a new backing storage of `limit * bytes` bytes and record it via
    /// [`Self::insert_host_part`].
    pub(super) fn check_host_part(
        &self,
        deployment: &str,
        (region, part): (&str, u32),
        bytes: u64,
    ) -> Result<Result<(u32, StorageId), u32>, (ErrorKind, String)> {
        let Some(record) = self
            .persistent
            .host_regions
            .get(&(deployment.to_owned(), region.to_owned()))
        else {
            return Err(invalid(&format!(
                "{region} is no host region a session of {deployment} stated"
            )));
        };
        if let Some(held) = record.parts.get(&part) {
            if held.bytes != bytes {
                return Err(invalid(&format!(
                    "part {part} of {region} holds {} bytes of a unit, not {bytes}",
                    held.bytes
                )));
            }
            return Ok(Ok((record.limit, held.storage)));
        }
        let others: u64 = record.parts.values().map(|held| held.bytes).sum();
        if bytes == 0 || others + bytes > record.unit_bytes {
            return Err(invalid(&format!(
                "{region}'s parts would hold {} of its {} bytes of a unit",
                others + bytes,
                record.unit_bytes
            )));
        }
        Ok(Err(record.limit))
    }

    /// Records a newly created backing storage for a host region part.
    pub(super) fn insert_host_part(
        &mut self,
        deployment: &str,
        (region, part): (&str, u32),
        storage: StorageId,
        bytes: u64,
    ) {
        let pool = self.next_pool;
        self.next_pool += 1;
        if let Some(record) = self
            .persistent
            .host_regions
            .get_mut(&(deployment.to_owned(), region.to_owned()))
        {
            record.parts.insert(
                part,
                Part {
                    storage,
                    bytes,
                    pool,
                },
            );
        }
    }

    /// Returns every host-region part that `mark_offered` accepts as not yet offered to the
    /// connector: `(pool_id, page_shape, unit_limit, storage_id)`.
    pub(super) fn unoffered_parts(
        &self,
        mut mark_offered: impl FnMut(u64) -> bool,
    ) -> Vec<(u64, PageShape, u32, StorageId)> {
        let mut offered = Vec::new();
        for ((_, region), record) in &self.persistent.host_regions {
            for (&rank, part) in &record.parts {
                if !mark_offered(part.pool) {
                    continue;
                }
                offered.push((
                    part.pool,
                    part_shape(region, rank, part.bytes),
                    record.limit,
                    part.storage,
                ));
            }
        }
        offered
    }

    /// The storage id of rank `rank`'s part of the host region `region` of `deployment`.
    pub(super) fn part_storage_id(
        &self,
        deployment: &str,
        region: &str,
        rank: u32,
    ) -> Option<StorageId> {
        self.persistent
            .host_regions
            .get(&(deployment.to_owned(), region.to_owned()))
            .and_then(|record| record.parts.get(&rank))
            .map(|part| part.storage)
    }

    /// Resolves and validates a remote head's `Request::Pages` target, returning its connector
    /// pool id.
    pub(super) fn pages_pool(
        &self,
        deployment: &str,
        (region, part): (&str, u32),
        pages: &[(Key, u32)],
    ) -> Result<u64, (ErrorKind, String)> {
        let record = self
            .persistent
            .host_regions
            .get(&(deployment.to_owned(), region.to_owned()));
        let Some(pool) = record
            .and_then(|record| record.parts.get(&part))
            .map(|held| held.pool)
        else {
            return Err(invalid(&format!(
                "this host holds no part {part} of a host region {region} of {deployment}"
            )));
        };
        let limit = record.map_or(0, |record| record.limit);
        if let Some((_, unit)) = pages.iter().find(|(_, unit)| *unit >= limit) {
            return Err(invalid(&format!(
                "unit {unit} lies past the {limit} units of {region}"
            )));
        }
        Ok(pool)
    }

    /// Moves `engine`'s open session, whose opener's connection closed, into the closing state
    /// waiting for its engine's processes to exit ([`Self::close_engine`]).
    pub(super) fn mark_engine_gone(&mut self, engine: &Engine) {
        if let Some(session) = self.persistent.engines.get_mut(engine) {
            session.lifecycle = SessionLifecycle::Closing;
        }
    }

    /// Drains all waiting notices from the buffer pool's thread and remote helpers.
    pub(super) fn take_notices(&self) -> Vec<Pending> {
        self.thread.notices().into_iter().map(Pending).collect()
    }

    /// Applies one notice to the session state and returns any local child-process work the main
    /// loop must perform; an import's copies are planned by this host's `calibration`, and
    /// `port` is the port this server listens on for other hosts, by which a lender of another
    /// host names this host's ranks.
    pub(super) fn prepare_notice(
        &mut self,
        Pending(notice): Pending,
        connector_connected: bool,
        calibration: &Arc<CopyCosts>,
        port: Option<u16>,
    ) -> Option<Dispatch> {
        let here = |left: Option<std::net::IpAddr>| {
            left.zip(port)
                .map(|(left, port)| hosts::named_here(left, port))
        };
        let notice = match notice {
            SessionNotice::Pool(notice) => notice,
            SessionNotice::Helper(HelperNotice::PartsLost { number, parts }) => {
                self.parts_lost(number, parts);
                return None;
            }
            SessionNotice::Helper(HelperNotice::QuarantineProbed {
                deployment,
                task,
                confirmed,
            }) => {
                self.quarantine_probed(deployment, task, confirmed);
                return None;
            }
        };
        match notice {
            Notice::StartTask {
                session,
                task,
                copies,
            } => self.start_pool_task(session, task, copies, connector_connected),
            Notice::StartImport {
                session,
                task,
                work,
            } => self.start_import(session, task, work, calibration),
            Notice::StopTask { deployment, task } => self
                .stop_pool_task(&deployment, task)
                .map(Dispatch::CancelTransfer),
            Notice::TaskEnded { number, ok } => {
                self.end_pool_task(number, ok);
                None
            }
            Notice::PagesMoved { number, parts } => {
                for (keys, moved) in parts {
                    self.pool_pages_moved(number, &keys, &moved);
                }
                None
            }
            Notice::Borrowed {
                number,
                endpoint,
                left,
                work,
                lent,
            } => self.borrowed(
                number,
                (&endpoint, here(left).as_deref()),
                &work,
                lent,
                calibration,
            ),
            Notice::Returned { number, returned } => {
                self.returned(number, returned);
                None
            }
            Notice::TailFreed { deployment } => Some(Dispatch::ReclaimSegments(deployment)),
            Notice::HostRegionRetired { deployment, region } => {
                self.host_region_retired(&deployment, &region)
            }
            Notice::PeerWeights {
                client,
                request,
                result,
            } => Some(Dispatch::PeerWeights {
                client,
                request,
                result,
            }),
            Notice::PoolReply {
                client,
                request,
                response,
            } => Some(Dispatch::PoolReply {
                client,
                request,
                response,
            }),
            Notice::RegionCapLifted { deployment, client } => {
                let engine = self
                    .persistent
                    .engines
                    .iter()
                    .find(|((dep, ..), session)| {
                        *dep == deployment
                            && session.pool == client
                            && matches!(session.lifecycle, SessionLifecycle::Open { .. })
                    })
                    .map(|(engine, _)| engine.clone())?;
                Some(Dispatch::RegionCapLifted { engine })
            }
            Notice::FollowRemote {
                deployment,
                task,
                lender,
            } => {
                self.start_follow_remote(deployment, task, lender);
                None
            }
            Notice::StopFollowRemote { deployment, task } => {
                self.stop_follow_remote(deployment, task);
                None
            }
            Notice::FollowBatch {
                deployment,
                peer,
                session,
                owner,
                blocks,
            } => {
                let ranks = self.follow_batch_ranks(peer, &deployment, session, owner.0, &blocks);
                Some(Dispatch::PeerEvent {
                    peer,
                    event: Event::FollowBatch {
                        deployment,
                        session,
                        owner: owner.0,
                        pages: blocks,
                        ranks,
                    },
                })
            }
            Notice::FollowEnded {
                deployment,
                peer,
                session,
                owner,
            } => {
                self.follow_rank_versions
                    .remove(&(peer, deployment.clone(), session, owner.0));
                Some(Dispatch::PeerEvent {
                    peer,
                    event: Event::FollowEnded {
                        deployment,
                        session,
                        owner: owner.0,
                    },
                })
            }
            Notice::FollowRemoteStarted {
                deployment,
                task,
                endpoint,
                left,
                lent,
            } => {
                self.follow_remote_started(deployment, task, (endpoint, here(left)), lent);
                None
            }
            Notice::FollowRemoteBatch {
                deployment,
                task,
                ranks,
                pages,
            } => {
                self.follow_remote_batch(deployment, task, ranks, pages);
                None
            }
            Notice::FollowRemoteEnded { deployment, task } => {
                self.follow_remote_ended(deployment, task);
                None
            }
            Notice::PeerCalibration { endpoint, result } => {
                self.peer_calibrated(endpoint, result);
                None
            }
            Notice::ImportPlanned {
                number,
                elapsed,
                result,
            } => self.import_planned(number, elapsed, result),
        }
    }

    /// Completes starting a pool transfer after the main loop submitted (or skipped) its local
    /// spans: fails the task immediately if the local submission failed, otherwise launches every
    /// remote helper transfer.
    pub(super) fn finish_transfer_start(
        &mut self,
        session: Session,
        number: u64,
        priority: Priority,
        local_ok: Result<(), String>,
        RemoteTransfers(remote): RemoteTransfers,
        port: Option<u16>,
    ) {
        if let Err(reason) = local_ok {
            tracing::warn!(deployment = session.0, %reason, "a buffer pool task cannot run");
            let parts = self
                .in_flight
                .running
                .get(&number)
                .map_or(1, |running| running.waiting);
            self.end_pool_parts(number, parts, false);
            return;
        }
        let deployment = session.0.as_str();
        let mut failed = 0;
        for (endpoint, spans) in remote {
            let started = hosts::Stop::new().and_then(|(cancel, cancelled)| {
                hosts::transfer_at(
                    (self.thread.notifier(), self.secrets.clone()),
                    number,
                    endpoint,
                    session.clone(),
                    (spans, priority),
                    port,
                    (cancelled, self.transfer_deadline),
                )
                .map(|()| cancel)
            });
            match started {
                Ok(cancel) => {
                    if let Some(running) = self.in_flight.running.get_mut(&number) {
                        running.cancels.push(cancel);
                    }
                }
                Err(error) => {
                    tracing::warn!(deployment, %error, "a transfer on another host cannot start");
                    failed += 1;
                }
            }
        }
        if let Some(running) = self.in_flight.running.get_mut(&number)
            && let Some(clock) = running.import.as_mut()
        {
            clock.submitted(deployment, number);
        }
        if failed > 0 {
            self.end_pool_parts(number, failed, false);
        }
    }

    /// The connector moved the pages of a pool task's part, `results` one
    /// per page, each of the copy `keys` names.
    pub(super) fn pool_pages_moved(&mut self, number: u64, keys: &[usize], results: &[bool]) {
        let Some(running) = self.in_flight.running.get_mut(&number) else {
            return;
        };
        for (page, copy) in keys.iter().enumerate() {
            if !results.get(page).copied().unwrap_or(false)
                && let Some((_, _, moved)) = running.keys.get_mut(*copy)
            {
                *moved = false;
            }
        }
        running.waiting = running.waiting.saturating_sub(1);
        if running.waiting > running.lost_parts.len() {
            return;
        }
        let Some(running) = self.in_flight.running.remove(&number) else {
            return;
        };
        if !running.lost_parts.is_empty() {
            self.quarantine(running);
            return;
        }
        // The keys done, in order, up to the first that did not move whole, each carrying its
        // class's declared block token count.
        let done_tokens: Vec<u16> = running
            .keys
            .iter()
            .take_while(|(_, _, moved)| *moved)
            .map(|(_, tokens, _)| *tokens)
            .collect();
        let whole = done_tokens.len() == running.keys.len();
        let ((deployment, _), task) = (running.session, running.task);
        self.thread.send(move |pools| {
            for tokens in done_tokens {
                pools.done(&deployment, task, tokens);
            }
            if !whole {
                pools.ended(&deployment, task, false);
            }
        });
    }

    /// A part of a pool's task ended on a child or on another host, which
    /// touches its blocks no more: the task ends with its last part, as
    /// having copied everything when every part did. An import's lend of this host ends after
    /// its task: the pool learns of the task's end, and then gives the lend back. One of another
    /// host is returned by the helper that borrowed it first, and the task ends once the
    /// lender acknowledged it ([`Self::returned`]).
    pub(super) fn end_pool_task(&mut self, number: u64, ok: bool) {
        self.end_pool_parts(number, 1, ok);
    }

    /// `parts` of the pool task `number` ended, all well or not; the task ends with its last
    /// part ([`Self::end_pool_task`]).
    fn end_pool_parts(&mut self, number: u64, parts: usize, ok: bool) {
        let Some(running) = self.in_flight.running.get_mut(&number) else {
            return;
        };
        running.ok &= ok;
        running.waiting = running.waiting.saturating_sub(parts);
        if running.waiting > running.lost_parts.len() {
            return;
        }
        let Some(mut running) = self.in_flight.running.remove(&number) else {
            return;
        };
        if !running.lost_parts.is_empty() {
            self.quarantine(running);
            return;
        }
        if let Some(clock) = running.import.as_mut() {
            clock.copied();
        }
        if let Some(release) = running.release.take() {
            if running.ok {
                // A lend of another host: the import read what that host held lent only if the
                // borrow still stood once its reads ended, which the lender's acknowledgment of
                // its return on the same connection generation shows (a borrow whose connection
                // failed is revoked there, and its blocks given again). Return it on the
                // persistent multiplexed peer channel and complete once acknowledged.
                release.release(imports::BorrowRelease::Complete);
                self.in_flight.running.insert(number, running);
                return;
            }
            // The import already failed or was cancelled (`ok` is guaranteed false regardless of
            // `returned`): release the remote borrow asynchronously on the persistent channel
            // without blocking failure completion on a remote RTT.
            release.release(imports::BorrowRelease::Reclaimed);
        }
        if let Some(clock) = &running.import {
            clock.ended(&running.session.0, number, running.ok);
        }
        let ((deployment, _), task, ok) = (running.session, running.task, running.ok);
        let lend = running.lend;
        let follow_key = (deployment.clone(), task);
        if self
            .in_flight
            .remote_follows
            .get(&follow_key)
            .is_some_and(|state| state.stop_requested)
            && !self
                .in_flight
                .running
                .values()
                .any(|other| other.session.0 == deployment && other.task == task)
            && let Some(state) = self.in_flight.remote_follows.remove(&follow_key)
        {
            state.stop();
        }
        // A transferred lend ends with its import, given back as any lend of this host is: its
        // record goes with it.
        if let Some((session, owner)) = lend {
            self.persistent
                .transferred
                .remove(&(deployment.clone(), session, owner.0));
        }
        self.thread.send(move |pools| {
            pools.ended(&deployment, task, ok);
            // An import's lend of this host ends once the pool took the task's end.
            if let Some((session, owner)) = lend {
                pools.give_back(&deployment, session, owner);
            }
        });
    }

    /// The helper of the import `number` returned its lend of another host (`returned`), or
    /// could not, the borrow's connection having failed: the task, whose parts all ended,
    /// ends, as having copied everything only when every part did and the lender acknowledged
    /// the return. A borrow whose connection failed may have been revoked and its blocks given
    /// again while the import read them, so what the import copied is not taken then.
    fn returned(&mut self, number: u64, returned: bool) {
        let Some(running) = self.in_flight.running.remove(&number) else {
            return;
        };
        if !returned {
            tracing::warn!(
                deployment = running.session.0,
                "the borrow of a handoff's lend of another host ended with its connection; the import failed"
            );
        }
        let ok = running.ok && returned;
        if let Some(clock) = &running.import {
            clock.ended(&running.session.0, number, ok);
        }
        let ((deployment, _), task) = (running.session, running.task);
        self.thread
            .send(move |pools| pools.ended(&deployment, task, ok));
    }

    /// This host's Transfer Server, the process `pid`, reported the end of its part of the pool
    /// task `number`: the part ends with it, except a part whose copies it did not see end
    /// ([`storage::protocol::TaskStatus::Lost`]). That one fails the task at once, as a part
    /// lost on another host does, but ends, as failed, once that process has exited
    /// ([`Self::settle_lost`]): every copy it posted ends with it. With no process known (`pid`
    /// `None`), the one that reported it has exited already.
    pub(super) fn transfer_ended(
        &mut self,
        number: u64,
        status: &storage::protocol::TaskStatus,
        pid: Option<u32>,
    ) {
        match (status, pid) {
            (storage::protocol::TaskStatus::Complete, _) => self.end_pool_task(number, true),
            (storage::protocol::TaskStatus::Lost { .. }, Some(pid)) => {
                self.part_lost_here(number, pid);
            }
            (storage::protocol::TaskStatus::Lost { .. }, None)
            | (
                storage::protocol::TaskStatus::Cancelled
                | storage::protocol::TaskStatus::Failed { .. },
                _,
            ) => self.end_pool_task(number, false),
        }
    }

    /// The part of the pool task `number` on this host's Transfer Server, the process `pid`, is
    /// lost: its copies may still read or write the task's blocks until that process exits. The
    /// pool fails the task at once ([`polling::Pools::lost`]), which answers its request, stops
    /// its other parts and keeps its blocks; the part ends once the process has exited.
    fn part_lost_here(&mut self, number: u64, pid: u32) {
        let Some(running) = self.in_flight.running.get_mut(&number) else {
            return;
        };
        running.ok = false;
        let ((deployment, _), task) = (running.session.clone(), running.task);
        tracing::warn!(
            deployment,
            pid,
            "the Transfer Server lost a copy of a buffer pool task; the task failed and its blocks stay held until that process exits"
        );
        self.thread.send(move |pools| pools.lost(&deployment, task));
        self.in_flight.lost_here.push((pid, number));
    }

    /// `parts` of the pool task `number` were lost: the helper's connection to the host that runs
    /// them failed, or the Transfer Server that runs them did not see their copies end, while
    /// they may still read or write the task's blocks. The pool fails the task at once
    /// ([`polling::Pools::lost`]), which answers its request and stops its other parts, and keeps
    /// its blocks; the task waits for its other parts' ends, and is quarantined once only lost
    /// ones remain until explicit peer stop proof (`Request::ConfirmStopped`) reclaims them.
    pub(super) fn parts_lost(&mut self, number: u64, parts: Vec<LostRemotePart>) {
        let Some(running) = self.in_flight.running.get_mut(&number) else {
            return;
        };
        let count = parts.len();
        running.ok = false;
        running.lost_parts.extend(parts);
        let ((deployment, _), task) = (running.session.clone(), running.task);
        tracing::warn!(
            deployment,
            parts = count,
            "parts of a buffer pool task on another host were lost; the task failed and its blocks stay held until peer stop proof"
        );
        let waiting = running.waiting > running.lost_parts.len();
        self.thread.send(move |pools| pools.lost(&deployment, task));
        if waiting {
            return;
        }
        if let Some(running) = self.in_flight.running.remove(&number) {
            self.quarantine(running);
        }
    }

    /// A task whose parts that did not end are all lost ([`Self::parts_lost`]) is quarantined:
    /// the pool, which failed it, keeps every block its copies read and write until stop proof, and its
    /// helper release handles stay parked until periodic `ConfirmStopped` probes receive explicit
    /// stop proof for every lost remote part.
    fn quarantine(&mut self, running: Running) {
        let ((deployment, _), task) = (running.session, running.task);
        let lost_parts = running.lost_parts;
        tracing::warn!(
            deployment,
            session = task.0.0,
            request = task.1.0,
            lost_parts = lost_parts.len(),
            "a buffer pool task is quarantined: another host may still copy it, so its blocks stay held until peer stop proof"
        );
        if let Some((session, owner)) = running.lend {
            self.persistent
                .transferred
                .remove(&(deployment.clone(), session, owner.0));
            let named = deployment.clone();
            self.thread
                .send(move |pools| pools.give_back(&named, session, owner));
        }
        let key = (deployment, task);
        let follow_stop = self
            .in_flight
            .remote_follows
            .remove(&key)
            .map(imports::RemoteFollowState::into_stop);
        if running.release.is_some() || follow_stop.is_some() {
            let entry = self
                .quarantine_handles
                .entry(key.clone())
                .or_insert(QuarantineHandles {
                    borrow_release: None,
                    follow_stop: None,
                });
            if running.release.is_some() {
                entry.borrow_release = running.release;
            }
            if follow_stop.is_some() {
                entry.follow_stop = follow_stop;
            }
        }
        self.persistent
            .quarantined
            .entry(key.clone())
            .or_insert_with(|| QuarantinedRecord {
                lost_parts: Vec::new(),
            })
            .lost_parts
            .extend(lost_parts);
        self.quarantine_schedule.insert(key, Instant::now());
        self.arm_quarantine_timer();
    }

    /// The child process `pid` that ran a pool's task lost its connection:
    /// the task ends as failed once that process has exited.
    pub(super) fn pool_task_lost(&mut self, number: u64, pid: Option<u32>) {
        match pid {
            Some(pid) => self.in_flight.lost.push((pid, number)),
            None => self.end_pool_task(number, false),
        }
    }

    /// Ends lost pool tasks whose child process is no longer in `running`.
    pub(super) fn settle_lost(&mut self, running: [Option<u32>; 2]) {
        let (still, out): (Vec<_>, Vec<_>) = std::mem::take(&mut self.in_flight.lost)
            .into_iter()
            .partition(|(pid, _)| running.contains(&Some(*pid)));
        self.in_flight.lost = still;
        for (_, number) in out {
            self.end_pool_task(number, false);
        }
        // A part lost on this host's Transfer Server ends once that process has exited: the
        // process's end ends every copy it posted, the proof its report could not give.
        let (still, out): (Vec<_>, Vec<_>) = std::mem::take(&mut self.in_flight.lost_here)
            .into_iter()
            .partition(|(pid, _)| running.contains(&Some(*pid)));
        self.in_flight.lost_here = still;
        for (pid, number) in out {
            tracing::info!(
                pid,
                "the Transfer Server that lost a copy of a buffer pool task exited; the part ends"
            );
            self.end_pool_task(number, false);
        }
    }

    /// How many parts a unit of the host region `region` of `deployment` has, and the bytes of
    /// a part; `None` for a region the deployment's sessions state no host region by.
    fn host_parts(&self, deployment: &str, region: &str) -> Option<(u32, u64)> {
        let key = (deployment.to_owned(), region.to_owned());
        let record = self.persistent.host_regions.get(&key)?;
        let count = u32::try_from(record.unit_bytes.checked_div(record.part_bytes)?).ok()?;
        Some((count, record.part_bytes))
    }

    /// Where the parts of the host region `region` of `deployment` lie, as
    /// far as this server knows, and how many parts a unit has.
    fn part_hosts(
        &self,
        deployment: &str,
        session: Option<PoolSession>,
        region: &str,
    ) -> PartHosts {
        let Some((count, part_bytes)) = self.host_parts(deployment, region) else {
            return (0, Vec::new());
        };

        let mut hosts: Vec<(u32, Option<String>, u64)> = self
            .persistent
            .host_regions
            .get(&(deployment.to_owned(), region.to_owned()))
            .map(|record| {
                record
                    .parts
                    .iter()
                    .map(|(&part, held)| (part, None, held.bytes))
                    .collect()
            })
            .unwrap_or_default();
        let elsewhere: BTreeSet<(u32, String)> = self
            .persistent
            .engines
            .iter()
            .filter(|((of, ..), engine)| {
                of == deployment && session.is_none_or(|of| of == engine.pool)
            })
            .flat_map(|(_, engine)| engine.remote_parts.iter().cloned())
            .filter(|(part, _)| *part < count && !hosts.iter().any(|(held, ..)| held == part))
            .collect();
        hosts.extend(
            elsewhere
                .into_iter()
                .map(|(part, endpoint)| (part, Some(endpoint), part_bytes)),
        );
        (count, hosts)
    }

    /// Where the host parts `named` of the host region `region` of `deployment` lie.
    fn parts_at(
        &self,
        deployment: &str,
        session: Option<PoolSession>,
        region: &str,
        named: &[HostPart],
    ) -> PartHosts {
        if named.is_empty() {
            return self.part_hosts(deployment, session, region);
        }
        let Some((count, part_bytes)) = self.host_parts(deployment, region) else {
            return (0, Vec::new());
        };

        let placed = |(host, part): &HostPart| {
            let place = (
                deployment.to_owned(),
                None,
                region.to_owned(),
                host.clone(),
                *part,
            );
            let rank = self.places.get(&place)?;
            let bytes = match &rank.endpoint {
                None => {
                    self.persistent
                        .host_regions
                        .get(&(deployment.to_owned(), region.to_owned()))?
                        .parts
                        .get(part)?
                        .bytes
                }
                Some(_) => part_bytes,
            };
            Some((*part, rank.endpoint.clone(), bytes))
        };
        let parts = named
            .iter()
            .filter(|(_, part)| *part < count)
            .filter_map(placed)
            .collect();
        (count, parts)
    }

    /// The ranks of a deployment's memory that placed a region's units, by rank index, with
    /// where their units lie.
    fn ranks(
        &self,
        deployment: &str,
        epoch: Option<u64>,
        region: &str,
        memory: &str,
    ) -> BTreeMap<u32, &Arc<placement::Rank>> {
        placement::ranks(&self.places, deployment, epoch, region, memory)
    }

    /// All placed ranks across every region of `(deployment, epoch, memory)`.
    fn memory_ranks(
        &self,
        deployment: &str,
        epoch: Option<u64>,
        memory: &str,
    ) -> Vec<(String, u32, &Arc<placement::Rank>)> {
        placement::memory_ranks(&self.places, deployment, epoch, memory)
    }

    /// A pool's task starts: a transfer goes to the Transfer Servers of the
    /// hosts its destinations lie on, a prefetch from the remote store and
    /// a put to the connector; whatever cannot run ends at once as failed.
    fn start_pool_task(
        &mut self,
        session: Session,
        task: PoolTask,
        copies: Vec<polling::Copy>,
        connector_connected: bool,
    ) -> Option<Dispatch> {
        let number = self.persistent.next_task;
        self.persistent.next_task += 1;
        let keys: Vec<(Key, u16, bool)> = copies
            .iter()
            .filter_map(|copy| copy.key.map(|key| (key, copy.tokens, true)))
            .collect();
        let deployment = session.0.clone();
        let running = Running::new(session.clone(), task, keys);
        self.in_flight.running.insert(number, running);
        let started = if copies.iter().all(|copy| copy.key.is_none()) {
            placement::transfer_blocks(
                &self.persistent.region_part_bytes,
                &self.places,
                &session.0,
                session.1,
                &copies,
            )
            .map(|tasks| self.prepare_transfer(&session, number, tasks, Priority::Request))
        } else if copies.iter().all(|copy| copy.reads.is_empty()) {
            // Copies that read nothing are a prefetch's from the remote store.
            self.move_pages(&session, number, &copies, false, connector_connected)
        } else {
            self.move_pages(&session, number, &copies, true, connector_connected)
        };
        match started {
            Ok(Some(dispatch)) => Some(dispatch),
            // Nothing to move: the task has ended.
            Ok(None) => {
                self.end_pool_task(number, true);
                None
            }
            Err(reason) => {
                tracing::warn!(deployment, %reason, "a buffer pool task cannot run");
                self.end_pool_task(number, false);
                None
            }
        }
    }

    /// Records the waiting count for `tasks` and packages local/remote transfers into a
    /// [`Dispatch::Transfer`], or returns `None` if there is nothing to transfer.
    fn prepare_transfer(
        &mut self,
        session: &Session,
        number: u64,
        tasks: BTreeMap<Option<String>, Vec<(Span, Here)>>,
        priority: Priority,
    ) -> Option<Dispatch> {
        self.prepare_transfer_with_heads(session, number, tasks, priority, None)
    }

    /// Like [`Self::prepare_transfer`], attaching `(dst_head, lender_head)` for same-host imports
    /// eligible for in-process `Event::LocalCopy` delegation.
    fn prepare_transfer_with_heads(
        &mut self,
        session: &Session,
        number: u64,
        mut tasks: BTreeMap<Option<String>, Vec<(Span, Here)>>,
        priority: Priority,
        local_heads: Option<(ClientId, ClientId)>,
    ) -> Option<Dispatch> {
        if tasks.is_empty() {
            return None;
        }
        let local = tasks
            .remove(&None)
            .map(|spans| spans.into_iter().map(|(span, _)| span).collect());
        let remote: Vec<(String, Vec<(Span, Here)>)> = tasks
            .into_iter()
            .filter_map(|(endpoint, spans)| endpoint.map(|endpoint| (endpoint, spans)))
            .collect();
        let parts = remote.len() + usize::from(local.is_some());
        if let Some(running) = self.in_flight.running.get_mut(&number) {
            running.waiting = parts;
        }
        Some(Dispatch::Transfer {
            session: session.clone(),
            number,
            priority,
            local,
            remote: RemoteTransfers(remote),
            local_heads,
        })
    }

    /// A prefetch's or a put's pages as one connector task per part of the host region.
    fn move_pages(
        &mut self,
        session: &Session,
        number: u64,
        copies: &[polling::Copy],
        upload: bool,
        connector_connected: bool,
    ) -> Result<Option<Dispatch>, String> {
        if !connector_connected {
            return Err("no connector is connected".into());
        }
        let deployment = session.0.as_str();
        // The engine whose session submitted the task: where its ranks' parts lie.
        let engine = self
            .in_flight
            .running
            .get(&number)
            .map(|running| running.task.0.0);
        // Per part of this host, its pool and its pages with the copy each is
        // of; per other host, the same per region and part.
        let mut pages: BTreeMap<u64, Pages> = BTreeMap::new();
        let mut elsewhere: BTreeMap<String, BTreeMap<(String, u32), Pages>> = BTreeMap::new();
        for (index, copy) in copies.iter().enumerate() {
            let polling::Copy {
                key,
                writes,
                from: (_, holding),
                to: (_, filled),
                ..
            } = copy;
            let (Some(key), Some(page)) = (key, writes.first()) else {
                continue;
            };
            let (region, first, count) = &self.units(deployment, page)?;
            let named = if upload { holding } else { filled };
            let (parts, mut hosts) = self.parts_at(deployment, engine, region, named);
            if parts == 0 {
                return Err(format!("{region} is no host region of {deployment}"));
            }
            if !upload && hosts.len() < named.len() {
                return Err(format!(
                    "a part of {region} the copy fills is placed nowhere"
                ));
            }
            if upload && !named.is_empty() {
                one_of_each(&mut hosts);
            }
            if let Some(part) = (0..parts).find(|part| hosts.iter().all(|(at, ..)| at != part)) {
                return Err(format!(
                    "part {part} of {region} lies on no host this server knows"
                ));
            }
            for (part, host, _) in hosts {
                let (keys, of) = match host {
                    None => {
                        let Some(pool) = self
                            .persistent
                            .host_regions
                            .get(&(deployment.to_owned(), region.clone()))
                            .and_then(|record| record.parts.get(&part))
                            .map(|held| held.pool)
                        else {
                            continue;
                        };
                        pages.entry(pool).or_default()
                    }
                    Some(endpoint) => elsewhere
                        .entry(endpoint)
                        .or_default()
                        .entry((region.clone(), part))
                        .or_default(),
                };
                for unit in 0..*count {
                    keys.push((unit_key(key, unit), first + unit));
                    of.push(index);
                }
            }
        }
        if pages.is_empty() && elsewhere.is_empty() {
            return Ok(None);
        }

        let parts = pages.len() + elsewhere.values().map(BTreeMap::len).sum::<usize>();
        if let Some(running) = self.in_flight.running.get_mut(&number) {
            running.waiting = parts;
        }
        for (endpoint, remote_parts) in elsewhere {
            let remote_parts: Vec<(String, u32, Pages)> = remote_parts
                .into_iter()
                .map(|((region, part), pages)| (region, part, pages))
                .collect();
            let keys: Vec<Vec<usize>> = remote_parts
                .iter()
                .map(|(.., (_, of))| of.clone())
                .collect();
            // A connector's task cannot be cancelled, so its helper has no stop.
            let started = hosts::pages_at(
                (self.thread.notifier(), self.secrets.clone()),
                number,
                endpoint,
                (session.clone(), upload),
                remote_parts,
            );
            if let Err(error) = started {
                tracing::warn!(deployment, %error, "pages on another host cannot be moved");
                for keys in keys {
                    self.pool_pages_moved(number, &keys, &[]);
                }
            }
        }
        let local = pages
            .into_iter()
            .map(|(pool, (pages, keys))| (pool, pages, keys))
            .collect();
        Ok(Some(Dispatch::Pages {
            number,
            upload,
            local,
        }))
    }

    /// A pool's task is past its deadline or its session closed: cancels remote helpers and
    /// returns the task number so the caller can cancel any local transfer task.
    fn stop_pool_task(&mut self, deployment: &str, task: PoolTask) -> Option<u64> {
        let number = {
            let (number, running) = self
                .in_flight
                .running
                .iter_mut()
                .find(|(_, running)| running.session.0 == deployment && running.task == task)?;
            running.stopped = true;
            for cancel in &running.cancels {
                cancel.stop();
            }
            *number
        };
        if self
            .in_flight
            .pending_plans
            .get(&number)
            .is_some_and(imports::PendingImportPlan::is_waiting_calibration)
        {
            self.in_flight.pending_plans.remove(&number);
            self.end_pool_task(number, false);
        }
        Some(number)
    }
}
