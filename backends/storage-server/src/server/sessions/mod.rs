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
//!   engine's processes have exited and no GPU lists them (A7), the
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
//!   the blocks any more (A5). A part on another host ends with that host's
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
use polling::Notice;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::os::fd::BorrowedFd;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use storage::ServerSettings;
use storage::protocol::{
    BufferPoolListing, ErrorKind, Event, Holding, Key, PageShape, Priority, Response,
    RetainedWeights, Segment, Span, UnitLayout, UnitRun,
};
use storage::runtime::{Medium, Open, RequestId};

use super::holders::SegmentHolders;
use super::succession::Outbox;
use super::{Handling, StorageId, invalid, resource};
use crate::ClientId;
use crate::Secrets;
use crate::buffer_pool::{ClientId as PoolSession, NamedPage, NamedRun, QueueId, Revoke};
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
#[derive(Clone, Copy, Debug)]
pub(crate) struct Calibration<'a> {
    pub(crate) links: &'a [storage::protocol::LinkBandwidth],
    pub(crate) ends: &'a [storage::protocol::EndBandwidth],
    pub(crate) reads: &'a [storage::protocol::ReadBandwidth],
    pub(crate) pools: &'a [storage::protocol::PoolBandwidth],
    pub(crate) rows: &'a [storage::protocol::RowBandwidth],
    pub(crate) task_ns: u64,
}

/// Owned copy of [`Calibration`] that travels across threads (to the buffer-pool thread for
/// off-main-loop copy-manifest planning) and merges real peer Transfer Server calibrations.
#[derive(Clone, Debug, Default)]
pub(in crate::server::sessions) struct OwnedCalibration {
    pub(in crate::server::sessions) links: Vec<storage::protocol::LinkBandwidth>,
    pub(in crate::server::sessions) ends: Vec<storage::protocol::EndBandwidth>,
    pub(in crate::server::sessions) reads: Vec<storage::protocol::ReadBandwidth>,
    pub(in crate::server::sessions) pools: Vec<storage::protocol::PoolBandwidth>,
    pub(in crate::server::sessions) rows: Vec<storage::protocol::RowBandwidth>,
    pub(in crate::server::sessions) task_ns: u64,
}

impl OwnedCalibration {
    pub(in crate::server::sessions) fn from_local(local: Calibration<'_>) -> Self {
        Self {
            links: local.links.to_vec(),
            ends: local.ends.to_vec(),
            reads: local.reads.to_vec(),
            pools: local.pools.to_vec(),
            rows: local.rows.to_vec(),
            task_ns: local.task_ns,
        }
    }

    pub(in crate::server::sessions) fn as_borrowed(&self) -> Calibration<'_> {
        Calibration {
            links: &self.links,
            ends: &self.ends,
            reads: &self.reads,
            pools: &self.pools,
            rows: &self.rows,
            task_ns: self.task_ns,
        }
    }

    /// Merges real measured link/end/read/pool/row calibration fetched from a peer Storage
    /// Server's `TransferListing`, preserving existing local measurements on any duplicate entry.
    pub(in crate::server::sessions) fn merge_peer(&mut self, peer: &PeerCalibration) {
        for link in &peer.links {
            if !self.links.iter().any(|existing| existing.link == link.link) {
                self.links.push(link.clone());
            }
        }
        for end in &peer.ends {
            if !self.ends.iter().any(|existing| existing.end == end.end) {
                self.ends.push(end.clone());
            }
        }
        for read in &peer.reads {
            if !self
                .reads
                .iter()
                .any(|existing| existing.destination == read.destination)
            {
                self.reads.push(read.clone());
            }
        }
        for pool in &peer.pools {
            if !self.pools.iter().any(|existing| existing.pool == pool.pool) {
                self.pools.push(pool.clone());
            }
        }
        for row in &peer.rows {
            if !self.rows.iter().any(|existing| existing.class == row.class) {
                self.rows.push(row.clone());
            }
        }
    }
}

/// Real Transfer Server calibration queried from a peer Storage Server via `Request::List`.
#[derive(Clone, Debug, Default)]
pub(in crate::server::sessions) struct PeerCalibration {
    pub(in crate::server::sessions) links: Vec<storage::protocol::LinkBandwidth>,
    pub(in crate::server::sessions) ends: Vec<storage::protocol::EndBandwidth>,
    pub(in crate::server::sessions) reads: Vec<storage::protocol::ReadBandwidth>,
    pub(in crate::server::sessions) pools: Vec<storage::protocol::PoolBandwidth>,
    pub(in crate::server::sessions) rows: Vec<storage::protocol::RowBandwidth>,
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

/// The pages of a part of a host region a connector task moves, with the
/// copy of the pool's task each page is of.
type Pages = (Vec<(Key, u32)>, Vec<usize>);

/// A host region a session stated: the limit of its numbering, its bytes of
/// a unit, summed over the parts, and the bytes of one part.
pub(in crate::server) type HostRegion = (u32, u64, u64);

/// Where the parts of a host region lie ([`Sessions::part_hosts`]): how many
/// parts a unit has, and each part known.
type PartHosts = (u32, Vec<PartHost>);

/// An opaque pending notice taken from the buffer pool's thread for [`Sessions::prepare_notice`].
pub(super) struct Pending(Notice);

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
    /// maps it under: the main loop releases them ([`Sessions::fit_host_tiers`]).
    Release(Vec<(StorageId, u64)>),
    /// A helper thread finished reading another host's retained weights and manifests for a
    /// waiting local worker ([`storage::protocol::Request::PeerWeights`]).
    PeerWeights {
        client: ClientId,
        request: u64,
        result: Result<RetainedWeights, (ErrorKind, String)>,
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

/// The server's sessions and what it keeps for the buffer pools.
pub(crate) struct Sessions {
    thread: polling::Thread,
    /// The open sessions by engine, each with the client of the engine's
    /// main process that opened it, while it is connected, and its number in
    /// the pool.
    pub(in crate::server) open: BTreeMap<Engine, (ClientId, PoolSession)>,
    /// The sessions whose opener's connection closed, each with its number in the pool: each
    /// closes once the server's follow of the engine's processes ends, when all of them have
    /// exited and no GPU lists them ([`Self::close_engine`]).
    pub(in crate::server) gone: BTreeMap<Engine, PoolSession>,
    /// The host regions the sessions stated, by deployment and name.
    pub(in crate::server) hosts: BTreeMap<(String, String), HostRegion>,
    /// The bytes of one rank's part of a unit of every region the sessions stated, by deployment
    /// and name: how the pool's pages of a region are counted in the units its ranks place
    /// ([`Self::units`]).
    pub(in crate::server) part_bytes: BTreeMap<(String, String), u64>,
    /// The parts of the host regions, by deployment, region and part (the
    /// index in their groups of the ranks that share it).
    pub(in crate::server) parts: BTreeMap<(String, String, u32), Part>,
    /// The host regions each engine's session names, by engine, while it is open or waits for
    /// its engine's processes: a host region one of them names is in use.
    pub(in crate::server) host_names: BTreeMap<Engine, Vec<String>>,
    /// The host regions no session names, by deployment and name, in the order they came to be
    /// unnamed, oldest first: each keeps its parts and its cached copies, which a later session
    /// of the same layout finds, until the host tiers outgrow their share of the host's memory
    /// and it retires ([`Self::fit_host_tiers`]). A region a session names again leaves it.
    pub(in crate::server) unnamed: Vec<(String, String)>,
    /// The host regions asked to retire whose blocks were still held, by deployment and name:
    /// their parts are released once the pool reports them retired
    /// ([`Notice::HostRegionRetired`]), and stay if a session names them again first.
    pub(in crate::server) retiring: BTreeSet<(String, String)>,
    /// The pool number the connector maps the next part under. It passes
    /// every part's: a successor numbers its parts above those it takes
    /// over, and its connector, which starts afresh, maps them anew.
    next_pool: u64,
    /// Where the units of the device regions lie, by deployment, region,
    /// device memory and part, as each rank stated it: the endpoint of the
    /// Storage Server of its host when it is another host, at which its runs'
    /// tensors are retained, the runs, and for a KV region how the rank lays
    /// its part of a unit out.
    places: BTreeMap<Place, placement::Rank>,
    /// Incremented whenever `places` changes, so a handover's ledger pre-copy detects stale
    /// snapshots before placing the boundary.
    places_version: u64,
    /// The parts of each engine's ranks of other hosts, each with the
    /// endpoint of its host's Storage Server, as the head of the engine's
    /// session stated where those ranks' units lie
    /// ([`Request::PlaceRemote`]): a rank's part of a host region lies on its
    /// own host. They are the engine's, as its ranks are, and go with its
    /// session: another engine of the epoch (its standby) has ranks of its
    /// own.
    pub(in crate::server) remote: BTreeMap<Engine, BTreeSet<(u32, String)>>,
    /// The pools' tasks that run on a child, by the number the server gave
    /// each.
    running: BTreeMap<u64, Running>,
    pub(in crate::server) next: u64,
    /// The tasks of a child whose connection closed, with the child's
    /// process: each ends once that process has exited.
    lost: Vec<(u32, u64)>,
    /// The parts of the pools' tasks this host's Transfer Server reported lost
    /// (`TaskStatus::Lost`: a copy with another host it did not see end), each with that
    /// process: the part ends, as failed, once the process has exited, which ends every copy
    /// it posted, and is never heard of otherwise.
    lost_here: Vec<(u32, u64)>,
    /// The pools' tasks, by deployment, whose every part that did not end is lost
    /// ([`Sessions::parts_lost`]): no end of theirs is heard any more, so they never end
    /// here, and the pool keeps their blocks. Each keeps what holds the borrow of its import's
    /// lend of another host ([`Running::release`]). A restart in place passes them on with the
    /// pools.
    pub(in crate::server) quarantined: BTreeMap<(String, PoolTask), Option<mpsc::Sender<()>>>,
    /// The epochs on trial whose update was rolled back while a session of
    /// theirs was open: the pool rolls each back once its last session
    /// closes.
    pub(in crate::server) rolled: BTreeSet<(String, u64)>,
    /// The version of the buffer pool's runtime interface each session agreed on when it
    /// opened, by its number in the pool, while it is open or waits for its engine's processes:
    /// its queue pair's records are of that version, and a restart's successor must speak it.
    pub(in crate::server) versions: BTreeMap<PoolSession, u32>,
    /// How long a transfer between worker groups may take. A helper that
    /// runs one on another host cancels it after that long too, and then
    /// goes on waiting for its end.
    transfer_deadline: Duration,
    /// The transports this host's Transfer Server crosses hosts by in a handoff, the first
    /// preferred (`storage_config.handoff_transports`): what every session is told it opens with,
    /// and the only ones an import crosses hosts by.
    transports: Vec<hlse::kv::Transport>,
    /// The deployments' peer secrets, which the server's admission checks, and which every
    /// helper that talks to another host proves there ([`super::peers`]).
    pub(in crate::server) secrets: Secrets,
    /// Active imports awaiting peer calibration measurement or off-main-loop copy-manifest
    /// planning on the buffer-pool thread, keyed by task number.
    pending_plans: BTreeMap<u64, imports::PendingImportPlan>,
    /// Real Transfer Server calibrations fetched from peer Storage Servers via `Request::List`,
    /// keyed by peer endpoint.
    peer_calibrations: BTreeMap<String, PeerCalibration>,
    /// Peer endpoints currently being queried by a `peer-calibration` helper thread.
    measuring_peers: BTreeSet<String>,
    /// In-flight helper threads reading another host's retained weights (`Request::PeerWeights`)
    /// that will deliver `Notice::PeerWeights` via [`Self::notifier`].
    peer_weights: usize,
    /// Active receiver-side cross-host streaming follow streams (`Output::FollowRemote`).
    remote_follows: BTreeMap<(String, PoolTask), imports::RemoteFollowState>,
    /// Set while a live switchover is converging so active remote follows drain gracefully and
    /// new `FollowRemote` notices end immediately instead of spawning new `follow_at` threads.
    draining_remote_follows: bool,
    /// Stop handles of quarantined cross-host follow tasks kept alive until process exit (A5/R9).
    quarantined_follows: Vec<hosts::Stop>,
    /// Lender-side borrows opened via `Request::Follow` (as opposed to `Request::Borrow`), so
    /// `Request::Return` releases only the borrow without calling `give_back` on any final lend.
    /// Persisted across live switchover in `succession::State`.
    pub(in crate::server) peer_follow_borrows: BTreeSet<(ClientId, String, u32, u64)>,
}

/// One rank's part of a host region: the storage that holds it, its bytes
/// of a unit, and the pool number the connector maps it under.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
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
struct Running {
    session: Session,
    task: PoolTask,
    /// `(key, block_tokens, all_parts_moved)` per copy of a connector prefetch/store task;
    /// `block_tokens` comes directly from the class's `Context::Appended { positions }`.
    keys: Vec<(Key, u16, bool)>,
    waiting: usize,
    /// Of the parts `waiting`, those lost on another host, whose end is never heard.
    lost: usize,
    ok: bool,
    /// The task was told to stop: what it has not started, it does not.
    stopped: bool,
    /// What stops its transfers on other hosts' Transfer Servers.
    cancels: Vec<hosts::Stop>,
    /// For an import from a lend of another host: what has the helper return the lend once
    /// dropped ([`imports`]).
    release: Option<mpsc::Sender<()>>,
    /// For an import from a lend of this host, the lender's session and owner, whose lend
    /// ends with the task.
    lend: Option<(PoolSession, storage::runtime::OwnerId)>,
    /// For an import, when each of its stages ended, which its logs state.
    import: Option<imports::ImportClock>,
}

impl Running {
    fn new(session: Session, task: PoolTask, keys: Vec<(Key, u16, bool)>) -> Self {
        Self {
            session,
            task,
            keys,
            waiting: 0,
            lost: 0,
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

    /// What every deployment's pool holds on each tier, for the cluster directory report.
    pub(super) fn holdings(&self) -> io::Result<Vec<(String, Vec<Holding>)>> {
        self.thread.call(|pools| pools.holdings())
    }

    /// The Mooncake object shape groups for `deployment`'s host regions known on this node,
    /// grouped per host region so directory store-hit queries match only compatible layouts and
    /// tensor-parallel head slices.
    pub(super) fn deployment_shapes(
        &self,
        deployment: &str,
    ) -> Vec<Vec<crate::directory::ObjectShape>> {
        let mut by_region: BTreeMap<&str, Vec<crate::directory::ObjectShape>> = BTreeMap::new();
        for ((of, region, rank), part) in &self.parts {
            if of != deployment {
                continue;
            }
            let shape = part_shape(region, *rank, part.bytes);
            by_region
                .entry(region.as_str())
                .or_default()
                .push(crate::directory::ObjectShape {
                    layout: shape.layout,
                    kv_head_offset: shape.kv_head_offset,
                    kv_head_count: shape.kv_head_count,
                });
        }
        by_region.into_values().collect()
    }

    /// A peer connection closed: its borrows in every deployment's pool are held from now on by
    /// their revocations, which the returned [`Revoke`]s ask for, by deployment. A closed
    /// connection is no end of the reads its host may still run, so no borrow ends here.
    pub(super) fn peer_gone(&mut self, peer: ClientId) -> Vec<(String, Revoke)> {
        self.peer_follow_borrows
            .retain(|(client, ..)| *client != peer);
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
        placement::units(&self.part_bytes, deployment, page)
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
        placement::run_bytes(&self.part_bytes, &self.places, deployment, memories, pages)
    }

    /// The head published `epoch` of `deployment`: its update is committed,
    /// and what it made in the buffer pool is every epoch's.
    pub(super) fn commit_update(&self, deployment: &str, epoch: u64) {
        let named = deployment.to_owned();
        self.thread
            .send(move |pools| pools.commit_update(&named, epoch));
    }

    /// The head retired `epoch` of `deployment` on trial: its update is
    /// rolled back, and what it made in the buffer pool is evicted once its
    /// last session is closed.
    pub(super) fn roll_back(&mut self, deployment: &str, epoch: u64) {
        let session = (deployment.to_owned(), epoch);
        let held = self
            .open
            .keys()
            .chain(self.gone.keys())
            .any(|(of, at, _)| of == deployment && *at == epoch);
        if held {
            self.rolled.insert(session);
            return;
        }
        let named = deployment.to_owned();
        self.thread
            .send(move |pools| pools.roll_back(&named, epoch));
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
        self.open
            .keys()
            .chain(self.gone.keys())
            .filter(|(of, ..)| of == deployment)
            .map(|(_, epoch, _)| *epoch)
            .collect()
    }

    fn with(thread: polling::Thread, settings: &ServerSettings) -> io::Result<Self> {
        Ok(Self {
            thread,
            open: BTreeMap::new(),
            gone: BTreeMap::new(),
            hosts: BTreeMap::new(),
            part_bytes: BTreeMap::new(),
            parts: BTreeMap::new(),
            host_names: BTreeMap::new(),
            unnamed: Vec::new(),
            retiring: BTreeSet::new(),
            next_pool: 1,
            places: BTreeMap::new(),
            places_version: 0,
            remote: BTreeMap::new(),
            running: BTreeMap::new(),
            next: 1,
            lost: Vec::new(),
            lost_here: Vec::new(),
            quarantined: BTreeMap::new(),
            rolled: BTreeSet::new(),
            versions: BTreeMap::new(),
            transfer_deadline: settings.transfer_deadline(),
            transports: settings.handoff_transports.clone(),
            secrets: Secrets::default(),
            pending_plans: BTreeMap::new(),
            peer_calibrations: BTreeMap::new(),
            measuring_peers: BTreeSet::new(),
            peer_weights: 0,
            remote_follows: BTreeMap::new(),
            draining_remote_follows: false,
            quarantined_follows: Vec::new(),
            peer_follow_borrows: BTreeSet::new(),
        })
    }

    /// Records a newly spawned `peer-weights` helper thread delivering via [`Self::notifier`].
    pub(super) fn note_peer_weights_started(&mut self) {
        self.peer_weights += 1;
    }

    /// Records completion of one `peer-weights` helper thread.
    pub(super) fn note_peer_weights_finished(&mut self) {
        self.peer_weights = self.peer_weights.saturating_sub(1);
    }

    /// Whether no off-main-loop peer helper threads or import planning jobs are currently in
    /// flight.
    pub(super) fn peer_weights_idle(&self) -> bool {
        self.peer_weights == 0 && self.measuring_peers.is_empty() && self.pending_plans.is_empty()
    }

    /// The current mutation version of `places`, tracked by a handover's pre-copy phase.
    pub(in crate::server) fn places_version(&self) -> u64 {
        self.places_version
    }

    /// A snapshot of every placed device-region rank for a handover's pre-copy phase.
    pub(in crate::server) fn places_snapshot(&self) -> Places {
        self.places
            .iter()
            .map(|(place, rank)| (place.clone(), rank.clone()))
            .collect()
    }

    /// Starts carrying the pools to a handover's successor through `outbox`
    /// ([`polling::Pools::snapshot`]).
    ///
    /// # Errors
    ///
    /// Fails when a pool has no image or the pools' thread ended.
    pub(crate) fn precopy(&self, outbox: Outbox) -> io::Result<()> {
        self.thread.call(move |pools| pools.snapshot(outbox))?
    }

    /// Places the boundary of a switchover once no pool task runs on a child or another host,
    /// no part of one is lost here or on a lost child, and the pools' thread has no task
    /// Whether main-loop-tracked pool tasks (or lost-child tasks or active receiver-side remote
    /// follows) are still outstanding.
    pub(crate) fn has_active_tasks(&self) -> bool {
        !self.lost.is_empty()
            || !self.lost_here.is_empty()
            || !self.running.is_empty()
            || !self.remote_follows.is_empty()
            || !self.pending_plans.is_empty()
            || !self.measuring_peers.is_empty()
    }

    /// Gracefully drains all receiver-side cross-host follow helpers during switchover convergence
    /// so no `follow_at` helper thread or remote `Follow` entry crosses the boundary orphaned.
    pub(in crate::server) fn drain_remote_follows(&mut self) {
        if self.draining_remote_follows {
            return;
        }
        self.draining_remote_follows = true;
        self.thread.send(polling::Pools::close_remote_follows);
    }

    /// Re-enables receiver-side cross-host follow helpers after a refused switchover.
    pub(in crate::server) fn resume_remote_follows(&mut self) {
        self.draining_remote_follows = false;
    }

    /// Stops the buffer pools' thread at a switchover boundary when no pool task is
    /// outstanding but the quarantined ones: the thread stops serving in the same call
    /// ([`polling::Pools::boundary`]). Returns each deployment's polling boundary and its queue
    /// descriptor slots in `fds`; `None` while a task or maintenance sweep runs, the pools serving
    /// on. The sessions stay this server's until the successor serves them ([`Self::retire`]) or
    /// refuses them ([`Self::resume_serving`]).
    ///
    /// # Errors
    ///
    /// Fails when the pools' thread ended or a pool's boundary cannot be placed.
    pub(in crate::server) fn boundary(
        &self,
        fds: &mut service::FdTable,
    ) -> io::Result<Option<PoolBoundaries>> {
        if self.has_active_tasks() {
            return Ok(None);
        }
        let quarantined: BTreeSet<(String, PoolTask)> = self.quarantined.keys().cloned().collect();
        let Some((pools, descriptors)) = self
            .thread
            .call(move |pools| pools.boundary(&quarantined))??
        else {
            return Ok(None);
        };
        let queue_fds = descriptors.into_iter().map(|fd| fds.push(fd)).collect();
        Ok(Some((pools, queue_fds)))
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
        self.versions.values().copied().collect()
    }

    /// Restores [`Sessions`] from a predecessor's boundary polling state and queue pair
    /// descriptors in `fds`, taking over `restoring`. The caller populates the session metadata
    /// tables directly from `succession::State` before calling [`Self::refresh_next_pool`].
    ///
    /// # Errors
    ///
    /// Fails when a queue descriptor slot is invalid or the thread cannot take the pools over
    /// ([`polling::Pools::take_over`]).
    pub(in crate::server) fn take_over_thread(
        (pools, queue_fds): PoolBoundaries,
        fds: &mut service::FdTable,
        places: PlacesMap,
        restoring: Restoring,
        settings: &ServerSettings,
    ) -> io::Result<Self> {
        let queues = queue_fds
            .into_iter()
            .map(|slot| fds.take(slot))
            .collect::<io::Result<Vec<_>>>()?;
        restoring
            .thread
            .call(move |thread| thread.take_over(pools, queues))??;
        let mut sessions = Self::with(restoring.thread, settings)?;
        sessions.places = places;
        Ok(sessions)
    }

    /// Recomputes `next_pool` above every restored host-part pool number.
    pub(in crate::server) fn refresh_next_pool(&mut self) {
        self.next_pool = self
            .parts
            .values()
            .map(|part| part.pool + 1)
            .max()
            .unwrap_or(1);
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
        if self.open.contains_key(&engine) || self.gone.contains_key(&engine) {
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
                    .hosts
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
        // The pool states the version it opened the session in, from the window both speak.
        if let Some(version) = opened.version {
            self.versions.insert(pool, version);
        }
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
            self.hosts.insert(
                (deployment.to_owned(), region.name.clone()),
                (effective_limit, region.unit_bytes, region.part_bytes),
            );
        }
        for region in &open.regions {
            self.part_bytes.insert(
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
        self.unnamed.retain(|held| !named(held));
        self.retiring.retain(|held| !named(held));
        self.host_names.insert(engine.clone(), names);
        self.open.insert(engine, (id, pool));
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
            .open
            .iter()
            .find(|((of, at, _), (head, _))| of == deployment && *at == epoch && *head == id);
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
            .open
            .keys()
            .chain(self.gone.keys())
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
        self.rolled.remove(&session)
    }

    /// Resolves the engine epoch owning buffer-pool session `pool` of `deployment`, while open or
    /// waiting for its engine's processes to exit.
    pub(super) fn session_epoch(&self, deployment: &str, pool: PoolSession) -> Option<u64> {
        self.open
            .iter()
            .map(|(engine, (_, id))| (engine, *id))
            .chain(self.gone.iter().map(|(engine, id)| (engine, *id)))
            .find(|((of, ..), id)| of == deployment && *id == pool)
            .map(|((_, epoch, _), _)| *epoch)
    }

    /// Resolves the currently connected head [`ClientId`] owning buffer-pool session `pool` of
    /// `deployment`, if that head is still connected.
    pub(super) fn session_head_client(
        &self,
        deployment: &str,
        pool: PoolSession,
    ) -> Option<ClientId> {
        self.open
            .iter()
            .find(|((of, ..), (_, id))| of == deployment && *id == pool)
            .map(|(_, (client, _))| *client)
    }

    /// See [`Request::Grant`], from the local head `id` of `epoch` of `deployment`: the run of
    /// consecutive segments from unit `first`, each with its units.
    pub(super) fn grant(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        region: &str,
        (first, run): (u32, Vec<(Segment, u32)>),
        holders: SegmentHolders,
    ) -> Result<Handling, (ErrorKind, String)> {
        self.session_head(id, deployment, epoch)?;
        let (named, region_name) = (deployment.to_owned(), region.to_owned());
        let segments = run.len();
        let granted = Grant { epoch, first, run };
        self.thread
            .call(move |pools| pools.grant(&named, &region_name, granted, &holders.read()))
            .map_err(resource)?
            .map_err(|refusal| invalid(&format!("{region}: {refusal}")))?;
        tracing::debug!(
            deployment,
            region,
            epoch,
            first,
            segments,
            "a run of segments joined a memory space"
        );
        Ok(Handling::Response(Response::Granted, Vec::new()))
    }

    /// See [`Request::Withdraw`], from the local head `id` of `epoch` of `deployment`.
    pub(super) fn withdraw(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        region: &str,
        segment: Segment,
    ) -> Result<Handling, (ErrorKind, String)> {
        self.session_head(id, deployment, epoch)?;
        let (named, region_name) = (deployment.to_owned(), region.to_owned());
        self.thread
            .call(move |pools| pools.withdraw(&named, &region_name, segment, Some(epoch)))
            .map_err(resource)?
            .map_err(|refusal| invalid(&format!("{region}: {refusal}")))?;
        tracing::debug!(
            deployment,
            region,
            epoch = segment.epoch,
            ordinal = segment.ordinal,
            "a segment left a memory space"
        );
        Ok(Handling::Response(Response::Withdrawn, Vec::new()))
    }

    /// See [`Request::Segments`], from the local head `id` of `epoch` of `deployment`.
    pub(super) fn segments(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        region: &str,
    ) -> Result<Handling, (ErrorKind, String)> {
        let engine = self.session_head(id, deployment, epoch)?;
        let caller = self.open.get(&engine).map(|&(_, pool)| pool);
        let (named, region_name) = (deployment.to_owned(), region.to_owned());
        let (segments, peer_mapped_units, sessions) = self
            .thread
            .call(move |pools| pools.segments(&named, &region_name, caller, epoch))
            .map_err(resource)?
            .map_err(|refusal| invalid(&format!("{region}: {refusal}")))?;
        Ok(Handling::Response(
            Response::Segments {
                segments,
                peer_mapped_units,
                sessions: Some(sessions),
            },
            Vec::new(),
        ))
    }

    /// See [`Request::AttachHost`], from the local head `id` of `epoch` of `deployment`.
    pub(super) fn attach_host(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        attach: &::storage::runtime::HostAttachment,
    ) -> Result<Handling, (ErrorKind, String)> {
        let engine = self.session_head(id, deployment, epoch)?;
        let Some(&(_, pool)) = self.open.get(&engine) else {
            return Err(invalid("the engine holds no open session"));
        };
        let (named, payload) = (deployment.to_owned(), attach.clone());
        let (region, units, pool_limit) = self
            .thread
            .call(move |pools| pools.attach_host(&named, pool, &payload))
            .map_err(resource)?
            .map_err(|refusal| invalid(&refusal))?;
        let key = (deployment.to_owned(), attach.region.name.clone());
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
        let effective_limit = match self.hosts.entry(key.clone()) {
            std::collections::btree_map::Entry::Occupied(mut occupied) => {
                let current = occupied.get().0;
                // Keep the stored host limit aligned with `authoritative_limit` while no backing
                // memfd has been created yet; once any part exists, preserve its immutable length.
                let has_parts = self
                    .parts
                    .keys()
                    .any(|(of, name, _)| of == deployment && name == &attach.region.name);
                if !has_parts && authoritative_limit > current {
                    occupied.get_mut().0 = authoritative_limit;
                    authoritative_limit
                } else {
                    current
                }
            }
            std::collections::btree_map::Entry::Vacant(vacant) => {
                vacant.insert((
                    authoritative_limit,
                    attach.region.unit_bytes,
                    attach.region.part_bytes,
                ));
                authoritative_limit
            }
        };
        self.part_bytes
            .insert(key.clone(), attach.region.part_bytes);
        self.unnamed.retain(|held| *held != key);
        self.retiring.remove(&key);
        let names = self.host_names.entry(engine).or_default();
        if !names.contains(&attach.region.name) {
            names.push(attach.region.name.clone());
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

    /// See [`Request::DetachHost`], from the local head `id` of `epoch` of `deployment`.
    /// Returns `(retired, released_parts)` so the main loop releases retired host memfds at once.
    pub(super) fn detach_host(
        &mut self,
        id: ClientId,
        (deployment, epoch): (&str, u64),
        region: &str,
    ) -> Result<DetachedHost, (ErrorKind, String)> {
        let engine = self.session_head(id, deployment, epoch)?;
        let Some(&(_, pool)) = self.open.get(&engine) else {
            return Err(invalid("the engine holds no open session"));
        };
        let (named, reg_name) = (deployment.to_owned(), region.to_owned());
        let (retired, unnamed) = self
            .thread
            .call(move |pools| pools.detach_host(&named, pool, &reg_name))
            .map_err(resource)?;
        if let Some(names) = self.host_names.get_mut(&engine) {
            names.retain(|name| name != region);
        }
        let released = if unnamed {
            if retired {
                self.release_region(deployment, region)
            } else {
                self.retiring
                    .insert((deployment.to_owned(), region.to_owned()));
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
    pub(super) fn close_engine(&mut self, engine: &Engine) -> bool {
        let Some(pool) = self
            .open
            .remove(engine)
            .map(|(_, pool)| pool)
            .or_else(|| self.gone.remove(engine))
        else {
            return false;
        };
        self.versions.remove(&pool);
        self.remote.remove(engine);
        // The host regions the session named that no other session names become unnamed, after
        // those unnamed before them.
        for region in self.host_names.remove(engine).unwrap_or_default() {
            let deployment = &engine.0;
            let named = self
                .host_names
                .iter()
                .any(|((of, ..), names)| of == deployment && names.contains(&region));
            let held = (deployment.clone(), region);
            if !named && !self.unnamed.contains(&held) && !self.retiring.contains(&held) {
                self.unnamed.push(held);
            }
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
        true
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
        let hosted = self
            .hosts
            .contains_key(&(deployment.to_owned(), region.to_owned()));
        let taken = (deployment.to_owned(), region.to_owned(), part);
        let held = self.parts.contains_key(&taken);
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
        };
        self.places.insert(place, rank);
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
            .hosts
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
        };
        self.places.insert(place, rank);
        self.places_version += 1;
        self.remote
            .entry(engine)
            .or_default()
            .insert((part, endpoint.to_owned()));
        Ok(Handling::Response(Response::Placed, Vec::new()))
    }

    /// The bytes the parts of the host region `region` of `deployment` take on this host: each
    /// part's bytes of a unit over the region's numbering.
    fn region_bytes(&self, deployment: &str, region: &str) -> u64 {
        let limit = self
            .hosts
            .get(&(deployment.to_owned(), region.to_owned()))
            .map_or(0, |(limit, ..)| u64::from(*limit));
        self.parts
            .iter()
            .filter(|((of, name, _), _)| of == deployment && name == region)
            .map(|(_, part)| limit.saturating_mul(part.bytes))
            .sum()
    }

    /// The storages of every part of a host region this host holds.
    pub(super) fn part_storages(&self) -> Vec<StorageId> {
        self.parts.values().map(|part| part.storage).collect()
    }

    /// Keeps the host tiers within their share of the host's memory before `adding` more bytes
    /// of parts: half of `room`, the host memory available to them (what the host has available
    /// and what their parts already take). The host tiers are the parts of every host region of
    /// every deployment, named by a session or not. While they and `adding` outgrow that share,
    /// the host region that has been unnamed longest retires ([`polling::Pools::retire_region`]):
    /// its cached copies leave the pool, and its parts are released once nothing holds a block
    /// of it, at once when nothing does. Returns the parts of the regions retired at once, for
    /// the main loop to release; a region still held is released on its
    /// [`Notice::HostRegionRetired`].
    ///
    /// Within the share, a region no session names keeps its parts and its copies, so a session
    /// of the same layout that opens later, as after a restart, finds them.
    pub(super) fn fit_host_tiers(&mut self, adding: u64, room: u64) -> Vec<(StorageId, u64)> {
        let leaving: u64 = self
            .retiring
            .iter()
            .map(|(deployment, region)| self.region_bytes(deployment, region))
            .sum();
        let held: u64 = self
            .parts
            .keys()
            .map(|(deployment, region, _)| (deployment.clone(), region.clone()))
            .collect::<BTreeSet<_>>()
            .iter()
            .map(|(deployment, region)| self.region_bytes(deployment, region))
            .sum();
        let share = room / 2;
        let mut kept = held.saturating_sub(leaving).saturating_add(adding);

        let mut released = Vec::new();
        while kept > share && !self.unnamed.is_empty() {
            let (deployment, region) = self.unnamed.remove(0);
            let bytes = self.region_bytes(&deployment, &region);
            let (named, name) = (deployment.clone(), region.clone());
            let retired = match self
                .thread
                .call(move |pools| pools.retire_region(&named, &name))
            {
                Ok(retired) => retired,
                Err(error) => {
                    tracing::error!(%error, "the buffer pools' thread retired no host region");
                    self.unnamed.insert(0, (deployment, region));
                    break;
                }
            };
            tracing::info!(
                deployment,
                region,
                bytes,
                held = kept,
                share,
                retired,
                "the host tiers outgrow their share of the host's memory; an unnamed host region \
                 retires"
            );
            if retired {
                released.extend(self.release_region(&deployment, &region));
            } else {
                self.retiring.insert((deployment, region));
            }
            kept = kept.saturating_sub(bytes);
        }
        released
    }

    /// Forgets the retired host region `region` of `deployment` and returns its parts on this
    /// host, each as its storage and the pool number the connector maps it under, for the main
    /// loop to release: a session that names the region again creates its parts anew.
    fn release_region(&mut self, deployment: &str, region: &str) -> Vec<(StorageId, u64)> {
        let key = (deployment.to_owned(), region.to_owned());
        self.hosts.remove(&key);
        self.part_bytes.remove(&key);
        self.unnamed.retain(|held| *held != key);
        self.retiring.remove(&key);
        let places_before = self.places.len();
        self.places
            .retain(|(of, _, name, ..), _| !(of == deployment && name == region));
        if self.places.len() != places_before {
            self.places_version += 1;
        }
        let released: Vec<(StorageId, u64)> = self
            .parts
            .iter()
            .filter(|((of, name, _), _)| of == deployment && name == region)
            .map(|(_, part)| (part.storage, part.pool))
            .collect();
        self.parts
            .retain(|(of, name, _), _| !(of == deployment && name == region));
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
        if !self.retiring.contains(&key) {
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
            self.retiring.remove(&key);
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
        let Some(&(limit, unit_bytes, _)) =
            self.hosts.get(&(deployment.to_owned(), region.to_owned()))
        else {
            return Err(invalid(&format!(
                "{region} is no host region a session of {deployment} stated"
            )));
        };
        let key = (deployment.to_owned(), region.to_owned(), part);
        if let Some(held) = self.parts.get(&key) {
            if held.bytes != bytes {
                return Err(invalid(&format!(
                    "part {part} of {region} holds {} bytes of a unit, not {bytes}",
                    held.bytes
                )));
            }
            return Ok(Ok((limit, held.storage)));
        }
        let others: u64 = self
            .parts
            .iter()
            .filter(|((of, name, _), _)| of == deployment && name == region)
            .map(|(_, part)| part.bytes)
            .sum();
        if bytes == 0 || others + bytes > unit_bytes {
            return Err(invalid(&format!(
                "{region}'s parts would hold {} of its {unit_bytes} bytes of a unit",
                others + bytes
            )));
        }
        Ok(Err(limit))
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
        self.parts.insert(
            (deployment.to_owned(), region.to_owned(), part),
            Part {
                storage,
                bytes,
                pool,
            },
        );
    }

    /// Returns every host-region part that `mark_offered` accepts as not yet offered to the
    /// connector: `(pool_id, page_shape, unit_limit, storage_id)`.
    pub(super) fn unoffered_parts(
        &self,
        mut mark_offered: impl FnMut(u64) -> bool,
    ) -> Vec<(u64, PageShape, u32, StorageId)> {
        let mut offered = Vec::new();
        for ((deployment, region, rank), part) in &self.parts {
            if !mark_offered(part.pool) {
                continue;
            }
            let limit = self
                .hosts
                .get(&(deployment.clone(), region.clone()))
                .map_or(0, |(limit, ..)| *limit);
            offered.push((
                part.pool,
                part_shape(region, *rank, part.bytes),
                limit,
                part.storage,
            ));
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
        self.parts
            .get(&(deployment.to_owned(), region.to_owned(), rank))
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
        let held = self
            .parts
            .get(&(deployment.to_owned(), region.to_owned(), part));
        let Some(pool) = held.map(|held| held.pool) else {
            return Err(invalid(&format!(
                "this host holds no part {part} of a host region {region} of {deployment}"
            )));
        };
        let limit = self
            .hosts
            .get(&(deployment.to_owned(), region.to_owned()))
            .map_or(0, |(limit, ..)| *limit);
        if let Some((_, unit)) = pages.iter().find(|(_, unit)| *unit >= limit) {
            return Err(invalid(&format!(
                "unit {unit} lies past the {limit} units of {region}"
            )));
        }
        Ok(pool)
    }

    /// Moves `engine`'s open session, whose opener's connection closed, into the sessions that
    /// wait for their engine's processes to be out ([`Self::close_engine`]).
    pub(super) fn mark_engine_gone(&mut self, engine: &Engine) {
        if let Some((_, pool)) = self.open.remove(engine) {
            self.gone.insert(engine.clone(), pool);
        }
    }

    /// Drains all waiting notices from the buffer pool's thread and remote helpers.
    pub(super) fn take_notices(&self) -> Vec<Pending> {
        self.thread.notices().into_iter().map(Pending).collect()
    }

    /// Applies one notice to the session state and returns any local child-process work the main
    /// loop must perform; an import's copies are planned by this host's `calibration`.
    pub(super) fn prepare_notice(
        &mut self,
        Pending(notice): Pending,
        connector_connected: bool,
        calibration: Calibration<'_>,
    ) -> Option<Dispatch> {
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
            Notice::PartsLost { number, parts } => {
                self.parts_lost(number, parts);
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
                work,
                lent,
            } => self.borrowed(number, &endpoint, &work, lent, calibration),
            Notice::Returned { number, returned } => {
                self.returned(number, returned);
                None
            }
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
            Notice::RegionCapLifted { deployment, client } => {
                let engine = self
                    .open
                    .iter()
                    .find(|((dep, ..), (_, pool))| *dep == deployment && *pool == client)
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
            } => Some(Dispatch::PeerEvent {
                peer,
                event: Event::FollowBatch {
                    deployment,
                    session,
                    owner: owner.0,
                    pages: blocks,
                },
            }),
            Notice::FollowEnded {
                deployment,
                peer,
                session,
                owner,
            } => Some(Dispatch::PeerEvent {
                peer,
                event: Event::FollowEnded {
                    deployment,
                    session,
                    owner: owner.0,
                },
            }),
            Notice::FollowRemoteStarted {
                deployment,
                task,
                endpoint,
                lent,
            } => {
                self.follow_remote_started(deployment, task, endpoint, lent);
                None
            }
            Notice::FollowRemoteBatch {
                deployment,
                task,
                pages,
            } => {
                self.follow_remote_batch(deployment, task, pages);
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
                    if let Some(running) = self.running.get_mut(&number) {
                        running.cancels.push(cancel);
                    }
                }
                Err(error) => {
                    tracing::warn!(deployment, %error, "a transfer on another host cannot start");
                    failed += 1;
                }
            }
        }
        if let Some(running) = self.running.get_mut(&number)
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
        let Some(running) = self.running.get_mut(&number) else {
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
        if running.waiting > running.lost {
            return;
        }
        let Some(running) = self.running.remove(&number) else {
            return;
        };
        if running.lost > 0 {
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
        let Some(running) = self.running.get_mut(&number) else {
            return;
        };
        running.ok &= ok;
        running.waiting = running.waiting.saturating_sub(parts);
        if running.waiting > running.lost {
            return;
        }
        let Some(mut running) = self.running.remove(&number) else {
            return;
        };
        if running.lost > 0 {
            self.quarantine(running);
            return;
        }
        if let Some(clock) = running.import.as_mut() {
            clock.copied();
        }
        if let Some(release) = &running.release {
            // A lend of another host: the import read what that host held lent only if the
            // borrow still stood once its reads ended, which the lender's acknowledgment of its
            // return shows (a borrow whose connection failed is revoked there, and its blocks
            // given again). The helper returns it now, and the task ends once it reported.
            let _ = release.send(());
            self.running.insert(number, running);
            return;
        }
        if let Some(clock) = &running.import {
            clock.ended(&running.session.0, number, running.ok);
        }
        let ((deployment, _), task, ok) = (running.session, running.task, running.ok);
        let lend = running.lend;
        let follow_key = (deployment.clone(), task);
        if self
            .remote_follows
            .get(&follow_key)
            .is_some_and(|state| state.stop_requested)
            && !self
                .running
                .values()
                .any(|other| other.session.0 == deployment && other.task == task)
            && let Some(state) = self.remote_follows.remove(&follow_key)
        {
            state.stop();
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
        let Some(running) = self.running.remove(&number) else {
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
        let Some(running) = self.running.get_mut(&number) else {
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
        self.lost_here.push((pid, number));
    }

    /// `parts` of the pool task `number` were lost: the helper's connection to the host that runs
    /// them failed, or the Transfer Server that runs them did not see their copies end, while
    /// they may still read or write the task's blocks, and their end is never heard. The pool
    /// fails the task at once
    /// ([`polling::Pools::lost`]), which answers its request and stops its other parts, and keeps
    /// its blocks; the task waits for its other parts' ends, and is quarantined once only lost
    /// ones remain.
    pub(super) fn parts_lost(&mut self, number: u64, parts: usize) {
        let Some(running) = self.running.get_mut(&number) else {
            return;
        };
        running.ok = false;
        running.lost = (running.lost + parts).min(running.waiting);
        let ((deployment, _), task) = (running.session.clone(), running.task);
        tracing::warn!(
            deployment,
            parts,
            "parts of a buffer pool task on another host were lost; the task failed and its blocks stay held"
        );
        let waiting = running.waiting > running.lost;
        self.thread.send(move |pools| pools.lost(&deployment, task));
        if waiting {
            return;
        }
        if let Some(running) = self.running.remove(&number) {
            self.quarantine(running);
        }
    }

    /// A task whose parts that did not end are all lost ([`Self::parts_lost`]) never ends here:
    /// the pool, which failed it, keeps every block its copies read and write (R9). An import's
    /// lend of this host ends now, as at the task's end, since the copies hold the lent blocks
    /// they read; a lend of another host stays borrowed for as long as this process serves,
    /// since that host's Transfer Server may still read the lent blocks for the task.
    fn quarantine(&mut self, running: Running) {
        let ((deployment, _), task) = (running.session, running.task);
        tracing::warn!(
            deployment,
            session = task.0.0,
            request = task.1.0,
            "a buffer pool task is quarantined: another host may still copy it, so its blocks stay held"
        );
        if let Some((session, owner)) = running.lend {
            let named = deployment.clone();
            self.thread
                .send(move |pools| pools.give_back(&named, session, owner));
        }
        if let Some(state) = self.remote_follows.remove(&(deployment.clone(), task)) {
            // Keep the follow helper's stop pipe alive without signaling it so the lender's
            // borrow stays held until this process exits (A5/R9).
            self.quarantined_follows.push(state.into_stop());
        }
        self.quarantined.insert((deployment, task), running.release);
    }

    /// The child process `pid` that ran a pool's task lost its connection:
    /// the task ends as failed once that process has exited.
    pub(super) fn pool_task_lost(&mut self, number: u64, pid: Option<u32>) {
        match pid {
            Some(pid) => self.lost.push((pid, number)),
            None => self.end_pool_task(number, false),
        }
    }

    /// Ends lost pool tasks whose child process is no longer in `running`.
    pub(super) fn settle_lost(&mut self, running: [Option<u32>; 2]) {
        let (still, out): (Vec<_>, Vec<_>) = std::mem::take(&mut self.lost)
            .into_iter()
            .partition(|(pid, _)| running.contains(&Some(*pid)));
        self.lost = still;
        for (_, number) in out {
            self.end_pool_task(number, false);
        }
        // A part lost on this host's Transfer Server ends once that process has exited: the
        // process's end ends every copy it posted, the proof its report could not give.
        let (still, out): (Vec<_>, Vec<_>) = std::mem::take(&mut self.lost_here)
            .into_iter()
            .partition(|(pid, _)| running.contains(&Some(*pid)));
        self.lost_here = still;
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
        let &(_, unit_bytes, part_bytes) = self.hosts.get(&key)?;
        let count = u32::try_from(unit_bytes.checked_div(part_bytes)?).ok()?;
        Some((count, part_bytes))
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
            .parts
            .iter()
            .filter(|((of, name, _), _)| of == deployment && name == region)
            .map(|((_, _, part), held)| (*part, None, held.bytes))
            .collect();
        let engines: Vec<&Engine> = self
            .open
            .iter()
            .map(|(engine, (_, pool))| (engine, *pool))
            .chain(self.gone.iter().map(|(engine, pool)| (engine, *pool)))
            .filter(|((of, ..), pool)| of == deployment && session.is_none_or(|of| of == *pool))
            .map(|(engine, _)| engine)
            .collect();
        let elsewhere: BTreeSet<(u32, String)> = engines
            .into_iter()
            .filter_map(|engine| self.remote.get(engine))
            .flat_map(|parts| parts.iter().cloned())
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
                    let held = (deployment.to_owned(), region.to_owned(), *part);
                    self.parts.get(&held)?.bytes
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
    ) -> BTreeMap<u32, &placement::Rank> {
        placement::ranks(&self.places, deployment, epoch, region, memory)
    }

    /// All placed ranks across every region of `(deployment, epoch, memory)`.
    fn memory_ranks(
        &self,
        deployment: &str,
        epoch: Option<u64>,
        memory: &str,
    ) -> Vec<(String, u32, &placement::Rank)> {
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
        let number = self.next;
        self.next += 1;
        let keys: Vec<(Key, u16, bool)> = copies
            .iter()
            .filter_map(|copy| copy.key.map(|key| (key, copy.tokens, true)))
            .collect();
        let deployment = session.0.clone();
        let running = Running::new(session.clone(), task, keys);
        self.running.insert(number, running);
        let started = if copies.iter().all(|copy| copy.key.is_none()) {
            placement::transfer_blocks(
                &self.part_bytes,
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
        if let Some(running) = self.running.get_mut(&number) {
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
        let engine = self.running.get(&number).map(|running| running.task.0.0);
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
                        let held = (deployment.to_owned(), region.clone(), part);
                        let Some(pool) = self.parts.get(&held).map(|held| held.pool) else {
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
        if let Some(running) = self.running.get_mut(&number) {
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
            .pending_plans
            .get(&number)
            .is_some_and(imports::PendingImportPlan::is_waiting_calibration)
        {
            self.pending_plans.remove(&number);
            self.end_pool_task(number, false);
        }
        Some(number)
    }
}
