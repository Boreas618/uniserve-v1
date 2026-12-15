//! The server's side of its Transfer Server, which copies bytes between the
//! storage the server holds.
//!
//! The server runs the Transfer Server ([`crate::transfer`]) as a child
//! process ([`Process`]) and starts it again when it ends. It says hello on the channel the
//! server made for it as [`Role::Transfer`](::storage::protocol::Role::Transfer), reports the
//! bandwidth of every link and its CUDA contexts' device storage
//! ([`Request::Measured`](::storage::protocol::Request::Measured)), and runs
//! the tasks heads and workers submit:
//!
//! 1. A client's [`Request::Submit`] names its spans by [`Region`]. The
//!    server checks that every region is storage of the client's deployment
//!    and every span lies within its region (a tensor's own bytes, a part's
//!    units) and writes no read-only tensor, resolves each region to an
//!    [`Allocation`] and a byte offset, and forwards the task as
//!    [`Event::Task`]. The first task that copies an allocation gives the
//!    Transfer Server its descriptor ([`Event::Allocation`]); a released
//!    allocation is taken back ([`Event::AllocationReleased`]) and unmapped
//!    once no task copies it.
//! 2. The Transfer Server reports each task's progress and end
//!    ([`Request::Copied`]), which the server relays to the submitter
//!    ([`Event::TaskProgress`], [`Event::TaskEnded`]).
//! 3. A cancellation, by task or by update, and a submitter whose connection
//!    closes cancel tasks ([`Event::Cancel`]); each still ends with its
//!    report, since bytes may be in flight until then. A task whose copy with
//!    another host the Transfer Server did not see end ends lost
//!    ([`TaskStatus::Lost`]): that copy may still write its destinations, so
//!    the submitter, or the buffer pool for its own task, keeps them out of
//!    use.
//!
//! The server submits tasks of its own too: an epoch's weights moving
//! between its GPUs and host storage ([`crate::moves`]) copy whole storages,
//! and each task's end goes to its move rather than to a client.
//!
//! A span's source on another host ([`Region::Remote`]) is forwarded as
//! that host's region ([`Allocation::Remote`]), which this server cannot
//! check: the Transfer Server has that host's server expose the ranges its
//! moves reach and READs them.
//!
//! The other direction serves another host's Transfer Server, a
//! [`Role::Peer`] that proved its deployment's peer secret ([`super::peers`]):
//! its [`Request::Expose`](::storage::protocol::Request::Expose) names byte
//! ranges of regions of the deployment here, which the server checks as a
//! task's spans are, and has the Transfer Server place in the staging it keeps
//! for the peer's connection ([`Event::Register`]): bounce buffers registered
//! with its agent once, which each range is copied into first, so that the
//! peer's READs reach the peer's own staging alone, never live storage. The
//! peer's request waits until the Transfer Server reports the places and its
//! agent's metadata
//! ([`Request::Registered`](::storage::protocol::Request::Registered)), which
//! respond to it ([`Response::Exposed`]). The exposure lives until the peer
//! ends it ([`Request::Unexpose`](::storage::protocol::Request::Unexpose)) or
//! its connection closes, or the server revokes it; the Transfer Server then
//! lets its places go ([`Event::Deregister`]) and reports it
//! ([`Request::Deregistered`](::storage::protocol::Request::Deregistered)).
//! The staging of a peer whose connection closed is deregistered
//! ([`Event::PeerEnded`]).
//!
//! **Revocation.** A peer's borrow of a lend of this host's buffer pool is
//! held by the peer's connection, but its host reads the lent blocks over
//! other connections and RDMA registrations of its Transfer Server's, so the
//! connection's close proves nothing of those reads.
//! The pool then asks for the revocation of every reader of the borrowed
//! blocks ([`Revoke`]): the server deregisters every exposure whose ranges
//! reach the blocks' bytes, cancels every task of its Transfer Server that
//! copies them, refuses new ones, and answers the pool only once each
//! exposure's deregistration is reported (or its reader ended it) and each
//! task's end is reported (or its Transfer Server process exited): the pool
//! then releases the blocks ([`Revoke::revoked`]). An exposure that handed out
//! a device allocation's fabric handle is copied by the reader's own copy
//! engines, which no deregistration here stops: only its reader's end of it
//! answers for it.
//!
//! When the Transfer Server's connection closes, the server ends its
//! process, and every task it held fails once that process has exited,
//! since it may copy until then: a task's end is produced only after the
//! task stopped touching its regions (`tools/verification/device-storage`,
//! `TaskEnd`). The update a task served then aborts, and the next Transfer Server
//! maps the allocations of new tasks again. An exposure waiting for it is
//! refused, its live exposures end with the process, and the next Transfer
//! Server's agent registers ranges afresh when a peer asks again. While none is
//! connected a submission or an exposure is refused
//! ([`ErrorKind::Unavailable`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::os::fd::OwnedFd;
use std::sync::Arc;

use ::storage::protocol::{
    Allocation, Bandwidths, ContextBytes, ErrorKind, Event, Exposed, Extent, FabricExport,
    FabricHandle, Link, LinkDemand, LinkEnd, LinkShare, PeerReader, Priority, Region, Registration,
    Response, Role, Rounds, Sharing, Span, TaskListing, TaskStatus, TaskTotal, Throttle,
    TransferListing,
};

use super::exposures::{
    self, Bytes, Exposure, Exposures, ExposuresInFlight, ExposuresState, RegisteredOutcome,
};
use super::ledger::Store;
use super::succession::{EmptyWitness, MustBeEmpty};
use super::{Attachment, Handling, Server, StorageId, invalid, stale_claim};
use crate::ClientId;
use crate::buffer_pool::Revoke;
use crate::child::{Process, ProcessSnapshot};

/// A task the Transfer Server runs, as the server keeps it.
pub(super) struct Task {
    /// Who learns of the task's progress and end.
    owner: Owner,
    deployment: String,
    /// The update a head's task serves; `None` for a task the server runs for itself (a pool's
    /// task, a move of an epoch's weights), which no head's cancellation by update names.
    update: Option<u64>,
    priority: Priority,
    /// The bytes of all its spans, and those copied so far.
    bytes: u64,
    copied: u64,
    cancelled: bool,
    /// The Transfer Server process that ran the task lost its connection: this process (0 when
    /// it had already been reaped) may still copy the task's spans until it exits, and the task
    /// ends, as failed, only once it has ([`Server::settle_lost_tasks`]).
    lost: Option<u32>,
    /// The bytes of this host's allocations the task reads or writes, each move's from its
    /// first row's start to its last row's end.
    touches: Vec<Bytes>,
    /// The host-local links this task copies over (used to coordinate shared pool and end
    /// budgets across concurrent pre-copy tasks).
    links: BTreeSet<Link>,
    /// All local GPUs touched by any span of this task (including remote-source or
    /// remote-destination spans whose local endpoint is a GPU).
    gpus: BTreeSet<[u8; 16]>,
}

/// A `TaskStatus::Lost` task whose copies may still touch `touches` until `pid` exits.
struct LingeringTask {
    pid: u32,
    deployment: String,
    touches: Vec<Bytes>,
    token: Option<[u8; 16]>,
}

/// Who submitted a task, and learns of its progress and end.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Owner {
    /// A head or a worker, which receives its events.
    Client {
        id: ClientId,
        token: Option<[u8; 16]>,
    },
    /// Item `index` of the server's own weight move `number`.
    Move { number: u64, index: usize },
    /// The copies of the server's derivation `number` ([`super::derives`]).
    Derive { number: u64 },
    /// The buffer pool task the server numbered `number`: a transfer
    /// between worker groups ([`crate::sessions`]).
    Pool { number: u64 },
    /// The server's timing of a task's fixed cost ([`Server::time_task`]): a copy of one page
    /// between the two host storages `storages`, handed to the Transfer Server at `started`.
    Timing {
        started: std::time::Instant,
        storages: (StorageId, StorageId),
    },
}

/// A buffer pool transfer held while the Transfer Server starts up after server launch or exec.
pub(super) struct PendingPoolTransfer {
    pub(super) session: (String, u64),
    pub(super) number: u64,
    pub(super) priority: Priority,
    pub(super) local: Vec<Span>,
    pub(super) remote: super::sessions::RemoteTransfers,
}

/// An in-flight same-PID device-to-device buffer-pool import delegated to the importing engine
/// head ([`Event::LocalCopy`]), retained until [`::storage::protocol::Request::LocalCopyDone`] or
/// head disconnect so fallback to the Transfer Server or clean failure always settles the pool
/// task.
pub(super) struct PendingLocalCopy {
    pub(super) head: ClientId,
    pub(super) session: (String, u64),
    pub(super) priority: Priority,
    pub(super) spans: Vec<Span>,
}

/// A delegated [`Event::LocalCopy`] whose engine head requested Transfer Server fallback while
/// the Transfer Server was still starting up.
pub(super) struct FallbackLocalCopy {
    pub(super) session: (String, u64),
    pub(super) number: u64,
    pub(super) priority: Priority,
    pub(super) spans: Vec<Span>,
}

/// Read-mostly host hardware calibration reported by the Transfer Server (`Request::Measured`),
/// timed task overhead, and persistent CUDA context / VMM granularity tables.
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
pub(super) struct HostCalibration {
    /// Measured host-local link, end, remote-read, shared-pool, and pitched-row bandwidths.
    costs: super::sessions::CopyCosts,
    /// Host platform topology (`storage::hardware`).
    platform: Option<::storage::protocol::Platform>,
    /// Whether the connected Transfer Server's task cost was timed, or is being timed.
    timed: bool,
    /// Transfer Server CUDA context bytes per GPU: a host-level figure kept across restarts and
    /// switchovers so quotas reserve room while the next Transfer Server starts.
    contexts: Vec<ContextBytes>,
    /// Exact CUDA VMM allocation granularity (`cuMemGetAllocationGranularity`) per GPU.
    granularities: BTreeMap<[u8; 16], u64>,
    /// Whether the connected Transfer Server has reported its initial [`Request::Measured`].
    measured: bool,
    /// Shared immutable snapshot of `costs` handed to `Planner` workers via `Arc::clone` instead
    /// of deep-cloning calibration tables on every switchover `StartImport`.
    #[serde(skip)]
    cached: std::sync::OnceLock<Arc<super::sessions::CopyCosts>>,
}

impl HostCalibration {
    fn with_contexts(contexts: Vec<ContextBytes>) -> Self {
        Self {
            contexts,
            ..Self::default()
        }
    }

    fn gpu_granularity(&self, gpu: [u8; 16]) -> Option<u64> {
        self.granularities.get(&gpu).copied().filter(|&g| g > 0)
    }

    fn has_context_gpu(&self, gpu: [u8; 16]) -> bool {
        self.contexts.iter().any(|context| context.gpu == gpu)
    }

    fn host_link(&self, gpu: [u8; 16]) -> Option<u64> {
        let link = Link {
            source: LinkEnd::Host,
            destination: LinkEnd::Device { gpu },
        };
        self.costs
            .bandwidths
            .links
            .iter()
            .find(|measured| measured.link == link)
            .map(|measured| measured.bytes_per_second)
    }

    /// Merges a Transfer Server `Request::Measured` report; returns `true` if the host-to-host
    /// link arrived for the first time and the server should time fixed task overhead now.
    fn record_measured(
        &mut self,
        bandwidths: &Bandwidths,
        contexts: &[ContextBytes],
        platform: &Option<::storage::protocol::Platform>,
        granularities: &[([u8; 16], u64)],
    ) -> bool {
        self.measured = true;
        self.cached = std::sync::OnceLock::new();
        for measured in &bandwidths.links {
            match self
                .costs
                .bandwidths
                .links
                .iter_mut()
                .find(|entry| entry.link == measured.link)
            {
                Some(entry) => entry.clone_from(measured),
                None => self.costs.bandwidths.links.push(measured.clone()),
            }
        }
        for measured in &bandwidths.ends {
            match self
                .costs
                .bandwidths
                .ends
                .iter_mut()
                .find(|entry| entry.end == measured.end)
            {
                Some(entry) => entry.clone_from(measured),
                None => self.costs.bandwidths.ends.push(measured.clone()),
            }
        }
        for measured in &bandwidths.reads {
            match self
                .costs
                .bandwidths
                .reads
                .iter_mut()
                .find(|entry| entry.destination == measured.destination)
            {
                Some(entry) => entry.clone_from(measured),
                None => self.costs.bandwidths.reads.push(measured.clone()),
            }
        }
        if platform.is_some() {
            self.platform.clone_from(platform);
        }
        for measured in &bandwidths.pools {
            match self
                .costs
                .bandwidths
                .pools
                .iter_mut()
                .find(|entry| entry.pool.kind == measured.pool.kind)
            {
                Some(entry) => entry.clone_from(measured),
                None => self.costs.bandwidths.pools.push(measured.clone()),
            }
        }
        for measured in &bandwidths.rows {
            match self
                .costs
                .bandwidths
                .rows
                .iter_mut()
                .find(|entry| entry.class == measured.class)
            {
                Some(entry) => entry.clone_from(measured),
                None => self.costs.bandwidths.rows.push(measured.clone()),
            }
        }
        for context in contexts {
            tracing::info!(
                gpu = %platform::DeviceUuid(context.gpu),
                bytes = context.bytes,
                "the Transfer Server's CUDA context"
            );
            match self
                .contexts
                .iter_mut()
                .find(|entry| entry.gpu == context.gpu)
            {
                Some(entry) => *entry = *context,
                None => self.contexts.push(*context),
            }
        }
        for &(gpu, granularity) in granularities {
            if granularity > 0 {
                self.granularities.insert(gpu, granularity);
            }
        }
        let host = Link {
            source: LinkEnd::Host,
            destination: LinkEnd::Host,
        };
        if !self.timed
            && bandwidths
                .links
                .iter()
                .any(|measured| measured.link == host)
        {
            self.timed = true;
            true
        } else {
            false
        }
    }

    /// Clears per-process link/pool measurements on disconnect while preserving host-level CUDA
    /// context sizes and VMM granularities across Transfer Server restarts.
    fn clear_on_disconnect(&mut self) {
        self.costs.bandwidths = Bandwidths::default();
        self.platform = None;
        self.costs.task_ns = None;
        self.timed = false;
        self.measured = false;
        self.cached = std::sync::OnceLock::new();
    }

    fn set_task_ns(&mut self, cost: u64) {
        self.costs.task_ns = Some(cost);
        self.cached = std::sync::OnceLock::new();
    }

    fn shared_costs(&self) -> Arc<super::sessions::CopyCosts> {
        Arc::clone(self.cached.get_or_init(|| Arc::new(self.costs.clone())))
    }
}

/// Unified open transfer session record (consolidating owner connection and pinned GPU list so
/// live switchover preserves exact per-session GPU holds instead of dropping `session_gpus`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(in crate::server) struct TransferSession {
    pub(super) owner: ClientId,
    pub(super) gpus: Vec<[u8; 16]>,
}

/// Registered peer fabric-import cache watchers and the storages whose fabric handles were
/// handed out to each watcher via [`Request::Expose`], carried whole-struct across live server
/// switchover so remote peers never retain orphaned CUDA fabric imports past storage release.
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
pub(super) struct FabricWatchersState {
    /// Active watcher connections: `watcher_client -> (deployment, reader)`.
    pub(super) watchers: BTreeMap<ClientId, (String, PeerReader)>,
    /// Index from `(deployment, reader)` to its active watcher connection.
    pub(super) by_reader: BTreeMap<(String, PeerReader), ClientId>,
    /// Storages whose fabric handle was exposed to at least one active watcher:
    /// `storage -> (handle, set of watcher connections)`.
    pub(super) cached_by: BTreeMap<StorageId, (FabricHandle, BTreeSet<ClientId>)>,
    /// Next eviction sequence number (`>= 1`) assigned to [`Event::EvictFabric`].
    pub(super) next_seq: u64,
}

impl FabricWatchersState {
    fn next_eviction_seq(&mut self) -> u64 {
        let seq = self.next_seq.max(1);
        self.next_seq = seq.wrapping_add(1).max(1);
        seq
    }
}

/// Complete persistent state of [`Transfers`] serialized whole-struct across live switchover.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(in crate::server) struct TransfersState {
    pub(super) client: Option<ClientId>,
    pub(super) next_task: u64,
    pub(super) sessions: BTreeMap<u64, TransferSession>,
    pub(super) next_session: u64,
    /// Storages given to the connected Transfer Server until freed.
    pub(super) mapped: BTreeSet<StorageId>,
    /// Measured host link/end/pool/row calibration, CUDA context sizes, and VMM granularities.
    pub(super) calibration: HostCalibration,
    /// Per-deployment submitted/copied byte totals by priority.
    totals: BTreeMap<String, [Total; Priority::COUNT]>,
    /// Strictly monotonic launch generation of this host's Transfer Server process (incremented
    /// only after the prior Transfer Server has been reaped via kernel `pidfd`).
    generation: u64,
    /// Active peer fabric-cache watchers and the exposed storages each watcher may hold imported.
    #[serde(default)]
    pub(super) fabric_watchers: FabricWatchersState,
}

impl TransfersState {
    fn new(contexts: Vec<ContextBytes>) -> Self {
        Self {
            client: None,
            next_task: 1,
            sessions: BTreeMap::new(),
            next_session: 1,
            mapped: BTreeSet::new(),
            calibration: HostCalibration::with_contexts(contexts),
            totals: BTreeMap::new(),
            generation: 0,
            fabric_watchers: FabricWatchersState::default(),
        }
    }

    /// Advances and returns the next Transfer Server launch generation (called strictly after any
    /// prior Transfer Server process has been reaped via kernel `pidfd`).
    pub(super) fn next_generation(&mut self) -> u64 {
        self.generation = self.generation.saturating_add(1);
        self.generation
    }
}

/// Whole-struct switchover boundary payload for [`Transfers`].
#[derive(serde::Serialize, serde::Deserialize)]
pub(in crate::server) struct TransfersBoundary {
    pub(in crate::server) process: ProcessSnapshot,
    pub(in crate::server) state: TransfersState,
    pub(in crate::server) exposures: ExposuresState,
}

/// Tracking state for one freed storage awaiting physical release by the local Transfer Server
/// and/or remote peer fabric watchers before its GPU bytes are reclaimed or worker RPCs settle.
pub(super) struct ReleasingStorage {
    device_release: Option<(hlse_core::device_storage::LocationId, u64)>,
    /// Awaiting `Request::Released` from this host's Transfer Server.
    local: bool,
    /// Peer watchers queued in `unsent_fabric_evictions` not yet flushed into an
    /// `Event::EvictFabric` sequence number.
    pending_peer_watchers: BTreeSet<ClientId>,
    /// Sent `Event::EvictFabric` sequence numbers still awaiting `Request::FabricEvicted` (or
    /// watcher disconnect).
    pending_peer_seqs: BTreeSet<u64>,
}

impl ReleasingStorage {
    fn has_pending_peers(&self) -> bool {
        !self.pending_peer_watchers.is_empty() || !self.pending_peer_seqs.is_empty()
    }

    fn is_done(&self) -> bool {
        !self.local && !self.has_pending_peers()
    }
}

/// One sent [`Event::EvictFabric`] awaiting [`Request::FabricEvicted`] (or watcher disconnect).
pub(super) struct PendingFabricEviction {
    watcher: ClientId,
    storages: Vec<StorageId>,
}

/// Transient in-flight work of [`Transfers`] that must be completely empty at a switchover
/// boundary (enforced at compile time via [`MustBeEmpty`] and [`EmptyWitness`]).
#[derive(Default)]
pub(in crate::server) struct TransfersInFlight {
    pub(super) tasks: BTreeMap<u64, Task>,
    /// Buffer pool transfers queued while the Transfer Server starts up after launch or exec.
    pub(super) pending_pool_transfers: Vec<PendingPoolTransfer>,
    /// In-flight device allocations the Transfer Server is creating for workers.
    pub(super) allocating: BTreeMap<StorageId, super::tensors::Pending>,
    /// Same-PID local device-to-device buffer-pool imports delegated via `Event::LocalCopy`.
    pub(super) local_copies: BTreeMap<u64, PendingLocalCopy>,
    /// Delegated local copies awaiting Transfer Server startup before fallback submission.
    pub(super) fallback_local_copies: Vec<FallbackLocalCopy>,
    /// `TaskStatus::Lost` tasks whose copies may still touch bytes until their Transfer Server exits.
    lingering: BTreeMap<u64, LingeringTask>,
    /// Storages freed by the request currently being handled (whose response waits for release).
    pub(super) freeing: Option<Vec<StorageId>>,
    /// Freed storages queued to be sent to the Transfer Server in `Event::StoragesReleased`.
    unsent: Vec<StorageId>,
    /// Freed fabric-exported storages queued to be batched into `Event::EvictFabric` per watcher.
    unsent_fabric_evictions: BTreeMap<ClientId, Vec<(StorageId, FabricHandle)>>,
    /// Sent `Event::EvictFabric` batches awaiting `Request::FabricEvicted` or watcher disconnect.
    pending_fabric_evictions: BTreeMap<u64, PendingFabricEviction>,
    /// Freed storages awaiting `Request::Released` from the local Transfer Server and/or
    /// `Request::FabricEvicted` from remote peer watchers.
    releasing: BTreeMap<StorageId, ReleasingStorage>,
    /// Aggregate bytes per GPU still physically held across `releasing`.
    releasing_bytes: BTreeMap<hlse_core::device_storage::LocationId, u64>,
    /// Client responses waiting for release completion on their freed storages.
    unreleased: Vec<Unreleased>,
}

impl MustBeEmpty for TransfersInFlight {
    fn is_empty(&self) -> bool {
        let Self {
            tasks,
            pending_pool_transfers,
            allocating,
            local_copies,
            fallback_local_copies,
            lingering,
            freeing,
            unsent,
            unsent_fabric_evictions,
            pending_fabric_evictions,
            releasing,
            releasing_bytes,
            unreleased,
        } = self;
        tasks.is_empty()
            && pending_pool_transfers.is_empty()
            && allocating.is_empty()
            && local_copies.is_empty()
            && fallback_local_copies.is_empty()
            && lingering.is_empty()
            && freeing.is_none()
            && unsent.is_empty()
            && unsent_fabric_evictions.is_empty()
            && pending_fabric_evictions.is_empty()
            && releasing.is_empty()
            && releasing_bytes.is_empty()
            && unreleased.is_empty()
    }
}

/// The Transfer Server process, its connection and its tasks.
pub(super) struct Transfers {
    pub(super) process: Process,
    /// Persistent transfer state serialized whole-struct across live switchover.
    pub(super) persistent: TransfersState,
    /// Transient in-flight transfer work that must be empty before placing a switchover boundary.
    pub(super) in_flight: TransfersInFlight,
    /// The allocations the connected Transfer Server was given (pre-copied during switchover).
    given: BTreeSet<Allocation>,
    /// Incremented whenever `given` changes, so pre-copy detects stale snapshots.
    given_version: u64,
    /// Peers' RDMA exposures, staging, and borrow revocations.
    pub(super) exposures: Exposures,
    /// Local GPUs touched by each active (registering or live) RDMA exposure, keyed by exposure
    /// number; re-derived on switchover restore from `exposures.live` + `store`.
    pub(super) exposure_gpus: BTreeMap<u64, BTreeSet<[u8; 16]>>,
}

/// A response held until the storages its request freed have left their GPU: the Transfer
/// Server that created them holds each one's creating handle, and with it the storage's device
/// memory, until it released the handle ([`Request::Released`]) or its process exited.
///
/// [`Request::Released`]: ::storage::protocol::Request::Released
struct Unreleased {
    client: ClientId,
    request: u64,
    reply: Response,
    attachments: Vec<Attachment>,
    /// The storages whose local Transfer Server creating handles/mappings are not released yet.
    storages: BTreeSet<StorageId>,
    /// The storages whose remote peer fabric caches have not acknowledged eviction yet.
    peer_storages: BTreeSet<StorageId>,
    /// The Transfer Server process that holds `storages`.
    pid: Option<u32>,
}

/// The bytes one deployment's tasks of one priority submitted and copied.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
struct Total {
    bytes: u64,
    copied: u64,
}

impl Transfers {
    /// Connected Transfer Server client id, if any.
    pub(super) fn client(&self) -> Option<ClientId> {
        self.persistent.client
    }

    /// Whether any active transfer task touches `gpu` (across both local and remote spans).
    pub(super) fn has_task_touching_gpu(&self, gpu: [u8; 16]) -> bool {
        self.in_flight
            .tasks
            .values()
            .any(|task| task.gpus.contains(&gpu))
    }

    /// Whether any active (registering or live) RDMA exposure touches `gpu`.
    pub(super) fn has_exposure_touching_gpu(&self, gpu: [u8; 16]) -> bool {
        self.exposure_gpus.values().any(|gpus| gpus.contains(&gpu))
    }

    /// Whether any freed device storage releases or peer fabric evictions are queued to be pushed.
    pub(super) fn has_unsent_releases(&self) -> bool {
        !self.in_flight.unsent.is_empty() || !self.in_flight.unsent_fabric_evictions.is_empty()
    }

    /// Exact physical bytes on `location` that have been removed from the ledger but are still
    /// held by the connected Transfer Server awaiting `cuMemRelease` and [`Request::Released`].
    pub(super) fn releasing_bytes_on(
        &self,
        location: hlse_core::device_storage::LocationId,
    ) -> u64 {
        self.in_flight
            .releasing_bytes
            .get(&location)
            .copied()
            .unwrap_or(0)
    }

    fn dec_releasing_bytes(&mut self, location: hlse_core::device_storage::LocationId, bytes: u64) {
        if let Some(total) = self.in_flight.releasing_bytes.get_mut(&location) {
            *total = total.saturating_sub(bytes);
            if *total == 0 {
                self.in_flight.releasing_bytes.remove(&location);
            }
        }
    }

    /// Shared immutable view of what the connected Transfer Server measured and the task cost the
    /// server timed, reused across concurrent import plans via `Arc::clone`.
    pub(super) fn calibration_arc(&self) -> Arc<super::sessions::CopyCosts> {
        self.persistent.calibration.shared_costs()
    }

    pub(super) fn new(process: Process) -> Self {
        let contexts = process
            .calibration()
            .map_or_else(Vec::new, |calibration| calibration.gpus.clone());
        Self {
            process,
            persistent: TransfersState::new(contexts),
            in_flight: TransfersInFlight::default(),
            given: BTreeSet::new(),
            given_version: 0,
            exposures: Exposures::new(),
            exposure_gpus: BTreeMap::new(),
        }
    }

    /// Whether a Transfer Server is configured and still in its initial startup after launch or
    /// exec: client requests that need it wait instead of failing with `Unavailable`.
    pub(super) fn starting(&self) -> bool {
        self.persistent.client.is_none() && self.process.starting()
    }

    /// Whether the Transfer Server is starting or has connected but not yet reported its initial
    /// measured contexts (which `OpenSession` validates GPUs against).
    pub(super) fn awaiting_measurement(&self) -> bool {
        self.starting()
            || (self.persistent.client.is_some()
                && !self.persistent.calibration.measured
                && self.process.child().is_some())
    }

    /// What `deployment`'s tasks copied, by priority, highest first; the
    /// priorities it submitted no task of are left out.
    pub(super) fn totals(&self, deployment: &str) -> Vec<TaskTotal> {
        let Some(totals) = self.persistent.totals.get(deployment) else {
            return Vec::new();
        };
        Priority::ORDER
            .iter()
            .zip(totals)
            .filter(|(_, total)| total.bytes > 0)
            .map(|(&priority, total)| TaskTotal {
                priority,
                bytes: total.bytes,
                copied: total.copied,
            })
            .collect()
    }

    /// Proves that all in-flight transfer and exposure tables are completely empty at a
    /// switchover boundary.
    pub(super) fn prove_empty(
        &self,
    ) -> Option<(
        EmptyWitness<TransfersInFlight>,
        EmptyWitness<ExposuresInFlight>,
    )> {
        Some((self.in_flight.prove_empty()?, self.exposures.prove_empty()?))
    }

    /// Captures the whole-struct [`TransfersBoundary`] once both [`TransfersInFlight`] and
    /// [`ExposuresInFlight`] have been proved empty.
    pub(super) fn checkpoint_boundary(
        &self,
        (_in_flight, exposures_empty): &(
            EmptyWitness<TransfersInFlight>,
            EmptyWitness<ExposuresInFlight>,
        ),
        pidfd: impl FnOnce(&Arc<OwnedFd>) -> usize,
    ) -> TransfersBoundary {
        // Exhaustively destructure every field of `Transfers` so any new field forces an explicit
        // compile-time switchover classification.
        let Self {
            process,
            persistent,
            in_flight: _,
            given: _,
            given_version: _,
            exposures,
            exposure_gpus: _,
        } = self;
        TransfersBoundary {
            process: process.checkpoint_ref(pidfd),
            state: persistent.clone(),
            exposures: exposures.checkpoint_state(exposures_empty),
        }
    }

    /// The current mutation version of `given`, tracked by a switchover's pre-copy phase.
    pub(in crate::server) fn given_version(&self) -> u64 {
        self.given_version
    }

    /// A snapshot of every allocation given to the Transfer Server for a switchover's pre-copy
    /// phase.
    pub(in crate::server) fn given_snapshot(&self) -> Vec<Allocation> {
        self.given.iter().cloned().collect()
    }

    /// Restores [`Transfers`] from a whole-struct [`TransfersBoundary`], reattaching the running
    /// Transfer Server's pidfd, merging pre-copied `given` allocations, and re-deriving
    /// `exposure_gpus` from restored live exposures and `store`.
    ///
    /// # Errors
    ///
    /// Fails as [`Process::restore`] does.
    pub(super) fn restore(
        boundary: TransfersBoundary,
        given: BTreeSet<Allocation>,
        restart_after: crate::child::Backoff,
        pidfd: impl FnOnce(usize) -> std::io::Result<Arc<OwnedFd>>,
        store: &Store,
    ) -> std::io::Result<Self> {
        let TransfersBoundary {
            process,
            mut state,
            exposures,
        } = boundary;
        for allocation in &given {
            if let Allocation::Storage { storage } = allocation {
                state.mapped.insert(*storage);
            }
        }
        let exposures = Exposures::restore(exposures);
        let mut exposure_gpus = BTreeMap::new();
        for (number, allocations) in exposures.live_allocations() {
            let mut gpus = BTreeSet::new();
            for allocation in allocations {
                if let Allocation::Storage { storage } = allocation
                    && let Some(backing) = store.storage(&storage)
                    && let ::storage::protocol::Location::Device { gpu } = backing.record.location
                {
                    gpus.insert(gpu);
                }
            }
            if !gpus.is_empty() {
                exposure_gpus.insert(number, gpus);
            }
        }
        Ok(Self {
            process: Process::restore(process, restart_after, pidfd)?,
            persistent: state,
            in_flight: TransfersInFlight::default(),
            given,
            given_version: 0,
            exposures,
            exposure_gpus,
        })
    }

    /// Records task `task` and counts its bytes in its deployment's total.
    fn insert(&mut self, task: u64, entry: Task) {
        self.persistent
            .totals
            .entry(entry.deployment.clone())
            .or_default()[entry.priority.rank()]
        .bytes += entry.bytes;
        self.in_flight.tasks.insert(task, entry);
    }
}

/// One of the server's allocations as the Transfer Server maps it
/// ([`Event::Allocation`], the Transfer Server's own `Mapping` of it): the
/// allocation, the end of the link it lies at and its size.
#[derive(Clone)]
struct Mapping {
    allocation: Allocation,
    end: LinkEnd,
    bytes: u64,
    /// The descriptor the Transfer Server needs, unless it is an
    /// allocation of another host.
    attachment: Option<Attachment>,
    /// Whether the Transfer Server maps it for writing.
    writable: bool,
}

/// Borrowed result of [`Server::resolve_cached`] for one `(Region, destination)` pair.
struct CachedRegion<'c> {
    mapping: &'c Mapping,
    base: u64,
    limit: u64,
    newly_cached: bool,
}

/// Per-batch memoization cache for [`Server::resolve_cached`] so thousands of spans touching the
/// same KV/weight regions resolve each `(Region, destination)` and `StorageId` writability once
/// instead of re-querying the device ledger on every span.
struct ResolveCache<'a> {
    deployment: &'a str,
    deployment_id: Option<hlse_core::device_storage::DeploymentId>,
    writable: HashMap<StorageId, bool>,
    regions: HashMap<(&'a Region, bool), (Mapping, u64, u64)>,
}

impl<'a> ResolveCache<'a> {
    fn new(server: &Server, deployment: &'a str) -> Self {
        Self {
            deployment,
            deployment_id: server.store.names.find_deployment(deployment),
            writable: HashMap::new(),
            regions: HashMap::new(),
        }
    }
}

impl Server {
    /// Exact CUDA VMM allocation granularity (`cuMemGetAllocationGranularity`) reported by the
    /// Transfer Server for `gpu` at startup. Fails explicitly instead of falling back to `1` when
    /// `gpu` has no reported startup granularity.
    pub(super) fn gpu_granularity(&self, gpu: [u8; 16]) -> Result<u64, (ErrorKind, String)> {
        self.transfers
            .persistent
            .calibration
            .gpu_granularity(gpu)
            .ok_or_else(|| {
                (
                    ErrorKind::Unavailable,
                    format!(
                        "allocation granularity for GPU {} was not reported by the Transfer Server at startup",
                        platform::DeviceUuid(gpu)
                    ),
                )
            })
    }

    /// The deployment of a head's or a worker's role.
    fn deployment_of(role: &Role) -> Option<&str> {
        match role {
            Role::Head { deployment, .. } => Some(deployment),
            Role::Worker { scope, .. } => Some(&scope.deployment),
            _ => None,
        }
    }

    /// A head's or a worker's transfer request.
    pub(super) fn transfer_request(
        &mut self,
        id: ClientId,
        request: &::storage::protocol::Request,
        role: &Role,
    ) -> Result<Handling, (ErrorKind, String)> {
        use ::storage::protocol::Request;

        let deployment = Self::deployment_of(role)
            .ok_or_else(|| invalid("a transfer request comes from a head or a worker"))?
            .to_owned();
        // A worker reaches its deployment's storage only under the deployment's current claim.
        if let Role::Worker { scope, claim, .. } = role
            && !self.claimed_by(&scope.deployment, *claim)
        {
            let pid = self
                .connections
                .clients
                .get(&id)
                .map_or(0, |client| client.pid);
            return Err(stale_claim(pid, scope));
        }
        match request {
            Request::Submit {
                spans,
                priority,
                update,
                token,
            } => {
                if let Some(tok) = *token
                    && self.connections.clients[&id]
                        .cancelled_tokens
                        .contains(&tok)
                {
                    return Err(invalid(
                        "a remote transfer submission token already confirmed stopped cannot start",
                    ));
                }
                if self.transfers.starting() {
                    return Ok(Handling::Wait);
                }
                let owner = Owner::Client { id, token: *token };
                let task = self.submit_for(
                    owner,
                    &deployment,
                    (spans, &Rounds::default()),
                    *priority,
                    Some(*update),
                    &[],
                )?;
                Ok(Handling::Response(Response::Submitted { task }, Vec::new()))
            }
            Request::OpenSession { gpus } => {
                if self.transfers.awaiting_measurement() {
                    return Ok(Handling::Wait);
                }
                let transfer = self.transfers.client().ok_or_else(unavailable)?;
                if gpus
                    .iter()
                    .any(|&gpu| !self.transfers.persistent.calibration.has_context_gpu(gpu))
                {
                    return Err(invalid("a transfer session requires local GPUs"));
                }
                let session = self.transfers.persistent.next_session;
                self.transfers.persistent.next_session += 1;
                self.transfers.persistent.sessions.insert(
                    session,
                    TransferSession {
                        owner: id,
                        gpus: gpus.clone(),
                    },
                );
                self.connections.push_event(
                    transfer,
                    Event::Session {
                        session,
                        gpus: gpus.clone(),
                    },
                    Vec::new(),
                );
                for &gpu in gpus {
                    if let Some(loc) = self.store.names.find_gpu(&gpu) {
                        self.on_transfer_context_pinned(loc);
                    }
                }
                Ok(Handling::Response(
                    Response::SessionOpened { session },
                    Vec::new(),
                ))
            }
            Request::CloseSession { session } => {
                if self
                    .transfers
                    .persistent
                    .sessions
                    .get(session)
                    .map(|entry| entry.owner)
                    != Some(id)
                {
                    return Err(invalid("the connection owns no such transfer session"));
                }
                self.close_transfer(*session);
                Ok(Handling::Response(Response::SessionClosed, Vec::new()))
            }
            Request::Cancel { tasks, update } => {
                let selected: BTreeSet<u64> = tasks.iter().copied().collect();
                let cancelled = self.cancel_where(|task_id, task| {
                    task.deployment == deployment
                        && (selected.contains(&task_id)
                            || task.update.is_some() && task.update == *update)
                });
                Ok(Handling::Response(
                    Response::Cancelled { tasks: cancelled },
                    Vec::new(),
                ))
            }
            Request::Throttle { links, throttle } => {
                if !matches!(role, Role::Head { .. }) {
                    return Err(invalid("a head throttles links"));
                }
                if self.transfers.starting() {
                    return Ok(Handling::Wait);
                }
                self.throttle(&deployment, links, *throttle)?;
                Ok(Handling::Response(Response::Throttled, Vec::new()))
            }
            _ => Err(invalid("not a transfer request")),
        }
    }

    /// A report of the Transfer Server's.
    pub(super) fn transfer_report(
        &mut self,
        request: &::storage::protocol::Request,
    ) -> Result<Handling, (ErrorKind, String)> {
        use ::storage::protocol::Request;

        match request {
            Request::Measured {
                bandwidths,
                contexts,
                platform,
                granularities,
            } => {
                if self.transfers.persistent.calibration.record_measured(
                    bandwidths,
                    contexts,
                    platform,
                    granularities,
                ) {
                    self.time_task();
                }
                // Wake any `ReclaimQueue` waiters (`Allocate`, `AllocateBatch`, `Derive`,
                // `Restore`) that stayed queued via `Handling::Wait` while awaiting Transfer
                // Server startup measurement and GPU granularities.
                self.on_any_gpu_space_freed();
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            Request::Copied {
                task,
                bytes,
                status,
            } => {
                self.copied(*task, *bytes, status.clone());
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            Request::Registered {
                request,
                metadata,
                ranges,
                failure,
            } => {
                self.registered(*request, metadata, ranges, failure.as_deref());
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            Request::Deregistered { request, failure } => {
                self.deregistered(*request, failure.as_deref());
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            _ => Err(invalid("not a request of the Transfer Server")),
        }
    }

    /// A peer's [`Request::Expose`](::storage::protocol::Request::Expose) of `ranges` of
    /// `deployment`'s regions: each a byte range of a retained tensor or of a host region's part
    /// of the deployment, which lies within it, checked as a task's span is, and of no lent
    /// blocks whose borrow is being revoked. When `peer_staging_bytes` is configured, the ranges
    /// of the peer connection `peer`'s exposures, live and these, take at most that cap unless it
    /// has none live. The Transfer Server is given each allocation it does not hold yet. The
    /// request then waits for the places ([`Server::begin_exposure`]).
    pub(super) fn expose(
        &mut self,
        (peer, request): (ClientId, u64),
        deployment: &str,
        ranges: &[Extent],
        transport: hlse::kv::Transport,
        reader: Option<PeerReader>,
        fabric_only: bool,
    ) -> Result<Handling, (ErrorKind, String)> {
        if let Some(reader) = reader
            && self
                .transfers
                .exposures
                .note_reader_generation(deployment, reader)
        {
            self.settle_revocations();
        }
        let Some(transfer_server) = self.transfers.client() else {
            if self.transfers.starting() {
                return Ok(Handling::Wait);
            }
            return Err(unavailable());
        };
        if ranges.is_empty() {
            return Err(invalid("an exposure names at least one range"));
        }

        let mut exposed = Vec::with_capacity(ranges.len());
        let mut bytes = Vec::with_capacity(ranges.len());
        let mut fabric = Vec::with_capacity(ranges.len());
        let mut fabric_storages: Vec<(StorageId, FabricHandle)> = Vec::new();
        let mut ends = Vec::with_capacity(ranges.len());
        let mut needed = BTreeMap::new();
        let mut cache = ResolveCache::new(self, deployment);
        for range in ranges {
            if !matches!(range.region, Region::Tensor { .. } | Region::Part { .. }) {
                return Err(invalid(
                    "a host exposes its own retained tensors and host regions' parts",
                ));
            }
            if range.bytes == 0 {
                return Err(invalid("an exposed range holds at least one byte"));
            }
            let CachedRegion {
                mapping,
                base,
                limit,
                newly_cached,
            } = self.resolve_cached(&mut cache, &range.region, false)?;
            let first = within(
                mapping,
                (base, limit),
                range.offset,
                range.bytes,
                "exposed range",
            )?;
            let end = first + range.bytes;
            // A storage's creator may have recorded its fabric handle, which a reader of the
            // same fabric prefers to a READ.
            let (export, link_end) = match &mapping.allocation {
                Allocation::Storage { storage } => match self.store.storage(storage) {
                    Some(entry) => {
                        if let Some(handle) = entry.record.fabric {
                            fabric_storages.push((*storage, handle));
                        }
                        (
                            entry.record.fabric.map(|handle| FabricExport {
                                handle,
                                bytes: entry.record.bytes,
                                offset: first,
                            }),
                            match entry.record.location {
                                ::storage::protocol::Location::Device { gpu } => {
                                    LinkEnd::Device { gpu }
                                }
                                ::storage::protocol::Location::Host { .. } => LinkEnd::Host,
                            },
                        )
                    }
                    None => (None, LinkEnd::Host),
                },
                _ => (None, LinkEnd::Host),
            };
            fabric.push(export);
            ends.push(link_end);
            exposed.push(Exposed {
                allocation: mapping.allocation.clone(),
                offset: first,
                bytes: range.bytes,
            });
            bytes.push((mapping.allocation.clone(), first, end));
            if newly_cached {
                need(&mut needed, mapping.clone());
            }
        }
        if self.transfers.exposures.revoking(deployment, &bytes) {
            return Err(invalid(
                "an exposed range holds blocks of a lend whose borrow is being revoked",
            ));
        }
        // When the peer intends to read every exposed range over the NVLink fabric and every
        // range exports a fabric handle, answer immediately without allocating any RDMA bounce
        // buffer, pinning TransferContext, or sending `Event::Register` to the Transfer Server.
        if fabric_only && fabric.iter().all(Option::is_some) {
            self.record_fabric_cache_exposure(deployment, reader, &fabric_storages);
            let regions: Vec<Registration> = exposed
                .iter()
                .zip(ends)
                .zip(&fabric)
                .map(|((item, end), export)| Registration {
                    end,
                    key: 0,
                    address: 0,
                    bytes: item.bytes,
                    fabric: *export,
                })
                .collect();
            let reply = self.transfers.exposures.expose_fabric_only(
                Exposure {
                    client: peer,
                    request,
                    deployment: deployment.to_owned(),
                    ranges: bytes,
                    fabric,
                    reader,
                },
                regions,
            );
            return Ok(Handling::Response(reply, Vec::new()));
        }
        if let Some(cap) = self.settings.server.peer_staging_bytes {
            let staged = self.transfers.exposures.staged_bytes(peer);
            let asked: u64 = ranges.iter().map(|range| range.bytes).sum();
            if staged > 0 && staged.saturating_add(asked) > cap {
                return Err(invalid(&format!(
                    "the peer's live exposures take {staged} bytes of its staging, and {asked} more \
                     would pass its {cap}"
                )));
            }
        }
        self.record_fabric_cache_exposure(deployment, reader, &fabric_storages);
        for (allocation, mapping) in needed {
            self.give(transfer_server, allocation, &mapping);
        }
        Ok(Handling::Exposing {
            exposure: Exposure {
                client: peer,
                request,
                deployment: deployment.to_owned(),
                ranges: bytes,
                fabric,
                reader,
            },
            ranges: exposed,
            transport,
        })
    }

    /// Have the Transfer Server register an exposure's ranges with its agent of its transport,
    /// and hold the connection of `exposure.client`, the peer, until it reports them and
    /// `exposure.request` gets its response: requests get their responses in order.
    pub(super) fn begin_exposure(
        &mut self,
        exposure: Exposure,
        ranges: Vec<Exposed>,
        transport: hlse::kv::Transport,
    ) {
        let client = exposure.client;
        let request = exposure.request;
        let Some(transfer_server) = self.transfers.client() else {
            self.respond(client, request, error_reply(unavailable()), &[]);
            return;
        };
        if let Some(entry) = self.connections.clients.get_mut(&client)
            && !entry.is_multiplexed()
        {
            entry.held = true;
        }
        let number = self.transfers.exposures.begin(exposure);
        let mut gpus = BTreeSet::new();
        for range in &ranges {
            if let Allocation::Storage { storage } = range.allocation
                && let Some(backing) = self.store.storage(&storage)
                && let ::storage::protocol::Location::Device { gpu } = backing.record.location
            {
                gpus.insert(gpu);
            }
        }
        if !gpus.is_empty() {
            self.transfers.exposure_gpus.insert(number, gpus.clone());
        }
        tracing::debug!(
            exposure = number,
            ranges = ranges.len(),
            "registering ranges for another host"
        );
        self.connections.push_event(
            transfer_server,
            Event::Register {
                request: number,
                peer: client,
                ranges,
                transport,
            },
            Vec::new(),
        );
        for gpu in gpus {
            if let Some(loc) = self.store.names.find_gpu(&gpu) {
                self.on_transfer_context_pinned(loc);
            }
        }
    }

    /// The Transfer Server registered the ranges of exposure `number`, or failed to: the peer's
    /// request gets its response, and its connection's next requests are served. An exposure
    /// whose peer left meanwhile, or which a revocation reached while it registered, is
    /// deregistered at once and never answered with its ranges.
    fn registered(
        &mut self,
        number: u64,
        metadata: &[u8],
        ranges: &[Registration],
        failure: Option<&str>,
    ) {
        tracing::debug!(
            exposure = number,
            failure,
            "the Transfer Server placed an exposure"
        );
        let failed_gpus = failure
            .is_some()
            .then(|| self.transfers.exposure_gpus.remove(&number))
            .flatten();
        match self
            .transfers
            .exposures
            .registered(number, metadata, ranges, failure)
        {
            RegisteredOutcome::Done => {}
            RegisteredOutcome::Deregister => self.deregister(number),
            RegisteredOutcome::Reply {
                client,
                request,
                reply,
                deregister,
            } => {
                if deregister {
                    self.deregister(number);
                }
                self.release_exposure(client, request, *reply);
            }
        }
        self.release_exposure_gpus(failed_gpus);
    }

    /// A peer's [`Request::Unexpose`](::storage::protocol::Request::Unexpose):
    /// its exposure `exposure` ends, unless it holds no such exposure. Its operations ended, so
    /// a revocation that waits for the exposure waits no more.
    pub(super) fn unexpose(
        &mut self,
        peer: ClientId,
        deployment: &str,
        exposure: u64,
        reader: Option<PeerReader>,
    ) -> Handling {
        if self
            .transfers
            .exposures
            .unexpose(peer, deployment, exposure, reader)
        {
            self.deregister(exposure);
        }
        self.settle_revocations();
        Handling::Response(Response::Unexposed, Vec::new())
    }

    /// Have the Transfer Server let the places of exposure `number` go, which it reports
    /// ([`Self::deregistered`]).
    fn deregister(&mut self, number: u64) {
        if let Some(transfer_server) = self.transfers.client() {
            self.connections.push_event(
                transfer_server,
                Event::Deregister { request: number },
                Vec::new(),
            );
        }
    }

    /// The Transfer Server let the places of exposure `number` go: no operation of the peer
    /// reaches its ranges through them any more.
    fn deregistered(&mut self, number: u64, failure: Option<&str>) {
        tracing::debug!(
            exposure = number,
            failure,
            "the Transfer Server let an exposure go"
        );
        let gpus = self.transfers.exposure_gpus.remove(&number);
        self.transfers.exposures.deregistered(number);
        self.settle_revocations();
        self.release_exposure_gpus(gpus);
    }

    /// Re-evaluates Transfer Server context release on every GPU that an ended or failed exposure
    /// touched, ensuring idle or overrun-reclaim convergence regardless of whether
    /// `Request::Quota(StorageTag::Staging, 0)` arrived before or after `Request::Deregistered`.
    fn release_exposure_gpus(&mut self, gpus: Option<BTreeSet<[u8; 16]>>) {
        let Some(gpus) = gpus else {
            return;
        };
        for gpu in gpus {
            self.reevaluate_transfer_context_release_on(gpu);
        }
    }

    /// Respond to a peer's exposure with `reply` and serve its connection on.
    fn release_exposure(&mut self, client: ClientId, request: u64, reply: Response) {
        self.respond(client, request, reply, &[]);
        self.connections.clear_held(client);
        self.serve_queue(client);
    }

    /// The buffer pools asked for the revocation of borrows whose connections closed, by
    /// deployment ([`super::sessions::Sessions::peer_gone`]). For each, every exposure whose
    /// ranges reach the borrowed blocks is deregistered and every task of the Transfer Server
    /// that copies them is cancelled, new ones are refused, and the pool is answered once
    /// nothing can read the blocks any more ([`Self::settle_revocations`]).
    pub(super) fn revoke(&mut self, asked: Vec<(String, Revoke)>) {
        for (deployment, revoke) in asked {
            let bytes = self.lent_bytes(&deployment, &revoke);
            // Every reader the server knows of whose bytes the borrowed blocks share: when it
            // knows no place of the blocks (their ranks' places went), every reader of the
            // deployment's storage.
            let unplaced = bytes.is_empty() && !revoke.pages().is_empty();
            let mut tasks = BTreeSet::new();
            for (&number, task) in &self.transfers.in_flight.tasks {
                if exposures::reached(
                    &deployment,
                    &bytes,
                    unplaced,
                    &task.deployment,
                    &task.touches,
                ) {
                    tasks.insert(number);
                }
            }
            for (&number, lingering) in &self.transfers.in_flight.lingering {
                if exposures::reached(
                    &deployment,
                    &bytes,
                    unplaced,
                    &lingering.deployment,
                    &lingering.touches,
                ) {
                    tasks.insert(number);
                }
            }
            let cancel_tasks = tasks.clone();
            let to_deregister = self
                .transfers
                .exposures
                .revoke(deployment, revoke, bytes, unplaced, tasks);
            for number in to_deregister {
                self.deregister(number);
            }
            self.cancel_where(|number, _| cancel_tasks.contains(&number));
        }
        self.settle_revocations();
    }

    /// Answers the pool for every revocation that nothing waits on any more: no exposure or
    /// task can read its blocks, and the pool releases them.
    fn settle_revocations(&mut self) {
        for (deployment, asked) in self.transfers.exposures.take_settled() {
            self.sessions.revoked(&deployment, asked);
        }
    }

    /// The bytes of the blocks a revocation asks about, on this host: the units of each page, in
    /// every tensor a rank of this host placed them in, as bytes of the tensor's allocation.
    fn lent_bytes(&self, deployment: &str, revoke: &Revoke) -> Vec<Bytes> {
        self.sessions
            .run_bytes(deployment, revoke.memories(), revoke.pages())
            .into_iter()
            .filter_map(|(key, location, start, end)| {
                let region = Region::Tensor {
                    key,
                    at: Some(location),
                };
                let (mapping, base, _) = self.resolve(deployment, &region, false).ok()?;
                Some((mapping.allocation, base + start, base + end))
            })
            .collect()
    }

    /// Checks whether a remote transfer identified by `(task, token)` for `deployment` has
    /// provably stopped on this host (`Request::ConfirmStopped`). Cancels any matching still-active
    /// task and returns `false` while a transfer or its process could still access the destination.
    pub(super) fn confirm_stopped_transfer(
        &mut self,
        deployment: &str,
        task: Option<u64>,
        token: Option<[u8; 16]>,
    ) -> bool {
        if task.is_none() && token.is_none() {
            return false;
        }
        let matches_active = |id: u64, entry: &Task| {
            entry.deployment == deployment
                && (task == Some(id)
                    || (token.is_some()
                        && matches!(entry.owner, Owner::Client {token: submitted, ..} if submitted == token)))
        };
        let active = self
            .transfers
            .in_flight
            .tasks
            .iter()
            .any(|(&id, entry)| matches_active(id, entry));
        if active {
            self.cancel_where(matches_active);
            return false;
        }
        let lingering = self
            .transfers
            .in_flight
            .lingering
            .iter()
            .any(|(&id, entry)| {
                entry.deployment == deployment
                    && (task == Some(id) || (token.is_some() && entry.token == token))
            });
        if lingering {
            return false;
        }
        true
    }

    /// Check and forward a transfer of `owner`'s, its spans copied in `rounds`; returns its task.
    /// `targets`, for a derivation: the storages it fills, which no tensor lies in yet, each as
    /// the region the spans' destinations name (a derived key at its location); a span with any
    /// other destination is refused. Empty for any other transfer.
    pub(super) fn submit_for(
        &mut self,
        owner: Owner,
        deployment: &str,
        (spans, rounds): (&[Span], &Rounds),
        priority: Priority,
        update: Option<u64>,
        targets: &[(Region, StorageId)],
    ) -> Result<u64, (ErrorKind, String)> {
        let Some(transfer_server) = self.transfers.client() else {
            return Err(unavailable());
        };
        if spans.is_empty() {
            return Err(invalid("a transfer copies at least one span"));
        }
        let span_rounds = rounds
            .of(spans.len())
            .map_err(|reason| invalid(&format!("a transfer's rounds: {reason}")))?;

        // A derivation's storages by the region each of its tensors is, which its spans name
        // as their destinations: a host's derivation writes thousands of tensors.
        let derived: BTreeMap<&Region, StorageId> = targets
            .iter()
            .map(|(region, storage)| (region, *storage))
            .collect();

        // Every span is checked before anything is given or forwarded, so
        // a refused task copies nothing.
        let mut moves = Vec::with_capacity(spans.len());
        let mut touches = Vec::with_capacity(spans.len() * 2);
        let mut needed: BTreeMap<Allocation, Mapping> = BTreeMap::new();
        let mut round_demands: BTreeMap<u32, BTreeMap<Link, u64>> = BTreeMap::new();
        let mut task_links: BTreeSet<Link> = BTreeSet::new();
        let mut task_gpus: BTreeSet<[u8; 16]> = BTreeSet::new();
        let mut bytes = 0_u64;
        let mut cache = ResolveCache::new(self, deployment);
        let mut last_link: Option<(u32, LinkEnd, LinkEnd, u64)> = None;
        let flush_link =
            |last: &mut Option<(u32, LinkEnd, LinkEnd, u64)>,
             task_links: &mut BTreeSet<Link>,
             round_demands: &mut BTreeMap<u32, BTreeMap<Link, u64>>| {
                if let Some((r, src, dst, sum)) = last.take() {
                    let link = Link {
                        source: src,
                        destination: dst,
                    };
                    task_links.insert(link.clone());
                    let entry = round_demands.entry(r).or_default().entry(link).or_insert(0);
                    *entry = entry.saturating_add(sum);
                }
            };
        for (span, round) in spans.iter().zip(span_rounds) {
            if span.bytes == 0 || span.rows == 0 {
                return Err(invalid("a span copies at least one byte"));
            }
            // Rows at a pitch: each pitch holds a row, and every row lies
            // in the span's regions, which its extent from the first row's
            // start to the last row's end checks.
            if span.rows > 1
                && (span.source_pitch < span.bytes || span.destination_pitch < span.bytes)
            {
                return Err(invalid(
                    "a span's rows overlap: a pitch is shorter than a row",
                ));
            }
            let extent = |pitch: u64| {
                (span.rows - 1)
                    .checked_mul(pitch)
                    .and_then(|start| start.checked_add(span.bytes))
                    .ok_or_else(|| invalid("a span's rows overflow"))
            };
            let crossing = invalid(
                "a span copies from another host into this host's storage, not between two other hosts",
            );
            // A derivation's spans write its derived tensors alone, each in the storage the
            // Transfer Server created for it.
            let (dest_alloc, dest_end, dest_offset, dest_reach) = if targets.is_empty() {
                let CachedRegion {
                    mapping: destination,
                    base,
                    limit,
                    newly_cached,
                } = self.resolve_cached(&mut cache, &span.destination, true)?;
                let reach = extent(span.destination_pitch)?;
                let offset = within(
                    destination,
                    (base, limit),
                    span.destination_offset,
                    reach,
                    "destination",
                )?;
                let alloc = destination.allocation.clone();
                let end = destination.end.clone();
                if newly_cached {
                    need(&mut needed, destination.clone());
                }
                (alloc, end, offset, reach)
            } else {
                let Some(storage) = derived.get(&span.destination) else {
                    return Err(invalid(
                        "a derivation's span writes one of its derived tensors",
                    ));
                };
                let (destination, base, limit) = self.derived_target(*storage)?;
                let reach = extent(span.destination_pitch)?;
                let offset = within(
                    &destination,
                    (base, limit),
                    span.destination_offset,
                    reach,
                    "destination",
                )?;
                let alloc = destination.allocation.clone();
                let end = destination.end.clone();
                need(&mut needed, destination);
                (alloc, end, offset, reach)
            };
            if !matches!(dest_alloc, Allocation::Fabric { .. }) {
                touches.push((dest_alloc.clone(), dest_offset, dest_offset + dest_reach));
            }
            let (source, source_offset, source_end) = match &span.source {
                // Another host's region: that host checks it, and the span
                // against it, once the Transfer Server asks it to expose
                // the range.
                Region::Remote {
                    endpoint,
                    region,
                    transport,
                } => {
                    if matches!(dest_alloc, Allocation::Fabric { .. }) {
                        return Err(crossing);
                    }
                    let source = remote(deployment, endpoint, region, *transport)?;
                    (source, span.source_offset, None)
                }
                region => {
                    let CachedRegion {
                        mapping: source,
                        base,
                        limit,
                        newly_cached,
                    } = self.resolve_cached(&mut cache, region, false)?;
                    if matches!(source.allocation, Allocation::Fabric { .. })
                        && matches!(dest_alloc, Allocation::Fabric { .. })
                    {
                        return Err(crossing);
                    }
                    let reach = extent(span.source_pitch)?;
                    let offset =
                        within(source, (base, limit), span.source_offset, reach, "source")?;
                    if !matches!(source.allocation, Allocation::Fabric { .. }) {
                        touches.push((source.allocation.clone(), offset, offset + reach));
                    }
                    let allocation = source.allocation.clone();
                    let end = source.end.clone();
                    if newly_cached {
                        need(&mut needed, source.clone());
                    }
                    (allocation, offset, Some(end))
                }
            };
            let copied = span
                .bytes
                .checked_mul(span.rows)
                .ok_or_else(|| invalid("the spans' bytes overflow"))?;
            bytes = bytes
                .checked_add(copied)
                .ok_or_else(|| invalid("the spans' bytes overflow"))?;
            if let LinkEnd::Device { gpu } = dest_end {
                task_gpus.insert(gpu);
            }
            if let Some(source_end) = source_end {
                if let LinkEnd::Device { gpu } = source_end {
                    task_gpus.insert(gpu);
                }
                match &mut last_link {
                    Some((r, src, dst, sum))
                        if *r == round && *src == source_end && *dst == dest_end =>
                    {
                        *sum = sum.saturating_add(copied);
                    }
                    _ => {
                        flush_link(&mut last_link, &mut task_links, &mut round_demands);
                        last_link = Some((round, source_end, dest_end, copied));
                    }
                }
            }
            moves.push(Span {
                source,
                source_offset,
                destination: dest_alloc,
                destination_offset: dest_offset,
                bytes: span.bytes,
                rows: span.rows,
                source_pitch: span.source_pitch,
                destination_pitch: span.destination_pitch,
            });
        }
        flush_link(&mut last_link, &mut task_links, &mut round_demands);
        if self.transfers.exposures.revoking(deployment, &touches) {
            return Err(invalid(
                "a span copies blocks of a lend whose borrow is being revoked",
            ));
        }

        let pre_copy = if matches!(priority, Priority::Warming | Priority::Background) {
            self.pre_copy_shares(&round_demands, &task_links)
        } else {
            Vec::new()
        };

        for (allocation, mapping) in needed {
            self.give(transfer_server, allocation, &mapping);
        }
        let task = Task {
            owner,
            deployment: deployment.to_owned(),
            update,
            priority,
            bytes,
            copied: 0,
            cancelled: false,
            lost: None,
            touches,
            links: task_links,
            gpus: task_gpus,
        };
        Ok(self.forward_task(transfer_server, task, moves, rounds.clone(), pre_copy))
    }

    /// The storage a derivation fills, mapped writable for its copies: all of it, from its
    /// first byte.
    fn derived_target(
        &self,
        storage: StorageId,
    ) -> Result<(Mapping, u64, u64), (ErrorKind, String)> {
        let backing = self
            .store
            .storage(&storage)
            .ok_or_else(|| invalid("a derivation's storage was released"))?;
        let bytes = backing.record.bytes;
        let mapping = Mapping {
            allocation: Allocation::Storage { storage },
            end: LinkEnd::from(backing.record.location),
            bytes,
            attachment: Some(Attachment::Storage(storage)),
            writable: true,
        };
        Ok((mapping, 0, bytes))
    }

    /// Have the Transfer Server copy the whole of storage `source` into
    /// storage `target`, `bytes` of each, for item `index` of the weight
    /// move `number` of `deployment` ([`crate::moves`]), which learns of its
    /// end ([`Server::moved`]). Weight moves wait for no promotion.
    pub(super) fn copy_storage(
        &mut self,
        deployment: &str,
        (source, target): (StorageId, StorageId),
        bytes: u64,
        (number, index): (u64, usize),
    ) -> Result<(), (ErrorKind, String)> {
        let Some(transfer_server) = self.transfers.client() else {
            return Err(unavailable());
        };
        let (Some(from), Some(to)) = (self.store.storage(&source), self.store.storage(&target))
        else {
            return Err(invalid("a moved storage was released"));
        };
        let mapping = |storage: StorageId, record: &::storage::protocol::StorageRecord| Mapping {
            allocation: Allocation::Storage { storage },
            end: LinkEnd::from(record.location),
            bytes: record.bytes,
            attachment: Some(Attachment::Storage(storage)),
            writable: false,
        };
        let from = mapping(source, &from.record);
        let to = Mapping {
            writable: true,
            ..mapping(target, &to.record)
        };
        // One row of the whole storage; its pitches are unused.
        let moves = vec![Span {
            source: from.allocation.clone(),
            source_offset: 0,
            destination: to.allocation.clone(),
            destination_offset: 0,
            bytes,
            rows: 1,
            source_pitch: bytes,
            destination_pitch: bytes,
        }];
        let touches = vec![
            (from.allocation.clone(), 0, bytes),
            (to.allocation.clone(), 0, bytes),
        ];
        self.give(transfer_server, from.allocation.clone(), &from);
        self.give(transfer_server, to.allocation.clone(), &to);

        let mut task_gpus = BTreeSet::new();
        if let LinkEnd::Device { gpu } = from.end {
            task_gpus.insert(gpu);
        }
        if let LinkEnd::Device { gpu } = to.end {
            task_gpus.insert(gpu);
        }
        let link = Link {
            source: from.end.clone(),
            destination: to.end.clone(),
        };
        let mut round_demands = BTreeMap::new();
        round_demands.insert(0, BTreeMap::from([(link.clone(), bytes)]));
        let task_links = BTreeSet::from([link]);
        let pre_copy = self.pre_copy_shares(&round_demands, &task_links);

        let task = Task {
            owner: Owner::Move { number, index },
            deployment: deployment.to_owned(),
            update: None,
            priority: Priority::Background,
            bytes,
            copied: 0,
            cancelled: false,
            lost: None,
            touches,
            links: task_links,
            gpus: task_gpus,
        };
        self.forward_task(transfer_server, task, moves, Rounds::default(), pre_copy);
        Ok(())
    }

    /// Time a task's fixed cost through the connected Transfer Server: a copy of one page
    /// between two host storages the server creates for it, outside the ledger, from its
    /// hand-off to the Transfer Server until the server handles the end it reports
    /// ([`Server::task_timed`]). The copy itself takes microseconds; the rest is what every task
    /// pays once however many links it copies over: its hand-off, its links' copy threads
    /// starting, and its end's report. A copy manifest adds it to its copies' makespan
    /// (`storage::manifest::Request::task_ns`).
    pub(super) fn time_task(&mut self) {
        let Some(transfer_server) = self.transfers.client() else {
            return;
        };
        let page = rustix::param::page_size() as u64;
        let mut storages = Vec::with_capacity(2);
        for _ in 0..2 {
            match crate::memory::shared_memory("hlse-task-timing", page, None, false) {
                Ok((descriptor, _)) => {
                    let storage = self.store.alloc_part(super::ledger::Backing {
                        record: ::storage::protocol::StorageRecord {
                            location: ::storage::protocol::Location::Host { numa_node: None },
                            bytes: page,
                            segment: None,
                            fabric: None,
                        },
                        descriptor,
                    });
                    storages.push(storage);
                }
                Err(error) => {
                    tracing::warn!(%error, "no host storage to time a task by: its cost is unknown");
                    for storage in storages {
                        let _ = self.store.remove_backing(&storage);
                    }
                    return;
                }
            }
        }
        let (source, target) = (storages[0], storages[1]);
        let mapping = |storage: StorageId, writable: bool| Mapping {
            allocation: Allocation::Storage { storage },
            end: LinkEnd::Host,
            bytes: page,
            attachment: Some(Attachment::Storage(storage)),
            writable,
        };
        let (from, to) = (mapping(source, false), mapping(target, true));
        let moves = vec![Span {
            source: from.allocation.clone(),
            source_offset: 0,
            destination: to.allocation.clone(),
            destination_offset: 0,
            bytes: page,
            rows: 1,
            source_pitch: page,
            destination_pitch: page,
        }];
        let touches = vec![
            (from.allocation.clone(), 0, page),
            (to.allocation.clone(), 0, page),
        ];
        self.give(transfer_server, from.allocation.clone(), &from);
        self.give(transfer_server, to.allocation.clone(), &to);
        let task = Task {
            owner: Owner::Timing {
                started: std::time::Instant::now(),
                storages: (source, target),
            },
            deployment: String::new(),
            update: None,
            priority: Priority::Request,
            bytes: page,
            copied: 0,
            cancelled: false,
            lost: None,
            touches,
            links: BTreeSet::new(),
            gpus: BTreeSet::new(),
        };
        self.forward_task(transfer_server, task, moves, Rounds::default(), Vec::new());
    }

    /// The task timing a task's cost ended: its cost is the time since its hand-off, when it
    /// completed, and its storages are released.
    pub(super) fn task_timed(
        &mut self,
        started: std::time::Instant,
        storages: (StorageId, StorageId),
        status: &TaskStatus,
    ) {
        if *status == TaskStatus::Complete {
            let cost = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            tracing::info!(
                microseconds = cost / 1000,
                "timed a transfer task's fixed cost"
            );
            self.transfers.persistent.calibration.set_task_ns(cost);
        } else {
            tracing::warn!(?status, "the task timing a task's cost did not complete");
        }
        for storage in [storages.0, storages.1] {
            let _ = self.store.remove_backing(&storage);
            self.allocation_released(Allocation::Storage { storage });
            self.mapped_freed(storage);
        }
    }

    /// Computes per-link pre-copy bandwidth shares for a `Warming` or `Background` task across its
    /// rounds, accounting for concurrent active pre-copy tasks sharing measured end or hardware
    /// pool capacities. Only links scaled below `LinkShare::FULL` are returned.
    fn pre_copy_shares(
        &self,
        round_demands: &BTreeMap<u32, BTreeMap<Link, u64>>,
        task_links: &BTreeSet<Link>,
    ) -> Vec<LinkShare> {
        if round_demands.is_empty()
            || self
                .transfers
                .persistent
                .calibration
                .costs
                .bandwidths
                .links
                .is_empty()
        {
            return Vec::new();
        }
        let concurrent_links: Vec<Link> = self
            .transfers
            .in_flight
            .tasks
            .values()
            .filter(|task| {
                !task.cancelled
                    && task.lost.is_none()
                    && matches!(task.priority, Priority::Warming | Priority::Background)
            })
            .flat_map(|task| task.links.iter().cloned())
            .collect();

        let mut shares: BTreeMap<Link, u32> = BTreeMap::new();
        for demands in round_demands.values() {
            let mut list: Vec<LinkDemand> = demands
                .iter()
                .map(|(link, &bytes)| LinkDemand {
                    link: link.clone(),
                    bytes,
                    deadline: None,
                })
                .collect();
            for link in &concurrent_links {
                if !demands.contains_key(link) {
                    list.push(LinkDemand {
                        link: link.clone(),
                        bytes: 1,
                        deadline: None,
                    });
                }
            }
            for share in ::storage::manifest::budget::allocate(
                &list,
                &self.transfers.persistent.calibration.costs.bandwidths.links,
                &self.transfers.persistent.calibration.costs.bandwidths.ends,
                &self.transfers.persistent.calibration.costs.bandwidths.pools,
            ) {
                if share.share_ppm < LinkShare::FULL && task_links.contains(&share.link) {
                    shares
                        .entry(share.link)
                        .and_modify(|existing| *existing = (*existing).min(share.share_ppm))
                        .or_insert(share.share_ppm);
                }
            }
        }
        shares
            .into_iter()
            .map(|(link, share_ppm)| LinkShare { link, share_ppm })
            .collect()
    }

    /// Numbers `task`, keeps it, and hands its moves to the Transfer Server, whose client is
    /// `transfer_server`, once the request being handled gets its response. Returns its number.
    fn forward_task(
        &mut self,
        transfer_server: ClientId,
        task: Task,
        moves: Vec<Span<Allocation>>,
        rounds: Rounds,
        pre_copy: Vec<LinkShare>,
    ) -> u64 {
        let number = self.transfers.persistent.next_task;
        self.transfers.persistent.next_task += 1;
        let priority = task.priority;
        let touched_gpus: Vec<[u8; 16]> = task.gpus.iter().copied().collect();
        tracing::info!(
            task = number,
            spans = moves.len(),
            bytes = task.bytes,
            ?priority,
            pre_copy_links = pre_copy.len(),
            "forwarding a transfer task"
        );
        self.transfers.insert(number, task);
        self.connections.push_event(
            transfer_server,
            Event::Task {
                task: number,
                priority,
                moves,
                rounds,
                pre_copy,
            },
            Vec::new(),
        );
        for gpu in touched_gpus {
            if let Some(loc) = self.store.names.find_gpu(&gpu) {
                self.on_transfer_context_pinned(loc);
            }
        }
        number
    }

    /// Give the Transfer Server `allocation` with its descriptor, unless it
    /// has it already.
    fn give(&mut self, transfer_server: ClientId, allocation: Allocation, mapping: &Mapping) {
        if !self.transfers.given.insert(allocation.clone()) {
            return;
        }
        self.transfers.given_version += 1;
        if let Allocation::Storage { storage } = &allocation {
            self.transfers.persistent.mapped.insert(*storage);
        }
        let Some(attachment) = mapping.attachment else {
            return;
        };
        self.connections.push_event(
            transfer_server,
            Event::Allocation {
                allocation,
                end: mapping.end.clone(),
                bytes: mapping.bytes,
                writable: mapping.writable,
            },
            vec![attachment],
        );
    }

    /// The allocation `region` names, for the caller's `deployment`, with the
    /// offset of the region's first byte in it and the end of the region's own bytes there: a
    /// tensor's elements, a part's units. A `destination` is written, so it is no read-only
    /// tensor.
    fn resolve(
        &self,
        deployment: &str,
        region: &Region,
        destination: bool,
    ) -> Result<(Mapping, u64, u64), (ErrorKind, String)> {
        let deployment_id = self.store.names.find_deployment(deployment);
        self.resolve_uncached(deployment, deployment_id, region, destination, None)
    }

    /// Resolves `(region, destination)` through `cache`, returning the cached mapping bounds and
    /// whether this key was newly inserted into `cache`.
    fn resolve_cached<'a, 'c>(
        &self,
        cache: &'c mut ResolveCache<'a>,
        region: &'a Region,
        destination: bool,
    ) -> Result<CachedRegion<'c>, (ErrorKind, String)> {
        if cache.regions.contains_key(&(region, destination)) {
            let (mapping, base, limit) = &cache.regions[&(region, destination)];
            return Ok(CachedRegion {
                mapping,
                base: *base,
                limit: *limit,
                newly_cached: false,
            });
        }
        let resolved = self.resolve_uncached(
            cache.deployment,
            cache.deployment_id,
            region,
            destination,
            Some(&mut cache.writable),
        )?;
        let entry = cache
            .regions
            .entry((region, destination))
            .or_insert(resolved);
        Ok(CachedRegion {
            mapping: &entry.0,
            base: entry.1,
            limit: entry.2,
            newly_cached: true,
        })
    }

    fn resolve_uncached(
        &self,
        deployment: &str,
        deployment_id: Option<hlse_core::device_storage::DeploymentId>,
        region: &Region,
        destination: bool,
        writable_cache: Option<&mut HashMap<StorageId, bool>>,
    ) -> Result<(Mapping, u64, u64), (ErrorKind, String)> {
        match region {
            Region::Tensor { key, at } => {
                // The copy at `at`, or the key's only copy.
                let tensor = match deployment_id
                    .map(|id| self.retained_copy(id, key, at.as_ref()))
                    .unwrap_or(super::ledger::RetainedCopy::None)
                {
                    super::ledger::RetainedCopy::One(tensor) => tensor,
                    super::ledger::RetainedCopy::None => {
                        return Err(invalid(&format!(
                            "{key:?} is no retained tensor of {deployment}"
                        )));
                    }
                    super::ledger::RetainedCopy::Ambiguous => {
                        return Err(invalid(&format!(
                            "{key:?} has a copy at several locations; a region names one"
                        )));
                    }
                };
                if destination && tensor.access == Sharing::Shared {
                    return Err(invalid(&format!(
                        "{} is read-only and is not written",
                        tensor.name()
                    )));
                }
                let storage = self
                    .store
                    .storage(&tensor.storage)
                    .ok_or_else(|| invalid(&format!("{} has no storage", tensor.name())))?;
                // The tensor's own bytes are the range its put stated, which the ledger keeps
                // within its storage.
                let end = tensor
                    .offset
                    .checked_add(tensor.bytes)
                    .filter(|end| *end <= storage.record.bytes)
                    .ok_or_else(|| {
                        invalid(&format!(
                            "{} reaches past its storage of {} bytes",
                            tensor.name(),
                            storage.record.bytes
                        ))
                    })?;
                let end_point = LinkEnd::from(storage.record.location);
                let writable = match writable_cache {
                    Some(cache) => *cache
                        .entry(tensor.storage)
                        .or_insert_with(|| self.writable(tensor.storage)),
                    None => self.writable(tensor.storage),
                };
                let mapping = Mapping {
                    allocation: Allocation::Storage {
                        storage: tensor.storage,
                    },
                    end: end_point,
                    bytes: storage.record.bytes,
                    attachment: Some(Attachment::Storage(tensor.storage)),
                    writable,
                };
                Ok((mapping, tensor.offset, end))
            }
            Region::Part { region, rank } => {
                let (storage, bytes) = self
                    .resolve_part_storage(deployment, region, *rank)
                    .ok_or_else(|| {
                        invalid(&format!(
                            "rank {rank} holds no part of a host region {region} of {deployment}"
                        ))
                    })?;
                let mapping = Mapping {
                    allocation: Allocation::Storage { storage },
                    end: LinkEnd::Host,
                    bytes,
                    attachment: Some(Attachment::Storage(storage)),
                    writable: true,
                };
                Ok((mapping, 0, bytes))
            }
            Region::Fabric {
                handle,
                gpu,
                bytes,
                offset,
            } => {
                let mapping = Mapping {
                    allocation: Allocation::Fabric {
                        handle: *handle,
                        gpu: *gpu,
                        bytes: *bytes,
                    },
                    end: LinkEnd::Device { gpu: *gpu },
                    bytes: *bytes,
                    attachment: None,
                    writable: destination,
                };
                Ok((mapping, *offset, *bytes))
            }
            Region::Remote { .. } => Err(invalid(if destination {
                "a span's destination lies in this host's storage"
            } else {
                "another host exposes its own retained tensors and host regions' parts"
            })),
        }
    }

    /// Whether the Transfer Server maps `storage` for writing: it holds an
    /// exclusive tensor. Read-only tensors are immutable, so a storage of
    /// read-only tensors alone is mapped read-only.
    fn writable(&self, storage: StorageId) -> bool {
        self.holds_exclusive(storage)
    }

    /// Cancel every task `selected` picks that is not cancelled yet;
    /// returns how many.
    fn cancel_where(&mut self, selected: impl Fn(u64, &Task) -> bool) -> u64 {
        let transfer_server = self.transfers.client();
        let mut cancelled = 0;
        for (&id, task) in &mut self.transfers.in_flight.tasks {
            if task.cancelled || !selected(id, task) {
                continue;
            }
            task.cancelled = true;
            cancelled += 1;
            if let Some(transfer_server) = transfer_server {
                self.connections.push_event(
                    transfer_server,
                    Event::Cancel { task: id },
                    Vec::new(),
                );
            }
        }
        cancelled
    }

    /// Cancels the Transfer Server's task of the buffer pool task `number`.
    pub(super) fn cancel_pool_transfer(&mut self, number: u64) {
        self.cancel_where(|_, task| task.owner == Owner::Pool { number });
    }

    /// See [`Request::Throttle`](::storage::protocol::Request::Throttle).
    /// Without links, a halving names the tasks of `deployment`, whose links
    /// the Transfer Server knows.
    fn throttle(
        &mut self,
        deployment: &str,
        links: &[Link],
        throttle: Throttle,
    ) -> Result<(), (ErrorKind, String)> {
        let Some(transfer_server) = self.transfers.client() else {
            return Err(unavailable());
        };
        let tasks = if links.is_empty() && throttle == Throttle::Halve {
            self.transfers
                .in_flight
                .tasks
                .iter()
                .filter(|(_, task)| task.deployment == deployment)
                .map(|(&id, _)| id)
                .collect()
        } else {
            Vec::new()
        };
        self.connections.push_event(
            transfer_server,
            Event::Throttle {
                links: links.to_vec(),
                throttle,
                tasks,
            },
            Vec::new(),
        );
        Ok(())
    }

    /// The Transfer Server reported task `task`. A task it reports lost may still reach the
    /// bytes it touches until its process exits: a revocation that waits for it goes on
    /// waiting until then.
    fn copied(&mut self, task: u64, bytes: u64, end: Option<TaskStatus>) {
        let Some(entry) = self.transfers.in_flight.tasks.get_mut(&task) else {
            return;
        };
        // Each report states the task's bytes copied so far: its total
        // grows by what the task copied since its previous report.
        let grown = bytes.saturating_sub(entry.copied);
        entry.copied = bytes;
        let owner = entry.owner;
        if let Some(totals) = self.transfers.persistent.totals.get_mut(&entry.deployment) {
            totals[entry.priority.rank()].copied += grown;
        }
        if let Some(status) = &end
            && let Some(ended) = self.transfers.in_flight.tasks.remove(&task)
        {
            match (status, self.transfers.process.pid()) {
                (TaskStatus::Lost { .. }, Some(pid)) => {
                    self.transfers.in_flight.lingering.insert(
                        task,
                        LingeringTask {
                            pid,
                            deployment: ended.deployment,
                            touches: ended.touches,
                            token: match ended.owner {
                                Owner::Client { token, .. } => token,
                                _ => None,
                            },
                        },
                    );
                }
                _ => self.task_ended(task),
            }
        }
        self.on_transfer_progress(task, owner, bytes, end);
    }

    /// Task `task` of the Transfer Server touches nothing any more: no revocation waits for it.
    fn task_ended(&mut self, task: u64) {
        self.transfers.exposures.task_ended(task);
        self.settle_revocations();
    }

    /// Whether any open explicit `Request::OpenSession` currently pins `gpu`.
    pub(super) fn transfer_session_pins_gpu(&self, gpu: [u8; 16]) -> bool {
        self.transfers
            .persistent
            .sessions
            .values()
            .any(|session| session.gpus.contains(&gpu))
    }

    /// Re-evaluates Transfer Server context release on `gpu` after an explicit session or RDMA
    /// exposure ends.
    ///
    /// When a physical overrun stands on `gpu`:
    /// - once no open transfer session or active RDMA exposure still pins `gpu`, arm Transfer
    ///   Server context release immediately so an idle primary context yields its memory rather
    ///   than forcing live engine epochs to evict KV cache for the overrun;
    /// - while another session or exposure still pins `gpu`, defer to
    ///   [`Self::arm_transfer_context_release_if_overrun_unreclaimable`] so in-flight transfers
    ///   are not disrupted while reclaimable engine targets remain.
    ///
    /// When no overrun stands, release the context only if the entire GPU is idle.
    fn reevaluate_transfer_context_release_on(&mut self, gpu: [u8; 16]) {
        let Some(loc) = self.store.names.find_gpu(&gpu) else {
            return;
        };
        let overrun = self.reclaim.overrun_on(loc);
        if overrun > 0 {
            if !self.transfer_session_pins_gpu(gpu)
                && !self.transfers.has_exposure_touching_gpu(gpu)
            {
                self.arm_transfer_context_release(loc, overrun);
            } else {
                self.arm_transfer_context_release_if_overrun_unreclaimable(loc);
            }
        } else {
            self.maybe_release_idle_transfer_context(loc);
        }
    }

    fn close_transfer(&mut self, session: u64) {
        let gpus = self
            .transfers
            .persistent
            .sessions
            .remove(&session)
            .map(|entry| entry.gpus);
        if let Some(transfer) = self.transfers.client() {
            self.connections.push_event(
                transfer,
                Event::Session {
                    session,
                    gpus: Vec::new(),
                },
                Vec::new(),
            );
        }
        if let Some(gpus) = gpus {
            for gpu in gpus {
                self.reevaluate_transfer_context_release_on(gpu);
            }
        }
    }

    /// A client's connection closed: the tasks it submitted are cancelled,
    /// since nobody waits for them any more.
    pub(super) fn transfer_client_gone(&mut self, id: ClientId) {
        let sessions: Vec<_> = self
            .transfers
            .persistent
            .sessions
            .iter()
            .filter(|(_, entry)| entry.owner == id)
            .map(|(&session, _)| session)
            .collect();
        for session in sessions {
            self.close_transfer(session);
        }
        let (ended, had_staging) = self.transfers.exposures.client_gone(id);
        for number in ended {
            self.deregister(number);
        }
        self.fabric_watcher_gone(id);
        // Its staging goes once no exposure holds it.
        if had_staging && let Some(transfer_server) = self.transfers.client() {
            self.connections
                .push_event(transfer_server, Event::PeerEnded { peer: id }, Vec::new());
        }
        let client_derives = self.derives.tags_for_client(id);
        let cancelled = self.cancel_where(|_, task| match task.owner {
            Owner::Client { id: owner, .. } => id == owner,
            Owner::Derive { number } => client_derives.contains(&number),
            _ => false,
        });
        if cancelled > 0 {
            tracing::info!(
                tasks = cancelled,
                "cancelled the transfers of a client that disconnected"
            );
        }
    }

    /// The Transfer Server's connection closed: its process is ended, every
    /// task it held fails once the process has exited ([`Self::settle_lost_tasks`]),
    /// and the next one is given the allocations of new tasks afresh.
    pub(super) fn transfer_server_gone(&mut self) {
        tracing::warn!("the Transfer Server disconnected");
        self.transfers.persistent.client = None;
        if !self.transfers.given.is_empty() {
            self.transfers.given.clear();
            self.transfers.given_version += 1;
        }
        self.transfers.persistent.mapped.clear();
        // No report of a release comes any more from this Transfer Server: the creating handles it
        // held go with its process, which the held responses wait for ([`Self::settle_lost_tasks`]).
        // Keep any storage that still awaits a remote peer's `Request::FabricEvicted` accounted in
        // `releasing` / `releasing_bytes` until that peer confirms eviction or disconnects.
        self.transfers.in_flight.unsent.clear();
        let mut completed_local = Vec::new();
        for (&storage, entry) in &mut self.transfers.in_flight.releasing {
            entry.local = false;
            if entry.is_done() {
                completed_local.push(storage);
            }
        }
        for storage in completed_local {
            if let Some(entry) = self.transfers.in_flight.releasing.remove(&storage)
                && let Some((loc, bytes)) = entry.device_release
            {
                self.transfers.dec_releasing_bytes(loc, bytes);
                self.reclaim.note_freed_gpu(loc);
            }
        }
        self.transfers.persistent.calibration.clear_on_disconnect();
        self.transfers.persistent.sessions.clear();
        self.transfers.exposure_gpus.clear();
        // The process may still copy until it has exited: it is ended, and its tasks end
        // once it has, so no submitter reads a destination or reuses a source a copy of
        // theirs still touches.
        let pid = self.transfers.process.pid().unwrap_or(0);
        self.transfers.process.kill();
        for entry in self.transfers.in_flight.tasks.values_mut() {
            entry.lost = Some(pid);
        }
        self.fabric_handles_ended();
        for (client, request, reply) in self.transfers.exposures.server_gone(pid) {
            self.release_exposure(client, request, reply);
        }
    }

    /// The tasks as the server's trace states them ([`super::trace`]): each one's owner (a
    /// client, or the server's own buffer pool task or weight move), its priority as the model
    /// orders them (a larger one first), whether it is cancelled, and whether its Transfer
    /// Server lost its connection.
    pub(super) fn trace_tasks(&self) -> serde_json::Value {
        let tasks: BTreeMap<String, serde_json::Value> = self
            .transfers
            .in_flight
            .tasks
            .iter()
            .map(|(id, task)| {
                let owner = match task.owner {
                    Owner::Client { id: client, .. } => format!("c{client}"),
                    Owner::Move { .. } => "move".to_owned(),
                    Owner::Derive { .. } => "derive".to_owned(),
                    Owner::Pool { .. } => "pool".to_owned(),
                    Owner::Timing { .. } => "timing".to_owned(),
                };
                let value = serde_json::json!({
                    "owner": owner,
                    "priority": 4 - task.priority.rank(),
                    "cancelled": task.cancelled,
                    "lost": task.lost.is_some(),
                });
                (id.to_string(), value)
            })
            .collect();
        serde_json::json!(tasks)
    }

    /// Ends, as failed, every task whose Transfer Server lost its connection
    /// and has since exited: no copy of it is in flight any more. Each ends as
    /// its owner learns of an end: a client by its event, a weight move by its
    /// item, a buffer pool's task by its part. What that process registered for exposures,
    /// and what its lost copies may still have reached, is gone with it too: a revocation
    /// that waits for them waits no more, but for an exposure whose fabric handle its reader
    /// may still copy through.
    pub(super) fn settle_lost_tasks(&mut self) {
        let running = self.transfers.process.pid();
        let exited = |pid: u32| running != Some(pid);
        let ended: Vec<u64> = self
            .transfers
            .in_flight
            .tasks
            .iter()
            .filter(|(_, entry)| entry.lost.is_some_and(exited))
            .map(|(&task, _)| task)
            .collect();
        let failed = TaskStatus::Failed {
            failure: ::storage::protocol::TaskFailure::Ended,
            message: "the Transfer Server ended".into(),
        };
        for task in &ended {
            let Some(entry) = self.transfers.in_flight.tasks.remove(task) else {
                continue;
            };
            self.on_transfer_lost_ended(*task, entry.owner, entry.copied, failed.clone());
        }
        let lingering: Vec<u64> = self
            .transfers
            .in_flight
            .lingering
            .iter()
            .filter(|(_, entry)| exited(entry.pid))
            .map(|(&task, _)| task)
            .collect();
        for task in &lingering {
            self.transfers.in_flight.lingering.remove(task);
        }
        // The creating handles an exited Transfer Server held went with its process; held
        // responses also wait until any remote peer fabric evictions on those storages settle.
        self.respond_released(|held| {
            (held.storages.is_empty() || held.pid.is_some_and(exited))
                && held.peer_storages.is_empty()
        });
        if self
            .transfers
            .exposures
            .settle_lost(&ended, &lingering, exited)
        {
            self.settle_revocations();
        }
    }

    /// The server released `allocation`: the Transfer Server, if it was given it, unmaps it
    /// once no task copies it, and the exposures of it end at once.
    pub(super) fn allocation_released(&mut self, allocation: Allocation) {
        if !self.allocation_taken_back(&allocation) {
            return;
        }
        if let Some(transfer_server) = self.transfers.client() {
            self.connections.push_event(
                transfer_server,
                Event::AllocationReleased { allocation },
                Vec::new(),
            );
        }
    }

    /// Ends the exposures of `allocation` and takes it out of what the Transfer Server was
    /// given, without telling the Transfer Server; returns whether it was given.
    fn allocation_taken_back(&mut self, allocation: &Allocation) -> bool {
        for number in self.transfers.exposures.allocation_released(allocation) {
            self.deregister(number);
        }
        if !self.transfers.given.remove(allocation) {
            return false;
        }
        self.transfers.given_version += 1;
        true
    }

    /// The server freed the ledger's device or host storage `storage`; returns whether the
    /// connected Transfer Server holds anything of it and so reports its release
    /// ([`Self::storage_released`]).
    ///
    /// A storage the Transfer Server holds is taken back by its release alone
    /// ([`Event::StoragesReleased`]), never by an [`Event::AllocationReleased`] before it: the
    /// Transfer Server waits for the teardown of the mappings of the allocations it takes back in
    /// a release before it reports the storages released, so an allocation dropped ahead of the
    /// release would leave its unmap and `cuMemRelease` running after the report, while the
    /// server no longer counts the bytes anywhere and admits new device storage into them.
    pub(super) fn storage_freed(&mut self, storage: StorageId, fabric: bool) -> bool {
        let allocation = Allocation::Storage { storage };
        let given = self.allocation_taken_back(&allocation);
        let mapped = self.mapped_freed(storage);
        let local = self.transfers.client().is_some() && (mapped || given || fabric);
        let has_peer_watchers = self
            .transfers
            .persistent
            .fabric_watchers
            .cached_by
            .contains_key(&storage);
        local || has_peer_watchers
    }

    /// Registers `id` as the active peer fabric-cache invalidation watcher for
    /// `(deployment, reader)`.
    pub(super) fn watch_fabric(&mut self, id: ClientId, deployment: &str, reader: PeerReader) {
        let key = (deployment.to_owned(), reader);
        self.transfers
            .persistent
            .fabric_watchers
            .watchers
            .insert(id, key.clone());
        self.transfers
            .persistent
            .fabric_watchers
            .by_reader
            .insert(key, id);
    }

    /// Records every fabric-exported storage handed out by `Expose` to `(deployment, reader)`
    /// against that reader's active fabric watcher connection (if any).
    fn record_fabric_cache_exposure(
        &mut self,
        deployment: &str,
        reader: Option<PeerReader>,
        fabric_storages: &[(StorageId, FabricHandle)],
    ) {
        if fabric_storages.is_empty() {
            return;
        }
        let Some(reader) = reader else {
            return;
        };
        let key = (deployment.to_owned(), reader);
        let Some(&watcher) = self
            .transfers
            .persistent
            .fabric_watchers
            .by_reader
            .get(&key)
        else {
            return;
        };
        if !self.connections.clients.contains_key(&watcher) {
            return;
        }
        for &(storage, handle) in fabric_storages {
            self.transfers
                .persistent
                .fabric_watchers
                .cached_by
                .entry(storage)
                .or_insert_with(|| (handle, BTreeSet::new()))
                .1
                .insert(watcher);
        }
    }

    /// Handles a peer watcher's [`Request::FabricEvicted`], clearing its eviction gate on every
    /// freed storage in batch `seq` and releasing any GPU headroom or held worker responses once
    /// both local and peer releases have completed.
    pub(super) fn fabric_evicted(
        &mut self,
        watcher: ClientId,
        seq: u64,
    ) -> Result<(), (ErrorKind, String)> {
        let Some(pending) = self.transfers.in_flight.pending_fabric_evictions.get(&seq) else {
            return Ok(());
        };
        if pending.watcher != watcher {
            return Err(invalid(&format!(
                "fabric eviction {seq} belongs to another peer watcher"
            )));
        }
        let Some(pending) = self
            .transfers
            .in_flight
            .pending_fabric_evictions
            .remove(&seq)
        else {
            return Ok(());
        };
        self.settle_peer_evicted(&pending.storages, None, Some(seq));
        Ok(())
    }

    /// Cleans up a disconnected peer fabric watcher `watcher`: drops it from future exposure
    /// tracking and settles any unsent or in-flight fabric evictions waiting on it (a peer whose
    /// watcher socket closes immediately evicts its strong cache for this lender).
    fn fabric_watcher_gone(&mut self, watcher: ClientId) {
        if let Some(key) = self
            .transfers
            .persistent
            .fabric_watchers
            .watchers
            .remove(&watcher)
            && self
                .transfers
                .persistent
                .fabric_watchers
                .by_reader
                .get(&key)
                == Some(&watcher)
        {
            self.transfers
                .persistent
                .fabric_watchers
                .by_reader
                .remove(&key);
        }
        self.transfers
            .persistent
            .fabric_watchers
            .cached_by
            .retain(|_, (_, watchers)| {
                watchers.remove(&watcher);
                !watchers.is_empty()
            });

        let mut affected = Vec::new();
        if let Some(unsent) = self
            .transfers
            .in_flight
            .unsent_fabric_evictions
            .remove(&watcher)
        {
            affected.extend(unsent.into_iter().map(|(storage, _)| storage));
        }
        let pending_seqs: Vec<u64> = self
            .transfers
            .in_flight
            .pending_fabric_evictions
            .iter()
            .filter(|(_, eviction)| eviction.watcher == watcher)
            .map(|(&seq, _)| seq)
            .collect();
        for seq in pending_seqs {
            if let Some(eviction) = self
                .transfers
                .in_flight
                .pending_fabric_evictions
                .remove(&seq)
            {
                self.settle_peer_evicted(&eviction.storages, None, Some(seq));
            }
        }
        if !affected.is_empty() {
            self.settle_peer_evicted(&affected, Some(watcher), None);
        }
    }

    /// Clears `watcher` (unsent) and/or `seq` (sent) from the peer eviction barriers of
    /// `storages`, completing any storage whose local and peer releases have both finished.
    fn settle_peer_evicted(
        &mut self,
        storages: &[StorageId],
        watcher: Option<ClientId>,
        seq: Option<u64>,
    ) {
        let mut peer_done = Vec::new();
        for &storage in storages {
            let Some(entry) = self.transfers.in_flight.releasing.get_mut(&storage) else {
                continue;
            };
            if let Some(w) = watcher {
                entry.pending_peer_watchers.remove(&w);
            }
            if let Some(s) = seq {
                entry.pending_peer_seqs.remove(&s);
            }
            if !entry.has_pending_peers() {
                peer_done.push(storage);
            }
        }
        if peer_done.is_empty() {
            return;
        }
        for &storage in &peer_done {
            for held in &mut self.transfers.in_flight.unreleased {
                held.peer_storages.remove(&storage);
            }
            let done = self
                .transfers
                .in_flight
                .releasing
                .get(&storage)
                .is_some_and(ReleasingStorage::is_done);
            if done
                && let Some(entry) = self.transfers.in_flight.releasing.remove(&storage)
                && let Some((loc, bytes)) = entry.device_release
            {
                self.transfers.dec_releasing_bytes(loc, bytes);
                self.reclaim.note_freed_gpu(loc);
            }
        }
        self.respond_released(|held| held.storages.is_empty() && held.peer_storages.is_empty());
    }

    /// The server freed the ledger's storage `storage`: returns whether the connected Transfer
    /// Server was given an allocation of it, which it may still hold, or its mappings.
    pub(super) fn mapped_freed(&mut self, storage: StorageId) -> bool {
        self.transfers.persistent.mapped.remove(&storage)
    }

    /// The server freed, or never retained, the ledger's storage `storage`, which the connected
    /// Transfer Server may hold: it was given the storage's allocation ([`Self::mapped_freed`]),
    /// or created the storage with a fabric handle. It lets go of everything it holds of the
    /// storage: the allocation once no task copies it, with the mappings its GPU sessions made
    /// of it, and the creating handle, after which the fabric handle imports no more. An
    /// exposure that handed the handle out ended with the storage's release, and a reader's
    /// import holds a reference of its own.
    ///
    /// The storage's device memory stays on its GPU while the Transfer Server holds any of
    /// these, so it reports the release ([`Request::Released`]) only once it holds none, its
    /// mappings unmapped, and the request being handled, if any, is responded only on that
    /// report ([`Self::respond_once_released`]): a worker whose give-back is responded finds the
    /// memory free on its GPU.
    ///
    /// [`Request::Released`]: ::storage::protocol::Request::Released The storages freed until the server next sends its events
    /// go in one event ([`Self::send_releases`]): a sleeping engine frees tens of thousands at
    /// once, and an event of each took the Transfer Server seconds to take.
    pub(super) fn storage_released(
        &mut self,
        storage: u64,
        device_release: Option<(hlse_core::device_storage::LocationId, u64)>,
    ) {
        let local = self.transfers.client().is_some();
        let peer_watchers: BTreeSet<ClientId> = match self
            .transfers
            .persistent
            .fabric_watchers
            .cached_by
            .remove(&storage)
        {
            Some((handle, watchers)) => {
                let live: BTreeSet<ClientId> = watchers
                    .into_iter()
                    .filter(|w| self.connections.clients.contains_key(w))
                    .collect();
                for &watcher in &live {
                    self.transfers
                        .in_flight
                        .unsent_fabric_evictions
                        .entry(watcher)
                        .or_default()
                        .push((storage, handle));
                }
                live
            }
            None => BTreeSet::new(),
        };
        if !local && peer_watchers.is_empty() {
            return;
        }

        if local {
            self.transfers.in_flight.unsent.push(storage);
        }
        if let Some(prev) = self.transfers.in_flight.releasing.insert(
            storage,
            ReleasingStorage {
                device_release,
                local,
                pending_peer_watchers: peer_watchers,
                pending_peer_seqs: BTreeSet::new(),
            },
        ) && let Some((prev_loc, prev_bytes)) = prev.device_release
        {
            self.transfers.dec_releasing_bytes(prev_loc, prev_bytes);
        }
        if let Some((loc, bytes)) = device_release
            && bytes > 0
        {
            *self
                .transfers
                .in_flight
                .releasing_bytes
                .entry(loc)
                .or_insert(0) = self.transfers.releasing_bytes_on(loc).saturating_add(bytes);
        }
        if let Some(freeing) = &mut self.transfers.in_flight.freeing {
            freeing.push(storage);
        }
    }

    /// Queues the storages freed since the last events were sent to the connected Transfer
    /// Server as one [`Event::StoragesReleased`] and to each affected peer fabric watcher as one
    /// [`Event::EvictFabric`], after the events queued before them, so a task already sent that
    /// copies one of them still finds its allocation.
    pub(super) fn send_releases(&mut self) {
        let storages = std::mem::take(&mut self.transfers.in_flight.unsent);
        if !storages.is_empty()
            && let Some(transfer_server) = self.transfers.client()
        {
            self.connections.push_event(
                transfer_server,
                Event::StoragesReleased { storages },
                Vec::new(),
            );
        }

        let peer_evictions = std::mem::take(&mut self.transfers.in_flight.unsent_fabric_evictions);
        for (watcher, items) in peer_evictions {
            if items.is_empty() {
                continue;
            }
            let seq = self
                .transfers
                .persistent
                .fabric_watchers
                .next_eviction_seq();
            let mut evicted_storages = Vec::with_capacity(items.len());
            let mut handles = Vec::with_capacity(items.len());
            for (storage, handle) in items {
                evicted_storages.push(storage);
                if !handles.contains(&handle) {
                    handles.push(handle);
                }
                if let Some(entry) = self.transfers.in_flight.releasing.get_mut(&storage) {
                    entry.pending_peer_watchers.remove(&watcher);
                    entry.pending_peer_seqs.insert(seq);
                }
            }
            self.transfers.in_flight.pending_fabric_evictions.insert(
                seq,
                PendingFabricEviction {
                    watcher,
                    storages: evicted_storages,
                },
            );
            self.connections
                .push_event(watcher, Event::EvictFabric { seq, handles }, Vec::new());
        }
    }

    /// Responds to `client`'s request `request` with `reply` once the local Transfer Server and
    /// every remote peer fabric watcher have let go of `freeing`, the storages the request freed:
    /// until then their memory is still on their GPU, which the client would read as taken. The
    /// client's queue is held meanwhile, as for a device allocation; a request whose storages are
    /// all released already is responded at once.
    pub(super) fn respond_once_released(
        &mut self,
        (client, request): (ClientId, u64),
        (reply, attachments): (Response, Vec<Attachment>),
        freeing: Vec<StorageId>,
    ) {
        let mut storages = BTreeSet::new();
        let mut peer_storages = BTreeSet::new();
        for storage in freeing {
            if let Some(entry) = self.transfers.in_flight.releasing.get(&storage) {
                if entry.local {
                    storages.insert(storage);
                }
                if entry.has_pending_peers() {
                    peer_storages.insert(storage);
                }
            }
        }
        if let Some(entry) = self.connections.clients.get_mut(&client)
            && !entry.is_multiplexed()
        {
            entry.held = true;
        }
        self.transfers.in_flight.unreleased.push(Unreleased {
            client,
            request,
            reply,
            attachments,
            storages,
            peer_storages,
            pid: self.transfers.process.pid(),
        });
        self.respond_released(|held| held.storages.is_empty() && held.peer_storages.is_empty());
    }

    /// The Transfer Server holds nothing of `storages` any more ([`Request::Released`]): every
    /// held response none of whose storages are still held locally or by remote peer fabric caches
    /// is sent, and its client's queue served again.
    ///
    /// [`Request::Released`]: ::storage::protocol::Request::Released
    pub(super) fn released(&mut self, storages: &[StorageId]) {
        for storage in storages {
            let done = if let Some(entry) = self.transfers.in_flight.releasing.get_mut(storage) {
                entry.local = false;
                entry.is_done()
            } else {
                false
            };
            if done
                && let Some(entry) = self.transfers.in_flight.releasing.remove(storage)
                && let Some((loc, bytes)) = entry.device_release
            {
                self.transfers.dec_releasing_bytes(loc, bytes);
                self.reclaim.note_freed_gpu(loc);
            }
        }
        for held in &mut self.transfers.in_flight.unreleased {
            for storage in storages {
                held.storages.remove(storage);
            }
        }
        self.respond_released(|held| held.storages.is_empty() && held.peer_storages.is_empty());
    }

    /// Sends every held response `done` says may go, in the order they were held, and serves
    /// their clients' queues again.
    fn respond_released(&mut self, done: impl Fn(&Unreleased) -> bool) {
        let (ready, waiting): (Vec<Unreleased>, Vec<Unreleased>) =
            std::mem::take(&mut self.transfers.in_flight.unreleased)
                .into_iter()
                .partition(|held| done(held));
        self.transfers.in_flight.unreleased = waiting;

        for held in ready {
            self.respond(held.client, held.request, held.reply, &held.attachments);
            self.connections.clear_held(held.client);
            self.serve_queue(held.client);
        }
    }

    /// The Transfer Server's process ended, or ends: the fabric handles it exported import only
    /// while it holds their creating handles, so no exposure names one of them from now on and
    /// a reader READs the storage instead. Evict any remote peer fabric caches that held handles
    /// from the departed Transfer Server so their driver references drop promptly too.
    pub(super) fn fabric_handles_ended(&mut self) {
        self.store.clear_fabric_handles();
        let cached_by = std::mem::take(&mut self.transfers.persistent.fabric_watchers.cached_by);
        let mut by_watcher: BTreeMap<ClientId, Vec<FabricHandle>> = BTreeMap::new();
        for (_, (handle, watchers)) in cached_by {
            for watcher in watchers {
                if self.connections.clients.contains_key(&watcher) {
                    let list = by_watcher.entry(watcher).or_default();
                    if !list.contains(&handle) {
                        list.push(handle);
                    }
                }
            }
        }
        for (watcher, handles) in by_watcher {
            if handles.is_empty() {
                continue;
            }
            let seq = self
                .transfers
                .persistent
                .fabric_watchers
                .next_eviction_seq();
            self.transfers.in_flight.pending_fabric_evictions.insert(
                seq,
                PendingFabricEviction {
                    watcher,
                    storages: Vec::new(),
                },
            );
            self.connections
                .push_event(watcher, Event::EvictFabric { seq, handles }, Vec::new());
        }
    }

    /// The bandwidth of copies from host storage to `gpu` the connected
    /// Transfer Server measured, in bytes per second.
    pub(super) fn host_link(&self, gpu: [u8; 16]) -> Option<u64> {
        self.transfers.persistent.calibration.host_link(gpu)
    }

    /// Whether a Transfer Server is connected and has reported its initial calibration with at
    /// least one GPU context ([`Request::Measured`]).
    ///
    /// Requiring `calibration.measured` prevents waking [`Control::wait_transfer_ready`] on
    /// `Hello(Role::Transfer)` before `Request::Measured` lands, because `calibration.contexts` is
    /// pre-populated from the launch calibration (and retained across restarts) for quota
    /// reservation.
    ///
    /// [`Request::Measured`]: ::storage::protocol::Request::Measured
    /// [`Control::wait_transfer_ready`]: crate::Control::wait_transfer_ready
    pub(super) fn transfer_ready(&self) -> bool {
        self.transfers.client().is_some()
            && self.transfers.persistent.calibration.measured
            && !self.transfers.persistent.calibration.contexts.is_empty()
    }

    /// The Transfer Server in a listing, once it is connected and has reported its initial
    /// calibration ([`Request::Measured`]).
    ///
    /// Returning `None` before `Request::Measured` prevents exposing a half-initialized listing
    /// whose `contexts` are pre-populated for quota reservation while `bandwidths` are still empty.
    ///
    /// [`Request::Measured`]: ::storage::protocol::Request::Measured
    pub(super) fn listed_transfer(&self) -> Option<TransferListing> {
        let client = self.connections.clients.get(&self.transfers.client()?)?;
        let cal = &self.transfers.persistent.calibration;
        if !cal.measured {
            return None;
        }
        Some(TransferListing {
            pid: client.pid,
            bandwidths: cal.costs.bandwidths.clone(),
            task_ns: cal.costs.task_ns,
            platform: cal.platform.clone(),
            contexts: cal.contexts.clone(),
            tasks: self
                .transfers
                .in_flight
                .tasks
                .iter()
                .map(|(&task, entry)| TaskListing {
                    task,
                    deployment: entry.deployment.clone(),
                    update: entry.update,
                    priority: entry.priority,
                    bytes: entry.bytes,
                    copied: entry.copied,
                    cancelled: entry.cancelled,
                })
                .collect(),
        })
    }
}

/// The offset in `mapping`'s allocation of a span's `offset` in a region whose first byte lies
/// at `base` there and whose own bytes end at `limit`, once the span's `bytes` from there lie
/// within the region.
fn within(
    mapping: &Mapping,
    (base, limit): (u64, u64),
    offset: u64,
    bytes: u64,
    side: &str,
) -> Result<u64, (ErrorKind, String)> {
    let start = base.checked_add(offset);
    match start.and_then(|start| start.checked_add(bytes).map(|end| (start, end))) {
        Some((start, end)) if end <= limit && end <= mapping.bytes => Ok(start),
        _ => Err(invalid(&format!(
            "a span's {side} of {bytes} bytes at offset {offset} reaches past its region's {} \
             bytes",
            limit.saturating_sub(base)
        ))),
    }
}

/// Note that the Transfer Server needs `mapping`'s descriptor, mapped for
/// writing when any span writes it.
fn need(needed: &mut BTreeMap<Allocation, Mapping>, mapping: Mapping) {
    if mapping.attachment.is_some() {
        needed
            .entry(mapping.allocation.clone())
            .and_modify(|known| known.writable |= mapping.writable)
            .or_insert(mapping);
    }
}

/// The allocation of `region`, of `deployment`, at the Storage Server of
/// another host listening at `endpoint`: a retained tensor or a host
/// region's part there, which that host checks once the Transfer Server asks it to expose
/// the ranges its moves reach.
fn remote(
    deployment: &str,
    endpoint: &str,
    region: &Region,
    transport: hlse::kv::Transport,
) -> Result<Allocation, (ErrorKind, String)> {
    if !matches!(region, Region::Tensor { .. } | Region::Part { .. }) {
        return Err(invalid(
            "another host's region is one of its retained tensors or host regions' parts",
        ));
    }
    if endpoint.is_empty() {
        return Err(invalid(
            "another host's region names the endpoint of its Storage Server",
        ));
    }
    Ok(Allocation::Remote {
        endpoint: endpoint.to_owned(),
        deployment: deployment.to_owned(),
        region: Box::new(region.clone()),
        transport,
    })
}

fn error_reply((kind, message): (ErrorKind, String)) -> Response {
    Response::Error { kind, message }
}

pub(super) fn unavailable() -> (ErrorKind, String) {
    (
        ErrorKind::Unavailable,
        "no Transfer Server is connected".into(),
    )
}
