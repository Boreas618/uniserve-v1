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
//! moves reach and READs them. A span's destination on another host, of a
//! source of this host, is forwarded alike, and the Transfer Server WRITEs it
//! (a handoff's push), through an exposure that host makes for writes.
//!
//! The other direction serves another host's Transfer Server, a
//! [`Role::Peer`] that proved its deployment's peer secret ([`super::peers`]):
//! its [`Request::Expose`](::storage::protocol::Request::Expose) names byte
//! ranges of regions of the deployment here, read or written, which the server
//! checks as a task's spans are (a written range of a read-only tensor is
//! refused), and has the Transfer Server place in the staging it keeps for the
//! peer's connection ([`Event::Register`]): bounce buffers registered with its
//! agent once, which a read range is copied into first, so that the peer's
//! operations reach the peer's own staging alone, never live storage. The
//! peer's request waits until the Transfer Server reports the places and its
//! agent's metadata
//! ([`Request::Registered`](::storage::protocol::Request::Registered)), which
//! respond to it ([`Response::Exposed`]). The exposure lives until the peer
//! ends it ([`Request::Unexpose`](::storage::protocol::Request::Unexpose)) or
//! its connection closes, or the server revokes it; the Transfer Server then
//! lets its places go ([`Event::Deregister`]) and reports it
//! ([`Request::Deregistered`](::storage::protocol::Request::Deregistered)).
//! A written exposure the peer ends after its task completed is landed: its
//! places are copied into its ranges before the Transfer Server reports it,
//! and the peer's request is responded only then, so the copy is part of the
//! peer's task. A revocation never lands an exposure, and waits for a landing
//! under way. The staging of a peer whose connection closed is deregistered
//! ([`Event::PeerEnded`]).
//!
//! **Revocation.** A peer's borrow of a lend of this host's buffer pool is
//! held by the peer's connection, but its host reads the lent blocks over
//! other connections and RDMA registrations of its Transfer Server's, and
//! this host's Transfer Server may copy them for it (a pushed import), so the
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

use std::collections::{BTreeMap, BTreeSet};
use std::os::fd::OwnedFd;
use std::sync::Arc;

use ::storage::protocol::{
    Allocation, ContextBytes, EndBandwidth, ErrorKind, Event, Exposed, Extent, FabricExport, Link,
    LinkBandwidth, LinkDemand, LinkEnd, LinkShare, Move, Priority, Region, Registration, Response,
    Role, Rounds, Sharing, Span, TaskListing, TaskStatus, TaskTotal, Throttle, TransferListing,
};

pub(super) use super::exposures::Exposing;
use super::exposures::{self, Bytes, Exposures, RegisteredOutcome, UnexposeOutcome};
use super::{Attachment, Handling, Server, StorageId, invalid, stale_claim};
use crate::ClientId;
use crate::buffer_pool::Revoke;
use crate::child::Process;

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

/// Who submitted a task, and learns of its progress and end.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Owner {
    /// A head or a worker, which receives its events.
    Client(ClientId),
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
    pub(super) spans: Vec<Span>,
}

/// Read-mostly host hardware calibration reported by the Transfer Server (`Request::Measured`),
/// timed task overhead, and persistent CUDA context / VMM granularity tables.
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
pub(super) struct HostCalibration {
    /// Measured bandwidth of every host-local link and timed links from other hosts.
    links: Vec<LinkBandwidth>,
    /// Aggregate bandwidth each host end sustains over all of its links at once.
    ends: Vec<EndBandwidth>,
    /// Timed remote READ rates into each end of this host.
    reads: Vec<::storage::protocol::ReadBandwidth>,
    /// Host platform topology, shared-rate host-link pools, and pitched-copy row rates
    /// (`storage::hardware`).
    platform: Option<::storage::protocol::Platform>,
    pools: Vec<::storage::protocol::PoolBandwidth>,
    rows: Vec<::storage::protocol::RowBandwidth>,
    /// Fixed per-task overhead in nanoseconds timed once host links arrive ([`Server::time_task`]).
    task_ns: Option<u64>,
    /// Whether the connected Transfer Server's task cost was timed, or is being timed.
    timed: bool,
    /// Transfer Server CUDA context bytes per GPU: a host-level figure kept across restarts and
    /// switchovers so quotas reserve room while the next Transfer Server starts.
    contexts: Vec<ContextBytes>,
    /// Exact CUDA VMM allocation granularity (`cuMemGetAllocationGranularity`) per GPU.
    granularities: BTreeMap<[u8; 16], u64>,
    /// Whether the connected Transfer Server has reported its initial [`Request::Measured`].
    measured: bool,
}

/// Borrowed view of a Transfer Server `Request::Measured` report.
struct MeasuredReport<'a> {
    links: &'a [LinkBandwidth],
    ends: &'a [EndBandwidth],
    reads: &'a [::storage::protocol::ReadBandwidth],
    contexts: &'a [ContextBytes],
    platform: &'a Option<::storage::protocol::Platform>,
    pools: &'a [::storage::protocol::PoolBandwidth],
    rows: &'a [::storage::protocol::RowBandwidth],
    granularities: &'a [([u8; 16], u64)],
}

impl HostCalibration {
    fn with_contexts(contexts: Vec<ContextBytes>) -> Self {
        Self {
            contexts,
            ..Self::default()
        }
    }

    fn as_session_calibration(&self) -> super::sessions::Calibration<'_> {
        super::sessions::Calibration {
            links: &self.links,
            ends: &self.ends,
            reads: &self.reads,
            pools: &self.pools,
            rows: &self.rows,
            task_ns: self.task_ns.unwrap_or(0),
        }
    }

    fn gpu_granularity(&self, gpu: [u8; 16]) -> u64 {
        self.granularities.get(&gpu).copied().unwrap_or(1).max(1)
    }

    fn has_context_gpu(&self, gpu: [u8; 16]) -> bool {
        self.contexts.iter().any(|context| context.gpu == gpu)
    }

    fn host_link(&self, gpu: [u8; 16]) -> Option<u64> {
        let link = Link {
            source: LinkEnd::Host,
            destination: LinkEnd::Device { gpu },
        };
        self.links
            .iter()
            .find(|measured| measured.link == link)
            .map(|measured| measured.bytes_per_second)
    }

    /// Merges a Transfer Server `Request::Measured` report; returns `true` if the host-to-host
    /// link arrived for the first time and the server should time fixed task overhead now.
    fn record_measured(&mut self, report: MeasuredReport<'_>) -> bool {
        let MeasuredReport {
            links,
            ends,
            reads,
            contexts,
            platform,
            pools,
            rows,
            granularities,
        } = report;
        self.measured = true;
        for measured in links {
            match self
                .links
                .iter_mut()
                .find(|entry| entry.link == measured.link)
            {
                Some(entry) => entry.clone_from(measured),
                None => self.links.push(measured.clone()),
            }
        }
        for measured in ends {
            match self.ends.iter_mut().find(|entry| entry.end == measured.end) {
                Some(entry) => entry.clone_from(measured),
                None => self.ends.push(measured.clone()),
            }
        }
        for measured in reads {
            match self
                .reads
                .iter_mut()
                .find(|entry| entry.destination == measured.destination)
            {
                Some(entry) => entry.clone_from(measured),
                None => self.reads.push(measured.clone()),
            }
        }
        if platform.is_some() {
            self.platform.clone_from(platform);
        }
        for measured in pools {
            match self
                .pools
                .iter_mut()
                .find(|entry| entry.pool.kind == measured.pool.kind)
            {
                Some(entry) => entry.clone_from(measured),
                None => self.pools.push(measured.clone()),
            }
        }
        for measured in rows {
            match self
                .rows
                .iter_mut()
                .find(|entry| entry.class == measured.class)
            {
                Some(entry) => entry.clone_from(measured),
                None => self.rows.push(measured.clone()),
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
        if !self.timed && links.iter().any(|measured| measured.link == host) {
            self.timed = true;
            true
        } else {
            false
        }
    }

    /// Clears per-process link/pool measurements on disconnect while preserving host-level CUDA
    /// context sizes and VMM granularities across Transfer Server restarts.
    fn clear_on_disconnect(&mut self) {
        self.links.clear();
        self.ends.clear();
        self.reads.clear();
        self.platform = None;
        self.pools.clear();
        self.rows.clear();
        self.task_ns = None;
        self.timed = false;
        self.measured = false;
    }
}

/// The Transfer Server process, its connection and its tasks.
pub(super) struct Transfers {
    pub(super) process: Process,
    /// The connected Transfer Server's client.
    pub(super) client: Option<ClientId>,
    pub(super) tasks: BTreeMap<u64, Task>,
    pub(super) next_task: u64,
    pub(super) sessions: BTreeMap<u64, ClientId>,
    /// GPUs explicitly pinned by each open `Request::OpenSession` (absent only for sessions
    /// restored across `exec`, which conservatively count as pinning every GPU until closed).
    session_gpus: BTreeMap<u64, Vec<[u8; 16]>>,
    pub(super) next_session: u64,
    /// The allocations the connected Transfer Server was given.
    given: BTreeSet<Allocation>,
    /// Incremented whenever `given` changes, so a switchover's ledger pre-copy detects stale
    /// snapshots before placing the boundary.
    given_version: u64,
    /// The storages the connected Transfer Server was given an allocation of, until the server
    /// frees them: after the server took the allocation back, the Transfer Server may still
    /// hold it for a task or its mappings for the reclaimer ([`Server::mapped_freed`]).
    pub(super) mapped: BTreeSet<StorageId>,
    /// Measured host link/end/pool/row calibration, CUDA context sizes, and VMM granularities.
    pub(super) calibration: HostCalibration,
    /// Buffer pool transfers that arrived while the Transfer Server was still starting up after
    /// server launch or exec, dispatched once it connects or fails to start.
    pub(super) pending_pool_transfers: Vec<PendingPoolTransfer>,
    /// In-flight device allocations the Transfer Server is creating for workers, keyed by ledger
    /// storage id.
    pub(super) allocating: BTreeMap<StorageId, super::tensors::Pending>,
    /// Same-PID local device-to-device buffer-pool imports delegated directly to the importing
    /// engine head (`Event::LocalCopy`), keyed by pool task `number`.
    pub(super) local_copies: BTreeMap<u64, PendingLocalCopy>,
    /// Delegated local copies whose engine head requested Transfer Server fallback while the
    /// Transfer Server was still starting up.
    pub(super) fallback_local_copies: Vec<((String, u64), u64, Vec<Span>)>,
    /// Peers' RDMA exposures, landings, staging, and borrow revocations.
    pub(super) exposures: Exposures,
    /// Local GPUs touched by each active (registering, live, or landing) RDMA exposure, keyed by
    /// exposure number; cleared on deregistration, registration failure, or disconnect.
    exposure_gpus: BTreeMap<u64, BTreeSet<[u8; 16]>>,
    /// The tasks whose copies with another host the Transfer Server did not see end
    /// ([`TaskStatus::Lost`]), with its process and the bytes they touch: those copies may
    /// still reach the bytes until that process exits.
    lingering: BTreeMap<u64, (u32, String, Vec<Bytes>)>,
    /// The storages the Transfer Server may hold that the request being handled freed
    /// ([`Server::storage_released`]): the request's response waits for the Transfer Server to
    /// let go of them ([`Server::respond_once_released`]). `None` while no request is
    /// handled, when a storage freed (a closed connection's, say) has no response to hold.
    pub(super) freeing: Option<Vec<StorageId>>,
    /// The storages the Transfer Server may hold that the server freed and has not named to it
    /// yet ([`Server::send_releases`]).
    unsent: Vec<StorageId>,
    /// The storages the server freed that the connected Transfer Server has not reported
    /// released yet ([`Request::Released`]), mapped to `Some((location_id, physical_bytes))`
    /// for GPU storages whose HBM remains physically occupied until `Request::Released` confirms
    /// `cuMemRelease` completed.
    ///
    /// [`Request::Released`]: ::storage::protocol::Request::Released
    releasing: BTreeMap<StorageId, Option<(hlse_core::device_storage::LocationId, u64)>>,
    /// Exact aggregate bytes per GPU still physically held by the Transfer Server across all
    /// entries in [`Self::releasing`].
    releasing_bytes: BTreeMap<hlse_core::device_storage::LocationId, u64>,
    /// The responses that wait for the Transfer Server to let go of the storages their requests
    /// freed.
    unreleased: Vec<Unreleased>,
    /// What each deployment's tasks copied since the server started, by
    /// priority (indexed by [`Priority::rank`]): the bytes of the tasks
    /// submitted, and the bytes copied of them as the Transfer Server
    /// reported its progress. An exec of the process passes them over, so an
    /// epoch change's head reads how much its update moved across execs.
    totals: BTreeMap<String, [Total; Priority::COUNT]>,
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
    /// The storages whose creating handles are not released yet.
    storages: BTreeSet<StorageId>,
    /// The Transfer Server process that holds them.
    pid: Option<u32>,
}

/// The bytes one deployment's tasks of one priority submitted and copied.
#[derive(Debug, Clone, Copy, Default)]
struct Total {
    bytes: u64,
    copied: u64,
}

impl Transfers {
    /// Whether any active transfer task touches `gpu` (across both local and remote spans).
    pub(super) fn has_task_touching_gpu(&self, gpu: [u8; 16]) -> bool {
        self.tasks.values().any(|task| task.gpus.contains(&gpu))
    }

    /// Whether any active (registering, live, or landing) RDMA exposure touches `gpu`.
    pub(super) fn has_exposure_touching_gpu(&self, gpu: [u8; 16]) -> bool {
        self.exposure_gpus.values().any(|gpus| gpus.contains(&gpu))
    }

    /// Whether any freed device storage releases are queued to be pushed to the Transfer Server.
    pub(super) fn has_unsent_releases(&self) -> bool {
        !self.unsent.is_empty()
    }

    /// Exact physical bytes on `location` that have been removed from the ledger but are still
    /// held by the connected Transfer Server awaiting `cuMemRelease` and [`Request::Released`].
    pub(super) fn releasing_bytes_on(
        &self,
        location: hlse_core::device_storage::LocationId,
    ) -> u64 {
        self.releasing_bytes.get(&location).copied().unwrap_or(0)
    }

    fn dec_releasing_bytes(&mut self, location: hlse_core::device_storage::LocationId, bytes: u64) {
        if let Some(total) = self.releasing_bytes.get_mut(&location) {
            *total = total.saturating_sub(bytes);
            if *total == 0 {
                self.releasing_bytes.remove(&location);
            }
        }
    }

    /// What the connected Transfer Server measured and the task cost the server timed, which an
    /// import's copy manifest plans by; a task of no timed cost counts nothing.
    pub(super) fn calibration(&self) -> super::sessions::Calibration<'_> {
        self.calibration.as_session_calibration()
    }

    pub(super) fn new(process: Process) -> Self {
        // The host's context figures, from the calibration every Transfer Server of this
        // supervisor is launched with; none for a server that launches no Transfer Server,
        // whose connecting one reports its own.
        let contexts = process
            .calibration()
            .map_or_else(Vec::new, |calibration| calibration.gpus.clone());
        Self {
            process,
            client: None,
            tasks: BTreeMap::new(),
            next_task: 1,
            sessions: BTreeMap::new(),
            session_gpus: BTreeMap::new(),
            next_session: 1,
            given: BTreeSet::new(),
            given_version: 0,
            mapped: BTreeSet::new(),
            calibration: HostCalibration::with_contexts(contexts),
            pending_pool_transfers: Vec::new(),
            allocating: BTreeMap::new(),
            local_copies: BTreeMap::new(),
            fallback_local_copies: Vec::new(),
            exposures: Exposures::new(),
            exposure_gpus: BTreeMap::new(),
            lingering: BTreeMap::new(),
            freeing: None,
            unsent: Vec::new(),
            releasing: BTreeMap::new(),
            releasing_bytes: BTreeMap::new(),
            unreleased: Vec::new(),
            totals: BTreeMap::new(),
        }
    }

    /// Whether a Transfer Server is configured and still in its initial startup after launch or
    /// exec: client requests that need it wait instead of failing with `Unavailable`.
    pub(super) fn starting(&self) -> bool {
        self.client.is_none() && self.process.starting()
    }

    /// Whether the Transfer Server is starting or has connected but not yet reported its initial
    /// measured contexts (which `OpenSession` validates GPUs against).
    pub(super) fn awaiting_measurement(&self) -> bool {
        self.starting()
            || (self.client.is_some()
                && !self.calibration.measured
                && self.process.child().is_some())
    }

    /// What `deployment`'s tasks copied, by priority, highest first; the
    /// priorities it submitted no task of are left out.
    pub(super) fn totals(&self, deployment: &str) -> Vec<TaskTotal> {
        let Some(totals) = self.totals.get(deployment) else {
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

    /// Whether nothing of the Transfer Server is in flight: no task runs or lingers, no worker
    /// allocation, pool transfer, or delegated local copy waits for it, no freed storage waits
    /// for its release, and no exposure waits for its registration, landing or deregistration,
    /// nor a revocation for its readers.
    pub(super) fn quiescent(&self) -> bool {
        self.tasks.is_empty()
            && self.pending_pool_transfers.is_empty()
            && self.allocating.is_empty()
            && self.local_copies.is_empty()
            && self.fallback_local_copies.is_empty()
            && self.lingering.is_empty()
            && self.freeing.is_none()
            && self.unsent.is_empty()
            && self.releasing.is_empty()
            && self.unreleased.is_empty()
            && self.exposures.quiescent()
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

    /// Per-deployment copied-byte totals carried across a switchover boundary.
    pub(super) fn all_totals(&self) -> Vec<(String, Vec<TaskTotal>)> {
        self.totals
            .keys()
            .map(|deployment| (deployment.clone(), self.totals(deployment)))
            .collect()
    }

    /// Restores [`Transfers`] across a switchover boundary, reattaching the running Transfer
    /// Server's pidfd and merging pre-copied `given` allocations.
    ///
    /// # Errors
    ///
    /// Fails as [`Process::restore`] does.
    pub(super) fn restore(
        process: crate::child::ProcessSnapshot,
        (client, next_task, sessions, next_session, mapped): (
            Option<ClientId>,
            u64,
            BTreeMap<u64, ClientId>,
            u64,
            BTreeSet<StorageId>,
        ),
        (calibration, exposures, totals): (
            HostCalibration,
            Exposures,
            Vec<(String, Vec<TaskTotal>)>,
        ),
        given: BTreeSet<Allocation>,
        restart_after: crate::child::Backoff,
        pidfd: impl FnOnce(usize) -> std::io::Result<Arc<OwnedFd>>,
    ) -> std::io::Result<Self> {
        let mut transfers = Self::new(Process::restore(process, restart_after, pidfd)?);
        transfers.client = client;
        transfers.next_task = next_task;
        transfers.sessions = sessions;
        transfers.next_session = next_session;
        transfers.given = given;
        transfers.mapped = mapped;
        for allocation in &transfers.given {
            if let Allocation::Storage { storage } = allocation {
                transfers.mapped.insert(*storage);
            }
        }
        transfers.calibration = calibration;
        transfers.exposures = exposures;
        for (deployment, totals) in totals {
            let entry = transfers.totals.entry(deployment).or_default();
            for total in totals {
                entry[total.priority.rank()] = Total {
                    bytes: total.bytes,
                    copied: total.copied,
                };
            }
        }
        Ok(transfers)
    }

    /// Records task `task` and counts its bytes in its deployment's total.
    fn insert(&mut self, task: u64, entry: Task) {
        self.totals.entry(entry.deployment.clone()).or_default()[entry.priority.rank()].bytes +=
            entry.bytes;
        self.tasks.insert(task, entry);
    }
}

/// One of the server's allocations as the Transfer Server maps it
/// ([`Event::Allocation`], the Transfer Server's own `Mapping` of it): the
/// allocation, the end of the link it lies at and its size.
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

impl Server {
    /// Exact CUDA VMM allocation granularity (`cuMemGetAllocationGranularity`) reported by the
    /// Transfer Server for `gpu`, or `1` before the Transfer Server has reported granularities.
    pub(super) fn gpu_granularity(&self, gpu: [u8; 16]) -> u64 {
        self.transfers.calibration.gpu_granularity(gpu)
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
            } => {
                if self.transfers.starting() {
                    return Ok(Handling::Wait);
                }
                let owner = Owner::Client(id);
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
                let transfer = self.transfers.client.ok_or_else(unavailable)?;
                if gpus
                    .iter()
                    .any(|&gpu| !self.transfers.calibration.has_context_gpu(gpu))
                {
                    return Err(invalid("a transfer session requires local GPUs"));
                }
                let session = self.transfers.next_session;
                self.transfers.next_session += 1;
                self.transfers.sessions.insert(session, id);
                self.transfers.session_gpus.insert(session, gpus.clone());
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
                if self.transfers.sessions.get(session) != Some(&id) {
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
                links,
                ends,
                reads,
                contexts,
                platform,
                pools,
                rows,
                granularities,
            } => {
                if self.transfers.calibration.record_measured(MeasuredReport {
                    links,
                    ends,
                    reads,
                    contexts,
                    platform,
                    pools,
                    rows,
                    granularities,
                }) {
                    self.time_task();
                }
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
    /// `deployment`'s regions, read and, when `write`, written: each a byte range of a retained
    /// tensor or of a host region's part of the deployment, which lies within it, checked as a
    /// task's span is (a written range of a read-only tensor is refused), and of no lent blocks
    /// whose borrow is being revoked. When `peer_staging_bytes` is configured, the ranges of the
    /// peer connection `peer`'s exposures, live and these, take at most that cap unless it has none
    /// live. The Transfer Server is given each allocation it does not hold yet. The request then
    /// waits for the places ([`Server::begin_exposure`]).
    pub(super) fn expose(
        &mut self,
        peer: ClientId,
        deployment: &str,
        ranges: &[Extent],
        transport: hlse::kv::Transport,
        write: bool,
    ) -> Result<Handling, (ErrorKind, String)> {
        let Some(transfer_server) = self.transfers.client else {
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
        let mut needed = BTreeMap::new();
        for range in ranges {
            if !matches!(range.region, Region::Tensor { .. } | Region::Part { .. }) {
                return Err(invalid(
                    "a host exposes its own retained tensors and host regions' parts",
                ));
            }
            if range.bytes == 0 {
                return Err(invalid("an exposed range holds at least one byte"));
            }
            let (mapping, base, limit) = self.resolve(deployment, &range.region, write)?;
            let first = within(
                &mapping,
                (base, limit),
                range.offset,
                range.bytes,
                "exposed range",
            )?;
            let end = first + range.bytes;
            // A storage's creator may have recorded its fabric handle, which a reader of the
            // same fabric prefers to a READ.
            fabric.push(match &mapping.allocation {
                Allocation::Storage { storage } => {
                    self.store.storages.get(storage).and_then(|entry| {
                        entry.record.fabric.map(|handle| FabricExport {
                            handle,
                            bytes: entry.record.bytes,
                            offset: first,
                        })
                    })
                }
                _ => None,
            });
            exposed.push(Exposed {
                allocation: mapping.allocation.clone(),
                offset: first,
                bytes: range.bytes,
            });
            bytes.push((mapping.allocation.clone(), first, end));
            need(&mut needed, mapping);
        }
        if self.transfers.exposures.revoking(deployment, &bytes) {
            return Err(invalid(
                "an exposed range holds blocks of a lend whose borrow is being revoked",
            ));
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
        for (allocation, mapping) in needed {
            self.give(transfer_server, allocation, &mapping);
        }
        Ok(Handling::Exposing(Exposing::new(
            deployment.to_owned(),
            exposed,
            bytes,
            fabric,
            transport,
            write,
        )))
    }

    /// Have the Transfer Server register an exposure's ranges with its agent of its transport,
    /// and hold the connection of `client`, the peer, until it reports them and `request` gets
    /// its response: requests get their responses in order.
    pub(super) fn begin_exposure(&mut self, client: ClientId, request: u64, exposing: Exposing) {
        let Some(transfer_server) = self.transfers.client else {
            self.respond(client, request, error_reply(unavailable()), &[]);
            return;
        };
        if let Some(entry) = self.connections.clients.get_mut(&client)
            && !entry.is_multiplexed()
        {
            entry.held = true;
        }
        let (number, ranges, transport, write) =
            self.transfers.exposures.begin(client, request, exposing);
        let mut gpus = BTreeSet::new();
        for range in &ranges {
            if let Allocation::Storage { storage } = range.allocation
                && let Some(backing) = self.store.storages.get(&storage)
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
            write,
            "registering ranges for another host"
        );
        self.connections.push_event(
            transfer_server,
            Event::Register {
                request: number,
                peer: client,
                ranges,
                transport,
                write,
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
        if failure.is_some() {
            self.transfers.exposure_gpus.remove(&number);
        }
        match self
            .transfers
            .exposures
            .registered(number, metadata, ranges, failure)
        {
            RegisteredOutcome::Done => {}
            RegisteredOutcome::Deregister => self.deregister(number, false),
            RegisteredOutcome::Reply {
                client,
                request,
                reply,
                deregister,
            } => {
                if deregister {
                    self.deregister(number, false);
                }
                self.release_exposure(client, request, *reply);
            }
        }
    }

    /// A peer's [`Request::Unexpose`](::storage::protocol::Request::Unexpose):
    /// its exposure `exposure` ends, unless it holds no such exposure. A written exposure the
    /// peer ends with `land` is landed: the Transfer Server copies its places into its ranges,
    /// and the request is responded once it reports the copy ([`Self::deregistered`]); a
    /// revocation waits for that copy. Otherwise its operations ended: a revocation that waits
    /// for the exposure waits no more.
    pub(super) fn unexpose(&mut self, peer: ClientId, exposure: u64, land: bool) -> Handling {
        match self.transfers.exposures.unexpose(peer, exposure, land) {
            UnexposeOutcome::Landing => {
                self.deregister(exposure, true);
                Handling::Landing(exposure)
            }
            UnexposeOutcome::Done { deregister } => {
                if deregister {
                    self.deregister(exposure, false);
                }
                self.settle_revocations();
                Handling::Response(Response::Unexposed, Vec::new())
            }
        }
    }

    /// Have the Transfer Server let the places of exposure `number` go, after copying them into
    /// its ranges when `land`, which it reports ([`Self::deregistered`]).
    fn deregister(&mut self, number: u64, land: bool) {
        if let Some(transfer_server) = self.transfers.client {
            self.connections.push_event(
                transfer_server,
                Event::Deregister {
                    request: number,
                    land,
                },
                Vec::new(),
            );
        }
    }

    /// The peer's request that ends exposure `number` with its landing ([`Self::unexpose`]),
    /// `request` of `client`, waits for the Transfer Server's copy, holding its connection.
    pub(super) fn begin_landing(&mut self, client: ClientId, request: u64, number: u64) {
        if self.transfers.exposures.begin_landing(number, request) {
            if let Some(entry) = self.connections.clients.get_mut(&client) {
                entry.held = true;
            }
        } else {
            // The Transfer Server ended before the copy: nothing was landed.
            self.respond(
                client,
                request,
                error_reply((
                    ErrorKind::Unavailable,
                    "the Transfer Server ended before it landed the exposure".into(),
                )),
                &[],
            );
        }
    }

    /// The Transfer Server let the places of exposure `number` go, after copying them into its
    /// ranges if it was landed, which `failure` says failed: no operation of the peer reaches
    /// its ranges through them any more. A landing's request gets its response.
    fn deregistered(&mut self, number: u64, failure: Option<&str>) {
        tracing::debug!(
            exposure = number,
            failure,
            "the Transfer Server let an exposure go"
        );
        self.transfers.exposure_gpus.remove(&number);
        if let Some((client, request, reply)) =
            self.transfers.exposures.deregistered(number, failure)
        {
            self.release_exposure(client, request, reply);
        }
        self.settle_revocations();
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
            for (&number, task) in &self.transfers.tasks {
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
            for (&number, (_, of, touches)) in &self.transfers.lingering {
                if exposures::reached(&deployment, &bytes, unplaced, of, touches) {
                    tasks.insert(number);
                }
            }
            let cancel_tasks = tasks.clone();
            let to_deregister = self
                .transfers
                .exposures
                .revoke(deployment, revoke, bytes, unplaced, tasks);
            for number in to_deregister {
                self.deregister(number, false);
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
        let Some(transfer_server) = self.transfers.client else {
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
        let mut touches = Vec::new();
        let mut needed: BTreeMap<Allocation, Mapping> = BTreeMap::new();
        let mut round_demands: BTreeMap<u32, BTreeMap<Link, u64>> = BTreeMap::new();
        let mut task_links: BTreeSet<Link> = BTreeSet::new();
        let mut task_gpus: BTreeSet<[u8; 16]> = BTreeSet::new();
        let mut bytes = 0_u64;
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
                "a span copies to or from this host's storage, not between two other hosts",
            );
            // Another host's destination: that host checks it once the Transfer Server asks it
            // to expose the range for writes (a read-only tensor refused there), and the span's
            // source is this host's.
            if let Region::Remote {
                endpoint,
                region,
                transport,
            } = &span.destination
            {
                if matches!(span.source, Region::Remote { .. }) {
                    return Err(crossing);
                }
                let (source, base, limit) = self.resolve(deployment, &span.source, false)?;
                if matches!(source.allocation, Allocation::Fabric { .. }) {
                    return Err(crossing);
                }
                let reach = extent(span.source_pitch)?;
                let source_offset =
                    within(&source, (base, limit), span.source_offset, reach, "source")?;
                touches.push((
                    source.allocation.clone(),
                    source_offset,
                    source_offset + reach,
                ));
                bytes = span
                    .bytes
                    .checked_mul(span.rows)
                    .and_then(|copied| bytes.checked_add(copied))
                    .ok_or_else(|| invalid("the spans' bytes overflow"))?;
                if let LinkEnd::Device { gpu } = source.end {
                    task_gpus.insert(gpu);
                }
                moves.push(Move {
                    source: source.allocation.clone(),
                    source_offset,
                    destination: remote(deployment, endpoint, region, *transport)?,
                    destination_offset: span.destination_offset,
                    bytes: span.bytes,
                    rows: span.rows,
                    source_pitch: span.source_pitch,
                    destination_pitch: span.destination_pitch,
                });
                need(&mut needed, source);
                continue;
            }
            // A derivation's spans write its derived tensors alone, each in the storage the
            // Transfer Server created for it.
            let (destination, base, limit) = if targets.is_empty() {
                self.resolve(deployment, &span.destination, true)?
            } else {
                let Some(storage) = derived.get(&span.destination) else {
                    return Err(invalid(
                        "a derivation's span writes one of its derived tensors",
                    ));
                };
                self.derived_target(*storage)?
            };
            let reach = extent(span.destination_pitch)?;
            let destination_offset = within(
                &destination,
                (base, limit),
                span.destination_offset,
                reach,
                "destination",
            )?;
            if !matches!(destination.allocation, Allocation::Fabric { .. }) {
                touches.push((
                    destination.allocation.clone(),
                    destination_offset,
                    destination_offset + reach,
                ));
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
                    if matches!(destination.allocation, Allocation::Fabric { .. }) {
                        return Err(crossing);
                    }
                    let source = remote(deployment, endpoint, region, *transport)?;
                    (source, span.source_offset, None)
                }
                region => {
                    let (source, base, limit) = self.resolve(deployment, region, false)?;
                    if matches!(source.allocation, Allocation::Fabric { .. })
                        && matches!(destination.allocation, Allocation::Fabric { .. })
                    {
                        return Err(crossing);
                    }
                    let reach = extent(span.source_pitch)?;
                    let offset =
                        within(&source, (base, limit), span.source_offset, reach, "source")?;
                    if !matches!(source.allocation, Allocation::Fabric { .. }) {
                        touches.push((source.allocation.clone(), offset, offset + reach));
                    }
                    let allocation = source.allocation.clone();
                    let end = source.end.clone();
                    need(&mut needed, source);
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
            if let LinkEnd::Device { gpu } = destination.end {
                task_gpus.insert(gpu);
            }
            if let Some(source_end) = source_end {
                if let LinkEnd::Device { gpu } = source_end {
                    task_gpus.insert(gpu);
                }
                let link = Link {
                    source: source_end,
                    destination: destination.end.clone(),
                };
                task_links.insert(link.clone());
                let entry = round_demands
                    .entry(round)
                    .or_default()
                    .entry(link)
                    .or_insert(0);
                *entry = entry.saturating_add(copied);
            }
            moves.push(Move {
                source,
                source_offset,
                destination: destination.allocation.clone(),
                destination_offset,
                bytes: span.bytes,
                rows: span.rows,
                source_pitch: span.source_pitch,
                destination_pitch: span.destination_pitch,
            });
            need(&mut needed, destination);
        }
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
            .storages
            .get(&storage)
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
        let Some(transfer_server) = self.transfers.client else {
            return Err(unavailable());
        };
        let (Some(from), Some(to)) = (
            self.store.storages.get(&source),
            self.store.storages.get(&target),
        ) else {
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
        let moves = vec![Move {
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
        let Some(transfer_server) = self.transfers.client else {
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
                        if self.store.remove_backing(&storage).is_some() {
                            self.store.note_change();
                        }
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
        let moves = vec![Move {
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
            self.transfers.calibration.task_ns = Some(cost);
        } else {
            tracing::warn!(?status, "the task timing a task's cost did not complete");
        }
        for storage in [storages.0, storages.1] {
            if self.store.remove_backing(&storage).is_some() {
                self.store.note_change();
            }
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
        if round_demands.is_empty() || self.transfers.calibration.links.is_empty() {
            return Vec::new();
        }
        let concurrent_links: Vec<Link> = self
            .transfers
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
                &self.transfers.calibration.links,
                &self.transfers.calibration.ends,
                &self.transfers.calibration.pools,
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
        moves: Vec<Move>,
        rounds: Rounds,
        pre_copy: Vec<LinkShare>,
    ) -> u64 {
        let number = self.transfers.next_task;
        self.transfers.next_task += 1;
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
            self.transfers.mapped.insert(*storage);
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
        match region {
            Region::Tensor { key, at } => {
                // The copy at `at`, or the key's only copy.
                let copies = self.retained_copies(deployment, key, at.as_slice());
                let tensor = match copies.as_slice() {
                    [tensor] => tensor,
                    [] => {
                        return Err(invalid(&format!(
                            "{key:?} is no retained tensor of {deployment}"
                        )));
                    }
                    _ => {
                        return Err(invalid(&format!(
                            "{key:?} has a copy at several locations; a region names one"
                        )));
                    }
                };
                if destination && tensor.access == Sharing::Shared {
                    return Err(invalid(&format!(
                        "{} is read-only and is not written",
                        tensor.name
                    )));
                }
                let storage = self
                    .store
                    .storages
                    .get(&tensor.storage)
                    .ok_or_else(|| invalid(&format!("{} has no storage", tensor.name)))?;
                // The tensor's own bytes are the range its put stated, which the ledger keeps
                // within its storage.
                let end = tensor
                    .offset
                    .checked_add(tensor.bytes)
                    .filter(|end| *end <= storage.record.bytes)
                    .ok_or_else(|| {
                        invalid(&format!(
                            "{} reaches past its storage of {} bytes",
                            tensor.name, storage.record.bytes
                        ))
                    })?;
                let end_point = LinkEnd::from(storage.record.location);
                let mapping = Mapping {
                    allocation: Allocation::Storage {
                        storage: tensor.storage,
                    },
                    end: end_point,
                    bytes: storage.record.bytes,
                    attachment: Some(Attachment::Storage(tensor.storage)),
                    writable: self.writable(tensor.storage),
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
                "another host's destination is WRITTEN from storage of this host"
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
        let mut cancelled = 0;
        for (&id, task) in &mut self.transfers.tasks {
            if task.cancelled || !selected(id, task) {
                continue;
            }
            task.cancelled = true;
            cancelled += 1;
            if let Some(transfer_server) = self.transfers.client {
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
        let Some(transfer_server) = self.transfers.client else {
            return Err(unavailable());
        };
        let tasks = if links.is_empty() && throttle == Throttle::Halve {
            self.transfers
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
        let Some(entry) = self.transfers.tasks.get_mut(&task) else {
            return;
        };
        // Each report states the task's bytes copied so far: its total
        // grows by what the task copied since its previous report.
        let grown = bytes.saturating_sub(entry.copied);
        entry.copied = bytes;
        let owner = entry.owner;
        if let Some(totals) = self.transfers.totals.get_mut(&entry.deployment) {
            totals[entry.priority.rank()].copied += grown;
        }
        if let Some(status) = &end
            && let Some(ended) = self.transfers.tasks.remove(&task)
        {
            match (status, self.transfers.process.pid()) {
                (TaskStatus::Lost { .. }, Some(pid)) => {
                    self.transfers
                        .lingering
                        .insert(task, (pid, ended.deployment, ended.touches));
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

    /// Whether any open explicit `Request::OpenSession` currently pins `gpu` (or an exec-restored
    /// session whose GPU set was not snapshotted is still open).
    pub(super) fn transfer_session_pins_gpu(&self, gpu: [u8; 16]) -> bool {
        self.transfers.sessions.keys().any(|session| {
            self.transfers
                .session_gpus
                .get(session)
                .is_none_or(|gpus| gpus.contains(&gpu))
        })
    }

    fn close_transfer(&mut self, session: u64) {
        self.transfers.sessions.remove(&session);
        let gpus = self.transfers.session_gpus.remove(&session);
        if let Some(transfer) = self.transfers.client {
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
                if let Some(loc) = self.store.names.find_gpu(&gpu) {
                    let overrun = self.reclaim.overrun_on(loc);
                    if overrun > 0 {
                        self.arm_transfer_context_release(loc, overrun);
                    } else {
                        self.maybe_release_idle_transfer_context(loc);
                    }
                }
            }
        }
    }

    /// A client's connection closed: the tasks it submitted are cancelled,
    /// since nobody waits for them any more.
    pub(super) fn transfer_client_gone(&mut self, id: ClientId) {
        let sessions: Vec<_> = self
            .transfers
            .sessions
            .iter()
            .filter(|(_, owner)| **owner == id)
            .map(|(&session, _)| session)
            .collect();
        for session in sessions {
            self.close_transfer(session);
        }
        let (ended, had_staging) = self.transfers.exposures.client_gone(id);
        for number in ended {
            self.deregister(number, false);
        }
        // Its staging goes once no exposure holds it.
        if had_staging && let Some(transfer_server) = self.transfers.client {
            self.connections
                .push_event(transfer_server, Event::PeerEnded { peer: id }, Vec::new());
        }
        let cancelled = self.cancel_where(|_, task| task.owner == Owner::Client(id));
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
        self.transfers.client = None;
        if !self.transfers.given.is_empty() {
            self.transfers.given.clear();
            self.transfers.given_version += 1;
        }
        self.transfers.mapped.clear();
        // No report of a release comes any more: the creating handles it held go with its
        // process, which the held responses wait for ([`Self::settle_lost_tasks`]). Wake any
        // GPU whose admissions were waiting behind physically unreleased storages.
        self.transfers.unsent.clear();
        self.transfers.releasing.clear();
        for loc in std::mem::take(&mut self.transfers.releasing_bytes).into_keys() {
            self.reclaim.note_freed_gpu(loc);
        }
        self.transfers.calibration.clear_on_disconnect();
        self.transfers.sessions.clear();
        self.transfers.session_gpus.clear();
        self.transfers.exposure_gpus.clear();
        // The process may still copy until it has exited: it is ended, and its tasks end
        // once it has, so no submitter reads a destination or reuses a source a copy of
        // theirs still touches.
        let pid = self.transfers.process.pid().unwrap_or(0);
        self.transfers.process.kill();
        for entry in self.transfers.tasks.values_mut() {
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
            .tasks
            .iter()
            .map(|(id, task)| {
                let owner = match task.owner {
                    Owner::Client(client) => format!("c{client}"),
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
            let Some(entry) = self.transfers.tasks.remove(task) else {
                continue;
            };
            self.on_transfer_lost_ended(*task, entry.owner, entry.copied, failed.clone());
        }
        let lingering: Vec<u64> = self
            .transfers
            .lingering
            .iter()
            .filter(|(_, (pid, ..))| exited(*pid))
            .map(|(&task, _)| task)
            .collect();
        for task in &lingering {
            self.transfers.lingering.remove(task);
        }
        // The creating handles an exited Transfer Server held went with its process.
        self.respond_released(|held| held.pid.is_none_or(exited));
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
        for number in self.transfers.exposures.allocation_released(&allocation) {
            self.deregister(number, false);
        }
        if !self.transfers.given.remove(&allocation) {
            return;
        }
        self.transfers.given_version += 1;
        if let Some(transfer_server) = self.transfers.client {
            self.connections.push_event(
                transfer_server,
                Event::AllocationReleased { allocation },
                Vec::new(),
            );
        }
    }

    /// The server freed the ledger's storage `storage`: returns whether the connected Transfer
    /// Server was given an allocation of it, which it may still hold, or its mappings.
    pub(super) fn mapped_freed(&mut self, storage: StorageId) -> bool {
        self.transfers.mapped.remove(&storage)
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
        if self.transfers.client.is_none() {
            return;
        }

        self.transfers.unsent.push(storage);
        if let Some(Some((prev_loc, prev_bytes))) =
            self.transfers.releasing.insert(storage, device_release)
        {
            self.transfers.dec_releasing_bytes(prev_loc, prev_bytes);
        }
        if let Some((loc, bytes)) = device_release
            && bytes > 0
        {
            *self.transfers.releasing_bytes.entry(loc).or_insert(0) =
                self.transfers.releasing_bytes_on(loc).saturating_add(bytes);
        }
        if let Some(freeing) = &mut self.transfers.freeing {
            freeing.push(storage);
        }
    }

    /// Queues the storages freed since the last events were sent to the connected Transfer
    /// Server as one [`Event::StoragesReleased`], ahead of the events that are sent now.
    pub(super) fn send_releases(&mut self) {
        let storages = std::mem::take(&mut self.transfers.unsent);
        if storages.is_empty() {
            return;
        }
        if let Some(transfer_server) = self.transfers.client {
            self.connections.push_event(
                transfer_server,
                Event::StoragesReleased { storages },
                Vec::new(),
            );
        }
    }

    /// Responds to `client`'s request `request` with `reply` once the Transfer Server has
    /// let go of `freeing`, the storages the request freed: until then their memory is still on
    /// their GPU, which the client would read as taken. The client's
    /// queue is held meanwhile, as for a device allocation; a request whose storages are all
    /// released already is responded at once.
    pub(super) fn respond_once_released(
        &mut self,
        (client, request): (ClientId, u64),
        (reply, attachments): (Response, Vec<Attachment>),
        freeing: Vec<StorageId>,
    ) {
        let storages: BTreeSet<StorageId> = freeing
            .into_iter()
            .filter(|storage| self.transfers.releasing.contains_key(storage))
            .collect();
        if let Some(entry) = self.connections.clients.get_mut(&client)
            && !entry.is_multiplexed()
        {
            entry.held = true;
        }
        self.transfers.unreleased.push(Unreleased {
            client,
            request,
            reply,
            attachments,
            storages,
            pid: self.transfers.process.pid(),
        });
        self.respond_released(|held| held.storages.is_empty());
    }

    /// The Transfer Server holds nothing of `storages` any more ([`Request::Released`]): every
    /// held response none of whose storages it still holds is sent, and its client's queue
    /// served again.
    ///
    /// [`Request::Released`]: ::storage::protocol::Request::Released
    pub(super) fn released(&mut self, storages: &[StorageId]) {
        for storage in storages {
            if let Some(Some((loc, bytes))) = self.transfers.releasing.remove(storage) {
                self.transfers.dec_releasing_bytes(loc, bytes);
                self.reclaim.note_freed_gpu(loc);
            }
        }
        for held in &mut self.transfers.unreleased {
            for storage in storages {
                held.storages.remove(storage);
            }
        }
        self.respond_released(|held| held.storages.is_empty());
    }

    /// Sends every held response `done` says may go, in the order they were held, and serves
    /// their clients' queues again.
    fn respond_released(&mut self, done: impl Fn(&Unreleased) -> bool) {
        let (ready, waiting): (Vec<Unreleased>, Vec<Unreleased>) =
            std::mem::take(&mut self.transfers.unreleased)
                .into_iter()
                .partition(|held| done(held));
        self.transfers.unreleased = waiting;

        for held in ready {
            self.respond(held.client, held.request, held.reply, &held.attachments);
            self.connections.clear_held(held.client);
            self.serve_queue(held.client);
        }
    }

    /// The Transfer Server's process ended, or ends: the fabric handles it exported import only
    /// while it holds their creating handles, so no exposure names one of them from now on and
    /// a reader READs the storage instead. Its successor creates the storage of later
    /// allocations, and exports their handles, afresh.
    pub(super) fn fabric_handles_ended(&mut self) {
        for backing in self.store.storages.values_mut() {
            backing.record.fabric = None;
        }
    }

    /// The bandwidth of copies from host storage to `gpu` the connected
    /// Transfer Server measured, in bytes per second.
    pub(super) fn host_link(&self, gpu: [u8; 16]) -> Option<u64> {
        self.transfers.calibration.host_link(gpu)
    }

    /// Whether a Transfer Server is connected and has reported at least one GPU context.
    pub(super) fn transfer_ready(&self) -> bool {
        self.transfers.client.is_some() && !self.transfers.calibration.contexts.is_empty()
    }

    /// The Transfer Server in a listing, while it is connected.
    pub(super) fn listed_transfer(&self) -> Option<TransferListing> {
        let client = self.connections.clients.get(&self.transfers.client?)?;
        let cal = &self.transfers.calibration;
        Some(TransferListing {
            pid: client.pid,
            links: cal.links.clone(),
            ends: cal.ends.clone(),
            task_ns: cal.task_ns,
            reads: cal.reads.clone(),
            platform: cal.platform.clone(),
            pools: cal.pools.clone(),
            rows: cal.rows.clone(),
            contexts: cal.contexts.clone(),
            tasks: self
                .transfers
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
