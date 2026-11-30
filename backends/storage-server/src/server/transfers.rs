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
//! S4). The update a task served then aborts, and the next Transfer Server
//! maps the allocations of new tasks again. An exposure waiting for it is
//! refused, its live exposures end with the process, and the next Transfer
//! Server's agent registers ranges afresh when a peer asks again. While none is
//! connected a submission or an exposure is refused
//! ([`ErrorKind::Unavailable`]).

use std::collections::{BTreeMap, BTreeSet};

use ::storage::protocol::{
    Allocation, ContextBytes, ErrorKind, Event, Exposed, Extent, FabricExport, Link, LinkBandwidth,
    LinkEnd, Move, Priority, Region, Registration, Response, Role, STAGING_BYTES, Sharing, Span,
    TaskListing, TaskStatus, TaskTotal, Throttle, TransferListing,
};

use super::{Attachment, Handling, Server, StorageId, invalid, stale_claim};
use crate::ClientId;
use crate::buffer_pool::Revoke;
use crate::child::Process;

/// Bytes of one of this host's allocations: the allocation, and the first byte and the end
/// of the range in it.
type Bytes = (Allocation, u64, u64);

/// Whether a range of `ranges` and a range of `others` share a byte.
fn overlap(ranges: &[Bytes], others: &[Bytes]) -> bool {
    ranges.iter().any(|(allocation, start, end)| {
        others
            .iter()
            .any(|(other, first, stop)| allocation == other && start < stop && first < end)
    })
}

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
}

/// A buffer pool transfer held while the Transfer Server starts up after server launch or exec.
pub(super) struct PendingPoolTransfer {
    pub(super) session: (String, u64),
    pub(super) number: u64,
    pub(super) local: Vec<Span>,
    pub(super) remote: super::sessions::RemoteTransfers,
}

/// The Transfer Server process, its connection and its tasks.
pub(super) struct Transfers {
    pub(super) process: Process,
    /// The connected Transfer Server's client.
    pub(super) client: Option<ClientId>,
    pub(super) tasks: BTreeMap<u64, Task>,
    next_task: u64,
    sessions: BTreeMap<u64, ClientId>,
    next_session: u64,
    /// The allocations the connected Transfer Server was given.
    given: BTreeSet<Allocation>,
    /// What it measured: every link of this host when it started, and the
    /// links from other hosts it timed since.
    links: Vec<LinkBandwidth>,
    contexts: Vec<ContextBytes>,
    /// Whether the connected Transfer Server has reported its initial [`Request::Measured`].
    measured: bool,
    /// Buffer pool transfers that arrived while the Transfer Server was still starting up after
    /// server launch or exec, dispatched once it connects or fails to start.
    pub(super) pending_pool_transfers: Vec<PendingPoolTransfer>,
    /// Peers' exposures waiting for the Transfer Server's registrations, by
    /// the number of their [`Event::Register`].
    exposures: BTreeMap<u64, Exposure>,
    next_registration: u64,
    /// Exposures registered and not ended, by that number.
    live: BTreeMap<u64, Live>,
    /// Written exposures whose places the Transfer Server copies into their ranges, by number.
    landing: BTreeMap<u64, Landing>,
    /// The peer connections whose exposures the Transfer Server placed in their staging since it
    /// connected: each one's staging is released when its connection closes.
    staged: BTreeSet<ClientId>,
    /// The exposures of a Transfer Server that lost its connection, with its process, which
    /// may hold their registrations until it exits.
    dying: BTreeMap<u64, (Live, u32)>,
    /// The tasks whose copies with another host the Transfer Server did not see end
    /// ([`TaskStatus::Lost`]), with its process and the bytes they touch: those copies may
    /// still reach the bytes until that process exits.
    lingering: BTreeMap<u64, (u32, String, Vec<Bytes>)>,
    /// The revocations of borrows whose connections closed, until nothing reads their blocks.
    revocations: Vec<Revocation>,
    /// The fabric-exportable storages the request being handled freed ([`Event::StorageReleased`]),
    /// whose creating handles the Transfer Server still holds: the request's response waits
    /// for their release ([`Server::respond_once_released`]). `None` while no request is
    /// handled, when a storage freed (a closed connection's, say) has no response to hold.
    pub(super) freeing: Option<Vec<StorageId>>,
    /// The fabric-exportable storages the server freed and has not named to the Transfer
    /// Server yet ([`Server::send_releases`]).
    unsent: Vec<StorageId>,
    /// The fabric-exportable storages the server freed whose creating handles the connected
    /// Transfer Server has not reported released yet ([`Request::Released`]).
    ///
    /// [`Request::Released`]: ::storage::protocol::Request::Released
    releasing: BTreeSet<StorageId>,
    /// The responses that wait for the Transfer Server to release the creating handles of the
    /// storages their requests freed.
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
    /// The bytes the exposures of the peer connection `peer` take of its staging: those the
    /// Transfer Server places, those live and those it lands.
    fn staged_bytes(&self, peer: ClientId) -> u64 {
        let length =
            |ranges: &[Bytes]| -> u64 { ranges.iter().map(|(_, start, end)| end - start).sum() };
        let placing = self
            .exposures
            .values()
            .filter(|exposure| exposure.client == peer)
            .map(|exposure| length(&exposure.ranges));
        let live = self
            .live
            .values()
            .filter(|live| live.peer == peer)
            .map(|live| length(&live.ranges));
        let landing = self
            .landing
            .values()
            .filter(|landing| landing.client == peer)
            .map(|landing| length(&landing.live.ranges));
        placing.chain(live).chain(landing).sum()
    }

    pub(super) fn new(process: Process) -> Self {
        Self {
            process,
            client: None,
            tasks: BTreeMap::new(),
            next_task: 1,
            sessions: BTreeMap::new(),
            next_session: 1,
            given: BTreeSet::new(),
            links: Vec::new(),
            contexts: Vec::new(),
            measured: false,
            pending_pool_transfers: Vec::new(),
            exposures: BTreeMap::new(),
            next_registration: 1,
            live: BTreeMap::new(),
            landing: BTreeMap::new(),
            staged: BTreeSet::new(),
            dying: BTreeMap::new(),
            lingering: BTreeMap::new(),
            revocations: Vec::new(),
            freeing: None,
            unsent: Vec::new(),
            releasing: BTreeSet::new(),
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
            || (self.client.is_some() && !self.measured && self.process.child().is_some())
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

    /// Every deployment's totals, as an exec of the process passes them over.
    pub(super) fn task_totals(&self) -> Vec<(String, Vec<TaskTotal>)> {
        self.totals
            .keys()
            .map(|deployment| (deployment.clone(), self.totals(deployment)))
            .collect()
    }

    /// Takes over the totals a predecessor passed on.
    pub(super) fn resume_totals(&mut self, handoff: Vec<(String, Vec<TaskTotal>)>) {
        for (deployment, totals) in handoff {
            let entry = self.totals.entry(deployment).or_default();
            for total in totals {
                entry[total.priority.rank()] = Total {
                    bytes: total.bytes,
                    copied: total.copied,
                };
            }
        }
    }

    /// Records task `task` and counts its bytes in its deployment's total.
    fn insert(&mut self, task: u64, entry: Task) {
        self.totals.entry(entry.deployment.clone()).or_default()[entry.priority.rank()].bytes +=
            entry.bytes;
        self.tasks.insert(task, entry);
    }

    /// Whether a revocation of `deployment` holds a byte of `ranges`: a new reader of the
    /// lent blocks is refused while their borrow is revoked.
    fn revoking(&self, deployment: &str, ranges: &[Bytes]) -> bool {
        self.revocations
            .iter()
            .any(|revocation| revocation.deployment == deployment && revocation.reaches(ranges))
    }
}

/// A peer's exposure the server responds to once its Transfer Server reported
/// the registrations: the peer's client and request, its deployment, the bytes of each range,
/// and each range's fabric export, when its allocation's creator recorded a fabric handle.
struct Exposure {
    client: ClientId,
    request: u64,
    deployment: String,
    ranges: Vec<Bytes>,
    fabric: Vec<Option<FabricExport>>,
    write: bool,
}

/// An exposure registered and not ended: its reader, its deployment, the bytes of its ranges,
/// whether it handed a fabric handle out, which its reader copies over the NVLink fabric with
/// its own copy engines, and whether its peer writes its places.
struct Live {
    peer: ClientId,
    deployment: String,
    ranges: Vec<Bytes>,
    fabric: bool,
    write: bool,
}

/// A written exposure its peer ended with its places' copy into its ranges, until the Transfer
/// Server reports the copy: the peer's request, responded then, and what a revocation waits for.
struct Landing {
    client: ClientId,
    request: Option<u64>,
    live: Live,
}

/// A peer's exposure, checked and resolved ([`Server::expose`]), which the Transfer Server
/// registers ([`Server::begin_exposure`]).
pub(super) struct Exposing {
    deployment: String,
    /// The ranges, as the Transfer Server registers them, and as their bytes.
    ranges: Vec<Exposed>,
    bytes: Vec<Bytes>,
    fabric: Vec<Option<FabricExport>>,
    transport: evoserve::kv::Transport,
    write: bool,
}

/// The revocation of a borrow whose connection closed ([`Server::revoke`]): what the pool
/// asked, the bytes of the borrowed blocks on this host, and what may still read them.
struct Revocation {
    deployment: String,
    asked: Revoke,
    /// The borrowed blocks' bytes on this host.
    bytes: Vec<Bytes>,
    /// Whether the server knows no place of the borrowed blocks, which makes every reader of
    /// the deployment's storage one that may read them.
    unplaced: bool,
    /// The exposures that may still read the blocks, until each one's deregistration is
    /// reported or its reader ended it.
    exposures: BTreeMap<u64, Awaited>,
    /// The Transfer Server's tasks that may still copy the blocks, until each one's end is
    /// reported or its process exited.
    tasks: BTreeSet<u64>,
}

impl Revocation {
    /// Whether the revoked blocks share a byte of `ranges`.
    fn reaches(&self, ranges: &[Bytes]) -> bool {
        self.unplaced || overlap(&self.bytes, ranges)
    }

    /// Whether nothing may read the revoked blocks any more.
    fn done(&self) -> bool {
        self.exposures.is_empty() && self.tasks.is_empty()
    }
}

/// An exposure a revocation waits for: its reader, whether it handed a fabric handle out, and,
/// once the Transfer Server that registered it lost its connection, that process.
struct Awaited {
    peer: ClientId,
    fabric: bool,
    process: Option<u32>,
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
            let pid = self.clients.get(&id).map_or(0, |client| client.pid);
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
                let task =
                    self.submit_for(owner, &deployment, spans, *priority, Some(*update), None)?;
                Ok(Handling::Response(Response::Submitted { task }, Vec::new()))
            }
            Request::OpenSession { gpus } => {
                if self.transfers.awaiting_measurement() {
                    return Ok(Handling::Wait);
                }
                let transfer = self.transfers.client.ok_or_else(unavailable)?;
                if gpus.iter().any(|gpu| {
                    !self
                        .transfers
                        .contexts
                        .iter()
                        .any(|context| context.gpu == *gpu)
                }) {
                    return Err(invalid("a transfer session requires local GPUs"));
                }
                let session = self.transfers.next_session;
                self.transfers.next_session += 1;
                self.transfers.sessions.insert(session, id);
                self.events.push((
                    transfer,
                    Event::Session {
                        session,
                        gpus: gpus.clone(),
                    },
                    Vec::new(),
                ));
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
            Request::Measured { links, contexts } => {
                self.transfers.measured = true;
                // A later report adds links from other hosts as copies
                // timed them; the latest measurement of a link stands.
                let known = &mut self.transfers.links;
                for measured in links {
                    match known.iter_mut().find(|entry| entry.link == measured.link) {
                        Some(entry) => entry.clone_from(measured),
                        None => known.push(measured.clone()),
                    }
                }
                // A Transfer Server that runs by no calibration measured its contexts when it
                // started: every later one is given them, so none measures again.
                self.transfers.process.contexts_measured(contexts);
                let known = &mut self.transfers.contexts;
                for context in contexts {
                    tracing::info!(
                        gpu = %platform::DeviceUuid(context.gpu),
                        bytes = context.bytes,
                        "the Transfer Server's CUDA context"
                    );
                    match known.iter_mut().find(|entry| entry.gpu == context.gpu) {
                        Some(entry) => *entry = *context,
                        None => known.push(*context),
                    }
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
    /// whose borrow is being revoked. The ranges of the peer connection `peer`'s exposures, live
    /// and these, take at most [`STAGING_BYTES`] of its staging here unless it has none live.
    /// The Transfer Server is given each allocation it does not hold yet. The request then
    /// waits for the places ([`Server::begin_exposure`]).
    pub(super) fn expose(
        &mut self,
        peer: ClientId,
        deployment: &str,
        ranges: &[Extent],
        transport: evoserve::kv::Transport,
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
                Allocation::Storage { storage } => self.storages.get(storage).and_then(|entry| {
                    entry.record.fabric.map(|handle| FabricExport {
                        handle,
                        bytes: entry.record.bytes,
                        offset: first,
                    })
                }),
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
        if self.transfers.revoking(deployment, &bytes) {
            return Err(invalid(
                "an exposed range holds blocks of a lend whose borrow is being revoked",
            ));
        }
        let staged = self.transfers.staged_bytes(peer);
        let asked: u64 = ranges.iter().map(|range| range.bytes).sum();
        if staged > 0 && staged.saturating_add(asked) > STAGING_BYTES {
            return Err(invalid(&format!(
                "the peer's live exposures take {staged} bytes of its staging, and {asked} more \
                 would pass its {STAGING_BYTES}"
            )));
        }
        for (allocation, mapping) in needed {
            self.give(transfer_server, allocation, &mapping);
        }
        Ok(Handling::Exposing(Exposing {
            deployment: deployment.to_owned(),
            ranges: exposed,
            bytes,
            fabric,
            transport,
            write,
        }))
    }

    /// Have the Transfer Server register an exposure's ranges with its agent of its transport,
    /// and hold the connection of `client`, the peer, until it reports them and `request` gets
    /// its response: requests get their responses in order.
    pub(super) fn begin_exposure(&mut self, client: ClientId, request: u64, exposing: Exposing) {
        let Some(transfer_server) = self.transfers.client else {
            self.respond(client, request, error_reply(unavailable()), &[]);
            return;
        };
        if let Some(entry) = self.clients.get_mut(&client) {
            entry.held = true;
        }
        let number = self.transfers.next_registration;
        self.transfers.next_registration += 1;
        self.transfers.staged.insert(client);
        let Exposing {
            deployment,
            ranges,
            bytes,
            fabric,
            transport,
            write,
        } = exposing;
        tracing::debug!(
            exposure = number,
            ranges = ranges.len(),
            write,
            "registering ranges for another host"
        );
        self.events.push((
            transfer_server,
            Event::Register {
                request: number,
                peer: client,
                ranges,
                transport,
                write,
            },
            Vec::new(),
        ));
        self.transfers.exposures.insert(
            number,
            Exposure {
                client,
                request,
                deployment,
                ranges: bytes,
                fabric,
                write,
            },
        );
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
        let revoked = self
            .transfers
            .revocations
            .iter()
            .any(|revocation| revocation.exposures.contains_key(&number));
        let Some(exposure) = self.transfers.exposures.remove(&number) else {
            // The peer disconnected meanwhile: nobody reads what was registered for it.
            if failure.is_none() {
                self.deregister(number, false);
            } else {
                self.exposure_ended(number, None);
            }
            return;
        };
        let reply = match failure {
            Some(message) => {
                // Nothing of it was registered: no revocation waits for it.
                self.exposure_ended(number, None);
                error_reply((ErrorKind::Resource, message.to_owned()))
            }
            None if revoked => {
                self.deregister(number, false);
                error_reply((
                    ErrorKind::Invalid,
                    "an exposed range holds blocks of a lend whose borrow is being revoked".into(),
                ))
            }
            None => {
                // Each range's registration is the range alone, from its first byte.
                let regions = (ranges.len() == exposure.ranges.len()
                    && ranges
                        .iter()
                        .zip(&exposure.ranges)
                        .all(|(range, (_, start, end))| range.bytes == end - start))
                .then(|| {
                    ranges
                        .iter()
                        .zip(&exposure.fabric)
                        .map(|(range, fabric)| Registration {
                            fabric: *fabric,
                            ..range.clone()
                        })
                        .collect::<Vec<_>>()
                });
                match regions {
                    Some(regions) => {
                        self.transfers.live.insert(
                            number,
                            Live {
                                peer: exposure.client,
                                deployment: exposure.deployment.clone(),
                                ranges: exposure.ranges.clone(),
                                fabric: exposure.fabric.iter().any(Option::is_some),
                                write: exposure.write,
                            },
                        );
                        Response::Exposed {
                            exposure: number,
                            metadata: metadata.to_vec(),
                            regions,
                        }
                    }
                    None => {
                        self.deregister(number, false);
                        error_reply((
                            ErrorKind::Resource,
                            "the Transfer Server reported other ranges than the exposure's".into(),
                        ))
                    }
                }
            }
        };
        self.release_exposure(exposure.client, exposure.request, reply);
    }

    /// A peer's [`Request::Unexpose`](::storage::protocol::Request::Unexpose):
    /// its exposure `exposure` ends, unless it holds no such exposure. A written exposure the
    /// peer ends with `land` is landed: the Transfer Server copies its places into its ranges,
    /// and the request is responded once it reports the copy ([`Self::deregistered`]); a
    /// revocation waits for that copy. Otherwise its operations ended: a revocation that waits
    /// for the exposure waits no more.
    pub(super) fn unexpose(&mut self, peer: ClientId, exposure: u64, land: bool) -> Handling {
        if self
            .transfers
            .live
            .get(&exposure)
            .is_some_and(|live| live.peer == peer)
            && let Some(live) = self.transfers.live.remove(&exposure)
        {
            if land && live.write {
                self.deregister(exposure, true);
                self.transfers.landing.insert(
                    exposure,
                    Landing {
                        client: peer,
                        request: None,
                        live,
                    },
                );
                return Handling::Landing(exposure);
            }
            self.deregister(exposure, false);
        }
        if self
            .transfers
            .dying
            .get(&exposure)
            .is_some_and(|(live, _)| live.peer == peer)
        {
            self.transfers.dying.remove(&exposure);
        }
        self.exposure_ended(exposure, Some(peer));
        self.settle_revocations();
        Handling::Response(Response::Unexposed, Vec::new())
    }

    /// Have the Transfer Server let the places of exposure `number` go, after copying them into
    /// its ranges when `land`, which it reports ([`Self::deregistered`]).
    fn deregister(&mut self, number: u64, land: bool) {
        if let Some(transfer_server) = self.transfers.client {
            self.events.push((
                transfer_server,
                Event::Deregister {
                    request: number,
                    land,
                },
                Vec::new(),
            ));
        }
    }

    /// The peer's request that ends exposure `number` with its landing ([`Self::unexpose`]),
    /// `request` of `client`, waits for the Transfer Server's copy, holding its connection.
    pub(super) fn begin_landing(&mut self, client: ClientId, request: u64, number: u64) {
        match self.transfers.landing.get_mut(&number) {
            Some(landing) => {
                landing.request = Some(request);
                if let Some(entry) = self.clients.get_mut(&client) {
                    entry.held = true;
                }
            }
            // The Transfer Server ended before the copy: nothing was landed.
            None => self.respond(
                client,
                request,
                error_reply((
                    ErrorKind::Unavailable,
                    "the Transfer Server ended before it landed the exposure".into(),
                )),
                &[],
            ),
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
        if let Some(landing) = self.transfers.landing.remove(&number)
            && let Some(request) = landing.request
        {
            let reply = match failure {
                None => Response::Unexposed,
                Some(message) => error_reply((ErrorKind::Resource, message.to_owned())),
            };
            self.release_exposure(landing.client, request, reply);
        }
        self.exposure_ended(number, None);
        self.settle_revocations();
    }

    /// Exposure `number` can no longer be read: its registrations are undone (`reader` `None`),
    /// which ends it for every revocation unless it handed a fabric handle out, or its reader
    /// `reader` ended it, which ends it for every revocation.
    fn exposure_ended(&mut self, number: u64, reader: Option<ClientId>) {
        // A landing's copy ends it, whatever its reader says.
        if reader.is_some() && self.transfers.landing.contains_key(&number) {
            return;
        }
        for revocation in &mut self.transfers.revocations {
            let ended = revocation
                .exposures
                .get(&number)
                .is_some_and(|awaited| match reader {
                    Some(peer) => awaited.peer == peer,
                    None => !awaited.fabric,
                });
            if ended {
                revocation.exposures.remove(&number);
            }
        }
    }

    /// Respond to a peer's exposure with `reply` and serve its connection on.
    fn release_exposure(&mut self, client: ClientId, request: u64, reply: Response) {
        self.respond(client, request, reply, &[]);
        if let Some(entry) = self.clients.get_mut(&client) {
            entry.held = false;
        }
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
            let reached = |of: &str, ranges: &[Bytes]| {
                of == deployment && (unplaced || overlap(&bytes, ranges))
            };
            let mut exposures = BTreeMap::new();
            let mut tasks = BTreeSet::new();
            let live: Vec<u64> = self
                .transfers
                .live
                .iter()
                .filter(|(_, live)| reached(&live.deployment, &live.ranges))
                .map(|(&number, _)| number)
                .collect();
            for (&number, exposure) in &self.transfers.exposures {
                if reached(&exposure.deployment, &exposure.ranges) {
                    let fabric = exposure.fabric.iter().any(Option::is_some);
                    let awaited = Awaited {
                        peer: exposure.client,
                        fabric,
                        process: None,
                    };
                    exposures.insert(number, awaited);
                }
            }
            for (&number, (live, pid)) in &self.transfers.dying {
                if reached(&live.deployment, &live.ranges) {
                    let awaited = Awaited {
                        peer: live.peer,
                        fabric: live.fabric,
                        process: Some(*pid),
                    };
                    exposures.insert(number, awaited);
                }
            }
            // A landing writes its ranges until the Transfer Server reports its copy.
            for (&number, landing) in &self.transfers.landing {
                if reached(&landing.live.deployment, &landing.live.ranges) {
                    let awaited = Awaited {
                        peer: landing.client,
                        fabric: landing.live.fabric,
                        process: None,
                    };
                    exposures.insert(number, awaited);
                }
            }
            for (&number, task) in &self.transfers.tasks {
                if reached(&task.deployment, &task.touches) {
                    tasks.insert(number);
                }
            }
            for (&number, (_, of, touches)) in &self.transfers.lingering {
                if reached(of, touches) {
                    tasks.insert(number);
                }
            }
            for number in live {
                if let Some(live) = self.transfers.live.remove(&number) {
                    self.deregister(number, false);
                    let awaited = Awaited {
                        peer: live.peer,
                        fabric: live.fabric,
                        process: None,
                    };
                    exposures.insert(number, awaited);
                }
            }
            self.cancel_where(|number, _| tasks.contains(&number));
            let (session, owner) = revoke.lend();
            tracing::info!(
                deployment,
                session,
                owner = owner.0,
                exposures = exposures.len(),
                tasks = tasks.len(),
                "a borrow's connection closed: revoking what may still read its blocks"
            );
            self.transfers.revocations.push(Revocation {
                deployment,
                asked: revoke,
                bytes,
                unplaced,
                exposures,
                tasks,
            });
        }
        self.settle_revocations();
    }

    /// Answers the pool for every revocation that nothing waits on any more: no exposure or
    /// task can read its blocks, and the pool releases them.
    fn settle_revocations(&mut self) {
        let (done, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut self.transfers.revocations)
            .into_iter()
            .partition(Revocation::done);
        self.transfers.revocations = waiting;
        for revocation in done {
            let (session, owner) = revocation.asked.lend();
            tracing::info!(
                deployment = revocation.deployment,
                session,
                owner = owner.0,
                "a borrow's blocks are read no more: its lend's blocks are released"
            );
            self.sessions
                .revoked(&revocation.deployment, revocation.asked);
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

    /// Check and forward a transfer of `owner`'s; returns its task.
    /// `target`, for a derivation: the storage it fills, which no tensor lies in yet, as the
    /// region the spans' destinations name (each the derived key at its location), and its size;
    /// a span with any other destination is refused.
    pub(super) fn submit_for(
        &mut self,
        owner: Owner,
        deployment: &str,
        spans: &[Span],
        priority: Priority,
        update: Option<u64>,
        target: Option<(&Region, StorageId)>,
    ) -> Result<u64, (ErrorKind, String)> {
        let Some(transfer_server) = self.transfers.client else {
            return Err(unavailable());
        };
        if spans.is_empty() {
            return Err(invalid("a transfer copies at least one span"));
        }

        // Every span is checked before anything is given or forwarded, so
        // a refused task copies nothing.
        let mut moves = Vec::with_capacity(spans.len());
        let mut touches = Vec::new();
        let mut needed: BTreeMap<Allocation, Mapping> = BTreeMap::new();
        let mut bytes = 0_u64;
        for span in spans {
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
            let (destination, base, limit) = match target {
                Some((region, storage)) => {
                    if &span.destination != region {
                        return Err(invalid(
                            "a derivation's span writes its derived tensor alone",
                        ));
                    }
                    self.derived_target(storage)?
                }
                None => self.resolve(deployment, &span.destination, true)?,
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
            let (source, source_offset) = match &span.source {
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
                    (source, span.source_offset)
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
                    need(&mut needed, source);
                    (allocation, offset)
                }
            };
            bytes = span
                .bytes
                .checked_mul(span.rows)
                .and_then(|copied| bytes.checked_add(copied))
                .ok_or_else(|| invalid("the spans' bytes overflow"))?;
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
        if self.transfers.revoking(deployment, &touches) {
            return Err(invalid(
                "a span copies blocks of a lend whose borrow is being revoked",
            ));
        }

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
        };
        Ok(self.forward_task(transfer_server, task, moves))
    }

    /// The storage a derivation fills, mapped writable for its copies: all of it, from its
    /// first byte.
    fn derived_target(
        &self,
        storage: StorageId,
    ) -> Result<(Mapping, u64, u64), (ErrorKind, String)> {
        let backing = self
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
        let (Some(from), Some(to)) = (self.storages.get(&source), self.storages.get(&target))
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
        };
        self.forward_task(transfer_server, task, moves);
        Ok(())
    }

    /// Numbers `task`, keeps it, and hands its moves to the Transfer Server, whose client is
    /// `transfer_server`, once the request being handled gets its response. Returns its number.
    fn forward_task(&mut self, transfer_server: ClientId, task: Task, moves: Vec<Move>) -> u64 {
        let number = self.transfers.next_task;
        self.transfers.next_task += 1;
        let priority = task.priority;
        tracing::info!(
            task = number,
            spans = moves.len(),
            bytes = task.bytes,
            ?priority,
            "forwarding a transfer task"
        );
        self.transfers.insert(number, task);
        self.events.push((
            transfer_server,
            Event::Task {
                task: number,
                priority,
                moves,
            },
            Vec::new(),
        ));
        number
    }

    /// Give the Transfer Server `allocation` with its descriptor, unless it
    /// has it already.
    fn give(&mut self, transfer_server: ClientId, allocation: Allocation, mapping: &Mapping) {
        if !self.transfers.given.insert(allocation.clone()) {
            return;
        }
        let Some(attachment) = mapping.attachment else {
            return;
        };
        self.events.push((
            transfer_server,
            Event::Allocation {
                allocation,
                end: mapping.end.clone(),
                bytes: mapping.bytes,
                writable: mapping.writable,
            },
            vec![attachment],
        ));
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
                self.events
                    .push((transfer_server, Event::Cancel { task: id }, Vec::new()));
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
        self.events.push((
            transfer_server,
            Event::Throttle {
                links: links.to_vec(),
                throttle,
                tasks,
            },
            Vec::new(),
        ));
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
        for revocation in &mut self.transfers.revocations {
            revocation.tasks.remove(&task);
        }
        self.settle_revocations();
    }

    fn close_transfer(&mut self, session: u64) {
        self.transfers.sessions.remove(&session);
        if let Some(transfer) = self.transfers.client {
            self.events.push((
                transfer,
                Event::Session {
                    session,
                    gpus: Vec::new(),
                },
                Vec::new(),
            ));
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
        // A peer that left waits for no exposure, and reads none any more:
        // the registrations its exposures held go. A revocation that waits for one waits for
        // its deregistration still, since the peer's host may read it until then.
        self.transfers
            .exposures
            .retain(|_, exposure| exposure.client != id);
        let ended: Vec<u64> = self
            .transfers
            .live
            .iter()
            .filter(|(_, live)| live.peer == id)
            .map(|(number, _)| *number)
            .collect();
        for number in ended {
            self.transfers.live.remove(&number);
            self.deregister(number, false);
        }
        // A landing it asked for goes on, and its response with the connection.
        for landing in self.transfers.landing.values_mut() {
            if landing.client == id {
                landing.request = None;
            }
        }
        // Its staging goes once no exposure holds it.
        if self.transfers.staged.remove(&id)
            && let Some(transfer_server) = self.transfers.client
        {
            self.events
                .push((transfer_server, Event::PeerEnded { peer: id }, Vec::new()));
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
        self.transfers.given.clear();
        // No report of a release comes any more: the creating handles it held go with its
        // process, which the held responses wait for ([`Self::settle_lost_tasks`]).
        self.transfers.unsent.clear();
        self.transfers.releasing.clear();
        self.transfers.links.clear();
        self.transfers.contexts.clear();
        self.transfers.measured = false;
        self.transfers.sessions.clear();
        // The process may still copy until it has exited: it is ended, and its tasks end
        // once it has, so no submitter reads a destination or reuses a source a copy of
        // theirs still touches.
        let pid = self.transfers.process.pid().unwrap_or(0);
        self.transfers.process.kill();
        for entry in self.transfers.tasks.values_mut() {
            entry.lost = Some(pid);
        }
        self.fabric_handles_ended();
        // Its agent ends with it: the exposures it held end once it exited, the regions it
        // was registering are refused, and the next one registers them when a peer asks
        // again. A revocation that waits for one of them waits for that exit.
        for (number, live) in std::mem::take(&mut self.transfers.live) {
            self.transfers.dying.insert(number, (live, pid));
        }
        // A landing under way may write its ranges until the process exited, and is no more.
        for (number, landing) in std::mem::take(&mut self.transfers.landing) {
            if let Some(request) = landing.request {
                let reply = error_reply((
                    ErrorKind::Unavailable,
                    "the Transfer Server ended before it landed the exposure".into(),
                ));
                self.release_exposure(landing.client, request, reply);
            }
            self.transfers.dying.insert(number, (landing.live, pid));
        }
        self.transfers.staged.clear();
        for revocation in &mut self.transfers.revocations {
            for awaited in revocation.exposures.values_mut() {
                awaited.process.get_or_insert(pid);
            }
        }
        for (_, exposure) in std::mem::take(&mut self.transfers.exposures) {
            let reply = error_reply((
                ErrorKind::Unavailable,
                "the Transfer Server ended before it registered the ranges".into(),
            ));
            self.release_exposure(exposure.client, exposure.request, reply);
        }
    }

    /// The tasks as the server's trace states them ([`super::trace`]): each one's owner (a
    /// client, or the server's own buffer pool task or weight move), its priority as the model
    /// orders them (a larger one first), whether it is cancelled, and whether its Transfer
    /// Server lost its connection.
    #[cfg(feature = "verification")]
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
        self.transfers.dying.retain(|_, (_, pid)| !exited(*pid));
        // The creating handles an exited Transfer Server held went with its process.
        self.respond_released(|held| held.pid.is_none_or(exited));
        let mut changed = !ended.is_empty() || !lingering.is_empty();
        for revocation in &mut self.transfers.revocations {
            for task in ended.iter().chain(&lingering) {
                revocation.tasks.remove(task);
            }
            let before = revocation.exposures.len();
            revocation
                .exposures
                .retain(|_, awaited| awaited.fabric || !awaited.process.is_some_and(exited));
            changed |= revocation.exposures.len() != before;
        }
        if changed {
            self.settle_revocations();
        }
    }

    /// The server released `allocation`: the Transfer Server, if it was given it, unmaps it
    /// once no task copies it, and the exposures of it end at once.
    pub(super) fn allocation_released(&mut self, allocation: Allocation) {
        let exposed: Vec<u64> = self
            .transfers
            .live
            .iter()
            .filter(|(_, live)| live.ranges.iter().any(|(of, ..)| *of == allocation))
            .map(|(&number, _)| number)
            .collect();
        for number in exposed {
            self.transfers.live.remove(&number);
            self.deregister(number, false);
        }
        if !self.transfers.given.remove(&allocation) {
            return;
        }
        if let Some(transfer_server) = self.transfers.client {
            self.events.push((
                transfer_server,
                Event::AllocationReleased { allocation },
                Vec::new(),
            ));
        }
    }

    /// The server freed, or never retained, the ledger's storage `storage`, which the connected
    /// Transfer Server created with a fabric handle: it releases the creating handle, after
    /// which the fabric handle imports no more. An exposure that handed the handle out ended
    /// with the storage's release, and a reader's import holds a reference of its own.
    ///
    /// The storage's device memory stays with that creating handle until the Transfer Server
    /// releases it, so the request being handled, if any, is responded only once it reports the
    /// release ([`Self::respond_once_released`]): a worker whose give-back is responded finds
    /// the memory free on its GPU. The storages freed until the server next sends its events
    /// go in one event ([`Self::send_releases`]): a sleeping engine frees tens of thousands at
    /// once, and an event of each took the Transfer Server seconds to take. A Transfer Server of
    /// a version before 43 is sent an event of each, reports nothing, and nothing waits for it.
    pub(super) fn storage_released(&mut self, storage: u64) {
        let Some(transfer_server) = self.transfers.client else {
            return;
        };
        let reports = self
            .clients
            .get(&transfer_server)
            .is_some_and(|client| client.version >= 43);
        if !reports {
            self.events.push((
                transfer_server,
                Event::StorageReleased { storage },
                Vec::new(),
            ));
            return;
        }

        self.transfers.unsent.push(storage);
        self.transfers.releasing.insert(storage);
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
            self.events.push((
                transfer_server,
                Event::StoragesReleased { storages },
                Vec::new(),
            ));
        }
    }

    /// Responds to `client`'s request `request` with `reply` once the Transfer Server has
    /// released the creating handles of `freeing`, the storages the request freed: until then
    /// their memory is still on their GPU, which the client would read as taken. The client's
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
            .filter(|storage| self.transfers.releasing.contains(storage))
            .collect();
        if let Some(entry) = self.clients.get_mut(&client) {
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

    /// The Transfer Server released the creating handles of `storages` ([`Request::Released`]):
    /// every held response none of whose storages it still holds is sent, and its client's
    /// queue served again.
    ///
    /// [`Request::Released`]: ::storage::protocol::Request::Released
    pub(super) fn released(&mut self, storages: &[StorageId]) {
        for storage in storages {
            self.transfers.releasing.remove(storage);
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
            if let Some(entry) = self.clients.get_mut(&held.client) {
                entry.held = false;
            }
            self.serve_queue(held.client);
        }
    }

    /// The Transfer Server's process ended, or ends: the fabric handles it exported import only
    /// while it holds their creating handles, so no exposure names one of them from now on and
    /// a reader READs the storage instead. Its successor creates the storage of later
    /// allocations, and exports their handles, afresh.
    pub(super) fn fabric_handles_ended(&mut self) {
        for backing in self.storages.values_mut() {
            backing.record.fabric = None;
        }
    }

    /// The device storage the connected Transfer Server's CUDA context takes
    /// on each GPU while it holds one, as it measured it; it reserves the
    /// context itself while it holds it.
    pub(super) fn transfer_contexts(&self) -> Vec<([u8; 16], u64)> {
        self.transfers
            .contexts
            .iter()
            .map(|context| (context.gpu, context.bytes))
            .collect()
    }

    /// The bytes the Transfer Server's CUDA context holds on `gpu`, or `0` if none is recorded.
    pub(super) fn transfer_context_bytes(&self, gpu: [u8; 16]) -> u64 {
        self.transfers
            .contexts
            .iter()
            .find(|context| context.gpu == gpu)
            .map_or(0, |context| context.bytes)
    }

    /// The bandwidth of copies from host storage to `gpu` the connected
    /// Transfer Server measured, in bytes per second.
    pub(super) fn host_link(&self, gpu: [u8; 16]) -> Option<u64> {
        let link = Link {
            source: LinkEnd::Host,
            destination: LinkEnd::Device { gpu },
        };
        self.transfers
            .links
            .iter()
            .find(|measured| measured.link == link)
            .map(|measured| measured.bytes_per_second)
    }

    /// The Transfer Server in a listing, while it is connected.
    pub(super) fn listed_transfer(&self) -> Option<TransferListing> {
        let client = self.clients.get(&self.transfers.client?)?;
        Some(TransferListing {
            pid: client.pid,
            links: self.transfers.links.clone(),
            contexts: self.transfers.contexts.clone(),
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
    transport: evoserve::kv::Transport,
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
