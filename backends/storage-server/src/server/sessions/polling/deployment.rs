//! Per-deployment buffer pool state, turn execution, trace watch, and queue-pair management
//! owned by the polling thread ([`super::Pools`]).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use hlse_core::Machine;
use hlse_core::machine::Backend;
use serde::{Deserialize, Serialize};
use storage::protocol::{BufferPoolListing, ErrorKind, Key, Lent, RetainedWeights, Segment};
use storage::queue::Lane;
use storage::runtime::{
    Cause, Completion, Context, GroupId, Lender, Open, Opened, OwnerId, Registers, Request,
    RequestId, VERSIONS,
};
use storage::{Interest, QueueDescriptors, QueuePair, Signals};

use super::super::{PoolTask, Session};
use crate::buffer_pool::log::{self, Log};
use crate::buffer_pool::outstanding::{Awaited, Outstanding, ReplyKind, ReplyOutcome};
use crate::buffer_pool::trace::{Input, Trace};
use crate::buffer_pool::{
    BufferPool, ClientId, ImportWork, Input as PoolInput, LentBlocks, NamedPage, Output, QueueId,
    Reserved, Revoke, SpanEvent, Validity,
};
use crate::server::holders::Holders;

/// The bytes of each ring of a queue pair. The largest record a ring takes
/// is a little less; a scheduler keeps room for everything outstanding.
///
/// Sized at 64 MiB (demand-paged `memfd`, so untouched pages consume no physical
/// RAM) so a warm multi-GPU KV cache `Completion::Listing` (hundreds of thousands
/// of cached blocks) fits in one completion record across engine hot updates.
const RING_BYTES: usize = 64 << 20;

/// A typed notice sent from the buffer pool's thread or a remote helper thread to the main loop.
pub(in crate::server::sessions) enum Notice {
    StartTask {
        session: Session,
        task: PoolTask,
        copies: Vec<Copy>,
    },
    StartImport {
        session: Session,
        task: PoolTask,
        work: ImportWork,
    },
    StopTask {
        deployment: String,
        task: PoolTask,
    },
    TaskEnded {
        number: u64,
        ok: bool,
    },
    PagesMoved {
        number: u64,
        parts: Vec<(Vec<usize>, Vec<bool>)>,
    },
    Borrowed {
        number: u64,
        endpoint: String,
        /// The address the helper's connection to `endpoint` left this host from.
        left: Option<std::net::IpAddr>,
        work: ImportWork,
        lent: Result<Lent, String>,
    },
    /// The helper of the import `number` returned its lend of another host, which that host
    /// acknowledged (`returned`), or could not: the borrow's connection failed meanwhile, so
    /// that host may have revoked the borrow and given the lent blocks again before the import
    /// read them.
    Returned {
        number: u64,
        returned: bool,
    },
    /// The host region `region` of `deployment`'s pool, asked to retire while blocks of it were
    /// held, is retired: nothing holds a unit of it any more ([`Pools::retire_region`]).
    HostRegionRetired {
        deployment: String,
        region: String,
    },
    /// The tail is free. The server must recheck the current ledger for surviving holders.
    TailFreed {
        deployment: String,
    },
    /// The helper thread asking another host's Storage Server for its retained weights and
    /// weights manifests ([`storage::protocol::Request::PeerWeights`]) finished.
    PeerWeights {
        client: crate::ClientId,
        request: u64,
        result: Result<RetainedWeights, (ErrorKind, String)>,
    },
    /// The buffer pool lifted an active-writer peer cap for open session `client` of `deployment`.
    RegionCapLifted {
        deployment: String,
        client: ClientId,
    },
    /// Receiver-side prompt from the buffer pool to open a single-borrow cross-host follow stream
    /// to `lender` for follow task `task` of `deployment`.
    FollowRemote {
        deployment: String,
        task: PoolTask,
        lender: Lender,
    },
    /// Receiver-side prompt from the buffer pool to stop and return the cross-host follow stream
    /// for `task` of `deployment`.
    StopFollowRemote {
        deployment: String,
        task: PoolTask,
    },
    /// Lender-side streaming update pushing newly committed blocks to peer `peer`.
    FollowBatch {
        deployment: String,
        peer: u64,
        session: ClientId,
        owner: OwnerId,
        blocks: Vec<(u8, u32, Vec<NamedPage>)>,
    },
    /// Lender-side streaming end notification telling peer `peer` no further blocks will commit.
    FollowEnded {
        deployment: String,
        peer: u64,
        session: ClientId,
        owner: OwnerId,
    },
    /// Receiver-side helper opened the single-borrow follow stream at `endpoint` and received the
    /// lender's layout and any already-committed blocks.
    FollowRemoteStarted {
        deployment: String,
        task: PoolTask,
        endpoint: String,
        /// The address the helper's connection to `endpoint` left this host from.
        left: Option<std::net::IpAddr>,
        lent: Result<Lent, String>,
    },
    /// Receiver-side helper received a `Event::FollowBatch` update from the lender host.
    FollowRemoteBatch {
        deployment: String,
        task: PoolTask,
        pages: Vec<(u8, u32, Vec<NamedPage>)>,
    },
    /// Receiver-side helper observed `Event::FollowEnded` or connection drop from the lender host.
    FollowRemoteEnded {
        deployment: String,
        task: PoolTask,
    },
    /// Helper thread queried a peer Storage Server's real measured [`TransferListing`] via
    /// `Request::List` before planning a cross-host import targeting GPUs on `endpoint`.
    PeerCalibration {
        endpoint: String,
        result: Result<storage::protocol::Bandwidths, String>,
    },
    /// The import planner's thread finished computing a migration import's copy manifest.
    ImportPlanned {
        number: u64,
        elapsed: Duration,
        result: Result<(super::super::imports::Tasks, super::super::imports::Cost), String>,
    },
}

/// A host part as a task names it: the host, as the session's layout names
/// it (`storage::runtime::Group::parts`), and the part index.
pub(in crate::server::sessions) type HostPart = (String, u32);

/// Memories as a task names them: device memories and main processes'
/// memories by name, and host parts.
pub(in crate::server::sessions) type Memories = (Vec<String>, Vec<HostPart>);

/// One copy of a task, as the pool's thread hands it to the main loop, which runs it
/// ([`BufferPool::work`]). A copy of a slot row, whose units exist once, names no memory.
pub(in crate::server::sessions) struct Copy {
    /// The key it is for, if any.
    pub(in crate::server::sessions) key: Option<Key>,
    /// Block token count derived from the owning class's `Context::Appended { positions }` (`0`
    /// when the class is not appended-token KV).
    pub(in crate::server::sessions) tokens: u16,
    /// The pages it reads.
    pub(in crate::server::sessions) reads: Vec<NamedPage>,
    /// The pages it writes.
    pub(in crate::server::sessions) writes: Vec<NamedPage>,
    /// The memories that hold the content it reads.
    pub(in crate::server::sessions) from: Memories,
    /// The memories it writes into.
    pub(in crate::server::sessions) to: Memories,
}

/// One deployment's buffer pool and the queue pairs of its sessions.
pub(super) struct Deployment {
    pool: BufferPool,
    watch: Watch,
    queues: BTreeMap<QueueId, Queue>,
    /// The number the next session takes; numbers are never reused.
    next: ClientId,
    /// The questions and moves the pool asked its queue pairs' allocators and no reply consumed.
    outstanding: Outstanding,
    /// The values the pool's ledgers refused of the allocators, and the replies that named
    /// nothing held (`hlse_allocator_refusals_total`).
    refused: u64,
    /// What the pool's inputs cost the thread since the account last reported.
    ledger: Ledger,
    /// The host regions asked to retire whose blocks were still held, by name: each is reported
    /// once the pool states it retired, or forgotten once a session names it again
    /// ([`Pools::retire_region`]).
    retiring: BTreeSet<String>,
    /// Each table can have one occupied tail waiting for its units to return. Keep the segment identity so a replacement tail is never mistaken for it.
    blocked_tails: BTreeMap<String, Segment>,
    /// Live unit count of each active host-tier region by name, updated on `open` / `attach_host`
    /// and cleared once the host region retires so `Request::Segments` reports the region's live
    /// active units without requiring a redundant `AttachHost` RPC.
    host_units: BTreeMap<String, u32>,
    /// The epoch whose head granted each entry of the pool's tables, by the region it was granted
    /// through and the entry's segment. A segment's name is the epoch that numbered it, which
    /// need not be the epoch that granted it: an epoch grants again, under its predecessor's
    /// names, the segments the predecessor gave back. An entry with no granter here was granted
    /// by no live epoch.
    granted: BTreeMap<(String, Segment), u64>,
    /// The entries, by the region they were granted through and their segment, whose storage
    /// this host's ledger held for the granting epoch at the grant: the entries this host can
    /// judge unheld once that storage is gone. A grant for ranks on other hosts alone names
    /// storage only their ledgers hold.
    seen: BTreeSet<(String, Segment)>,
    /// Configured sub-step time budget (`ServerSettings::transfer_chunk()`) bounding each turn's
    /// maintenance and hot-flood slice so the buffer-pool thread yields cleanly to main-loop RPCs
    /// and online traffic without hardcoded entry-count caps.
    maintenance_slice: Duration,
    /// Persistent round-robin cursor across `queues` for `Lane::Cold` maintenance requests.
    cold_cursor: usize,
    /// Persistent round-robin cursor across `queues` for the `Request::Import` a turn hands the
    /// pool once no online request waits ([`Phase::Import`]).
    import_cursor: usize,
    /// Exact block token count declared by each open session's `Open::classes`
    /// (`Context::Appended { positions }`), keyed by `(session, class)`.
    session_class_tokens: BTreeMap<(ClientId, u8), u16>,
    /// Exact per-task block token count captured when `Request::Prefetch { class, .. }` enters the
    /// pool, consumed when [`Self::start`] emits `Notice::StartTask` and cleaned on early
    /// completion, task end/loss, or session close.
    task_tokens: BTreeMap<(QueueId, RequestId), u16>,
}

/// The granter of each entry of a pool's tables, by the region it was granted through and the
/// entry's segment, as a handover passes it at the boundary ([`Boundary`]).
pub(in crate::server) type Granters = Vec<((String, Segment), u64)>;

/// The entries of a pool's tables whose storage this host's ledger held at their grant, by the
/// region they were granted through and their segment, as a handover passes them at the boundary
/// ([`Boundary`]).
pub(in crate::server) type Seen = Vec<(String, Segment)>;

/// A run of consecutive segments a session's head grants its pool's memory space
/// ([`Deployment::grant`]).
#[derive(Clone, Debug)]
pub(in crate::server) struct Grant {
    /// The epoch of the granting head.
    pub(in crate::server) epoch: u64,
    /// The first unit of the run's first segment in the region's numbering.
    pub(in crate::server) first: u32,
    /// The run's segments in the order of their units, each named by the epoch that numbered it
    /// and with its units: each starts at the unit after the one before it ends.
    pub(in crate::server) run: Vec<(Segment, u32)>,
}

/// How often a pool's thread reports what its pool's inputs cost, while it takes any.
const LEDGER_PERIOD: Duration = Duration::from_secs(10);

/// The inputs a buffer pool took and the host time it spent on them, by kind, since its last
/// report: the cost of the memory ledger's operations, which the thread logs every
/// [`LEDGER_PERIOD`] in which the pool took any (`the buffer pool's ledger`). The account only
/// observes; each input is timed by two reads of the monotonic clock around the pool's call.
#[derive(Debug)]
struct Ledger {
    /// Requests taken from the submission queues (`BufferPool::take`).
    requests: u64,
    /// `completed` words acted on (`BufferPool::advance`).
    completed: u64,
    /// Clock ticks (`BufferPool::tick`), one a turn.
    ticks: u64,
    /// Allocator `Allocate` answers (`ReplyKind::Answered`).
    answered: u64,
    /// Allocator `Migrate` answers (`ReplyKind::Migrated`).
    migrated: u64,
    /// Move completion notices (`ReplyKind::Moved`).
    moved: u64,
    /// Host nanoseconds of the six input kinds, in the same order.
    nanos: [u64; 6],
    /// The start of the period the account covers.
    since: Instant,
}

impl Ledger {
    fn new() -> Self {
        Self {
            requests: 0,
            completed: 0,
            ticks: 0,
            answered: 0,
            migrated: 0,
            moved: 0,
            nanos: [0; 6],
            since: Instant::now(),
        }
    }

    /// Adds the time since `started` to the input kind `kind` (0 request, 1 completed, 2 tick,
    /// 3 answered, 4 migrated, 5 moved).
    fn add(&mut self, kind: usize, started: Instant) {
        let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.nanos[kind] = self.nanos[kind].saturating_add(nanos);
        match kind {
            0 => self.requests += 1,
            1 => self.completed += 1,
            2 => self.ticks += 1,
            3 => self.answered += 1,
            4 => self.migrated += 1,
            _ => self.moved += 1,
        }
    }

    /// Logs the period's account once it has lasted [`LEDGER_PERIOD`], and starts the next; a
    /// period in which the pool took no request, reply, or `completed` word is not logged.
    fn report(&mut self, deployment: &str) {
        let period = self.since.elapsed();
        if period < LEDGER_PERIOD {
            return;
        }
        if self.requests + self.completed + self.answered + self.migrated + self.moved > 0 {
            let micros = |nanos: u64| nanos / 1_000;
            tracing::info!(
                deployment,
                period_ms = u64::try_from(period.as_millis()).unwrap_or(u64::MAX),
                requests = self.requests,
                completed = self.completed,
                ticks = self.ticks,
                answered = self.answered,
                migrated = self.migrated,
                moved = self.moved,
                request_us = micros(self.nanos[0]),
                completed_us = micros(self.nanos[1]),
                tick_us = micros(self.nanos[2]),
                answered_us = micros(self.nanos[3]),
                migrated_us = micros(self.nanos[4]),
                moved_us = micros(self.nanos[5]),
                "the buffer pool's ledger"
            );
        }
        *self = Self::new();
    }
}

/// Live per-request wire translation entry for one request admitted into [`BufferPool`].
#[derive(Clone, Copy, Debug)]
struct InFlight {
    /// Lane on which the engine submitted this request; every completion for this request returns
    /// on the same lane so single-lane and dual-lane callers observe symmetric lane routing.
    lane: Lane,
    /// Original wire `RequestId` submitted by the engine.
    engine_id: RequestId,
    /// Remaining completions expected for this `pool_id` (`items.len()` for non-empty
    /// `Request::Grow`, `1` for every other request).
    remaining: usize,
    /// Wire copy `RequestId` being finalized by `Request::Finish`; removed from
    /// [`Queue::active_copies`] only once the finish completes without refusal.
    finish_copy: Option<u64>,
    /// Whether this in-flight request is a `Request::SetTarget` whose bounded shrink convergence
    /// has not yet emitted its terminal `Completion::Resized` / `Completion::Refused`.
    set_target: bool,
}

/// Serialized [`InFlight`] record persisted in [`QueueState`] across two-process handovers.
#[derive(Serialize, Deserialize)]
struct InFlightState {
    pool_id: u64,
    lane: u8,
    engine_id: u64,
    remaining: u32,
    finish_copy: Option<u64>,
    #[serde(default)]
    set_target: bool,
}

/// The buffer pool's end of one scheduler's v4 dual-lane queue pair.
struct Queue {
    pair: QueuePair,
    /// What the engine had published to this end when the last turn looked
    /// at the pair, which the sleep compares with ([`QueuePair::arm`]).
    seen: Signals,
    /// Per group of the scheduler, its id, the register of its `completed`
    /// word and the value last read there.
    completed: Vec<(GroupId, usize, u64)>,
    /// Hot-lane completions that found no room on `HotComp`, in order.
    pending_hot: VecDeque<Vec<u8>>,
    /// Cold-lane maintenance completions that found no room on `ColdComp`, in order.
    pending_cold: VecDeque<Vec<u8>>,
    /// The engine broke the ring's indices: the queue is served no more.
    broken: bool,
    /// The version of the buffer pool's runtime interface the queue pair's session agreed on:
    /// every record written to it is of that version ([`Carry::carry`]).
    version: u32,
    /// Highest wire `RequestId` accepted per lane (`[Hot, Cold]`), enforcing R1 strict
    /// monotonicity per lane even when `Lane::Hot` preempts an earlier-numbered `Lane::Cold`
    /// request.
    last_engine_id: [u64; 2],
    /// Next strictly monotonic internal `RequestId` fed into [`BufferPool`] for this queue pair so
    /// hot-over-cold reordering never triggers false R1 refusals inside `BufferPool::numbered`.
    next_pool_id: u64,
    /// Active requests translated from wire `(lane, engine_id)` to internal `pool_id`, decremented
    /// per completion and removed once all expected completions (or a refusal) leave
    /// [`Carry::carry`].
    in_flight: BTreeMap<u64, InFlight>,
    /// Live `Completion::Copy` wire-id -> pool-id mapping so a subsequent `Request::Finish { copy }`
    /// translates back to the internal `pool_id` that [`BufferPool`] tracks. Retained across
    /// refused `Finish` attempts so retries succeed, and removed once `Finish` settles.
    active_copies: BTreeMap<u64, u64>,
    /// `Lane::Hot` non-reply requests already popped from `HotSub` (so a subsequent
    /// `Request::Reply` / `Request::Moved` is never head-of-line blocked) and held in strict wire
    /// FIFO order behind one of three leading requests: a `Request::SetTarget` whose target arena
    /// currently has an open allocator upcall in [`Outstanding`], an admitted shrinking
    /// `Request::SetTarget` currently converging in [`BufferPool`] maintenance, or a
    /// `Request::Import`, which the turn hands the pool only once no queue pair has an online
    /// request to take ([`Phase::Import`]). Each request receives its monotonic internal
    /// `pool_id` only when admitted into [`BufferPool`], preserving R1 monotonicity,
    /// `ResizeBeforeUpcall`, and the queue pair's own wire order: no request of a queue pair
    /// overtakes the `SetTarget` or the `Import` it was submitted behind.
    deferred_hot: VecDeque<(RequestId, Request)>,
}

impl Queue {
    fn push_pending(&mut self, lane: Lane, record: Vec<u8>) {
        match lane {
            Lane::Hot => self.pending_hot.push_back(record),
            Lane::Cold => self.pending_cold.push_back(record),
        }
    }

    /// Whether this queue has an admitted shrinking `Request::SetTarget` still converging in
    /// bounded pool maintenance (terminal `Completion::Resized` / `Completion::Refused` not yet
    /// emitted).
    fn has_pending_set_target(&self) -> bool {
        self.in_flight.values().any(|entry| entry.set_target)
    }

    /// The front entry of [`Self::deferred_hot`] when nothing blocks its admission into
    /// [`BufferPool`]: no shrinking `Request::SetTarget` of the queue pair is converging, and a
    /// `Request::SetTarget` at the front has no open allocator upcall on its arena.
    fn ready_deferred(&self, id: QueueId, outstanding: &Outstanding) -> Option<&Request> {
        if self.broken || self.has_pending_set_target() {
            return None;
        }
        match self.deferred_hot.front() {
            Some((_, Request::SetTarget { arena, .. }))
                if outstanding.has_open_question_for(id, *arena) =>
            {
                None
            }
            front => front.map(|(_, request)| request),
        }
    }

    /// Whether the front entry of [`Self::deferred_hot`] is unblocked and ready to admit into
    /// [`BufferPool`].
    fn has_ready_deferred(&self, id: QueueId, outstanding: &Outstanding) -> bool {
        self.ready_deferred(id, outstanding).is_some()
    }

    /// Whether the unblocked front entry of [`Self::deferred_hot`] is an online request: any
    /// request but a `Request::Import`, admitted ahead of further submissions.
    fn has_ready_online(&self, id: QueueId, outstanding: &Outstanding) -> bool {
        self.ready_deferred(id, outstanding)
            .is_some_and(|request| !matches!(request, Request::Import { .. }))
    }

    /// Whether the unblocked front entry of [`Self::deferred_hot`] is a `Request::Import`, which
    /// waits for a turn's hot pass that takes no online request ([`Phase::Import`]).
    fn has_ready_import(&self, id: QueueId, outstanding: &Outstanding) -> bool {
        self.ready_deferred(id, outstanding)
            .is_some_and(|request| matches!(request, Request::Import { .. }))
    }
}

/// Priority lane on which the buffer pool writes `completion`.
///
/// Bulk/maintenance completions (`Listing`, `Evicted`) travel on [`Lane::Cold`] so a
/// megabyte-scale cache listing or bulk eviction never head-of-line blocks latency-critical online
/// completions and allocator upcalls on [`Lane::Hot`].
///
/// `Completion::Resized` stays on [`Lane::Hot`] in strict FIFO order with `Completion::Upcall`
/// (`Allocate` / `Publish` / `Migrate`), preserving `BufferPool`'s `ResizeBeforeUpcall` ordering
/// on arena growth and preventing hot-lane upcalls from starving shrink `Resized` updates (which
/// would otherwise make the allocator answer against a stale pre-shrink arena size and trigger
/// `Output::Refused`).
const fn completion_lane(completion: &Completion) -> Lane {
    match completion {
        Completion::Listing { .. } | Completion::Evicted { .. } => Lane::Cold,
        _ => Lane::Hot,
    }
}

const fn lane_index(lane: Lane) -> usize {
    match lane {
        Lane::Hot => 0,
        Lane::Cold => 1,
    }
}

const fn lane_code(lane: Lane) -> u8 {
    match lane {
        Lane::Hot => 0,
        Lane::Cold => 1,
    }
}

const fn lane_from_code(code: u8) -> Lane {
    match code {
        1 => Lane::Cold,
        _ => Lane::Hot,
    }
}

fn default_next_pool_id() -> u64 {
    1
}

/// A queue pair's state beside the pool as a two-process handover passes it at the boundary: the
/// register of each group's `completed` word with the value the predecessor last read there, the
/// hot and cold completions that found no room, in order, and whether the engine broke the ring's
/// indices. Its descriptors travel apart ([`QueueDescriptors::COUNT`] per queue pair).
#[derive(Serialize, Deserialize)]
pub(super) struct QueueState {
    queue: QueueId,
    completed: Vec<(GroupId, u64, u64)>,
    pending: Vec<Vec<u8>>,
    broken: bool,
    /// The version the queue pair's session agreed on; a predecessor that states none spoke
    /// version 16 alone, which every one of its sessions agreed on ([`unstated_version`]).
    #[serde(default = "unstated_version")]
    version: u32,
    #[serde(default)]
    pending_cold: Vec<Vec<u8>>,
    #[serde(default)]
    last_engine_id: [u64; 2],
    #[serde(default = "default_next_pool_id")]
    next_pool_id: u64,
    #[serde(default)]
    in_flight: Vec<InFlightState>,
    #[serde(default)]
    active_copies: Vec<(u64, u64)>,
    #[serde(default)]
    deferred_hot: Vec<Vec<u8>>,
}

/// The version of the runtime interface a queue pair handed over without one agreed on: the
/// builds that write no version beside a queue pair spoke version 16 alone.
fn unstated_version() -> u32 {
    16
}

/// What the pool's thread holds for one pool at the boundary of a two-process handover, beside
/// the pool the successor reaches from the snapshot and the log: the log's last records, the
/// number the next session takes, each queue pair's state, the host regions retiring, each
/// table entry's granter and whether this host's ledger held its storage at its grant, and the
/// questions lease takeovers displaced (`crate::buffer_pool::log` lists the alignment); and what
/// the predecessor's pool waits for its allocators and workers to answer, which the successor's
/// replayed pool must wait for alike.
#[derive(Serialize, Deserialize)]
pub(in crate::server) struct Boundary {
    #[serde(with = "serde_bytes")]
    records: Vec<u8>,
    next: ClientId,
    queues: Vec<QueueState>,
    retiring: Vec<String>,
    blocked_tails: Vec<(String, Segment)>,
    granted: Granters,
    seen: Seen,
    #[serde(default)]
    session_class_tokens: Vec<((ClientId, u8), u16)>,
    #[serde(default)]
    task_tokens: Vec<((QueueId, RequestId), u16)>,
    #[serde(default)]
    displaced: Vec<(QueueId, u64)>,
    /// `None` from a predecessor whose build states nothing here; such a boundary gives the
    /// successor nothing to hold its pool to.
    #[serde(default)]
    awaited: Option<Awaited>,
}

/// What sees one pool's inputs at the thread's entry into the pool: the pool's log while an exec
/// carries the pool to a successor (`crate::buffer_pool::log`), and its trace when configured
/// (`storage_config.buffer_pool_trace`).
struct Watch {
    /// The inputs since the snapshot an exec's successor restores, from the snapshot to the
    /// boundary ([`Deployment::snapshot`], [`Deployment::close_log`]).
    log: Option<Log>,
    /// A log that could not record an input: the boundary cannot be placed on it.
    log_failed: bool,
    trace: Option<Trace>,
}

impl Watch {
    /// The watch of the pool of `deployment`: no log, and a trace in `trace`, from the pool's
    /// image on, when configured. A trace that cannot be started is logged and left out.
    fn new(deployment: &str, pool: &BufferPool, trace: Option<&Path>) -> Self {
        let trace = trace.and_then(|directory| match Trace::start(directory, deployment, pool) {
            Ok(trace) => Some(trace),
            Err(error) => {
                tracing::error!(deployment, %error, "the buffer pool's trace cannot be started");
                None
            }
        });
        Self {
            log: None,
            log_failed: false,
            trace,
        }
    }

    /// Whether anything records the pool's inputs.
    fn watching(&self) -> bool {
        self.log.is_some() || self.trace.is_some()
    }

    /// The pool acted on an input: the log and the trace record it. `input` is made only while
    /// something records the pool's inputs.
    fn acted(&mut self, deployment: &str, input: impl FnOnce() -> Input) {
        if !self.watching() {
            return;
        }
        let input = input();
        if let Some(log) = &mut self.log
            && let Err(error) = log.record(&input)
        {
            tracing::error!(deployment, %error, "the buffer pool's log cannot record an input; no exec boundary is placed on it");
            self.log = None;
            self.log_failed = true;
        }
        if let Some(trace) = &mut self.trace
            && let Err(error) = trace.record(&input)
        {
            self.stop(deployment, &error);
        }
    }

    /// The pool was told the time: an input when a task passed its
    /// deadline, and otherwise the time the next input is recorded at.
    fn ticked(&mut self, deployment: &str, now: u64, late: bool) {
        if late {
            self.acted(deployment, || Input::Tick(now));
            return;
        }
        if let Some(log) = &mut self.log {
            log.clock(now);
        }
        if let Some(trace) = &mut self.trace {
            trace.clock(now);
        }
    }

    /// The trace keeps the completions the pool produced.
    fn completed(&mut self, deployment: &str, produced: &[(QueueId, RequestId, Completion)]) {
        if let Some(Err(error)) = self.trace.as_mut().map(|trace| trace.completed(produced)) {
            self.stop(deployment, &error);
        }
    }

    /// The trace keeps a task the pool passed to whoever runs it.
    fn started(&mut self, deployment: &str, task: (QueueId, RequestId)) {
        if let Some(Err(error)) = self
            .trace
            .as_mut()
            .map(|trace| trace.record(&Input::Start(task)))
        {
            self.stop(deployment, &error);
        }
    }

    /// The trace writes out what it buffers.
    fn flush(&mut self, deployment: &str) {
        if let Some(Err(error)) = self.trace.as_mut().map(Trace::flush) {
            self.stop(deployment, &error);
        }
    }

    /// The trace failed: it records no more, and the pool goes on.
    fn stop(&mut self, deployment: &str, error: &io::Error) {
        tracing::error!(deployment, %error, "the buffer pool's trace failed; it records no more");
        self.trace = None;
    }
}

impl Deployment {
    /// A new pool of `deployment`, watched as `trace` states and bounded per turn by
    /// `maintenance_slice` (`ServerSettings::transfer_chunk()`).
    pub(super) fn new(
        deployment: &str,
        limits: (u64, u64),
        maintenance_slice: Duration,
        trace: Option<&Path>,
    ) -> Self {
        let pool = BufferPool::new(limits);
        Self {
            watch: Watch::new(deployment, &pool, trace),
            pool,
            queues: BTreeMap::new(),
            next: 1,
            outstanding: Outstanding::default(),
            refused: 0,
            ledger: Ledger::new(),
            retiring: BTreeSet::new(),
            blocked_tails: BTreeMap::new(),
            host_units: BTreeMap::new(),
            granted: BTreeMap::new(),
            seen: BTreeSet::new(),
            maintenance_slice,
            cold_cursor: 0,
            import_cursor: 0,
            session_class_tokens: BTreeMap::new(),
            task_tokens: BTreeMap::new(),
        }
    }

    /// Takes the completions the pool produced, and what it asked its queue pairs' allocators,
    /// into their queue pairs' pending records, in order ([`Carry::carry`]); the trace keeps them.
    /// Returns any [`Notice::RegionCapLifted`] emitted by the pool.
    pub(super) fn deliver(&mut self, deployment: &str) -> Vec<Notice> {
        let mut produced = Vec::new();
        let mut cap_lifts = Vec::new();
        let mut follow_notices = Vec::new();
        while let Some((queue, id, completion)) = self.pool.next_completion() {
            let output = Output::Completion {
                queue,
                id,
                completion,
            };
            let mut to = Carry {
                deployment,
                queues: &mut self.queues,
                outstanding: &mut self.outstanding,
                refused: &mut self.refused,
                task_tokens: &mut self.task_tokens,
                produced: &mut produced,
            };
            let _ = to.carry(output);
        }
        while let Some(output) = self.pool.next_asked() {
            let mut to = Carry {
                deployment,
                queues: &mut self.queues,
                outstanding: &mut self.outstanding,
                refused: &mut self.refused,
                task_tokens: &mut self.task_tokens,
                produced: &mut produced,
            };
            match to.carry(output) {
                None => {}
                Some(Output::RegionCapLifted { client, .. }) => {
                    if !cap_lifts.contains(&client) {
                        cap_lifts.push(client);
                    }
                }
                Some(Output::FollowRemote {
                    queue,
                    request,
                    lender,
                }) => follow_notices.push(Notice::FollowRemote {
                    deployment: deployment.to_owned(),
                    task: (queue, request),
                    lender,
                }),
                Some(Output::StopFollowRemote { queue, request }) => {
                    follow_notices.push(Notice::StopFollowRemote {
                        deployment: deployment.to_owned(),
                        task: (queue, request),
                    });
                }
                Some(Output::FollowBatch {
                    peer,
                    client,
                    owner,
                    blocks,
                }) => follow_notices.push(Notice::FollowBatch {
                    deployment: deployment.to_owned(),
                    peer,
                    session: client,
                    owner,
                    blocks,
                }),
                Some(Output::FollowEnded {
                    peer,
                    client,
                    owner,
                }) => follow_notices.push(Notice::FollowEnded {
                    deployment: deployment.to_owned(),
                    peer,
                    session: client,
                    owner,
                }),
                Some(output) => {
                    tracing::error!(
                        deployment,
                        ?output,
                        "the buffer pool asked its thread for no allocator"
                    );
                }
            }
        }
        while let Some(span) = self.pool.next_span() {
            match span {
                SpanEvent::Begin { trace, bytes } => {
                    service::span::bytes(service::span::Stage::Handoff, trace, bytes);
                    service::span::begin(service::span::Stage::Handoff, trace);
                }
                SpanEvent::End { trace } => {
                    service::span::end(service::span::Stage::Handoff, trace);
                }
            }
        }
        self.watch.completed(deployment, &produced);
        let mut notices: Vec<Notice> = cap_lifts
            .into_iter()
            .map(|client| Notice::RegionCapLifted {
                deployment: deployment.to_owned(),
                client,
            })
            .collect();
        notices.extend(follow_notices);
        notices
    }

    /// One turn for the deployment; returns whether the thread has work
    /// without sleeping: a request was taken, a `completed` word moved, or
    /// bounded pool maintenance still has queued work to advance on the next
    /// turn. Deferred work waits for an input that comes with a wake: a
    /// `completed` word, which rings the doorbell, or a task's end, which
    /// is work from the main loop.
    pub(super) fn turn(&mut self, deployment: &str, now: u64) -> (bool, Vec<Notice>) {
        // What the engines published before this look: a publication after
        // it keeps the sleep that follows from starting.
        for served in self.queues.values_mut() {
            served.seen = served.pair.signals();
        }
        let order: Vec<QueueId> = self.queues.keys().copied().collect();
        let maint_seen: Vec<Signals> = order.iter().map(|id| self.queues[id].seen).collect();
        let maintenance_slice = self.maintenance_slice;
        let hot_deadline = Instant::now() + maintenance_slice;
        let (cold_cursor, import_cursor) = if order.is_empty() {
            (0, 0)
        } else {
            (
                self.cold_cursor % order.len(),
                self.import_cursor % order.len(),
            )
        };
        let mut produced = Vec::new();
        let mut turn = Turn {
            to: Carry {
                deployment,
                queues: &mut self.queues,
                outstanding: &mut self.outstanding,
                refused: &mut self.refused,
                task_tokens: &mut self.task_tokens,
                produced: &mut produced,
            },
            session_class_tokens: &self.session_class_tokens,
            watch: &mut self.watch,
            now,
            phase: Phase::Registers { queue: 0, group: 0 },
            order,
            maint_seen,
            hot_deadline,
            cold_cursor,
            next_cold_cursor: cold_cursor,
            import_cursor,
            imported: false,
            record: Vec::new(),
            late: None,
            busy: false,
            again: None,
            taken: None,
            started: Vec::new(),
            stopped: Vec::new(),
            cap_lifts: Vec::new(),
            follow_notices: Vec::new(),
            ledger: &mut self.ledger,
            timing: None,
            reply_kind: None,
        };
        // Every request admitted by `Turn::admit_request` carries its exact inline maintenance
        // budget inside `PoolInput::Request { budget, .. }`: cold-lane `Request::List` /
        // `Request::Evict` carry `0` (enqueue in O(1) and advance in bounded slices below),
        // `Request::SetTarget` carries `1` (grow/no-op/invalid/clear shrinks finish inline in
        // O(log N), while multi-segment tail shrinks converge through bounded
        // `Maintenance::ConvergeTarget` slices with subsequent same-queue `Lane::Hot` requests
        // held in `Queue::deferred_hot` until `Completion::Resized`), and hot-lane online requests
        // carry `usize::MAX`. Both production and `watch`-recorded runs (handover log & trace)
        // execute this single segmented `Machine::take` path and record every `StepMaintenance`
        // slice with its exact budget so `log::replay` and `replay::replay` reproduce the exact
        // same transitions and completion ordering.
        while let Some(input) = turn.wait() {
            // An empty `Request::Grow` either refuses synchronously (`Cause::Group`/`Cause::Class`)
            // or succeeds synchronously with zero completions; remove any remaining `in_flight`
            // entry right after this step drains so it never leaks.
            let empty_grow = match &input {
                PoolInput::Request {
                    queue,
                    id,
                    request: Request::Grow { items, .. },
                    ..
                } if items.is_empty() => Some((*queue, *id)),
                _ => None,
            };
            // The replay of a handover's log takes each request through the same function, so a
            // lease displaces the same questions in both processes.
            log::take(&mut self.pool, turn.to.outstanding, input);
            while let Some(output) = self.pool.next() {
                turn.perform(output);
            }
            if let Some((queue, id)) = empty_grow
                && let Some(served) = turn.to.queues.get_mut(&queue)
            {
                served.in_flight.remove(&id.0);
            }
        }
        turn.account();
        if self.pool.has_pending_maintenance() {
            let deadline = Instant::now() + maintenance_slice;
            let mut quantum = 1usize;
            let mut more = true;
            while more {
                turn.watch
                    .acted(deployment, || Input::StepMaintenance(quantum));
                Machine::take(
                    &mut self.pool,
                    PoolInput::StepMaintenance { budget: quantum },
                );
                while let Some(output) = self.pool.next() {
                    turn.perform(output);
                }
                turn.settle();
                more = self.pool.has_pending_maintenance();
                if !more
                    || turn.any_hot_signal()
                    || turn.any_ready_deferred()
                    || Instant::now() >= deadline
                {
                    break;
                }
                quantum = quantum.saturating_mul(2);
            }
            if !more && let Some(advance) = turn.again(true) {
                Machine::take(&mut self.pool, advance);
                while let Some(output) = self.pool.next() {
                    turn.perform(output);
                }
            }
            turn.settle();
            turn.busy |= more || self.pool.has_pending_maintenance();
        }
        let Turn {
            busy,
            started,
            stopped,
            cap_lifts,
            follow_notices,
            next_cold_cursor,
            import_cursor,
            ..
        } = turn;
        let busy = busy || self.has_ready_deferred();
        self.cold_cursor = next_cold_cursor;
        self.import_cursor = import_cursor;
        self.ledger.report(deployment);

        let mut notices = Vec::new();
        let mut cancelled_before_start = Vec::new();
        for task in started {
            if self.pool.is_orphaned_import(task) {
                // The importing owner was detached later in this same turn after the import
                // entered `outbox.started`: settle the task cleanly inside the pool instead of
                // emitting a `StartImport` whose owner (and destination memory) no longer exist.
                self.ended(deployment, task, false);
                notices.extend(self.deliver(deployment));
                cancelled_before_start.push(task);
                continue;
            }
            self.watch.started(deployment, task);
            notices.extend(self.start(deployment, task));
        }
        for (queue, served) in &mut self.queues {
            served.flush(deployment, *queue);
        }
        notices.extend(
            stopped
                .into_iter()
                .filter(|task| !cancelled_before_start.contains(task))
                .map(|task| Notice::StopTask {
                    deployment: deployment.to_owned(),
                    task,
                }),
        );
        notices.extend(cap_lifts.into_iter().map(|client| Notice::RegionCapLifted {
            deployment: deployment.to_owned(),
            client,
        }));
        notices.extend(follow_notices);
        (busy, notices)
    }

    /// Drains any queued bounded maintenance work to completion through recorded
    /// `Input::StepMaintenance(usize::MAX)` steps and delivers resulting outputs to queue pairs so
    /// snapshot/trace/boundary operations observe a quiescent maintenance queue without mutating
    /// the pool behind an active handover log or trace.
    fn drain_maintenance(&mut self, deployment: &str) {
        if self.pool.has_pending_maintenance() {
            let _ = self.deliver(deployment);
            while self.pool.has_pending_maintenance() {
                self.watch
                    .acted(deployment, || Input::StepMaintenance(usize::MAX));
                Machine::take(
                    &mut self.pool,
                    PoolInput::StepMaintenance { budget: usize::MAX },
                );
                let _ = self.deliver(deployment);
            }
        }
    }

    /// The notice that starts a task: the epoch of its session, what it
    /// copies, by the names of regions and memories. None for a task whose session closed before
    /// it started, which ended with it.
    fn start(&mut self, deployment: &str, task: (QueueId, RequestId)) -> Option<Notice> {
        let tokens = self.task_tokens.remove(&task).unwrap_or(0);
        let pool = &self.pool;
        let epoch = pool.epoch(task.0.0)?;
        if pool.is_orphaned_import(task) {
            return None;
        }
        if let Some(work) = pool.import_work(task) {
            return Some(Notice::StartImport {
                session: (deployment.to_owned(), epoch),
                task,
                work,
            });
        }
        // A page by its region's name: its first byte and its bytes in one rank's part.
        let named = |places: Vec<storage::runtime::Page>| -> Vec<NamedPage> {
            places
                .into_iter()
                .map(|place| {
                    let region =
                        u8::try_from(place.arena).map_or("", |region| pool.region_name(region));
                    (region.to_owned(), place.offset, place.bytes)
                })
                .collect()
        };
        // The memories and the host parts of a validity; none for a slot row, whose units exist
        // once.
        let memories = |valid: Validity| -> Memories {
            let (names, parts) = pool.memory_names(valid);
            (
                names.into_iter().map(str::to_owned).collect(),
                parts
                    .into_iter()
                    .map(|(host, part)| (host.to_owned(), part))
                    .collect(),
            )
        };
        let copies: Vec<Copy> = pool
            .work(task)
            .into_iter()
            .map(|(key, reads, writes, from, to)| Copy {
                key,
                tokens,
                reads: named(reads),
                writes: named(writes),
                from: memories(from),
                to: memories(Validity::In(to)),
            })
            .collect();
        Some(Notice::StartTask {
            session: (deployment.to_owned(), epoch),
            task,
            copies,
        })
    }
}

/// Where the outputs that go to a deployment's queue pairs are carried to: their pending records,
/// the tokens held for the allocators' replies, the count of refused values, and the completions
/// carried out since the trace last kept them.
struct Carry<'a> {
    deployment: &'a str,
    queues: &'a mut BTreeMap<QueueId, Queue>,
    outstanding: &'a mut Outstanding,
    refused: &'a mut u64,
    task_tokens: &'a mut BTreeMap<(QueueId, RequestId), u16>,
    produced: &'a mut Vec<(QueueId, RequestId, Completion)>,
}

impl Carry<'_> {
    /// Carries out an output that goes to a queue pair: a completion, a question or a move for
    /// its allocator, held until its reply ([`Outstanding::take`]), and places the allocator
    /// learns are free or fixed, each written to the queue pair's pending records under its request's
    /// number (0 for what responds to no request); and the values a ledger refused, counted.
    /// What was for a closed session's queue pair is gone with it. Returns any other output.
    fn carry(&mut self, output: Output) -> Option<Output> {
        let (queue, id, completion) = match output {
            Output::Completion {
                queue,
                id,
                completion,
            } => (queue, id, completion),
            Output::Refused { queue, count } => {
                *self.refused = self.refused.saturating_add(count);
                tracing::warn!(
                    deployment = self.deployment,
                    client = queue.0,
                    scheduler = queue.1,
                    count,
                    total = *self.refused,
                    "the buffer pool refused offsets or moves of an allocator"
                );
                return None;
            }
            output => match self.outstanding.take(output) {
                Ok((queue, completion)) => {
                    if let Completion::Upcall {
                        question, demands, ..
                    } = &completion
                    {
                        // The question is open from here until its reply is taken
                        // ([`Turn::request`]).
                        let id = service::span::pool_id(queue.0, *question);
                        let bytes = demands.iter().map(|demand| demand.bytes).sum();
                        service::span::bytes(service::span::Stage::Question, id, bytes);
                        service::span::begin(service::span::Stage::Question, id);
                    }
                    (queue, RequestId(0), completion)
                }
                Err(output) => return Some(*output),
            },
        };
        let mut request_finished = id.0 != 0;
        if let Some(served) = self.queues.get_mut(&queue) {
            let (out_lane, wire_id) = if id.0 == 0 {
                (Lane::Hot, id)
            } else if let Some(entry) = served.in_flight.get_mut(&id.0) {
                let out_lane = entry.lane;
                let wire_id = entry.engine_id;
                let intermediate_follow =
                    matches!(completion, Completion::Followed { done: false, .. });
                let terminal = matches!(completion, Completion::Refused { .. })
                    || (!intermediate_follow && entry.remaining <= 1);
                if terminal {
                    if let Some(done) = served.in_flight.remove(&id.0) {
                        if matches!(completion, Completion::Copy { .. }) {
                            // `Completion::Copy` is the sole completion emitted for the copy
                            // request's `pool_id`; remember `engine_copy_id -> pool_copy_id` so
                            // `Request::Finish` translates it back cleanly.
                            served.active_copies.insert(done.engine_id.0, id.0);
                        } else if let Some(engine_copy_id) = done.finish_copy
                            && !matches!(completion, Completion::Refused { .. })
                        {
                            // `Request::Finish` settled without refusal: retire the active copy
                            // mapping now that `BufferPool::finished` consumed the copy.
                            served.active_copies.remove(&engine_copy_id);
                        }
                    }
                } else {
                    if !intermediate_follow {
                        entry.remaining -= 1;
                    }
                    request_finished = false;
                }
                (out_lane, wire_id)
            } else {
                (completion_lane(&completion), id)
            };
            let mut record = Vec::new();
            completion.encode(wire_id, &mut record);
            served.push_pending(out_lane, record);
        }
        // A request's terminal completion ends its stay in the pool; number 0 responds to no
        // request, and multi-item `Request::Grow` keeps its span open until its last item settles.
        if request_finished {
            self.task_tokens.remove(&(queue, id));
            service::span::end(
                service::span::Stage::Held,
                service::span::pool_id(queue.0, id.0),
            );
        }
        self.produced.push((queue, id, completion));
        None
    }
}

/// Where a turn is in giving the pool its inputs:
/// 1. moved `completed` registers across every queue pair,
/// 2. round-robin passes over the `Lane::Hot` replies and online requests of all queue pairs,
///    repeated while a pass takes any (bounded by the configured `maintenance_slice` time
///    budget); a `Request::Import` a pass meets waits in its queue pair's
///    [`Queue::deferred_hot`], with the requests its queue pair submitted behind it,
/// 3. one waiting `Request::Import`, round-robin across queue pairs, once a pass took no online
///    request or the time budget ran out, after which the passes resume; a turn takes its first
///    import whatever the budget and further ones only within it,
/// 4. at most one `Lane::Cold` maintenance request round-robin across queue pairs when `Lane::Hot`
///    drained cleanly and no import waits,
/// 5. the monotonic clock tick.
///
/// An import builds the copies of every block it names in one step of the pool, so it is the one
/// hot request whose cost grows with a request's context. Taken in its queue pair's turn of a
/// pass, a batch of imports (an update's target following its predecessor's running requests)
/// would stand between an online step's `Request::Grow` and its completion once per importing
/// queue pair. Taken only after a pass with no online request, at most the one import the pool
/// already works on stands before an online request, and the completions of the online requests
/// before it have left ([`Turn::hand_taken`]). The time budget keeps imports moving under online
/// requests that never pause: each turn hands the pool at least one waiting import.
#[derive(Clone, Copy)]
enum Phase {
    Registers {
        queue: usize,
        group: usize,
    },
    HotRequests {
        queue: usize,
        any_in_pass: bool,
    },
    /// `online` is whether the pass before took an online request, which it did only when the
    /// time budget ended the passes.
    Import {
        online: bool,
    },
    ColdRequests {
        checked: usize,
    },
    Clock,
    Done,
}

/// The pool's backend for one turn of its deployment ([`Deployment::turn`]): it gives the pool
/// what the engines published on their queue pairs and the time, and carries out what the pool
/// gives after each.
struct Turn<'a> {
    to: Carry<'a>,
    session_class_tokens: &'a BTreeMap<(ClientId, u8), u16>,
    watch: &'a mut Watch,
    now: u64,
    phase: Phase,
    /// The queue pairs, in the order the turn reads them.
    order: Vec<QueueId>,
    /// Per-queue `Signals` sampled strictly before the last empty `Lane::Hot` probe on that queue,
    /// allowing `any_hot_signal()` to preempt maintenance immediately on any new hot/register
    /// publication without altering `Queue::seen` used for sleep arming.
    maint_seen: Vec<Signals>,
    /// Time ceiling for draining `Lane::Hot` sweeps and waiting imports before yielding to flush
    /// notices and jobs; a zero `maintenance_slice` bounds hot draining to a single round-robin
    /// sweep and one waiting import per turn.
    hot_deadline: Instant,
    /// Starting round-robin queue index for `Lane::Cold` in this turn.
    cold_cursor: usize,
    /// Next round-robin cursor persisted back to [`Deployment::cold_cursor`] after this turn.
    next_cold_cursor: usize,
    /// Round-robin queue index the next `Request::Import` is looked for from ([`Phase::Import`]),
    /// persisted back to [`Deployment::import_cursor`] after this turn.
    import_cursor: usize,
    /// Whether the turn handed the pool an import: its first one is taken whatever the time
    /// budget, so imports advance under online requests that never pause.
    imported: bool,
    record: Vec<u8>,
    /// Whether the clock passed a task's deadline, once the pool said.
    late: Option<bool>,
    /// A request was taken or a `completed` word moved.
    busy: bool,
    /// The request taken last gave up blocks: the words are read again next ([`Turn::again`]),
    /// `Some(true)` while a word the pool holds may still be given again when none moved.
    again: Option<bool>,
    /// The request taken last off a submission queue, with the index of its queue pair and its
    /// record, until the pool is handed it ([`Turn::hand_taken`]).
    taken: Option<(usize, Vec<u8>, PoolInput)>,
    /// The tasks to start and to stop, sent once the turn ends.
    started: Vec<(QueueId, RequestId)>,
    stopped: Vec<(QueueId, RequestId)>,
    /// Open sessions whose active-writer peer cap rose or disappeared during this turn.
    cap_lifts: Vec<ClientId>,
    /// Cross-host streaming follow prompts and lender-side batch/end notifications emitted this turn.
    follow_notices: Vec<Notice>,
    /// The account of what the pool's inputs cost, and the input the pool is taking: its kind
    /// ([`Ledger::add`]) and when the turn handed it over.
    ledger: &'a mut Ledger,
    timing: Option<(usize, Instant)>,
    /// Kind of the reply returned by [`Turn::request`] for [`Turn::wait`] timing attribution.
    reply_kind: Option<ReplyKind>,
}

impl Turn<'_> {
    /// Adds the time the pool took over the input it was handed to the account: the pool's
    /// step ends at its first output or at the next wait for an input, whichever comes first.
    fn account(&mut self) {
        if let Some((kind, started)) = self.timing.take() {
            self.ledger.add(kind, started);
        }
    }

    /// The trace keeps the clock and the completions carried out since it last kept them: after
    /// every output of an input was carried out, before the next input.
    fn settle(&mut self) {
        let deployment = self.to.deployment;
        if let Some(late) = self.late.take() {
            self.watch.ticked(deployment, self.now, late);
        }
        if !self.to.produced.is_empty() {
            self.watch.completed(deployment, self.to.produced);
            self.to.produced.clear();
        }
    }

    /// The next `completed` word that moved, from group `group` of the queue pair `queue` on;
    /// the turn's phase goes on from the group after it.
    fn register(&mut self, queue: usize, group: usize) -> Option<PoolInput> {
        let (next, input) = self.moved(queue, group)?;
        self.phase = Phase::Registers { queue, group: next };
        Some(input)
    }

    /// The next `completed` word that moved, from group `group` of the queue pair `queue` on,
    /// with the index of the group after it.
    fn moved(&mut self, queue: usize, group: usize) -> Option<(usize, PoolInput)> {
        let deployment = self.to.deployment;
        let id = *self.order.get(queue)?;
        let served = self.to.queues.get_mut(&id)?;
        let mut group = group;
        while !served.broken && group < served.completed.len() {
            let (named, register, last) = &mut served.completed[group];
            group += 1;
            let completed = served.pair.register(*register).load(Ordering::Acquire);
            if completed != *last {
                *last = completed;
                self.busy = true;
                let named = *named;
                self.watch
                    .acted(deployment, || Input::Completed(id.0, named, completed));
                let input = PoolInput::Advance {
                    client: id.0,
                    group: named,
                    completed,
                };
                return Some((group, input));
            }
        }
        None
    }

    /// The pool's next input while a request is taken: each `completed` word of its queue pair
    /// that moved since the pool last took it, then the request.
    ///
    /// An engine writes a request after it read what its workers returned, and its workers raise
    /// a group's word before they return a batch: a word read after the request was taken has
    /// passed every batch the engine saw return before it wrote the request. Handed first, it
    /// frees what waited for those batches (a detached owner's slot row, the blocks of a
    /// release) before the request that counts on them is taken, however long ago the turn read
    /// the words at its start.
    fn hand_taken(&mut self) -> Option<PoolInput> {
        let (queue, record, input) = self.taken.take()?;
        if let Some((_, word)) = self.moved(queue, 0) {
            self.taken = Some((queue, record, input));
            return Some(word);
        }

        let deployment = self.to.deployment;
        if let PoolInput::Request {
            queue: id,
            request,
            budget,
            ..
        } = &input
        {
            self.watch
                .acted(deployment, || Input::Request(*id, *budget, record));
            self.again = matches!(
                request,
                Request::Detach { .. } | Request::Release { .. } | Request::Evict { .. }
            )
            .then_some(true);

            // The pool works on an import for as long as its blocks take, and what the turn
            // carried out so far would otherwise reach the engines only at the turn's end: the
            // completions and allocator questions of the online requests before the import leave
            // now, so that no engine waits for the import to read them.
            if matches!(request, Request::Import { .. }) {
                for (queue, served) in self.to.queues.iter_mut() {
                    served.flush(deployment, *queue);
                }
            }
        }
        Some(input)
    }

    /// The `completed` words read again after a request that gave up blocks: each word that moved
    /// since the pool last took it, or when none moved, one word the pool holds, given again as it
    /// took it. The bytes of the blocks the request gave up return at this `Advance` once no batch
    /// reads them (module documentation); every ledger takes any group's `Advance`, so one word
    /// is enough when none moved, and none is given while the pool holds no word (no batch of the
    /// deployment completed yet). `None` once the words are given; `held_too` is whether a word
    /// that did not move may still be given.
    fn again(&mut self, held_too: bool) -> Option<PoolInput> {
        let deployment = self.to.deployment;
        let mut held = None;
        let mut moved = None;
        'queues: for id in &self.order {
            let Some(served) = self.to.queues.get_mut(id) else {
                continue;
            };
            if served.broken {
                continue;
            }
            for (named, register, last) in &mut served.completed {
                let completed = served.pair.register(*register).load(Ordering::Acquire);
                if completed != *last {
                    *last = completed;
                    moved = Some((id.0, *named, completed));
                    break 'queues;
                }
                if held.is_none() && *last > 0 {
                    held = Some((id.0, *named, *last));
                }
            }
        }
        let (client, group, completed) = match moved {
            // The words are read again at the next input, until none moved.
            Some(word) => {
                self.busy = true;
                self.again = Some(false);
                word
            }
            None if held_too => held?,
            None => return None,
        };
        self.watch
            .acted(deployment, || Input::Completed(client, group, completed));
        Some(PoolInput::Advance {
            client,
            group,
            completed,
        })
    }

    /// Whether any live queue pair received a new `Lane::Hot` request or register publication
    /// since its last empty `Lane::Hot` probe in this turn, signalling maintenance to yield
    /// immediately so online traffic never waits behind background sweeps.
    fn any_hot_signal(&self) -> bool {
        self.order.iter().enumerate().any(|(idx, id)| {
            let Some(served) = self.to.queues.get(id) else {
                return false;
            };
            let baseline = self.maint_seen[idx];
            if served.broken || served.pair.signals() == baseline {
                return false;
            }
            let arrived = !served
                .pair
                .arm(Interest::HOT_RECORDS | Interest::REGISTERS, baseline);
            served.pair.disarm();
            arrived
        })
    }

    /// Whether any live queue pair has an unblocked request waiting at the front of
    /// [`Queue::deferred_hot`], signalling maintenance to yield and keeping the polling thread
    /// awake until it drains.
    fn any_ready_deferred(&self) -> bool {
        self.order.iter().any(|&id| {
            self.to
                .queues
                .get(&id)
                .is_some_and(|served| served.has_ready_deferred(id, self.to.outstanding))
        })
    }

    /// The next request on `lane` of the queue pair `queue` the pool takes: a reply consumes the
    /// token it names, and one that names nothing held is dropped. Any other request is taken and
    /// handed once the queue pair's words were read again ([`Turn::hand_taken`]); the trace
    /// keeps each record as the pool is handed it.
    fn request_on(&mut self, queue: usize, lane: Lane) -> Option<PoolInput> {
        let deployment = self.to.deployment;
        let id = *self.order.get(queue)?;
        loop {
            let served = self.to.queues.get_mut(&id)?;
            if served.broken {
                return None;
            }
            if lane == Lane::Hot {
                self.maint_seen[queue] = served.pair.signals();
            }
            match served.pair.next_request_on(lane, &mut self.record) {
                Ok(true) => {}
                Ok(false) => return None,
                Err(error) => {
                    tracing::warn!(deployment, scheduler = id.1, ?lane, %error, "an engine broke its submission queue; it is served no more");
                    served.broken = true;
                    return None;
                }
            }
            self.busy = true;
            let record = &self.record;
            match Request::decode(record) {
                Ok((_, request)) if Outstanding::replies(&request) => {
                    self.watch.acted(deployment, || {
                        Input::Request(id, usize::MAX, record.clone())
                    });
                    if let Request::Reply { question, .. } = &request {
                        let qid = service::span::pool_id(id.0, *question);
                        service::span::end(service::span::Stage::Question, qid);
                    }
                    match self.to.outstanding.reply_outcome(id, request) {
                        ReplyOutcome::Accepted(kind, input) => {
                            self.reply_kind = Some(kind);
                            return Some(input);
                        }
                        ReplyOutcome::Displaced => {
                            tracing::debug!(
                                deployment,
                                scheduler = id.1,
                                "dropped late allocator reply to a question displaced by lease takeover"
                            );
                        }
                        ReplyOutcome::Unknown => {
                            *self.to.refused = self.to.refused.saturating_add(1);
                            tracing::warn!(
                                deployment,
                                scheduler = id.1,
                                "a scheduler replied to nothing the buffer pool asked; the reply is dropped"
                            );
                        }
                    }
                }
                Ok((number, request)) => {
                    let li = lane_index(lane);
                    if number.0 == 0 || number.0 <= served.last_engine_id[li] {
                        let refused = Completion::Refused {
                            cause: Cause::Request,
                        };
                        let mut response = Vec::new();
                        refused.encode(number, &mut response);
                        served.push_pending(lane, response);
                        continue;
                    }
                    served.last_engine_id[li] = number.0;
                    let defer_hot = lane == Lane::Hot
                        && (!served.deferred_hot.is_empty()
                            || served.has_pending_set_target()
                            || matches!(request, Request::Import { .. })
                            || matches!(request, Request::SetTarget { arena, .. }
                                if self.to.outstanding.has_open_question_for(id, arena)));
                    if defer_hot {
                        served.deferred_hot.push_back((number, request));
                        continue;
                    }
                    return self.admit_request(queue, id, lane, number, request);
                }
                Err(error) => {
                    self.watch.acted(deployment, || {
                        Input::Request(id, usize::MAX, record.clone())
                    });
                    tracing::warn!(deployment, scheduler = id.1, ?lane, %error, "an engine submitted a record of no request");
                    if let Some(number) = storage::runtime::number(&self.record) {
                        let refused = Completion::Refused {
                            cause: Cause::Request,
                        };
                        let mut response = Vec::new();
                        refused.encode(number, &mut response);
                        served.push_pending(lane, response);
                    }
                }
            }
        }
    }
}

impl Backend<BufferPool> for Turn<'_> {
    fn perform(&mut self, output: Output) {
        self.account();
        let deployment = self.to.deployment;
        match self.to.carry(output) {
            None => {}
            Some(Output::StartTask { queue, request }) => self.started.push((queue, request)),
            Some(Output::StopTask { queue, request }) => self.stopped.push((queue, request)),
            Some(Output::Span(SpanEvent::Begin { trace, bytes })) => {
                service::span::bytes(service::span::Stage::Handoff, trace, bytes);
                service::span::begin(service::span::Stage::Handoff, trace);
            }
            Some(Output::Span(SpanEvent::End { trace })) => {
                service::span::end(service::span::Stage::Handoff, trace);
            }
            // The tick's response: whether it passed a task's deadline.
            Some(Output::Changed(late)) => self.late = Some(late),
            Some(Output::RegionCapLifted { client, .. }) => {
                if !self.cap_lifts.contains(&client) {
                    self.cap_lifts.push(client);
                }
            }
            Some(Output::FollowRemote {
                queue,
                request,
                lender,
            }) => self.follow_notices.push(Notice::FollowRemote {
                deployment: deployment.to_owned(),
                task: (queue, request),
                lender,
            }),
            Some(Output::StopFollowRemote { queue, request }) => {
                self.follow_notices.push(Notice::StopFollowRemote {
                    deployment: deployment.to_owned(),
                    task: (queue, request),
                });
            }
            Some(Output::FollowBatch {
                peer,
                client,
                owner,
                blocks,
            }) => self.follow_notices.push(Notice::FollowBatch {
                deployment: deployment.to_owned(),
                peer,
                session: client,
                owner,
                blocks,
            }),
            Some(Output::FollowEnded {
                peer,
                client,
                owner,
            }) => self.follow_notices.push(Notice::FollowEnded {
                deployment: deployment.to_owned(),
                peer,
                session: client,
                owner,
            }),
            Some(output) => {
                tracing::error!(
                    deployment,
                    ?output,
                    "the buffer pool gave a turn an output it carries out nowhere"
                );
            }
        }
    }

    fn wait(&mut self) -> Option<PoolInput> {
        self.account();
        let input = self.next_input();
        // The account's kinds: request, `completed` word, clock, and reply kinds
        // (`Answered` / `Migrated` / `Moved`).
        let kind = match &input {
            Some(PoolInput::Request { .. }) => Some(0),
            Some(PoolInput::Advance { .. }) => Some(1),
            Some(PoolInput::Tick(_)) => Some(2),
            Some(PoolInput::Reply(_)) => self.reply_kind.take().map(|rk| match rk {
                ReplyKind::Answered => 3,
                ReplyKind::Migrated => 4,
                ReplyKind::Moved => 5,
            }),
            _ => None,
        };
        self.timing = kind.map(|kind| (kind, Instant::now()));
        input
    }
}

impl Turn<'_> {
    /// Admits one wire request `(number, request)` into [`BufferPool`] with a freshly allocated
    /// strictly monotonic internal `pool_id`, recording its [`InFlight`] translation entry and
    /// staging it for [`Self::hand_taken`].
    fn admit_request(
        &mut self,
        queue: usize,
        id: QueueId,
        lane: Lane,
        number: RequestId,
        mut request: Request,
    ) -> Option<PoolInput> {
        let served = self.to.queues.get_mut(&id)?;
        let pool_id = RequestId(number.0.max(served.next_pool_id));
        served.next_pool_id = pool_id.0.saturating_add(1);
        let remaining = match &request {
            Request::Grow { items, .. } => items.len().max(1),
            _ => 1,
        };
        let mut finish_copy = None;
        if let Request::Finish { copy, .. } = &mut request
            && let Some(&pool_copy) = served.active_copies.get(&copy.0)
        {
            finish_copy = Some(copy.0);
            *copy = RequestId(pool_copy);
        }
        let set_target = matches!(&request, Request::SetTarget { .. });
        if let Request::Prefetch { class, .. } = &request {
            let tokens = self
                .session_class_tokens
                .get(&(id.0, *class))
                .copied()
                .unwrap_or(0);
            self.to.task_tokens.insert((id, pool_id), tokens);
        }
        served.in_flight.insert(
            pool_id.0,
            InFlight {
                lane,
                engine_id: number,
                remaining,
                finish_copy,
                set_target,
            },
        );
        let mut logged = Vec::new();
        request.encode(pool_id, &mut logged);
        let held = service::span::pool_id(id.0, pool_id.0);
        service::span::begin(service::span::Stage::Held, held);
        let budget = match (&request, lane) {
            (Request::List | Request::Evict { .. }, Lane::Cold) => 0,
            (Request::SetTarget { .. }, _) => 1,
            _ => usize::MAX,
        };
        let input = PoolInput::Request {
            queue: id,
            id: pool_id,
            request,
            budget,
        };
        self.taken = Some((queue, logged, input));
        self.hand_taken()
    }

    /// Releases the front online request of any queue's [`Queue::deferred_hot`] FIFO queue once
    /// it is no longer blocked behind an in-flight bounded shrinking `Request::SetTarget`, an open
    /// allocator upcall in [`Outstanding`], or the `Request::Import` it was submitted behind,
    /// strictly ahead of admitting further online submissions. A `Request::Import` at the front
    /// waits for [`Phase::Import`].
    fn next_ready_deferred(&mut self) -> Option<PoolInput> {
        for queue_idx in 0..self.order.len() {
            let id = self.order[queue_idx];
            let ready = self
                .to
                .queues
                .get(&id)
                .is_some_and(|served| served.has_ready_online(id, self.to.outstanding));
            if ready
                && let Some((number, request)) = self
                    .to
                    .queues
                    .get_mut(&id)
                    .and_then(|served| served.deferred_hot.pop_front())
            {
                self.busy = true;
                return self.admit_request(queue_idx, id, Lane::Hot, number, request);
            }
        }
        None
    }

    /// Whether any live queue pair has an unblocked `Request::Import` waiting at the front of
    /// [`Queue::deferred_hot`].
    fn any_ready_import(&self) -> bool {
        self.order.iter().any(|&id| {
            self.to
                .queues
                .get(&id)
                .is_some_and(|served| served.has_ready_import(id, self.to.outstanding))
        })
    }

    /// Admits the `Request::Import` waiting unblocked at the front of a queue's
    /// [`Queue::deferred_hot`], looking round-robin from [`Self::import_cursor`] so the importing
    /// queue pairs take turns; `None` when no import waits.
    fn next_import(&mut self) -> Option<PoolInput> {
        let queues = self.order.len();
        for checked in 0..queues {
            let queue_idx = (self.import_cursor + checked) % queues;
            let id = self.order[queue_idx];
            let waits = self
                .to
                .queues
                .get(&id)
                .is_some_and(|served| served.has_ready_import(id, self.to.outstanding));
            if waits
                && let Some((number, request)) = self
                    .to
                    .queues
                    .get_mut(&id)
                    .and_then(|served| served.deferred_hot.pop_front())
            {
                self.busy = true;
                self.import_cursor = (queue_idx + 1) % queues;
                return self.admit_request(queue_idx, id, Lane::Hot, number, request);
            }
        }
        None
    }

    /// The turn's next input: the `completed` words that moved, the replies and online requests
    /// on the submission queues, each that gave up blocks followed by a word given again, a
    /// waiting import once no online request is left, then the clock.
    fn next_input(&mut self) -> Option<PoolInput> {
        self.settle();
        if let Some(held_too) = self.again.take()
            && let Some(input) = self.again(held_too)
        {
            return Some(input);
        }
        if self.taken.is_some() {
            return self.hand_taken();
        }
        if let Some(input) = self.next_ready_deferred() {
            return Some(input);
        }
        loop {
            match self.phase {
                Phase::Registers { queue, group } => {
                    if let Some(input) = self.register(queue, group) {
                        return Some(input);
                    }
                    self.phase = if queue < self.order.len() {
                        Phase::Registers {
                            queue: queue + 1,
                            group: 0,
                        }
                    } else if self.order.is_empty() {
                        Phase::Clock
                    } else {
                        Phase::HotRequests {
                            queue: 0,
                            any_in_pass: false,
                        }
                    };
                }
                Phase::HotRequests { queue, any_in_pass } => {
                    let hot_deadline = self.hot_deadline;
                    let hot_budget_ok = || Instant::now() < hot_deadline;
                    if let Some(input) = self.request_on(queue, Lane::Hot) {
                        let next = queue + 1;
                        self.phase = if next < self.order.len() {
                            Phase::HotRequests {
                                queue: next,
                                any_in_pass: true,
                            }
                        } else if hot_budget_ok() {
                            Phase::HotRequests {
                                queue: 0,
                                any_in_pass: false,
                            }
                        } else {
                            Phase::Import { online: true }
                        };
                        return Some(input);
                    }
                    let next = queue + 1;
                    self.phase = if next < self.order.len() {
                        Phase::HotRequests {
                            queue: next,
                            any_in_pass,
                        }
                    } else if any_in_pass && hot_budget_ok() {
                        Phase::HotRequests {
                            queue: 0,
                            any_in_pass: false,
                        }
                    } else {
                        Phase::Import {
                            online: any_in_pass,
                        }
                    };
                }
                Phase::Import { online } => {
                    let within_budget = Instant::now() < self.hot_deadline;
                    if (within_budget || !self.imported)
                        && let Some(input) = self.next_import()
                    {
                        // The passes resume after the import, for the online requests that
                        // arrived while the pool worked on it.
                        self.imported = true;
                        self.phase = Phase::HotRequests {
                            queue: 0,
                            any_in_pass: false,
                        };
                        return Some(input);
                    }

                    // The cold lane waits for a turn whose hot lane drained: one that took no
                    // online request in its last pass and leaves no import waiting.
                    self.phase = if online || self.any_ready_import() {
                        Phase::Clock
                    } else {
                        Phase::ColdRequests { checked: 0 }
                    };
                }
                Phase::ColdRequests { checked } => {
                    if checked >= self.order.len() {
                        self.phase = Phase::Clock;
                        continue;
                    }
                    let queue = (self.cold_cursor + checked) % self.order.len();
                    if let Some(input) = self.request_on(queue, Lane::Cold) {
                        self.next_cold_cursor = (queue + 1) % self.order.len();
                        self.phase = Phase::Clock;
                        return Some(input);
                    }
                    self.phase = Phase::ColdRequests {
                        checked: checked + 1,
                    };
                }
                Phase::Clock => {
                    self.phase = Phase::Done;
                    return Some(PoolInput::Tick(self.now));
                }
                Phase::Done => return None,
            }
        }
    }
}

impl Queue {
    /// Writes pending hot and cold completions to their respective completion rings in order,
    /// independently per lane so a full `ColdComp` never blocks `HotComp`.
    fn flush(&mut self, deployment: &str, queue: QueueId) {
        Self::flush_lane(
            &mut self.pair,
            &mut self.pending_hot,
            &mut self.broken,
            Lane::Hot,
            deployment,
            queue,
        );
        Self::flush_lane(
            &mut self.pair,
            &mut self.pending_cold,
            &mut self.broken,
            Lane::Cold,
            deployment,
            queue,
        );
    }

    fn flush_lane(
        pair: &mut QueuePair,
        pending: &mut VecDeque<Vec<u8>>,
        broken: &mut bool,
        lane: Lane,
        deployment: &str,
        queue: QueueId,
    ) {
        while let Some(record) = pending.front() {
            if *broken {
                return;
            }
            if record.len() > pair.max_record_on(lane) {
                tracing::warn!(
                    deployment,
                    scheduler = queue.1,
                    ?lane,
                    bytes = record.len(),
                    "a completion is longer than its ring holds; its request is refused"
                );
                let Some(id) = storage::runtime::number(record) else {
                    pending.pop_front();
                    continue;
                };
                let mut refused = Vec::new();
                Completion::Refused {
                    cause: Cause::Request,
                }
                .encode(id, &mut refused);
                pending[0] = refused;
                continue;
            }
            match pair.complete_on(lane, record) {
                Ok(true) => {
                    pending.pop_front();
                }
                Ok(false) => return,
                Err(error) => {
                    tracing::warn!(deployment, scheduler = queue.1, ?lane, %error, "an engine broke its completion queue; it is served no more");
                    *broken = true;
                }
            }
        }
    }
}

impl Deployment {
    /// Writes out buffered trace entries once the polling thread has no work to do.
    pub(super) fn flush_watch(&mut self, deployment: &str) {
        self.watch.flush(deployment);
    }

    /// The snapshot a handover's successor restores while this process goes on serving: the
    /// pool's image in image format `format`, which the successor reads, from which the pool's
    /// log records every input the thread acts on until the log is closed at the boundary
    /// ([`Deployment::close_log`]). The completions the pool produced are delivered to their
    /// queue pairs first, so the image holds none of the predecessor's outputs. A snapshot taken
    /// again starts the log again from it. `None`, starting no log, while the pool is in a state
    /// `format` cannot state (`hlse_core::buffer_pool::Snapshot::express`): a later input of
    /// the pool leaves it.
    ///
    /// # Errors
    ///
    /// Fails when the pool has no snapshot ([`BufferPool::snapshot`]) or it cannot be encoded.
    pub(super) fn snapshot(
        &mut self,
        deployment: &str,
        format: u32,
    ) -> io::Result<Option<Vec<u8>>> {
        self.drain_maintenance(deployment);
        self.deliver(deployment);
        let Some(image) = crate::buffer_pool::serde_image::to_vec(&self.pool, format)
            .map_err(io::Error::other)?
        else {
            return Ok(None);
        };
        self.watch.log = Some(Log::start(&self.pool));
        self.watch.log_failed = false;
        Ok(Some(image))
    }

    /// The inputs the pool's log recorded since the snapshot or the last batch taken; empty while
    /// no snapshot started a log.
    pub(super) fn take_log(&mut self) -> Vec<u8> {
        self.watch.log.as_mut().map(Log::take).unwrap_or_default()
    }

    /// Closes the pool's log at the boundary: the inputs since the last batch taken, the tick the
    /// pool was told last among them ([`Log::close`]). The pool is recorded no more.
    ///
    /// # Errors
    ///
    /// Fails when no snapshot started a log, or the log could not record an input.
    pub(super) fn close_log(&mut self, deployment: &str) -> io::Result<Vec<u8>> {
        let failed = std::mem::take(&mut self.watch.log_failed);
        match self.watch.log.take() {
            Some(log) => log.close(),
            None if failed => Err(io::Error::other(format!(
                "the log of {deployment}'s buffer pool failed to record an input"
            ))),
            None => Err(io::Error::other(format!(
                "no snapshot of {deployment}'s buffer pool started a log"
            ))),
        }
    }

    /// Ends the pool's log without a boundary: the handover that started it ended.
    pub(super) fn drop_log(&mut self) {
        self.watch.log = None;
        self.watch.log_failed = false;
    }

    /// Bounds the tasks this deployment's pool starts from now on (`PoolInput::SetDeadlines`)
    /// and updates the per-turn maintenance time slice (`ServerSettings::transfer_chunk()`).
    pub(super) fn set_deadlines(
        &mut self,
        transfer: Duration,
        put: Duration,
        maintenance_slice: Duration,
    ) {
        let transfer_ns = u64::try_from(transfer.as_nanos()).unwrap_or(u64::MAX);
        let put_ns = u64::try_from(put.as_nanos()).unwrap_or(u64::MAX);
        Machine::take(
            &mut self.pool,
            PoolInput::SetDeadlines {
                transfer_ns,
                put_ns,
            },
        );
        self.maintenance_slice = maintenance_slice;
    }

    /// Starts recording this pool's trace in `trace` from its current image after delivering
    /// pending completions to its queue pairs.
    pub(super) fn rewatch(&mut self, deployment: &str, trace: Option<&Path>) {
        // A trace starts from the pool's image, which is made once any pending maintenance and
        // outputs for the queue pairs were drained.
        self.drain_maintenance(deployment);
        self.deliver(deployment);
        self.watch = Watch::new(deployment, &self.pool, trace);
    }

    /// Whether any live queue pair has an unblocked request waiting at the front of
    /// [`Queue::deferred_hot`].
    fn has_ready_deferred(&self) -> bool {
        self.queues
            .iter()
            .any(|(&id, served)| served.has_ready_deferred(id, &self.outstanding))
    }

    /// Arms every live queue pair of this deployment for sleep ([`QueuePair::arm`]) using exact
    /// per-lane 2-sided interest bits; returns `false` as soon as an engine published work since
    /// the turn looked, bounded maintenance work remains queued, or a deferred hot request is
    /// ready to run.
    pub(super) fn arm_queues(&self) -> bool {
        if self.pool.has_pending_maintenance() || self.has_ready_deferred() {
            return false;
        }
        for served in self.queues.values().filter(|served| !served.broken) {
            let mut interest = Interest::HOT_RECORDS | Interest::COLD_RECORDS | Interest::REGISTERS;
            if !served.pending_hot.is_empty() {
                interest |= Interest::HOT_ROOM;
            }
            if !served.pending_cold.is_empty() {
                interest |= Interest::COLD_ROOM;
            }
            if !served.pair.arm(interest, served.seen) {
                return false;
            }
        }
        true
    }

    /// Doorbell file descriptors of this deployment's live queue pairs.
    pub(super) fn doorbell_fds(&self) -> impl Iterator<Item = RawFd> + '_ {
        self.queues
            .values()
            .filter(|served| !served.broken)
            .map(|served| served.pair.doorbell().as_raw_fd())
    }

    /// Withdraws sleep declarations and drains doorbells on every live queue pair.
    pub(super) fn disarm_and_drain(&self) {
        for served in self.queues.values().filter(|served| !served.broken) {
            served.pair.disarm();
            served.pair.drain();
        }
    }

    /// Earliest deadline of a task in this pool on the host's monotonic clock.
    pub(super) fn next_deadline(&self) -> Option<u64> {
        self.pool.next_deadline()
    }

    /// Grants the run of segments `grant` states to the memory space of the region `region`
    /// ([`BufferPool::grant_segments`]), all of them or none, and records its epoch as each
    /// entry's granter, and whether this host's ledger holds the granting epoch's storage for it.
    ///
    /// Entries in the way of the run, of one of its segments or over any of its units, that
    /// nothing live holds leave the space first ([`Self::orphaned`]): an engine that ended without
    /// withdrawing what it granted leaves such entries, and a grant over them is the first to
    /// meet them. The granting epoch's own storage does not hold them: its ranks created the
    /// segments' storage before the grant, under the segments' names. An entry a live epoch
    /// granted or holds storage for stays, and the pool refuses the run naming it.
    ///
    /// The region's table is read once for the whole run, so a run of `k` segments into a table
    /// of `n` entries costs `O(n + k log k)` here besides the pool's own grant.
    pub(super) fn grant(
        &mut self,
        deployment: &str,
        region: &str,
        grant: Grant,
        holders: &Holders<'_>,
    ) -> Result<Vec<Notice>, String> {
        let Grant { epoch, first, run } = grant;
        let number = self
            .pool
            .region_number(region)
            .ok_or_else(|| format!("no session of {deployment} stated a region {region}"))?;

        // The run covers its units from `first` to `end`; a run past the numbering's u32 the
        // pool refuses, and the entries up to its end are those in its way.
        let end = run
            .iter()
            .fold(first, |end, &(_, units)| end.saturating_add(units));
        let named: BTreeSet<Segment> = run.iter().map(|&(segment, _)| segment).collect();
        let table = self.pool.segments_of(number);
        self.reclaim_tail(
            deployment,
            region,
            &table,
            holders,
            Some(epoch),
            |other, from, count| {
                named.contains(&other) || (from < end && first < from.saturating_add(count))
            },
        );

        // The grant is made on behalf of the granting epoch, by the function a handover's replay
        // acts on its record with; the record states that epoch and the pool's response, which a
        // replay holds its own to.
        let granted = log::grant(&mut self.pool, region, first, &run, Some(epoch));
        let input = || {
            let response = granted.clone();
            Input::Grant(region.to_owned(), first, run.clone(), Some(epoch), response)
        };
        self.watch.acted(deployment, input);
        if granted.is_ok() {
            for &(segment, _) in &run {
                let entry = (region.to_owned(), segment);
                if holders.holds(segment, epoch) {
                    self.seen.insert(entry.clone());
                }
                self.granted.insert(entry, epoch);
            }
        }
        granted?;
        self.blocked_tails.remove(region);
        Ok(self.deliver(deployment))
    }

    /// See [`BufferPool::withdraw_segment`], for the region `region` of this deployment's pool:
    /// on behalf of epoch `by_epoch`, or of no epoch when the server reclaims an entry nothing
    /// live holds.
    pub(super) fn withdraw(
        &mut self,
        deployment: &str,
        region: &str,
        segment: Segment,
        by_epoch: Option<u64>,
    ) -> Result<(), String> {
        if self.pool.region_number(region).is_none() {
            return Err(format!(
                "no session of {deployment} stated a region {region}"
            ));
        }
        // The function a handover's replay acts on the record with; the record states the epoch.
        let withdrawn = log::withdraw(&mut self.pool, region, segment, by_epoch);
        let input = || Input::Withdraw(region.to_owned(), segment, by_epoch, withdrawn.clone());
        self.watch.acted(deployment, input);
        if withdrawn.is_ok() {
            self.blocked_tails.remove(region);
            let entry = (region.to_owned(), segment);
            self.granted.remove(&entry);
            self.seen.remove(&entry);
        }
        withdrawn
    }

    pub(super) fn cached_blocks(
        &self,
        client: ClientId,
        pages: storage::protocol::TailPages,
    ) -> Vec<storage::protocol::CachedBlock> {
        pages.resolve(&self.pool, client)
    }

    /// The authoritative segment table, active-writer peer mapped cap, and open session count of
    /// `region` in this deployment's pool.
    pub(super) fn segments(
        &self,
        deployment: &str,
        region: &str,
        caller: Option<ClientId>,
        caller_epoch: u64,
    ) -> Result<(::storage::runtime::Segments, Option<u32>, u32), String> {
        let number = self
            .pool
            .region_number(region)
            .ok_or_else(|| format!("no session of {deployment} stated a region {region}"))?;
        let (segments, peer_mapped_units, sessions) =
            self.pool.region_peer_state(caller, caller_epoch, number);
        // Host regions carry no device segment table; surface their live active unit count via
        // the second tuple slot so callers can detect host-region growth before invoking
        // `attach_host`.
        let reported_units = if segments.is_empty() && peer_mapped_units.is_none() {
            self.host_units.get(region).copied()
        } else {
            peer_mapped_units
        };
        Ok((segments, reported_units, sessions))
    }

    /// Whether this host's ledger sees the storage of the region whose table is `table`: it
    /// holds storage for an entry of the table. Every rank that maps a region holds its part of
    /// each entry's segment, so a host with a rank of the region sees the storage of every entry
    /// something holds; a host whose ledger holds none of them has no rank of the region, and
    /// the region's storage lies in other hosts' ledgers.
    fn sees(table: &[(Segment, u32, u32)], holders: &Holders<'_>) -> bool {
        table.iter().any(|&(segment, _, _)| holders.stored(segment))
    }

    /// Whether nothing live holds the entry `segment` of the region `region`'s table, `sees`
    /// telling whether this host's ledger sees the region's storage ([`Self::sees`]).
    ///
    /// Nothing live holds it when no live epoch of `holders` granted it, no live epoch other than
    /// `except` holds storage for its segment, and this host can tell: its ledger held the
    /// granting epoch's storage for the entry at the grant, or it sees the region's storage now.
    /// Such an entry states memory that nothing backs, or that only an epoch about to grant it
    /// again backs, and its units must not reach a block. An entry whose storage only other
    /// hosts' ledgers could hold is never judged unheld here, whether or not its granter is
    /// known.
    fn orphaned(
        &self,
        (region, sees): (&str, bool),
        segment: Segment,
        holders: &Holders<'_>,
        except: Option<u64>,
    ) -> bool {
        let entry = (region.to_owned(), segment);
        if !sees && !self.seen.contains(&entry) {
            return false;
        }
        let granted_live = self
            .granted
            .get(&entry)
            .is_some_and(|epoch| holders.live(*epoch));
        !granted_live && !holders.held_live(segment, except)
    }

    /// Withdraw only a contiguous suffix of unowned segments. A live or occupied tail blocks
    /// earlier withdrawals because a successor maps the remaining entries by their original unit numbers.
    fn reclaim_tail(
        &mut self,
        deployment: &str,
        region: &str,
        table: &[(Segment, u32, u32)],
        holders: &Holders<'_>,
        except: Option<u64>,
        eligible: impl Fn(Segment, u32, u32) -> bool,
    ) {
        let sees = Self::sees(table, holders);
        for &(segment, first, units) in table.iter().rev() {
            if !eligible(segment, first, units)
                || !self.orphaned((region, sees), segment, holders, except)
            {
                break;
            }
            let granter = self.granted.get(&(region.to_owned(), segment)).copied();
            if let Err(refusal) = self.withdraw(deployment, region, segment, None) {
                self.blocked_tails.insert(region.to_owned(), segment);
                let occupants = self
                    .pool
                    .region_number(region)
                    .map(|number| self.pool.tail_occupants(number, segment));
                tracing::warn!(
                    ?occupants,
                    deployment,
                    region,
                    epoch = segment.epoch,
                    ordinal = segment.ordinal,
                    ?granter,
                    %refusal,
                    "a table entry that nothing live holds stays in its memory space"
                );
                break;
            }
            tracing::info!(
                deployment,
                region,
                epoch = segment.epoch,
                ordinal = segment.ordinal,
                ?granter,
                "a table entry that nothing live holds left its memory space"
            );
        }
    }

    /// Each table retires its own suffix independently of occupied tails in other regions.
    pub(super) fn reclaim(&mut self, deployment: &str, holders: &Holders<'_>) {
        // The pool numbers its regions from 0 without gaps; a number it gives no region names
        // none. Each region's table is read after the withdrawals of the regions before it, so a
        // space two regions share is withdrawn from once.
        for number in 0..=u8::MAX {
            let region = self.pool.region_name(number).to_owned();
            if region.is_empty() {
                return;
            }
            let table = self.pool.segments_of(number);
            self.reclaim_tail(deployment, &region, &table, holders, None, |_, _, _| true);
        }
    }

    /// Opens an engine's session with this deployment's pool ([`BufferPool::admit`]) and creates a
    /// queue pair per scheduler.
    pub(super) fn open(
        &mut self,
        deployment: &str,
        open: &Open,
    ) -> Result<(ClientId, Opened, Vec<OwnedFd>), String> {
        let client = self.next;
        let admitted = match log::step(
            &mut self.pool,
            PoolInput::Admit {
                client,
                open: open.clone(),
            },
        ) {
            Some(Output::Admitted(result)) => result,
            other => unreachable!("Admit always responds with Admitted, got {other:?}"),
        };
        let response = admitted.as_ref().map(|_| ()).map_err(Clone::clone);
        let input = || Input::Open(client, open.clone(), response);
        self.watch.acted(deployment, input);
        let regions = admitted?;
        self.next += 1;
        // The version every record to the session's queue pairs is written in. `admit` refuses
        // a window that shares no version with this build's, so an admitted session has one.
        let version = match open.agree(VERSIONS) {
            Ok(version) => version,
            Err(refusal) => {
                Machine::take(&mut self.pool, PoolInput::Close { client, budget: 0 });
                self.watch.acted(deployment, || Input::Close(client, 0));
                return Err(refusal);
            }
        };

        let mut registers = Vec::with_capacity(open.schedulers.len());
        let mut descriptors = Vec::with_capacity(open.schedulers.len() * QueueDescriptors::COUNT);
        let mut queues = Vec::with_capacity(open.schedulers.len());
        for (index, groups) in open.schedulers.iter().enumerate() {
            let completed: Vec<u32> = (0..groups.len() as u32).collect();
            let made = QueuePair::create(RING_BYTES, groups.len()).and_then(|pair| {
                let descriptors = pair.duplicate()?;
                Ok((pair, descriptors))
            });
            let (pair, pair_descriptors) = match made {
                Ok(made) => made,
                Err(error) => {
                    Machine::take(&mut self.pool, PoolInput::Close { client, budget: 0 });
                    self.watch.acted(deployment, || Input::Close(client, 0));
                    return Err(format!("a queue pair cannot be made: {error}"));
                }
            };
            descriptors.extend(pair_descriptors.into_array());
            queues.push((
                (client, index as u16),
                Queue {
                    pair,
                    seen: Signals::default(),
                    completed: groups
                        .iter()
                        .zip(&completed)
                        .map(|(group, register)| (*group, *register as usize, 0))
                        .collect(),
                    pending_hot: VecDeque::new(),
                    pending_cold: VecDeque::new(),
                    broken: false,
                    version,
                    last_engine_id: [0; 2],
                    next_pool_id: 1,
                    in_flight: BTreeMap::new(),
                    active_copies: BTreeMap::new(),
                    deferred_hot: VecDeque::new(),
                },
            ));
            registers.push(Registers { completed });
        }
        self.queues.extend(queues);
        // Record exact per-block token counts declared by each class (`Context::Appended`) so
        // remote prefetch completions never hardcode a block size.
        for (idx, class) in open.classes.iter().enumerate() {
            let tokens = match class.context {
                Some(Context::Appended { positions }) => {
                    u16::try_from(positions).unwrap_or(u16::MAX)
                }
                _ => 0,
            };
            if let Ok(class_id) = u8::try_from(idx) {
                self.session_class_tokens.insert((client, class_id), tokens);
            }
        }
        // A region the session names is no longer retiring: the pool reopened it.
        for (region, &(_, units)) in open.regions.iter().zip(&regions) {
            self.retiring.remove(&region.name);
            if region.tier == ::storage::runtime::Medium::Host {
                self.host_units.insert(region.name.clone(), units);
            }
        }
        let segments: Vec<::storage::runtime::Segments> = regions
            .iter()
            .map(|(number, _)| self.pool.segments_of(*number))
            .collect();
        let limits = regions
            .iter()
            .map(|(number, _)| self.pool.limit_of(*number))
            .collect();
        tracing::info!(
            deployment,
            epoch = open.epoch,
            trial = open.trial,
            session = client,
            schedulers = open.schedulers.len(),
            "an engine opened its session with the buffer pool"
        );
        Ok((
            client,
            Opened {
                regions,
                segments,
                limits,
                registers,
                session: client,
                version: Some(version),
                // The server states its transports ([`super::super::Sessions::open`]).
                transports: Vec::new(),
            },
            descriptors,
        ))
    }

    /// Ends the session `client` of this deployment's pool and drops its queue pairs
    /// ([`BufferPool::end`]). Returns whether it was open along with any cap-lift notices.
    pub(super) fn close(&mut self, deployment: &str, client: ClientId) -> (bool, Vec<Notice>) {
        let Some(epoch) = self.pool.epoch(client) else {
            return (false, Vec::new());
        };
        // What the pool produced goes out first: the session's own
        // completions leave with its queue pairs, the others' are kept.
        let mut notices = self.deliver(deployment);
        Machine::take(&mut self.pool, PoolInput::Close { client, budget: 0 });
        self.watch.acted(deployment, || Input::Close(client, 0));
        self.queues.retain(|queue, _| queue.0 != client);
        self.session_class_tokens
            .retain(|&(session, _), _| session != client);
        self.task_tokens.retain(|&(queue, _), _| queue.0 != client);
        // The questions the pool asked the session's allocators as it closed are held with the
        // others; the session's then go unanswered and its moves end unfinished, which the
        // trace's close states. Flush any completions produced while settling those unanswered
        // questions and unfinished moves immediately so surviving sessions wake without waiting
        // for a later poll tick.
        notices.extend(self.deliver(deployment));
        for input in self.outstanding.close(client) {
            Machine::take(&mut self.pool, input);
        }
        notices.extend(self.deliver(deployment));
        for (queue, served) in &mut self.queues {
            served.flush(deployment, *queue);
        }
        tracing::info!(
            deployment,
            epoch,
            session = client,
            "a session with the buffer pool closed"
        );
        (true, notices)
    }

    /// Retires the host region `region` of this deployment's pool ([`BufferPool::retire_region`]).
    pub(super) fn retire_region(&mut self, deployment: &str, region: &str) -> bool {
        let Some(number) = self.pool.region_number(region) else {
            return true;
        };
        let retired = match log::step(
            &mut self.pool,
            PoolInput::RetireRegion {
                region: number,
                budget: 0,
            },
        ) {
            Some(Output::Changed(retired)) => retired,
            other => unreachable!("RetireRegion always responds with Changed, got {other:?}"),
        };
        self.watch
            .acted(deployment, || Input::RetireRegion(region.to_owned(), 0));
        // Evictions in a device arena would ask its allocator; a host region's give back units.
        self.deliver(deployment);
        if retired {
            self.retiring.remove(region);
            self.host_units.remove(region);
        } else {
            self.retiring.insert(region.to_owned());
        }
        tracing::info!(
            deployment,
            region,
            retired,
            "a host region no session names retires"
        );
        retired
    }

    /// Attaches a temporary switch host region to open session `client`
    /// ([`BufferPool::attach_host`]), returning `(region_number, active_units, pool_limit_units)`.
    pub(super) fn attach_host(
        &mut self,
        deployment: &str,
        client: ClientId,
        attach: &storage::runtime::HostAttachment,
    ) -> Result<(u8, u32, u32), String> {
        let attached = match log::step(
            &mut self.pool,
            PoolInput::AttachHost {
                client,
                attach: attach.clone(),
            },
        ) {
            Some(Output::HostAttached(result)) => result?,
            other => unreachable!("AttachHost always responds with HostAttached, got {other:?}"),
        };
        let limit = self.pool.limit_of(attached.0);
        self.watch
            .acted(deployment, || Input::AttachHost(client, attach.clone()));
        self.retiring.remove(&attach.region.name);
        self.host_units
            .insert(attach.region.name.clone(), attached.1);
        self.deliver(deployment);
        tracing::info!(
            deployment,
            session = client,
            region = attach.region.name,
            number = attached.0,
            units = attached.1,
            limit,
            "attached a temporary host region to an open session"
        );
        Ok((attached.0, attached.1, limit))
    }

    /// Reserves `units` free units of host region `region` for the stores of one reclaim of open
    /// session `client` ([`BufferPool::reserve_host`]). When fewer free units are unreserved and
    /// the units the reservation lacks are at most `grow`, the units this host admitted, the
    /// region first grows by exactly them ([`BufferPool::grow_host`]) and the reservation is asked
    /// again: in one turn of the pool, so no store that names no reservation takes the grown
    /// units first. Returns the pool's answer and the region's active units after it.
    pub(super) fn reserve_host(
        &mut self,
        deployment: &str,
        client: ClientId,
        region: &str,
        (units, grow): (u32, u32),
    ) -> Result<(Reserved, u32), String> {
        let number = self
            .pool
            .region_number(region)
            .ok_or_else(|| format!("no session of {deployment} stated a region {region}"))?;
        let mut reserved = match log::step(
            &mut self.pool,
            PoolInput::ReserveHost {
                client,
                region: number,
                units,
            },
        ) {
            Some(Output::HostReserved(result)) => result?,
            other => unreachable!("ReserveHost always responds with HostReserved, got {other:?}"),
        };
        self.watch.acted(deployment, || {
            Input::ReserveHost(client, region.to_owned(), units)
        });
        if let Reserved::Short(unreserved) = reserved
            && units - unreserved <= grow
        {
            let lacking = units - unreserved;
            let grown = match log::step(
                &mut self.pool,
                PoolInput::GrowHost {
                    client,
                    region: number,
                    units: lacking,
                },
            ) {
                Some(Output::HostGrown(grown)) => grown,
                other => unreachable!("GrowHost always responds with HostGrown, got {other:?}"),
            };
            self.watch.acted(deployment, || {
                Input::GrowHost(client, region.to_owned(), lacking)
            });
            if grown == lacking {
                reserved = match log::step(
                    &mut self.pool,
                    PoolInput::ReserveHost {
                        client,
                        region: number,
                        units,
                    },
                ) {
                    Some(Output::HostReserved(result)) => result?,
                    other => {
                        unreachable!("ReserveHost always responds with HostReserved, got {other:?}")
                    }
                };
                self.watch.acted(deployment, || {
                    Input::ReserveHost(client, region.to_owned(), units)
                });
            }
        }
        let active = self.pool.units_of(number);
        self.host_units.insert(region.to_owned(), active);
        self.deliver(deployment);
        tracing::info!(
            deployment,
            session = client,
            region,
            units,
            grow,
            ?reserved,
            active,
            "reserved host region units for a reclaim's stores"
        );
        Ok((reserved, active))
    }

    /// Ends reservation `reservation` of open session `client` ([`BufferPool::end_reservation`]),
    /// returning the units it still held; `None` when it ended already.
    pub(super) fn end_reservation(
        &mut self,
        deployment: &str,
        client: ClientId,
        reservation: u64,
    ) -> Option<u32> {
        let left = match log::step(
            &mut self.pool,
            PoolInput::EndReservation {
                client,
                reservation,
            },
        ) {
            Some(Output::ReservationEnded(left)) => left,
            other => {
                unreachable!("EndReservation always responds with ReservationEnded, got {other:?}")
            }
        };
        self.watch
            .acted(deployment, || Input::EndReservation(client, reservation));
        self.deliver(deployment);
        tracing::info!(
            deployment,
            session = client,
            reservation,
            ?left,
            "ended a reservation of host region units"
        );
        left
    }

    /// Detaches host region `region` from open session `client` ([`BufferPool::detach_host`]).
    /// Returns `(retired, unnamed)`.
    pub(super) fn detach_host(
        &mut self,
        deployment: &str,
        client: ClientId,
        region: &str,
    ) -> (bool, bool) {
        let Some(number) = self.pool.region_number(region) else {
            return (true, true);
        };
        let (retired, unnamed) = match log::step(
            &mut self.pool,
            PoolInput::DetachHost {
                client,
                region: number,
                budget: 0,
            },
        ) {
            Some(Output::HostDetached { retired, unnamed }) => (retired, unnamed),
            other => unreachable!("DetachHost always responds with HostDetached, got {other:?}"),
        };
        self.watch.acted(deployment, || {
            Input::DetachHost(client, region.to_owned(), 0)
        });
        self.deliver(deployment);
        if unnamed {
            if retired {
                self.retiring.remove(region);
                self.host_units.remove(region);
            } else {
                self.retiring.insert(region.to_owned());
            }
        }
        tracing::info!(
            deployment,
            session = client,
            region,
            retired,
            unnamed,
            "detached a host region from an open session"
        );
        (retired, unnamed)
    }

    /// Collects [`Notice::HostRegionRetired`] notices for each retiring host region that is now
    /// retired and removes it from the retiring set.
    pub(super) fn take_retired(&mut self, deployment: &str) -> Vec<Notice> {
        let pool = &self.pool;
        // Check after the pool has processed releases, as for host region retirement.
        // Notify once when the tail clears. The main loop then scans with the current set of holders.
        let mut freed = false;
        self.blocked_tails.retain(|region, segment| {
            let Some(number) = pool.region_number(region) else {
                return false;
            };
            let ready = pool.tail_free(number, *segment);
            freed |= ready;
            !ready
        });
        let done: Vec<String> = self
            .retiring
            .iter()
            .filter(|region| {
                pool.region_number(region)
                    .is_none_or(|number| pool.retired(number))
            })
            .cloned()
            .collect();
        done.into_iter()
            .map(|region| {
                self.retiring.remove(&region);
                self.host_units.remove(&region);
                Notice::HostRegionRetired {
                    deployment: deployment.to_owned(),
                    region,
                }
            })
            .chain(freed.then(|| Notice::TailFreed {
                deployment: deployment.to_owned(),
            }))
            .collect()
    }

    /// Whether the host region `region` of this deployment's pool is retired.
    pub(super) fn still_retired(&self, region: &str) -> bool {
        self.pool
            .region_number(region)
            .is_none_or(|number| self.pool.retired(number))
    }

    /// Commits the update of an epoch on trial ([`BufferPool::commit_update`]).
    ///
    /// Runs synchronously over `trial_keys` (`O(|trial_keys|)`, `O(1)` when no trial entries
    /// exist) and delivers emitted outputs before returning, upholding the atomic publish barrier
    /// so any subsequent `Lane::Hot` `Request::Pin` from another epoch immediately observes the
    /// newly published entries without racing background maintenance slices.
    pub(super) fn commit_update(&mut self, deployment: &str, epoch: u64) -> Vec<Notice> {
        Machine::take(&mut self.pool, PoolInput::CommitUpdate(epoch));
        self.watch.acted(deployment, || Input::Publish(epoch));
        self.deliver(deployment)
    }

    /// Rolls back the update of an epoch on trial (`PoolInput::RollBack`).
    pub(super) fn roll_back(&mut self, deployment: &str, epoch: u64) {
        Machine::take(&mut self.pool, PoolInput::RollBack { epoch, budget: 0 });
        self.watch.acted(deployment, || Input::RollBack(epoch, 0));
    }

    /// Marks the next key of a task done (`PoolInput::Done`).
    pub(super) fn done(&mut self, deployment: &str, task: (QueueId, RequestId), tokens: u16) {
        Machine::take(
            &mut self.pool,
            PoolInput::Done {
                queue: task.0,
                request: task.1,
                tokens,
            },
        );
        self.watch.acted(deployment, || Input::Done(task, tokens));
    }

    /// Marks a task ended (`PoolInput::Ended`).
    pub(super) fn ended(&mut self, deployment: &str, task: (QueueId, RequestId), ok: bool) {
        self.task_tokens.remove(&task);
        Machine::take(
            &mut self.pool,
            PoolInput::Ended {
                queue: task.0,
                request: task.1,
                ok,
            },
        );
        self.watch.acted(deployment, || Input::Ended(task, ok));
    }

    /// Marks a task's executor lost (`PoolInput::Lost`).
    pub(super) fn lost(&mut self, deployment: &str, task: (QueueId, RequestId)) {
        self.task_tokens.remove(&task);
        Machine::take(
            &mut self.pool,
            PoolInput::Lost {
                queue: task.0,
                request: task.1,
            },
        );
        self.watch.acted(deployment, || Input::Lost(task));
    }

    /// Records that `peer`'s connection closed (`PoolInput::BorrowerGone`) and returns the
    /// revocations asked for this deployment.
    pub(super) fn peer_gone(&mut self, deployment: &str, peer: u64) -> Vec<(String, Revoke)> {
        let revocations = log::step_borrower_gone(&mut self.pool, peer);
        self.watch.acted(deployment, || Input::BorrowerGone(peer));
        revocations
            .into_iter()
            .map(|revoke| (deployment.to_owned(), revoke))
            .collect()
    }

    /// Records that `revoke` completed (`PoolInput::Revoked`).
    pub(super) fn revoked(&mut self, deployment: &str, revoke: Revoke) {
        let (peer, lend) = (revoke.peer(), revoke.lend());
        let _ = log::step(&mut self.pool, PoolInput::Revoked(revoke.revoked()));
        self.watch.acted(deployment, || Input::Revoked(peer, lend));
    }

    /// Borrows the blocks of `session`'s owner `owner` for `peer` (`PoolInput::Borrow`).
    pub(super) fn borrow(
        &mut self,
        deployment: &str,
        peer: u64,
        session: ClientId,
        owner: OwnerId,
    ) -> Option<LentBlocks> {
        let lent = match log::step(
            &mut self.pool,
            PoolInput::Borrow {
                peer,
                client: session,
                owner,
            },
        ) {
            Some(Output::Borrowed(lent)) => lent,
            other => unreachable!("Borrow always responds with Borrowed, got {other:?}"),
        };
        self.watch
            .acted(deployment, || Input::Borrow(peer, session, owner));
        lent
    }

    /// Starts a single-borrow cross-host streaming follow of running owner `owner` of `session`
    /// for `peer` (`PoolInput::BorrowFollow`).
    pub(super) fn borrow_follow(
        &mut self,
        deployment: &str,
        peer: u64,
        session: ClientId,
        owner: OwnerId,
    ) -> Option<LentBlocks> {
        let lent = match log::step(
            &mut self.pool,
            PoolInput::BorrowFollow {
                peer,
                client: session,
                owner,
            },
        ) {
            Some(Output::Borrowed(lent)) => lent,
            other => unreachable!("BorrowFollow always responds with Borrowed, got {other:?}"),
        };
        self.watch
            .acted(deployment, || Input::BorrowFollow(peer, session, owner));
        lent
    }

    /// Feeds the blocks a remote lender newly committed into a cross-host streaming follow
    /// (`PoolInput::FollowBatch`): `(class, position, positions)`.
    pub(super) fn follow_remote_batch(
        &mut self,
        deployment: &str,
        task: (QueueId, RequestId),
        positions: Vec<(u8, u32, u32)>,
    ) {
        Machine::take(
            &mut self.pool,
            PoolInput::FollowBatch {
                queue: task.0,
                request: task.1,
                positions: positions.clone(),
            },
        );
        self.watch
            .acted(deployment, || Input::FollowRemoteBatch(task, positions));
    }

    /// Notifies a cross-host streaming follow that its remote lender ended
    /// (`PoolInput::FollowEnded`).
    pub(super) fn follow_remote_ended(&mut self, deployment: &str, task: (QueueId, RequestId)) {
        Machine::take(
            &mut self.pool,
            PoolInput::FollowEnded {
                queue: task.0,
                request: task.1,
            },
        );
        self.watch
            .acted(deployment, || Input::FollowRemoteEnded(task));
    }

    /// Gracefully ends every active cross-host receiver-side follow in this pool so a live
    /// switchover never orphans a remote follow without its `follow_at` helper.
    pub(super) fn close_remote_follows(&mut self, deployment: &str) {
        for task in self.pool.remote_follow_tasks() {
            self.follow_remote_ended(deployment, task);
        }
    }

    /// Records that `peer` returned its borrow of `lend` (`PoolInput::ReleaseBorrows`).
    pub(super) fn release_borrows(
        &mut self,
        deployment: &str,
        peer: u64,
        lend: (ClientId, OwnerId),
    ) {
        let _ = log::step(&mut self.pool, PoolInput::ReleaseBorrows { peer, lend });
        self.watch
            .acted(deployment, || Input::ReleaseBorrows(peer, lend));
    }

    /// Ends the lend of `session`'s owner `owner` (`PoolInput::GiveBack`).
    pub(super) fn give_back(&mut self, deployment: &str, session: ClientId, owner: OwnerId) {
        let _ = log::step(
            &mut self.pool,
            PoolInput::GiveBack {
                client: session,
                owner,
            },
        );
        self.watch
            .acted(deployment, || Input::GiveBack(session, owner));
    }

    /// This pool as an operator's listing states it.
    pub(super) fn listing(&self, deployment: &str) -> BufferPoolListing {
        self.pool.listing(deployment)
    }

    /// Whether no task of this pool is outstanding besides those listed in `quarantined` for
    /// `deployment`, and no bounded maintenance sweep remains queued.
    pub(super) fn is_quiet(
        &self,
        deployment: &str,
        quarantined: &BTreeSet<(String, (QueueId, RequestId))>,
    ) -> bool {
        if self.pool.has_pending_maintenance()
            || self.pool.has_remote_follows()
            || self
                .queues
                .values()
                .any(|served| !served.broken && !served.deferred_hot.is_empty())
        {
            return false;
        }
        let beside: Vec<(QueueId, RequestId)> = quarantined
            .iter()
            .filter(|(of, _)| of == deployment)
            .map(|(_, task)| *task)
            .collect();
        !self.pool.tasks(&beside)
    }

    /// Places the boundary of a two-process handover on this pool: delivers the completions the
    /// pool produced to their queue pairs (the predecessor's last ring operations), closes the
    /// pool's log and states what the thread holds beside the pool ([`Boundary`]), with each
    /// queue pair's descriptors duplicated into `descriptors`. The pool goes on as it is: the
    /// thread serves it no more unless the successor refuses it.
    ///
    /// # Errors
    ///
    /// Fails when the log cannot be closed ([`Self::close_log`]) or a queue pair's descriptors
    /// cannot be duplicated.
    pub(super) fn boundary(
        &mut self,
        deployment: &str,
        descriptors: &mut Vec<OwnedFd>,
    ) -> io::Result<Boundary> {
        self.drain_maintenance(deployment);
        self.deliver(deployment);
        let records = self.close_log(deployment)?;
        let mut queues = Vec::with_capacity(self.queues.len());
        for (queue, served) in &self.queues {
            let pair = served.pair.duplicate().map_err(io::Error::other)?;
            descriptors.extend(pair.into_array());
            queues.push(QueueState {
                queue: *queue,
                completed: served
                    .completed
                    .iter()
                    .map(|(group, register, value)| (*group, *register as u64, *value))
                    .collect(),
                pending: served.pending_hot.iter().cloned().collect(),
                broken: served.broken,
                version: served.version,
                pending_cold: served.pending_cold.iter().cloned().collect(),
                last_engine_id: served.last_engine_id,
                next_pool_id: served.next_pool_id,
                in_flight: served
                    .in_flight
                    .iter()
                    .map(|(&pool_id, entry)| InFlightState {
                        pool_id,
                        lane: lane_code(entry.lane),
                        engine_id: entry.engine_id.0,
                        remaining: u32::try_from(entry.remaining).unwrap_or(u32::MAX),
                        finish_copy: entry.finish_copy,
                        set_target: entry.set_target,
                    })
                    .collect(),
                active_copies: served
                    .active_copies
                    .iter()
                    .map(|(&engine_id, &pool_id)| (engine_id, pool_id))
                    .collect(),
                deferred_hot: served
                    .deferred_hot
                    .iter()
                    .map(|(engine_id, request)| {
                        let mut record = Vec::new();
                        request.encode(*engine_id, &mut record);
                        record
                    })
                    .collect(),
            });
        }
        Ok(Boundary {
            records,
            next: self.next,
            queues,
            retiring: self.retiring.iter().cloned().collect(),
            blocked_tails: self.blocked_tails.clone().into_iter().collect(),
            granted: self
                .granted
                .iter()
                .map(|(entry, epoch)| (entry.clone(), *epoch))
                .collect(),
            seen: self.seen.iter().cloned().collect(),
            session_class_tokens: self
                .session_class_tokens
                .iter()
                .map(|(&key, &tokens)| (key, tokens))
                .collect(),
            task_tokens: self
                .task_tokens
                .iter()
                .map(|(&key, &tokens)| (key, tokens))
                .collect(),
            displaced: self.outstanding.displaced(),
            awaited: Some(Awaited::of(&self.pool)),
        })
    }

    /// The deployment a handover's successor serves from the boundary on: `pool`, restored from
    /// the predecessor's snapshot with the tokens `held` holds and replayed up to the log's last
    /// batch, which this replays (`crate::buffer_pool::log`); then the thread's state beside the
    /// pool from `boundary`, with each queue pair opened from `descriptors` in their order. The
    /// queue pairs are opened only now, after the predecessor's last ring operation, and go on
    /// from the indices it published and the `completed` values it last read.
    ///
    /// # Errors
    ///
    /// Fails when the last records do not replay, a revocation the pool asked is unanswered (the
    /// predecessor places no boundary then), the replayed pool waits for other answers than the
    /// predecessor's pool did (a question or move one of them holds open would be unknown to the
    /// other), the pool is inconsistent, or a queue pair's descriptors are missing or do not open.
    pub(super) fn take_over(
        deployment: &str,
        (mut pool, mut held): (BufferPool, crate::buffer_pool::log::Held),
        boundary: Boundary,
        descriptors: &mut impl Iterator<Item = OwnedFd>,
        limits: (u64, u64),
        maintenance_slice: Duration,
    ) -> io::Result<Self> {
        let failed = |what: String| io::Error::new(io::ErrorKind::InvalidData, what);
        crate::buffer_pool::log::replay(&mut pool, &mut held, &boundary.records)
            .map_err(|error| failed(format!("the log of {deployment}'s buffer pool: {error}")))?;
        if !held.revoking.is_empty() {
            return Err(failed(format!(
                "{deployment}'s buffer pool has a revocation unanswered at the boundary"
            )));
        }
        if let Some(awaited) = &boundary.awaited
            && let Some(difference) = Awaited::of(&pool).difference(awaited)
        {
            // "Here" is the replayed pool, "there" the predecessor's.
            return Err(failed(format!(
                "{deployment}'s replayed buffer pool waits for other answers than the \
                 predecessor's: {difference}"
            )));
        }
        #[cfg(feature = "verification")]
        pool.check().map_err(|inconsistency| {
            failed(format!(
                "the buffer pool of {deployment} taken over is inconsistent: {inconsistency}"
            ))
        })?;
        // The server's options start a watch of the pool once it serves.
        let mut hosted = Self::new(deployment, limits, maintenance_slice, None);
        hosted.pool = pool;
        hosted.outstanding = held.outstanding;
        hosted.outstanding.absorb_displaced(boundary.displaced);
        hosted.next = boundary.next;
        hosted.retiring = boundary.retiring.into_iter().collect();
        hosted.blocked_tails = boundary.blocked_tails.into_iter().collect();
        hosted.granted = boundary.granted.into_iter().collect();
        hosted.seen = boundary.seen.into_iter().collect();
        hosted.session_class_tokens = boundary.session_class_tokens.into_iter().collect();
        hosted.task_tokens = boundary.task_tokens.into_iter().collect();
        for queue in boundary.queues {
            let descriptors_of_queue = QueueDescriptors::take(descriptors)
                .ok_or_else(|| failed("a queue pair's descriptors are missing".to_owned()))?;
            let pair = QueuePair::open(descriptors_of_queue, false).map_err(io::Error::other)?;
            hosted.queues.insert(
                queue.queue,
                Queue {
                    pair,
                    seen: Signals::default(),
                    completed: queue
                        .completed
                        .into_iter()
                        .map(|(group, register, value)| (group, register as usize, value))
                        .collect(),
                    pending_hot: queue.pending.into(),
                    pending_cold: queue.pending_cold.into(),
                    broken: queue.broken,
                    version: queue.version,
                    last_engine_id: queue.last_engine_id,
                    next_pool_id: queue.next_pool_id.max(1),
                    in_flight: queue
                        .in_flight
                        .into_iter()
                        .map(|entry| {
                            (
                                entry.pool_id,
                                InFlight {
                                    lane: lane_from_code(entry.lane),
                                    engine_id: RequestId(entry.engine_id),
                                    remaining: usize::try_from(entry.remaining)
                                        .unwrap_or(usize::MAX)
                                        .max(1),
                                    finish_copy: entry.finish_copy,
                                    set_target: entry.set_target,
                                },
                            )
                        })
                        .collect(),
                    active_copies: queue.active_copies.into_iter().collect(),
                    deferred_hot: queue
                        .deferred_hot
                        .into_iter()
                        .map(|record| {
                            Request::decode(&record).map_err(|error| {
                                failed(format!(
                                    "deferred hot request of {deployment}'s queue {:?}: {error}",
                                    queue.queue
                                ))
                            })
                        })
                        .collect::<io::Result<VecDeque<_>>>()?,
                },
            );
        }
        Ok(hosted)
    }
}

#[cfg(test)]
mod tests;
