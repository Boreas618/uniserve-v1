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
use storage::protocol::{
    BufferPoolListing, ErrorKind, Holding, Key, Lent, RetainedWeights, Segment,
};
use storage::runtime::{
    ARENA_UPCALL_SINCE, Cause, Completion, FIXED_SINCE, GroupId, Open, Opened, OwnerId, Registers,
    Request, RequestId, VERSIONS,
};
use storage::{Interest, QueueDescriptors, QueuePair, Signals};

use super::super::{PoolTask, Session};
use crate::buffer_pool::log::Log;
use crate::buffer_pool::outstanding::{Outstanding, ReplyKind};
use crate::buffer_pool::trace::Input;
#[cfg(feature = "verification")]
use crate::buffer_pool::trace::Trace;
use crate::buffer_pool::{
    BufferPool, ClientId, ImportWork, Input as PoolInput, LentBlocks, NamedPage, Output, QueueId,
    Revoke, SpanEvent, Validity,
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
    /// `parts` of the pool task `number` that run on another host were lost: their helper's
    /// connection to that host failed while they may still copy there, so their end is never
    /// heard here.
    PartsLost {
        number: u64,
        parts: usize,
    },
    PagesMoved {
        number: u64,
        parts: Vec<(Vec<usize>, Vec<bool>)>,
    },
    Borrowed {
        number: u64,
        endpoint: String,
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

/// The buffer pool's end of one scheduler's queue pair.
struct Queue {
    pair: QueuePair,
    /// What the engine had published to this end when the last turn looked
    /// at the pair, which the sleep compares with ([`QueuePair::arm`]).
    seen: Signals,
    /// Per group of the scheduler, its id, the register of its `completed`
    /// word and the value last read there.
    completed: Vec<(GroupId, usize, u64)>,
    /// Completions that found no room, as records, in order.
    pending: VecDeque<Vec<u8>>,
    /// The engine broke the ring's indices: the queue is served no more.
    broken: bool,
    /// The version of the buffer pool's runtime interface the queue pair's session agreed on:
    /// every record written to it is of that version ([`Carry::carry`]).
    version: u32,
}

/// A queue pair's state beside the pool as a two-process handover passes it at the boundary: the
/// register of each group's `completed` word with the value the predecessor last read there, the
/// completions that found no room, in order, and whether the engine broke the ring's indices. Its
/// descriptors travel apart ([`QueueDescriptors::COUNT`] per queue pair).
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
}

/// The version of the runtime interface a queue pair handed over without one agreed on: the
/// builds that write no version beside a queue pair spoke version 16 alone.
fn unstated_version() -> u32 {
    16
}

/// What the pool's thread holds for one pool at the boundary of a two-process handover, beside
/// the pool the successor reaches from the snapshot and the log: the log's last records, the
/// number the next session takes, each queue pair's state, the host regions retiring, and each
/// table entry's granter and whether this host's ledger held its storage at its grant
/// (`crate::buffer_pool::log` lists the alignment).
#[derive(Serialize, Deserialize)]
pub(in crate::server) struct Boundary {
    #[serde(with = "serde_bytes")]
    records: Vec<u8>,
    next: ClientId,
    queues: Vec<QueueState>,
    retiring: Vec<String>,
    granted: Granters,
    seen: Seen,
}

/// What sees one pool's inputs at the thread's entry into the pool: the pool's log while an exec
/// carries the pool to a successor (`crate::buffer_pool::log`), and, in a build with the
/// `verification` feature, its trace.
struct Watch {
    /// The inputs since the snapshot an exec's successor restores, from the snapshot to the
    /// boundary ([`Deployment::snapshot`], [`Deployment::close_log`]).
    log: Option<Log>,
    /// A log that could not record an input: the boundary cannot be placed on it.
    log_failed: bool,
    #[cfg(feature = "verification")]
    trace: Option<Trace>,
}

impl Watch {
    /// The watch of the pool of `deployment`: no log, and a trace in `trace`, from the pool's
    /// image on, when the build records traces. A trace that cannot be started is logged and left
    /// out.
    fn new(deployment: &str, pool: &BufferPool, trace: Option<&Path>) -> Self {
        #[cfg(feature = "verification")]
        let trace = trace.and_then(|directory| match Trace::start(directory, deployment, pool) {
            Ok(trace) => Some(trace),
            Err(error) => {
                tracing::error!(deployment, %error, "the buffer pool's trace cannot be started");
                None
            }
        });
        #[cfg(not(feature = "verification"))]
        if let Some(directory) = trace {
            let _ = pool;
            tracing::warn!(
                deployment,
                path = %directory.display(),
                "buffer_pool_trace is configured, but this build omits the `verification` feature; trace recording is disabled"
            );
        }
        Self {
            log: None,
            log_failed: false,
            #[cfg(feature = "verification")]
            trace,
        }
    }

    /// Whether anything records the pool's inputs.
    fn watching(&self) -> bool {
        #[cfg(feature = "verification")]
        if self.trace.is_some() {
            return true;
        }
        self.log.is_some()
    }

    /// The pool's holdings were read for the cluster directory: the trace marks where, among
    /// its inputs, the node's report states the pool.
    #[cfg_attr(
        not(feature = "verification"),
        expect(clippy::unused_self, reason = "only a trace marks reports")
    )]
    fn reported(&mut self, deployment: &str) {
        #[cfg(feature = "verification")]
        if let Some(trace) = &mut self.trace
            && let Err(error) = trace.reported()
        {
            self.stop(deployment, &error);
        }
        #[cfg(not(feature = "verification"))]
        let _ = deployment;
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
        #[cfg(feature = "verification")]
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
        #[cfg(feature = "verification")]
        if let Some(trace) = &mut self.trace {
            trace.clock(now);
        }
    }

    /// The trace keeps the completions the pool produced.
    #[cfg_attr(
        not(feature = "verification"),
        expect(clippy::unused_self, reason = "only a trace keeps completions")
    )]
    fn completed(&mut self, deployment: &str, produced: &[(QueueId, RequestId, Completion)]) {
        #[cfg(feature = "verification")]
        if let Some(Err(error)) = self.trace.as_mut().map(|trace| trace.completed(produced)) {
            self.stop(deployment, &error);
        }
        #[cfg(not(feature = "verification"))]
        let _ = (deployment, produced);
    }

    /// The trace keeps a task the pool passed to whoever runs it.
    #[cfg_attr(
        not(feature = "verification"),
        expect(clippy::unused_self, reason = "only a trace keeps started tasks")
    )]
    fn started(&mut self, deployment: &str, task: (QueueId, RequestId)) {
        #[cfg(feature = "verification")]
        if let Some(Err(error)) = self
            .trace
            .as_mut()
            .map(|trace| trace.record(&Input::Start(task)))
        {
            self.stop(deployment, &error);
        }
        #[cfg(not(feature = "verification"))]
        let _ = (deployment, task);
    }

    /// The trace writes out what it buffers.
    #[cfg_attr(
        not(feature = "verification"),
        expect(clippy::unused_self, reason = "only a trace buffers")
    )]
    fn flush(&mut self, deployment: &str) {
        #[cfg(feature = "verification")]
        if let Some(Err(error)) = self.trace.as_mut().map(Trace::flush) {
            self.stop(deployment, &error);
        }
        #[cfg(not(feature = "verification"))]
        let _ = deployment;
    }

    /// The trace failed: it records no more, and the pool goes on.
    #[cfg(feature = "verification")]
    fn stop(&mut self, deployment: &str, error: &io::Error) {
        tracing::error!(deployment, %error, "the buffer pool's trace failed; it records no more");
        self.trace = None;
    }
}

impl Deployment {
    /// A new pool of `deployment`, watched as `trace` and `check` say.
    pub(super) fn new(deployment: &str, limits: (u64, u64), trace: Option<&Path>) -> Self {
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
            host_units: BTreeMap::new(),
            granted: BTreeMap::new(),
            seen: BTreeSet::new(),
        }
    }

    /// Takes the completions the pool produced, and what it asked its queue pairs' allocators,
    /// into their queue pairs' pending records, in order ([`Carry::carry`]); the trace keeps them.
    /// Returns any [`Notice::RegionCapLifted`] emitted by the pool.
    pub(super) fn deliver(&mut self, deployment: &str) -> Vec<Notice> {
        let mut produced = Vec::new();
        let mut cap_lifts = Vec::new();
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
                produced: &mut produced,
            };
            match to.carry(output) {
                None => {}
                Some(Output::RegionCapLifted { client, .. }) => {
                    if !cap_lifts.contains(&client) {
                        cap_lifts.push(client);
                    }
                }
                Some(output) => {
                    tracing::error!(
                        deployment,
                        ?output,
                        "the buffer pool asked its thread for no allocator"
                    );
                }
            }
        }
        self.watch.completed(deployment, &produced);
        cap_lifts
            .into_iter()
            .map(|client| Notice::RegionCapLifted {
                deployment: deployment.to_owned(),
                client,
            })
            .collect()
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
        let mut produced = Vec::new();
        let mut turn = Turn {
            to: Carry {
                deployment,
                queues: &mut self.queues,
                outstanding: &mut self.outstanding,
                refused: &mut self.refused,
                produced: &mut produced,
            },
            watch: &mut self.watch,
            now,
            phase: Phase::Registers { queue: 0, group: 0 },
            order,
            record: Vec::new(),
            late: None,
            busy: false,
            again: None,
            taken: None,
            started: Vec::new(),
            stopped: Vec::new(),
            cap_lifts: Vec::new(),
            ledger: &mut self.ledger,
            timing: None,
            reply_kind: None,
        };
        // Drive online queue-pair inputs first: when no deterministic trace/switchover log is
        // recording, route queue-pair requests through `take_budgeted(..., 0)` so fast-path online
        // requests complete in O(1) while O(N) maintenance requests (`List`, shrinking `Resize`,
        // batch `Evict`) enqueue in O(1) and advance in bounded slices below. When `watch` is
        // active, run synchronously so recorded completions match `log::replay` / `replay::replay`
        // order exactly.
        while let Some(input) = turn.wait() {
            match input {
                PoolInput::Request { queue, id, request } if !turn.watch.watching() => {
                    self.pool.take_budgeted(queue, id, request, 0);
                }
                other => Machine::take(&mut self.pool, other),
            }
            while let Some(output) = self.pool.next() {
                turn.perform(output);
            }
        }
        turn.account();
        if self.pool.has_pending_maintenance() {
            let budget = if turn.watch.watching() {
                usize::MAX
            } else {
                MAINTENANCE_BUDGET_PER_TURN
            };
            let more = self.pool.step_maintenance(budget);
            while let Some(output) = self.pool.next() {
                turn.perform(output);
            }
            if !more && let Some(advance) = turn.again(true) {
                Machine::take(&mut self.pool, advance);
                while let Some(output) = self.pool.next() {
                    turn.perform(output);
                }
            }
            turn.settle();
            turn.busy |= more;
        }
        let Turn {
            busy,
            started,
            stopped,
            cap_lifts,
            ..
        } = turn;
        self.ledger.report(deployment);

        for (queue, served) in &mut self.queues {
            served.flush(deployment, *queue);
        }
        let mut notices = Vec::new();
        for task in started {
            self.watch.started(deployment, task);
            notices.extend(self.start(deployment, task));
        }
        notices.extend(stopped.into_iter().map(|task| Notice::StopTask {
            deployment: deployment.to_owned(),
            task,
        }));
        notices.extend(cap_lifts.into_iter().map(|client| Notice::RegionCapLifted {
            deployment: deployment.to_owned(),
            client,
        }));
        (busy, notices)
    }

    /// Drains any queued bounded maintenance work to completion and delivers resulting outputs to
    /// queue pairs so snapshot/trace/boundary operations observe a quiescent maintenance queue.
    fn drain_maintenance(&mut self, deployment: &str) {
        if self.pool.has_pending_maintenance() {
            while self.pool.step_maintenance(usize::MAX) {}
            self.deliver(deployment);
        }
    }

    /// The notice that starts a task: the epoch of its session, what it
    /// copies, by the names of regions and memories. None for a task whose session closed before
    /// it started, which ended with it.
    fn start(&mut self, deployment: &str, task: (QueueId, RequestId)) -> Option<Notice> {
        let pool = &self.pool;
        let epoch = pool.epoch(task.0.0)?;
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
        // A request's completion ends its stay in the pool; number 0 responds to no request.
        if id.0 != 0 {
            service::span::end(
                service::span::Stage::Held,
                service::span::pool_id(queue.0, id.0),
            );
        }
        if let Some(served) = self.queues.get_mut(&queue) {
            // A session of a version before `Fixed` (`FIXED_SINCE`) is not told fixity: its
            // engine cannot read the record, and its allocator has nothing to learn it by. The
            // pool's ledgers still refuse the moves of fixed places it chooses, as the builds
            // of that version refused the moves of unmovable blocks, so it is served as they
            // served it. The trace keeps what the pool produced, written or not.
            let spoken =
                served.version >= FIXED_SINCE || !matches!(completion, Completion::Fixed { .. });
            if spoken {
                let mut record = Vec::new();
                // Sessions before `ARENA_UPCALL_SINCE` cannot decode arena-tagged upcalls (tag 32);
                // strip the arena tag so they receive wire tag 22.
                if served.version < ARENA_UPCALL_SINCE
                    && let Completion::Upcall {
                        question,
                        migrate,
                        demands,
                        held,
                        arena: Some(_),
                    } = &completion
                {
                    Completion::Upcall {
                        question: *question,
                        migrate: *migrate,
                        demands: demands.clone(),
                        held: held.clone(),
                        arena: None,
                    }
                    .encode(id, &mut record);
                } else {
                    completion.encode(id, &mut record);
                }
                served.pending.push_back(record);
            }
        }
        self.produced.push((queue, id, completion));
        None
    }
}

/// Maximum requests taken from one queue pair in a single turn before advancing to the next
/// queue pair and flushing completions and transfer notices. Keeps a bulk eviction flush on one
/// session from head-of-line blocking a sibling session's handoff requests or delaying
/// `StartTask` notices on the shared buffer-pool thread.
const MAX_REQUESTS_PER_QUEUE_PER_TURN: usize = 4;

/// Maximum entries of queued internal maintenance (`List`, shrinking `Resize`, batch `Evict`,
/// `CommitUpdate`, `RollBack`, `EvictRegion`) advanced per buffer-pool turn so O(N) cache/region
/// sweeps yield between turns while online queue-pair traffic runs in O(1) without stalling.
const MAINTENANCE_BUDGET_PER_TURN: usize = 256;

/// Where a turn is in giving the pool its inputs: the `completed` words of each queue pair in
/// turn, then a bounded slice of requests from each, then the clock.
#[derive(Clone, Copy)]
enum Phase {
    Registers { queue: usize, group: usize },
    Requests { queue: usize, taken: usize },
    Clock,
    Done,
}

/// The pool's backend for one turn of its deployment ([`Deployment::turn`]): it gives the pool
/// what the engines published on their queue pairs and the time, and carries out what the pool
/// gives after each.
struct Turn<'a> {
    to: Carry<'a>,
    watch: &'a mut Watch,
    now: u64,
    phase: Phase,
    /// The queue pairs, in the order the turn reads them.
    order: Vec<QueueId>,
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
            queue: id, request, ..
        } = &input
        {
            self.watch.acted(deployment, || Input::Request(*id, record));
            self.again = matches!(
                request,
                Request::Detach { .. } | Request::Release { .. } | Request::Evict { .. }
            )
            .then_some(true);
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

    /// The next request of the queue pair `queue` the pool takes: a reply consumes the token
    /// it names, and one that names nothing held is dropped. Any other request is taken and
    /// handed once the queue pair's words were read again ([`Turn::hand_taken`]); the trace
    /// keeps each record as the pool is handed it.
    fn request(&mut self, queue: usize) -> Option<PoolInput> {
        let deployment = self.to.deployment;
        let id = *self.order.get(queue)?;
        loop {
            let served = self.to.queues.get_mut(&id)?;
            if served.broken {
                return None;
            }
            match served.pair.next_request(&mut self.record) {
                Ok(true) => {}
                Ok(false) => return None,
                Err(error) => {
                    tracing::warn!(deployment, scheduler = id.1, %error, "an engine broke its submission queue; it is served no more");
                    served.broken = true;
                    return None;
                }
            }
            self.busy = true;
            let record = &self.record;
            match Request::decode(record) {
                Ok((_, request)) if Outstanding::replies(&request) => {
                    self.watch
                        .acted(deployment, || Input::Request(id, record.clone()));
                    if let Request::Reply { question, .. } = &request {
                        let question = service::span::pool_id(id.0, *question);
                        service::span::end(service::span::Stage::Question, question);
                    }
                    if let Some((kind, input)) = self.to.outstanding.reply_with_kind(id, request) {
                        self.reply_kind = Some(kind);
                        return Some(input);
                    }
                    *self.to.refused = self.to.refused.saturating_add(1);
                    tracing::warn!(
                        deployment,
                        scheduler = id.1,
                        "a scheduler replied to nothing the buffer pool asked; the reply is dropped"
                    );
                }
                Ok((number, request)) => {
                    let held = service::span::pool_id(id.0, number.0);
                    service::span::begin(service::span::Stage::Held, held);
                    let input = PoolInput::Request {
                        queue: id,
                        id: number,
                        request,
                    };
                    self.taken = Some((queue, self.record.clone(), input));
                    return self.hand_taken();
                }
                Err(error) => {
                    self.watch
                        .acted(deployment, || Input::Request(id, record.clone()));
                    tracing::warn!(deployment, scheduler = id.1, %error, "an engine submitted a record of no request");
                    if let Some(number) = storage::runtime::number(&self.record) {
                        let refused = Completion::Refused {
                            cause: Cause::Request,
                        };
                        let mut response = Vec::new();
                        refused.encode(number, &mut response);
                        served.pending.push_back(response);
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
    /// The turn's next input: the `completed` words that moved, the requests on the submission
    /// queues, each that gave up blocks followed by a word given again, then the clock.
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
                    } else {
                        Phase::Requests { queue: 0, taken: 0 }
                    };
                }
                Phase::Requests { queue, taken } => {
                    if taken < MAX_REQUESTS_PER_QUEUE_PER_TURN
                        && let Some(input) = self.request(queue)
                    {
                        self.phase = Phase::Requests {
                            queue,
                            taken: taken + 1,
                        };
                        return Some(input);
                    }
                    self.phase = if queue + 1 < self.order.len() {
                        Phase::Requests {
                            queue: queue + 1,
                            taken: 0,
                        }
                    } else {
                        Phase::Clock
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
    /// Writes the pending completions in order, as far as the completion
    /// queue has room.
    fn flush(&mut self, deployment: &str, queue: QueueId) {
        while let Some(record) = self.pending.front() {
            if self.broken {
                return;
            }
            if record.len() > self.pair.max_record() {
                tracing::warn!(
                    deployment,
                    scheduler = queue.1,
                    bytes = record.len(),
                    "a completion is longer than its ring holds; its request is refused"
                );
                let Some(id) = storage::runtime::number(record) else {
                    self.pending.pop_front();
                    continue;
                };
                let mut refused = Vec::new();
                Completion::Refused {
                    cause: Cause::Request,
                }
                .encode(id, &mut refused);
                self.pending[0] = refused;
                continue;
            }
            match self.pair.complete(record) {
                Ok(true) => {
                    self.pending.pop_front();
                }
                Ok(false) => return,
                Err(error) => {
                    tracing::warn!(deployment, scheduler = queue.1, %error, "an engine broke its completion queue; it is served no more");
                    self.broken = true;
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
    /// pool's image, from which the pool's log records every input the thread acts on until the
    /// log is closed at the boundary ([`Deployment::close_log`]). The completions the pool
    /// produced are delivered to their queue pairs first, so the image holds none of the
    /// predecessor's outputs. A snapshot taken again starts the log again from it.
    ///
    /// # Errors
    ///
    /// Fails when the pool has no snapshot ([`BufferPool::snapshot`]).
    pub(super) fn snapshot(&mut self, deployment: &str) -> io::Result<Vec<u8>> {
        self.drain_maintenance(deployment);
        self.deliver(deployment);
        let image =
            crate::buffer_pool::serde_image::to_vec(&self.pool).map_err(io::Error::other)?;
        self.watch.log = Some(Log::start(&self.pool));
        self.watch.log_failed = false;
        Ok(image)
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

    /// Bounds the tasks this deployment's pool starts from now on ([`BufferPool::set_deadlines`]).
    pub(super) fn set_deadlines(&mut self, transfer: Duration, put: Duration) {
        self.pool.set_deadlines(transfer, put);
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

    /// Arms every live queue pair of this deployment for sleep ([`QueuePair::arm`]); returns
    /// `false` as soon as an engine published work since the turn looked or bounded maintenance
    /// work remains queued.
    pub(super) fn arm_queues(&self) -> bool {
        if self.pool.has_pending_maintenance() {
            return false;
        }
        for served in self.queues.values().filter(|served| !served.broken) {
            let mut interest = Interest::RECORDS | Interest::REGISTERS;
            if !served.pending.is_empty() {
                interest |= Interest::ROOM;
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
        let sees = Self::sees(&table, holders);
        let in_way: Vec<Segment> = table
            .iter()
            .rev()
            .filter(|&&(other, from, count)| {
                named.contains(&other) || (from < end && first < from.saturating_add(count))
            })
            .map(|&(other, _, _)| other)
            .filter(|&other| self.orphaned((region, sees), other, holders, Some(epoch)))
            .collect();
        for other in in_way {
            self.reclaim_entry(deployment, region, other);
        }

        let granted = self
            .pool
            .grant_segments_for(number, first, &run, Some(epoch));
        // The trace states the pool's response, which a replay holds its own to.
        let input = || Input::Grant(region.to_owned(), first, run.clone(), granted.clone());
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
        Ok(self.deliver(deployment))
    }

    /// See [`BufferPool::withdraw_segment_for`], for the region `region` of this deployment's pool.
    pub(super) fn withdraw(
        &mut self,
        deployment: &str,
        region: &str,
        segment: Segment,
        by_epoch: Option<u64>,
    ) -> Result<(), String> {
        let number = self
            .pool
            .region_number(region)
            .ok_or_else(|| format!("no session of {deployment} stated a region {region}"))?;
        let withdrawn = self.pool.withdraw_segment_for(number, segment, by_epoch);
        let input = || Input::Withdraw(region.to_owned(), segment, withdrawn.clone());
        self.watch.acted(deployment, input);
        if withdrawn.is_ok() {
            let entry = (region.to_owned(), segment);
            self.granted.remove(&entry);
            self.seen.remove(&entry);
        }
        withdrawn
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

    /// Reads the authoritative arena reach, pinned running reach, and unheld cached keys strictly
    /// past `bound_bytes` for device region `region` directly from [`BufferPool`].
    pub(super) fn tail(
        &self,
        deployment: &str,
        region: &str,
        bound_bytes: u64,
    ) -> Result<(u64, u64, Vec<::storage::Key>), String> {
        let number = self
            .pool
            .region_number(region)
            .ok_or_else(|| format!("no session of {deployment} stated a region {region}"))?;
        let reach_bytes = self.pool.region_reach(number);
        let running_reach_bytes = self.pool.running_reach(number);
        let unheld_keys = self
            .pool
            .tail_unheld_blocks(number, bound_bytes)
            .into_iter()
            .map(|(_, key, _)| ::storage::Key(key.0))
            .collect();
        Ok((reach_bytes, running_reach_bytes, unheld_keys))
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

    /// Withdraws the entry `segment` of the region `region`'s table that nothing live holds
    /// ([`Self::orphaned`]), and logs the outcome; a withdrawal the pool refuses (a session's
    /// region still holds a unit of it) leaves the entry.
    fn reclaim_entry(&mut self, deployment: &str, region: &str, segment: Segment) {
        let granter = self.granted.get(&(region.to_owned(), segment)).copied();
        match self.withdraw(deployment, region, segment, None) {
            Ok(()) => tracing::info!(
                deployment,
                region,
                epoch = segment.epoch,
                ordinal = segment.ordinal,
                ?granter,
                "a table entry that nothing live holds left its memory space"
            ),
            Err(refusal) => tracing::warn!(
                deployment,
                region,
                epoch = segment.epoch,
                ordinal = segment.ordinal,
                ?granter,
                %refusal,
                "a table entry that nothing live holds stays in its memory space"
            ),
        }
    }

    /// Withdraws from every memory space of this deployment's pool the entries that nothing live
    /// holds ([`Self::orphaned`]), each table's last first. An engine withdraws its segments
    /// before its ranks release them; one that ended without withdrawing them (its drain's
    /// shrink stopped short, its update was abandoned mid-prepare, or it was lost) leaves them
    /// in the table, where a later session of the layout would map memory nothing backs and be
    /// refused its own grants over their units. An entry a live epoch granted or holds storage
    /// for stays: a successor that maps a retired epoch's segment retains it.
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
            let sees = Self::sees(&table, holders);
            let stale: Vec<Segment> = table
                .iter()
                .rev()
                .map(|&(segment, _, _)| segment)
                .filter(|&segment| self.orphaned((&region, sees), segment, holders, None))
                .collect();
            for segment in stale {
                self.reclaim_entry(deployment, &region, segment);
            }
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
        let admitted = self.pool.admit(client, open);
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
                self.pool.end(client);
                self.watch.acted(deployment, || Input::Close(client));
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
                    self.pool.end(client);
                    self.watch.acted(deployment, || Input::Close(client));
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
                    pending: VecDeque::new(),
                    broken: false,
                    version,
                },
            ));
            registers.push(Registers { completed });
        }
        self.queues.extend(queues);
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
        self.pool.end(client);
        self.watch.acted(deployment, || Input::Close(client));
        self.queues.retain(|queue, _| queue.0 != client);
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
        let retired = self.pool.retire_region(number);
        self.watch
            .acted(deployment, || Input::RetireRegion(region.to_owned()));
        // Evictions in a device arena would ask its allocator; a host region's give back units.
        self.deliver(deployment);
        if retired {
            self.retiring.remove(region);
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
    /// ([`BufferPool::attach_host`]).
    pub(super) fn attach_host(
        &mut self,
        deployment: &str,
        client: ClientId,
        attach: &storage::runtime::HostAttachment,
    ) -> Result<(u8, u32), String> {
        let attached = self.pool.attach_host(client, attach)?;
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
            "attached a temporary host region to an open session"
        );
        Ok(attached)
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
        let (retired, unnamed) = self.pool.detach_host(client, number);
        self.watch
            .acted(deployment, || Input::DetachHost(client, region.to_owned()));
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
            .collect()
    }

    /// Whether the host region `region` of this deployment's pool is retired.
    pub(super) fn still_retired(&self, region: &str) -> bool {
        self.pool
            .region_number(region)
            .is_none_or(|number| self.pool.retired(number))
    }

    /// Commits the update of an epoch on trial ([`BufferPool::commit_update_budgeted`]).
    pub(super) fn commit_update(&mut self, deployment: &str, epoch: u64) {
        if self.watch.watching() {
            self.pool.commit_update(epoch);
        } else {
            self.pool
                .commit_update_budgeted(epoch, MAINTENANCE_BUDGET_PER_TURN);
        }
        self.watch.acted(deployment, || Input::Publish(epoch));
    }

    /// Rolls back the update of an epoch on trial ([`BufferPool::roll_back_budgeted`]).
    pub(super) fn roll_back(&mut self, deployment: &str, epoch: u64) {
        if self.watch.watching() {
            self.pool.roll_back(epoch);
        } else {
            self.pool
                .roll_back_budgeted(epoch, MAINTENANCE_BUDGET_PER_TURN);
        }
        self.watch.acted(deployment, || Input::RollBack(epoch));
    }

    /// Marks the next key of a task done ([`BufferPool::done`]).
    pub(super) fn done(&mut self, deployment: &str, task: (QueueId, RequestId), tokens: u16) {
        self.pool.done(task, tokens);
        self.watch.acted(deployment, || Input::Done(task, tokens));
    }

    /// Marks a task ended ([`BufferPool::ended`]).
    pub(super) fn ended(&mut self, deployment: &str, task: (QueueId, RequestId), ok: bool) {
        self.pool.ended(task, ok);
        self.watch.acted(deployment, || Input::Ended(task, ok));
    }

    /// Marks a task's executor lost ([`BufferPool::lost`]).
    pub(super) fn lost(&mut self, deployment: &str, task: (QueueId, RequestId)) {
        self.pool.lost(task);
        self.watch.acted(deployment, || Input::Lost(task));
    }

    /// Records that `peer`'s connection closed ([`BufferPool::borrower_gone`]) and returns the
    /// revocations asked for this deployment.
    pub(super) fn peer_gone(&mut self, deployment: &str, peer: u64) -> Vec<(String, Revoke)> {
        let revocations = self.pool.borrower_gone(peer);
        self.watch.acted(deployment, || Input::BorrowerGone(peer));
        revocations
            .into_iter()
            .map(|revoke| (deployment.to_owned(), revoke))
            .collect()
    }

    /// Records that `revoke` completed ([`BufferPool::revoked`]).
    pub(super) fn revoked(&mut self, deployment: &str, revoke: Revoke) {
        let (peer, lend) = (revoke.peer(), revoke.lend());
        self.pool.revoked(revoke.revoked());
        self.watch.acted(deployment, || Input::Revoked(peer, lend));
    }

    /// Borrows the blocks of `session`'s owner `owner` for `peer` ([`BufferPool::borrow`]).
    pub(super) fn borrow(
        &mut self,
        deployment: &str,
        peer: u64,
        session: ClientId,
        owner: OwnerId,
    ) -> Option<LentBlocks> {
        let lent = self.pool.borrow(peer, session, owner);
        self.watch
            .acted(deployment, || Input::Borrow(peer, session, owner));
        lent
    }

    /// Records that `peer` returned its borrow of `lend` ([`BufferPool::release_borrows`]).
    pub(super) fn release_borrows(
        &mut self,
        deployment: &str,
        peer: u64,
        lend: (ClientId, OwnerId),
    ) {
        self.pool.release_borrows(peer, lend);
        self.watch
            .acted(deployment, || Input::ReleaseBorrows(peer, lend));
    }

    /// Ends the lend of `session`'s owner `owner` ([`BufferPool::give_back`]).
    pub(super) fn give_back(&mut self, deployment: &str, session: ClientId, owner: OwnerId) {
        self.pool.give_back(session, owner);
        self.watch
            .acted(deployment, || Input::GiveBack(session, owner));
    }

    /// What this deployment's pool holds on each tier ([`BufferPool::holdings`]).
    pub(super) fn holdings(&mut self, deployment: &str) -> Vec<Holding> {
        self.watch.reported(deployment);
        self.pool
            .holdings()
            .into_iter()
            .map(|(tier, keys, capacity)| Holding {
                tier,
                keys,
                capacity,
            })
            .collect()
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
        if self.pool.has_pending_maintenance() {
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
                pending: served.pending.iter().cloned().collect(),
                broken: served.broken,
                version: served.version,
            });
        }
        Ok(Boundary {
            records,
            next: self.next,
            queues,
            retiring: self.retiring.iter().cloned().collect(),
            granted: self
                .granted
                .iter()
                .map(|(entry, epoch)| (entry.clone(), *epoch))
                .collect(),
            seen: self.seen.iter().cloned().collect(),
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
    /// predecessor places no boundary then), the pool is inconsistent, or a queue pair's
    /// descriptors are missing or do not open.
    pub(super) fn take_over(
        deployment: &str,
        (mut pool, mut held): (BufferPool, crate::buffer_pool::log::Held),
        boundary: Boundary,
        descriptors: &mut impl Iterator<Item = OwnedFd>,
        limits: (u64, u64),
    ) -> io::Result<Self> {
        let failed = |what: String| io::Error::new(io::ErrorKind::InvalidData, what);
        crate::buffer_pool::log::replay(&mut pool, &mut held, &boundary.records)
            .map_err(|error| failed(format!("the log of {deployment}'s buffer pool: {error}")))?;
        if !held.revoking.is_empty() {
            return Err(failed(format!(
                "{deployment}'s buffer pool has a revocation unanswered at the boundary"
            )));
        }
        pool.check().map_err(|inconsistency| {
            failed(format!(
                "the buffer pool of {deployment} taken over is inconsistent: {inconsistency}"
            ))
        })?;
        // The server's options start a watch of the pool once it serves.
        let mut hosted = Self::new(deployment, limits, None);
        hosted.pool = pool;
        hosted.outstanding = held.outstanding;
        hosted.next = boundary.next;
        hosted.retiring = boundary.retiring.into_iter().collect();
        hosted.granted = boundary.granted.into_iter().collect();
        hosted.seen = boundary.seen.into_iter().collect();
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
                    pending: queue.pending.into(),
                    broken: queue.broken,
                    version: queue.version,
                },
            );
        }
        Ok(hosted)
    }
}

#[cfg(test)]
mod tests;
