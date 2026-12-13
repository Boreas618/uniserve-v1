//! Shared scheduler protocol types, executor trait, error/message/output enums, step budget,
//! clock conversion, buffer-pool request overlap helpers, and doorbell relay.

#[cfg(test)]
pub(crate) mod tests;

use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::Receiver;
use proto::config::{SchedulerConfig, Tuning};
use proto::report::SchedulerStats;
use proto::request::{Event, MigrationCause, RequestId};
use storage::runtime::{self, GroupId, OwnerId};
use storage::{Key, QueuePair};

use crate::batch::{BatchId, Capacity, ErrorCode, ScheduleOutput};

/// The executor of a scheduler's worker groups, as the scheduler drives it: the seam between the
/// scheduler, which decides through the core's machines what each batch computes and which pages
/// each request holds, and the workers, which run the batches and keep the device tables.
///
/// - `submit`: the batch's output arrives exactly once as [`Message::Output`]. Each call row of
///   a token batch ([`crate::batch::Row`]) is one row of a step the core launched
///   (`hlse_core::serving::LaunchRow`): its request's slot on the group, its function, and
///   its rows in the batch's columns; a staged row (a prompt chunk) states its tokens' ids,
///   rotary positions and cache positions, a progress row continues at its slot's length on the
///   device. The runner derives the device row record `prepare_inputs` reads (`[rows, 6]`: slot,
///   first token, tokens, extent, a staged row's first draw and cache position, `u32::MAX` to
///   continue at the slot's length) from these columns alone.
/// - `map`: the device tables' only writer. Each [`Mapping`] of the call, in order, is a
///   completion of the buffer pool that places, moves or frees pages, with the request it
///   responds (`None` for a completion that responds to no request) and that request's number;
///   it is applied to `group`'s device tables before the group's next batch launches, under its
///   `slot` (the slot row of the request's owner on that group; `u32::MAX` for a completion that
///   names no owner). A call hands the workers one job for all its mappings, which they apply
///   in the call's order as the group's consecutive table jobs, exactly as consecutive calls of
///   one mapping each would be applied: the many moves of a shrinking arena cost one hand-off
///   per call rather than one per move:
///   - `Attach` / `Attached`: the owner holds `slot`;
///   - `Grow` / `Place { owner, blocks }`: each new block `(class, position, pages)` is entered in
///     the owner's per-layer page tables of its class (an appended context: one page per layer
///     at the block's index; an overwritten one: its live page or the checkpoint column of the
///     block), writable;
///   - `Pin` / `Pinned { blocks }`: each shared block is entered read-only from block `at`;
///   - `Import` / `Imported { pages }` and `Replicate` / `Replicated { pages }`: the pages of a
///     handoff or a replica are entered at the positions the request names;
///   - `None` / `Move { id, page, to, after }`: once the batches `after` ended the page is copied
///     to `to` (`copy_pages`), every table entry naming it is repointed, and
///     `Request::Moved { id, ok, after }`, with the group's stamp, returns in
///     [`Message::Submit`];
///   - `None` / `Freed { pages }`: no table names these pages any more (the tables check it);
///   - `Copy` and the responses to a copy's `Finish` (`Loaded`, `Cloned`, `Duplicate`): as before,
///     the copy is queued, and its `Finish { copy, ok, after }` returns in [`Message::Submit`].
///
///   A table entry is a page's index in the device arena at its class's alignment, `u32::MAX`
///   for none; the per-layer tables are `[layers, slots + 1, width]`, the state tables
///   `[slots + 1, columns, fields]` (column 0 the live page). The executor writes no entry from
///   any other source.
/// - `stamp`: `Release`, `Detach`, `Commit`, `Lend`, `Replicate`, `Moved` and the
///   `Finish { ok: false }` that gives a copy up are applied to `group`'s device tables (the
///   entries a `Release` or a `Detach` names are cleared, the entry a `Commit` names is marked
///   read-only; a given-up copy joins no further batch and is dropped if it has not started),
///   stamped with the sequence of the last batch the group launched in their `after`, and every
///   one of them returns in [`Message::Submit`]. A given-up copy that has started is covered by
///   that stamp and gets no `Finish` of its own.
/// - A batch writes only entries that came from `Place` or `Cloned` and that no `Commit` has
///   marked, and a copy's destination is written only by that copy.
pub trait Executor: Send {
    /// Runs a batch on its group.
    fn submit(&self, batch: ScheduleOutput);

    /// Applies completions of the buffer pool to `group`'s device tables, in order (the contract
    /// above), each with the request it responds, if any.
    fn map(&self, group: GroupId, mappings: Vec<Mapping>);

    /// Applies requests to `group`'s device tables and returns them stamped.
    fn stamp(&self, group: GroupId, requests: Vec<storage::runtime::Request>);
}

/// A completion of the buffer pool for a group's device tables ([`Executor::map`]): the slot row
/// it is entered under (`u32::MAX` when it names no owner), the number of the request it
/// responds (0 for one that responds to none), that request, and the completion.
#[derive(Clone, Debug)]
pub struct Mapping {
    pub slot: u32,
    pub id: storage::runtime::RequestId,
    pub request: Option<storage::runtime::Request>,
    pub completion: storage::runtime::Completion,
}

/// A fault of the schedule: what ends or unregisters the implementation that serves.
#[derive(Debug)]
pub enum Fault {
    /// The call failed through the registry: the module did not load, the instance trapped,
    /// violated a handle check, ran past fuel or epoch deadline, returned an error, or failed
    /// to decode.
    Package(registry::Error),
    /// The schedule returned a value the interface does not allow.
    Illegal(String),
    /// A ready request made no progress past the stall watchdog bound while a group had room.
    Stalled(RequestId),
    /// The model of the module did not open on the scheduler's thread, or its `next` failed or
    /// trapped.
    Model(String),
}

impl fmt::Display for Fault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Package(error) => error.fmt(formatter),
            Self::Illegal(reason) => write!(formatter, "the schedule returned {reason}"),
            Self::Stalled(request) => {
                write!(
                    formatter,
                    "the schedule stalled ready request {} past starvation_timeout",
                    request.0
                )
            }
            Self::Model(error) => write!(formatter, "the model's `next`: {error}"),
        }
    }
}

impl std::error::Error for Fault {}

/// Where a batch failure originated within a worker group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureSource {
    /// A specific rank within the group (global rank index).
    Rank(u32),
    /// Joining outputs or requests across ranks of the group detected divergence, cancellation,
    /// or partial execution across ranks.
    GroupJoin,
    /// Batch submission failed before reaching a specific rank (for example unknown group or
    /// unserved function).
    Dispatch,
}

impl fmt::Display for FailureSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rank(rank) => write!(formatter, "rank {rank}"),
            Self::GroupJoin => formatter.write_str("group join"),
            Self::Dispatch => formatter.write_str("dispatch"),
        }
    }
}

/// Structured failure of a submitted batch carrying its source, protocol [`ErrorCode`], and
/// whether the worker group is unsafe to serve further batches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchFailure {
    /// Where the failure originated (offending rank, cross-rank join, or dispatch).
    pub source: FailureSource,
    /// Protocol classification matching `CallOutput::error_code`.
    pub code: ErrorCode,
    /// Whether this failure leaves the worker group unsafe to continue serving.
    ///
    /// True for any fatal error class, cancellation, device/state/transport/invariant failure, or
    /// partial group execution where some ranks succeeded while others failed; false only when the
    /// entire group consistently voided the batch before execution with a recoverable refusal.
    pub fatal: bool,
    /// Human-readable diagnostic message.
    pub message: String,
}

impl BatchFailure {
    /// Whether this failure leaves the worker group unsafe to serve further work.
    pub const fn is_fatal(&self) -> bool {
        self.fatal || self.code.fatal()
    }
}

impl fmt::Display for BatchFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "batch failed ({}, {}): {}",
            self.source, self.code, self.message
        )
    }
}

/// The engine's error: what ends a scheduler, fails a batch or refuses an operation.
#[derive(Debug)]
pub enum Error {
    /// The schedule faulted.
    Schedule(Fault),
    /// A submitted batch failed with structured source, error class, and fatality.
    Batch(BatchFailure),
    /// The executor failed a map, stamp, or control-plane invariant.
    Executor(String),
    /// The buffer pool or the queue pair broke the interface, or responded to a request the
    /// scheduler chose from its own counts with a refusal.
    Storage(String),
    /// A request or an operation the scheduler refuses as stated.
    InvalidRequest(String),
}

impl Error {
    /// Whether this error leaves the scheduler or worker group unsafe to continue serving.
    pub fn is_fatal(&self) -> bool {
        match self {
            Self::Batch(failure) => failure.is_fatal(),
            Self::Schedule(_) | Self::Executor(_) | Self::Storage(_) => true,
            Self::InvalidRequest(_) => false,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Schedule(fault) => write!(formatter, "the schedule faulted: {fault}"),
            Self::Batch(failure) => failure.fmt(formatter),
            Self::Executor(message) => write!(formatter, "an executor failed: {message}"),
            Self::Storage(message) => write!(formatter, "the buffer pool failed: {message}"),
            Self::InvalidRequest(message) => write!(formatter, "invalid request: {message}"),
        }
    }
}

impl std::error::Error for Error {}

/// The time the scheduler's own bounds are read on: the bound of a placement the pool withholds
/// (`Scheduler::defer_withheld`). A serving scheduler reads the wall clock; a scheduler driven
/// step by step, as a test harness drives it, reads a time its driver advances
/// ([`Clock::driven`]), so its decisions do not depend on how fast the host runs it.
#[derive(Clone, Debug, Default)]
pub struct Clock {
    /// The driven time: its start and the nanoseconds advanced since; `None` for the wall clock.
    driven: Option<(Instant, Arc<std::sync::atomic::AtomicU64>)>,
}

impl Clock {
    /// A clock its holder advances ([`Clock::advance`]), starting now.
    pub fn driven() -> Self {
        Self {
            driven: Some((Instant::now(), Arc::default())),
        }
    }

    /// Advances a driven clock by `by`; the wall clock advances by itself.
    pub fn advance(&self, by: Duration) {
        if let Some((_, nanos)) = &self.driven {
            let by = u64::try_from(by.as_nanos()).unwrap_or(u64::MAX);
            nanos.fetch_add(by, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The time now.
    pub fn now(&self) -> Instant {
        match &self.driven {
            Some((start, nanos)) => {
                *start + Duration::from_nanos(nanos.load(std::sync::atomic::Ordering::Relaxed))
            }
            None => Instant::now(),
        }
    }
}

/// The reservations of switch host regions that the host stores of one reclaim take their units
/// from, by context class: each the number the buffer pool answered the engine's
/// `Request::ReserveHost` of the class's region with, and the units it granted. A store of a
/// class named here names its reservation (`runtime::Request::Store::reservation`) and takes
/// units from it alone; a store of a class not named here (one the session gives a permanent
/// host tier, or one with nothing to keep) takes only the free units no reservation holds, as
/// every other host store does.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reservations(Option<Arc<[(u8, u64, u32)]>>);

impl Reservations {
    /// The reservations `by_class` states, each `(class, reservation, units granted)`.
    pub fn new(by_class: Vec<(u8, u64, u32)>) -> Self {
        if by_class.is_empty() {
            return Self::default();
        }
        Self(Some(by_class.into()))
    }

    /// The reservation the stores of `class` take their units from, if any.
    pub(crate) fn of(&self, class: u8) -> Option<u64> {
        self.granted(class).map(|(reservation, _)| reservation)
    }

    /// The reservation of `class` and the units it granted, if any.
    pub(crate) fn granted(&self, class: u8) -> Option<(u64, u32)> {
        self.0
            .as_deref()?
            .iter()
            .find(|(reserved, ..)| *reserved == class)
            .map(|&(_, reservation, units)| (reservation, units))
    }

    /// The `(class, reservation)` pairs for `Request::SwapOut::reservations`.
    pub(crate) fn pairs(&self) -> Vec<(u8, u64)> {
        self.0.as_deref().map_or_else(Vec::new, |entries| {
            entries
                .iter()
                .map(|&(class, reservation, _)| (class, reservation))
                .collect()
        })
    }
}

/// The authority a scheduler has to make room for a bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundMode {
    /// Ordinary quota changes may wait for running requests to finish.
    Wait,
    /// A release of a region's tail saves and preempts the requests that block it. It states no
    /// block's place, so every request that may map a cached page past the bound gives way.
    Yield,
    /// A release of a region's tail for reclaim or release-plan execution: a borrower may need the
    /// answer before it can return the loan, and once the region's shrink stops short with nothing
    /// more to free (for example, when a standing lend or reading copy holds the pages past it
    /// without a `Freed` this scheduler sees), the bound is answered held at the units the region
    /// keeps. `tail` states the published blocks whose pages lie past the bound, as the pool
    /// resolved the region's tail pages by address (`Message::TailPages`). The scheduler places
    /// pages but does not know which page a mapped cached block occupies — and read-only shared
    /// blocks carry no `OwnerLedger` owner — so both passes use `tail` to identify which running
    /// requests hold pages past the bound: the first pass (`yields: false`) reports their count in
    /// [`Bounded::Held`], and the second pass (`yields: true`) saves those tail blocks to the host
    /// and preempts their holders (blocks below the bound stay on the device). `reservations` are
    /// those the engine made for the host copies of the tail ([`Message::TailDemand`]): every host
    /// store the bound issues to keep a block of the tail takes its units from them, both the
    /// yield's and, in a pass that does not yield, the store of a block that lost its last
    /// holder while the bound waited. A reclaim bound is sent with no deadline: the scheduler
    /// answers it once its region is within it, or as held as soon as no release it issued can
    /// move the region further (`serving::bounds`).
    Reclaim {
        tail: Arc<[Key]>,
        yields: bool,
        reservations: Reservations,
    },
    /// A donor arena shrink that evicts unheld cached blocks below the bound and compacts
    /// movable held tail pages below it without preempting running requests. Answers
    /// [`Bounded::Held`] as soon as neither eviction nor compaction can make further progress.
    Compact,
}

impl BoundMode {
    pub(super) fn yields(&self) -> bool {
        matches!(self, Self::Yield | Self::Reclaim { yields: true, .. })
    }

    /// The published blocks past a reclaim bound, used by both passes to identify running
    /// requests holding unowned read-only cached blocks past the bound.
    pub(super) fn reclaim_tail(&self) -> Option<&[Key]> {
        match self {
            Self::Reclaim { tail, .. } => Some(tail),
            Self::Wait | Self::Yield | Self::Compact => None,
        }
    }

    /// The published blocks past the bound whose holders give way, when the mode yields them.
    pub(super) fn yielded_tail(&self) -> Option<&[Key]> {
        match self {
            Self::Reclaim {
                tail, yields: true, ..
            } => Some(tail),
            Self::Wait | Self::Yield | Self::Reclaim { yields: false, .. } | Self::Compact => None,
        }
    }

    /// The reservations the host stores of the bound take their units from: those a reclaim
    /// states, else none (every store of the bound takes the unreserved free units).
    pub(in crate::scheduler) fn reservations(&self) -> Option<&Reservations> {
        match self {
            Self::Reclaim { reservations, .. } => Some(reservations),
            Self::Wait | Self::Yield | Self::Compact => None,
        }
    }
}

/// The holders of one tail segment of a region, as a release plan states them
/// (`Message::Holders`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SegmentHolders {
    /// The requests that hold a page of the segment, each with whether it holds it through a lend
    /// the demanding epoch's import reads (`true`) or as a running request (`false`).
    pub holders: Vec<(storage::protocol::RequestKey, bool)>,
    /// Whether an owner that is no request's (a seeding target's shared-prefix helper) holds a
    /// page of the segment: no hand over releases it.
    pub foreign: bool,
}

/// The holders of one mapped step-page chunk of a group, as a release plan states them
/// (`Message::SlotHolders`).
///
/// A chunk keeps the spare pages of a run of request slots, so the requests that hold it are the
/// ones whose owners are attached on a row of those slots. A lent owner holds none: a lend
/// settles its slot's ring into the live block before the pool takes the owner, so nothing in the
/// chunk is kept for it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChunkHolders {
    /// The chunk, by its index among the group's step-page chunks.
    pub chunk: u32,
    /// The requests whose owners are attached on a row of the chunk's slots, ascending.
    pub holders: Vec<storage::protocol::RequestKey>,
    /// Whether an owner that is no request's (a seeding target's shared-prefix helper) is
    /// attached on a row of the chunk's slots: no hand over releases it.
    pub foreign: bool,
}

/// How a hand over of a request (`Message::Hand`) ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Handed {
    /// The request's lend stands; its swap-out takes `units[class]` host units of each context
    /// class, which the head reserves in the switch's host regions before it asks for the
    /// swap-out (`Message::SwapOut`).
    Lent { units: Vec<u32> },
    /// The request holds nothing in this epoch's device memory: its pages are on the host and
    /// its lend stands, or its import returned the lend.
    Done,
    /// This scheduler holds no page of the request.
    Absent,
    /// The hand over failed for the reason stated; the request runs on here.
    Failed(String),
}

/// Why the host tier does not hold the copy of a block that a host-tier store was to make, as
/// the scheduler learned it from the buffer pool's answers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreLoss {
    /// The pool answered the `Store` that named the block with this completion instead of a
    /// copy: a refusal, or `Shortage` when the host region had too few free units for the
    /// blocks the `Store` named.
    Answered(runtime::Completion),
    /// The pool started the copy, and its `Finish` was answered with this completion instead of
    /// `Stored`.
    Copied(runtime::Completion),
    /// The pool copied nothing for the block: it held no device copy of the block to read, or
    /// its host copy already exists or is being filled by another store.
    Skipped,
    /// The host tier of the block's class was detached while the store was in flight.
    Detached,
    /// The store never reached the pool: the block's class takes no more stores, or an earlier
    /// store of the same group and class under the same reservation failed, so the rest of that
    /// reservation's queue was dropped.
    Dropped,
}

impl fmt::Display for StoreLoss {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Answered(completion) => {
                write!(
                    formatter,
                    "the buffer pool answered its store with {completion:?}"
                )
            }
            Self::Copied(completion) => {
                write!(
                    formatter,
                    "the buffer pool ended its copy with {completion:?}"
                )
            }
            Self::Skipped => write!(
                formatter,
                "the buffer pool copied nothing: it held no device copy to read, or a host copy \
                 already exists or is being filled"
            ),
            Self::Detached => write!(formatter, "its class's host tier was detached mid-store"),
            Self::Dropped => write!(
                formatter,
                "its store was dropped before it reached the buffer pool: the class takes no \
                 more stores, or an earlier store of the same group and class under the same \
                 reservation failed"
            ),
        }
    }
}

/// Why a demotion of a reclaim tail (`Message::DemoteUnheld`) or a yielding bound could not
/// keep every block it was to keep on the host: the first cause the scheduler met.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeepFailure {
    /// The host tier does not hold block `key`'s copy, for the reason `loss` states.
    Store { key: Key, loss: StoreLoss },
    /// The class of a block to keep has no host tier that takes stores.
    NoHostTier,
    /// The scheduler's machine issued no store for block `key`, whose copy the host needs.
    Unstored { key: Key },
    /// A later demotion of the same region replaced this one before it ended.
    Superseded,
    /// A request that did not hold a place when the bound began holds pages past it.
    Arrived,
}

impl fmt::Display for KeepFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Store { key, loss } => write!(formatter, "block {key:?}: {loss}"),
            Self::NoHostTier => write!(
                formatter,
                "the class of a block to keep has no host tier that takes stores"
            ),
            Self::Unstored { key } => write!(formatter, "no store was issued for block {key:?}"),
            Self::Superseded => write!(formatter, "a later demotion of the region replaced it"),
            Self::Arrived => write!(
                formatter,
                "a request admitted after the bound began holds pages past it"
            ),
        }
    }
}

/// How a `Message::Bound` ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Bounded {
    /// A `Resized` stated that the region holds no more than the bound: the units it holds.
    Reached(u32),
    /// The deadline passed, or no release a reclaim bound issued can move its region further and
    /// what remains needs a release from outside it. The reply states the units held,
    /// the units its pages reach, and how many running requests hold pages past the bound (the
    /// rest are cached blocks a request still maps, or pages the pool stated without an owner).
    Held {
        units: u32,
        reach: u32,
        requests: usize,
    },
    /// A drain, or a later `Resize` or `Bound` of the region, ended the bound first: the units
    /// the region holds.
    Ended(u32),
    /// A yielding bound's requests could not give way, the region left at the quota it holds:
    /// this many running requests hold pages past the bound, and `failure` states the first
    /// reason their KV could not be kept on the host.
    Unkept {
        requests: usize,
        failure: KeepFailure,
    },
    /// A yielding reclaim bound found its reservations short before any of its requests gave
    /// way, the region left at the quota it holds and no request preempted: for each context
    /// class whose reservation has fewer units left than the yield needs, the units its
    /// holders' host copies need in all, one a block not yet stored (`Scheduler::begin_yield`).
    /// Nothing is stored under the class's reservation by then, so the engine ends it, reserves
    /// that many units instead, and bounds the region again.
    Short { needs: Vec<(u8, u32)> },
}

/// Snapshot of occupancy past a proposed unit bound on one device region (`Message::InspectTail`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TailState {
    /// Highest unit reached by any currently held page in the arena (0 when empty).
    pub reach: u32,
    /// Highest unit reached by any page pinned by a running request (0 when none).
    pub running_reach: u32,
    /// Number of unowned (cached) places strictly past the proposed unit bound.
    pub past_unowned: usize,
    /// Number of running requests holding pages strictly past the proposed unit bound.
    pub past_running: usize,
    /// Exact live additional unit demand queued on this arena from pending handoff imports and
    /// active shortage requests (`0` when no import or shortage awaits space on this arena).
    pub pending_demand: u32,
}

/// Outcome of one tail-bounded `Message::DemoteUnheld` offload pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DemotedUnheld {
    /// Why some live block could not be preserved, the first cause met; `None` when every block
    /// was kept. With a failure the caller must leave the device region mapped.
    pub unkept: Option<KeepFailure>,
    /// Total unheld cached blocks stored to the host tier in this pass.
    pub blocks: u32,
    /// Total device bytes stored to the host tier in this pass.
    pub bytes: u64,
    /// Per-context-class count of blocks stored in this pass, so `ReclaimState` tracks exact
    /// cumulative host occupancy across multi-step switch reclaims.
    pub by_class: Vec<u32>,
}

/// What leaves the scheduler's thread, on its one channel (vLLM's `EngineCoreOutputs`).
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "a request's event and the statistics travel by value as the message itself"
)]
pub enum Output {
    /// Requests' events, to the daemon, each request's in the order they happened: every event
    /// one batch's output produced together, once all of its calls are applied ([`Scheduler`]'s
    /// `update`), and any other event as it happens.
    Events(Vec<(RequestId, Event)>),
    /// A prefill request's owner has been attached to the BufferPool (`Completion::Attached`),
    /// guaranteeing `(session, owner)` is live in `workload.owners` so a decode replica can open
    /// a streaming KV follow without racing `Attach`.
    FollowReady {
        request: RequestId,
        session: u32,
        owner: storage::runtime::OwnerId,
    },
    /// The statistics of the last second.
    Stats(SchedulerStats),
    /// The serving schedule faulted, with this fault, and the schedule it replaced serves again, or
    /// with none a fresh instance of it.
    ScheduleRolledBack(String),
    /// A batch computed non-finite logits for these requests.
    NumericalFault(BatchId, Vec<RequestId>),
    /// A region, by its number, and its units after a shrink of a drain.
    Shrunk(u8, u32),
    /// Map step-page chunks `chunks` of group `group` on every rank of the group: the slot row of
    /// a continuation's holder lies in each of them. Each chunk is an exact demand of its bytes,
    /// which the Storage Server answers from what the deployment's leaving epoch gives back; the
    /// engine states the chunks the group maps afterwards (`Message::StepChunks`), whether the
    /// mapping succeeded or not.
    MapStepChunks { group: GroupId, chunks: Vec<u32> },
    /// While the scheduler drains, step-page chunks `chunks` of group `group` lost the last
    /// request whose slot row lay in them: the engine releases them on every rank of the group at
    /// once and reports the freed bytes, which the update's other side grows into. Each chunk is
    /// reported once per drain.
    VacantStepChunks { group: GroupId, chunks: Vec<u32> },
    /// Requests the engine to expand dual-arena region `target` by at least `units` units from
    /// its shared physical pool (`map_free` while unmapped pool segments remain, or shrinking
    /// `donor` via `Message::Bound` and migrating segments `donor -> target` once full).
    ExpandArena {
        target: u8,
        donor: u8,
        units: u32,
        flight_id: ExpandFlightId,
    },
    /// During an update, the epoch that takes requests over lacks `bytes` of device region
    /// `region` (by number): what the region's imports or growing steps need past its capacity,
    /// what it holds and what the imports in flight reserve. Every such byte comes from the
    /// leaving epoch, so the engine head creates the region's next segments, which the Storage
    /// Server grants from the leaving epoch's release plan, and answers with
    /// `Message::Answered`. A region has at most one demand without an answer.
    Demand { region: u8, bytes: u64 },
    /// Step-coalesced device/host cache presence delta emitted while multi-scheduler cache
    /// reporting is enabled (`Message::SetCacheReporting(true)`).
    CacheDelta(proto::request::wire::CacheDelta),
    /// The scheduler holds no request (`true`): none waits, runs or is kept until its end is
    /// forgotten; or it holds one again (`false`). Sent at the end of the step that changed it,
    /// so the engine reads each change once, in order with the events before it.
    Idle(bool),
    /// An epoch-switch drain or migrated-cache import hit an unrecoverable capacity/shrink failure
    /// (for example, the target's arenas cannot fit migrated cache). Reported to the daemon as a
    /// non-fatal `FaultKind::Drain` so `Updater` immediately rolls back and promotes the previous
    /// epoch without killing the process.
    DrainFailed(String),
    /// The scheduler stopped.
    Failed(Error),
}

/// Why the engine head did not give the bytes of an [`Output::Demand`] (`Message::Answered`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    /// The bytes of the demand the region still lacks after the answer: the bytes asked less
    /// the growth the region's segment table shows once the head created what it could.
    pub shortfall: u64,
    /// The refusal as the Storage Server or the engine stated it; a refusal of the Storage
    /// Server states its own shortfall on the GPU and whether the leaving epoch's retirement
    /// gives it.
    pub cause: String,
}

/// Monotonic flight identifier distinguishing each [`Output::ExpandArena`] issuance so stale
/// out-of-order `CancelExpand` receipts cannot cancel a newer expansion flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpandFlightId {
    /// Flight issued by the verified `DualExpandPolicy` state machine.
    Policy(u64),
    /// Epoch-private `kv_rw` quota-growth flight issued while sibling `kv_ro` is shared.
    PrivateQuota(u64),
}

/// What a kernel generation's graphs bound a scheduler's steps to (`Message::SetGraphs`): the
/// configuration a scheduler resolves against its groups, of the generation's batched tokens,
/// drafts and graph tiers ([`SchedulerConfig::of`]); each group's captured shapes under the
/// generation and the phases they serve, by the group's number; the candidates a request may
/// ask for at a position; and the checkpoint whose model the scheduler asks what each request
/// computes next under the generation.
/// A generation of other graph options switches every scheduler to its own, and a rollback to
/// the one the kept generation captured.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphLimits {
    /// The scheduler configuration before it is lowered to the groups ([`resolved`]).
    pub config: SchedulerConfig,
    /// The shapes each group's workers captured, which replace its capacity's.
    pub buckets: Vec<(GroupId, Vec<crate::batch::Shape>)>,
    /// The functions each group's workers serve under the generation (`Capacity::functions`),
    /// which replace its capacity's: a generation of drafts serves `"verify"` where one of none
    /// serves `"decode"`.
    pub functions: Vec<(GroupId, BTreeMap<String, u32>)>,
    /// The most likely tokens a request may ask for at a position (`max_logprobs`).
    pub max_logprobs: u32,
    /// The checkpoint whose model the scheduler asks what each request computes next
    /// (`Model::next`) under the generation: the deployment's checkpoint with the drafter the
    /// generation's options state composed into it, which the ranks' model reads too; `None` for
    /// an engine whose schedulers ask no model.
    pub model: Option<ModelCheckpoint>,
}

/// A checkpoint as the schedulers' model is opened over it ([`GraphLimits::model`]): one opening,
/// shared by the generations that read the same files. Two are equal when they are the same
/// opening, which is how a generation that keeps the serving drafter hands the serving one on, so
/// a scheduler opens its model again only for a generation that reads other files.
#[derive(Clone)]
pub struct ModelCheckpoint(pub Arc<weights::Checkpoint>);

impl PartialEq for ModelCheckpoint {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl fmt::Debug for ModelCheckpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelCheckpoint")
            .field("root", &self.0.root())
            .field("drafter", &self.0.component(hlse::checkpoint::DRAFTER))
            .finish()
    }
}

/// What one step may assemble: the step values of the
/// snapshot the step began with, lowered to what the groups' workers captured.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Budget {
    /// The configuration revision the values are of, which the step's batches name.
    pub(crate) revision: u64,
    /// Tokens of the step.
    pub(crate) tokens: u32,
    /// Calls of the step.
    pub(crate) calls: usize,
    /// Prompt tokens one request prefills in the step, at most `tokens`.
    pub(crate) chunk: u32,
    /// Waiting requests before a submission is refused; unbounded when `None`.
    pub(crate) queued: Option<usize>,
    /// Whether the step reads and writes cached prefixes, where the group's cache does.
    pub(crate) prefix_caching: bool,
    /// Whether the step offloads pages to the host tier, where the group's cache does.
    pub(crate) host_tier: bool,
    /// The bytes the copies started with each of the step's batches move together over the
    /// batch's group, which the batch carries to every rank.
    pub(crate) copy_budget: u64,
    /// The state blocks a running request of a model that keeps a recurrent state holds: its
    /// live block, and in a deployment that speculates a block per token a verification
    /// evaluates (`crate::batch::cache::state_blocks`).
    pub(crate) state_blocks: u32,
}

impl Budget {
    /// The budget of a step under `tuning` within `ceilings`, for a scheduler resolved to
    /// `config`: a value the snapshot leaves unstated is the scheduler's own (the step's tokens:
    /// the widest captured prefill bucket's, else the longest sequence) or the step's tokens (the
    /// prefill chunk); the calls are at most the running requests; every value is at least one
    /// and at most what the workers captured.
    pub(crate) fn of(tuning: &Tuning, ceilings: &Ceilings, config: &SchedulerConfig) -> Self {
        let count = |value: NonZeroUsize| u32::try_from(value.get()).unwrap_or(u32::MAX);
        let resolved = u32::try_from(config.max_num_batched_tokens).unwrap_or(u32::MAX);
        let tokens = tuning
            .max_num_batched_tokens
            .map_or(resolved, count)
            .clamp(1, ceilings.tokens.max(1));
        let chunk = tuning
            .chunked_prefill_size
            .map_or(tokens, count)
            .clamp(1, tokens);
        let calls = tuning
            .max_batch
            .get()
            .min(ceilings.rows)
            .min(config.max_running_requests)
            .max(1);
        Self {
            revision: tuning.revision,
            tokens,
            calls,
            chunk,
            queued: tuning.max_queued_requests.map(NonZeroUsize::get),
            prefix_caching: tuning.prefix_caching,
            host_tier: tuning.host_tier,
            copy_budget: tuning.copy_budget.unwrap_or(0),
            state_blocks: crate::batch::cache::state_blocks(
                u32::try_from(config.draft_tokens).unwrap_or(u32::MAX),
            ),
        }
    }
}

/// The `Migratable` a request leaves with for `cause`, naming no stored step: a preempted video
/// request's stored step is written into it when its `Save` is responded to.
pub(super) fn migratable(cause: MigrationCause) -> Event {
    Event::Migratable {
        cause,
        denoised_steps: 0,
        stored_layout: Vec::new(),
        lend: None,
    }
}

/// The base's clock, in seconds since the Unix epoch, at the instant `at`.
pub(super) fn unix_secs(at: Instant) -> f64 {
    registry::clock::at(at) as f64 / 1e9
}

/// The owner a request names.
pub(super) fn owner_of(request: &runtime::Request) -> Option<OwnerId> {
    match request {
        runtime::Request::Attach { owner, .. }
        | runtime::Request::Detach { owner, .. }
        | runtime::Request::Pin { owner, .. }
        | runtime::Request::Take { owner, .. }
        | runtime::Request::Release { owner, .. }
        | runtime::Request::Commit { owner, .. }
        | runtime::Request::Clone { owner, .. }
        | runtime::Request::Lend { owner, .. }
        | runtime::Request::Import { owner, .. }
        | runtime::Request::Load { owner, .. }
        | runtime::Request::Save { owner, .. }
        | runtime::Request::Restore { owner, .. }
        | runtime::Request::Replicate { owner, .. } => Some(*owner),
        runtime::Request::Grow { items, .. } => items.first().map(|(owner, _)| *owner),
        _ => None,
    }
}

/// One item of a `Grow`: the owner and its reaches, each a context class and the position after
/// the last one the step needs placed in it.
pub(super) type GrowItem = (OwnerId, Vec<(u8, u32)>);

/// The stamps of a request that carries them.
pub(super) fn stamps_of(request: &mut runtime::Request) -> Option<&mut runtime::Stamps> {
    match request {
        runtime::Request::Detach { after, .. }
        | runtime::Request::Release { after, .. }
        | runtime::Request::Commit { after, .. }
        | runtime::Request::Lend { after, .. }
        | runtime::Request::Finish { after, .. }
        | runtime::Request::Replicate { after, .. } => Some(after),
        _ => None,
    }
}

pub(super) fn storage_error(error: storage::Error) -> Error {
    Error::Storage(error.to_string())
}

/// Forwards the rings of a scheduler's doorbell to its loop ([`Scheduler::run`]).
///
/// The loop waits on its inbox, a channel, and the doorbell is a descriptor, which a channel
/// cannot be waited on together with. The relay's thread blocks on the doorbell, takes each
/// ring and sends it on a channel of its own, which the loop waits on beside its inbox; rings
/// the loop has not taken yet coalesce into one. The thread ends when the relay is dropped:
/// it waits on its end of a socket pair beside the doorbell, whose other end the relay holds.
pub(super) struct Relay {
    /// One message per ring the loop has not taken yet, at most one.
    pub(super) rings: Receiver<()>,
    /// Closing it ends the thread.
    stop: std::os::unix::net::UnixStream,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Relay {
    /// Starts the relay of `queue`'s doorbell.
    ///
    /// # Errors
    ///
    /// Fails when the doorbell cannot be duplicated, the socket pair made, or the thread
    /// started.
    pub(super) fn start(queue: &QueuePair) -> std::io::Result<Self> {
        let doorbell = queue.doorbell().try_clone_to_owned()?;
        Self::start_fd(doorbell)
    }

    fn start_fd(doorbell: std::os::fd::OwnedFd) -> std::io::Result<Self> {
        let (stop, stopped) = std::os::unix::net::UnixStream::pair()?;
        let (ring, rings) = crossbeam_channel::bounded(1);
        let thread = std::thread::Builder::new()
            .name("scheduler-doorbell".into())
            .spawn(move || relay_loop(doorbell, stopped, ring))?;
        Ok(Self {
            rings,
            stop,
            thread: Some(thread),
        })
    }
}

/// Polls `doorbell` and `stopped` until either `stopped` closes, `doorbell` encounters a fatal
/// poll error/hangup (`POLLERR | POLLHUP | POLLNVAL`), or `read` fails fatally; dropping `ring`
/// notifies the scheduler loop that the doorbell closed instead of spinning at 100% CPU.
fn relay_loop(
    doorbell: std::os::fd::OwnedFd,
    stopped: std::os::unix::net::UnixStream,
    ring: crossbeam_channel::Sender<()>,
) {
    use std::os::fd::AsRawFd as _;

    let mut count = [0_u8; 8];
    loop {
        let mut descriptors = [
            libc::pollfd {
                fd: doorbell.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: stopped.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // SAFETY: poll borrows this live array only for the call.
        let polled = unsafe { libc::poll(descriptors.as_mut_ptr(), 2, -1) };
        if polled < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return;
        }
        // The relay's end closed: the scheduler stopped.
        if descriptors[1].revents != 0 {
            return;
        }
        let revents = descriptors[0].revents;
        if revents & libc::POLLIN != 0 {
            // SAFETY: an eventfd/pipe read into a live 8-byte buffer; fd is non-blocking.
            let n = unsafe { libc::read(doorbell.as_raw_fd(), count.as_mut_ptr().cast(), 8) };
            if n > 0 {
                // A full channel already holds a ring the loop has not taken.
                let _ = ring.try_send(());
            } else if n == 0 {
                return;
            } else {
                let kind = std::io::Error::last_os_error().kind();
                if !matches!(
                    kind,
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                ) {
                    return;
                }
            }
        }
        if revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
            return;
        }
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        // Closing the relay's end of the socket pair ends the thread's poll.
        let _ = self.stop.shutdown(std::net::Shutdown::Both);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// What a scheduler's groups bound its steps to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ceilings {
    /// Tokens of one step, and of one prefill chunk: the widest prefill bucket the workers
    /// captured; `u32::MAX` when they captured none, and nothing binds.
    pub tokens: u32,
    /// Calls of one step: the largest bucket's rows; `usize::MAX` when none binds.
    pub rows: usize,
}

/// The ceilings of a scheduler whose workers captured the buckets of `capacities`: the step's
/// tokens and a prefill chunk at most the widest prefill bucket's tokens, its calls at most the
/// largest bucket's rows. A bound no captured bucket states (no group captured a prefill, or any,
/// bucket: no such batch is formed) does not bind.
pub fn ceilings<'a>(capacities: impl IntoIterator<Item = &'a Capacity>) -> Ceilings {
    let buckets: Vec<&crate::batch::Shape> = capacities
        .into_iter()
        .flat_map(|capacity| &capacity.buckets)
        .collect();

    let tokens = buckets
        .iter()
        .filter(|shape| shape.is_prefill())
        .map(|shape| shape.tokens)
        .max()
        .unwrap_or(u32::MAX);
    let rows = buckets
        .iter()
        .map(|shape| shape.rows as usize)
        .max()
        .unwrap_or(usize::MAX);

    Ceilings { tokens, rows }
}

#[cfg(test)]
mod relay_tests {
    use std::io::Write as _;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    use super::Relay;

    #[test]
    fn relay_exits_on_doorbell_hup_instead_of_spinning() {
        let (mut writer, reader) = UnixStream::pair().unwrap();
        reader.set_nonblocking(true).unwrap();
        let relay = Relay::start_fd(reader.into()).unwrap();

        writer.write_all(&1u64.to_ne_bytes()).unwrap();
        relay
            .rings
            .recv_timeout(Duration::from_secs(2))
            .expect("relay should forward readable doorbell ring");

        drop(writer);
        let closed = relay.rings.recv_timeout(Duration::from_secs(2));
        assert!(
            matches!(
                closed,
                Err(crossbeam_channel::RecvTimeoutError::Disconnected)
            ),
            "closing the doorbell peer must terminate Relay cleanly, got {closed:?}"
        );
    }
}
