//! Executor trait, scheduler outputs, bound/reclaim outcomes, graph limits, and request helpers.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use proto::config::SchedulerConfig;
use proto::report::SchedulerStats;
use proto::request::{Event, MigrationCause, RequestId};
use storage::Key;
use storage::runtime::{self, GroupId, OwnerId};

use crate::batch::{BatchId, ScheduleOutput};

use super::Error;

/// The executor of a scheduler's worker groups, as the scheduler drives it: the seam between the
/// scheduler, which decides through the core's machines what each batch computes and which pages
/// each request holds, and the workers, which run the batches and keep the device tables.
///
/// - `submit`: the batch's output arrives exactly once as `Message::Output`. Each call row of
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
///     `Message::Submit`;
///   - `None` / `Freed { pages }`: no table names these pages any more (the tables check it);
///   - `Copy` and the responses to a copy's `Finish` (`Loaded`, `Cloned`, `Duplicate`): as before,
///     the copy is queued, and its `Finish { copy, ok, after }` returns in `Message::Submit`.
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
///   one of them returns in `Message::Submit`. A given-up copy that has started is covered by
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

    /// Reports whether the scheduler currently holds in-flight real batches on `group` so
    /// expert-union workers defer fallback `expert_join`s while active and flush them immediately
    /// on transitioning to idle.
    fn set_group_active(&self, _group: GroupId, _active: bool) {}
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
    /// A borrower may need the answer before it can return the loan.
    /// Only the second pass may save and preempt the remaining holders: `yields` then states
    /// the published blocks whose pages lie past the bound, as the pool resolved the region's
    /// tail pages by address (`Message::TailPages`). The scheduler places pages but does not
    /// know which page a mapped cached block occupies, so these keys alone tell which running
    /// requests hold pages past the bound and which of their blocks the host must keep before
    /// they give way; the blocks below the bound stay on the device. `reservations` are those
    /// the engine made for the host copies of the tail (`Message::TailDemand`): every host
    /// store the bound issues to keep a block of the tail takes its units from them, both the
    /// yield's and, in a pass that does not yield, the store of a block that lost its last
    /// holder while the bound waited. A reclaim bound is sent with no deadline: the scheduler
    /// answers it once its region is within it, or as held as soon as no release it issued can
    /// move the region further (`serving::bounds`).
    Reclaim {
        tail: Arc<[Key]>,
        yields: bool,
        await_lends: bool,
        reservations: Reservations,
    },
    /// A donor arena shrink that evicts unheld cached blocks below the bound and compacts
    /// movable held tail pages below it without preempting running requests. Answers
    /// [`Bounded::Held`] as soon as neither eviction nor compaction can make further progress.
    Compact,
}

impl BoundMode {
    pub(in crate::scheduler) fn yields(&self) -> bool {
        matches!(self, Self::Yield | Self::Reclaim { yields: true, .. })
    }

    /// Whether a reclaim bound may perform a one-shot wait under its armed allocator bound for
    /// active same-epoch P/D handoff lends on the arena before settling [`Bounded::Held`].
    pub(in crate::scheduler) fn awaits_lends(&self) -> bool {
        matches!(
            self,
            Self::Reclaim {
                await_lends: true,
                ..
            }
        )
    }

    /// The published blocks past a reclaim bound, used by both passes to identify running
    /// requests holding unowned read-only cached blocks past the bound.
    pub(in crate::scheduler) fn reclaim_tail(&self) -> Option<&[Key]> {
        match self {
            Self::Reclaim { tail, .. } => Some(tail),
            Self::Wait | Self::Yield | Self::Compact => None,
        }
    }

    /// The published blocks past the bound whose holders give way, when the mode yields them.
    pub(in crate::scheduler) fn yielded_tail(&self) -> Option<&[Key]> {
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
    /// the units its pages reach, how many running requests hold pages past the bound (the
    /// rest are cached blocks a request still maps, or pages the pool stated without an owner),
    /// and how many active same-epoch non-drain P/D handoff lends stand on the region's arena
    /// (excluding cross-epoch drain lends, and `0` after a yielding bound already waited once
    /// for its snapshot).
    Held {
        units: u32,
        reach: u32,
        requests: usize,
        lends: usize,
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
    /// Per-context-class count of live unheld blocks that could not be submitted because this
    /// pass's host reservation reached its granted unit limit (`remaining == 0`). Non-empty only
    /// when a concurrent state change (e.g. `EvictHost`) caused live unheld demand to exceed the
    /// initial reservation; callers renew reservations for `shortfall` and run one follow-up pass.
    pub shortfall: Vec<u32>,
}

/// What leaves the scheduler's thread, on its one channel (vLLM's `EngineCoreOutputs`).
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "a request's event and the statistics travel by value as the message itself"
)]
pub enum Output {
    /// Requests' events, to the daemon, each request's in the order they happened: every event
    /// one batch's output produced together, once all of its calls are applied (`Scheduler`'s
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
    /// The standing lend of `request` ended (its importer returned it, or this scheduler detached
    /// the lent owner), so ingress no longer needs to route late cancellations for `request`.
    LendEnded(RequestId),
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
    /// `region` (by number) past the scheduler's backed capacity `baseline` (for a dual arena, the
    /// combined backed capacity of its writable and read-only halves): what the region's imports or
    /// growing steps need past its capacity, what it holds and what the imports in flight reserve.
    /// Every such byte comes from the leaving epoch, so the engine head ensures the region reaches
    /// `baseline + bytes` — creating only segments not already granted by concurrent growth — and
    /// answers with `Message::Answered`. A region has at most one demand without an answer.
    Demand {
        region: u8,
        bytes: u64,
        baseline: u64,
    },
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
}

/// What a kernel generation's graphs bound a scheduler's steps to (`Message::SetGraphs`): the
/// configuration a scheduler resolves against its groups, of the generation's batched tokens,
/// drafts and graph tiers (`SchedulerConfig::of`); each group's captured shapes under the
/// generation and the phases they serve, by the group's number; the candidates a request may
/// ask for at a position; and the checkpoint whose model the scheduler asks what each request
/// computes next under the generation.
/// A generation of other graph options switches every scheduler to its own, and a rollback to
/// the one the kept generation captured.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphLimits {
    /// The scheduler configuration before it is lowered to the groups (`resolved`).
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

/// The `Migratable` a request leaves with for `cause`, naming no stored step: a preempted video
/// request's stored step is written into it when its `Save` is responded to.
pub(in crate::scheduler) fn migratable(cause: MigrationCause) -> Event {
    Event::Migratable {
        cause,
        denoised_steps: 0,
        stored_layout: Vec::new(),
        lend: None,
    }
}

/// The owner a request names.
pub(in crate::scheduler) fn owner_of(request: &runtime::Request) -> Option<OwnerId> {
    match request {
        runtime::Request::Attach { owner, .. }
        | runtime::Request::Detach { owner, .. }
        | runtime::Request::Pin { owner, .. }
        | runtime::Request::Take { owner, .. }
        | runtime::Request::Release { owner, .. }
        | runtime::Request::Commit { owner, .. }
        | runtime::Request::Seal { owner, .. }
        | runtime::Request::Clone { owner, .. }
        | runtime::Request::Lend { owner, .. }
        | runtime::Request::Import { owner, .. }
        | runtime::Request::Load { owner, .. }
        | runtime::Request::Save { owner, .. }
        | runtime::Request::Restore { owner, .. }
        | runtime::Request::Replicate { owner, .. } => Some(*owner),
        runtime::Request::Grow { items, .. } => items.first().map(|(owner, _)| *owner),
        runtime::Request::Evict { .. }
        | runtime::Request::EvictHost { .. }
        | runtime::Request::Store { .. }
        | runtime::Request::Prefetch { .. }
        | runtime::Request::List
        | runtime::Request::SetTarget { .. }
        | runtime::Request::Reply { .. }
        | runtime::Request::Moved { .. }
        | runtime::Request::Finish { .. }
        | runtime::Request::Instance
        | runtime::Request::Lease { .. }
        | runtime::Request::Owners
        | runtime::Request::SwapOut { .. }
        | runtime::Request::Admission { .. } => None,
    }
}

/// One item of a `Grow`: the owner and its reaches, each a context class and the position after
/// the last one the step needs placed in it.
pub(in crate::scheduler) type GrowItem = (OwnerId, Vec<(u8, u32)>);

/// The stamps of a request that carries them.
pub(in crate::scheduler) fn stamps_of(
    request: &mut runtime::Request,
) -> Option<&mut runtime::Stamps> {
    match request {
        runtime::Request::Detach { after, .. }
        | runtime::Request::Release { after, .. }
        | runtime::Request::Commit { after, .. }
        | runtime::Request::Seal { after, .. }
        | runtime::Request::Lend { after, .. }
        | runtime::Request::Finish { after, .. }
        | runtime::Request::Replicate { after, .. } => Some(after),
        runtime::Request::Attach { .. }
        | runtime::Request::Pin { .. }
        | runtime::Request::Take { .. }
        | runtime::Request::Clone { .. }
        | runtime::Request::Evict { .. }
        | runtime::Request::EvictHost { .. }
        | runtime::Request::Load { .. }
        | runtime::Request::Store { .. }
        | runtime::Request::Save { .. }
        | runtime::Request::Restore { .. }
        | runtime::Request::Prefetch { .. }
        | runtime::Request::List
        | runtime::Request::SetTarget { .. }
        | runtime::Request::Import { .. }
        | runtime::Request::Grow { .. }
        | runtime::Request::Reply { .. }
        | runtime::Request::Moved { .. }
        | runtime::Request::Instance
        | runtime::Request::Lease { .. }
        | runtime::Request::Owners
        | runtime::Request::SwapOut { .. }
        | runtime::Request::Admission { .. } => None,
    }
}
