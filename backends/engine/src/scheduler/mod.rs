//! The scheduler of one data-parallel rank: the backend of the serving machine.
//!
//! One [`Scheduler`] runs on its own thread. The verified serving machine
//! (`hlse_core::serving::Serving`) decides every request's life: its admission, the positions
//! of each step, the pages each step reserves, what each step's end commits, publishes, maps and
//! releases, the tokens its client is told, and its end. The scheduler performs the machine's
//! outputs and returns every completion as an input ([`serving`]); it keeps no table that decides
//! anything. What reaches its thread arrives as a [`Message`] on one channel, what it reports
//! leaves as an [`Output`], the batches it forms go to the [`Executor`] of its worker groups, and
//! the buffer pool is programmed through its queue pair ([`queue`]), whose completions it reads and
//! never waits for.
//!
//! Domain responsibilities are decomposed into cohesive state owners:
//! - [`policy`]: configuration, live tuning budget, captured-graph limits, numerics, rank identity.
//! - [`requests`]: execution cache (`Entry`) synchronized with its reverse owner index and queues.
//! - [`execution`]: in-flight launches, reservations, slot retirement, and rank-namespaced IDs.
//! - [`block_tracker`]: published block catalogue, commit/pin multi-index tables, eviction queues.
//! - [`arenas`]: context layout metadata, mapped-segment limits, dual-arena expansion, resizes, bounds.
//! - [`serving::tier`]: host-tier catalogue, stores, loads, demotion, and switch-host detach.
//! - [`handoff`]: cross-epoch lending, imports, pre-copy holders, in-place adoption, group moves.
//! - [`observability`]: outbox-ordered output channel, statistics, warning rate-limiters, probes.
//! - [`lifecycle`]: pause/resume boundaries, shrinking/lending drains, fault/shutdown teardown.
//!
//! The loop, [`Scheduler::run`], is vLLM's `EngineCore.run_busy_loop`: each pass applies every
//! message that arrived ([`Scheduler::apply`]) and takes one [`Scheduler::step`], which reads the
//! completion queue, admits, lends the step's decision and writes the step's requests into the
//! submission queue. The loop blocks only after a step that formed no batch, until the next
//! message, the next statistics second, or the buffer pool's ring of the queue pair's doorbell.

mod allocator;
mod arenas;
mod block_tracker;
mod catalogue;
pub(crate) mod chains;
pub(crate) mod cost;
mod entry;
mod execution;
mod group;
mod handoff;
mod images;
mod lifecycle;
mod media;
mod observability;
mod package;
mod policy;
pub(crate) mod prefix_seed;
mod probes;
mod queue;
mod requests;
mod rows;
mod serving;
mod spans;
mod stats;
pub(crate) use stats::STATS_PERIOD;
mod types;
#[cfg(test)]
pub(crate) use types::tests;

use std::collections::{BTreeSet, HashMap};
use std::os::fd::BorrowedFd;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, Sender, TryRecvError};
use hlse_core::Machine as _;
use hlse_core::dual_pool::ExpandInput;
use hlse_core::scheduler::Budget as CoreBudget;
use hlse_core::serving::{Control, ControlInput, Input, Serving, ServingConfig};
use proto::config::{SchedulerConfig, Tuning, WorkerGroupConfig};
use proto::request::{Event, FinishReason, GenerationLimits, MigrationCause, RequestId};
use storage::queue::Lane;
use storage::runtime::{self, GroupId, OwnerId};
use storage::{Interest, QueuePair, Signals};

use crate::batch::{BatchId, BatchOutput, Capacity, Generations, Numerics, ScheduleOutput};

use arenas::{ArenaState, ContextDecls};
use block_tracker::BlockTracker;
use execution::ExecutionState;
pub(crate) use group::WorkerGroup;
use group::{declarations, resolved};
use handoff::{HandoffState, PendingImport};
use lifecycle::LifecycleState;
use observability::Observability;
pub use package::Fault;
pub(crate) use package::ISOLATION_KEY;
use package::Schedule;
pub use package::{Preparation, Prepared};
/// A schedule's object table, which the process's tests read beside every other host's.
#[cfg(test)]
pub(crate) use package::{Records, objects};
use policy::StepPolicy;
use probes::BlockEvent;
use queue::{ClassShape, Pair};
use requests::RequestRegistry;
use serving::{Listing, TierState};
pub(crate) use types::Budget;
pub use types::{
    BatchFailure, BoundMode, Bounded, Ceilings, ChunkHolders, Clock, DemotedUnheld, Error,
    Executor, ExpandFlightId, FailureSource, GraphLimits, Handed, KeepFailure, Mapping,
    ModelCheckpoint, Output, Refusal, Reservations, SegmentHolders, StoreLoss, TailState, ceilings,
};

/// Result of one [`Scheduler::step_with_yield`] turn.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::scheduler) struct StepOutcome {
    /// Whether this step formed at least one GPU batch.
    pub(in crate::scheduler) formed: bool,
    /// Whether online-paced `preempt_yielding` or `readmit` yielded at the step budget with
    /// immediately actionable requests still waiting for the next step.
    pub(in crate::scheduler) more_work: bool,
}

/// Parameters for a cross-replica (`ToEngine::Follow`) streaming KV follow request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FollowRequest {
    /// Remote Storage Server TCP endpoint (`None` for same-host pool).
    pub endpoint: Option<String>,
    /// Lender Storage Server session ID.
    pub session: u32,
    /// Lender owner ID on `session`.
    pub owner: OwnerId,
    /// Total prompt token count (determines full committed blocks to follow).
    pub prompt_tokens: u32,
    /// Request trace ID (`0` if untraced).
    pub trace: u64,
}

/// What reaches the scheduler's thread, on its one channel (vLLM's engine-core input queue).
///
/// The buffer pool's completions and capacity words are not messages: the thread reads them
/// from its queue pair at every pass of its loop. Every operation at a batch boundary (a policy
/// or kernel generation switch, sleep and wake, an expert commit, a cache flush) is the engine
/// Exact unseeded pre-copy byte demand reported by a target scheduler (`Message::PrecopyDemand`)
/// together with the distinct local predecessor owner count (`owners`) those bytes cover, so
/// multi-host cross-layout switches (e.g. 2-host `DP8 -> TP8`) can scale unseeded per-request
/// demand proportionally to cluster-wide active requests without multiplying deduplicated shared
/// prefix bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrecopyDemand {
    pub owners: usize,
    pub regions: Vec<(u8, u64)>,
}

/// sending `Pause`, doing its work once the reply arrives, and sending `Resume`.
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "a batch and its output travel once per batch, by value, as the message itself"
)]
pub enum Message {
    /// A request from the daemon, with the event window its consumer stated and, for a media
    /// request, the containers of its conditions in condition order (none for a token request).
    AddRequest(
        proto::request::Request,
        std::num::NonZeroU32,
        Vec<std::sync::Arc<proto::MappedMedia>>,
    ),
    /// A warm-up request of the engine, with the event window it is scheduled under: served like a
    /// request from the daemon, under an id the scheduler gives it, with its events dropped
    /// ([`Scheduler::warm_up`]).
    WarmUp(Box<proto::request::GenerationRequest>, std::num::NonZeroU32),
    /// End a request: `Cancelled`, `Aborted`, or `Stop` when a handler ended the response early.
    Cancel(RequestId, FinishReason),
    /// The events of a request its consumer took: credit returned.
    Consumed(RequestId, u32),
    /// A submitted batch's output, from the executor, exactly once per batch.
    Output(ScheduleOutput, Result<BatchOutput, Error>),
    /// From the executor: the requests a group's workers applied to its device block tables,
    /// each with the group's stamp, and the stamped `Finish` of each copy they ran.
    Submit(Vec<runtime::Request>),
    /// From the executor: worker forward observations completed outside a batch result (for
    /// example host-tier copy stream time drained when a copy completion stamp lands).
    Observed(proto::report::ForwardStats),
    /// From the executor: a job of a worker group outside a batch, a `map` or a `stamp`, failed.
    /// The group's device block tables lack what the scheduler counts on, so it fails at once.
    Failed(Error),
    /// Form no batch of requests; the reply is sent once nothing is in flight. A paused scheduler
    /// still gives a group the batch of no rows that carries out its pending moves
    /// (`Scheduler::carry`), which the work at the boundary may wait for.
    Pause(Sender<()>),
    /// As `Pause`, and from the reply to `Resume` submit nothing at all, the batch that carries
    /// out pending moves included: what the ranks serve changes at this boundary, and a batch
    /// names a function of the ranks as the scheduler knew them when it formed it. The moves
    /// that wait are carried out after `Resume`.
    Halt(Sender<()>),
    Resume,
    /// The predecessor whose regions this scheduler shares is retired and publishes nothing
    /// more: the scheduler learns the buffer pool's catalogue again, forgetting the blocks the
    /// pool no longer holds, with no request waiting for the listing
    /// ([`Scheduler::list_catalogue`]).
    Relist,
    /// Admit nothing new; waiting requests are ended immediately as migratable for the cause, and
    /// running requests end or migrate by the deadline (with no deadline, every running request
    /// runs to completion). With the first `true`, give device memory back via `SetTarget`. With
    /// the second `true`, a request still running at the deadline migrates with a lend of its
    /// committed positions, for the KV cache's lease, instead of being evicted. The reply is sent
    /// once no request remains and every lend the drain made ended, leaving the scheduler paused
    /// until `Resume`.
    Drain(MigrationCause, Option<Instant>, bool, bool, Sender<()>),
    /// What a schedule of this scheduler is instantiated over (`Preparation`): the reply,
    /// which another thread instantiates a schedule with beside serving.
    Prepare(Sender<Preparation>),
    /// The schedule a `Prepare`'s reply instantiated serves from the next step, the serving one
    /// kept; the reply is sent once it serves, and the serving schedule is untouched on failure.
    SetSchedule(Box<Prepared>, Sender<Result<(), Error>>),
    /// Serve the schedule the last `SetSchedule` replaced.
    RollbackSchedule(Sender<Result<(), Error>>),
    /// Drop the schedule kept for rollback.
    CommitSchedule,
    /// Key every block from the next batch on by the numerics the batches compute with from
    /// there: a generation's switch, its commit and its rollback, at a boundary of every
    /// scheduler (`Scheduler::renumber`). When the second flag is set (an untrusted rollback),
    /// running requests are preempted and resumed from pre-trial trusted blocks even if the
    /// numerics did not change. The reply is sent once the scheduler took them.
    Numerics(Numerics, bool, Sender<()>),
    /// Form every batch from the next step on within what a kernel generation's graphs capture
    /// (`GraphLimits`): the generation of other graph options that switches, or the one a
    /// rollback serves again. The reply is sent once the scheduler took them.
    SetGraphs(Arc<GraphLimits>, Sender<()>),
    /// Wake an idle scheduler so it immediately takes a step and applies the latest [`Tuning`]
    /// snapshot (`report_period`, `kv_events`, `starvation_timeout`, `schedule_fuel`, etc.).
    Retune,
    /// Evict every cached block the scheduler knows of; the requests it holds keep theirs. The
    /// reply is sent once the evictions are submitted.
    Flush(Sender<()>),
    /// `Resize { region, units }` at the buffer pool, the region by its number; the reply, sent at
    /// its `Resized`, is the units the region reached, which a shrink and a grow may stop short of.
    Resize(u8, u32, Sender<u32>),
    /// Dual-arena `ExpandArena` resize for `region` to `units`: linearized on the scheduler thread
    /// against active handover `Fence`s and `BoundMode::Wait`/`BoundMode::Compact` bounds. When a
    /// handover fence or bound is active on `region`, replies `None` without disturbing the bound;
    /// otherwise performs the resize and replies `Some(reached_units)`.
    ExpandResize(u8, u32, Sender<Option<u32>>),
    /// The region (by number) has growth outstanding toward `Some(units)`.
    Growing(u8, Option<u32>),
    /// The engine head's answer to the scheduler's `Output::Demand` for device region `region`
    /// (by number): `None` once the region grew by the bytes asked, its `Resize` sent before
    /// this answer; otherwise the refusal with the bytes the region still lacks
    /// ([`Scheduler::answered`]).
    Answered {
        region: u8,
        refusal: Option<Refusal>,
    },
    /// Sets the total physical units (`ro + rw + free`) backing the dual-arena pool whose mutable
    /// region is numbered `u8`, tagged with a monotonic mirror version (`u64`) so stale
    /// out-of-order receipts are rejected.
    PoolCapacity(u8, u32, u64),
    /// Updates the unmapped free-pool units backing the dual-arena pool whose region is numbered
    /// `u8`, tagged with a monotonic mirror version (`u64`).
    PoolFree(u8, u32, u64),
    /// Cancels an in-flight dual-arena expansion for `target` locally on the scheduler, matching
    /// only `flight_id` and optionally applying a real versioned `free_units` observation.
    CancelExpand {
        target: u8,
        flight_id: ExpandFlightId,
        free_units: Option<(u32, u64)>,
        donor_pinned: bool,
    },
    /// Reports the open session count naming device region `u8`, tagged with a monotonic mirror
    /// version (`u64`) so stale out-of-order RPC receipts cannot overwrite newer counts.
    RegionSessions(u8, u32, u64),
    /// Bound the region (by number) to `units`, which the pages it holds may still reach past.
    Bound(u8, u32, Option<Instant>, BoundMode, Sender<Bounded>),
    /// Store to the host tier the unoffered published blocks of context classes mapped onto
    /// `region` whenever shrinking `region` to `units` reduces its current mapped capacity;
    /// reply with the blocks demoted once every store issued ends.
    Demote(u8, u32, Sender<u32>),
    /// Queries the Storage Server's `Owners` listing and returns exact per-region KV byte
    /// deficits needed above current allocator capacity for `precopy_beside`, paired with the
    /// distinct predecessor owner count they cover.
    PrecopyDemand(Sender<PrecopyDemand>),
    /// Follow this scheduler's assigned sources and reply with the ones it actually holds.
    Precopy(Sender<Vec<proto::request::wire::PrecopySource>>),
    /// Replies immediately with the scheduler's live active request count (running + waiting) so
    /// a successor's `ready_promotion` can size pre-mapped leading step-page chunks for all
    /// migrating requests, including same-layout and weight-incompatible switches whose
    /// `Precopy` holds fewer sources than live requests.
    ActiveRequests(Sender<usize>),
    /// Inspects occupancy past `units` on device region `region` (by number) using the
    /// scheduler's own allocator and published block catalogue.
    InspectTail(u8, u32, Sender<TailState>),
    /// Identifies physical pages that extend beyond a proposed segment boundary.
    TailPages(u8, u32, Sender<storage::protocol::TailPages>),
    /// Counts, per context class, the host copies the published blocks past a reclaim bound
    /// need before the bound's pages can be given back ([`Scheduler::tail_host_demand`]).
    /// The host copies, per context class, that the tail blocks need before their pages can be
    /// given back: each block [`Scheduler::host_copy_needed`] names, once. When `include_held`
    /// (`bool`) is `true` (a yielding reclaim bound that may preempt holders and store their
    /// blocks), held blocks are counted alongside unheld ones; when `false` (an unheld-only
    /// demotion for a release plan), held blocks are skipped.
    TailDemand(
        std::sync::Arc<[storage::protocol::CachedBlock]>,
        bool,
        Sender<Vec<u32>>,
    ),
    /// The holders of each tail segment of device region `u8` (by number) whose byte starts are
    /// the ascending offsets given, the last segment running to the region's end, from the cached
    /// blocks the pool resolved by address past the first start ([`Scheduler::segment_holders`]).
    Holders(
        u8,
        Vec<u64>,
        std::sync::Arc<[storage::protocol::CachedBlock]>,
        Sender<Vec<SegmentHolders>>,
    ),
    /// The step-page chunks every rank of group `GroupId` maps, as the engine states them after
    /// it mapped or released chunks or resized the group's `slots` region: a continuation whose
    /// holder's row lies in a chunk now mapped is admitted ([`WorkerGroup::set_step_chunks`]).
    StepChunks(storage::runtime::GroupId, crate::storage::pool::StepChunks),
    /// An `Output::MapStepChunks` request for `GroupId` failed to map `Vec<u32>` (for example,
    /// due to a GPU quota refusal): clears the in-flight ask guard and defers retries until room
    /// changes ([`WorkerGroup::fail_step_chunks`]).
    StepChunksFailed(storage::runtime::GroupId, Vec<u32>),
    /// The holders of each mapped step-page chunk of group `GroupId`, ascending by chunk: the
    /// requests whose owners are attached on a row of the chunk's slots and not lent
    /// ([`Scheduler::slot_holders`]). A release plan of the leaving epoch lists the chunks with
    /// them.
    SlotHolders(storage::runtime::GroupId, Sender<Vec<ChunkHolders>>),
    /// A release plan of the leaving epoch fences the byte intervals `[start, end)` of device
    /// region `u8` (by number): no page is placed overlapping any interval and no admission maps
    /// a cached block there; an empty list lifts the region's fence ([`Scheduler::set_fence`]).
    Fence(u8, Vec<(u64, u64)>),
    /// Atomically completes phase 1 -> phase 2 handoff for a dual-arena relocation on device
    /// region `region` (by number): lowers the allocator bound to `new_units`, adopts each movable
    /// page wholly inside `windows` (`(src_start, src_end, shift)`) at its alias destination
    /// `offset - shift`, lifts the hole fence, queues all relocation moves for the next `migrate`
    /// upcall (unbatched), and signals `drained` once no held page ends past `new_units`.
    Relocate {
        region: u8,
        new_units: u32,
        windows: Vec<(u64, u64, u64)>,
        drained: Sender<()>,
    },
    /// Returns the offsets of pages in device region `region` that block a relocation: pages
    /// overlapping any `borrowed` byte range `[start, end)`, plus pages overlapping a mover slot
    /// in `movers` (`(slot_start, slot_end, shift)`) that are fixed or not wholly relocatable
    /// inside `(slot_start.max(shift), slot_end)`.
    RelocatePages {
        region: u8,
        borrowed: Vec<(u64, u64)>,
        movers: Vec<(u64, u64, u64)>,
        reply: Sender<storage::protocol::TailPages>,
    },
    /// Returns the holders of the non-relocatable pages of device region `region` (pages
    /// overlapping `borrowed` or non-relocatable/fixed in `movers`), using cached blocks `blocks`
    /// resolved by address for unowned pages.
    RelocateHolders {
        region: u8,
        borrowed: Vec<(u64, u64)>,
        movers: Vec<(u64, u64, u64)>,
        blocks: std::sync::Arc<[storage::protocol::CachedBlock]>,
        reply: Sender<SegmentHolders>,
    },
    /// Answers `true` once no page in device region `region` blocks relocation over `borrowed`
    /// and `movers`, waking event-driven on `Completion::Freed` (or `false` if the scheduler
    /// shuts down).
    WaitRelocateClear {
        region: u8,
        borrowed: Vec<(u64, u64)>,
        movers: Vec<(u64, u64, u64)>,
        reply: Sender<bool>,
    },
    /// Before `handover::describe_release` fences a dual-arena `kv_ro` region `u8`, asks the
    /// scheduler's `DualExpandPolicy` for an expansion flight covering any current per-size-class
    /// `writable_next_block_places` slot deficit on its paired `kv_rw` so the handover thread can
    /// provision `kv_rw` synchronously before locking `kv_ro`.
    ProvisionDualWritable(u8, Sender<Option<(u8, u8, u32, ExpandFlightId)>>),
    /// No release plan currently stands on any GPU of this epoch: every arena fence is lifted,
    /// while the terminals of handed requests stay held until the switch ends
    /// ([`Scheduler::unfence`]).
    Unfence,
    /// The switch ended while this epoch keeps serving (the update rolled back or finished): any
    /// remaining fence is lifted and the held terminals of handed requests are sent
    /// ([`Scheduler::end_handover_switch`]).
    ReleaseHanded,
    /// Hand the request named by the key over to the deployment's other epoch: the reply is told
    /// once its lend stands and once it holds nothing in this epoch's device memory
    /// ([`Scheduler::hand`]).
    Hand(storage::protocol::RequestKey, Sender<Handed>),
    /// Answers a [`Handed::Lent`] report for `key`: with `Ok(reservations)`, the switch's host
    /// regions hold the reserved units so the lent owner's pages are swapped out to the host;
    /// with `Err(reason)`, host reservation failed and the hand over fails with `reason`
    /// ([`Scheduler::swap_out`]).
    SwapOut(storage::protocol::RequestKey, Result<Reservations, String>),
    /// The requests whose lends stand now, by their names across epochs
    /// ([`Scheduler::standing_lends`]).
    Lends(Sender<Vec<storage::protocol::RequestKey>>),
    /// Keeps on the host the unheld blocks among the published blocks past a reclaim bound of
    /// region `u8` and reclaims the rest, rechecking each as its turn comes. The stores of a
    /// class the [`Reservations`] name take their units from that reservation alone, which the
    /// engine made for this tail's host copies ([`Message::TailDemand`]).
    DemoteUnheld(
        u8,
        std::sync::Arc<[storage::protocol::CachedBlock]>,
        Reservations,
        Sender<DemotedUnheld>,
    ),
    /// Enables switch-time temporary host offload/load for the given context classes.
    AttachHost(Vec<u8>, Option<u64>, Sender<()>),
    /// Disables switch-time temporary host offload/load for the given context classes once a
    /// switch completes.
    DetachHost(Vec<u8>, Sender<()>),
    /// Closes every switch-time host region to stores once the switch that attached it ended,
    /// while its blocks stay loadable. Answered `true` once the regions hold no block of the
    /// scheduler, so they may be detached, or `false` when they are stored to again or detached
    /// first.
    CloseHost(Sender<bool>),
    /// Frees up to `u32` units of the switch host region of context class `u8`, whose free
    /// units a reclaim's reservation found short (`Response::HostShort`): the scheduler forgets
    /// host-tier blocks of the class that no device holds a copy of and no load reads, those an
    /// earlier switch left before those the switch under way stored, and the pool drops their
    /// host copies ([`Scheduler::evict_host`]). One block takes one unit. The reply, sent once
    /// the pool answered every eviction, is the number of host copies the pool dropped: the
    /// units the region regained.
    EvictHost(u8, u32, Sender<u32>),
    /// Cancels an active `Message::Bound` on the named region (or every region for `None`).
    LiftBound(Option<u8>),
    /// Extracts deduplicated hot shared prefixes from active running requests on this predecessor
    /// scheduler and pins/host-loads them onto temporary helper owners (`prefix_seed`).
    PinSharedPrefixes(Sender<Vec<prefix_seed::PinnedSharedPrefix>>),
    /// Detaches temporary helper owners previously pinned by `Message::PinSharedPrefixes`.
    UnpinSharedPrefixes(Vec<OwnerId>),
    /// Imports pinned predecessor shared prefixes into this cross-layout target (`prefix_seed`).
    SeedSharedPrefixes(
        Vec<prefix_seed::PinnedSharedPrefix>,
        Sender<prefix_seed::SeedSummary>,
    ),
    /// Update the `transfer` handoff policy on active requests after a committed program swap:
    /// requests in `handoff` mark `transfer = true` (and immediately lend when idle past their
    /// prompt), while requests in `keep` mark `transfer = false` and release any transfer hold.
    SetTransfer {
        handoff: Vec<RequestId>,
        keep: Vec<RequestId>,
        reply: Sender<()>,
    },
    /// Saves opaque [`hlse::Checkpointable`] soft state of this scheduler's `Schedule` and
    /// `Allocator` policies for persistence in the leader daemon across epoch updates, faults,
    /// and daemon restarts.
    SavePolicies(Sender<Vec<proto::config::PolicyState>>),
    /// Restores opaque [`hlse::Checkpointable`] soft state into this scheduler's `Schedule` and
    /// `Allocator` policies before the first step of a new epoch.
    RestorePolicies(Vec<proto::config::PolicyState>, Sender<()>),
    /// Begin streaming KV follow for a prefill request running on another replica (`ToEngine::Follow`).
    Follow(FollowRequest),
    /// Cancel an in-flight streaming KV follow (`ToEngine::CancelFollow`).
    CancelFollow {
        endpoint: Option<String>,
        session: u32,
        owner: OwnerId,
    },
    /// Enable or disable per-step `Output::CacheDelta` reporting to the leader daemon's
    /// `CacheView` (enabled only when the deployment serves more than one scheduler).
    SetCacheReporting(bool),
    /// End every request the scheduler holds, aborted, and stop.
    Shutdown,
}

impl Message {
    /// Static variant label emitted in `scheduler:apply` slow-loop diagnostics so stalls attribute
    /// unambiguously to the exact message variant without formatting message payloads.
    pub(crate) fn kind_name(&self) -> &'static str {
        match self {
            Self::AddRequest(..) => "AddRequest",
            Self::WarmUp(..) => "WarmUp",
            Self::Cancel(..) => "Cancel",
            Self::Consumed(..) => "Consumed",
            Self::Output(..) => "Output",
            Self::Submit(..) => "Submit",
            Self::Observed(..) => "Observed",
            Self::Failed(..) => "Failed",
            Self::Pause(..) => "Pause",
            Self::Halt(..) => "Halt",
            Self::Resume => "Resume",
            Self::Relist => "Relist",
            Self::Drain(..) => "Drain",
            Self::Prepare(..) => "Prepare",
            Self::SetSchedule(..) => "SetSchedule",
            Self::RollbackSchedule(..) => "RollbackSchedule",
            Self::CommitSchedule => "CommitSchedule",
            Self::Numerics(..) => "Numerics",
            Self::SetGraphs(..) => "SetGraphs",
            Self::Retune => "Retune",
            Self::Flush(..) => "Flush",
            Self::Resize(..) => "Resize",
            Self::ExpandResize(..) => "ExpandResize",
            Self::Growing(..) => "Growing",
            Self::Answered { .. } => "Answered",
            Self::PoolCapacity(..) => "PoolCapacity",
            Self::PoolFree(..) => "PoolFree",
            Self::CancelExpand { .. } => "CancelExpand",
            Self::RegionSessions(..) => "RegionSessions",
            Self::Bound(..) => "Bound",
            Self::Demote(..) => "Demote",
            Self::PrecopyDemand(..) => "PrecopyDemand",
            Self::Precopy(..) => "Precopy",
            Self::ActiveRequests(..) => "ActiveRequests",
            Self::InspectTail(..) => "InspectTail",
            Self::TailPages(..) => "TailPages",
            Self::TailDemand(..) => "TailDemand",
            Self::Holders(..) => "Holders",
            Self::StepChunks(..) => "StepChunks",
            Self::StepChunksFailed(..) => "StepChunksFailed",
            Self::SlotHolders(..) => "SlotHolders",
            Self::Fence(..) => "Fence",
            Self::ProvisionDualWritable(..) => "ProvisionDualWritable",
            Self::Relocate { .. } => "Relocate",
            Self::RelocatePages { .. } => "RelocatePages",
            Self::RelocateHolders { .. } => "RelocateHolders",
            Self::WaitRelocateClear { .. } => "WaitRelocateClear",
            Self::Unfence => "Unfence",
            Self::ReleaseHanded => "ReleaseHanded",
            Self::Hand(..) => "Hand",
            Self::SwapOut(..) => "SwapOut",
            Self::Lends(..) => "Lends",
            Self::DemoteUnheld(..) => "DemoteUnheld",
            Self::AttachHost(..) => "AttachHost",
            Self::DetachHost(..) => "DetachHost",
            Self::CloseHost(..) => "CloseHost",
            Self::EvictHost(..) => "EvictHost",
            Self::LiftBound(..) => "LiftBound",
            Self::PinSharedPrefixes(..) => "PinSharedPrefixes",
            Self::UnpinSharedPrefixes(..) => "UnpinSharedPrefixes",
            Self::SeedSharedPrefixes(..) => "SeedSharedPrefixes",
            Self::SetTransfer { .. } => "SetTransfer",
            Self::SavePolicies(..) => "SavePolicies",
            Self::RestorePolicies(..) => "RestorePolicies",
            Self::Follow(..) => "Follow",
            Self::CancelFollow { .. } => "CancelFollow",
            Self::SetCacheReporting(..) => "SetCacheReporting",
            Self::Shutdown => "Shutdown",
        }
    }
}

/// The bytes of a record's length word in a ring of a queue pair, sourced directly from
/// [`storage::queue::LENGTH_WORD`].
const LENGTH_WORD: usize = storage::queue::LENGTH_WORD;

/// The scheduler state for one data-parallel rank, composed from nine domain owners and its
/// core runtime handles.
pub struct Scheduler {
    /// Configuration, live tuning budget, captured-graph ceilings, numerics, and rank identity.
    policy: StepPolicy,
    /// Execution cache synchronized with its reverse owner index, queues, and home assignments.
    requests: RequestRegistry,
    /// In-flight launches, reservations, slot retirement, carriers, and rank-namespaced IDs.
    exec: ExecutionState,
    /// Published block catalogue, commit/pin tables, eviction queues, and KV block events.
    blocks: BlockTracker,
    /// Context layout metadata, mapped-segment ceilings, dual-arena expansion, resizes, and bounds.
    arenas: ArenaState,
    /// Host-tier attachment, catalogue listings, store waves, loads, and demotion state.
    tier: TierState,
    /// Cross-epoch handoff, pre-copy holders, in-place adoption, prefix seeding, and group moves.
    handoff: HandoffState,
    /// Outbox-ordered output channel, statistics, warning rate-limiters, and probes.
    obs: Observability,
    /// Pause boundaries and active drain delivery handles (zero protocol state).
    lifecycle: LifecycleState,

    groups: Vec<WorkerGroup>,
    /// The serving machine: every decision of the requests' lives.
    serving: Serving,
    /// Verified scheduler lifecycle, drain-completion, and execution-tracking state machine.
    control: Control,
    /// What the machine's inputs cost (`cost`).
    ledger: cost::Ledger,
    /// The chain values of the waiting requests' prompts, hashed beside this thread.
    chains: chains::Chains,
    /// This scheduler's end of its queue pair with the buffer pool.
    pair: Pair,
    /// What the buffer pool had published to this end when the last step began to read the pair.
    seen: Signals,
    /// The queue pair's allocator.
    allocator: allocator::Allocator,
    /// The schedule every step calls (`package`).
    schedule: Schedule,
    /// Deduplicated, sorted served bucket shapes derived from `groups`.
    served_shapes: Vec<hlse::schedule::Bucket>,
    executor: Box<dyn Executor>,
    /// The time the scheduler's bounds are read on ([`Clock`]).
    clock: Clock,
    /// Shared vocabulary byte trie for constrained decoding (`SamplingParams::grammar`), built
    /// lazily on first constrained request or injected directly in tests.
    vocab: Option<VocabSource>,
}

/// Vocabulary byte-trie provider shared across DP schedulers for constrained decoding.
enum VocabSource {
    /// Pre-built vocabulary index (used directly by tests and pre-warmed callers).
    Loaded(Arc<crate::grammar::VocabIndex>),
    /// Lazy checkpoint-backed vocabulary index built once across all DP schedulers on first use.
    Lazy {
        checkpoint_dir: std::path::PathBuf,
        eos_token_ids: Vec<u32>,
        cell: Arc<std::sync::OnceLock<Option<Arc<crate::grammar::VocabIndex>>>>,
    },
}

impl VocabSource {
    fn get(&self) -> Option<Arc<crate::grammar::VocabIndex>> {
        match self {
            Self::Loaded(vocab) => Some(Arc::clone(vocab)),
            Self::Lazy {
                checkpoint_dir,
                eos_token_ids,
                cell,
            } => cell
                .get_or_init(|| {
                    crate::process::ingress::chat::load_vocab_index(checkpoint_dir, eos_token_ids)
                        .map(Arc::new)
                })
                .clone(),
        }
    }
}

impl Scheduler {
    /// A scheduler of the session the engine opened with `layout` and that `opened` responded.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] when the layout and its response do not state this scheduler;
    /// [`Error::InvalidRequest`] for a deployment the startup checks refuse ([`resolved`]) or
    /// whose contexts the machine cannot run; [`Error::Schedule`] when the schedule or the
    /// allocator does not instantiate.
    #[expect(
        clippy::too_many_arguments,
        reason = "the scheduler's parts come from five owners: the configuration, the session \
                  with the buffer pool, the deployment's module, the executor and the engine's \
                  channels"
    )]
    pub fn new(
        config: SchedulerConfig,
        limits: GenerationLimits,
        layout: &runtime::Open,
        opened: &runtime::Opened,
        scheduler: usize,
        queue: QueuePair,
        groups: Vec<(WorkerGroupConfig, Capacity)>,
        modules: (registry::Module, Option<registry::Module>, Numerics),
        executor: Box<dyn Executor>,
        output: Sender<Output>,
        generations: Arc<Generations>,
        tuning: Arc<ArcSwap<Tuning>>,
    ) -> Result<Self, Error> {
        Self::new_with_observability(
            config,
            limits,
            layout,
            opened,
            scheduler,
            queue,
            groups,
            modules,
            executor,
            output,
            generations,
            tuning,
            (
                Arc::new(crate::stats::Store::new()),
                Arc::new(registry::Unreachable),
                None,
            ),
        )
    }

    /// Like [`Self::new`], wiring the scheduler's schedule, allocator, probe emissions, and
    /// statistics drain directly to the slot-owned `(store, egress, probing)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "extends Scheduler::new with explicit slot observability handles"
    )]
    pub(crate) fn new_with_observability(
        config: SchedulerConfig,
        limits: GenerationLimits,
        layout: &runtime::Open,
        opened: &runtime::Opened,
        scheduler: usize,
        queue: QueuePair,
        groups: Vec<(WorkerGroupConfig, Capacity)>,
        (builtins, module, numerics): (registry::Module, Option<registry::Module>, Numerics),
        executor: Box<dyn Executor>,
        output: Sender<Output>,
        generations: Arc<Generations>,
        tuning: Arc<ArcSwap<Tuning>>,
        (store, egress, probing): (
            Arc<crate::stats::Store>,
            Arc<dyn registry::Egress>,
            Option<Arc<crate::probes::Probing>>,
        ),
    ) -> Result<Self, Error> {
        let stated = layout.schedulers.get(scheduler).ok_or_else(|| {
            Error::Storage(format!("the session states no scheduler {scheduler}"))
        })?;
        if stated.len() != groups.len() {
            return Err(Error::Storage(format!(
                "scheduler {scheduler} has {} groups and the session states {}",
                groups.len(),
                stated.len()
            )));
        }

        let mut workers = Vec::with_capacity(groups.len());
        for ((config, capacity), id) in groups.into_iter().zip(stated) {
            let group = layout
                .groups
                .iter()
                .find(|group| group.id == *id)
                .ok_or_else(|| Error::Storage(format!("the session states no group {}", id.0)))?;
            let mut worker = WorkerGroup::new(config, capacity, group.clone());
            if let Some(&(_, units)) = opened.regions.get(usize::from(group.slots)) {
                worker.mapped_slots = units.min(worker.capacity.slots);
            }
            workers.push(worker);
        }
        let given = config.clone();
        let config = resolved(config, &workers)?;
        let bounds = ceilings(workers.iter().map(|worker| &worker.capacity));
        let budget = Budget::of(&tuning.load(), &bounds, &config);
        let fuel = config.schedule_fuel.get();
        let schedule = Schedule::with_store(
            builtins.clone(),
            module.clone(),
            fuel,
            Arc::clone(&store),
            Arc::clone(&egress),
        )
        .map_err(Error::Schedule)?;

        let capacity = workers
            .iter()
            .map(|worker| &worker.capacity)
            .find(|capacity| !capacity.cache_groups.is_empty())
            .cloned()
            .unwrap_or_default();
        let (decls, contexts, overwritten, block_size) = declarations(&layout.classes, &capacity)?;
        let windows = decls.iter().map(|decl| decl.window).collect();
        let max_len = workers
            .iter()
            .map(|worker| worker.capacity.max_model_len as usize)
            .max()
            .unwrap_or(0);
        let window = workers
            .iter()
            .map(|worker| worker.capacity.call_window)
            .max()
            .unwrap_or(1)
            .max(1);
        let queue_depth = workers
            .iter()
            .map(|worker| u32::try_from(worker.config.queue_depth).unwrap_or(u32::MAX))
            .max()
            .unwrap_or(1)
            .max(1);
        let core_budget = CoreBudget {
            tokens: bounds.tokens.max(1),
            requests: u32::try_from(bounds.rows).unwrap_or(u32::MAX).max(1),
            queue_depth,
            call_window: window,
        };
        let groups_count = u32::try_from(workers.len()).unwrap_or(u32::MAX);
        let stall = u32::MAX;
        let seeds = workers
            .iter()
            .find(|worker| !worker.capacity.seeds.is_empty())
            .map(|worker| worker.capacity.seeds.as_slice())
            .unwrap_or(&[]);
        let computation = hlse_core::key::Key(serving::computation_root(seeds, numerics));
        let mut serving = Serving::try_new(ServingConfig {
            groups: groups_count,
            budget: core_budget,
            stall,
            block_size,
            max_len,
            max_bound: bounds.tokens.max(1) as usize,
            computation,
            decls,
            snapshots: overwritten
                .iter()
                .filter_map(|class| contexts.iter().position(|c| c == class))
                .collect(),
        })
        .ok_or_else(|| {
            Error::InvalidRequest(
                "the serving machine cannot run the model's contexts at these sizes".into(),
            )
        })?;
        serving.take(Input::SetCheckpointInterval {
            interval: tuning.load().checkpoint_interval.get() as usize,
        });

        let records = schedule.records();
        let region_numbers: Vec<u8> = opened.regions.iter().map(|&(number, _)| number).collect();
        let number = |region: u8| {
            u32::from(
                region_numbers
                    .get(usize::from(region))
                    .copied()
                    .unwrap_or(region),
            )
        };
        let mut dual_rw = BTreeSet::new();
        for worker in &workers {
            for &class in &contexts {
                let regs = worker.regions(class);
                if regs.len() == 2 && regs[0] != regs[1] {
                    dual_rw.insert(number(regs[0]));
                }
            }
        }
        let arenas_layout = allocator::arenas(layout, opened);
        let partitions = if dual_rw.is_empty() {
            vec![arenas_layout]
        } else {
            let (mutable, shared): (Vec<_>, Vec<_>) = arenas_layout
                .into_iter()
                .partition(|arena| dual_rw.contains(&arena.index));
            [shared, mutable]
                .into_iter()
                .filter(|group| !group.is_empty())
                .collect()
        };
        let class_contexts = (0..layout.classes.len())
            .map(|class| contexts.iter().position(|c| usize::from(*c) == class))
            .collect();
        let mut allocator = allocator::Allocator::new_partitioned(
            module,
            records,
            (
                fuel,
                tuning.load().checkpoint_interval.get(),
                budget.copy_budget,
            ),
            partitions,
            class_contexts,
            (Arc::clone(&store), egress),
        )
        .map_err(Error::Schedule)?;

        let mut arena_groups = HashMap::new();
        for worker in &workers {
            for regions in &worker.layout.regions {
                for &region in regions {
                    arena_groups.insert(number(region), worker.id());
                }
            }
        }
        let shapes = layout
            .classes
            .iter()
            .map(|class| {
                class.context.map(|context| ClassShape {
                    pages: class.pages.len(),
                    positions: match context {
                        runtime::Context::Appended { positions } => Some(positions),
                        runtime::Context::Overwritten => None,
                    },
                })
            })
            .collect();
        let arenas = ArenaState::from_layout(
            layout,
            opened,
            &workers,
            ContextDecls {
                contexts,
                overwritten,
                windows,
                block_size,
            },
            region_numbers,
            &mut allocator,
        )?;
        let hosted: Vec<u8> = (0u8..)
            .zip(&layout.classes)
            .filter(|(_, class)| class.context.is_some() && class.host.is_some())
            .map(|(number, _)| number)
            .collect();
        let limits = GenerationLimits {
            features: group::served_features(&workers),
            ..limits
        };
        let rank = scheduler as u64;
        let exec = ExecutionState::new(rank);
        let index = u32::try_from(rank).unwrap_or(u32::MAX);
        let kv_events =
            Some(tuning.load().kv_events.clone()).filter(|config| config.endpoint.is_some());
        let clock = Clock::default();
        let published = clock.now();
        let served_shapes = Self::compute_served_shapes(&workers);
        let data_parallel_size = u32::try_from(layout.schedulers.len())
            .unwrap_or(u32::MAX)
            .max(1);
        let policy = StepPolicy {
            config,
            stated: given,
            tuning,
            budget,
            ceilings: bounds,
            limits,
            epoch: layout.epoch,
            max_len,
            generations,
            numerics,
            index,
            data_parallel_size,
            ordinal: index,
            precopy_targets: Vec::new(),
            options_dirty: true,
        };
        let agreed_runtime = layout
            .versions()
            .and_then(|offered| opened.agreed_version(offered));
        let states_admission = agreed_runtime.is_some_and(|agreed| agreed >= runtime::ADMISSION);
        let can_seal = agreed_runtime.is_some_and(|agreed| agreed >= runtime::SEAL);
        let mut scheduler = Self {
            policy,
            requests: RequestRegistry::default(),
            exec,
            blocks: BlockTracker::new(kv_events),
            arenas,
            tier: TierState::new(hosted),
            handoff: HandoffState::new(opened.transports.clone(), opened.session, can_seal),
            obs: Observability::new(output, published, store, probing),
            lifecycle: LifecycleState::default(),
            groups: workers,
            serving,
            control: Control::new(states_admission),
            ledger: cost::Ledger::default(),
            chains: chains::Chains::new(),
            pair: Pair::new(queue, arena_groups, shapes),
            seen: Signals::default(),
            allocator,
            schedule,
            served_shapes,
            executor,
            clock,
            vocab: None,
        };
        scheduler.list_catalogue(false);
        Ok(scheduler)
    }

    /// Attaches a pre-built vocabulary byte trie for constrained decoding.
    pub fn set_vocab_index(&mut self, vocab: Arc<crate::grammar::VocabIndex>) {
        self.vocab = Some(VocabSource::Loaded(vocab));
    }

    /// Attaches a lazy checkpoint-backed vocabulary byte trie shared across DP schedulers.
    pub(crate) fn set_lazy_vocab(
        &mut self,
        checkpoint_dir: std::path::PathBuf,
        eos_token_ids: Vec<u32>,
        cell: Arc<std::sync::OnceLock<Option<Arc<crate::grammar::VocabIndex>>>>,
    ) {
        self.vocab = Some(VocabSource::Lazy {
            checkpoint_dir,
            eos_token_ids,
            cell,
        });
    }

    /// Resolves the shared vocabulary byte trie when available.
    pub(super) fn vocab_index(&self) -> Option<Arc<crate::grammar::VocabIndex>> {
        self.vocab.as_ref().and_then(VocabSource::get)
    }

    /// Allocates the next unique [`OwnerId`] within this scheduler's rank namespace.
    pub(super) fn alloc_owner(&mut self) -> OwnerId {
        self.exec.alloc_owner()
    }

    /// Allocates the next unique [`BatchId`] within this scheduler's rank namespace.
    pub(super) fn alloc_batch(&mut self) -> BatchId {
        self.exec.alloc_batch()
    }

    /// The generation limits requests are checked against at their arrival.
    pub(crate) fn limits(&self) -> &GenerationLimits {
        &self.policy.limits
    }

    /// The requests this scheduler runs at once.
    pub(crate) fn max_running_requests(&self) -> usize {
        self.policy.config.max_running_requests
    }

    /// Numbers this scheduler and identifies the other targets sharing its source listing.
    pub(crate) fn number(&mut self, ordinal: u32, precopy_targets: &[u32]) {
        self.policy.ordinal = ordinal;
        self.policy.precopy_targets = precopy_targets.to_vec();
    }

    /// Attaches a shared-memory lock-free [`service::AtomicPage`] mirrored on every step so a
    /// local daemon serves real-time counters and gauges on `/metrics` with zero IPC latency.
    pub(crate) fn set_live_page(&mut self, page: Arc<service::AtomicPage>) {
        self.obs.live_page = Some(page);
        self.sync_live_counters();
    }

    /// Hashes the chains and block digests of waiting prompts on `threads` threads beside the
    /// scheduler's ([`chains::threads`] sizes them).
    pub(crate) fn hash_prompts_on(&mut self, threads: std::num::NonZeroUsize) {
        self.chains.start(threads);
    }
}

/// The step loop and the messages it applies.
impl Scheduler {
    /// Waits for the buffer pool's catalogue the scheduler asked at its construction
    /// ([`Scheduler::new`]), pumping the queue pair until the pool answers, the wait is
    /// cancelled/timed out (bounded by `SchedulerConfig::starvation_timeout` when non-zero), or
    /// the pool disconnects.
    ///
    /// # Errors
    ///
    /// The queue pair's failure, cancellation/shutdown, timeout, or a pool that closes before
    /// answering.
    pub(crate) fn learn_catalogue(&mut self) -> Result<(), Error> {
        let cancel = crate::process::control::host::current_cancel();
        let cancel_fd = cancel
            .as_ref()
            .and_then(|signal| signal.wake_fd())
            .map(|fd| {
                // SAFETY: `cancel` owns the underlying eventfd and outlives the synchronous
                // `learn_catalogue_with_cancel` call below.
                unsafe { BorrowedFd::borrow_raw(fd) }
            });
        let timeout = self
            .policy
            .config
            .starvation_timeout
            .filter(|duration| !duration.is_zero());
        self.learn_catalogue_with_cancel(cancel_fd, timeout)
    }

    /// Waits for the buffer pool's catalogue with an explicit event-driven cancel descriptor and
    /// optional timeout.
    ///
    /// # Errors
    ///
    /// The queue pair's failure, cancellation/shutdown, timeout, or a pool that closes before
    /// answering.
    pub(crate) fn learn_catalogue_with_cancel(
        &mut self,
        cancel_fd: Option<BorrowedFd<'_>>,
        timeout: Option<Duration>,
    ) -> Result<(), Error> {
        let asking = |listing: &Listing| matches!(listing, Listing::Catalogue { .. });
        match self.pump_until(
            |scheduler| !scheduler.tier.listing.iter().any(asking),
            cancel_fd,
            timeout,
        )? {
            queue::WaitOutcome::Ready => Ok(()),
            queue::WaitOutcome::Cancelled => Err(Error::Storage(format!(
                "catalogue listing cancelled while waiting on scheduler {}",
                self.policy.index
            ))),
            queue::WaitOutcome::TimedOut => Err(Error::Storage(format!(
                "the buffer pool did not list its catalogue to scheduler {} before timeout",
                self.policy.index
            ))),
            queue::WaitOutcome::Closed => Err(Error::Storage(format!(
                "the buffer pool stopped before listing its catalogue to scheduler {}",
                self.policy.index
            ))),
        }
    }

    /// Marks queued arrival listings as posted and posts all pending queue-pair requests.
    pub(in crate::scheduler) fn post_pair(&mut self) -> Result<(), Error> {
        self.tier.mark_arrival_listings_posted();
        self.pair.post()
    }

    /// Pumps the queue pair on the starting thread, before [`Scheduler::run`], until `done`
    /// holds, `cancel_fd` / host-slot shutdown fires, `timeout` expires, or the scheduler stops.
    ///
    /// # Errors
    ///
    /// The queue pair's failure.
    fn pump_until(
        &mut self,
        done: impl Fn(&Self) -> bool,
        cancel_fd: Option<BorrowedFd<'_>>,
        timeout: Option<Duration>,
    ) -> Result<queue::WaitOutcome, Error> {
        let deadline = timeout.and_then(|limit| Instant::now().checked_add(limit));
        loop {
            let seen = self.pair.signals();
            self.post_pair()?;
            let mut handled = false;
            let mut coalesced = CoalescedCompletions::default();
            while let Some((number, request, completion)) =
                self.pair.next_completion(self.executor.as_ref())?
            {
                handled = true;
                self.dispatch_or_coalesce(&mut coalesced, number, request, completion);
                if self.control.is_stopped() {
                    return Ok(if done(self) {
                        queue::WaitOutcome::Ready
                    } else {
                        queue::WaitOutcome::Closed
                    });
                }
            }
            coalesced.flush(self);
            if self.control.is_stopped() {
                return Ok(if done(self) {
                    queue::WaitOutcome::Ready
                } else {
                    queue::WaitOutcome::Closed
                });
            }
            if done(self) {
                return Ok(queue::WaitOutcome::Ready);
            }
            if handled {
                continue;
            }
            match self.pair.wait(seen, cancel_fd, deadline)? {
                queue::WaitOutcome::Ready => {}
                outcome => {
                    return Ok(if done(self) {
                        queue::WaitOutcome::Ready
                    } else {
                        outcome
                    });
                }
            }
        }
    }

    /// Runs the scheduler on the calling thread until it stops.
    pub(crate) fn run(mut self, inbox: Receiver<Message>) {
        service::span::label(service::span::Label::Scheduler(self.policy.index));
        let relay = match self.pair.start_relay() {
            Ok(relay) => relay,
            Err(error) => {
                self.fail(Error::Storage(format!(
                    "the scheduler's doorbell relay cannot start: {error}"
                )));
                return;
            }
        };

        let mut ready = false;
        while !self.control.is_stopped() {
            let first = if ready {
                match inbox.try_recv() {
                    Ok(message) => Some(message),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => return self.abandon(),
                }
            } else {
                let received = match self.next_deadline() {
                    Some(deadline) => crossbeam_channel::select! {
                        recv(inbox) -> message => message.map(Some),
                        recv(relay.rings) -> ring => match ring {
                            Ok(()) => Ok(None),
                            Err(_) => {
                                self.pair.disarm();
                                self.fail(Error::Storage(
                                    "the buffer pool doorbell closed".into(),
                                ));
                                return;
                            }
                        },
                        recv(self.chains.ready()) -> _ => Ok(None),
                        default(deadline.saturating_duration_since(Instant::now())) => Ok(None),
                    },
                    None => crossbeam_channel::select! {
                        recv(inbox) -> message => message.map(Some),
                        recv(relay.rings) -> ring => match ring {
                            Ok(()) => Ok(None),
                            Err(_) => {
                                self.pair.disarm();
                                self.fail(Error::Storage(
                                    "the buffer pool doorbell closed".into(),
                                ));
                                return;
                            }
                        },
                        recv(self.chains.ready()) -> _ => Ok(None),
                    },
                };
                self.pair.disarm();
                match received {
                    Ok(message) => message,
                    Err(_) => return self.abandon(),
                }
            };

            let stall_warn = tracing::enabled!(target: "hlse::stall", tracing::Level::WARN);
            for message in first.into_iter().chain(inbox.try_iter()) {
                let kind = message.kind_name();
                let wall_start = stall_warn.then(Instant::now);
                let cpu_start = stall_warn.then(service::thread_cpu_us);
                self.apply(message);
                if let Some(wall_start) = wall_start {
                    let wall_us =
                        u64::try_from(wall_start.elapsed().as_micros()).unwrap_or(u64::MAX);
                    if wall_us >= service::loop_stall_threshold_us() {
                        let cpu_us = cpu_start.map_or(wall_us, |start| {
                            service::thread_cpu_us().saturating_sub(start)
                        });
                        service::warn_slow_loop(
                            "scheduler",
                            "apply",
                            wall_us,
                            cpu_us,
                            format_args!(
                                "scheduler={} msg={} running={} waiting={}",
                                self.policy.index,
                                kind,
                                self.requests.len(),
                                self.requests.waiting.len()
                            ),
                        );
                    }
                }
                if self.control.is_stopped() {
                    return;
                }
            }
            let step_wall = stall_warn.then(Instant::now);
            let step_cpu = stall_warn.then(service::thread_cpu_us);
            let outcome = self.step_with_yield(&mut || !inbox.is_empty());
            if let Some(step_wall) = step_wall {
                let step_wall_us =
                    u64::try_from(step_wall.elapsed().as_micros()).unwrap_or(u64::MAX);
                if step_wall_us >= service::loop_stall_threshold_us() {
                    let step_cpu_us = step_cpu.map_or(step_wall_us, |start| {
                        service::thread_cpu_us().saturating_sub(start)
                    });
                    service::warn_slow_loop(
                        "scheduler",
                        "step",
                        step_wall_us,
                        step_cpu_us,
                        format_args!(
                            "scheduler={} formed={} running={} waiting={}",
                            self.policy.index,
                            outcome.formed,
                            self.requests.len(),
                            self.requests.waiting.len()
                        ),
                    );
                }
            }
            let idle_moves = self.has_idle_moves();
            let ready_background = self.has_ready_background();
            ready = outcome.formed
                || outcome.more_work
                || idle_moves
                || ready_background
                || (!self.control.is_stopped() && !self.pair.arm(self.interest(), self.seen));
        }
    }

    /// Applies one message of the inbox. A stopped scheduler takes none; a reply whose receiver
    /// has gone is dropped.
    pub fn apply(&mut self, message: Message) {
        if self.control.is_stopped() {
            return;
        }
        match message {
            Message::AddRequest(input, window, conditions) => {
                self.arrive(input, window, false, conditions);
            }
            Message::WarmUp(input, window) => self.warm_up(*input, window),
            Message::Cancel(id, reason) => self.cancel(id, reason),
            Message::Consumed(id, events) => self.consumed(id, events),
            Message::Output(batch, output) => {
                let started = service::span::now();
                let id = batch.id.0;
                self.obs.begin_outbox();
                self.update(batch, output);
                if self.arenas.growth.is_empty() && self.groups.iter().all(|g| g.in_flight == 0) {
                    self.take(Input::WakeShortage { group: None });
                    self.perform();
                }
                self.obs.flush_outbox();
                spans::applied(id, started);
            }
            Message::Submit(requests) => {
                let moved: Vec<(u64, Vec<(runtime::GroupId, u64)>)> = requests
                    .iter()
                    .filter_map(|request| match request {
                        runtime::Request::Moved { id, after, .. } => Some((*id, after.clone())),
                        _ => None,
                    })
                    .collect();
                self.pair.stamped(requests);
                if !moved.is_empty() {
                    self.note_compact_moved(&moved);
                }
            }
            Message::Observed(forward) => self.count_forward_stats(&forward),
            Message::Failed(error) => self.fail(error),
            Message::Pause(reply) => {
                self.control.take(ControlInput::Pause);
                self.lifecycle.boundary.push(reply);
            }
            Message::Halt(reply) => {
                self.control.take(ControlInput::Halt);
                self.lifecycle.boundary.push(reply);
            }
            Message::Resume => self.resume(),
            Message::Relist => self.list_catalogue(true),
            Message::Drain(cause, deadline, shrink, lend, reply) => {
                self.begin_drain(cause, deadline, shrink, lend, reply);
            }
            Message::Prepare(reply) => {
                let _ = reply.send(self.schedule.preparation());
            }
            Message::SetSchedule(prepared, reply) => {
                let switched = service::logging::timed("switch", || {
                    self.schedule.switch(*prepared).map_err(Error::Schedule)
                });
                if switched.is_ok() {
                    // While the trial runs, commits keep the blocks they fill private, so no
                    // request of the kept generation can map what the trial computed. Those
                    // blocks hold writable pages only until publication resumes: each request's
                    // first commit after `CommitSchedule` (or a rollback that trusts the trial)
                    // publishes them (the context layer's `Request::published` watermark), and an
                    // untrusted rollback preempts the request, which gives them up unpublished.
                    // The writable room one trial's blocks need comes from the dual-arena
                    // expansion, in which the read-only arena's unheld blocks yield to it.
                    self.control.take(ControlInput::BeginGenerationTrial);
                    self.take(Input::SetPublishing { publishing: false });
                    self.perform();
                }
                let _ = reply.send(switched);
            }
            Message::RollbackSchedule(reply) => {
                self.control.take(ControlInput::EndGenerationTrial);
                self.take(Input::SetPublishing { publishing: true });
                self.perform();
                let _ = reply.send(self.schedule.rollback());
            }
            Message::CommitSchedule => {
                self.control.take(ControlInput::EndGenerationTrial);
                self.take(Input::SetPublishing { publishing: true });
                self.perform();
                service::logging::timed("commit", || self.schedule.commit());
            }
            Message::Numerics(numerics, force_preempt, reply) => {
                self.renumber(numerics, force_preempt);
                let _ = reply.send(());
            }
            Message::SetGraphs(limits, reply) => {
                self.set_graphs(&limits);
                let _ = reply.send(());
            }
            Message::Retune => {
                let tuning = self.policy.tuning.load_full();
                self.retune(&tuning);
            }
            Message::Flush(reply) => {
                self.flush();
                let _ = reply.send(());
            }
            Message::Resize(region, units, reply) => {
                self.end_bounds(Some(u32::from(region)));
                self.resize(region, units, reply);
            }
            Message::ExpandResize(region, units, reply) => {
                self.expand_resize(region, units, reply);
            }
            Message::Bound(region, units, deadline, mode, reply) => {
                self.bound(region, units, deadline, mode, reply);
            }
            Message::Growing(region, units) => {
                let arena = u32::from(region);
                match units {
                    Some(units) => match self.arenas.part_bytes_of(arena) {
                        Ok(part) => {
                            self.arenas
                                .growth
                                .insert(arena, u64::from(units).saturating_mul(part));
                        }
                        Err(error) => self.fail(error),
                    },
                    None => {
                        self.arenas.growth.remove(&arena);
                        self.take(Input::WakeShortage { group: None });
                        self.perform();
                        self.submit_roomed_imports();
                    }
                }
            }
            Message::PoolCapacity(region, units, version) => {
                if let Err(error) = self.arenas.expand_take_dual(ExpandInput::SetPoolCapacity {
                    rw_arena: u32::from(region),
                    pool_units: units,
                    version,
                }) {
                    self.fail(error);
                }
            }
            Message::PoolFree(region, free_units, version) => {
                if let Err(error) = self.sync_free_pool(region, free_units, version) {
                    self.fail(error);
                }
            }
            Message::CancelExpand {
                target,
                flight_id,
                free_units,
                donor_pinned,
            } => {
                if let Err(error) = self.cancel_expand(target, flight_id, free_units, donor_pinned)
                {
                    self.fail(error);
                }
            }
            Message::RegionSessions(region, sessions, version) => {
                if let Err(error) = self.apply_region_sessions(region, sessions, version) {
                    self.fail(error);
                }
            }
            Message::Demote(region, units, reply) => self.demote(region, units, reply),
            Message::PrecopyDemand(reply) => self.start_precopy_demand(reply),
            Message::Precopy(reply) => self.start_precopy(reply),
            Message::ActiveRequests(reply) => {
                let active = self
                    .serving
                    .held()
                    .len()
                    .saturating_add(self.requests.waiting.len());
                let _ = reply.send(active);
            }
            Message::PinSharedPrefixes(reply) => self.start_pin_shared_prefixes(reply),
            Message::UnpinSharedPrefixes(owners) => self.unpin_shared_prefixes(owners),
            Message::SeedSharedPrefixes(prefixes, reply) => {
                self.start_seed_shared_prefixes(prefixes, reply);
            }
            Message::InspectTail(region, units, reply) => {
                self.inspect_tail(region, units, reply);
            }
            Message::TailPages(region, units, reply) => {
                let arena = u32::from(region);
                let end = u64::from(units).saturating_mul(self.part(arena));
                let _ = reply.send(storage::protocol::TailPages {
                    arena,
                    groups: self.groups.iter().map(WorkerGroup::id).collect(),
                    offsets: self.allocator.tail_offsets(arena, end),
                });
            }
            Message::TailDemand(blocks, include_held, reply) => {
                self.enqueue_or_answer_tail_demand(blocks, include_held, reply);
            }
            Message::Holders(region, starts, blocks, reply) => {
                self.segment_holders(region, &starts, &blocks, reply);
            }
            Message::Answered { region, refusal } => self.answered(region, refusal),
            Message::StepChunks(group, chunks) => self.set_step_chunks(group, chunks),
            Message::StepChunksFailed(group, chunks) => self.fail_step_chunks(group, &chunks),
            Message::SlotHolders(group, reply) => {
                let _ = reply.send(self.slot_holders(group));
            }
            Message::Fence(region, ranges) => self.set_fence(region, ranges),
            Message::ProvisionDualWritable(ro_region, reply) => {
                let _ = reply.send(self.provision_dual_writable(ro_region));
            }
            Message::Relocate {
                region,
                new_units,
                windows,
                drained,
            } => self.relocate(region, new_units, windows, drained),
            Message::RelocatePages {
                region,
                borrowed,
                movers,
                reply,
            } => self.relocate_pages(region, &borrowed, &movers, reply),
            Message::RelocateHolders {
                region,
                borrowed,
                movers,
                blocks,
                reply,
            } => self.relocate_holders(region, &borrowed, &movers, &blocks, reply),
            Message::WaitRelocateClear {
                region,
                borrowed,
                movers,
                reply,
            } => self.wait_relocate_clear(region, borrowed, movers, reply),
            Message::Unfence => self.unfence(),
            Message::ReleaseHanded => self.end_handover_switch(),
            Message::Hand(key, reply) => self.hand(key, reply),
            Message::SwapOut(key, reservations) => self.swap_out(key, reservations),
            Message::Lends(reply) => {
                let _ = reply.send(self.standing_lends());
            }
            Message::DemoteUnheld(region, blocks, reservations, reply) => {
                self.demote_unheld(region, blocks, reservations, reply);
            }
            Message::AttachHost(classes, bps, reply) => {
                self.attach_host(classes, bps);
                let _ = reply.send(());
            }
            Message::DetachHost(classes, reply) => self.detach_host(classes, reply),
            Message::CloseHost(reply) => self.close_host(reply),
            Message::EvictHost(class, units, reply) => self.evict_host(class, units, reply),
            Message::LiftBound(region) => self.end_bounds(region.map(u32::from)),
            Message::SetTransfer {
                handoff,
                keep,
                reply,
            } => self.set_transfer(handoff, keep, reply),
            Message::SavePolicies(reply) => {
                let mut states = Vec::new();
                match self.schedule.save_state() {
                    Ok(state) if !state.is_empty() => states.push(proto::config::PolicyState {
                        interface: registry::PolicyKind::Schedule.interface().to_owned(),
                        key: "schedule".to_owned(),
                        state,
                    }),
                    Ok(_) => {}
                    Err(error) => {
                        tracing::warn!(%error, "saving schedule soft state failed");
                    }
                }
                let alloc_state = self.allocator.save_state();
                if !alloc_state.is_empty() {
                    states.push(proto::config::PolicyState {
                        interface: registry::PolicyKind::Allocator.interface().to_owned(),
                        key: "allocator".to_owned(),
                        state: alloc_state,
                    });
                }
                let _ = reply.send(states);
            }
            Message::RestorePolicies(states, reply) => {
                for policy in states {
                    match registry::PolicyKind::from_interface(&policy.interface) {
                        Some(registry::PolicyKind::Schedule) if policy.key == "schedule" => {
                            if let Err(error) = self.schedule.restore_state(policy.state) {
                                tracing::warn!(%error, "restoring schedule soft state failed");
                            }
                        }
                        Some(registry::PolicyKind::Allocator) if policy.key == "allocator" => {
                            self.allocator.restore_state(&policy.state);
                        }
                        _ => {}
                    }
                }
                let _ = reply.send(());
            }
            Message::Follow(follow) => self.start_cross_replica_follow(follow),
            Message::CancelFollow {
                endpoint,
                session,
                owner,
            } => self.cancel_cross_replica_follow(endpoint, session, owner),
            Message::SetCacheReporting(enabled) => self.set_cache_reporting(enabled),
            Message::Shutdown => self.shutdown(),
        }
        self.pair.flush(self.executor.as_ref());
        self.sync_live_counters();
    }

    /// Single authoritative completion dispatcher shared by both [`Scheduler::step`] and
    /// [`Scheduler::pump_until`] so neither path diverges on prefix-seed or listing completions.
    fn dispatch_completion(
        &mut self,
        number: runtime::RequestId,
        request: Option<runtime::Request>,
        completion: storage::runtime::Completion,
    ) {
        if let storage::runtime::Completion::Shortage { rollback_pages, .. } = &completion
            && !rollback_pages.is_empty()
        {
            self.handle_freed(rollback_pages);
            if self.control.is_stopped() {
                return;
            }
        }
        if !self.prefix_seed_complete(number, request.as_ref(), &completion) {
            self.copied(number, request.as_ref(), &completion);
            self.responded(request, completion);
        }
    }

    /// Coalesces runs of unsolicited `Completion::Freed` and `Release`/`Detach` `Completion::Done`
    /// records during a single queue-pair drain, flushing before any completion that observes or
    /// mutates allocator state (`Upcall`, `Move`, `Fixed`, `Resized`, `Evicted`, etc.).
    fn dispatch_or_coalesce(
        &mut self,
        coalesced: &mut CoalescedCompletions,
        number: runtime::RequestId,
        request: Option<runtime::Request>,
        completion: storage::runtime::Completion,
    ) {
        match (request, completion) {
            (None, runtime::Completion::Freed { pages }) => {
                if pages.is_empty() {
                    coalesced.empty_freed = true;
                } else {
                    coalesced.freed.extend(pages);
                }
            }
            (None, runtime::Completion::Undone { pages }) => {
                coalesced.undone.extend(pages);
            }
            (Some(runtime::Request::Release { owner, after, .. }), runtime::Completion::Done) => {
                self.note_bound_deferred_retire_for_owner(owner, &after);
                coalesced.released_owners.push(owner);
            }
            (Some(runtime::Request::Detach { owner, after }), runtime::Completion::Done) => {
                self.note_bound_deferred_retire_for_owner(owner, &after);
                self.detached(owner, &after);
                coalesced.released_owners.push(owner);
            }
            (Some(runtime::Request::Lend { owner, .. }), runtime::Completion::Done)
                if self.handoff.lending.contains_key(&owner) =>
            {
                self.complete_lent_handoff(owner, Some(&mut coalesced.deferred_forgets));
                coalesced.check_give_back = true;
            }
            (request, completion) => {
                coalesced.flush(self);
                if self.control.is_stopped() {
                    return;
                }
                self.dispatch_completion(number, request, completion);
            }
        }
    }

    /// One step after the messages, which waits for nothing. Returns `true` when it formed a batch.
    pub fn step(&mut self) -> bool {
        self.step_with_yield(&mut || false).formed
    }

    /// One step after the messages with a preemption predicate (`should_yield`) polled between
    /// post-dispatch background maintenance quanta so incoming online messages (such as
    /// `Message::Output` or `Message::AddRequest`) never wait behind background maintenance.
    pub(in crate::scheduler) fn step_with_yield(
        &mut self,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> StepOutcome {
        if self.control.is_stopped() {
            return StepOutcome::default();
        }
        let step_start = Instant::now();
        let tuning = self.policy.tuning.load_full();
        let _range =
            crate::profiling::ranges::range_if(tuning.nvtx_ranges, c"hlse.scheduler.step", None);
        self.retune(&tuning);
        self.seen = self.pair.signals();
        self.expire_bounds();
        self.poll_prefix_seeding();

        self.pair.set_bounds(
            self.clock.now(),
            self.policy.config.prefetch_timeout_base,
            self.policy.config.prefetch_timeout_per_ki_token,
        );
        let mut coalesced = CoalescedCompletions::default();
        let mut saw_hold_shrink_progress = false;
        let mut stalled_resize_arenas: Vec<u32> = Vec::new();
        loop {
            let read = service::span::now();
            // Sample `signals()` strictly before observing `Ok(None)` so completions already
            // drained on this step do not trigger a spurious follow-up empty step while any
            // completion published after this read still forces `pair.arm()` to wake.
            let before = self.pair.signals();
            let response = match self.pair.next_completion(self.executor.as_ref()) {
                Ok(Some(response)) => response,
                Ok(None) => {
                    self.seen = before;
                    break;
                }
                Err(error) => {
                    self.deactivate_all_groups();
                    self.fail(error);
                    return StepOutcome::default();
                }
            };
            let (number, request, completion) = response;
            match (&request, &completion) {
                (
                    Some(runtime::Request::SetTarget { arena, .. }),
                    runtime::Completion::Resized { bytes },
                ) => {
                    if *bytes < self.allocator.bytes(*arena) {
                        saw_hold_shrink_progress = true;
                        stalled_resize_arenas.retain(|&a| a != *arena);
                    } else if !stalled_resize_arenas.contains(arena) {
                        stalled_resize_arenas.push(*arena);
                    }
                }
                (None, runtime::Completion::Freed { pages }) if !pages.is_empty() => {
                    saw_hold_shrink_progress = true;
                    stalled_resize_arenas.clear();
                }
                (Some(runtime::Request::Evict { .. }), runtime::Completion::Evicted { keys })
                    if !keys.is_empty() =>
                {
                    saw_hold_shrink_progress = true;
                    stalled_resize_arenas.clear();
                }
                (
                    Some(runtime::Request::Detach { .. } | runtime::Request::Release { .. }),
                    runtime::Completion::Done,
                ) => {
                    saw_hold_shrink_progress = true;
                    stalled_resize_arenas.clear();
                }
                _ => {}
            }
            let applied = service::span::now();
            self.dispatch_or_coalesce(&mut coalesced, number, request, completion);
            spans::completion(number.0, read, applied);
            if self.control.is_stopped() {
                self.deactivate_all_groups();
                return StepOutcome::default();
            }
        }
        coalesced.flush(self);
        if self.control.is_stopped() {
            self.deactivate_all_groups();
            return StepOutcome::default();
        }
        if saw_hold_shrink_progress {
            self.trigger_hold_shrink(&stalled_resize_arenas);
        }

        self.reply_to_demote();
        self.flush_evicts();
        if self.pair.give_up_late_copies() > 0 {
            self.pair.flush(self.executor.as_ref());
        }
        self.submit_roomed_imports();

        self.take(Input::Tick {
            now: registry::clock::at(self.clock.now()),
        });
        self.perform();
        self.flush_deferred_lends();
        self.respond_to_drain();
        self.report_vacant_chunks();
        self.give_back();

        self.pair.flush(self.executor.as_ref());
        let control = &self.control;
        let allocator = &self.allocator;
        let moving = self.pair.start_moves(
            self.executor.as_ref(),
            self.policy.budget.copy_budget,
            |group| control.pending_carrier(u32::from(group.0)).is_none(),
            |completion| match completion {
                runtime::Completion::Move { page, to, .. } => allocator.is_alias_move(page, to),
                _ => false,
            },
        );
        for (group, urgent) in moving {
            self.control.take(ControlInput::MarkCarrier {
                group: u32::from(group.0),
                urgent,
            });
        }

        let submitted = self.submitted();
        let mut more_work = false;
        self.release_stale_holders();
        if !self.control.is_paused() {
            let step_budget = self.background_deadline(step_start);
            self.control.take(ControlInput::AdvanceStep);
            let more_preempt = self.preempt_yielding(step_budget);
            more_work |= more_preempt;
            self.hand_idle();
            self.start_loads();
            self.admit();
            let picked = self.picks_observed().then(registry::clock::now);
            let (asked, more_dispatch) = self.dispatch_budgeted(step_budget, more_preempt);
            more_work |= more_dispatch;
            if let Some(start) = picked
                && asked
            {
                self.close_pick(start);
            }
            self.control.take(ControlInput::ClearShortages);
            self.defer_withheld();
        }
        let formed = self.submitted() > submitted;

        // A halted scheduler submits nothing between its reply and its `Resume`: the moves that
        // wait keep their groups marked, and are carried out by the first step after it.
        let halted = self.control.is_halted();
        let carry_groups: Vec<runtime::GroupId> = self
            .control
            .pending_carriers()
            .filter(|_| !halted)
            .filter_map(|(group_raw, urgent_copy)| {
                let group = runtime::GroupId(u8::try_from(group_raw).ok()?);
                let index = self.group_index(group)?;
                let group_state = &self.groups[index];
                let depth =
                    u32::try_from(group_state.config.queue_depth.max(1)).unwrap_or(u32::MAX);
                let should_carry = if urgent_copy {
                    group_state.in_flight < depth
                } else {
                    let front_waits = group_state.queued.front().is_some_and(|queued| {
                        queued.requests.iter().any(|id| {
                            self.requests
                                .get(id)
                                .is_some_and(|entry| entry.binding.admission.unanswered > 0)
                        })
                    });
                    group_state.in_flight == 0 || (group_state.in_flight < depth && front_waits)
                };
                should_carry.then_some(group)
            })
            .collect();
        for group in carry_groups {
            self.carry(group);
        }
        self.refill();
        self.flush_stores();
        self.flush_evicts();
        self.advance_compact_bounds(halted);
        self.pair.flush(self.executor.as_ref());
        if let Err(error) = self.post_pair() {
            self.deactivate_all_groups();
            self.fail(error);
            return StepOutcome::default();
        }
        // Online batches and ring postings are now in flight; use any remaining half-step slack
        // for deferred background maintenance (`TailDemand`, `Completion::Listing`, `DemoteUnheld`).
        if self.advance_background(step_start, should_yield) {
            self.pair.flush(self.executor.as_ref());
            if let Err(error) = self.post_pair() {
                self.deactivate_all_groups();
                self.fail(error);
                return StepOutcome::default();
            }
        }
        self.reply_at_boundary();
        self.flush_cache_deltas();
        self.sync_group_activity();
        self.obs.report_idle(self.requests.is_idle());
        self.sync_live_counters();
        let now = self.clock.now();
        if now >= self.stats_due() && self.block_events_observed() {
            self.close_block_event(&BlockEvent::Flush);
        }
        if self.obs.stats_dirty {
            self.publish_stats_now(now);
        } else {
            self.publish_stats(now);
        }
        StepOutcome { formed, more_work }
    }

    /// Marks any worker group whose in-flight batch count drained to zero as inactive so
    /// expert-union peers flush deferred fallback joins immediately.
    fn sync_group_activity(&mut self) {
        for group in &mut self.groups {
            if group.in_flight == 0 && group.reported_active {
                group.reported_active = false;
                self.executor.set_group_active(group.layout.id, false);
            }
        }
    }

    /// Marks every currently active worker group inactive on stop, failure, or scheduler drop so
    /// deferred expert-union joins never remain withheld.
    fn deactivate_all_groups(&mut self) {
        for group in &mut self.groups {
            if group.reported_active {
                group.reported_active = false;
                self.executor.set_group_active(group.layout.id, false);
            }
        }
    }

    /// The batches submitted to every group so far.
    fn submitted(&self) -> u64 {
        self.groups.iter().map(|group| group.submitted).sum()
    }

    /// Earliest future instant when any ready request in [`Requests::passed_over`] crosses
    /// `starvation_timeout` (`None` while paused or deciding so `dispatch()` cannot run, when
    /// `starvation_timeout` is unset or zero, or when every passed-over request has already
    /// crossed its deadline and been evaluated on this step).
    fn starvation_due(&self) -> Option<Instant> {
        if self.control.is_paused() || self.serving.deciding() {
            return None;
        }
        let timeout = self
            .policy
            .config
            .starvation_timeout
            .filter(|duration| !duration.is_zero())?;
        let now = self.clock.now();
        self.requests
            .passed_over
            .values()
            .map(|&since| since + timeout + std::time::Duration::from_nanos(1))
            .filter(|&due| due > now)
            .min()
    }

    /// Until when the loop may block after a step that formed no batch (`None` sleeps strictly
    /// event-driven until inbox, doorbell, or prompt-hashing activity arrives).
    fn next_deadline(&self) -> Option<Instant> {
        let wall_now = Instant::now();
        let clock_now = self.clock.now();
        [
            Some(self.stats_due()),
            self.starvation_due(),
            self.drain_due(),
            self.bounds_due(),
            self.withheld_due(),
            self.pair.copy_due(),
        ]
        .into_iter()
        .flatten()
        .map(|due| wall_now + due.saturating_duration_since(clock_now))
        .min()
    }

    /// What the loop waits for on the queue pair while it sleeps.
    fn interest(&self) -> Interest {
        let mut interest = Interest::RECORDS;
        if self.pair.holds_on(Lane::Hot) {
            interest |= Interest::HOT_ROOM;
        }
        if self.pair.holds_on(Lane::Cold) {
            interest |= Interest::COLD_ROOM;
        }
        interest
    }

    /// Sends an output other than a request's event, after the events produced so far.
    pub(super) fn emit(&mut self, output: Output) {
        self.obs.emit(output);
    }

    /// Gives `input` to the serving machine, its cost accounted.
    pub(super) fn take(&mut self, input: Input) {
        match &input {
            Input::Arrived(arrival) => {
                self.requests.mark_record_dirty(arrival.request);
            }
            Input::Cancelled { request }
            | Input::Preempt { request }
            | Input::Resume { request }
            | Input::Defer { request }
            | Input::DeferShortage { request }
            | Input::Lend { request, .. }
            | Input::LendReturned { request }
            | Input::ImportSubmitted { request, .. }
            | Input::ImportShort { request, .. } => {
                self.requests.mark_record_dirty(*request);
            }
            Input::MoveGroup { request, .. } => {
                self.requests.mark_record_dirty(*request);
                self.requests.moving.insert(*request);
            }
            Input::Replace { .. }
            | Input::Drain { .. }
            | Input::Uncordon
            | Input::Withdraw
            | Input::Invalidate
            | Input::WakeShortage { .. }
            | Input::ResolveShortageStall { .. }
            | Input::Lent(_)
            | Input::Imported(_)
            | Input::Returned(_)
            | Input::Migrated(_)
            | Input::Loaded(_)
            | Input::Lost(_) => {
                self.requests.mark_records_full_resync();
            }
            Input::Tick { .. }
            | Input::Reclaim { .. }
            | Input::ForgetTier { .. }
            | Input::Nexted(_)
            | Input::Grown(_)
            | Input::Finished(_)
            | Input::Learned(_)
            | Input::Listed(_)
            | Input::Catalogued(_)
            | Input::Store { .. }
            | Input::Demote { .. }
            | Input::Stored(_)
            | Input::Prefetch { .. }
            | Input::SetPublishing { .. }
            | Input::SetCheckpointInterval { .. }
            | Input::SetFenced { .. }
            | Input::Rejoin
            | Input::StepPending { .. }
            | Input::Budgeted { .. } => {}
        }
        if self.blocks.cache_reporter.enabled {
            match &input {
                Input::Reclaim { block } | Input::Demote { block } => {
                    self.note_cache_block(*block);
                }
                Input::ForgetTier { digests } => {
                    self.blocks
                        .cache_reporter
                        .touched
                        .extend(digests.iter().copied());
                }
                Input::Listed(_)
                | Input::Catalogued(_)
                | Input::Replace { .. }
                | Input::Lost(_)
                | Input::Invalidate => {
                    self.note_cache_reset();
                }
                _ => {}
            }
        }
        let operation = match &input {
            Input::Arrived(_) => cost::Operation::Arrive,
            Input::Cancelled { .. } => cost::Operation::Cancel,
            Input::Tick { .. } => cost::Operation::Tick,
            Input::Reclaim { .. } | Input::ForgetTier { .. } => cost::Operation::Reclaim,
            Input::Nexted(_) => cost::Operation::Answer,
            Input::Grown(_)
            | Input::Defer { .. }
            | Input::DeferShortage { .. }
            | Input::WakeShortage { .. }
            | Input::Rejoin
            | Input::ResolveShortageStall { .. } => cost::Operation::Grown,
            Input::Finished(_) => cost::Operation::Finish,
            Input::Learned(_)
            | Input::Listed(_)
            | Input::Catalogued(_)
            | Input::StepPending { .. }
            | Input::Budgeted { .. } => cost::Operation::Learn,
            Input::Preempt { .. } => cost::Operation::Preempt,
            Input::Resume { .. } => cost::Operation::Resume,
            Input::Drain { .. }
            | Input::LendReturned { .. }
            | Input::Uncordon
            | Input::Withdraw
            | Input::Invalidate => cost::Operation::Drain,
            Input::MoveGroup { .. } => cost::Operation::Move,
            Input::Migrated(_) => cost::Operation::Migrated,
            Input::Replace { .. }
            | Input::SetPublishing { .. }
            | Input::SetCheckpointInterval { .. }
            | Input::SetFenced { .. } => cost::Operation::Replace,
            Input::Lost(_) => cost::Operation::Lost,
            Input::Store { .. } | Input::Demote { .. } | Input::Stored(_) => cost::Operation::Store,
            Input::Prefetch { .. } | Input::Loaded(_) => cost::Operation::Load,
            Input::Lend { .. } | Input::Lent(_) => cost::Operation::Lend,
            Input::Imported(_)
            | Input::Returned(_)
            | Input::ImportSubmitted { .. }
            | Input::ImportShort { .. } => cost::Operation::Import,
        };
        let release_sync = match &input {
            Input::Preempt { request } | Input::Cancelled { request } => Some(*request),
            _ => None,
        };
        let started = Instant::now();
        self.serving.take(input);
        self.ledger.add(operation, 1, started);
        if let Some(request) = release_sync {
            self.sync_unheld_request_blocks(request);
        }
    }

    /// Toggles per-step `Output::CacheDelta` reporting; enabling schedules a full snapshot on
    /// the next step flush, disabling drops all tracking state immediately.
    pub(super) fn set_cache_reporting(&mut self, enabled: bool) {
        if enabled {
            if !self.blocks.cache_reporter.enabled {
                self.blocks.cache_reporter.enabled = true;
                self.blocks.cache_reporter.reset_pending = true;
                self.blocks.cache_reporter.touched.clear();
            }
        } else {
            self.blocks.cache_reporter.enabled = false;
            self.blocks.cache_reporter.reset_pending = false;
            self.blocks.cache_reporter.touched.clear();
            self.blocks.cache_reporter.last_scope = None;
        }
    }

    /// Marks one block key as touched in the current step when cache reporting is enabled.
    pub(super) fn note_cache_key(&mut self, key: hlse_core::key::Key) {
        if self.blocks.cache_reporter.enabled && !self.blocks.cache_reporter.reset_pending {
            self.blocks.cache_reporter.touched.insert(key);
        }
    }

    /// Marks one catalogue block identity as touched in the current step when cache reporting is
    /// enabled.
    pub(super) fn note_cache_block(&mut self, block: usize) {
        if self.blocks.cache_reporter.enabled
            && !self.blocks.cache_reporter.reset_pending
            && let Some(key) = self.blocks.catalogue.key_of(block)
        {
            self.blocks
                .cache_reporter
                .touched
                .insert(hlse_core::key::Key(key.0));
        }
    }

    /// Marks a batch of catalogue block identities as touched in the current step when cache
    /// reporting is enabled.
    pub(super) fn note_cache_blocks(&mut self, blocks: &[usize]) {
        if !self.blocks.cache_reporter.enabled || self.blocks.cache_reporter.reset_pending {
            return;
        }
        for &block in blocks {
            if let Some(key) = self.blocks.catalogue.key_of(block) {
                self.blocks
                    .cache_reporter
                    .touched
                    .insert(hlse_core::key::Key(key.0));
            }
        }
    }

    /// Marks that a full snapshot reset must be emitted on the next cache-delta flush.
    pub(super) fn note_cache_reset(&mut self) {
        if self.blocks.cache_reporter.enabled {
            self.blocks.cache_reporter.reset_pending = true;
            self.blocks.cache_reporter.touched.clear();
        }
    }

    /// Computes this scheduler's canonical block-key hashing domain for the daemon and router.
    pub(super) fn cache_key_scope(&self) -> Option<storage::key::CacheKeyScope> {
        let contexts = self.serving.contexts();
        let block_size = u32::try_from(contexts.block_size()).ok()?;
        if block_size == 0 || self.groups.is_empty() {
            return None;
        }
        let computation = contexts.computation().0;
        let decls = contexts
            .decls()
            .iter()
            .map(storage::key::CacheContextDecl::from)
            .collect();
        Some(storage::key::CacheKeyScope {
            computation,
            block_size,
            contexts: decls,
        })
    }

    /// Emits at most one coalesced [`Output::CacheDelta`] for the current step, reading live
    /// device and host-tier presence directly from `self.serving.contexts()`.
    pub(super) fn flush_cache_deltas(&mut self) {
        if !self.blocks.cache_reporter.enabled {
            return;
        }
        let Some(scope) = self.cache_key_scope() else {
            return;
        };
        let scope_changed = self.blocks.cache_reporter.last_scope.as_ref() != Some(&scope);
        if self.blocks.cache_reporter.reset_pending || scope_changed {
            self.blocks.cache_reporter.reset_pending = false;
            self.blocks.cache_reporter.touched.clear();
            self.blocks.cache_reporter.last_scope = Some(scope.clone());

            let contexts = self.serving.contexts();
            let cap = (0..contexts.groups())
                .map(|g| contexts.shared_blocks(g).len())
                .sum::<usize>()
                .saturating_add(contexts.tier_blocks().len());
            let mut by_prefix: HashMap<u64, u8, crate::scheduler::catalogue::FastBuildHasher> =
                HashMap::with_capacity_and_hasher(
                    cap,
                    crate::scheduler::catalogue::FastBuildHasher,
                );
            for group in 0..contexts.groups() {
                for (key, _) in contexts.shared_blocks(group) {
                    *by_prefix
                        .entry(storage::key::key_prefix(&key.0))
                        .or_insert(0) |= storage::key::CACHE_TIER_DEVICE;
                }
            }
            for (key, _) in contexts.tier_blocks() {
                *by_prefix
                    .entry(storage::key::key_prefix(&key.0))
                    .or_insert(0) |= storage::key::CACHE_TIER_HOST;
            }
            let entries = by_prefix
                .into_iter()
                .map(|(key_prefix, tiers)| proto::request::wire::CacheEntry {
                    key_prefix,
                    tiers: u32::from(tiers),
                })
                .collect();
            self.emit(Output::CacheDelta(proto::request::wire::CacheDelta {
                scheduler: self.policy.index,
                reset: true,
                scope: Some(proto::request::cache_scope_to_wire(&scope)),
                entries,
            }));
            return;
        }
        if self.blocks.cache_reporter.touched.is_empty() {
            return;
        }
        let touched = std::mem::take(&mut self.blocks.cache_reporter.touched);
        let contexts = self.serving.contexts();
        let mut by_prefix: HashMap<u64, u8, crate::scheduler::catalogue::FastBuildHasher> =
            HashMap::with_capacity_and_hasher(
                touched.len(),
                crate::scheduler::catalogue::FastBuildHasher,
            );
        for key in touched {
            let mut tiers = 0u8;
            if (0..contexts.groups()).any(|group| contexts.shared_entry(group, &key).is_some()) {
                tiers |= storage::key::CACHE_TIER_DEVICE;
            }
            if contexts.has_tier_block(&key) {
                tiers |= storage::key::CACHE_TIER_HOST;
            }
            *by_prefix
                .entry(storage::key::key_prefix(&key.0))
                .or_insert(0) |= tiers;
        }
        let entries = by_prefix
            .into_iter()
            .map(|(key_prefix, tiers)| proto::request::wire::CacheEntry {
                key_prefix,
                tiers: u32::from(tiers),
            })
            .collect();
        self.emit(Output::CacheDelta(proto::request::wire::CacheDelta {
            scheduler: self.policy.index,
            reset: false,
            scope: None,
            entries,
        }));
    }

    /// The number of `function` in the function table, interned the first time it is named.
    pub(super) fn function_number(&mut self, function: &str) -> u32 {
        self.exec.function_number(function)
    }

    /// Sends the event of a request the scheduler holds no entry of (a refused arrival).
    pub(super) fn send_unheld(&mut self, id: RequestId, event: Event) {
        self.obs.send_unheld(id, event);
    }

    /// Sends a request's event to the daemon, charging one event of consumer credit.
    pub(super) fn send_event(&mut self, id: RequestId, event: Event) {
        self.send_events(id, vec![event]);
    }

    /// Sends `events` of request `id` together, charging consumer credit and dropping warm-up
    /// events.
    pub(super) fn send_events(&mut self, id: RequestId, events: Vec<Event>) {
        if events.is_empty() {
            return;
        }
        if let Some(entry) = self.requests.get_mut(&id) {
            if entry.delivery.warm_up {
                return;
            }
            let count = u32::try_from(events.len()).unwrap_or(u32::MAX);
            entry.delivery.charge(count);
        }
        self.obs.send_events_frame(id, events);
    }

    /// The worker group `id`.
    pub(super) fn group(&self, id: GroupId) -> Option<&WorkerGroup> {
        self.groups.iter().find(|group| group.id() == id)
    }

    /// The index in `groups` of the group the session numbers `id`.
    pub(super) fn group_index(&self, id: GroupId) -> Option<usize> {
        self.groups.iter().position(|group| group.id() == id)
    }

    /// Whether any idle group has a pool-initiated move waiting for a carrier step.
    pub(super) fn has_idle_moves(&self) -> bool {
        if self.control.is_halted() {
            return false;
        }
        self.pair.moving_groups().any(|group| {
            self.control.pending_carrier(u32::from(group.0)).is_none()
                && self.group_index(group).is_some_and(|index| {
                    self.groups[index].in_flight == 0 && self.groups[index].queued.is_empty()
                })
        })
    }
}

#[derive(Default)]
struct CoalescedCompletions {
    undone: Vec<runtime::Page>,
    freed: Vec<runtime::Page>,
    empty_freed: bool,
    released_owners: Vec<storage::runtime::OwnerId>,
    deferred_forgets: Vec<hlse_core::serving::Forget>,
    check_give_back: bool,
}

impl CoalescedCompletions {
    fn flush(&mut self, sched: &mut Scheduler) {
        if !self.undone.is_empty() {
            let pages = std::mem::take(&mut self.undone);
            sched.handle_undone(&pages);
        }
        if !self.freed.is_empty() || self.empty_freed {
            let pages = std::mem::take(&mut self.freed);
            self.empty_freed = false;
            sched.handle_freed(&pages);
        }
        if !self.released_owners.is_empty() && !sched.control.is_stopped() {
            let owners = std::mem::take(&mut self.released_owners);
            sched.load_room();
            sched.handle_release_done(&owners);
        } else {
            self.released_owners.clear();
        }
        let check_give_back = std::mem::take(&mut self.check_give_back);
        if (!self.deferred_forgets.is_empty() || check_give_back) && !sched.control.is_stopped() {
            let forgets = std::mem::take(&mut self.deferred_forgets);
            sched.finish_deferred_forgets(forgets, check_give_back);
        } else {
            self.deferred_forgets.clear();
        }
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        self.deactivate_all_groups();
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod drain_tests;
