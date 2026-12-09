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
//! - [`serving`]: arrival and admission, the step's decision lent to the schedule package, and
//!   every output of the machine as its effect, every completion as an input.
//! - [`rows`]: a launched step's rows as token batches.
//! - [`queue`]: the queue-pair executor (stamps, room, slots).
//! - [`allocator`]: the queue pair's allocator package, answering the pool's questions.
//! - [`package`]: the schedule package and the model's `next`.
//! - [`entry`]: the execution cache of immutable request inputs.
//!
//! The loop, [`Scheduler::run`], is vLLM's `EngineCore.run_busy_loop`: each pass applies every
//! message that arrived ([`Scheduler::apply`]) and takes one [`Scheduler::step`], which reads the
//! completion queue, admits, lends the step's decision and writes the step's requests into the
//! submission queue. The loop blocks only after a step that formed no batch, until the next
//! message, the next statistics second, or the buffer pool's ring of the queue pair's doorbell.

mod allocator;
pub(crate) mod chains;
pub(crate) mod cost;
mod entry;
mod group;
mod images;
mod media;
mod package;
pub(crate) mod prefix_seed;
mod probes;
mod queue;
mod rows;
mod serving;
mod spans;
mod stats;
pub(crate) use stats::STATS_PERIOD;
mod types;
#[cfg(test)]
pub(crate) use types::tests;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, Sender, TryRecvError};
use hlse_core::Machine as _;
use hlse_core::buffer_pool::expand::{low_watermark_units, steady_rw_headroom_units};
use hlse_core::buffer_pool::{DualExpandPolicy, ExpandInput, ExpandOutput};
use hlse_core::scheduler::Budget as CoreBudget;
use hlse_core::serving::{Grow, Input, Serving};
use proto::config::{SchedulerConfig, Tuning, WorkerGroupConfig};
use proto::report::SchedulerStats;
use proto::request::{Event, FinishReason, GenerationLimits, MigrationCause, RequestId};
use storage::runtime::{self, GroupId, OwnerId};
use storage::{Interest, QueuePair, Signals};

use crate::batch::{BatchId, BatchOutput, Capacity, Generations, Numerics, ScheduleOutput};

use entry::{AdoptedHolders, Blocks, Entry, Launched};
pub(crate) use group::WorkerGroup;
use group::{declarations, resolved};
pub use package::Fault;
pub(crate) use package::ISOLATION_KEY;
use package::Schedule;
pub use package::{Preparation, Prepared};
/// A schedule's object table, which the process's tests read beside every other host's.
#[cfg(test)]
pub(crate) use package::{Records, objects};
use probes::BlockEvent;
use queue::{ClassShape, Pair};
use serving::{Bound, Moving, Pinning, Publishing};
pub(crate) use types::Budget;
pub use types::{
    Bounded, Ceilings, Clock, DemotedUnheld, Error, Executor, GraphLimits, ModelCheckpoint, Output,
    TailState, ceilings,
};

/// What reaches the scheduler's thread, on its one channel (vLLM's engine-core input queue).
///
/// The buffer pool's completions and capacity words are not messages: the thread reads them
/// from its queue pair at every pass of its loop. Every operation at a batch boundary (a policy
/// or kernel generation switch, sleep and wake, an expert commit, a cache flush) is the engine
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
    /// From the executor: a job of a worker group outside a batch, a `map` or a `stamp`, failed.
    /// The group's device block tables lack what the scheduler counts on, so it fails at once.
    Failed(Error),
    /// Form no batch; the reply is sent once nothing is in flight.
    Pause(Sender<()>),
    Resume,
    /// The predecessor whose regions this scheduler shares is retired and publishes nothing
    /// more: the scheduler learns the buffer pool's catalogue again, forgetting the blocks the
    /// pool no longer holds, with no request waiting for the listing
    /// ([`Scheduler::list_catalogue`]). The catalogue learned at the start lacks the blocks the
    /// predecessor committed after it, and may name blocks the predecessor's evictions took.
    Relist,
    /// Admit nothing new; running requests end or migrate for the cause by the deadline, and with
    /// no deadline every request held runs to its end, the queued ones admitted in their turn;
    /// with `true`, give device memory back by `Resize`. With the second `true`, a request still
    /// running at the deadline migrates with a lend of its committed positions, for the KV
    /// cache's lease, instead of being evicted. The reply is sent once no request remains and
    /// every lend the drain made ended.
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
    /// scheduler (`Kv::renumber`). The reply is sent once the scheduler took them.
    Numerics(Numerics, Sender<()>),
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
    /// The region (by number) has growth outstanding toward `Some(units)`: the engine creates
    /// its segments now, or memory the deployment's other epochs hold returns to its quota as
    /// they drain and a `Grow` creates them then. A request the region does not hold yet, which
    /// it holds at those units, waits for the growth; `None` once no growth is outstanding, when
    /// such a request ends as one the region can never hold.
    Growing(u8, Option<u32>),
    /// Sets the total physical units (`ro + rw + free`) backing the dual-arena pool whose mutable
    /// region is numbered `u8`, so admission, room accounting, and metrics see full physical
    /// capacity even while segments remain unmapped in the shared free pool.
    PoolCapacity(u8, u32),
    /// Updates the unmapped free-pool units backing the dual-arena pool whose region is numbered
    /// `u8`, computing `pool_units = rw_mapped + ro_mapped + free_units` from the buffer pool's
    /// authoritative reached extents so peer-capped regions never create phantom `free_units`.
    PoolFree(u8, u32),
    /// Cancels an in-flight dual-arena expansion for `target` locally on the scheduler (zero
    /// `BufferPool` round-trip and zero `Request::Lease`), syncing live unmapped `free_units` and
    /// optionally marking the donor pinned (`NoPinnedDonorSpin`).
    CancelExpand {
        target: u8,
        free_units: u32,
        donor_pinned: bool,
    },
    /// Reports the open session count naming device region `u8` (`sessions > 1` blocks
    /// cross-frontier dual-arena segment migration via [`DualExpandPolicy`]).
    RegionSessions(u8, u32),
    /// Bound the region (by number) to `units`, which the pages it holds may still reach past:
    /// from now on the bound is its quota, within which its pages are placed and its requests
    /// admitted, and `Resize { region, units }` is asked of the buffer pool as the places past
    /// the bound are freed, one resize in flight at a time. The cached blocks no request holds are
    /// evicted as the bound begins, and again once only pages no running request placed lie past
    /// it. The reply states how the bound ended
    /// ([`Bounded`]): reached, held past the deadline, or ended first by a drain or a later
    /// `Resize` or `Bound` of the region. With `true` (a yield), the running requests that hold
    /// pages past the bound give way at once, their KV kept in the host tier, and resume from it
    /// later; a region whose host tier cannot keep it answers `Bounded::Unkept`
    /// (`serving::bounds`).
    Bound(u8, u32, Instant, bool, Sender<Bounded>),
    /// Before a region (by number) gives back its units past `units`, as a generation update's
    /// room does, store to the host tier the cached blocks the shrink to `units` evicts that have
    /// no host copy, so a later prompt finds them there; the reply is sent, with the blocks
    /// demoted, once every store issued ended. A region of a class without a host tier, or a
    /// step whose values switch the tier off, demotes nothing.
    Demote(u8, u32, Sender<u32>),
    /// Queries the Storage Server's `Owners` listing and returns exact per-region KV byte
    /// deficits (`(region_number, deficit_bytes)`) needed above current allocator capacity to hold
    /// all predecessor running requests during `precopy_beside` (zero estimation).
    PrecopyDemand(Sender<Vec<(u8, u64)>>),
    /// Copy the committed blocks of the predecessor's running requests into holder owners of this
    /// scheduler in bounded rounds (`serving::precopy`), replying once the rounds end. Sent to an
    /// epoch update's target after its shadow sandbox passes and immediately before it reports
    /// `Parked`, so its holders hold the requests still running at the switch.
    Precopy(Sender<()>),
    /// Inspects occupancy past `units` on device region `region` (by number) using the
    /// authoritative unheld tail keys from `BufferPool::tail_unheld_blocks` so switch-time
    /// reclaim can skip temporary host attachment and copies when the tail is already free.
    InspectTail(u8, u32, Vec<storage::Key>, Sender<TailState>),
    /// Stores to the host tier the **unheld** published cached blocks (`holder_count == 0`) named
    /// by `BufferPool::tail_unheld_blocks` on device region `region` that have not yet been
    /// offered, replying with [`DemotedUnheld`] once all issued stores finish.
    DemoteUnheld(u8, Vec<storage::Key>, Sender<DemotedUnheld>),
    /// Enables switch-time temporary host offload/load for the given context classes (without
    /// enabling steady-state write-policy `offer()` when `host_tier = false`), and records the
    /// calibrated host-link transfer rate (`bytes/s`) for load-phase lower-bound logging.
    AttachHost(Vec<u8>, Option<u64>, Sender<()>),
    /// Disables switch-time temporary host offload/load for the given context classes once a
    /// switch completes, restoring steady-state `host_tier = false` behavior.
    DetachHost(Vec<u8>, Sender<()>),
    /// Cancels an active `Message::Bound` on the named region (or every region for `None`),
    /// replying `Bounded::Ended` immediately so an active reclaim wait unblocks on
    /// `Event::LiftReclaim`.
    LiftBound(Option<u8>),
    /// Extracts deduplicated hot shared prefixes from active running requests on this predecessor
    /// scheduler, pins or host-loads their blocks onto temporary helper owners, and replies once
    /// every block is held ready for cross-layout `Request::Import` seeding (`prefix_seed`).
    PinSharedPrefixes(Sender<Vec<prefix_seed::PinnedSharedPrefix>>),
    /// Detaches temporary helper owners previously pinned by `Message::PinSharedPrefixes`.
    UnpinSharedPrefixes(Vec<OwnerId>),
    /// Imports pinned predecessor shared prefixes into this cross-layout target, promotes them
    /// into the target's prefix cache via `Request::Commit { after: [] }`, and refreshes the
    /// target's catalogue before replying (`prefix_seed`).
    SeedSharedPrefixes(
        Vec<prefix_seed::PinnedSharedPrefix>,
        Sender<prefix_seed::SeedSummary>,
    ),
    /// End every request the scheduler holds, aborted, and stop.
    Shutdown,
}

/// The bytes of a record's length word in a ring of a queue pair (`storage::queue`): a ring of
/// `max_record()` bytes of record holds that many more.
const LENGTH_WORD: usize = 8;

/// How long a starting scheduler waits for the buffer pool's catalogue
/// ([`Scheduler::learn_catalogue`]): the pool answers a `List` from its tables as it takes it, so
/// a pool silent this long has lost the session, and the start fails rather than serve without
/// the blocks it shares.
const CATALOGUE_WAIT: std::time::Duration = std::time::Duration::from_secs(60);

/// How long the loop sleeps at most while a drain is under way, so that the machine's tick reaches
/// the drain's deadline in time.
const DRAIN_TICK: std::time::Duration = std::time::Duration::from_millis(5);

/// How long a lending shrinking drain waits without any `Completion::Returned` progress before
/// running an eager mid-handoff `evict_past(0)` + tail-shrink pass (`Scheduler::give_back`): long
/// enough that a healthy cross-layout cutover imports all lent requests without suffering a
/// single-threaded `BufferPool::evict_past` freeze or concurrent VMM `SplitRelease`, while still
/// breaking a tight-memory catch-22 automatically if the successor genuinely stalls for space.
const LENT_GIVE_BACK_GRACE: std::time::Duration = std::time::Duration::from_millis(250);

/// Maximum time a same-layout dual-arena lending drain defers submitting `Request::Lend` while
/// in-flight `kv_rw -> kv_ro` publish promotions finish (`Scheduler::lend` /
/// `Scheduler::flush_deferred_lends`): one carrier round-trip on NVLink/HBM takes ~1–3 ms and
/// ensures newly published GDN checkpoints land in shared `kv_ro` before Epoch 2 runs
/// `Request::Take` (eliminating duplicate 64 MiB/req copies), while this cap guarantees cutover
/// never stalls if a promotion move is delayed.
pub(super) const DRAIN_PROMOTION_FLUSH_CAP: std::time::Duration =
    std::time::Duration::from_millis(20);

/// Number of superseded decode checkpoints accumulated before automatically triggering one
/// batched `Input::Reclaim` -> `Request::Evict` pass on batch completion (`P0-5`), eliminating
/// multi-GB accumulation of dead overwritten snapshots during steady-state decode and preventing
/// them from leaking into a successor's `Request::List` / `cuMemHostRegister_v2`.
pub(super) const SUPERSEDED_RECLAIM_BATCH: usize = 16;

/// Maximum unheld blocks issued per scheduler tick by `Message::DemoteUnheld` (`P0-5`) so large
/// switch-time host offloads stream smoothly between live decode batches instead of freezing one
/// scheduler tick.
const DEMOTE_UNHELD_WAVE_BLOCKS: usize = 64;

/// Maximum unlisted blocks forgotten per scheduler tick by `Scheduler::forget_unlisted` (`P0-5`)
/// so large shrink/relist catalogue reconciliations never stall live decode steps.
pub(super) const FORGET_WAVE_BLOCKS: usize = 128;

/// Maximum `hlse_core::serving::Serving` maintenance items (`Learned`, `Listed`, `Catalogued`,
/// `ForgetTier`, `Migrated`) executed inline per scheduler step before yielding remaining work
/// into `Serving::step_pending`, keeping live decode scheduling latency bounded.
const SERVING_MAINTENANCE_BUDGET: usize = 256;

/// A drain under way (`Message::Drain`): the machine admits nothing and evicts what it holds at
/// the deadline, or lends what still runs then; the reply is owed once it holds no request and
/// every lend it made ended, and with `shrink` once every arena of the scheduler's groups
/// answered its shrink to nothing.
struct Drain {
    reply: Sender<()>,
    /// What a request that leaves migrates for.
    cause: MigrationCause,
    /// The owners of the drain's lends that stand. A lent request ends here once its lend takes
    /// effect, but the replica that continues it still imports its pages, which the lend's owner
    /// holds as long as the lend stands, and the session that holds the owner must stay open
    /// until then: the reply waits until the pool tells that each lend ended
    /// (`Completion::Returned`), its importer having returned it or its lease having passed: the
    /// reply comes at most one lease after the last lend. Maps each standing lent `OwnerId` to
    /// the `RequestId` forwarded to `Serving::Input::LendReturned` when `Completion::Returned`
    /// arrives.
    lent: HashMap<OwnerId, u64>,
    /// Whether the drain gives the arenas' memory back.
    shrink: bool,
    /// Whether the drain lends running requests to its successor at its deadline.
    lend: bool,
    /// Guard against re-entering `respond_to_drain` via `flush() -> perform()`.
    flushing: bool,
    /// Set if a `flush()` inside `respond_to_drain` found no reclaimable published blocks; cleared
    /// whenever `retry_drain_shrink` retries on `Freed`, `Evicted`, or a drain tick.
    flushed_published: bool,
    /// Whether `self.aside` has already been asked once before entering the final shrink pass.
    flushed_aside: bool,
    /// The arenas whose final shrink to nothing (`Resize { bytes: 0 }`) has not yet answered with
    /// `bytes == 0`; `None` before the final shrink began.
    shrinking: Option<Vec<u32>>,
    /// Arenas in `shrinking` whose previous final `Resize(0)` returned `bytes > 0` and that wait
    /// for progress (`Freed`, non-empty `Evicted`, batch completion) or `retry_shrink_at` before
    /// retrying `Resize(0)`.
    retry_shrink: Vec<u32>,
    /// Earliest instant a timer-driven `retry_drain_shrink(false)` may re-issue `Resize(0)` after
    /// a short final shrink, preventing tight `Resize(0)` spinning in the same step.
    retry_shrink_at: Option<Instant>,
    /// The arenas a give-back is resizing while requests still run ([`Scheduler::give_back`]).
    giving: Vec<u32>,
    /// Arenas on which a lending drain already ran its one-shot unheld-cache eviction pass
    /// (`Resize(arena, 0)`) while `lent` was non-empty so `BufferPool::evict_past` freed unheld
    /// cached blocks without evicting lent blocks or emitting spurious `Kept` replies.
    lent_evicted: HashSet<u32>,
    /// Whether the lending drain already ran a tail-shrink pass for the current `lent` set;
    /// cleared when `Completion::Returned` releases a lent owner.
    lent_shrunk: bool,
    /// Last instant a lending drain entered the all-lent state or saw a `Completion::Returned`
    /// reduce `lent`: gates premature mid-cutover `give_back()` (`LENT_GIVE_BACK_GRACE`).
    lent_progress_at: Option<Instant>,
    /// `Output::Lend` tokens deferred briefly on a same-layout dual-arena drain while pending
    /// `kv_rw -> kv_ro` publish promotions finish so newly committed blocks are readable in place.
    deferred_lends: Vec<hlse_core::serving::Lend>,
    /// First instant `deferred_lends` started waiting for pending dual-arena promotions, bounded
    /// by [`DRAIN_PROMOTION_FLUSH_CAP`].
    deferred_lends_since: Option<Instant>,
}

/// Wire payload, arena byte needs, and latency timestamps of an active handoff import whose
/// lifecycle state (`pending`, `submitted`, shortage-wait, priority order) is owned by
/// [`hlse_core::serving::Serving`].
pub(super) struct PendingImport {
    pub(super) token: hlse_core::serving::Import,
    pub(super) request: runtime::Request,
    pub(super) began: Instant,
    pub(super) submitted_at: Option<Instant>,
    /// Exact byte needs per target arena (`group.regions(class)[0]`, never `joint_usage`).
    pub(super) needs: HashMap<u32, u64>,
}

/// Maximum number of `Request::Lease` + `Request::Resize` retries when the buffer pool refuses a
/// `Resize` with `Cause::Class` (transient lease contention on a shared region during promotion).
const MAX_RESIZE_LEASE_RETRIES: u8 = 4;

/// What the `Resized` of a `Resize` the scheduler submitted is owed to.
enum Owed {
    /// A `Message::Resize`'s reply: the units the arena reached; with the bytes the resize asked
    /// for, past which, and past the bytes the allocator was given, a shrink the pool took short
    /// holds the allocator ([`Scheduler::hold_shrink`]).
    Reply(Sender<u32>, u64),
    /// A shrinking drain's give-back or final shrink ([`Scheduler::give_back`]), carrying the
    /// target bytes requested so a shrink (`asked < given`) triggers [`Scheduler::relist_shrunk`].
    Drain { asked: u64 },
    /// A bound's shrink toward it ([`Scheduler::approach_bounds`]); `evicts` when cached blocks
    /// lay past the bound as it was asked, which the shrink evicts.
    Bound { evicts: bool },
}

/// An unanswered `Request::Resize` submitted to the buffer pool, tracked in submission FIFO order.
struct PendingResize {
    arena: u32,
    bytes: u64,
    retries: u8,
    owed: Owed,
}

/// A `List` the scheduler submitted; the pool answers them in the order submitted.
enum Listing {
    /// The machine's, for an arrival: its answer is the catalogue the arrival maps
    /// ([`Scheduler::listed`]).
    Arrival(hlse_core::serving::List),
    /// A bound's, after a shrink that may have evicted cached blocks the machine knows: its
    /// answer has the machine forget the blocks the pool no longer holds ([`Scheduler::listed`]).
    Shrunk,
    /// The scheduler's own, asked at `asked` with no request waiting: every group's machine
    /// learns the blocks the pool holds there (`Catalogue`), having first forgotten, with
    /// `forget`, those it knows that the pool no longer holds ([`Scheduler::listed`]).
    Catalogue {
        forget: bool,
        asked: Instant,
        seed: bool,
    },
}

/// In-flight `DemoteUnheld` offload tracking: streams queued reclaims and host-tier demotions in
/// bounded [`DEMOTE_UNHELD_WAVE_BLOCKS`] waves and replies with [`DemotedUnheld`] once all queued
/// actions and issued host stores finish.
struct DemoteUnheld {
    reply: Sender<DemotedUnheld>,
    reclaims: VecDeque<usize>,
    demotes: VecDeque<(usize, storage::Key)>,
    pending: HashSet<storage::Key>,
    blocks: u32,
    bytes: u64,
    by_class: Vec<u32>,
}

/// The scheduler state for one data-parallel rank.
pub struct Scheduler {
    config: SchedulerConfig,
    /// The configuration `config` was resolved from against the groups ([`resolved`]), which a
    /// kernel generation's graphs replace ([`Scheduler::set_graphs`]).
    stated: SchedulerConfig,
    /// The engine's current step values, which the control thread replaces (`Tune`).
    tuning: Arc<ArcSwap<Tuning>>,
    /// What the step that runs may assemble: the snapshot of `tuning` it began with, lowered to
    /// the ceilings ([`Budget::of`]).
    budget: Budget,
    /// What the groups' workers captured bounds a step to.
    ceilings: Ceilings,
    /// The generation limits requests are checked against at their arrival.
    limits: GenerationLimits,
    /// The engine epoch of the session, which names the private continuation of a token request
    /// that arrives without one (`cache.resume`).
    epoch: u64,
    /// The longest sequence a request may reach.
    max_len: usize,
    groups: Vec<WorkerGroup>,

    /// The serving machine: every decision of the requests' lives.
    serving: Serving,
    /// What the machine's inputs cost (`cost`).
    ledger: cost::Ledger,
    /// The execution cache: each request's immutable inputs, from its arrival to its `Forget`.
    cache: HashMap<RequestId, Entry>,
    /// O(1) reverse index mapping every live `Entry::owner` back to its `RequestId`.
    owner_to_request: HashMap<OwnerId, RequestId>,
    /// The requests that arrived and wait for a slot, in arrival order.
    waiting: VecDeque<RequestId>,
    /// Requests of the daemon that took the id of a warm-up request still held, with their event
    /// windows: each arrives once that warm-up request is forgotten.
    behind_warm_up: Vec<(
        proto::request::Request,
        std::num::NonZeroU32,
        Vec<Arc<proto::MappedMedia>>,
    )>,
    /// The home group (its index in `groups`) of each request the machine holds.
    homes: HashMap<RequestId, usize>,
    /// Whether the scheduler held no request when its last step ended, as it last reported
    /// ([`Output::Idle`], [`Scheduler::report_idle`]).
    idle: bool,
    /// The function table: a step's function by the number the machine records it under.
    functions: Vec<String>,
    /// The machine's reservations the pool has not answered, by the owner whose pages they grow.
    growing: HashMap<OwnerId, Grow>,
    /// When each owner's reservation in `growing` was asked of the pool, in nanoseconds of
    /// `service::span::now`: the start of its request's `grow` timeline stage.
    grow_asked: HashMap<OwnerId, u64>,
    /// When the open answer's reservations were asked of the pool, while an answer is open: a
    /// row the pool has not placed one step later is set aside ([`Scheduler::defer_withheld`]).
    answer_asked: Option<Instant>,
    /// The same instant in nanoseconds of `service::span::now`: the start of the `place` stage of
    /// each batch the answer launches.
    answer_asked_ns: u64,
    /// When each batch in a group's queue was formed (nanoseconds of `service::span::now`), until
    /// it is submitted: its `queued` stage.
    queued_at: HashMap<u64, u64>,
    /// The time the scheduler's bounds are read on ([`Clock`]).
    clock: Clock,
    /// The `Migratable` terminal of each request that left while commits of its owner were on
    /// their way to the buffer pool, sent once the last of them completed
    /// ([`Scheduler::send_migrations`]): the daemon admits the request on the engine that serves
    /// next as soon as it reads the terminal, and that admission looks up the blocks committed.
    migrations: HashMap<RequestId, (OwnerId, Event)>,
    /// The machine's `Lend` of each owner whose lend the pool has not answered: P/D's lender.
    lending: HashMap<OwnerId, hlse_core::serving::Lend>,
    /// Active handoff imports by borrower owner: holds the core's linear [`hlse_core::serving::Import`]
    /// token, wire RPC payload, target-arena byte needs, and logging timestamps; scheduling order
    /// and shortage-wait state are authoritative in [`Self::serving`].
    importing: HashMap<OwnerId, PendingImport>,
    /// The holder owners of an epoch update's pre-copy, by the predecessor's `(session, owner)`
    /// each copies (`Message::Precopy`), until a continuation takes one or the scheduler resumes.
    holders: serving::Holders,
    /// When the holders no continuation took are given back: a drain's lend's span after the
    /// scheduler resumed, set while holders remain ([`Scheduler::release_stale_holders`]).
    holders_until: Option<Instant>,
    /// The in-place adoptions of lent requests' committed blocks whose pool answers are
    /// outstanding, by the continuation's owner ([`Scheduler::adopt_in_place`]).
    adoptions: serving::Adoptions,
    /// The positions a continuation's owner holds of each class before its import, by owner,
    /// until the import is answered: those of a pre-copy holder it took and those its in-place
    /// adoption took. The import names none of them, and a failed import releases them before
    /// the request computes its prompt.
    /// Positions already held by a continuation's owner (union of any pre-copy holder blocks
    /// taken at arrival and in-place `Request::Take` blocks adopted at import).
    adopted: HashMap<OwnerId, std::collections::BTreeMap<u8, std::collections::BTreeSet<u32>>>,
    /// Continuation owners whose in-place `Request::Take` adoption pass has already completed,
    /// allowing same-layout continuations that took a `kv_rw` pre-copy holder to still run
    /// `Request::Take` for shared `kv_ro` blocks and union both sets before submitting `Import`.
    adoptions_done: HashSet<OwnerId>,
    /// The blocks a continuation's owner took in place from its lent owner, `(class, position)`,
    /// by owner, until the request publishes them or the owner leaves: committed on the
    /// predecessor already, they publish without a `Commit` ([`Scheduler::publish`]).
    in_place: HashMap<OwnerId, std::collections::BTreeSet<(u8, u32)>>,
    /// In-place `Request::Take` shared blocks whose `core::contexts` cells remained `Cell::Own`
    /// duplicates after import commit, bridging `Serving`'s holder counts with `BufferPool` refs.
    adopted_holders: AdoptedHolders,
    /// The pre-copy running on this scheduler's loop (`Message::Precopy`), if any.
    precopy: Option<serving::Precopy>,
    /// Active predecessor-side shared-prefix pin operation (`Message::PinSharedPrefixes`), if any.
    prefix_pin: Option<prefix_seed::PrefixPin>,
    /// Active target-side cross-layout shared-prefix seeding operation
    /// (`Message::SeedSharedPrefixes`), if any.
    prefix_seed: Option<prefix_seed::PrefixSeed>,
    /// The transports the session's Storage Server crosses hosts by in a handoff, the first
    /// preferred, as it stated them when the session opened (`storage_config.handoff_transports`):
    /// an import reads the lent pages over the first.
    transports: Vec<runtime::TransportCode>,
    /// The scheduler's session with the buffer pool, which a lend names to its importer.
    session: u32,
    /// The moves between groups under way, by the new owner (`Migrate`).
    moving: HashMap<OwnerId, Moving>,
    /// The blocks of the first appended context a `Publish` named in this pass, whose events
    /// are stated once the pass's tokens are recorded: request, context, index and key.
    offers: Vec<(RequestId, usize, usize, storage::Key)>,
    /// Whether this pass stated a block's event, which a `flush` event then closes.
    block_events: bool,
    /// The deployment's KV events (`kv_events_config`, a step value), while it states an
    /// endpoint: only then does the scheduler state its blocks' changes
    /// ([`Scheduler::block_events_observed`]), and each flush states where they are published.
    kv_events: Option<proto::config::KvEventsConfig>,
    /// The runs of shared blocks maps named that wait for their keys' commits at the pool,
    /// keyed by monotonic pin ID and indexed by blocking key for O(1) commit wakeups.
    pinning: HashMap<u64, Pinning>,
    next_pin: u64,
    pin_waiters: HashMap<storage::Key, Vec<u64>>,
    /// The owners whose slot row is on its way back to the pool, each with the index of its home
    /// group: a forgotten owner's, until the pool answers its `Detach` ([`Scheduler::retiring`]
    /// then holds the row), and a moved request's old owner's, given back once the pool takes the
    /// import it lent to. The group counts the owner held until then ([`Scheduler::admit`]
    /// attaches no new owner to that row before).
    detaching: HashMap<OwnerId, usize>,
    /// The slot rows of detached owners the pool still holds, each with the index of its home
    /// group and the stamps, by group index, of the batches it waits for. The pool takes a
    /// `Detach` at once and frees the owner's row once each group's `completed` word passed the
    /// stamp the `Detach` carries: an `Attach` before then finds the row taken. The home group
    /// counts the row held until each of those batches returned ([`Scheduler::retire`]).
    retiring: Vec<(usize, Vec<(usize, u64)>)>,
    /// Each tail's clone the pool is copying, by the number of its `Clone`: the owner it fills,
    /// the class and position of the tail and its key. The copy's `Finish` names that number
    /// ([`Scheduler::copied`]).
    cloning: HashMap<u64, (OwnerId, u8, u32, storage::Key)>,
    /// The `List`s submitted, in that order: the pool answers each with the blocks it holds, in
    /// the same order ([`Scheduler::listed`]).
    listing: std::collections::VecDeque<Listing>,
    /// Reservations the pool placed while the scheduler was paused, given to the machine at
    /// `Resume`: their answer launches no batch before then.
    deferred_places: Vec<Grow>,
    /// The launched steps whose batches have not all returned, keyed by `(step, group_index)`.
    launched: HashMap<(u64, usize), Launched>,
    /// Each batch in flight: its launched step's key and the positions of its rows there.
    batches: HashMap<BatchId, ((u64, usize), Vec<usize>)>,
    /// The `Publish`es whose commits the pool has not all answered, keyed by monotonic publish ID
    /// and indexed by `(owner, class, at)`, `owner`, and committing `Key` for O(1) resolution.
    publishing: HashMap<u64, Publishing>,
    next_publish: u64,
    publishing_by_commit: HashMap<(OwnerId, u8, u32), VecDeque<(u64, usize)>>,
    publishing_by_owner: HashMap<OwnerId, usize>,
    committing_keys: HashMap<storage::Key, usize>,
    /// The identities of the published blocks.
    blocks: Blocks,
    /// The page reserve's evictions on their way back (`serving::reserve`).
    reserve: serving::Reserve,
    /// The keys of granted reclaims waiting to be submitted together as ring-sized `Evict`
    /// batches ([`Scheduler::flush_evicts`]).
    pending_evicts: Vec<storage::Key>,
    /// The keys of granted reclaims the buffer pool kept: a block a request just released stays
    /// retained in the pool until the batches its `Release` was stamped behind complete, and an
    /// `Evict` that reaches the pool before then leaves the key cached. The machine has forgotten
    /// these blocks, so the scheduler keeps every such key until the pool evicts it, asking again
    /// whenever a holder may have let go: a batch completed (behind which releases retire) or
    /// the pool freed places ([`Scheduler::evict_kept`]); otherwise their pages stay out of every
    /// grow. A shrinking drain waits for them as for its stores.
    kept: Vec<storage::Key>,
    /// The kept keys asked again while no batch was in flight since a batch last completed or the
    /// pool last freed places: one such asking covers a pool turn that read the eviction before
    /// the groups' last completed words.
    asked_idle: HashSet<storage::Key>,
    /// The kept keys the pool kept again after such an asking: no release of the scheduler's
    /// retires behind them any more, so something else holds the block (a copy, a lend, another
    /// group's pin), and no room waits for them ([`Scheduler::returning`]). Each is asked again
    /// at the next completed batch or freed places, and before a drain's shrink to nothing
    /// ([`Scheduler::evict_kept`]), until the pool evicts it.
    /// Keys the pool kept after an idle eviction retry, waiting for a completed batch or freed
    /// places before asking again.
    aside: Vec<storage::Key>,
    /// The running requests a shortage named to give way while a step of theirs was in flight:
    /// each forms no further step, and is preempted once its steps in flight end
    /// ([`Scheduler::preempt_yielding`]).
    yielding: HashSet<RequestId>,
    /// The places per page size requests of a group gave back by giving way to a shortage while
    /// each of the group's outstanding reservations waited for the pool's answer, by the owner it
    /// grows. The pool answers such a reservation without that room, so a shortage it answers
    /// counts those places as freed instead of naming a further victim ([`Scheduler::relieve`]).
    credited: HashMap<OwnerId, serving::Places>,
    /// Since when each ready request has been passed over by every decision lent it while a group
    /// had room (`SchedulerConfig::starvation_timeout`, [`Scheduler::judge_starvation`]).
    passed_over: HashMap<RequestId, Instant>,
    /// The context class of each of the model's contexts, by the context's index in the
    /// machine's declarations.
    contexts: Vec<u8>,
    /// The classes of the overwritten contexts.
    overwritten: Vec<u8>,
    /// The context classes the session gives a host tier: their blocks are stored to it.
    hosted: Vec<u8>,
    /// Context classes temporarily attached to a switch-time host region when `host_tier = false`:
    /// eligible for `DemoteUnheld` and `Load`, never for steady-state `offer()`.
    switch_hosted: Vec<u8>,
    /// Active `Message::DetachHost` reload state machine reloading host-only blocks back to GPU
    /// before forgetting and detaching temporary switch-host regions.
    detaching_host: Option<serving::SwitchHostDetach>,
    /// Calibrated host-link transfer rate (`bytes/s`) for load-phase lower-bound logging.
    host_link_bytes_per_second: Option<u64>,
    /// The keys the write policy offered to the host tier, each once ([`Scheduler::offer`]).
    offered: HashSet<storage::Key>,
    /// Keys admitted into `Contexts.shared` after an immediate `Completion::Loaded` with no copy:
    /// if a subsequent `Pin` discovers the device does not hold such a block, the host tier no
    /// longer held it either, so `map_settled` forgets it from `Contexts.tier` instead of
    /// demoting and livelocking.
    unfilled_loaded: HashSet<storage::Key>,
    /// The machine's `Store`s not yet answered by the pool, by the digest key they copy.
    storing: HashMap<storage::Key, hlse_core::serving::Store>,
    /// Queued host-tier store keys waiting to be submitted in `copy_budget`-paced waves, grouped
    /// by `(group, class)` so each `Request::Store` names one context class.
    pending_stores: BTreeMap<(runtime::GroupId, u8), VecDeque<storage::Key>>,
    /// Total device bytes of host-tier `Request::Store` waves currently in flight (submitted to
    /// the pool or copying on workers) per group, bounded by `copy_budget`.
    store_bytes_in_flight: HashMap<runtime::GroupId, u64>,
    /// `(group, block_bytes)` accounted in `store_bytes_in_flight` for each submitted store key.
    store_key_bytes: HashMap<storage::Key, (runtime::GroupId, u64)>,
    /// The keys of each host-tier store's copy the workers carry out, by the number of its
    /// `Store`: the copy's `Finish` names that number.
    store_copies: HashMap<u64, Vec<storage::Key>>,
    /// The keys of granted reclaims whose block a host-tier store still copies: the pool keeps
    /// a block a copy reads, so each is evicted once its store ended ([`Scheduler::stored`]).
    behind_stores: Vec<storage::Key>,
    /// Keys whose host-tier store was triggered (or joined while in flight) by device eviction
    /// pressure (`evict_in`, `relieve`, or `reclaim_unheld`): each evicts from device as soon as
    /// its host store lands, or falls back to direct `Input::Reclaim` if the host store fails so
    /// device eviction always makes forward progress when the host tier fills.
    eviction_demotes: HashSet<storage::Key>,
    /// The admission maps' pins and clones the pool has not answered whole, by owner, class and
    /// first position: a pin until its answer, a clone until its copy's `Finish` is answered or
    /// the clone fails. The request forms no step until they are answered, and a map that is a
    /// miss gives back what it holds only then, so that a pin the pool answers short finds it
    /// idle and no release overtakes a clone's copy ([`Scheduler::map_settled`]).
    mapping_pins: HashSet<(OwnerId, u8, u32)>,
    /// The positions, by owner, of `(class, first, end)` that an admission map's pin named and
    /// the pool did not pin: a release of the owner leaves them out.
    unpinned: HashMap<OwnerId, Vec<(u8, u32, u32)>>,
    /// The machine's identities of blocks whose device copies the pool no longer holds (another
    /// session evicted them): their reclaim forgets them without an `Evict`.
    vanished: HashSet<usize>,
    /// The owners whose admission map was a miss while their request could not be preempted:
    /// the request forms no step, and the miss is settled once it can be
    /// ([`Scheduler::settle_deferred_misses`]).
    deferred_misses: HashSet<OwnerId>,
    /// Whether active shared-prefix overwritten snapshot anchors may be missing (for example,
    /// right after same-layout in-place continuation imports, a catalogue refresh with running
    /// requests, or a fast arrival whose background chain hash was not yet ready) and must be
    /// synchronized before evicting any overwritten class or sorting pre-detach host reloads.
    shared_snapshot_anchors_dirty: bool,
    /// Whether the catalogue asked at the scheduler's construction was answered: no request is
    /// admitted before ([`Scheduler::new`]).
    catalogue_known: bool,
    /// The machine's `Load`s whose blocks the pool has not all answered.
    loading: Vec<serving::Loading>,
    /// The machine's `Load`s not yet asked of the pool, in the order the machine gave them:
    /// each starts once its group has room for its request ([`Scheduler::start_loads`]).
    loads_waiting: VecDeque<hlse_core::serving::Load>,
    /// The owner and position each host-tier load's copy fills, by the number of its `Load`:
    /// the copy's `Finish` names that number.
    load_copies: HashMap<u64, (OwnerId, u8, u32)>,
    /// Whether the scheduler drained since it last learned the pool's catalogue: while another
    /// epoch served, a session sharing the pool may have evicted blocks the machine still knows,
    /// so the first arrival after the scheduler serves again lists the catalogue, and the
    /// machine forgets what the pool no longer holds ([`Scheduler::listed`]).
    relist: bool,
    /// A `Demote`'s reply and the keys it waits for: sent, with the blocks demoted, once every
    /// store it issued ended.
    demoting: Option<(Sender<u32>, HashSet<storage::Key>, u32)>,
    /// A `DemoteUnheld`'s reply and pending keys: sent with `(demoted_blocks, demoted_bytes)`
    /// once every store it issued ended.
    demoting_unheld: Option<DemoteUnheld>,
    /// Superseded decode checkpoint block IDs (`Blocks::supersede`) queued for batched
    /// `Input::Reclaim` -> `Request::Evict` on batch completion (`SUPERSEDED_RECLAIM_BATCH`) or
    /// immediately before `InspectTail` / `DemoteUnheld` / `Drain`.
    pending_superseded_reclaims: Vec<usize>,
    /// Unlisted blocks `(block_id, is_tiered)` queued for bounded-wave forgetting
    /// (`FORGET_WAVE_BLOCKS`) after a large `Listing::Shrunk` / catalogue reconciliation.
    pending_forgets: VecDeque<(usize, bool)>,
    /// The sliding window of each context, in positions (0 for a context that keeps every
    /// position), by the context's index in the machine's declarations.
    windows: Vec<usize>,
    /// The requests the scheduler preempted, for room or by a replacement of the declarations,
    /// and has not admitted again: each is lent to the decisions as a waiting request until one
    /// names it while its group has room ([`Scheduler::readmit`]). An arrival whose admission
    /// waits (for its map or its host loads) waits in the machine too, and is not one of them.
    preempted: HashSet<RequestId>,
    /// The groups a reservation found short since the last decision: none of their preempted
    /// requests resumes at the next ([`Scheduler::readmit`]).
    shortages: std::collections::HashSet<usize>,
    /// Per-request rate-limiting state `(last_warned, suppressed)` for `record_shortage` warnings
    /// so prolonged capacity stalls do not flood logs while keeping first-occurrence visibility.
    shortage_warned: HashMap<RequestId, (Instant, u64)>,
    /// Rate-limiting state `(last_warned, last_kept_count, suppressed)` for kept-block `aside`
    /// warnings in `Completion::Evicted`.
    aside_warned: Option<(Instant, usize, u64)>,
    /// Groups with mapped moves or copies that still need a batch submission to carry them out:
    /// maps each group to `urgent_copy` (`true` when a request-blocking `Clone`/`Load` copy is
    /// queued, `false` when only background `Store` copies or `Completion::Move` slices such as
    /// copy-on-publish or compaction are queued). Cleared as soon as any batch is submitted to the
    /// group's executor. Background `Store`/move carriers defer while `in_flight > 0` (unless
    /// `front_waits`) so live decode batches piggyback them asynchronously via the lander without
    /// stealing `queue_depth` slots or blocking `Job::Stamp` on synchronous empty-carrier waits;
    /// `Clone`/`Load` carriers emit whenever `in_flight < depth`.
    pending_carriers: HashMap<runtime::GroupId, bool>,
    /// The session layout's classes.
    layout_classes: Vec<runtime::Class>,
    /// The positions of a block of the appended contexts.
    block_size: usize,
    /// The chain values of the waiting requests' prompts, hashed beside this thread.
    chains: chains::Chains,

    /// This scheduler's end of its queue pair with the buffer pool.
    pair: Pair,
    /// What the buffer pool had published to this end when the last step began to read the
    /// pair: the loop sleeps on the doorbell only while nothing arrived since.
    seen: Signals,
    /// The queue pair's allocator.
    allocator: allocator::Allocator,
    /// The counter owners are drawn from: the scheduler's data-parallel rank in the top 16 bits.
    next_owner: u64,
    /// The medium of each region of the session, by its position in the session layout.
    layout_regions: Vec<runtime::Medium>,
    /// The number the buffer pool gave each region of the session layout, by the region's
    /// position in the layout: the arena a page names, the region a `Resize` names.
    region_numbers: Vec<u8>,
    /// The part bytes of each region, by number: what a region's units are stated in.
    part_bytes: HashMap<u32, u64>,
    /// The bytes each region's numbering spans, by number (`limit - reserved` units of its part
    /// bytes): the most its arena ever holds in this epoch, as a target's grows into the memory
    /// its predecessor gives back. A prompt past it is one this epoch can never hold.
    numbered_bytes: HashMap<u32, u64>,
    /// Physical rank-mapped byte ceiling per segmented device KV arena, initialized from
    /// `opened.segments` (already trimmed by `sync_mapped_tables` to what every rank mapped) and
    /// updated as this engine grows/shrinks its mapped segments via `Resize`. While a shared
    /// region's active `BufferPool` size (`allocator.bytes`) exceeds this ceiling, in-place
    /// `Take`/`Pin` and compaction `Move`s past it are suppressed so workers never address
    /// unmapped GPU pages (`#746` Stage 5).
    mapped_limit: HashMap<u32, u64>,
    /// Next wall-clock retry for an active `hold_shrink` bound whose arena still exceeds
    /// `mapped_limit`: covers the case where another epoch's `Release` drops a tail cached block's
    /// refs from 2 to 1 without emitting `Completion::Freed` to this scheduler.
    mapped_shrink_retry_at: Option<Instant>,
    /// Active session count per region number reported via `Message::RegionSessions` (defaults to
    /// `1` when unreported): distinguishes a same-layout shared `kv_ro` (`sessions >= 2`, already
    /// populated by a co-resident predecessor) from an unshared cross-layout `kv_ro` growing from
    /// zero (`sessions <= 1`).
    region_sessions: HashMap<u32, u32>,
    /// The bytes each arena with growth outstanding reaches through it, by number
    /// (`Message::Growing`): a target's arena after an epoch switch while the serving epoch's
    /// memory returns, an arena whose segments the engine creates. A context the arena does not
    /// hold yet and holds at that size waits; once no growth is outstanding the arena reaches
    /// what it holds, and a context past it is refused for size or ends at capacity.
    growth: HashMap<u32, u64>,
    /// Verified dual-arena expansion policy (`[MutableArena, ImmutableArena]`): tracks shared
    /// physical pool capacity, single-session gating, drain suppression, event-driven pinned-donor
    /// backoff, and cross-frontier hysteresis with zero shadow maps or wall-clock timers.
    expand: DualExpandPolicy,
    /// Exact most-recent unsatisfied byte demand observed for each writable dual-arena (`kv_rw`),
    /// reduced as the arena grows so demand-driven `epoch::grow` funds `kv_rw` directly before
    /// filling `kv_ro`.
    rw_shortage_bytes: HashMap<u32, u64>,
    /// Each `Resize` the pool has not answered, in the order submitted: the pool answers an
    /// arena's resizes in that order.
    resizing: Vec<PendingResize>,
    /// The bounds the scheduler waits for its regions to reach (`Message::Bound`), one per arena.
    bounds: Vec<Bound>,

    /// The schedule every step calls (`package`).
    schedule: Schedule,
    /// Deduplicated, sorted served bucket shapes derived from `groups` (`package::compute_served_shapes`),
    /// refreshed only when `groups`'s buckets change.
    served_shapes: Vec<hlse::schedule::Bucket>,
    /// The step time measured at each shape the groups' runners serve, in microseconds.
    step_times: HashMap<(String, u32, u32), u64>,
    executor: Box<dyn Executor>,
    output: Sender<Output>,
    /// While a batch's output is applied, the events it produced, which leave together.
    outbox: Option<Vec<(RequestId, Event)>>,
    stats: SchedulerStats,
    /// The tokens committed since `stats` started counting, which leave as vLLM's token counters
    /// (`stats::Committed`).
    committed: stats::Committed,
    /// When `stats` started counting.
    published: Instant,
    /// Whether a cross-epoch handoff occupancy transition (`Admit` of a lent request or
    /// `End::Handed`) occurred since the last `Output::Stats` report and should flush immediately
    /// at the end of the current step rather than waiting for `report_period`.
    stats_dirty: bool,
    /// The kernel and schedule generations batches are stamped with.
    generations: Arc<Generations>,
    /// The numerics the batches compute with, which every key the machine names covers: a
    /// change replaces the machine's declarations (`Input::Replace`), so no block computed
    /// under the earlier numerics is mapped again.
    numerics: Numerics,
    paused: bool,
    /// Whether the scheduler stopped: it takes no message and no step from then on.
    stopped: bool,
    /// The replies owed to `Pause` once nothing is in flight.
    boundary: Vec<Sender<()>>,
    /// The drain under way, from its `Drain` to its reply.
    draining: Option<Drain>,
    next_batch: u64,
    step: u64,
    /// The scheduler's data-parallel rank, its index in the session.
    index: u32,
    /// Its number across the deployment.
    ordinal: u32,
    /// Slot-owned metrics store drained into periodic statistics reports.
    store: Arc<crate::stats::Store>,
    /// Slot-owned probe runtime observing `Schedule::pick`, `Runner::run`, and `kv.block_event`.
    probing: Option<Arc<crate::probes::Probing>>,
}

impl Scheduler {
    /// A scheduler of the session the engine opened with `layout` and that `opened` responded:
    /// the `scheduler`-th of `layout.schedulers`, on its end of its queue pair. `groups` are its
    /// worker groups' configurations and the capacities their workers stated, in the order
    /// `layout.schedulers` lists them. `limits` are the generation limits the engine resolved.
    ///
    /// Its serving machine holds the model's contexts as the session's context classes state them
    /// (class `c` the workers' cache group `c`); its schedule and its allocator are `module`'s
    /// over `builtins`, the first generation's modules.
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
            workers.push(WorkerGroup::new(config, capacity, group.clone()));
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

        // The model's contexts: the session's context classes, each with the workers' policy of
        // its cache group.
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
        // The machine counts no steps against a ready request: the scheduler bounds how long
        // the serving schedule may pass one over by time (`starvation_timeout`,
        // [`Scheduler::judge_starvation`]).
        let stall = u32::MAX;
        let serving = Serving::try_new(
            groups_count,
            core_budget,
            stall,
            block_size,
            max_len,
            bounds.tokens.max(1) as usize,
            decls,
            // Every overwritten context is snapshotted at the block boundary a commit crosses:
            // the snapshot after `k` blocks lives in the page at position `k` of the context's
            // table, which the step's `Grow` places as the checkpoint its reach names.
            overwritten
                .iter()
                .filter_map(|class| contexts.iter().position(|c| c == class))
                .collect(),
        )
        .ok_or_else(|| {
            Error::InvalidRequest(
                "the serving machine cannot run the model's contexts at these sizes".into(),
            )
        })?;

        let records = schedule.records();
        // The pool's number of each region of the layout, by its position there.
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
        let arenas = allocator::arenas(layout, opened);
        let partitions = if dual_rw.is_empty() {
            vec![arenas]
        } else {
            let (mutable, shared): (Vec<_>, Vec<_>) = arenas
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
            (builtins, module),
            records,
            fuel,
            partitions,
            class_contexts,
            Arc::clone(&store),
            egress,
        )
        .map_err(Error::Schedule)?;

        // Each arena's group: the group whose context classes take their pages there.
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
        let part_bytes: HashMap<u32, u64> = layout
            .regions
            .iter()
            .enumerate()
            .map(|(index, region)| (number(index as u8), region.part_bytes))
            .collect();
        let numbered_bytes = layout
            .regions
            .iter()
            .enumerate()
            .map(|(index, region)| {
                let units = region.limit.saturating_sub(region.reserved);
                (
                    number(index as u8),
                    u64::from(units).saturating_mul(region.part_bytes),
                )
            })
            .collect();
        let mut mapped_limit = HashMap::new();
        for (index, region) in layout.regions.iter().enumerate() {
            if region.tier != runtime::Medium::Device {
                continue;
            }
            let Some(segs) = opened.segments.get(index) else {
                continue;
            };
            if segs.is_empty() {
                continue;
            }
            let mapped_units = segs
                .iter()
                .map(|&(_, first, units)| first.saturating_add(units))
                .max()
                .unwrap_or(0)
                .saturating_sub(region.reserved);
            let bytes = u64::from(mapped_units).saturating_mul(region.part_bytes);
            let arena = number(index as u8);
            mapped_limit.insert(arena, bytes);
            allocator.set_mapped_limit(arena, bytes);
        }
        // The context classes whose blocks the session gives a host tier to copy to.
        let hosted: Vec<u8> = (0u8..)
            .zip(&layout.classes)
            .filter(|(_, class)| class.context.is_some() && class.host.is_some())
            .map(|(number, _)| number)
            .collect();

        let limits = GenerationLimits {
            features: group::served_features(&workers),
            ..limits
        };
        // Owner and batch numbers carry the data-parallel rank in their top bits, so the
        // schedulers of one session never draw the same one; the pool takes an owner number only
        // above every one it took, so neither counter starts at 0.
        assert!(
            scheduler < (1 << 16),
            "scheduler rank {scheduler} exceeds 16-bit ID namespace"
        );
        let rank = scheduler as u64;
        let index = u32::try_from(rank).unwrap_or(u32::MAX);
        let kv_events =
            Some(tuning.load().kv_events.clone()).filter(|config| config.endpoint.is_some());
        let mut expand = DualExpandPolicy::new();
        for group in &workers {
            for &class in &contexts {
                let regs = group.regions(class);
                if regs.len() == 2 {
                    let rw = number(regs[0]);
                    let ro = number(regs[1]);
                    if rw != ro && expand.dual_pair(rw).is_none() && expand.dual_pair(ro).is_none()
                    {
                        let rw_part = part_bytes.get(&rw).copied().unwrap_or(0).max(1);
                        let ro_part = part_bytes.get(&ro).copied().unwrap_or(0).max(1);
                        let rw_mapped =
                            u32::try_from(allocator.bytes(rw) / rw_part).unwrap_or(u32::MAX);
                        let ro_mapped =
                            u32::try_from(allocator.bytes(ro) / ro_part).unwrap_or(u32::MAX);
                        let pool_units = rw_mapped.saturating_add(ro_mapped);
                        expand.take(ExpandInput::RegisterPair {
                            rw_arena: rw,
                            ro_arena: ro,
                            rw_mapped,
                            ro_mapped,
                            pool_units,
                        });
                        while expand.next().is_some() {}
                    }
                }
            }
        }
        let clock = Clock::default();
        let published = clock.now();
        let served_shapes = Self::compute_served_shapes(&workers);
        let mut scheduler = Self {
            config,
            stated: given,
            tuning,
            budget,
            ceilings: bounds,
            limits,
            epoch: layout.epoch,
            max_len,
            groups: workers,
            serving,
            ledger: cost::Ledger::default(),
            cache: HashMap::new(),
            owner_to_request: HashMap::new(),
            waiting: VecDeque::new(),
            behind_warm_up: Vec::new(),
            homes: HashMap::new(),
            idle: true,
            functions: Vec::new(),
            growing: HashMap::new(),
            grow_asked: HashMap::new(),
            answer_asked: None,
            answer_asked_ns: 0,
            queued_at: HashMap::new(),
            clock,
            migrations: HashMap::new(),
            deferred_places: Vec::new(),
            launched: HashMap::new(),
            batches: HashMap::new(),
            publishing: HashMap::new(),
            next_publish: 1,
            publishing_by_commit: HashMap::new(),
            publishing_by_owner: HashMap::new(),
            committing_keys: HashMap::new(),
            blocks: Blocks::default(),
            reserve: serving::Reserve::default(),
            pending_evicts: Vec::new(),
            kept: Vec::new(),
            asked_idle: HashSet::new(),
            aside: Vec::new(),
            yielding: HashSet::new(),
            credited: HashMap::new(),
            passed_over: HashMap::new(),
            contexts,
            overwritten,
            hosted,
            switch_hosted: Vec::new(),
            detaching_host: None,
            host_link_bytes_per_second: None,
            offered: HashSet::new(),
            unfilled_loaded: HashSet::new(),
            storing: HashMap::new(),
            pending_stores: BTreeMap::new(),
            store_bytes_in_flight: HashMap::new(),
            store_key_bytes: HashMap::new(),
            store_copies: HashMap::new(),
            behind_stores: Vec::new(),
            eviction_demotes: HashSet::new(),
            mapping_pins: HashSet::new(),
            unpinned: HashMap::new(),
            vanished: HashSet::new(),
            deferred_misses: HashSet::new(),
            shared_snapshot_anchors_dirty: false,
            catalogue_known: false,
            loads_waiting: VecDeque::new(),
            loading: Vec::new(),
            load_copies: HashMap::new(),
            relist: false,
            demoting: None,
            demoting_unheld: None,
            pending_superseded_reclaims: Vec::new(),
            pending_forgets: VecDeque::new(),
            windows,
            preempted: HashSet::new(),
            shortages: std::collections::HashSet::new(),
            shortage_warned: HashMap::new(),
            aside_warned: None,
            pending_carriers: HashMap::new(),
            layout_classes: layout.classes.clone(),
            block_size,
            chains: chains::Chains::new(),
            pair: Pair::new(queue, arena_groups, shapes),
            seen: Signals::default(),
            allocator,
            next_owner: (rank << 48) + 1,
            lending: HashMap::new(),
            importing: HashMap::new(),
            holders: HashMap::new(),
            holders_until: None,
            adoptions: HashMap::new(),
            adopted: HashMap::new(),
            adoptions_done: HashSet::new(),
            in_place: HashMap::new(),
            adopted_holders: AdoptedHolders::default(),
            precopy: None,
            prefix_pin: None,
            prefix_seed: None,
            transports: opened.transports.clone(),
            session: opened.session,
            moving: HashMap::new(),
            offers: Vec::new(),
            // A scheduler that publishes flushes at its first pass, so the probes open its
            // sockets before its first event.
            block_events: kv_events.is_some(),
            kv_events,
            pinning: HashMap::new(),
            next_pin: 1,
            pin_waiters: HashMap::new(),
            detaching: HashMap::new(),
            retiring: Vec::new(),
            cloning: HashMap::new(),
            listing: std::collections::VecDeque::new(),
            layout_regions: layout.regions.iter().map(|region| region.tier).collect(),
            region_numbers,
            part_bytes,
            numbered_bytes,
            mapped_limit,
            mapped_shrink_retry_at: None,
            region_sessions: HashMap::new(),
            growth: HashMap::new(),
            expand,
            rw_shortage_bytes: HashMap::new(),
            resizing: Vec::new(),
            bounds: Vec::new(),
            schedule,
            served_shapes,
            step_times: HashMap::new(),
            executor,
            output,
            outbox: None,
            stats: stats::empty(),
            committed: stats::Committed::default(),
            published,
            stats_dirty: false,
            generations,
            numerics,
            paused: false,
            stopped: false,
            boundary: Vec::new(),
            draining: None,
            next_batch: rank << 40,
            step: 0,
            index,
            ordinal: index,
            store,
            probing,
        };
        // The scheduler asks the pool's catalogue before anything else: every group's machine
        // then knows the blocks the pool holds there, those a predecessor of the same layout
        // published in the regions it shares and those the host tier holds, and no request is
        // admitted before the answer ([`Scheduler::admit`]). A caller that must serve with the
        // catalogue known waits for it ([`Scheduler::learn_catalogue`]).
        scheduler.list_catalogue(false);
        Ok(scheduler)
    }

    /// Mask of the low 48 sequence bits carried inside every scheduler-allocated [`OwnerId`].
    const OWNER_SEQ_MASK: u64 = (1u64 << 48) - 1;
    /// Mask of the low 40 sequence bits carried inside every scheduler-allocated [`BatchId`].
    const BATCH_SEQ_MASK: u64 = (1u64 << 40) - 1;

    /// Allocates the next unique [`OwnerId`] within this scheduler's rank namespace, guarding
    /// against low-bit sequence overflow into the upper rank tag.
    pub(super) fn alloc_owner(&mut self) -> OwnerId {
        let owner = OwnerId(self.next_owner);
        assert!(
            (self.next_owner & Self::OWNER_SEQ_MASK) < Self::OWNER_SEQ_MASK,
            "scheduler owner ID sequence exhausted"
        );
        self.next_owner += 1;
        owner
    }

    /// Allocates the next unique [`BatchId`] within this scheduler's rank namespace, guarding
    /// against low-bit sequence overflow into the upper rank tag.
    pub(super) fn alloc_batch(&mut self) -> BatchId {
        let batch = BatchId(self.next_batch);
        assert!(
            (self.next_batch & Self::BATCH_SEQ_MASK) < Self::BATCH_SEQ_MASK,
            "scheduler batch ID sequence exhausted"
        );
        self.next_batch += 1;
        batch
    }

    /// The generation limits requests are checked against at their arrival.
    pub(crate) fn limits(&self) -> &GenerationLimits {
        &self.limits
    }

    /// The requests this scheduler runs at once.
    pub(crate) fn max_running_requests(&self) -> usize {
        self.config.max_running_requests
    }

    /// Numbers the scheduler `ordinal` across the deployment.
    pub(crate) fn number(&mut self, ordinal: u32) {
        self.ordinal = ordinal;
    }

    /// Hashes the chains and block digests of waiting prompts on `threads` threads beside the
    /// scheduler's ([`chains::threads`] sizes them); until then each arrival hashes its record
    /// on the scheduler's thread.
    pub(crate) fn hash_prompts_on(&mut self, threads: std::num::NonZeroUsize) {
        self.chains.start(threads);
    }
}

/// The step loop and the messages it applies.
impl Scheduler {
    /// Waits for the buffer pool's catalogue the scheduler asked at its construction
    /// ([`Scheduler::new`]), pumping the queue pair: an engine's start calls it on the starting
    /// thread before [`Scheduler::run`], so that the engine reports `Parked` with every group's
    /// machine knowing what the pool holds and no arrival waits for the answer. A scheduler
    /// stepped without it learns the catalogue at its first steps all the same.
    ///
    /// # Errors
    ///
    /// The queue pair's failure, or a pool that does not answer within [`CATALOGUE_WAIT`].
    pub(crate) fn learn_catalogue(&mut self) -> Result<(), Error> {
        let asking = |listing: &Listing| matches!(listing, Listing::Catalogue { .. });
        let known = self.pump(CATALOGUE_WAIT, |scheduler| {
            !scheduler.listing.iter().any(asking)
        })?;
        if !known {
            return Err(Error::Storage(format!(
                "the buffer pool did not list its catalogue to scheduler {} within {:?}",
                self.index, CATALOGUE_WAIT
            )));
        }
        self.flush_serving_pending();
        Ok(())
    }

    /// Pumps the queue pair on the starting thread, before [`Scheduler::run`], until `done`
    /// holds or for at most `wait`: posts what was submitted, handles every completion, and
    /// blocks only when no completion was handled. Returns whether `done` held.
    ///
    /// # Errors
    ///
    /// The queue pair's failure.
    pub(super) fn pump(
        &mut self,
        wait: std::time::Duration,
        done: impl Fn(&Self) -> bool,
    ) -> Result<bool, Error> {
        let deadline = Instant::now() + wait;
        loop {
            let seen = self.pair.signals();
            self.pair.post()?;
            let mut handled = false;
            while let Some((number, request, completion)) =
                self.pair.next_completion(self.executor.as_ref())?
            {
                handled = true;
                self.dispatch_completion(number, request, completion);
                if self.stopped {
                    return Ok(done(self));
                }
            }
            if done(self) {
                return Ok(true);
            }
            // A completion handled may have submitted a request the pool waits for (the
            // allocator's `Reply` to an `Upcall` that places a holder's pages, before any
            // other completion): it is posted before any wait, since the pool publishes nothing
            // more until it is answered.
            if handled && Instant::now() < deadline {
                continue;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || !self.pair.wait(seen, left)? {
                return Ok(done(self));
            }
        }
    }

    /// Runs the scheduler on the calling thread until it stops: at `Shutdown`, at a fault, which
    /// it reports as `Output::Failed`, or once no sender of `inbox` is left.
    ///
    /// Each pass applies every message that arrived and takes one [`Scheduler::step`]. It blocks
    /// only after a step that formed no batch: it then declares on the queue pair what it waits
    /// for there ([`Scheduler::interest`]) and waits until the next message, the buffer pool's
    /// ring of its doorbell (forwarded by a [`Relay`]), or the next statistics second.
    pub(crate) fn run(mut self, inbox: Receiver<Message>) {
        service::span::label(service::span::Label::Scheduler(self.index));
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
        while !self.stopped {
            let first = if ready {
                match inbox.try_recv() {
                    Ok(message) => Some(message),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => return self.abandon(),
                }
            } else {
                let deadline = self.next_deadline();
                let received = crossbeam_channel::select! {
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
                };
                self.pair.disarm();
                match received {
                    Ok(message) => message,
                    Err(_) => return self.abandon(),
                }
            };

            for message in first.into_iter().chain(inbox.try_iter()) {
                let wall_start = Instant::now();
                let cpu_start = service::thread_cpu_us();
                self.apply(message);
                let wall_us = u64::try_from(wall_start.elapsed().as_micros()).unwrap_or(u64::MAX);
                if wall_us >= service::loop_stall_threshold_us() {
                    let cpu_us = service::thread_cpu_us().saturating_sub(cpu_start);
                    service::warn_slow_loop(
                        "scheduler",
                        "apply",
                        wall_us,
                        cpu_us,
                        format_args!(
                            "scheduler={} running={} waiting={}",
                            self.index,
                            self.cache.len(),
                            self.waiting.len()
                        ),
                    );
                }
                if self.stopped {
                    return;
                }
            }
            let step_wall = Instant::now();
            let step_cpu = service::thread_cpu_us();
            let formed = self.step();
            let step_wall_us = u64::try_from(step_wall.elapsed().as_micros()).unwrap_or(u64::MAX);
            if step_wall_us >= service::loop_stall_threshold_us() {
                let step_cpu_us = service::thread_cpu_us().saturating_sub(step_cpu);
                service::warn_slow_loop(
                    "scheduler",
                    "step",
                    step_wall_us,
                    step_cpu_us,
                    format_args!(
                        "scheduler={} formed={} running={} waiting={}",
                        self.index,
                        formed,
                        self.cache.len(),
                        self.waiting.len()
                    ),
                );
            }
            // Moves past this step's copy budget wait for an in-flight batch of their group to
            // return; when a group with queued moves is idle and has no uncarried slice, the next
            // step starts them immediately.
            let idle_moves = self.pair.moving_groups().any(|group| {
                !self.pending_carriers.contains_key(&group)
                    && self.group_index(group).is_some_and(|index| {
                        self.groups[index].in_flight == 0 && self.groups[index].queued.is_empty()
                    })
            });
            let wave_work = !self.pending_forgets.is_empty()
                || self.demote_unheld_ready()
                || self.serving.has_pending();
            ready = formed
                || idle_moves
                || wave_work
                || (!self.stopped && !self.pair.arm(self.interest(), self.seen));
        }
    }

    /// Applies one message of the inbox. A stopped scheduler takes none; a reply whose receiver
    /// has gone is dropped.
    pub fn apply(&mut self, message: Message) {
        if self.stopped {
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
                self.outbox = Some(Vec::new());
                self.update(batch, output);
                if self.growth.is_empty() && self.groups.iter().all(|g| g.in_flight == 0) {
                    self.take(Input::WakeShortage { group: None });
                    self.perform();
                }
                self.flush_outbox();
                spans::applied(id, started);
            }
            Message::Submit(requests) => self.pair.stamped(requests),
            Message::Failed(error) => self.fail(error),
            Message::Pause(reply) => {
                self.paused = true;
                self.boundary.push(reply);
            }
            Message::Resume => self.resume(),
            Message::Relist => self.list_catalogue(true),
            Message::Drain(cause, deadline, shrink, lend, reply) => {
                self.flush_serving_pending();
                self.flush_superseded_reclaims(true);
                self.relist = true;
                self.draining = Some(Drain {
                    reply,
                    cause,
                    lent: HashMap::new(),
                    shrink,
                    lend,
                    flushing: false,
                    flushed_published: false,
                    flushed_aside: false,
                    shrinking: None,
                    retry_shrink: Vec::new(),
                    retry_shrink_at: None,
                    giving: Vec::new(),
                    lent_evicted: HashSet::new(),
                    lent_shrunk: false,
                    lent_progress_at: None,
                    deferred_lends: Vec::new(),
                    deferred_lends_since: None,
                });
                self.expand_take(ExpandInput::SetDraining { draining: true });
                self.end_waiting(cause);
                // The drain ends every bound and any best-effort pre-detach host reload: the
                // epoch's memory is given back or handed on.
                self.end_bounds(None);
                self.abort_switch_host_detach();
                let deadline = deadline.map(registry::clock::at);
                let fallback = if lend {
                    deadline.map(|dl| {
                        let grace = u64::try_from(
                            self.config
                                .lease
                                .min(std::time::Duration::from_secs(120))
                                .as_nanos(),
                        )
                        .unwrap_or(u64::MAX);
                        dl.saturating_add(grace)
                    })
                } else {
                    None
                };
                // Hand off all running requests in one atomic full-concurrency wave: both
                // cross-layout and same-layout dual-arena updates pre-copy all non-in-place KV
                // (`kv_rw` suffix blocks on same-layout, all KV on cross-layout) ahead of drain
                // (`Minimal-Copy Dual-Arena Partition`), leaving only dirty tail blocks at switch.
                let wave_limit = lend.then_some(usize::MAX);
                self.take(Input::Drain {
                    deadline,
                    lend,
                    fallback,
                    wave_limit,
                });
                self.perform();
                self.give_back();
                self.respond_to_drain();
            }
            Message::Prepare(reply) => {
                let _ = reply.send(self.schedule.preparation());
            }
            Message::SetSchedule(prepared, reply) => {
                let switched = service::logging::timed("switch", || {
                    self.schedule.switch(*prepared).map_err(Error::Schedule)
                });
                let _ = reply.send(switched);
            }
            Message::RollbackSchedule(reply) => {
                let _ = reply.send(self.schedule.rollback());
            }
            Message::CommitSchedule => {
                service::logging::timed("commit", || self.schedule.commit());
            }
            Message::Numerics(numerics, reply) => {
                self.renumber(numerics);
                let _ = reply.send(());
            }
            Message::SetGraphs(limits, reply) => {
                self.set_graphs(&limits);
                let _ = reply.send(());
            }
            Message::Retune => {
                let tuning = self.tuning.load();
                self.budget = Budget::of(&tuning, &self.ceilings, &self.config);
                self.retune(&tuning);
            }
            Message::Flush(reply) => {
                self.flush_serving_pending();
                self.flush();
                let _ = reply.send(());
            }
            Message::Resize(region, units, reply) => {
                // A new quota of the region ends its bound.
                self.end_bounds(Some(u32::from(region)));
                self.resize(region, units, reply);
            }
            Message::Bound(region, units, deadline, yields, reply) => {
                self.bound(region, units, deadline, yields, reply);
            }
            Message::Growing(region, units) => {
                // The region by the pool's number, as `Resize` names it.
                let arena = u32::from(region);
                match units {
                    Some(units) => {
                        let part = self.part_bytes.get(&arena).copied().unwrap_or(0);
                        self.growth
                            .insert(arena, u64::from(units).saturating_mul(part));
                    }
                    None => {
                        self.growth.remove(&arena);
                        self.take(Input::WakeShortage { group: None });
                        self.perform();
                    }
                }
            }
            Message::PoolCapacity(region, units) => {
                self.expand_take(ExpandInput::SetPoolCapacity {
                    rw_arena: u32::from(region),
                    pool_units: units,
                });
            }
            Message::PoolFree(region, free_units) => {
                self.sync_free_pool(region, free_units);
            }
            Message::CancelExpand {
                target,
                free_units,
                donor_pinned,
            } => {
                let arena = u32::from(target);
                self.sync_free_pool(target, free_units);
                let was_expanding = self.expand.is_expanding(arena);
                if donor_pinned {
                    let part = self.part_bytes.get(&arena).copied().unwrap_or(0).max(1);
                    let mapped =
                        u32::try_from(self.allocator.bytes(arena) / part).unwrap_or(u32::MAX);
                    self.expand_take(ExpandInput::Resized {
                        arena,
                        units: mapped,
                        given_units: mapped,
                    });
                } else {
                    self.expand_take(ExpandInput::CancelInFlight { arena });
                }
                if was_expanding && !self.expand.is_expanding(arena) {
                    self.wake_short_imports();
                }
            }
            Message::RegionSessions(region, sessions) => {
                let arena = u32::from(region);
                self.region_sessions.insert(arena, sessions);
                self.expand_take(ExpandInput::SetSessions { arena, sessions });
            }
            // Before a region gives memory back, every cached block the write policy has not
            // stored yet goes to the host tier; the reply waits for those stores.
            Message::Demote(_, _, reply) => self.demote(reply),
            Message::PrecopyDemand(reply) => self.start_precopy_demand(reply),
            Message::Precopy(reply) => self.start_precopy(reply),
            Message::PinSharedPrefixes(reply) => self.start_pin_shared_prefixes(reply),
            Message::UnpinSharedPrefixes(owners) => self.unpin_shared_prefixes(owners),
            Message::SeedSharedPrefixes(prefixes, reply) => {
                self.start_seed_shared_prefixes(prefixes, reply);
            }
            Message::InspectTail(region, units, unheld_keys, reply) => {
                self.flush_serving_pending();
                self.flush_pending_forgets_all();
                self.flush_superseded_reclaims(true);
                self.inspect_tail(region, units, &unheld_keys, reply);
            }
            Message::DemoteUnheld(region, unheld_keys, reply) => {
                self.flush_serving_pending();
                self.flush_pending_forgets_all();
                self.flush_superseded_reclaims(true);
                self.demote_unheld(region, &unheld_keys, reply);
            }
            Message::AttachHost(classes, bps, reply) => {
                for class in classes {
                    if !self.hosted.contains(&class) && !self.switch_hosted.contains(&class) {
                        self.switch_hosted.push(class);
                    }
                }
                if bps.is_some() {
                    self.host_link_bytes_per_second = bps;
                }
                let _ = reply.send(());
            }
            Message::DetachHost(classes, reply) => self.detach_host(classes, reply),
            Message::LiftBound(region) => self.end_bounds(region.map(u32::from)),
            Message::Shutdown => self.shutdown(),
        }
        self.pair.flush(self.executor.as_ref());
    }

    /// Forms every batch from the next step on within `limits`, a kernel generation's graphs: the
    /// groups' captured shapes and functions, and the configuration lowered to the groups again.
    /// Every answer of the model that has not launched is taken back and asked again over them
    /// ([`Scheduler::invalidate_answers`]).
    fn set_graphs(&mut self, limits: &GraphLimits) {
        for group in &mut self.groups {
            if let Some((_, functions)) = limits.functions.iter().find(|(id, _)| *id == group.id())
            {
                group.capacity.functions.clone_from(functions);
            }
            let Some((_, buckets)) = limits.buckets.iter().find(|(id, _)| *id == group.id()) else {
                continue;
            };
            if group.capacity.buckets != *buckets {
                group.capacity.buckets = buckets.clone().into();
                let calls = buckets.iter().map(|shape| shape.rows).max();
                let window = crate::storage::capacity::CapacityPlanner::call_window(
                    group.config.queue_depth,
                    calls.unwrap_or(1).max(1) as usize,
                );
                if let Ok(window) = window {
                    group.capacity.call_window = u32::try_from(window).unwrap_or(u32::MAX);
                }
            }
        }
        let mut stated = limits.config.clone();
        stated.report_period = self.config.report_period;
        stated.storage = self.config.storage.clone();
        match resolved(stated.clone(), &self.groups) {
            Ok(config) => {
                self.stated = stated;
                self.config = config;
            }
            Err(error) => {
                tracing::error!(%error, "a generation's graphs give no configuration");
            }
        }
        self.ceilings = ceilings(self.groups.iter().map(|group| &group.capacity));
        self.served_shapes = Self::compute_served_shapes(&self.groups);
        self.limits.max_logprobs = limits.max_logprobs;
        // The model each request is asked of from here on is the generation's: opened over its
        // checkpoint (another drafter composed into it) at its drafts, again only where either
        // differs from the one the scheduler asks.
        let drafts = u32::try_from(self.config.draft_tokens).unwrap_or(u32::MAX);
        let checkpoint = limits.model.as_ref().map(|model| &model.0);
        self.schedule.follow_model(checkpoint, drafts);

        // The answers given before name the functions and widths of the graphs replaced: none
        // launches from here on, and each request is asked again over the graphs now.
        self.invalidate_answers();
    }

    /// Takes the step values of `tuning` the scheduler keeps beside the step's budget: the report
    /// period, the schedule's fuel, which the allocator's calls share, and whether the deployment
    /// asks for KV events.
    fn retune(&mut self, tuning: &Tuning) {
        let kv_events = Some(tuning.kv_events.clone()).filter(|config| config.endpoint.is_some());
        // A publication that changed is flushed at the next pass, so the probes open its sockets
        // before the scheduler's next event.
        self.block_events |= kv_events.is_some() && kv_events != self.kv_events;
        self.kv_events = kv_events;
        self.config.report_period = tuning.report_period;
        self.config.starvation_timeout = tuning.starvation_timeout;
        self.config.schedule_fuel = tuning.schedule_fuel;
        self.schedule.set_fuel(tuning.schedule_fuel.get());
        self.allocator.set_fuel(tuning.schedule_fuel.get());
    }

    /// Single authoritative completion dispatcher shared by both [`Scheduler::step`] and
    /// [`Scheduler::pump`] so neither path diverges on prefix-seed or listing completions.
    fn dispatch_completion(
        &mut self,
        number: runtime::RequestId,
        request: Option<runtime::Request>,
        completion: storage::runtime::Completion,
    ) {
        if !self.prefix_seed_complete(number, request.as_ref(), &completion) {
            self.copied(number, request.as_ref(), &completion);
            self.responded(request, completion);
        }
    }

    /// One step after the messages, which waits for nothing:
    ///
    /// 1. every completion the buffer pool wrote is applied as it is read;
    /// 2. unless paused, the waiting requests reach the machine while their groups have slots
    ///    (those that contend for the slots as the schedule's answer names them), and the machine
    ///    lends the step's decision to the schedule;
    /// 3. the step's requests are written into the submission queue as far as there is room;
    /// 4. `Pause` and a drain are responded to once due, and the statistics leave once a report
    ///    period passed.
    ///
    /// True when it formed a batch.
    pub fn step(&mut self) -> bool {
        if self.stopped {
            return false;
        }
        let tuning = self.tuning.load_full();
        let _range =
            crate::profiling::ranges::range_if(tuning.nvtx_ranges, c"hlse.scheduler.step", None);
        self.budget = Budget::of(&tuning, &self.ceilings, &self.config);
        self.retune(&tuning);
        self.seen = self.pair.signals();
        self.expire_bounds();
        self.expire_precopy();
        self.expire_prefix_seed();

        // The bounds of the copies under way are read on the scheduler's clock.
        self.pair.set_bounds(
            self.clock.now(),
            self.config.prefetch_timeout_base,
            self.config.prefetch_timeout_per_ki_token,
        );
        loop {
            let read = service::span::now();
            let response = match self.pair.next_completion(self.executor.as_ref()) {
                Ok(Some(response)) => response,
                Ok(None) => break,
                Err(error) => {
                    self.fail(error);
                    return false;
                }
            };
            let (number, request, completion) = response;
            let applied = service::span::now();
            self.dispatch_completion(number, request, completion);
            spans::completion(number.0, read, applied);
            if self.stopped {
                return false;
            }
        }

        // A copy past its bound is given up through its group's workers: the request it holds
        // computes those tokens, or migrates, as the copy's failed answer then decides.
        self.flush_evicts();
        if self.pair.give_up_late_copies() > 0 {
            self.pair.flush(self.executor.as_ref());
        }
        // An import waiting for room is submitted once its group's arenas hold its pages.
        self.submit_roomed_imports();

        // The machine's time: a drain's deadline is stated on the scheduler's clock.
        self.take(Input::Tick {
            now: registry::clock::at(self.clock.now()),
        });
        self.perform();
        self.flush_deferred_lends();
        self.give_back();
        self.retry_drain_shrink(false);
        self.retry_mapped_shrink();
        self.respond_to_drain();

        // Start the next copy-budget slice of moves for groups without an uncarried slice before
        // forming batches so any batch formed this step carries them without an extra empty batch.
        self.pair.flush(self.executor.as_ref());
        let pending_carriers = &self.pending_carriers;
        let moving =
            self.pair
                .start_moves(self.executor.as_ref(), self.budget.copy_budget, |group| {
                    !pending_carriers.contains_key(&group)
                });
        for group in moving {
            self.pending_carriers.entry(group).or_insert(false);
        }

        let submitted = self.submitted();
        self.release_stale_holders();
        if !self.paused {
            self.step += 1;
            self.preempt_yielding();
            // The loads that wait and the preempted requests the decision names start, in turn,
            // into the room their groups' running requests and loads under way leave
            // ([`Scheduler::spare_positions`]); neither on a group a shortage found short since
            // the last round, whose shortages end with the decision.
            self.start_loads();
            self.admit();
            // A `Schedule::pick` span is a call of the schedule's pick: a step that asked the
            // schedule nothing closes none.
            let picked = self.picks_observed().then(registry::clock::now);
            let asked = self.dispatch();
            if let Some(start) = picked
                && asked
            {
                self.close_pick(start);
            }
            self.shortages.clear();
            self.defer_withheld();
        }
        let formed = self.submitted() > submitted;

        // Groups with mapped moves or copies that did not submit a batch this step receive an
        // empty carrier batch when:
        // - `urgent_copy` (request-blocking `Clone`/`Load` copy) and `in_flight < depth`; OR
        // - background `Store` copy or `Completion::Move` slice (`Publish`/compaction) and either
        //   `in_flight == 0` or the front queued batch is blocked on an unanswered copy
        //   (`front_waits`) with room.
        // Keeping slot #2 free for real decode batches while `in_flight > 0` lets background D2H
        // stores and copy-on-publish/compaction moves piggyback on the next real batch (landing
        // asynchronously on the runner's lander thread instead of running a synchronous empty
        // carrier that blocks `Job::Stamp` on the worker thread); once a group goes idle
        // (`in_flight == 0`), an empty carrier runs immediately with zero deadlock.
        let carry_groups: Vec<runtime::GroupId> =
            self.pending_carriers
                .iter()
                .filter_map(|(&group, &urgent_copy)| {
                    let index = self.group_index(group)?;
                    let group_state = &self.groups[index];
                    let depth =
                        u32::try_from(group_state.config.queue_depth.max(1)).unwrap_or(u32::MAX);
                    let should_carry = if urgent_copy {
                        group_state.in_flight < depth
                    } else {
                        let front_waits = group_state.queued.front().is_some_and(|queued| {
                            queued.requests.iter().any(|id| {
                                self.cache.get(id).is_some_and(|entry| entry.unanswered > 0)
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
        // Advance bounded background maintenance waves after live batches have been dispatched so
        // large catalogue updates, forgets, and switch-time host demotions interleave smoothly
        // with decode.
        self.advance_serving_pending();
        self.advance_pending_forgets();
        self.advance_demote_unheld();
        // The room the next steps place their pages in is made now, while the steps in flight
        // run, and its evictions leave with this step's requests.
        self.refill();
        self.flush_stores();
        self.flush_evicts();
        self.pair.flush(self.executor.as_ref());
        if let Err(error) = self.pair.post() {
            self.fail(error);
            return false;
        }
        self.reply_at_boundary();
        self.report_idle();
        let now = self.clock.now();
        // A step that reports closes a flush when the scheduler states its blocks' changes, so
        // its KV events publisher binds, admits subscribers and answers replays at least once a
        // report period while no block changes; the passes that change blocks flush as they do.
        if now >= self.stats_due() && self.block_events_observed() {
            self.close_block_event(&BlockEvent::Flush);
        }
        if self.stats_dirty {
            self.publish_stats_now(now);
        } else {
            self.publish_stats(now);
        }
        formed
    }

    /// Reports [`Output::Idle`] when the step changed whether the scheduler holds any request:
    /// one that arrived and waits for a slot, one behind a warm-up request, one the machine
    /// holds, or one whose inputs the execution cache keeps until its `Forget`. The engine gives
    /// the GPUs to its shadow sandbox's baseline only while every scheduler is idle
    /// (`process::shadow`).
    fn report_idle(&mut self) {
        let idle = self.cache.is_empty()
            && self.waiting.is_empty()
            && self.behind_warm_up.is_empty()
            && self.homes.is_empty();
        if idle != self.idle {
            self.idle = idle;
            self.emit(Output::Idle(idle));
        }
    }

    /// The batches submitted to every group so far.
    fn submitted(&self) -> u64 {
        self.groups.iter().map(|group| group.submitted).sum()
    }

    /// Until when the loop may block after a step that formed no batch, converting all
    /// `self.clock` deadlines (`stats_due`, `bounds_due`, `mapped_shrink_retry_at`,
    /// `precopy_due`, `prefix_seed_due`, `withheld_due`, `pair.copy_due`) into a single wall-clock
    /// wake target beside `DRAIN_TICK`.
    fn next_deadline(&self) -> Instant {
        let wall_now = Instant::now();
        let clock_now = self.clock.now();
        let mut deadline = wall_now + self.stats_due().saturating_duration_since(clock_now);
        // A drain evicts at its deadline, which the machine reads at the next step's tick: the
        // loop wakes at least every tick period while one is under way.
        if self.draining.is_some() {
            deadline = deadline.min(wall_now + DRAIN_TICK);
        }
        for due in [
            self.bounds_due(),
            self.mapped_shrink_retry_at,
            self.precopy_due(),
            self.prefix_seed_due(),
            self.withheld_due(),
            self.pair.copy_due(),
        ]
        .into_iter()
        .flatten()
        {
            deadline = deadline.min(wall_now + due.saturating_duration_since(clock_now));
        }
        deadline
    }

    /// What the loop waits for on the queue pair while it sleeps: always completion records (the
    /// buffer pool emits unsolicited `Completion::Upcall` (`migrate(&[])`), `Completion::Freed`,
    /// `Completion::Move`, and `Completion::Returned` records even when no request is outstanding,
    /// and leaving an unsolicited `migrate(&[])` unread until the next step blocks subsequent
    /// `Grow`s behind it), plus room in the submission queue while requests are held for it.
    fn interest(&self) -> Interest {
        let mut interest = Interest::RECORDS;
        if self.pair.holds() {
            interest |= Interest::ROOM;
        }
        interest
    }

    /// Responds to `Pause` once paused, no group has a batch in flight, and the pool answered
    /// every `Grow`: a placement read while paused waits for `Resume` (or is dropped by a change
    /// of numerics), while one still at the pool leaves the machine's decision open, under which
    /// it takes no replacement of its declarations.
    fn reply_at_boundary(&mut self) {
        let idle = self
            .groups
            .iter()
            .all(|group| group.in_flight == 0 && group.queued.is_empty())
            && self.growing.is_empty();
        if self.paused && idle {
            for reply in self.boundary.drain(..) {
                let _ = reply.send(());
            }
        }
    }

    /// Ends every waiting request of a drain: it leaves this engine as migratable for `cause`,
    /// having computed nothing here.
    fn end_waiting(&mut self, cause: MigrationCause) {
        for id in std::mem::take(&mut self.waiting) {
            self.chains.cancel(id);
            if let Some(entry) = self.remove_entry(id)
                && !entry.warm_up
            {
                self.send_unheld(id, types::migratable(cause));
            }
        }
    }

    /// `Resume`: the scheduler forms batches again and admits again; the placements it was given
    /// while paused launch their answer now.
    fn resume(&mut self) {
        // The holders an epoch update's pre-copy attached wait for their continuations no longer
        // than a drain's lend stands: past it, a continuation that has not arrived finds its lent
        // owner released and computes its prompt, so a holder none took then is given back
        // ([`Scheduler::release_stale_holders`]).
        if !self.holders.is_empty() {
            self.holders_until = Some(self.clock.now() + self.config.lease);
        }
        self.paused = false;
        if let Some(drain) = self.draining.take() {
            for lend in drain.deferred_lends {
                self.take(lend.refused());
            }
        }
        self.expand_take(ExpandInput::SetDraining { draining: false });
        self.take(Input::Uncordon);
        for grow in std::mem::take(&mut self.deferred_places) {
            self.take(grow.placed());
        }
        self.perform();
    }

    /// Responds to a drain once the machine holds no request (`Serving::drained`), none waits
    /// and every lend the drain made ended; with `shrink`, it first evicts every published and
    /// kept block, waits for in-flight batches and retiring pages to clear, and shrinks every
    /// context arena of the scheduler's groups all the way to zero before replying.
    pub(super) fn respond_to_drain(&mut self) {
        let Some(drain) = &self.draining else {
            return;
        };
        if drain.flushing {
            return;
        }
        if !self.pending_forgets.is_empty() {
            self.flush_pending_forgets_all();
        }
        let Some(drain) = &self.draining else {
            return;
        };
        let shrink = drain.shrink;
        let flushed_published = drain.flushed_published;
        let flushed_aside = drain.flushed_aside;
        let lent_empty = drain.lent.is_empty() && drain.deferred_lends.is_empty();
        // Every terminal is sent before the reply: a migration that waits for its commits too.
        // The host tier's stores still copying are given their time: the next epoch loads what
        // they store. So are the blocks the pool kept for a release still retiring, and every
        // eviction still unanswered: their pages leave once the release retired and they are
        // evicted again, before the shrink to nothing.
        if !self.serving.drained()
            || !self.waiting.is_empty()
            || !self.migrations.is_empty()
            || !self.storing.is_empty()
            || !self.kept.is_empty()
            || self.pair.evicting()
        {
            return;
        }
        // The pages a lend holds are given back to the arenas only once it ends, so the shrink
        // waits for that too.
        if !lent_empty {
            return;
        }
        if shrink {
            // Every batch on the device and every queued or uncarried move slice must complete so
            // its stamped releases, repoints, and detaches can retire before shrinking the arenas
            // to zero.
            if self.groups.iter().any(|group| group.in_flight > 0)
                || self.pair.has_moves()
                || !self.pending_carriers.is_empty()
            {
                return;
            }
            if !self.pending_evicts.is_empty() {
                self.flush_evicts();
                if self.pair.evicting() {
                    return;
                }
            }
            // Reclaim any remaining published blocks and wait for those `Evict` responses BEFORE
            // submitting the final `Resize(0)`, so a kept block cannot race ahead into a short
            // `Resized` answer.
            if !flushed_published && self.blocks.has_published() {
                if let Some(drain) = self.draining.as_mut() {
                    drain.flushing = true;
                }
                self.flush();
                if let Some(drain) = self.draining.as_mut() {
                    drain.flushing = false;
                }
                if self.pair.evicting() {
                    return;
                }
                if let Some(drain) = self.draining.as_mut() {
                    drain.flushed_published = true;
                }
            }
            if !flushed_aside && !self.aside.is_empty() {
                if let Some(drain) = self.draining.as_mut() {
                    drain.flushed_aside = true;
                }
                self.evict_kept();
                if self.pair.evicting() {
                    return;
                }
            }
            // Wait for any in-flight give-back resizes before entering the final shrink pass.
            if !self
                .draining
                .as_ref()
                .is_none_or(|drain| drain.giving.is_empty())
            {
                return;
            }
            let shrinking = self
                .draining
                .as_ref()
                .and_then(|drain| drain.shrinking.as_ref());
            match shrinking {
                None => {
                    let arenas = self.context_arenas();
                    if let Some(drain) = self.draining.as_mut() {
                        drain.shrinking = Some(arenas.clone());
                    }
                    for arena in arenas {
                        self.submit_resize(arena, 0, Owed::Drain { asked: 0 });
                    }
                    return;
                }
                Some(pending) if !pending.is_empty() => return,
                Some(_) => {}
            }
        }
        if let Some(drain) = self.draining.take() {
            if self.stats_dirty {
                self.publish_stats_now(self.clock.now());
            }
            self.expand_take(ExpandInput::SetDraining { draining: false });
            self.paused = true;
            let _ = drain.reply.send(());
        }
    }

    /// Retries pending final drain shrinks once actual progress arrives (`progressed == true` on
    /// `Completion::Freed`, non-empty `Completion::Evicted`, or batch completion) or once the
    /// drain backoff (`retry_shrink_at`) elapses. Never re-submits set-aside (`self.aside`) keys
    /// here so stale/pinned keys cannot spin `Request::Evict` or starve `Resize(0)`.
    pub(super) fn retry_drain_shrink(&mut self, progressed: bool) {
        let Some(drain) = self.draining.as_ref().filter(|drain| drain.shrink) else {
            return;
        };
        if !self.serving.drained()
            || !self.waiting.is_empty()
            || !self.migrations.is_empty()
            || !self.storing.is_empty()
            || !drain.lent.is_empty()
            || self.pair.evicting()
            || self.pair.has_moves()
            || !self.pending_carriers.is_empty()
            || self.groups.iter().any(|group| group.in_flight > 0)
            || drain.retry_shrink.is_empty()
        {
            return;
        }
        if !progressed
            && drain
                .retry_shrink_at
                .is_some_and(|at| self.clock.now() < at)
        {
            return;
        }
        // Only drain actively-kept keys (`self.kept`) before re-issuing `Resize(0)`. Keys in
        // `self.aside` were already kept with nothing in flight and wait for a completed batch or
        // freed places (`evict_kept`), so re-evicting them here would violate their backoff
        // contract and starve `Resize(0)` (whose own `evict_past(arena, 0)` evicts unheld cache).
        if !self.kept.is_empty() {
            let keys = std::mem::take(&mut self.kept);
            self.submit_evicts(keys);
            if self.pair.evicting() {
                return;
            }
        }
        let retry = self
            .draining
            .as_mut()
            .map(|drain| {
                drain.retry_shrink_at = None;
                std::mem::take(&mut drain.retry_shrink)
            })
            .unwrap_or_default();
        for arena in retry {
            if !self.resizing(arena) {
                self.submit_resize(arena, 0, Owed::Drain { asked: 0 });
            }
        }
    }

    /// Periodically retries an active `hold_shrink` bound whose shared arena still exceeds this
    /// engine's `mapped_limit`: when another epoch's draining request releases a pinned cached
    /// block past `mapped_limit`, its `refs` drops to 1 without emitting `Completion::Freed` to
    /// this scheduler, so polling `approach_bounds(None)` on a 50 ms backoff lets
    /// `BufferPool::evict_past` clear the tail promptly even while this engine is idle.
    fn retry_mapped_shrink(&mut self) {
        const MAPPED_SHRINK_RETRY: std::time::Duration = std::time::Duration::from_millis(50);

        let needs_shrink = !self.bounds.is_empty()
            && self
                .mapped_limit
                .iter()
                .any(|(&arena, &lim)| self.allocator.bytes(arena) > lim);
        if !needs_shrink {
            self.mapped_shrink_retry_at = None;
            return;
        }
        let now = self.clock.now();
        match self.mapped_shrink_retry_at {
            None => {
                // Arm the backoff timer on the first step after `hold_shrink` installs so we wait
                // one interval instead of immediately re-submitting a shrink that just stopped short.
                self.mapped_shrink_retry_at = Some(now + MAPPED_SHRINK_RETRY);
                return;
            }
            Some(due) if now < due => return,
            Some(_) => {
                self.mapped_shrink_retry_at = Some(now + MAPPED_SHRINK_RETRY);
            }
        }
        self.approach_bounds(None);
    }

    /// Gives the context arenas' memory back while a drain to an epoch of another layout
    /// (`shrink`) waits for its requests to end, one finished request at a time: the cached
    /// blocks no request holds are evicted (`flush`), and each arena is asked to keep only the
    /// bytes its places reach and the pages its running requests may still take, each block of
    /// their remaining positions in each of the arena's classes. Called as the drain begins and
    /// as the pool frees places; an arena with a resize under way is asked again once answered.
    /// The final shrink to nothing, once no request remains, is [`Scheduler::respond_to_drain`]'s.
    pub(super) fn give_back(&mut self) {
        let Some(drain) = self.draining.as_ref().filter(|drain| drain.shrink) else {
            return;
        };
        if drain.shrinking.is_some() {
            return;
        }
        // While a lending drain has lends in flight or batches executing on the device, wait for
        // running steps and lend creation to finish before evicting or shrinking.
        if drain.lend
            && (!self.lending.is_empty() || self.groups.iter().any(|group| group.in_flight > 0))
        {
            return;
        }
        // Once every running request has been lent (`drained && lending.is_empty()`) while lent
        // owners still wait for the successor to import them (`!drain.lent.is_empty()`), break the
        // cross-layout catch-22 cleanly without calling `self.flush()` (which would emit spurious
        // `Kept` replies for lent blocks):
        //   1. On arenas that hold published cached blocks (`ro` in dual-arena, or single-arena),
        //      issue a one-shot `Resize(arena, 0)` so `BufferPool::evict_past` evicts all unheld
        //      cached blocks (`refs == 1`) while preserving 100% of lent blocks (`held_eq`),
        //      updating `allocator.reach(arena)` via `Completion::Freed`.
        //   2. Shrink each arena (`rw` immediately, `ro`/single-arena right after step 1 updates
        //      `reach`) straight down to `reach` in one `Resize`, immediately freeing empty `rw`
        //      and unheld `ro` segments so the successor's `EngineCommand::Grow` expands its `rw`
        //      arena and imports every lent request.
        // Repeated only when `Completion::Returned` frees a lent owner (and only if `target`
        // actually drops below `bytes`).
        if drain.lend && self.serving.drained() && !drain.lent.is_empty() {
            if drain.lent_shrunk {
                return;
            }
            // Defer mid-cutover `evict_past(0)` + tail shrink while lent owners are actively
            // returning so the old engine neither freezes the single-threaded BufferPool loop nor
            // contends on CUDA VMM locks during the successor's cutover `Import`/`LocalCopy` wave.
            // If `lent` stalls with zero `Completion::Returned` progress past
            // `LENT_GIVE_BACK_GRACE`, break the tight-memory catch-22 automatically.
            let now = self.clock.now();
            let stalled = if let Some(drain) = self.draining.as_mut() {
                let since = *drain.lent_progress_at.get_or_insert(now);
                now.saturating_duration_since(since) >= LENT_GIVE_BACK_GRACE
            } else {
                false
            };
            if !stalled {
                return;
            }
            let mut started_evict = false;
            let mut submitted_shrink = false;
            for arena in self.context_arenas() {
                if self.resizing(arena) {
                    continue;
                }
                let part = self.part_bytes.get(&arena).copied().unwrap_or(0);
                if part == 0 {
                    continue;
                }
                let (_, bytes) = self.allocator.usage(arena);
                if bytes == 0 {
                    continue;
                }
                let holds_cache = self.dual_pair(arena).is_none_or(|(_, ro)| ro == arena);
                let needs_evict = holds_cache
                    && self
                        .draining
                        .as_ref()
                        .is_some_and(|drain| !drain.lent_evicted.contains(&arena));
                if needs_evict {
                    if let Some(drain) = self.draining.as_mut() {
                        drain.lent_evicted.insert(arena);
                        drain.giving.push(arena);
                    }
                    self.submit_resize(arena, 0, Owed::Drain { asked: 0 });
                    started_evict = true;
                    continue;
                }
                let (reach, _) = self.allocator.reach(arena);
                let target = reach.div_ceil(part).saturating_mul(part);
                if target < bytes {
                    if let Some(drain) = self.draining.as_mut() {
                        drain.giving.push(arena);
                    }
                    self.submit_resize(arena, target, Owed::Drain { asked: target });
                    submitted_shrink = true;
                }
            }
            if !started_evict
                && submitted_shrink
                && let Some(drain) = self.draining.as_mut()
            {
                drain.lent_shrunk = true;
            }
            return;
        }
        // While a rolling lending wave still has unreturned lent owners or has not completed its
        // first wave yet, defer tail shrink so releasing a segment does not stall the successor's
        // in-flight `Import` completions. Between completed waves (`lending.is_empty() &&
        // drain.lent.is_empty() && wave_done() > 0`), shrink empty tail segments without flushing
        // cached prefixes; once fully drained, flush and shrink to zero.
        let flush_cached = !drain.lend || self.serving.drained();
        if drain.lend
            && (!drain.lent.is_empty()
                || (!self.serving.drained() && self.serving.wave_done() == 0))
        {
            return;
        }
        if flush_cached {
            self.flush();
        }
        let block = self.block_size.max(1);
        // The positions each running request may still take, as blocks of its classes.
        let remaining: usize = self
            .cache
            .iter()
            .filter(|(_, entry)| !entry.ended)
            .map(|(id, entry)| {
                let total = entry
                    .prompt
                    .len()
                    .saturating_add(entry.input.max_und_tokens);
                let computed = self.serving.view(id.0).map_or(0, |view| view.computed);
                total.saturating_sub(computed).div_ceil(block)
            })
            .sum();
        for arena in self.context_arenas() {
            // One resize of an arena is in flight at a time, whoever asked it.
            if self.resizing(arena) {
                continue;
            }
            let part = self.part_bytes.get(&arena).copied().unwrap_or(0);
            if part == 0 {
                continue;
            }
            // The bytes one more block of every class of the scheduler's groups whose pages lie
            // in the arena takes there: each of its pages (an appended context's block holds a
            // page per layer).
            let mut block_bytes: u64 = 0;
            for group in &self.groups {
                for &class in &self.contexts {
                    if group
                        .regions(class)
                        .iter()
                        .any(|region| self.arena(*region) == arena)
                    {
                        let pages = self.class_block_bytes(class);
                        block_bytes = block_bytes.saturating_add(pages);
                    }
                }
            }
            let (held, bytes) = self.allocator.usage(arena);
            let (reach, _) = self.allocator.reach(arena);
            let future = (remaining as u64).saturating_mul(block_bytes);
            let keep = reach.max(held.saturating_add(future));
            let target = keep.div_ceil(part).saturating_mul(part);
            if target < bytes {
                if let Some(drain) = self.draining.as_mut() {
                    drain.giving.push(arena);
                }
                self.submit_resize(arena, target, Owed::Drain { asked: target });
            }
        }
    }

    /// The arenas the scheduler's groups take context pages from, by number, each once.
    fn context_arenas(&self) -> Vec<u32> {
        let mut arenas: Vec<u32> = Vec::new();
        for group in &self.groups {
            for &class in &self.contexts {
                for &region in group.regions(class) {
                    let arena = self.arena(region);
                    if !arenas.contains(&arena) {
                        arenas.push(arena);
                    }
                }
            }
        }
        arenas
    }

    /// Feeds one control input into the verified [`DualExpandPolicy`] and drains any refusal
    /// diagnostics.
    pub(in crate::scheduler) fn expand_take(&mut self, input: ExpandInput) {
        self.expand.take(input);
        while self.expand.next().is_some() {}
    }

    /// Sets [`DualExpandPolicy`]'s physical pool capacity to `rw_mapped + ro_mapped + free_units`
    /// using the scheduler's authoritative `BufferPool`-reached arena extents, eliminating phantom
    /// `free_units` whenever `DualPool` holds mapped segments past a peer-capped region extent.
    fn sync_free_pool(&mut self, region: u8, free_units: u32) {
        let Some((rw, ro)) = self.dual_pair(u32::from(region)) else {
            return;
        };
        let rw_part = self.part_bytes.get(&rw).copied().unwrap_or(0).max(1);
        let ro_part = self.part_bytes.get(&ro).copied().unwrap_or(0).max(1);
        let rw_mapped = u32::try_from(self.allocator.bytes(rw) / rw_part).unwrap_or(u32::MAX);
        let ro_mapped = u32::try_from(self.allocator.bytes(ro) / ro_part).unwrap_or(u32::MAX);
        let pool_units = rw_mapped
            .saturating_add(ro_mapped)
            .saturating_add(free_units);
        self.expand_take(ExpandInput::SetPoolCapacity {
            rw_arena: rw,
            pool_units,
        });
    }

    /// Combined holder count of `key` on `group`, summing `core::contexts` (`Cell::Shared`) and
    /// active in-place adopted continuations (`Request::Take` -> `Cell::Own` duplicates).
    pub(in crate::scheduler) fn effective_holder_count(
        &self,
        group: usize,
        key: &storage::Key,
    ) -> usize {
        self.adopted_holders
            .effective_holder_count(self.serving.contexts(), group, key)
    }

    /// Exact count of named published blocks in `(group, ctx)` with zero effective holders.
    pub(in crate::scheduler) fn effective_unheld_named_count(
        &self,
        group: usize,
        ctx: usize,
    ) -> usize {
        self.adopted_holders
            .effective_unheld_named_count(self.serving.contexts(), group, ctx)
    }

    /// Whether `(group, ctx)` holds at least one named published block with zero effective
    /// holders.
    pub(in crate::scheduler) fn has_effective_unheld_named(
        &self,
        group: usize,
        ctx: usize,
    ) -> bool {
        self.adopted_holders
            .has_effective_unheld_named(self.serving.contexts(), group, ctx)
    }

    /// Records that request `id` holds each `(context, index, key)` on `group` via in-place
    /// `Request::Take` while `core::contexts` kept the cell as a duplicate `Cell::Own`.
    pub(in crate::scheduler) fn track_adopted_holders(
        &mut self,
        id: RequestId,
        group: usize,
        entries: &[(usize, usize, storage::Key)],
    ) {
        if entries.is_empty() {
            return;
        }
        let first_appended = (!self.overwritten.is_empty())
            .then(|| self.first_appended())
            .flatten();
        let mut touched_first_appended = false;
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.adopted_shared.reserve(entries.len());
            for &(context, index, key) in entries {
                if let Some((old_group, old_key)) =
                    entry.adopted_shared.insert((context, index), (group, key))
                {
                    self.adopted_holders.decrement(old_group, old_key);
                }
                self.adopted_holders.increment(group, context, key);
                if first_appended == Some(context) {
                    touched_first_appended = true;
                }
            }
        }
        if touched_first_appended {
            self.shared_snapshot_anchors_dirty = true;
        }
    }

    /// Releases all in-place adopted holder counts owned by request `id` (for example after a
    /// cross-group migration's old owner finishes lending and leaves the source group).
    pub(in crate::scheduler) fn clear_adopted_holders_for_request(&mut self, id: RequestId) {
        let Some(entry) = self.cache.get_mut(&id) else {
            return;
        };
        for (_, (group, key)) in std::mem::take(&mut entry.adopted_shared) {
            self.adopted_holders.decrement(group, key);
        }
    }

    /// Deterministic wake event: pages or cached blocks were freed/unheld in `arena`, clearing
    /// its pinned-donor bit inside [`DualExpandPolicy`] without wall-clock timers.
    pub(in crate::scheduler) fn expand_donor_freed(&mut self, arena: u32) {
        self.expand_take(ExpandInput::DonorFreed { arena });
    }

    /// Returns `Some((rw, ro))` when `arena` is either half of a dual-arena context class
    /// (`[rw, ro]`) on any worker group of this scheduler, or `None` for single-arena classes.
    pub(in crate::scheduler) fn dual_pair(&self, arena: u32) -> Option<(u32, u32)> {
        self.expand.dual_pair(arena)
    }

    /// Joint `(held_bytes, capacity_bytes)` across `arena` and its dual-arena partner (if any),
    /// including unmapped segments held in the shared physical pool.
    pub(in crate::scheduler) fn joint_usage(&self, arena: u32) -> (u64, u64) {
        let Some((rw, ro)) = self.dual_pair(arena) else {
            return self.allocator.usage(arena);
        };
        let (rw_held, rw_size) = self.allocator.usage(rw);
        let (ro_held, ro_size) = self.allocator.usage(ro);
        let mapped = rw_size.saturating_add(ro_size);
        let part = self.part_bytes.get(&rw).copied().unwrap_or(0).max(1);
        let total = self
            .expand
            .pool_units(rw)
            .map_or(0, |units| u64::from(units).saturating_mul(part))
            .max(mapped);
        (rw_held.saturating_add(ro_held), total)
    }

    /// Unmapped physical bytes remaining in the shared pool of dual-arena pair `(rw, ro)`.
    pub(in crate::scheduler) fn free_pool_bytes(&self, rw: u32, _ro: u32) -> u64 {
        let part = self.part_bytes.get(&rw).copied().unwrap_or(0).max(1);
        u64::from(self.expand.free_units(rw)).saturating_mul(part)
    }

    /// Proactive lookahead low-watermark (in bytes) for dual-arena pair keyed by `rw`, computed by
    /// the verified [`low_watermark_units`] formula.
    pub(in crate::scheduler) fn dual_low_watermark_bytes(&self, rw: u32) -> u64 {
        let part = self.part_bytes.get(&rw).copied().unwrap_or(0).max(1);
        let pool_units = self.expand.pool_units(rw).unwrap_or(0);
        u64::from(low_watermark_units(pool_units)).saturating_mul(part)
    }

    /// Steady-state `kv_rw` headroom cushion (in bytes) for dual-arena pair keyed by `rw` when
    /// `free_pool == 0`, computed by the verified [`steady_rw_headroom_units`] formula.
    pub(in crate::scheduler) fn dual_steady_rw_headroom_bytes(&self, rw: u32) -> u64 {
        let part = self.part_bytes.get(&rw).copied().unwrap_or(0).max(1);
        let pool_units = self.expand.pool_units(rw).unwrap_or(0);
        u64::from(steady_rw_headroom_units(pool_units)).saturating_mul(part)
    }

    /// Delegates dual-arena expansion admission and coarse batch sizing to the verified
    /// [`DualExpandPolicy`] and emits `Output::ExpandArena` iff it outputs `ExpandOutput::Expand`.
    pub(in crate::scheduler) fn request_arena_expansion(
        &mut self,
        target: u32,
        missing_bytes: u64,
        ro_has_reclaimable: bool,
        rw_reserve_bytes: u64,
    ) -> bool {
        // Mutual exclusion with active drain (`NoExpandDuringDrain`), enforced by `core::Serving`.
        if !self.serving.allows_arena_expansion() {
            return false;
        }
        let Some((rw, _)) = self.dual_pair(target) else {
            return false;
        };
        if target == rw && missing_bytes > 0 {
            self.rw_shortage_bytes
                .entry(rw)
                .and_modify(|current| *current = (*current).max(missing_bytes))
                .or_insert(missing_bytes);
        }
        let target_part = self.part_bytes.get(&target).copied().unwrap_or(0).max(1);
        let missing_units =
            u32::try_from(missing_bytes.div_ceil(target_part).max(1)).unwrap_or(u32::MAX);
        let rw_part = self.part_bytes.get(&rw).copied().unwrap_or(0).max(1);
        let (rw_held, _) = self.allocator.usage(rw);
        let rw_held_units = u32::try_from(rw_held.div_ceil(rw_part)).unwrap_or(u32::MAX);
        let rw_reserve_units =
            u32::try_from(rw_reserve_bytes.div_ceil(rw_part)).unwrap_or(u32::MAX);

        self.expand.take(ExpandInput::RequestExpand {
            target_arena: target,
            missing_units,
            ro_has_reclaimable,
            rw_held_units,
            rw_reserve_units,
        });
        let mut emitted = false;
        while let Some(out) = self.expand.next() {
            if let ExpandOutput::Expand {
                target_arena,
                donor_arena,
                units,
                ..
            } = out
                && let (Ok(target_u8), Ok(donor_u8)) =
                    (u8::try_from(target_arena), u8::try_from(donor_arena))
            {
                self.emit(Output::ExpandArena {
                    target: target_u8,
                    donor: donor_u8,
                    units,
                });
                emitted = true;
            }
        }
        emitted
    }

    /// The arena the buffer pool numbers the layout's region `region` (a group's region of a
    /// class names its position in the session layout).
    pub(super) fn arena(&self, region: u8) -> u32 {
        u32::from(
            self.region_numbers
                .get(usize::from(region))
                .copied()
                .unwrap_or(region),
        )
    }

    /// A generation's switch, commit or rollback at a boundary of the scheduler: the batches
    /// compute with `numerics` from the next on. When they differ from the scheduler's, the
    /// machine's declarations are replaced (`Input::Replace`), which renames every key it states
    /// so that no block computed under the earlier numerics is mapped again: the answer whose
    /// placements a pause held back is withdrawn whole first (none of its steps launched), and
    /// so are the rows set aside from earlier answers; every running request is preempted by the
    /// replacement, and each is resumed at once, while its group has room for its record
    /// ([`Scheduler::readmit`]), and computes its record again; one without room waits to be
    /// admitted again by a decision, as a request preempted for room does. A refused replacement
    /// would leave blocks of other numerics mappable, so it fails the scheduler.
    fn renumber(&mut self, numerics: Numerics) {
        if self.numerics == numerics {
            return;
        }
        self.numerics = numerics;
        // The open answer leaves whole: some of its reservations may have been placed before the
        // pause and given to the machine, others after it and held back, and shorting the latter
        // alone would leave the former all placed and launch them under the old numerics. The
        // machine keeps the cells only a withdrawn reservation it saw unplaced reserved until the
        // pool's answer, so the placements held back are given to it after the withdrawal: the
        // pool holds their blocks, which it then releases. Rows set aside from an earlier answer
        // (`Input::Defer`) hold their reservations while no answer is open, and the replacement
        // takes only a machine with none reserved, so they leave by the same withdrawal.
        let placed = std::mem::take(&mut self.deferred_places);
        if self.serving.deciding() || !self.serving.aside().is_empty() {
            self.take(Input::Withdraw);
        }
        for grow in placed {
            self.take(grow.placed());
        }
        self.perform();

        let waiting: HashSet<u64> = self.serving.preempted().into_iter().collect();
        let refused = self.serving.refusals();
        self.take(Input::Replace {
            decls: None,
            snapshots: None,
        });
        if self.serving.refusals() > refused {
            return self.fail(Error::InvalidRequest(
                "the serving machine refused to replace its declarations at a change of the \
                 numerics its keys cover"
                    .into(),
            ));
        }
        self.perform();
        // The requests the replacement preempted ran a moment ago: they continue in slot order.
        let replaced: Vec<RequestId> = self
            .serving
            .preempted()
            .into_iter()
            .filter(|request| !waiting.contains(request))
            .map(RequestId)
            .collect();
        self.preempted.extend(replaced.iter().copied());
        self.readmit(replaced);
    }

    /// `Demote`: every published block the host tier does not hold yet (one the write policy
    /// has not offered) is stored there, and the reply, the blocks stored, waits until those
    /// stores ended. A deployment without a host tier demotes nothing.
    fn demote(&mut self, reply: Sender<u32>) {
        if self.hosted.is_empty() && self.switch_hosted.is_empty() {
            let _ = reply.send(0);
            return;
        }
        if let Some((earlier, _, demoted)) = self.demoting.take() {
            let _ = earlier.send(demoted);
        }
        let issued = self.store_unoffered();
        self.demoting = Some((reply, issued, 0));
        self.reply_to_demote();
    }

    /// Reclaims queued superseded decode checkpoints (`pending_superseded_reclaims`) via batched
    /// `Input::Reclaim` -> `Request::Evict` once [`SUPERSEDED_RECLAIM_BATCH`] accumulate (or
    /// immediately when `force` is true before `InspectTail` / `DemoteUnheld` / `Drain`).
    /// Skips any block reused by another request (`!is_superseded`) or still actively held.
    pub(in crate::scheduler) fn flush_superseded_reclaims(&mut self, force: bool) {
        if self.pending_superseded_reclaims.is_empty()
            || (!force && self.pending_superseded_reclaims.len() < SUPERSEDED_RECLAIM_BATCH)
        {
            return;
        }
        let blocks = std::mem::take(&mut self.pending_superseded_reclaims);
        let mut reclaimed = false;
        for block in blocks {
            if !self.blocks.is_superseded(block) {
                continue;
            }
            let Some(key) = self.blocks.key_of(block) else {
                continue;
            };
            if (0..self.groups.len()).all(|group| self.effective_holder_count(group, &key) == 0) {
                self.take(Input::Reclaim { block });
                reclaimed = true;
            }
        }
        if reclaimed {
            self.perform();
            self.flush_evicts();
        }
    }

    /// Processes up to [`FORGET_WAVE_BLOCKS`] queued unlisted blocks from `pending_forgets`.
    pub(in crate::scheduler) fn advance_pending_forgets(&mut self) {
        self.drain_pending_forgets(FORGET_WAVE_BLOCKS);
    }

    /// Processes all remaining queued unlisted blocks in `pending_forgets` before a
    /// synchronization boundary (`admit` with waiting arrivals, `InspectTail`, `DemoteUnheld`, or
    /// `respond_to_drain`).
    pub(in crate::scheduler) fn flush_pending_forgets_all(&mut self) {
        let len = self.pending_forgets.len();
        if len > 0 {
            self.drain_pending_forgets(len);
        }
    }

    fn drain_pending_forgets(&mut self, limit: usize) {
        let mut processed = 0usize;
        while processed < limit {
            let Some((block, is_tiered)) = self.pending_forgets.pop_front() else {
                break;
            };
            if self.blocks.key_of(block).is_none() {
                self.vanished.remove(&block);
                continue;
            }
            self.vanished.insert(block);
            if is_tiered {
                self.take(Input::Demote { block });
            } else {
                self.take(Input::Reclaim { block });
            }
            processed += 1;
        }
        if processed > 0 {
            self.perform();
        }
    }

    fn queued_store_count(&self) -> usize {
        self.pending_stores.values().map(VecDeque::len).sum()
    }

    /// Whether an active `DemoteUnheld` has queued work ready to run without exceeding the
    /// bounded `pending_stores` backpressure window.
    fn demote_unheld_ready(&self) -> bool {
        let Some(demote) = self.demoting_unheld.as_ref() else {
            return false;
        };
        !demote.reclaims.is_empty()
            || (!demote.demotes.is_empty() && self.queued_store_count() < DEMOTE_UNHELD_WAVE_BLOCKS)
    }

    /// `DemoteUnheld`: reclaims superseded decode checkpoints and sub-block tails in `unheld_keys`
    /// directly via `Input::Reclaim`, and offloads remaining **unheld** published full blocks
    /// (`holder_count == 0`) of classes in `hosted ∪ switch_hosted` to the host tier via
    /// `Input::Demote`, streaming in bounded [`DEMOTE_UNHELD_WAVE_BLOCKS`] waves and replying with
    /// [`DemotedUnheld`] once all queued actions and host stores finish.
    fn demote_unheld(
        &mut self,
        _region: u8,
        unheld_keys: &[storage::Key],
        reply: Sender<DemotedUnheld>,
    ) {
        if unheld_keys.is_empty() {
            let _ = reply.send(DemotedUnheld::default());
            return;
        }
        if let Some(earlier) = self.demoting_unheld.take() {
            let _ = earlier.reply.send(DemotedUnheld {
                blocks: earlier.blocks,
                bytes: earlier.bytes,
                by_class: earlier.by_class,
            });
        }
        let unheld_set: HashSet<storage::Key> = unheld_keys.iter().copied().collect();
        let mut reclaims = VecDeque::new();
        let mut demotes = VecDeque::new();
        let mut pending = HashSet::new();
        let mut seen = HashSet::new();
        let contexts = self.serving.contexts();
        for group in 0..self.groups.len() {
            for (digest, shared) in contexts.shared_blocks(group) {
                let Some(block) = shared.id else {
                    continue;
                };
                let Some(&class) = self.contexts.get(shared.ctx) else {
                    continue;
                };
                let key = storage::Key(digest.0);
                if !unheld_set.contains(&key)
                    || self.effective_holder_count(group, &key) != 0
                    || !seen.insert(key)
                {
                    continue;
                }
                if self.blocks.is_superseded(block) || self.blocks.is_tail(block) {
                    reclaims.push_back(block);
                    continue;
                }
                if !self.hosted.contains(&class) && !self.switch_hosted.contains(&class) {
                    continue;
                }
                if self.storing.contains_key(&key) {
                    pending.insert(key);
                } else {
                    demotes.push_back((block, key));
                }
            }
        }
        self.demoting_unheld = Some(DemoteUnheld {
            reply,
            reclaims,
            demotes,
            pending,
            blocks: 0,
            bytes: 0,
            by_class: Vec::new(),
        });
        self.advance_demote_unheld();
    }

    /// Advances an active [`DemoteUnheld`] by at most [`DEMOTE_UNHELD_WAVE_BLOCKS`] actions while
    /// keeping queued host-tier stores bounded by [`DEMOTE_UNHELD_WAVE_BLOCKS`], then checks
    /// completion via [`Scheduler::reply_to_demote`].
    pub(in crate::scheduler) fn advance_demote_unheld(&mut self) {
        if self.demoting_unheld.is_none() {
            return;
        }
        let store_budget = DEMOTE_UNHELD_WAVE_BLOCKS.saturating_sub(self.queued_store_count());
        let mut wave_reclaims = Vec::new();
        let mut wave_demotes = Vec::new();
        if let Some(demote) = self.demoting_unheld.as_mut() {
            while wave_reclaims.len() < DEMOTE_UNHELD_WAVE_BLOCKS {
                let Some(block) = demote.reclaims.pop_front() else {
                    break;
                };
                wave_reclaims.push(block);
            }
            let remaining = DEMOTE_UNHELD_WAVE_BLOCKS
                .saturating_sub(wave_reclaims.len())
                .min(store_budget);
            while wave_demotes.len() < remaining {
                let Some(item) = demote.demotes.pop_front() else {
                    break;
                };
                wave_demotes.push(item);
            }
        }
        if !wave_reclaims.is_empty() || !wave_demotes.is_empty() {
            let mut already_storing = Vec::new();
            let mut issued = HashSet::new();
            for block in wave_reclaims {
                if self.blocks.key_of(block).is_some() {
                    self.take(Input::Reclaim { block });
                }
            }
            for (block, key) in wave_demotes {
                if self.blocks.key_of(block).is_none() {
                    continue;
                }
                if self.storing.contains_key(&key) {
                    already_storing.push(key);
                    continue;
                }
                if (0..self.groups.len()).any(|group| self.effective_holder_count(group, &key) != 0)
                {
                    continue;
                }
                self.offered.insert(key);
                self.take(Input::Demote { block });
            }
            self.perform_into(Some(&mut issued));
            if let Some(demote) = self.demoting_unheld.as_mut() {
                demote.pending.extend(issued);
                demote.pending.extend(already_storing);
            }
            self.flush_stores();
            self.flush_evicts();
        }
        self.reply_to_demote();
    }

    /// Stores to the host tier every published block the write policy has not offered it; the
    /// keys of the stores this issued (a block of a class without a host tier issues none).
    fn store_unoffered(&mut self) -> HashSet<storage::Key> {
        let unoffered: Vec<(usize, storage::Key)> = self
            .blocks
            .published_keys()
            .into_iter()
            .filter(|(_, key)| !self.offered.contains(key))
            .collect();
        let mut issued = HashSet::new();
        for (block, key) in unoffered {
            self.offered.insert(key);
            self.take(Input::Store { block });
        }
        self.perform_into(Some(&mut issued));
        self.flush_stores();
        issued
    }

    /// The host-tier stores that keep every published block's KV: those [`Self::store_unoffered`]
    /// issues now, and those of published blocks already under way.
    fn store_published(&mut self) -> HashSet<storage::Key> {
        let mut keys = self.store_unoffered();
        keys.extend(
            self.blocks
                .published_keys()
                .into_iter()
                .map(|(_, key)| key)
                .filter(|key| self.storing.contains_key(key)),
        );
        keys
    }

    /// `Flush`: every block the scheduler published that no request holds is reclaimed (the
    /// machine grants each no request of its group holds) and evicted.
    fn flush(&mut self) {
        let ids = self.blocks.published();
        for block in ids {
            self.take(Input::Reclaim { block });
        }
        self.perform();
        self.flush_evicts();
    }

    /// `Resize`: the region's arena takes `units` of its part bytes; the reply is the units it
    /// reached, at its `Resized`. A promotion resizes the scheduler's arenas: its queue pair first
    /// takes the lease of the arena's ledger (`Lease`, which changes nothing when it holds it), so
    /// that the resize is the lessee's and its steps place the arena's pages from now on, as a
    /// standby's, a target's or, at a rollback, the previous epoch's engine does.
    fn resize(&mut self, region: u8, units: u32, reply: Sender<u32>) {
        let arena = u32::from(region);
        let part = self.part_bytes.get(&arena).copied().unwrap_or(0);
        let bytes = u64::from(units).saturating_mul(part);
        // When growing a tracked segmented device KV arena, ranks have already mapped up to
        // `bytes` before `Message::Resize` is sent (`ask_resizes` / `expand_arena`).
        if let Some(limit) = self.mapped_limit.get_mut(&arena)
            && bytes > *limit
        {
            *limit = bytes;
            self.allocator.set_mapped_limit(arena, bytes);
        }
        // The arena's ledger is leased to one queue pair at a time: a promotion takes the lease
        // of the arenas its scheduler's contexts take pages from; a region no ledger holds (the
        // slot rows) has none to take.
        if self.context_arenas().contains(&arena) {
            self.pair.submit(runtime::Request::Lease { arena });
        }
        self.submit_resize(arena, bytes, Owed::Reply(reply, bytes));
    }

    /// Active session count sharing `arena` (`Message::RegionSessions`), defaulting to `1`
    /// (unshared) when not yet reported.
    pub(super) fn region_sessions(&self, arena: u32) -> u32 {
        self.region_sessions.get(&arena).copied().unwrap_or(1)
    }

    /// Whether any segmented device KV arena of `class` currently holds active `BufferPool` bytes
    /// exceeding what this engine's ranks actually map (`mapped_limit`).
    pub(super) fn class_exceeds_mapped(&self, class: u8) -> bool {
        for worker in &self.groups {
            for &region in worker.regions(class) {
                if let Some(&num) = self.region_numbers.get(usize::from(region)) {
                    let arena = u32::from(num);
                    if self
                        .mapped_limit
                        .get(&arena)
                        .is_some_and(|&limit| self.allocator.bytes(arena) > limit)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Submits `Resize { arena, bytes }` to the pool, its `Resized` owed to `owed`.
    fn submit_resize(&mut self, arena: u32, bytes: u64, owed: Owed) {
        self.pair.submit(runtime::Request::Resize { arena, bytes });
        self.resizing.push(PendingResize {
            arena,
            bytes,
            retries: 0,
            owed,
        });
        self.expand_take(ExpandInput::SetResizing {
            arena,
            resizing: true,
        });
    }

    /// Whether a `Resize` of `arena` is still unanswered.
    fn resizing(&self, arena: u32) -> bool {
        self.resizing.iter().any(|entry| entry.arena == arena)
    }

    /// Handles `Completion::Refused { cause }` for an in-flight `Request::Resize { arena, bytes }`.
    ///
    /// On transient `Cause::Class` (e.g., another epoch briefly took the shared region's ledger
    /// lease between our `Request::Lease` and `Request::Resize`), re-acquires the lease and
    /// retries up to [`MAX_RESIZE_LEASE_RETRIES`] times. Otherwise (non-`Class` refusal, invalid
    /// arena, cancelled drain/bound, or retries exhausted), pops the pending resize, clears
    /// `DualExpandPolicy` resizing/in-flight state, and settles the waiter with the arena's
    /// current units so callers such as `OpenAdmissionJob` never hang on `replied.recv()`.
    pub(super) fn resize_refused(&mut self, arena: u32, bytes: u64, cause: runtime::Cause) {
        let Some(position) = self.resizing.iter().position(|entry| entry.arena == arena) else {
            tracing::warn!(
                arena,
                bytes,
                ?cause,
                "the buffer pool refused an untracked Resize request"
            );
            return;
        };
        let mut pending = self.resizing.remove(position);
        let retry_relevant = match &pending.owed {
            Owed::Reply(..) => true,
            Owed::Drain { .. } => self.draining.as_ref().is_some_and(|drain| drain.shrink),
            Owed::Bound { .. } => self.bounds.iter().any(|bound| bound.arena == arena),
        };
        if cause == runtime::Cause::Class
            && retry_relevant
            && self.context_arenas().contains(&arena)
            && pending.retries < MAX_RESIZE_LEASE_RETRIES
        {
            pending.retries += 1;
            tracing::warn!(
                arena,
                bytes,
                retries = pending.retries,
                ?cause,
                "the buffer pool refused a Resize after a lost lease; re-acquiring lease and \
                 retrying"
            );
            self.pair.submit(runtime::Request::Lease { arena });
            self.pair.submit(runtime::Request::Resize {
                arena,
                bytes: pending.bytes,
            });
            self.resizing.push(pending);
            self.expand_take(ExpandInput::SetResizing {
                arena,
                resizing: true,
            });
            return;
        }

        tracing::warn!(
            arena,
            bytes,
            retries = pending.retries,
            ?cause,
            "the buffer pool refused a Resize request; settling waiter with current arena units"
        );
        let cur_bytes = self.allocator.bytes(arena);
        let part = self.part_bytes.get(&arena).copied().unwrap_or(0).max(1);
        let cur_units = u32::try_from(cur_bytes / part).unwrap_or(u32::MAX);
        let still_resizing = self.resizing(arena);
        let was_expanding = self.expand.is_expanding(arena);
        self.expand_take(ExpandInput::SetResizing {
            arena,
            resizing: still_resizing,
        });
        self.expand_take(ExpandInput::CancelInFlight { arena });
        if was_expanding && !self.expand.is_expanding(arena) {
            self.wake_short_imports();
        }
        match pending.owed {
            Owed::Reply(reply, _) => {
                let _ = reply.send(cur_units);
            }
            Owed::Drain { .. } => {
                if let Some(drain) = self.draining.as_mut().filter(|drain| drain.shrink) {
                    if let Some(pos) = drain.giving.iter().position(|known| *known == arena) {
                        drain.giving.remove(pos);
                    } else if let Some(pending_shrink) = drain.shrinking.as_mut()
                        && pending_shrink.contains(&arena)
                    {
                        if !drain.retry_shrink.contains(&arena) {
                            drain.retry_shrink.push(arena);
                        }
                        drain.retry_shrink_at = Some(self.clock.now() + DRAIN_TICK);
                    }
                    self.give_back();
                    self.respond_to_drain();
                }
            }
            Owed::Bound { .. } => {
                self.bound_resized(arena, cur_bytes);
            }
        }
    }

    /// The `Resized` of the first unanswered `Resize` of `arena`, which takes `bytes`: a
    /// `Message::Resize`'s reply is the units they hold; a shrinking drain's resize is reported as
    /// `Output::Shrunk` with those units, so the engine withdraws the segments past them as the
    /// drain gives memory back. `given` is the bytes the allocator was given before the answer.
    /// Every `Resized` states the arena's bytes to its bound, which it may have reached.
    fn resized(&mut self, arena: u32, bytes: u64, given: u64) {
        let part = self.part_bytes.get(&arena).copied().unwrap_or(0).max(1);
        let units = u32::try_from(bytes / part).unwrap_or(u32::MAX);
        let given_units = u32::try_from(given / part).unwrap_or(u32::MAX);
        let owed = self
            .resizing
            .iter()
            .position(|entry| entry.arena == arena)
            .map(|position| self.resizing.remove(position).owed);
        let still_resizing = self.resizing(arena);
        let was_expanding = self.expand.is_expanding(arena);
        self.expand_take(ExpandInput::SetResizing {
            arena,
            resizing: still_resizing,
        });
        self.expand_take(ExpandInput::Resized {
            arena,
            units,
            given_units,
        });
        if bytes > given {
            let gained = bytes - given;
            if let Some(shortage) = self.rw_shortage_bytes.get_mut(&arena) {
                *shortage = shortage.saturating_sub(gained);
                if *shortage == 0 {
                    self.rw_shortage_bytes.remove(&arena);
                }
            }
        }
        if bytes > given || (was_expanding && !self.expand.is_expanding(arena)) {
            self.wake_short_imports();
        }
        match owed {
            Some(Owed::Reply(reply, asked)) => {
                let _ = reply.send(units);
                // A shrink may have evicted cached blocks past `asked` via `evict_past` without
                // sending `Completion::Evicted`: sync the catalogue so stale keys do not linger in
                // `self.blocks` / `self.aside` / `self.kept`.
                if asked < given
                    && self.context_arenas().contains(&arena)
                    && self.has_cached_evictables()
                {
                    self.relist_shrunk();
                }
                // A shrink the pool took short, because a page its ledger holds reaches past the
                // bytes asked for, leaves the allocator the room it was given: this engine's
                // requests keep growing within it, and their pages past the asked bytes leave as
                // they end. Room past both was never this engine's to place in: a target that
                // shares the region grew it into segments only the target's ranks map, and a
                // rollback's promotion asks for no more than this engine's own. The allocator is
                // held below those units, and the region shrinks off them once their pages are
                // gone.
                let mapped = self.mapped_limit.get(&arena).copied().unwrap_or(u64::MAX);
                let kept = asked.max(given).min(mapped);
                if bytes > kept && self.context_arenas().contains(&arena) {
                    self.hold_shrink(arena, kept);
                    return;
                }
                if asked < given
                    && bytes <= asked
                    && let Some(limit) = self.mapped_limit.get_mut(&arena)
                    && bytes < *limit
                {
                    *limit = bytes;
                    self.allocator.set_mapped_limit(arena, bytes);
                }
            }
            Some(Owed::Drain { asked }) => {
                // A drain that ended before its resize was answered (a `Resume`) reports none.
                if let Some(drain) = self.draining.as_mut().filter(|drain| drain.shrink) {
                    // The pool answers an arena's resizes in the order they were taken: a
                    // give-back submitted before the final shrink is answered first.
                    if let Some(position) = drain.giving.iter().position(|known| *known == arena) {
                        drain.giving.remove(position);
                    } else if let Some(pending) = drain.shrinking.as_mut()
                        && let Some(position) = pending.iter().position(|known| *known == arena)
                    {
                        if bytes == 0 {
                            pending.remove(position);
                            drain.retry_shrink.retain(|&known| known != arena);
                            if drain.retry_shrink.is_empty() {
                                drain.retry_shrink_at = None;
                            }
                        } else {
                            if !drain.retry_shrink.contains(&arena) {
                                drain.retry_shrink.push(arena);
                            }
                            drain.retry_shrink_at = Some(self.clock.now() + DRAIN_TICK);
                        }
                    }
                    if let Ok(region) = u8::try_from(arena) {
                        self.emit(Output::Shrunk(region, units));
                    }
                    self.give_back();
                    self.respond_to_drain();
                    // A shrinking drain resize runs `BufferPool::evict_past(arena, asked)` on the
                    // server without emitting `Completion::Evicted`. While the drain remains
                    // active, sync the catalogue so already-evicted keys are purged from
                    // `self.blocks` / `self.pending_evicts` / `self.kept` / `self.aside`.
                    if asked < given && self.draining.is_some() && self.has_cached_evictables() {
                        self.relist_shrunk();
                    }
                }
            }
            // The shrink evicted the cached blocks past the bound that only the cache held,
            // which the machine still knows: a `List` has it forget them.
            Some(Owed::Bound { evicts: true }) => self.relist_shrunk(),
            Some(Owed::Bound { evicts: false }) | None => {}
        }
        self.bound_resized(arena, bytes);
    }

    /// Stops the scheduler on a fault it cannot recover from: `Output::Failed` tells the engine,
    /// then every request whose terminal was not sent leaves as `Migratable { Loss }`, which the
    /// daemon resubmits to the engine that serves next. The buffer pool detaches the epoch's owners
    /// when its session closes. Called once.
    pub(super) fn fail(&mut self, error: Error) {
        if self.stopped {
            return;
        }
        self.stopped = true;
        self.precopy = None;
        self.abort_prefix_seeding();
        self.flush_outbox();
        self.emit(Output::Failed(error));
        let lost: Vec<RequestId> = self
            .cache
            .iter()
            .filter(|(_, entry)| !entry.ended && !entry.warm_up)
            .map(|(id, _)| *id)
            .collect();
        let behind = std::mem::take(&mut self.behind_warm_up)
            .into_iter()
            .map(|(input, ..)| input.request_id());
        for id in lost.into_iter().chain(behind) {
            let _ = self.output.send(Output::Events(vec![(
                id,
                types::migratable(MigrationCause::Loss),
            )]));
        }
        // A migration whose commits had not completed leaves too: nothing completes them any
        // more, and its request continues from what the buffer pool holds.
        for (id, (_, event)) in self.migrations.drain() {
            let _ = self.output.send(Output::Events(vec![(id, event)]));
        }
        self.cache.clear();
        self.owner_to_request.clear();
        self.waiting.clear();
    }

    /// `Shutdown`: every request ends, aborted, and the scheduler stops.
    fn shutdown(&mut self) {
        self.precopy = None;
        self.abort_prefix_seeding();
        self.abort_all();
        self.stopped = true;
    }

    /// No sender of the inbox is left: the engine has gone. Every request ends, aborted.
    fn abandon(&mut self) {
        self.shutdown();
    }

    /// Ends every request the scheduler holds, aborted, and writes what their ends ask of the
    /// pool as far as it takes it.
    fn abort_all(&mut self) {
        let ids: Vec<RequestId> = self.cache.keys().copied().collect();
        for id in ids {
            self.cancel(id, FinishReason::Aborted);
        }
        // A request behind a warm-up request was never held here: it ends, aborted, computed
        // nothing.
        for (input, ..) in std::mem::take(&mut self.behind_warm_up) {
            let id = input.request_id();
            let (prompt_tokens, completion_tokens) = match &input {
                proto::request::Request::Generation(request) => (
                    request.prompt_token_ids.len(),
                    request.generated_token_ids.len(),
                ),
                proto::request::Request::Media(_) => (0, 0),
            };
            let event = Event::Finished {
                reason: FinishReason::Aborted,
                stop_reason: None,
                prompt_tokens,
                completion_tokens,
            };
            let _ = self.output.send(Output::Events(vec![(id, event)]));
        }
        self.pair.flush(self.executor.as_ref());
        let _ = self.pair.post();
    }

    /// Sends the events a batch's output produced together.
    fn flush_outbox(&mut self) {
        if let Some(events) = self.outbox.take()
            && !events.is_empty()
        {
            let _ = self.output.send(Output::Events(events));
        }
    }

    /// Sends an output other than a request's event, after the events produced so far.
    pub(super) fn emit(&mut self, output: Output) {
        if let Some(events) = self.outbox.as_mut().filter(|events| !events.is_empty()) {
            let events = std::mem::take(events);
            let _ = self.output.send(Output::Events(events));
        }
        let _ = self.output.send(output);
    }

    /// Gives `input` to the serving machine, its cost accounted.
    pub(super) fn take(&mut self, input: Input) {
        let operation = match &input {
            Input::Arrived(_) => cost::Operation::Arrive,
            Input::Cancelled { .. } => cost::Operation::Cancel,
            Input::Tick { .. } => cost::Operation::Tick,
            Input::Reclaim { .. } | Input::ForgetTier { .. } => cost::Operation::Reclaim,
            Input::Nexted(_) => cost::Operation::Answer,
            Input::Grown(_)
            | Input::Defer { .. }
            | Input::DeferShortage { .. }
            | Input::WakeShortage { .. } => cost::Operation::Grown,
            Input::Finished(_) => cost::Operation::Finish,
            Input::Learned(_) | Input::Listed(_) | Input::Catalogued(_) => cost::Operation::Learn,
            Input::Preempt { .. } => cost::Operation::Preempt,
            Input::Resume { .. } => cost::Operation::Resume,
            Input::Drain { .. }
            | Input::LendReturned { .. }
            | Input::Uncordon
            | Input::Withdraw
            | Input::Invalidate => cost::Operation::Drain,
            Input::MoveGroup { .. } => cost::Operation::Move,
            Input::Migrated(_) => cost::Operation::Migrated,
            Input::Replace { .. } => cost::Operation::Replace,
            Input::Lost(_) => cost::Operation::Lost,
            Input::Store { .. } | Input::Demote { .. } | Input::Stored(_) => cost::Operation::Store,
            Input::Prefetch { .. } | Input::Loaded(_) => cost::Operation::Load,
            Input::Lend { .. } | Input::Lent(_) => cost::Operation::Lend,
            Input::Imported(_) | Input::ImportSubmitted { .. } => cost::Operation::Import,
        };
        let started = Instant::now();
        self.serving
            .take_budgeted(input, SERVING_MAINTENANCE_BUDGET);
        self.ledger.add(operation, 1, started);
    }

    /// Advances queued `Serving` bounded maintenance (`Learned`/`Listed`/`Catalogued`/
    /// `ForgetTier`/`Migrated`) by one step budget after live batch dispatch.
    fn advance_serving_pending(&mut self) {
        if !self.serving.has_pending() {
            return;
        }
        let _ = self.serving.step_pending(SERVING_MAINTENANCE_BUDGET);
        self.perform();
    }

    /// Drains all queued `Serving` bounded maintenance work synchronously before a control-plane
    /// barrier (`learn_catalogue`, `InspectTail`, `DemoteUnheld`, `Drain`, `Flush`, prefix seed).
    pub(super) fn flush_serving_pending(&mut self) {
        while self.serving.has_pending() {
            let _ = self.serving.step_pending(usize::MAX);
            self.perform();
        }
    }

    /// The number of `function` in the function table, interned the first time it is named.
    pub(super) fn function_number(&mut self, function: &str) -> u32 {
        let index = match self.functions.iter().position(|known| known == function) {
            Some(index) => index,
            None => {
                self.functions.push(function.to_owned());
                self.functions.len() - 1
            }
        };
        u32::try_from(index).unwrap_or(u32::MAX)
    }

    /// Sends the event of a request the scheduler holds no entry of (a refused arrival) to the
    /// daemon, with the events of the batch output being applied, if any.
    pub(super) fn send_unheld(&mut self, id: RequestId, event: Event) {
        match &mut self.outbox {
            Some(events) => events.push((id, event)),
            // An engine that no longer listens has stopped this scheduler's epoch.
            None => {
                let _ = self.output.send(Output::Events(vec![(id, event)]));
            }
        }
    }

    /// Sends a request's event to the daemon, one event of its consumer's credit: with the rest
    /// of the batch output's events while an output is applied, and at once otherwise. The events
    /// of a warm-up request are dropped.
    pub(super) fn send_event(&mut self, id: RequestId, event: Event) {
        self.send_events(id, vec![event]);
    }

    /// Sends `events` of request `id` together, one unit the engine writes to the daemon as one
    /// frame (a step's tokens, with the terminal that follows them), each event one of its
    /// consumer's credit: with the rest of the batch output's events while an output is applied,
    /// and at once otherwise. The events of a warm-up request are dropped.
    pub(super) fn send_events(&mut self, id: RequestId, events: Vec<Event>) {
        if events.is_empty() {
            return;
        }
        if let Some(entry) = self.cache.get_mut(&id) {
            if entry.warm_up {
                return;
            }
            let count = u32::try_from(events.len()).unwrap_or(u32::MAX);
            entry.credit = entry.credit.saturating_sub(count);
        }
        match &mut self.outbox {
            Some(outbox) => outbox.extend(events.into_iter().map(|event| (id, event))),
            // An engine that no longer listens has stopped this scheduler's epoch.
            None => {
                let events = events.into_iter().map(|event| (id, event)).collect();
                let _ = self.output.send(Output::Events(events));
            }
        }
    }

    /// The worker group `id`.
    pub(super) fn group(&self, id: GroupId) -> Option<&WorkerGroup> {
        self.groups.iter().find(|group| group.id() == id)
    }

    /// The index in `groups` of the group the session numbers `id`.
    pub(super) fn group_index(&self, id: GroupId) -> Option<usize> {
        self.groups.iter().position(|group| group.id() == id)
    }
}

#[cfg(test)]
mod drain_tests {
    use std::borrow::Cow;
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use proto::config::DeviceKind;
    use proto::request::MigrationCause;
    use storage::runtime::{
        self, Class, Completion, Context, Group, GroupId, Location, Medium, Open, Opened, Page,
        Region, Registers, Request, RequestId, Segments,
    };
    use storage::{Key, QueuePair};

    use super::*;
    use crate::batch::capacity::CapturedShapes;
    use crate::batch::{BatchExtent, BatchOutput, Generations, Shape, StepMode, TimingCounters};
    use crate::scheduler::types::tests::{built_in, capacity, tuned};

    const PAGE: u64 = 4096;

    /// Minimal synchronous executor recording batches and mapped completions for CPU scheduler
    /// unit tests without spawning worker threads or opening any GPU device.
    #[derive(Default)]
    struct RecordingExecutor {
        submitted: Arc<Mutex<Vec<ScheduleOutput>>>,
        mapped: Arc<Mutex<Vec<Completion>>>,
        stamped: Arc<Mutex<Vec<Request>>>,
    }

    impl Executor for RecordingExecutor {
        fn submit(&self, batch: ScheduleOutput) {
            self.submitted.lock().unwrap().push(batch);
        }

        fn map(
            &self,
            _group: GroupId,
            _slot: u32,
            _id: RequestId,
            _request: Option<Request>,
            completion: Completion,
        ) {
            self.mapped.lock().unwrap().push(completion);
        }

        fn stamp(&self, _group: GroupId, requests: Vec<Request>) {
            self.stamped.lock().unwrap().extend(requests);
        }
    }

    type SharedBatches = Arc<Mutex<Vec<ScheduleOutput>>>;
    type SharedCompletions = Arc<Mutex<Vec<Completion>>>;

    fn make_scheduler() -> (Scheduler, QueuePair, SharedBatches, SharedCompletions) {
        let mut pool = QueuePair::create(1 << 20, 1).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).unwrap() {}

        let group_id = GroupId(0);
        let layout = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 2,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots 1".to_owned(),
                    tier: Medium::Device,
                    space: "slots 1".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(Context::Appended { positions: 16 }),
                    pages: vec![(PAGE, 64)],
                },
                Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: None,
                    pages: Vec::new(),
                },
            ],
            trajectory: 1,
            groups: vec![Group {
                id: group_id,
                memory: "memory".to_owned(),
                slots: 16,
                regions: vec![vec![0], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![group_id]],
        };
        let opened = Opened {
            regions: vec![(0, 2), (1, 4)],
            segments: vec![Segments::default(), Segments::default()],
            limits: vec![4, 4],
            registers: vec![Registers { completed: vec![0] }],
            session: 1,
            version: Some(runtime::VERSIONS.newest()),
            transports: Vec::new(),
        };

        let mut cap = capacity();
        cap.functions.insert("prefill".to_owned(), 16);
        cap.buckets = CapturedShapes::from(vec![Shape {
            function: Cow::Borrowed("prefill"),
            mode: StepMode::default(),
            rows: 16,
            tokens: 64,
            extent: BatchExtent::None,
        }]);
        let group_cfg = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            DeviceKind::Cpu,
            1,
            1,
            2,
            BTreeMap::new(),
        )
        .remove(0);

        let executor = RecordingExecutor::default();
        let submitted = Arc::clone(&executor.submitted);
        let mapped = Arc::clone(&executor.mapped);
        let (out_tx, _out_rx) = crossbeam_channel::unbounded();
        let scheduler = Scheduler::new(
            SchedulerConfig::default(),
            GenerationLimits::default(),
            &layout,
            &opened,
            0,
            engine,
            vec![(group_cfg, cap)],
            built_in(),
            Box::new(executor),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuned(),
        )
        .expect("scheduler builds on CPU");
        (scheduler, pool, submitted, mapped)
    }

    fn drain_requests(pool: &mut QueuePair) -> Vec<(RequestId, Request)> {
        let mut out = Vec::new();
        let mut record = Vec::new();
        while pool.next_request(&mut record).unwrap() {
            out.push(Request::decode(&record).unwrap());
        }
        out
    }

    fn push_completion(pool: &mut QueuePair, id: RequestId, completion: Completion) {
        let mut record = Vec::new();
        completion.encode(id, &mut record);
        assert!(pool.complete(&record).unwrap());
    }

    /// Drives the initial startup catalogue `Request::List` so `catalogue_known` is set and the
    /// queue pair has zero outstanding ring reservation before a test begins.
    fn finish_initial_listing(
        sched: &mut Scheduler,
        pool: &mut QueuePair,
        keys: Vec<(Key, u8, u16, u8, u64, u64)>,
    ) {
        sched.step();
        let reqs = drain_requests(pool);
        if let Some(list_id) = reqs
            .iter()
            .find_map(|(id, req)| matches!(req, Request::List).then_some(*id))
        {
            push_completion(pool, list_id, Completion::Listing { keys });
            sched.step();
            let _ = drain_requests(pool);
        } else if !keys.is_empty() {
            sched.apply(Message::Relist);
            sched.step();
            let reqs = drain_requests(pool);
            let list_id = reqs
                .iter()
                .find_map(|(id, req)| matches!(req, Request::List).then_some(*id))
                .expect("Relist submits Request::List");
            push_completion(pool, list_id, Completion::Listing { keys });
            sched.step();
            let _ = drain_requests(pool);
        }
    }

    /// Regression for W-1 Part (b): when a shrinking drain's `Resize(0)` returns `bytes > 0`
    /// while `self.aside` holds keys:
    ///   1. The shrinking `Owed::Drain` resize emits `Request::List` (`relist_shrunk`);
    ///   2. Even while `self.aside` remains non-empty, `retry_drain_shrink` neither re-submits
    ///      `self.aside` in a tight `Request::Evict` spin loop nor spins `Resize(0)` in the same
    ///      step;
    ///   3. Once `DRAIN_TICK` elapses, `self.aside` does not starve the retried `Resize(0)`;
    ///   4. When the catalogue confirms the key was evicted by `evict_past`, `forget_shrunk`
    ///      purges stale `self.aside` keys and `Resize(0) -> 0` completes the drain cleanly.
    #[test]
    fn draining_shrink_syncs_catalogue_and_never_spins_aside_or_starves_resize_zero() {
        let (mut sched, mut pool, _, _) = make_scheduler();
        let clock = Clock::driven();
        sched.set_clock(clock.clone());
        let cached_key = Key([0x42; 32]);

        // Seed the scheduler with one cached block via the initial catalogue listing.
        finish_initial_listing(&mut sched, &mut pool, vec![(cached_key, 0, 16, 0, 1, 0)]);

        // Begin a shrinking drain (`shrink = true, lend = false`).
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Drain(
            MigrationCause::Drain,
            Some(Instant::now()),
            true,
            false,
            reply_tx,
        ));

        // Answer every `Evict` with `keys: []` (pool keeps `cached_key` while idle -> moves into
        // `self.aside`) and answer any `give_back` resize with `PAGE` (shrinks `2*PAGE -> PAGE`,
        // keeping `given == PAGE` so we cleanly reach the final `drain.shrinking` `Resize(0)`
        // pass with zero backlogged `Request::List`s).
        let mut final_resize_id = None;
        for _ in 0..12 {
            sched.step();
            let batch = drain_requests(&mut pool);
            for (id, req) in batch {
                match req {
                    Request::Evict { .. } => {
                        push_completion(&mut pool, id, Completion::Evicted { keys: Vec::new() });
                    }
                    Request::List => {
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Listing {
                                keys: vec![(cached_key, 0, 16, 0, 1, 0)],
                            },
                        );
                    }
                    Request::Resize { arena: 0, bytes: 0 } => {
                        if sched
                            .draining
                            .as_ref()
                            .is_some_and(|drain| drain.shrinking.is_some())
                        {
                            final_resize_id = Some(id);
                        } else {
                            // First `give_back` resize (`2*PAGE -> PAGE`) leaves 1 unit so the
                            // final `drain.shrinking` pass still asks `Resize(0)` with
                            // `asked (0) < given (PAGE)`.
                            push_completion(&mut pool, id, Completion::Resized { bytes: PAGE });
                        }
                    }
                    _ => {}
                }
            }
            if final_resize_id.is_some() {
                break;
            }
        }
        let final_resize_id =
            final_resize_id.expect("drain enters final Resize(0) even when key is in aside");
        assert!(
            !sched.aside.is_empty(),
            "cached_key must be parked in self.aside before short final Resize(0)"
        );

        // Answer the first final `Resize(0)` short (`bytes = PAGE`, with `asked = 0 < given = PAGE`):
        // (1) Shrinking `Owed::Drain` must submit `Request::List` (`relist_shrunk`), and must
        // neither spin `Request::Evict` nor immediately spin `Resize(0)` in the same step.
        push_completion(
            &mut pool,
            final_resize_id,
            Completion::Resized { bytes: PAGE },
        );
        sched.step();
        let after_short = drain_requests(&mut pool);
        let shrunk_list_id = after_short
            .iter()
            .find_map(|(id, req)| matches!(req, Request::List).then_some(*id))
            .expect("shrinking Owed::Drain must trigger relist_shrunk()");
        assert!(
            after_short
                .iter()
                .all(|(_, req)| !matches!(req, Request::Evict { .. })),
            "short final Resize must not spin Evict for aside keys: {after_short:?}"
        );
        assert!(
            after_short
                .iter()
                .all(|(_, req)| !matches!(req, Request::Resize { .. })),
            "short final Resize must respect DRAIN_TICK backoff instead of spinning same-step: {after_short:?}"
        );

        // Answer `Request::List` STILL holding `cached_key` so `self.aside` stays non-empty and
        // ring capacity opens up for subsequent requests; also drain any trailing `List`.
        push_completion(
            &mut pool,
            shrunk_list_id,
            Completion::Listing {
                keys: vec![(cached_key, 0, 16, 0, 1, 0)],
            },
        );
        assert!(!sched.aside.is_empty());

        // (2) Pump 3 tight steps before `DRAIN_TICK`: zero `Request::Evict` spam AND zero
        // premature `Request::Resize(0)` spin!
        for _ in 0..3 {
            sched.step();
            let burst = drain_requests(&mut pool);
            assert!(
                burst
                    .iter()
                    .all(|(_, req)| !matches!(req, Request::Evict { .. })),
                "aside keys must never spin Request::Evict during retry_drain_shrink: {burst:?}"
            );
            assert!(
                burst
                    .iter()
                    .all(|(_, req)| !matches!(req, Request::Resize { .. })),
                "retry_drain_shrink must respect DRAIN_TICK backoff before elapsing: {burst:?}"
            );
            for (id, req) in burst {
                if matches!(req, Request::List) {
                    push_completion(
                        &mut pool,
                        id,
                        Completion::Listing {
                            keys: vec![(cached_key, 0, 16, 0, 1, 0)],
                        },
                    );
                }
            }
        }

        // (3) Advance past `DRAIN_TICK` while `self.aside` is STILL non-empty: `retry_drain_shrink`
        // MUST emit `Resize(0)` without being starved by `self.aside` and without `Evict` spam.
        clock.advance(DRAIN_TICK + Duration::from_millis(5));
        sched.step();
        let after_tick = drain_requests(&mut pool);
        assert!(
            after_tick
                .iter()
                .all(|(_, req)| !matches!(req, Request::Evict { .. })),
            "DRAIN_TICK retry must not re-submit aside keys: {after_tick:?}"
        );
        let retry_resize_id = after_tick
            .iter()
            .find_map(|(id, req)| match req {
                Request::Resize { arena: 0, bytes: 0 } => Some(*id),
                _ => None,
            })
            .expect("self.aside must not starve retried Resize(0) after DRAIN_TICK");

        // (4) Answer the retried `Resize(0)` short once more (`bytes = PAGE`) -> triggers
        // `relist_shrunk()`; answer THAT `Listing` empty (`evict_past` evicted `cached_key`) ->
        // `forget_shrunk` purges `self.aside` to empty!
        push_completion(
            &mut pool,
            retry_resize_id,
            Completion::Resized { bytes: PAGE },
        );
        sched.step();
        let second_list_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| matches!(req, Request::List).then_some(id))
            .expect("second shrinking Owed::Drain emits relist_shrunk()");
        push_completion(
            &mut pool,
            second_list_id,
            Completion::Listing { keys: Vec::new() },
        );
        sched.step();
        assert!(
            sched.aside.is_empty(),
            "forget_shrunk must purge stale evicted keys from self.aside"
        );

        // (5) Advance past `DRAIN_TICK`, answer final `Resize(0)` with `bytes == 0`, drain finishes.
        clock.advance(DRAIN_TICK + Duration::from_millis(5));
        sched.step();
        let final_zero_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| match req {
                Request::Resize { arena: 0, bytes: 0 } => Some(id),
                _ => None,
            })
            .expect("final retried Resize(0)");
        push_completion(&mut pool, final_zero_id, Completion::Resized { bytes: 0 });
        sched.step();
        assert_eq!(
            reply_rx.try_recv(),
            Ok(()),
            "drain must complete cleanly once Resize(0) returns 0"
        );
    }

    /// Regression for W-1 Part (b) move-carrier race: `respond_to_drain` must wait for any
    /// queued pool-initiated `Completion::Move` and its pending carrier batch to complete before
    /// issuing the final `Resize(0)`.
    #[test]
    fn drain_final_shrink_waits_for_queued_move_and_pending_carrier() {
        let (mut sched, mut pool, submitted, mapped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool, Vec::new());

        // Deliver an unsolicited `Completion::Move` and step once so the scheduler maps the move
        // onto group 0 and launches its empty carrier batch (`in_flight == 1`).
        push_completion(
            &mut pool,
            RequestId(0),
            Completion::Move {
                id: 7,
                page: Page {
                    arena: 0,
                    offset: PAGE,
                    bytes: PAGE,
                },
                to: Location::Page(Page {
                    arena: 0,
                    offset: 0,
                    bytes: PAGE,
                }),
                after: Vec::new(),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);
        assert_eq!(
            mapped.lock().unwrap().len(),
            1,
            "move was mapped to executor"
        );
        let carrier = submitted
            .lock()
            .unwrap()
            .pop()
            .expect("empty carrier batch submitted for mapped move");

        // Now begin a shrinking drain while the carrier batch is in flight (`in_flight == 1`).
        // Also queue a second `Completion::Move` that cannot start until the first carrier ends.
        push_completion(
            &mut pool,
            RequestId(0),
            Completion::Move {
                id: 8,
                page: Page {
                    arena: 0,
                    offset: 0,
                    bytes: PAGE,
                },
                to: Location::Page(Page {
                    arena: 0,
                    offset: PAGE,
                    bytes: PAGE,
                }),
                after: Vec::new(),
            },
        );
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Drain(
            MigrationCause::Drain,
            Some(Instant::now()),
            true,
            false,
            reply_tx,
        ));

        // While carrier #1 is in flight (and move #2 waits in `pair.moves`), drain must NOT enter
        // the final `shrinking` `Resize(0)` pass.
        sched.step();
        let while_busy = drain_requests(&mut pool);
        assert!(
            sched
                .draining
                .as_ref()
                .is_some_and(|drain| drain.shrinking.is_none()),
            "drain must not enter final shrinking pass while carrier/move is active: {while_busy:?}"
        );
        // Answer any `give_back` resize if emitted (none expected while `reach == PAGE`, or handle).
        for (id, req) in while_busy {
            if let Request::Resize { arena: 0, .. } = req {
                push_completion(&mut pool, id, Completion::Resized { bytes: 2 * PAGE });
            }
        }

        // Complete carrier #1: move #2 is now mapped and carrier #2 launches (`in_flight == 1`);
        // drain must STILL wait for carrier #2 before entering the final `shrinking` pass!
        sched.apply(Message::Output(
            carrier,
            Ok(BatchOutput {
                calls: Vec::new(),
                timing: TimingCounters::default(),
                forward_stats: None,
            }),
        ));
        sched.step();
        let between_carriers = drain_requests(&mut pool);
        for (id, req) in between_carriers {
            if let Request::Resize { arena: 0, .. } = req {
                push_completion(&mut pool, id, Completion::Resized { bytes: 2 * PAGE });
            }
        }
        assert!(
            sched
                .draining
                .as_ref()
                .is_some_and(|drain| drain.shrinking.is_none()),
            "drain must still wait for second queued move's carrier batch"
        );
        let carrier2 = submitted
            .lock()
            .unwrap()
            .pop()
            .expect("second move carrier submitted once first finished");

        // Complete carrier #2: zero batches/moves remain, so `respond_to_drain` enters final
        // `shrinking` and immediately submits `Request::Resize { arena: 0, bytes: 0 }`.
        sched.apply(Message::Output(
            carrier2,
            Ok(BatchOutput {
                calls: Vec::new(),
                timing: TimingCounters::default(),
                forward_stats: None,
            }),
        ));
        sched.step();
        let after_carrier2 = drain_requests(&mut pool);
        let resize_id = after_carrier2
            .iter()
            .find_map(|(id, req)| match req {
                Request::Resize { arena: 0, bytes: 0 } => Some(*id),
                _ => None,
            })
            .expect("completing final move carrier immediately triggers final Resize(0)");
        assert!(
            sched
                .draining
                .as_ref()
                .is_some_and(|drain| drain.shrinking.is_some())
        );

        push_completion(&mut pool, resize_id, Completion::Resized { bytes: 0 });
        sched.step();
        assert_eq!(reply_rx.try_recv(), Ok(()));
    }

    /// Builds a minimal CPU [`Scheduler`] with a dual-arena KV pair (`arena 0 = kv_rw`,
    /// `arena 1 = kv_ro`) and returns `(scheduler, pool_end, outputs)`.
    fn make_dual_scheduler(
        rw_units: u32,
        ro_units: u32,
    ) -> (Scheduler, QueuePair, Receiver<Output>) {
        let (sched, pool, out_rx, _) = make_dual_scheduler_stamped(rw_units, ro_units);
        (sched, pool, out_rx)
    }

    /// Variant of [`make_dual_scheduler`] that also returns the executor's stamped-request queue
    /// so tests can flush worker-stamped pool requests (`Commit`, `Release`, `Detach`).
    fn make_dual_scheduler_stamped(
        rw_units: u32,
        ro_units: u32,
    ) -> (
        Scheduler,
        QueuePair,
        Receiver<Output>,
        Arc<Mutex<Vec<Request>>>,
    ) {
        let mut pool = QueuePair::create(1 << 20, 1).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).unwrap() {}
        let group_id = GroupId(0);
        let layout = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv-rw".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: rw_units,
                    limit: 8192,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "kv-ro".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: ro_units,
                    limit: 8192,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots 1".to_owned(),
                    tier: Medium::Device,
                    space: "slots 1".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(Context::Appended { positions: 16 }),
                    pages: vec![(PAGE, 64)],
                },
                Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: None,
                    pages: Vec::new(),
                },
            ],
            trajectory: 1,
            groups: vec![Group {
                id: group_id,
                memory: "memory".to_owned(),
                slots: 16,
                regions: vec![vec![0, 1], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![group_id]],
        };
        let opened = Opened {
            regions: vec![(0, rw_units), (1, ro_units), (2, 4)],
            segments: vec![
                Segments::default(),
                Segments::default(),
                Segments::default(),
            ],
            limits: vec![8192, 8192, 4],
            registers: vec![Registers { completed: vec![0] }],
            session: 1,
            version: Some(runtime::VERSIONS.newest()),
            transports: Vec::new(),
        };

        let mut cap = capacity();
        cap.functions.insert("prefill".to_owned(), 16);
        cap.buckets = CapturedShapes::from(vec![Shape {
            function: Cow::Borrowed("prefill"),
            mode: StepMode::default(),
            rows: 16,
            tokens: 64,
            extent: BatchExtent::None,
        }]);
        let group_cfg = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            DeviceKind::Cpu,
            1,
            1,
            2,
            BTreeMap::new(),
        )
        .remove(0);

        let (out_tx, out_rx) = crossbeam_channel::unbounded();
        let executor = RecordingExecutor::default();
        let stamped = Arc::clone(&executor.stamped);
        let scheduler = Scheduler::new(
            SchedulerConfig::default(),
            GenerationLimits::default(),
            &layout,
            &opened,
            0,
            engine,
            vec![(group_cfg, cap)],
            built_in(),
            Box::new(executor),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuned(),
        )
        .expect("dual-arena scheduler builds on CPU");
        (scheduler, pool, out_rx, stamped)
    }

    fn flush_stamped(sched: &mut Scheduler, stamped: &Arc<Mutex<Vec<Request>>>) {
        let reqs: Vec<Request> = std::mem::take(&mut *stamped.lock().unwrap());
        if !reqs.is_empty() {
            sched.apply(Message::Submit(reqs));
            sched.step();
        }
    }

    /// Regression for `#716`: when `DualExpandPolicy` holds phantom `free_units` (e.g., from a
    /// peer-capped `kv_ro` extent) while `ro_sessions == 2`, `expand_arena`'s deferral path must
    /// settle via `PoolFree` + `CancelExpand` so:
    ///   1. Zero `Request::Lease` or `Request::Resize` is submitted to the buffer pool;
    ///   2. Phantom `free_units` is zeroed to match the buffer pool's reached extents;
    ///   3. `in_flight` clears and subsequent expansion requests are refused by `SharedSession`
    ///      instead of spinning `Output::ExpandArena`.
    #[test]
    fn cancel_expand_clears_phantom_free_units_and_stops_shared_session_spin_without_lease() {
        let (mut sched, mut pool, out_rx) = make_dual_scheduler(665, 6170);
        finish_initial_listing(&mut sched, &mut pool, Vec::new());

        // Seed phantom `pool_units = 7194` (359 units above `rw_mapped + ro_mapped = 6835`) while
        // `ro_sessions == 2`, reproducing the `#716` `from_free == true` bypass of `SharedSession`.
        sched.apply(Message::RegionSessions(0, 1));
        sched.apply(Message::RegionSessions(1, 2));
        sched.apply(Message::PoolCapacity(0, 7194));
        assert_eq!(sched.expand.free_units(0), 359);
        assert!(
            sched.request_arena_expansion(1, PAGE, false, 0),
            "phantom free_units triggers one ExpandArena before operations thread observes free=0"
        );
        assert!(matches!(
            out_rx.try_recv(),
            Ok(Output::ExpandArena {
                target: 1,
                donor: 0,
                ..
            })
        ));
        assert!(sched.expand.is_expanding(1));

        // Operations thread discovers `free_segs == 0 && ro_sessions == 2` and settles locally.
        sched.apply(Message::RegionSessions(0, 1));
        sched.apply(Message::RegionSessions(1, 2));
        sched.apply(Message::PoolFree(0, 0));
        sched.apply(Message::CancelExpand {
            target: 1,
            free_units: 0,
            donor_pinned: false,
        });
        sched.step();

        let emitted_reqs = drain_requests(&mut pool);
        assert!(
            emitted_reqs
                .iter()
                .all(|(_, req)| !matches!(req, Request::Lease { .. } | Request::Resize { .. })),
            "deferred expand settlement must never submit Request::Lease or Request::Resize: \
             {emitted_reqs:?}"
        );
        assert_eq!(
            sched.expand.pool_units(0),
            Some(665 + 6170),
            "phantom free_units must be collapsed to authoritative mapped_sum + 0"
        );
        assert_eq!(sched.expand.free_units(0), 0);
        assert!(!sched.expand.is_expanding(1));
        assert!(
            !sched.request_arena_expansion(1, PAGE, false, 0),
            "once phantom free_units == 0 and ro_sessions == 2, DualExpandPolicy must refuse via \
             SharedSession without spinning ExpandArena"
        );
        assert!(out_rx.try_recv().is_err());
    }

    /// Regression for `NoPinnedDonorSpin` on local `CancelExpand { donor_pinned: true }`: marks
    /// the donor pinned without issuing a no-op `Request::Lease`/`Request::Resize`, then unlocks
    /// cleanly once `DonorFreed` arrives.
    #[test]
    fn cancel_expand_with_donor_pinned_marks_donor_pinned_without_lease() {
        let (mut sched, mut pool, out_rx) = make_dual_scheduler(665, 6170);
        finish_initial_listing(&mut sched, &mut pool, Vec::new());

        assert_eq!(sched.expand.free_units(0), 0);
        assert!(sched.request_arena_expansion(0, PAGE, false, 0));
        assert!(matches!(
            out_rx.try_recv(),
            Ok(Output::ExpandArena {
                target: 0,
                donor: 1,
                ..
            })
        ));

        sched.apply(Message::CancelExpand {
            target: 0,
            free_units: 0,
            donor_pinned: true,
        });
        sched.step();

        let emitted_reqs = drain_requests(&mut pool);
        assert!(
            emitted_reqs
                .iter()
                .all(|(_, req)| !matches!(req, Request::Lease { .. } | Request::Resize { .. })),
            "pinned-donor local settlement must not submit Request::Lease or Request::Resize: \
             {emitted_reqs:?}"
        );
        assert!(!sched.expand.is_expanding(0));
        assert!(
            !sched.request_arena_expansion(0, PAGE, false, 0),
            "donor_pinned must suppress immediate re-expansion"
        );

        sched.expand_donor_freed(1);
        assert!(
            sched.request_arena_expansion(0, PAGE, false, 0),
            "DonorFreed on donor arena must unlock subsequent expansion"
        );
    }

    /// Regression for `#716`: when `Request::Resize` (e.g., during `Promote` -> `ask_resizes`)
    /// is refused with `Completion::Refused { cause: Cause::Class }` due to transient lease
    /// contention on a shared region, the scheduler must re-acquire the lease (`Request::Lease` +
    /// `Request::Resize`) and deliver `Owed::Reply` once the retry succeeds.
    #[test]
    fn resize_refused_with_cause_class_reacquires_lease_and_delivers_reply() {
        let (mut sched, mut pool, _, _) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool, Vec::new());

        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Resize(0, 3, reply_tx));
        sched.step();

        let first_batch = drain_requests(&mut pool);
        let lease_id = first_batch
            .iter()
            .find_map(|(id, req)| matches!(req, Request::Lease { arena: 0 }).then_some(*id))
            .expect("initial Message::Resize submits Request::Lease");
        let resize_id = first_batch
            .iter()
            .find_map(|(id, req)| {
                matches!(req, Request::Resize { arena: 0, bytes } if *bytes == 3 * PAGE)
                    .then_some(*id)
            })
            .expect("initial Message::Resize submits Request::Resize");

        // Simulate a peer epoch stealing the shared arena's lease between `Lease` and `Resize`.
        push_completion(&mut pool, lease_id, Completion::Done);
        push_completion(
            &mut pool,
            resize_id,
            Completion::Refused {
                cause: runtime::Cause::Class,
            },
        );
        sched.step();

        assert!(
            reply_rx.try_recv().is_err(),
            "first Cause::Class refusal retries rather than settling prematurely"
        );
        assert!(
            sched.resizing(0),
            "pending resize stays tracked while retry is in flight"
        );

        let retry_batch = drain_requests(&mut pool);
        let retry_lease = retry_batch
            .iter()
            .find_map(|(id, req)| matches!(req, Request::Lease { arena: 0 }).then_some(*id))
            .expect("Cause::Class refusal must re-submit Request::Lease");
        let retry_resize = retry_batch
            .iter()
            .find_map(|(id, req)| {
                matches!(req, Request::Resize { arena: 0, bytes } if *bytes == 3 * PAGE)
                    .then_some(*id)
            })
            .expect("Cause::Class refusal must re-submit Request::Resize");

        push_completion(&mut pool, retry_lease, Completion::Done);
        push_completion(
            &mut pool,
            retry_resize,
            Completion::Resized { bytes: 3 * PAGE },
        );
        sched.step();

        assert_eq!(
            reply_rx.try_recv(),
            Ok(3),
            "retried Resize must deliver the reached units to Owed::Reply"
        );
        assert!(!sched.resizing(0));
        assert_eq!(sched.allocator.bytes(0), 3 * PAGE);
    }

    /// Regression for `#716`: if `Request::Resize` is refused past `MAX_RESIZE_LEASE_RETRIES` or
    /// with a non-`Class` cause (such as `Cause::Size`), the scheduler must pop `self.resizing`
    /// and reply with current arena units so `OpenAdmissionJob` can never hang on `replied.recv()`.
    #[test]
    fn resize_refused_settles_reply_and_clears_resizing_when_retries_exhausted_or_non_class() {
        let (mut sched, mut pool, _, _) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool, Vec::new());

        // (a) Exhaust all `MAX_RESIZE_LEASE_RETRIES` retries on persistent `Cause::Class`.
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Resize(0, 3, reply_tx));
        sched.step();
        for attempt in 0..=MAX_RESIZE_LEASE_RETRIES {
            let batch = drain_requests(&mut pool);
            let lease_id = batch
                .iter()
                .find_map(|(id, req)| matches!(req, Request::Lease { arena: 0 }).then_some(*id))
                .expect("attempt submits Request::Lease");
            let resize_id = batch
                .iter()
                .find_map(|(id, req)| {
                    matches!(req, Request::Resize { arena: 0, bytes } if *bytes == 3 * PAGE)
                        .then_some(*id)
                })
                .expect("attempt submits Request::Resize");
            push_completion(&mut pool, lease_id, Completion::Done);
            push_completion(
                &mut pool,
                resize_id,
                Completion::Refused {
                    cause: runtime::Cause::Class,
                },
            );
            sched.step();
            if attempt < MAX_RESIZE_LEASE_RETRIES {
                assert!(reply_rx.try_recv().is_err());
                assert!(sched.resizing(0));
            }
        }
        assert!(
            drain_requests(&mut pool).is_empty(),
            "no further retry submitted once MAX_RESIZE_LEASE_RETRIES is exhausted"
        );
        assert!(!sched.resizing(0));
        assert_eq!(
            reply_rx.try_recv(),
            Ok(2),
            "exhausted retries must settle Owed::Reply with current arena units"
        );

        // (b) Non-`Class` refusal (`Cause::Size`) settles immediately without retrying.
        let (reply_tx2, reply_rx2) = crossbeam_channel::bounded(1);
        sched.apply(Message::Resize(0, 3, reply_tx2));
        sched.step();
        let batch = drain_requests(&mut pool);
        let lease_id = batch
            .iter()
            .find_map(|(id, req)| matches!(req, Request::Lease { arena: 0 }).then_some(*id))
            .expect("Resize submits Request::Lease");
        let resize_id = batch
            .iter()
            .find_map(|(id, req)| matches!(req, Request::Resize { arena: 0, .. }).then_some(*id))
            .expect("Resize submits Request::Resize");
        push_completion(&mut pool, lease_id, Completion::Done);
        push_completion(
            &mut pool,
            resize_id,
            Completion::Refused {
                cause: runtime::Cause::Size,
            },
        );
        sched.step();
        assert!(
            drain_requests(&mut pool).is_empty(),
            "non-Class refusal must not retry Lease+Resize"
        );
        assert!(!sched.resizing(0));
        assert_eq!(
            reply_rx2.try_recv(),
            Ok(2),
            "non-Class refusal must settle Owed::Reply immediately"
        );
    }

    /// Regression test for `#746` Stage 5 (Bug X-2): when a same-layout successor maps only a
    /// prefix of shared `kv_ro` (`opened.segments[kv_ro] == 2` while `opened.regions[kv_ro] == 4`),
    /// the scheduler must:
    /// 1. detect `class_exceeds_mapped(0) == true` immediately and cap allocator placement quota
    ///    at `2 * PAGE`,
    /// 2. install `hold_shrink(kv_ro, 2 * PAGE)` when `Promote`'s `Resize(kv_ro, 2)` stops short
    ///    at `4 * PAGE` (rather than `kept = asked.max(given) == 4 * PAGE`),
    /// 3. skip `Request::Take` in `adopt_in_place` so lent requests fall back to TransferServer
    ///    `Import` instead of adopting unmapped blocks past `2 * PAGE`, and
    /// 4. clear `class_exceeds_mapped(0)` once `kv_ro` shrinks down to `2 * PAGE`.
    #[test]
    fn partial_mapped_shared_kv_holds_shrink_and_skips_take_until_shrunk() {
        let mut pool = QueuePair::create(1 << 20, 1).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).unwrap() {}
        let group_id = GroupId(0);
        let layout = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 4,
            trial: false,
            regions: vec![
                Region {
                    name: "kv-rw".to_owned(),
                    tier: Medium::Device,
                    space: "kv-rw".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 2,
                    limit: 8,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "kv-ro".to_owned(),
                    tier: Medium::Device,
                    space: "kv-ro".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 2,
                    limit: 8,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 4,
                    limit: 5,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(runtime::Context::Appended { positions: 16 }),
                    pages: vec![(PAGE, 256)],
                },
                Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: None,
                    pages: Vec::new(),
                },
            ],
            trajectory: 1,
            groups: vec![runtime::Group {
                id: group_id,
                memory: "m".to_owned(),
                slots: 2,
                regions: vec![vec![0, 1], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![group_id]],
        };
        // Predecessor holds 4 segments (`4 * PAGE`) in shared `kv_ro`, while `sync_mapped_tables`
        // trimmed this successor's `opened.segments[1]` to the 2 segments its ranks mapped.
        let opened = Opened {
            version: Some(runtime::VERSIONS.newest()),
            session: 4,
            regions: vec![(0, 2), (1, 4), (2, 4)],
            segments: vec![
                Vec::new(),
                vec![
                    (
                        storage::Segment {
                            epoch: 1,
                            ordinal: 0,
                        },
                        0,
                        1,
                    ),
                    (
                        storage::Segment {
                            epoch: 1,
                            ordinal: 1,
                        },
                        1,
                        1,
                    ),
                ],
                Vec::new(),
            ],
            limits: vec![8, 8, 5],
            registers: vec![Registers { completed: vec![0] }],
            transports: Vec::new(),
        };
        let mut cap = capacity();
        cap.functions.insert("prefill".to_owned(), 2);
        cap.buckets = CapturedShapes::from(vec![Shape {
            function: Cow::Borrowed("prefill"),
            mode: StepMode::default(),
            rows: 2,
            tokens: 64,
            extent: BatchExtent::None,
        }]);
        let (out_tx, _out_rx) = crossbeam_channel::unbounded();
        let config = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            proto::config::DeviceKind::Cpu,
            1,
            1,
            2,
            BTreeMap::new(),
        )
        .remove(0);
        let mut sched = Scheduler::new(
            SchedulerConfig::default(),
            GenerationLimits::default(),
            &layout,
            &opened,
            0,
            engine,
            vec![(config, cap)],
            built_in(),
            Box::new(RecordingExecutor::default()),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuned(),
        )
        .unwrap();
        let clock = Clock::driven();
        sched.set_clock(clock.clone());

        // Complete the initial startup catalogue `Request::List` so the queue pair has zero
        // outstanding ring reservation.
        finish_initial_listing(&mut sched, &mut pool, Vec::new());

        // 1. Immediately detects `allocator.bytes(1) == 4*PAGE > mapped_limit == 2*PAGE` and
        //    caps allocator placement quota at `2*PAGE`.
        assert!(sched.class_exceeds_mapped(0));
        assert_eq!(sched.allocator.bytes(1), 4 * PAGE);
        assert_eq!(sched.allocator.usage(1).1, 2 * PAGE);

        // 2. Promote sends `Resize(1, 2)` which stops short at `4*PAGE` because predecessor's
        //    lent owners still pin blocks in `[2..4)`: `hold_shrink(1, 2*PAGE)` MUST install!
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Resize(1, 2, reply_tx));
        sched.step();
        let batch = drain_requests(&mut pool);
        let lease_id = batch
            .iter()
            .find_map(|(id, req)| matches!(req, Request::Lease { arena: 1 }).then_some(*id))
            .expect("Resize submits Lease");
        let resize_id = batch
            .iter()
            .find_map(|(id, req)| matches!(req, Request::Resize { arena: 1, .. }).then_some(*id))
            .expect("Resize submits Resize");
        push_completion(&mut pool, lease_id, Completion::Done);
        push_completion(
            &mut pool,
            resize_id,
            Completion::Resized { bytes: 4 * PAGE },
        );
        sched.step();
        assert_eq!(reply_rx.try_recv(), Ok(4));
        assert!(
            sched.bounds.iter().any(|b| b.arena == 1),
            "short Promote shrink past mapped_limit must install hold_shrink(1, 2*PAGE)"
        );
        assert!(sched.class_exceeds_mapped(0));

        // 3. While `class_exceeds_mapped(0)` is true, admitting a lent request must submit ZERO
        //    `Request::Take` (falling back to TransferServer `Import` instead of adopting blocks
        //    that may lie past `mapped_limit`).
        let _ = drain_requests(&mut pool);
        let lent = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(7),
            trace: 0,
            prompt_token_ids: vec![1; 32],
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: None,
                session: 2,
                owner: 99,
                tokens: 32,
                stored: 0,
                root: None,
            }),
            extras: Default::default(),
        };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(lent)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched.step();
        let reqs = drain_requests(&mut pool);
        assert!(
            !reqs.iter().any(|(_, r)| matches!(r, Request::Take { .. })),
            "lent request must NOT submit Request::Take while kv_ro exceeds mapped_limit: {reqs:?}"
        );

        // 4. `retry_mapped_shrink` retries `Request::Resize(1, 2*PAGE)` once its 50 ms backoff
        //    elapses, and once the pool answers `Resized(2*PAGE)` both `bounds` and
        //    `class_exceeds_mapped(0)` clear cleanly.
        clock.advance(Duration::from_millis(60));
        sched.step();
        let retry_reqs = drain_requests(&mut pool);
        let retry_resize_id = retry_reqs
            .iter()
            .find_map(|(id, req)| {
                matches!(
                    req,
                    Request::Resize {
                        arena: 1,
                        bytes
                    } if *bytes == 2 * PAGE
                )
                .then_some(*id)
            })
            .expect("retry_mapped_shrink must re-submit Resize(1, 2*PAGE)");
        push_completion(
            &mut pool,
            retry_resize_id,
            Completion::Resized { bytes: 2 * PAGE },
        );
        sched.step();
        assert!(sched.bounds.is_empty());
        assert!(!sched.class_exceeds_mapped(0));
        assert!(sched.mapped_shrink_retry_at.is_none());
    }

    /// Behavioral test for the Minimal-Copy Dual-Arena Partition (`#897` Pillar 4A): when a
    /// same-layout continuation's pre-copy holder already populated private `kv_rw` suffix block
    /// `{2}`, admission still runs `Request::Take` for the missing shared `kv_ro` prefix `{0..2}`
    /// (and dirty tail `{3}`), unions both sets, and submits `Request::Import` ONLY for `{3}`.
    #[test]
    fn same_layout_continuation_unions_precopy_holder_and_in_place_take_before_import() {
        let (mut sched, mut pool, outputs) = make_dual_scheduler(8, 8);
        sched.transports.push(storage::runtime::TransportCode(1));
        sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
        finish_initial_listing(&mut sched, &mut pool, Vec::new());
        let _ = drain_requests(&mut pool);

        // 1. Run pre-copy: the pool lists ONLY the private `kv_rw` suffix block `{2}` of
        //    predecessor owner `(session=2, owner=99)` (skipping shared `kv_ro` blocks `{0..2}`).
        let (precopy_tx, precopy_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Precopy(precopy_tx));
        sched.step();
        let reqs = drain_requests(&mut pool);
        let owners_id = reqs
            .iter()
            .find_map(|(id, r)| matches!(r, Request::Owners).then_some(*id))
            .expect("Precopy submits Request::Owners");
        let suffix_runs = vec![(2u32, OwnerId(99), 0u8, 2u32, 1u32)];
        push_completion(
            &mut pool,
            owners_id,
            Completion::Owners {
                runs: suffix_runs.clone(),
            },
        );
        sched.step();

        // Answer holder `Attach` and pre-copy `Import` for block `{2}`.
        let reqs = drain_requests(&mut pool);
        let mut holder_owner = None;
        for (id, req) in reqs {
            match req {
                Request::Attach { owner, .. } => {
                    holder_owner = Some(owner);
                    push_completion(&mut pool, id, Completion::Done);
                }
                Request::Import { owner, tables, .. } => {
                    assert_eq!(tables, vec![(0, 2, 1)]);
                    holder_owner = Some(owner);
                    push_completion(
                        &mut pool,
                        id,
                        Completion::Imported {
                            pages: vec![Page {
                                arena: 0,
                                offset: 0,
                                bytes: PAGE,
                            }],
                        },
                    );
                }
                _ => {}
            }
        }
        let holder_owner = holder_owner.expect("precopy attached holder owner");
        sched.step();

        // Round 1 lists the same runs (converged, 0 missing) -> pre-copy completes.
        let reqs = drain_requests(&mut pool);
        let owners2 = reqs
            .iter()
            .find_map(|(id, r)| matches!(r, Request::Owners).then_some(*id))
            .expect("Precopy submits Round 1 Request::Owners");
        push_completion(&mut pool, owners2, Completion::Owners { runs: suffix_runs });
        sched.step();
        assert_eq!(precopy_rx.try_recv(), Ok(()));

        // 2. Admit the lent continuation covering 4 blocks (`64` prompt tokens, `56` lent tokens):
        //    whole blocks `{0..2}` live in shared `kv_ro`, whole block `{2}` is already in
        //    `holder_owner` from precopy, and partial block `{3}` (`56 % 16 = 8`) is the dirty tail.
        let lent = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(7),
            trace: 0,
            prompt_token_ids: vec![1; 4 * 16],
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: None,
                session: 2,
                owner: 99,
                tokens: 56,
                stored: 0,
                root: None,
            }),
            extras: Default::default(),
        };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(lent)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched.step();

        // Expect `Request::Take` ONLY for the missing whole-block run `(0, 0, 2)` (NOT `{2}`).
        let reqs = drain_requests(&mut pool);
        let takes: Vec<(RequestId, OwnerId, u8, u32, u32)> = reqs
            .iter()
            .filter_map(|(id, r)| match *r {
                Request::Take {
                    owner,
                    class,
                    at,
                    count,
                    ..
                } => Some((*id, owner, class, at, count)),
                _ => None,
            })
            .collect();
        assert_eq!(
            takes
                .iter()
                .map(|&(_, o, c, a, n)| (o, c, a, n))
                .collect::<Vec<_>>(),
            vec![(holder_owner, 0, 0, 2)],
            "Take must query only non-precopied whole blocks on the adopted holder owner; reqs={reqs:?} outputs={:?}",
            outputs.try_iter().collect::<Vec<_>>()
        );

        // Pool grants the 2 shared `kv_ro` blocks `{0..2}` in place.
        for (id, _, _, _, _) in takes {
            let blocks = (0..2)
                .map(|idx| {
                    vec![Page {
                        arena: 1,
                        offset: idx * PAGE,
                        bytes: PAGE,
                    }]
                })
                .collect();
            push_completion(&mut pool, id, Completion::Taken { blocks });
        }
        sched.step();

        // Final `Request::Import` must request ONLY the single dirty tail block `(0, 3, 1)`!
        let reqs = drain_requests(&mut pool);
        let imports: Vec<_> = reqs
            .into_iter()
            .filter_map(|(_, r)| match r {
                Request::Import { owner, tables, .. } => Some((owner, tables)),
                _ => None,
            })
            .collect();
        assert_eq!(
            imports,
            vec![(holder_owner, vec![(0, 3, 1)])],
            "Import must copy only the dirty tail after unioning precopy holder and in-place Take"
        );
    }

    /// Regression for cross-layout post-switch `prefix_seed` self-eviction (`#1015`/`#1016`):
    /// while a dual-arena immutable partner (`kv_ro`) maps zero bytes or carries outstanding
    /// `Message::Growing` post-switch growth with `free_pool == 0`, neither proactive
    /// `refill_immutable` nor reactive `relieve_immutable_publish` (triggered via `Upcall`) may
    /// evict seeded appended KV blocks or overwritten recurrent snapshots from `Serving`. Once
    /// `Message::Growing(ro, None)` clears growth with `bytes(ro) > 0`, steady-state LRU eviction
    /// in `kv_ro` resumes normally.
    #[test]
    fn dual_immutable_zero_or_growing_preserves_seeded_blocks_until_growth_completes() {
        // Use slab-granularity (`2 MiB`) units/pages so the built-in `slab` allocator models
        // real whole-slab room on `kv-rw` and `kv-ro`.
        const SEG: u64 = 2 << 20;
        let mut pool = QueuePair::create(1 << 20, 1).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).unwrap() {}
        let group_id = GroupId(0);
        let layout = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 3,
            trial: false,
            regions: vec![
                Region {
                    name: "kv-rw".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: SEG,
                    part_bytes: SEG,
                    reserved: 0,
                    units: 32,
                    limit: 8192,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "kv-ro".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: SEG,
                    part_bytes: SEG,
                    reserved: 0,
                    units: 0,
                    limit: 8192,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots 1".to_owned(),
                    tier: Medium::Device,
                    space: "slots 1".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(Context::Appended { positions: 16 }),
                    pages: vec![(SEG, 64)],
                },
                Class {
                    units: 1,
                    host: None,
                    tensors: [1; 32],
                    encoding: [1; 32],
                    context: Some(Context::Overwritten),
                    pages: vec![(SEG, 64)],
                },
                Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: None,
                    pages: Vec::new(),
                },
            ],
            trajectory: 2,
            groups: vec![Group {
                id: group_id,
                memory: "memory".to_owned(),
                slots: 16,
                regions: vec![vec![0, 1], vec![0, 1], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![group_id]],
        };
        let opened = Opened {
            regions: vec![(0, 32), (1, 0), (2, 4)],
            segments: vec![
                Segments::default(),
                Segments::default(),
                Segments::default(),
            ],
            limits: vec![8192, 8192, 4],
            registers: vec![Registers { completed: vec![0] }],
            session: 1,
            version: Some(runtime::VERSIONS.newest()),
            transports: Vec::new(),
        };

        let mut cap = capacity();
        cap.kv_cache = Some(proto::config::KvCacheConfig {
            block_size: std::num::NonZeroU32::new(16),
            host_tier: false,
            ..proto::config::KvCacheConfig::default()
        });
        cap.functions.insert("prefill".to_owned(), 16);
        cap.functions.insert("decode".to_owned(), 16);
        cap.buckets = CapturedShapes::from(vec![
            Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
            Shape::prefill(16, 64, StepMode::PREFILL_WRITE),
            Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
            Shape::decode(16, true),
            Shape::decode(16, false),
        ]);
        cap.cache_groups = vec![
            (crate::batch::cache::ContextPolicy::append(), 16),
            (crate::batch::cache::ContextPolicy::overwrite(), 16),
        ];
        cap.seeds = vec![Key([0x11; 32]), Key([0x22; 32])];

        let group_cfg = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            DeviceKind::Cpu,
            1,
            1,
            2,
            BTreeMap::new(),
        )
        .remove(0);
        let (out_tx, _out_rx) = crossbeam_channel::unbounded();
        let mut sched = Scheduler::new(
            SchedulerConfig {
                max_running_requests: 16,
                ..Default::default()
            },
            GenerationLimits::default(),
            &layout,
            &opened,
            0,
            engine,
            vec![(group_cfg, cap)],
            built_in(),
            Box::new(RecordingExecutor::default()),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuned(),
        )
        .expect("build dual-arena hybrid test scheduler");

        // Seed 2 appended KV blocks (class 0) + 1 overwritten GDN snapshot (class 1) into
        // `Serving`.
        let kv0 = Key([0xa1; 32]);
        let kv1 = Key([0xa2; 32]);
        let gdn_snap = Key([0xb1; 32]);
        finish_initial_listing(
            &mut sched,
            &mut pool,
            vec![
                (kv1, 0, 16, 0, 1, 0),
                (kv0, 0, 16, 0, 1, 0),
                (gdn_snap, 1, 16, 0, 1, 0),
            ],
        );
        assert_eq!(sched.serving.contexts().shared_blocks(0).len(), 3);

        // (1) Before `Message::Growing` is even registered, `kv_ro` maps zero bytes (`ro == 0`):
        //     admit a running request so `refill_group` has non-empty class demand and enters
        //     `refill_immutable`. Neither proactive `refill_immutable` nor reactive `Upcall`
        //     (`relieve_immutable_publish`) may evict the seeded blocks while `ro == 0`.
        let req = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(1),
            trace: 0,
            prompt_token_ids: vec![7; 32],
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 4,
            priority: 0,
            cache: proto::request::CachePolicy {
                read: false,
                write: false,
                ..Default::default()
            },
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(req)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched.step();
        assert_eq!(sched.allocator.bytes(1), 0);
        let evicts_at_zero: Vec<_> = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, r)| matches!(r, Request::Evict { .. }))
            .collect();
        assert!(
            evicts_at_zero.is_empty(),
            "ro == 0 must never trigger self-eviction of seeded prefix cache: {evicts_at_zero:?}"
        );
        assert_eq!(
            sched.serving.contexts().shared_blocks(0).len(),
            3,
            "all 3 seeded blocks (KV + GDN snapshot) must survive while ro == 0"
        );

        let ro_publish_demand = storage::runtime::Demand {
            owner: OwnerId(1),
            context: 0,
            position: 0,
            arena: 1,
            bytes: SEG,
            align: 64,
            optional: false,
            copy_of: None,
        };

        // Reactive `Upcall` with unplaced publish demand in `kv_ro == 0`: must not evict.
        push_completion(
            &mut pool,
            RequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: vec![ro_publish_demand],
                held: Some(Vec::new()),
            },
        );
        sched.step();
        let evicts_upcall_zero: Vec<_> = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, r)| matches!(r, Request::Evict { .. }))
            .collect();
        assert!(
            evicts_upcall_zero.is_empty(),
            "Upcall publish miss while ro == 0 must not evict seeded blocks: {evicts_upcall_zero:?}"
        );
        assert_eq!(sched.serving.contexts().shared_blocks(0).len(), 3);

        // (2) Partial post-switch growth arrives (`kv_ro` grows to 1 full segment, still below
        //     target with `Message::Growing(1, Some(16))` active): occupy that 1 segment and send
        //     an unplaced `Upcall` (reproducing `retry_unpublished` on first segment grant) ->
        //     neither `refill_immutable` nor `relieve_immutable_publish` may evict seeded blocks!
        sched.apply(Message::Growing(1, Some(16)));
        let (rx_tx, _rx_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Resize(1, 1, rx_tx));
        sched.step();
        for (id, r) in drain_requests(&mut pool) {
            if matches!(r, Request::Resize { arena: 1, .. }) {
                push_completion(&mut pool, id, Completion::Resized { bytes: SEG });
            }
        }
        sched.step();
        let _ = drain_requests(&mut pool);
        assert_eq!(sched.allocator.bytes(1), SEG);

        push_completion(
            &mut pool,
            RequestId(0),
            Completion::Upcall {
                question: 2,
                migrate: false,
                arena: Some(1),
                demands: vec![ro_publish_demand],
                held: Some(vec![Page {
                    arena: 1,
                    offset: 0,
                    bytes: SEG,
                }]),
            },
        );
        sched.step();
        assert_eq!(sched.allocator.usage(1), (SEG, SEG));
        let evicts_while_growing: Vec<_> = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, r)| matches!(r, Request::Evict { .. }))
            .collect();
        assert!(
            evicts_while_growing.is_empty(),
            "active Message::Growing on kv_ro must suppress self-eviction during retry_unpublished: {evicts_while_growing:?}"
        );
        assert_eq!(
            sched.serving.contexts().shared_blocks(0).len(),
            3,
            "all 3 seeded blocks (KV + GDN snapshot) must survive partial post-switch kv_ro growth"
        );

        // (3) Post-switch growth completes (`Message::Growing(1, None)`): steady-state LRU
        //     eviction in full `kv_ro` resumes normally on the next step.
        sched.apply(Message::Growing(1, None));
        sched.step();
        let steady_evicts: Vec<_> = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, r)| matches!(r, Request::Evict { .. }))
            .collect();
        assert!(
            !steady_evicts.is_empty(),
            "once growth completes and kv_ro is full, steady-state LRU eviction must resume"
        );
        assert!(
            sched.serving.contexts().shared_blocks(0).len() < 3,
            "steady-state eviction must reclaim at least one seeded block once growth completes"
        );
    }

    /// Regression for stale eviction retry cleanup (`#1015`/`#1016`): re-learning a previously
    /// kept/set-aside key via `Message::Relist` (`catalogued`) or re-committing it via
    /// `Completion::Committed` / `Completion::Duplicate` must clear it from `pending_evicts`,
    /// `kept`, `aside`, and `asked_idle`, preventing subsequent `Completion::Freed` from spamming
    /// `Request::Evict` for an actively cached block.
    #[test]
    fn relearning_or_committing_clears_stale_eviction_retries() {
        let (mut sched, mut pool, _, _) = make_scheduler();
        let key_relist = Key([0x51; 32]);
        let key_commit = Key([0x52; 32]);
        finish_initial_listing(&mut sched, &mut pool, Vec::new());

        // Populate every eviction retry container with both keys, simulating keys previously
        // reclaimed by `Serving` while `BufferPool` kept them due to live holders.
        for key in [key_relist, key_commit] {
            sched.pending_evicts.push(key);
            sched.kept.push(key);
            sched.aside.push(key);
            sched.asked_idle.insert(key);
        }

        // (1) `Message::Relist` -> `catalogued()` learns `key_relist`: must purge `key_relist`
        //     from all 4 eviction retry structures while leaving `key_commit` untouched.
        sched.apply(Message::Relist);
        sched.step();
        let list_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, r)| matches!(r, Request::List).then_some(id))
            .expect("Relist submits Request::List");
        push_completion(
            &mut pool,
            list_id,
            Completion::Listing {
                keys: vec![(key_relist, 0, 16, 0, 1, 0)],
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);
        assert!(!sched.pending_evicts.contains(&key_relist));
        assert!(!sched.kept.contains(&key_relist));
        assert!(!sched.aside.contains(&key_relist));
        assert!(!sched.asked_idle.contains(&key_relist));
        assert!(sched.aside.contains(&key_commit));

        // (2) `Completion::Duplicate` for `Request::Commit { key: key_commit }`: must purge
        //     `key_commit` from all 4 eviction retry structures as well.
        sched.pair.submit_unstamped_commit(Request::Commit {
            owner: OwnerId(9),
            class: 0,
            at: 0,
            key: key_commit,
            tokens: 16,
            after: Vec::new(),
        });
        sched.pair.flush(sched.executor.as_ref());
        sched.pair.post().expect("post commit");
        let commit_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, r)| matches!(r, Request::Commit { .. }).then_some(id))
            .expect("submitted Request::Commit");
        push_completion(&mut pool, commit_id, Completion::Duplicate);
        sched.step();
        let _ = drain_requests(&mut pool);
        assert!(!sched.pending_evicts.contains(&key_commit));
        assert!(!sched.kept.contains(&key_commit));
        assert!(!sched.aside.contains(&key_commit));
        assert!(!sched.asked_idle.contains(&key_commit));

        // (3) Subsequent `Completion::Freed` must submit ZERO `Request::Evict` for either key.
        push_completion(
            &mut pool,
            RequestId(0),
            Completion::Freed {
                pages: vec![Page {
                    arena: 0,
                    offset: 0,
                    bytes: PAGE,
                }],
            },
        );
        sched.step();
        let evicts: Vec<_> = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, r)| matches!(r, Request::Evict { .. }))
            .collect();
        assert!(
            evicts.is_empty(),
            "freed places must not re-evict keys cleared by catalogued/committed: {evicts:?}"
        );
    }

    /// Derives the exact published block keys (`at = 0, 1, 2`) for `prompt` on `make_dual_scheduler`
    /// by running one lent import whose `Take` returns empty so every whole block emits `Commit`.
    fn derive_dual_prefix_keys(prompt: &[u32], lent_tokens: u32) -> Vec<storage::Key> {
        let (mut sched, mut pool, _, stamped) = make_dual_scheduler_stamped(512, 512);
        sched.transports.push(storage::runtime::TransportCode(1));
        sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
        finish_initial_listing(&mut sched, &mut pool, Vec::new());
        let _ = drain_requests(&mut pool);

        let root = sched.lend_root_for_test(0);
        let lent = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(100),
            trace: 0,
            prompt_token_ids: prompt.to_vec(),
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: None,
                session: 2,
                owner: 50,
                tokens: lent_tokens,
                stored: 0,
                root: Some(root),
            }),
            extras: Default::default(),
        };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(lent)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        let mut commits: Vec<(u32, storage::Key)> = Vec::new();
        for _ in 0..8 {
            sched.step();
            flush_stamped(&mut sched, &stamped);
            let reqs = drain_requests(&mut pool);
            if reqs.is_empty() {
                break;
            }
            for (id, req) in reqs {
                match req {
                    Request::Attach { .. } => {
                        push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                    }
                    Request::Take { .. } => {
                        push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                    }
                    Request::Import { .. } => {
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Imported {
                                pages: vec![Page {
                                    arena: 0,
                                    offset: 0,
                                    bytes: PAGE,
                                }],
                            },
                        );
                    }
                    Request::Commit {
                        class: 0, at, key, ..
                    } => {
                        commits.push((at, key));
                        push_completion(&mut pool, id, Completion::Committed);
                    }
                    _ => {}
                }
            }
        }
        commits.sort_unstable_by_key(|(at, _)| *at);
        commits.into_iter().map(|(_, key)| key).collect()
    }

    /// Drives a same-layout lent continuation through `Attach`, in-place `Take` of all whole
    /// blocks (`0..take_blocks`), and tail `Import` on `sched`, returning its `OwnerId`.
    fn land_in_place_continuation(
        sched: &mut Scheduler,
        pool: &mut QueuePair,
        request_id: u64,
        prompt: &[u32],
        lent_tokens: u32,
        take_blocks: u64,
    ) -> OwnerId {
        let root = sched.lend_root_for_test(0);
        let lent = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(request_id),
            trace: 0,
            prompt_token_ids: prompt.to_vec(),
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: None,
                session: 2,
                owner: 99,
                tokens: lent_tokens,
                stored: 0,
                root: Some(root),
            }),
            extras: Default::default(),
        };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(lent)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        let mut attached_owner = None;
        let mut took = false;
        let mut imported = false;
        for _ in 0..8 {
            if imported {
                // Pause batch dispatch while landing `Completion::Imported` so the continuation
                // finishes `Publish` and remains idle (`steps.len() == 0`) with no uncompleted GPU
                // batch in flight.
                sched.paused = true;
            }
            sched.step();
            if imported {
                sched.paused = false;
                break;
            }
            let reqs = drain_requests(pool);
            for (id, req) in reqs {
                match req {
                    Request::Attach { owner, .. } => {
                        attached_owner = Some(owner);
                        push_completion(pool, id, Completion::Attached { slot: 0 });
                    }
                    Request::Take { count, .. } => {
                        assert_eq!(u64::from(count), take_blocks);
                        took = true;
                        let blocks = (0..take_blocks)
                            .map(|idx| {
                                vec![Page {
                                    arena: 1,
                                    offset: idx * PAGE,
                                    bytes: PAGE,
                                }]
                            })
                            .collect();
                        push_completion(pool, id, Completion::Taken { blocks });
                    }
                    Request::Import { .. } => {
                        imported = true;
                        push_completion(
                            pool,
                            id,
                            Completion::Imported {
                                pages: vec![Page {
                                    arena: 0,
                                    offset: 0,
                                    bytes: PAGE,
                                }],
                            },
                        );
                    }
                    _ => {}
                }
            }
        }
        assert!(took, "continuation must run in-place Request::Take");
        assert!(imported, "continuation must finish Import");
        attached_owner.expect("continuation attached owner")
    }

    /// Regression for Stage 2 (`same_layout_epoch`) steady-state eviction cascade:
    /// when `self.growth` is empty (`free_pool == 0`, `kv_ro` full) and a same-layout continuation
    /// takes already-catalogued shared prefix blocks via `Request::Take`, `core::contexts` keeps
    /// those duplicate cells as `Cell::Own` (`contexts.holder_count == 0`). `AdoptedHolders` must
    /// keep `effective_holder_count > 0` and exclude them from `effective_unheld_named_count` /
    /// `evict_in` until the continuation releases or finishes, preventing `block 0` from being
    /// forgotten from `Serving` while `BufferPool` keeps it (`refs >= 2`).
    #[test]
    fn steady_state_in_place_adopted_continuation_protects_shared_prefix_from_eviction_until_release()
     {
        let prompt = vec![1u32; 4 * 16];
        let prefix_keys = derive_dual_prefix_keys(&prompt, 56);
        assert_eq!(
            prefix_keys.len(),
            3,
            "56 lent tokens span 3 full 16-token blocks"
        );
        let cold_key = storage::Key([0xCC; 32]);

        let (mut sched, mut pool, _, stamped) = make_dual_scheduler_stamped(512, 512);
        sched.transports.push(storage::runtime::TransportCode(1));
        sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;

        // Seed catalogue in `BufferPool::list` order: shared prefix blocks `0..3` oldest (front of
        // LRU), unrelated cold block newest (back of LRU). With 512 free `kv_ro` units (one full
        // 2 MiB slab > step headroom), initial listing and continuation adoption retain all 4
        // blocks cleanly before we simulate steady-state full `kv_ro` occupancy.
        finish_initial_listing(
            &mut sched,
            &mut pool,
            vec![
                (prefix_keys[0], 0, 16, 1, 1, 0),
                (prefix_keys[1], 0, 16, 1, 1, 0),
                (prefix_keys[2], 0, 16, 1, 1, 0),
                (cold_key, 0, 16, 1, 1, 0),
            ],
        );
        let _ = drain_requests(&mut pool);
        assert_eq!(sched.effective_unheld_named_count(0, 0), 4);

        // Land the same-layout continuation via in-place `Take` (`blocks 0..3`) + tail `Import`.
        let _cont_owner = land_in_place_continuation(&mut sched, &mut pool, 7, &prompt, 56, 3);

        // Now fill all 512 pages of `kv_ro` (arena 1, 1 full 2 MiB slab) in steady state
        // (`self.growth` empty, `free_pool == 0`) so `refill_immutable` sees `ro_room == 0` and
        // invokes `evict_in`.
        let ro_pages: Vec<Page> = (0..512)
            .map(|idx| Page {
                arena: 1,
                offset: idx * PAGE,
                bytes: PAGE,
            })
            .collect();
        let _ = sched
            .allocator
            .answer((1, false), Some(1), &[], Some(ro_pages), |_| None)
            .expect("seed full kv_ro occupancy");
        assert!(sched.growth.is_empty());
        assert_eq!(sched.free_pool_bytes(0, 1), 0);

        // `core::contexts` kept duplicate `Cell::Own` (`holder_count == 0`), yet effective holder
        // counts and unheld counts accurately reflect the live in-place continuation.
        for key in &prefix_keys {
            assert_eq!(
                sched
                    .serving
                    .contexts()
                    .holder_count(0, &hlse_core::key::Key(key.0)),
                0,
                "core::contexts keeps already-catalogued taken block as Cell::Own"
            );
            assert_eq!(
                sched.effective_holder_count(0, key),
                1,
                "effective_holder_count must include active in-place adopted continuation"
            );
        }
        assert_eq!(sched.effective_unheld_named_count(0, 0), 1);
        assert!(sched.has_effective_unheld_named(0, 0));

        // First `refill()` under full `kv_ro` must evict ONLY `cold_key` and never touch prefix
        // blocks `0..3` even though `block 0` sat at the oldest head of the LRU queue.
        sched.refill();
        sched.flush_evicts();
        sched.pair.post().unwrap();
        let mut evicts_1 = Vec::new();
        for (id, req) in drain_requests(&mut pool) {
            if let Request::Evict { keys } = req {
                evicts_1.extend(keys.iter().copied());
                push_completion(&mut pool, id, Completion::Evicted { keys });
            }
        }
        assert_eq!(
            evicts_1,
            vec![cold_key],
            "refill must skip in-place held prefix blocks and evict only cold_key"
        );
        sched.paused = true;
        sched.step();
        sched.paused = false;
        // Mark `cold_key`'s returning reservation settled while `kv_ro` remains full so both the
        // next refill (while held) and the final refill (after release) see `returning == 0`.
        sched.reserve.arrived([(1, PAGE)]);
        assert_eq!(sched.effective_unheld_named_count(0, 0), 0);
        assert!(!sched.has_effective_unheld_named(0, 0));

        // Second `refill()` with zero genuinely unheld blocks must emit ZERO evictions.
        sched.refill();
        sched.flush_evicts();
        sched.pair.post().unwrap();
        let evicts_2: Vec<storage::Key> = drain_requests(&mut pool)
            .into_iter()
            .flat_map(|(_, req)| match req {
                Request::Evict { keys } => keys,
                _ => Vec::new(),
            })
            .collect();
        assert!(
            evicts_2.is_empty(),
            "refill must not evict in-place held shared prefix blocks when no cold blocks remain: {evicts_2:?}"
        );

        // A fresh arrival with the same prompt must immediately map and `Pin` all 3 shared prefix
        // blocks (48-token prefix cache hit, zero miss).
        let fresh = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(8),
            trace: 0,
            prompt_token_ids: prompt,
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(fresh)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched.admit();
        sched.paused = true;
        sched.step();
        let mut pinned_keys = Vec::new();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                Request::Attach { .. } => {
                    push_completion(&mut pool, id, Completion::Attached { slot: 1 });
                }
                Request::Pin {
                    class: 0,
                    at: 0,
                    keys,
                    ..
                } => {
                    let blocks = (0..keys.len() as u64)
                        .map(|idx| {
                            vec![Page {
                                arena: 1,
                                offset: idx * PAGE,
                                bytes: PAGE,
                            }]
                        })
                        .collect();
                    pinned_keys = keys;
                    push_completion(&mut pool, id, Completion::Pinned { blocks, host: 0 });
                }
                _ => {}
            }
        }
        sched.step();
        sched.paused = false;
        assert_eq!(
            pinned_keys, prefix_keys,
            "fresh arrival must still hit all 3 shared prefix blocks after steady-state refill"
        );
        // Overlapping `Contexts` (`Cell::Shared`, count 1) + `AdoptedHolders` (count 1) = 2, and
        // unheld count remains 0 without underflow.
        for key in &prefix_keys {
            assert_eq!(sched.effective_holder_count(0, key), 2);
        }
        assert_eq!(sched.effective_unheld_named_count(0, 0), 0);

        // Once the continuation ends (`Forget`), `adopted_holders` drains to empty while req 8
        // still holds `Cell::Shared` (`effective_holder_count == 1`).
        sched.take(Input::Cancelled { request: 7 });
        sched.perform();
        assert!(sched.adopted_holders.is_empty());
        for key in &prefix_keys {
            assert_eq!(sched.effective_holder_count(0, key), 1);
        }
        assert_eq!(sched.effective_unheld_named_count(0, 0), 0);

        // Once req 8 also ends, all 3 shared prefix blocks become cleanly unheld and evictable.
        sched.take(Input::Cancelled { request: 8 });
        sched.perform();
        sched.pair.flush(sched.executor.as_ref());
        let detaches: Vec<Request> = std::mem::take(&mut *stamped.lock().unwrap());
        if !detaches.is_empty() {
            sched.apply(Message::Submit(detaches));
        }
        sched.pair.post().unwrap();
        let _ = drain_requests(&mut pool);
        for key in &prefix_keys {
            assert_eq!(sched.effective_holder_count(0, key), 0);
        }
        assert_eq!(sched.effective_unheld_named_count(0, 0), 3);
        assert!(sched.has_effective_unheld_named(0, 0));

        // Once an unrelated request arrives under full `kv_ro`, `refill()` has active step demand
        // again and resumes normal LRU eviction of the now-unheld prefix blocks.
        let unrelated = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(9),
            trace: 0,
            prompt_token_ids: vec![9u32; 4 * 16],
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(unrelated)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched.refill();
        sched.flush_evicts();
        sched.pair.post().unwrap();
        let evicts_after_release: Vec<storage::Key> = drain_requests(&mut pool)
            .into_iter()
            .flat_map(|(_, req)| match req {
                Request::Evict { keys } => keys,
                _ => Vec::new(),
            })
            .collect();
        let evicted_set: HashSet<storage::Key> = evicts_after_release.into_iter().collect();
        let expected_set: HashSet<storage::Key> = prefix_keys.into_iter().collect();
        assert_eq!(
            evicted_set, expected_set,
            "shared prefix blocks must resume normal LRU eviction once all holders leave"
        );
    }

    /// Preempting a same-layout continuation (`Output::Release`) must symmetrically drop its
    /// `AdoptedHolders` entries so the released blocks immediately return to unheld capacity.
    #[test]
    fn preempting_in_place_adopted_continuation_releases_adopted_holders() {
        let prompt = vec![1u32; 4 * 16];
        let prefix_keys = derive_dual_prefix_keys(&prompt, 56);
        assert_eq!(prefix_keys.len(), 3);

        let (mut sched, mut pool, _) = make_dual_scheduler(512, 512);
        sched.transports.push(storage::runtime::TransportCode(1));
        sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;

        finish_initial_listing(
            &mut sched,
            &mut pool,
            prefix_keys
                .iter()
                .map(|&key| (key, 0, 16, 1, 1, 0))
                .collect(),
        );
        let _ = drain_requests(&mut pool);
        assert_eq!(sched.effective_unheld_named_count(0, 0), 3);

        let _cont_owner = land_in_place_continuation(&mut sched, &mut pool, 7, &prompt, 56, 3);
        for key in &prefix_keys {
            assert_eq!(
                sched
                    .serving
                    .contexts()
                    .holder_count(0, &hlse_core::key::Key(key.0)),
                0
            );
            assert_eq!(sched.effective_holder_count(0, key), 1);
        }
        assert_eq!(sched.effective_unheld_named_count(0, 0), 0);
        assert!(!sched.has_effective_unheld_named(0, 0));

        // Preempt the continuation: `Output::Release` must clear `adopted_shared` and return all
        // 3 blocks to zero effective holders.
        sched.take(Input::Preempt { request: 7 });
        sched.perform();
        assert!(
            sched.serving.preempted().contains(&7),
            "idle continuation must be preempted cleanly"
        );
        assert!(
            sched.adopted_holders.is_empty(),
            "preemption must clear all in-place adopted holder counts"
        );
        for key in &prefix_keys {
            assert_eq!(sched.effective_holder_count(0, key), 0);
        }
        assert_eq!(sched.effective_unheld_named_count(0, 0), 3);
        assert!(sched.has_effective_unheld_named(0, 0));
    }

    /// Behavioral test for same-layout shared `kv_ro` (`bytes > 0`, `RegionSessions >= 2`) during
    /// active `Message::Growing`: both proactive `refill_immutable` and reactive
    /// `relieve_immutable_publish` must recycle cold unheld blocks in place while preserving
    /// `AdoptedHolders`-protected shared prefixes, whereas unshared cross-layout `kv_ro`
    /// (`RegionSessions <= 1`) still suppresses eviction while `Message::Growing` is active.
    #[test]
    fn shared_kv_ro_recycles_cold_unheld_blocks_during_growing_while_preserving_adopted_prefix() {
        let prompt = vec![1u32; 4 * 16];
        let prefix_keys = derive_dual_prefix_keys(&prompt, 56);
        assert_eq!(prefix_keys.len(), 3);
        let cold_1 = Key([0xe1; 32]);
        let cold_2 = Key([0xe2; 32]);
        let unshared_seed = Key([0xe3; 32]);

        let (mut sched, mut pool, _) = make_dual_scheduler(512, 512);
        sched.transports.push(storage::runtime::TransportCode(1));
        sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;

        // Catalogue 3 shared prefix blocks + 2 cold unheld blocks in `kv_ro`.
        let mut initial_keys: Vec<(Key, u8, u16, u8, u64, u64)> = prefix_keys
            .iter()
            .map(|&key| (key, 0, 16, 1, 1, 0))
            .collect();
        initial_keys.push((cold_1, 0, 16, 1, 1, 0));
        initial_keys.push((cold_2, 0, 16, 1, 1, 0));
        finish_initial_listing(&mut sched, &mut pool, initial_keys);
        let _ = drain_requests(&mut pool);

        // Land an in-place continuation holding all 3 shared prefix blocks via `AdoptedHolders`.
        let _cont_owner = land_in_place_continuation(&mut sched, &mut pool, 7, &prompt, 56, 3);
        let _ = drain_requests(&mut pool);

        // Fill `kv_ro` (`arena 1`: 512 * PAGE = 1 full 2 MiB slab), zero free pool, and activate
        // `Message::Growing(1, Some(1024))` with `Message::RegionSessions(1, 2)` (same-layout S2
        // shared `kv_ro` waiting for predecessor retirement).
        // Fill `kv_ro` (`arena 1`: 512 * PAGE = 1 full 2 MiB slab), zero free pool, and activate
        // `Message::Growing(1, Some(1024))` while `kv_ro` is still unshared (`RegionSessions == 1`).
        sched.apply(Message::RegionSessions(0, 1));
        sched.apply(Message::RegionSessions(1, 1));
        sched.apply(Message::PoolCapacity(0, 1024));
        sched.apply(Message::Growing(1, Some(1024)));
        let ro_full_pages: Vec<Page> = (0..512u64)
            .map(|i| Page {
                arena: 1,
                offset: i * PAGE,
                bytes: PAGE,
            })
            .collect();
        let ro_publish_demand = storage::runtime::Demand {
            owner: OwnerId(99),
            context: 0,
            position: 0,
            arena: 1,
            bytes: PAGE,
            align: 256,
            optional: false,
            copy_of: None,
        };
        push_completion(
            &mut pool,
            RequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(ro_full_pages.clone()),
            },
        );
        sched.paused = true;
        sched.step();
        sched.paused = false;
        let evicts_while_unshared: Vec<_> = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, req)| matches!(req, Request::Evict { .. }))
            .collect();
        assert!(
            evicts_while_unshared.is_empty(),
            "unshared kv_ro (`sessions <= 1`) must not evict during Growing: {evicts_while_unshared:?}"
        );
        assert_eq!(sched.allocator.usage(1), (512 * PAGE, 512 * PAGE));
        assert_eq!(sched.free_pool_bytes(0, 1), 0);
        assert!(sched.growth.contains_key(&1));
        assert_eq!(sched.region_sessions(1), 1);

        // (1) Switch to shared `kv_ro` (`Message::RegionSessions(1, 2)`, same-layout S2 waiting
        //     for predecessor retirement): proactive `refill()` (`refill_immutable`) must recycle
        //     both cold unheld blocks immediately despite active `Message::Growing`, while keeping
        //     all 3 `AdoptedHolders`-protected shared prefix blocks intact.
        sched.apply(Message::RegionSessions(1, 2));
        assert_eq!(sched.region_sessions(1), 2);
        sched.refill();
        sched.flush_evicts();
        sched.pair.post().unwrap();
        let mut evicts_1 = Vec::new();
        for (id, req) in drain_requests(&mut pool) {
            if let Request::Evict { keys } = req {
                evicts_1.extend(keys.iter().copied());
                push_completion(&mut pool, id, Completion::Evicted { keys });
            }
        }
        assert_eq!(
            evicts_1.iter().copied().collect::<HashSet<_>>(),
            [cold_1, cold_2].into_iter().collect::<HashSet<_>>(),
            "shared kv_ro (`sessions >= 2`, `bytes > 0`) must recycle cold unheld blocks during Growing"
        );
        sched.paused = true;
        sched.step();
        sched.paused = false;
        for _ in 0..2 {
            sched.reserve.arrived([(1, PAGE)]);
        }
        for key in &prefix_keys {
            assert!(
                sched.blocks.id_of(key).is_some(),
                "AdoptedHolders prefix block must remain intact"
            );
        }

        // (2) Re-learn a cold unheld block while temporarily `RegionSessions == 1` (so `step()`
        //     does not pre-evict it), switch back to `RegionSessions(1, 2)`, and deliver an
        //     unplaced publish `Completion::Upcall` (`relieve_immutable_publish`): must recycle
        //     `cold_2` despite active `Message::Growing`, while preserving all 3 `AdoptedHolders`
        //     prefix blocks.
        sched.apply(Message::RegionSessions(1, 1));
        sched.apply(Message::Relist);
        sched.paused = true;
        sched.step();
        let list_id_shared = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| matches!(req, Request::List).then_some(id))
            .expect("Relist submits Request::List");
        let mut relist_shared: Vec<(Key, u8, u16, u8, u64, u64)> = prefix_keys
            .iter()
            .map(|&key| (key, 0, 16, 1, 1, 0))
            .collect();
        relist_shared.push((cold_2, 0, 16, 1, 1, 0));
        push_completion(
            &mut pool,
            list_id_shared,
            Completion::Listing {
                keys: relist_shared,
            },
        );
        sched.step();
        sched.paused = false;
        let _ = drain_requests(&mut pool);
        assert!(sched.blocks.id_of(&cold_2).is_some());

        sched.apply(Message::RegionSessions(1, 2));
        push_completion(
            &mut pool,
            RequestId(0),
            Completion::Upcall {
                question: 2,
                migrate: false,
                arena: Some(1),
                demands: vec![ro_publish_demand],
                held: Some(ro_full_pages.clone()),
            },
        );
        sched.paused = true;
        sched.step();
        sched.paused = false;
        let mut evicts_2 = Vec::new();
        for (id, req) in drain_requests(&mut pool) {
            if let Request::Evict { keys } = req {
                evicts_2.extend(keys.iter().copied());
                push_completion(&mut pool, id, Completion::Evicted { keys });
            }
        }
        assert_eq!(
            evicts_2,
            vec![cold_2],
            "reactive Upcall publish relief on shared kv_ro must recycle cold_2 during Growing"
        );
        sched.paused = true;
        sched.step();
        sched.paused = false;
        sched.reserve.arrived([(1, PAGE)]);
        for key in &prefix_keys {
            assert!(
                sched.blocks.id_of(key).is_some(),
                "AdoptedHolders prefix block must remain intact after reactive publish relief"
            );
        }

        // (3) Unshared cross-layout `kv_ro` (`RegionSessions(1, 1)`) with `Message::Growing`
        //     active must STILL suppress both proactive and reactive eviction to protect seeded
        //     prefix blocks while post-switch growth is in progress.
        sched.apply(Message::RegionSessions(1, 1));
        sched.apply(Message::Relist);
        sched.paused = true;
        sched.step();
        let list_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| matches!(req, Request::List).then_some(id))
            .expect("Relist submits Request::List");
        let mut relist_keys: Vec<(Key, u8, u16, u8, u64, u64)> = prefix_keys
            .iter()
            .map(|&key| (key, 0, 16, 1, 1, 0))
            .collect();
        relist_keys.push((unshared_seed, 0, 16, 1, 1, 0));
        push_completion(
            &mut pool,
            list_id,
            Completion::Listing { keys: relist_keys },
        );
        sched.step();
        sched.paused = false;
        let _ = drain_requests(&mut pool);
        assert!(sched.blocks.id_of(&unshared_seed).is_some());

        sched.refill();
        sched.flush_evicts();
        sched.pair.post().unwrap();
        let evicts_unshared_refill: Vec<_> = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, req)| matches!(req, Request::Evict { .. }))
            .collect();
        assert!(
            evicts_unshared_refill.is_empty(),
            "unshared kv_ro (`sessions <= 1`) must preserve seeded blocks during Growing: {evicts_unshared_refill:?}"
        );

        push_completion(
            &mut pool,
            RequestId(0),
            Completion::Upcall {
                question: 3,
                migrate: false,
                arena: Some(1),
                demands: vec![ro_publish_demand],
                held: Some(ro_full_pages),
            },
        );
        sched.paused = true;
        sched.step();
        sched.paused = false;
        let evicts_unshared_upcall: Vec<_> = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, req)| matches!(req, Request::Evict { .. }))
            .collect();
        assert!(
            evicts_unshared_upcall.is_empty(),
            "unshared kv_ro Upcall must preserve seeded blocks during Growing: {evicts_unshared_upcall:?}"
        );
        assert!(sched.blocks.id_of(&unshared_seed).is_some());
    }

    /// Behavioral test for event-driven tail-evacuation pacing during a large shrinking
    /// `Message::Bound`: `refill_immutable` must cap per-wave eviction/demotion below the bound to
    /// the bounded sliding window rather than dumping all unheld blocks into `pending_stores` in
    /// one step, and must advance to the next window once the active wave settles.
    #[test]
    fn shrinking_bound_caps_tail_evacuation_refill_to_sliding_window() {
        let (mut sched, mut pool, _) = make_dual_scheduler(512, 2048);
        sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;

        // Tune `copy_budget = 32 * PAGE` -> `bound_tail_evac_window(PAGE, horizon=2)` = `4` pages.
        let mut custom_tuning = (*sched.tuning.load_full()).clone();
        custom_tuning.copy_budget = 32 * PAGE;
        sched.tuning.store(Arc::new(custom_tuning));
        sched.budget.copy_budget = 32 * PAGE;

        // Catalogue 20 unheld cold blocks in `kv_ro`.
        let cold_keys: Vec<Key> = (1..=20u8).map(|i| Key([i; 32])).collect();
        finish_initial_listing(
            &mut sched,
            &mut pool,
            cold_keys.iter().map(|&k| (k, 0, 16, 1, 1, 0)).collect(),
        );
        let _ = drain_requests(&mut pool);

        // Attach temporary switch-time host tier for class 0 so `evict_in` routes via `Demote`.
        let (host_tx, host_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![0], None, host_tx));
        sched.paused = true;
        sched.step();
        sched.paused = false;
        assert_eq!(host_rx.try_recv(), Ok(()));

        // Add one running request so `immutable_class_rooms` has active demand (1 block/step).
        let req = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(1),
            trace: 0,
            prompt_token_ids: vec![7; 32],
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: proto::request::CachePolicy {
                read: false,
                write: false,
                ..Default::default()
            },
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(req)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched.admit();

        // Populate `kv_ro` (`arena 1`, 2048 pages): fill all 512 pages below `bound = 512 * PAGE`
        // AND place 100 movable live tail pages past `512 * PAGE`.
        let mut held_pages: Vec<Page> = (0..512u64)
            .map(|i| Page {
                arena: 1,
                offset: i * PAGE,
                bytes: PAGE,
            })
            .collect();
        for i in 0..100u64 {
            held_pages.push(Page {
                arena: 1,
                offset: (512 + i) * PAGE,
                bytes: PAGE,
            });
        }
        push_completion(
            &mut pool,
            RequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(held_pages),
            },
        );
        sched.paused = true;
        sched.step();
        sched.paused = false;
        let _ = drain_requests(&mut pool);
        assert_eq!(
            sched
                .allocator
                .tail_pages_past_bound(1, 512 * PAGE)
                .get(&PAGE)
                .copied(),
            Some(100)
        );

        // Start a non-yielding shrinking bound (`2048 -> 512` units) on `kv_ro`.
        let (bound_tx, _bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            1,
            512,
            Instant::now() + Duration::from_secs(30),
            false,
            bound_tx,
        ));
        let _ = drain_requests(&mut pool);

        // Wave 1: `refill()` must cap `tail_pages_past_bound` (`100`) to `window = 4` plus the
        // group's 1-step demand (`64 / 16 == 4` blocks, total `8`), NOT all 20 cold blocks in one
        // burst.
        let expected_wave = 8;
        sched.refill();
        sched.flush_stores();
        sched.pair.post().unwrap();
        let wave1_demoting = sched.eviction_demotes.len();
        assert_eq!(
            wave1_demoting, expected_wave,
            "first refill wave under shrinking bound must cap demotions to step_demand (4) + sliding window (4)"
        );
        assert_eq!(
            sched.storing.len(),
            expected_wave,
            "storing queue must not absorb all 20 cold blocks in one burst"
        );

        // Complete Wave 1's `Request::Store` directly as `Stored`: Wave 2 advances incrementally
        // within the same bounded window once returning room settles.
        let mut wave1_store_ids = Vec::new();
        for (id, req) in drain_requests(&mut pool) {
            if let Request::Store { keys, .. } = req {
                wave1_store_ids.push((id, keys));
            }
        }
        assert!(!wave1_store_ids.is_empty());
        for (id, keys) in wave1_store_ids {
            push_completion(&mut pool, id, Completion::Stored { keys });
        }
        sched.paused = true;
        sched.step();
        sched.paused = false;
        let _ = drain_requests(&mut pool);
        for _ in 0..wave1_demoting {
            sched.reserve.arrived([(1, PAGE)]);
        }
        sched.refill();
        sched.flush_stores();
        sched.pair.post().unwrap();
        let wave2_demoting = sched.eviction_demotes.len();
        assert!(
            wave2_demoting > 0 && wave2_demoting <= expected_wave,
            "second refill wave must advance incrementally within the same bounded window (<={expected_wave}), got {wave2_demoting}"
        );
    }

    /// Regression for cross-layout cutover freeze (`P0-2`): during a shrinking lending drain,
    /// `give_back()` must NOT eagerly issue `Resize(0)` (`BufferPool::evict_past`) while lent
    /// owners are actively returning; once `drain.lent` stalls past `LENT_GIVE_BACK_GRACE`, it
    /// breaks a tight-memory catch-22 cleanly, and once the last `Completion::Returned` arrives it
    /// enters the final shrink immediately.
    #[test]
    fn lending_drain_defers_give_back_during_active_cutover_and_breaks_stall() {
        let (mut sched, mut pool, _submitted, _mapped) = make_scheduler();
        let cached_key = Key([0x99; 32]);
        finish_initial_listing(&mut sched, &mut pool, vec![(cached_key, 0, 16, 0, 1, 0)]);

        let (reply_tx, _reply_rx) = crossbeam_channel::bounded(1);
        // Enter the drained serving state (`self.serving.drained() == true`), then simulate an
        // active shrinking lending drain right after all running requests were lent
        // (`!drain.lent.is_empty()`).
        sched.take(Input::Drain {
            deadline: Some(0),
            lend: true,
            fallback: None,
            wave_limit: Some(usize::MAX),
        });
        sched.perform();
        assert!(sched.serving.drained());

        let lent_a = OwnerId(42);
        let lent_b = OwnerId(43);
        let mut lent = HashMap::new();
        lent.insert(lent_a, 777);
        lent.insert(lent_b, 778);
        sched.draining = Some(Drain {
            reply: reply_tx,
            cause: MigrationCause::Drain,
            lent,
            shrink: true,
            lend: true,
            flushing: false,
            flushed_published: false,
            flushed_aside: false,
            shrinking: None,
            retry_shrink: Vec::new(),
            retry_shrink_at: None,
            giving: Vec::new(),
            lent_evicted: HashSet::new(),
            lent_shrunk: false,
            lent_progress_at: None,
            deferred_lends: Vec::new(),
            deferred_lends_since: None,
        });

        // Immediately after lending completes, `step()` -> `give_back()` MUST defer `Resize(0)` so
        // the old engine never freezes the BufferPool loop during the successor's cutover wave.
        sched.step();
        let immediate = drain_requests(&mut pool);
        assert!(
            immediate
                .iter()
                .all(|(_, req)| !matches!(req, Request::Resize { .. })),
            "active cutover must not emit eager Resize(0) while lent owners are returning: {immediate:?}"
        );
        let armed = sched
            .draining
            .as_ref()
            .and_then(|d| d.lent_progress_at)
            .expect("give_back arms lent_progress_at on first entry");

        // Age `lent_progress_at` near the deadline, then simulate `Completion::Returned` for
        // `lent_a`: progress refreshes `lent_progress_at` and keeps `Resize(0)` deferred while
        // `lent_b` is still returning.
        let near_stale = armed - LENT_GIVE_BACK_GRACE + Duration::from_millis(5);
        sched.draining.as_mut().unwrap().lent_progress_at = Some(near_stale);
        push_completion(
            &mut pool,
            RequestId(0),
            Completion::Returned { owner: lent_a },
        );
        sched.step();
        let after_progress = drain_requests(&mut pool);
        assert!(
            after_progress
                .iter()
                .all(|(_, req)| !matches!(req, Request::Resize { .. })),
            "active Completion::Returned progress must keep give_back deferred: {after_progress:?}"
        );
        assert!(
            sched
                .draining
                .as_ref()
                .and_then(|d| d.lent_progress_at)
                .is_some_and(|t| t > near_stale),
            "Completion::Returned must refresh lent_progress_at"
        );

        // If `Completion::Returned` stalls past `LENT_GIVE_BACK_GRACE` (tight-memory catch-22),
        // `step()` -> `give_back()` breaks the stall automatically by issuing `Resize(0)`.
        sched.draining.as_mut().unwrap().lent_progress_at =
            Some(Instant::now() - LENT_GIVE_BACK_GRACE - Duration::from_millis(5));
        sched.step();
        let stalled = drain_requests(&mut pool);
        assert!(
            stalled
                .iter()
                .any(|(_, req)| matches!(req, Request::Resize { arena: 0, bytes: 0 })),
            "stalled tight-memory catch-22 must emit Resize(0) after LENT_GIVE_BACK_GRACE: {stalled:?}"
        );
    }

    /// Regression for P0-3 (`adopt_in_place` cross-layout `Request::Take` skip): when the Storage
    /// Server reports `RegionSessions(kv_ro, 1)` for a foreign-session lend (`lend.session !=
    /// self.session`), no other session shares `kv_ro` so `adopt_in_place` skips `Request::Take`
    /// and submits `Request::Import` immediately. When `RegionSessions(kv_ro, 2)` is active
    /// (same-layout shared `kv_ro`), `adopt_in_place` still submits `Request::Take` first.
    #[test]
    fn cross_layout_unshared_region_skips_in_place_take_while_shared_keeps_take() {
        let make_lent_request = |req_id: u64, lent_owner: u64| proto::request::GenerationRequest {
            request_id: proto::request::RequestId(req_id),
            trace: 0,
            prompt_token_ids: vec![1; 3 * 16],
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: None,
                session: 2,
                owner: lent_owner,
                tokens: 40,
                stored: 0,
                root: None,
            }),
            extras: Default::default(),
        };

        // (a) Unshared cross-layout `kv_ro` (`RegionSessions(1, 1)`): skips `Request::Take` and
        //     submits `Request::Import` directly.
        let (mut sched_cross, mut pool_cross, _outputs_cross) = make_dual_scheduler(8, 8);
        sched_cross
            .transports
            .push(storage::runtime::TransportCode(1));
        sched_cross.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched_cross.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
        finish_initial_listing(&mut sched_cross, &mut pool_cross, Vec::new());
        sched_cross.apply(Message::RegionSessions(0, 1));
        sched_cross.apply(Message::RegionSessions(1, 1));
        sched_cross.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(make_lent_request(101, 501))),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched_cross.step();
        let reqs_cross = drain_requests(&mut pool_cross);
        assert!(
            reqs_cross
                .iter()
                .all(|(_, r)| !matches!(r, Request::Take { .. })),
            "unshared cross-layout kv_ro must skip Request::Take: {reqs_cross:?}"
        );
        assert!(
            reqs_cross
                .iter()
                .any(|(_, r)| matches!(r, Request::Import { .. })),
            "unshared cross-layout kv_ro must proceed directly to Request::Import: {reqs_cross:?}"
        );

        // (b) Shared same-layout `kv_ro` (`RegionSessions(1, 2)`): still submits `Request::Take`.
        let (mut sched_same, mut pool_same, _outputs_same) = make_dual_scheduler(8, 8);
        sched_same
            .transports
            .push(storage::runtime::TransportCode(1));
        sched_same.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched_same.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
        finish_initial_listing(&mut sched_same, &mut pool_same, Vec::new());
        sched_same.apply(Message::RegionSessions(0, 1));
        sched_same.apply(Message::RegionSessions(1, 2));
        sched_same.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(make_lent_request(102, 502))),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched_same.step();
        let reqs_same = drain_requests(&mut pool_same);
        assert!(
            reqs_same
                .iter()
                .any(|(_, r)| matches!(r, Request::Take { .. })),
            "shared same-layout kv_ro must keep in-place Request::Take: {reqs_same:?}"
        );
    }

    /// Regression for P0-4 (same-layout pre-drain `kv_rw -> kv_ro` promotion flush): on a
    /// dual-arena same-layout lending drain (`shrink = false, lend = true`), `Scheduler::lend`
    /// must briefly defer `Request::Lend` while in-flight `kv_rw -> kv_ro` promotions finish so
    /// committed checkpoints land in shared `kv_ro` before Epoch 2 runs `Request::Take`, flush
    /// all deferred lends as soon as promotions settle, and still respect
    /// `DRAIN_PROMOTION_FLUSH_CAP` so cutover never stalls.
    #[test]
    fn same_layout_lending_drain_flushes_pending_dual_promotions_before_lend() {
        // (a) Defer until active promotion carrier finishes, then immediately submit `Request::Lend`.
        let (mut sched, mut pool, _outputs, stamped) = make_dual_scheduler_stamped(8, 8);
        sched.transports.push(storage::runtime::TransportCode(1));
        sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
        finish_initial_listing(&mut sched, &mut pool, Vec::new());

        let owner = land_in_place_continuation(&mut sched, &mut pool, 201, &[1; 3 * 16], 40, 2);
        stamped.lock().unwrap().clear();

        // Queue a `kv_rw -> kv_ro` promotion move and let `step()` launch its carrier batch.
        push_completion(
            &mut pool,
            RequestId(0),
            Completion::Move {
                id: 99,
                page: Page {
                    arena: 0,
                    offset: 0,
                    bytes: PAGE,
                },
                to: Location::Page(Page {
                    arena: 1,
                    offset: 0,
                    bytes: PAGE,
                }),
                after: Vec::new(),
            },
        );
        sched.paused = true;
        sched.step();
        sched.paused = false;
        assert_eq!(
            sched.groups[0].in_flight, 1,
            "promotion move should launch one carrier batch"
        );
        let carrier_id = BatchId(sched.next_batch - 1);

        // Start a same-layout lending drain (`shrink = false, lend = true`) with immediate deadline.
        let (reply_tx, _reply_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Drain(
            MigrationCause::Drain,
            Some(Instant::now()),
            false,
            true,
            reply_tx,
        ));
        sched.step();

        assert!(
            stamped
                .lock()
                .unwrap()
                .iter()
                .all(|req| !matches!(req, Request::Lend { .. })),
            "same-layout drain must defer Request::Lend while dual-arena promotion carrier runs"
        );
        assert_eq!(
            sched.draining.as_ref().map(|d| d.deferred_lends.len()),
            Some(1),
            "expected 1 deferred lend waiting on dual-arena promotion"
        );

        // Finish the carrier batch -> `has_pending_dual_promotions()` clears and `Request::Lend`
        // flushes immediately.
        let carrier_batch = ScheduleOutput {
            id: carrier_id,
            group: GroupId(0),
            function: Cow::Borrowed("prefill"),
            kernels: 1,
            schedule: 1,
            revision: 0,
            copy_budget: 0,
            shape: Shape {
                function: Cow::Borrowed("prefill"),
                mode: StepMode::default(),
                rows: 0,
                tokens: 0,
                extent: BatchExtent::None,
            },
            requests: Vec::new(),
            columns: crate::batch::Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        };
        sched.apply(Message::Output(
            carrier_batch,
            Ok(BatchOutput {
                calls: Vec::new(),
                timing: TimingCounters::default(),
                forward_stats: None,
            }),
        ));
        sched.step();

        assert!(
            sched
                .draining
                .as_ref()
                .is_some_and(|d| d.deferred_lends.is_empty()),
            "deferred lends must flush once promotion carrier completes"
        );
        assert!(
            stamped
                .lock()
                .unwrap()
                .iter()
                .any(|req| matches!(req, Request::Lend { owner: o, .. } if *o == owner)),
            "flushed Request::Lend must target the drained owner"
        );

        // (b) Bounded wait (`DRAIN_PROMOTION_FLUSH_CAP`): if a promotion stays pending past the
        //     cap, `step()` flushes `Request::Lend` anyway so cutover never stalls.
        let (mut sched2, mut pool2, _outputs2, stamped2) = make_dual_scheduler_stamped(8, 8);
        sched2.transports.push(storage::runtime::TransportCode(1));
        sched2.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched2.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
        finish_initial_listing(&mut sched2, &mut pool2, Vec::new());
        let owner2 = land_in_place_continuation(&mut sched2, &mut pool2, 202, &[2; 3 * 16], 40, 2);
        stamped2.lock().unwrap().clear();
        sched2.groups[0].in_flight = 1;
        let (reply_tx2, _reply_rx2) = crossbeam_channel::bounded(1);
        sched2.apply(Message::Drain(
            MigrationCause::Drain,
            Some(Instant::now()),
            false,
            true,
            reply_tx2,
        ));
        sched2.step();
        assert_eq!(
            sched2.draining.as_ref().map(|d| d.deferred_lends.len()),
            Some(1)
        );
        sched2.draining.as_mut().unwrap().deferred_lends_since =
            Some(Instant::now() - DRAIN_PROMOTION_FLUSH_CAP - Duration::from_millis(5));
        sched2.step();
        assert!(
            stamped2
                .lock()
                .unwrap()
                .iter()
                .any(|req| matches!(req, Request::Lend { owner: o, .. } if *o == owner2)),
            "deferred lend must flush once DRAIN_PROMOTION_FLUSH_CAP elapses"
        );
    }

    #[test]
    fn handoff_admit_and_lend_flush_stats_without_waiting_for_report_period() {
        let (mut sched, mut pool, out_rx, stamped) = make_dual_scheduler_stamped(64, 64);
        sched.transports.push(storage::runtime::TransportCode(1));
        sched.groups[0].capacity.kv_cache = Some(proto::config::KvCacheConfig::default());
        sched.limits.features = proto::request::GenerationFeatures::UNDERSTANDING;
        sched.config.report_period = Duration::from_secs(60);
        sched.published = Instant::now();
        finish_initial_listing(&mut sched, &mut pool, Vec::new());

        let drain_stats = |rx: &crossbeam_channel::Receiver<Output>| -> Vec<u64> {
            let mut running = Vec::new();
            while let Ok(out) = rx.try_recv() {
                if let Output::Stats(stats) = out {
                    running.push(stats.num_running_reqs);
                }
            }
            running
        };
        let _ = drain_stats(&out_rx);

        // Steady idle step within the 60 s report_period emits no `Output::Stats`.
        sched.step();
        assert!(drain_stats(&out_rx).is_empty());

        // 1. Admitting a handed-off request (`lend: Some(..)`) flushes `Output::Stats` immediately
        //    with `num_running_reqs == 1`, without waiting for `report_period`.
        let handed_in = proto::request::GenerationRequest {
            request_id: proto::request::RequestId(42),
            trace: 0,
            prompt_token_ids: vec![7; 32],
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: Some(proto::request::Lend {
                endpoint: None,
                session: 2,
                owner: 99,
                tokens: 16,
                stored: 0,
                root: None,
            }),
            extras: Default::default(),
        };
        sched.apply(Message::AddRequest(
            proto::request::Request::Generation(Box::new(handed_in)),
            std::num::NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        let mut admit_stats = Vec::new();
        for _ in 0..8 {
            sched.step();
            flush_stamped(&mut sched, &stamped);
            admit_stats.extend(drain_stats(&out_rx));
            let reqs = drain_requests(&mut pool);
            if reqs.is_empty() {
                break;
            }
            for (id, req) in reqs {
                match req {
                    Request::Attach { .. } => {
                        push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                    }
                    Request::Take { .. } => {
                        push_completion(&mut pool, id, Completion::Taken { blocks: Vec::new() });
                    }
                    Request::Import { .. } => {
                        // Pause before completing the import so `RecordingExecutor` does not keep
                        // a follow-up prefill batch perpetually in flight ahead of the lend drain.
                        sched.paused = true;
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Imported {
                                pages: vec![Page {
                                    arena: 0,
                                    offset: 0,
                                    bytes: PAGE,
                                }],
                            },
                        );
                    }
                    Request::Commit { .. } => {
                        push_completion(&mut pool, id, Completion::Committed);
                    }
                    _ => {}
                }
            }
        }
        assert!(
            admit_stats.contains(&1),
            "handoff admission must flush Output::Stats immediately with running=1, got {admit_stats:?}"
        );

        // 2. Draining with `lend = true` hands the request off (`End::Handed`) and immediately
        //    flushes `Output::Stats` with `num_running_reqs == 0` within the same 60 s window.
        let (reply_tx, _reply_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Drain(
            MigrationCause::Handoff,
            Some(Instant::now()),
            false,
            true,
            reply_tx,
        ));
        let mut saw_lend = false;
        let mut lend_stats = Vec::new();
        for _ in 0..8 {
            sched.step();
            flush_stamped(&mut sched, &stamped);
            lend_stats.extend(drain_stats(&out_rx));
            let reqs = drain_requests(&mut pool);
            if reqs.is_empty() && saw_lend {
                break;
            }
            for (id, req) in reqs {
                if matches!(req, Request::Lend { .. }) {
                    saw_lend = true;
                    push_completion(&mut pool, id, Completion::Done);
                }
            }
        }
        assert!(saw_lend, "drain with lend=true must issue Request::Lend");
        assert!(
            lend_stats.contains(&0),
            "End::Handed must flush Output::Stats immediately with running=0, got {lend_stats:?}"
        );
    }
}
