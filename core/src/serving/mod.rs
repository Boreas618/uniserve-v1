//! The serving machine: one scheduler's [`Requests`], [`Contexts`] and [`Scheduler`], composed
//! as the one machine the engine's scheduler runs as a backend of.
//!
//! The three machines hold the three ledgers of the serving path: [`Requests`] each request's
//! token record and the steps it has in flight, [`Contexts`] the positions each request holds in
//! its contexts, its reservations and the shared blocks its group knows, and [`Scheduler`] the
//! step loop's facts (the positions the model stated for each request's next step, the steps
//! each request and each group have in flight). [`Serving`] turns what reaches it into the
//! inputs of the three, in an order that keeps their records of one request's steps aligned, and
//! turns their outputs into the effects its backend performs. The backend keeps no table that
//! decides anything: whatever it needs to perform an effect is in the effect.
//!
//! # A request's life
//!
//! - **Arrival** ([`Input::Arrived`]): `Contexts` registers the request and admits it, mapping
//!   the deepest cached prefix every context reaches ([`Map`]); `Requests` admits and mounts its
//!   record, which reaches the cached prefix with no step. The backend learns the request is
//!   admitted ([`Admit`]), and the model is asked what the request computes next ([`Next`]).
//! - **The catalogue** ([`Catalogue`]): a group's catalogue knows the blocks its own commits
//!   published and those the pool lists to it. Before a scheduler admits a request it learns
//!   what the pool holds in each of its groups, with no request waiting: the blocks another
//!   engine published in the regions it shares (a predecessor of the same layout) and the blocks
//!   the host tier holds, so the first request that reaches them maps them.
//! - **A continuation** ([`Arrival::continues`]): a request that continues a record another
//!   engine computed (a migrated request) may find its blocks in the pool though its group's
//!   catalogue never learned them, since that engine published them after the catalogue was
//!   learned: it waits, holding no position, while the pool lists the shared blocks it holds in
//!   the group and the blocks its host tier holds ([`List`]); `Contexts` learns each
//!   ([`List::listed`]), and the request is admitted then, mapping the deepest prefix they
//!   reach, a tail its predecessor kept included, or first waits for the tier's blocks that let
//!   it start deeper ([`Load`]).
//! - **Inputs** ([`Arrival::inputs`]): an input of the prompt (an image) takes rows of the
//!   record, one position each ([`Placeholder`]); the record's tokens there are the placeholder
//!   its text stands at them. The keys of the blocks holding its rows cover its digest and the
//!   rows they hold, so a prefix is shared only with requests whose inputs there are the same.
//!   A step whose positions reach rows of an input computes the input with its function before
//!   the step's forward, on the same stream, and writes those rows into the model's context
//!   keyed by content ([`LaunchRow::encodes`]), as vLLM schedules an input's encoder with the
//!   step that reaches its placeholder; the model's `next` reads the inputs ([`Next::inputs`])
//!   to place its steps.
//! - **The model's answer** ([`Next::answer`]) states the positions of the request's next step,
//!   clamped to the step bound and the request's length (a resource limit), as the scheduler's
//!   `Demand`. Every model reads the same facts: the prompt, the positions computed and in
//!   flight, the tokens generated.
//! - **The step's decision** ([`Serving::dispatch`]): the schedule answers with picks of the
//!   candidates the scheduler lends. An answer the scheduler refuses changes nothing. An accepted
//!   one reserves each work's positions in `Contexts`, and each reservation is asked of the
//!   buffer pool ([`Grow`]). Nothing launches yet.
//! - **Placement**: the pool answers each [`Grow`] with [`Grow::placed`] or [`Grow::short`]. A
//!   short reservation's step is dropped; the pool gave up the blocks only it reserved, and the
//!   positions the pool still holds past the steps that stay are released ([`Release`]); the
//!   request stays ready, with the positions the model stated. Once every remaining reservation is
//!   placed, the scheduler launches the answer, `Requests` records each work's step in flight,
//!   and each group's batch leaves as a [`Launch`]: a `Launch` exists only after the core
//!   accepted its step and the pool placed every position it writes.
//! - **The end of a batch** ([`Launch::finished`]): for each row, `Contexts` records what the
//!   device computed and commits the step (publishing filled blocks, [`Publish`]; mapping blocks
//!   the group already holds, [`Map`]; releasing what no step in flight still reserves,
//!   [`Release`]), and `Requests` commits the same positions and records the tokens. The tokens
//!   that reach the client are the ones `Requests` committed ([`Emit`]); a token that meets one
//!   of the request's stop facts ends its record.
//! - **Preemption** ([`Input::Preempt`]): a running request with no step in flight, no
//!   reservation and no row on the device gives up every position it holds ([`Release`]): it
//!   waits in `Contexts` with its record, its `Requests` record is unmounted and reaches no
//!   position, and the scheduler no longer holds it. Its client is told nothing.
//! - **Resumption** ([`Input::Resume`]): a preempted request is admitted again in `Contexts`,
//!   mapping the deepest cached prefix of its record ([`Map`]), and its record is mounted and
//!   reaches that prefix. The positions past it are computed again: the request's steps stage its
//!   whole record from the host (its [`RequestView::prompt`] is the record's length from then
//!   on), and a step that ends before the record does commits no token.
//! - **A change of declaration** ([`Input::Replace`]): at a step boundary (no answer waiting
//!   for its placements, no step in flight, no row on the device) every running request is
//!   preempted, then `Contexts` advances its declaration version and takes the new declaration
//!   in every slot: a key of the new version names none of the blocks published before. The
//!   backend resumes the preempted requests, which recompute their records under the new
//!   declaration.
//! - **Drain** ([`Input::Drain`]): the scheduler admits nothing more; preempted requests leave at
//!   once and running ones by themselves or at the drain's deadline, as [`End::Evicted`]. A
//!   drain that lends (the replica that serves next holds its pages in other regions) evicts
//!   only the preempted requests at the deadline: a running one is asked nothing more, its steps
//!   in flight land, and once it is idle it lends its committed positions ([`Lend::drains`]),
//!   keeping no tail, and ends [`End::Handed`] once the copy is taken. [`Serving::drained`]
//!   tells when none is held, a request whose lend is open included. [`Input::Uncordon`] admits
//!   again. Giving the arenas' memory back as requests leave (the pool's `Resize`) is the
//!   backend's, over the [`Release`]s and [`Forget`]s it performs.
//! - **A change of group** ([`Input::MoveGroup`]): a running or preempted request with no step
//!   in flight, no reservation and no row on the device moves to another group, keeping every
//!   position it holds: the pool copies its private cells and the shared blocks it holds that the
//!   group does not know there ([`Migrate`]), and states the identities of the copies
//!   ([`Migrate::migrated`]). Its next steps run on that group: a prompt computed by a prefill
//!   group is decoded by a decode group of the same engine.
//! - **A lost batch** ([`Launch::lost`]): a rank of the batch's group was lost or a function
//!   trapped in it, and the group's stream stopped. Every step in flight on the group is lost:
//!   `Contexts` drops the steps of the group's running requests and the positions they were
//!   given ([`Release`]), `Requests` drops them from the records, which are mounted again at the
//!   positions they committed, and the scheduler counts every batch of the group out. A request
//!   none of whose rows ran on the device, or whose contexts are all appended, continues from
//!   its committed positions (the model is asked again); one with a row on the device and an
//!   overwritten context, whose value the lost row may have overwritten in place, is preempted
//!   and waits for [`Input::Resume`]. Its client is told nothing. A request that ended with a
//!   row of the group on the device is forgotten.
//! - **P/D disaggregation** ([`Input::Lend`], [`Arrival::import`]): a prefill host's request
//!   with no step in flight lends its committed positions ([`Lend`]) and, once the decode host
//!   holds its copy ([`Lend::taken`]), ends here as [`End::Handed`]. The decode host's request
//!   arrives naming the positions the prefill computed; past the prefix it maps, it imports
//!   them as one step of its own that the prefill host computed ([`Import`]): the pool places
//!   and fills its pages, and the step lands as a row's does ([`Import::imported`]), its commit
//!   publishing what it filled under the layer's own keys. A request that imports none of the
//!   positions its lend holds (the lend holds none, or the request maps them all) gives the lend
//!   back ([`Return`]): the host that lent waits for that answer to every lend it made. Until a
//!   copy or a return ends, the request's cells are not released, whatever ends it meanwhile.
//! - **The end of a request**: a stop fact met, the record reaching the length limit, a
//!   cancellation ([`Input::Cancelled`]), or a failed row ends it in all three machines. The
//!   positions it held are released once no launched step of it still runs on the device, and
//!   its slot, record and execution-cache entry are forgotten then ([`Forget`]).
//!
//! # What the composition keeps
//!
//! Each machine's invariant holds after every input: `Serving` changes a machine only through
//! its own transitions. So do the agreements between them (`links.rs`), which are the machine's
//! invariant ([`Machine::inv`]) and which Verus proves every input keeps: one FIFO of steps per
//! request in `Requests`, `Contexts` and the scheduler (L1), `Requests`' computed positions are
//! `Contexts`' committed ones (L2), `Contexts`' record is `Requests`' prompt and generated tokens
//! (L3), and a request that ended has ended in all three. The questions and answers between `Serving` and its backend are tokens
//! (`Next`, `Grow`, `Launch`, `Publish`): each has private fields, no public constructor and no
//! `Clone`, so an answer is made only by consuming the question it answers, once.
//!
//! A backend that forges the pool's answer to a reservation does not compile:
//!
//! ```compile_fail,E0451
//! use hlse_core::fault::RequestId;
//! use hlse_core::serving::Grown;
//! let forged = Grown { request: RequestId(1), slot: 0, through: 4, placed: true };
//! ```
//!
//! Nor does one that answers a question twice:
//!
//! ```compile_fail,E0382
//! fn twice(next: hlse_core::serving::Next) {
//!     let _ = next.answer(None);
//!     let _ = next.answer(None);
//! }
//! ```
//!
//! The machine assumes four facts of its backend: H1 (chain digests do not
//! collide), E1 (the executor applies the buffer pool's placement of a step's positions before
//! the step's `Launch` runs), E2 (`Launch::finished` is reported only after every rank of the
//! group ended the batch), and E3 (`Launch::lost` is reported only once no rank of the group
//! runs any batch launched there before it: a lost rank or a trapped function stops the group's
//! stream, so the batches behind the lost one do not run).

pub mod control;
mod frames;
mod links;
mod ops;
pub mod order;
pub use control::{Control, ControlInput, ControlOutput, Halt, PagePlaces, PageSize};
pub use ops::{
    Answer, ShortageContext, cache_role_reclaimable, plan_shortage_relief,
    reclaim_unheld_after_preempt_allowed,
};
pub use order::{
    CompletionKind, CopyKind, EntryMeta, OrderInput, OrderLane, OrderOutput, QueueOrder,
    RequestKind, ReturnedStampItem, StampingRef, TakeAway,
};
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue, copy_vec, vec_replace};
use crate::contexts::{
    BlockKey, ContextDecl, Contexts, Input as CtxInput, KeyForm, Output as CtxOutput, RequestState,
};
pub use crate::contexts::{CellRange, Chained, NewRequest, Placeholder};
use crate::fault::{Fault, GroupId, RequestId};
use crate::key::Key;
use crate::machine::Machine;
use crate::requests::{Input as ReqInput, Output as ReqOutput, RecordState, Requests, Stop, Token};
use crate::scheduler::{
    Batch, Budget, Input as SchedInput, Launch as SchedLaunch, Output as SchedOutput, Scheduler,
    Work,
};

verus! {

// ---------------------------------------------------------------------------
// What reaches the machine and what leaves it
// ---------------------------------------------------------------------------

/// Role of an arena in dual-arena (`[rw, ro]`) or single-arena shortage relief.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaRole {
    /// Writable arena holding private and active pages (or the sole arena in single-arena mode).
    Mutable,
    /// Read-only immutable cache arena holding committed prefix blocks.
    Immutable,
}

/// One candidate request considered by shortage relief when selecting victims to preempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReliefCandidate {
    pub request: RequestId,
    /// Pages held in the writable (`rw`) arena; zero means preempting frees no `rw` room.
    pub held_rw: u64,
    /// Pages held in the immutable (`ro`) arena (never credited toward `rw` relief).
    pub held_ro: u64,
    /// Whether the request is a continuation (handoff/import) rather than a fresh arrival.
    pub is_continuation: bool,
    /// Whether the request is currently parked waiting for room after an earlier shortage.
    pub waiting_room: bool,
    /// Whether the request's prompt exceeds currently mapped arena capacity.
    pub oversized: bool,
}

/// Authoritative shortage-relief plan computed by [`plan_shortage_relief`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShortagePlan {
    /// Whether cached blocks in `cache_role` may be evicted and credited toward `shortage_role`.
    pub evict_cache: bool,
    /// Whether unheld cached blocks in `cache_role` may be reclaimed after a preemption.
    pub reclaim_unheld_after_preempt: bool,
    /// Request IDs eligible to be offered to the schedule's `preempt` callback.
    pub victims: Vec<RequestId>,
}

/// A request the daemon routed to this scheduler.
#[derive(Debug, PartialEq, Eq)]
pub struct Arrival {
    pub request: RequestId,
    pub seed: u64,
    /// The stop facts the protocol package stated for the request.
    pub stop: Stop,
    /// The request's context registration parameters (home group, prompt, placeholders, isolation
    /// salt, prefix-cache flags, and optional precomputed chain).
    pub context: NewRequest,
    /// The request continues a record another engine computed: its prompt holds the tokens a
    /// migrated request generated there (a drain, the loss of its engine). The blocks that
    /// engine published in the pool after the group's catalogue was learned ([`Catalogue`]) are
    /// ones the catalogue does not know, so the pool is asked for the blocks it holds in the
    /// group ([`List`]) and the request is admitted once they are known ([`List::listed`]), at
    /// the deepest prefix they reach. A backend also sets it for a request that arrives while the
    /// catalogue may be stale (another session may have evicted blocks it knows).
    pub continues: bool,
    /// P/D disaggregation: another host (a prefill host) computed the prompt's positions
    /// `[0, through)` (`through` at most the prompt's length) and lends them ([`Lend`]). The
    /// request imports the positions past the prefix it maps as one step that host computed
    /// ([`Import`]); `None` computes the prompt here.
    pub import: Option<usize>,
}

/// Why a request's record ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// A committed token met one of the request's stop facts.
    Stopped,
    /// A row completed the request without committing generated tokens (for example, the final
    /// call of a media request, which produces an artifact rather than tokens).
    Completed,
    /// The record reached the length limit.
    Length,
    /// The client cancelled the request.
    Cancelled,
    /// A step of the request failed, or its result was one no machine takes.
    Failed,
    /// The arrival was refused: a request of that number is served already, its prompt is empty
    /// or no shorter than the length limit, its inputs are not rows of its prompt in order, its
    /// group does not exist, or the scheduler is draining.
    Refused,
    /// The scheduler was drained: the request leaves it unfinished, its committed tokens told,
    /// and may continue elsewhere from them.
    Evicted,
    /// The request's positions were lent to another host, which continues it ([`Lend`]): it
    /// leaves this scheduler, its committed tokens told.
    Handed,
}

/// What a client of a request is told.
#[derive(Debug, PartialEq, Eq)]
pub enum Event {
    /// Tokens `Requests` committed to the request's record, in order.
    Tokens(Vec<Token>),
    /// The record ended.
    End(End),
}

/// How one row of a launched batch ended on the device.
#[derive(Debug, PartialEq, Eq)]
pub enum RowOutcome {
    /// The row computed: the tokens it committed past the record (empty for a prompt chunk that
    /// ends before the prompt does), with the model's named outputs for them.
    Done { tokens: Vec<Token>, named: BTreeMap<String, Vec<u8>> },
    /// The row completed the request without committing generated tokens (for example, the final
    /// call of a media request, which produces an artifact rather than tokens).
    Completed,
    /// The row failed; the request ends.
    Failed,
}

/// One request's row of a launched batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchRow {
    pub request: RequestId,
    /// The request's slot: the row of the device's tables its positions are mapped in.
    pub slot: usize,
    /// The function the model stated for the step (an index into the deployment's function table).
    pub function: u32,
    /// The positions the step computes at most.
    pub bound: usize,
    /// The first position the step computes.
    pub base: usize,
    /// The positions of the prompt the host stages, `[start, end)`; `None` for a row that
    /// continues from the device's progress.
    pub staged: Option<(usize, usize)>,
    /// Whether the row samples a token after its last position.
    pub samples: bool,
    /// The inputs some row of which lies in the step's positions `[base, base + bound)`, in the
    /// order of their positions: before the row's forward, on its stream, the worker computes
    /// each with its function and writes the rows of it in those positions into the model's
    /// context keyed by content, which the forward reads there.
    pub encodes: Vec<Placeholder>,
}

/// A request's facts, as the model's `next` reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestView {
    /// The positions whose tokens the host stages: the prompt's, or, once a preempted request
    /// resumed, its whole record's at the resumption.
    pub prompt: usize,
    /// The positions whose results reached the host.
    pub computed: usize,
    /// The positions steps still on the device may commit at most.
    pub in_flight: usize,
    /// The tokens the request generated, as far as the host knows.
    pub generated: usize,
}

/// The model's answer to a [`Next`]. Only [`Next::answer`] constructs one.
#[derive(Debug, PartialEq, Eq)]
pub struct Nexted {
    asked: u64,
    request: RequestId,
    forward: Option<(u32, u32)>,
}

/// The pool's answer to a [`Grow`]. Only [`Grow::placed`] and [`Grow::short`] construct one.
#[derive(Debug, PartialEq, Eq)]
pub struct Grown {
    request: RequestId,
    slot: usize,
    through: usize,
    placed: bool,
}

/// The end of a launched batch. Only [`Launch::finished`] constructs one.
#[derive(Debug, PartialEq, Eq)]
pub struct Finished {
    launch: SchedLaunch,
    rows: Vec<LaunchRow>,
    outcomes: Vec<RowOutcome>,
}

/// A launched batch that was lost. Only [`Launch::lost`] constructs one.
#[derive(Debug, PartialEq, Eq)]
pub struct Lost {
    launch: SchedLaunch,
}

/// The pool's identities of the blocks a [`Publish`] named. Only [`Publish::learned`] constructs
/// one.
#[derive(Debug, PartialEq, Eq)]
pub struct Learned {
    group: GroupId,
    blocks: Vec<(usize, BlockKey)>,
}

/// The pool's identities of the shared blocks a [`Migrate`] copied. Only [`Migrate::migrated`]
/// constructs one.
#[derive(Debug, PartialEq, Eq)]
pub struct Migrated {
    group: GroupId,
    blocks: Vec<(usize, Key)>,
}

/// The pool's identities of the tier blocks a [`Load`] or a [`Prefetch`] loaded into a group.
/// Only [`Load::loaded`] and [`Prefetch::loaded`] construct one.
#[derive(Debug, PartialEq, Eq)]
pub struct Loaded {
    request: Option<RequestId>,
    group: GroupId,
    blocks: Vec<(usize, Key)>,
}

/// The end of a [`Store`]: the tier holds the block's copy. Only [`Store::stored`] constructs
/// one.
#[derive(Debug, PartialEq, Eq)]
pub struct Stored {
    block: usize,
    demote: bool,
}

/// The end of a [`Lend`]: whether the other host took its copy of the request's positions.
/// Only [`Lend::taken`] and [`Lend::refused`] construct one.
#[derive(Debug, PartialEq, Eq)]
pub struct Lent {
    request: RequestId,
    slot: usize,
    taken: bool,
}

/// The end of an [`Import`]: the tokens the other host committed past the record (and the block
/// ranges already held shared in place by the buffer pool via `Take`), or none when the copy
/// failed. Only [`Import::imported`] and [`Import::failed`] construct one.
#[derive(Debug, PartialEq, Eq)]
pub struct Imported {
    request: RequestId,
    slot: usize,
    top: usize,
    tokens: Option<Vec<Token>>,
    adopted: Vec<CellRange>,
}

/// The end of a [`Return`]: the pool answered it. Only [`Return::returned`] constructs one.
#[derive(Debug, PartialEq, Eq)]
pub struct Returned {
    request: RequestId,
    slot: usize,
}

/// Everything that reaches [`Serving`].
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    Arrived(Arrival),
    /// The client cancelled the request.
    Cancelled { request: RequestId },
    /// The engine takes back every position of a running request with no step in flight, no
    /// reservation and no row on the device; it waits until [`Input::Resume`].
    Preempt { request: RequestId },
    /// A preempted request is admitted again at the deepest cached prefix of its record.
    Resume { request: RequestId },
    /// The deployment's packages are replaced at a step boundary (a change of numerics or a
    /// trial rollback): the active computation identity becomes `computation`, the contexts are
    /// declared `decls` (as before when `None`) and commits snapshot the overwritten contexts
    /// `snapshots` (as before when `None`). Every running request is preempted and waits for
    /// [`Input::Resume`]; keys of a different computation name none of the blocks published under
    /// `computation`, while restoring an earlier `computation` re-hits blocks previously cached
    /// for it. Refused while an answer waits for its placements or a request has a step in
    /// flight, a reservation or a row on the device, or when a declaration is one the context
    /// layer cannot run.
    Replace { computation: Key, decls: Option<Vec<ContextDecl>>, snapshots: Option<Vec<usize>> },
    /// Pauses (`false`) or resumes (`true`) publication of newly filled blocks and snapshots into
    /// the shared catalogue. While paused, commits leave filled blocks private (`Cell::Own`) and
    /// skip snapshots and `KeepTail` so untrusted trial computation never enters the shared
    /// prefix cache.
    SetPublishing { publishing: bool },
    /// Updates the periodic overwritten-context checkpoint interval (in token positions, clamped to
    /// `>= 1`). Takes effect immediately for idle requests and at the next step boundary with no
    /// steps in flight so every step's `Grow` and `Commit` agree on whether a snapshot is taken.
    SetCheckpointInterval { interval: usize },
    /// Marks (`fenced == true`) or unmarks (`fenced == false`) cached block `keys` in `group` as
    /// fenced so new admissions/resumptions do not map blocks inside a fenced arena byte range
    /// while resident blocks outside the fence stay readable and existing holders stay untouched.
    SetFenced { group: GroupId, keys: Vec<Key>, fenced: bool },
    /// Drain the scheduler: from now on it admits nothing ([`End::Refused`]), every preempted
    /// request leaves at once ([`End::Evicted`]), and the running ones run to their end or, once
    /// the time reaches `deadline` ([`Input::Tick`]), leave ([`End::Evicted`]), whatever steps
    /// they have in flight. With `lend`, a request still running at the deadline leaves through
    /// a lend of its committed positions instead ([`Lend::drains`]): it is asked nothing more,
    /// its steps in flight land, and it lends once it is idle, ending [`End::Handed`] once the
    /// copy is taken and [`End::Evicted`] when it is refused; a preempted one is evicted.
    ///
    /// When `lend` is `true` and `fallback` is `Some(hard_deadline)`, requests lend in bounded
    /// rolling waves while all other running requests continue decoding uninterrupted; once
    /// `now >= hard_deadline`, every remaining running request lends at once as a liveness
    /// fallback. When `wave_limit` is `Some(max)` (clamped to `>= 1`), waves may carry up to
    /// `max` concurrent lends from Wave 1 (for example `Some(usize::MAX)` for a single
    /// full-concurrency switchover wave once precopy or in-place sharing has eliminated residue);
    /// when `None`, waves ramp from `1` (Wave 1 seed) to `2` as [`Input::LendReturned`] arrives.
    Drain { deadline: Option<u64>, lend: bool, fallback: Option<u64>, wave_limit: Option<usize> },
    /// The pool notified that a drain-lent request's lend ended (`Completion::Returned`), advancing
    /// the rolling-wave lending drain to the next wave.
    LendReturned { request: RequestId },
    /// The scheduler admits requests again; a deadline of a drain no longer applies, and a
    /// request a drain held for its lend that has not lent yet runs on.
    Uncordon,
    /// The open answer is withdrawn whole: every reservation it holds, placed or not, is
    /// withdrawn and nothing of it launches; each of its requests is asked again. A placed
    /// reservation's positions are released at once. Of one the pool has not answered, the
    /// positions only it reserved are released once the pool answers its [`Grow`] placed, and
    /// forgotten if it answers short; until then its request takes no step and is not resumed.
    /// The rows set aside from an answer ([`Input::Defer`]) are withdrawn the same way. With no
    /// open answer and no row aside it is refused. A scheduler whose pause must leave no answer
    /// open (a change of declarations at the pause's boundary) gives it.
    Withdraw,
    /// What the model answered stands no more: the deployment's batch functions or the positions
    /// a step of each may carry changed at a step boundary (a kernel generation's graphs). The
    /// open answer, if any, is withdrawn whole as by [`Input::Withdraw`], and every running
    /// request with no question open, no reservation and no copy between hosts is asked again,
    /// the scheduler holding no positions for it until the model answers. A question still open
    /// keeps waiting for its answer, which the model gives over what it serves then. A request
    /// whose withdrawn reservation awaits the pool's answer is asked again once it arrives. A scheduler
    /// gives it at the boundary that changes its graphs, so that no answer given before launches
    /// after it.
    Invalidate,
    /// The open answer launches without the row of `request`, whose reservation the pool has not
    /// placed yet: the row is set aside with its `Grow` outstanding and its reserved positions
    /// kept, so the placed rows of the answer launch without waiting for it. Once the pool placed
    /// it, the rows set aside form the open answer at the start of the next decision, before the
    /// schedule is asked ([`Serving::dispatch`]); a row the pool answered short is dropped and its
    /// request asked again, as for any reservation. Refused unless the answer holds an unplaced
    /// reservation of `request` and at least one other row: a row is set aside once, and stays
    /// aside until the pool answers it. A scheduler gives it when a placement is withheld longer
    /// than the step it would delay.
    Defer { request: RequestId },
    /// A request with no step in flight, no reservation and no row on the device moves to
    /// `group`: its later steps run there.
    MoveGroup { request: RequestId, group: GroupId },
    Migrated(Migrated),
    /// The time.
    Tick { now: u64 },
    /// The buffer pool would reclaim unheld shared block `block`: it is granted ([`Reclaim`])
    /// when no request of its group holds it.
    Reclaim { block: usize },
    Nexted(Nexted),
    Grown(Grown),
    Finished(Finished),
    Lost(Lost),
    Learned(Learned),
    /// The pool's policy keeps a copy of shared block `block` in the host tier ([`Store`]); the
    /// block stays in its group.
    Store { block: usize },
    /// The pool would evict unheld shared block `block` to the host tier: once its copy is
    /// stored ([`Store`] with [`Store::demotes`]), it leaves its group when no request of the
    /// group holds it then ([`Reclaim`]).
    Demote { block: usize },
    Stored(Stored),
    /// Load the blocks of the host tier under `digests` into `group` ahead of the requests that
    /// will map them ([`Prefetch`]): only digests the tier holds and the group lacks are asked.
    Prefetch { group: GroupId, digests: Vec<Key> },
    Loaded(Loaded),
    /// P/D disaggregation: a running request with no step in flight, no reservation and no row
    /// on the device lends its committed positions to another host ([`Lend`]); it computes
    /// nothing more here meanwhile.
    Lend { request: RequestId },
    Lent(Lent),
    Imported(Imported),
    Returned(Returned),
    Listed(Listed),
    Catalogued(Catalogue),
    /// The host tier no longer holds `digests` (e.g. a temporary switch-time host region was
    /// detached or a host block was evicted).
    ForgetTier { digests: Vec<Key> },
    /// Parks `request` out of decision candidates (or marks its pending import unsubmitted and
    /// waiting for room) after a shortage found no immediate relief.
    DeferShortage { request: RequestId },
    /// Wakes shortage-parked requests (on `group`, or across all groups when `None`) after room
    /// increases or batches complete, restoring their saved demand.
    WakeShortage { group: Option<GroupId> },
    /// Marks the pending import of `request` as submitted to the buffer pool.
    ImportSubmitted { request: RequestId },
    /// Records that the buffer pool answered `request`'s pending import with `Shortage`: clears
    /// `import_submitted` and either parks `request` (`park = true`) until room is freed or keeps
    /// it immediately retryable (`park = false`) without waking unrelated shortage-parked requests.
    ImportShort { request: RequestId, park: bool },
    /// Promotes placed deferred rows (`aside`) back into the open answer and launches them once
    /// ready.
    Rejoin,
    /// Breaks a mutual shortage-wait stall per worker group: for each group not listed in
    /// `returning_groups` where no running request is unparked and ready and at least one parked
    /// holder shares its group with another live request, wakes that group's shortage-parked
    /// requests.
    ResolveShortageStall { returning_groups: Vec<GroupId> },
    /// Advances queued internal bulk catalogue/tier work (`Learned`, `Listed`, `Catalogued`,
    /// `ForgetTier`, `Migrated`, `Loaded`) by at most `budget.max(1)` items in FIFO order.
    StepPending { budget: usize },
    /// Applies a bulk catalogue/tier input with at most `budget` inline context-layer updates;
    /// any remainder is queued internally and advanced via [`Input::StepPending`].
    Budgeted { work: BulkInput, budget: usize },
}

/// Bulk catalogue/tier inputs that support bounded inline stepping via [`Input::Budgeted`].
#[derive(Debug, PartialEq, Eq)]
pub enum BulkInput {
    Learned(Learned),
    Listed(Listed),
    Catalogued(Catalogue),
    ForgetTier { digests: Vec<Key> },
    Migrated(Migrated),
    Loaded(Loaded),
}

impl Input {
    /// Wraps a bulk catalogue/tier input (`Learned`, `Listed`, `Catalogued`, `ForgetTier`,
    /// `Migrated`, `Loaded`) with an explicit inline work budget `budget`; non-bulk inputs
    /// execute immediately and are returned unchanged.
    pub fn budgeted(self, budget: usize) -> Input {
        match self {
            Input::Learned(learned) => Input::Budgeted { work: BulkInput::Learned(learned), budget },
            Input::Listed(listed) => Input::Budgeted { work: BulkInput::Listed(listed), budget },
            Input::Catalogued(catalogue) => {
                Input::Budgeted { work: BulkInput::Catalogued(catalogue), budget }
            },
            Input::ForgetTier { digests } => {
                Input::Budgeted { work: BulkInput::ForgetTier { digests }, budget }
            },
            Input::Migrated(migrated) => {
                Input::Budgeted { work: BulkInput::Migrated(migrated), budget }
            },
            Input::Loaded(loaded) => Input::Budgeted { work: BulkInput::Loaded(loaded), budget },
            other => other,
        }
    }
}

/// A request's admission: it holds its record from here on, waiting or running.
#[derive(Debug, PartialEq, Eq)]
pub struct Admit {
    request: RequestId,
}

/// The question `Model::next` answers for a request.
#[derive(Debug, PartialEq, Eq)]
pub struct Next {
    asked: u64,
    request: RequestId,
    view: RequestView,
    inputs: Vec<Placeholder>,
}

/// A step's reservation, asked of the buffer pool: place every page of the request's appended
/// contexts through the positions it names.
#[derive(Debug, PartialEq, Eq)]
pub struct Grow {
    request: RequestId,
    slot: usize,
    group: GroupId,
    base: usize,
    top: usize,
    reserve: Vec<(usize, usize)>,
}

/// A group's batch of a step the core accepted, every position it writes placed.
#[derive(Debug, PartialEq, Eq)]
pub struct Launch {
    launch: SchedLaunch,
    rows: Vec<LaunchRow>,
}

/// Blocks a committed step filled, to be published under their keys (read-only shared blocks);
/// or the tails a request that leaves while it runs keeps, each holding its first `tokens`
/// positions.
#[derive(Debug, PartialEq, Eq)]
pub struct Publish {
    request: RequestId,
    slot: usize,
    group: GroupId,
    blocks: Vec<(usize, usize, BlockKey)>,
    tokens: Option<usize>,
}

/// Private blocks a committed step newly filled while shared cache publication is suppressed
/// (`no_write` or `!publishing`): the pool finalizes their bytes (`Request::Seal`) so pre-copy
/// `Follow` and in-place `Take` can read them without publishing into the shared prefix cache.
#[derive(Debug, PartialEq, Eq)]
pub struct Seal {
    request: RequestId,
    slot: usize,
    group: GroupId,
    blocks: Vec<(usize, usize)>,
}

/// Shared blocks a request's table maps: `(context, index, digest)`, and the overwritten contexts
/// whose live value is copied from the snapshot at the request's committed prefix. An admission
/// that continues from tails also names, per context, the private block it fills with a copy of
/// the tail under a digest (`cloned`): the request's positions there up to its prefix.
#[derive(Debug, PartialEq, Eq)]
pub struct Map {
    request: RequestId,
    slot: usize,
    group: GroupId,
    prefix: usize,
    reach: usize,
    blocks: Vec<(usize, usize, Key)>,
    live: Vec<usize>,
    cloned: Vec<(usize, usize, Key)>,
}

/// A request changes groups: the pool copies every private cell of the request's table from
/// group `from` to group `to`, and each shared block it holds that `to` does not know (named by
/// digest in `copied`); the other shared blocks it holds are those `to` already knows under the
/// same digests, which its table in `to` maps.
#[derive(Debug, PartialEq, Eq)]
pub struct Migrate {
    request: RequestId,
    slot: usize,
    from: GroupId,
    to: GroupId,
    copied: Vec<Key>,
}

/// Cells of a request's table that it no longer holds: `(context, index)`.
#[derive(Debug, PartialEq, Eq)]
pub struct Release {
    request: RequestId,
    slot: usize,
    group: GroupId,
    cells: Vec<(usize, usize)>,
}

/// A request waits for blocks of the host tier: the pool loads each block under `digests` into
/// `group` (blocks the request's own keys name, through the deepest position every context
/// reaches with them), then answers [`Load::loaded`]; the request is admitted then, mapping the
/// blocks loaded. Until then it holds no position and its client is told nothing. `blocks` names
/// the cell of the request's table each digest is mapped to once loaded (`(context, index,
/// digest)`, in the order of `digests`).
#[derive(Debug, PartialEq, Eq)]
pub struct Load {
    request: RequestId,
    slot: usize,
    group: GroupId,
    digests: Vec<Key>,
    blocks: Vec<(usize, usize, Key)>,
}

/// A request waits for the group's catalogue to learn the shared blocks the pool holds there
/// ([`Arrival::continues`]): the pool lists them, and [`List::listed`] states each with its
/// identity, context and key form, and each block its host tier holds that it can load into the
/// group, with its context and key form; the request is admitted then, or first waits for the
/// tier's blocks that let it start deeper ([`Load`]). Until then it holds no position and its
/// client is told nothing.
#[derive(Debug, PartialEq, Eq)]
pub struct List {
    request: RequestId,
    slot: usize,
    group: GroupId,
}

/// The shared blocks the pool holds in a group, as a [`List`] asked: `(identity, digest,
/// context, form)` each; and the blocks its host tier holds that it can load into the group,
/// `(digest, context, form)` each. Only [`List::listed`] constructs one.
#[derive(Debug, PartialEq, Eq)]
pub struct Listed {
    request: RequestId,
    group: GroupId,
    blocks: Vec<(usize, Key, usize, KeyForm)>,
    tiered: Vec<(Key, usize, KeyForm)>,
}

/// The shared blocks the pool holds in a group and the blocks its host tier can load into it,
/// listed with no request waiting, in the forms a [`Listed`] states them: what a scheduler
/// learns before it admits a request, so that the blocks another engine published in the regions
/// it shares (a predecessor of the same layout, or an engine before it on the host tier) are
/// mapped by the first request that reaches them. Only [`Catalogue::learned`] constructs one.
#[derive(Debug, PartialEq, Eq)]
pub struct Catalogue {
    group: GroupId,
    blocks: Vec<(usize, Key, usize, KeyForm)>,
    tiered: Vec<(Key, usize, KeyForm)>,
}

impl Catalogue {
    /// The pool holds the shared blocks `blocks` in `group`, `(identity, digest, context, form)`
    /// each, and its host tier the blocks `tiered`, `(digest, context, form)` each, never a tail:
    /// the group's catalogue learns them as a [`List::listed`] answer's, and no request waits.
    pub fn learned(group: GroupId, blocks: Vec<(usize, Key, usize, KeyForm)>, tiered: Vec<(Key, usize, KeyForm)>) -> Input {
        Input::Catalogued(Catalogue { group, blocks, tiered })
    }
}

/// Load the host tier's blocks under `digests` into `group`, with no request waiting for them.
#[derive(Debug, PartialEq, Eq)]
pub struct Prefetch {
    group: GroupId,
    digests: Vec<Key>,
}

/// Copy shared block `block` of `group`, under `digest`, to the host tier; the tier counts it
/// once [`Store::stored`] arrives. A demotion ([`Store::demotes`]) then frees the block's pages
/// if [`Reclaim`] grants it.
#[derive(Debug, PartialEq, Eq)]
pub struct Store {
    group: GroupId,
    block: usize,
    digest: Key,
    demote: bool,
}

/// The answer to [`Input::Reclaim`]: whether the pool may free the shared block, and the worker
/// group whose device copy was forgotten when granted.
#[derive(Debug, PartialEq, Eq)]
pub struct Reclaim {
    block: usize,
    granted: bool,
    group: Option<usize>,
}

/// What a request's client is told.
#[derive(Debug, PartialEq, Eq)]
pub struct Emit {
    request: RequestId,
    event: Event,
}

/// The execution-cache entry of a request leaves: removed by consuming it.
#[derive(Debug, PartialEq, Eq)]
pub struct Forget {
    request: RequestId,
}

/// P/D disaggregation, the lender's side: the pool copies the request's committed positions
/// `[0, through)` of every context of its slot in `group` (the cells its table holds there, and
/// each overwritten context's live value) to the host that continues it. No step of the request
/// runs and none of its cells is released until [`Lend::taken`] or [`Lend::refused`]. A drain
/// that lends emits one for each request it held at its deadline ([`Lend::drains`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Lend {
    request: RequestId,
    slot: usize,
    group: GroupId,
    through: usize,
    drain: bool,
}

/// P/D disaggregation, the borrower's side: the pool places every page of the request's
/// appended contexts through the positions `reserve` names (as for a [`Grow`]) and fills the
/// positions `[base, top)` of every context of its slot in `group`, and each overwritten
/// context's live value, from the host that computed them; that host's step is the request's
/// step here. Answered by [`Import::imported`] with the tokens that host committed past the
/// record, or by [`Import::failed`].
#[derive(Debug, PartialEq, Eq)]
pub struct Import {
    request: RequestId,
    slot: usize,
    group: GroupId,
    base: usize,
    top: usize,
    reserve: Vec<(usize, usize)>,
}

/// P/D disaggregation, the borrower's side: the request in `slot` of `group` imports none of
/// the positions the lend it arrived with holds, and the backend gives that lend back to the
/// host that made it, which waits for an answer to every lend. The model is asked nothing about
/// the request until the pool answered ([`Return::returned`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Return {
    request: RequestId,
    slot: usize,
    group: GroupId,
}

/// Everything [`Serving`] asks its backend to do.
#[derive(Debug, PartialEq, Eq)]
pub enum Output {
    Admit(Admit),
    Next(Next),
    Grow(Grow),
    Launch(Launch),
    Publish(Publish),
    Seal(Seal),
    Map(Map),
    Release(Release),
    Migrate(Migrate),
    Reclaim(Reclaim),
    Emit(Emit),
    Forget(Forget),
    Load(Load),
    List(List),
    Prefetch(Prefetch),
    Store(Store),
    Lend(Lend),
    Import(Import),
    Return(Return),
    /// The schedule in effect is at fault; the registry unregisters it.
    Fault(Fault),
}

impl Next {
    /// The request the question is about.
    pub fn request(&self) -> RequestId {
        self.request
    }

    /// The request's facts the model reads.
    pub fn view(&self) -> RequestView {
        self.view
    }

    /// The prompt's inputs, in the order of their positions. An input's rows are held by the
    /// request's contexts once they are computed (`offset + length <= computed`); a step that
    /// reaches rows of an input computes it ([`LaunchRow::encodes`]).
    pub fn inputs(&self) -> &Vec<Placeholder> {
        &self.inputs
    }

    /// The model's answer: the function and the positions of the request's next step, or none.
    pub fn answer(self, forward: Option<(u32, u32)>) -> Input {
        Input::Nexted(Nexted { asked: self.asked, request: self.request, forward })
    }
}

impl Grow {
    pub fn request(&self) -> RequestId {
        self.request
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    pub fn group(&self) -> GroupId {
        self.group
    }

    /// The step's positions, `[base, top)`.
    pub fn positions(&self) -> (usize, usize) {
        (self.base, self.top)
    }

    /// Per appended context, the position through which its pages must be placed
    /// (`(context, through)`).
    pub fn reserve(&self) -> &Vec<(usize, usize)> {
        &self.reserve
    }

    /// The pool placed every page the reservation names.
    pub fn placed(self) -> Input {
        Input::Grown(Grown { request: self.request, slot: self.slot, through: self.top, placed: true })
    }

    /// The pool could not place the reservation.
    pub fn short(self) -> Input {
        Input::Grown(Grown { request: self.request, slot: self.slot, through: self.top, placed: false })
    }
}

impl Launch {
    /// The group whose ranks run the batch.
    pub fn group(&self) -> GroupId {
        self.launch.group()
    }

    /// The step whose answer launched the batch.
    pub fn step(&self) -> u64 {
        self.launch.step()
    }

    /// The batch's rows, one per request.
    pub fn rows(&self) -> &Vec<LaunchRow> {
        &self.rows
    }

    /// The batch ended on every rank of its group, with each row's outcome (in the order of
    /// [`Launch::rows`]; a row with no outcome failed).
    pub fn finished(self, outcomes: Vec<RowOutcome>) -> Input {
        Input::Finished(Finished { launch: self.launch, rows: self.rows, outcomes })
    }

    /// The batch was lost on its group (a rank was lost, or a function trapped in it) together
    /// with every batch launched there after it, none of which ran or will run (assumption E3):
    /// the backend reports it once no rank of the group runs any of them, and the later ones need
    /// no report (one changes nothing). Every step in flight on the group is lost.
    pub fn lost(self) -> Input {
        Input::Lost(Lost { launch: self.launch })
    }
}

impl Seal {
    pub fn request(&self) -> RequestId {
        self.request
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    pub fn group(&self) -> GroupId {
        self.group
    }

    /// `(context, index)` of each private block to seal.
    pub fn blocks(&self) -> &Vec<(usize, usize)> {
        &self.blocks
    }
}

impl Publish {
    pub fn request(&self) -> RequestId {
        self.request
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    pub fn group(&self) -> GroupId {
        self.group
    }

    /// `(context, index, key)` of each block to publish.
    pub fn blocks(&self) -> &Vec<(usize, usize, BlockKey)> {
        &self.blocks
    }

    /// The positions each block holds when it is a tail (fewer than a block); `None` for the full
    /// blocks and snapshots a committed step fills.
    pub fn tokens(&self) -> Option<usize> {
        self.tokens
    }

    /// The pool published the blocks under the identities `ids`, one per block in order; a block
    /// with no identity was not published.
    pub fn learned(self, ids: Vec<usize>) -> Input {
        let mut blocks: Vec<(usize, BlockKey)> = Vec::new();
        let mut keys = self.blocks;
        while keys.len() > ids.len()
            decreases keys@.len(),
        {
            let _ = keys.pop();
        }
        let n = keys.len();
        let mut i: usize = n;
        while i > 0
            invariant
                i <= n,
                n <= ids@.len(),
                keys@.len() == i,
            decreases i,
        {
            i -= 1;
            match keys.pop() {
                Some((_, _, key)) => blocks.push((ids[i], key)),
                None => {},
            }
        }
        Input::Learned(Learned { group: self.group, blocks })
    }
}

impl Map {
    pub fn request(&self) -> RequestId {
        self.request
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    pub fn group(&self) -> GroupId {
        self.group
    }

    /// The request's committed prefix when the map is of its admission.
    pub fn prefix(&self) -> usize {
        self.prefix
    }

    /// The deepest block-aligned depth inside the request's record its group holds the blocks of
    /// every appended context without a window below, at least the block `prefix` starts in:
    /// deeper than `prefix` when the group holds no snapshot of an overwritten context or no
    /// blocks of a windowed context there, so the positions from `prefix` up to it are computed
    /// again for those alone. A step that ends there leaves the snapshot and the windowed blocks,
    /// which a later request sharing those positions starts from.
    pub fn reach(&self) -> usize {
        self.reach
    }

    pub fn blocks(&self) -> &Vec<(usize, usize, Key)> {
        &self.blocks
    }

    pub fn live(&self) -> &Vec<usize> {
        &self.live
    }

    /// `(context, index, digest)` of each private block an admission fills with a copy of the
    /// tail under the digest: the pool clones the tail into the request's pages there.
    pub fn cloned(&self) -> &Vec<(usize, usize, Key)> {
        &self.cloned
    }
}

impl Migrate {
    pub fn request(&self) -> RequestId {
        self.request
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    /// The group the request leaves.
    pub fn from(&self) -> GroupId {
        self.from
    }

    /// The group the request's later steps run on.
    pub fn to(&self) -> GroupId {
        self.to
    }

    /// The digests of the shared blocks copied to [`Migrate::to`].
    pub fn copied(&self) -> &Vec<Key> {
        &self.copied
    }

    /// The pool copied the request's cells and published the copied shared blocks in
    /// [`Migrate::to`] under the identities `ids`, one per digest of [`Migrate::copied`] in
    /// order; a block with no identity is not held there.
    pub fn migrated(self, ids: Vec<usize>) -> Input {
        let mut blocks: Vec<(usize, Key)> = Vec::new();
        let mut keys = self.copied;
        while keys.len() > ids.len()
            decreases keys@.len(),
        {
            let _ = keys.pop();
        }
        let n = keys.len();
        let mut i: usize = n;
        while i > 0
            invariant
                i <= n,
                n <= ids@.len(),
                keys@.len() == i,
            decreases i,
        {
            i -= 1;
            match keys.pop() {
                Some(key) => blocks.push((ids[i], key)),
                None => {},
            }
        }
        Input::Migrated(Migrated { group: self.to, blocks })
    }
}

/// One pool identity per digest, in order (fewer identities: the rest were not loaded).
fn bind_ids(digests: Vec<Key>, ids: Vec<usize>) -> Vec<(usize, Key)> {
    let mut blocks: Vec<(usize, Key)> = Vec::new();
    let mut keys = digests;
    while keys.len() > ids.len()
        decreases keys@.len(),
    {
        let _ = keys.pop();
    }
    let n = keys.len();
    let mut i: usize = n;
    while i > 0
        invariant
            i <= n,
            n <= ids@.len(),
            keys@.len() == i,
        decreases i,
    {
        i -= 1;
        match keys.pop() {
            Some(key) => blocks.push((ids[i], key)),
            None => {},
        }
    }
    blocks
}

impl Lend {
    pub fn request(&self) -> RequestId {
        self.request
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    pub fn group(&self) -> GroupId {
        self.group
    }

    /// The positions lent, `[0, through)`: the request's committed positions.
    pub fn through(&self) -> usize {
        self.through
    }

    /// Whether a drain lends the request ([`Input::Drain`] with `lend`), not a P/D handoff
    /// ([`Input::Lend`]): the request continues on the replica that serves next.
    pub fn drains(&self) -> bool {
        self.drain
    }

    /// The other host holds its copy: the request ends here ([`End::Handed`]).
    pub fn taken(self) -> Input {
        Input::Lent(Lent { request: self.request, slot: self.slot, taken: true })
    }

    /// The other host took no copy: the request runs on here.
    pub fn refused(self) -> Input {
        Input::Lent(Lent { request: self.request, slot: self.slot, taken: false })
    }
}

impl Import {
    pub fn request(&self) -> RequestId {
        self.request
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    pub fn group(&self) -> GroupId {
        self.group
    }

    /// The positions the other host computed and the pool fills, `[base, top)`.
    pub fn positions(&self) -> (usize, usize) {
        (self.base, self.top)
    }

    /// Per appended context, the position through which its pages must be placed
    /// (`(context, through)`).
    pub fn reserve(&self) -> &Vec<(usize, usize)> {
        &self.reserve
    }

    /// The pool placed and filled the positions: `tokens` are the tokens the other host
    /// committed past the record (the token it sampled when `top` is the prompt's length, else
    /// none), and `adopted` names any appended-context block ranges the pool already holds shared
    /// in place (via `Take`) so duplicate cells count as shared holders directly in `Contexts`.
    pub fn imported(self, tokens: Vec<Token>, adopted: Vec<CellRange>) -> Input {
        Input::Imported(Imported {
            request: self.request,
            slot: self.slot,
            top: self.top,
            tokens: Some(tokens),
            adopted,
        })
    }

    /// The pool could not place or fill the positions: the request computes them here.
    pub fn failed(self) -> Input {
        Input::Imported(Imported {
            request: self.request,
            slot: self.slot,
            top: self.top,
            tokens: None,
            adopted: Vec::new(),
        })
    }
}

impl Return {
    pub fn request(&self) -> RequestId {
        self.request
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    pub fn group(&self) -> GroupId {
        self.group
    }

    /// The pool answered the return, whatever its answer: the lend no longer waits for this
    /// request, which computes its positions here.
    pub fn returned(self) -> Input {
        Input::Returned(Returned { request: self.request, slot: self.slot })
    }
}

impl Load {
    /// The load of the tier's blocks `blocks` (`(context, index, digest)`) into `group` that
    /// `request`, in `slot`, waits for.
    pub(crate) fn new(request: RequestId, slot: usize, group: GroupId, blocks: Vec<(usize, usize, Key)>) -> Load {
        let mut digests: Vec<Key> = Vec::new();
        let mut i: usize = 0;
        while i < blocks.len()
            decreases blocks@.len() - i,
        {
            digests.push(blocks[i].2);
            i += 1;
        }
        Load { request, slot, group, digests, blocks }
    }

    pub fn request(&self) -> RequestId {
        self.request
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    /// The group the blocks are loaded into.
    pub fn group(&self) -> GroupId {
        self.group
    }

    /// The digests of the tier's blocks to load.
    pub fn digests(&self) -> &Vec<Key> {
        &self.digests
    }

    /// The cell of the request's table each block maps once loaded: `(context, index, digest)`,
    /// in the order of [`Load::digests`] (block `index` of an appended context, the snapshot at
    /// depth `(index + 1) * B` of an overwritten one, as [`Map`] names them).
    pub fn blocks(&self) -> &Vec<(usize, usize, Key)> {
        &self.blocks
    }

    /// The pool loaded the blocks into the group under the identities `ids`, one per digest in
    /// order; a digest with no identity was not loaded.
    pub fn loaded(self, ids: Vec<usize>) -> Input {
        Input::Loaded(Loaded { request: Some(self.request), group: self.group, blocks: bind_ids(self.digests, ids) })
    }
}

impl List {
    pub fn request(&self) -> RequestId {
        self.request
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    /// The group whose shared blocks the pool lists.
    pub fn group(&self) -> GroupId {
        self.group
    }

    /// The pool holds the shared blocks `blocks` in the group: `(identity, digest, context,
    /// form)` each, the identity the backend names the block by in [`Reclaim`] and [`Publish`]'s
    /// answers. Its host tier holds the blocks `tiered`, which it can load into the group:
    /// `(digest, context, form)` each, never a tail; the request waits for those that let it
    /// start deeper ([`Load`]).
    pub fn listed(self, blocks: Vec<(usize, Key, usize, KeyForm)>, tiered: Vec<(Key, usize, KeyForm)>) -> Input {
        Input::Listed(Listed { request: self.request, group: self.group, blocks, tiered })
    }
}

impl Prefetch {
    /// The group the blocks are loaded into.
    pub fn group(&self) -> GroupId {
        self.group
    }

    /// The digests of the tier's blocks to load.
    pub fn digests(&self) -> &Vec<Key> {
        &self.digests
    }

    /// The pool loaded the blocks into the group under the identities `ids`, one per digest in
    /// order; a digest with no identity was not loaded.
    pub fn loaded(self, ids: Vec<usize>) -> Input {
        Input::Loaded(Loaded { request: None, group: self.group, blocks: bind_ids(self.digests, ids) })
    }
}

impl Store {
    /// The group whose block is copied.
    pub fn group(&self) -> GroupId {
        self.group
    }

    /// The pool's identity of the block.
    pub fn block(&self) -> usize {
        self.block
    }

    /// The digest the tier keeps the copy under.
    pub fn digest(&self) -> Key {
        self.digest
    }

    /// Whether the block leaves its group once stored (a demotion).
    pub fn demotes(&self) -> bool {
        self.demote
    }

    /// The tier holds the block's copy.
    pub fn stored(self) -> Input {
        Input::Stored(Stored { block: self.block, demote: self.demote })
    }
}

impl Release {
    pub fn request(&self) -> RequestId {
        self.request
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    pub fn group(&self) -> GroupId {
        self.group
    }

    pub fn cells(&self) -> &Vec<(usize, usize)> {
        &self.cells
    }
}

impl Reclaim {
    pub fn block(&self) -> usize {
        self.block
    }

    pub fn granted(&self) -> bool {
        self.granted
    }

    pub fn group(&self) -> Option<usize> {
        self.group
    }
}

impl Admit {
    pub fn request(&self) -> RequestId {
        self.request
    }
}

impl Emit {
    pub fn request(&self) -> RequestId {
        self.request
    }

    pub fn event(&self) -> &Event {
        &self.event
    }

    pub fn into_event(self) -> Event {
        self.event
    }
}

impl Forget {
    pub fn request(&self) -> RequestId {
        self.request
    }
}

// ---------------------------------------------------------------------------
// The machine's state
// ---------------------------------------------------------------------------

/// What `Serving` keeps of the request in one `Contexts` slot.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) id: RequestId,
    pub(crate) group: GroupId,
    /// The positions a step stages from the host: the prompt's, or the record's when the request
    /// was last resumed.
    pub(crate) prompt: usize,
    /// Deepest block-aligned appended-context prefix reach reported by `Contexts::Admitted` on the
    /// most recent admission or resumption (`0` when none). Used together with `prompt` and
    /// `checkpoint_interval` by [`should_snapshot`] so branch-point splits take a snapshot.
    pub(crate) reach: usize,
    /// Periodic overwritten-context checkpoint interval (in token positions, `>= 1`) active for
    /// this request's current in-flight step(s), captured from [`Serving::checkpoint_interval`] on
    /// admission, resumption, or at an idle step boundary so `Grow` and `Commit` never disagree
    /// across a live retune.
    pub(crate) checkpoint_interval: usize,
    /// Why the record ended, once it did.
    pub(crate) ended: Option<End>,
    /// Whether the request's newest `Contexts` step is a reservation of the pending answer, not
    /// yet launched.
    pub(crate) reserved: bool,
    /// Launched rows of the request whose batch has not ended.
    pub(crate) rows: usize,
    /// The open `Next` question, by number.
    pub(crate) question: Option<u64>,
    /// `(computed, in_flight)` when the model was last asked.
    pub(crate) asked_at: (usize, usize),
    /// The function the model stated for the request's next step.
    pub(crate) function: u32,
    /// Cells the request released while launched rows of it still ran, or while a copy of its
    /// positions between hosts ran: released once they end.
    pub(crate) deferred: Vec<(usize, usize)>,
    /// A copy of the request's positions between hosts the pool performs ([`Lend`],
    /// [`Import`]), until its end arrives.
    pub(crate) handoff: Option<Handoff>,
    /// A reservation of the request withdrawn before the pool answered its [`Grow`], until that
    /// answer arrives.
    pub(crate) unanswered: Option<Unanswered>,
    /// The `(context, index)` cells a commit emptied that only the request's reservation of the
    /// pending answer made private, whose [`Grow`] the pool had not answered when the commit
    /// landed. The pool holds their blocks from the moment it takes that `Grow` until it answers,
    /// and gives them up if it answers short: they are released once the answer states the
    /// reservation placed, forgotten if it states it short, and handed to [`Unanswered`] if the
    /// reservation is withdrawn first. Non-empty only while the request's newest step is that
    /// unplaced reservation (`reserved`), so no step of the request reserves a cell of them
    /// before the answer and the release that follows a placed answer frees no cell a step
    /// holds. An ended request's are forgotten with it: its owner's detachment frees them.
    pub(crate) held: Vec<(usize, usize)>,
    /// A lending drain's deadline passed while the request ran: the model is asked nothing more
    /// about it and the scheduler holds no positions for it, so it lends ([`Lend::drains`]) once
    /// its steps in flight landed.
    pub(crate) lend_due: bool,
    /// Parked out of decision candidates (or awaiting target-arena room for its pending import)
    /// after a shortage found no immediate relief.
    pub(crate) shortage_wait: bool,
    /// Saved scheduler demand restored when [`Input::WakeShortage`] wakes a parked request.
    pub(crate) deferred_pending: u32,
    /// Whether this request arrived as a continuation carrying a handoff import.
    pub(crate) is_continuation: bool,
    /// Whether a pending import (`handoff == Some(Handoff::Import)`) is currently submitted to the
    /// buffer pool.
    pub(crate) import_submitted: bool,
    /// Imported position reach (`through`) used to prioritize most-progressed pending imports.
    pub(crate) import_top: usize,
    /// `Contexts`'s committed position (`n`) recorded when the request ended, before
    /// `Contexts::discard` zeroes `context.n`: preserved until `Forget` so queued rows of an
    /// ended request restate against the exact position `Contexts` published and released blocks
    /// around rather than `Requests`'s stop-truncated `rec_pos`.
    pub(crate) committed: usize,
}

impl Entry {
    /// The request's progress past its committed positions is gone (it was preempted, a fault
    /// of its group dropped its steps, or it ended): no question about it is open, the model is
    /// asked again whatever it was asked before, and neither a shortage park, the demand that
    /// park saved nor a submission of a pending import outlives it.
    pub(crate) fn restart(&mut self)
        ensures
            final(self).id == old(self).id,
            final(self).group == old(self).group,
            final(self).prompt == old(self).prompt,
            final(self).ended == old(self).ended,
            final(self).reserved == old(self).reserved,
            final(self).rows == old(self).rows,
            final(self).handoff == old(self).handoff,
            final(self).unanswered == old(self).unanswered,
            final(self).lend_due == old(self).lend_due,
            final(self).committed == old(self).committed,
            final(self).question is None,
            !final(self).shortage_wait,
    {
        self.question = None;
        self.asked_at = (usize::MAX, usize::MAX);
        self.shortage_wait = false;
        self.deferred_pending = 0;
        self.import_submitted = false;
    }
}

/// A withdrawn reservation whose [`Grow`] the pool has not answered. The pool holds the blocks
/// of a `Grow` in the request's table from the moment it takes it, and gives them up if it
/// answers short: the cells only that reservation reserved are released once the answer states
/// them placed, and forgotten if it states the reservation short. Until then the request takes
/// no step (the scheduler holds no position for it and the model's answers state none),
/// resumption, move or copy between hosts, whose positions the answer could still change. With
/// the answer the model is asked again for its next step, over the functions served then.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Unanswered {
    /// The position through which the reservation asked for pages (its [`Grow`]'s `top`), which
    /// the pool's answer names.
    pub(crate) through: usize,
    /// The `(context, index)` cells only the reservation reserved.
    pub(crate) cells: Vec<(usize, usize)>,
}

/// A copy of a request's positions between hosts (P/D disaggregation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Handoff {
    /// The request's positions are lent to another host.
    Lend,
    /// The request imports positions another host computed: its reservation is that host's
    /// step.
    Import,
    /// The request gives back a lend it imports nothing of.
    Return,
}

/// A work of the pending answer, as its row will launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Planned {
    pub(crate) group: GroupId,
    pub(crate) row: LaunchRow,
}

/// Rolling-wave lending drain state carried on [`Serving`].
#[derive(Debug)]
pub(crate) struct WaveDrain {
    /// Requests currently selected by the rolling-wave lending drain (held awaiting idle,
    /// lending, or handed off and awaiting [`Input::LendReturned`]). Pairwise distinct
    /// (`LendAtMostOnce`).
    pub(crate) active: Vec<RequestId>,
    /// Number of rolling-wave lends whose pool lend returned ([`Input::LendReturned`]); once
    /// `>= 1` and `max == 0`, wave concurrency widens from `1` (Wave 1 seed) to `2`.
    pub(crate) done: usize,
    /// Optional explicit wave width bound (`0` uses the default `1 -> 2` ramp; `>= 1` permits up
    /// to `max` concurrent lends from Wave 1). Always `0` outside a rolling-wave lending drain.
    pub(crate) max: usize,
}

/// One queued or in-progress bulk catalogue/tier task held inside [`Serving`].
#[derive(Debug)]
pub(crate) enum PendingWork {
    /// Bulk `Input::Learned` (`blocks` popped from the back).
    LearnBlocks {
        group: GroupId,
        blocks: Vec<(usize, BlockKey)>,
    },
    /// Bulk `Input::Listed` (`request: Some(_)`) or `Input::Catalogued` (`request: None`).
    LearnCatalogue {
        group: GroupId,
        request: Option<RequestId>,
        blocks: Vec<(usize, Key, usize, KeyForm)>,
        tiered: Vec<(Key, usize, KeyForm)>,
    },
    /// Bulk `Input::ForgetTier`.
    ForgetTier {
        digests: Vec<Key>,
    },
    /// Bulk `Input::Migrated` (`blocks[next..]` scanned forward without reordering).
    MigrateBlocks {
        group: GroupId,
        blocks: Vec<(usize, Key)>,
        next: usize,
    },
    /// Bulk `Input::Loaded` (`blocks` popped from the back; admits `request` once empty).
    LoadBlocks {
        group: GroupId,
        request: Option<RequestId>,
        blocks: Vec<(usize, Key)>,
    },
}

/// The serving machine of one scheduler.
#[derive(Debug)]
pub struct Serving {
    pub(crate) requests: Requests,
    pub(crate) contexts: Contexts,
    pub(crate) scheduler: Scheduler,
    /// Per `Contexts` slot, the request that holds it.
    pub(crate) entries: Vec<Option<Entry>>,
    /// The slot of each request `Serving` holds.
    pub(crate) ids: DenseMap<RequestId, usize>,
    /// The accepted answer whose reservations the pool has not all answered: its batches, and its
    /// works as their rows will launch.
    pub(crate) pending: Option<(Vec<Batch>, Vec<Planned>)>,
    /// The rows set aside from an answer ([`Input::Defer`]): each one's work, as its batch named
    /// it, its row, and the positions the model stated for the request's next step, which the
    /// scheduler holds again as the row rejoins (it holds none meanwhile, so no decision picks the
    /// request). Each keeps its reservation, whose `Grow` the pool has not answered when it is set
    /// aside.
    pub(crate) aside: Vec<(Work, Planned, u32)>,
    /// The overwritten contexts a commit snapshots at the block boundary it crosses.
    pub(crate) snapshots: Vec<usize>,
    /// Periodic overwritten-context checkpoint interval in token positions (`>= 1`). Commits of
    /// overwritten contexts take a snapshot at multiples of this interval, at the prompt's end and
    /// deepest reusable boundary, at a shared-prefix branch reach, and during decode.
    pub(crate) checkpoint_interval: usize,
    /// The number the next question is put under.
    pub(crate) asked: u64,
    /// Whether the scheduler admits nothing (it is draining).
    pub(crate) cordoned: bool,
    /// The time from which a draining scheduler evicts the requests it still runs.
    pub(crate) deadline: Option<u64>,
    /// Whether the drain lends the requests it still runs at its deadline instead of evicting
    /// them.
    pub(crate) lend: bool,
    /// Hard fallback deadline for a rolling-wave lending drain: while `Some(fb)` and `now < fb`,
    /// at most `spec_wave_limit()` requests are held/lent concurrently (`WaveWidthBound`); once
    /// `now >= fb`, all remaining running requests lend immediately (`DrainFinality`).
    pub(crate) fallback: Option<u64>,
    /// Rolling-wave lending drain progress and width bound.
    pub(crate) wave: WaveDrain,
    /// The time of the last [`Input::Tick`].
    pub(crate) now: u64,
    /// Inputs that answered or reported nothing `Serving` asked for, or that a machine refused.
    /// Each changed nothing of what it named.
    pub(crate) refused: u64,
    pub(crate) outputs: FifoQueue<Output>,
    /// Active bounded-step bulk catalogue/tier item being advanced across [`Self::step_pending`].
    pub(crate) active_work: Option<PendingWork>,
    /// FIFO queue of pending bounded-step bulk catalogue/tier items.
    pub(crate) pending_work: FifoQueue<PendingWork>,
    /// Number of entries currently shortage-parked (`e.shortage_wait`), for O(1) fast paths.
    pub(crate) shortage_waiting: usize,
    /// Number of live entries with a pending handoff import (`Handoff::Import`), for O(1) checks.
    pub(crate) pending_imports: usize,
    /// Number of live entries with no handoff and `!e.lend_due`, for O(1) wave-drain skip.
    pub(crate) unheld_live: usize,
    /// Number of live entries with no handoff, for O(1) lending-drain skip.
    pub(crate) unlent_live: usize,
}

/// Whether every request id in `s` appears at most once (`LendAtMostOnce` wave selection).
pub(crate) open spec fn seq_distinct_reqs(s: Seq<RequestId>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> (#[trigger] s[i]) != (#[trigger] s[j])
}

/// Maximum concurrent rolling-wave lends permitted before the hard fallback deadline:
/// `wave_max` when non-zero, otherwise `1` for Wave 1 (seeding cross-layout shared-prefix dedup)
/// and `2` for subsequent waves.
pub(crate) open spec fn spec_wave_limit_of(wave_done: usize, wave_max: usize) -> usize {
    if wave_max > 0 {
        wave_max
    } else if wave_done == 0 {
        1usize
    } else {
        2usize
    }
}

/// Opaque rolling-wave lending drain safety invariant parameterized only by the wave fields, so
/// transitions that do not touch wave state preserve `spec_wave_inv` by congruence without
/// unfolding `seq_distinct_reqs` or `spec_wave_limit_of` into Z3.
#[verifier::opaque]
pub(crate) open spec fn spec_wave_state_inv(
    cordoned: bool,
    lend: bool,
    fallback: Option<u64>,
    wave: WaveDrain,
) -> bool {
    &&& seq_distinct_reqs(wave.active@)
    &&& if cordoned && lend && fallback.is_some() {
        wave.active@.len() <= spec_wave_limit_of(wave.done, wave.max) as nat
    } else {
        wave.active@.len() == 0 && wave.done == 0 && wave.max == 0
    }
}

/// Weight 1 iff `e` is a shortage-parked entry.
pub(crate) open spec fn spec_is_shortage(e: Option<Entry>) -> nat {
    if e is Some && e.unwrap().shortage_wait { 1 } else { 0 }
}

/// Named weight function for `shortage_waiting` so Verus sees one syntactic `spec_fn`.
pub(crate) open spec fn spec_shortage_fn() -> spec_fn(Option<Entry>) -> nat {
    |e: Option<Entry>| spec_is_shortage(e)
}

/// Weight 1 iff `e` is a live entry with a pending handoff import.
pub(crate) open spec fn spec_is_pending_import(e: Option<Entry>) -> nat {
    if e is Some && e.unwrap().ended is None && e.unwrap().handoff == Some(Handoff::Import) { 1 } else { 0 }
}

/// Named weight function for `pending_imports`.
pub(crate) open spec fn spec_pending_import_fn() -> spec_fn(Option<Entry>) -> nat {
    |e: Option<Entry>| spec_is_pending_import(e)
}

/// Weight 1 iff `e` is a live entry with no handoff and `!e.lend_due`.
pub(crate) open spec fn spec_is_unheld_live(e: Option<Entry>) -> nat {
    if e is Some && e.unwrap().ended is None && e.unwrap().handoff is None && !e.unwrap().lend_due { 1 } else { 0 }
}

/// Named weight function for `unheld_live`.
pub(crate) open spec fn spec_unheld_live_fn() -> spec_fn(Option<Entry>) -> nat {
    |e: Option<Entry>| spec_is_unheld_live(e)
}

/// Weight 1 iff `e` is a live entry with no handoff.
pub(crate) open spec fn spec_is_unlent_live(e: Option<Entry>) -> nat {
    if e is Some && e.unwrap().ended is None && e.unwrap().handoff is None { 1 } else { 0 }
}

/// Named weight function for `unlent_live`.
pub(crate) open spec fn spec_unlent_live_fn() -> spec_fn(Option<Entry>) -> nat {
    |e: Option<Entry>| spec_is_unlent_live(e)
}

/// Opaque entry-count invariant: the four cached `usize` counters match `seq_sum` over `entries`,
/// parameterized only by those five values so transitions not touching `entries` preserve it by
/// congruence without unfolding into Z3.
#[verifier::opaque]
pub(crate) open spec fn spec_counts_inv(
    entries: Seq<Option<Entry>>,
    shortage_waiting: usize,
    pending_imports: usize,
    unheld_live: usize,
    unlent_live: usize,
) -> bool {
    &&& shortage_waiting as nat == crate::collections::seq_sum(entries, spec_shortage_fn())
    &&& pending_imports as nat == crate::collections::seq_sum(entries, spec_pending_import_fn())
    &&& unheld_live as nat == crate::collections::seq_sum(entries, spec_unheld_live_fn())
    &&& unlent_live as nat == crate::collections::seq_sum(entries, spec_unlent_live_fn())
}

/// A sequence of `{0, 1}` weights sums to at most its length.
proof fn lemma_seq_sum_le_len<V>(s: Seq<V>, f: spec_fn(V) -> nat)
    requires
        forall|x: V| #[trigger] f(x) <= 1,
    ensures
        crate::collections::seq_sum(s, f) <= s.len(),
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_seq_sum_le_len(s.drop_last(), f);
    }
}

/// The four `{0, 1}` entry flags tracked in [`spec_counts_inv`].
fn entry_flags(entry: &Option<Entry>) -> (res: (usize, usize, usize, usize))
    ensures
        res.0 as nat == spec_is_shortage(*entry),
        res.1 as nat == spec_is_pending_import(*entry),
        res.2 as nat == spec_is_unheld_live(*entry),
        res.3 as nat == spec_is_unlent_live(*entry),
{
    match entry {
        Some(e) => {
            let live = e.ended.is_none();
            let shortage: usize = if e.shortage_wait { 1 } else { 0 };
            let import: usize = if live && matches!(e.handoff, Some(Handoff::Import)) { 1 } else { 0 };
            let unlent: usize = if live && e.handoff.is_none() { 1 } else { 0 };
            let unheld: usize = if unlent == 1 && !e.lend_due { 1 } else { 0 };
            (shortage, import, unheld, unlent)
        },
        None => (0, 0, 0, 0),
    }
}

impl Serving {
    /// Maximum concurrent rolling-wave lends permitted before the hard fallback deadline.
    pub(crate) open spec fn spec_wave_limit(&self) -> usize {
        spec_wave_limit_of(self.wave.done, self.wave.max)
    }

    /// Rolling-wave lending drain safety invariant: `wave.active` holds distinct request ids
    /// (`LendAtMostOnce`), is empty outside a rolling-wave lending drain, and stays within
    /// `spec_wave_limit()` (`WaveWidthBound`).
    pub(crate) open spec fn spec_wave_inv(&self) -> bool {
        spec_wave_state_inv(self.cordoned, self.lend, self.fallback, self.wave)
    }

    /// Structural well-formedness: every machine's invariant, and the tables of `Serving`.
    pub open(crate) spec fn wf(&self) -> bool {
        &&& self.requests.inv()
        &&& self.contexts.inv()
        &&& self.scheduler.inv()
        &&& self.ids.wf()
        &&& self.outputs.wf()
        &&& self.pending_work.wf()
        &&& self.spec_wave_inv()
        &&& spec_counts_inv(
            self.entries@,
            self.shortage_waiting,
            self.pending_imports,
            self.unheld_live,
            self.unlent_live,
        )
    }

    /// What every input of `Serving` keeps: each machine stepped only through its own
    /// transitions, so each one's invariant holds after it.
    pub open(crate) spec fn spec_composed(pre: Serving, post: Serving) -> bool {
        &&& post.requests.inv()
        &&& post.contexts.inv()
        &&& post.scheduler.inv()
    }

    /// `post` is `pre` with nothing but its counters and its queued outputs changed.
    pub open(crate) spec fn spec_same_tables(pre: Serving, post: Serving) -> bool {
        &&& post.requests == pre.requests
        &&& post.contexts == pre.contexts
        &&& post.scheduler == pre.scheduler
        &&& post.entries@ == pre.entries@
        &&& post.ids == pre.ids
        &&& post.pending == pre.pending
        &&& post.aside@ == pre.aside@
        &&& post.snapshots@ == pre.snapshots@
    }

    /// Counts an input that changed nothing it named.
    fn refuse(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_same_tables(*old(self), *final(self)),
    {
        if self.refused < u64::MAX {
            self.refused = self.refused + 1;
        }
    }

    fn emit(&mut self, output: Output)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_same_tables(*old(self), *final(self)),
    {
        self.outputs.push_back(output);
    }

    /// The number of a new question.
    fn question(&mut self) -> (res: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_same_tables(*old(self), *final(self)),
    {
        let asked = self.asked;
        if self.asked < u64::MAX {
            self.asked = self.asked + 1;
        }
        asked
    }

    /// `post` is `pre` with nothing but its slots' entries, counters and queued outputs changed.
    pub open(crate) spec fn spec_same_machines(pre: Serving, post: Serving) -> bool {
        &&& post.requests == pre.requests
        &&& post.contexts == pre.contexts
        &&& post.scheduler == pre.scheduler
        &&& post.ids == pre.ids
        &&& post.pending == pre.pending
        &&& post.aside@ == pre.aside@
        &&& post.snapshots@ == pre.snapshots@
    }

    /// The slot of `request`, if `Serving` holds it.
    fn slot_of(&self, request: RequestId) -> (res: Option<usize>)
        requires
            self.wf(),
        ensures
            match res {
                Some(slot) => slot < self.entries@.len() && self.entries@[slot as int].is_some()
                    && slot < self.contexts.reqs@.len()
                    && self.ids.map_view().dom().contains(request)
                    && self.ids.map_view()[request] == slot,
                None => !self.spec_tables() || !self.ids.map_view().dom().contains(request),
            },
    {
        match self.ids.get(&request) {
            Some(slot) => {
                let slot = *slot;
                if slot < self.entries.len() && self.entries[slot].is_some() && slot < self.contexts.reqs.len() {
                    Some(slot)
                } else {
                    None
                }
            }
            None => None,
        }
    }

    /// Grows `self.entries` with `None` slots until `slot < self.entries.len()`.
    pub(crate) fn extend_entries(&mut self, slot: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            final(self).entries@.len() >= old(self).entries@.len(),
            slot < final(self).entries@.len(),
            final(self).entries@.len() <= if (slot as int) < old(self).entries@.len() {
                old(self).entries@.len() as int
            } else {
                slot as int + 1
            },
            forall|s: int| 0 <= s < old(self).entries@.len()
                ==> #[trigger] final(self).entries@[s] == old(self).entries@[s],
            forall|s: int| old(self).entries@.len() <= s < final(self).entries@.len()
                ==> (#[trigger] final(self).entries@[s]) is None,
    {
        while self.entries.len() <= slot
            invariant
                self.wf(),
                Self::spec_same_machines(*old(self), *self),
                self.entries@.len() >= old(self).entries@.len(),
                self.entries@.len() <= if (slot as int) < old(self).entries@.len() {
                    old(self).entries@.len() as int
                } else {
                    slot as int + 1
                },
                forall|s: int| 0 <= s < old(self).entries@.len()
                    ==> #[trigger] self.entries@[s] == old(self).entries@[s],
                forall|s: int| old(self).entries@.len() <= s < self.entries@.len()
                    ==> (#[trigger] self.entries@[s]) is None,
            decreases (slot as int) + 1 - self.entries@.len(),
        {
            let ghost before = self.entries@;
            self.entries.push(None);
            proof {
                reveal(spec_counts_inv);
                crate::collections::lemma_seq_sum_push(before, None, spec_shortage_fn());
                crate::collections::lemma_seq_sum_push(before, None, spec_pending_import_fn());
                crate::collections::lemma_seq_sum_push(before, None, spec_unheld_live_fn());
                crate::collections::lemma_seq_sum_push(before, None, spec_unlent_live_fn());
            }
        }
    }

    /// Takes the entry of `slot` out, leaving `None`, and updates the cached entry counters.
    fn take_entry(&mut self, slot: usize) -> (res: Option<Entry>)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
        ensures
            final(self).wf(),
            final(self).entries@.len() == old(self).entries@.len(),
            final(self).contexts == old(self).contexts,
            res == old(self).entries@[slot as int],
            final(self).entries@ == old(self).entries@.update(slot as int, None),
            Self::spec_same_machines(*old(self), *final(self)),
    {
        let ghost before = self.entries@;
        let mut entry: Option<Entry> = None;
        self.entries.set_and_swap(slot, &mut entry);
        let (ds, di, dh, dl) = entry_flags(&entry);
        proof {
            reveal(spec_counts_inv);
            crate::collections::lemma_seq_sum_at(before, slot as int, spec_shortage_fn());
            crate::collections::lemma_seq_sum_at(before, slot as int, spec_pending_import_fn());
            crate::collections::lemma_seq_sum_at(before, slot as int, spec_unheld_live_fn());
            crate::collections::lemma_seq_sum_at(before, slot as int, spec_unlent_live_fn());
            crate::collections::lemma_seq_sum_update(before, slot as int, None, spec_shortage_fn());
            crate::collections::lemma_seq_sum_update(before, slot as int, None, spec_pending_import_fn());
            crate::collections::lemma_seq_sum_update(before, slot as int, None, spec_unheld_live_fn());
            crate::collections::lemma_seq_sum_update(before, slot as int, None, spec_unlent_live_fn());
        }
        self.shortage_waiting -= ds;
        self.pending_imports -= di;
        self.unheld_live -= dh;
        self.unlent_live -= dl;
        entry
    }

    /// Puts `entry` back into `slot` and updates the cached entry counters.
    fn put_entry(&mut self, slot: usize, entry: Option<Entry>)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
        ensures
            final(self).wf(),
            final(self).entries@.len() == old(self).entries@.len(),
            final(self).contexts == old(self).contexts,
            final(self).entries@ == old(self).entries@.update(slot as int, entry),
            Self::spec_same_machines(*old(self), *final(self)),
    {
        let (ns, ni, nh, nl) = entry_flags(&entry);
        let ghost before = self.entries@;
        let ghost added = entry;
        let mut entry = entry;
        self.entries.set_and_swap(slot, &mut entry);
        let (os, oi, oh, ol) = entry_flags(&entry);
        proof {
            reveal(spec_counts_inv);
            crate::collections::lemma_seq_sum_at(before, slot as int, spec_shortage_fn());
            crate::collections::lemma_seq_sum_at(before, slot as int, spec_pending_import_fn());
            crate::collections::lemma_seq_sum_at(before, slot as int, spec_unheld_live_fn());
            crate::collections::lemma_seq_sum_at(before, slot as int, spec_unlent_live_fn());
            crate::collections::lemma_seq_sum_update(before, slot as int, added, spec_shortage_fn());
            crate::collections::lemma_seq_sum_update(before, slot as int, added, spec_pending_import_fn());
            crate::collections::lemma_seq_sum_update(before, slot as int, added, spec_unheld_live_fn());
            crate::collections::lemma_seq_sum_update(before, slot as int, added, spec_unlent_live_fn());
            lemma_seq_sum_le_len(self.entries@, spec_shortage_fn());
            lemma_seq_sum_le_len(self.entries@, spec_pending_import_fn());
            lemma_seq_sum_le_len(self.entries@, spec_unheld_live_fn());
            lemma_seq_sum_le_len(self.entries@, spec_unlent_live_fn());
        }
        self.shortage_waiting = (self.shortage_waiting - os) + ns;
        self.pending_imports = (self.pending_imports - oi) + ni;
        self.unheld_live = (self.unheld_live - oh) + nh;
        self.unlent_live = (self.unlent_live - ol) + nl;
    }
}

/// Whether a step covering `[base, through)` of a request whose staged prompt ends at `prompt`
/// (with prefix-cache appended reach `reach`) takes an overwritten recurrent-state checkpoint at
/// the last whole block boundary `boundary = (through / block_size) * block_size`:
///
/// - Never when `block_size == 0` or the step crosses no block boundary (`boundary == 0` or
///   `boundary <= base`).
/// - Always at or past the prompt's end (`through >= prompt`: final prompt checkpoint and decode
///   checkpoints, which the scheduler supersedes immediately so each decoding request keeps at
///   most one).
/// - At the prompt's deepest reusable block boundary `last = (prompt - 1) / block_size *
///   block_size` (for identical reissues when `prompt` is a multiple of `block_size`).
/// - At a shared-prefix branch boundary `reach` (`reach > 0 && boundary == reach`) where prompt
///   chunking split the step specifically to populate a missing overwritten snapshot.
/// - Whenever `boundary` is an exact multiple of `checkpoint_interval` (`>= 1`).
pub fn should_snapshot(
    base: usize,
    through: usize,
    prompt: usize,
    reach: usize,
    block_size: usize,
    checkpoint_interval: usize,
) -> bool {
    if block_size == 0 {
        return false;
    }
    let crossed = through / block_size;
    proof {
        assert((through / block_size) * block_size <= through) by (nonlinear_arith)
            requires block_size > 0;
    }
    let boundary = crossed * block_size;
    if boundary == 0 || boundary <= base {
        return false;
    }
    let interval = if checkpoint_interval == 0 { 1 } else { checkpoint_interval };
    if through >= prompt {
        return true;
    }
    if prompt > 0 {
        let prev = prompt - 1;
        proof {
            assert((prev / block_size) * block_size <= prev) by (nonlinear_arith)
                requires block_size > 0;
        }
        let last = (prev / block_size) * block_size;
        if last > 0 && boundary == last {
            return true;
        }
    }
    if reach > 0 && boundary == reach {
        return true;
    }
    boundary % interval == 0
}

/// `items` in the reverse order: popping the result yields them in their order.
pub(crate) fn reversed<T>(items: Vec<T>) -> (res: Vec<T>)
    ensures
        res@.len() == items@.len(),
        forall|i: int| 0 <= i < items@.len() ==> #[trigger] res@[i] == items@[items@.len() - 1 - i],
{
    let mut items = items;
    let mut out: Vec<T> = Vec::with_capacity(items.len());
    let ghost orig = items@;
    let ghost n = items@.len();
    while items.len() > 0
        invariant
            n == orig.len(),
            out@.len() + items@.len() == n,
            items@ =~= orig.subrange(0, items@.len() as int),
            forall|i: int| 0 <= i < out@.len() ==> #[trigger] out@[i] == orig[n - 1 - i],
        decreases items@.len(),
    {
        let ghost pre_items = items@;
        let ghost pre_out = out@;
        match items.pop() {
            Some(item) => {
                out.push(item);
                proof {
                    assert(items@ =~= orig.subrange(0, items@.len() as int));
                    assert(item == pre_items.last());
                    assert(item == orig[n - 1 - pre_out.len()]);
                }
            },
            None => {},
        }
    }
    out
}

/// Whether `inputs` are rows of a prompt of `len` positions, in order: each takes at least one
/// row, and starts at or past the end of the one before it.
fn inputs_within(inputs: &Vec<Placeholder>, len: usize) -> bool {
    let mut end: usize = 0;
    let mut i: usize = 0;
    while i < inputs.len()
        invariant
            i <= inputs@.len(),
        decreases inputs@.len() - i,
    {
        let p = &inputs[i];
        if p.length == 0 || p.offset < end || p.offset > len || p.length > len - p.offset {
            return false;
        }
        end = p.offset + p.length;
        i += 1;
    }
    true
}

/// The inputs of `inputs` some row of which lies in the positions `[base, top)`, in order.
fn encodes_of(inputs: &Vec<Placeholder>, base: usize, top: usize) -> Vec<Placeholder> {
    let mut out: Vec<Placeholder> = Vec::new();
    let mut i: usize = 0;
    while i < inputs.len()
        invariant
            i <= inputs@.len(),
        decreases inputs@.len() - i,
    {
        let p = inputs[i];
        // The end of the input's rows, saturated (an arrival's inputs end within its prompt).
        let end = if p.length > usize::MAX - p.offset { usize::MAX } else { p.offset + p.length };
        if p.offset < top && base < end {
            out.push(p);
        }
        i += 1;
    }
    out
}

/// Dimensions and context declarations configuring a [`Serving`] machine.
#[derive(Debug, PartialEq, Eq)]
pub struct ServingConfig {
    pub groups: u32,
    pub budget: Budget,
    pub stall: u32,
    pub block_size: usize,
    pub max_len: usize,
    pub max_bound: usize,
    pub decls: Vec<ContextDecl>,
    pub snapshots: Vec<usize>,
    pub computation: Key,
}

impl Serving {
    /// A serving machine over `config.groups` groups within `config.budget`, holding contexts of
    /// `config.decls` in blocks of `config.block_size` positions for requests of at most
    /// `config.max_len` positions, `config.stall` the steps a ready request may be passed over. A
    /// request has at most `config.budget.call_window` steps in flight, each of at most
    /// `config.max_bound` positions; `config.snapshots` names the overwritten contexts a commit
    /// snapshots at a block boundary, and `config.computation` identifies the initial numerical
    /// computation for block keys. `None` when a dimension is `0` or a declaration is one the
    /// context layer cannot run.
    pub fn try_new(config: ServingConfig) -> (res: Option<Serving>)
        ensures
            match res {
                Some(s) => s.wf(),
                None => true,
            },
    {
        let groups = config.groups;
        let budget = config.budget;
        let stall = config.stall;
        let block_size = config.block_size;
        let max_len = config.max_len;
        let max_bound = config.max_bound;
        let decls = config.decls;
        let snapshots = config.snapshots;
        let computation = config.computation;
        if groups == 0 || budget.call_window == 0 {
            return None;
        }
        let window = budget.call_window as usize;
        let contexts = match Contexts::try_new(block_size, max_len, max_bound, window, decls, groups as usize, computation) {
            Some(c) => c,
            None => return None,
        };
        let mut ranks: Vec<u32> = Vec::new();
        ranks.push(0);
        let requests = Requests::from_ranks(ranks, window);
        let scheduler = Scheduler::new(groups, budget, stall);
        proof {
            reveal(spec_wave_state_inv);
            reveal(spec_counts_inv);
        }
        Some(Serving {
            requests,
            contexts,
            scheduler,
            entries: Vec::new(),
            ids: DenseMap::new(),
            pending: None,
            aside: Vec::new(),
            snapshots,
            checkpoint_interval: 1,
            asked: 0,
            cordoned: false,
            deadline: None,
            lend: false,
            fallback: None,
            wave: WaveDrain {
                active: Vec::new(),
                done: 0,
                max: 0,
            },
            now: 0,
            refused: 0,
            outputs: FifoQueue::new(),
            active_work: None,
            pending_work: FifoQueue::new(),
            shortage_waiting: 0,
            pending_imports: 0,
            unheld_live: 0,
            unlent_live: 0,
        })
    }
}

} // verus!
