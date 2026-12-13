//! Verified queue-pair ordering, fencing, stamping, and completion-tracking state machine.
//!
//! [`QueueOrder`] consolidates every protocol-advancing ordering state previously tracked inside
//! the engine scheduler's queue-pair wrapper (`backends/engine/src/scheduler/queue.rs`):
//!
//! - **Owner attachment & slot tracking**: `owners` (`owner -> (group, slot)`) and `unmapped`
//!   (completions buffered before `Attached` arrives).
//! - **Per-owner causal ordering**: `behind_grows` (`Release`/`Lend` and subsequent owner
//!   requests waiting for unanswered `Grow`s), `stamping` (requests handed to workers for batch
//!   stamps plus their `following` chains), and `Detach` flushing `behind_grows` ahead of itself.
//! - **Global eviction / target fences**: `behind_stamps` (`Evict`/`SetTarget` waiting behind
//!   in-flight stamps and `behind_grows`) and `cold_evicts` (cross-lane Hot->Cold fence for
//!   maintenance evictions).
//! - **Dual-lane held & outstanding queues**: `held_hot`, `held_cold`, `outstanding`,
//!   `unanswered_items` (multi-item `Grow` partial responses), and monotonic `next_submission`.
//! - **Superseded-entry filtering**: `given_up` records and pruning against earliest outstanding
//!   request per owner.
//! - **Copy & fill tracking**: `filling` (Clone/Load copy -> owner) and `copies` (in-flight
//!   copies with optional nanosecond deadlines for timeout give-up).
//!
//! Every state mutation passes exclusively through [`Machine::take`]; all fields and internal
//! mutators are private, leaving only [`Machine::take`], [`Machine::next`], and read-only
//! accessors public.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::machine::Machine;

verus! {

/// Submission lane for queue-pair traffic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderLane {
    Hot,
    Cold,
}

/// Positions a written or queued request takes away from its owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TakeAway {
    /// Takes no entries away.
    None,
    /// Takes `[from, to)` of context class `class`.
    Range { class: u8, from: u32, to: u32 },
    /// Takes every position of the owner (`Lend` or `Detach`).
    All,
}

impl TakeAway {
    /// Whether this take-away covers position `at` of context class `class`.
    pub fn names(&self, class: u8, at: u32) -> (res: bool) {
        match *self {
            TakeAway::None => false,
            TakeAway::All => true,
            TakeAway::Range { class: of, from, to } => of == class && from <= at && at < to,
        }
    }

    /// Whether this take-away removes at least some entries.
    pub open spec fn spec_is_some(self) -> bool {
        !matches!(self, TakeAway::None)
    }

    /// Runtime check matching [`Self::spec_is_some`].
    pub fn is_some(&self) -> (res: bool)
        ensures
            res == self.spec_is_some(),
    {
        !matches!(*self, TakeAway::None)
    }
}

/// Copy-protocol role of a submitted request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyKind {
    None,
    Store { group: u32 },
    OwnerCopy { owner: u64 },
    SwapOut,
    Finish { copy: u64 },
}

/// Protocol classification of a queue-pair request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestKind {
    Attach { owner: u64, group: u32 },
    Detach { owner: u64 },
    Release,
    Lend,
    Commit,
    Grow,
    Evict,
    SetTarget,
    ReplyOrMoved,
    Other,
}

/// Protocol metadata for one request payload owned by the queue-pair shell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryMeta {
    pub kind: RequestKind,
    pub owner: Option<u64>,
    pub allow_stamp: bool,
    pub take_away: TakeAway,
    pub grow_owners: Vec<u64>,
    pub copy_kind: CopyKind,
}

impl EntryMeta {
    /// Whether this request gives up blocks its owner holds (`Release` or `Lend`) and must wait
    /// behind unanswered `Grow`s of that owner.
    pub fn gives_up(&self) -> bool {
        matches!(self.kind, RequestKind::Release | RequestKind::Lend)
    }

    /// Whether this request requires worker stamping before reaching the pool.
    pub fn needs_stamp(&self) -> bool {
        self.allow_stamp
            && matches!(
                self.kind,
                RequestKind::Release
                    | RequestKind::Commit
                    | RequestKind::Lend
                    | RequestKind::Detach { .. }
            )
    }

    /// Whether this request must wait behind in-flight stamps and `behind_grows`.
    pub fn waits_behind_stamps(&self) -> bool {
        matches!(self.kind, RequestKind::Evict | RequestKind::SetTarget)
    }

    /// Whether this request is an `Evict`.
    pub fn is_evict(&self) -> bool {
        matches!(self.kind, RequestKind::Evict)
    }

    /// Whether this request is a `Reply` or `Moved` (owes zero completion-queue bytes).
    pub fn is_reply(&self) -> (res: bool)
        ensures
            res <==> match self.kind {
                RequestKind::ReplyOrMoved => true,
                _ => false,
            },
    {
        matches!(self.kind, RequestKind::ReplyOrMoved)
    }

    /// Whether this request's completion outlives its owner's `Detach`.
    pub fn outlives_owner(&self) -> bool {
        matches!(self.kind, RequestKind::Commit | RequestKind::Detach { .. })
    }

    /// Whether this request is a `Release` or `Detach`.
    pub fn is_release_or_detach(&self) -> bool {
        matches!(self.kind, RequestKind::Release | RequestKind::Detach { .. })
    }

    /// Whether this request is a `Detach`.
    pub fn is_detach(&self) -> bool {
        matches!(self.kind, RequestKind::Detach { .. })
    }

    /// Whether this request is a `Grow` naming `owner`.
    fn grows_owner(&self, owner: u64) -> bool {
        if !matches!(self.kind, RequestKind::Grow) {
            return false;
        }
        vec_contains_u64(&self.grow_owners, owner)
    }
}

/// One returned request in a [`OrderInput::StampsReturned`] batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReturnedStampItem {
    /// Matched an in-flight stamp entry by its monotonic stamp key.
    Matched { key: u64 },
    /// Did not match any in-flight stamp (e.g. a worker-originated `Moved` or `Finish`).
    Unmatched { meta: EntryMeta },
}

/// Protocol classification of a decoded solicited completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionKind {
    /// Intermediate `Completion::Followed { done: false }` (request remains outstanding).
    FollowedProgress,
    /// `Completion::Place { owner, .. }`.
    Place { owner: u64 },
    /// `Completion::Shortage { owner, .. }`.
    Shortage { owner: Option<u64> },
    /// `Completion::Committed`.
    Committed,
    /// `Completion::Attached { slot }`.
    Attached { slot: u32 },
    /// `Completion::Refused`.
    Refused,
    /// `Completion::Copy { group, .. }` with precomputed nanosecond deadline (if configured).
    Copy { group: u32, deadline_ns: Option<u64> },
    /// `Completion::Cloned | Loaded | Duplicate` (`ok: true`) or other finish status (`ok: false`).
    CopyFinished { ok: bool },
    /// Any other completion (`Done`, `Pinned`, `Taken`, `Imported`, `Resized`, `Evicted`, etc.).
    Other,
}

/// All inputs accepted by [`QueueOrder`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OrderInput {
    /// Submit a request through the full ordering protocol on `lane`.
    /// When `direct_cold` is true (`submit_cold`), it goes straight to `held_cold` without fencing.
    Submit {
        meta: EntryMeta,
        lane: OrderLane,
        direct_cold: bool,
    },
    /// Deliver a batch of requests returned by worker stamping (preserving interleaving with any
    /// unmatched worker-originated requests).
    StampsReturned {
        items: Vec<ReturnedStampItem>,
    },
    /// Coalesce `absorbed_entry` (a held `Grow`) into `target_entry` (an earlier held `Grow`),
    /// updating `target_entry`'s owner list.
    MergeHeldGrow {
        target_entry: u64,
        absorbed_entry: u64,
        new_owners: Vec<u64>,
    },
    /// Remove held/fenced `Evict` entries whose key lists became empty after cancellation.
    CancelHeldEvicts {
        dropped: Vec<u64>,
    },
    /// Advance `behind_grows` and `behind_stamps` before posting queued requests to the rings.
    PreparePost,
    /// Record that held `entry` on `lane` was written to the submission ring under the current
    /// `next_submission` with worst-case completion footprint `response_bytes`.
    CommitPosted {
        lane: OrderLane,
        entry: u64,
        response_bytes: u64,
    },
    /// Advance `cold_evicts` whose hot-lane take-away fence has passed onto `held_cold`.
    FenceColdEvicts,
    /// Record an unsolicited (`RequestId(0)`) completion (clears `last_completion_lane`).
    UnsolicitedCompletion,
    /// Process a solicited completion for submission `number`.
    Complete {
        number: u64,
        kind: CompletionKind,
    },
    /// Buffer a mapping for an owner whose `Attached` has not arrived yet.
    BufferUnmapped {
        owner: u64,
    },
    /// Prune obsolete `given_up` entries after mapping a completion.
    PruneGivenUp,
    /// Forget `owner` after its lend took effect (discarding any buffered unmapped completions).
    Lent {
        owner: u64,
    },
    /// Give up every in-flight copy whose deadline is `<= now_ns`.
    TickCopies {
        now_ns: u64,
    },
}

/// Protocol decisions emitted by [`QueueOrder`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OrderOutput {
    /// Entry ID allocated for the submitted (or unmatched stamped) payload.
    Stored {
        entry: u64,
    },
    /// Hand payload `entry` to `group`'s workers for batch stamping.
    SendStamp {
        group: u32,
        entry: u64,
    },
    /// Construct and hand `Request::Finish { copy, ok: false }` to `group`'s workers under `entry`.
    SendGiveUpCopyStamp {
        entry: u64,
        copy: u64,
        group: u32,
        owner: Option<u64>,
    },
    /// Coalesce adjacent compatible `Grow` entries in `held_hot[from..]`.
    CoalesceWindow {
        from: usize,
    },
    /// Discard payload records buffered in `unmapped_payloads` for these mapping IDs.
    DiscardUnmapped {
        mapping_ids: Vec<u64>,
    },
    /// Completion responded to an unknown submission number.
    UnknownCompletion {
        number: u64,
    },
    /// Completion of a detached/lent owner's `Place` is converted to `Shortage`.
    ForgottenPlaceAsShortage {
        number: u64,
        entry: u64,
        owner: Option<u64>,
        retire_entry: bool,
        is_multi_grow_item: bool,
    },
    /// Completion of a detached/lent owner is silently dropped.
    DropForgotten {
        entry: u64,
        retire_entry: bool,
    },
    /// Solicited completion accepted for normal mapping & delivery to the scheduler.
    Completed {
        number: u64,
        entry: u64,
        owner: Option<u64>,
        lane: OrderLane,
        retire_entry: bool,
        is_multi_grow_item: bool,
        /// Present when `Attach` succeeded with `Attached { slot }`: buffered `unmapped_ids` in
        /// arrival order to map immediately after `Attached`.
        attached: Option<(u64, u32, u32, Vec<u64>)>,
        /// Present when a `Finish` succeeded for a tracked `Clone`/`Load` copy: owner to map.
        finish_owner: Option<u64>,
    },
    /// Mapping ID allocated for a buffered unmapped completion (`None` if owner absent/attached).
    UnmappedBuffered {
        mapping_id: Option<u64>,
    },
}

/// Attached owner state: its group and, once `Attached` arrives, its slot row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OwnerEntry {
    group: u32,
    slot: Option<u32>,
}

/// An in-flight request handed to workers for stamping, plus requests waiting behind it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct StampingEntry {
    owner: Option<u64>,
    req_owner: Option<u64>,
    group: u32,
    entry: u64,
    following: Vec<u64>,
}

/// Per-owner requests waiting behind unanswered `Grow`s of that owner.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BehindGrow {
    group: u32,
    waiting: Vec<u64>,
}

/// An `Evict` or `SetTarget` waiting behind in-flight stamps and `behind_grows`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BehindStamp {
    waits: Vec<u64>,
    growing: Vec<u64>,
    entry: u64,
    lane: OrderLane,
}

/// A maintenance `Evict` waiting for its cross-lane Hot->Cold fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ColdEvict {
    fence: Option<u64>,
    entry: u64,
}

/// A written request whose completion has not been read yet.
#[derive(Clone, Debug, PartialEq, Eq)]
struct OutstandingEntry {
    owner: Option<u64>,
    entry: u64,
    response_bytes: u64,
    lane: OrderLane,
    take_away: TakeAway,
    grow_owners: Vec<u64>,
    is_evict: bool,
    is_release_or_detach: bool,
    outlives_owner: bool,
    attach_owner_group: Option<(u64, u32)>,
    copy_kind: CopyKind,
}

/// A written request that took entries away from `owner` under submission `number`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GivenUp {
    owner: u64,
    take_away: TakeAway,
    number: u64,
}

/// An in-flight copy tracked for timeout give-up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CopyEntry {
    group: u32,
    owner: Option<u64>,
    deadline_ns: Option<u64>,
}

/// Snapshot of a `StampingEntry`'s key and payload entry for read-only matching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StampingRef {
    pub key: u64,
    pub entry: u64,
}

// ============================================================================
// Verified helper utilities
// ============================================================================

fn vec_contains_u64(v: &Vec<u64>, target: u64) -> (res: bool)
    ensures
        res <==> exists|i: int| 0 <= i < v@.len() && v@[i] == target,
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            forall|j: int| 0 <= j < i ==> v@[j] != target,
        decreases v@.len() - i,
    {
        if v[i] == target {
            return true;
        }
        i = i + 1;
    }
    false
}

fn vec_remove_all_u64(v: &Vec<u64>, target: u64) -> (res: Vec<u64>)
    ensures
        forall|i: int| 0 <= i < res@.len() ==> res@[i] != target,
{
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            forall|k: int| 0 <= k < out@.len() ==> out@[k] != target,
        decreases v@.len() - i,
    {
        if v[i] != target {
            out.push(v[i]);
        }
        i = i + 1;
    }
    out
}

fn vec_remove_first_u64(v: &Vec<u64>, target: u64) -> (res: Vec<u64>) {
    let mut out: Vec<u64> = Vec::new();
    let mut removed = false;
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
        decreases v@.len() - i,
    {
        if !removed && v[i] == target {
            removed = true;
        } else {
            out.push(v[i]);
        }
        i = i + 1;
    }
    out
}

fn held_remove_first(v: &mut Vec<u64>, head: &mut usize, target: u64)
    requires
        *old(head) <= old(v)@.len(),
    ensures
        *final(head) <= final(v)@.len(),
{
    if *head < v.len() && v[*head] == target {
        *head = *head + 1;
        if *head == v.len() {
            v.clear();
            *head = 0;
        }
        return;
    }
    let mut out: Vec<u64> = Vec::new();
    let mut removed = false;
    let mut i: usize = *head;
    while i < v.len()
        invariant
            *head <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if !removed && v[i] == target {
            removed = true;
        } else {
            out.push(v[i]);
        }
        i = i + 1;
    }
    *v = out;
    *head = 0;
}

fn vec_clone_u64(v: &Vec<u64>) -> (res: Vec<u64>)
    ensures
        res@ == v@,
{
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            out@ == v@.subrange(0, i as int),
        decreases v@.len() - i,
    {
        out.push(v[i]);
        i = i + 1;
    }
    out
}

// ============================================================================
// QueueOrder verified state machine
// ============================================================================

/// Verified queue-pair ordering and completion-tracking state machine.
pub struct QueueOrder {
    /// Monotonic counter for submission numbers and stamp keys (starts at 1).
    next_submission: u64,
    /// Monotonic counter for entry IDs (starts at 1).
    next_entry: u64,
    /// Monotonic counter for buffered unmapped completion IDs (starts at 1).
    next_mapping: u64,
    /// Attached owners not yet detached or lent.
    owners: DenseMap<u64, OwnerEntry>,
    /// Metadata for all queued/stamping/fenced entries not yet posted.
    entries: DenseMap<u64, EntryMeta>,
    /// Hot-lane ready queue of entry IDs and its O(1) front read cursor.
    held_hot: Vec<u64>,
    held_hot_head: usize,
    /// Cold-lane ready queue of entry IDs and its O(1) front read cursor.
    held_cold: Vec<u64>,
    held_cold_head: usize,
    /// In-flight requests handed to workers for batch stamping, keyed by stamp key.
    stamping: DenseMap<u64, StampingEntry>,
    /// FIFO index of in-flight stamp keys per `Some(owner)` (strictly increasing key order).
    stamping_by_owner: DenseMap<u64, Vec<u64>>,
    /// FIFO index of in-flight stamp keys whose request names no owner (give-up `Finish` copies).
    stamping_finish_keys: Vec<u64>,
    /// Per-owner requests waiting behind unanswered `Grow`s.
    behind_grows: DenseMap<u64, BehindGrow>,
    /// `Evict`s and `SetTarget`s waiting behind stamps and `behind_grows`.
    behind_stamps: Vec<BehindStamp>,
    /// Maintenance `Evict`s waiting behind the cross-lane Hot->Cold take-away fence.
    cold_evicts: Vec<ColdEvict>,
    /// Written requests awaiting completions, keyed by submission number.
    outstanding: DenseMap<u64, OutstandingEntry>,
    /// Incremental completion-queue bytes owed by outstanding requests per lane (O(1) query).
    owed_hot: u128,
    owed_cold: u128,
    /// Unanswered item owners for multi-item `Grow`s, keyed by submission number.
    unanswered_items: DenseMap<u64, Vec<u64>>,
    /// Buffered unmapped mapping IDs per unattached owner.
    unmapped: DenseMap<u64, Vec<u64>>,
    /// Written take-away records kept for superseded-entry filtering.
    given_up: Vec<GivenUp>,
    /// Copy submission number -> owner whose pages the copy fills.
    filling: DenseMap<u64, u64>,
    /// In-flight copies tracked for timeout give-up, keyed by request submission number.
    copies: DenseMap<u64, CopyEntry>,
    /// Lane of the most recent solicited completion (`None` for unsolicited).
    last_completion_lane: Option<OrderLane>,
    /// Emitted outputs pending consumption via [`Machine::next`].
    output: FifoQueue<OrderOutput>,
}

impl QueueOrder {
    /// Core protocol invariant maintained across every [`Machine::take`] and [`Machine::next`].
    pub closed spec fn spec_inv(&self) -> bool {
        self.next_submission >= 1
            && self.next_entry >= 1
            && self.next_mapping >= 1
            && self.owners.wf()
            && self.entries.wf()
            && self.held_hot_head <= self.held_hot@.len()
            && self.held_cold_head <= self.held_cold@.len()
            && self.stamping.wf()
            && self.stamping_by_owner.wf()
            && self.behind_grows.wf()
            && self.outstanding.wf()
            && self.unanswered_items.wf()
            && self.unmapped.wf()
            && self.filling.wf()
            && self.copies.wf()
            && self.output.wf()
            // UnmappedOnlyUnattached: buffered mappings exist only for attached owners awaiting
            // their slot row.
            && (forall|owner: u64|
                self.unmapped.dom_spec().contains(owner) ==> (
                    self.owners.dom_spec().contains(owner)
                        && self.owners.map_view()[owner].slot.is_none()
                ))
            // UnansweredSubsetOutstanding: multi-item Grow tracking only references currently
            // outstanding submissions.
            && (forall|num: u64|
                self.unanswered_items.dom_spec().contains(num)
                    ==> self.outstanding.dom_spec().contains(num))
    }

    /// Creates a fresh [`QueueOrder`] state machine.
    pub fn new() -> (res: Self)
        ensures
            res.spec_inv(),
            res.spec_next_submission() == 1,
    {
        QueueOrder {
            next_submission: 1,
            next_entry: 1,
            next_mapping: 1,
            owners: DenseMap::new(),
            entries: DenseMap::new(),
            held_hot: Vec::new(),
            held_hot_head: 0,
            held_cold: Vec::new(),
            held_cold_head: 0,
            stamping: DenseMap::new(),
            stamping_by_owner: DenseMap::new(),
            stamping_finish_keys: Vec::new(),
            behind_grows: DenseMap::new(),
            behind_stamps: Vec::new(),
            cold_evicts: Vec::new(),
            outstanding: DenseMap::new(),
            owed_hot: 0,
            owed_cold: 0,
            unanswered_items: DenseMap::new(),
            unmapped: DenseMap::new(),
            given_up: Vec::new(),
            filling: DenseMap::new(),
            copies: DenseMap::new(),
            last_completion_lane: None,
            output: FifoQueue::new(),
        }
    }

    pub closed spec fn spec_next_submission(&self) -> u64 {
        self.next_submission
    }

    pub closed spec fn spec_next_entry(&self) -> u64 {
        self.next_entry
    }

    pub closed spec fn spec_next_mapping(&self) -> u64 {
        self.next_mapping
    }

    pub closed spec fn spec_copy_count(&self) -> nat {
        self.copies.keys_spec().len()
    }

    pub closed spec fn spec_owner_has_slot(&self, owner: u64) -> bool {
        self.owners.dom_spec().contains(owner) && self.owners.map_view()[owner].slot.is_some()
    }

    pub closed spec fn spec_owners_dom(&self) -> Set<u64> {
        self.owners.dom_spec()
    }

    pub closed spec fn spec_owner_unattached(&self, owner: u64) -> bool {
        self.owners.dom_spec().contains(owner) && self.owners.map_view()[owner].slot.is_none()
    }

    pub closed spec fn spec_entries_dom(&self) -> Set<u64> {
        self.entries.dom_spec()
    }

    pub closed spec fn spec_entry_is_reply(&self, entry: u64) -> bool {
        self.entries.dom_spec().contains(entry)
            && match self.entries.map_view()[entry].kind {
                RequestKind::ReplyOrMoved => true,
                _ => false,
            }
    }

    pub closed spec fn spec_outstanding_dom(&self) -> Set<u64> {
        self.outstanding.dom_spec()
    }

    pub closed spec fn spec_unmapped_dom(&self) -> Set<u64> {
        self.unmapped.dom_spec()
    }

    pub closed spec fn spec_copies_dom(&self) -> Set<u64> {
        self.copies.dom_spec()
    }

    pub closed spec fn spec_copy_deadline(&self, copy: u64) -> Option<u64> {
        self.copies.map_view()[copy].deadline_ns
    }

    pub closed spec fn spec_given_up_len(&self) -> nat {
        self.given_up@.len()
    }

    pub closed spec fn spec_last_completion_lane(&self) -> Option<OrderLane> {
        self.last_completion_lane
    }

    pub closed spec fn spec_outputs(&self) -> Seq<OrderOutput> {
        self.output.view()
    }

    // ------------------------------------------------------------------------
    // Read-only queries (zero &mut self outside Machine)
    // ------------------------------------------------------------------------

    /// The next submission number that will be assigned to a written request.
    pub fn next_submission(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_next_submission(),
            res >= 1,
    {
        self.next_submission
    }

    /// Lane of the most recent solicited completion (`None` for unsolicited).
    pub fn last_completion_lane(&self) -> Option<OrderLane> {
        self.last_completion_lane
    }

    /// Whether the buffer pool owes at least one completion.
    pub fn owes(&self) -> bool {
        !self.outstanding.is_empty()
    }

    /// Whether any `Release` or `Detach` request is awaiting stamping, queued behind a `Grow`,
    /// held for ring space, or unanswered by the buffer pool.
    pub fn has_pending_releases(&self) -> bool
        requires
            self.spec_inv(),
    {
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                self.entries.wf(),
                i <= self.entries.keys_spec().len(),
            decreases self.entries.keys_spec().len() - i,
        {
            if self.entries.val_at(i).is_release_or_detach() {
                return true;
            }
            i = i + 1;
        }
        let mut j: usize = 0;
        while j < self.outstanding.len()
            invariant
                self.outstanding.wf(),
                j <= self.outstanding.keys_spec().len(),
            decreases self.outstanding.keys_spec().len() - j,
        {
            if self.outstanding.val_at(j).is_release_or_detach {
                return true;
            }
            j = j + 1;
        }
        false
    }

    /// The group `owner` is currently attached to.
    pub fn group_of(&self, owner: u64) -> Option<u32>
        requires
            self.spec_inv(),
    {
        match self.owners.get(&owner) {
            Some(entry) => Some(entry.group),
            None => None,
        }
    }

    /// The slot row of `owner`, once its `Attached` completion has arrived.
    pub fn slot_of(&self, owner: u64) -> Option<u32>
        requires
            self.spec_inv(),
    {
        match self.owners.get(&owner) {
            Some(entry) => entry.slot,
            None => None,
        }
    }

    /// Both `(group, slot)` for `owner` when attached with a slot row.
    pub fn owner_group_and_slot(&self, owner: u64) -> Option<(u32, Option<u32>)>
        requires
            self.spec_inv(),
    {
        match self.owners.get(&owner) {
            Some(entry) => Some((entry.group, entry.slot)),
            None => None,
        }
    }

    /// Whether a request of `owner` submitted now would wait behind earlier requests of `owner`.
    pub fn owner_waits(&self, owner: u64) -> bool
        requires
            self.spec_inv(),
    {
        self.behind_grows.contains_key(&owner) || self.latest_stamping(owner).is_some()
    }

    /// Whether requests on `lane` are held locally or waiting behind stamps/grows.
    pub fn holds_on(&self, lane: OrderLane) -> bool
        requires
            self.spec_inv(),
    {
        match lane {
            OrderLane::Hot => {
                self.held_hot_head < self.held_hot.len()
                    || !self.behind_grows.is_empty()
                    || !self.behind_stamps.is_empty()
            }
            OrderLane::Cold => self.held_cold_head < self.held_cold.len(),
        }
    }

    /// Whether `entry` is currently a held/unsent `Evict` entry (O(1) lookup).
    pub fn is_held_evict_entry(&self, entry: u64) -> bool
        requires
            self.spec_inv(),
    {
        self.entry_is_evict(entry)
    }

    /// Whether any written take-away records remain tracked for superseded-entry pruning (O(1)).
    pub fn has_given_up(&self) -> bool {
        !self.given_up.is_empty()
    }

    /// Whether any unsent `Evict` is still held locally (in either lane, behind stamps, or fenced).
    pub fn has_held_evicts(&self) -> bool
        requires
            self.spec_inv(),
    {
        if !self.cold_evicts.is_empty() {
            return true;
        }
        let mut i: usize = self.held_hot_head;
        while i < self.held_hot.len()
            invariant
                self.spec_inv(),
                self.held_hot_head <= i <= self.held_hot@.len(),
            decreases self.held_hot@.len() - i,
        {
            if self.entry_is_evict(self.held_hot[i]) {
                return true;
            }
            i = i + 1;
        }
        let mut j: usize = self.held_cold_head;
        while j < self.held_cold.len()
            invariant
                self.spec_inv(),
                self.held_cold_head <= j <= self.held_cold@.len(),
            decreases self.held_cold@.len() - j,
        {
            if self.entry_is_evict(self.held_cold[j]) {
                return true;
            }
            j = j + 1;
        }
        let mut k: usize = 0;
        while k < self.behind_stamps.len()
            invariant
                self.spec_inv(),
                k <= self.behind_stamps@.len(),
            decreases self.behind_stamps@.len() - k,
        {
            if self.entry_is_evict(self.behind_stamps[k].entry) {
                return true;
            }
            k = k + 1;
        }
        false
    }

    /// Whether any `Evict` is held locally or awaiting completion from the pool.
    pub fn evicting(&self) -> bool
        requires
            self.spec_inv(),
    {
        if self.has_held_evicts() {
            return true;
        }
        let mut i: usize = 0;
        while i < self.outstanding.len()
            invariant
                self.outstanding.wf(),
                i <= self.outstanding.keys_spec().len(),
            decreases self.outstanding.keys_spec().len() - i,
        {
            if self.outstanding.val_at(i).is_evict {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Returns all entry IDs of unsent `Evict` requests (for key-level cancellation).
    pub fn held_evict_entries(&self) -> Vec<u64>
        requires
            self.spec_inv(),
    {
        let mut out: Vec<u64> = Vec::new();
        let mut i: usize = self.held_hot_head;
        while i < self.held_hot.len()
            invariant
                self.spec_inv(),
                self.held_hot_head <= i <= self.held_hot@.len(),
            decreases self.held_hot@.len() - i,
        {
            let e = self.held_hot[i];
            if self.entry_is_evict(e) {
                out.push(e);
            }
            i = i + 1;
        }
        let mut j: usize = self.held_cold_head;
        while j < self.held_cold.len()
            invariant
                self.spec_inv(),
                self.held_cold_head <= j <= self.held_cold@.len(),
            decreases self.held_cold@.len() - j,
        {
            let e = self.held_cold[j];
            if self.entry_is_evict(e) {
                out.push(e);
            }
            j = j + 1;
        }
        let mut k: usize = 0;
        while k < self.behind_stamps.len()
            invariant
                self.spec_inv(),
                k <= self.behind_stamps@.len(),
            decreases self.behind_stamps@.len() - k,
        {
            let e = self.behind_stamps[k].entry;
            if self.entry_is_evict(e) {
                out.push(e);
            }
            k = k + 1;
        }
        let mut m: usize = 0;
        while m < self.cold_evicts.len()
            invariant
                self.spec_inv(),
                m <= self.cold_evicts@.len(),
            decreases self.cold_evicts@.len() - m,
        {
            let e = self.cold_evicts[m].entry;
            if self.entry_is_evict(e) {
                out.push(e);
            }
            m = m + 1;
        }
        out
    }

    /// Slice of entry IDs currently held on `lane`.
    pub fn held(&self, lane: OrderLane) -> &[u64]
        requires
            self.spec_inv(),
    {
        match lane {
            OrderLane::Hot => vstd::slice::slice_subrange(
                self.held_hot.as_slice(),
                self.held_hot_head,
                self.held_hot.len(),
            ),
            OrderLane::Cold => vstd::slice::slice_subrange(
                self.held_cold.as_slice(),
                self.held_cold_head,
                self.held_cold.len(),
            ),
        }
    }

    /// Total completion-queue bytes owed by outstanding requests on `lane` (O(1)).
    pub fn owed_bytes(&self, lane: OrderLane) -> u64
        requires
            self.spec_inv(),
    {
        let owed = match lane {
            OrderLane::Hot => self.owed_hot,
            OrderLane::Cold => self.owed_cold,
        };
        if owed > u64::MAX as u128 {
            u64::MAX
        } else {
            owed as u64
        }
    }

    /// Attached `(owner, slot)` pairs currently placed on `group`.
    pub fn placed_on(&self, group: u32) -> Vec<(u64, Option<u32>)>
        requires
            self.spec_inv(),
    {
        proof {
            self.owners.lemma_wf_lens();
        }
        let mut out: Vec<(u64, Option<u32>)> = Vec::new();
        let mut i: usize = 0;
        while i < self.owners.len()
            invariant
                self.owners.wf(),
                self.owners.vals_spec().len() == self.owners.keys_spec().len(),
                i <= self.owners.keys_spec().len(),
            decreases self.owners.keys_spec().len() - i,
        {
            let entry = *self.owners.val_at(i);
            if entry.group == group {
                out.push((*self.owners.key_at(i), entry.slot));
            }
            i = i + 1;
        }
        out
    }

    /// Whether copy submission `number` is currently tracked as an active copy awaiting `Finish`.
    pub fn is_copy_tracked(&self, number: u64) -> bool
        requires
            self.spec_inv(),
    {
        self.copies.contains_key(&number)
    }

    /// Looks up the payload entry ID of an outstanding submission number.
    pub fn outstanding_entry(&self, number: u64) -> Option<u64>
        requires
            self.spec_inv(),
    {
        match self.outstanding.get(&number) {
            Some(out) => Some(out.entry),
            None => None,
        }
    }

    /// Returns `(entry, owner)` for every outstanding request awaiting a pool completion.
    pub fn outstanding_entries(&self) -> Vec<(u64, Option<u64>)>
        requires
            self.spec_inv(),
    {
        let mut out: Vec<(u64, Option<u64>)> = Vec::new();
        let mut i: usize = 0;
        while i < self.outstanding.len()
            invariant
                self.outstanding.wf(),
                i <= self.outstanding.keys_spec().len(),
            decreases self.outstanding.keys_spec().len() - i,
        {
            let entry = self.outstanding.val_at(i);
            out.push((entry.entry, entry.owner));
            i = i + 1;
        }
        out
    }

    /// Returns all entry IDs of outstanding `Evict` requests awaiting a pool completion.
    pub fn outstanding_evict_entries(&self) -> Vec<u64>
        requires
            self.spec_inv(),
    {
        let mut out: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < self.outstanding.len()
            invariant
                self.outstanding.wf(),
                i <= self.outstanding.keys_spec().len(),
            decreases self.outstanding.keys_spec().len() - i,
        {
            let entry = self.outstanding.val_at(i);
            if entry.is_evict {
                out.push(entry.entry);
            }
            i = i + 1;
        }
        out
    }

    /// Returns the worker group executing an active copy, if tracked.
    pub fn copy_group(&self, copy: u64) -> Option<u32>
        requires
            self.spec_inv(),
    {
        match self.copies.get(&copy) {
            Some(c) => Some(c.group),
            None => None,
        }
    }

    /// Returns in-flight `(stamp_key, entry)` candidates in FIFO order for `req_owner`.
    pub fn stamping_candidates(&self, req_owner: Option<u64>) -> Vec<StampingRef>
        requires
            self.spec_inv(),
    {
        let mut out: Vec<StampingRef> = Vec::new();
        match req_owner {
            Some(owner) => {
                if let Some(keys) = self.stamping_by_owner.get(&owner) {
                    let mut i: usize = 0;
                    while i < keys.len()
                        invariant
                            self.spec_inv(),
                            i <= keys@.len(),
                        decreases keys@.len() - i,
                    {
                        let key = keys[i];
                        if let Some(waiting) = self.stamping.get(&key) {
                            out.push(StampingRef {
                                key,
                                entry: waiting.entry,
                            });
                        }
                        i = i + 1;
                    }
                }
            }
            None => {
                let mut i: usize = 0;
                while i < self.stamping_finish_keys.len()
                    invariant
                        self.spec_inv(),
                        i <= self.stamping_finish_keys@.len(),
                    decreases self.stamping_finish_keys@.len() - i,
                {
                    let key = self.stamping_finish_keys[i];
                    if let Some(waiting) = self.stamping.get(&key) {
                        out.push(StampingRef {
                            key,
                            entry: waiting.entry,
                        });
                    }
                    i = i + 1;
                }
            }
        }
        out
    }

    /// Earliest nanosecond deadline among all currently tracked copies.
    pub fn earliest_copy_deadline_ns(&self) -> Option<u64>
        requires
            self.spec_inv(),
    {
        let mut earliest: Option<u64> = None;
        let mut i: usize = 0;
        while i < self.copies.len()
            invariant
                self.copies.wf(),
                i <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - i,
        {
            if let Some(due) = self.copies.val_at(i).deadline_ns {
                earliest = match earliest {
                    None => Some(due),
                    Some(cur) => Some(if due < cur { due } else { cur }),
                };
            }
            i = i + 1;
        }
        earliest
    }

    /// Collects all [`TakeAway`] records of `owner` submitted after `number` (both already written
    /// under `> number` and still stamping / behind-grows / held).
    pub fn superseded_take_aways(&self, owner: u64, number: u64) -> Vec<TakeAway>
        requires
            self.spec_inv(),
    {
        let mut taken: Vec<TakeAway> = Vec::new();
        let mut i: usize = 0;
        while i < self.given_up.len()
            invariant
                self.spec_inv(),
                i <= self.given_up@.len(),
            decreases self.given_up@.len() - i,
        {
            let g = self.given_up[i];
            if g.owner == owner && g.number > number && g.take_away.is_some() {
                taken.push(g.take_away);
            }
            i = i + 1;
        }
        if let Some(keys) = self.stamping_by_owner.get(&owner) {
            let mut k: usize = 0;
            while k < keys.len()
                invariant
                    self.spec_inv(),
                    k <= keys@.len(),
                decreases keys@.len() - k,
            {
                if let Some(waiting) = self.stamping.get(&keys[k]) {
                    self.push_entry_take_away(waiting.entry, &mut taken);
                    let mut f: usize = 0;
                    while f < waiting.following.len()
                        invariant
                            self.spec_inv(),
                            f <= waiting.following@.len(),
                        decreases waiting.following@.len() - f,
                    {
                        self.push_entry_take_away(waiting.following[f], &mut taken);
                        f = f + 1;
                    }
                }
                k = k + 1;
            }
        }
        if let Some(bg) = self.behind_grows.get(&owner) {
            let mut b: usize = 0;
            while b < bg.waiting.len()
                invariant
                    self.spec_inv(),
                    b <= bg.waiting@.len(),
                decreases bg.waiting@.len() - b,
            {
                self.push_entry_take_away(bg.waiting[b], &mut taken);
                b = b + 1;
            }
        }
        self.collect_held_take_aways(&self.held_hot, self.held_hot_head, owner, &mut taken);
        self.collect_held_take_aways(&self.held_cold, self.held_cold_head, owner, &mut taken);
        taken
    }

    fn push_entry_take_away(&self, entry: u64, out: &mut Vec<TakeAway>)
        requires
            self.entries.wf(),
    {
        if let Some(meta) = self.entries.get(&entry) {
            if meta.take_away.is_some() {
                out.push(meta.take_away);
            }
        }
    }

    fn collect_held_take_aways(
        &self,
        held: &Vec<u64>,
        head: usize,
        owner: u64,
        out: &mut Vec<TakeAway>,
    )
        requires
            self.entries.wf(),
            head <= held@.len(),
    {
        let mut i: usize = head;
        while i < held.len()
            invariant
                self.entries.wf(),
                head <= i <= held@.len(),
            decreases held@.len() - i,
        {
            if let Some(meta) = self.entries.get(&held[i]) {
                if meta.owner == Some(owner) && meta.take_away.is_some() {
                    out.push(meta.take_away);
                }
            }
            i = i + 1;
        }
    }

    fn entry_is_evict(&self, entry: u64) -> bool
        requires
            self.entries.wf(),
    {
        match self.entries.get(&entry) {
            Some(meta) => meta.is_evict(),
            None => false,
        }
    }

    fn entry_has_take_away(&self, entry: u64) -> bool
        requires
            self.entries.wf(),
    {
        match self.entries.get(&entry) {
            Some(meta) => meta.take_away.is_some(),
            None => false,
        }
    }

    // ------------------------------------------------------------------------
    // Private internal helpers (all mutations stay strictly behind Machine::take)
    // ------------------------------------------------------------------------

    fn alloc_entry(&mut self) -> (res: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            res == old(self).next_entry,
            res >= 1,
            final(self).next_entry == old(self).next_entry.saturating_add(1),
            final(self).next_submission == old(self).next_submission,
            final(self).next_mapping == old(self).next_mapping,
            final(self).owners == old(self).owners,
            final(self).entries == old(self).entries,
            final(self).unmapped == old(self).unmapped,
            final(self).outstanding == old(self).outstanding,
            final(self).unanswered_items == old(self).unanswered_items,
            final(self).stamping == old(self).stamping,
            final(self).stamping_by_owner == old(self).stamping_by_owner,
            final(self).last_completion_lane == old(self).last_completion_lane,
            final(self).behind_grows == old(self).behind_grows,
            final(self).copies == old(self).copies,
            final(self).filling == old(self).filling,
            final(self).output.view() == old(self).output.view(),
    {
        let id = self.next_entry;
        self.next_entry = self.next_entry.saturating_add(1);
        id
    }

    fn alloc_submission(&mut self) -> (res: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            res == old(self).next_submission,
            res >= 1,
            final(self).next_submission == old(self).next_submission.saturating_add(1),
            final(self).next_entry == old(self).next_entry,
            final(self).next_mapping == old(self).next_mapping,
            final(self).owners == old(self).owners,
            final(self).entries == old(self).entries,
            final(self).unmapped == old(self).unmapped,
            final(self).outstanding == old(self).outstanding,
            final(self).unanswered_items == old(self).unanswered_items,
            final(self).stamping == old(self).stamping,
            final(self).stamping_by_owner == old(self).stamping_by_owner,
            final(self).last_completion_lane == old(self).last_completion_lane,
            final(self).behind_grows == old(self).behind_grows,
            final(self).copies == old(self).copies,
            final(self).filling == old(self).filling,
            final(self).output.view() == old(self).output.view(),
    {
        let id = self.next_submission;
        self.next_submission = self.next_submission.saturating_add(1);
        id
    }

    fn alloc_mapping(&mut self) -> (res: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            res == old(self).next_mapping,
            res >= 1,
            final(self).next_mapping == old(self).next_mapping.saturating_add(1),
            final(self).next_submission == old(self).next_submission,
            final(self).next_entry == old(self).next_entry,
            final(self).owners == old(self).owners,
            final(self).entries == old(self).entries,
            final(self).unmapped == old(self).unmapped,
            final(self).outstanding == old(self).outstanding,
            final(self).unanswered_items == old(self).unanswered_items,
            final(self).stamping == old(self).stamping,
            final(self).stamping_by_owner == old(self).stamping_by_owner,
            final(self).last_completion_lane == old(self).last_completion_lane,
            final(self).behind_grows == old(self).behind_grows,
            final(self).copies == old(self).copies,
            final(self).filling == old(self).filling,
            final(self).output.view() == old(self).output.view(),
    {
        let id = self.next_mapping;
        self.next_mapping = self.next_mapping.saturating_add(1);
        id
    }

    fn latest_stamping(&self, owner: u64) -> Option<u64>
        requires
            self.stamping_by_owner.wf(),
    {
        match self.stamping_by_owner.get(&owner) {
            Some(keys) => {
                if keys.len() > 0 {
                    Some(keys[keys.len() - 1])
                } else {
                    None
                }
            }
            None => None,
        }
    }

    fn item_unanswered(&self, number: u64, owner: u64) -> bool
        requires
            self.unanswered_items.wf(),
    {
        match self.unanswered_items.get(&number) {
            Some(owners) => vec_contains_u64(owners, owner),
            None => true,
        }
    }

    fn grows_unanswered(&self, owner: u64) -> bool
        requires
            self.spec_inv(),
    {
        let mut i: usize = self.held_hot_head;
        while i < self.held_hot.len()
            invariant
                self.spec_inv(),
                self.held_hot_head <= i <= self.held_hot@.len(),
            decreases self.held_hot@.len() - i,
        {
            if let Some(meta) = self.entries.get(&self.held_hot[i]) {
                if meta.grows_owner(owner) {
                    return true;
                }
            }
            i = i + 1;
        }
        let mut j: usize = 0;
        while j < self.outstanding.len()
            invariant
                self.spec_inv(),
                j <= self.outstanding.keys_spec().len(),
            decreases self.outstanding.keys_spec().len() - j,
        {
            let number = *self.outstanding.key_at(j);
            let out = self.outstanding.val_at(j);
            if vec_contains_u64(&out.grow_owners, owner) && self.item_unanswered(number, owner) {
                return true;
            }
            j = j + 1;
        }
        false
    }

    fn remove_owner_and_unmapped(&mut self, owner: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            !final(self).owners.dom_spec().contains(owner),
            !final(self).unmapped.dom_spec().contains(owner),
            final(self).next_entry == old(self).next_entry,
            final(self).next_submission == old(self).next_submission,
            final(self).entries == old(self).entries,
            final(self).outstanding == old(self).outstanding,
            final(self).last_completion_lane == old(self).last_completion_lane,
            final(self).output.view().len() >= old(self).output.view().len(),
            final(self).output.view().subrange(0, old(self).output.view().len() as int)
                == old(self).output.view(),
    {
        let _ = self.owners.remove(&owner);
        if let Some(mapping_ids) = self.unmapped.remove(&owner) {
            if !mapping_ids.is_empty() {
                self.output.push_back(OrderOutput::DiscardUnmapped { mapping_ids });
                proof {
                    assert(self.output.view().subrange(0, old(self).output.view().len() as int)
                        =~= old(self).output.view());
                }
            }
        }
    }

    fn hand_entry(
        &mut self,
        owner: Option<u64>,
        req_owner: Option<u64>,
        group: u32,
        entry: u64,
        added_keys: &mut Vec<u64>,
    )
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_entry == old(self).next_entry,
            final(self).next_submission >= old(self).next_submission,
            final(self).owners == old(self).owners,
            final(self).entries == old(self).entries,
            final(self).unmapped == old(self).unmapped,
            final(self).outstanding == old(self).outstanding,
            final(self).output.view().len() >= old(self).output.view().len(),
            final(self).output.view().subrange(0, old(self).output.view().len() as int)
                == old(self).output.view(),
    {
        let key = self.alloc_submission();
        added_keys.push(key);
        if let Some(o) = owner {
            match self.stamping_by_owner.find(&o) {
                Some(idx) => {
                    let mut list: Vec<u64> = Vec::new();
                    self.stamping_by_owner.swap_val(idx, &mut list);
                    list.push(key);
                    self.stamping_by_owner.set_val(idx, list);
                }
                None => {
                    let mut list: Vec<u64> = Vec::new();
                    list.push(key);
                    self.stamping_by_owner.insert(o, list);
                }
            }
        }
        if req_owner.is_none() {
            self.stamping_finish_keys.push(key);
        }
        self.stamping.insert(
            key,
            StampingEntry {
                owner,
                req_owner,
                group,
                entry,
                following: Vec::new(),
            },
        );
        self.output.push_back(OrderOutput::SendStamp { group, entry });
        proof {
            assert(self.output.view().subrange(0, old(self).output.view().len() as int)
                =~= old(self).output.view());
        }
    }

    fn add_owed(&mut self, lane: OrderLane, bytes: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_submission == old(self).next_submission,
            final(self).next_entry == old(self).next_entry,
            final(self).next_mapping == old(self).next_mapping,
            final(self).owners == old(self).owners,
            final(self).entries == old(self).entries,
            final(self).outstanding == old(self).outstanding,
            final(self).unanswered_items == old(self).unanswered_items,
            final(self).unmapped == old(self).unmapped,
            final(self).copies == old(self).copies,
            final(self).last_completion_lane == old(self).last_completion_lane,
            final(self).output.view() == old(self).output.view(),
    {
        match lane {
            OrderLane::Hot => {
                self.owed_hot = self.owed_hot.saturating_add(bytes as u128);
            }
            OrderLane::Cold => {
                self.owed_cold = self.owed_cold.saturating_add(bytes as u128);
            }
        }
    }

    fn sub_owed(&mut self, lane: OrderLane, bytes: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_submission == old(self).next_submission,
            final(self).next_entry == old(self).next_entry,
            final(self).next_mapping == old(self).next_mapping,
            final(self).owners == old(self).owners,
            final(self).entries == old(self).entries,
            final(self).outstanding == old(self).outstanding,
            final(self).unanswered_items == old(self).unanswered_items,
            final(self).unmapped == old(self).unmapped,
            final(self).copies == old(self).copies,
            final(self).last_completion_lane == old(self).last_completion_lane,
            final(self).output.view() == old(self).output.view(),
    {
        match lane {
            OrderLane::Hot => {
                self.owed_hot = self.owed_hot.saturating_sub(bytes as u128);
            }
            OrderLane::Cold => {
                self.owed_cold = self.owed_cold.saturating_sub(bytes as u128);
            }
        }
    }

    fn growth_ended(&mut self, owner: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_entry == old(self).next_entry,
            final(self).next_submission == old(self).next_submission,
            final(self).owners == old(self).owners,
            final(self).entries == old(self).entries,
            final(self).unmapped == old(self).unmapped,
            final(self).outstanding == old(self).outstanding,
            final(self).output.view() == old(self).output.view(),
    {
        if self.behind_stamps.is_empty() {
            return;
        }
        let mut any_match = false;
        let mut scan: usize = 0;
        while scan < self.behind_stamps.len()
            invariant
                self.spec_inv(),
                scan <= self.behind_stamps@.len(),
            decreases self.behind_stamps@.len() - scan,
        {
            if vec_contains_u64(&self.behind_stamps[scan].growing, owner) {
                any_match = true;
                break;
            }
            scan = scan + 1;
        }
        if !any_match {
            return;
        }
        let mut owner_keys: Vec<u64> = Vec::new();
        if let Some(keys) = self.stamping_by_owner.get(&owner) {
            owner_keys = vec_clone_u64(keys);
        }
        let mut next_bs: Vec<BehindStamp> = Vec::new();
        let mut i: usize = 0;
        while i < self.behind_stamps.len()
            invariant
                self.spec_inv(),
                i <= self.behind_stamps@.len(),
            decreases self.behind_stamps@.len() - i,
        {
            let bs = &self.behind_stamps[i];
            let mut waits = vec_clone_u64(&bs.waits);
            let growing = if vec_contains_u64(&bs.growing, owner) {
                let mut k: usize = 0;
                while k < owner_keys.len()
                    invariant
                        k <= owner_keys@.len(),
                    decreases owner_keys@.len() - k,
                {
                    waits.push(owner_keys[k]);
                    k = k + 1;
                }
                vec_remove_all_u64(&bs.growing, owner)
            } else {
                vec_clone_u64(&bs.growing)
            };
            next_bs.push(BehindStamp {
                waits,
                growing,
                entry: bs.entry,
                lane: bs.lane,
            });
            i = i + 1;
        }
        self.behind_stamps = next_bs;
    }

    fn enqueue_after_growth(
        &mut self,
        entry: u64,
        owner: u64,
        group: u32,
        needs_stamp: bool,
        req_owner: Option<u64>,
        added_keys: &mut Vec<u64>,
    )
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_entry == old(self).next_entry,
            final(self).next_submission >= old(self).next_submission,
            final(self).owners == old(self).owners,
            final(self).entries == old(self).entries,
            final(self).unmapped == old(self).unmapped,
            final(self).outstanding == old(self).outstanding,
            final(self).output.view().len() >= old(self).output.view().len(),
            final(self).output.view().subrange(0, old(self).output.view().len() as int)
                == old(self).output.view(),
    {
        if let Some(key) = self.latest_stamping(owner) {
            if let Some(idx) = self.stamping.find(&key) {
                let following_empty = self.stamping.val_at(idx).following.is_empty();
                if !(needs_stamp && following_empty) {
                    let mut dummy = StampingEntry {
                        owner: None,
                        req_owner: None,
                        group: 0,
                        entry: 0,
                        following: Vec::new(),
                    };
                    self.stamping.swap_val(idx, &mut dummy);
                    dummy.following.push(entry);
                    self.stamping.set_val(idx, dummy);
                    return;
                }
            }
        }
        if needs_stamp {
            self.hand_entry(Some(owner), req_owner, group, entry, added_keys);
            return;
        }
        self.held_hot.push(entry);
    }

    fn enqueue_entry(
        &mut self,
        entry: u64,
        owned: Option<(u64, u32)>,
        added_keys: &mut Vec<u64>,
    )
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_entry == old(self).next_entry,
            final(self).next_submission >= old(self).next_submission,
            final(self).owners == old(self).owners,
            final(self).entries == old(self).entries,
            final(self).unmapped == old(self).unmapped,
            final(self).outstanding == old(self).outstanding,
            final(self).output.view().len() >= old(self).output.view().len(),
            final(self).output.view().subrange(0, old(self).output.view().len() as int)
                == old(self).output.view(),
    {
        let ghost out_before = old(self).output.view();
        let (is_detach, gives_up, needs_stamp, req_owner) = match self.entries.get(&entry) {
            Some(meta) => (
                meta.is_detach(),
                meta.gives_up(),
                meta.needs_stamp(),
                meta.owner,
            ),
            None => (false, false, false, None),
        };
        if let Some((owner, _)) = owned {
            if is_detach {
                if let Some(bg) = self.behind_grows.remove(&owner) {
                    let mut i: usize = 0;
                    while i < bg.waiting.len()
                        invariant
                            self.spec_inv(),
                            self.next_entry == old(self).next_entry,
                            self.next_submission >= old(self).next_submission,
                            self.owners == old(self).owners,
                            self.entries == old(self).entries,
                            self.unmapped == old(self).unmapped,
                            self.outstanding == old(self).outstanding,
                            self.output.view().len() >= out_before.len(),
                            self.output.view().subrange(0, out_before.len() as int) == out_before,
                            i <= bg.waiting@.len(),
                        decreases bg.waiting@.len() - i,
                    {
                        let ghost prev_out = self.output.view();
                        let earlier = bg.waiting[i];
                        let (e_stamp, e_req_owner) = match self.entries.get(&earlier) {
                            Some(m) => (m.needs_stamp(), m.owner),
                            None => (false, None),
                        };
                        self.enqueue_after_growth(
                            earlier,
                            owner,
                            bg.group,
                            e_stamp,
                            e_req_owner,
                            added_keys,
                        );
                        proof {
                            assert(self.output.view().subrange(0, out_before.len() as int)
                                =~= prev_out.subrange(0, out_before.len() as int));
                        }
                        i = i + 1;
                    }
                    self.growth_ended(owner);
                }
            }
        }
        let ghost mid_out = self.output.view();
        if let Some((owner, group)) = owned {
            if let Some(idx) = self.behind_grows.find(&owner) {
                let mut bg = BehindGrow {
                    group: 0,
                    waiting: Vec::new(),
                };
                self.behind_grows.swap_val(idx, &mut bg);
                bg.waiting.push(entry);
                self.behind_grows.set_val(idx, bg);
                return;
            }
            if gives_up && self.grows_unanswered(owner) {
                let mut waiting: Vec<u64> = Vec::new();
                waiting.push(entry);
                self.behind_grows.insert(owner, BehindGrow { group, waiting });
                return;
            }
            self.enqueue_after_growth(entry, owner, group, needs_stamp, req_owner, added_keys);
            proof {
                assert(self.output.view().subrange(0, out_before.len() as int)
                    =~= mid_out.subrange(0, out_before.len() as int));
            }
            return;
        }
        self.held_hot.push(entry);
    }

    fn snapshot_stamping_keys(&self) -> Vec<u64>
        requires
            self.stamping.wf(),
    {
        let mut waits: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < self.stamping.len()
            invariant
                self.stamping.wf(),
                i <= self.stamping.keys_spec().len(),
            decreases self.stamping.keys_spec().len() - i,
        {
            waits.push(*self.stamping.key_at(i));
            i = i + 1;
        }
        waits
    }

    fn snapshot_behind_grow_owners(&self) -> Vec<u64>
        requires
            self.behind_grows.wf(),
    {
        let mut growing: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < self.behind_grows.len()
            invariant
                self.behind_grows.wf(),
                i <= self.behind_grows.keys_spec().len(),
            decreases self.behind_grows.keys_spec().len() - i,
        {
            growing.push(*self.behind_grows.key_at(i));
            i = i + 1;
        }
        growing
    }

    // ------------------------------------------------------------------------
    // Per-action handlers (called exclusively by Machine::take)
    // ------------------------------------------------------------------------

    fn handle_submit(&mut self, meta: EntryMeta, lane: OrderLane, direct_cold: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_entry == old(self).next_entry.saturating_add(1),
            final(self).next_submission >= old(self).next_submission,
            final(self).entries.dom_spec().contains(old(self).next_entry),
            final(self).outstanding == old(self).outstanding,
            final(self).output.view().len() > old(self).output.view().len(),
            final(self).output.view().subrange(0, old(self).output.view().len() as int)
                == old(self).output.view(),
            final(self).output.view()[old(self).output.view().len() as int]
                == (OrderOutput::Stored {
                entry: old(self).next_entry,
            }),
            !direct_cold ==> match meta.kind {
                RequestKind::Attach { owner, .. } => final(self).owners.dom_spec().contains(owner),
                RequestKind::Detach { owner } => !final(self).owners.dom_spec().contains(owner)
                    && !final(self).unmapped.dom_spec().contains(owner),
                _ => true,
            },
    {
        let ghost out_before = old(self).output.view();
        let entry = self.alloc_entry();
        self.output.push_back(OrderOutput::Stored { entry });
        let ghost after_store_out = self.output.view();
        proof {
            assert(after_store_out.subrange(0, out_before.len() as int) =~= out_before);
            assert(after_store_out[out_before.len() as int] == OrderOutput::Stored { entry });
        }

        if direct_cold {
            self.entries.insert(entry, meta);
            self.held_cold.push(entry);
            return;
        }

        let kind = meta.kind;
        let owner = meta.owner;
        let waits_stamps = meta.waits_behind_stamps();

        if let RequestKind::Attach { owner: a_owner, group } = kind {
            // Re-attaching an owner clears any stale unmapped entries (none can exist for an
            // unattached owner, and clearing preserves UnmappedOnlyUnattached unconditionally).
            let _ = self.unmapped.remove(&a_owner);
            self.owners.insert(a_owner, OwnerEntry { group, slot: None });
        }

        let group = match owner {
            Some(o) => self.group_of(o),
            None => None,
        };

        if let RequestKind::Detach { owner: d_owner } = kind {
            self.remove_owner_and_unmapped(d_owner);
            proof {
                assert(self.output.view().subrange(0, out_before.len() as int)
                    =~= after_store_out.subrange(0, out_before.len() as int));
                assert(self.output.view()[out_before.len() as int]
                    == after_store_out[out_before.len() as int]);
            }
        }

        self.entries.insert(entry, meta);

        if lane == OrderLane::Cold {
            // Maintenance eviction: waits behind stamps/grows/earlier fenced evicts, then behind
            // the cross-lane Hot->Cold fence.
            if !self.stamping.is_empty()
                || !self.behind_grows.is_empty()
                || !self.behind_stamps.is_empty()
            {
                let waits = self.snapshot_stamping_keys();
                let growing = self.snapshot_behind_grow_owners();
                self.behind_stamps.push(BehindStamp {
                    waits,
                    growing,
                    entry,
                    lane: OrderLane::Cold,
                });
            } else {
                self.cold_evicts.push(ColdEvict { fence: None, entry });
            }
            return;
        }

        if waits_stamps
            && (!self.stamping.is_empty()
                || !self.behind_grows.is_empty()
                || !self.behind_stamps.is_empty())
        {
            let waits = self.snapshot_stamping_keys();
            let growing = self.snapshot_behind_grow_owners();
            self.behind_stamps.push(BehindStamp {
                waits,
                growing,
                entry,
                lane: OrderLane::Hot,
            });
            return;
        }

        let owned = match (owner, group) {
            (Some(o), Some(g)) => Some((o, g)),
            _ => None,
        };
        let ghost pre_enq_out = self.output.view();
        let mut added_keys: Vec<u64> = Vec::new();
        self.enqueue_entry(entry, owned, &mut added_keys);
        proof {
            assert(self.output.view().subrange(0, out_before.len() as int)
                =~= pre_enq_out.subrange(0, out_before.len() as int));
            assert(self.output.view()[out_before.len() as int]
                == pre_enq_out[out_before.len() as int]);
        }
    }

    fn remove_stamp_key_from_indexes(&mut self, key: u64, owner: Option<u64>, req_owner: Option<u64>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_entry == old(self).next_entry,
            final(self).next_submission == old(self).next_submission,
            final(self).outstanding == old(self).outstanding,
            final(self).output.view() == old(self).output.view(),
    {
        if let Some(o) = owner {
            if let Some(idx) = self.stamping_by_owner.find(&o) {
                let mut list: Vec<u64> = Vec::new();
                self.stamping_by_owner.swap_val(idx, &mut list);
                let remaining = vec_remove_first_u64(&list, key);
                if remaining.is_empty() {
                    let _ = self.stamping_by_owner.remove(&o);
                } else {
                    self.stamping_by_owner.set_val(idx, remaining);
                }
            }
        }
        if req_owner.is_none() {
            self.stamping_finish_keys = vec_remove_first_u64(&self.stamping_finish_keys, key);
        }
    }

    fn stamp_followed(&mut self, finished: u64, owner: Option<u64>, added: &Vec<u64>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_entry == old(self).next_entry,
            final(self).next_submission == old(self).next_submission,
            final(self).outstanding == old(self).outstanding,
            final(self).output.view() == old(self).output.view(),
    {
        let growing_owner = match owner {
            Some(o) if self.behind_grows.contains_key(&o) => Some(o),
            _ => None,
        };
        if (added.is_empty() && growing_owner.is_none()) || self.behind_stamps.is_empty() {
            return;
        }
        let mut any_match = false;
        let mut scan: usize = 0;
        while scan < self.behind_stamps.len()
            invariant
                self.spec_inv(),
                scan <= self.behind_stamps@.len(),
            decreases self.behind_stamps@.len() - scan,
        {
            if vec_contains_u64(&self.behind_stamps[scan].waits, finished) {
                any_match = true;
                break;
            }
            scan = scan + 1;
        }
        if !any_match {
            return;
        }
        let mut next_bs: Vec<BehindStamp> = Vec::new();
        let mut i: usize = 0;
        while i < self.behind_stamps.len()
            invariant
                self.spec_inv(),
                i <= self.behind_stamps@.len(),
            decreases self.behind_stamps@.len() - i,
        {
            let bs = &self.behind_stamps[i];
            if vec_contains_u64(&bs.waits, finished) {
                let mut waits = vec_remove_all_u64(&bs.waits, finished);
                let mut k: usize = 0;
                while k < added.len()
                    invariant
                        k <= added@.len(),
                    decreases added@.len() - k,
                {
                    waits.push(added[k]);
                    k = k + 1;
                }
                let mut growing = vec_clone_u64(&bs.growing);
                if let Some(o) = growing_owner {
                    if !vec_contains_u64(&growing, o) {
                        growing.push(o);
                    }
                }
                next_bs.push(BehindStamp {
                    waits,
                    growing,
                    entry: bs.entry,
                    lane: bs.lane,
                });
            } else {
                next_bs.push(BehindStamp {
                    waits: vec_clone_u64(&bs.waits),
                    growing: vec_clone_u64(&bs.growing),
                    entry: bs.entry,
                    lane: bs.lane,
                });
            }
            i = i + 1;
        }
        self.behind_stamps = next_bs;
    }

    fn handle_stamps_returned(&mut self, items: Vec<ReturnedStampItem>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_entry >= old(self).next_entry,
            final(self).next_submission >= old(self).next_submission,
            final(self).outstanding == old(self).outstanding,
            final(self).output.view().len() >= old(self).output.view().len(),
            final(self).output.view().subrange(0, old(self).output.view().len() as int)
                == old(self).output.view(),
    {
        let ghost out_before = old(self).output.view();
        let mut followed: Vec<(u64, Option<u64>, u32, Vec<u64>)> = Vec::new();
        let mut i: usize = 0;
        while i < items.len()
            invariant
                self.spec_inv(),
                self.next_entry >= old(self).next_entry,
                self.next_submission == old(self).next_submission,
                self.outstanding == old(self).outstanding,
                self.output.view().len() >= out_before.len(),
                self.output.view().subrange(0, out_before.len() as int) == out_before,
                i <= items@.len(),
            decreases items@.len() - i,
        {
            let ghost prev_out = self.output.view();
            match &items[i] {
                ReturnedStampItem::Matched { key } => {
                    let k = *key;
                    if let Some(waiting) = self.stamping.remove(&k) {
                        self.remove_stamp_key_from_indexes(k, waiting.owner, waiting.req_owner);
                        self.held_hot.push(waiting.entry);
                        if !waiting.following.is_empty() {
                            followed.push((k, waiting.owner, waiting.group, waiting.following));
                        }
                    }
                }
                ReturnedStampItem::Unmatched { meta } => {
                    let entry = self.alloc_entry();
                    self.output.push_back(OrderOutput::Stored { entry });
                    self.entries.insert(entry, meta.clone());
                    self.held_hot.push(entry);
                    proof {
                        assert(self.output.view().subrange(0, out_before.len() as int)
                            =~= prev_out.subrange(0, out_before.len() as int));
                    }
                }
            }
            i = i + 1;
        }

        let grow_start = self.held_hot.len() - self.held_hot_head;
        let mut f: usize = 0;
        while f < followed.len()
            invariant
                self.spec_inv(),
                self.next_entry >= old(self).next_entry,
                self.next_submission >= old(self).next_submission,
                self.outstanding == old(self).outstanding,
                self.output.view().len() >= out_before.len(),
                self.output.view().subrange(0, out_before.len() as int) == out_before,
                f <= followed@.len(),
            decreases followed@.len() - f,
        {
            let key = followed[f].0;
            let owner = followed[f].1;
            let group = followed[f].2;
            let following_entries = vec_clone_u64(&followed[f].3);
            let owned = match owner {
                Some(o) => Some((o, group)),
                None => None,
            };
            let mut added_keys: Vec<u64> = Vec::new();
            let mut j: usize = 0;
            while j < following_entries.len()
                invariant
                    self.spec_inv(),
                    self.next_entry >= old(self).next_entry,
                    self.next_submission >= old(self).next_submission,
                    self.outstanding == old(self).outstanding,
                    self.output.view().len() >= out_before.len(),
                    self.output.view().subrange(0, out_before.len() as int) == out_before,
                    j <= following_entries@.len(),
                decreases following_entries@.len() - j,
            {
                let ghost prev_out = self.output.view();
                self.enqueue_entry(following_entries[j], owned, &mut added_keys);
                proof {
                    assert(self.output.view().subrange(0, out_before.len() as int)
                        =~= prev_out.subrange(0, out_before.len() as int));
                }
                j = j + 1;
            }
            self.stamp_followed(key, owner, &added_keys);
            f = f + 1;
        }

        let ghost pre_coal_out = self.output.view();
        let logical_len = self.held_hot.len() - self.held_hot_head;
        if logical_len > grow_start && logical_len - grow_start >= 2 {
            self.output.push_back(OrderOutput::CoalesceWindow { from: grow_start });
            proof {
                assert(self.output.view().subrange(0, out_before.len() as int)
                    =~= pre_coal_out.subrange(0, out_before.len() as int));
            }
        }
    }

    fn handle_merge_held_grow(
        &mut self,
        target_entry: u64,
        absorbed_entry: u64,
        new_owners: Vec<u64>,
    )
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            !final(self).entries.dom_spec().contains(absorbed_entry),
            final(self).next_submission == old(self).next_submission,
            final(self).outstanding == old(self).outstanding,
            final(self).output.view() == old(self).output.view(),
    {
        held_remove_first(&mut self.held_hot, &mut self.held_hot_head, absorbed_entry);
        let _ = self.entries.remove(&absorbed_entry);
        if let Some(idx) = self.entries.find(&target_entry) {
            let mut meta = EntryMeta {
                kind: RequestKind::Other,
                owner: None,
                allow_stamp: false,
                take_away: TakeAway::None,
                grow_owners: Vec::new(),
                copy_kind: CopyKind::None,
            };
            self.entries.swap_val(idx, &mut meta);
            meta.grow_owners = new_owners;
            self.entries.set_val(idx, meta);
        }
    }

    fn handle_cancel_held_evicts(&mut self, dropped: Vec<u64>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            forall|i: int| 0 <= i < dropped@.len() ==> !final(self).entries.dom_spec().contains(dropped@[i]),
            final(self).next_submission == old(self).next_submission,
            final(self).outstanding == old(self).outstanding,
            final(self).output.view() == old(self).output.view(),
    {
        if dropped.is_empty() {
            return;
        }
        let mut next_hot: Vec<u64> = Vec::new();
        let mut i: usize = self.held_hot_head;
        while i < self.held_hot.len()
            invariant
                self.held_hot_head <= i <= self.held_hot@.len(),
            decreases self.held_hot@.len() - i,
        {
            if !vec_contains_u64(&dropped, self.held_hot[i]) {
                next_hot.push(self.held_hot[i]);
            }
            i = i + 1;
        }
        self.held_hot = next_hot;
        self.held_hot_head = 0;

        let mut next_cold: Vec<u64> = Vec::new();
        let mut j: usize = self.held_cold_head;
        while j < self.held_cold.len()
            invariant
                self.held_cold_head <= j <= self.held_cold@.len(),
            decreases self.held_cold@.len() - j,
        {
            if !vec_contains_u64(&dropped, self.held_cold[j]) {
                next_cold.push(self.held_cold[j]);
            }
            j = j + 1;
        }
        self.held_cold = next_cold;
        self.held_cold_head = 0;

        let mut next_bs: Vec<BehindStamp> = Vec::new();
        let mut k: usize = 0;
        while k < self.behind_stamps.len()
            invariant
                k <= self.behind_stamps@.len(),
            decreases self.behind_stamps@.len() - k,
        {
            let bs = &self.behind_stamps[k];
            if !vec_contains_u64(&dropped, bs.entry) {
                next_bs.push(BehindStamp {
                    waits: vec_clone_u64(&bs.waits),
                    growing: vec_clone_u64(&bs.growing),
                    entry: bs.entry,
                    lane: bs.lane,
                });
            }
            k = k + 1;
        }
        self.behind_stamps = next_bs;

        let mut next_ce: Vec<ColdEvict> = Vec::new();
        let mut m: usize = 0;
        while m < self.cold_evicts.len()
            invariant
                m <= self.cold_evicts@.len(),
            decreases self.cold_evicts@.len() - m,
        {
            if !vec_contains_u64(&dropped, self.cold_evicts[m].entry) {
                next_ce.push(self.cold_evicts[m]);
            }
            m = m + 1;
        }
        self.cold_evicts = next_ce;

        let mut d: usize = 0;
        while d < dropped.len()
            invariant
                self.spec_inv(),
                d <= dropped@.len(),
                self.next_submission == old(self).next_submission,
                self.outstanding == old(self).outstanding,
                self.output.view() == old(self).output.view(),
                forall|z: int| 0 <= z < d ==> !self.entries.dom_spec().contains(dropped@[z]),
            decreases dropped@.len() - d,
        {
            let _ = self.entries.remove(&dropped[d]);
            d = d + 1;
        }
    }

    fn all_waits_settled(&self, waits: &Vec<u64>) -> (res: bool)
        requires
            self.stamping.wf(),
        ensures
            res <==> forall|i: int|
                0 <= i < waits@.len() ==> !self.stamping.dom_spec().contains(waits@[i]),
    {
        let mut i: usize = 0;
        while i < waits.len()
            invariant
                self.stamping.wf(),
                i <= waits@.len(),
                forall|j: int|
                    0 <= j < i ==> !self.stamping.dom_spec().contains(waits@[j]),
            decreases waits@.len() - i,
        {
            if self.stamping.contains_key(&waits[i]) {
                return false;
            }
            i = i + 1;
        }
        true
    }

    fn handle_prepare_post(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_submission >= old(self).next_submission,
            final(self).outstanding == old(self).outstanding,
            final(self).owners == old(self).owners,
            final(self).entries == old(self).entries,
            final(self).output.view().len() >= old(self).output.view().len(),
            final(self).output.view().subrange(0, old(self).output.view().len() as int)
                == old(self).output.view(),
    {
        let ghost out_before = old(self).output.view();
        // 1. Release owners whose unanswered `Grow`s have completed.
        let mut ready_owners: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < self.behind_grows.len()
            invariant
                self.spec_inv(),
                i <= self.behind_grows.keys_spec().len(),
            decreases self.behind_grows.keys_spec().len() - i,
        {
            let owner = *self.behind_grows.key_at(i);
            if !self.grows_unanswered(owner) {
                ready_owners.push(owner);
            }
            i = i + 1;
        }
        let mut r: usize = 0;
        while r < ready_owners.len()
            invariant
                self.spec_inv(),
                self.next_submission >= old(self).next_submission,
                self.outstanding == old(self).outstanding,
                self.owners == old(self).owners,
                self.entries == old(self).entries,
                self.output.view().len() >= out_before.len(),
                self.output.view().subrange(0, out_before.len() as int) == out_before,
                r <= ready_owners@.len(),
            decreases ready_owners@.len() - r,
        {
            let owner = ready_owners[r];
            if let Some(bg) = self.behind_grows.remove(&owner) {
                let mut added_keys: Vec<u64> = Vec::new();
                let mut j: usize = 0;
                while j < bg.waiting.len()
                    invariant
                        self.spec_inv(),
                        self.next_submission >= old(self).next_submission,
                        self.outstanding == old(self).outstanding,
                        self.owners == old(self).owners,
                        self.entries == old(self).entries,
                        self.output.view().len() >= out_before.len(),
                        self.output.view().subrange(0, out_before.len() as int) == out_before,
                        j <= bg.waiting@.len(),
                    decreases bg.waiting@.len() - j,
                {
                    let ghost prev_out = self.output.view();
                    self.enqueue_entry(bg.waiting[j], Some((owner, bg.group)), &mut added_keys);
                    proof {
                        assert(self.output.view().subrange(0, out_before.len() as int)
                            =~= prev_out.subrange(0, out_before.len() as int));
                    }
                    j = j + 1;
                }
                if !self.behind_grows.contains_key(&owner) {
                    self.growth_ended(owner);
                }
            }
            r = r + 1;
        }

        // 2. Promote `behind_stamps` entries whose stamps and `behind_grows` have all settled.
        if self.behind_stamps.is_empty() {
            return;
        }
        let mut any_ready = false;
        let mut scan: usize = 0;
        while scan < self.behind_stamps.len()
            invariant
                self.spec_inv(),
                scan <= self.behind_stamps@.len(),
            decreases self.behind_stamps@.len() - scan,
        {
            let bs = &self.behind_stamps[scan];
            if bs.growing.is_empty() && self.all_waits_settled(&bs.waits) {
                any_ready = true;
                break;
            }
            scan = scan + 1;
        }
        if !any_ready {
            return;
        }
        let mut waiting: Vec<BehindStamp> = Vec::new();
        let mut promoted: Vec<(u64, OrderLane)> = Vec::new();
        let mut k: usize = 0;
        while k < self.behind_stamps.len()
            invariant
                self.spec_inv(),
                k <= self.behind_stamps@.len(),
            decreases self.behind_stamps@.len() - k,
        {
            let bs = &self.behind_stamps[k];
            if bs.growing.is_empty() && self.all_waits_settled(&bs.waits) {
                promoted.push((bs.entry, bs.lane));
            } else {
                waiting.push(BehindStamp {
                    waits: vec_clone_u64(&bs.waits),
                    growing: vec_clone_u64(&bs.growing),
                    entry: bs.entry,
                    lane: bs.lane,
                });
            }
            k = k + 1;
        }
        self.behind_stamps = waiting;

        let mut p: usize = 0;
        while p < promoted.len()
            invariant
                self.spec_inv(),
                p <= promoted@.len(),
            decreases promoted@.len() - p,
        {
            let (entry, lane) = promoted[p];
            match lane {
                OrderLane::Hot => self.held_hot.push(entry),
                OrderLane::Cold => self.cold_evicts.push(ColdEvict { fence: None, entry }),
            }
            p = p + 1;
        }
    }

    fn handle_commit_posted(&mut self, lane: OrderLane, entry: u64, response_bytes: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_submission == old(self).next_submission.saturating_add(1),
            !final(self).entries.dom_spec().contains(entry),
            final(self).output.view() == old(self).output.view(),
            (old(self).entries.dom_spec().contains(entry)
                && !old(self).spec_entry_is_reply(entry))
                ==> final(self).outstanding.dom_spec().contains(old(self).next_submission),
            (!old(self).entries.dom_spec().contains(entry)
                || old(self).spec_entry_is_reply(entry))
                ==> final(self).outstanding == old(self).outstanding,
    {
        match lane {
            OrderLane::Hot => {
                held_remove_first(&mut self.held_hot, &mut self.held_hot_head, entry);
            }
            OrderLane::Cold => {
                held_remove_first(&mut self.held_cold, &mut self.held_cold_head, entry);
            }
        }
        let number = self.alloc_submission();
        let Some(meta) = self.entries.remove(&entry) else {
            return;
        };
        if meta.is_reply() {
            return;
        }
        if let Some(owner) = meta.owner {
            if meta.take_away.is_some() {
                self.given_up.push(GivenUp {
                    owner,
                    take_away: meta.take_away,
                    number,
                });
            }
        }
        let is_multi_grow = matches!(meta.kind, RequestKind::Grow) && meta.grow_owners.len() > 1;
        let unanswered_owners = if is_multi_grow {
            vec_clone_u64(&meta.grow_owners)
        } else {
            Vec::new()
        };
        let attach_owner_group = match meta.kind {
            RequestKind::Attach { owner, group } => Some((owner, group)),
            _ => None,
        };
        let is_evict = meta.is_evict();
        let is_release_or_detach = meta.is_release_or_detach();
        let outlives_owner = meta.outlives_owner();
        if let Some(prev) = self.outstanding.insert(
            number,
            OutstandingEntry {
                owner: meta.owner,
                entry,
                response_bytes,
                lane,
                take_away: meta.take_away,
                grow_owners: meta.grow_owners,
                is_evict,
                is_release_or_detach,
                outlives_owner,
                attach_owner_group,
                copy_kind: meta.copy_kind,
            },
        ) {
            self.sub_owed(prev.lane, prev.response_bytes);
        }
        self.add_owed(lane, response_bytes);
        if is_multi_grow {
            self.unanswered_items.insert(number, unanswered_owners);
        }
    }

    fn earliest_unanswered_take_away(&self) -> (res: Option<u64>)
        requires
            self.outstanding.wf(),
        ensures
            match res {
                None => forall|i: int|
                    0 <= i < self.outstanding.keys_spec().len()
                        ==> !self.outstanding.vals_spec()[i].take_away.spec_is_some(),
                Some(min_num) => forall|i: int|
                    0 <= i < self.outstanding.keys_spec().len()
                        && self.outstanding.vals_spec()[i].take_away.spec_is_some()
                        ==> self.outstanding.keys_spec()[i] >= min_num,
            },
    {
        proof {
            self.outstanding.lemma_wf_lens();
        }
        let mut earliest: Option<u64> = None;
        let mut i: usize = 0;
        while i < self.outstanding.len()
            invariant
                self.outstanding.wf(),
                self.outstanding.vals_spec().len() == self.outstanding.keys_spec().len(),
                i <= self.outstanding.keys_spec().len(),
                match earliest {
                    None => forall|j: int|
                        0 <= j < i ==> !self.outstanding.vals_spec()[j].take_away.spec_is_some(),
                    Some(min_num) => forall|j: int|
                        0 <= j < i && self.outstanding.vals_spec()[j].take_away.spec_is_some()
                            ==> self.outstanding.keys_spec()[j] >= min_num,
                },
            decreases self.outstanding.keys_spec().len() - i,
        {
            if self.outstanding.val_at(i).take_away.is_some() {
                let num = *self.outstanding.key_at(i);
                earliest = match earliest {
                    None => Some(num),
                    Some(cur) => Some(if num < cur { num } else { cur }),
                };
            }
            i = i + 1;
        }
        earliest
    }

    fn handle_fence_cold_evicts(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_submission == old(self).next_submission,
            final(self).outstanding == old(self).outstanding,
            final(self).owners == old(self).owners,
            final(self).entries == old(self).entries,
            final(self).output.view() == old(self).output.view(),
    {
        if self.cold_evicts.is_empty() {
            return;
        }
        let mut gives_up_held = false;
        let mut i: usize = self.held_hot_head;
        while i < self.held_hot.len()
            invariant
                self.spec_inv(),
                self.held_hot_head <= i <= self.held_hot@.len(),
            decreases self.held_hot@.len() - i,
        {
            if self.entry_has_take_away(self.held_hot[i]) {
                gives_up_held = true;
                break;
            }
            i = i + 1;
        }
        if gives_up_held && self.cold_evicts[0].fence.is_none() {
            return;
        }
        let fence = self.next_submission;
        let earliest_unanswered = self.earliest_unanswered_take_away();
        if !gives_up_held && earliest_unanswered.is_none() {
            let mut k: usize = 0;
            while k < self.cold_evicts.len()
                invariant
                    self.spec_inv(),
                    k <= self.cold_evicts@.len(),
                decreases self.cold_evicts@.len() - k,
            {
                self.held_cold.push(self.cold_evicts[k].entry);
                k = k + 1;
            }
            self.cold_evicts.clear();
            return;
        }
        let mut passed = true;
        let mut remaining: Vec<ColdEvict> = Vec::new();
        let mut k: usize = 0;
        while k < self.cold_evicts.len()
            invariant
                self.spec_inv(),
                k <= self.cold_evicts@.len(),
            decreases self.cold_evicts@.len() - k,
        {
            let ce = self.cold_evicts[k];
            let set = match ce.fence {
                Some(s) => Some(s),
                None => if !gives_up_held { Some(fence) } else { None },
            };
            let fence_clear = match set {
                Some(s) => match earliest_unanswered {
                    None => true,
                    Some(num) => num >= s,
                },
                None => false,
            };
            passed = passed && fence_clear;
            if passed {
                self.held_cold.push(ce.entry);
            } else {
                remaining.push(ColdEvict {
                    fence: set,
                    entry: ce.entry,
                });
            }
            k = k + 1;
        }
        self.cold_evicts = remaining;
    }

    fn give_up_copy_internal(&mut self, copy: u64, group: u32, owner: Option<u64>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).outstanding == old(self).outstanding,
            final(self).last_completion_lane == old(self).last_completion_lane,
            final(self).output.view().len() >= old(self).output.view().len(),
            !final(self).copies.dom_spec().contains(copy),
            forall|c: u64|
                #[trigger] final(self).copies.dom_spec().contains(c) ==> (
                    old(self).copies.dom_spec().contains(c)
                        && final(self).copies.map_view()[c] == old(self).copies.map_view()[c]
                ),
    {
        let _ = self.copies.remove(&copy);
        let entry = self.alloc_entry();
        self.entries.insert(
            entry,
            EntryMeta {
                kind: RequestKind::Other,
                owner: None,
                allow_stamp: false,
                take_away: TakeAway::None,
                grow_owners: Vec::new(),
                copy_kind: CopyKind::Finish { copy },
            },
        );
        let key = self.alloc_submission();
        if let Some(o) = owner {
            match self.stamping_by_owner.find(&o) {
                Some(idx) => {
                    let mut list: Vec<u64> = Vec::new();
                    self.stamping_by_owner.swap_val(idx, &mut list);
                    list.push(key);
                    self.stamping_by_owner.set_val(idx, list);
                }
                None => {
                    let mut list: Vec<u64> = Vec::new();
                    list.push(key);
                    self.stamping_by_owner.insert(o, list);
                }
            }
        }
        self.stamping_finish_keys.push(key);
        self.stamping.insert(
            key,
            StampingEntry {
                owner,
                req_owner: None,
                group,
                entry,
                following: Vec::new(),
            },
        );
        self.output.push_back(OrderOutput::SendGiveUpCopyStamp {
            entry,
            copy,
            group,
            owner,
        });
    }

    fn handle_complete(&mut self, number: u64, kind: CompletionKind)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).output.view().len() > old(self).output.view().len(),
            !old(self).outstanding.dom_spec().contains(number) ==> (
                final(self).outstanding.dom_spec() == old(self).outstanding.dom_spec()
                    && final(self).output.view() == old(self).output.view().push(
                        OrderOutput::UnknownCompletion { number },
                    )
            ),
            old(self).outstanding.dom_spec().contains(number) ==> {
                &&& final(self).last_completion_lane.is_some()
                &&& (matches!(kind, CompletionKind::FollowedProgress)
                    ==> final(self).outstanding.dom_spec() == old(self).outstanding.dom_spec())
                &&& ((!matches!(kind, CompletionKind::FollowedProgress)
                    && !old(self).unanswered_items.dom_spec().contains(number))
                    ==> !final(self).outstanding.dom_spec().contains(number))
            },
    {
        // Step 1: Resolve the outstanding request (handling FollowedProgress & multi-item Grow).
        let (resolved_owner, entry, lane, retire_entry, is_multi_grow_item, outlives_owner, attach_owner_group, copy_kind) =
            if matches!(kind, CompletionKind::FollowedProgress) {
                let Some(out) = self.outstanding.get(&number) else {
                    self.output.push_back(OrderOutput::UnknownCompletion { number });
                    return;
                };
                (
                    out.owner,
                    out.entry,
                    out.lane,
                    false,
                    false,
                    out.outlives_owner,
                    out.attach_owner_group,
                    out.copy_kind,
                )
            } else {
                let item_owner = match kind {
                    CompletionKind::Place { owner } => Some(owner),
                    CompletionKind::Shortage { owner } => owner,
                    _ => None,
                };
                let mut matched_multi = false;
                let mut m_entry: u64 = 0;
                let mut m_lane = OrderLane::Hot;
                let mut m_retire = false;
                let mut m_outlives = false;
                let mut m_attach: Option<(u64, u32)> = None;
                let mut m_copy = CopyKind::None;

                if let Some(o) = item_owner {
                    if let Some(u_idx) = self.unanswered_items.find(&number) {
                        let has_item = match self.outstanding.get(&number) {
                            Some(out) => vec_contains_u64(&out.grow_owners, o),
                            None => false,
                        };
                        if has_item {
                            matched_multi = true;
                            if let Some(out) = self.outstanding.get(&number) {
                                m_entry = out.entry;
                                m_lane = out.lane;
                                m_outlives = out.outlives_owner;
                                m_attach = out.attach_owner_group;
                                m_copy = out.copy_kind;
                            }
                            let mut left: Vec<u64> = Vec::new();
                            self.unanswered_items.swap_val(u_idx, &mut left);
                            let remaining = vec_remove_all_u64(&left, o);
                            if remaining.is_empty() {
                                let _ = self.unanswered_items.remove(&number);
                                if let Some(removed) = self.outstanding.remove(&number) {
                                    self.sub_owed(removed.lane, removed.response_bytes);
                                }
                                m_retire = true;
                            } else {
                                self.unanswered_items.set_val(u_idx, remaining);
                                m_retire = false;
                            }
                        }
                    }
                }

                if matched_multi {
                    (
                        item_owner,
                        m_entry,
                        m_lane,
                        m_retire,
                        true,
                        m_outlives,
                        m_attach,
                        m_copy,
                    )
                } else {
                    let _ = self.unanswered_items.remove(&number);
                    let Some(out) = self.outstanding.remove(&number) else {
                        self.output.push_back(OrderOutput::UnknownCompletion { number });
                        proof {
                            assert(self.outstanding.dom_spec() =~= old(self).outstanding.dom_spec());
                        }
                        return;
                    };
                    self.sub_owed(out.lane, out.response_bytes);
                    (
                        out.owner,
                        out.entry,
                        out.lane,
                        true,
                        false,
                        out.outlives_owner,
                        out.attach_owner_group,
                        out.copy_kind,
                    )
                }
            };

        self.last_completion_lane = Some(lane);

        // Step 2: Check forgotten-owner drop / Place->Shortage / Copy give-up.
        let forgotten = match resolved_owner {
            Some(o) => !self.owners.contains_key(&o),
            None => false,
        };
        let outlives = matches!(
            kind,
            CompletionKind::Committed | CompletionKind::Shortage { .. }
        ) || outlives_owner;

        if forgotten && !outlives {
            if matches!(kind, CompletionKind::Place { .. }) {
                self.output.push_back(OrderOutput::ForgottenPlaceAsShortage {
                    number,
                    entry,
                    owner: resolved_owner,
                    retire_entry,
                    is_multi_grow_item,
                });
                return;
            }
            if let CompletionKind::Copy { group, .. } = kind {
                self.give_up_copy_internal(number, group, resolved_owner);
            }
            self.output.push_back(OrderOutput::DropForgotten {
                entry,
                retire_entry,
            });
            return;
        }

        // Step 3: Apply map-side protocol transitions (Attach, Copy, Finish).
        let mut attached_out: Option<(u64, u32, u32, Vec<u64>)> = None;
        let mut finish_owner_out: Option<u64> = None;

        if let Some((a_owner, a_group)) = attach_owner_group {
            match kind {
                CompletionKind::Attached { slot } => {
                    if let Some(idx) = self.owners.find(&a_owner) {
                        let g = self.owners.val_at(idx).group;
                        self.owners.set_val(idx, OwnerEntry { group: g, slot: Some(slot) });
                    }
                    let unmapped_ids = match self.unmapped.remove(&a_owner) {
                        Some(ids) => ids,
                        None => Vec::new(),
                    };
                    attached_out = Some((a_owner, a_group, slot, unmapped_ids));
                }
                CompletionKind::Shortage { .. } | CompletionKind::Refused => {
                    self.remove_owner_and_unmapped(a_owner);
                }
                _ => {}
            }
        }

        match (copy_kind, kind) {
            (CopyKind::Store { group }, CompletionKind::Copy { deadline_ns, .. }) => {
                self.copies.insert(
                    number,
                    CopyEntry {
                        group,
                        owner: None,
                        deadline_ns,
                    },
                );
            }
            (CopyKind::OwnerCopy { owner }, CompletionKind::Copy { group, deadline_ns }) => {
                self.copies.insert(
                    number,
                    CopyEntry {
                        group,
                        owner: Some(owner),
                        deadline_ns,
                    },
                );
                self.filling.insert(number, owner);
            }
            (CopyKind::SwapOut, CompletionKind::Copy { group, deadline_ns }) => {
                self.copies.insert(
                    number,
                    CopyEntry {
                        group,
                        owner: None,
                        deadline_ns,
                    },
                );
            }
            (CopyKind::Finish { copy }, _) => {
                let _ = self.copies.remove(&copy);
                if let Some(owner) = self.filling.remove(&copy) {
                    if matches!(kind, CompletionKind::CopyFinished { ok: true }) {
                        finish_owner_out = Some(owner);
                    }
                }
            }
            _ => {}
        }

        self.output.push_back(OrderOutput::Completed {
            number,
            entry,
            owner: resolved_owner,
            lane,
            retire_entry,
            is_multi_grow_item,
            attached: attached_out,
            finish_owner: finish_owner_out,
        });
    }

    fn handle_buffer_unmapped(&mut self, owner: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).next_submission == old(self).next_submission,
            final(self).outstanding == old(self).outstanding,
            final(self).owners == old(self).owners,
            if old(self).spec_owner_unattached(owner) {
                final(self).next_mapping == old(self).next_mapping.saturating_add(1)
                    && final(self).unmapped.dom_spec().contains(owner)
                    && final(self).output.view() == old(self).output.view().push(
                        OrderOutput::UnmappedBuffered {
                            mapping_id: Some(old(self).next_mapping),
                        },
                    )
            } else {
                final(self).next_mapping == old(self).next_mapping
                    && final(self).unmapped == old(self).unmapped
                    && final(self).output.view() == old(self).output.view().push(
                        OrderOutput::UnmappedBuffered { mapping_id: None },
                    )
            },
    {
        let can_buffer = match self.owners.get(&owner) {
            Some(entry) => entry.slot.is_none(),
            None => false,
        };
        if !can_buffer {
            self.output.push_back(OrderOutput::UnmappedBuffered { mapping_id: None });
            return;
        }
        let mapping_id = self.alloc_mapping();
        match self.unmapped.find(&owner) {
            Some(idx) => {
                let mut list: Vec<u64> = Vec::new();
                self.unmapped.swap_val(idx, &mut list);
                list.push(mapping_id);
                self.unmapped.set_val(idx, list);
            }
            None => {
                let mut list: Vec<u64> = Vec::new();
                list.push(mapping_id);
                self.unmapped.insert(owner, list);
            }
        }
        self.output.push_back(OrderOutput::UnmappedBuffered {
            mapping_id: Some(mapping_id),
        });
    }

    fn handle_prune_given_up(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).given_up@.len() <= old(self).given_up@.len(),
            final(self).next_submission == old(self).next_submission,
            final(self).outstanding == old(self).outstanding,
            final(self).owners == old(self).owners,
            final(self).output.view() == old(self).output.view(),
    {
        if self.given_up.is_empty() {
            return;
        }
        let mut earliest: DenseMap<u64, u64> = DenseMap::new();
        let mut i: usize = 0;
        while i < self.outstanding.len()
            invariant
                self.spec_inv(),
                earliest.wf(),
                i <= self.outstanding.keys_spec().len(),
            decreases self.outstanding.keys_spec().len() - i,
        {
            let number = *self.outstanding.key_at(i);
            let out = self.outstanding.val_at(i);
            if !out.grow_owners.is_empty() {
                let mut k: usize = 0;
                while k < out.grow_owners.len()
                    invariant
                        self.spec_inv(),
                        earliest.wf(),
                        i < self.outstanding.keys_spec().len(),
                        k <= out.grow_owners@.len(),
                    decreases out.grow_owners@.len() - k,
                {
                    let of = out.grow_owners[k];
                    if self.item_unanswered(number, of) {
                        match earliest.find(&of) {
                            Some(idx) => {
                                let cur = *earliest.val_at(idx);
                                if number < cur {
                                    earliest.set_val(idx, number);
                                }
                            }
                            None => {
                                earliest.insert(of, number);
                            }
                        }
                    }
                    k = k + 1;
                }
            } else if let Some(of) = out.owner {
                match earliest.find(&of) {
                    Some(idx) => {
                        let cur = *earliest.val_at(idx);
                        if number < cur {
                            earliest.set_val(idx, number);
                        }
                    }
                    None => {
                        earliest.insert(of, number);
                    }
                }
            }
            i = i + 1;
        }

        let mut kept: Vec<GivenUp> = Vec::new();
        let mut g: usize = 0;
        while g < self.given_up.len()
            invariant
                earliest.wf(),
                g <= self.given_up@.len(),
                kept@.len() <= g,
            decreases self.given_up@.len() - g,
        {
            let rec = self.given_up[g];
            if let Some(first) = earliest.get(&rec.owner) {
                if rec.number > *first {
                    kept.push(rec);
                }
            }
            g = g + 1;
        }
        self.given_up = kept;
    }

    fn handle_tick_copies(&mut self, now_ns: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            forall|copy: u64|
                final(self).copies.dom_spec().contains(copy) ==> match final(self).copies.map_view()[copy].deadline_ns {
                    Some(due) => due > now_ns,
                    None => true,
                },
    {
        proof {
            self.copies.lemma_wf_lens();
        }
        let mut late: Vec<(u64, u32, Option<u64>)> = Vec::new();
        let mut i: usize = 0;
        while i < self.copies.len()
            invariant
                self.spec_inv(),
                self.copies == old(self).copies,
                self.copies.vals_spec().len() == self.copies.keys_spec().len(),
                i <= self.copies.keys_spec().len(),
                forall|j: int|
                    0 <= j < i ==> (match (#[trigger] self.copies.vals_spec()[j]).deadline_ns {
                        Some(due) if due <= now_ns => exists|m: int|
                            0 <= m < late@.len() && late@[m].0 == self.copies.keys_spec()[j],
                        _ => true,
                    }),
            decreases self.copies.keys_spec().len() - i,
        {
            let entry = *self.copies.val_at(i);
            let ghost prev_late = late@;
            if let Some(due) = entry.deadline_ns {
                if due <= now_ns {
                    late.push((*self.copies.key_at(i), entry.group, entry.owner));
                    proof {
                        let m = (late@.len() - 1) as int;
                        assert(0 <= m < late@.len() && late@[m].0 == self.copies.keys_spec()[i as int]);
                    }
                }
            }
            proof {
                assert forall|j: int| 0 <= j < i implies (match (#[trigger] self.copies.vals_spec()[j]).deadline_ns {
                    Some(due) if due <= now_ns => exists|m: int|
                        0 <= m < late@.len() && late@[m].0 == self.copies.keys_spec()[j],
                    _ => true,
                }) by {
                    if let Some(due) = self.copies.vals_spec()[j].deadline_ns {
                        if due <= now_ns {
                            let m = choose|m: int|
                                0 <= m < prev_late.len() && prev_late[m].0 == self.copies.keys_spec()[j];
                            assert(late@[m] == prev_late[m]);
                        }
                    }
                };
            }
            i = i + 1;
        }
        let mut k: usize = 0;
        while k < late.len()
            invariant
                self.spec_inv(),
                k <= late@.len(),
                forall|m: int| 0 <= m < k ==> !self.copies.dom_spec().contains(late@[m].0),
                forall|c: u64|
                    #[trigger] self.copies.dom_spec().contains(c) ==> (
                        old(self).copies.dom_spec().contains(c)
                            && self.copies.map_view()[c] == old(self).copies.map_view()[c]
                    ),
            decreases late@.len() - k,
        {
            let ghost prev_copies = self.copies;
            let (copy, group, owner) = late[k];
            self.give_up_copy_internal(copy, group, owner);
            proof {
                assert forall|m: int| 0 <= m < k + 1 implies !self.copies.dom_spec().contains(late@[m].0) by {
                    if m < k {
                        assert(!prev_copies.dom_spec().contains(late@[m].0));
                    } else {
                        assert(late@[m].0 == copy);
                    }
                };
                assert forall|c: u64| self.copies.dom_spec().contains(c) implies (
                    old(self).copies.dom_spec().contains(c)
                        && self.copies.map_view()[c] == old(self).copies.map_view()[c]
                ) by {
                    assert(prev_copies.dom_spec().contains(c));
                    assert(self.copies.map_view()[c] == prev_copies.map_view()[c]);
                };
            }
            k = k + 1;
        }
        proof {
            assert forall|copy: u64| self.copies.dom_spec().contains(copy) implies match self.copies.map_view()[copy].deadline_ns {
                Some(due) => due > now_ns,
                None => true,
            } by {
                assert(old(self).copies.dom_spec().contains(copy));
                let idx = choose|j: int|
                    0 <= j < old(self).copies.keys_spec().len()
                        && old(self).copies.keys_spec()[j] == copy;
                old(self).copies.lemma_map_view_at(idx);
                if let Some(due) = self.copies.map_view()[copy].deadline_ns {
                    if due <= now_ns {
                        let m = choose|m: int| 0 <= m < late@.len() && late@[m].0 == copy;
                        assert(!self.copies.dom_spec().contains(late@[m].0));
                        assert(false);
                    }
                }
            };
        }
    }
}

impl Default for QueueOrder {
    fn default() -> Self {
        Self::new()
    }
}

impl Machine for QueueOrder {
    type Input = OrderInput;
    type Output = OrderOutput;

    open spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(prev: Self, next: Self, input: Self::Input) -> bool {
        &&& prev.spec_inv()
        &&& next.spec_inv()
        &&& match input {
            OrderInput::Submit {
                meta,
                direct_cold,
                ..
            } => {
                &&& next.spec_next_entry() == prev.spec_next_entry().saturating_add(1)
                &&& next.spec_next_submission() >= prev.spec_next_submission()
                &&& next.spec_entries_dom().contains(prev.spec_next_entry())
                &&& next.spec_outstanding_dom() == prev.spec_outstanding_dom()
                &&& next.spec_outputs().len() > prev.spec_outputs().len()
                &&& next.spec_outputs().subrange(0, prev.spec_outputs().len() as int)
                    == prev.spec_outputs()
                &&& next.spec_outputs()[prev.spec_outputs().len() as int]
                    == (OrderOutput::Stored {
                    entry: prev.spec_next_entry(),
                })
                &&& (!direct_cold ==> match meta.kind {
                    RequestKind::Attach { owner, .. } => next.spec_owners_dom().contains(owner),
                    RequestKind::Detach { owner } => !next.spec_owners_dom().contains(owner)
                        && !next.spec_unmapped_dom().contains(owner),
                    _ => true,
                })
            }
            OrderInput::StampsReturned { .. } => {
                &&& next.spec_next_entry() >= prev.spec_next_entry()
                &&& next.spec_next_submission() >= prev.spec_next_submission()
                &&& next.spec_outstanding_dom() == prev.spec_outstanding_dom()
                &&& next.spec_outputs().len() >= prev.spec_outputs().len()
                &&& next.spec_outputs().subrange(0, prev.spec_outputs().len() as int)
                    == prev.spec_outputs()
            }
            OrderInput::MergeHeldGrow {
                absorbed_entry, ..
            } => {
                &&& !next.spec_entries_dom().contains(absorbed_entry)
                &&& next.spec_next_submission() == prev.spec_next_submission()
                &&& next.spec_outstanding_dom() == prev.spec_outstanding_dom()
                &&& next.spec_outputs() == prev.spec_outputs()
            }
            OrderInput::CancelHeldEvicts { dropped } => {
                &&& forall|i: int|
                    0 <= i < dropped@.len() ==> !next.spec_entries_dom().contains(dropped@[i])
                &&& next.spec_next_submission() == prev.spec_next_submission()
                &&& next.spec_outstanding_dom() == prev.spec_outstanding_dom()
                &&& next.spec_outputs() == prev.spec_outputs()
            }
            OrderInput::PreparePost => {
                &&& next.spec_next_submission() >= prev.spec_next_submission()
                &&& next.spec_outstanding_dom() == prev.spec_outstanding_dom()
                &&& next.spec_owners_dom() == prev.spec_owners_dom()
                &&& next.spec_entries_dom() == prev.spec_entries_dom()
                &&& next.spec_outputs().len() >= prev.spec_outputs().len()
                &&& next.spec_outputs().subrange(0, prev.spec_outputs().len() as int)
                    == prev.spec_outputs()
            }
            OrderInput::CommitPosted { entry, .. } => {
                &&& next.spec_next_submission() == prev.spec_next_submission().saturating_add(1)
                &&& !next.spec_entries_dom().contains(entry)
                &&& next.spec_outputs() == prev.spec_outputs()
                &&& ((prev.spec_entries_dom().contains(entry) && !prev.spec_entry_is_reply(entry))
                    ==> next.spec_outstanding_dom().contains(prev.spec_next_submission()))
                &&& ((!prev.spec_entries_dom().contains(entry) || prev.spec_entry_is_reply(entry))
                    ==> next.spec_outstanding_dom() == prev.spec_outstanding_dom())
            }
            OrderInput::FenceColdEvicts => {
                &&& next.spec_next_submission() == prev.spec_next_submission()
                &&& next.spec_outstanding_dom() == prev.spec_outstanding_dom()
                &&& next.spec_owners_dom() == prev.spec_owners_dom()
                &&& next.spec_entries_dom() == prev.spec_entries_dom()
                &&& next.spec_outputs() == prev.spec_outputs()
            }
            OrderInput::UnsolicitedCompletion => {
                &&& next.spec_last_completion_lane().is_none()
                &&& next.spec_next_submission() == prev.spec_next_submission()
                &&& next.spec_outstanding_dom() == prev.spec_outstanding_dom()
                &&& next.spec_owners_dom() == prev.spec_owners_dom()
                &&& next.spec_outputs() == prev.spec_outputs()
            }
            OrderInput::Complete { number, kind } => {
                &&& next.spec_outputs().len() > prev.spec_outputs().len()
                &&& (!prev.spec_outstanding_dom().contains(number) ==> (
                    next.spec_outstanding_dom() == prev.spec_outstanding_dom()
                        && next.spec_outputs() == prev.spec_outputs().push(
                            OrderOutput::UnknownCompletion { number },
                        )
                ))
                &&& (prev.spec_outstanding_dom().contains(number) ==> (
                    next.spec_last_completion_lane().is_some()
                        && (matches!(kind, CompletionKind::FollowedProgress)
                            ==> next.spec_outstanding_dom() == prev.spec_outstanding_dom())
                ))
            }
            OrderInput::BufferUnmapped { owner } => {
                &&& next.spec_next_submission() == prev.spec_next_submission()
                &&& next.spec_outstanding_dom() == prev.spec_outstanding_dom()
                &&& next.spec_owners_dom() == prev.spec_owners_dom()
                &&& if prev.spec_owner_unattached(owner) {
                    next.spec_next_mapping() == prev.spec_next_mapping().saturating_add(1)
                        && next.spec_unmapped_dom().contains(owner)
                        && next.spec_outputs() == prev.spec_outputs().push(
                            OrderOutput::UnmappedBuffered {
                                mapping_id: Some(prev.spec_next_mapping()),
                            },
                        )
                } else {
                    next.spec_next_mapping() == prev.spec_next_mapping()
                        && next.spec_unmapped_dom() == prev.spec_unmapped_dom()
                        && next.spec_outputs() == prev.spec_outputs().push(
                            OrderOutput::UnmappedBuffered { mapping_id: None },
                        )
                }
            }
            OrderInput::PruneGivenUp => {
                &&& next.spec_given_up_len() <= prev.spec_given_up_len()
                &&& next.spec_next_submission() == prev.spec_next_submission()
                &&& next.spec_outstanding_dom() == prev.spec_outstanding_dom()
                &&& next.spec_owners_dom() == prev.spec_owners_dom()
                &&& next.spec_outputs() == prev.spec_outputs()
            }
            OrderInput::Lent { owner } => {
                &&& !next.spec_owners_dom().contains(owner)
                &&& !next.spec_unmapped_dom().contains(owner)
                &&& next.spec_next_submission() == prev.spec_next_submission()
                &&& next.spec_outstanding_dom() == prev.spec_outstanding_dom()
                &&& next.spec_outputs().len() >= prev.spec_outputs().len()
                &&& next.spec_outputs().subrange(0, prev.spec_outputs().len() as int)
                    == prev.spec_outputs()
            }
            OrderInput::TickCopies { now_ns } => {
                forall|copy: u64|
                    next.spec_copies_dom().contains(copy) ==> match next.spec_copy_deadline(copy) {
                        Some(due) => due > now_ns,
                        None => true,
                    }
            }
        }
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            OrderInput::Submit {
                meta,
                lane,
                direct_cold,
            } => self.handle_submit(meta, lane, direct_cold),
            OrderInput::StampsReturned { items } => self.handle_stamps_returned(items),
            OrderInput::MergeHeldGrow {
                target_entry,
                absorbed_entry,
                new_owners,
            } => self.handle_merge_held_grow(target_entry, absorbed_entry, new_owners),
            OrderInput::CancelHeldEvicts { dropped } => self.handle_cancel_held_evicts(dropped),
            OrderInput::PreparePost => self.handle_prepare_post(),
            OrderInput::CommitPosted {
                lane,
                entry,
                response_bytes,
            } => self.handle_commit_posted(lane, entry, response_bytes),
            OrderInput::FenceColdEvicts => self.handle_fence_cold_evicts(),
            OrderInput::UnsolicitedCompletion => {
                self.last_completion_lane = None;
            }
            OrderInput::Complete { number, kind } => self.handle_complete(number, kind),
            OrderInput::BufferUnmapped { owner } => self.handle_buffer_unmapped(owner),
            OrderInput::PruneGivenUp => self.handle_prune_given_up(),
            OrderInput::Lent { owner } => self.remove_owner_and_unmapped(owner),
            OrderInput::TickCopies { now_ns } => self.handle_tick_copies(now_ns),
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.output.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;

    fn drain(order: &mut QueueOrder) -> Vec<OrderOutput> {
        let mut out = Vec::new();
        while let Some(o) = order.next() {
            out.push(o);
        }
        out
    }

    fn attach_meta(owner: u64, group: u32) -> EntryMeta {
        EntryMeta {
            kind: RequestKind::Attach { owner, group },
            owner: Some(owner),
            allow_stamp: true,
            take_away: TakeAway::None,
            grow_owners: Vec::new(),
            copy_kind: CopyKind::None,
        }
    }

    fn release_meta(owner: u64, class: u8, at: u32, count: u32) -> EntryMeta {
        EntryMeta {
            kind: RequestKind::Release,
            owner: Some(owner),
            allow_stamp: true,
            take_away: TakeAway::Range {
                class,
                from: at,
                to: at.saturating_add(count),
            },
            grow_owners: Vec::new(),
            copy_kind: CopyKind::None,
        }
    }

    fn detach_meta(owner: u64) -> EntryMeta {
        EntryMeta {
            kind: RequestKind::Detach { owner },
            owner: Some(owner),
            allow_stamp: true,
            take_away: TakeAway::All,
            grow_owners: Vec::new(),
            copy_kind: CopyKind::None,
        }
    }

    fn grow_meta(owners: Vec<u64>) -> EntryMeta {
        EntryMeta {
            kind: RequestKind::Grow,
            owner: if owners.len() == 1 {
                Some(owners[0])
            } else {
                None
            },
            allow_stamp: true,
            take_away: TakeAway::None,
            grow_owners: owners,
            copy_kind: CopyKind::None,
        }
    }

    fn evict_meta() -> EntryMeta {
        EntryMeta {
            kind: RequestKind::Evict,
            owner: None,
            allow_stamp: true,
            take_away: TakeAway::None,
            grow_owners: Vec::new(),
            copy_kind: CopyKind::None,
        }
    }

    #[test]
    fn behind_grows_and_cold_evict_fence_order() {
        let mut order = QueueOrder::new();
        order.take(OrderInput::Submit {
            meta: attach_meta(7, 0),
            lane: OrderLane::Hot,
            direct_cold: false,
        });
        let _ = drain(&mut order);
        order.take(OrderInput::Submit {
            meta: grow_meta(vec![7]),
            lane: OrderLane::Hot,
            direct_cold: false,
        });
        let _ = drain(&mut order);

        // Post Attach and Grow.
        order.take(OrderInput::PreparePost);
        let hot: Vec<u64> = order.held(OrderLane::Hot).to_vec();
        assert_eq!(hot.len(), 2);
        let grow_sub = order.next_submission() + 1;
        for entry in hot {
            order.take(OrderInput::CommitPosted {
                lane: OrderLane::Hot,
                entry,
                response_bytes: 64,
            });
        }

        // Release while Grow is unanswered goes to behind_grows; maintenance Evict goes to behind_stamps.
        order.take(OrderInput::Submit {
            meta: release_meta(7, 0, 0, 1),
            lane: OrderLane::Hot,
            direct_cold: false,
        });
        let rel_out = drain(&mut order);
        assert!(
            rel_out
                .iter()
                .all(|o| !matches!(o, OrderOutput::SendStamp { .. }))
        );

        order.take(OrderInput::Submit {
            meta: evict_meta(),
            lane: OrderLane::Cold,
            direct_cold: false,
        });
        let _ = drain(&mut order);
        assert!(order.has_held_evicts());
        assert!(order.held(OrderLane::Cold).is_empty());

        // Complete Grow -> PreparePost releases Release for stamping, Evict still waits.
        order.take(OrderInput::Complete {
            number: grow_sub,
            kind: CompletionKind::Place { owner: 7 },
        });
        let _ = drain(&mut order);
        order.take(OrderInput::PreparePost);
        let prep_out = drain(&mut order);
        assert!(
            prep_out
                .iter()
                .any(|o| matches!(o, OrderOutput::SendStamp { group: 0, .. }))
        );
        assert!(order.held(OrderLane::Cold).is_empty());

        // Return stamp for Release -> PreparePost moves Evict to cold_evicts; post Release;
        // FenceColdEvicts holds Evict until Release completes.
        let cands = order.stamping_candidates(Some(7));
        assert_eq!(cands.len(), 1);
        order.take(OrderInput::StampsReturned {
            items: vec![ReturnedStampItem::Matched { key: cands[0].key }],
        });
        let _ = drain(&mut order);
        order.take(OrderInput::PreparePost);
        let rel_entry = order.held(OrderLane::Hot)[0];
        let rel_sub = order.next_submission();
        order.take(OrderInput::CommitPosted {
            lane: OrderLane::Hot,
            entry: rel_entry,
            response_bytes: 64,
        });
        order.take(OrderInput::FenceColdEvicts);
        assert!(order.held(OrderLane::Cold).is_empty());

        // Complete Release -> FenceColdEvicts promotes Evict onto held_cold!
        order.take(OrderInput::Complete {
            number: rel_sub,
            kind: CompletionKind::Other,
        });
        let _ = drain(&mut order);
        order.take(OrderInput::FenceColdEvicts);
        assert_eq!(order.held(OrderLane::Cold).len(), 1);
    }

    #[test]
    fn tick_copies_never_double_gives_up_and_unmapped_flushes_on_attach() {
        let mut order = QueueOrder::new();
        order.take(OrderInput::Submit {
            meta: attach_meta(1, 2),
            lane: OrderLane::Hot,
            direct_cold: false,
        });
        let _ = drain(&mut order);
        let attach_entry = order.held(OrderLane::Hot)[0];
        let attach_sub = order.next_submission();
        order.take(OrderInput::CommitPosted {
            lane: OrderLane::Hot,
            entry: attach_entry,
            response_bytes: 64,
        });

        // Buffer two unmapped completions before Attached arrives.
        order.take(OrderInput::BufferUnmapped { owner: 1 });
        order.take(OrderInput::BufferUnmapped { owner: 1 });
        let buf_out = drain(&mut order);
        assert_eq!(buf_out.len(), 2);

        // Attach completes -> flushes both unmapped IDs and records slot.
        order.take(OrderInput::Complete {
            number: attach_sub,
            kind: CompletionKind::Attached { slot: 9 },
        });
        let comp_out = drain(&mut order);
        assert!(matches!(
            comp_out.as_slice(),
            [OrderOutput::Completed {
                attached: Some((1, 2, 9, ids)),
                ..
            }] if ids.len() == 2
        ));
        assert_eq!(order.slot_of(1), Some(9));

        // Submit a Store copy, complete with Copy deadline 100ns, tick at 100ns -> 1 give-up,
        // tick at 200ns -> 0 give-ups.
        order.take(OrderInput::Submit {
            meta: EntryMeta {
                kind: RequestKind::Other,
                owner: None,
                allow_stamp: false,
                take_away: TakeAway::None,
                grow_owners: Vec::new(),
                copy_kind: CopyKind::Store { group: 2 },
            },
            lane: OrderLane::Hot,
            direct_cold: false,
        });
        let _ = drain(&mut order);
        let store_entry = order.held(OrderLane::Hot)[0];
        let store_sub = order.next_submission();
        order.take(OrderInput::CommitPosted {
            lane: OrderLane::Hot,
            entry: store_entry,
            response_bytes: 64,
        });
        order.take(OrderInput::Complete {
            number: store_sub,
            kind: CompletionKind::Copy {
                group: 2,
                deadline_ns: Some(100),
            },
        });
        let _ = drain(&mut order);
        assert_eq!(order.earliest_copy_deadline_ns(), Some(100));

        order.take(OrderInput::TickCopies { now_ns: 100 });
        let first_tick = drain(&mut order);
        assert_eq!(first_tick.len(), 1);
        assert!(matches!(
            first_tick[0],
            OrderOutput::SendGiveUpCopyStamp {
                copy,
                group: 2,
                owner: None,
                ..
            } if copy == store_sub
        ));
        assert_eq!(order.earliest_copy_deadline_ns(), None);

        order.take(OrderInput::TickCopies { now_ns: 200 });
        assert!(drain(&mut order).is_empty());

        // Detach removes owner cleanly.
        order.take(OrderInput::Submit {
            meta: detach_meta(1),
            lane: OrderLane::Hot,
            direct_cold: false,
        });
        let _ = drain(&mut order);
        assert_eq!(order.group_of(1), None);
    }
}
