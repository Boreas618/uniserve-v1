//! Verified scheduler lifecycle, drain-completion, and execution-tracking state machine.
//!
//! [`Control`] consolidates every scheduler boundary and in-flight execution protocol state
//! outside [`super::Serving`]'s step/context/request ledger:
//!
//! - **Lifecycle boundaries**: pause/halt (`Halt::{None, Asked, Granted}`), boundary reply
//!   readiness, resume (releasing deferred placements, reopening admission, cancelling an active
//!   drain), in-place generation trial gating, and stopped termination.
//! - **Drain lifecycle**: shrinking and lending drain progress (`flushing`, `flushed_published`,
//!   `shrinking`, `retry_shrink`, `giving`, `lent_evicted`, `lent_shrunk`, `lent`,
//!   `deferred_lends`) and session admission open/close (`states_admission`, `admission_closed`).
//! - **Execution tracking**: in-flight `Grow` tokens (`growing`), placements deferred while
//!   paused (`deferred_places`), detaching owners (`detaching`), retiring slot rows awaiting
//!   batch stamps (`retiring`), shortage-yielding requests (`yielding`), pending relief credits
//!   (`credited`), per-step group shortages (`shortages`), per-request lacked pages (`lacked`),
//!   and monotonic carrier-batch urgency (`pending_carriers`).
//!
//! Every state mutation passes exclusively through [`Machine::take`]; all internal mutators are
//! private, leaving only [`Machine::take`], [`Machine::next`], and read-only accessors public.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::fault::{GroupId, RequestId};
use crate::machine::Machine;

use super::{Grow, Lend};

verus! {

/// A page size as the allocator places it: `(arena, page_bytes, alignment)`.
pub type PageSize = (u32, u64, u64);

/// Pages counted per [`PageSize`], stored as `(size, pages)` pairs with distinct sizes and
/// strictly positive page counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PagePlaces {
    pub entries: Vec<(PageSize, u64)>,
}

impl PagePlaces {
    /// An empty page-place count.
    pub fn empty() -> (res: Self)
        ensures
            res.entries@.len() == 0,
    {
        PagePlaces { entries: Vec::new() }
    }

    /// Whether no page size carries a non-zero count.
    pub fn is_empty(&self) -> (res: bool)
        ensures
            res <==> self.entries@.len() == 0,
    {
        self.entries.len() == 0
    }

    /// The pages counted for `size`, or `0` if absent.
    pub fn get(&self, size: PageSize) -> (res: u64) {
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                i <= self.entries@.len(),
            decreases self.entries@.len() - i,
        {
            let entry = self.entries[i];
            if entry.0.0 == size.0 && entry.0.1 == size.1 && entry.0.2 == size.2 {
                return entry.1;
            }
            i += 1;
        }
        0
    }

    /// Adds `pages` to `size` (saturating), ignoring zero increments.
    fn add_entry(&mut self, size: PageSize, pages: u64) {
        if pages == 0 {
            return;
        }
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                i <= self.entries@.len(),
            decreases self.entries@.len() - i,
        {
            let entry = self.entries[i];
            if entry.0.0 == size.0 && entry.0.1 == size.1 && entry.0.2 == size.2 {
                let sum = if u64::MAX - entry.1 < pages { u64::MAX } else { entry.1 + pages };
                self.entries.set(i, (size, sum));
                return;
            }
            i += 1;
        }
        self.entries.push((size, pages));
    }

    /// Adds every entry of `other` into `self` (saturating).
    fn add_all(&mut self, other: &PagePlaces) {
        let mut i: usize = 0;
        while i < other.entries.len()
            invariant
                i <= other.entries@.len(),
            decreases other.entries@.len() - i,
        {
            let entry = other.entries[i];
            self.add_entry(entry.0, entry.1);
            i += 1;
        }
    }

    /// Returns the pages in `self` strictly exceeding `other` per page size.
    fn beyond(&self, other: &PagePlaces) -> (res: PagePlaces) {
        let mut out: Vec<(PageSize, u64)> = Vec::new();
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                i <= self.entries@.len(),
            decreases self.entries@.len() - i,
        {
            let entry = self.entries[i];
            let sub = other.get(entry.0);
            if entry.1 > sub {
                out.push((entry.0, entry.1 - sub));
            }
            i += 1;
        }
        PagePlaces { entries: out }
    }
}

/// How far a `Halt` boundary progressed: `Asked` while batches, grows, or carriers remain in
/// flight, and `Granted` once the boundary reply fires (from which nothing submits until `Resume`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Halt {
    None,
    Asked,
    Granted,
}

/// Active drain protocol state owned inside [`Control`].
#[derive(Debug)]
struct DrainState {
    shrink: bool,
    lend: bool,
    flushing: bool,
    flushed_published: bool,
    shrinking: Option<Vec<u32>>,
    retry_shrink: Vec<u32>,
    giving: Vec<u32>,
    lent_evicted: Vec<u32>,
    lent_shrunk: bool,
    /// Standing lent owners mapped to their request ID for `Input::LendReturned`.
    lent: DenseMap<u64, RequestId>,
    /// `Output::Lend` tokens deferred on a same-layout dual-arena drain while publish promotions
    /// settle.
    deferred_lends: Vec<Lend>,
}

/// Every input that drives [`Control`].
#[derive(Debug)]
pub enum ControlInput {
    /// Pause scheduling; wait for in-flight batches and grows to settle at a boundary.
    Pause,
    /// Pause and hold back pending move carriers once the boundary is reached.
    Halt,
    /// Re-evaluates boundary readiness given whether all worker groups have zero in-flight and
    /// queued batches. Transitions `Halt::Asked -> Halt::Granted` and emits
    /// [`ControlOutput::BoundaryReached`] when paused and idle.
    CheckBoundary { groups_idle: bool },
    /// Resume from pause/halt/drain: clears `paused` and `halt`, reopens closed admission,
    /// cancels any active drain (refusing deferred lends and ending standing lent owners), and
    /// releases placements deferred while paused.
    Resume,
    /// Marks an in-place generation trial active (`SetSchedule` succeeded).
    BeginGenerationTrial,
    /// Marks an in-place generation trial ended (`CommitSchedule` or `RollbackSchedule`).
    EndGenerationTrial,
    /// Permanently stops the scheduler (fault or shutdown).
    Stop,
    /// Starts a drain (`shrink`, `lend`), closing session admission when supported.
    BeginDrain { shrink: bool, lend: bool },
    /// Sets the re-entrancy guard while flushing published blocks for a shrinking drain.
    SetDrainFlushing { flushing: bool },
    /// Marks published blocks flushed for the current shrinking drain.
    MarkPublishedFlushed,
    /// Handles a drain-emitted `Lend` token: defers it during a same-layout lending drain while
    /// dual-arena publish promotions are pending, or emits [`ControlOutput::SubmitLend`] now.
    SubmitOrDeferLend { lend: Lend, defer_for_promotions: bool },
    /// Flushes all deferred drain lends once dual-arena publish promotions settle.
    FlushDeferredLends,
    /// Records a standing drain lend (`owner -> request`) if still draining, or emits
    /// [`ControlOutput::EndOwnLend`] immediately if a rollback `Resume` already cancelled the
    /// drain while the `Request::Lend` was in flight.
    RecordDrainLent { owner: u64, request: RequestId },
    /// Handles `Completion::Returned { owner }`: removes `owner` from active drain lends, resets
    /// per-lend shrink guards, and emits [`ControlOutput::DrainLendReturned`].
    DrainLendReturned { owner: u64 },
    /// Resets `lent_shrunk` after pages are freed during an active drain.
    DrainFreedPages,
    /// Records an arena targeted by `give_back` during a shrinking drain (and optionally marks
    /// its one-shot lending-drain eviction pass started).
    DrainRecordGiving { arena: u32, mark_lent_evicted: bool },
    /// Marks the lending-drain tail-shrink pass submitted for the current lent set.
    DrainMarkLentShrunk,
    /// Transitions a shrinking drain into its final shrink-to-zero phase over `arenas`, emitting
    /// [`ControlOutput::ShrinkArena`] for each arena.
    DrainBeginFinalShrink { arenas: Vec<u32> },
    /// Takes every arena queued in `retry_shrink` and emits [`ControlOutput::ShrinkArena`].
    DrainTakeRetryShrink,
    /// Applies a `Completion::Resized` for `arena` during a shrinking drain.
    DrainTargetResized { arena: u32, bytes: u64 },
    /// Applies a refused `SetTarget` for `arena` during a shrinking drain.
    DrainTargetRefused { arena: u32 },
    /// Completes an active drain once all requests, lends, and final shrinks are clear: removes
    /// `draining`, enters `paused = true`, and emits [`ControlOutput::DrainEnded`].
    CompleteDrain,
    /// Tracks an in-flight `Grow` token under its `owner`.
    TrackGrow { owner: u64, grow: Grow },
    /// Handles `Completion::Place` for `owner`: clears `growing` and `credited`, and either
    /// defers `grow` while paused or emits [`ControlOutput::DeliverPlace`].
    GrowPlaced { owner: u64 },
    /// Handles `Completion::Shortage` or `Refused` for `owner`: clears `growing` and `credited`
    /// and emits [`ControlOutput::GrowShort`].
    GrowShort { owner: u64 },
    /// Drains all placements deferred while paused (used on `Invalidate` / `Replace`).
    TakeDeferredPlaces,
    /// Clears any in-flight `Grow` and pending relief `credited` for `owner` when it leaves.
    ClearOwnerInflight { owner: u64 },
    /// Records an owner whose `Detach` is in flight on `home`.
    StartDetach { owner: u64, home: usize },
    /// Handles `Detach` completion for `owner`: removes it from `detaching`, and either queues
    /// `waits` in `retiring` (when `home` is known and `waits` is non-empty) or emits
    /// [`ControlOutput::UnholdSlot`].
    Detached { owner: u64, waits: Vec<(usize, u64)> },
    /// Advances retiring slot rows after `group` completed through batch `stamp`, emitting
    /// [`ControlOutput::UnholdSlot`] for every slot whose waits cleared.
    GroupReturned { group: usize, stamp: u64 },
    /// Marks `request` as yielding to a shortage once its in-flight steps end.
    MarkYielding { request: RequestId },
    /// Clears `request`'s shortage-yielding mark.
    ClearYielding { request: RequestId },
    /// Updates pending relief credits on every in-flight `Grow` of `group` other than `exclude`.
    AdjustCredited {
        group: GroupId,
        exclude: RequestId,
        added: PagePlaces,
        consumed: PagePlaces,
    },
    /// Records that `group` experienced a shortage during the current step.
    RecordShortage { group: usize },
    /// Increments the monotonic step counter at the start of an unpaused step.
    AdvanceStep,
    /// Clears per-step group `shortages` after the step's decision has run.
    ClearShortages,
    /// Records the pages `request` lacked on its latest shortage.
    SetLacked { request: RequestId, places: PagePlaces },
    /// Clears the lacked-page debt of `request` (placed, resumed, or ended).
    ClearLacked { request: RequestId },
    /// Marks `group` as needing a carrier batch; `urgent` merges monotonically (`false -> true`
    /// only, never downgrading).
    MarkCarrier { group: GroupId, urgent: bool },
    /// Clears `group`'s pending carrier mark once a batch launches on `group`.
    ClearCarrier { group: GroupId },
}

/// Every command [`Control`] asks the scheduler shell to perform.
#[derive(Debug)]
pub enum ControlOutput {
    /// The pause/halt boundary is idle; send all queued boundary replies.
    BoundaryReached,
    /// Submit `Request::Admission { open }` to the buffer pool.
    SetAdmission { open: bool },
    /// Submit `lend` to the buffer pool now.
    SubmitLend(Lend),
    /// Refuse a deferred `Lend` token from a cancelled drain.
    RefuseDeferredLend(Lend),
    /// Detach a standing lent owner from a cancelled drain.
    EndOwnLend { owner: u64 },
    /// Forward `Input::LendReturned { request }` to [`super::Serving`].
    DrainLendReturned { request: RequestId },
    /// Submit `SetTarget { arena, bytes: 0 }` for a shrinking drain.
    ShrinkArena { arena: u32 },
    /// A shrinking-drain arena target updated (`giving` or `shrinking` changed).
    DrainShrinkUpdated { arena: u32 },
    /// A final drain shrink-to-zero for `arena` was refused.
    DrainShrinkRefused { arena: u32 },
    /// The active drain ended (`completed: true` -> reply to caller; `false` -> cancelled by
    /// `Resume`).
    DrainEnded { completed: bool },
    /// Deliver a placed `Grow` token to [`super::Serving`].
    DeliverPlace(Grow),
    /// Deliver a short/refused `Grow` token and its accumulated relief credits to the driver.
    GrowShort { grow: Grow, credited: PagePlaces },
    /// Unhold a slot row on `home` (`None` if the detached owner was untracked).
    UnholdSlot { home: Option<usize> },
}

/// Verified scheduler lifecycle and execution-tracking controller.
#[derive(Debug)]
pub struct Control {
    paused: bool,
    halt: Halt,
    generation_trial: bool,
    stopped: bool,
    states_admission: bool,
    admission_closed: bool,
    draining: Option<DrainState>,
    growing: DenseMap<u64, Grow>,
    deferred_places: Vec<Grow>,
    detaching: DenseMap<u64, usize>,
    retiring: Vec<(usize, Vec<(usize, u64)>)>,
    yielding: DenseMap<RequestId, ()>,
    credited: DenseMap<u64, PagePlaces>,
    shortages: Vec<usize>,
    lacked: DenseMap<RequestId, PagePlaces>,
    pending_carriers: DenseMap<GroupId, bool>,
    step: u64,
    outputs: FifoQueue<ControlOutput>,
}

/// Checks whether `v` contains `target`.
fn vec_contains_u32(v: &Vec<u32>, target: u32) -> (res: bool)
    ensures
        res <==> exists|i: int| 0 <= i < v@.len() && #[trigger] v@[i] == target,
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] v@[j] != target,
        decreases v@.len() - i,
    {
        if v[i] == target {
            return true;
        }
        i += 1;
    }
    false
}

/// Checks whether `v` contains `target`.
fn vec_contains_usize(v: &Vec<usize>, target: usize) -> (res: bool)
    ensures
        res <==> exists|i: int| 0 <= i < v@.len() && #[trigger] v@[i] == target,
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] v@[j] != target,
        decreases v@.len() - i,
    {
        if v[i] == target {
            return true;
        }
        i += 1;
    }
    false
}

/// Removes the first occurrence of `target` from `v`, returning whether one was removed.
fn vec_remove_first_u32(v: &mut Vec<u32>, target: u32) -> (removed: bool) {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i] == target {
            let _ = v.remove(i);
            return true;
        }
        i += 1;
    }
    false
}

/// Removes every occurrence of `target` from `v`.
fn vec_remove_all_u32(v: &mut Vec<u32>, target: u32) {
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i] != target {
            out.push(v[i]);
        }
        i += 1;
    }
    *v = out;
}

/// Insertion-sorts a `Vec<u64>` in ascending order (deterministic order for cancelled drain lends).
fn sort_u64(v: &mut Vec<u64>) {
    let mut i: usize = 1;
    while i < v.len()
        invariant
            v@.len() == old(v)@.len(),
            i <= v@.len() || v@.len() == 0,
        decreases if i <= v@.len() { v@.len() - i } else { 0 },
    {
        let key = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > key
            invariant
                j <= i,
                i < v@.len(),
                v@.len() == old(v)@.len(),
            decreases j,
        {
            let prev = v[j - 1];
            v.set(j, prev);
            j -= 1;
        }
        v.set(j, key);
        i += 1;
    }
}

impl Control {
    /// Spec accessors for public postconditions (fields remain strictly private).
    pub closed spec fn spec_paused(&self) -> bool {
        self.paused
    }

    pub closed spec fn spec_halt(&self) -> Halt {
        self.halt
    }

    pub closed spec fn spec_stopped(&self) -> bool {
        self.stopped
    }

    pub closed spec fn spec_admission_closed(&self) -> bool {
        self.admission_closed
    }

    pub closed spec fn spec_states_admission(&self) -> bool {
        self.states_admission
    }

    pub closed spec fn spec_is_draining(&self) -> bool {
        self.draining is Some
    }

    pub closed spec fn spec_deferred_places_len(&self) -> nat {
        self.deferred_places@.len()
    }

    pub closed spec fn spec_carrier_urgent(&self, group: GroupId) -> bool {
        self.pending_carriers.map_view().dom().contains(group)
            && self.pending_carriers.map_view()[group]
    }

    /// Constructs a fresh controller in its unpaused, running state.
    pub fn new(states_admission: bool) -> (res: Self)
        ensures
            res.spec_inv(),
            !res.spec_paused(),
            res.spec_halt() == Halt::None,
            !res.spec_stopped(),
            !res.spec_admission_closed(),
            res.spec_states_admission() == states_admission,
            !res.spec_is_draining(),
    {
        Control {
            paused: false,
            halt: Halt::None,
            generation_trial: false,
            stopped: false,
            states_admission,
            admission_closed: false,
            draining: None,
            growing: DenseMap::new(),
            deferred_places: Vec::new(),
            detaching: DenseMap::new(),
            retiring: Vec::new(),
            yielding: DenseMap::new(),
            credited: DenseMap::new(),
            shortages: Vec::new(),
            lacked: DenseMap::new(),
            pending_carriers: DenseMap::new(),
            step: 0,
            outputs: FifoQueue::new(),
        }
    }

    /// Structural and protocol safety invariant of [`Control`].
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.outputs.wf()
        &&& self.growing.wf()
        &&& self.detaching.wf()
        &&& self.yielding.wf()
        &&& self.credited.wf()
        &&& self.lacked.wf()
        &&& self.pending_carriers.wf()
        // Halt only exists while paused (`HaltRequiresPause`).
        &&& (self.halt != Halt::None ==> self.paused)
        // Admission can only be closed when the session protocol supports it.
        &&& (self.admission_closed ==> self.states_admission)
        // Drain map well-formedness.
        &&& (match self.draining {
            Some(d) => d.lent.wf(),
            None => true,
        })
        // Every retiring slot row waits on at least one `(group, stamp)` batch (`RetiringAlwaysWaits`).
        &&& (forall|i: int| 0 <= i < self.retiring@.len() ==> (#[trigger] self.retiring@[i]).1@.len() > 0)
        // Every pending relief credit belongs to an in-flight `Grow` (`CreditedOnlyGrowing`).
        &&& (forall|owner: u64|
            #[trigger] self.credited.dom_spec().contains(owner)
                ==> self.growing.dom_spec().contains(owner))
        // Per-step shortages hold distinct group indices.
        &&& (forall|i: int, j: int|
            0 <= i < j < self.shortages@.len() ==> (#[trigger] self.shortages@[i]) != (#[trigger] self.shortages@[j]))
    }

    fn emit(&mut self, output: ControlOutput)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).paused == old(self).paused,
            final(self).halt == old(self).halt,
            final(self).admission_closed == old(self).admission_closed,
            final(self).states_admission == old(self).states_admission,
            final(self).draining == old(self).draining,
            final(self).growing == old(self).growing,
            final(self).deferred_places == old(self).deferred_places,
            final(self).detaching == old(self).detaching,
            final(self).retiring == old(self).retiring,
            final(self).yielding == old(self).yielding,
            final(self).credited == old(self).credited,
            final(self).shortages == old(self).shortages,
            final(self).lacked == old(self).lacked,
            final(self).pending_carriers == old(self).pending_carriers,
            final(self).step == old(self).step,
    {
        self.outputs.push_back(output);
    }

    fn drain_deferred_places(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).deferred_places@.len() == 0,
            final(self).paused == old(self).paused,
            final(self).halt == old(self).halt,
            final(self).admission_closed == old(self).admission_closed,
            final(self).draining == old(self).draining,
    {
        let mut places: Vec<Grow> = Vec::new();
        core::mem::swap(&mut places, &mut self.deferred_places);
        let mut rev: Vec<Grow> = Vec::new();
        while places.len() > 0
            decreases places@.len(),
        {
            if let Some(g) = places.pop() {
                rev.push(g);
            }
        }
        while rev.len() > 0
            invariant
                self.spec_inv(),
                self.deferred_places@.len() == 0,
                self.paused == old(self).paused,
                self.halt == old(self).halt,
                self.admission_closed == old(self).admission_closed,
                self.draining == old(self).draining,
            decreases rev@.len(),
        {
            if let Some(g) = rev.pop() {
                self.emit(ControlOutput::DeliverPlace(g));
            }
        }
    }

    fn emit_deferred_lends(&mut self, mut lends: Vec<Lend>, refuse: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).paused == old(self).paused,
            final(self).halt == old(self).halt,
            final(self).admission_closed == old(self).admission_closed,
            final(self).draining == old(self).draining,
            final(self).deferred_places == old(self).deferred_places,
    {
        let mut rev: Vec<Lend> = Vec::new();
        while lends.len() > 0
            decreases lends@.len(),
        {
            if let Some(l) = lends.pop() {
                rev.push(l);
            }
        }
        while rev.len() > 0
            invariant
                self.spec_inv(),
                self.paused == old(self).paused,
                self.halt == old(self).halt,
                self.admission_closed == old(self).admission_closed,
                self.draining == old(self).draining,
                self.deferred_places == old(self).deferred_places,
            decreases rev@.len(),
        {
            if let Some(l) = rev.pop() {
                if refuse {
                    self.emit(ControlOutput::RefuseDeferredLend(l));
                } else {
                    self.emit(ControlOutput::SubmitLend(l));
                }
            }
        }
    }

    fn handle_resume(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            !final(self).paused,
            final(self).halt == Halt::None,
            !final(self).admission_closed,
            final(self).draining is None,
            final(self).deferred_places@.len() == 0,
    {
        self.paused = false;
        self.halt = Halt::None;
        if self.admission_closed {
            self.admission_closed = false;
            self.emit(ControlOutput::SetAdmission { open: true });
        }
        if let Some(drain) = self.draining.take() {
            self.emit_deferred_lends(drain.deferred_lends, true);
            let mut owners: Vec<u64> = Vec::new();
            let mut i: usize = 0;
            while i < drain.lent.len()
                invariant
                    self.spec_inv(),
                    !self.paused,
                    self.halt == Halt::None,
                    !self.admission_closed,
                    self.draining is None,
                    drain.lent.wf(),
                    i <= drain.lent.keys_spec().len(),
                decreases drain.lent.keys_spec().len() - i,
            {
                owners.push(*drain.lent.key_at(i));
                i += 1;
            }
            sort_u64(&mut owners);
            let mut k: usize = 0;
            while k < owners.len()
                invariant
                    self.spec_inv(),
                    !self.paused,
                    self.halt == Halt::None,
                    !self.admission_closed,
                    self.draining is None,
                    k <= owners@.len(),
                decreases owners@.len() - k,
            {
                self.emit(ControlOutput::EndOwnLend { owner: owners[k] });
                k += 1;
            }
            self.emit(ControlOutput::DrainEnded { completed: false });
        }
        self.drain_deferred_places();
    }

    fn handle_begin_drain(&mut self, shrink: bool, lend: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        self.draining = Some(DrainState {
            shrink,
            lend,
            flushing: false,
            flushed_published: false,
            shrinking: None,
            retry_shrink: Vec::new(),
            giving: Vec::new(),
            lent_evicted: Vec::new(),
            lent_shrunk: false,
            lent: DenseMap::new(),
            deferred_lends: Vec::new(),
        });
        if self.states_admission && !self.admission_closed {
            self.admission_closed = true;
            self.emit(ControlOutput::SetAdmission { open: false });
        }
    }

    fn handle_group_returned(&mut self, group: usize, stamp: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let mut old_retiring: Vec<(usize, Vec<(usize, u64)>)> = Vec::new();
        core::mem::swap(&mut old_retiring, &mut self.retiring);
        let mut rev: Vec<(usize, Vec<(usize, u64)>)> = Vec::new();
        while old_retiring.len() > 0
            decreases old_retiring@.len(),
        {
            if let Some(item) = old_retiring.pop() {
                rev.push(item);
            }
        }
        let mut kept: Vec<(usize, Vec<(usize, u64)>)> = Vec::new();
        let mut freed: Vec<usize> = Vec::new();
        while rev.len() > 0
            invariant
                forall|i: int| 0 <= i < kept@.len() ==> (#[trigger] kept@[i]).1@.len() > 0,
            decreases rev@.len(),
        {
            if let Some((home, waits)) = rev.pop() {
                let mut remaining: Vec<(usize, u64)> = Vec::new();
                let mut wi: usize = 0;
                while wi < waits.len()
                    invariant
                        wi <= waits@.len(),
                    decreases waits@.len() - wi,
                {
                    let pair = waits[wi];
                    if pair.0 != group || pair.1 > stamp {
                        remaining.push(pair);
                    }
                    wi += 1;
                }
                if remaining.len() == 0 {
                    freed.push(home);
                } else {
                    kept.push((home, remaining));
                }
            }
        }
        self.retiring = kept;
        let mut fi: usize = 0;
        while fi < freed.len()
            invariant
                self.spec_inv(),
                fi <= freed@.len(),
            decreases freed@.len() - fi,
        {
            self.emit(ControlOutput::UnholdSlot { home: Some(freed[fi]) });
            fi += 1;
        }
    }

    fn handle_adjust_credited(
        &mut self,
        group: GroupId,
        exclude: RequestId,
        added: PagePlaces,
        consumed: PagePlaces,
    )
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let mut i: usize = 0;
        let n = self.growing.len();
        while i < n
            invariant
                self.spec_inv(),
                n == self.growing.keys_spec().len(),
                i <= n,
            decreases n - i,
        {
            let owner = *self.growing.key_at(i);
            let grow = self.growing.val_at(i);
            if grow.group() == group && grow.request() != exclude {
                let mut credit = match self.credited.remove(&owner) {
                    Some(prev) => prev,
                    None => PagePlaces::empty(),
                };
                credit.add_all(&added);
                let updated = credit.beyond(&consumed);
                if !updated.is_empty() {
                    let _ = self.credited.insert(owner, updated);
                }
            }
            i += 1;
        }
    }

    fn handle_drain_target_resized(&mut self, arena: u32, bytes: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let Some(mut drain) = self.draining.take() else {
            return;
        };
        let mut updated = false;
        if drain.shrink {
            if vec_remove_first_u32(&mut drain.giving, arena) {
                updated = true;
            } else if let Some(mut pending) = drain.shrinking.take() {
                if vec_contains_u32(&pending, arena) {
                    if bytes == 0 {
                        let _ = vec_remove_first_u32(&mut pending, arena);
                        vec_remove_all_u32(&mut drain.retry_shrink, arena);
                    } else if !vec_contains_u32(&drain.retry_shrink, arena) {
                        drain.retry_shrink.push(arena);
                    }
                    updated = true;
                }
                drain.shrinking = Some(pending);
            }
        }
        self.draining = Some(drain);
        if updated {
            self.emit(ControlOutput::DrainShrinkUpdated { arena });
        }
    }

    fn handle_drain_target_refused(&mut self, arena: u32)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let Some(mut drain) = self.draining.take() else {
            return;
        };
        let mut shrink_failed = false;
        if drain.shrink {
            if !vec_remove_first_u32(&mut drain.giving, arena) {
                if let Some(pending) = &drain.shrinking {
                    if vec_contains_u32(pending, arena) {
                        shrink_failed = true;
                        if !vec_contains_u32(&drain.retry_shrink, arena) {
                            drain.retry_shrink.push(arena);
                        }
                    }
                }
            }
        }
        self.draining = Some(drain);
        if shrink_failed {
            self.emit(ControlOutput::DrainShrinkRefused { arena });
        }
    }
    fn handle_drain_begin_final_shrink(&mut self, arenas: Vec<u32>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let mut to_emit: Vec<u32> = Vec::new();
        if let Some(mut drain) = self.draining.take() {
            if drain.shrink && drain.shrinking.is_none() {
                let mut copy: Vec<u32> = Vec::new();
                let mut i: usize = 0;
                while i < arenas.len()
                    invariant
                        i <= arenas@.len(),
                    decreases arenas@.len() - i,
                {
                    copy.push(arenas[i]);
                    to_emit.push(arenas[i]);
                    i += 1;
                }
                drain.shrinking = Some(copy);
            }
            self.draining = Some(drain);
        }
        let mut k: usize = 0;
        while k < to_emit.len()
            invariant
                self.spec_inv(),
                k <= to_emit@.len(),
            decreases to_emit@.len() - k,
        {
            self.emit(ControlOutput::ShrinkArena { arena: to_emit[k] });
            k += 1;
        }
    }

    fn handle_drain_take_retry_shrink(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let mut to_emit: Vec<u32> = Vec::new();
        if let Some(mut drain) = self.draining.take() {
            if drain.shrink {
                core::mem::swap(&mut to_emit, &mut drain.retry_shrink);
            }
            self.draining = Some(drain);
        }
        let mut k: usize = 0;
        while k < to_emit.len()
            invariant
                self.spec_inv(),
                k <= to_emit@.len(),
            decreases to_emit@.len() - k,
        {
            self.emit(ControlOutput::ShrinkArena { arena: to_emit[k] });
            k += 1;
        }
    }

    fn handle_check_boundary(&mut self, groups_idle: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let halted = matches!(self.halt, Halt::Granted);
        let idle = groups_idle
            && self.growing.is_empty()
            && (halted || self.pending_carriers.is_empty());
        if self.paused && idle {
            if matches!(self.halt, Halt::Asked) {
                self.halt = Halt::Granted;
            }
            self.emit(ControlOutput::BoundaryReached);
        }
    }

    fn handle_submit_or_defer_lend(&mut self, lend: Lend, defer_for_promotions: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if let Some(mut drain) = self.draining.take() {
            if lend.drains() && drain.lend && !drain.shrink && defer_for_promotions {
                drain.deferred_lends.push(lend);
                self.draining = Some(drain);
                return;
            }
            self.draining = Some(drain);
        }
        self.emit(ControlOutput::SubmitLend(lend));
    }

    fn handle_flush_deferred_lends(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if let Some(mut drain) = self.draining.take() {
            let mut lends: Vec<Lend> = Vec::new();
            core::mem::swap(&mut lends, &mut drain.deferred_lends);
            self.draining = Some(drain);
            self.emit_deferred_lends(lends, false);
        }
    }

    fn handle_record_drain_lent(&mut self, owner: u64, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if let Some(mut drain) = self.draining.take() {
            let _ = drain.lent.insert(owner, request);
            self.draining = Some(drain);
        } else {
            self.emit(ControlOutput::EndOwnLend { owner });
        }
    }

    fn handle_drain_lend_returned(&mut self, owner: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let mut returned: Option<RequestId> = None;
        if let Some(mut drain) = self.draining.take() {
            returned = drain.lent.remove(&owner);
            if returned.is_some() {
                drain.lent_evicted.clear();
                drain.lent_shrunk = false;
            }
            self.draining = Some(drain);
        }
        if let Some(request) = returned {
            self.emit(ControlOutput::DrainLendReturned { request });
        }
    }

    fn handle_drain_record_giving(&mut self, arena: u32, mark_lent_evicted: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if let Some(mut drain) = self.draining.take() {
            if mark_lent_evicted && !vec_contains_u32(&drain.lent_evicted, arena) {
                drain.lent_evicted.push(arena);
            }
            drain.giving.push(arena);
            self.draining = Some(drain);
        }
    }

    fn handle_grow_placed(&mut self, owner: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let _ = self.credited.remove(&owner);
        if let Some(grow) = self.growing.remove(&owner) {
            if self.paused {
                self.deferred_places.push(grow);
            } else {
                self.emit(ControlOutput::DeliverPlace(grow));
            }
        }
    }

    fn handle_grow_short(&mut self, owner: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let credited = match self.credited.remove(&owner) {
            Some(c) => c,
            None => PagePlaces::empty(),
        };
        if let Some(grow) = self.growing.remove(&owner) {
            self.emit(ControlOutput::GrowShort { grow, credited });
        }
    }

    fn handle_detached(&mut self, owner: u64, waits: Vec<(usize, u64)>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let home = self.detaching.remove(&owner);
        match home {
            Some(h) if waits.len() > 0 => {
                self.retiring.push((h, waits));
            },
            _ => {
                self.emit(ControlOutput::UnholdSlot { home });
            },
        }
    }

    fn handle_mark_carrier(&mut self, group: GroupId, urgent: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            old(self).spec_carrier_urgent(group) ==> final(self).spec_carrier_urgent(group),
    {
        let next = match self.pending_carriers.get(&group) {
            Some(existing) => *existing || urgent,
            None => urgent,
        };
        let _ = self.pending_carriers.insert(group, next);
    }
}

impl Machine for Control {
    type Input = ControlInput;
    type Output = ControlOutput;

    open spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: ControlInput) -> bool {
        &&& post.spec_inv()
        &&& (match input {
            ControlInput::Resume => {
                !post.spec_paused()
                    && post.spec_halt() == Halt::None
                    && !post.spec_admission_closed()
                    && !post.spec_is_draining()
                    && post.spec_deferred_places_len() == 0
            },
            ControlInput::MarkCarrier { group, .. } => {
                pre.spec_carrier_urgent(group) ==> post.spec_carrier_urgent(group)
            },
            _ => true,
        })
    }

    fn take(&mut self, input: ControlInput) {
        match input {
            ControlInput::Pause => {
                self.paused = true;
            },
            ControlInput::Halt => {
                self.paused = true;
                if matches!(self.halt, Halt::None) {
                    self.halt = Halt::Asked;
                }
            },
            ControlInput::CheckBoundary { groups_idle } => self.handle_check_boundary(groups_idle),
            ControlInput::Resume => self.handle_resume(),
            ControlInput::BeginGenerationTrial => {
                self.generation_trial = true;
            },
            ControlInput::EndGenerationTrial => {
                self.generation_trial = false;
            },
            ControlInput::Stop => {
                self.stopped = true;
            },
            ControlInput::BeginDrain { shrink, lend } => self.handle_begin_drain(shrink, lend),
            ControlInput::SetDrainFlushing { flushing } => {
                if let Some(mut drain) = self.draining.take() {
                    drain.flushing = flushing;
                    self.draining = Some(drain);
                }
            },
            ControlInput::MarkPublishedFlushed => {
                if let Some(mut drain) = self.draining.take() {
                    drain.flushed_published = true;
                    self.draining = Some(drain);
                }
            },
            ControlInput::SubmitOrDeferLend { lend, defer_for_promotions } => {
                self.handle_submit_or_defer_lend(lend, defer_for_promotions);
            },
            ControlInput::FlushDeferredLends => self.handle_flush_deferred_lends(),
            ControlInput::RecordDrainLent { owner, request } => {
                self.handle_record_drain_lent(owner, request);
            },
            ControlInput::DrainLendReturned { owner } => self.handle_drain_lend_returned(owner),
            ControlInput::DrainFreedPages => {
                if let Some(mut drain) = self.draining.take() {
                    drain.lent_shrunk = false;
                    self.draining = Some(drain);
                }
            },
            ControlInput::DrainRecordGiving { arena, mark_lent_evicted } => {
                self.handle_drain_record_giving(arena, mark_lent_evicted);
            },
            ControlInput::DrainMarkLentShrunk => {
                if let Some(mut drain) = self.draining.take() {
                    drain.lent_shrunk = true;
                    self.draining = Some(drain);
                }
            },
            ControlInput::DrainBeginFinalShrink { arenas } => {
                self.handle_drain_begin_final_shrink(arenas);
            },
            ControlInput::DrainTakeRetryShrink => self.handle_drain_take_retry_shrink(),
            ControlInput::DrainTargetResized { arena, bytes } => {
                self.handle_drain_target_resized(arena, bytes);
            },
            ControlInput::DrainTargetRefused { arena } => self.handle_drain_target_refused(arena),
            ControlInput::CompleteDrain => {
                if self.draining.take().is_some() {
                    self.paused = true;
                    self.emit(ControlOutput::DrainEnded { completed: true });
                }
            },
            ControlInput::TrackGrow { owner, grow } => {
                let _ = self.growing.insert(owner, grow);
            },
            ControlInput::GrowPlaced { owner } => self.handle_grow_placed(owner),
            ControlInput::GrowShort { owner } => self.handle_grow_short(owner),
            ControlInput::TakeDeferredPlaces => self.drain_deferred_places(),
            ControlInput::ClearOwnerInflight { owner } => {
                let _ = self.credited.remove(&owner);
                let _ = self.growing.remove(&owner);
            },
            ControlInput::StartDetach { owner, home } => {
                let _ = self.detaching.insert(owner, home);
            },
            ControlInput::Detached { owner, waits } => self.handle_detached(owner, waits),
            ControlInput::GroupReturned { group, stamp } => {
                self.handle_group_returned(group, stamp);
            },
            ControlInput::MarkYielding { request } => {
                let _ = self.yielding.insert(request, ());
            },
            ControlInput::ClearYielding { request } => {
                let _ = self.yielding.remove(&request);
            },
            ControlInput::AdjustCredited { group, exclude, added, consumed } => {
                self.handle_adjust_credited(group, exclude, added, consumed);
            },
            ControlInput::RecordShortage { group } => {
                if !vec_contains_usize(&self.shortages, group) {
                    self.shortages.push(group);
                }
            },
            ControlInput::AdvanceStep => {
                if self.step < u64::MAX {
                    self.step = self.step + 1;
                }
            },
            ControlInput::ClearShortages => {
                self.shortages.clear();
            },
            ControlInput::SetLacked { request, places } => {
                let _ = self.lacked.insert(request, places);
            },
            ControlInput::ClearLacked { request } => {
                let _ = self.lacked.remove(&request);
            },
            ControlInput::MarkCarrier { group, urgent } => self.handle_mark_carrier(group, urgent),
            ControlInput::ClearCarrier { group } => {
                let _ = self.pending_carriers.remove(&group);
            },
        }
    }

    fn next(&mut self) -> Option<ControlOutput> {
        self.outputs.pop_front()
    }
}

} // verus!

// Read-only queries (never mutate state; outside `verus!` so slice/iterator borrows stay ergonomic).
impl Control {
    /// Whether the scheduler is paused (or halted).
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Current halt boundary state.
    pub fn halt(&self) -> Halt {
        self.halt
    }

    /// Whether a halt boundary has been granted.
    pub fn is_halted(&self) -> bool {
        self.halt == Halt::Granted
    }

    /// Whether an in-place generation trial is currently active.
    pub fn is_generation_trial(&self) -> bool {
        self.generation_trial
    }

    /// Whether the scheduler has permanently stopped.
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Whether the session's buffer-pool protocol supports `Request::Admission`.
    pub fn states_admission(&self) -> bool {
        self.states_admission
    }

    /// Whether the scheduler currently holds session admission closed.
    pub fn is_admission_closed(&self) -> bool {
        self.admission_closed
    }

    /// Whether a drain is currently active.
    pub fn is_draining(&self) -> bool {
        self.draining.is_some()
    }

    /// Whether an active drain shrinks arenas to zero.
    pub fn is_shrinking_drain(&self) -> bool {
        self.draining.as_ref().is_some_and(|d| d.shrink)
    }

    /// Whether an active drain lends running requests to a successor.
    pub fn is_lending_drain(&self) -> bool {
        self.draining.as_ref().is_some_and(|d| d.lend)
    }

    /// Whether the active drain is currently flushing published blocks (re-entrancy guard).
    pub fn is_drain_flushing(&self) -> bool {
        self.draining.as_ref().is_some_and(|d| d.flushing)
    }

    /// Whether the active shrinking drain already flushed its published blocks.
    pub fn has_drain_flushed_published(&self) -> bool {
        self.draining.as_ref().is_some_and(|d| d.flushed_published)
    }

    /// Arenas still awaiting final `SetTarget(0)` completion during a shrinking drain.
    pub fn drain_shrinking(&self) -> Option<&[u32]> {
        self.draining.as_ref().and_then(|d| d.shrinking.as_deref())
    }

    /// Whether any arena in a shrinking drain awaits a final `SetTarget(0)` retry.
    pub fn has_drain_retry_shrink(&self) -> bool {
        self.draining
            .as_ref()
            .is_some_and(|d| !d.retry_shrink.is_empty())
    }

    /// Whether the active drain has no intermediate `give_back` targets in flight.
    pub fn drain_giving_is_empty(&self) -> bool {
        self.draining.as_ref().is_none_or(|d| d.giving.is_empty())
    }

    /// Whether a lending drain already ran its one-shot eviction target pass on `arena`.
    pub fn drain_lent_evicted_contains(&self, arena: u32) -> bool {
        self.draining
            .as_ref()
            .is_some_and(|d| d.lent_evicted.contains(&arena))
    }

    /// Whether a lending drain already ran its tail-shrink pass for the current lent set.
    pub fn is_drain_lent_shrunk(&self) -> bool {
        self.draining.as_ref().is_some_and(|d| d.lent_shrunk)
    }

    /// Whether no standing drain lends remain awaiting `Completion::Returned`.
    pub fn drain_lent_is_empty(&self) -> bool {
        self.draining.as_ref().is_none_or(|d| d.lent.is_empty())
    }

    /// Whether no drain lends are deferred awaiting dual-arena publish promotions.
    pub fn drain_deferred_lends_is_empty(&self) -> bool {
        self.draining
            .as_ref()
            .is_none_or(|d| d.deferred_lends.is_empty())
    }

    /// Monotonic step counter.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// Whether no `Grow` reservations are currently unanswered by the pool.
    pub fn growing_is_empty(&self) -> bool {
        self.growing.is_empty()
    }

    /// Number of currently unanswered `Grow` reservations.
    pub fn growing_len(&self) -> usize {
        self.growing.len()
    }

    /// Whether `owner` has an unanswered `Grow` reservation.
    pub fn growing_contains(&self, owner: u64) -> bool {
        self.growing.contains_key(&owner)
    }

    /// Unanswered `Grow` token for `owner`, if any.
    pub fn growing(&self, owner: u64) -> Option<&Grow> {
        self.growing.get(&owner)
    }

    /// All currently unanswered `Grow` tokens.
    pub fn growing_values(&self) -> &[Grow] {
        self.growing.vals()
    }

    /// Whether no owner `Detach` is currently in flight.
    pub fn detaching_is_empty(&self) -> bool {
        self.detaching.is_empty()
    }

    /// Whether `request` is currently marked as yielding to a shortage.
    pub fn is_yielding(&self, request: RequestId) -> bool {
        self.yielding.contains_key(&request)
    }

    /// Whether any request is currently marked as yielding to a shortage.
    pub fn has_yielding(&self) -> bool {
        !self.yielding.is_empty()
    }

    /// All requests currently marked as yielding to a shortage.
    pub fn yielding_requests(&self) -> &[RequestId] {
        self.yielding.keys()
    }

    /// Whether `group` experienced a shortage since the last step.
    pub fn has_shortage(&self, group: usize) -> bool {
        self.shortages.contains(&group)
    }

    /// The lacked page places recorded for `request`, if any.
    pub fn lacked(&self, request: RequestId) -> Option<&PagePlaces> {
        self.lacked.get(&request)
    }

    /// Iterator over `(request, lacked_places)` across all requests currently owing shortage pages.
    pub fn lacked_entries(&self) -> impl Iterator<Item = (RequestId, &PagePlaces)> + '_ {
        self.lacked.iter().map(|(&req, places)| (req, places))
    }

    /// Whether any group currently needs a carrier batch.
    pub fn has_pending_carriers(&self) -> bool {
        !self.pending_carriers.is_empty()
    }

    /// Carrier-batch urgency for `group` (`None` if no carrier is pending).
    pub fn pending_carrier(&self, group: GroupId) -> Option<bool> {
        self.pending_carriers.get(&group).copied()
    }

    /// Iterator over `(group, urgent)` pending carriers.
    pub fn pending_carriers(&self) -> impl Iterator<Item = (GroupId, bool)> + '_ {
        self.pending_carriers.iter().map(|(&g, &u)| (g, u))
    }

    /// Executable invariant check mirroring [`Control::spec_inv`].
    pub fn check(&self) -> Result<(), String> {
        if self.halt != Halt::None && !self.paused {
            return Err("halt state active without pause".to_owned());
        }
        if self.admission_closed && !self.states_admission {
            return Err("admission closed without protocol support".to_owned());
        }
        if self.retiring.iter().any(|(_, waits)| waits.is_empty()) {
            return Err("retiring slot row has empty stamp waits".to_owned());
        }
        for &owner in self.credited.keys() {
            if !self.growing.contains_key(&owner) {
                return Err(format!(
                    "credited entry for owner {owner} without in-flight Grow"
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drain_outputs(ctrl: &mut Control) -> Vec<ControlOutput> {
        let mut out = Vec::new();
        while let Some(o) = ctrl.next() {
            out.push(o);
        }
        out
    }

    #[test]
    fn halt_boundary_and_resume_preserve_invariants() {
        let mut ctrl = Control::new(true);
        assert!(!ctrl.is_paused());
        assert_eq!(ctrl.halt(), Halt::None);

        ctrl.take(ControlInput::Halt);
        assert!(ctrl.is_paused());
        assert_eq!(ctrl.halt(), Halt::Asked);

        // Busy carrier blocks boundary reply while Halt::Asked.
        ctrl.take(ControlInput::MarkCarrier {
            group: 0,
            urgent: false,
        });
        assert_eq!(ctrl.pending_carrier(0), Some(false));
        ctrl.take(ControlInput::MarkCarrier {
            group: 0,
            urgent: true,
        });
        assert_eq!(ctrl.pending_carrier(0), Some(true));
        // Non-urgent mark never downgrades an urgent carrier.
        ctrl.take(ControlInput::MarkCarrier {
            group: 0,
            urgent: false,
        });
        assert_eq!(ctrl.pending_carrier(0), Some(true));

        ctrl.take(ControlInput::CheckBoundary { groups_idle: true });
        assert!(drain_outputs(&mut ctrl).is_empty());
        assert_eq!(ctrl.halt(), Halt::Asked);

        ctrl.take(ControlInput::ClearCarrier { group: 0 });
        ctrl.take(ControlInput::CheckBoundary { groups_idle: true });
        assert_eq!(ctrl.halt(), Halt::Granted);
        let out = drain_outputs(&mut ctrl);
        assert!(matches!(out.as_slice(), [ControlOutput::BoundaryReached]));

        // Resume clears pause/halt and checks invariants.
        ctrl.take(ControlInput::Resume);
        assert!(!ctrl.is_paused());
        assert_eq!(ctrl.halt(), Halt::None);
        assert!(ctrl.check().is_ok());
    }

    #[test]
    fn drain_shrink_and_retiring_slot_lifecycle() {
        let mut ctrl = Control::new(true);
        ctrl.take(ControlInput::BeginDrain {
            shrink: true,
            lend: true,
        });
        assert!(ctrl.is_draining());
        assert!(ctrl.is_admission_closed());
        let out = drain_outputs(&mut ctrl);
        assert!(matches!(
            out.as_slice(),
            [ControlOutput::SetAdmission { open: false }]
        ));

        ctrl.take(ControlInput::RecordDrainLent {
            owner: 42,
            request: RequestId(7),
        });
        assert!(!ctrl.drain_lent_is_empty());
        ctrl.take(ControlInput::DrainLendReturned { owner: 42 });
        assert!(ctrl.drain_lent_is_empty());
        let out = drain_outputs(&mut ctrl);
        assert!(matches!(
            out.as_slice(),
            [ControlOutput::DrainLendReturned {
                request: RequestId(7)
            }]
        ));

        ctrl.take(ControlInput::DrainBeginFinalShrink { arenas: vec![1, 2] });
        let out = drain_outputs(&mut ctrl);
        assert_eq!(out.len(), 2);
        ctrl.take(ControlInput::DrainTargetResized { arena: 1, bytes: 0 });
        ctrl.take(ControlInput::DrainTargetResized {
            arena: 2,
            bytes: 64,
        });
        assert!(ctrl.has_drain_retry_shrink());
        let _ = drain_outputs(&mut ctrl);
        ctrl.take(ControlInput::DrainTakeRetryShrink);
        let out = drain_outputs(&mut ctrl);
        assert!(matches!(
            out.as_slice(),
            [ControlOutput::ShrinkArena { arena: 2 }]
        ));
        ctrl.take(ControlInput::DrainTargetResized { arena: 2, bytes: 0 });
        assert_eq!(ctrl.drain_shrinking(), Some(&[][..]));
        let _ = drain_outputs(&mut ctrl);

        ctrl.take(ControlInput::CompleteDrain);
        assert!(!ctrl.is_draining());
        assert!(ctrl.is_paused());
        let out = drain_outputs(&mut ctrl);
        assert!(matches!(
            out.as_slice(),
            [ControlOutput::DrainEnded { completed: true }]
        ));

        // Slot detach -> retire -> group stamp completion.
        ctrl.take(ControlInput::StartDetach { owner: 9, home: 1 });
        ctrl.take(ControlInput::Detached {
            owner: 9,
            waits: vec![(0, 10), (1, 5)],
        });
        assert!(drain_outputs(&mut ctrl).is_empty());
        ctrl.take(ControlInput::GroupReturned {
            group: 0,
            stamp: 10,
        });
        assert!(drain_outputs(&mut ctrl).is_empty());
        ctrl.take(ControlInput::GroupReturned { group: 1, stamp: 5 });
        let out = drain_outputs(&mut ctrl);
        assert!(matches!(
            out.as_slice(),
            [ControlOutput::UnholdSlot { home: Some(1) }]
        ));
        assert!(ctrl.check().is_ok());
    }
}
