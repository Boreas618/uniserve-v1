//! Scheduler-side request handover and epoch pre-copy state machines.
//!
//! Both machines live in `core/` as Verus-verified [`Machine`] implementations so the engine
//! scheduler (`backends/engine/src/scheduler/serving/{handover,precopy}.rs`) holds no shadow state
//! machine: the backend keeps only I/O reply channels, terminal event payloads, and physical
//! layout metadata, and performs strictly what [`RequestHandover`] and [`PrecopyGate`] output.

use vstd::prelude::*;

use crate::Machine;
use crate::device_storage::RequestKey;

verus! {

/// Whether two [`RequestKey`]s name the same request across epochs.
fn same_key(a: RequestKey, b: RequestKey) -> (same: bool)
    ensures
        same == (a == b),
{
    a.origin == b.origin && a.request == b.request
}

/// Whether `list` contains `value`.
fn contains_u64(list: &Vec<u64>, value: u64) -> (found: bool)
    ensures
        found == list@.contains(value),
{
    let mut i: usize = 0;
    while i < list.len()
        invariant
            0 <= i <= list@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] list@[j] != value,
        decreases list@.len() - i,
    {
        if list[i] == value {
            proof {
                assert(list@[i as int] == value);
            }
            return true;
        }
        i = i + 1;
    }
    false
}

/// Removes the first occurrence of `value` from `list`, returning whether it was present.
fn remove_u64(list: &mut Vec<u64>, value: u64) -> (removed: bool)
    requires
        no_dup_u64(old(list)@),
    ensures
        removed == old(list)@.contains(value),
        no_dup_u64(final(list)@),
        !final(list)@.contains(value),
        forall|x: u64| x != value ==> (final(list)@.contains(x) <==> old(list)@.contains(x)),
{
    let mut i: usize = 0;
    while i < list.len()
        invariant
            0 <= i <= list@.len(),
            list@ == old(list)@,
            no_dup_u64(list@),
            forall|j: int| 0 <= j < i ==> #[trigger] list@[j] != value,
        decreases list@.len() - i,
    {
        if list[i] == value {
            let ghost before = list@;
            let _ = list.remove(i);
            proof {
                assert(list@ =~= before.remove(i as int));
                assert(before[i as int] == value);
                assert(before.contains(value));
                assert forall|a: int, b: int|
                    0 <= a < b < list@.len() implies list@[a] != list@[b] by {
                    let oa = if a < i { a } else { a + 1 };
                    let ob = if b < i { b } else { b + 1 };
                    assert(list@[a] == before[oa]);
                    assert(list@[b] == before[ob]);
                    assert(0 <= oa < ob < before.len());
                };
                assert(!list@.contains(value)) by {
                    if list@.contains(value) {
                        let m = choose|m: int| 0 <= m < list@.len() && list@[m] == value;
                        let om = if m < i { m } else { m + 1 };
                        assert(before[om] == value);
                        assert(om != i as int);
                        if om < i as int {
                            assert(before[om] != before[i as int]);
                        } else {
                            assert(before[i as int] != before[om]);
                        }
                    }
                };
                assert forall|x: u64| x != value implies (list@.contains(x) <==> before.contains(
                    x,
                )) by {
                    if list@.contains(x) {
                        let m = choose|m: int| 0 <= m < list@.len() && list@[m] == x;
                        let om = if m < i { m } else { m + 1 };
                        assert(before[om] == x);
                    }
                    if before.contains(x) {
                        let m = choose|m: int| 0 <= m < before.len() && before[m] == x;
                        assert(m != i as int);
                        if m < i as int {
                            assert(list@[m] == x);
                        } else {
                            assert(list@[m - 1] == x);
                        }
                    }
                };
            }
            return true;
        }
        i = i + 1;
    }
    false
}

/// Whether `list` has no duplicate `u64` values.
pub open spec fn no_dup_u64(list: Seq<u64>) -> bool {
    forall|i: int, j: int| 0 <= i < j < list.len() ==> list[i] != list[j]
}

// ============================================================================
// RequestHandover: per-scheduler request-granular handover & terminal holding
// ============================================================================

/// The phases of one active request handover, in protocol order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum RequestHandoverPhase {
    /// The running request forms no new step; it lends once its steps in flight land.
    Stopping,
    /// The request's lend is submitted to the buffer pool.
    Lending,
    /// The lend of `owner` stands; the engine head reserves exact host units and answers
    /// [`RequestHandoverInput::SwapOut`].
    Lent { owner: u64 },
    /// The buffer pool copies the pages of `owner` to the host and repoints its table there.
    SwappingOut { owner: u64 },
    /// An import already reads the lend of `owner`, so its pages leave when that import returns
    /// the lend.
    Returning { owner: u64 },
}

/// Active handover entry tracked inside [`RequestHandover`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
struct HandoverEntry {
    request: u64,
    key: RequestKey,
    phase: RequestHandoverPhase,
    /// Whether this request's `Migratable` terminal stays held while this epoch serves beside the
    /// update's target. Cleared by [`RequestHandoverInput::EndSwitch`].
    hold_terminal: bool,
}

/// Standing lend tracked inside [`RequestHandover`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
struct LentEntry {
    owner: u64,
    request: u64,
    key: RequestKey,
    /// Whether the lent owner's blocks are already in host memory.
    swapped: bool,
    /// Whether this lend was created or claimed by a request handover (so drain waits for it).
    handed: bool,
}

/// Result of a buffer-pool `Request::SwapOut` completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum SwapOutcome {
    /// All pages are on the host and device pages are released (`Completion::Done`).
    Done,
    /// An import already reads the lend (`Completion::Refused { cause: Copy }`).
    Reading,
    /// Any other failure or refusal.
    Failed,
}

/// Final outcome of a request handover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum RequestHandoverOutcome {
    /// The request holds no device page on this epoch (or its handover was cancelled cleanly).
    Done,
    /// The handover failed.
    Failed,
}

/// One input to [`RequestHandover`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum RequestHandoverInput {
    /// Records a standing lend `(owner, request, key)` on this scheduler.
    NoteLent { owner: u64, request: u64, key: RequestKey },
    /// Commands handover of `key`. `running` names the local running request matching `key` if it
    /// is neither already handing nor already lent.
    Hand { key: RequestKey, running: Option<u64> },
    /// A `Stopping` request ended before lending.
    RequestGone { request: u64 },
    /// A `Stopping` request became idle (preemptible with no in-flight pins) and may lend now.
    BeginLend { request: u64 },
    /// The buffer pool answered the lend of `request` with `Some(owner)` or refused (`None`).
    LendAnswered { request: u64, owner: Option<u64> },
    /// The engine head answered `AskHostUnits` for `key`: `reserved` is true when exact host
    /// reservations succeeded and false when host reservation failed.
    SwapOut { key: RequestKey, reserved: bool },
    /// The buffer pool answered `Request::SwapOut` (or its copy's `Finish`) for `owner`.
    SwapAnswered { owner: u64, outcome: SwapOutcome },
    /// `Completion::Returned` ended the lend of `owner`.
    LentReturned { owner: u64 },
    /// A `Migratable` terminal arrived for `request`.
    TerminalArrived { request: u64 },
    /// The switch ended while this epoch keeps serving (rollback or target left).
    EndSwitch,
    /// This epoch began draining.
    BeginDrain,
    /// Scheduler failed or is shutting down: abort every in-flight handover and release held
    /// terminals.
    AbortAll,
}

/// One action [`RequestHandover`] asks the scheduler backend to perform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum RequestHandoverOutput {
    /// Attach the incoming handover reply channel as a coalesced waiter on `request`.
    CoalesceWaiter { request: u64 },
    /// Answer the incoming handover command immediately with `Done` (already swapped to host).
    ImmediateDone { key: RequestKey },
    /// Answer the incoming handover command immediately with `Absent`.
    ImmediateAbsent { key: RequestKey },
    /// Record the incoming handover driver channel under `request` (entered `Stopping`).
    StartDriver { request: u64, key: RequestKey },
    /// Record the incoming handover driver channel under `request` (already lent as `owner`) and
    /// immediately tell the head `Handed::Lent` with `owner`'s exact host units.
    StartLentDriver { request: u64, owner: u64 },
    /// Submit `Serving::Input::Lend { request }`.
    SubmitLend { request: u64 },
    /// Tell the handover driver of `request` that `owner`'s lend stands and its host units are
    /// ready to reserve.
    TellLent { request: u64, owner: u64 },
    /// Submit `Request::SwapOut` to the buffer pool for `owner`.
    SubmitSwapOut { request: u64, owner: u64 },
    /// Release held model questions for `request` (cancelled `Stopping` or failed handover).
    ReleaseHeldQuestions { request: u64 },
    /// Hold the `Migratable` terminal payload of `request` in the backend payload table.
    HoldTerminal { request: u64 },
    /// Deliver the `Migratable` terminal of `request` immediately (not held).
    SendTerminal { request: u64 },
    /// Deliver the previously held `Migratable` terminal of `request`.
    ReleaseTerminal { request: u64 },
    /// Finish the handover of `request` (waking its driver and all coalesced waiters).
    Finish { request: u64, outcome: RequestHandoverOutcome },
    /// A handed lend ended: re-check `respond_to_drain`.
    CheckDrain,
}

/// Whether every active handover entry has a distinct `request` and distinct `key`.
spec fn unique_entries(entries: Seq<HandoverEntry>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < entries.len() ==> entries[i].request != entries[j].request && entries[i].key
            != entries[j].key
}

/// Whether every standing lend entry has a distinct `owner`.
spec fn unique_lends(lent: Seq<LentEntry>) -> bool {
    forall|i: int, j: int| 0 <= i < j < lent.len() ==> lent[i].owner != lent[j].owner
}

/// Whether `entries` contains an entry for `request` currently in `SwappingOut`.
spec fn is_swapping_entry(entries: Seq<HandoverEntry>, request: u64) -> bool {
    exists|i: int|
        0 <= i < entries.len() && #[trigger] entries[i].request == request
            && entries[i].phase is SwappingOut
}

/// Whether `entries` contains an entry matching `key`.
spec fn has_key_entry(entries: Seq<HandoverEntry>, key: RequestKey) -> bool {
    exists|i: int| 0 <= i < entries.len() && #[trigger] entries[i].key == key
}

/// Whether `entries` contains an entry matching `key` with `hold_terminal == false`.
spec fn has_unheld_key_entry(entries: Seq<HandoverEntry>, key: RequestKey) -> bool {
    exists|i: int|
        0 <= i < entries.len() && #[trigger] entries[i].key == key && !entries[i].hold_terminal
}

/// Whether `outputs` contains a `ReleaseTerminal` for `request`.
pub open spec fn releases_terminal_for(outputs: Seq<RequestHandoverOutput>, request: u64) -> bool {
    exists|i: int|
        0 <= i < outputs.len() && #[trigger] outputs[i] == RequestHandoverOutput::ReleaseTerminal {
            request,
        }
}

/// Whether `outputs` contains a `SubmitSwapOut` for any request.
pub open spec fn emits_swap_out(outputs: Seq<RequestHandoverOutput>) -> bool {
    exists|i: int| 0 <= i < outputs.len() && #[trigger] outputs[i] is SubmitSwapOut
}

/// Per-scheduler request-granular handover and terminal-holding state machine.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct RequestHandover {
    entries: Vec<HandoverEntry>,
    lent: Vec<LentEntry>,
    pending_hold: Vec<u64>,
    held_terminals: Vec<u64>,
    draining: bool,
    pending: Vec<RequestHandoverOutput>,
}

impl RequestHandover {
    /// Inductive well-formedness invariant preserved by every [`Machine::take`].
    pub closed spec fn wf(self) -> bool {
        &&& unique_entries(self.entries@)
        &&& unique_lends(self.lent@)
        &&& no_dup_u64(self.pending_hold@)
        &&& no_dup_u64(self.held_terminals@)
    }

    /// Number of active handover entries (spec view).
    pub closed spec fn entries_len_spec(self) -> nat {
        self.entries@.len()
    }

    /// Number of standing lend entries (spec view).
    pub closed spec fn lent_len_spec(self) -> nat {
        self.lent@.len()
    }

    /// Whether `request` is currently in `SwappingOut` (spec view).
    pub closed spec fn is_swapping_spec(self, request: u64) -> bool {
        is_swapping_entry(self.entries@, request)
    }

    /// Whether `key` has an active handover entry (spec view).
    pub closed spec fn has_key_spec(self, key: RequestKey) -> bool {
        has_key_entry(self.entries@, key)
    }

    /// Whether `key` has an active entry whose `hold_terminal` was cleared (spec view).
    pub closed spec fn has_unheld_key_spec(self, key: RequestKey) -> bool {
        has_unheld_key_entry(self.entries@, key)
    }

    /// Queued outputs (spec view).
    pub closed spec fn pending_spec(self) -> Seq<RequestHandoverOutput> {
        self.pending@
    }

    /// An empty handover machine.
    pub fn new() -> (m: Self)
        ensures
            m.wf(),
            m.entries_len_spec() == 0,
            m.lent_len_spec() == 0,
            m.pending_spec().len() == 0,
    {
        Self {
            entries: Vec::new(),
            lent: Vec::new(),
            pending_hold: Vec::new(),
            held_terminals: Vec::new(),
            draining: false,
            pending: Vec::new(),
        }
    }

    /// Whether `request` has an active handover under way (it forms no new step).
    pub fn is_handing(&self, request: u64) -> bool {
        self.find_by_request(request).is_some()
    }

    /// Whether `request` is currently in [`RequestHandoverPhase::Lending`].
    pub fn is_lending(&self, request: u64) -> bool {
        match self.find_by_request(request) {
            Some(i) => matches!(self.entries[i].phase, RequestHandoverPhase::Lending),
            None => false,
        }
    }

    /// Whether `request` is currently in [`RequestHandoverPhase::SwappingOut`].
    pub fn is_swapping_out(&self, request: u64) -> (swapping: bool)
        requires
            self.wf(),
        ensures
            swapping == self.is_swapping_spec(request),
    {
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                0 <= i <= self.entries@.len(),
                forall|j: int|
                    0 <= j < i ==> !(#[trigger] self.entries@[j].request == request
                        && self.entries@[j].phase is SwappingOut),
            decreases self.entries@.len() - i,
        {
            if self.entries[i].request == request
                && matches!(self.entries[i].phase, RequestHandoverPhase::SwappingOut { .. })
            {
                proof {
                    assert(self.entries@[i as int].request == request);
                    assert(self.entries@[i as int].phase is SwappingOut);
                }
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Returns all active requests currently in [`RequestHandoverPhase::Stopping`].
    pub fn stopping_requests(&self) -> Vec<u64> {
        let mut out: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                0 <= i <= self.entries@.len(),
            decreases self.entries@.len() - i,
        {
            if matches!(self.entries[i].phase, RequestHandoverPhase::Stopping) {
                out.push(self.entries[i].request);
            }
            i = i + 1;
        }
        out
    }

    /// Whether `owner` is a recorded standing lend.
    pub fn is_lent_owner(&self, owner: u64) -> bool {
        self.find_lent_by_owner(owner).is_some()
    }

    /// Returns the cross-epoch [`RequestKey`] of standing lend `owner`, if recorded.
    pub fn lent_key(&self, owner: u64) -> Option<RequestKey> {
        match self.find_lent_by_owner(owner) {
            Some(i) => Some(self.lent[i].key),
            None => None,
        }
    }

    /// Whether any standing lend was created or claimed by a request handover.
    pub fn has_handed_lends(&self) -> bool {
        let mut i: usize = 0;
        while i < self.lent.len()
            invariant
                0 <= i <= self.lent@.len(),
            decreases self.lent@.len() - i,
        {
            if self.lent[i].handed {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Cross-epoch keys of all standing lends.
    pub fn standing_lends(&self) -> Vec<RequestKey> {
        let mut out: Vec<RequestKey> = Vec::new();
        let mut i: usize = 0;
        while i < self.lent.len()
            invariant
                0 <= i <= self.lent@.len(),
            decreases self.lent@.len() - i,
        {
            out.push(self.lent[i].key);
            i = i + 1;
        }
        out
    }

    fn find_by_request(&self, request: u64) -> (found: Option<usize>)
        ensures
            found matches Some(i) ==> (i < self.entries@.len() && self.entries@[i as int].request
                == request),
            found is None ==> forall|j: int|
                0 <= j < self.entries@.len() ==> #[trigger] self.entries@[j].request != request,
    {
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                0 <= i <= self.entries@.len(),
                forall|j: int| 0 <= j < i ==> #[trigger] self.entries@[j].request != request,
            decreases self.entries@.len() - i,
        {
            if self.entries[i].request == request {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    fn find_by_key(&self, key: RequestKey) -> (found: Option<usize>)
        ensures
            found matches Some(i) ==> (i < self.entries@.len() && self.entries@[i as int].key
                == key),
            found is None ==> forall|j: int|
                0 <= j < self.entries@.len() ==> #[trigger] self.entries@[j].key != key,
    {
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                0 <= i <= self.entries@.len(),
                forall|j: int| 0 <= j < i ==> #[trigger] self.entries@[j].key != key,
            decreases self.entries@.len() - i,
        {
            if same_key(self.entries[i].key, key) {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    fn find_lent_by_owner(&self, owner: u64) -> (found: Option<usize>)
        ensures
            found matches Some(i) ==> (i < self.lent@.len() && self.lent@[i as int].owner == owner),
            found is None ==> forall|j: int|
                0 <= j < self.lent@.len() ==> #[trigger] self.lent@[j].owner != owner,
    {
        let mut i: usize = 0;
        while i < self.lent.len()
            invariant
                0 <= i <= self.lent@.len(),
                forall|j: int| 0 <= j < i ==> #[trigger] self.lent@[j].owner != owner,
            decreases self.lent@.len() - i,
        {
            if self.lent[i].owner == owner {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    fn find_lent_by_key(&self, key: RequestKey) -> (found: Option<usize>)
        ensures
            found matches Some(i) ==> (i < self.lent@.len() && self.lent@[i as int].key == key),
            found is None ==> forall|j: int|
                0 <= j < self.lent@.len() ==> #[trigger] self.lent@[j].key != key,
    {
        let mut i: usize = 0;
        while i < self.lent.len()
            invariant
                0 <= i <= self.lent@.len(),
                forall|j: int| 0 <= j < i ==> #[trigger] self.lent@[j].key != key,
            decreases self.lent@.len() - i,
        {
            if same_key(self.lent[i].key, key) {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    fn remove_entry(&mut self, index: usize) -> (entry: HandoverEntry)
        requires
            old(self).wf(),
            index < old(self).entries@.len(),
        ensures
            final(self).wf(),
            entry == old(self).entries@[index as int],
            final(self).entries@ == old(self).entries@.remove(index as int),
            final(self).lent@ == old(self).lent@,
            final(self).pending_hold@ == old(self).pending_hold@,
            final(self).held_terminals@ == old(self).held_terminals@,
            final(self).draining == old(self).draining,
            final(self).pending@ == old(self).pending@,
    {
        let ghost before = self.entries@;
        let entry = self.entries.remove(index);
        proof {
            assert forall|a: int, b: int| 0 <= a < b < self.entries@.len() implies
                self.entries@[a].request != self.entries@[b].request && self.entries@[a].key
                    != self.entries@[b].key by {
                let oa = if a < index { a } else { a + 1 };
                let ob = if b < index { b } else { b + 1 };
                assert(self.entries@[a] == before[oa]);
                assert(self.entries@[b] == before[ob]);
                assert(0 <= oa < ob < before.len());
            };
        }
        entry
    }

    fn remove_lent(&mut self, index: usize) -> (entry: LentEntry)
        requires
            old(self).wf(),
            index < old(self).lent@.len(),
        ensures
            final(self).wf(),
            entry == old(self).lent@[index as int],
            final(self).entries@ == old(self).entries@,
            final(self).lent@ == old(self).lent@.remove(index as int),
            final(self).pending_hold@ == old(self).pending_hold@,
            final(self).held_terminals@ == old(self).held_terminals@,
            final(self).draining == old(self).draining,
            final(self).pending@ == old(self).pending@,
    {
        let ghost before = self.lent@;
        let entry = self.lent.remove(index);
        proof {
            assert forall|a: int, b: int| 0 <= a < b < self.lent@.len() implies
                self.lent@[a].owner != self.lent@[b].owner by {
                let oa = if a < index { a } else { a + 1 };
                let ob = if b < index { b } else { b + 1 };
                assert(self.lent@[a] == before[oa]);
                assert(self.lent@[b] == before[ob]);
                assert(0 <= oa < ob < before.len());
            };
        }
        entry
    }

    fn push_pending_hold(&mut self, request: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).entries@ == old(self).entries@,
            final(self).lent@ == old(self).lent@,
            final(self).held_terminals@ == old(self).held_terminals@,
            final(self).draining == old(self).draining,
            final(self).pending@ == old(self).pending@,
    {
        if !contains_u64(&self.pending_hold, request) {
            self.pending_hold.push(request);
        }
    }

    fn push_held_terminal(&mut self, request: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).entries@ == old(self).entries@,
            final(self).lent@ == old(self).lent@,
            final(self).pending_hold@ == old(self).pending_hold@,
            final(self).draining == old(self).draining,
            final(self).pending@ == old(self).pending@,
    {
        if !contains_u64(&self.held_terminals, request) {
            self.held_terminals.push(request);
        }
    }

    /// Finishes handover `index`, releasing held questions on failure and releasing any held
    /// terminal whose switch ended or whose epoch is draining.
    fn finish_index(&mut self, index: usize, outcome: RequestHandoverOutcome)
        requires
            old(self).wf(),
            index < old(self).entries@.len(),
        ensures
            final(self).wf(),
            final(self).lent@ == old(self).lent@,
            final(self).draining == old(self).draining,
            !emits_swap_out(final(self).pending@.skip(old(self).pending@.len() as int)),
            forall|r: u64|
                is_swapping_entry(old(self).entries@, r) && r != old(self).entries@[index as int].request
                    ==> !releases_terminal_for(
                        final(self).pending@.skip(old(self).pending@.len() as int),
                        r,
                    ),
    {
        let ghost pre_len = self.pending@.len();
        let entry = self.remove_entry(index);
        if matches!(outcome, RequestHandoverOutcome::Failed) {
            self.pending.push(RequestHandoverOutput::ReleaseHeldQuestions {
                request: entry.request,
            });
        }
        if !entry.hold_terminal || self.draining {
            let _ = remove_u64(&mut self.pending_hold, entry.request);
            if remove_u64(&mut self.held_terminals, entry.request) {
                self.pending.push(RequestHandoverOutput::ReleaseTerminal {
                    request: entry.request,
                });
            }
        }
        self.pending.push(RequestHandoverOutput::Finish {
            request: entry.request,
            outcome,
        });
        proof {
            let emitted = self.pending@.skip(pre_len as int);
            assert forall|i: int| 0 <= i < emitted.len() implies !(#[trigger] emitted[i] is SubmitSwapOut) by {
                assert(emitted[i] == self.pending@[pre_len + i]);
            };
            assert forall|r: u64|
                is_swapping_entry(old(self).entries@, r) && r != entry.request
                    implies !releases_terminal_for(emitted, r) by {
                assert forall|i: int| 0 <= i < emitted.len() implies
                    #[trigger] emitted[i] != (RequestHandoverOutput::ReleaseTerminal { request: r }) by {
                    assert(emitted[i] == self.pending@[pre_len + i]);
                };
            };
        }
    }

    /// Releases every held terminal except requests currently in `SwappingOut`.
    fn release_non_swapping_terminals(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).entries@ == old(self).entries@,
            final(self).lent@ == old(self).lent@,
            final(self).draining == old(self).draining,
            final(self).pending@.len() >= old(self).pending@.len(),
            final(self).pending@.take(old(self).pending@.len() as int) == old(self).pending@,
            !emits_swap_out(final(self).pending@.skip(old(self).pending@.len() as int)),
            forall|r: u64|
                is_swapping_entry(old(self).entries@, r) ==> !releases_terminal_for(
                    final(self).pending@.skip(old(self).pending@.len() as int),
                    r,
                ),
    {
        let ghost pre_len = self.pending@.len();
        let mut kept_pending: Vec<u64> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.pending_hold.len()
            invariant
                0 <= pi <= self.pending_hold@.len(),
                self.wf(),
                no_dup_u64(kept_pending@),
                forall|x: u64| kept_pending@.contains(x) ==> exists|m: int|
                    0 <= m < pi && self.pending_hold@[m] == x,
                self.entries@ == old(self).entries@,
                self.lent@ == old(self).lent@,
                self.draining == old(self).draining,
                self.pending@ == old(self).pending@,
            decreases self.pending_hold@.len() - pi,
        {
            let req = self.pending_hold[pi];
            if self.is_swapping_out(req) {
                let ghost before_kept = kept_pending@;
                proof {
                    assert(!kept_pending@.contains(req)) by {
                        if kept_pending@.contains(req) {
                            let m = choose|m: int| 0 <= m < pi && self.pending_hold@[m] == req;
                            assert(self.pending_hold@[m] != self.pending_hold@[pi as int]);
                        }
                    };
                }
                kept_pending.push(req);
                proof {
                    assert forall|x: u64| kept_pending@.contains(x) implies exists|m: int|
                        0 <= m < pi + 1 && self.pending_hold@[m] == x by {
                        if x == req {
                            assert(self.pending_hold@[pi as int] == x);
                        } else {
                            let idx = choose|idx: int|
                                0 <= idx < kept_pending@.len() && kept_pending@[idx] == x;
                            assert(idx < before_kept.len());
                            assert(before_kept[idx] == x);
                            assert(before_kept.contains(x));
                            let m = choose|m: int| 0 <= m < pi && self.pending_hold@[m] == x;
                            assert(0 <= m < pi + 1 && self.pending_hold@[m] == x);
                        }
                    };
                }
            }
            pi = pi + 1;
        }
        self.pending_hold = kept_pending;

        let mut kept_held: Vec<u64> = Vec::new();
        let mut hi: usize = 0;
        while hi < self.held_terminals.len()
            invariant
                0 <= hi <= self.held_terminals@.len(),
                self.wf(),
                no_dup_u64(kept_held@),
                forall|x: u64| kept_held@.contains(x) ==> exists|m: int|
                    0 <= m < hi && self.held_terminals@[m] == x,
                self.entries@ == old(self).entries@,
                self.lent@ == old(self).lent@,
                self.draining == old(self).draining,
                self.pending@.len() >= pre_len,
                self.pending@.take(pre_len as int) == old(self).pending@,
                !emits_swap_out(self.pending@.skip(pre_len as int)),
                forall|r: u64|
                    is_swapping_entry(old(self).entries@, r) ==> !releases_terminal_for(
                        self.pending@.skip(pre_len as int),
                        r,
                    ),
            decreases self.held_terminals@.len() - hi,
        {
            let req = self.held_terminals[hi];
            if self.is_swapping_out(req) {
                let ghost before_kept = kept_held@;
                proof {
                    assert(!kept_held@.contains(req)) by {
                        if kept_held@.contains(req) {
                            let m = choose|m: int| 0 <= m < hi && self.held_terminals@[m] == req;
                            assert(self.held_terminals@[m] != self.held_terminals@[hi as int]);
                        }
                    };
                }
                kept_held.push(req);
                proof {
                    assert forall|x: u64| kept_held@.contains(x) implies exists|m: int|
                        0 <= m < hi + 1 && self.held_terminals@[m] == x by {
                        if x == req {
                            assert(self.held_terminals@[hi as int] == x);
                        } else {
                            let idx = choose|idx: int|
                                0 <= idx < kept_held@.len() && kept_held@[idx] == x;
                            assert(idx < before_kept.len());
                            assert(before_kept[idx] == x);
                            assert(before_kept.contains(x));
                            let m = choose|m: int| 0 <= m < hi && self.held_terminals@[m] == x;
                            assert(0 <= m < hi + 1 && self.held_terminals@[m] == x);
                        }
                    };
                }
            } else {
                let ghost before_push = self.pending@;
                self.pending.push(RequestHandoverOutput::ReleaseTerminal { request: req });
                proof {
                    assert(self.pending@.take(pre_len as int) =~= old(self).pending@);
                    let emitted = self.pending@.skip(pre_len as int);
                    let prev = before_push.skip(pre_len as int);
                    assert(emitted =~= prev.push(RequestHandoverOutput::ReleaseTerminal {
                        request: req,
                    }));
                    assert(!is_swapping_entry(old(self).entries@, req));
                    assert forall|k: int| 0 <= k < emitted.len() implies !(#[trigger] emitted[k] is SubmitSwapOut) by {
                        if k < prev.len() {
                            assert(emitted[k] == prev[k]);
                        }
                    };
                    assert forall|r: u64|
                        is_swapping_entry(old(self).entries@, r) implies !releases_terminal_for(
                            emitted,
                            r,
                        ) by {
                        assert(r != req);
                        assert forall|k: int| 0 <= k < emitted.len() implies
                            #[trigger] emitted[k] != (RequestHandoverOutput::ReleaseTerminal {
                                request: r,
                            }) by {
                            if k < prev.len() {
                                assert(emitted[k] == prev[k]);
                            }
                        };
                    };
                    assert forall|x: u64| kept_held@.contains(x) implies exists|m: int|
                        0 <= m < hi + 1 && self.held_terminals@[m] == x by {
                        let m = choose|m: int| 0 <= m < hi && self.held_terminals@[m] == x;
                        assert(0 <= m < hi + 1 && self.held_terminals@[m] == x);
                    };
                }
            }
            hi = hi + 1;
        }
        self.held_terminals = kept_held;
    }

    fn do_note_lent(&mut self, owner: u64, request: u64, key: RequestKey)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).pending@ == old(self).pending@,
    {
        match self.find_lent_by_owner(owner) {
            Some(i) => {
                let handed = self.lent[i].handed;
                let swapped = self.lent[i].swapped;
                self.lent.set(
                    i,
                    LentEntry { owner, request, key, swapped, handed },
                );
            },
            None => {
                self.lent.push(LentEntry { owner, request, key, swapped: false, handed: false });
            },
        }
    }

    fn do_hand(&mut self, key: RequestKey, running: Option<u64>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::machine_step(*old(self), *final(self), RequestHandoverInput::Hand { key, running }),
    {
        if let Some(i) = self.find_by_key(key) {
            let request = self.entries[i].request;
            self.pending.push(RequestHandoverOutput::CoalesceWaiter { request });
            return;
        }
        if let Some(li) = self.find_lent_by_key(key) {
            let lent = self.lent[li];
            if lent.swapped {
                self.pending.push(RequestHandoverOutput::ImmediateDone { key });
                return;
            }
            if self.find_by_request(lent.request).is_some() {
                self.pending.push(RequestHandoverOutput::CoalesceWaiter {
                    request: lent.request,
                });
                return;
            }
            self.entries.push(HandoverEntry {
                request: lent.request,
                key,
                phase: RequestHandoverPhase::Lent { owner: lent.owner },
                hold_terminal: true,
            });
            self.pending.push(RequestHandoverOutput::StartLentDriver {
                request: lent.request,
                owner: lent.owner,
            });
            return;
        }
        match running {
            Some(request) => {
                if self.find_by_request(request).is_some() {
                    self.pending.push(RequestHandoverOutput::CoalesceWaiter { request });
                    return;
                }
                self.entries.push(HandoverEntry {
                    request,
                    key,
                    phase: RequestHandoverPhase::Stopping,
                    hold_terminal: true,
                });
                self.pending.push(RequestHandoverOutput::StartDriver { request, key });
            },
            None => {
                self.pending.push(RequestHandoverOutput::ImmediateAbsent { key });
            },
        }
    }

    fn do_swap_out(&mut self, key: RequestKey, reserved: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::machine_step(
                *old(self),
                *final(self),
                RequestHandoverInput::SwapOut { key, reserved },
            ),
    {
        let Some(i) = self.find_by_key(key) else {
            return;
        };
        let entry = self.entries[i];
        let owner = match entry.phase {
            RequestHandoverPhase::Lent { owner } => owner,
            _ => return,
        };
        if !entry.hold_terminal {
            self.finish_index(i, RequestHandoverOutcome::Done);
            return;
        }
        if !reserved {
            self.finish_index(i, RequestHandoverOutcome::Failed);
            return;
        }
        self.entries.set(
            i,
            HandoverEntry {
                request: entry.request,
                key: entry.key,
                phase: RequestHandoverPhase::SwappingOut { owner },
                hold_terminal: entry.hold_terminal,
            },
        );
        self.pending.push(RequestHandoverOutput::SubmitSwapOut {
            request: entry.request,
            owner,
        });
    }

    fn do_swap_answered(&mut self, owner: u64, outcome: SwapOutcome)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut idx: Option<usize> = None;
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                0 <= i <= self.entries@.len(),
                idx matches Some(m) ==> m < self.entries@.len(),
            decreases self.entries@.len() - i,
        {
            if matches!(self.entries[i].phase, RequestHandoverPhase::SwappingOut { owner: o } if o == owner)
            {
                idx = Some(i);
                break;
            }
            i = i + 1;
        }
        let Some(index) = idx else {
            return;
        };
        match outcome {
            SwapOutcome::Done => {
                if let Some(li) = self.find_lent_by_owner(owner) {
                    let mut lent = self.lent[li];
                    lent.swapped = true;
                    self.lent.set(li, lent);
                }
                self.finish_index(index, RequestHandoverOutcome::Done);
            },
            SwapOutcome::Reading => {
                let mut entry = self.entries[index];
                entry.phase = RequestHandoverPhase::Returning { owner };
                self.entries.set(index, entry);
            },
            SwapOutcome::Failed => {
                self.finish_index(index, RequestHandoverOutcome::Failed);
            },
        }
    }

    fn do_lent_returned(&mut self, owner: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let was_handed = match self.find_lent_by_owner(owner) {
            Some(li) => self.remove_lent(li).handed,
            None => false,
        };
        let mut idx: Option<usize> = None;
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                0 <= i <= self.entries@.len(),
                idx matches Some(m) ==> m < self.entries@.len(),
            decreases self.entries@.len() - i,
        {
            let matches_owner = match self.entries[i].phase {
                RequestHandoverPhase::Lent { owner: o }
                | RequestHandoverPhase::SwappingOut { owner: o }
                | RequestHandoverPhase::Returning { owner: o } => o == owner,
                RequestHandoverPhase::Stopping | RequestHandoverPhase::Lending => false,
            };
            if matches_owner {
                idx = Some(i);
                break;
            }
            i = i + 1;
        }
        if let Some(index) = idx {
            self.finish_index(index, RequestHandoverOutcome::Done);
        }
        if was_handed {
            self.pending.push(RequestHandoverOutput::CheckDrain);
        }
    }

    fn do_end_switch(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::machine_step(*old(self), *final(self), RequestHandoverInput::EndSwitch),
    {
        let ghost pre_len = self.pending@.len();
        let ghost pre_entries = self.entries@;
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                0 <= i <= self.entries@.len(),
                self.wf(),
                self.pending@.len() >= pre_len,
                forall|r: u64|
                    is_swapping_entry(pre_entries, r) ==> is_swapping_entry(self.entries@, r),
                forall|r: u64|
                    is_swapping_entry(pre_entries, r) ==> !releases_terminal_for(
                        self.pending@.skip(pre_len as int),
                        r,
                    ),
            decreases self.entries@.len() - i,
        {
            if matches!(self.entries[i].phase, RequestHandoverPhase::Stopping) {
                let ghost before_entries = self.entries@;
                let ghost before_pending = self.pending@;
                let req = self.entries[i].request;
                let _ = self.remove_entry(i);
                self.pending.push(RequestHandoverOutput::ReleaseHeldQuestions { request: req });
                let _ = remove_u64(&mut self.pending_hold, req);
                if remove_u64(&mut self.held_terminals, req) {
                    self.pending.push(RequestHandoverOutput::ReleaseTerminal { request: req });
                }
                self.pending.push(RequestHandoverOutput::Finish {
                    request: req,
                    outcome: RequestHandoverOutcome::Done,
                });
                proof {
                    assert forall|r: u64|
                        is_swapping_entry(pre_entries, r) implies is_swapping_entry(
                            self.entries@,
                            r,
                        ) by {
                        let m = choose|m: int|
                            0 <= m < before_entries.len() && before_entries[m].request == r
                                && before_entries[m].phase is SwappingOut;
                        assert(m != i as int);
                        if m < i as int {
                            assert(self.entries@[m] == before_entries[m]);
                        } else {
                            assert(self.entries@[m - 1] == before_entries[m]);
                        }
                    };
                    assert forall|r: u64|
                        is_swapping_entry(pre_entries, r) implies !releases_terminal_for(
                            self.pending@.skip(pre_len as int),
                            r,
                        ) by {
                        let m = choose|m: int|
                            0 <= m < before_entries.len() && before_entries[m].request == r
                                && before_entries[m].phase is SwappingOut;
                        assert(m != i as int);
                        assert(r != req) by {
                            if m < i as int {
                                assert(before_entries[m].request != before_entries[i as int].request);
                            } else {
                                assert(before_entries[i as int].request != before_entries[m].request);
                            }
                        };
                        let emitted = self.pending@.skip(pre_len as int);
                        let prev = before_pending.skip(pre_len as int);
                        assert forall|k: int| 0 <= k < emitted.len() implies
                            #[trigger] emitted[k] != (RequestHandoverOutput::ReleaseTerminal {
                                request: r,
                            }) by {
                            if k < prev.len() {
                                assert(emitted[k] == prev[k]);
                            } else {
                                assert(emitted[k] == self.pending@[pre_len + k]);
                            }
                        };
                    };
                }
            } else {
                let mut entry = self.entries[i];
                entry.hold_terminal = false;
                let ghost before_entries = self.entries@;
                self.entries.set(i, entry);
                proof {
                    assert forall|r: u64|
                        is_swapping_entry(pre_entries, r) implies is_swapping_entry(
                            self.entries@,
                            r,
                        ) by {
                        let m = choose|m: int|
                            0 <= m < before_entries.len() && before_entries[m].request == r
                                && before_entries[m].phase is SwappingOut;
                        assert(self.entries@[m].request == r);
                        assert(self.entries@[m].phase is SwappingOut);
                    };
                }
                i = i + 1;
            }
        }
        let ghost before_rel = self.pending@;
        self.release_non_swapping_terminals();
        proof {
            assert forall|r: u64|
                is_swapping_entry(pre_entries, r) implies !releases_terminal_for(
                    self.pending@.skip(pre_len as int),
                    r,
                ) by {
                assert(is_swapping_entry(self.entries@, r));
                let emitted = self.pending@.skip(pre_len as int);
                let first = before_rel.skip(pre_len as int);
                let second = self.pending@.skip(before_rel.len() as int);
                assert forall|k: int| 0 <= k < emitted.len() implies
                    #[trigger] emitted[k] != (RequestHandoverOutput::ReleaseTerminal {
                        request: r,
                    }) by {
                    if pre_len + k < before_rel.len() {
                        assert(emitted[k] == first[k]);
                    } else {
                        let sk = (pre_len + k) - before_rel.len();
                        assert(emitted[k] == second[sk]);
                    }
                };
            };
        }
    }

    /// Specification transition relation for [`Machine::spec_step`].
    pub open spec fn machine_step(pre: Self, post: Self, input: RequestHandoverInput) -> bool {
        match input {
            RequestHandoverInput::Hand { key, .. } => {
                &&& (pre.has_key_spec(key) ==> (post.pending_spec().len() == pre.pending_spec().len()
                    + 1 && post.pending_spec().last() is CoalesceWaiter))
            },
            RequestHandoverInput::SwapOut { key, reserved } => {
                &&& ((!reserved || pre.has_unheld_key_spec(key)) ==> !emits_swap_out(
                    post.pending_spec().skip(pre.pending_spec().len() as int),
                ))
            },
            RequestHandoverInput::EndSwitch | RequestHandoverInput::BeginDrain => {
                &&& post.pending_spec().len() >= pre.pending_spec().len()
                &&& forall|r: u64|
                    pre.is_swapping_spec(r) ==> !releases_terminal_for(
                        post.pending_spec().skip(pre.pending_spec().len() as int),
                        r,
                    )
            },
            _ => true,
        }
    }
}

impl Machine for RequestHandover {
    type Input = RequestHandoverInput;
    type Output = RequestHandoverOutput;

    open spec fn inv(&self) -> bool {
        self.wf()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::machine_step(pre, post, input)
    }

    fn take(&mut self, input: RequestHandoverInput) {
        match input {
            RequestHandoverInput::NoteLent { owner, request, key } => {
                self.do_note_lent(owner, request, key);
            },
            RequestHandoverInput::Hand { key, running } => {
                self.do_hand(key, running);
            },
            RequestHandoverInput::RequestGone { request } => {
                if let Some(i) = self.find_by_request(request) {
                    if matches!(self.entries[i].phase, RequestHandoverPhase::Stopping) {
                        self.finish_index(i, RequestHandoverOutcome::Done);
                    }
                }
            },
            RequestHandoverInput::BeginLend { request } => {
                if let Some(i) = self.find_by_request(request) {
                    if matches!(self.entries[i].phase, RequestHandoverPhase::Stopping) {
                        let mut entry = self.entries[i];
                        entry.phase = RequestHandoverPhase::Lending;
                        self.entries.set(i, entry);
                        self.pending.push(RequestHandoverOutput::SubmitLend { request });
                    }
                }
            },
            RequestHandoverInput::LendAnswered { request, owner } => {
                if let Some(i) = self.find_by_request(request) {
                    if matches!(self.entries[i].phase, RequestHandoverPhase::Lending) {
                        match owner {
                            None => {
                                self.finish_index(i, RequestHandoverOutcome::Failed);
                            },
                            Some(o) => {
                                let hold = self.entries[i].hold_terminal;
                                if hold {
                                    self.push_pending_hold(request);
                                }
                                if let Some(li) = self.find_lent_by_owner(o) {
                                    let mut lent = self.lent[li];
                                    lent.handed = true;
                                    self.lent.set(li, lent);
                                }
                                let mut entry = self.entries[i];
                                entry.phase = RequestHandoverPhase::Lent { owner: o };
                                self.entries.set(i, entry);
                                self.pending.push(RequestHandoverOutput::TellLent {
                                    request,
                                    owner: o,
                                });
                            },
                        }
                    }
                }
            },
            RequestHandoverInput::SwapOut { key, reserved } => {
                self.do_swap_out(key, reserved);
            },
            RequestHandoverInput::SwapAnswered { owner, outcome } => {
                self.do_swap_answered(owner, outcome);
            },
            RequestHandoverInput::LentReturned { owner } => {
                self.do_lent_returned(owner);
            },
            RequestHandoverInput::TerminalArrived { request } => {
                let was_pending = remove_u64(&mut self.pending_hold, request);
                if was_pending && !self.draining {
                    self.push_held_terminal(request);
                    self.pending.push(RequestHandoverOutput::HoldTerminal { request });
                } else {
                    self.pending.push(RequestHandoverOutput::SendTerminal { request });
                }
            },
            RequestHandoverInput::EndSwitch => {
                self.do_end_switch();
            },
            RequestHandoverInput::BeginDrain => {
                self.draining = true;
                self.release_non_swapping_terminals();
            },
            RequestHandoverInput::AbortAll => {
                let mut i: usize = 0;
                while i < self.entries.len()
                    invariant
                        0 <= i <= self.entries@.len(),
                        self.wf(),
                    decreases self.entries@.len() - i,
                {
                    let req = self.entries[i].request;
                    self.pending.push(RequestHandoverOutput::Finish {
                        request: req,
                        outcome: RequestHandoverOutcome::Failed,
                    });
                    i = i + 1;
                }
                self.entries = Vec::new();
                self.pending_hold = Vec::new();
                let mut hi: usize = 0;
                while hi < self.held_terminals.len()
                    invariant
                        0 <= hi <= self.held_terminals@.len(),
                        self.wf(),
                    decreases self.held_terminals@.len() - hi,
                {
                    let req = self.held_terminals[hi];
                    self.pending.push(RequestHandoverOutput::ReleaseTerminal { request: req });
                    hi = hi + 1;
                }
                self.held_terminals = Vec::new();
            },
        }
    }

    fn next(&mut self) -> Option<RequestHandoverOutput> {
        if self.pending.len() == 0 {
            None
        } else {
            Some(self.pending.remove(0))
        }
    }
}

// ============================================================================
// PrecopyGate: config-switch streaming pre-copy phase machine
// ============================================================================

/// The phase of one active epoch-update pre-copy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum PrecopyPhase {
    /// No pre-copy is active.
    #[default]
    Idle,
    /// Waiting for the initial `Completion::Owners` listing.
    Listing { demand_only: bool },
    /// Waiting for every `FollowOrigin::Precopy` holder to start its follow or cover its target.
    Following,
    /// Waiting for the confirming `Completion::Owners` listing once every follow started.
    Confirming,
    /// Targets were narrowed to the confirming listing; waiting for remaining holders to cover.
    Confirmed,
}

/// One input to [`PrecopyGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum PrecopyInput {
    /// Start a pre-copy run (`demand_only == false`) or demand probe (`demand_only == true`).
    Start { demand_only: bool },
    /// The buffer pool failed or refused `Request::Owners`.
    OwnersFailed,
    /// `Completion::Owners` arrived; `has_missing` states whether any unheld block run remains.
    OwnersListed { has_missing: bool },
    /// Pre-copy holders progressed (or just started); `any_waiting` states whether any pre-copy
    /// holder still waits on pins or its initial target, and `all_started` states whether every
    /// pre-copy holder has settled pins and submitted its queued follows.
    CheckReady { any_waiting: bool, all_started: bool },
    /// Cancel any active pre-copy (drain, fault, shutdown, or superseding start).
    Abort,
}

/// One action [`PrecopyGate`] asks the scheduler backend to perform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum PrecopyOutput {
    /// Release waiting pre-copy holders on abort.
    ReleaseWaitingHolders,
    /// Reply to an aborted or failed pre-copy channel.
    ReplyAborted { demand_only: bool },
    /// Submit the initial `Request::Owners` to the buffer pool and bind `next_handle`.
    QueryOwners,
    /// Submit the confirming `Request::Owners` to the buffer pool for the active pre-copy.
    QueryConfirmOwners,
    /// Narrow each pre-copy holder's target to the confirming listing (`ok == false` if refused).
    ConfirmTargets { ok: bool },
    /// Compute and send the demand probe reply.
    ReplyDemand,
    /// Start streaming follow holders for missing runs, then feed `CheckReady`.
    StartFollows,
    /// Send the ready `PrecopySource` list (`zero_missing == true` when nothing needed copying).
    ReplyRun { zero_missing: bool },
}

/// Config-switch streaming pre-copy state machine.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct PrecopyGate {
    phase: PrecopyPhase,
    stale_listings: u32,
    pending: Vec<PrecopyOutput>,
}

impl PrecopyGate {
    /// Current phase (spec view).
    pub closed spec fn phase_spec(self) -> PrecopyPhase {
        self.phase
    }

    /// Unanswered stale `Owners` listings whose completions must be dropped (spec view).
    pub closed spec fn stale_listings_spec(self) -> u32 {
        self.stale_listings
    }

    /// Queued outputs (spec view).
    pub closed spec fn pending_spec(self) -> Seq<PrecopyOutput> {
        self.pending@
    }

    /// An idle pre-copy gate.
    pub fn new() -> (g: Self)
        ensures
            g.phase_spec() == PrecopyPhase::Idle,
            g.stale_listings_spec() == 0,
            g.pending_spec().len() == 0,
    {
        Self { phase: PrecopyPhase::Idle, stale_listings: 0, pending: Vec::new() }
    }

    /// Current phase.
    pub fn phase(&self) -> (p: PrecopyPhase)
        ensures
            p == self.phase_spec(),
    {
        self.phase
    }

    /// Whether a pre-copy is active.
    pub fn is_active(&self) -> (active: bool)
        ensures
            active == !(self.phase_spec() is Idle),
    {
        !matches!(self.phase, PrecopyPhase::Idle)
    }

    /// Whether an incoming `Owners` completion belongs to an already-ended pre-copy.
    pub fn has_stale_listings(&self) -> (stale: bool)
        ensures
            stale == (self.stale_listings_spec() > 0),
    {
        self.stale_listings > 0
    }

    /// Specification step relation for [`Machine::spec_step`].
    pub open spec fn machine_step(pre: Self, post: Self, input: PrecopyInput) -> bool {
        match input {
            PrecopyInput::Start { demand_only } => {
                post.phase_spec() == PrecopyPhase::Listing { demand_only }
                    && post.pending_spec().len() > pre.pending_spec().len()
                    && post.pending_spec().last() == PrecopyOutput::QueryOwners
            },
            PrecopyInput::OwnersFailed => {
                if pre.stale_listings_spec() > 0 {
                    post.phase_spec() == pre.phase_spec()
                        && post.stale_listings_spec() == pre.stale_listings_spec() - 1
                        && post.pending_spec() == pre.pending_spec()
                } else {
                    match pre.phase_spec() {
                        PrecopyPhase::Listing { demand_only } => {
                            post.phase_spec() == PrecopyPhase::Idle
                                && post.pending_spec() == pre.pending_spec().push(
                                    PrecopyOutput::ReplyAborted { demand_only },
                                )
                        },
                        PrecopyPhase::Confirming => {
                            post.phase_spec() == PrecopyPhase::Confirmed
                                && post.pending_spec() == pre.pending_spec().push(
                                    PrecopyOutput::ConfirmTargets { ok: false },
                                )
                        },
                        _ => post == pre,
                    }
                }
            },
            PrecopyInput::OwnersListed { has_missing } => {
                if pre.stale_listings_spec() > 0 {
                    post.phase_spec() == pre.phase_spec()
                        && post.stale_listings_spec() == pre.stale_listings_spec() - 1
                        && post.pending_spec() == pre.pending_spec()
                } else {
                    match pre.phase_spec() {
                        PrecopyPhase::Listing { demand_only: true } => {
                            post.phase_spec() == PrecopyPhase::Idle
                                && post.pending_spec() == pre.pending_spec().push(
                                    PrecopyOutput::ReplyDemand,
                                )
                        },
                        PrecopyPhase::Listing { demand_only: false } => {
                            if has_missing {
                                post.phase_spec() == PrecopyPhase::Following
                                    && post.pending_spec() == pre.pending_spec().push(
                                        PrecopyOutput::StartFollows,
                                    )
                            } else {
                                post.phase_spec() == PrecopyPhase::Idle
                                    && post.pending_spec() == pre.pending_spec().push(
                                        PrecopyOutput::ReplyRun { zero_missing: true },
                                    )
                            }
                        },
                        PrecopyPhase::Confirming => {
                            post.phase_spec() == PrecopyPhase::Confirmed
                                && post.pending_spec() == pre.pending_spec().push(
                                    PrecopyOutput::ConfirmTargets { ok: true },
                                )
                        },
                        _ => post == pre,
                    }
                }
            },
            PrecopyInput::CheckReady { any_waiting, all_started } => {
                match pre.phase_spec() {
                    PrecopyPhase::Following => {
                        if !any_waiting {
                            post.phase_spec() == PrecopyPhase::Idle
                                && post.pending_spec() == pre.pending_spec().push(
                                    PrecopyOutput::ReplyRun { zero_missing: false },
                                )
                        } else if all_started {
                            post.phase_spec() == PrecopyPhase::Confirming
                                && post.pending_spec() == pre.pending_spec().push(
                                    PrecopyOutput::QueryConfirmOwners,
                                )
                        } else {
                            post == pre
                        }
                    },
                    PrecopyPhase::Confirming | PrecopyPhase::Confirmed => {
                        if !any_waiting {
                            post.phase_spec() == PrecopyPhase::Idle
                                && post.pending_spec() == pre.pending_spec().push(
                                    PrecopyOutput::ReplyRun { zero_missing: false },
                                )
                        } else {
                            post == pre
                        }
                    },
                    _ => post == pre,
                }
            },
            PrecopyInput::Abort => {
                post.phase_spec() == PrecopyPhase::Idle
            },
        }
    }
}

impl Machine for PrecopyGate {
    type Input = PrecopyInput;
    type Output = PrecopyOutput;

    open spec fn inv(&self) -> bool {
        true
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::machine_step(pre, post, input)
    }

    fn take(&mut self, input: PrecopyInput) {
        match input {
            PrecopyInput::Start { demand_only } => {
                match self.phase {
                    PrecopyPhase::Idle => {},
                    PrecopyPhase::Listing { demand_only: prev } => {
                        self.stale_listings = self.stale_listings.saturating_add(1);
                        self.pending.push(PrecopyOutput::ReleaseWaitingHolders);
                        self.pending.push(PrecopyOutput::ReplyAborted { demand_only: prev });
                    },
                    PrecopyPhase::Confirming => {
                        self.stale_listings = self.stale_listings.saturating_add(1);
                        self.pending.push(PrecopyOutput::ReleaseWaitingHolders);
                        self.pending.push(PrecopyOutput::ReplyAborted { demand_only: false });
                    },
                    PrecopyPhase::Following | PrecopyPhase::Confirmed => {
                        self.pending.push(PrecopyOutput::ReleaseWaitingHolders);
                        self.pending.push(PrecopyOutput::ReplyAborted { demand_only: false });
                    },
                }
                self.phase = PrecopyPhase::Listing { demand_only };
                self.pending.push(PrecopyOutput::QueryOwners);
            },
            PrecopyInput::OwnersFailed => {
                if self.stale_listings > 0 {
                    self.stale_listings = self.stale_listings - 1;
                    return;
                }
                match self.phase {
                    PrecopyPhase::Listing { demand_only } => {
                        self.phase = PrecopyPhase::Idle;
                        self.pending.push(PrecopyOutput::ReplyAborted { demand_only });
                    },
                    PrecopyPhase::Confirming => {
                        self.phase = PrecopyPhase::Confirmed;
                        self.pending.push(PrecopyOutput::ConfirmTargets { ok: false });
                    },
                    _ => {},
                }
            },
            PrecopyInput::OwnersListed { has_missing } => {
                if self.stale_listings > 0 {
                    self.stale_listings = self.stale_listings - 1;
                    return;
                }
                match self.phase {
                    PrecopyPhase::Listing { demand_only: true } => {
                        self.phase = PrecopyPhase::Idle;
                        self.pending.push(PrecopyOutput::ReplyDemand);
                    },
                    PrecopyPhase::Listing { demand_only: false } => {
                        if has_missing {
                            self.phase = PrecopyPhase::Following;
                            self.pending.push(PrecopyOutput::StartFollows);
                        } else {
                            self.phase = PrecopyPhase::Idle;
                            self.pending.push(PrecopyOutput::ReplyRun { zero_missing: true });
                        }
                    },
                    PrecopyPhase::Confirming => {
                        self.phase = PrecopyPhase::Confirmed;
                        self.pending.push(PrecopyOutput::ConfirmTargets { ok: true });
                    },
                    _ => {},
                }
            },
            PrecopyInput::CheckReady { any_waiting, all_started } => {
                match self.phase {
                    PrecopyPhase::Following => {
                        if !any_waiting {
                            self.phase = PrecopyPhase::Idle;
                            self.pending.push(PrecopyOutput::ReplyRun { zero_missing: false });
                        } else if all_started {
                            self.phase = PrecopyPhase::Confirming;
                            self.pending.push(PrecopyOutput::QueryConfirmOwners);
                        }
                    },
                    PrecopyPhase::Confirming => {
                        if !any_waiting {
                            self.stale_listings = self.stale_listings.saturating_add(1);
                            self.phase = PrecopyPhase::Idle;
                            self.pending.push(PrecopyOutput::ReplyRun { zero_missing: false });
                        }
                    },
                    PrecopyPhase::Confirmed => {
                        if !any_waiting {
                            self.phase = PrecopyPhase::Idle;
                            self.pending.push(PrecopyOutput::ReplyRun { zero_missing: false });
                        }
                    },
                    PrecopyPhase::Idle | PrecopyPhase::Listing { .. } => {},
                }
            },
            PrecopyInput::Abort => {
                match self.phase {
                    PrecopyPhase::Idle => {},
                    PrecopyPhase::Listing { demand_only } => {
                        self.stale_listings = self.stale_listings.saturating_add(1);
                        self.phase = PrecopyPhase::Idle;
                        self.pending.push(PrecopyOutput::ReleaseWaitingHolders);
                        self.pending.push(PrecopyOutput::ReplyAborted { demand_only });
                    },
                    PrecopyPhase::Confirming => {
                        self.stale_listings = self.stale_listings.saturating_add(1);
                        self.phase = PrecopyPhase::Idle;
                        self.pending.push(PrecopyOutput::ReleaseWaitingHolders);
                        self.pending.push(PrecopyOutput::ReplyAborted { demand_only: false });
                    },
                    PrecopyPhase::Following | PrecopyPhase::Confirmed => {
                        self.phase = PrecopyPhase::Idle;
                        self.pending.push(PrecopyOutput::ReleaseWaitingHolders);
                        self.pending.push(PrecopyOutput::ReplyAborted { demand_only: false });
                    },
                }
            },
        }
    }

    fn next(&mut self) -> Option<PrecopyOutput> {
        if self.pending.len() == 0 {
            None
        } else {
            Some(self.pending.remove(0))
        }
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::drain;

    fn key(request: u64) -> RequestKey {
        RequestKey { origin: 1, request }
    }

    #[test]
    fn request_handover_coalesces_protects_swapping_terminal_and_skips_late_swap_out() {
        let mut m = RequestHandover::new();
        let k1 = key(10);

        // Running request starts in Stopping; duplicate Hand coalesces.
        m.take(RequestHandoverInput::Hand {
            key: k1,
            running: Some(100),
        });
        assert_eq!(
            drain(&mut m),
            vec![RequestHandoverOutput::StartDriver {
                request: 100,
                key: k1
            }]
        );
        m.take(RequestHandoverInput::Hand {
            key: k1,
            running: Some(100),
        });
        assert_eq!(
            drain(&mut m),
            vec![RequestHandoverOutput::CoalesceWaiter { request: 100 }]
        );

        // Idle -> Lending -> Lent -> Terminal held -> SwappingOut.
        m.take(RequestHandoverInput::BeginLend { request: 100 });
        assert_eq!(
            drain(&mut m),
            vec![RequestHandoverOutput::SubmitLend { request: 100 }]
        );
        m.take(RequestHandoverInput::NoteLent {
            owner: 42,
            request: 100,
            key: k1,
        });
        m.take(RequestHandoverInput::LendAnswered {
            request: 100,
            owner: Some(42),
        });
        assert_eq!(
            drain(&mut m),
            vec![RequestHandoverOutput::TellLent {
                request: 100,
                owner: 42
            }]
        );
        m.take(RequestHandoverInput::TerminalArrived { request: 100 });
        assert_eq!(
            drain(&mut m),
            vec![RequestHandoverOutput::HoldTerminal { request: 100 }]
        );
        m.take(RequestHandoverInput::SwapOut {
            key: k1,
            reserved: true,
        });
        assert_eq!(
            drain(&mut m),
            vec![RequestHandoverOutput::SubmitSwapOut {
                request: 100,
                owner: 42
            }]
        );
        assert!(m.is_swapping_out(100));

        // EndSwitch during SwappingOut must NOT release the held terminal yet.
        m.take(RequestHandoverInput::EndSwitch);
        assert!(drain(&mut m).is_empty());

        // Once SwapOut completes, the held terminal releases and handover finishes.
        m.take(RequestHandoverInput::SwapAnswered {
            owner: 42,
            outcome: SwapOutcome::Done,
        });
        assert_eq!(
            drain(&mut m),
            vec![
                RequestHandoverOutput::ReleaseTerminal { request: 100 },
                RequestHandoverOutput::Finish {
                    request: 100,
                    outcome: RequestHandoverOutcome::Done
                }
            ]
        );

        // Subsequent Hand on the already-swapped lend completes immediately without SwapOut.
        m.take(RequestHandoverInput::Hand {
            key: k1,
            running: None,
        });
        assert_eq!(
            drain(&mut m),
            vec![RequestHandoverOutput::ImmediateDone { key: k1 }]
        );

        // Late SwapOut after EndSwitch while in Lent skips submitting SwapOut.
        let k2 = key(20);
        m.take(RequestHandoverInput::NoteLent {
            owner: 43,
            request: 200,
            key: k2,
        });
        m.take(RequestHandoverInput::Hand {
            key: k2,
            running: None,
        });
        assert_eq!(
            drain(&mut m),
            vec![RequestHandoverOutput::StartLentDriver {
                request: 200,
                owner: 43
            }]
        );
        m.take(RequestHandoverInput::EndSwitch);
        assert!(drain(&mut m).is_empty());
        m.take(RequestHandoverInput::SwapOut {
            key: k2,
            reserved: true,
        });
        assert_eq!(
            drain(&mut m),
            vec![RequestHandoverOutput::Finish {
                request: 200,
                outcome: RequestHandoverOutcome::Done
            }]
        );
    }

    #[test]
    fn precopy_gate_enforces_listing_following_and_abort_transitions() {
        let mut g = PrecopyGate::new();
        assert_eq!(g.phase(), PrecopyPhase::Idle);

        g.take(PrecopyInput::Start { demand_only: false });
        assert_eq!(g.phase(), PrecopyPhase::Listing { demand_only: false });
        assert_eq!(drain(&mut g), vec![PrecopyOutput::QueryOwners]);

        g.take(PrecopyInput::OwnersListed { has_missing: true });
        assert_eq!(g.phase(), PrecopyPhase::Following);
        assert_eq!(drain(&mut g), vec![PrecopyOutput::StartFollows]);

        g.take(PrecopyInput::CheckReady {
            any_waiting: true,
            all_started: false,
        });
        assert_eq!(g.phase(), PrecopyPhase::Following);
        assert!(drain(&mut g).is_empty());

        // Once every holder's follow has started while still waiting, request a confirming listing.
        g.take(PrecopyInput::CheckReady {
            any_waiting: true,
            all_started: true,
        });
        assert_eq!(g.phase(), PrecopyPhase::Confirming);
        assert_eq!(drain(&mut g), vec![PrecopyOutput::QueryConfirmOwners]);

        g.take(PrecopyInput::OwnersListed { has_missing: false });
        assert_eq!(g.phase(), PrecopyPhase::Confirmed);
        assert_eq!(
            drain(&mut g),
            vec![PrecopyOutput::ConfirmTargets { ok: true }]
        );

        g.take(PrecopyInput::CheckReady {
            any_waiting: false,
            all_started: true,
        });
        assert_eq!(g.phase(), PrecopyPhase::Idle);
        assert_eq!(
            drain(&mut g),
            vec![PrecopyOutput::ReplyRun {
                zero_missing: false
            }]
        );

        // Superseding Start aborts the active listing and records it as stale.
        g.take(PrecopyInput::Start { demand_only: true });
        let _ = drain(&mut g);
        g.take(PrecopyInput::Start { demand_only: false });
        assert!(g.has_stale_listings());
        assert_eq!(
            drain(&mut g),
            vec![
                PrecopyOutput::ReleaseWaitingHolders,
                PrecopyOutput::ReplyAborted { demand_only: true },
                PrecopyOutput::QueryOwners,
            ]
        );
        // The stale listing's completion is dropped without disturbing the active listing.
        g.take(PrecopyInput::OwnersListed { has_missing: false });
        assert!(!g.has_stale_listings());
        assert_eq!(g.phase(), PrecopyPhase::Listing { demand_only: false });
        assert!(drain(&mut g).is_empty());

        g.take(PrecopyInput::Abort);
        assert_eq!(g.phase(), PrecopyPhase::Idle);
        assert!(g.has_stale_listings());
        assert_eq!(
            drain(&mut g),
            vec![
                PrecopyOutput::ReleaseWaitingHolders,
                PrecopyOutput::ReplyAborted { demand_only: false },
            ]
        );
    }
}
