//! The agreements between the three machines of [`Serving`], stated per request, and the
//! lemmas that carry them across an input that changes one request.
//!
//! For every request `Serving` holds in a `Contexts` slot (`spec_link`):
//!
//! - **L1** (one FIFO of steps): the request's steps in `Requests` and in `Contexts` have equal
//!   lengths and bounds, `Contexts` holding one more while the request has a reservation of the
//!   pending answer; every step `Requests` holds is placed, has not run and has nothing of it
//!   committed; the scheduler counts as many steps in flight, and as many rows of the request
//!   are launched.
//! - **L2**: `Requests`' computed positions are the positions `Contexts` committed.
//! - **L3**: `Contexts`' record is `Requests`' prompt followed by its generated tokens.
//! - **Ended everywhere**: a request whose record ended has ended in `Contexts` too, and the
//!   scheduler no longer holds it.
//! - **Preempted everywhere**: a request that waits in `Contexts` (it was preempted) holds no
//!   position and no step there, its record is unmounted with no step and reaches no position
//!   (L2 at `0`), its record is still `Contexts`' (L3), no row of it runs, it has no reservation,
//!   and the scheduler does not hold it.
//!
//! A slot no request holds is free in `Contexts`, and `Serving`'s table of request ids, the
//! records `Requests` holds and the requests the scheduler holds name the same requests.
//!
//! While a batch's end is applied the scheduler has already counted its rows out: the slots of
//! the rows not yet applied are `lagged` by one step (`spec_linked`).

use vstd::prelude::*;

use super::*;
#[cfg(verus_keep_ghost)]
use crate::contexts::Request as CtxRequest;
#[cfg(verus_keep_ghost)]
use crate::requests::{RequestRecord, rec_tla_eq};

verus! {

/// The agreements of a running request: L1 to L3 between its `Requests` record `r`, its
/// `Contexts` request `c` and what `Serving` keeps of it `e`, with the scheduler holding
/// `scheduled` (`(pending, group, in_flight, idle)`, if it holds the request), `lag` steps it
/// already counted out.
pub(crate) open spec fn spec_runs(
    r: RequestRecord,
    c: CtxRequest,
    e: Entry,
    scheduled: Option<(u32, Option<GroupId>, u32, u32)>,
    lag: int,
) -> bool {
    &&& r.state == RecordState::Running
    &&& r.mounted
    &&& c.state == RequestState::Running
    // L2
    &&& r.rec_pos == c.n
    // L3
    &&& c.rec@ == r.prompt@ + r.generated@
    // L1
    &&& c.steps@.len() == r.steps@.len() + if e.reserved { 1int } else { 0int }
    &&& forall|i: int| 0 <= i < r.steps@.len() ==> {
        &&& (#[trigger] r.steps@[i]).bound == c.steps@[i].bound
        &&& c.steps@[i].placed
        &&& !c.steps@[i].forwarded
        &&& r.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
        &&& !r.steps@[i].context_committed
        &&& r.steps@[i].committed == 0
    }
    &&& e.reserved ==> !c.steps@.last().forwarded
    &&& e.rows as int == r.steps@.len()
    &&& match scheduled {
        Some(s) => s.2 as int == r.steps@.len() - lag,
        None => r.steps@.len() - lag == 0,
    }
}

/// The agreements of a preempted request: it waits in `Contexts` with no position and no step,
/// its record is unmounted with no step and reaches no position, its record is `Contexts`'
/// (L3), no row of it runs, it has no reservation, and the scheduler does not hold it.
pub(crate) open spec fn spec_waits(
    r: RequestRecord,
    c: CtxRequest,
    e: Entry,
    scheduled: Option<(u32, Option<GroupId>, u32, u32)>,
) -> bool {
    &&& r.state == RecordState::Running
    &&& !r.mounted
    &&& r.steps@.len() == 0
    &&& c.state == RequestState::Waiting
    &&& c.steps@.len() == 0
    // L2
    &&& r.rec_pos == c.n
    &&& c.n == 0
    // L3
    &&& c.rec@ == r.prompt@ + r.generated@
    &&& !e.reserved
    &&& e.rows == 0
    &&& scheduled.is_none()
}

/// The agreements of a request whose record has not ended: those of a preempted request while
/// it waits in `Contexts`, those of a running request otherwise.
pub(crate) open spec fn spec_live(
    r: RequestRecord,
    c: CtxRequest,
    e: Entry,
    scheduled: Option<(u32, Option<GroupId>, u32, u32)>,
    lag: int,
) -> bool {
    if c.state == RequestState::Waiting {
        // The scheduler holds no step of it to count out.
        spec_waits(r, c, e, scheduled) && lag == 0
    } else {
        spec_runs(r, c, e, scheduled, lag)
    }
}

/// The agreements of a request whose record ended: it ended in `Contexts`, and the scheduler
/// no longer holds it.
pub(crate) open spec fn spec_ended(
    r: RequestRecord,
    c: CtxRequest,
    scheduled: Option<(u32, Option<GroupId>, u32, u32)>,
) -> bool {
    &&& r.state == RecordState::Done
    &&& c.state == RequestState::Done
    &&& scheduled.is_none()
}

/// `rec_tla_eq` keeps what the agreements read of a record.
pub(crate) proof fn lemma_runs_tla_eq(
    a: RequestRecord,
    b: RequestRecord,
    c: CtxRequest,
    e: Entry,
    scheduled: Option<(u32, Option<GroupId>, u32, u32)>,
    lag: int,
)
    requires
        rec_tla_eq(a, b),
    ensures
        spec_runs(a, c, e, scheduled, lag) == spec_runs(b, c, e, scheduled, lag),
        spec_waits(a, c, e, scheduled) == spec_waits(b, c, e, scheduled),
        spec_live(a, c, e, scheduled, lag) == spec_live(b, c, e, scheduled, lag),
        spec_ended(a, c, scheduled) == spec_ended(b, c, scheduled),
{
    if spec_runs(a, c, e, scheduled, lag) {
        assert forall|i: int| 0 <= i < b.steps@.len() implies {
            &&& (#[trigger] b.steps@[i]).bound == c.steps@[i].bound
            &&& c.steps@[i].placed
            &&& !c.steps@[i].forwarded
            &&& b.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
            &&& !b.steps@[i].context_committed
            &&& b.steps@[i].committed == 0
        } by {
            assert(crate::requests::step_tla_eq(a.steps@[i], b.steps@[i]));
        };
    }
    if spec_runs(b, c, e, scheduled, lag) {
        assert forall|i: int| 0 <= i < a.steps@.len() implies {
            &&& (#[trigger] a.steps@[i]).bound == c.steps@[i].bound
            &&& c.steps@[i].placed
            &&& !c.steps@[i].forwarded
            &&& a.steps@[i].ranks_done.set_view() =~= Set::<u32>::empty()
            &&& !a.steps@[i].context_committed
            &&& a.steps@[i].committed == 0
        } by {
            assert(crate::requests::step_tla_eq(a.steps@[i], b.steps@[i]));
        };
    }
}

/// The scheduler's entries `a` and `b` agree on what the agreements read: whether the scheduler
/// holds the request, and how many steps of it are in flight.
pub(crate) open spec fn spec_counted(
    a: Option<(u32, Option<GroupId>, u32, u32)>,
    b: Option<(u32, Option<GroupId>, u32, u32)>,
) -> bool {
    &&& a.is_some() == b.is_some()
    &&& a.is_some() ==> a.unwrap().2 == b.unwrap().2
}

/// The steps the scheduler counted out of slot `s` while the end of a batch is applied.
pub(crate) open spec fn spec_lag(lagged: Set<int>, s: int) -> int {
    if lagged.contains(s) { 1 } else { 0 }
}

impl Serving {
    /// The scheduler's entry of `id`, if it holds the request.
    pub(crate) open spec fn spec_scheduled(&self, id: RequestId) -> Option<(u32, Option<GroupId>, u32, u32)> {
        if self.scheduler.spec_requests_map().dom().contains(id) {
            Some(self.scheduler.spec_requests_map()[id])
        } else {
            None
        }
    }

    /// The agreements for slot `s`, the scheduler having counted out `lag` steps of its request.
    pub(crate) open spec fn spec_link(&self, s: int, lag: int) -> bool {
        let c = self.contexts.reqs@[s];
        match self.entries@[s] {
            None => c.state == RequestState::Free,
            Some(e) => {
                let records = self.requests.records_spec();
                &&& self.ids.map_view().dom().contains(e.id)
                &&& self.ids.map_view()[e.id] == s
                &&& records.dom().contains(e.id)
                &&& match e.ended {
                    Some(_) => !e.reserved && spec_ended(records[e.id], c, self.spec_scheduled(e.id)),
                    None => spec_live(records[e.id], c, e, self.spec_scheduled(e.id), lag),
                }
            },
        }
    }

    /// What holds of the tables of `Serving` and the machines beside the per-slot agreements.
    pub(crate) open spec fn spec_tables(&self) -> bool {
        &&& self.entries@.len() <= self.contexts.reqs@.len()
        &&& forall|s: int| self.entries@.len() <= s < self.contexts.reqs@.len()
            ==> (#[trigger] self.contexts.reqs@[s]).state == RequestState::Free
        &&& forall|id: RequestId| #[trigger] self.ids.map_view().dom().contains(id) ==> {
            let s = self.ids.map_view()[id];
            &&& 0 <= s < self.entries@.len()
            &&& self.entries@[s as int].is_some()
            &&& self.entries@[s as int].unwrap().id == id
        }
        &&& self.requests.records_spec().dom() =~= self.ids.map_view().dom()
        &&& forall|id: RequestId| #[trigger] self.scheduler.spec_requests_map().dom().contains(id)
            ==> self.ids.map_view().dom().contains(id)
        &&& self.requests.ranks_spec() =~= Set::<u32>::empty().insert(0)
    }

    /// The agreements for every slot, the slots of `lagged` counted out one step by the
    /// scheduler.
    pub(crate) open spec fn spec_linked(&self, lagged: Set<int>) -> bool {
        &&& self.spec_tables()
        &&& forall|s: int| 0 <= s < self.entries@.len()
            ==> #[trigger] self.spec_link(s, spec_lag(lagged, s))
    }

    /// The machine's invariant: every machine's own, every agreement between them, and the
    /// reservations agreement ([`spec_answered`], kept opaque so transitions that leave
    /// `pending`/`aside`/reservations untouched pass at zero SMT cost via [`lemma_same_answers`]).
    pub open(crate) spec fn spec_inv(&self) -> bool {
        &&& self.wf()
        &&& self.spec_linked(Set::empty())
        &&& spec_answered(*self, Seq::empty())
    }
}

/// The rows waiting to launch: the open answer's, then those set aside ([`Input::Defer`]), then
/// `held`, the rows an input holds in hand while it reserves or launches them.
pub(crate) open spec fn spec_rows(s: Serving, held: Seq<Planned>) -> Seq<Planned> {
    let open = match s.pending {
        Some(p) => p.1@,
        None => Seq::<Planned>::empty(),
    };
    open + s.aside@.map_values(|a: (Work, Planned, u32)| a.1) + held
}

/// Every open-answer row is named by its batches (`pending.0` mentions every row of `pending.1`).
pub(crate) open spec fn spec_pending_wf(pending: Option<(Vec<Batch>, Vec<Planned>)>) -> bool {
    match pending {
        Some(p) => forall|i: int| 0 <= i < p.1@.len()
            ==> crate::scheduler::spec_batches_mention(p.0@, (#[trigger] p.1@[i]).row.request),
        None => true,
    }
}

/// Every deferred row's `Work` and `Planned` name the same request.
pub(crate) open spec fn spec_aside_wf(aside: Seq<(Work, Planned, u32)>) -> bool {
    forall|i: int| 0 <= i < aside.len()
        ==> (#[trigger] aside[i]).0.request == aside[i].1.row.request
}

/// The reservations agreement (opaque): a request holds a reservation of a step of its own
/// exactly when one row waiting to launch is its, in the open answer or set aside (or held in
/// hand, `held`), never in both; every such row names a request `Serving` holds at that row's
/// slot; and `pending`/`aside` stay internally consistent. An importing request's reservation is
/// the step another host computed ([`Handoff::Import`]), which no row holds.
#[verifier::opaque]
pub(crate) open spec fn spec_answered(s: Serving, held: Seq<Planned>) -> bool {
    let rows = spec_rows(s, held);
    &&& forall|i: int, j: int| 0 <= i < j < rows.len()
        ==> (#[trigger] rows[i]).row.request != (#[trigger] rows[j]).row.request
    &&& forall|i: int| 0 <= i < rows.len() ==> spec_row_reserved(s, #[trigger] rows[i])
    &&& forall|k: int| 0 <= k < s.entries@.len() && spec_own_reservation(#[trigger] s.entries@[k])
        ==> exists|i: int| 0 <= i < rows.len() && (#[trigger] rows[i]).row.request == s.entries@[k].unwrap().id
    &&& spec_pending_wf(s.pending)
    &&& spec_aside_wf(s.aside@)
}

/// `Serving` holds `p`'s request at `p`'s slot, and its entry holds a reservation of its own.
pub(crate) open spec fn spec_row_reserved(s: Serving, p: Planned) -> bool {
    let id = p.row.request;
    let slot = p.row.slot as int;
    &&& s.ids.map_view().dom().contains(id)
    &&& s.ids.map_view()[id] == slot
    &&& 0 <= slot < s.entries@.len()
    &&& spec_own_reservation(s.entries@[slot])
    &&& s.entries@[slot].unwrap().id == id
}

/// The entry holds a reservation of a step of its own: not the step of another host it imports.
pub(crate) open spec fn spec_own_reservation(entry: Option<Entry>) -> bool {
    &&& entry is Some
    &&& entry.unwrap().reserved
    &&& entry.unwrap().handoff != Some(Handoff::Import)
}

/// `after` is `before` with every row of `request` removed, preserving distinctness when `before`
/// had distinct requests.
pub(crate) open spec fn spec_removed_req(
    before: Seq<Planned>,
    after: Seq<Planned>,
    request: RequestId,
) -> bool {
    &&& forall|i: int| 0 <= i < after.len() ==> {
        &&& (#[trigger] after[i]).row.request != request
        &&& before.contains(after[i])
    }
    &&& forall|i: int| 0 <= i < before.len() && (#[trigger] before[i]).row.request != request
        ==> after.contains(before[i])
    &&& (forall|i: int, j: int| 0 <= i < j < before.len()
            ==> (#[trigger] before[i]).row.request != (#[trigger] before[j]).row.request)
        ==> (forall|i: int, j: int| 0 <= i < j < after.len()
            ==> (#[trigger] after[i]).row.request != (#[trigger] after[j]).row.request)
}

/// The agreements hold for every slot but `slot`, whose own may not hold.
pub(crate) open spec fn spec_linked_except(s0: Serving, l: Set<int>, slot: int) -> bool {
    &&& s0.spec_tables()
    &&& forall|s: int| 0 <= s < s0.entries@.len() && s != slot
        ==> #[trigger] s0.spec_link(s, spec_lag(l, s))
}

/// The agreements for every slot but `slot`, and the slot's own, are all of them.
pub(crate) proof fn lemma_relinked(s0: Serving, l: Set<int>, slot: int)
    requires
        spec_linked_except(s0, l, slot),
        0 <= slot < s0.entries@.len() ==> s0.spec_link(slot, spec_lag(l, slot)),
    ensures
        s0.spec_linked(l),
{
    assert forall|s: int| 0 <= s < s0.entries@.len() implies #[trigger] s0.spec_link(s, spec_lag(l, s)) by {
        if s != slot {
            assert(spec_linked_except(s0, l, slot));
        }
    };
}

/// The agreements, all but `slot`'s, from all of them.
pub(crate) proof fn lemma_except(s0: Serving, l: Set<int>, slot: int)
    requires
        s0.spec_linked(l),
    ensures
        spec_linked_except(s0, l, slot),
{
}

/// The agreements of a slot hold after an input that changed nothing `spec_link` reads of it.
pub(crate) proof fn lemma_link_frame(pre: Serving, post: Serving, s: int, lag: int)
    requires
        pre.spec_link(s, lag),
        0 <= s < pre.entries@.len(),
        s < pre.contexts.reqs@.len(),
        s < post.entries@.len(),
        s < post.contexts.reqs@.len(),
        post.entries@[s] == pre.entries@[s],
        post.contexts.reqs@[s] == pre.contexts.reqs@[s],
        pre.entries@[s] is Some ==> {
            let id = pre.entries@[s].unwrap().id;
            &&& post.ids.map_view().dom().contains(id)
            &&& post.ids.map_view()[id] == pre.ids.map_view()[id]
            &&& post.requests.records_spec().dom().contains(id)
            &&& rec_tla_eq(post.requests.records_spec()[id], pre.requests.records_spec()[id])
            &&& spec_counted(post.spec_scheduled(id), pre.spec_scheduled(id))
        },
    ensures
        post.spec_link(s, lag),
{
    match pre.entries@[s] {
        None => {},
        Some(e) => {
            let id = e.id;
            lemma_runs_tla_eq(
                post.requests.records_spec()[id],
                pre.requests.records_spec()[id],
                pre.contexts.reqs@[s],
                e,
                pre.spec_scheduled(id),
                lag,
            );
        },
    }
}

/// A step sequence none of whose steps ran has run none (`Contexts.tla` `LastRan`).
pub(crate) proof fn lemma_none_ran(steps: Seq<crate::contexts::Step>)
    requires
        forall|i: int| 0 <= i < steps.len() ==> !(#[trigger] steps[i]).forwarded,
    ensures
        crate::contexts::spec_ran_count(steps) == 0,
    decreases steps.len(),
{
    if steps.len() > 0 {
        assert(!steps.last().forwarded);
        lemma_none_ran(steps.drop_last());
    }
}

/// Steps all placed but the last count as many placed as precede the last.
pub(crate) proof fn lemma_placed_but_last(steps: Seq<crate::contexts::Step>)
    requires
        steps.len() > 0,
        forall|i: int| 0 <= i < steps.len() - 1 ==> (#[trigger] steps[i]).placed,
        !steps.last().placed,
    ensures
        crate::contexts::spec_placed_count(steps) == steps.len() - 1,
{
    let rest = steps.drop_last();
    assert(crate::contexts::spec_placed_count(steps) == crate::contexts::spec_placed_count(rest));
    if rest.len() > 0 {
        assert(rest.last() == steps[rest.len() - 1]);
        assert(rest.last().placed);
        assert(crate::contexts::spec_placed_count(rest) == rest.len());
    }
}

/// Steps all placed count all.
pub(crate) proof fn lemma_all_placed(steps: Seq<crate::contexts::Step>)
    requires
        steps.len() > 0,
        steps.last().placed,
    ensures
        crate::contexts::spec_placed_count(steps) == steps.len(),
{
}

/// What the reservations agreement reads of `post` is what it reads of `pre`: the same rows wait
/// to launch, the same requests are held in the same slots, and each slot's entry has the same
/// request and own-reservation status (`spec_own_reservation`).
pub(crate) open spec fn spec_same_answers(pre: Serving, post: Serving) -> bool {
    &&& post.pending == pre.pending
    &&& post.aside@ == pre.aside@
    &&& post.ids.map_view() == pre.ids.map_view()
    &&& post.entries@.len() == pre.entries@.len()
    &&& forall|s: int| 0 <= s < pre.entries@.len() ==> {
        &&& (#[trigger] post.entries@[s]).is_some() == pre.entries@[s].is_some()
        &&& pre.entries@[s].is_some() ==> {
            &&& post.entries@[s].unwrap().id == pre.entries@[s].unwrap().id
            &&& spec_own_reservation(post.entries@[s]) == spec_own_reservation(pre.entries@[s])
        }
    }
}

/// The reservations agreement holds after an input that changed nothing it reads.
pub(crate) proof fn lemma_same_answers(pre: Serving, post: Serving, held: Seq<Planned>)
    requires
        spec_answered(pre, held),
        spec_same_answers(pre, post),
    ensures
        spec_answered(post, held),
{
    reveal(spec_answered);
    assert(spec_rows(post, held) =~= spec_rows(pre, held));
    let rows = spec_rows(post, held);
    assert forall|i: int| 0 <= i < rows.len() implies spec_row_reserved(post, #[trigger] rows[i]) by {
        assert(spec_row_reserved(pre, rows[i]));
        let s = rows[i].row.slot as int;
        assert(pre.entries@[s] is Some);
    };
    assert forall|k: int| 0 <= k < post.entries@.len() && spec_own_reservation(#[trigger] post.entries@[k])
        implies exists|i: int| 0 <= i < rows.len() && (#[trigger] rows[i]).row.request == post.entries@[k].unwrap().id by {
        assert(spec_own_reservation(pre.entries@[k]));
    };
}

/// Extracts `spec_pending_wf` and `spec_aside_wf` from opaque `spec_answered`.
pub(crate) proof fn lemma_answered_wf(s: Serving, held: Seq<Planned>)
    requires
        spec_answered(s, held),
    ensures
        spec_pending_wf(s.pending),
        spec_aside_wf(s.aside@),
{
    reveal(spec_answered);
}

/// Extracts pairwise distinctness of `spec_rows(s, held)` requests from opaque `spec_answered`.
pub(crate) proof fn lemma_answered_distinct(s: Serving, held: Seq<Planned>)
    requires
        spec_answered(s, held),
    ensures
        forall|i: int, j: int| 0 <= i < j < spec_rows(s, held).len()
            ==> (#[trigger] spec_rows(s, held)[i]).row.request
                != (#[trigger] spec_rows(s, held)[j]).row.request,
{
    reveal(spec_answered);
}

/// Repacking `pending`/`aside`/`held` with identical `spec_rows` sequence keeps `spec_answered`.
pub(crate) proof fn lemma_answered_same_rows(
    pre: Serving,
    post: Serving,
    held_pre: Seq<Planned>,
    held_post: Seq<Planned>,
)
    requires
        spec_answered(pre, held_pre),
        post.ids.map_view() == pre.ids.map_view(),
        post.entries@ == pre.entries@,
        spec_pending_wf(post.pending),
        spec_aside_wf(post.aside@),
        spec_rows(post, held_post) =~= spec_rows(pre, held_pre),
    ensures
        spec_answered(post, held_post),
{
    reveal(spec_answered);
}

/// Extracts `spec_row_reserved` for the head of `held` from opaque `spec_answered`.
pub(crate) proof fn lemma_answered_head_facts(s: Serving, p: Planned, tail: Seq<Planned>)
    requires
        spec_answered(s, seq![p] + tail),
    ensures
        spec_row_reserved(s, p),
{
    reveal(spec_answered);
    let rows = spec_rows(s, seq![p] + tail);
    let open = match s.pending {
        Some(pending) => pending.1@,
        None => Seq::<Planned>::empty(),
    };
    let aside_rows = s.aside@.map_values(|a: (Work, Planned, u32)| a.1);
    let idx = (open.len() + aside_rows.len()) as int;
    assert(rows[idx] == p);
}

/// Adding a new unreserved entry at `slot` for an absent `id` keeps `spec_answered`.
pub(crate) proof fn lemma_answered_add_entry(pre: Serving, post: Serving, slot: int, id: RequestId)
    requires
        spec_answered(pre, Seq::empty()),
        post.pending == pre.pending,
        post.aside@ == pre.aside@,
        !pre.ids.map_view().dom().contains(id),
        0 <= slot,
        slot < pre.entries@.len() ==> pre.entries@[slot] is None,
        post.entries@.len() == if slot < pre.entries@.len() { pre.entries@.len() as int } else { slot + 1 },
        forall|s: int| 0 <= s < pre.entries@.len() && s != slot ==> #[trigger] post.entries@[s] == pre.entries@[s],
        forall|s: int| pre.entries@.len() <= s < post.entries@.len() && s != slot ==> (#[trigger] post.entries@[s]) is None,
        !spec_own_reservation(post.entries@[slot]),
        post.ids.map_view() == pre.ids.map_view().insert(id, slot as usize),
    ensures
        spec_answered(post, Seq::empty()),
{
    reveal(spec_answered);
    assert(spec_rows(post, Seq::empty()) =~= spec_rows(pre, Seq::empty()));
    let rows = spec_rows(post, Seq::empty());
    assert forall|i: int| 0 <= i < rows.len() implies spec_row_reserved(post, #[trigger] rows[i]) by {
        assert(spec_row_reserved(pre, rows[i]));
        let r = rows[i].row.request;
        let s = rows[i].row.slot as int;
        assert(r != id);
        assert(pre.entries@[s] is Some);
        assert(s != slot);
        assert(post.ids.map_view()[r] == pre.ids.map_view()[r]);
        assert(post.entries@[s] == pre.entries@[s]);
    };
    assert forall|k: int| 0 <= k < post.entries@.len() && spec_own_reservation(#[trigger] post.entries@[k])
        implies exists|i: int| 0 <= i < rows.len() && (#[trigger] rows[i]).row.request == post.entries@[k].unwrap().id by {
        assert(k != slot);
        assert(k < pre.entries@.len());
        assert(spec_own_reservation(pre.entries@[k]));
    };
}

/// Every occupied entry slot is mapped back to that slot by `ids`.
pub(crate) open spec fn spec_entries_indexed(s: Serving) -> bool {
    forall|k: int| 0 <= k < s.entries@.len() && (#[trigger] s.entries@[k]) is Some ==> {
        let id = s.entries@[k].unwrap().id;
        &&& s.ids.map_view().dom().contains(id)
        &&& s.ids.map_view()[id] == k
    }
}

/// Removing an unreserved entry at `slot` (`id`) keeps `spec_answered`.
pub(crate) proof fn lemma_answered_remove_entry(pre: Serving, post: Serving, slot: int, id: RequestId)
    requires
        spec_entries_indexed(pre),
        spec_answered(pre, Seq::empty()),
        post.pending == pre.pending,
        post.aside@ == pre.aside@,
        0 <= slot < pre.entries@.len(),
        pre.entries@[slot] is Some,
        pre.entries@[slot].unwrap().id == id,
        !spec_own_reservation(pre.entries@[slot]),
        post.entries@ == pre.entries@.update(slot, None),
        post.ids.map_view() == pre.ids.map_view().remove(id),
    ensures
        spec_answered(post, Seq::empty()),
{
    reveal(spec_answered);
    assert(spec_rows(post, Seq::empty()) =~= spec_rows(pre, Seq::empty()));
    let rows = spec_rows(post, Seq::empty());
    assert forall|i: int| 0 <= i < rows.len() implies spec_row_reserved(post, #[trigger] rows[i]) by {
        assert(spec_row_reserved(pre, rows[i]));
        let r = rows[i].row.request;
        let s = rows[i].row.slot as int;
        assert(s != slot);
        assert(pre.entries@[s] is Some);
        assert(pre.entries@[s].unwrap().id == r);
        assert(r != id) by {
            if r == id {
                assert(pre.ids.map_view()[id] == slot);
                assert(pre.ids.map_view()[r] == s);
            }
        };
        assert(post.ids.map_view().dom().contains(r));
        assert(post.ids.map_view()[r] == s);
        assert(post.entries@[s] == pre.entries@[s]);
    };
    assert forall|k: int| 0 <= k < post.entries@.len() && spec_own_reservation(#[trigger] post.entries@[k])
        implies exists|i: int| 0 <= i < rows.len() && (#[trigger] rows[i]).row.request == post.entries@[k].unwrap().id by {
        assert(k != slot);
        assert(spec_own_reservation(pre.entries@[k]));
    };
}

/// Repacking `pending`/`aside`/`held` without changing `ids` or `entries`, keeping distinct
/// requests, the exact same set of rows, and `pending`/`aside` well-formedness, keeps
/// `spec_answered`.
pub(crate) proof fn lemma_answered_repack(
    pre: Serving,
    post: Serving,
    held_pre: Seq<Planned>,
    held_post: Seq<Planned>,
)
    requires
        spec_answered(pre, held_pre),
        post.ids.map_view() == pre.ids.map_view(),
        post.entries@ == pre.entries@,
        spec_pending_wf(post.pending),
        spec_aside_wf(post.aside@),
        ({
            let r0 = spec_rows(pre, held_pre);
            let r1 = spec_rows(post, held_post);
            &&& forall|i: int, j: int| 0 <= i < j < r1.len()
                ==> (#[trigger] r1[i]).row.request != (#[trigger] r1[j]).row.request
            &&& forall|i: int| 0 <= i < r1.len() ==> r0.contains(#[trigger] r1[i])
            &&& forall|i: int| 0 <= i < r0.len() ==> r1.contains(#[trigger] r0[i])
        }),
    ensures
        spec_answered(post, held_post),
{
    reveal(spec_answered);
    let r0 = spec_rows(pre, held_pre);
    let r1 = spec_rows(post, held_post);
    assert forall|i: int| 0 <= i < r1.len() implies spec_row_reserved(post, #[trigger] r1[i]) by {
        assert(r0.contains(r1[i]));
        let j = choose|j: int| 0 <= j < r0.len() && r0[j] == r1[i];
        assert(spec_row_reserved(pre, r0[j]));
    };
    assert forall|k: int| 0 <= k < post.entries@.len() && spec_own_reservation(#[trigger] post.entries@[k])
        implies exists|i: int| 0 <= i < r1.len() && (#[trigger] r1[i]).row.request == post.entries@[k].unwrap().id by {
        assert(spec_own_reservation(pre.entries@[k]));
        let j = choose|j: int| 0 <= j < r0.len() && (#[trigger] r0[j]).row.request == pre.entries@[k].unwrap().id;
        assert(r1.contains(r0[j]));
        let i = choose|i: int| 0 <= i < r1.len() && r1[i] == r0[j];
        assert(r1[i].row.request == post.entries@[k].unwrap().id);
    };
}

/// Moving rows between `pending` (prefix) and `held` (suffix) with the same `aside`, `ids`, and
/// `entries` keeps `spec_answered` (`A + P <-> P + A`).
pub(crate) proof fn lemma_answered_swap_open_held(
    pre: Serving,
    post: Serving,
    held_pre: Seq<Planned>,
    held_post: Seq<Planned>,
)
    requires
        spec_answered(pre, held_pre),
        post.ids.map_view() == pre.ids.map_view(),
        post.entries@ == pre.entries@,
        post.aside@ == pre.aside@,
        spec_pending_wf(post.pending),
        (pre.pending is None && post.pending is Some && held_post == Seq::<Planned>::empty()
            && post.pending.unwrap().1@ == held_pre)
        || (pre.pending is Some && post.pending is None && held_pre == Seq::<Planned>::empty()
            && held_post == pre.pending.unwrap().1@),
    ensures
        spec_answered(post, held_post),
{
    reveal(spec_answered);
    let r0 = spec_rows(pre, held_pre);
    let r1 = spec_rows(post, held_post);
    let a = pre.aside@.map_values(|x: (Work, Planned, u32)| x.1);
    let p = if pre.pending is None { held_pre } else { held_post };
    assert(post.aside@.map_values(|x: (Work, Planned, u32)| x.1) =~= a);
    if pre.pending is None {
        assert(r0 =~= a + p);
        assert(r1 =~= p + a);
    } else {
        assert(r0 =~= p + a);
        assert(r1 =~= a + p);
    }
    assert forall|i: int, j: int| 0 <= i < j < r1.len()
        implies (#[trigger] r1[i]).row.request != (#[trigger] r1[j]).row.request by {
        if pre.pending is None {
            let mi = if i < p.len() { a.len() + i } else { i - p.len() };
            let mj = if j < p.len() { a.len() + j } else { j - p.len() };
            assert(r1[i] == r0[mi] && r1[j] == r0[mj] && mi != mj);
            if mi < mj {
                assert(r0[mi].row.request != r0[mj].row.request);
            } else {
                assert(r0[mj].row.request != r0[mi].row.request);
            }
        } else {
            let mi = if i < a.len() { p.len() + i } else { i - a.len() };
            let mj = if j < a.len() { p.len() + j } else { j - a.len() };
            assert(r1[i] == r0[mi] && r1[j] == r0[mj] && mi != mj);
            if mi < mj {
                assert(r0[mi].row.request != r0[mj].row.request);
            } else {
                assert(r0[mj].row.request != r0[mi].row.request);
            }
        }
    };
    assert forall|i: int| 0 <= i < r1.len() implies r0.contains(#[trigger] r1[i]) by {
        if pre.pending is None {
            let mi = if i < p.len() { a.len() + i } else { i - p.len() };
            assert(r0[mi] == r1[i]);
        } else {
            let mi = if i < a.len() { p.len() + i } else { i - a.len() };
            assert(r0[mi] == r1[i]);
        }
    };
    assert forall|i: int| 0 <= i < r0.len() implies r1.contains(#[trigger] r0[i]) by {
        if pre.pending is None {
            let mi = if i < a.len() { p.len() + i } else { i - a.len() };
            assert(r1[mi] == r0[i]);
        } else {
            let mi = if i < p.len() { a.len() + i } else { i - p.len() };
            assert(r1[mi] == r0[i]);
        }
    };
    lemma_answered_repack(pre, post, held_pre, held_post);
}

/// Reserving one unreserved slot `p.row.slot` (`p.row.request`) and appending `p` to `held`
/// keeps `spec_answered`.
pub(crate) proof fn lemma_answered_push_held(
    pre: Serving,
    post: Serving,
    held: Seq<Planned>,
    p: Planned,
)
    requires
        spec_answered(pre, held),
        post.pending == pre.pending,
        post.aside@ == pre.aside@,
        post.ids.map_view() == pre.ids.map_view(),
        post.entries@.len() == pre.entries@.len(),
        ({
            let slot = p.row.slot as int;
            let id = p.row.request;
            &&& 0 <= slot < pre.entries@.len()
            &&& pre.ids.map_view().dom().contains(id)
            &&& pre.ids.map_view()[id] == slot
            &&& !spec_own_reservation(pre.entries@[slot])
            &&& spec_own_reservation(post.entries@[slot])
            &&& post.entries@[slot].unwrap().id == id
            &&& forall|s: int| 0 <= s < pre.entries@.len() && s != slot
                ==> #[trigger] post.entries@[s] == pre.entries@[s]
        }),
    ensures
        spec_answered(post, held.push(p)),
{
    reveal(spec_answered);
    let slot = p.row.slot as int;
    let id = p.row.request;
    let r0 = spec_rows(pre, held);
    let r1 = spec_rows(post, held.push(p));
    assert(r1 =~= r0.push(p));
    assert forall|i: int| 0 <= i < r0.len() implies (#[trigger] r0[i]).row.request != id by {
        assert(spec_row_reserved(pre, r0[i]));
        if r0[i].row.request == id {
            assert(r0[i].row.slot == slot);
            assert(spec_own_reservation(pre.entries@[slot]));
        }
    };
    assert forall|i: int, j: int| 0 <= i < j < r1.len()
        implies (#[trigger] r1[i]).row.request != (#[trigger] r1[j]).row.request by {
        if j == r0.len() {
            assert(r1[i] == r0[i]);
            assert(r1[j] == p);
        } else {
            assert(r1[i] == r0[i] && r1[j] == r0[j]);
        }
    };
    assert forall|i: int| 0 <= i < r1.len() implies spec_row_reserved(post, #[trigger] r1[i]) by {
        if i < r0.len() {
            assert(r1[i] == r0[i]);
            assert(spec_row_reserved(pre, r0[i]));
            assert(r0[i].row.slot as int != slot);
            assert(post.entries@[r0[i].row.slot as int] == pre.entries@[r0[i].row.slot as int]);
        } else {
            assert(r1[i] == p);
        }
    };
    assert forall|k: int| 0 <= k < post.entries@.len() && spec_own_reservation(#[trigger] post.entries@[k])
        implies exists|i: int| 0 <= i < r1.len() && (#[trigger] r1[i]).row.request == post.entries@[k].unwrap().id by {
        if k == slot {
            assert(r1[r0.len() as int] == p);
        } else {
            assert(spec_own_reservation(pre.entries@[k]));
            let i = choose|i: int| 0 <= i < r0.len() && (#[trigger] r0[i]).row.request == pre.entries@[k].unwrap().id;
            assert(r1[i] == r0[i]);
        }
    };
}

/// Clearing the own reservation of the head `p` of `held = seq![p] + tail` and popping `p` from
/// `held` keeps `spec_answered`.
pub(crate) proof fn lemma_answered_pop_held_front(
    pre: Serving,
    post: Serving,
    p: Planned,
    tail: Seq<Planned>,
)
    requires
        spec_entries_indexed(pre),
        spec_answered(pre, seq![p] + tail),
        post.pending == pre.pending,
        post.aside@ == pre.aside@,
        post.ids.map_view() == pre.ids.map_view(),
        post.entries@.len() == pre.entries@.len(),
        ({
            let slot = p.row.slot as int;
            &&& 0 <= slot < pre.entries@.len()
            &&& !spec_own_reservation(post.entries@[slot])
            &&& forall|s: int| 0 <= s < pre.entries@.len() && s != slot
                ==> #[trigger] post.entries@[s] == pre.entries@[s]
        }),
    ensures
        spec_answered(post, tail),
{
    reveal(spec_answered);
    let slot = p.row.slot as int;
    let id = p.row.request;
    let open = match pre.pending {
        Some(pending) => pending.1@,
        None => Seq::<Planned>::empty(),
    };
    let aside_rows = pre.aside@.map_values(|a: (Work, Planned, u32)| a.1);
    let prefix = open + aside_rows;
    let r0 = spec_rows(pre, seq![p] + tail);
    let r1 = spec_rows(post, tail);
    assert(r0 =~= prefix + seq![p] + tail);
    assert(r1 =~= prefix + tail);
    let pidx = prefix.len() as int;
    assert(r0[pidx] == p);
    assert(spec_row_reserved(pre, p));
    assert forall|i: int, j: int| 0 <= i < j < r1.len()
        implies (#[trigger] r1[i]).row.request != (#[trigger] r1[j]).row.request by {
        let mi = if i < pidx { i } else { i + 1 };
        let mj = if j < pidx { j } else { j + 1 };
        assert(r1[i] == r0[mi] && r1[j] == r0[mj] && mi < mj);
    };
    assert forall|i: int| 0 <= i < r1.len() implies spec_row_reserved(post, #[trigger] r1[i]) by {
        let mi = if i < pidx { i } else { i + 1 };
        assert(r1[i] == r0[mi]);
        assert(spec_row_reserved(pre, r0[mi]));
        assert(mi != pidx);
        if mi < pidx {
            assert(r0[mi].row.request != r0[pidx].row.request);
        } else {
            assert(r0[pidx].row.request != r0[mi].row.request);
        }
        assert(r0[mi].row.slot as int != slot) by {
            if r0[mi].row.slot as int == slot {
                assert(pre.entries@[slot].unwrap().id == r0[mi].row.request);
                assert(pre.entries@[slot].unwrap().id == id);
            }
        };
        assert(post.entries@[r0[mi].row.slot as int] == pre.entries@[r0[mi].row.slot as int]);
    };
    assert forall|k: int| 0 <= k < post.entries@.len() && spec_own_reservation(#[trigger] post.entries@[k])
        implies exists|i: int| 0 <= i < r1.len() && (#[trigger] r1[i]).row.request == post.entries@[k].unwrap().id by {
        assert(k != slot);
        assert(spec_own_reservation(pre.entries@[k]));
        let mi = choose|mi: int| 0 <= mi < r0.len() && (#[trigger] r0[mi]).row.request == pre.entries@[k].unwrap().id;
        assert(mi != pidx) by {
            if mi == pidx {
                assert(pre.entries@[k] is Some);
                assert(pre.entries@[k].unwrap().id == id);
                assert(pre.ids.map_view()[id] == k);
                assert(pre.ids.map_view()[id] == slot);
            }
        };
        let i = if mi < pidx { mi } else { mi - 1 };
        assert(r1[i] == r0[mi]);
    };
}

/// Clearing the own reservation of `slot` (`id`) and removing all rows of `id` from
/// `pending`/`aside` keeps `spec_answered`.
pub(crate) proof fn lemma_answered_drop_one(pre: Serving, post: Serving, slot: int, id: RequestId)
    requires
        spec_entries_indexed(pre),
        spec_answered(pre, Seq::empty()),
        post.ids.map_view() == pre.ids.map_view(),
        post.entries@.len() == pre.entries@.len(),
        0 <= slot < pre.entries@.len(),
        pre.entries@[slot] is Some,
        pre.entries@[slot].unwrap().id == id,
        pre.ids.map_view().dom().contains(id),
        pre.ids.map_view()[id] == slot,
        !spec_own_reservation(post.entries@[slot]),
        forall|s: int| 0 <= s < pre.entries@.len() && s != slot
            ==> #[trigger] post.entries@[s] == pre.entries@[s],
        spec_removed_req(spec_rows(pre, Seq::empty()), spec_rows(post, Seq::empty()), id),
        spec_pending_wf(post.pending),
        spec_aside_wf(post.aside@),
    ensures
        spec_answered(post, Seq::empty()),
{
    reveal(spec_answered);
    let r0 = spec_rows(pre, Seq::empty());
    let r1 = spec_rows(post, Seq::empty());
    assert forall|i: int| 0 <= i < r1.len() implies spec_row_reserved(post, #[trigger] r1[i]) by {
        assert(r0.contains(r1[i]));
        let j = choose|j: int| 0 <= j < r0.len() && r0[j] == r1[i];
        assert(spec_row_reserved(pre, r0[j]));
        assert(r1[i].row.request != id);
        assert(r1[i].row.slot as int != slot) by {
            if r1[i].row.slot as int == slot {
                assert(pre.entries@[slot].unwrap().id == r1[i].row.request);
            }
        };
        assert(post.entries@[r1[i].row.slot as int] == pre.entries@[r1[i].row.slot as int]);
    };
    assert forall|k: int| 0 <= k < post.entries@.len() && spec_own_reservation(#[trigger] post.entries@[k])
        implies exists|i: int| 0 <= i < r1.len() && (#[trigger] r1[i]).row.request == post.entries@[k].unwrap().id by {
        assert(k != slot);
        assert(spec_own_reservation(pre.entries@[k]));
        let j = choose|j: int| 0 <= j < r0.len() && (#[trigger] r0[j]).row.request == pre.entries@[k].unwrap().id;
        assert(r0[j].row.request != id) by {
            if r0[j].row.request == id {
                assert(pre.entries@[k] is Some);
                assert(pre.entries@[k].unwrap().id == id);
                assert(pre.ids.map_view()[id] == k);
                assert(pre.ids.map_view()[id] == slot);
            }
        };
        assert(r1.contains(r0[j]));
        let i = choose|i: int| 0 <= i < r1.len() && r1[i] == r0[j];
        assert(r1[i].row.request == post.entries@[k].unwrap().id);
    };
}


} // verus!
