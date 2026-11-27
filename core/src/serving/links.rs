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
                    Some(_) => spec_ended(records[e.id], c, self.spec_scheduled(e.id)),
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
        &&& self.requests.engine_alive_spec()
    }

    /// The agreements for every slot, the slots of `lagged` counted out one step by the
    /// scheduler.
    pub(crate) open spec fn spec_linked(&self, lagged: Set<int>) -> bool {
        &&& self.spec_tables()
        &&& forall|s: int| 0 <= s < self.entries@.len()
            ==> #[trigger] self.spec_link(s, spec_lag(lagged, s))
    }

    /// The machine's invariant: every machine's own, and every agreement between them. The
    /// reservations agreement ([`spec_answered`]) is stated beside it and checked by
    /// [`Serving::check`]; its proof over every input is still to come.
    pub open(crate) spec fn spec_inv(&self) -> bool {
        &&& self.wf()
        &&& self.spec_linked(Set::empty())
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

/// The reservations agreement: a request holds a reservation of a step of its own exactly when
/// one row waiting to launch is its, in the open answer or set aside (or held in hand, `held`),
/// never in both; every such row names a request `Serving` holds. An importing request's
/// reservation is the step another host computed ([`Handoff::Import`]), which no row holds.
pub(crate) open spec fn spec_answered(s: Serving, held: Seq<Planned>) -> bool {
    let rows = spec_rows(s, held);
    &&& forall|i: int, j: int| 0 <= i < j < rows.len()
        ==> (#[trigger] rows[i]).row.request != (#[trigger] rows[j]).row.request
    &&& forall|i: int| 0 <= i < rows.len() ==> spec_row_reserved(s, (#[trigger] rows[i]).row.request)
    &&& forall|k: int| 0 <= k < s.entries@.len() && spec_own_reservation(#[trigger] s.entries@[k])
        ==> exists|i: int| 0 <= i < rows.len() && (#[trigger] rows[i]).row.request == s.entries@[k].unwrap().id
}

/// `Serving` holds `id`, and its entry holds a reservation.
pub(crate) open spec fn spec_row_reserved(s: Serving, id: RequestId) -> bool {
    &&& s.ids.map_view().dom().contains(id)
    &&& 0 <= s.ids.map_view()[id] < s.entries@.len()
    &&& s.entries@[s.ids.map_view()[id] as int] is Some
    &&& s.entries@[s.ids.map_view()[id] as int].unwrap().reserved
}

/// The entry holds a reservation of a step of its own: not the step of another host it imports.
pub(crate) open spec fn spec_own_reservation(entry: Option<Entry>) -> bool {
    &&& entry is Some
    &&& entry.unwrap().reserved
    &&& entry.unwrap().handoff != Some(Handoff::Import)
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

/// An input that changed only what `Serving` keeps of request `id` (in slot `s`, or of a
/// request it does not hold, `s` then naming the slot it is given), keeps the agreements of
/// every other slot.
pub(crate) proof fn lemma_others_frame(pre: Serving, post: Serving, s: int, id: RequestId, lagged: Set<int>)
    requires
        pre.spec_linked(lagged),
        post.entries@.len() >= pre.entries@.len(),
        post.contexts.reqs@.len() >= pre.contexts.reqs@.len(),
        !pre.ids.map_view().dom().contains(id) || pre.ids.map_view()[id] == s,
        forall|s2: int| 0 <= s2 < pre.entries@.len() && s2 != s ==> {
            &&& #[trigger] post.entries@[s2] == pre.entries@[s2]
            &&& post.contexts.reqs@[s2] == pre.contexts.reqs@[s2]
        },
        forall|x: RequestId| x != id && #[trigger] pre.ids.map_view().dom().contains(x) ==> {
            &&& post.ids.map_view().dom().contains(x)
            &&& post.ids.map_view()[x] == pre.ids.map_view()[x]
            &&& post.requests.records_spec().dom().contains(x)
            &&& rec_tla_eq(post.requests.records_spec()[x], pre.requests.records_spec()[x])
            &&& spec_counted(post.spec_scheduled(x), pre.spec_scheduled(x))
        },
    ensures
        forall|s2: int| 0 <= s2 < pre.entries@.len() && s2 != s
            ==> #[trigger] post.spec_link(s2, spec_lag(lagged, s2)),
{
    assert forall|s2: int| 0 <= s2 < pre.entries@.len() && s2 != s
        implies #[trigger] post.spec_link(s2, spec_lag(lagged, s2))
    by {
        let lag = spec_lag(lagged, s2);
        assert(pre.spec_link(s2, lag));
        assert(post.entries@[s2] == pre.entries@[s2]);
        if pre.entries@[s2] is Some {
            let x = pre.entries@[s2].unwrap().id;
            assert(pre.ids.map_view().dom().contains(x));
            assert(pre.ids.map_view()[x] == s2);
            assert(x != id);
        }
        lemma_link_frame(pre, post, s2, lag);
    };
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
/// request, reservation and copy between hosts.
pub(crate) open spec fn spec_same_answers(pre: Serving, post: Serving) -> bool {
    &&& post.pending == pre.pending
    &&& post.aside@ == pre.aside@
    &&& post.ids.map_view() == pre.ids.map_view()
    &&& post.entries@.len() == pre.entries@.len()
    &&& forall|s: int| 0 <= s < pre.entries@.len() ==> {
        &&& (#[trigger] post.entries@[s]).is_some() == pre.entries@[s].is_some()
        &&& pre.entries@[s].is_some() ==> {
            &&& post.entries@[s].unwrap().id == pre.entries@[s].unwrap().id
            &&& post.entries@[s].unwrap().reserved == pre.entries@[s].unwrap().reserved
            &&& post.entries@[s].unwrap().handoff == pre.entries@[s].unwrap().handoff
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
    assert(spec_rows(post, held) =~= spec_rows(pre, held));
    let rows = spec_rows(post, held);
    assert forall|i: int| 0 <= i < rows.len() implies spec_row_reserved(post, (#[trigger] rows[i]).row.request) by {
        assert(spec_row_reserved(pre, rows[i].row.request));
        let s = pre.ids.map_view()[rows[i].row.request];
        assert(pre.entries@[s as int] is Some);
    };
    assert forall|k: int| 0 <= k < post.entries@.len() && spec_own_reservation(#[trigger] post.entries@[k])
        implies exists|i: int| 0 <= i < rows.len() && (#[trigger] rows[i]).row.request == post.entries@[k].unwrap().id by {
        assert(spec_own_reservation(pre.entries@[k]));
    };
}


} // verus!
