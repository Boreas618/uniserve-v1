//! Frames of the transitions of [`Serving`]: an input that changes what `Serving` and its
//! machines keep of one request (in one slot) keeps every other request's agreements and the
//! tables.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use super::links::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::requests::rec_tla_eq;

verus! {

/// `post` changed nothing of `pre` but what it keeps of request `id` in slot `slot`: every other
/// slot's entry and context request, every other request's id, record and scheduler entry, and
/// the rank set and liveness of `Requests`. `post` may hold more context slots, which are free
/// unless they are `slot`.
pub(crate) open spec fn spec_frame(pre: Serving, post: Serving, slot: int, id: RequestId) -> bool {
    &&& post.entries@.len() >= pre.entries@.len()
    &&& post.contexts.reqs@.len() >= pre.contexts.reqs@.len()
    &&& forall|s: int| 0 <= s < pre.entries@.len() && s != slot ==> #[trigger] post.entries@[s] == pre.entries@[s]
    &&& forall|s: int| pre.entries@.len() <= s < post.entries@.len() && s != slot ==> (#[trigger] post.entries@[s]) is None
    &&& forall|s: int| 0 <= s < pre.contexts.reqs@.len() && s != slot
        ==> #[trigger] post.contexts.reqs@[s] == pre.contexts.reqs@[s]
    &&& forall|s: int| pre.contexts.reqs@.len() <= s < post.contexts.reqs@.len() && s != slot
        ==> (#[trigger] post.contexts.reqs@[s]).state == RequestState::Free
    &&& forall|x: RequestId|
        #![trigger post.ids.map_view().dom().contains(x)]
        #![trigger pre.ids.map_view().dom().contains(x)]
        #![trigger post.requests.records_spec().dom().contains(x)]
        #![trigger pre.requests.records_spec().dom().contains(x)]
        #![trigger post.spec_scheduled(x)]
        x != id ==> {
        &&& post.ids.map_view().dom().contains(x) == pre.ids.map_view().dom().contains(x)
        &&& pre.ids.map_view().dom().contains(x) ==> post.ids.map_view()[x] == pre.ids.map_view()[x]
        &&& post.requests.records_spec().dom().contains(x) == pre.requests.records_spec().dom().contains(x)
        &&& pre.requests.records_spec().dom().contains(x)
            ==> rec_tla_eq(post.requests.records_spec()[x], pre.requests.records_spec()[x])
        &&& spec_counted(post.spec_scheduled(x), pre.spec_scheduled(x))
    }
    &&& post.requests.ranks_spec() == pre.requests.ranks_spec()
    &&& post.requests.engine_alive_spec() == pre.requests.engine_alive_spec()
}

pub(crate) proof fn lemma_frame_refl(a: Serving, slot: int, id: RequestId)
    ensures
        spec_frame(a, a, slot, id),
{
    assert forall|x: RequestId| x != id && a.requests.records_spec().dom().contains(x)
        implies rec_tla_eq(a.requests.records_spec()[x], a.requests.records_spec()[x]) by {
        let r = a.requests.records_spec()[x];
        assert forall|i: int| 0 <= i < r.steps@.len() implies crate::requests::step_tla_eq(r.steps@[i], r.steps@[i]) by {};
    };
}

/// `rec_tla_eq` is reflexive.
pub(crate) proof fn lemma_tla_eq_refl(a: crate::requests::RequestRecord)
    ensures
        rec_tla_eq(a, a),
{
    assert forall|i: int| 0 <= i < a.steps@.len() implies crate::requests::step_tla_eq(a.steps@[i], a.steps@[i]) by {};
}

/// `rec_tla_eq` is transitive.
pub(crate) proof fn lemma_tla_eq_trans(a: crate::requests::RequestRecord, b: crate::requests::RequestRecord, c: crate::requests::RequestRecord)
    requires
        rec_tla_eq(a, b),
        rec_tla_eq(b, c),
    ensures
        rec_tla_eq(a, c),
{
    assert forall|i: int| 0 <= i < a.steps@.len() implies crate::requests::step_tla_eq(a.steps@[i], c.steps@[i]) by {
        assert(crate::requests::step_tla_eq(a.steps@[i], b.steps@[i]));
        assert(crate::requests::step_tla_eq(b.steps@[i], c.steps@[i]));
    };
    assert forall|i: int| 0 <= i < a.origins@.len() implies (
        a.origins@[i].engine_gen == c.origins@[i].engine_gen
        && a.origins@[i].request == c.origins@[i].request
        && a.origins@[i].ranks.set_view() =~= c.origins@[i].ranks.set_view()
    ) by {};
}

pub(crate) proof fn lemma_frame_trans(a: Serving, b: Serving, c: Serving, slot: int, id: RequestId)
    requires
        spec_frame(a, b, slot, id),
        spec_frame(b, c, slot, id),
    ensures
        spec_frame(a, c, slot, id),
{
    assert forall|x: RequestId| x != id && a.requests.records_spec().dom().contains(x)
        implies rec_tla_eq(c.requests.records_spec()[x], a.requests.records_spec()[x]) by {
        lemma_tla_eq_trans(c.requests.records_spec()[x], b.requests.records_spec()[x], a.requests.records_spec()[x]);
    };
    assert forall|s: int| a.entries@.len() <= s < c.entries@.len() && s != slot implies (#[trigger] c.entries@[s]) is None by {
        if s < b.entries@.len() {
            assert(b.entries@[s] is None);
        }
    };
    assert forall|s: int| a.contexts.reqs@.len() <= s < c.contexts.reqs@.len() && s != slot
        implies (#[trigger] c.contexts.reqs@[s]).state == RequestState::Free by {
        if s < b.contexts.reqs@.len() {
            assert(b.contexts.reqs@[s].state == RequestState::Free);
        }
    };
}

/// A frame keeps the agreements of every slot but `slot`, and the tables' facts about every
/// other request.
pub(crate) proof fn lemma_frame_links(pre: Serving, post: Serving, slot: int, id: RequestId, l: Set<int>)
    requires
        spec_linked_except(pre, l, slot),
        spec_frame(pre, post, slot, id),
        pre.entries@[slot] is Some ==> pre.entries@[slot].unwrap().id == id,
        !pre.ids.map_view().dom().contains(id) || pre.ids.map_view()[id] == slot,
        post.entries@.len() <= post.contexts.reqs@.len(),
    ensures
        forall|s: int| 0 <= s < pre.entries@.len() && s != slot ==> #[trigger] post.spec_link(s, spec_lag(l, s)),
        forall|s: int| pre.entries@.len() <= s < post.entries@.len() && s != slot ==> #[trigger] post.spec_link(s, spec_lag(l, s)),
{
    assert forall|s: int| 0 <= s < pre.entries@.len() && s != slot implies #[trigger] post.spec_link(s, spec_lag(l, s)) by {
        assert(pre.spec_link(s, spec_lag(l, s)));
        if pre.entries@[s] is Some {
            let x = pre.entries@[s].unwrap().id;
            assert(pre.ids.map_view()[x] == s);
            assert(x != id);
            assert(pre.requests.records_spec().dom().contains(x));
        }
        lemma_link_frame(pre, post, s, spec_lag(l, s));
    };
    assert forall|s: int| pre.entries@.len() <= s < post.entries@.len() && s != slot implies #[trigger] post.spec_link(s, spec_lag(l, s)) by {
        assert(post.entries@[s] is None);
        if s < pre.contexts.reqs@.len() {
            assert(pre.contexts.reqs@[s].state == RequestState::Free);
            assert(post.contexts.reqs@[s] == pre.contexts.reqs@[s]);
        } else {
            assert(post.contexts.reqs@[s].state == RequestState::Free);
        }
    };
}

/// The tables hold after a frame in which request `id` stays held in `slot` (or stays unheld),
/// the slot's entry stays, and the scheduler holds `id` only if `Serving` does.
pub(crate) proof fn lemma_frame_tables(pre: Serving, post: Serving, slot: int, id: RequestId)
    requires
        pre.spec_tables(),
        spec_frame(pre, post, slot, id),
        post.entries@.len() == pre.entries@.len(),
        post.contexts.reqs@.len() == pre.contexts.reqs@.len(),
        0 <= slot < pre.entries@.len(),
        post.entries@[slot].is_some() == pre.entries@[slot].is_some(),
        pre.entries@[slot] is Some ==> post.entries@[slot].unwrap().id == pre.entries@[slot].unwrap().id,
        pre.entries@[slot] is Some ==> pre.entries@[slot].unwrap().id == id,
        post.ids.map_view().dom().contains(id) == pre.ids.map_view().dom().contains(id),
        pre.ids.map_view().dom().contains(id) ==> post.ids.map_view()[id] == pre.ids.map_view()[id],
        post.requests.records_spec().dom().contains(id) == pre.requests.records_spec().dom().contains(id),
        post.scheduler.spec_requests_map().dom().contains(id) ==> post.ids.map_view().dom().contains(id),
    ensures
        post.spec_tables(),
{
    assert forall|x: RequestId| #[trigger] post.ids.map_view().dom().contains(x) implies {
        let s = post.ids.map_view()[x];
        &&& 0 <= s < post.entries@.len()
        &&& post.entries@[s as int].is_some()
        &&& post.entries@[s as int].unwrap().id == x
    } by {
        let s = pre.ids.map_view()[x];
        assert(pre.entries@[s as int].is_some());
        if s != slot {
            assert(post.entries@[s as int] == pre.entries@[s as int]);
        }
    };
    assert forall|s: int| post.entries@.len() <= s < post.contexts.reqs@.len()
        implies (#[trigger] post.contexts.reqs@[s]).state == RequestState::Free by {
        assert(pre.contexts.reqs@[s].state == RequestState::Free);
    };
    assert(post.requests.records_spec().dom() =~= post.ids.map_view().dom()) by {
        assert forall|x: RequestId| post.requests.records_spec().dom().contains(x)
            == post.ids.map_view().dom().contains(x) by {
            assert(pre.requests.records_spec().dom().contains(x) == pre.ids.map_view().dom().contains(x));
        };
    };
    assert forall|x: RequestId| #[trigger] post.scheduler.spec_requests_map().dom().contains(x)
        implies post.ids.map_view().dom().contains(x) by {
        if x != id {
            assert(spec_counted(post.spec_scheduled(x), pre.spec_scheduled(x)));
            assert(pre.scheduler.spec_requests_map().dom().contains(x));
        }
    };
}

/// The agreements hold after an input that framed `slot`, kept the request `id` held there
/// (and its record), and left the slot's own agreements holding.
pub(crate) proof fn lemma_conclude(pre: Serving, post: Serving, slot: int, id: RequestId, l: Set<int>)
    requires
        spec_linked_except(pre, l, slot),
        spec_frame(pre, post, slot, id),
        0 <= slot < pre.entries@.len(),
        pre.entries@[slot] is Some,
        pre.entries@[slot].unwrap().id == id,
        pre.ids.map_view().dom().contains(id),
        pre.ids.map_view()[id] == slot,
        post.entries@.len() == pre.entries@.len(),
        post.contexts.reqs@.len() == pre.contexts.reqs@.len(),
        post.entries@[slot] is Some,
        post.entries@[slot].unwrap().id == id,
        post.ids.map_view().dom().contains(id),
        post.ids.map_view()[id] == slot,
        post.requests.records_spec().dom().contains(id),
        pre.requests.records_spec().dom().contains(id),
        post.spec_link(slot, spec_lag(l, slot)),
    ensures
        post.spec_linked(l),
        // The reservations agreement carries when the slot's reservation and copy between hosts
        // and the rows waiting to launch are unchanged.
        ({
            &&& post.pending == pre.pending
            &&& post.aside@ == pre.aside@
            &&& post.entries@[slot].unwrap().reserved == pre.entries@[slot].unwrap().reserved
            &&& post.entries@[slot].unwrap().handoff == pre.entries@[slot].unwrap().handoff
            &&& spec_answered(pre, Seq::empty())
        }) ==> spec_answered(post, Seq::empty()),
{
    lemma_frame_links(pre, post, slot, id, l);
    lemma_frame_tables(pre, post, slot, id);
    lemma_relinked(post, l, slot);
    if post.pending == pre.pending && post.aside@ == pre.aside@
        && post.entries@[slot].unwrap().reserved == pre.entries@[slot].unwrap().reserved
        && post.entries@[slot].unwrap().handoff == pre.entries@[slot].unwrap().handoff
        && spec_answered(pre, Seq::empty())
    {
        assert forall|x: RequestId| post.ids.map_view().dom().contains(x) == pre.ids.map_view().dom().contains(x) by {
            if x != id {
                assert(post.ids.map_view().dom().contains(x) == pre.ids.map_view().dom().contains(x));
            }
        };
        assert(post.ids.map_view() =~= pre.ids.map_view());
        assert(spec_same_answers(pre, post));
        lemma_same_answers(pre, post, Seq::empty());
    }
}

/// The agreements of every slot but `slot` carry across a frame of `slot` that keeps request
/// `id` held there.
pub(crate) proof fn lemma_except_frame(pre: Serving, post: Serving, l: Set<int>, slot: int, id: RequestId)
    requires
        spec_linked_except(pre, l, slot),
        spec_frame(pre, post, slot, id),
        0 <= slot < pre.entries@.len(),
        pre.entries@[slot] is Some,
        pre.entries@[slot].unwrap().id == id,
        pre.ids.map_view().dom().contains(id),
        pre.ids.map_view()[id] == slot,
        post.entries@.len() == pre.entries@.len(),
        post.contexts.reqs@.len() == pre.contexts.reqs@.len(),
        post.entries@[slot] is Some,
        post.entries@[slot].unwrap().id == id,
        post.ids.map_view().dom().contains(id),
        post.ids.map_view()[id] == slot,
        post.requests.records_spec().dom().contains(id),
        pre.requests.records_spec().dom().contains(id),
    ensures
        spec_linked_except(post, l, slot),
{
    lemma_frame_links(pre, post, slot, id, l);
    lemma_frame_tables(pre, post, slot, id);
}

/// A `Contexts` input that changed only request `slot` there frames the slot.
pub(crate) proof fn lemma_ctx_frame(pre: Serving, post: Serving, slot: int, id: RequestId)
    requires
        post.contexts.reqs@.len() == pre.contexts.reqs@.len(),
        forall|s: int| 0 <= s < pre.contexts.reqs@.len() && s != slot ==> #[trigger] post.contexts.reqs@[s] == pre.contexts.reqs@[s],
        post.requests.records_spec() == pre.requests.records_spec(),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.requests.engine_alive_spec() == pre.requests.engine_alive_spec(),
        post.scheduler.spec_requests_map() == pre.scheduler.spec_requests_map(),
        post.entries@ == pre.entries@,
        post.ids.map_view() == pre.ids.map_view(),
    ensures
        spec_frame(pre, post, slot, id),
{
    lemma_frame_refl(pre, slot, id);
    assert forall|x: RequestId| x != id implies post.spec_scheduled(x) == pre.spec_scheduled(x) by {};
}

/// A `Requests` input that changed only the record of `id` frames the slot.
pub(crate) proof fn lemma_req_frame(pre: Serving, post: Serving, slot: int, id: RequestId)
    requires
        crate::requests::other_records_unchanged(pre.requests, post.requests, id),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.requests.engine_alive_spec() == pre.requests.engine_alive_spec(),
        post.contexts.reqs@ == pre.contexts.reqs@,
        post.scheduler.spec_requests_map() == pre.scheduler.spec_requests_map(),
        post.entries@ == pre.entries@,
        post.ids.map_view() == pre.ids.map_view(),
    ensures
        spec_frame(pre, post, slot, id),
{
    assert forall|x: RequestId| x != id implies post.spec_scheduled(x) == pre.spec_scheduled(x) by {};
}

/// A scheduler input that changed only its entry of `id` frames the slot.
pub(crate) proof fn lemma_sched_frame(pre: Serving, post: Serving, slot: int, id: RequestId)
    requires
        forall|x: RequestId| x != id ==> spec_counted(#[trigger] post.spec_scheduled(x), pre.spec_scheduled(x)),
        post.requests.records_spec() == pre.requests.records_spec(),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.requests.engine_alive_spec() == pre.requests.engine_alive_spec(),
        post.contexts.reqs@ == pre.contexts.reqs@,
        post.entries@ == pre.entries@,
        post.ids.map_view() == pre.ids.map_view(),
    ensures
        spec_frame(pre, post, slot, id),
{
    lemma_frame_refl(pre, slot, id);
}

/// Changing nothing the agreements read frames any slot.
pub(crate) proof fn lemma_same_frame(pre: Serving, post: Serving, slot: int, id: RequestId)
    requires
        post.requests.records_spec() == pre.requests.records_spec(),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.requests.engine_alive_spec() == pre.requests.engine_alive_spec(),
        post.contexts.reqs@ == pre.contexts.reqs@,
        post.scheduler.spec_requests_map() == pre.scheduler.spec_requests_map(),
        post.ids.map_view() == pre.ids.map_view(),
        post.entries@.len() == pre.entries@.len(),
        forall|s: int| 0 <= s < pre.entries@.len() && s != slot ==> #[trigger] post.entries@[s] == pre.entries@[s],
    ensures
        spec_frame(pre, post, slot, id),
{
    lemma_frame_refl(pre, slot, id);
    assert forall|x: RequestId| x != id implies post.spec_scheduled(x) == pre.spec_scheduled(x) by {};
}

} // verus!
