//! Refinement of [`Registry`] and [`Binding`] to the permission ledger model
//! ([`crate::ledger::model`]).
//!
//! Each registered `(interface, path)` mount point is a [`ResourceKind::MountPoint`] resource drawn
//! from the single [`MOUNTS`] quota (1 unit per active mount point). Its stack of implementations
//! is the mount point's current [`Value::Named`] content together with its `covered` entries at
//! depths `0 .. depth`, and each active call on that mount point is a [`Lifetime::Call`] loan holding
//! a unit share (`Frac(1, Named(impl))`) of that mount point.
//!
//! Every mutating operation of [`Registry`] (`register`, `unregister`, `enter_call`, `end_call`)
//! and every transition of [`Binding`] (`new`, `prepare`, `switch`, `rollback`, `commit`) is
//! proved to refine a sequence of ledger-accepted steps ([`reachable`]). In particular,
//! `Binding::commit` refines the three-step `Unmount -> Unmount -> Mount` trace while remaining a
//! constant-time field swap at runtime.

use super::*;
use crate::ledger::QuotaId;
#[cfg(verus_keep_ghost)]
use crate::ledger::algebra::*;
#[cfg(verus_keep_ghost)]
use crate::ledger::model::View;
#[cfg(verus_keep_ghost)]
use crate::ledger::model::{self, *};
#[cfg(verus_keep_ghost)]
use crate::ledger::theorems;
#[cfg(verus_keep_ghost)]
use vstd::prelude::View as _;
#[cfg(verus_keep_ghost)]
use vstd::resource::algebra::ResourceAlgebra;

verus! {

/// The single quota every mount point of a [`Registry`] or [`Binding`] is drawn from.
pub const MOUNTS: QuotaId = 0;

/// The single mount-point resource identity of a [`Binding`].
pub const BINDING_POINT: ResourceId = 0;

/// Abstract permission state of one mount point: its non-empty implementation stack (bottom to
/// top), the generations of active calls currently borrowing a share of it, and whether a call
/// has already faulted while siblings remain active.
pub ghost struct MountSlot {
    pub impls: Seq<u64>,
    pub calls: Seq<Generation>,
    pub faulty: bool,
}

// ===========================================================================
// Layer 1: MountSlot map -> ledger::model::View
// ===========================================================================

/// Combined share currently lent out of a mount slot.
pub open spec fn slot_lent(slot: MountSlot) -> Carrier<Value> {
    if slot.calls.len() == 0 {
        Carrier::Unit
    } else {
        Carrier::Frac(slot.calls.len() as u64, Value::Named(slot.impls.last()))
    }
}

/// Authoritative ledger record of one active mount slot.
pub open spec fn slot_record(slot: MountSlot) -> ResourceEntry {
    ResourceEntry {
        kind: ResourceKind::MountPoint,
        quota: MOUNTS,
        amount: 1,
        content: Carrier::Frac(WHOLE, Value::Named(slot.impls.last())),
        lent: slot_lent(slot),
        assignment: None,
        deciding: None,
        depth: (slot.impls.len() - 1) as u64,
        faulty: slot.faulty,
    }
}

/// Representation invariant on a map of active mount slots and next call generation.
pub open spec fn mounts_inv(slots: Map<ResourceId, MountSlot>, next: Generation) -> bool {
    &&& slots.dom().len() <= u64::MAX
    &&& forall|p: ResourceId| #[trigger] slots.contains_key(p) ==> {
        let s = slots[p];
        &&& s.impls.len() > 0
        &&& s.impls.len() <= u64::MAX
        &&& s.calls.len() <= u64::MAX
        &&& s.calls.no_duplicates()
        &&& (s.faulty ==> s.calls.len() > 0)
        &&& forall|k: int| 0 <= k < s.calls.len() ==> (#[trigger] s.calls[k]) < next
    }
    &&& forall|p1: ResourceId, p2: ResourceId, k1: int, k2: int|
        #[trigger] slots.contains_key(p1) && #[trigger] slots.contains_key(p2)
        && p1 != p2
        && 0 <= k1 < slots[p1].calls.len()
        && 0 <= k2 < slots[p2].calls.len()
        ==> (#[trigger] slots[p1].calls[k1]) != (#[trigger] slots[p2].calls[k2])
}

/// The mount point whose active calls include generation `g`.
pub open spec fn call_owner(slots: Map<ResourceId, MountSlot>, g: Generation) -> ResourceId {
    choose|p: ResourceId| slots.contains_key(p) && slots[p].calls.contains(g)
}

/// The covered entries for a single mount point `p` with implementation stack `impls`.
pub open spec fn slot_covered(p: ResourceId, impls: Seq<u64>) -> Map<(ResourceId, u64), u64> {
    if impls.len() <= 1 {
        Map::empty()
    } else {
        Map::new(
            Set::<u64>::range(0, (impls.len() - 1) as u64).map_by(
                |d: u64| (p, d),
                |k: (ResourceId, u64)| k.1,
            ),
            |k: (ResourceId, u64)| impls[k.1 as int],
        )
    }
}

/// Combined `covered` map across every mount point in `slots`.
pub open spec fn covered_of_slots(slots: Map<ResourceId, MountSlot>) -> Map<(ResourceId, u64), u64>
    decreases slots.len(),
{
    if slots.len() == 0 {
        Map::empty()
    } else {
        let p = slots.dom().choose();
        covered_of_slots(slots.remove(p)).union_prefer_right(slot_covered(p, slots[p].impls))
    }
}

/// The ledger [`View`] of a map of active mount slots.
pub open spec fn abstraction_of(slots: Map<ResourceId, MountSlot>, next: Generation) -> View {
    let loans_dom = Set::<Generation>::range(0, next).filter(
        |g: Generation| exists|p: ResourceId| slots.contains_key(p) && slots[p].calls.contains(g),
    );
    let frags_dom = loans_dom.map_by(
        |g: Generation| (g, call_owner(slots, g)),
        |k: (Generation, ResourceId)| k.0,
    );
    View {
        resources: Map::new(slots.dom(), |p: ResourceId| slot_record(slots[p])),
        fragments: Map::new(
            frags_dom,
            |k: (Generation, ResourceId)| Permission {
                resource: k.1,
                access: PermissionMode::Share,
                element: Carrier::Frac(1, Value::Named(slots[k.1].impls.last())),
                term: Lifetime::Call,
                holder: Holder::Core,
                generation: k.0,
            },
        ),
        loans: Map::new(
            loans_dom,
            |g: Generation| {
                let p = call_owner(slots, g);
                LeaseView {
                    holder: Holder::Core,
                    term: Lifetime::Call,
                    resources: seq![p],
                    mount: Some(p),
                }
            },
        ),
        quotas: Map::empty().insert(
            MOUNTS,
            Quota {
                limit: u64::MAX,
                drawn: slots.dom().len() as u64,
            },
        ),
        covered: covered_of_slots(slots),
        next,
    }
}

/// Characterizes [`covered_of_slots`] for any map of mount slots whose stacks have length `<= u64::MAX`.
proof fn lemma_covered_of_slots(slots: Map<ResourceId, MountSlot>)
    requires
        forall|p: ResourceId| #[trigger] slots.contains_key(p) ==> slots[p].impls.len() <= u64::MAX,
    ensures
        forall|k: (ResourceId, u64)| #[trigger] covered_of_slots(slots).contains_key(k)
            <==> (slots.contains_key(k.0) && (k.1 as int) < slots[k.0].impls.len() - 1),
        forall|k: (ResourceId, u64)| #[trigger] covered_of_slots(slots).contains_key(k)
            ==> covered_of_slots(slots)[k] == slots[k.0].impls[k.1 as int],
    decreases slots.len(),
{
    broadcast use vstd::set_lib::range_set_properties;
    broadcast use Set::lemma_map_by_contains;
    if slots.len() > 0 {
        let p = slots.dom().choose();
        let rest = slots.remove(p);
        assert forall|q: ResourceId| #[trigger] rest.contains_key(q) implies rest[q].impls.len() <= u64::MAX by {
            assert(slots.contains_key(q));
            assert(rest[q] == slots[q]);
        }
        lemma_covered_of_slots(rest);
        let sc = slot_covered(p, slots[p].impls);
        assert forall|k: (ResourceId, u64)| #[trigger] sc.contains_key(k)
            <==> (k.0 == p && (k.1 as int) < slots[p].impls.len() - 1)
        by {
            if slots[p].impls.len() > 1 {
                let r = Set::<u64>::range(0, (slots[p].impls.len() - 1) as u64);
                assert(r.contains(k.1) <==> (k.1 as int) < slots[p].impls.len() - 1);
            }
        }
        assert forall|k: (ResourceId, u64)| #[trigger] covered_of_slots(slots).contains_key(k)
            <==> (slots.contains_key(k.0) && (k.1 as int) < slots[k.0].impls.len() - 1)
        by {
            if k.0 == p {
                assert(!rest.contains_key(k.0));
                assert(!covered_of_slots(rest).contains_key(k));
                assert(covered_of_slots(slots).contains_key(k) <==> sc.contains_key(k));
            } else {
                assert(!sc.contains_key(k));
                assert(rest.contains_key(k.0) <==> slots.contains_key(k.0));
                if slots.contains_key(k.0) {
                    assert(rest[k.0] == slots[k.0]);
                }
                assert(covered_of_slots(slots).contains_key(k) <==> covered_of_slots(rest).contains_key(k));
            }
        }
        assert forall|k: (ResourceId, u64)| #[trigger] covered_of_slots(slots).contains_key(k)
            implies covered_of_slots(slots)[k] == slots[k.0].impls[k.1 as int]
        by {
            if k.0 == p {
                assert(sc.contains_key(k));
                assert(sc[k] == slots[p].impls[k.1 as int]);
            } else {
                assert(!sc.contains_key(k));
                assert(covered_of_slots(rest).contains_key(k));
                assert(rest[k.0] == slots[k.0]);
            }
        }
    }
}

/// Characterizes all four maps of [`abstraction_of`] under [`mounts_inv`].
proof fn lemma_abstraction_of_facts(slots: Map<ResourceId, MountSlot>, next: Generation)
    requires
        mounts_inv(slots, next),
    ensures
        ({
            let m = abstraction_of(slots, next);
            &&& forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k)
                <==> (slots.contains_key(k.1) && slots[k.1].calls.contains(k.0))
            &&& forall|g: Generation| #[trigger] m.loans.contains_key(g)
                <==> exists|p: ResourceId| slots.contains_key(p) && slots[p].calls.contains(g)
            &&& forall|k: (ResourceId, u64)| #[trigger] m.covered.contains_key(k)
                <==> (slots.contains_key(k.0) && (k.1 as int) < slots[k.0].impls.len() - 1)
            &&& forall|k: (ResourceId, u64)| #[trigger] m.covered.contains_key(k)
                ==> m.covered[k] == slots[k.0].impls[k.1 as int]
        }),
{
    broadcast use vstd::set_lib::range_set_properties;
    broadcast use Set::lemma_map_by_contains;
    lemma_covered_of_slots(slots);
    let m = abstraction_of(slots, next);
    let loans_dom = Set::<Generation>::range(0, next).filter(
        |g: Generation| exists|p: ResourceId| slots.contains_key(p) && slots[p].calls.contains(g),
    );
    assert forall|g: Generation| #[trigger] m.loans.contains_key(g)
        <==> exists|p: ResourceId| slots.contains_key(p) && slots[p].calls.contains(g)
    by {
        if exists|p: ResourceId| slots.contains_key(p) && slots[p].calls.contains(g) {
            let p = choose|p: ResourceId| slots.contains_key(p) && slots[p].calls.contains(g);
            let i = choose|i: int| 0 <= i < slots[p].calls.len() && slots[p].calls[i] == g;
            assert(slots[p].calls[i] < next);
            assert(loans_dom.contains(g));
        }
    }
    assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k)
        <==> (slots.contains_key(k.1) && slots[k.1].calls.contains(k.0))
    by {
        if slots.contains_key(k.1) && slots[k.1].calls.contains(k.0) {
            assert(m.loans.contains_key(k.0));
            lemma_call_owner(slots, next, k.1, k.0);
        }
        if m.fragments.contains_key(k) {
            assert(loans_dom.contains(k.0));
            let p = call_owner(slots, k.0);
            assert(k == (k.0, p));
            assert(slots.contains_key(p) && slots[p].calls.contains(k.0));
        }
    }
}

/// Under [`mounts_inv`], each active call generation belongs to a unique mount point.
proof fn lemma_call_owner(slots: Map<ResourceId, MountSlot>, next: Generation, p: ResourceId, g: Generation)
    requires
        mounts_inv(slots, next),
        slots.contains_key(p),
        slots[p].calls.contains(g),
    ensures
        call_owner(slots, g) == p,
{
    let o = call_owner(slots, g);
    assert(slots.contains_key(o) && slots[o].calls.contains(g));
    if o != p {
        let k1 = choose|k: int| 0 <= k < slots[p].calls.len() && slots[p].calls[k] == g;
        let k2 = choose|k: int| 0 <= k < slots[o].calls.len() && slots[o].calls[k] == g;
        assert(slots[p].calls[k1] == slots[o].calls[k2]);
    }
}

/// Constructive map of unit-share elements for every call in `calls` on mount point `p`.
spec fn call_parts(p: ResourceId, imp: u64, calls: Seq<Generation>) -> Map<(Generation, ResourceId), Carrier<Value>>
    decreases calls.len(),
{
    if calls.len() == 0 {
        Map::empty()
    } else {
        call_parts(p, imp, calls.drop_last()).insert(
            (calls.last(), p),
            Carrier::Frac(1, Value::Named(imp)),
        )
    }
}

proof fn lemma_call_parts_dom(p: ResourceId, imp: u64, calls: Seq<Generation>)
    ensures
        forall|k: (Generation, ResourceId)|
            #[trigger] call_parts(p, imp, calls).contains_key(k)
                <==> (k.1 == p && calls.contains(k.0)),
        forall|k: (Generation, ResourceId)|
            #[trigger] call_parts(p, imp, calls).contains_key(k)
                ==> call_parts(p, imp, calls)[k] == Carrier::Frac(1, Value::Named(imp)),
    decreases calls.len(),
{
    if calls.len() > 0 {
        let pre = calls.drop_last();
        let g = calls.last();
        lemma_call_parts_dom(p, imp, pre);
        assert forall|k: (Generation, ResourceId)|
            #[trigger] call_parts(p, imp, calls).contains_key(k)
                <==> (k.1 == p && calls.contains(k.0))
        by {
            if k.1 == p && calls.contains(k.0) {
                let idx = choose|i: int| 0 <= i < calls.len() && calls[i] == k.0;
                if idx == calls.len() - 1 {
                    assert(k == (g, p));
                } else {
                    assert(pre[idx] == k.0);
                    assert(pre.contains(k.0));
                }
            }
            if call_parts(p, imp, calls).contains_key(k) {
                if k == (g, p) {
                    assert(calls[calls.len() - 1] == g);
                } else {
                    assert(pre.contains(k.0));
                    let idx = choose|i: int| 0 <= i < pre.len() && pre[i] == k.0;
                    assert(calls[idx] == k.0);
                }
            }
        }
    }
}

proof fn lemma_call_parts_sum(p: ResourceId, imp: u64, calls: Seq<Generation>)
    requires
        calls.no_duplicates(),
        calls.len() <= u64::MAX,
    ensures
        big_op(call_parts(p, imp, calls)) == if calls.len() == 0 {
            Carrier::<Value>::Unit
        } else {
            Carrier::Frac(calls.len() as u64, Value::Named(imp))
        },
    decreases calls.len(),
{
    if calls.len() == 0 {
        lemma_combine_empty::<(Generation, ResourceId), Carrier<Value>>();
    } else {
        let pre = calls.drop_last();
        let g = calls.last();
        assert(pre.no_duplicates()) by {
            assert forall|i: int, j: int|
                0 <= i < pre.len() && 0 <= j < pre.len() && i != j
                implies pre[i] != pre[j]
            by {
                assert(pre[i] == calls[i]);
                assert(pre[j] == calls[j]);
            }
        }
        lemma_call_parts_dom(p, imp, pre);
        assert(!call_parts(p, imp, pre).contains_key((g, p))) by {
            if pre.contains(g) {
                let i = choose|i: int| 0 <= i < pre.len() && pre[i] == g;
                assert(calls[i] == calls[calls.len() - 1]);
            }
        }
        lemma_call_parts_sum(p, imp, pre);
        lemma_combine_insert(
            call_parts(p, imp, pre),
            (g, p),
            Carrier::Frac(1, Value::Named(imp)),
        );
    }
}

/// Combining `n` unit draws over any finite set of `ResourceId`s yields `drawn_element(n)`.
proof fn lemma_unit_draws_sum(dom: Set<ResourceId>)
    requires
        dom.len() <= u64::MAX,
    ensures
        big_op(Map::new(dom, |_r: ResourceId| Carrier::<()>::Frac(1, ())))
            == drawn_element(dom.len() as u64),
    decreases dom.len(),
{
    let m = Map::new(dom, |_r: ResourceId| Carrier::<()>::Frac(1, ()));
    if dom.len() == 0 {
        assert(m =~= Map::<ResourceId, Carrier<()>>::empty());
        lemma_combine_empty::<ResourceId, Carrier<()>>();
    } else {
        let r = dom.choose();
        let rest = dom.remove(r);
        assert(rest.len() == dom.len() - 1);
        lemma_unit_draws_sum(rest);
        let m_rest = Map::new(rest, |_x: ResourceId| Carrier::<()>::Frac(1, ()));
        assert(!m_rest.contains_key(r));
        assert(m =~= m_rest.insert(r, Carrier::<()>::Frac(1, ())));
        lemma_combine_insert(m_rest, r, Carrier::<()>::Frac(1, ()));
    }
}

/// [`mounts_inv`] implies the ledger invariant [`inv`] of [`abstraction_of`].
pub proof fn lemma_abstraction_of_inv(slots: Map<ResourceId, MountSlot>, next: Generation)
    requires
        mounts_inv(slots, next),
    ensures
        inv(abstraction_of(slots, next)),
{
    lemma_abstraction_of_facts(slots, next);
    let m = abstraction_of(slots, next);
    assert forall|p: ResourceId| #[trigger] m.resources.contains_key(p) implies record_valid(m, p) by {
        let s = slots[p];
        let parts = content_parts(m.fragments, p);
        let cp = call_parts(p, s.impls.last(), s.calls);
        lemma_call_parts_dom(p, s.impls.last(), s.calls);
        assert forall|k: (Generation, ResourceId)|
            parts.contains_key(k) <==> #[trigger] cp.contains_key(k)
        by {
            if parts.contains_key(k) {
                assert(m.fragments.contains_key(k));
                assert(m.fragments[k].resource == k.1);
                assert(k.1 == p);
                assert(s.calls.contains(k.0));
            }
            if cp.contains_key(k) {
                assert(k.1 == p && s.calls.contains(k.0));
                assert(m.fragments.contains_key(k));
                assert(m.fragments[k].resource == p);
                assert(m.fragments[k].access == PermissionMode::Share);
            }
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] parts.contains_key(k)
            implies parts[k] == cp[k]
        by {
            assert(cp.contains_key(k));
            assert(m.fragments.contains_key(k));
            assert(k.1 == p);
            assert(m.fragments[k].element == Carrier::Frac(1, Value::Named(s.impls.last())));
        }
        assert(parts =~= cp);
        lemma_call_parts_sum(p, s.impls.last(), s.calls);
        assert forall|i: u64| i < m.resources[p].depth implies #[trigger] m.covered.contains_key((p, i)) by {
            assert((i as int) < s.impls.len() - 1);
        }
    }
    assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k)
        implies fragment_valid(m, k)
    by {
        assert(slots.contains_key(k.1) && slots[k.1].calls.contains(k.0));
        lemma_call_owner(slots, next, k.1, k.0);
        assert(m.loans.contains_key(k.0));
        assert(m.loans[k.0].resources == seq![k.1]);
        assert(m.loans[k.0].resources[0] == k.1);
    }
    assert forall|g: Generation| #[trigger] m.loans.contains_key(g) implies loan_valid(m, g) by {
        let p = call_owner(slots, g);
        assert(slots.contains_key(p) && slots[p].calls.contains(g));
        let k = choose|k: int| 0 <= k < slots[p].calls.len() && slots[p].calls[k] == g;
        assert(slots[p].calls[k] < next);
        assert(m.loans[g].resources == seq![p]);
        assert(m.loans[g].resources[0] == p);
        assert(m.fragments.contains_key((g, p)));
    }
    assert forall|q: QuotaId| #[trigger] m.quotas.contains_key(q) implies quota_valid(m, q) by {
        assert(q == MOUNTS);
        assert(draws(m.resources, MOUNTS) =~= Map::new(slots.dom(), |_r: ResourceId| Carrier::<()>::Frac(1, ())));
        lemma_unit_draws_sum(slots.dom());
    }
}

// ---------------------------------------------------------------------------
// Layer 1 step proofs (pure MountSlot map -> ledger::model::reachable)
// ---------------------------------------------------------------------------

/// Adding a brand-new mount point with one implementation refines `Draw` followed by `Mount`.
pub proof fn lemma_register_new_reachable(
    slots: Map<ResourceId, MountSlot>,
    next: Generation,
    p: ResourceId,
    imp: u64,
)
    requires
        mounts_inv(slots, next),
        !slots.contains_key(p),
        slots.dom().len() < u64::MAX,
    ensures
        ({
            let post_slots = slots.insert(
                p,
                MountSlot { impls: seq![imp], calls: Seq::empty(), faulty: false },
            );
            &&& mounts_inv(post_slots, next)
            &&& reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let pre = abstraction_of(slots, next);
    let post_slots = slots.insert(
        p,
        MountSlot { impls: seq![imp], calls: Seq::empty(), faulty: false },
    );
    assert(post_slots.dom() =~= slots.dom().insert(p));
    assert(post_slots.dom().len() == slots.dom().len() + 1);
    assert(mounts_inv(post_slots, next));
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    let mid = draw(pre, MOUNTS, p, ResourceKind::MountPoint, 1);
    assert(can_draw(pre, MOUNTS, p, 1));
    lemma_next_draw(pre, MOUNTS, p, ResourceKind::MountPoint, 1);
    lemma_reachable_next(pre, mid);

    let after = mount(mid, p, imp);
    assert(can_mount(mid, p));
    lemma_next_mount(mid, p, imp);
    lemma_reachable_next(mid, after);

    let post = abstraction_of(post_slots, next);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments);
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation| after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g) by {
            if after.loans.contains_key(g) {
                let q = choose|q: ResourceId| slots.contains_key(q) && slots[q].calls.contains(g);
                assert(q != p);
                assert(post_slots.contains_key(q) && post_slots[q].calls.contains(g));
            }
            if post.loans.contains_key(g) {
                let q = choose|q: ResourceId| post_slots.contains_key(q) && post_slots[q].calls.contains(g);
                assert(q != p);
                assert(slots.contains_key(q) && slots[q].calls.contains(g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let q = call_owner(slots, g);
            assert(slots.contains_key(q) && slots[q].calls.contains(g));
            assert(q != p);
            lemma_call_owner(post_slots, next, q, g);
        }
    }
    assert(after.quotas =~= post.quotas);
    assert(after.covered =~= post.covered) by {
        assert forall|k: (ResourceId, u64)|
            after.covered.contains_key(k) <==> #[trigger] post.covered.contains_key(k)
        by {
            assert(after.covered.contains_key(k) <==> pre.covered.contains_key(k));
        }
        assert forall|k: (ResourceId, u64)| #[trigger] post.covered.contains_key(k)
            implies after.covered[k] == post.covered[k]
        by {
            assert(pre.covered.contains_key(k));
        }
    }
    assert(after =~= post);
    lemma_reachable_trans(pre, mid, post);
}

/// Pushing an implementation onto an existing idle mount point refines `Mount`.
pub proof fn lemma_register_existing_reachable(
    slots: Map<ResourceId, MountSlot>,
    next: Generation,
    p: ResourceId,
    imp: u64,
)
    requires
        mounts_inv(slots, next),
        slots.contains_key(p),
        slots[p].calls.len() == 0,
        !slots[p].faulty,
        slots[p].impls.len() < u64::MAX,
    ensures
        ({
            let post_slots = slots.insert(
                p,
                MountSlot { impls: slots[p].impls.push(imp), ..slots[p] },
            );
            &&& mounts_inv(post_slots, next)
            &&& reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let pre = abstraction_of(slots, next);
    let post_slots = slots.insert(
        p,
        MountSlot { impls: slots[p].impls.push(imp), ..slots[p] },
    );
    assert(post_slots.dom() =~= slots.dom());
    assert(mounts_inv(post_slots, next));
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    assert(can_mount(pre, p));
    let after = mount(pre, p, imp);
    lemma_next_mount(pre, p, imp);
    lemma_reachable_next(pre, after);

    let post = abstraction_of(post_slots, next);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == p {
                assert(!slots[p].calls.contains(k.0));
                assert(!post_slots[p].calls.contains(k.0));
            }
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] after.fragments.contains_key(k)
            implies after.fragments[k] == post.fragments[k]
        by {
            assert(k.1 != p);
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation| after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g) by {
            if after.loans.contains_key(g) {
                let q = choose|q: ResourceId| slots.contains_key(q) && slots[q].calls.contains(g);
                assert(q != p);
                assert(post_slots.contains_key(q) && post_slots[q].calls.contains(g));
            }
            if post.loans.contains_key(g) {
                let q = choose|q: ResourceId| post_slots.contains_key(q) && post_slots[q].calls.contains(g);
                assert(q != p);
                assert(slots.contains_key(q) && slots[q].calls.contains(g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let q = call_owner(slots, g);
            assert(q != p);
            lemma_call_owner(post_slots, next, q, g);
        }
    }
    assert(after.quotas =~= post.quotas);
    assert(after.covered =~= post.covered) by {
        let old_depth = (slots[p].impls.len() - 1) as u64;
        assert forall|k: (ResourceId, u64)|
            after.covered.contains_key(k) <==> #[trigger] post.covered.contains_key(k)
        by {
            if k.0 == p {
                assert((k.1 as int) < slots[p].impls.len() <==> ((k.1 as int) < old_depth || k.1 == old_depth));
            }
        }
        assert forall|k: (ResourceId, u64)| #[trigger] after.covered.contains_key(k)
            implies after.covered[k] == post.covered[k]
        by {
            assert(post.covered.contains_key(k));
            if k.0 == p {
                if k.1 == old_depth {
                    assert(slots[p].impls.push(imp)[old_depth as int] == slots[p].impls.last());
                } else {
                    assert(pre.covered.contains_key(k));
                    assert((k.1 as int) < old_depth);
                    assert(slots[p].impls.push(imp)[k.1 as int] == slots[p].impls[k.1 as int]);
                }
            } else {
                assert(pre.covered.contains_key(k));
                assert(post_slots[k.0] == slots[k.0]);
            }
        }
    }
    assert(after =~= post);
}

/// Unregistering the top implementation of an idle mount point with covered implementations
/// refines `Unmount`.
pub proof fn lemma_unregister_pop_reachable(
    slots: Map<ResourceId, MountSlot>,
    next: Generation,
    p: ResourceId,
)
    requires
        mounts_inv(slots, next),
        slots.contains_key(p),
        slots[p].calls.len() == 0,
        slots[p].impls.len() > 1,
    ensures
        ({
            let post_slots = slots.insert(
                p,
                MountSlot { impls: slots[p].impls.drop_last(), calls: Seq::empty(), faulty: false },
            );
            &&& mounts_inv(post_slots, next)
            &&& reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let pre = abstraction_of(slots, next);
    let post_slots = slots.insert(
        p,
        MountSlot { impls: slots[p].impls.drop_last(), calls: Seq::empty(), faulty: false },
    );
    assert(post_slots.dom() =~= slots.dom());
    assert(mounts_inv(post_slots, next));
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    assert(can_unmount(pre, p));
    let after = unmount(pre, p);
    lemma_next_unmount(pre, p);
    lemma_reachable_next(pre, after);

    let post = abstraction_of(post_slots, next);
    assert(after.resources =~= post.resources) by {
        let below = (slots[p].impls.len() - 2) as u64;
        assert(pre.covered.contains_key((p, below)));
        assert(pre.covered[(p, below)] == slots[p].impls[below as int]);
        assert(slots[p].impls.drop_last().last() == slots[p].impls[below as int]);
    }
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == p {
                assert(!slots[p].calls.contains(k.0));
                assert(!post_slots[p].calls.contains(k.0));
            }
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] after.fragments.contains_key(k)
            implies after.fragments[k] == post.fragments[k]
        by {
            assert(k.1 != p);
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation| after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g) by {
            if after.loans.contains_key(g) {
                let q = choose|q: ResourceId| slots.contains_key(q) && slots[q].calls.contains(g);
                assert(q != p);
                assert(post_slots.contains_key(q) && post_slots[q].calls.contains(g));
            }
            if post.loans.contains_key(g) {
                let q = choose|q: ResourceId| post_slots.contains_key(q) && post_slots[q].calls.contains(g);
                assert(q != p);
                assert(slots.contains_key(q) && slots[q].calls.contains(g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let q = call_owner(slots, g);
            assert(q != p);
            lemma_call_owner(post_slots, next, q, g);
        }
    }
    assert(after.quotas =~= post.quotas);
    assert(after.covered =~= post.covered) by {
        let below = (slots[p].impls.len() - 2) as u64;
        assert forall|k: (ResourceId, u64)|
            after.covered.contains_key(k) <==> #[trigger] post.covered.contains_key(k)
        by {
            if k.0 == p {
                assert(((k.1 as int) < slots[p].impls.len() - 1 && k.1 != below)
                    <==> (k.1 as int) < slots[p].impls.len() - 2);
            }
        }
        assert forall|k: (ResourceId, u64)| #[trigger] after.covered.contains_key(k)
            implies after.covered[k] == post.covered[k]
        by {
            assert(post.covered.contains_key(k));
            assert(pre.covered.contains_key(k));
            if k.0 == p {
                assert(slots[p].impls.drop_last()[k.1 as int] == slots[p].impls[k.1 as int]);
            } else {
                assert(post_slots[k.0] == slots[k.0]);
            }
        }
    }
    assert(after =~= post);
}

/// Unregistering the sole implementation of an idle mount point refines `Unmount` followed by
/// `Free`.
pub proof fn lemma_unregister_remove_reachable(
    slots: Map<ResourceId, MountSlot>,
    next: Generation,
    p: ResourceId,
)
    requires
        mounts_inv(slots, next),
        slots.contains_key(p),
        slots[p].calls.len() == 0,
        slots[p].impls.len() == 1,
    ensures
        ({
            let post_slots = slots.remove(p);
            &&& mounts_inv(post_slots, next)
            &&& reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let pre = abstraction_of(slots, next);
    let post_slots = slots.remove(p);
    assert(post_slots.dom() =~= slots.dom().remove(p));
    assert(post_slots.dom().len() == slots.dom().len() - 1);
    assert(mounts_inv(post_slots, next));
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    assert(can_unmount(pre, p));
    let mid = unmount(pre, p);
    lemma_next_unmount(pre, p);
    lemma_reachable_next(pre, mid);

    assert(can_free(mid, p));
    let after = free(mid, p);
    lemma_next_free(mid, p);
    lemma_reachable_next(mid, after);

    let post = abstraction_of(post_slots, next);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == p {
                assert(!slots[p].calls.contains(k.0));
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation| after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g) by {
            if after.loans.contains_key(g) {
                let q = choose|q: ResourceId| slots.contains_key(q) && slots[q].calls.contains(g);
                assert(q != p);
                assert(post_slots.contains_key(q) && post_slots[q].calls.contains(g));
            }
            if post.loans.contains_key(g) {
                let q = choose|q: ResourceId| post_slots.contains_key(q) && post_slots[q].calls.contains(g);
                assert(q != p);
                assert(slots.contains_key(q) && slots[q].calls.contains(g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let q = call_owner(slots, g);
            assert(q != p);
            lemma_call_owner(post_slots, next, q, g);
        }
    }
    assert(after.quotas =~= post.quotas);
    assert(after.covered =~= post.covered) by {
        assert forall|k: (ResourceId, u64)|
            after.covered.contains_key(k) <==> #[trigger] post.covered.contains_key(k)
        by {
            if k.0 == p {
                assert(slots[p].impls.len() - 1 == 0);
            }
        }
    }
    assert(after =~= post);
    lemma_reachable_trans(pre, mid, post);
}

/// Entering a call on a non-faulty mount point refines `Lend` of a unit share (`Lifetime::Call`).
pub proof fn lemma_enter_call_reachable(
    slots: Map<ResourceId, MountSlot>,
    next: Generation,
    p: ResourceId,
)
    requires
        mounts_inv(slots, next),
        slots.contains_key(p),
        next < u64::MAX,
        !slots[p].faulty,
        slots[p].calls.len() < u64::MAX,
    ensures
        ({
            let post_slots = slots.insert(
                p,
                MountSlot { calls: slots[p].calls.push(next), ..slots[p] },
            );
            let post_next = (next + 1) as Generation;
            &&& mounts_inv(post_slots, post_next)
            &&& reachable(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
{
    let pre = abstraction_of(slots, next);
    let post_next = (next + 1) as Generation;
    let new_calls = slots[p].calls.push(next);
    let post_slots = slots.insert(p, MountSlot { calls: new_calls, ..slots[p] });
    assert(post_slots.dom() =~= slots.dom());
    assert(new_calls.no_duplicates()) by {
        assert forall|i: int, j: int|
            0 <= i < new_calls.len() && 0 <= j < new_calls.len() && i != j
            implies new_calls[i] != new_calls[j]
        by {
            if i < slots[p].calls.len() && j < slots[p].calls.len() {
                assert(new_calls[i] == slots[p].calls[i]);
                assert(new_calls[j] == slots[p].calls[j]);
            } else if i == slots[p].calls.len() {
                assert(slots[p].calls[j] < next);
            } else {
                assert(slots[p].calls[i] < next);
            }
        }
    }
    assert(mounts_inv(post_slots, post_next)) by {
        assert forall|p1: ResourceId, p2: ResourceId, k1: int, k2: int|
            #[trigger] post_slots.contains_key(p1) && #[trigger] post_slots.contains_key(p2)
            && p1 != p2
            && 0 <= k1 < post_slots[p1].calls.len()
            && 0 <= k2 < post_slots[p2].calls.len()
            implies (#[trigger] post_slots[p1].calls[k1]) != (#[trigger] post_slots[p2].calls[k2])
        by {
            if p1 == p && k1 == slots[p].calls.len() {
                assert(slots[p2].calls[k2] < next);
            } else if p2 == p && k2 == slots[p].calls.len() {
                assert(slots[p1].calls[k1] < next);
            }
        }
    }

    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, post_next);
    let items = seq![(p, PermissionMode::Share)];
    assert(items.last() == (p, PermissionMode::Share));
    assert(item_resources(items) =~= seq![p]);
    assert(items.drop_last() =~= Seq::<(ResourceId, PermissionMode)>::empty());
    assert(mount_items(pre, Seq::<(ResourceId, PermissionMode)>::empty()) == 0);
    assert(pre.resources.contains_key(p) && pre.resources[p].kind == ResourceKind::MountPoint);
    assert(mount_items(pre, items) == 1);
    assert(can_lend(pre, 1, items));
    let m1 = open(pre, Holder::Core, Lifetime::Call);
    assert(lend_items(m1, next, 1, Seq::<(ResourceId, PermissionMode)>::empty()) == m1);
    let after = lend(pre, Holder::Core, Lifetime::Call, 1, items);
    assert(after == lend_one(m1, next, 1, p, PermissionMode::Share));
    lemma_next_lend(pre, Holder::Core, Lifetime::Call, 1, items);
    lemma_reachable_next(pre, after);

    let post = abstraction_of(post_slots, post_next);
    assert(after.resources =~= post.resources) by {
        assert(m1.resources[p] == pre.resources[p]);
        assert(after.resources[p] == lend_record(pre.resources[p], PermissionMode::Share, 1, next));
        assert(Carrier::op(Carrier::Frac(1, Value::Named(slots[p].impls.last())), pre.resources[p].lent)
            == post.resources[p].lent);
    }
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k == (next, p) {
                assert(new_calls[slots[p].calls.len() as int] == next);
                assert(new_calls.contains(next));
            } else if k.1 == p {
                if slots[p].calls.contains(k.0) {
                    let i = choose|i: int| 0 <= i < slots[p].calls.len() && slots[p].calls[i] == k.0;
                    assert(new_calls[i] == k.0);
                }
                if new_calls.contains(k.0) {
                    let i = choose|i: int| 0 <= i < new_calls.len() && new_calls[i] == k.0;
                    assert(i < slots[p].calls.len());
                    assert(slots[p].calls[i] == k.0);
                }
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation| after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g) by {
            if g == next {
                assert(new_calls[slots[p].calls.len() as int] == next);
                assert(post_slots.contains_key(p) && post_slots[p].calls.contains(next));
            } else {
                if after.loans.contains_key(g) {
                    let q = choose|q: ResourceId| slots.contains_key(q) && slots[q].calls.contains(g);
                    if q == p {
                        let i = choose|i: int| 0 <= i < slots[p].calls.len() && slots[p].calls[i] == g;
                        assert(new_calls[i] == g);
                    }
                    assert(post_slots.contains_key(q) && post_slots[q].calls.contains(g));
                }
                if post.loans.contains_key(g) {
                    let q = choose|q: ResourceId| post_slots.contains_key(q) && post_slots[q].calls.contains(g);
                    if q == p {
                        let i = choose|i: int| 0 <= i < new_calls.len() && new_calls[i] == g;
                        assert(i < slots[p].calls.len());
                        assert(slots[p].calls[i] == g);
                    }
                    assert(slots.contains_key(q) && slots[q].calls.contains(g));
                }
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            if g == next {
                assert(new_calls[slots[p].calls.len() as int] == next);
                lemma_call_owner(post_slots, post_next, p, next);
            } else {
                let q = call_owner(slots, g);
                if q == p {
                    let i = choose|i: int| 0 <= i < slots[p].calls.len() && slots[p].calls[i] == g;
                    assert(new_calls[i] == g);
                }
                lemma_call_owner(post_slots, post_next, q, g);
            }
        }
    }
    assert(after.quotas =~= post.quotas);
    assert(after.covered =~= post.covered) by {
        assert(after.covered == pre.covered);
        assert forall|k: (ResourceId, u64)| #[trigger] pre.covered.contains_key(k)
            implies post.covered.contains_key(k)
        by {
            assert(post_slots.contains_key(k.0));
            assert(post_slots[k.0].impls == slots[k.0].impls);
        }
        assert forall|k: (ResourceId, u64)| #[trigger] post.covered.contains_key(k)
            implies pre.covered.contains_key(k) && pre.covered[k] == post.covered[k]
        by {
            assert(slots.contains_key(k.0));
            assert(post_slots[k.0].impls == slots[k.0].impls);
        }
        assert(pre.covered =~= post.covered);
    }
    assert(after =~= post);
}

/// Helper: ending loan `g = slots[p].calls.last()` via `Return` (`!expired`) or `Expire`
/// (`expired`) is a single ledger step and updates `lent`, `fragments`, `loans`, and `revert`.
proof fn lemma_end_call_step(
    slots: Map<ResourceId, MountSlot>,
    next: Generation,
    p: ResourceId,
    expired: bool,
)
    requires
        mounts_inv(slots, next),
        slots.contains_key(p),
        slots[p].calls.len() > 0,
    ensures
        ({
            let pre = abstraction_of(slots, next);
            let g = slots[p].calls.last();
            let after = ended(pre, g, expired, Map::empty(), expired);
            let rest_calls = slots[p].calls.drop_last();
            let new_lent = if rest_calls.len() == 0 {
                Carrier::<Value>::Unit
            } else {
                Carrier::Frac(rest_calls.len() as u64, Value::Named(slots[p].impls.last()))
            };
            let after_close = View {
                resources: pre.resources.insert(p, ResourceEntry { lent: new_lent, ..pre.resources[p] }),
                fragments: pre.fragments.remove((g, p)),
                loans: pre.loans.remove(g),
                ..pre
            };
            &&& model::next(pre, after)
            &&& after =~= revert(after_close, Some(p), expired)
        }),
{
    lemma_abstraction_of_facts(slots, next);
    let pre = abstraction_of(slots, next);
    let g = slots[p].calls.last();
    assert(slots[p].calls[slots[p].calls.len() - 1] == g);
    assert(slots[p].calls.contains(g));
    lemma_call_owner(slots, next, p, g);
    assert(pre.loans.contains_key(g));
    assert(pre.loans[g] == LeaseView {
        holder: Holder::Core,
        term: Lifetime::Call,
        resources: seq![p],
        mount: Some(p),
    });
    if expired {
        lemma_next_expire(pre, g);
    } else {
        lemma_next_return(pre, g);
    }
    let e1 = end_one(pre, g, expired, Map::empty());
    assert(pre.loans[g].resources.drop_last() =~= Seq::<ResourceId>::empty());
    assert(e1.loans.contains_key(g) && e1.loans[g].resources.len() == 0);
    assert(end_all(e1, g, expired, Map::empty()) == e1);
    assert(end_all(pre, g, expired, Map::empty()) == e1);
    let c = close(e1, g);
    let rest_calls = slots[p].calls.drop_last();
    let new_lent = if rest_calls.len() == 0 {
        Carrier::<Value>::Unit
    } else {
        Carrier::Frac(rest_calls.len() as u64, Value::Named(slots[p].impls.last()))
    };
    assert(frame(pre.resources[p].lent, Carrier::Frac(1, Value::Named(slots[p].impls.last()))) == new_lent);
    assert(end_record(pre.resources[p], pre.fragments[(g, p)], expired, Map::empty())
        == ResourceEntry { lent: new_lent, ..pre.resources[p] });
    let after_close = View {
        resources: pre.resources.insert(p, ResourceEntry { lent: new_lent, ..pre.resources[p] }),
        fragments: pre.fragments.remove((g, p)),
        loans: pre.loans.remove(g),
        ..pre
    };
    assert(c.resources =~= after_close.resources);
    assert(c.fragments =~= after_close.fragments);
    assert(c.loans =~= after_close.loans);
    assert(c =~= after_close);
}

/// Helper: removing `g = slots[p].calls.last()` from `slots[p].calls` preserves `mounts_inv` and
/// yields the exact expected `fragments` and `loans` maps.
proof fn lemma_end_call_fragments_loans(
    slots: Map<ResourceId, MountSlot>,
    post_slots: Map<ResourceId, MountSlot>,
    next: Generation,
    p: ResourceId,
)
    requires
        mounts_inv(slots, next),
        mounts_inv(post_slots, next),
        slots.contains_key(p),
        slots[p].calls.len() > 0,
        forall|q: ResourceId| q != p ==> (
            post_slots.contains_key(q) <==> slots.contains_key(q)
        ),
        forall|q: ResourceId| q != p && slots.contains_key(q) ==> post_slots[q] == slots[q],
        post_slots.contains_key(p) ==> {
            &&& post_slots[p].calls == slots[p].calls.drop_last()
            &&& (post_slots[p].calls.len() > 0 ==> post_slots[p].impls.last() == slots[p].impls.last())
        },
        !post_slots.contains_key(p) ==> slots[p].calls.len() == 1,
    ensures
        ({
            let pre = abstraction_of(slots, next);
            let post = abstraction_of(post_slots, next);
            let g = slots[p].calls.last();
            &&& pre.fragments.remove((g, p)) =~= post.fragments
            &&& pre.loans.remove(g) =~= post.loans
        }),
{
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    let g = slots[p].calls.last();
    let rest = slots[p].calls.drop_last();
    assert(!rest.contains(g)) by {
        if rest.contains(g) {
            let i = choose|i: int| 0 <= i < rest.len() && rest[i] == g;
            assert(slots[p].calls[i] == slots[p].calls[slots[p].calls.len() - 1]);
        }
    }
    assert forall|k: (Generation, ResourceId)|
        pre.fragments.remove((g, p)).contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
    by {
        if k.1 == p {
            if pre.fragments.remove((g, p)).contains_key(k) {
                assert(k.0 != g);
                let i = choose|i: int| 0 <= i < slots[p].calls.len() && slots[p].calls[i] == k.0;
                assert(i < rest.len());
                assert(rest[i] == k.0);
                assert(post_slots.contains_key(p));
                assert(post_slots[p].calls.contains(k.0));
            }
            if post.fragments.contains_key(k) {
                assert(post_slots.contains_key(p));
                assert(rest.contains(k.0));
                let i = choose|i: int| 0 <= i < rest.len() && rest[i] == k.0;
                assert(slots[p].calls[i] == k.0);
                assert(k.0 != g);
            }
        }
    }
    assert forall|k: (Generation, ResourceId)| #[trigger] post.fragments.contains_key(k)
        implies pre.fragments.remove((g, p))[k] == post.fragments[k]
    by {
        if k.1 == p {
            assert(post_slots[p].calls.len() > 0);
        }
    }
    assert(pre.fragments.remove((g, p)) =~= post.fragments);

    assert forall|h: Generation|
        pre.loans.remove(g).contains_key(h) <==> #[trigger] post.loans.contains_key(h)
    by {
        if pre.loans.remove(g).contains_key(h) {
            assert(h != g);
            let q = call_owner(slots, h);
            assert(slots.contains_key(q) && slots[q].calls.contains(h));
            if q == p {
                let i = choose|i: int| 0 <= i < slots[p].calls.len() && slots[p].calls[i] == h;
                assert(i < rest.len());
                assert(rest[i] == h);
                assert(post_slots.contains_key(p) && post_slots[p].calls.contains(h));
            } else {
                assert(post_slots.contains_key(q) && post_slots[q].calls.contains(h));
            }
        }
        if post.loans.contains_key(h) {
            let q = call_owner(post_slots, h);
            assert(post_slots.contains_key(q) && post_slots[q].calls.contains(h));
            if q == p {
                let i = choose|i: int| 0 <= i < rest.len() && rest[i] == h;
                assert(slots[p].calls[i] == h);
                assert(h != g);
            } else {
                assert(slots.contains_key(q) && slots[q].calls.contains(h));
                if h == g {
                    let k1 = choose|k: int| 0 <= k < slots[q].calls.len() && slots[q].calls[k] == g;
                    assert(slots[q].calls[k1] == slots[p].calls[slots[p].calls.len() - 1]);
                }
            }
        }
    }
    assert forall|h: Generation| #[trigger] post.loans.contains_key(h)
        implies pre.loans.remove(g)[h] == post.loans[h]
    by {
        let q = call_owner(post_slots, h);
        if q == p {
            let i = choose|i: int| 0 <= i < rest.len() && rest[i] == h;
            assert(slots[p].calls[i] == h);
            lemma_call_owner(slots, next, p, h);
        } else {
            lemma_call_owner(slots, next, q, h);
        }
    }
    assert(pre.loans.remove(g) =~= post.loans);
}

/// Ending a call without triggering fallback (either siblings remain active, or the call returned
/// cleanly on a non-faulty mount point) refines `Return` or `Expire`.
pub proof fn lemma_end_call_keep_reachable(
    slots: Map<ResourceId, MountSlot>,
    next: Generation,
    p: ResourceId,
    expired: bool,
)
    requires
        mounts_inv(slots, next),
        slots.contains_key(p),
        slots[p].calls.len() > 0,
        slots[p].calls.len() > 1 || (!slots[p].faulty && !expired),
    ensures
        ({
            let post_slots = slots.insert(
                p,
                MountSlot {
                    impls: slots[p].impls,
                    calls: slots[p].calls.drop_last(),
                    faulty: slots[p].faulty || expired,
                },
            );
            &&& mounts_inv(post_slots, next)
            &&& reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let pre = abstraction_of(slots, next);
    let rest = slots[p].calls.drop_last();
    let post_slots = slots.insert(
        p,
        MountSlot {
            impls: slots[p].impls,
            calls: rest,
            faulty: slots[p].faulty || expired,
        },
    );
    assert(post_slots.dom() =~= slots.dom());
    assert(rest.no_duplicates()) by {
        assert forall|i: int, j: int|
            0 <= i < rest.len() && 0 <= j < rest.len() && i != j
            implies rest[i] != rest[j]
        by {
            assert(rest[i] == slots[p].calls[i]);
            assert(rest[j] == slots[p].calls[j]);
        }
    }
    assert(mounts_inv(post_slots, next)) by {
        assert forall|k: int| 0 <= k < rest.len() implies rest[k] < next by {
            assert(rest[k] == slots[p].calls[k]);
        }
        assert forall|p1: ResourceId, p2: ResourceId, k1: int, k2: int|
            #[trigger] post_slots.contains_key(p1) && #[trigger] post_slots.contains_key(p2)
            && p1 != p2
            && 0 <= k1 < post_slots[p1].calls.len()
            && 0 <= k2 < post_slots[p2].calls.len()
            implies (#[trigger] post_slots[p1].calls[k1]) != (#[trigger] post_slots[p2].calls[k2])
        by {
            if p1 == p {
                assert(post_slots[p].calls[k1] == slots[p].calls[k1]);
            }
            if p2 == p {
                assert(post_slots[p].calls[k2] == slots[p].calls[k2]);
            }
        }
    }
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    lemma_end_call_step(slots, next, p, expired);
    lemma_end_call_fragments_loans(slots, post_slots, next, p);
    let g = slots[p].calls.last();
    let after = ended(pre, g, expired, Map::empty(), expired);
    let post = abstraction_of(post_slots, next);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments);
    assert(after.loans =~= post.loans);
    assert(after.quotas =~= post.quotas);
    assert(after.covered =~= post.covered) by {
        assert(after.covered == pre.covered);
        assert forall|k: (ResourceId, u64)| #[trigger] pre.covered.contains_key(k)
            implies post.covered.contains_key(k)
        by {
            assert(post_slots.contains_key(k.0));
            assert(post_slots[k.0].impls == slots[k.0].impls);
        }
        assert forall|k: (ResourceId, u64)| #[trigger] post.covered.contains_key(k)
            implies pre.covered.contains_key(k) && pre.covered[k] == post.covered[k]
        by {
            assert(slots.contains_key(k.0));
            assert(post_slots[k.0].impls == slots[k.0].impls);
        }
        assert(pre.covered =~= post.covered);
    }
    assert(after =~= post);
    lemma_reachable_next(pre, post);
}

/// Ending the last active call on a faulty (or expiring) mount point that covers a fallback
/// implementation refines `Return` or `Expire` (whose `revert` performs the automatic unmount).
pub proof fn lemma_end_call_pop_reachable(
    slots: Map<ResourceId, MountSlot>,
    next: Generation,
    p: ResourceId,
    expired: bool,
)
    requires
        mounts_inv(slots, next),
        slots.contains_key(p),
        slots[p].calls.len() == 1,
        slots[p].faulty || expired,
        slots[p].impls.len() > 1,
    ensures
        ({
            let post_slots = slots.insert(
                p,
                MountSlot {
                    impls: slots[p].impls.drop_last(),
                    calls: Seq::empty(),
                    faulty: false,
                },
            );
            &&& mounts_inv(post_slots, next)
            &&& reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let pre = abstraction_of(slots, next);
    let post_slots = slots.insert(
        p,
        MountSlot {
            impls: slots[p].impls.drop_last(),
            calls: Seq::empty(),
            faulty: false,
        },
    );
    assert(post_slots.dom() =~= slots.dom());
    assert(slots[p].calls.drop_last() =~= Seq::<Generation>::empty());
    assert(mounts_inv(post_slots, next));
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    lemma_end_call_step(slots, next, p, expired);
    lemma_end_call_fragments_loans(slots, post_slots, next, p);
    let g = slots[p].calls.last();
    let after = ended(pre, g, expired, Map::empty(), expired);
    let post = abstraction_of(post_slots, next);
    let below = (slots[p].impls.len() - 2) as u64;
    assert(pre.covered.contains_key((p, below)));
    assert(pre.covered[(p, below)] == slots[p].impls[below as int]);
    assert(slots[p].impls.drop_last().last() == slots[p].impls[below as int]);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments);
    assert(after.loans =~= post.loans);
    assert(after.quotas =~= post.quotas);
    assert(after.covered =~= post.covered) by {
        assert forall|k: (ResourceId, u64)|
            after.covered.contains_key(k) <==> #[trigger] post.covered.contains_key(k)
        by {
            if k.0 == p {
                assert(((k.1 as int) < slots[p].impls.len() - 1 && k.1 != below)
                    <==> (k.1 as int) < slots[p].impls.len() - 2);
            }
        }
        assert forall|k: (ResourceId, u64)| #[trigger] after.covered.contains_key(k)
            implies after.covered[k] == post.covered[k]
        by {
            assert(post.covered.contains_key(k));
            assert(pre.covered.contains_key(k));
            if k.0 == p {
                assert(slots[p].impls.drop_last()[k.1 as int] == slots[p].impls[k.1 as int]);
            } else {
                assert(post_slots[k.0] == slots[k.0]);
            }
        }
    }
    assert(after =~= post);
    lemma_reachable_next(pre, post);
}

/// Ending the last active call on a faulty (or expiring) uncovered mount point refines
/// `Return`/`Expire` (which unmounts the sole implementation) followed by `Free`.
pub proof fn lemma_end_call_remove_reachable(
    slots: Map<ResourceId, MountSlot>,
    next: Generation,
    p: ResourceId,
    expired: bool,
)
    requires
        mounts_inv(slots, next),
        slots.contains_key(p),
        slots[p].calls.len() == 1,
        slots[p].faulty || expired,
        slots[p].impls.len() == 1,
    ensures
        ({
            let post_slots = slots.remove(p);
            &&& mounts_inv(post_slots, next)
            &&& reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let pre = abstraction_of(slots, next);
    let post_slots = slots.remove(p);
    assert(post_slots.dom() =~= slots.dom().remove(p));
    assert(post_slots.dom().len() == slots.dom().len() - 1);
    assert(mounts_inv(post_slots, next));
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    lemma_end_call_step(slots, next, p, expired);
    lemma_end_call_fragments_loans(slots, post_slots, next, p);
    let g = slots[p].calls.last();
    let mid = ended(pre, g, expired, Map::empty(), expired);
    lemma_reachable_next(pre, mid);

    assert(can_free(mid, p));
    let after = free(mid, p);
    lemma_next_free(mid, p);
    lemma_reachable_next(mid, after);

    let post = abstraction_of(post_slots, next);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments);
    assert(after.loans =~= post.loans);
    assert(after.quotas =~= post.quotas);
    assert(after.covered =~= post.covered) by {
        assert forall|k: (ResourceId, u64)|
            after.covered.contains_key(k) <==> #[trigger] post.covered.contains_key(k)
        by {
            if k.0 == p {
                assert(slots[p].impls.len() - 1 == 0);
            }
        }
    }
    assert(after =~= post);
    lemma_reachable_trans(pre, mid, post);
}

// ===========================================================================
// Layer 2: Registry<I> -> slots_view() -> ledger::model::View
// ===========================================================================

/// Mount slot extracted from a single [`PathEntry`].
pub(super) open spec fn entry_slot<I>(e: PathEntry<I>) -> MountSlot {
    MountSlot {
        impls: e.impl_ids@,
        calls: e.call_gens@,
        faulty: e.faulty,
    }
}

/// Mount slots collected from one interface's path entries.
pub(super) open spec fn slots_of_paths<I>(paths: Seq<PathEntry<I>>) -> Map<ResourceId, MountSlot>
    decreases paths.len(),
{
    if paths.len() == 0 {
        Map::empty()
    } else {
        let last = paths.last();
        slots_of_paths(paths.drop_last()).insert(last.point@, entry_slot(last))
    }
}

/// Mount slots collected from a prefix of `Registry::table`.
pub(super) open spec fn slots_of_table<I>(table: Seq<InterfaceEntry<I>>) -> Map<ResourceId, MountSlot>
    decreases table.len(),
{
    if table.len() == 0 {
        Map::empty()
    } else {
        slots_of_table(table.drop_last()).union_prefer_right(slots_of_paths(table.last().paths@))
    }
}

proof fn lemma_slots_of_paths_membership<I>(paths: Seq<PathEntry<I>>)
    requires
        forall|j1: int, j2: int|
            0 <= j1 < paths.len() && 0 <= j2 < paths.len() && j1 != j2
            ==> (#[trigger] paths[j1]).point@ != (#[trigger] paths[j2]).point@,
    ensures
        forall|p: ResourceId| #[trigger] slots_of_paths(paths).contains_key(p)
            <==> exists|j: int| 0 <= j < paths.len() && paths[j].point@ == p,
        forall|j: int| 0 <= j < paths.len() ==> {
            let p = (#[trigger] paths[j]).point@;
            &&& slots_of_paths(paths).contains_key(p)
            &&& slots_of_paths(paths)[p] == entry_slot(paths[j])
        },
    decreases paths.len(),
{
    if paths.len() > 0 {
        let pre = paths.drop_last();
        let last = paths.last();
        assert forall|j1: int, j2: int|
            0 <= j1 < pre.len() && 0 <= j2 < pre.len() && j1 != j2
            implies (#[trigger] pre[j1]).point@ != (#[trigger] pre[j2]).point@
        by {
            assert(pre[j1] == paths[j1]);
            assert(pre[j2] == paths[j2]);
        }
        lemma_slots_of_paths_membership(pre);
        assert forall|p: ResourceId| #[trigger] slots_of_paths(paths).contains_key(p)
            <==> exists|j: int| 0 <= j < paths.len() && paths[j].point@ == p
        by {
            if slots_of_paths(paths).contains_key(p) {
                if p == last.point@ {
                    assert(paths[paths.len() - 1] == last);
                    assert(paths[paths.len() - 1].point@ == p);
                } else {
                    assert(slots_of_paths(pre).contains_key(p));
                    let j = choose|j: int| 0 <= j < pre.len() && pre[j].point@ == p;
                    assert(pre[j] == paths[j]);
                    assert(paths[j].point@ == p);
                }
            }
            if exists|j: int| 0 <= j < paths.len() && paths[j].point@ == p {
                let j = choose|j: int| 0 <= j < paths.len() && paths[j].point@ == p;
                if j < pre.len() {
                    assert(pre[j] == paths[j]);
                    assert(pre[j].point@ == p);
                    assert(slots_of_paths(pre).contains_key(p));
                } else {
                    assert(j == paths.len() - 1);
                    assert(paths[j] == last);
                    assert(p == last.point@);
                }
            }
        }
        assert forall|j: int| 0 <= j < paths.len() implies {
            let p = (#[trigger] paths[j]).point@;
            &&& slots_of_paths(paths).contains_key(p)
            &&& slots_of_paths(paths)[p] == entry_slot(paths[j])
        } by {
            if j < pre.len() {
                assert(pre[j] == paths[j]);
                assert(paths[j].point@ != paths[paths.len() - 1].point@);
            }
        }
    }
}

proof fn lemma_slots_of_table_membership<I>(table: Seq<InterfaceEntry<I>>)
    requires
        forall|i1: int, j1: int, i2: int, j2: int|
            0 <= i1 < table.len() && 0 <= j1 < table[i1].paths@.len()
            && 0 <= i2 < table.len() && 0 <= j2 < table[i2].paths@.len()
            && (i1 != i2 || j1 != j2)
            ==> (#[trigger] table[i1].paths@[j1]).point@
                != (#[trigger] table[i2].paths@[j2]).point@,
    ensures
        forall|p: ResourceId| #[trigger] slots_of_table(table).contains_key(p)
            <==> exists|i: int, j: int|
                0 <= i < table.len() && 0 <= j < table[i].paths@.len()
                && table[i].paths@[j].point@ == p,
        forall|i: int, j: int|
            0 <= i < table.len() && 0 <= j < table[i].paths@.len() ==> {
                let p = (#[trigger] table[i].paths@[j]).point@;
                &&& slots_of_table(table).contains_key(p)
                &&& slots_of_table(table)[p] == entry_slot(table[i].paths@[j])
            },
    decreases table.len(),
{
    if table.len() > 0 {
        let pre = table.drop_last();
        let last = table.last();
        assert forall|i1: int, j1: int, i2: int, j2: int|
            0 <= i1 < pre.len() && 0 <= j1 < pre[i1].paths@.len()
            && 0 <= i2 < pre.len() && 0 <= j2 < pre[i2].paths@.len()
            && (i1 != i2 || j1 != j2)
            implies (#[trigger] pre[i1].paths@[j1]).point@
                != (#[trigger] pre[i2].paths@[j2]).point@
        by {
            assert(pre[i1] == table[i1]);
            assert(pre[i2] == table[i2]);
        }
        lemma_slots_of_table_membership(pre);
        assert forall|j1: int, j2: int|
            0 <= j1 < last.paths@.len() && 0 <= j2 < last.paths@.len() && j1 != j2
            implies (#[trigger] last.paths@[j1]).point@ != (#[trigger] last.paths@[j2]).point@
        by {
            let li = table.len() - 1;
            assert(table[li].paths@[j1] == last.paths@[j1]);
            assert(table[li].paths@[j2] == last.paths@[j2]);
        }
        lemma_slots_of_paths_membership(last.paths@);
        assert forall|p: ResourceId| #[trigger] slots_of_table(table).contains_key(p)
            <==> exists|i: int, j: int|
                0 <= i < table.len() && 0 <= j < table[i].paths@.len()
                && table[i].paths@[j].point@ == p
        by {
            if slots_of_table(table).contains_key(p) {
                if slots_of_paths(last.paths@).contains_key(p) {
                    let j = choose|j: int| 0 <= j < last.paths@.len() && last.paths@[j].point@ == p;
                    assert(table[table.len() - 1] == last);
                    assert(table[table.len() - 1].paths@[j].point@ == p);
                } else {
                    assert(slots_of_table(pre).contains_key(p));
                    let (i, j) = choose|i: int, j: int|
                        0 <= i < pre.len() && 0 <= j < pre[i].paths@.len()
                        && pre[i].paths@[j].point@ == p;
                    assert(pre[i] == table[i]);
                    assert(table[i].paths@[j].point@ == p);
                }
            }
            if exists|i: int, j: int|
                0 <= i < table.len() && 0 <= j < table[i].paths@.len()
                && table[i].paths@[j].point@ == p
            {
                let (i, j) = choose|i: int, j: int|
                    0 <= i < table.len() && 0 <= j < table[i].paths@.len()
                    && table[i].paths@[j].point@ == p;
                if i < pre.len() {
                    assert(pre[i] == table[i]);
                    assert(pre[i].paths@[j].point@ == p);
                    assert(slots_of_table(pre).contains_key(p));
                } else {
                    assert(i == table.len() - 1);
                    assert(table[i] == last);
                    assert(last.paths@[j].point@ == p);
                    assert(slots_of_paths(last.paths@).contains_key(p));
                }
            }
        }
        assert forall|i: int, j: int|
            0 <= i < table.len() && 0 <= j < table[i].paths@.len() implies {
                let p = (#[trigger] table[i].paths@[j]).point@;
                &&& slots_of_table(table).contains_key(p)
                &&& slots_of_table(table)[p] == entry_slot(table[i].paths@[j])
            }
        by {
            let p = table[i].paths@[j].point@;
            if i == table.len() - 1 {
                assert(last.paths@[j] == table[i].paths@[j]);
                assert(slots_of_paths(last.paths@).contains_key(p));
            } else {
                assert(pre[i].paths@[j] == table[i].paths@[j]);
                assert(!slots_of_paths(last.paths@).contains_key(p)) by {
                    if slots_of_paths(last.paths@).contains_key(p) {
                        let k = choose|k: int|
                            0 <= k < last.paths@.len() && last.paths@[k].point@ == p;
                        assert(table[table.len() - 1].paths@[k].point@ == table[i].paths@[j].point@);
                    }
                }
            }
        }
    }
}

impl<I> Registry<I> {
    /// Abstract map of mount points currently held by this registry.
    pub closed spec fn slots_view(&self) -> Map<ResourceId, MountSlot> {
        slots_of_table(self.table@)
    }

    /// Ledger [`View`] refined by this registry.
    pub closed spec fn abstraction(&self) -> View {
        abstraction_of(self.slots_view(), self.next_gen)
    }

    /// Characterizes [`Self::slots_view`] in terms of the concrete table entries and bounds its
    /// size by `self.next_point`.
    pub(super) proof fn lemma_slots_view_props(&self)
        requires
            self.wf(),
        ensures
            mounts_inv(self.slots_view(), self.next_gen),
            self.slots_view().dom().len() <= self.next_point,
            forall|p: ResourceId| #[trigger] self.slots_view().contains_key(p) ==> p < self.next_point,
            forall|p: ResourceId| #[trigger] self.slots_view().contains_key(p)
                <==> exists|i: int, j: int|
                    0 <= i < self.table@.len() && 0 <= j < self.table@[i].paths@.len()
                    && self.table@[i].paths@[j].point@ == p,
            forall|i: int, j: int|
                0 <= i < self.table@.len() && 0 <= j < self.table@[i].paths@.len() ==> {
                    let e = #[trigger] self.table@[i].paths@[j];
                    let p = e.point@;
                    &&& self.slots_view().contains_key(p)
                    &&& self.slots_view()[p] == entry_slot(e)
                    &&& e.call_gens@.len() == e.active as nat
                },
            forall|i1: int, j1: int, i2: int, j2: int|
                0 <= i1 < self.table@.len() && 0 <= j1 < self.table@[i1].paths@.len()
                && 0 <= i2 < self.table@.len() && 0 <= j2 < self.table@[i2].paths@.len()
                && (i1 != i2 || j1 != j2)
                ==> (#[trigger] self.table@[i1].paths@[j1]).point@
                    != (#[trigger] self.table@[i2].paths@[j2]).point@,
    {
        broadcast use vstd::set_lib::range_set_properties;
        lemma_slots_of_table_membership(self.table@);
        let slots = self.slots_view();
        let range = Set::<ResourceId>::range(0, self.next_point);
        assert(slots.dom().subset_of(range)) by {
            assert forall|p: ResourceId| #[trigger] slots.dom().contains(p) implies range.contains(p) by {
                let (i, j) = choose|i: int, j: int|
                    0 <= i < self.table@.len() && 0 <= j < self.table@[i].paths@.len()
                    && self.table@[i].paths@[j].point@ == p;
                assert(Self::entry_mount_wf(
                    self.table@[i].paths@[j],
                    self.sealed,
                    self.next_point,
                    self.next_gen,
                ));
            }
        }
        vstd::set_lib::lemma_len_subset(slots.dom(), range);
        assert(slots.dom().len() <= self.next_point);
        assert(mounts_inv(slots, self.next_gen)) by {
            assert forall|p: ResourceId| #[trigger] slots.contains_key(p) implies {
                let s = slots[p];
                &&& s.impls.len() > 0
                &&& s.impls.len() <= u64::MAX
                &&& s.calls.len() <= u64::MAX
                &&& s.calls.no_duplicates()
                &&& (s.faulty ==> s.calls.len() > 0)
                &&& forall|k: int| 0 <= k < s.calls.len() ==> (#[trigger] s.calls[k]) < self.next_gen
            } by {
                let (i, j) = choose|i: int, j: int|
                    0 <= i < self.table@.len() && 0 <= j < self.table@[i].paths@.len()
                    && self.table@[i].paths@[j].point@ == p;
                assert(Self::paths_wf(self.table@[i].paths@));
                assert(Self::entry_mount_wf(
                    self.table@[i].paths@[j],
                    self.sealed,
                    self.next_point,
                    self.next_gen,
                ));
            }
            assert forall|p1: ResourceId, p2: ResourceId, k1: int, k2: int|
                #[trigger] slots.contains_key(p1) && #[trigger] slots.contains_key(p2)
                && p1 != p2
                && 0 <= k1 < slots[p1].calls.len()
                && 0 <= k2 < slots[p2].calls.len()
                implies (#[trigger] slots[p1].calls[k1]) != (#[trigger] slots[p2].calls[k2])
            by {
                let (i1, j1) = choose|i: int, j: int|
                    0 <= i < self.table@.len() && 0 <= j < self.table@[i].paths@.len()
                    && self.table@[i].paths@[j].point@ == p1;
                let (i2, j2) = choose|i: int, j: int|
                    0 <= i < self.table@.len() && 0 <= j < self.table@[i].paths@.len()
                    && self.table@[i].paths@[j].point@ == p2;
                assert(i1 != i2 || j1 != j2);
            }
        }
    }

    /// A well-formed [`Registry`] satisfies the ledger invariant on its abstraction.
    pub proof fn lemma_abstraction_inv(&self)
        requires
            self.wf(),
        ensures
            inv(self.abstraction()),
    {
        self.lemma_slots_view_props();
        lemma_abstraction_of_inv(self.slots_view(), self.next_gen);
    }

    /// The empty registry equals the initial ledger state for the [`MOUNTS`] quota.
    pub(super) proof fn lemma_new_abstraction(r: &Registry<I>)
        requires
            r.wf(),
            r.table@.len() == 0,
            r.next_gen == 0,
        ensures
            r.abstraction() == initial(
                Map::empty().insert(MOUNTS, Quota { limit: u64::MAX, drawn: 0 }),
            ),
    {
        r.lemma_slots_view_props();
        lemma_abstraction_of_facts(r.slots_view(), r.next_gen);
        let m = r.abstraction();
        let init = initial(Map::empty().insert(MOUNTS, Quota { limit: u64::MAX, drawn: 0 }));
        assert(r.slots_view() =~= Map::empty());
        assert(m.resources =~= init.resources);
        assert(m.fragments =~= init.fragments);
        assert(m.loans =~= init.loans);
        assert(m.quotas =~= init.quotas);
        assert(m.covered =~= init.covered);
        assert(m =~= init);
    }

    /// Operations that leave the table and call-generation counter unchanged (such as `seal`)
    /// preserve the ledger abstraction identically (0 ledger steps).
    pub(super) proof fn lemma_same_slots_reachable(pre: &Registry<I>, post: &Registry<I>)
        requires
            pre.table@ == post.table@,
            pre.next_gen == post.next_gen,
        ensures
            pre.abstraction() == post.abstraction(),
            reachable(pre.abstraction(), post.abstraction()),
    {
        lemma_reachable_refl(pre.abstraction());
    }

    /// Bridge: inserting a new interface with one mount point refines `Draw` + `Mount`.
    pub(super) proof fn lemma_register_new_iface_refines(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii <= pre.table@.len(),
            pre.next_point < u64::MAX,
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len() + 1,
            forall|k: int| 0 <= k < ii ==> post.table@[k] == pre.table@[k],
            forall|k: int| ii < k < post.table@.len() ==> post.table@[k] == pre.table@[k - 1],
            post.table@[ii].paths@.len() == 1,
            post.table@[ii].paths@[0].point@ == pre.next_point,
            post.table@[ii].paths@[0].impl_ids@.len() == 1,
            post.table@[ii].paths@[0].call_gens@ == Seq::<Generation>::empty(),
            !post.table@[ii].paths@[0].faulty,
        ensures
            reachable(pre.abstraction(), post.abstraction()),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        post.lemma_slots_view_props();
        let p = pre.next_point;
        let imp = post.table@[ii].paths@[0].impl_ids@[0];
        let expected = pre.slots_view().insert(
            p,
            MountSlot { impls: seq![imp], calls: Seq::empty(), faulty: false },
        );
        assert(post.slots_view() =~= expected) by {
            assert forall|q: ResourceId| post.slots_view().contains_key(q) <==> #[trigger] expected.contains_key(q) by {
                if post.slots_view().contains_key(q) && q != p {
                    let (i, j) = choose|i: int, j: int|
                        0 <= i < post.table@.len() && 0 <= j < post.table@[i].paths@.len()
                        && post.table@[i].paths@[j].point@ == q;
                    assert(i != ii);
                    let oi = if i < ii { i } else { i - 1 };
                    assert(pre.table@[oi].paths@[j].point@ == q);
                }
                if expected.contains_key(q) && q != p {
                    let (i, j) = choose|i: int, j: int|
                        0 <= i < pre.table@.len() && 0 <= j < pre.table@[i].paths@.len()
                        && pre.table@[i].paths@[j].point@ == q;
                    let ni = if i < ii { i } else { i + 1 };
                    assert(post.table@[ni].paths@[j].point@ == q);
                }
            }
            assert forall|q: ResourceId| #[trigger] post.slots_view().contains_key(q)
                implies post.slots_view()[q] == expected[q]
            by {
                if q == p {
                    assert(post.table@[ii].paths@[0].point@ == p);
                    assert(post.table@[ii].paths@[0].impl_ids@ =~= seq![imp]);
                } else {
                    let (i, j) = choose|i: int, j: int|
                        0 <= i < pre.table@.len() && 0 <= j < pre.table@[i].paths@.len()
                        && pre.table@[i].paths@[j].point@ == q;
                    let ni = if i < ii { i } else { i + 1 };
                    assert(post.table@[ni] == pre.table@[i]);
                    assert(post.table@[ni].paths@[j].point@ == q);
                }
            }
        }
        lemma_register_new_reachable(pre.slots_view(), pre.next_gen, p, imp);
    }

    /// Bridge: inserting a new path into interface `ii` refines `Draw` + `Mount`.
    pub(super) proof fn lemma_register_new_path_refines(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi <= pre.table@[ii].paths@.len(),
            pre.next_point < u64::MAX,
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len() + 1,
            forall|k: int| 0 <= k < pi ==> post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            forall|k: int| pi < k < post.table@[ii].paths@.len() ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k - 1],
            post.table@[ii].paths@[pi].point@ == pre.next_point,
            post.table@[ii].paths@[pi].impl_ids@.len() == 1,
            post.table@[ii].paths@[pi].call_gens@ == Seq::<Generation>::empty(),
            !post.table@[ii].paths@[pi].faulty,
        ensures
            reachable(pre.abstraction(), post.abstraction()),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        post.lemma_slots_view_props();
        let p = pre.next_point;
        let imp = post.table@[ii].paths@[pi].impl_ids@[0];
        let expected = pre.slots_view().insert(
            p,
            MountSlot { impls: seq![imp], calls: Seq::empty(), faulty: false },
        );
        assert(post.slots_view() =~= expected) by {
            assert forall|q: ResourceId| post.slots_view().contains_key(q) <==> #[trigger] expected.contains_key(q) by {
                if post.slots_view().contains_key(q) && q != p {
                    let (i, j) = choose|i: int, j: int|
                        0 <= i < post.table@.len() && 0 <= j < post.table@[i].paths@.len()
                        && post.table@[i].paths@[j].point@ == q;
                    if i == ii {
                        assert(j != pi);
                        let oj = if j < pi { j } else { j - 1 };
                        assert(pre.table@[ii].paths@[oj].point@ == q);
                    } else {
                        assert(pre.table@[i].paths@[j].point@ == q);
                    }
                }
                if expected.contains_key(q) && q != p {
                    let (i, j) = choose|i: int, j: int|
                        0 <= i < pre.table@.len() && 0 <= j < pre.table@[i].paths@.len()
                        && pre.table@[i].paths@[j].point@ == q;
                    if i == ii {
                        let nj = if j < pi { j } else { j + 1 };
                        assert(post.table@[ii].paths@[nj].point@ == q);
                    } else {
                        assert(post.table@[i].paths@[j].point@ == q);
                    }
                }
            }
            assert forall|q: ResourceId| #[trigger] post.slots_view().contains_key(q)
                implies post.slots_view()[q] == expected[q]
            by {
                if q == p {
                    assert(post.table@[ii].paths@[pi].point@ == p);
                    assert(post.table@[ii].paths@[pi].impl_ids@ =~= seq![imp]);
                } else {
                    let (i, j) = choose|i: int, j: int|
                        0 <= i < pre.table@.len() && 0 <= j < pre.table@[i].paths@.len()
                        && pre.table@[i].paths@[j].point@ == q;
                    if i == ii {
                        let nj = if j < pi { j } else { j + 1 };
                        assert(post.table@[ii].paths@[nj] == pre.table@[ii].paths@[j]);
                        assert(post.table@[ii].paths@[nj].point@ == q);
                    } else {
                        assert(post.table@[i] == pre.table@[i]);
                        assert(post.table@[i].paths@[j].point@ == q);
                    }
                }
            }
        }
        lemma_register_new_reachable(pre.slots_view(), pre.next_gen, p, imp);
    }

    /// Helper: when only entry `(ii, pi)` changed in place (keeping the same `point`),
    /// `post.slots_view()` is `pre.slots_view().insert(p, entry_slot(post_entry))`.
    pub(super) proof fn lemma_slots_view_update_in_place(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() && k != pi ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            post.table@[ii].paths@[pi].point@ == pre.table@[ii].paths@[pi].point@,
        ensures
            post.slots_view() =~= pre.slots_view().insert(
                pre.table@[ii].paths@[pi].point@,
                entry_slot(post.table@[ii].paths@[pi]),
            ),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        post.lemma_slots_view_props();
        let p = pre.table@[ii].paths@[pi].point@;
        let expected = pre.slots_view().insert(p, entry_slot(post.table@[ii].paths@[pi]));
        assert forall|q: ResourceId| post.slots_view().contains_key(q) <==> #[trigger] expected.contains_key(q) by {
            if post.slots_view().contains_key(q) && q != p {
                let (i, j) = choose|i: int, j: int|
                    0 <= i < post.table@.len() && 0 <= j < post.table@[i].paths@.len()
                    && post.table@[i].paths@[j].point@ == q;
                assert(i != ii || j != pi);
                assert(pre.table@[i].paths@[j].point@ == q);
            }
            if expected.contains_key(q) && q != p {
                let (i, j) = choose|i: int, j: int|
                    0 <= i < pre.table@.len() && 0 <= j < pre.table@[i].paths@.len()
                    && pre.table@[i].paths@[j].point@ == q;
                assert(i != ii || j != pi);
                assert(post.table@[i].paths@[j].point@ == q);
            }
        }
        assert forall|q: ResourceId| #[trigger] post.slots_view().contains_key(q)
            implies post.slots_view()[q] == expected[q]
        by {
            if q == p {
                assert(post.table@[ii].paths@[pi].point@ == p);
            } else {
                let (i, j) = choose|i: int, j: int|
                    0 <= i < pre.table@.len() && 0 <= j < pre.table@[i].paths@.len()
                    && pre.table@[i].paths@[j].point@ == q;
                assert(i != ii || j != pi);
                assert(post.table@[i].paths@[j] == pre.table@[i].paths@[j]);
                assert(post.table@[i].paths@[j].point@ == q);
            }
        }
    }

    /// Helper: when path `(ii, pi)` is removed while interface `ii` keeps other paths,
    /// `post.slots_view() =~= pre.slots_view().remove(p)`.
    pub(super) proof fn lemma_slots_view_remove_path(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@.len() > 1,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].paths@ == pre.table@[ii].paths@.remove(pi),
        ensures
            post.slots_view() =~= pre.slots_view().remove(pre.table@[ii].paths@[pi].point@),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        post.lemma_slots_view_props();
        let p = pre.table@[ii].paths@[pi].point@;
        let expected = pre.slots_view().remove(p);
        assert forall|q: ResourceId| post.slots_view().contains_key(q) <==> #[trigger] expected.contains_key(q) by {
            if post.slots_view().contains_key(q) {
                let (i, j) = choose|i: int, j: int|
                    0 <= i < post.table@.len() && 0 <= j < post.table@[i].paths@.len()
                    && post.table@[i].paths@[j].point@ == q;
                if i == ii {
                    let oj = if j < pi { j } else { j + 1 };
                    assert(oj != pi);
                    assert(pre.table@[ii].paths@[oj].point@ == q);
                    assert(q != p);
                } else {
                    assert(pre.table@[i].paths@[j].point@ == q);
                    assert(q != p);
                }
            }
            if expected.contains_key(q) {
                assert(q != p);
                let (i, j) = choose|i: int, j: int|
                    0 <= i < pre.table@.len() && 0 <= j < pre.table@[i].paths@.len()
                    && pre.table@[i].paths@[j].point@ == q;
                if i == ii {
                    assert(j != pi);
                    let nj = if j < pi { j } else { j - 1 };
                    assert(post.table@[ii].paths@[nj].point@ == q);
                } else {
                    assert(post.table@[i].paths@[j].point@ == q);
                }
            }
        }
        assert forall|q: ResourceId| #[trigger] post.slots_view().contains_key(q)
            implies post.slots_view()[q] == expected[q]
        by {
            let (i, j) = choose|i: int, j: int|
                0 <= i < post.table@.len() && 0 <= j < post.table@[i].paths@.len()
                && post.table@[i].paths@[j].point@ == q;
            if i == ii {
                let oj = if j < pi { j } else { j + 1 };
                assert(pre.table@[ii].paths@[oj] == post.table@[ii].paths@[j]);
                assert(pre.table@[ii].paths@[oj].point@ == q);
            } else {
                assert(pre.table@[i].paths@[j] == post.table@[i].paths@[j]);
                assert(pre.table@[i].paths@[j].point@ == q);
            }
        }
    }

    /// Helper: when interface `ii` (holding only path `0`) is removed,
    /// `post.slots_view() =~= pre.slots_view().remove(p)`.
    pub(super) proof fn lemma_slots_view_remove_iface(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            pre.table@[ii].paths@.len() == 1,
            post.table@ == pre.table@.remove(ii),
        ensures
            post.slots_view() =~= pre.slots_view().remove(pre.table@[ii].paths@[0].point@),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        post.lemma_slots_view_props();
        let p = pre.table@[ii].paths@[0].point@;
        let expected = pre.slots_view().remove(p);
        assert forall|q: ResourceId| post.slots_view().contains_key(q) <==> #[trigger] expected.contains_key(q) by {
            if post.slots_view().contains_key(q) {
                let (i, j) = choose|i: int, j: int|
                    0 <= i < post.table@.len() && 0 <= j < post.table@[i].paths@.len()
                    && post.table@[i].paths@[j].point@ == q;
                let oi = if i < ii { i } else { i + 1 };
                assert(oi != ii);
                assert(pre.table@[oi].paths@[j].point@ == q);
                assert(q != p);
            }
            if expected.contains_key(q) {
                assert(q != p);
                let (i, j) = choose|i: int, j: int|
                    0 <= i < pre.table@.len() && 0 <= j < pre.table@[i].paths@.len()
                    && pre.table@[i].paths@[j].point@ == q;
                assert(i != ii);
                let ni = if i < ii { i } else { i - 1 };
                assert(post.table@[ni].paths@[j].point@ == q);
            }
        }
        assert forall|q: ResourceId| #[trigger] post.slots_view().contains_key(q)
            implies post.slots_view()[q] == expected[q]
        by {
            let (i, j) = choose|i: int, j: int|
                0 <= i < post.table@.len() && 0 <= j < post.table@[i].paths@.len()
                && post.table@[i].paths@[j].point@ == q;
            let oi = if i < ii { i } else { i + 1 };
            assert(pre.table@[oi] == post.table@[i]);
            assert(pre.table@[oi].paths@[j].point@ == q);
        }
    }

    /// Bridge: pushing onto an existing idle path refines `Mount`.
    pub(super) proof fn lemma_register_existing_refines(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
        imp_id: u64,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@[pi].active == 0,
            !pre.table@[ii].paths@[pi].faulty,
            pre.table@[ii].paths@[pi].impl_ids@.len() < u64::MAX,
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() && k != pi ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            post.table@[ii].paths@[pi].point@ == pre.table@[ii].paths@[pi].point@,
            post.table@[ii].paths@[pi].impl_ids@ == pre.table@[ii].paths@[pi].impl_ids@.push(imp_id),
            post.table@[ii].paths@[pi].call_gens@ == pre.table@[ii].paths@[pi].call_gens@,
            post.table@[ii].paths@[pi].faulty == pre.table@[ii].paths@[pi].faulty,
        ensures
            reachable(pre.abstraction(), post.abstraction()),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        Self::lemma_slots_view_update_in_place(pre, post, ii, pi);
        let p = pre.table@[ii].paths@[pi].point@;
        lemma_register_existing_reachable(pre.slots_view(), pre.next_gen, p, imp_id);
    }

    /// Bridge: unregistering the top implementation of an idle path with depth > 0 refines
    /// `Unmount`.
    pub(super) proof fn lemma_unregister_pop_refines(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@[pi].active == 0,
            pre.table@[ii].paths@[pi].impl_ids@.len() > 1,
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() && k != pi ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            post.table@[ii].paths@[pi].point@ == pre.table@[ii].paths@[pi].point@,
            post.table@[ii].paths@[pi].impl_ids@ == pre.table@[ii].paths@[pi].impl_ids@.drop_last(),
            post.table@[ii].paths@[pi].call_gens@ == Seq::<Generation>::empty(),
            !post.table@[ii].paths@[pi].faulty,
        ensures
            reachable(pre.abstraction(), post.abstraction()),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        Self::lemma_slots_view_update_in_place(pre, post, ii, pi);
        let p = pre.table@[ii].paths@[pi].point@;
        lemma_unregister_pop_reachable(pre.slots_view(), pre.next_gen, p);
    }

    /// Bridge: unregistering the sole implementation of an idle path refines `Unmount` + `Free`.
    pub(super) proof fn lemma_unregister_remove_path_refines(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@.len() > 1,
            pre.table@[ii].paths@[pi].active == 0,
            pre.table@[ii].paths@[pi].impl_ids@.len() == 1,
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].paths@ == pre.table@[ii].paths@.remove(pi),
        ensures
            reachable(pre.abstraction(), post.abstraction()),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        Self::lemma_slots_view_remove_path(pre, post, ii, pi);
        let p = pre.table@[ii].paths@[pi].point@;
        lemma_unregister_remove_reachable(pre.slots_view(), pre.next_gen, p);
    }

    /// Bridge: unregistering the sole path of an interface refines `Unmount` + `Free`.
    pub(super) proof fn lemma_unregister_remove_iface_refines(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            pre.table@[ii].paths@.len() == 1,
            pre.table@[ii].paths@[0].active == 0,
            pre.table@[ii].paths@[0].impl_ids@.len() == 1,
            post.next_gen == pre.next_gen,
            post.table@ == pre.table@.remove(ii),
        ensures
            reachable(pre.abstraction(), post.abstraction()),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        Self::lemma_slots_view_remove_iface(pre, post, ii);
        let p = pre.table@[ii].paths@[0].point@;
        lemma_unregister_remove_reachable(pre.slots_view(), pre.next_gen, p);
    }

    /// Bridge: entering a call at `(ii, pi)` refines `Lend`.
    pub(super) proof fn lemma_enter_call_refines(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.next_gen < u64::MAX,
            !pre.table@[ii].paths@[pi].faulty,
            pre.table@[ii].paths@[pi].active < u64::MAX,
            post.next_gen == (pre.next_gen + 1) as Generation,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() && k != pi ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            post.table@[ii].paths@[pi].point@ == pre.table@[ii].paths@[pi].point@,
            post.table@[ii].paths@[pi].impl_ids@ == pre.table@[ii].paths@[pi].impl_ids@,
            post.table@[ii].paths@[pi].call_gens@ == pre.table@[ii].paths@[pi].call_gens@.push(pre.next_gen),
            post.table@[ii].paths@[pi].faulty == pre.table@[ii].paths@[pi].faulty,
        ensures
            reachable(pre.abstraction(), post.abstraction()),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        Self::lemma_slots_view_update_in_place(pre, post, ii, pi);
        let p = pre.table@[ii].paths@[pi].point@;
        lemma_enter_call_reachable(pre.slots_view(), pre.next_gen, p);
    }

    /// Bridge: ending a call without fallback refines `Return` or `Expire`.
    pub(super) proof fn lemma_end_call_keep_refines(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
        expired: bool,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@[pi].active > 0,
            pre.table@[ii].paths@[pi].active > 1 || (!pre.table@[ii].paths@[pi].faulty && !expired),
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() && k != pi ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            post.table@[ii].paths@[pi].point@ == pre.table@[ii].paths@[pi].point@,
            post.table@[ii].paths@[pi].impl_ids@ == pre.table@[ii].paths@[pi].impl_ids@,
            post.table@[ii].paths@[pi].call_gens@ == pre.table@[ii].paths@[pi].call_gens@.drop_last(),
            post.table@[ii].paths@[pi].faulty == (pre.table@[ii].paths@[pi].faulty || expired),
        ensures
            reachable(pre.abstraction(), post.abstraction()),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        Self::lemma_slots_view_update_in_place(pre, post, ii, pi);
        let p = pre.table@[ii].paths@[pi].point@;
        lemma_end_call_keep_reachable(pre.slots_view(), pre.next_gen, p, expired);
    }

    /// Bridge: ending the last call with deferred/immediate fallback to a covered implementation
    /// refines `Return` or `Expire`.
    pub(super) proof fn lemma_end_call_pop_refines(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
        expired: bool,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@[pi].active == 1,
            pre.table@[ii].paths@[pi].faulty || expired,
            pre.table@[ii].paths@[pi].impl_ids@.len() > 1,
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() && k != pi ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            post.table@[ii].paths@[pi].point@ == pre.table@[ii].paths@[pi].point@,
            post.table@[ii].paths@[pi].impl_ids@ == pre.table@[ii].paths@[pi].impl_ids@.drop_last(),
            post.table@[ii].paths@[pi].call_gens@ == Seq::<Generation>::empty(),
            !post.table@[ii].paths@[pi].faulty,
        ensures
            reachable(pre.abstraction(), post.abstraction()),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        Self::lemma_slots_view_update_in_place(pre, post, ii, pi);
        let p = pre.table@[ii].paths@[pi].point@;
        lemma_end_call_pop_reachable(pre.slots_view(), pre.next_gen, p, expired);
    }

    /// Bridge: ending the last call with fallback removing an uncovered path (interface remains)
    /// refines `Return`/`Expire` + `Free`.
    pub(super) proof fn lemma_end_call_remove_path_refines(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
        expired: bool,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@.len() > 1,
            pre.table@[ii].paths@[pi].active == 1,
            pre.table@[ii].paths@[pi].faulty || expired,
            pre.table@[ii].paths@[pi].impl_ids@.len() == 1,
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].paths@ == pre.table@[ii].paths@.remove(pi),
        ensures
            reachable(pre.abstraction(), post.abstraction()),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        Self::lemma_slots_view_remove_path(pre, post, ii, pi);
        let p = pre.table@[ii].paths@[pi].point@;
        lemma_end_call_remove_reachable(pre.slots_view(), pre.next_gen, p, expired);
    }

    /// Bridge: ending the last call with fallback removing the last path of an interface refines
    /// `Return`/`Expire` + `Free`.
    pub(super) proof fn lemma_end_call_remove_iface_refines(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        expired: bool,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            pre.table@[ii].paths@.len() == 1,
            pre.table@[ii].paths@[0].active == 1,
            pre.table@[ii].paths@[0].faulty || expired,
            pre.table@[ii].paths@[0].impl_ids@.len() == 1,
            post.next_gen == pre.next_gen,
            post.table@ == pre.table@.remove(ii),
        ensures
            reachable(pre.abstraction(), post.abstraction()),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        pre.lemma_slots_view_props();
        Self::lemma_slots_view_remove_iface(pre, post, ii);
        let p = pre.table@[ii].paths@[0].point@;
        lemma_end_call_remove_reachable(pre.slots_view(), pre.next_gen, p, expired);
    }
}

/// Composition in time (Theorem 4 of `crate::ledger::theorems`) lifted to [`Registry`]:
/// while a call loan `g` is active at mount point `p`, no single ledger transition that keeps `g`
/// live can change the implementation mounted at `p` or destroy `p`.
pub proof fn theorem_registry_composition_in_time<I>(
    r: &Registry<I>,
    next_view: View,
    p: ResourceId,
    g: Generation,
)
    requires
        r.wf(),
        model::next(r.abstraction(), next_view),
        r.abstraction().loans.contains_key(g),
        r.abstraction().loans[g].mount == Some(p),
        next_view.loans.contains_key(g),
    ensures
        next_view.resources.contains_key(p),
        implementation_of(next_view.resources[p]) == implementation_of(r.abstraction().resources[p]),
{
    let pre = r.abstraction();
    r.lemma_abstraction_inv();
    assert(loan_valid(pre, g));
    let idx = choose|i: int| 0 <= i < pre.loans[g].resources.len() && pre.loans[g].resources[i] == p;
    assert(pre.fragments.contains_key((g, p)));
    assert(record_valid(pre, p));
    lemma_next(pre, next_view);
    if !next_view.resources.contains_key(p) {
        lemma_next_has_step(pre, next_view);
        let s = choose|s: Step| #[trigger] step(pre, next_view, s);
        theorems::theorem_isolation(pre, next_view, s);
        assert(fragment_valid(pre, (g, p)));
        lemma_nothing_lent(pre, p);
        assert(false);
    }
    if next_view.resources[p].content != pre.resources[p].content {
        theorems::theorem_composition_in_time_next(pre, next_view, p);
        assert(!next_view.loans.contains_key(g));
    }
}

/// Reclamation (Theorem 5 of `crate::ledger::theorems`) lifted to [`Registry`]:
/// once a call loan `g` ends, no sequence of subsequent registry operations can ever make `g`
/// live again.
pub proof fn theorem_registry_reclamation<I>(
    r0: &Registry<I>,
    r1: &Registry<I>,
    r2: &Registry<I>,
    g: Generation,
)
    requires
        r0.wf(),
        r1.wf(),
        r2.wf(),
        reachable(r0.abstraction(), r1.abstraction()),
        reachable(r1.abstraction(), r2.abstraction()),
        r0.abstraction().loans.contains_key(g),
        !r1.abstraction().loans.contains_key(g),
    ensures
        !r2.abstraction().loans.contains_key(g),
{
    let m0 = r0.abstraction();
    let m1 = r1.abstraction();
    let m2 = r2.abstraction();
    r0.lemma_abstraction_inv();
    assert(loan_valid(m0, g));
    lemma_reachable(m0, m1);
    lemma_reachable(m1, m2);
}

// ===========================================================================
// Layer 3: Binding<T> -> ledger::model::View (including 3-step commit)
// ===========================================================================

impl<T> Binding<T> {
    /// Ledger [`View`] refined by this step-boundary binding: one mount point [`BINDING_POINT`]
    /// holding `serving`, covering `kept` at depth 0 while on trial.
    pub open spec fn abstraction(&self, id: spec_fn(T) -> u64) -> View {
        let on_trial = self.kept_spec() is Some;
        View {
            resources: Map::empty().insert(
                BINDING_POINT,
                ResourceEntry {
                    kind: ResourceKind::MountPoint,
                    quota: MOUNTS,
                    amount: 1,
                    content: Carrier::Frac(WHOLE, Value::Named(id(self.serving_spec()))),
                    lent: Carrier::Unit,
                    assignment: None,
                    deciding: None,
                    depth: if on_trial { 1 } else { 0 },
                    faulty: false,
                },
            ),
            fragments: Map::empty(),
            loans: Map::empty(),
            quotas: Map::empty().insert(MOUNTS, Quota { limit: 1, drawn: 1 }),
            covered: match self.kept_spec() {
                Some(kept) => Map::empty().insert((BINDING_POINT, 0u64), id(kept)),
                None => Map::empty(),
            },
            next: 0,
        }
    }

    /// Every [`Binding`] state satisfies the ledger invariant.
    pub proof fn lemma_abstraction_inv(&self, id: spec_fn(T) -> u64)
        ensures
            inv(self.abstraction(id)),
    {
        let m = self.abstraction(id);
        assert forall|r: ResourceId| #[trigger] m.resources.contains_key(r) implies record_valid(m, r) by {
            assert(r == BINDING_POINT);
            assert(content_parts(m.fragments, BINDING_POINT) =~= Map::empty());
            lemma_combine_empty::<(Generation, ResourceId), Carrier<Value>>();
        }
        assert forall|q: QuotaId| #[trigger] m.quotas.contains_key(q) implies quota_valid(m, q) by {
            assert(q == MOUNTS);
            assert(draws(m.resources, MOUNTS) =~= Map::empty().insert(
                BINDING_POINT,
                Carrier::<()>::Frac(1, ()),
            ));
            lemma_combine_empty::<ResourceId, Carrier<()>>();
            lemma_combine_insert(
                Map::<ResourceId, Carrier<()>>::empty(),
                BINDING_POINT,
                Carrier::<()>::Frac(1, ()),
            );
        }
    }
}

/// [`Binding::new`] refines `Draw` followed by `Mount` from the initial ledger state.
pub proof fn lemma_binding_new_refines<T>(b: &Binding<T>, id: spec_fn(T) -> u64)
    requires
        b.kept_spec().is_none(),
    ensures
        reachable(
            initial(Map::empty().insert(MOUNTS, Quota { limit: 1, drawn: 0 })),
            b.abstraction(id),
        ),
{
    let init = initial(Map::empty().insert(MOUNTS, Quota { limit: 1, drawn: 0 }));
    assert(can_draw(init, MOUNTS, BINDING_POINT, 1));
    let mid = draw(init, MOUNTS, BINDING_POINT, ResourceKind::MountPoint, 1);
    lemma_next_draw(init, MOUNTS, BINDING_POINT, ResourceKind::MountPoint, 1);
    lemma_reachable_next(init, mid);

    assert(can_mount(mid, BINDING_POINT));
    let after = mount(mid, BINDING_POINT, id(b.serving_spec()));
    lemma_next_mount(mid, BINDING_POINT, id(b.serving_spec()));
    lemma_reachable_next(mid, after);

    let post = b.abstraction(id);
    assert(after.resources =~= post.resources);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
    lemma_reachable_trans(init, mid, post);
}

/// [`Binding::prepare`] leaves the serving and kept sides unchanged (0 ledger steps).
pub proof fn lemma_binding_prepare_refines<T>(
    pre: &Binding<T>,
    post: &Binding<T>,
    id: spec_fn(T) -> u64,
)
    requires
        post.serving_spec() == pre.serving_spec(),
        post.kept_spec() == pre.kept_spec(),
    ensures
        reachable(pre.abstraction(id), post.abstraction(id)),
{
    assert(pre.abstraction(id) =~= post.abstraction(id));
    lemma_reachable_refl(pre.abstraction(id));
}

/// [`Binding::switch`] mounts the prepared side over the serving side (1 `Mount` step, or 0 steps
/// when no prepared side is ready).
pub proof fn lemma_binding_switch_refines<T>(
    pre: &Binding<T>,
    post: &Binding<T>,
    id: spec_fn(T) -> u64,
)
    requires
        if pre.kept_spec().is_none() && pre.prepared_spec().is_some() {
            &&& post.serving_spec() == pre.prepared_spec().unwrap()
            &&& post.kept_spec() == Some(pre.serving_spec())
        } else {
            &&& post.serving_spec() == pre.serving_spec()
            &&& post.kept_spec() == pre.kept_spec()
        },
    ensures
        reachable(pre.abstraction(id), post.abstraction(id)),
{
    if pre.kept_spec().is_none() && pre.prepared_spec().is_some() {
        let m0 = pre.abstraction(id);
        let next_impl = id(pre.prepared_spec().unwrap());
        assert(can_mount(m0, BINDING_POINT));
        let m1 = mount(m0, BINDING_POINT, next_impl);
        lemma_next_mount(m0, BINDING_POINT, next_impl);
        let post_m = post.abstraction(id);
        assert(m1.resources =~= post_m.resources);
        assert(m1.covered =~= post_m.covered);
        assert(m1 =~= post_m);
        lemma_reachable_next(m0, post_m);
    } else {
        assert(pre.abstraction(id) =~= post.abstraction(id));
        lemma_reachable_refl(pre.abstraction(id));
    }
}

/// [`Binding::rollback`] unmounts the trial side to reveal `kept` (1 `Unmount` step, or 0 steps
/// when not on trial).
pub proof fn lemma_binding_rollback_refines<T>(
    pre: &Binding<T>,
    post: &Binding<T>,
    id: spec_fn(T) -> u64,
)
    requires
        match pre.kept_spec() {
            Some(kept) => post.serving_spec() == kept && post.kept_spec().is_none(),
            None => post.serving_spec() == pre.serving_spec() && post.kept_spec().is_none(),
        },
    ensures
        reachable(pre.abstraction(id), post.abstraction(id)),
{
    match pre.kept_spec() {
        Some(_kept) => {
            let m0 = pre.abstraction(id);
            assert(can_unmount(m0, BINDING_POINT));
            let m1 = unmount(m0, BINDING_POINT);
            lemma_next_unmount(m0, BINDING_POINT);
            let post_m = post.abstraction(id);
            assert(m1.resources =~= post_m.resources);
            assert(m1.covered =~= post_m.covered);
            assert(m1 =~= post_m);
            lemma_reachable_next(m0, post_m);
        },
        None => {
            assert(pre.abstraction(id) =~= post.abstraction(id));
            lemma_reachable_refl(pre.abstraction(id));
        },
    }
}

/// [`Binding::commit`] retires the kept side via the three-step proof trace
/// `Unmount -> Unmount -> Mount` (leaving `serving` as the sole mounted implementation at depth 0),
/// or 0 steps when not on trial.
pub proof fn lemma_binding_commit_refines<T>(
    pre: &Binding<T>,
    post: &Binding<T>,
    id: spec_fn(T) -> u64,
)
    requires
        post.serving_spec() == pre.serving_spec(),
        post.kept_spec().is_none(),
    ensures
        reachable(pre.abstraction(id), post.abstraction(id)),
{
    if pre.kept_spec().is_some() {
        let m0 = pre.abstraction(id);
        let cur = id(pre.serving_spec());

        // Step 1: unmount the trial side, revealing `kept` at depth 0.
        assert(can_unmount(m0, BINDING_POINT));
        let m1 = unmount(m0, BINDING_POINT);
        lemma_next_unmount(m0, BINDING_POINT);
        lemma_reachable_next(m0, m1);

        // Step 2: unmount `kept`, leaving the mount point empty (`Excl(Undefined)`).
        assert(can_unmount(m1, BINDING_POINT));
        let m2 = unmount(m1, BINDING_POINT);
        lemma_next_unmount(m1, BINDING_POINT);
        lemma_reachable_next(m1, m2);

        // Step 3: mount `serving` alone at depth 0.
        assert(can_mount(m2, BINDING_POINT));
        let m3 = mount(m2, BINDING_POINT, cur);
        lemma_next_mount(m2, BINDING_POINT, cur);
        lemma_reachable_next(m2, m3);

        let post_m = post.abstraction(id);
        assert(m3.resources =~= post_m.resources);
        assert(m3.covered =~= post_m.covered);
        assert(m3 =~= post_m);

        lemma_reachable_trans(m0, m1, m2);
        lemma_reachable_trans(m0, m2, post_m);
    } else {
        assert(pre.abstraction(id) =~= post.abstraction(id));
        lemma_reachable_refl(pre.abstraction(id));
    }
}

} // verus!
