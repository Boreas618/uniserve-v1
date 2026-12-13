//! Refinement of [`DeviceStorage`] to the permission ledger model ([`crate::ledger::model`]).
//!
//! Each storage managed by [`DeviceStorage`] is a single [`ResourceKind::Page`] resource drawn from
//! the quota of its location (`location as QuotaId`), with per-deployment and calibrated whole-GPU
//! byte budgets continuing to be enforced by [`SpecDeviceStorage::quota_bound`] and
//! [`SpecDeviceStorage::device_bound`] (property S1).
//!
//! Ownership of a storage maps directly to the ledger's fractional permission algebra:
//! - A pending allocation (`StorageState::Allocating`) or an unowned private storage (`writer ==
//!   None`) is held whole by the core (`Carrier::Excl`, nothing lent).
//! - An allocated storage granted to worker `p` (`StorageState::Allocated(StorageHolder::Proc(p))`)
//!   or a retained `Private` tensor with active writer `p` is lent whole (`PermissionMode::Whole`,
//!   `Lifetime::Completion`) to `writer_holder(p)`.
//! - A retained `Shared` (read-only) storage is published (`Carrier::Frac(WHOLE, Value::Named(s))`)
//!   and lends one unit share (`PermissionMode::Share`, `Lifetime::Completion`) to `epoch_holder(ep)` for each
//!   epoch `ep` that retains at least one tensor lying in `s`.
//! - Fencing a dead writer (`spec_shoot_done` / `spec_fenced`, or taking over from a fenced dead
//!   writer in `spec_get` / `spec_promote`) ends its `Lifetime::Completion` whole-loan via
//!   `Step::End { status: Some(0) }` using process-exit evidence (`!pre.procs[w].alive`).
//! - Size updates from requested to observed bytes (`Allocated`, `AllocatedBatch`, `Derived`,
//!   `Relocate`) always occur while the storage is `StorageState::Allocating`, strictly before its
//!   first loan is lent ([`theorem_size_update_before_first_loan`]); even in a byte-weighted quota
//!   view, resizing an unlent `Excl` resource refines `Free -> Draw`
//!   ([`lemma_unlent_resize_free_draw`]).
//!
//! The proof is structured in two layers so Verus verifies every transition at default `rlimit`:
//! 1. **Layer 1 (`StorageSlot` map -> `ledger::model::View`)**: characterizes the ledger view,
//!    proves `slots_inv ==> model::inv`, proves the nine atomic ledger steps, and composes them
//!    into a general multi-storage transition theorem ([`lemma_slots_transition`]).
//! 2. **Layer 2 (`SpecDeviceStorage` + `StorageLedger` -> `StorageSlot` map)**: projects every
//!    `DeviceStorage` state into its permission shapes, proves every operation of `spec_next` and
//!    every `DeviceStorage::take` step refines `model::reachable`, and lifts the ledger's
//!    isolation, reclamation, and fencing theorems onto `DeviceStorage`.

use vstd::prelude::*;

use crate::ledger::QuotaId;
use crate::ledger::algebra::*;
use crate::ledger::model::View;
use crate::ledger::model::{self, *};
use crate::ledger::theorems::{self, completes, ended_lease};
use vstd::prelude::View as _;

use super::actions::spec_take;
use super::spec::*;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::set_lib::range_set_properties,
    vstd::seq_lib::group_seq_properties,
};

// ===========================================================================
// Layer 1: StorageSlot map -> ledger::model::View
// ===========================================================================

/// Exclusive upper bound of `u32` location ids cast to `QuotaId`.
pub const LOCATION_QUOTA_BOUND: QuotaId = 0x1_0000_0000;

/// Set of all per-location quotas (`0 .. 2^32`). Fixed across all transitions so `m.quotas.dom()`
/// and every `Quota::limit` remain constant as required by `ledger::model::next`.
pub open spec fn all_location_quotas() -> Set<QuotaId> {
    Set::<QuotaId>::range(0, LOCATION_QUOTA_BOUND)
}

/// Ledger holder identity for a writing worker process `p`.
pub open spec fn writer_holder(p: ProcId) -> Holder {
    Holder::Backend(p)
}

/// Ledger holder identity for a retaining epoch `ep` of a read-only storage.
pub open spec fn epoch_holder(ep: EpochId) -> Holder {
    Holder::Implementation(ep)
}

/// Abstract ledger state of one storage resource, carrying the exact loan generations currently
/// live on it.
pub ghost enum SlotState {
    /// Held whole by the core with nothing lent (`content = Excl(content)`, `lent = Unit`).
    Idle { content: Value },
    /// Lent whole (`PermissionMode::Whole`, `Lifetime::Completion`) to `writer_holder(writer)` under loan
    /// generation `loan`.
    Exclusive { writer: ProcId, loan: Generation, content: Value },
    /// Published read-only (`Frac(WHOLE, Named(s))`), with one `PermissionMode::Share` (`Lifetime::Completion`)
    /// loan per retaining epoch `ep -> gen`.
    Shared { owner: DeploymentId, epochs: Map<EpochId, Generation> },
}

/// One storage entry in Layer 1: its physical location quota and its permission state.
pub ghost struct StorageSlot {
    pub location: LocationId,
    pub state: SlotState,
}

/// Pure permission shape of one storage (without loan generations or `Idle` content value).
pub ghost enum SlotShape {
    /// Unlent whole owned by the core (`Allocating`, or `Retained` `Private` with `writer == None`).
    Idle,
    /// Lent whole to `writer` (`Allocated(Proc(w))`, or `Retained` `Private` with `writer == Some(w)`).
    Exclusive(ProcId),
    /// Published read-only (`Retained` `Shared`), with one share per retaining epoch in `epochs`.
    Shared { owner: DeploymentId, epochs: Set<EpochId> },
}

/// Physical location and pure permission shape of one storage.
pub ghost struct StorageShape {
    pub location: LocationId,
    pub shape: SlotShape,
}

/// Whether `slot` matches `shape` (ignoring loan generations and `Idle` content value).
pub open spec fn matches_shape(slot: StorageSlot, shape: StorageShape) -> bool {
    &&& slot.location == shape.location
    &&& match (slot.state, shape.shape) {
        (SlotState::Idle { .. }, SlotShape::Idle) => true,
        (SlotState::Exclusive { writer: w1, .. }, SlotShape::Exclusive(w2)) => w1 == w2,
        (
            SlotState::Shared { owner: o1, epochs: e1 },
            SlotShape::Shared { owner: o2, epochs: e2 },
        ) => o1 == o2 && e1.dom() == e2,
        _ => false,
    }
}

/// Whether every storage in `slots` matches `shapes` and their domains coincide.
pub open spec fn matches_all(
    slots: Map<ResourceId, StorageSlot>,
    shapes: Map<ResourceId, StorageShape>,
) -> bool {
    &&& slots.dom() == shapes.dom()
    &&& forall|s: ResourceId| #[trigger] slots.contains_key(s) ==> matches_shape(slots[s], shapes[s])
}

/// Whether `slot` currently holds a live loan of generation `g`.
pub open spec fn slot_has_loan(slot: StorageSlot, g: Generation) -> bool {
    match slot.state {
        SlotState::Idle { .. } => false,
        SlotState::Exclusive { loan, .. } => loan == g,
        SlotState::Shared { epochs, .. } =>
            exists|ep: EpochId| #[trigger] epochs.contains_key(ep) && epochs[ep] == g,
    }
}

/// The storage whose live loans include generation `g`.
pub open spec fn loan_owner(slots: Map<ResourceId, StorageSlot>, g: Generation) -> ResourceId {
    choose|s: ResourceId| #[trigger] slots.contains_key(s) && slot_has_loan(slots[s], g)
}

/// The retaining epoch whose share loan on a `Shared` slot has generation `g`.
pub open spec fn loan_epoch(epochs: Map<EpochId, Generation>, g: Generation) -> EpochId {
    choose|ep: EpochId| #[trigger] epochs.contains_key(ep) && epochs[ep] == g
}

/// Holder of live loan `g` on `slot`.
pub open spec fn loan_holder(slot: StorageSlot, g: Generation) -> Holder {
    match slot.state {
        SlotState::Exclusive { writer, .. } => writer_holder(writer),
        SlotState::Shared { epochs, .. } => epoch_holder(loan_epoch(epochs, g)),
        SlotState::Idle { .. } => Holder::Core,
    }
}

/// PermissionMode mode of live loan `g` on `slot`.
pub open spec fn loan_access(slot: StorageSlot) -> PermissionMode {
    match slot.state {
        SlotState::Exclusive { .. } => PermissionMode::Whole,
        SlotState::Shared { .. } => PermissionMode::Share,
        SlotState::Idle { .. } => PermissionMode::Whole,
    }
}

/// Permission element of live loan `g` on storage `s` with `slot`.
pub open spec fn loan_element(s: ResourceId, slot: StorageSlot) -> Carrier<Value> {
    match slot.state {
        SlotState::Exclusive { content, .. } => Carrier::Excl(content),
        SlotState::Shared { .. } => Carrier::Frac(1, Value::Named(s)),
        SlotState::Idle { .. } => Carrier::Unit,
    }
}

/// Authoritative ledger record of storage `s` with `slot`.
pub open spec fn slot_record(s: ResourceId, slot: StorageSlot) -> ResourceEntry {
    let (content, lent) = match slot.state {
        SlotState::Idle { content } => (Carrier::Excl(content), Carrier::Unit),
        SlotState::Exclusive { content, .. } => (Carrier::Excl(content), Carrier::Excl(content)),
        SlotState::Shared { epochs, .. } => (
            Carrier::Frac(WHOLE, Value::Named(s)),
            if epochs.dom().len() == 0 {
                Carrier::Unit
            } else {
                Carrier::Frac(epochs.dom().len() as u64, Value::Named(s))
            },
        ),
    };
    ResourceEntry {
        kind: ResourceKind::Page,
        quota: slot.location as QuotaId,
        amount: 1,
        content,
        lent,
        assignment: None,
        deciding: None,
        depth: 0,
        faulty: false,
    }
}

/// Storages drawn from location quota `q`.
pub open spec fn slots_at(slots: Map<ResourceId, StorageSlot>, q: QuotaId) -> Set<ResourceId> {
    slots.dom().filter(|s: ResourceId| (slots[s].location as QuotaId) == q)
}

/// Whether an `Idle` or `Exclusive` content value belongs to storage `s`.
pub open spec fn slot_content_ok(s: ResourceId, content: Value) -> bool {
    content == Value::Undefined || content == Value::Written || content == Value::Named(s)
}

/// Layer-1 invariant on `(slots, next)`: bounded storage count, all live generations `< next`,
/// valid per-storage content, and pairwise-distinct generations within each shared slot and across
/// distinct storages.
pub open spec fn slots_inv(slots: Map<ResourceId, StorageSlot>, next: Generation) -> bool {
    &&& slots.dom().len() <= u64::MAX
    &&& forall|s: ResourceId| #[trigger] slots.contains_key(s) ==> match slots[s].state {
        SlotState::Idle { content } => slot_content_ok(s, content),
        SlotState::Exclusive { loan, content, .. } => loan < next && slot_content_ok(s, content),
        SlotState::Shared { epochs, .. } => {
            &&& epochs.dom().len() <= WHOLE
            &&& forall|ep: EpochId| #[trigger] epochs.contains_key(ep) ==> epochs[ep] < next
            &&& forall|ep1: EpochId, ep2: EpochId|
                #[trigger] epochs.contains_key(ep1) && #[trigger] epochs.contains_key(ep2)
                && ep1 != ep2
                    ==> epochs[ep1] != epochs[ep2]
        }
    }
    &&& forall|s1: ResourceId, s2: ResourceId, g: Generation|
        #[trigger] slots.contains_key(s1) && #[trigger] slots.contains_key(s2)
        && s1 != s2
        && #[trigger] slot_has_loan(slots[s1], g)
            ==> !slot_has_loan(slots[s2], g)
}

/// Ledger [`View`] induced by `(slots, next)`.
pub open spec fn abstraction_of(slots: Map<ResourceId, StorageSlot>, next: Generation) -> View {
    let loans_dom = Set::<Generation>::range(0, next).filter(
        |g: Generation| exists|s: ResourceId| #[trigger] slots.contains_key(s) && slot_has_loan(slots[s], g),
    );
    let frags_dom = loans_dom.map_by(
        |g: Generation| (g, loan_owner(slots, g)),
        |k: (Generation, ResourceId)| k.0,
    );
    View {
        resources: Map::new(slots.dom(), |s: ResourceId| slot_record(s, slots[s])),
        fragments: Map::new(
            frags_dom,
            |k: (Generation, ResourceId)| {
                let sl = slots[k.1];
                Permission {
                    resource: k.1,
                    access: loan_access(sl),
                    element: loan_element(k.1, sl),
                    term: Lifetime::Completion,
                    holder: loan_holder(sl, k.0),
                    generation: k.0,
                }
            },
        ),
        loans: Map::new(
            loans_dom,
            |g: Generation| {
                let s = loan_owner(slots, g);
                LeaseView {
                    holder: loan_holder(slots[s], g),
                    term: Lifetime::Completion,
                    resources: seq![s],
                    mount: None,
                }
            },
        ),
        quotas: Map::new(
            all_location_quotas(),
            |q: QuotaId| Quota {
                limit: u64::MAX,
                drawn: slots_at(slots, q).len() as u64,
            },
        ),
        covered: Map::empty(),
        next,
    }
}

/// Helper: uniqueness of `loan_owner`.
proof fn lemma_loan_owner(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
    g: Generation,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slot_has_loan(slots[s], g),
    ensures
        loan_owner(slots, g) == s,
        g < next,
{
    match slots[s].state {
        SlotState::Idle { .. } => {}
        SlotState::Exclusive { .. } => {}
        SlotState::Shared { epochs, .. } => {
            let ep = choose|ep: EpochId| #[trigger] epochs.contains_key(ep) && epochs[ep] == g;
            assert(epochs[ep] < next);
        }
    }
    let owner = loan_owner(slots, g);
    assert(slots.contains_key(owner) && slot_has_loan(slots[owner], g));
    if owner != s {
        assert(!slot_has_loan(slots[owner], g));
    }
}

/// Helper: uniqueness of `loan_epoch`.
proof fn lemma_loan_epoch(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
    ep: EpochId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slots[s].state is Shared,
        slots[s].state->epochs.contains_key(ep),
    ensures
        ({
            let epochs = slots[s].state->epochs;
            let g = epochs[ep];
            &&& slot_has_loan(slots[s], g)
            &&& loan_epoch(epochs, g) == ep
            &&& loan_holder(slots[s], g) == epoch_holder(ep)
            &&& loan_owner(slots, g) == s
            &&& g < next
        }),
{
    let epochs = slots[s].state->epochs;
    let g = epochs[ep];
    assert(slot_has_loan(slots[s], g));
    let ep2 = loan_epoch(epochs, g);
    assert(epochs.contains_key(ep2) && epochs[ep2] == g);
    if ep2 != ep {
        assert(epochs[ep2] != epochs[ep]);
    }
    lemma_loan_owner(slots, next, s, g);
}

/// Characterizes all maps of [`abstraction_of`] under [`slots_inv`].
proof fn lemma_abstraction_of_facts(slots: Map<ResourceId, StorageSlot>, next: Generation)
    requires
        slots_inv(slots, next),
    ensures
        ({
            let m = abstraction_of(slots, next);
            &&& m.resources.dom() == slots.dom()
            &&& forall|s: ResourceId| #[trigger] slots.contains_key(s) ==>
                m.resources[s] == slot_record(s, slots[s])
            &&& forall|g: Generation| #[trigger] m.loans.contains_key(g) <==>
                exists|s: ResourceId| #[trigger] slots.contains_key(s) && slot_has_loan(slots[s], g)
            &&& forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) <==> (
                slots.contains_key(k.1) && slot_has_loan(slots[k.1], k.0))
            &&& forall|s: ResourceId, g: Generation|
                #[trigger] slots.contains_key(s) && #[trigger] slot_has_loan(slots[s], g) ==> {
                    &&& m.loans.contains_key(g)
                    &&& m.fragments.contains_key((g, s))
                    &&& m.loans[g] == LeaseView {
                        holder: loan_holder(slots[s], g),
                        term: Lifetime::Completion,
                        resources: seq![s],
                        mount: None,
                    }
                    &&& m.fragments[(g, s)] == Permission {
                        resource: s,
                        access: loan_access(slots[s]),
                        element: loan_element(s, slots[s]),
                        term: Lifetime::Completion,
                        holder: loan_holder(slots[s], g),
                        generation: g,
                    }
                }
            &&& forall|q: QuotaId| #[trigger] m.quotas.contains_key(q) <==> q < LOCATION_QUOTA_BOUND
            &&& forall|q: QuotaId| q < LOCATION_QUOTA_BOUND ==>
                #[trigger] m.quotas[q] == Quota {
                    limit: u64::MAX,
                    drawn: slots_at(slots, q).len() as u64,
                }
            &&& m.covered == Map::<(ResourceId, u64), u64>::empty()
            &&& m.next == next
        }),
{
    broadcast use vstd::set_lib::range_set_properties;
    broadcast use Set::lemma_map_by_contains;

    let m = abstraction_of(slots, next);
    let loans_dom = Set::<Generation>::range(0, next).filter(
        |g: Generation| exists|s: ResourceId| #[trigger] slots.contains_key(s) && slot_has_loan(slots[s], g),
    );
    assert forall|g: Generation| #[trigger] m.loans.contains_key(g) <==>
        exists|s: ResourceId| #[trigger] slots.contains_key(s) && slot_has_loan(slots[s], g)
    by {
        if exists|s: ResourceId| #[trigger] slots.contains_key(s) && slot_has_loan(slots[s], g) {
            let s = choose|s: ResourceId| #[trigger] slots.contains_key(s) && slot_has_loan(slots[s], g);
            lemma_loan_owner(slots, next, s, g);
            assert(Set::<Generation>::range(0, next).contains(g));
            assert(loans_dom.contains(g));
        }
    }
    assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) <==> (
        slots.contains_key(k.1) && slot_has_loan(slots[k.1], k.0))
    by {
        if m.fragments.contains_key(k) {
            assert(loans_dom.contains(k.0));
            let s = loan_owner(slots, k.0);
            assert(k == (k.0, s));
            assert(slots.contains_key(s) && slot_has_loan(slots[s], k.0));
        }
        if slots.contains_key(k.1) && slot_has_loan(slots[k.1], k.0) {
            lemma_loan_owner(slots, next, k.1, k.0);
            assert(loans_dom.contains(k.0));
            assert(loan_owner(slots, k.0) == k.1);
        }
    }
    assert forall|s: ResourceId, g: Generation|
        #[trigger] slots.contains_key(s) && #[trigger] slot_has_loan(slots[s], g)
    implies {
        &&& m.loans.contains_key(g)
        &&& m.fragments.contains_key((g, s))
        &&& m.loans[g] == LeaseView {
            holder: loan_holder(slots[s], g),
            term: Lifetime::Completion,
            resources: seq![s],
            mount: None,
        }
        &&& m.fragments[(g, s)] == Permission {
            resource: s,
            access: loan_access(slots[s]),
            element: loan_element(s, slots[s]),
            term: Lifetime::Completion,
            holder: loan_holder(slots[s], g),
            generation: g,
        }
    } by {
        lemma_loan_owner(slots, next, s, g);
    }
}

/// Combining `dom.len()` unit draws gives `drawn_element(dom.len() as u64)`.
proof fn lemma_unit_draws(dom: Set<ResourceId>)
    requires
        dom.len() <= u64::MAX,
    ensures
        big_op(Map::new(dom, |_s: ResourceId| Carrier::<()>::Frac(1, ())))
            == drawn_element(dom.len() as u64),
    decreases dom.len(),
{
    let parts = Map::new(dom, |_s: ResourceId| Carrier::<()>::Frac(1, ()));
    if dom.is_empty() {
        assert(parts =~= Map::<ResourceId, Carrier<()>>::empty());
        lemma_combine_empty::<ResourceId, Carrier<()>>();
    } else {
        let s0 = dom.choose();
        let rest = dom.remove(s0);
        lemma_unit_draws(rest);
        let rest_parts = Map::new(rest, |_s: ResourceId| Carrier::<()>::Frac(1, ()));
        assert(parts =~= rest_parts.insert(s0, Carrier::<()>::Frac(1, ())));
        lemma_combine_insert(rest_parts, s0, Carrier::<()>::Frac(1, ()));
    }
}

/// Combining `dom.len()` unit shares of `Named(s)` gives `Frac(dom.len(), Named(s))` (or `Unit`).
proof fn lemma_unit_shares(dom: Set<(Generation, ResourceId)>, s: ResourceId)
    requires
        dom.len() <= WHOLE,
    ensures
        big_op(Map::new(dom, |_k: (Generation, ResourceId)| Carrier::Frac(1, Value::Named(s))))
            == if dom.len() == 0 {
                Carrier::Unit
            } else {
                Carrier::Frac(dom.len() as u64, Value::Named(s))
            },
    decreases dom.len(),
{
    let parts = Map::new(dom, |_k: (Generation, ResourceId)| Carrier::Frac(1, Value::Named(s)));
    if dom.is_empty() {
        assert(parts =~= Map::<(Generation, ResourceId), Carrier<Value>>::empty());
        lemma_combine_empty::<(Generation, ResourceId), Carrier<Value>>();
    } else {
        let k0 = dom.choose();
        let rest = dom.remove(k0);
        lemma_unit_shares(rest, s);
        let rest_parts = Map::new(rest, |_k: (Generation, ResourceId)| Carrier::Frac(1, Value::Named(s)));
        assert(parts =~= rest_parts.insert(k0, Carrier::Frac(1, Value::Named(s))));
        lemma_combine_insert(rest_parts, k0, Carrier::Frac(1, Value::Named(s)));
    }
}

/// Bijection cardinality: an injective map `epochs: Map<EpochId, Generation>` has the same
/// cardinality as its image set `{(epochs[ep], s)}`.
proof fn lemma_epoch_frag_dom_len(epochs: Map<EpochId, Generation>, s: ResourceId)
    requires
        forall|e1: EpochId, e2: EpochId|
            #[trigger] epochs.contains_key(e1) && #[trigger] epochs.contains_key(e2) && e1 != e2
                ==> epochs[e1] != epochs[e2],
    ensures
        ({
            let fdom = epochs.dom().map(|ep: EpochId| (epochs[ep], s));
            &&& fdom.len() == epochs.dom().len()
            &&& forall|k: (Generation, ResourceId)| #[trigger] fdom.contains(k) <==> (
                k.1 == s && exists|ep: EpochId| #[trigger] epochs.contains_key(ep) && epochs[ep] == k.0)
        }),
    decreases epochs.dom().len(),
{
    let fdom = epochs.dom().map(|ep: EpochId| (epochs[ep], s));
    assert forall|k: (Generation, ResourceId)| #[trigger] fdom.contains(k) <==> (
        k.1 == s && exists|ep: EpochId| #[trigger] epochs.contains_key(ep) && epochs[ep] == k.0)
    by {
        if fdom.contains(k) {
            let ep = choose|ep: EpochId| epochs.dom().contains(ep) && k == (epochs[ep], s);
            assert(epochs.contains_key(ep) && epochs[ep] == k.0);
        }
        if k.1 == s && exists|ep: EpochId| #[trigger] epochs.contains_key(ep) && epochs[ep] == k.0 {
            let ep = choose|ep: EpochId| #[trigger] epochs.contains_key(ep) && epochs[ep] == k.0;
            assert(epochs.dom().contains(ep));
            assert((epochs[ep], s) == k);
        }
    }
    if epochs.dom().is_empty() {
        assert(fdom =~= Set::<(Generation, ResourceId)>::empty());
    } else {
        let ep0 = epochs.dom().choose();
        let rest = epochs.remove(ep0);
        assert forall|e1: EpochId, e2: EpochId|
            #[trigger] rest.contains_key(e1) && #[trigger] rest.contains_key(e2) && e1 != e2
        implies rest[e1] != rest[e2] by {
            assert(epochs.contains_key(e1) && epochs.contains_key(e2));
        }
        lemma_epoch_frag_dom_len(rest, s);
        let rdom = rest.dom().map(|ep: EpochId| (rest[ep], s));
        let k0 = (epochs[ep0], s);
        assert(!rdom.contains(k0)) by {
            if rdom.contains(k0) {
                let ep1 = choose|ep1: EpochId| #[trigger] rest.contains_key(ep1) && rest[ep1] == k0.0;
                assert(ep1 != ep0);
                assert(epochs[ep1] == epochs[ep0]);
            }
        }
        assert(fdom =~= rdom.insert(k0)) by {
            assert forall|k: (Generation, ResourceId)| fdom.contains(k) <==> rdom.insert(k0).contains(k) by {
                if fdom.contains(k) {
                    let ep = choose|ep: EpochId| #[trigger] epochs.contains_key(ep) && epochs[ep] == k.0;
                    if ep != ep0 {
                        assert(rest.contains_key(ep) && rest[ep] == k.0);
                        assert(rdom.contains(k));
                    } else {
                        assert(k == k0);
                    }
                }
                if rdom.contains(k) {
                    let ep = choose|ep: EpochId| #[trigger] rest.contains_key(ep) && rest[ep] == k.0;
                    assert(epochs.contains_key(ep) && epochs[ep] == k.0);
                }
            }
        }
    }
}

/// **Layer-1 invariant bridge**: [`slots_inv`] implies `ledger::model::inv`.
pub proof fn lemma_slots_abstraction_inv(slots: Map<ResourceId, StorageSlot>, next: Generation)
    requires
        slots_inv(slots, next),
    ensures
        model::inv(abstraction_of(slots, next)),
{
    let m = abstraction_of(slots, next);
    lemma_abstraction_of_facts(slots, next);
    assert forall|s: ResourceId| #[trigger] m.resources.contains_key(s) implies record_valid(m, s) by {
        let sl = slots[s];
        let parts = content_parts(m.fragments, s);
        assert((sl.location as QuotaId) < LOCATION_QUOTA_BOUND);
        assert(m.quotas.contains_key(sl.location as QuotaId));
        match sl.state {
            SlotState::Idle { .. } => {
                assert(parts =~= Map::<(Generation, ResourceId), Carrier<Value>>::empty());
                lemma_combine_empty::<(Generation, ResourceId), Carrier<Value>>();
            }
            SlotState::Exclusive { loan, content, .. } => {
                assert(slot_has_loan(sl, loan));
                let k = (loan, s);
                assert(parts =~= Map::<(Generation, ResourceId), Carrier<Value>>::empty()
                    .insert(k, Carrier::Excl(content))) by {
                    assert forall|k2: (Generation, ResourceId)|
                        parts.contains_key(k2) <==> k2 == k
                    by {
                        if parts.contains_key(k2) {
                            assert(m.fragments.contains_key(k2));
                            assert(slot_has_loan(sl, k2.0));
                        }
                    }
                }
                lemma_combine_empty::<(Generation, ResourceId), Carrier<Value>>();
                lemma_combine_insert(
                    Map::<(Generation, ResourceId), Carrier<Value>>::empty(),
                    k,
                    Carrier::Excl(content),
                );
            }
            SlotState::Shared { epochs, .. } => {
                lemma_epoch_frag_dom_len(epochs, s);
                let fdom = epochs.dom().map(|ep: EpochId| (epochs[ep], s));
                assert(parts =~= Map::new(fdom, |_k: (Generation, ResourceId)| Carrier::Frac(1, Value::Named(s)))) by {
                    assert forall|k2: (Generation, ResourceId)|
                        parts.contains_key(k2) <==> fdom.contains(k2)
                    by {
                        if parts.contains_key(k2) {
                            assert(m.fragments.contains_key(k2));
                            assert(slot_has_loan(sl, k2.0));
                        }
                        if fdom.contains(k2) {
                            let ep = choose|ep: EpochId| #[trigger] epochs.contains_key(ep) && epochs[ep] == k2.0;
                            assert(slot_has_loan(sl, k2.0));
                            assert(m.fragments.contains_key(k2));
                        }
                    }
                    assert forall|k2: (Generation, ResourceId)| #[trigger] parts.contains_key(k2)
                        implies parts[k2] == Carrier::Frac(1, Value::Named(s))
                    by {}
                }
                lemma_unit_shares(fdom, s);
            }
        }
        assert forall|g: Generation| #[trigger]
            m.fragments.contains_key((g, s)) && m.fragments[(g, s)].access == PermissionMode::Assign
        implies m.resources[s].deciding == Some(g) by {}
    }
    assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k)
        implies fragment_valid(m, k)
    by {
        assert(slots.contains_key(k.1) && slot_has_loan(slots[k.1], k.0));
        assert(m.loans[k.0].resources == seq![k.1]);
        assert(m.loans[k.0].resources[0] == k.1);
    }
    assert forall|g: Generation| #[trigger] m.loans.contains_key(g) implies loan_valid(m, g) by {
        let s = choose|s: ResourceId| #[trigger] slots.contains_key(s) && slot_has_loan(slots[s], g);
        lemma_loan_owner(slots, next, s, g);
        assert(m.loans[g].resources == seq![s]);
        assert(m.fragments.contains_key((g, s)));
        assert forall|i: int| 0 <= i < m.loans[g].resources.len() implies m.fragments.contains_key(
            (g, #[trigger] m.loans[g].resources[i]),
        ) by {
            assert(i == 0);
        }
    }
    assert forall|q: QuotaId| #[trigger] m.quotas.contains_key(q) implies quota_valid(m, q) by {
        let at_q = slots_at(slots, q);
        vstd::set_lib::lemma_len_subset(at_q, slots.dom());
        assert(at_q.len() <= u64::MAX);
        assert(draws(m.resources, q) =~= Map::new(at_q, |_s: ResourceId| Carrier::<()>::Frac(1, ())));
        lemma_unit_draws(at_q);
    }
}

// ---------------------------------------------------------------------------
// Layer 1: Nine atomic ledger step lemmas
// ---------------------------------------------------------------------------

/// Atomic step 1: `Draw(loc, s, Page, 1)` inserts fresh `Idle { Undefined }` storage `s`.
proof fn lemma_slots_draw(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
    loc: LocationId,
)
    requires
        slots_inv(slots, next),
        !slots.contains_key(s),
        slots.dom().len() < u64::MAX,
    ensures
        ({
            let post_slots = slots.insert(s, StorageSlot {
                location: loc,
                state: SlotState::Idle { content: Value::Undefined },
            });
            &&& slots_inv(post_slots, next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let post_slots = slots.insert(s, StorageSlot {
        location: loc,
        state: SlotState::Idle { content: Value::Undefined },
    });
    assert(post_slots.dom() =~= slots.dom().insert(s));
    assert(slots_inv(post_slots, next)) by {
        assert forall|s1: ResourceId, s2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(s1) && #[trigger] post_slots.contains_key(s2)
            && s1 != s2 && #[trigger] slot_has_loan(post_slots[s1], g)
        implies !slot_has_loan(post_slots[s2], g) by {
            assert(s1 != s);
            if s2 != s {
                assert(slots.contains_key(s1) && slots.contains_key(s2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    let q = loc as QuotaId;
    assert(q < LOCATION_QUOTA_BOUND);
    vstd::set_lib::lemma_len_subset(slots_at(slots, q), slots.dom());
    assert(can_draw(pre, q, s, 1));
    let after = draw(pre, q, s, ResourceKind::Page, 1);
    lemma_next_draw(pre, q, s, ResourceKind::Page, 1);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == s {
                assert(!slot_has_loan(post_slots[s], k.0));
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if post.loans.contains_key(g) {
                let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g);
                assert(s0 != s);
                assert(slots.contains_key(s0) && slot_has_loan(slots[s0], g));
            }
            if after.loans.contains_key(g) {
                let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
                assert(post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
            assert(s0 != s);
            assert(post_slots[s0] == slots[s0]);
        }
    }
    assert(after.quotas =~= post.quotas) by {
        assert forall|q2: QuotaId| q2 < LOCATION_QUOTA_BOUND implies
            #[trigger] after.quotas[q2] == post.quotas[q2]
        by {
            if q2 == q {
                assert(!slots_at(slots, q).contains(s));
                assert(slots_at(post_slots, q) =~= slots_at(slots, q).insert(s));
            } else {
                assert(slots_at(post_slots, q2) =~= slots_at(slots, q2));
            }
        }
    }
    assert(after =~= post);
}

/// Atomic step 2: `Free(s)` removes an `Idle` storage `s`.
proof fn lemma_slots_free(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slots[s].state is Idle,
    ensures
        ({
            let post_slots = slots.remove(s);
            &&& slots_inv(post_slots, next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let post_slots = slots.remove(s);
    assert(post_slots.dom() =~= slots.dom().remove(s));
    assert(slots_inv(post_slots, next)) by {
        assert forall|s1: ResourceId, s2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(s1) && #[trigger] post_slots.contains_key(s2)
            && s1 != s2 && #[trigger] slot_has_loan(post_slots[s1], g)
        implies !slot_has_loan(post_slots[s2], g) by {
            assert(slots.contains_key(s1) && slots.contains_key(s2));
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    let q = slots[s].location as QuotaId;
    assert(q < LOCATION_QUOTA_BOUND);
    assert(can_free(pre, s));
    let after = free(pre, s);
    lemma_next_free(pre, s);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == s {
                assert(!slot_has_loan(slots[s], k.0));
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if after.loans.contains_key(g) {
                let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
                assert(s0 != s);
                assert(post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g));
            }
            if post.loans.contains_key(g) {
                let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g);
                assert(slots.contains_key(s0) && slot_has_loan(slots[s0], g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g);
            assert(slots.contains_key(s0) && slots[s0] == post_slots[s0]);
        }
    }
    assert(after.quotas =~= post.quotas) by {
        assert forall|q2: QuotaId| q2 < LOCATION_QUOTA_BOUND implies
            #[trigger] after.quotas[q2] == post.quotas[q2]
        by {
            if q2 == q {
                vstd::set_lib::lemma_len_subset(slots_at(slots, q), slots.dom());
                assert(slots_at(slots, q).contains(s));
                assert(slots_at(post_slots, q) =~= slots_at(slots, q).remove(s));
            } else {
                assert(slots_at(post_slots, q2) =~= slots_at(slots, q2));
            }
        }
    }
    assert(after =~= post);
}

/// Helper: updating `slots[s]` without changing `location` preserves `slots_at` for every quota.
proof fn lemma_slots_at_same_location(
    slots: Map<ResourceId, StorageSlot>,
    s: ResourceId,
    new_slot: StorageSlot,
)
    requires
        slots.contains_key(s),
        new_slot.location == slots[s].location,
    ensures
        forall|q: QuotaId| #[trigger] slots_at(slots.insert(s, new_slot), q) =~= slots_at(slots, q),
{
    let post_slots = slots.insert(s, new_slot);
    assert(post_slots.dom() =~= slots.dom());
    assert forall|q: QuotaId| #[trigger] slots_at(post_slots, q) =~= slots_at(slots, q) by {
        assert forall|x: ResourceId|
            slots_at(post_slots, q).contains(x) <==> slots_at(slots, q).contains(x)
        by {
            if slots.contains_key(x) {
                assert(post_slots[x].location == slots[x].location);
            }
        }
    }
}

/// The content value of an `Idle` or `Exclusive` slot.
pub open spec fn slot_content(st: SlotState) -> Value {
    match st {
        SlotState::Idle { content } => content,
        SlotState::Exclusive { content, .. } => content,
        SlotState::Shared { .. } => Value::Undefined,
    }
}

/// Atomic step 3: `Lend(writer_holder(writer), Lifetime::Completion, 1, [(s, Whole)])` transitions
/// `Idle { content }` -> `Exclusive { writer, loan: next, content }`.
proof fn lemma_slots_lend_whole(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
    writer: ProcId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slots[s].state is Idle,
        next < u64::MAX,
    ensures
        ({
            let content = slot_content(slots[s].state);
            let post_slots = slots.insert(s, StorageSlot {
                location: slots[s].location,
                state: SlotState::Exclusive { writer, loan: next, content },
            });
            let post_next = (next + 1) as Generation;
            &&& slots_inv(post_slots, post_next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
{
    let content = slot_content(slots[s].state);
    let new_slot = StorageSlot {
        location: slots[s].location,
        state: SlotState::Exclusive { writer, loan: next, content },
    };
    let post_slots = slots.insert(s, new_slot);
    let post_next = (next + 1) as Generation;
    assert(post_slots.dom() =~= slots.dom());
    assert(slots_inv(post_slots, post_next)) by {
        assert forall|s1: ResourceId, s2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(s1) && #[trigger] post_slots.contains_key(s2)
            && s1 != s2 && #[trigger] slot_has_loan(post_slots[s1], g)
        implies !slot_has_loan(post_slots[s2], g) by {
            if s1 == s {
                assert(g == next);
                if slot_has_loan(post_slots[s2], next) {
                    lemma_loan_owner(slots, next, s2, next);
                }
            } else if s2 == s {
                lemma_loan_owner(slots, next, s1, g);
                assert(g < next);
            } else {
                assert(slots.contains_key(s1) && slots.contains_key(s2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, post_next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, post_next);
    let items = seq![(s, PermissionMode::Whole)];
    assert(items.drop_last() =~= Seq::<(ResourceId, PermissionMode)>::empty());
    assert(items.last() == (s, PermissionMode::Whole));
    assert(item_resources(items) =~= seq![s]);
    assert(mount_items(pre, items.drop_last()) == 0);
    assert(mount_items(pre, items) == 0);
    assert(can_lend(pre, 1, items));
    let m0 = open(pre, writer_holder(writer), Lifetime::Completion);
    assert(lend_items(m0, next, 1, items.drop_last()) == m0);
    let after = lend(pre, writer_holder(writer), Lifetime::Completion, 1, items);
    lemma_next_lend(pre, writer_holder(writer), Lifetime::Completion, 1, items);
    assert(after == lend_one(m0, next, 1, s, PermissionMode::Whole));
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == s {
                assert(!slot_has_loan(slots[s], k.0));
                assert(slot_has_loan(post_slots[s], k.0) <==> k.0 == next);
            } else {
                if k == (next, s) {
                    assert(false);
                }
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if g == next {
                assert(post_slots.contains_key(s) && slot_has_loan(post_slots[s], next));
            } else {
                if after.loans.contains_key(g) {
                    let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
                    assert(s0 != s);
                    assert(post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g));
                }
                if post.loans.contains_key(g) {
                    let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g);
                    assert(s0 != s);
                    assert(slots.contains_key(s0) && slot_has_loan(slots[s0], g));
                }
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            if g == next {
                assert(post_slots.contains_key(s) && slot_has_loan(post_slots[s], next));
                lemma_loan_owner(post_slots, post_next, s, next);
            } else {
                let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
                assert(s0 != s);
                assert(post_slots[s0] == slots[s0]);
            }
        }
    }
    lemma_slots_at_same_location(slots, s, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
}

/// Atomic steps 4 & 5: ending an `Exclusive` loan via `Return` (`!fault`, leaving `Value::Written`)
/// or `End { status: Some(0) }` (`fault`, process-exit evidence, leaving `Value::Undefined`).
proof fn lemma_slots_end_exclusive(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
    fault: bool,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slots[s].state is Exclusive,
    ensures
        ({
            let g = slots[s].state->loan;
            let post_content = if fault { Value::Undefined } else { Value::Written };
            let post_slots = slots.insert(s, StorageSlot {
                location: slots[s].location,
                state: SlotState::Idle { content: post_content },
            });
            let step = if fault {
                Step::End { generation: g, status: Some(0) }
            } else {
                Step::Return { generation: g }
            };
            &&& slots_inv(post_slots, next)
            &&& model::accepted(abstraction_of(slots, next), step)
            &&& model::step(abstraction_of(slots, next), abstraction_of(post_slots, next), step)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let g = slots[s].state->loan;
    let post_content = if fault { Value::Undefined } else { Value::Written };
    let new_slot = StorageSlot {
        location: slots[s].location,
        state: SlotState::Idle { content: post_content },
    };
    let post_slots = slots.insert(s, new_slot);
    assert(post_slots.dom() =~= slots.dom());
    assert(slots_inv(post_slots, next)) by {
        assert forall|s1: ResourceId, s2: ResourceId, g2: Generation|
            #[trigger] post_slots.contains_key(s1) && #[trigger] post_slots.contains_key(s2)
            && s1 != s2 && #[trigger] slot_has_loan(post_slots[s1], g2)
        implies !slot_has_loan(post_slots[s2], g2) by {
            assert(s1 != s);
            if s2 != s {
                assert(slots.contains_key(s1) && slots.contains_key(s2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    assert(slot_has_loan(slots[s], g));
    assert(pre.loans.contains_key(g));
    assert(pre.loans[g].term == Lifetime::Completion);
    assert(pre.loans[g].resources == seq![s]);
    assert(pre.loans[g].resources.drop_last() =~= Seq::<ResourceId>::empty());
    let e1 = end_one(pre, g, fault, Map::empty());
    assert(e1.loans[g].resources =~= Seq::<ResourceId>::empty());
    assert(end_all(e1, g, fault, Map::empty()) == e1);
    let after = ended(pre, g, fault, Map::empty(), false);
    assert(after == close(e1, g));
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == s {
                assert(!slot_has_loan(post_slots[s], k.0));
                assert(slot_has_loan(slots[s], k.0) <==> k.0 == g);
            } else if k.0 == g {
                if slots.contains_key(k.1) && slot_has_loan(slots[k.1], g) {
                    lemma_loan_owner(slots, next, k.1, g);
                    lemma_loan_owner(slots, next, s, g);
                }
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g2: Generation|
            after.loans.contains_key(g2) <==> #[trigger] post.loans.contains_key(g2)
        by {
            if g2 == g {
                assert(!after.loans.contains_key(g));
                if post.loans.contains_key(g) {
                    let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g);
                    assert(s0 != s);
                    assert(slots.contains_key(s0) && slot_has_loan(slots[s0], g));
                    lemma_loan_owner(slots, next, s0, g);
                    lemma_loan_owner(slots, next, s, g);
                }
            } else {
                if after.loans.contains_key(g2) {
                    let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g2);
                    assert(s0 != s);
                    assert(post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g2));
                }
                if post.loans.contains_key(g2) {
                    let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g2);
                    assert(s0 != s);
                    assert(slots.contains_key(s0) && slot_has_loan(slots[s0], g2));
                }
            }
        }
        assert forall|g2: Generation| #[trigger] after.loans.contains_key(g2)
            implies after.loans[g2] == post.loans[g2]
        by {
            let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g2);
            assert(s0 != s);
            assert(slots[s0] == post_slots[s0]);
        }
    }
    lemma_slots_at_same_location(slots, s, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
    let step = if fault {
        Step::End { generation: g, status: Some(0) }
    } else {
        Step::Return { generation: g }
    };
    assert(evidence_fits(Some(0i32), Lifetime::Completion));
    assert(model::accepted(pre, step));
    assert(model::step(pre, post, step));
    lemma_step_next(pre, post, step);
}

/// Atomic step 6a: `Commit(s, s)` transitions `Idle { Written }` -> `Idle { Named(s) }`.
proof fn lemma_slots_commit(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slots[s].state == (SlotState::Idle { content: Value::Written }),
    ensures
        ({
            let post_slots = slots.insert(s, StorageSlot {
                location: slots[s].location,
                state: SlotState::Idle { content: Value::Named(s) },
            });
            &&& slots_inv(post_slots, next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let new_slot = StorageSlot {
        location: slots[s].location,
        state: SlotState::Idle { content: Value::Named(s) },
    };
    let post_slots = slots.insert(s, new_slot);
    assert(post_slots.dom() =~= slots.dom());
    assert(slots_inv(post_slots, next)) by {
        assert forall|s1: ResourceId, s2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(s1) && #[trigger] post_slots.contains_key(s2)
            && s1 != s2 && #[trigger] slot_has_loan(post_slots[s1], g)
        implies !slot_has_loan(post_slots[s2], g) by {
            assert(s1 != s);
            if s2 != s {
                assert(slots.contains_key(s1) && slots.contains_key(s2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    assert(can_commit(pre, s));
    let after = set_content(pre, s, Carrier::Excl(Value::Named(s)));
    lemma_next_commit(pre, s, s);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == s {
                assert(!slot_has_loan(slots[s], k.0) && !slot_has_loan(post_slots[s], k.0));
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if after.loans.contains_key(g) {
                let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
                assert(s0 != s);
                assert(post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g));
            }
            if post.loans.contains_key(g) {
                let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g);
                assert(s0 != s);
                assert(slots.contains_key(s0) && slot_has_loan(slots[s0], g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
            assert(s0 != s && post_slots[s0] == slots[s0]);
        }
    }
    lemma_slots_at_same_location(slots, s, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
}

/// Atomic step 6b: `Publish(s)` transitions `Idle { Named(s) }` -> `Shared { owner, empty }`.
proof fn lemma_slots_publish(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
    owner: DeploymentId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slots[s].state == (SlotState::Idle { content: Value::Named(s) }),
    ensures
        ({
            let post_slots = slots.insert(s, StorageSlot {
                location: slots[s].location,
                state: SlotState::Shared { owner, epochs: Map::empty() },
            });
            &&& slots_inv(post_slots, next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let new_slot = StorageSlot {
        location: slots[s].location,
        state: SlotState::Shared { owner, epochs: Map::empty() },
    };
    let post_slots = slots.insert(s, new_slot);
    assert(post_slots.dom() =~= slots.dom());
    assert(slots_inv(post_slots, next)) by {
        assert forall|s1: ResourceId, s2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(s1) && #[trigger] post_slots.contains_key(s2)
            && s1 != s2 && #[trigger] slot_has_loan(post_slots[s1], g)
        implies !slot_has_loan(post_slots[s2], g) by {
            assert(s1 != s);
            if s2 != s {
                assert(slots.contains_key(s1) && slots.contains_key(s2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    assert(can_publish(pre, s));
    let after = set_content(pre, s, Carrier::Frac(WHOLE, Value::Named(s)));
    lemma_next_publish(pre, s);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == s {
                assert(!slot_has_loan(slots[s], k.0) && !slot_has_loan(post_slots[s], k.0));
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if after.loans.contains_key(g) {
                let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
                assert(s0 != s);
                assert(post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g));
            }
            if post.loans.contains_key(g) {
                let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g);
                assert(s0 != s);
                assert(slots.contains_key(s0) && slot_has_loan(slots[s0], g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
            assert(s0 != s && post_slots[s0] == slots[s0]);
        }
    }
    lemma_slots_at_same_location(slots, s, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
}

/// Atomic step 7: `Reclaim(s)` transitions `Shared { owner, empty }` -> `Idle { Named(s) }`.
proof fn lemma_slots_reclaim(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slots[s].state is Shared,
        slots[s].state->epochs.dom().is_empty(),
    ensures
        ({
            let post_slots = slots.insert(s, StorageSlot {
                location: slots[s].location,
                state: SlotState::Idle { content: Value::Named(s) },
            });
            &&& slots_inv(post_slots, next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let new_slot = StorageSlot {
        location: slots[s].location,
        state: SlotState::Idle { content: Value::Named(s) },
    };
    let post_slots = slots.insert(s, new_slot);
    assert(post_slots.dom() =~= slots.dom());
    assert(slots_inv(post_slots, next)) by {
        assert forall|s1: ResourceId, s2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(s1) && #[trigger] post_slots.contains_key(s2)
            && s1 != s2 && #[trigger] slot_has_loan(post_slots[s1], g)
        implies !slot_has_loan(post_slots[s2], g) by {
            assert(s1 != s);
            if s2 != s {
                assert(slots.contains_key(s1) && slots.contains_key(s2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    assert(can_reclaim(pre, s));
    let after = set_content(pre, s, Carrier::Excl(Value::Named(s)));
    lemma_next_reclaim(pre, s);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == s {
                assert(!slot_has_loan(slots[s], k.0) && !slot_has_loan(post_slots[s], k.0));
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if after.loans.contains_key(g) {
                let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
                assert(s0 != s);
                assert(post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g));
            }
            if post.loans.contains_key(g) {
                let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g);
                assert(s0 != s);
                assert(slots.contains_key(s0) && slot_has_loan(slots[s0], g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
            assert(s0 != s && post_slots[s0] == slots[s0]);
        }
    }
    lemma_slots_at_same_location(slots, s, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
}

/// Atomic step 8: `Lend(epoch_holder(ep), Lifetime::Completion, 1, [(s, Share)])` adds epoch `ep` to a
/// `Shared` storage `s`.
proof fn lemma_slots_lend_share(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
    ep: EpochId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slots[s].state is Shared,
        !slots[s].state->epochs.contains_key(ep),
        slots[s].state->epochs.dom().len() < WHOLE,
        next < u64::MAX,
    ensures
        ({
            let owner = slots[s].state->owner;
            let epochs = slots[s].state->epochs;
            let post_slots = slots.insert(s, StorageSlot {
                location: slots[s].location,
                state: SlotState::Shared { owner, epochs: epochs.insert(ep, next) },
            });
            let post_next = (next + 1) as Generation;
            &&& slots_inv(post_slots, post_next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
{
    let owner = slots[s].state->owner;
    let epochs = slots[s].state->epochs;
    let new_epochs = epochs.insert(ep, next);
    let new_slot = StorageSlot {
        location: slots[s].location,
        state: SlotState::Shared { owner, epochs: new_epochs },
    };
    let post_slots = slots.insert(s, new_slot);
    let post_next = (next + 1) as Generation;
    assert(post_slots.dom() =~= slots.dom());
    assert(new_epochs.dom() =~= epochs.dom().insert(ep));
    assert(slots_inv(post_slots, post_next)) by {
        assert forall|e1: EpochId, e2: EpochId|
            #[trigger] new_epochs.contains_key(e1) && #[trigger] new_epochs.contains_key(e2)
            && e1 != e2
        implies new_epochs[e1] != new_epochs[e2] by {
            if e1 == ep {
                assert(epochs.contains_key(e2) && epochs[e2] < next);
            } else if e2 == ep {
                assert(epochs.contains_key(e1) && epochs[e1] < next);
            } else {
                assert(epochs.contains_key(e1) && epochs.contains_key(e2));
            }
        }
        assert forall|s1: ResourceId, s2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(s1) && #[trigger] post_slots.contains_key(s2)
            && s1 != s2 && #[trigger] slot_has_loan(post_slots[s1], g)
        implies !slot_has_loan(post_slots[s2], g) by {
            if s1 == s {
                let e0 = choose|e0: EpochId| #[trigger] new_epochs.contains_key(e0) && new_epochs[e0] == g;
                if e0 == ep {
                    assert(g == next);
                    if slot_has_loan(post_slots[s2], next) {
                        lemma_loan_owner(slots, next, s2, next);
                    }
                } else {
                    assert(epochs.contains_key(e0) && epochs[e0] == g);
                    assert(slot_has_loan(slots[s], g));
                }
            } else if s2 == s {
                lemma_loan_owner(slots, next, s1, g);
                assert(g < next);
                if slot_has_loan(post_slots[s], g) {
                    let e0 = choose|e0: EpochId| #[trigger] new_epochs.contains_key(e0) && new_epochs[e0] == g;
                    assert(e0 != ep);
                    assert(epochs.contains_key(e0) && epochs[e0] == g);
                    assert(slot_has_loan(slots[s], g));
                }
            } else {
                assert(slots.contains_key(s1) && slots.contains_key(s2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, post_next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, post_next);
    let items = seq![(s, PermissionMode::Share)];
    assert(items.drop_last() =~= Seq::<(ResourceId, PermissionMode)>::empty());
    assert(items.last() == (s, PermissionMode::Share));
    assert(item_resources(items) =~= seq![s]);
    assert(mount_items(pre, items.drop_last()) == 0);
    assert(mount_items(pre, items) == 0);
    assert(can_lend(pre, 1, items));
    let m0 = open(pre, epoch_holder(ep), Lifetime::Completion);
    assert(lend_items(m0, next, 1, items.drop_last()) == m0);
    let after = lend(pre, epoch_holder(ep), Lifetime::Completion, 1, items);
    lemma_next_lend(pre, epoch_holder(ep), Lifetime::Completion, 1, items);
    assert(after == lend_one(m0, next, 1, s, PermissionMode::Share));
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k == (next, s) {
                assert(new_epochs.contains_key(ep) && new_epochs[ep] == next);
                assert(slot_has_loan(post_slots[s], next));
            } else if k.1 == s {
                if slot_has_loan(slots[s], k.0) {
                    let e0 = choose|e0: EpochId| #[trigger] epochs.contains_key(e0) && epochs[e0] == k.0;
                    assert(new_epochs.contains_key(e0) && new_epochs[e0] == k.0);
                }
                if slot_has_loan(post_slots[s], k.0) {
                    let e0 = choose|e0: EpochId| #[trigger] new_epochs.contains_key(e0) && new_epochs[e0] == k.0;
                    assert(e0 != ep);
                    assert(epochs.contains_key(e0) && epochs[e0] == k.0);
                }
            }
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] after.fragments.contains_key(k)
            implies after.fragments[k] == post.fragments[k]
        by {
            if k == (next, s) {
                lemma_loan_epoch(post_slots, post_next, s, ep);
            } else if k.1 == s {
                let e0 = choose|e0: EpochId| #[trigger] epochs.contains_key(e0) && epochs[e0] == k.0;
                lemma_loan_epoch(slots, next, s, e0);
                assert(new_epochs.contains_key(e0) && new_epochs[e0] == k.0);
                lemma_loan_epoch(post_slots, post_next, s, e0);
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if g == next {
                assert(new_epochs.contains_key(ep) && new_epochs[ep] == next);
                assert(post_slots.contains_key(s) && slot_has_loan(post_slots[s], next));
            } else {
                if after.loans.contains_key(g) {
                    let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
                    if s0 == s {
                        let e0 = choose|e0: EpochId| #[trigger] epochs.contains_key(e0) && epochs[e0] == g;
                        assert(new_epochs.contains_key(e0) && new_epochs[e0] == g);
                    }
                    assert(post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g));
                }
                if post.loans.contains_key(g) {
                    let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g);
                    if s0 == s {
                        let e0 = choose|e0: EpochId| #[trigger] new_epochs.contains_key(e0) && new_epochs[e0] == g;
                        assert(e0 != ep);
                        assert(epochs.contains_key(e0) && epochs[e0] == g);
                    }
                    assert(slots.contains_key(s0) && slot_has_loan(slots[s0], g));
                }
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            if g == next {
                lemma_loan_epoch(post_slots, post_next, s, ep);
            } else {
                let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g);
                if s0 == s {
                    let e0 = choose|e0: EpochId| #[trigger] epochs.contains_key(e0) && epochs[e0] == g;
                    lemma_loan_epoch(slots, next, s, e0);
                    assert(new_epochs.contains_key(e0) && new_epochs[e0] == g);
                    lemma_loan_epoch(post_slots, post_next, s, e0);
                } else {
                    assert(post_slots[s0] == slots[s0]);
                }
            }
        }
    }
    lemma_slots_at_same_location(slots, s, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
}

/// Atomic step 9: `Return(epochs[ep])` ends retaining epoch `ep`'s share loan on `Shared` storage `s`.
proof fn lemma_slots_return_share(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
    ep: EpochId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slots[s].state is Shared,
        slots[s].state->epochs.contains_key(ep),
    ensures
        ({
            let owner = slots[s].state->owner;
            let epochs = slots[s].state->epochs;
            let post_slots = slots.insert(s, StorageSlot {
                location: slots[s].location,
                state: SlotState::Shared { owner, epochs: epochs.remove(ep) },
            });
            &&& slots_inv(post_slots, next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let owner = slots[s].state->owner;
    let epochs = slots[s].state->epochs;
    let g = epochs[ep];
    let new_epochs = epochs.remove(ep);
    let new_slot = StorageSlot {
        location: slots[s].location,
        state: SlotState::Shared { owner, epochs: new_epochs },
    };
    let post_slots = slots.insert(s, new_slot);
    assert(post_slots.dom() =~= slots.dom());
    assert(new_epochs.dom() =~= epochs.dom().remove(ep));
    assert(slots_inv(post_slots, next)) by {
        assert forall|e1: EpochId, e2: EpochId|
            #[trigger] new_epochs.contains_key(e1) && #[trigger] new_epochs.contains_key(e2)
            && e1 != e2
        implies new_epochs[e1] != new_epochs[e2] by {
            assert(epochs.contains_key(e1) && epochs.contains_key(e2));
        }
        assert forall|s1: ResourceId, s2: ResourceId, g2: Generation|
            #[trigger] post_slots.contains_key(s1) && #[trigger] post_slots.contains_key(s2)
            && s1 != s2 && #[trigger] slot_has_loan(post_slots[s1], g2)
        implies !slot_has_loan(post_slots[s2], g2) by {
            if s1 == s {
                let e0 = choose|e0: EpochId| #[trigger] new_epochs.contains_key(e0) && new_epochs[e0] == g2;
                assert(epochs.contains_key(e0) && epochs[e0] == g2);
                assert(slot_has_loan(slots[s], g2));
            } else if s2 == s {
                if slot_has_loan(post_slots[s], g2) {
                    let e0 = choose|e0: EpochId| #[trigger] new_epochs.contains_key(e0) && new_epochs[e0] == g2;
                    assert(epochs.contains_key(e0) && epochs[e0] == g2);
                    assert(slot_has_loan(slots[s], g2));
                }
            } else {
                assert(slots.contains_key(s1) && slots.contains_key(s2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    lemma_loan_epoch(slots, next, s, ep);
    assert(pre.loans.contains_key(g));
    assert(pre.loans[g].resources == seq![s]);
    assert(pre.loans[g].resources.drop_last() =~= Seq::<ResourceId>::empty());
    let e1 = end_one(pre, g, false, Map::empty());
    assert(e1.loans[g].resources =~= Seq::<ResourceId>::empty());
    assert(end_all(e1, g, false, Map::empty()) == e1);
    let after = ended(pre, g, false, Map::empty(), false);
    lemma_next_return(pre, g);
    assert(after == close(e1, g));
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k == (g, s) {
                assert(!after.fragments.contains_key(k));
                if slot_has_loan(post_slots[s], g) {
                    let e0 = choose|e0: EpochId| #[trigger] new_epochs.contains_key(e0) && new_epochs[e0] == g;
                    assert(e0 != ep && epochs.contains_key(e0) && epochs[e0] == epochs[ep]);
                }
            } else if k.1 == s {
                if slot_has_loan(slots[s], k.0) {
                    let e0 = choose|e0: EpochId| #[trigger] epochs.contains_key(e0) && epochs[e0] == k.0;
                    assert(e0 != ep);
                    assert(new_epochs.contains_key(e0) && new_epochs[e0] == k.0);
                }
                if slot_has_loan(post_slots[s], k.0) {
                    let e0 = choose|e0: EpochId| #[trigger] new_epochs.contains_key(e0) && new_epochs[e0] == k.0;
                    assert(epochs.contains_key(e0) && epochs[e0] == k.0);
                }
            }
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] after.fragments.contains_key(k)
            implies after.fragments[k] == post.fragments[k]
        by {
            if k.1 == s {
                let e0 = choose|e0: EpochId| #[trigger] new_epochs.contains_key(e0) && new_epochs[e0] == k.0;
                lemma_loan_epoch(post_slots, next, s, e0);
                assert(epochs.contains_key(e0) && epochs[e0] == k.0);
                lemma_loan_epoch(slots, next, s, e0);
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g2: Generation|
            after.loans.contains_key(g2) <==> #[trigger] post.loans.contains_key(g2)
        by {
            if g2 == g {
                assert(!after.loans.contains_key(g));
                if post.loans.contains_key(g) {
                    let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g);
                    if s0 == s {
                        let e0 = choose|e0: EpochId| #[trigger] new_epochs.contains_key(e0) && new_epochs[e0] == g;
                        assert(e0 != ep && epochs.contains_key(e0) && epochs[e0] == epochs[ep]);
                    } else {
                        assert(slots.contains_key(s0) && slot_has_loan(slots[s0], g));
                    }
                }
            } else {
                if after.loans.contains_key(g2) {
                    let s0 = choose|s0: ResourceId| #[trigger] slots.contains_key(s0) && slot_has_loan(slots[s0], g2);
                    if s0 == s {
                        let e0 = choose|e0: EpochId| #[trigger] epochs.contains_key(e0) && epochs[e0] == g2;
                        assert(e0 != ep && new_epochs.contains_key(e0) && new_epochs[e0] == g2);
                    }
                    assert(post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g2));
                }
                if post.loans.contains_key(g2) {
                    let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g2);
                    if s0 == s {
                        let e0 = choose|e0: EpochId| #[trigger] new_epochs.contains_key(e0) && new_epochs[e0] == g2;
                        assert(epochs.contains_key(e0) && epochs[e0] == g2);
                    }
                    assert(slots.contains_key(s0) && slot_has_loan(slots[s0], g2));
                }
            }
        }
        assert forall|g2: Generation| #[trigger] after.loans.contains_key(g2)
            implies after.loans[g2] == post.loans[g2]
        by {
            let s0 = choose|s0: ResourceId| #[trigger] post_slots.contains_key(s0) && slot_has_loan(post_slots[s0], g2);
            if s0 == s {
                let e0 = choose|e0: EpochId| #[trigger] new_epochs.contains_key(e0) && new_epochs[e0] == g2;
                lemma_loan_epoch(post_slots, next, s, e0);
                assert(epochs.contains_key(e0) && epochs[e0] == g2);
                lemma_loan_epoch(slots, next, s, e0);
            } else {
                assert(slots[s0] == post_slots[s0]);
            }
        }
    }
    lemma_slots_at_same_location(slots, s, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
}

// ---------------------------------------------------------------------------
// Layer 1: Composite multi-epoch and multi-storage transition lemmas
// ---------------------------------------------------------------------------

/// Composite: publishes an `Idle` storage `s` into `Shared { owner, empty }`.
/// Consumes 0 generations when `content` is `Written` or `Named(s)`, and 1 generation when
/// `content` is `Undefined` (core writes, returns, commits, and publishes).
proof fn lemma_slots_publish_from_idle(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
    owner: DeploymentId,
) -> (res: (Map<ResourceId, StorageSlot>, Generation))
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slots[s].state is Idle,
        slot_content(slots[s].state) == Value::Undefined ==> next < u64::MAX,
    ensures
        ({
            let (post_slots, post_next) = res;
            let cost: nat = if slot_content(slots[s].state) == Value::Undefined { 1 } else { 0 };
            &&& post_slots == slots.insert(s, StorageSlot {
                location: slots[s].location,
                state: SlotState::Shared { owner, epochs: Map::empty() },
            })
            &&& post_next == next + cost
            &&& slots_inv(post_slots, post_next)
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
{
    let loc = slots[s].location;
    let content = slot_content(slots[s].state);
    if content == Value::Named(s) {
        lemma_slots_publish(slots, next, s, owner);
        let post_slots = slots.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Shared { owner, epochs: Map::empty() },
        });
        lemma_reachable_next(abstraction_of(slots, next), abstraction_of(post_slots, next));
        (post_slots, next)
    } else if content == Value::Written {
        lemma_slots_commit(slots, next, s);
        let s1 = slots.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Idle { content: Value::Named(s) },
        });
        lemma_slots_publish(s1, next, s, owner);
        let s2 = s1.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Shared { owner, epochs: Map::empty() },
        });
        assert(s2 =~= slots.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Shared { owner, epochs: Map::empty() },
        }));
        lemma_reachable_next(abstraction_of(slots, next), abstraction_of(s1, next));
        lemma_reachable_next(abstraction_of(s1, next), abstraction_of(s2, next));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(s1, next),
            abstraction_of(s2, next),
        );
        (s2, next)
    } else {
        // `Value::Undefined`: lend whole, return (`Written`), commit (`Named(s)`), publish.
        assert(content == Value::Undefined);
        lemma_slots_lend_whole(slots, next, s, 0);
        let s1 = slots.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Exclusive { writer: 0, loan: next, content },
        });
        let n1 = (next + 1) as Generation;
        lemma_slots_end_exclusive(s1, n1, s, false);
        let s2 = s1.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Idle { content: Value::Written },
        });
        lemma_slots_commit(s2, n1, s);
        let s3 = s2.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Idle { content: Value::Named(s) },
        });
        lemma_slots_publish(s3, n1, s, owner);
        let s4 = s3.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Shared { owner, epochs: Map::empty() },
        });
        assert(s4 =~= slots.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Shared { owner, epochs: Map::empty() },
        }));
        lemma_reachable_next(abstraction_of(slots, next), abstraction_of(s1, n1));
        lemma_reachable_next(abstraction_of(s1, n1), abstraction_of(s2, n1));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(s1, n1),
            abstraction_of(s2, n1),
        );
        lemma_reachable_next(abstraction_of(s2, n1), abstraction_of(s3, n1));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(s2, n1),
            abstraction_of(s3, n1),
        );
        lemma_reachable_next(abstraction_of(s3, n1), abstraction_of(s4, n1));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(s3, n1),
            abstraction_of(s4, n1),
        );
        (s4, n1)
    }
}

/// Composite: returns all retaining-epoch shares in `rem` on a `Shared` storage `s` (0 gens).
proof fn lemma_slots_remove_epochs(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
    rem: Set<EpochId>,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slots[s].state is Shared,
        rem.subset_of(slots[s].state->epochs.dom()),
    ensures
        ({
            let owner = slots[s].state->owner;
            let epochs = slots[s].state->epochs;
            let post_slots = slots.insert(s, StorageSlot {
                location: slots[s].location,
                state: SlotState::Shared { owner, epochs: epochs.remove_keys(rem) },
            });
            &&& slots_inv(post_slots, next)
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
    decreases rem.len(),
{
    let owner = slots[s].state->owner;
    let epochs = slots[s].state->epochs;
    let loc = slots[s].location;
    if rem.is_empty() {
        assert(epochs.remove_keys(rem) =~= epochs);
        assert(slots.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Shared { owner, epochs: epochs.remove_keys(rem) },
        }) =~= slots);
        lemma_reachable_refl(abstraction_of(slots, next));
    } else {
        let ep0 = rem.choose();
        assert(epochs.contains_key(ep0));
        lemma_slots_return_share(slots, next, s, ep0);
        let mid_slots = slots.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Shared { owner, epochs: epochs.remove(ep0) },
        });
        let rest = rem.remove(ep0);
        assert(rest.subset_of(mid_slots[s].state->epochs.dom()));
        lemma_slots_remove_epochs(mid_slots, next, s, rest);
        let post_epochs = epochs.remove(ep0).remove_keys(rest);
        assert(post_epochs =~= epochs.remove_keys(rem));
        let post_slots = slots.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Shared { owner, epochs: epochs.remove_keys(rem) },
        });
        assert(mid_slots.insert(s, StorageSlot {
            location: loc,
            state: SlotState::Shared { owner, epochs: post_epochs },
        }) =~= post_slots);
        lemma_reachable_next(abstraction_of(slots, next), abstraction_of(mid_slots, next));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(mid_slots, next),
            abstraction_of(post_slots, next),
        );
    }
}

/// Composite: lends unit shares for all epochs in `add` on a `Shared` storage `s`
/// (`add.len()` generations consumed, preserving all pre-existing epoch generations).
proof fn lemma_slots_add_epochs(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
    add: Set<EpochId>,
) -> (res: (Map<ResourceId, StorageSlot>, Generation))
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        slots[s].state is Shared,
        add.disjoint(slots[s].state->epochs.dom()),
        slots[s].state->epochs.dom().len() + add.len() <= WHOLE,
        next + add.len() <= u64::MAX,
    ensures
        ({
            let (post_slots, post_next) = res;
            let owner = slots[s].state->owner;
            let pre_epochs = slots[s].state->epochs;
            &&& post_next == next + add.len()
            &&& slots_inv(post_slots, post_next)
            &&& post_slots.dom() == slots.dom()
            &&& forall|x: ResourceId| #[trigger] slots.contains_key(x) && x != s ==>
                post_slots[x] == slots[x]
            &&& post_slots[s].location == slots[s].location
            &&& post_slots[s].state is Shared
            &&& post_slots[s].state->owner == owner
            &&& post_slots[s].state->epochs.dom() == pre_epochs.dom().union(add)
            &&& forall|ep: EpochId| #[trigger] pre_epochs.contains_key(ep) ==>
                post_slots[s].state->epochs[ep] == pre_epochs[ep]
            &&& forall|ep: EpochId|
                #[trigger] post_slots[s].state->epochs.contains_key(ep)
                && !pre_epochs.contains_key(ep) ==>
                    next <= post_slots[s].state->epochs[ep]
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
    decreases add.len(),
{
    let owner = slots[s].state->owner;
    let pre_epochs = slots[s].state->epochs;
    if add.is_empty() {
        assert(pre_epochs.dom().union(add) =~= pre_epochs.dom());
        lemma_reachable_refl(abstraction_of(slots, next));
        (slots, next)
    } else {
        let ep0 = add.choose();
        assert(!pre_epochs.contains_key(ep0));
        lemma_slots_lend_share(slots, next, s, ep0);
        let mid_slots = slots.insert(s, StorageSlot {
            location: slots[s].location,
            state: SlotState::Shared { owner, epochs: pre_epochs.insert(ep0, next) },
        });
        let mid_next = (next + 1) as Generation;
        let rest = add.remove(ep0);
        assert(mid_slots[s].state->epochs.dom() =~= pre_epochs.dom().insert(ep0));
        assert(rest.disjoint(mid_slots[s].state->epochs.dom()));
        let (post_slots, post_next) = lemma_slots_add_epochs(mid_slots, mid_next, s, rest);
        assert(post_slots[s].state->epochs.dom() =~= pre_epochs.dom().union(add));
        assert forall|ep: EpochId| #[trigger] pre_epochs.contains_key(ep) implies
            post_slots[s].state->epochs[ep] == pre_epochs[ep]
        by {
            assert(ep != ep0);
            assert(mid_slots[s].state->epochs.contains_key(ep));
            assert(mid_slots[s].state->epochs[ep] == pre_epochs[ep]);
        }
        assert forall|ep: EpochId|
            #[trigger] post_slots[s].state->epochs.contains_key(ep) && !pre_epochs.contains_key(ep)
        implies next <= post_slots[s].state->epochs[ep] by {
            if ep == ep0 {
                assert(mid_slots[s].state->epochs.contains_key(ep0));
                assert(post_slots[s].state->epochs[ep0] == mid_slots[s].state->epochs[ep0]);
            } else {
                assert(!mid_slots[s].state->epochs.contains_key(ep));
                assert(mid_next <= post_slots[s].state->epochs[ep]);
            }
        }
        lemma_reachable_next(abstraction_of(slots, next), abstraction_of(mid_slots, mid_next));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(mid_slots, mid_next),
            abstraction_of(post_slots, post_next),
        );
        (post_slots, post_next)
    }
}

/// Composite: drops one storage `s` of any state (`Idle`, `Exclusive`, or `Shared`), consuming 0
/// generations.
proof fn lemma_slots_drop_storage(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
    ensures
        ({
            let post_slots = slots.remove(s);
            &&& slots_inv(post_slots, next)
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let post_slots = slots.remove(s);
    match slots[s].state {
        SlotState::Idle { .. } => {
            lemma_slots_free(slots, next, s);
            lemma_reachable_next(abstraction_of(slots, next), abstraction_of(post_slots, next));
        }
        SlotState::Exclusive { .. } => {
            lemma_slots_end_exclusive(slots, next, s, false);
            let s1 = slots.insert(s, StorageSlot {
                location: slots[s].location,
                state: SlotState::Idle { content: Value::Written },
            });
            lemma_slots_free(s1, next, s);
            assert(s1.remove(s) =~= post_slots);
            lemma_reachable_next(abstraction_of(slots, next), abstraction_of(s1, next));
            lemma_reachable_next(abstraction_of(s1, next), abstraction_of(post_slots, next));
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s1, next),
                abstraction_of(post_slots, next),
            );
        }
        SlotState::Shared { owner, epochs } => {
            lemma_slots_remove_epochs(slots, next, s, epochs.dom());
            let empty_ep: Map<EpochId, Generation> = Map::empty();
            assert(epochs.remove_keys(epochs.dom()) =~= empty_ep);
            let s1 = slots.insert(s, StorageSlot {
                location: slots[s].location,
                state: SlotState::Shared { owner, epochs: empty_ep },
            });
            lemma_slots_reclaim(s1, next, s);
            let s2 = s1.insert(s, StorageSlot {
                location: slots[s].location,
                state: SlotState::Idle { content: Value::Named(s) },
            });
            lemma_slots_free(s2, next, s);
            assert(s2.remove(s) =~= post_slots);
            lemma_reachable_next(abstraction_of(s1, next), abstraction_of(s2, next));
            lemma_reachable_next(abstraction_of(s2, next), abstraction_of(post_slots, next));
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s1, next),
                abstraction_of(s2, next),
            );
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s2, next),
                abstraction_of(post_slots, next),
            );
        }
    }
}

/// Composite: drops every storage in `removed` (0 generations consumed).
proof fn lemma_slots_drop_set(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    removed: Set<ResourceId>,
)
    requires
        slots_inv(slots, next),
        removed.subset_of(slots.dom()),
    ensures
        ({
            let post_slots = slots.remove_keys(removed);
            &&& slots_inv(post_slots, next)
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
    decreases removed.len(),
{
    if removed.is_empty() {
        assert(slots.remove_keys(removed) =~= slots);
        lemma_reachable_refl(abstraction_of(slots, next));
    } else {
        let s0 = removed.choose();
        assert(slots.contains_key(s0));
        lemma_slots_drop_storage(slots, next, s0);
        let mid_slots = slots.remove(s0);
        let rest = removed.remove(s0);
        assert(rest.subset_of(mid_slots.dom()));
        lemma_slots_drop_set(mid_slots, next, rest);
        assert(mid_slots.remove_keys(rest) =~= slots.remove_keys(removed));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(mid_slots, next),
            abstraction_of(slots.remove_keys(removed), next),
        );
    }
}

/// Composite: draws every fresh `Idle` storage in `added` (0 generations consumed).
proof fn lemma_slots_draw_set(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    added: Set<ResourceId>,
    shapes: Map<ResourceId, StorageShape>,
)
    requires
        slots_inv(slots, next),
        added.disjoint(slots.dom()),
        added.subset_of(shapes.dom()),
        slots.dom().len() + added.len() <= u64::MAX,
        forall|s: ResourceId| #[trigger] added.contains(s) ==> shapes[s].shape == SlotShape::Idle,
    ensures
        ({
            let post_slots = slots.union_prefer_right(Map::new(
                added,
                |s: ResourceId| StorageSlot {
                    location: shapes[s].location,
                    state: SlotState::Idle { content: Value::Undefined },
                },
            ));
            &&& slots_inv(post_slots, next)
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
    decreases added.len(),
{
    let new_map = Map::new(
        added,
        |s: ResourceId| StorageSlot {
            location: shapes[s].location,
            state: SlotState::Idle { content: Value::Undefined },
        },
    );
    if added.is_empty() {
        assert(slots.union_prefer_right(new_map) =~= slots);
        lemma_reachable_refl(abstraction_of(slots, next));
    } else {
        let s0 = added.choose();
        assert(!slots.contains_key(s0));
        lemma_slots_draw(slots, next, s0, shapes[s0].location);
        let mid_slots = slots.insert(s0, StorageSlot {
            location: shapes[s0].location,
            state: SlotState::Idle { content: Value::Undefined },
        });
        let rest = added.remove(s0);
        assert(mid_slots.dom() =~= slots.dom().insert(s0));
        assert(rest.disjoint(mid_slots.dom()));
        lemma_slots_draw_set(mid_slots, next, rest, shapes);
        let rest_map = Map::new(
            rest,
            |s: ResourceId| StorageSlot {
                location: shapes[s].location,
                state: SlotState::Idle { content: Value::Undefined },
            },
        );
        assert(mid_slots.union_prefer_right(rest_map) =~= slots.union_prefer_right(new_map));
        lemma_reachable_next(abstraction_of(slots, next), abstraction_of(mid_slots, next));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(mid_slots, next),
            abstraction_of(slots.union_prefer_right(new_map), next),
        );
    }
}

/// Whether transitioning a surviving storage from `pre_slot` to `post_shape` is valid in
/// `DeviceStorage` (location fixed, owner fixed on `Shared -> Shared`, no `Shared -> Private/Idle`,
/// and retaining-epoch count within `WHOLE`).
pub open spec fn valid_slot_step(pre_slot: StorageSlot, post_shape: StorageShape) -> bool {
    &&& pre_slot.location == post_shape.location
    &&& match (pre_slot.state, post_shape.shape) {
        (SlotState::Shared { owner: o1, .. }, SlotShape::Shared { owner: o2, epochs: e2 }) =>
            o1 == o2 && e2.len() <= WHOLE,
        (SlotState::Shared { .. }, _) => false,
        (_, SlotShape::Shared { epochs: e2, .. }) => e2.len() <= WHOLE,
        _ => true,
    }
}

/// Exact number of fresh loan generations needed to update surviving storage `pre_slot` to
/// `post_shape`.
pub open spec fn slot_update_gens(pre_slot: StorageSlot, post_shape: StorageShape) -> nat {
    match (pre_slot.state, post_shape.shape) {
        (SlotState::Idle { .. }, SlotShape::Idle) => 0,
        (SlotState::Idle { .. }, SlotShape::Exclusive(_)) => 1,
        (SlotState::Idle { content }, SlotShape::Shared { epochs, .. }) =>
            (if content == Value::Undefined { 1nat } else { 0nat }) + epochs.len(),
        (SlotState::Exclusive { .. }, SlotShape::Idle) => 0,
        (SlotState::Exclusive { writer: w1, .. }, SlotShape::Exclusive(w2)) =>
            if w1 == w2 { 0 } else { 1 },
        (SlotState::Exclusive { .. }, SlotShape::Shared { epochs, .. }) =>
            epochs.len(),
        (SlotState::Shared { epochs: e1, .. }, SlotShape::Shared { epochs: e2, .. }) =>
            e2.difference(e1.dom()).len(),
        (SlotState::Shared { .. }, _) => 0,
    }
}

/// Total fresh loan generations needed to transition every surviving storage in `slots` to
/// `target`.
pub open spec fn total_update_gens(
    slots: Map<ResourceId, StorageSlot>,
    target: Map<ResourceId, StorageShape>,
) -> nat {
    set_sum(
        slots.dom().intersect(target.dom()),
        |s: ResourceId| slot_update_gens(slots[s], target[s]),
    )
}

/// Composite D: updates a single surviving storage `s` from `slots[s]` to `target_shape`
/// (using `Step::End { status: Some(0) }` on `Exclusive` exits when `fenced` is true, and
/// `Step::Return` otherwise), preserving all other storages and all kept epoch generations.
proof fn lemma_slots_update_one(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    s: ResourceId,
    target_shape: StorageShape,
    fenced: bool,
) -> (res: (Map<ResourceId, StorageSlot>, Generation))
    requires
        slots_inv(slots, next),
        slots.contains_key(s),
        valid_slot_step(slots[s], target_shape),
        next + slot_update_gens(slots[s], target_shape) <= u64::MAX,
    ensures
        res.1 == next + slot_update_gens(slots[s], target_shape),
        slots_inv(res.0, res.1),
        res.0.dom() =~= slots.dom(),
        forall|x: ResourceId| #[trigger] slots.contains_key(x) && x != s ==>
            res.0[x] == slots[x],
        matches_shape(res.0[s], target_shape),
        forall|g: Generation| #[trigger] slot_has_loan(res.0[s], g) ==>
            slot_has_loan(slots[s], g) || next <= g,
        model::reachable(abstraction_of(slots, next), abstraction_of(res.0, res.1)),
{
    let loc = slots[s].location;
    match (slots[s].state, target_shape.shape) {
        (SlotState::Idle { .. }, SlotShape::Idle) => {
            lemma_reachable_refl(abstraction_of(slots, next));
            (slots, next)
        }
        (SlotState::Idle { content }, SlotShape::Exclusive(w)) => {
            lemma_slots_lend_whole(slots, next, s, w);
            let post_slots = slots.insert(s, StorageSlot {
                location: loc,
                state: SlotState::Exclusive { writer: w, loan: next, content },
            });
            let post_next = (next + 1) as Generation;
            lemma_reachable_next(abstraction_of(slots, next), abstraction_of(post_slots, post_next));
            (post_slots, post_next)
        }
        (SlotState::Idle { .. }, SlotShape::Shared { owner, epochs }) => {
            let (s1, n1) = lemma_slots_publish_from_idle(slots, next, s, owner);
            assert(epochs.disjoint(s1[s].state->epochs.dom()));
            let (s2, n2) = lemma_slots_add_epochs(s1, n1, s, epochs);
            assert(s2[s].state->epochs.dom() =~= epochs);
            assert forall|x: ResourceId| #[trigger] slots.contains_key(x) && x != s implies
                s2[x] == slots[x]
            by {
                assert(s1.contains_key(x));
                assert(s1[x] == slots[x]);
            };
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s1, n1),
                abstraction_of(s2, n2),
            );
            (s2, n2)
        }
        (SlotState::Exclusive { .. }, SlotShape::Idle) => {
            lemma_slots_end_exclusive(slots, next, s, fenced);
            let post_content = if fenced { Value::Undefined } else { Value::Written };
            let post_slots = slots.insert(s, StorageSlot {
                location: loc,
                state: SlotState::Idle { content: post_content },
            });
            lemma_reachable_next(abstraction_of(slots, next), abstraction_of(post_slots, next));
            (post_slots, next)
        }
        (SlotState::Exclusive { writer: w1, .. }, SlotShape::Exclusive(w2)) => {
            if w1 == w2 {
                lemma_reachable_refl(abstraction_of(slots, next));
                (slots, next)
            } else {
                lemma_slots_end_exclusive(slots, next, s, fenced);
                let mid_content = if fenced { Value::Undefined } else { Value::Written };
                let s1 = slots.insert(s, StorageSlot {
                    location: loc,
                    state: SlotState::Idle { content: mid_content },
                });
                lemma_slots_lend_whole(s1, next, s, w2);
                let s2 = s1.insert(s, StorageSlot {
                    location: loc,
                    state: SlotState::Exclusive { writer: w2, loan: next, content: mid_content },
                });
                let n2 = (next + 1) as Generation;
                lemma_reachable_next(abstraction_of(slots, next), abstraction_of(s1, next));
                lemma_reachable_next(abstraction_of(s1, next), abstraction_of(s2, n2));
                lemma_reachable_trans(
                    abstraction_of(slots, next),
                    abstraction_of(s1, next),
                    abstraction_of(s2, n2),
                );
                (s2, n2)
            }
        }
        (SlotState::Exclusive { .. }, SlotShape::Shared { owner, epochs }) => {
            lemma_slots_end_exclusive(slots, next, s, false);
            let s1 = slots.insert(s, StorageSlot {
                location: loc,
                state: SlotState::Idle { content: Value::Written },
            });
            let (s2, n2) = lemma_slots_publish_from_idle(s1, next, s, owner);
            assert(n2 == next);
            assert(epochs.disjoint(s2[s].state->epochs.dom()));
            let (s3, n3) = lemma_slots_add_epochs(s2, n2, s, epochs);
            assert(s3[s].state->epochs.dom() =~= epochs);
            assert forall|x: ResourceId| #[trigger] slots.contains_key(x) && x != s implies
                s3[x] == slots[x]
            by {
                assert(s1.contains_key(x));
                assert(s1[x] == slots[x]);
                assert(s2.contains_key(x));
                assert(s2[x] == s1[x]);
            };
            lemma_reachable_next(abstraction_of(slots, next), abstraction_of(s1, next));
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s1, next),
                abstraction_of(s2, n2),
            );
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s2, n2),
                abstraction_of(s3, n3),
            );
            (s3, n3)
        }
        (SlotState::Shared { owner, epochs: e1 }, SlotShape::Shared { owner: _o2, epochs: e2 }) => {
            let rem = e1.dom().difference(e2);
            let add = e2.difference(e1.dom());
            assert(rem.subset_of(e1.dom()));
            lemma_slots_remove_epochs(slots, next, s, rem);
            let kept = e1.remove_keys(rem);
            let s1 = slots.insert(s, StorageSlot {
                location: loc,
                state: SlotState::Shared { owner, epochs: kept },
            });
            assert(kept.dom() =~= e1.dom().intersect(e2));
            assert(add.disjoint(kept.dom()));
            assert(kept.dom().union(add) =~= e2);
            vstd::set_lib::lemma_set_disjoint_lens(kept.dom(), add);
            assert(kept.dom().len() + add.len() == e2.len());
            let (s2, n2) = lemma_slots_add_epochs(s1, next, s, add);
            assert(s2[s].state->epochs.dom() =~= e2);
            assert forall|x: ResourceId| #[trigger] slots.contains_key(x) && x != s implies
                s2[x] == slots[x]
            by {
                assert(s1.contains_key(x));
                assert(s1[x] == slots[x]);
            };
            assert forall|g: Generation| #[trigger] slot_has_loan(s2[s], g) implies
                slot_has_loan(slots[s], g) || next <= g
            by {
                let ep = choose|ep: EpochId|
                    #[trigger] s2[s].state->epochs.contains_key(ep) && s2[s].state->epochs[ep] == g;
                if kept.contains_key(ep) {
                    assert(e1.contains_key(ep) && e1[ep] == kept[ep]);
                    assert(s2[s].state->epochs[ep] == kept[ep]);
                } else {
                    assert(next <= s2[s].state->epochs[ep]);
                }
            }
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s1, next),
                abstraction_of(s2, n2),
            );
            (s2, n2)
        }
        (SlotState::Shared { .. }, _) => {
            assert(false);
            (slots, next)
        }
    }
}

/// Composite E-helper: updates every storage in `todo` (a subset of `slots.dom() ∩ target.dom()`)
/// to match `target`.
proof fn lemma_slots_update_set(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    todo: Set<ResourceId>,
    target: Map<ResourceId, StorageShape>,
    fenced: Set<ResourceId>,
) -> (res: (Map<ResourceId, StorageSlot>, Generation))
    requires
        slots_inv(slots, next),
        todo.subset_of(slots.dom()),
        todo.subset_of(target.dom()),
        forall|s: ResourceId| #[trigger] todo.contains(s) ==> valid_slot_step(slots[s], target[s]),
        next + set_sum(todo, |s: ResourceId| slot_update_gens(slots[s], target[s])) <= u64::MAX,
    ensures
        ({
            let (post_slots, post_next) = res;
            &&& post_next == next + set_sum(todo, |s: ResourceId| slot_update_gens(slots[s], target[s]))
            &&& slots_inv(post_slots, post_next)
            &&& post_slots.dom() == slots.dom()
            &&& forall|x: ResourceId| #[trigger] slots.contains_key(x) && !todo.contains(x) ==>
                post_slots[x] == slots[x]
            &&& forall|s: ResourceId| #[trigger] todo.contains(s) ==>
                matches_shape(post_slots[s], target[s])
            &&& forall|x: ResourceId, g: Generation|
                #[trigger] post_slots.contains_key(x) && #[trigger] slot_has_loan(post_slots[x], g) ==>
                    (slots.contains_key(x) && slot_has_loan(slots[x], g)) || next <= g
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
    decreases todo.len(),
{
    let f = |s: ResourceId| slot_update_gens(slots[s], target[s]);
    if todo.is_empty() {
        lemma_set_sum_empty(f);
        lemma_reachable_refl(abstraction_of(slots, next));
        (slots, next)
    } else {
        let s0 = todo.choose();
        let rest = todo.remove(s0);
        lemma_set_sum_remove(todo, s0, f);
        let (s1, n1) = lemma_slots_update_one(slots, next, s0, target[s0], fenced.contains(s0));
        let f1 = |s: ResourceId| slot_update_gens(s1[s], target[s]);
        assert forall|s: ResourceId| rest.contains(s) implies f1(s) == f(s) && valid_slot_step(s1[s], target[s]) by {
            assert(s != s0);
            assert(s1[s] == slots[s]);
        }
        lemma_set_sum_eq(rest, rest, f1, f);
        let (s2, n2) = lemma_slots_update_set(s1, n1, rest, target, fenced);
        assert forall|x: ResourceId, g: Generation|
            #[trigger] s2.contains_key(x) && #[trigger] slot_has_loan(s2[x], g)
        implies (slots.contains_key(x) && slot_has_loan(slots[x], g)) || next <= g by {
            if n1 <= g {
                assert(next <= g);
            } else {
                assert(s1.contains_key(x) && slot_has_loan(s1[x], g));
                if x == s0 {
                    assert(slot_has_loan(slots[s0], g) || next <= g);
                } else {
                    assert(s1[x] == slots[x]);
                }
            }
        }
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(s1, n1),
            abstraction_of(s2, n2),
        );
        (s2, n2)
    }
}

/// **General Layer-1 simulation theorem (Composite E)**:
/// Transitions any valid `(slots, next)` to a new valid `(post_slots, post_next)` matching
/// `target` in three phases:
/// 1. Drop removed storages (`slots.dom() \ target.dom()`), consuming 0 generations;
/// 2. Update surviving storages (`slots.dom() ∩ target.dom()`), consuming exact `total_update_gens`;
/// 3. Draw fresh `Idle` storages (`target.dom() \ slots.dom()`), consuming 0 generations.
proof fn lemma_slots_transition(
    slots: Map<ResourceId, StorageSlot>,
    next: Generation,
    target: Map<ResourceId, StorageShape>,
    fenced: Set<ResourceId>,
) -> (res: (Map<ResourceId, StorageSlot>, Generation))
    requires
        slots_inv(slots, next),
        target.dom().len() <= u64::MAX,
        forall|s: ResourceId| #[trigger] target.contains_key(s) && !slots.contains_key(s) ==>
            target[s].shape == SlotShape::Idle,
        forall|s: ResourceId| #[trigger] slots.contains_key(s) && #[trigger] target.contains_key(s) ==>
            valid_slot_step(slots[s], target[s]),
        next + total_update_gens(slots, target) <= u64::MAX,
    ensures
        ({
            let (post_slots, post_next) = res;
            &&& post_next == next + total_update_gens(slots, target)
            &&& slots_inv(post_slots, post_next)
            &&& matches_all(post_slots, target)
            &&& forall|x: ResourceId, g: Generation|
                #[trigger] post_slots.contains_key(x) && #[trigger] slot_has_loan(post_slots[x], g) ==>
                    (slots.contains_key(x) && slot_has_loan(slots[x], g)) || next <= g
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
{
    let removed = slots.dom().difference(target.dom());
    let kept = slots.dom().intersect(target.dom());
    let added = target.dom().difference(slots.dom());

    // Phase 1: drop removed storages.
    lemma_slots_drop_set(slots, next, removed);
    let s1 = slots.remove_keys(removed);
    assert(s1.dom() =~= kept);
    let f0 = |s: ResourceId| slot_update_gens(slots[s], target[s]);
    let f1 = |s: ResourceId| slot_update_gens(s1[s], target[s]);
    assert forall|s: ResourceId| kept.contains(s) implies f1(s) == f0(s) && valid_slot_step(s1[s], target[s]) by {
        assert(s1[s] == slots[s]);
    }
    lemma_set_sum_eq(kept, kept, f1, f0);

    // Phase 2: update surviving storages.
    let (s2, n2) = lemma_slots_update_set(s1, next, kept, target, fenced);
    assert(s2.dom() =~= kept);
    lemma_reachable_trans(
        abstraction_of(slots, next),
        abstraction_of(s1, next),
        abstraction_of(s2, n2),
    );

    // Phase 3: draw fresh `Idle` storages.
    assert(added.disjoint(s2.dom()));
    assert(s2.dom().union(added) =~= target.dom());
    vstd::set_lib::lemma_set_disjoint_lens(s2.dom(), added);
    assert(s2.dom().len() + added.len() == target.dom().len());
    lemma_slots_draw_set(s2, n2, added, target);
    let add_map = Map::new(
        added,
        |s: ResourceId| StorageSlot {
            location: target[s].location,
            state: SlotState::Idle { content: Value::Undefined },
        },
    );
    let s3 = s2.union_prefer_right(add_map);
    assert(s3.dom() =~= target.dom());
    assert forall|s: ResourceId| #[trigger] s3.contains_key(s) implies matches_shape(s3[s], target[s]) by {
        if added.contains(s) {
            assert(s3[s] == add_map[s]);
            assert(target[s].shape == SlotShape::Idle);
        } else {
            assert(kept.contains(s));
            assert(s3[s] == s2[s]);
        }
    }
    lemma_reachable_trans(
        abstraction_of(slots, next),
        abstraction_of(s2, n2),
        abstraction_of(s3, n2),
    );
    assert forall|x: ResourceId, g: Generation|
        #[trigger] s3.contains_key(x) && #[trigger] slot_has_loan(s3[x], g)
    implies (slots.contains_key(x) && slot_has_loan(slots[x], g)) || next <= g by {
        if added.contains(x) {
            assert(s3[x] == add_map[x]);
            assert(!slot_has_loan(s3[x], g));
        } else {
            assert(kept.contains(x));
            assert(s3[x] == s2[x]);
            assert(s1.contains_key(x) && s1[x] == slots[x]);
        }
    }
    (s3, n2)
}

/// Companion lemma (`HANDOFF.md:591`): even in a byte-weighted quota view, resizing an unlent
/// `Excl` resource from `m.resources[r].amount` to `new_amount` refines `Free -> Draw` without
/// revoking any loan.
pub proof fn lemma_unlent_resize_free_draw(
    m: View,
    r: ResourceId,
    new_amount: u64,
)
    requires
        model::inv(m),
        can_free(m, r),
        new_amount > 0,
        m.quotas[m.resources[r].quota].drawn - m.resources[r].amount + new_amount
            <= m.quotas[m.resources[r].quota].limit,
    ensures
        ({
            let q = m.resources[r].quota;
            let k = m.resources[r].kind;
            let post = draw(free(m, r), q, r, k, new_amount);
            &&& model::reachable(m, post)
            &&& model::inv(post)
            &&& post.resources[r].amount == new_amount
        }),
{
    let q = m.resources[r].quota;
    let k = m.resources[r].kind;
    lemma_free(m, r);
    let mid = free(m, r);
    lemma_next_free(m, r);
    assert(can_draw(mid, q, r, new_amount));
    lemma_draw(mid, q, r, k, new_amount);
    let post = draw(mid, q, r, k, new_amount);
    lemma_next_draw(mid, q, r, k, new_amount);
    lemma_reachable_next(m, mid);
    lemma_reachable_next(mid, post);
    lemma_reachable_trans(m, mid, post);
}

// ===========================================================================
// Layer 2: SpecDeviceStorage + StorageLedger -> StorageSlot map
// ===========================================================================

/// Whether storage `sto` in `s` holds a `TensorAccess::Private` tensor.
pub open spec fn is_private_storage(s: SpecDeviceStorage, sto: StorageId) -> bool {
    exists|id: TensorId|
        #[trigger] s.tensors.contains_key(id)
        && s.tensors[id].storage == sto
        && s.tensors[id].access == TensorAccess::Private
}

/// The unique `TensorAccess::Private` tensor lying in `sto` (unique under `s.tensor_inv()`).
pub open spec fn private_tensor_of(s: SpecDeviceStorage, sto: StorageId) -> TensorId {
    choose|id: TensorId|
        #[trigger] s.tensors.contains_key(id)
        && s.tensors[id].storage == sto
        && s.tensors[id].access == TensorAccess::Private
}

/// The finite set of all `EpochId` (`u64`) values.
pub open spec fn all_epochs() -> Set<EpochId> {
    Set::<EpochId>::range(0, u64::MAX).insert(u64::MAX)
}

/// The set of epochs retaining at least one tensor lying in `sto`.
pub open spec fn storage_epochs(s: SpecDeviceStorage, sto: StorageId) -> Set<EpochId> {
    all_epochs().filter(
        |ep: EpochId|
            exists|id: TensorId, r: Retainer|
                #[trigger] s.tensors.contains_key(id)
                && s.tensors[id].storage == sto
                && #[trigger] s.tensors[id].retainers.contains(r)
                && r.2 == ep,
    )
}

/// Permission shape of storage `sto` in `s`.
pub open spec fn storage_shape(s: SpecDeviceStorage, sto: StorageId) -> StorageShape {
    let rec = s.storages[sto];
    let shape = match rec.state {
        StorageState::Allocating(_) => SlotShape::Idle,
        StorageState::Allocated(holder) => match holder {
            StorageHolder::Proc(p) => SlotShape::Exclusive(p),
            StorageHolder::Move | StorageHolder::Derive(_) => SlotShape::Idle,
        },
        StorageState::Retained => {
            if is_private_storage(s, sto) {
                let id = private_tensor_of(s, sto);
                match s.tensors[id].writer {
                    Some(w) => SlotShape::Exclusive(w),
                    None => SlotShape::Idle,
                }
            } else {
                SlotShape::Shared {
                    owner: rec.owner,
                    epochs: storage_epochs(s, sto),
                }
            }
        }
    };
    StorageShape { location: rec.location, shape }
}

/// Map of permission shapes for every storage currently held by `s`.
pub open spec fn storage_shapes(s: SpecDeviceStorage) -> Map<StorageId, StorageShape> {
    Map::new(s.storages.dom(), |sto: StorageId| storage_shape(s, sto))
}

/// Ghost history tracking the live permission-ledger loan generations for each [`DeviceStorage`]
/// storage. Coupled to [`SpecDeviceStorage`] by [`track_inv`], this Abadi-Lamport history
/// variable preserves monotonic loan generations across retain/unretain and writer-handover
/// cycles without adding runtime fields to [`DeviceStorage`].
pub ghost struct StorageLedger {
    pub slots: Map<ResourceId, StorageSlot>,
    pub next: Generation,
}

impl StorageLedger {
    /// Initial empty ledger tracking state matching `spec_init`.
    pub open spec fn empty() -> StorageLedger {
        StorageLedger { slots: Map::empty(), next: 0 }
    }
}

/// Coupling invariant relating a [`SpecDeviceStorage`] state `s` to its ghost ledger state `h`.
pub open spec fn track_inv(s: SpecDeviceStorage, h: StorageLedger) -> bool {
    slots_inv(h.slots, h.next) && matches_all(h.slots, storage_shapes(s))
}

/// Abstraction function mapping a tracked [`DeviceStorage`] state to a permission-ledger [`View`].
pub open spec fn abstraction(h: StorageLedger) -> View {
    abstraction_of(h.slots, h.next)
}

/// Exact number of fresh ledger loan generations needed to refine a step from `h_pre` to `post`.
pub open spec fn step_loan_budget(h_pre: StorageLedger, post: SpecDeviceStorage) -> nat {
    total_update_gens(h_pre.slots, storage_shapes(post))
}

/// Initial location quota map (`0 .. 2^32`, each capped at `u64::MAX` storage objects).
pub open spec fn initial_quotas() -> Map<QuotaId, Quota> {
    Map::new(all_location_quotas(), |_q: QuotaId| Quota { limit: u64::MAX, drawn: 0 })
}

/// Storages of `Private` tensors currently written by `proc_id`.
pub open spec fn writer_storages(s: SpecDeviceStorage, proc_id: ProcId) -> Set<StorageId> {
    s.storages.dom().filter(
        |sto: StorageId|
            s.storages[sto].state == StorageState::Retained
            && is_private_storage(s, sto)
            && s.tensors[private_tensor_of(s, sto)].writer == Some(proc_id),
    )
}

/// Storages of `Private` tensors whose current writer has finished fencing (`RevocationState::Done`,
/// implying `!alive` by `proc_inv`).
pub open spec fn fenced_writer_storages(s: SpecDeviceStorage) -> Set<StorageId> {
    s.storages.dom().filter(
        |sto: StorageId|
            s.storages[sto].state == StorageState::Retained
            && is_private_storage(s, sto)
            && match s.tensors[private_tensor_of(s, sto)].writer {
                Some(w) => s.procs.contains_key(w) && s.procs[w].shoot == RevocationState::Done,
                None => false,
            },
    )
}

// ---------------------------------------------------------------------------
// Layer-2 structural helpers
// ---------------------------------------------------------------------------

/// Under `tensor_inv`, a `Private` tensor is the unique tensor in its storage.
proof fn lemma_private_storage_unique(s: SpecDeviceStorage, sto: StorageId, id: TensorId)
    requires
        s.tensor_inv(),
        s.tensors.contains_key(id),
        s.tensors[id].storage == sto,
        s.tensors[id].access == TensorAccess::Private,
    ensures
        is_private_storage(s, sto),
        private_tensor_of(s, sto) == id,
{
    assert(is_private_storage(s, sto));
    let id2 = private_tensor_of(s, sto);
    if id2 != id {
        assert(s.tensors[id2].storage != s.tensors[id].storage);
    }
}

/// Under `tensor_inv`, a storage containing any `Shared` tensor is not private.
proof fn lemma_shared_storage_non_private(s: SpecDeviceStorage, sto: StorageId, id: TensorId)
    requires
        s.tensor_inv(),
        s.tensors.contains_key(id),
        s.tensors[id].storage == sto,
        s.tensors[id].access == TensorAccess::Shared,
    ensures
        !is_private_storage(s, sto),
{
    if is_private_storage(s, sto) {
        let id2 = private_tensor_of(s, sto);
        assert(id2 != id);
        assert(s.tensors[id2].storage != s.tensors[id].storage);
    }
}

/// An injective map has `m.dom().len() == m.values().len()`.
proof fn lemma_injective_map_dom_len_eq_values_len<K, V>(m: Map<K, V>)
    requires
        forall|k1: K, k2: K|
            #[trigger] m.contains_key(k1) && #[trigger] m.contains_key(k2) && k1 != k2
                ==> m[k1] != m[k2],
    ensures
        m.dom().len() == m.values().len(),
    decreases m.dom().len(),
{
    if m.dom().is_empty() {
        assert(m.values() =~= Set::<V>::empty());
    } else {
        let k0 = m.dom().choose();
        let m1 = m.remove(k0);
        lemma_injective_map_dom_len_eq_values_len(m1);
        assert(!m1.values().contains(m[k0])) by {
            if m1.values().contains(m[k0]) {
                let k1 = choose|k1: K| #[trigger] m1.contains_key(k1) && m1[k1] == m[k0];
                assert(k1 != k0 && m.contains_key(k1) && m[k1] == m[k0]);
            }
        }
        assert(m.values() =~= m1.values().insert(m[k0])) by {
            assert forall|v: V| m.values().contains(v) <==> m1.values().insert(m[k0]).contains(v) by {
                if m.values().contains(v) {
                    let k1 = choose|k1: K| #[trigger] m.contains_key(k1) && m[k1] == v;
                    if k1 != k0 {
                        assert(m1.contains_key(k1) && m1[k1] == v);
                    }
                }
                if m1.values().insert(m[k0]).contains(v) {
                    if v == m[k0] {
                        assert(m.contains_key(k0) && m[k0] == v);
                    } else {
                        let k1 = choose|k1: K| #[trigger] m1.contains_key(k1) && m1[k1] == v;
                        assert(m.contains_key(k1) && m[k1] == v);
                    }
                }
            }
        }
    }
}

/// An injective map into `[0, next)` has domain cardinality at most `next`.
proof fn lemma_injective_map_len_le_next(epochs: Map<EpochId, Generation>, next: Generation)
    requires
        forall|ep: EpochId| #[trigger] epochs.contains_key(ep) ==> epochs[ep] < next,
        forall|ep1: EpochId, ep2: EpochId|
            #[trigger] epochs.contains_key(ep1) && #[trigger] epochs.contains_key(ep2)
            && ep1 != ep2 ==> epochs[ep1] != epochs[ep2],
    ensures
        epochs.dom().len() <= next,
{
    broadcast use vstd::set_lib::range_set_properties;
    let vals = epochs.values();
    let r = Set::<Generation>::range(0, next);
    assert(vals.subset_of(r)) by {
        assert forall|g: Generation| #[trigger] vals.contains(g) implies r.contains(g) by {
            let ep = choose|ep: EpochId| #[trigger] epochs.contains_key(ep) && epochs[ep] == g;
            assert(epochs[ep] < next);
        }
    }
    lemma_injective_map_dom_len_eq_values_len(epochs);
    vstd::set_lib::lemma_len_subset(vals, r);
}

/// Helper: shows `step_loan_budget(h_pre, post) == 0` whenever every surviving storage requires 0
/// fresh generations.
proof fn lemma_zero_loan_budget(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
)
    requires
        track_inv(pre, h_pre),
        forall|s: StorageId|
            #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s) ==>
                slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0,
    ensures
        step_loan_budget(h_pre, post) == 0,
{
    let target = storage_shapes(post);
    let kept = h_pre.slots.dom().intersect(target.dom());
    let f = |s: ResourceId| slot_update_gens(h_pre.slots[s], target[s]);
    assert forall|s: ResourceId| kept.contains(s) implies f(s) == 0nat by {
        assert(pre.storages.contains_key(s) && post.storages.contains_key(s));
        assert(target[s] == storage_shape(post, s));
    }
    lemma_set_sum_eq(kept, kept, f, |_s: ResourceId| 0nat);
    lemma_set_sum_zero_const(kept);
}

/// Helper: when `storage_shape(post, s) == storage_shape(pre, s)`, updating `h_pre.slots[s]`
/// consumes 0 generations.
proof fn lemma_same_shape_zero_gens(slot: StorageSlot, shape: StorageShape)
    requires
        matches_shape(slot, shape),
    ensures
        slot_update_gens(slot, shape) == 0,
{
    match (slot.state, shape.shape) {
        (SlotState::Shared { epochs: e1, .. }, SlotShape::Shared { epochs: e2, .. }) => {
            assert(e2.difference(e1.dom()) =~= Set::<EpochId>::empty());
        }
        _ => {}
    }
}

/// Core Layer-2 simulation bridge: given structural location/sharing preservation across a
/// `SpecDeviceStorage` step, invokes [`lemma_slots_transition`] to produce `h_post` refining the
/// step into `model::reachable`.
proof fn lemma_spec_transition(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    fenced: Set<StorageId>,
) -> (h_post: StorageLedger)
    requires
        track_inv(pre, h_pre),
        post.storages.dom().len() <= u64::MAX,
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
        forall|s: StorageId|
            #[trigger] post.storages.contains_key(s) && !pre.storages.contains_key(s) ==>
                storage_shape(post, s).shape == SlotShape::Idle,
        forall|s: StorageId|
            #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s) ==> {
                &&& pre.storages[s].location == post.storages[s].location
                &&& (storage_shape(pre, s).shape is Shared ==> {
                    &&& storage_shape(post, s).shape is Shared
                    &&& pre.storages[s].owner == post.storages[s].owner
                })
            },
    ensures
        track_inv(post, h_post),
        h_post.next == h_pre.next + step_loan_budget(h_pre, post),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    let target = storage_shapes(post);
    let kept = h_pre.slots.dom().intersect(target.dom());
    let f = |s: ResourceId| slot_update_gens(h_pre.slots[s], target[s]);
    assert(target.dom() =~= post.storages.dom());
    assert forall|s: ResourceId|
        #[trigger] target.contains_key(s) && !h_pre.slots.contains_key(s)
    implies target[s].shape == SlotShape::Idle by {
        assert(post.storages.contains_key(s) && !pre.storages.contains_key(s));
    }
    assert forall|s: ResourceId|
        #[trigger] h_pre.slots.contains_key(s) && #[trigger] target.contains_key(s)
    implies valid_slot_step(h_pre.slots[s], target[s]) by {
        assert(pre.storages.contains_key(s) && post.storages.contains_key(s));
        assert(matches_shape(h_pre.slots[s], storage_shape(pre, s)));
        assert(kept.contains(s));
        lemma_set_sum_remove(kept, s, f);
        assert(slot_update_gens(h_pre.slots[s], target[s]) <= total_update_gens(h_pre.slots, target));
        match (h_pre.slots[s].state, target[s].shape) {
            (SlotState::Shared { owner: o1, epochs: e1 }, SlotShape::Shared { owner: o2, epochs: e2 }) => {
                assert(storage_shape(pre, s).shape is Shared);
                assert(o1 == pre.storages[s].owner);
                assert(o2 == post.storages[s].owner);
                lemma_injective_map_len_le_next(e1, h_pre.next);
                let inter = e2.intersect(e1.dom());
                let diff = e2.difference(e1.dom());
                assert(inter.subset_of(e1.dom()));
                vstd::set_lib::lemma_len_subset(inter, e1.dom());
                assert(inter.disjoint(diff));
                assert(inter.union(diff) =~= e2);
                vstd::set_lib::lemma_set_disjoint_lens(inter, diff);
                assert(e2.len() == inter.len() + diff.len());
                assert(e2.len() <= h_pre.next + diff.len());
                assert(e2.len() <= WHOLE);
            }
            (SlotState::Shared { .. }, _) => {
                assert(storage_shape(pre, s).shape is Shared);
                assert(false);
            }
            (_, SlotShape::Shared { epochs: e2, .. }) => {
                assert(e2.len() <= slot_update_gens(h_pre.slots[s], target[s]));
                assert(e2.len() <= WHOLE);
            }
            _ => {}
        }
    }
    let (post_slots, post_next) = lemma_slots_transition(h_pre.slots, h_pre.next, target, fenced);
    StorageLedger { slots: post_slots, next: post_next }
}

// ---------------------------------------------------------------------------
// Init, Invariant Bridge, and Machine Storage-Count Bound
// ---------------------------------------------------------------------------

/// Initial-state refinement: `spec_init(s)` refines `model::initial(initial_quotas())` under
/// [`StorageLedger::empty`].
pub proof fn lemma_init_refines(s: SpecDeviceStorage)
    requires
        spec_init(s),
    ensures
        track_inv(s, StorageLedger::empty()),
        model::inv(abstraction(StorageLedger::empty())),
        abstraction(StorageLedger::empty()) == model::initial(initial_quotas()),
{
    broadcast use vstd::set_lib::range_set_properties;
    let h = StorageLedger::empty();
    let target = storage_shapes(s);
    assert(target.dom() =~= Set::<StorageId>::empty());
    assert(h.slots.dom() =~= target.dom());
    assert(slots_inv(h.slots, h.next));
    assert(track_inv(s, h));
    lemma_slots_abstraction_inv(h.slots, h.next);
    let m = abstraction(h);
    let init = model::initial(initial_quotas());
    lemma_abstraction_of_facts(h.slots, h.next);
    assert(m.resources =~= init.resources);
    assert(m.loans =~= init.loans);
    assert(m.fragments =~= init.fragments);
    assert(m.covered =~= init.covered);
    assert(m.quotas =~= init.quotas) by {
        assert(m.quotas.dom() =~= init.quotas.dom());
        assert forall|q: QuotaId| #[trigger] m.quotas.contains_key(q) implies m.quotas[q] == init.quotas[q] by {
            assert(slots_at(h.slots, q) =~= Set::<ResourceId>::empty());
        }
    }
    assert(m =~= init);
}

/// Invariant bridge: any tracked [`SpecDeviceStorage`] satisfying `spec_inv` and `track_inv`
/// induces a valid permission-ledger state (`model::inv`).
pub proof fn lemma_abstraction_inv(s: SpecDeviceStorage, h: StorageLedger)
    requires
        s.spec_inv(),
        track_inv(s, h),
    ensures
        model::inv(abstraction(h)),
{
    lemma_slots_abstraction_inv(h.slots, h.next);
}

/// Concrete [`DeviceStorage`] storage-count bound: `machine_inv()` bounds every live storage id
/// strictly below `self.next_storage: u64`, so `storages.dom().len() <= u64::MAX` automatically.
pub proof fn lemma_machine_storage_ids_bounded(m: DeviceStorage)
    requires
        m.machine_inv(),
    ensures
        m.abstract_state().storages.dom().len() <= u64::MAX,
{
    broadcast use vstd::set_lib::range_set_properties;
    m.lemma_inv();
    m.lemma_abstract_state();
    let s = m.abstract_state();
    let r = Set::<StorageId>::range(0, m.next_storage);
    assert(s.storages.dom().subset_of(r)) by {
        assert forall|sto: StorageId| #[trigger] s.storages.dom().contains(sto) implies r.contains(sto) by {
            assert(s.storages.contains_key(sto));
            assert(sto < m.next_storage);
        }
    }
    vstd::set_lib::lemma_len_subset(s.storages.dom(), r);
    assert(s.storages.dom().len() <= m.next_storage);
}

// ---------------------------------------------------------------------------
// Per-Operation Refinement Lemmas (all 41 actions of `spec_next`)
// ---------------------------------------------------------------------------

/// Stuttering refinement: any step that leaves both `storages` and `tensors` unchanged refines
/// zero ledger steps (0 generations, `h_post == h_pre`).
pub proof fn lemma_unchanged_storages_tensors_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
) -> (h_post: StorageLedger)
    requires
        track_inv(pre, h_pre),
        post.storages == pre.storages,
        post.tensors == pre.tensors,
    ensures
        h_post == h_pre,
        step_loan_budget(h_pre, post) == 0,
        track_inv(post, h_post),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
{
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies storage_shape(post, s) == storage_shape(pre, s)
        && slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0
    by {
        assert(is_private_storage(post, s) == is_private_storage(pre, s)) by {
            assert forall|id: TensorId|
                (post.tensors.contains_key(id) && post.tensors[id].storage == s
                    && post.tensors[id].access == TensorAccess::Private)
                <==> (pre.tensors.contains_key(id) && pre.tensors[id].storage == s
                    && pre.tensors[id].access == TensorAccess::Private)
            by {}
        }
        assert(storage_epochs(post, s) =~= storage_epochs(pre, s));
        assert(storage_shape(post, s) == storage_shape(pre, s));
        lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
    }
    lemma_zero_loan_budget(pre, post, h_pre);
    assert(storage_shapes(post) =~= storage_shapes(pre));
    lemma_reachable_refl(abstraction(h_pre));
    h_pre
}

/// Shared refinement for `spec_dropped` + `spec_settled` actions (`Claim`, `Unclaim`,
/// `KeepWeights`, `Unretain`): consumes 0 generations and returns dropped shares / frees emptied
/// storages.
proof fn lemma_drop_settle_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    gone: spec_fn((TensorKey, LocationId), SpecTensor, Retainer) -> bool,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_dropped(pre.tensors, post.tensors, gone),
        spec_settled(pre.storages, post.tensors, post.storages),
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert(post.storages.dom().subset_of(pre.storages.dom()));
    vstd::set_lib::lemma_len_subset(post.storages.dom(), pre.storages.dom());
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies {
        &&& pre.storages[s].location == post.storages[s].location
        &&& (storage_shape(pre, s).shape is Shared ==> {
            &&& storage_shape(post, s).shape is Shared
            &&& pre.storages[s].owner == post.storages[s].owner
        })
        &&& slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0
    } by {
        assert(post.storages[s] == pre.storages[s]);
        assert(matches_shape(h_pre.slots[s], storage_shape(pre, s)));
        match pre.storages[s].state {
            StorageState::Allocating(_) | StorageState::Allocated(_) => {
                lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
            }
            StorageState::Retained => {
                if is_private_storage(pre, s) {
                    let id = private_tensor_of(pre, s);
                    // `spec_settled` guarantees some tensor still lies in `s` in `post`;
                    // `tensor_inv` says `id` was the ONLY tensor in `s` in `pre`.
                    let id2 = choose|id2: TensorId|
                        #[trigger] post.tensors.contains_key(id2) && post.tensors[id2].storage == s;
                    assert(pre.tensors.contains_key(id2) && pre.tensors[id2].storage == s);
                    if id2 != id {
                        assert(pre.tensors[id2].storage != pre.tensors[id].storage);
                    }
                    assert(post.tensors.contains_key(id));
                    assert(post.tensors[id].storage == s && post.tensors[id].access == TensorAccess::Private);
                    assert(is_private_storage(post, s));
                    let pid = private_tensor_of(post, s);
                    assert(pre.tensors.contains_key(pid) && pre.tensors[pid].storage == s);
                    if pid != id {
                        assert(pre.tensors[pid].storage != pre.tensors[id].storage);
                    }
                    assert(post.tensors[pid].writer == pre.tensors[id].writer);
                    assert(storage_shape(post, s) == storage_shape(pre, s));
                    lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
                } else {
                    assert(!is_private_storage(post, s)) by {
                        if is_private_storage(post, s) {
                            let id = private_tensor_of(post, s);
                            assert(pre.tensors.contains_key(id));
                            assert(pre.tensors[id].storage == s
                                && pre.tensors[id].access == TensorAccess::Private);
                        }
                    }
                    assert(storage_epochs(post, s).subset_of(storage_epochs(pre, s))) by {
                        assert forall|ep: EpochId| #[trigger] storage_epochs(post, s).contains(ep)
                        implies storage_epochs(pre, s).contains(ep) by {
                            let (id, r) = choose|id: TensorId, r: Retainer|
                                #[trigger] post.tensors.contains_key(id)
                                && post.tensors[id].storage == s
                                && #[trigger] post.tensors[id].retainers.contains(r)
                                && r.2 == ep;
                            assert(pre.tensors.contains_key(id));
                            assert(pre.tensors[id].storage == s);
                            assert(pre.tensors[id].retainers.contains(r));
                        }
                    }
                    assert(h_pre.slots[s].state is Shared);
                    assert(h_pre.slots[s].state->epochs.dom() == storage_epochs(pre, s));
                    assert(storage_epochs(post, s).difference(h_pre.slots[s].state->epochs.dom())
                        =~= Set::<EpochId>::empty());
                }
            }
        }
    }
    lemma_zero_loan_budget(pre, post, h_pre);
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_claim`: drops retired/unclaimed retainers and settles emptied storages
/// (0 generations).
pub proof fn lemma_claim_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    head: HeadId,
    claimant: ClaimantId,
    scopes: Set<ScopeId>,
    epoch: EpochId,
    retire: Set<EpochId>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_claim(pre, post, head, claimant, scopes, epoch, retire),
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    let d = pre.heads[head].0;
    let dep0 = pre.dep_of(d);
    let held = dep0.head == Some(head);
    let trial = dep0.epochs.difference(dep0.published);
    let retired = if held { retire } else { retire.union(trial.remove(epoch)) };
    let epochs1 = (if held { dep0.epochs } else { Set::empty() }).insert(epoch).difference(retired);
    let pub1 = (if held { dep0.published } else { Set::empty() }).intersect(epochs1);
    let disc1 = if held { dep0.discarded.union(trial.intersect(retired)) } else { Set::empty() };
    let claim1: nat = if held { dep0.claim } else { dep0.claim + 1 };
    let named0 = if held { dep0.named } else { Map::empty() };
    let named1 = spec_claim_named(epochs1, named0, epoch, claimant, scopes);
    let dep1 = SpecDep {
        claim: claim1,
        head: Some(head),
        epochs: epochs1,
        published: pub1,
        discarded: disc1,
        named: named1,
    };
    let named_now = dep1.named_scopes(epoch);
    lemma_drop_settle_refines(pre, post, h_pre, gone_claim(d, retired, epoch, named_now))
}

/// Refinement of `spec_unclaim` (0 generations).
pub proof fn lemma_unclaim_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    head: HeadId,
    epoch: EpochId,
    scopes: Set<ScopeId>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_unclaim(pre, post, head, epoch, scopes),
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    let d = pre.heads[head].0;
    lemma_drop_settle_refines(pre, post, h_pre, gone_unclaim(d, epoch, scopes))
}

/// Refinement of `spec_keep_weights` (0 generations).
pub proof fn lemma_keep_weights_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    head: HeadId,
    epochs: Set<EpochId>,
    keep_exclusive: Set<TensorKey>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_keep_weights(pre, post, head, epochs, keep_exclusive),
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    let d = pre.heads[head].0;
    lemma_drop_settle_refines(pre, post, h_pre, gone_keep_weights(d, epochs, keep_exclusive))
}

/// Refinement of `spec_unretain` (0 generations).
pub proof fn lemma_unretain_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
    dropped: Set<(TensorKey, LocationId)>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_unretain(pre, post, proc_id, dropped),
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    let ret = pre.retainer_of(proc_id);
    lemma_drop_settle_refines(pre, post, h_pre, gone_unretain(ret, dropped))
}

/// Refinement of `spec_retain`: adds `proc_id`'s retainer on listed tensors, drops it elsewhere,
/// and settles emptied storages.
pub proof fn lemma_retain_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
    keys: Set<(TensorKey, LocationId)>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_retain(pre, post, proc_id, keys),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        track_inv(post, h_post),
        h_post.next == h_pre.next + step_loan_budget(h_pre, post),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    let ret = pre.retainer_of(proc_id);
    let listed = spec_get_found(pre, proc_id, keys);
    let mid = spec_retain_listed(pre.tensors, ret, listed);
    assert(post.storages.dom().subset_of(pre.storages.dom()));
    vstd::set_lib::lemma_len_subset(post.storages.dom(), pre.storages.dom());
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies {
        &&& pre.storages[s].location == post.storages[s].location
        &&& (storage_shape(pre, s).shape is Shared ==> {
            &&& storage_shape(post, s).shape is Shared
            &&& pre.storages[s].owner == post.storages[s].owner
        })
    } by {
        assert(post.storages[s] == pre.storages[s]);
        if storage_shape(pre, s).shape is Shared {
            assert(pre.storages[s].state == StorageState::Retained);
            assert(!is_private_storage(pre, s));
            assert(!is_private_storage(post, s)) by {
                if is_private_storage(post, s) {
                    let id = private_tensor_of(post, s);
                    assert(mid.contains_key(id));
                    assert(pre.tensors.contains_key(id));
                    assert(pre.tensors[id].storage == s
                        && pre.tensors[id].access == TensorAccess::Private);
                }
            }
        }
    }
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_allocate`: draws one fresh unlent `Idle` storage (0 generations).
pub proof fn lemma_allocate_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
    storage: StorageId,
    location: LocationId,
    bytes: nat,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_allocate(pre, post, proc_id, storage, location, bytes),
        post.storages.dom().len() <= u64::MAX,
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies storage_shape(post, s) == storage_shape(pre, s)
        && slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0
    by {
        assert(s != storage && post.storages[s] == pre.storages[s]);
        assert(is_private_storage(post, s) == is_private_storage(pre, s));
        assert(storage_epochs(post, s) =~= storage_epochs(pre, s));
        lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
    }
    lemma_zero_loan_budget(pre, post, h_pre);
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_allocate_batch`: draws a fresh batch of `Idle` storages (0 generations).
pub proof fn lemma_allocate_batch_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
    location: LocationId,
    batch: Map<StorageId, nat>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_allocate_batch(pre, post, proc_id, location, batch),
        post.storages.dom().len() <= u64::MAX,
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies storage_shape(post, s) == storage_shape(pre, s)
        && slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0
    by {
        assert(!batch.contains_key(s) && post.storages[s] == pre.storages[s]);
        assert(is_private_storage(post, s) == is_private_storage(pre, s));
        assert(storage_epochs(post, s) =~= storage_epochs(pre, s));
        lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
    }
    lemma_zero_loan_budget(pre, post, h_pre);
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_allocated`: lends `PermissionMode::Whole` (`Lifetime::Completion`) on `storage` to its
/// requesting worker (exact budget = 1 generation).
pub proof fn lemma_allocated_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    storage: StorageId,
    observed: nat,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_allocated(pre, post, storage, observed),
        h_pre.next < u64::MAX,
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 1,
        h_post.next == h_pre.next + 1,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert(post.storages.dom() =~= pre.storages.dom());
    let target = storage_shapes(post);
    let kept = h_pre.slots.dom().intersect(target.dom());
    assert(kept =~= pre.storages.dom());
    let f = |s: ResourceId| slot_update_gens(h_pre.slots[s], target[s]);
    assert(kept.contains(storage));
    lemma_set_sum_remove(kept, storage, f);
    assert(storage_shape(pre, storage).shape == SlotShape::Idle);
    assert(matches_shape(h_pre.slots[storage], storage_shape(pre, storage)));
    assert(h_pre.slots[storage].state is Idle);
    assert(target[storage].shape is Exclusive);
    assert(f(storage) == 1);
    let rest = kept.remove(storage);
    assert forall|s: ResourceId| rest.contains(s) implies f(s) == 0nat by {
        assert(s != storage && post.storages[s] == pre.storages[s]);
        assert(is_private_storage(post, s) == is_private_storage(pre, s));
        assert(storage_epochs(post, s) =~= storage_epochs(pre, s));
        assert(target[s] == storage_shape(pre, s));
        lemma_same_shape_zero_gens(h_pre.slots[s], target[s]);
    }
    lemma_set_sum_eq(rest, rest, f, |_s: ResourceId| 0nat);
    lemma_set_sum_zero_const(rest);
    assert(step_loan_budget(h_pre, post) == 1);
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies {
        &&& pre.storages[s].location == post.storages[s].location
        &&& (storage_shape(pre, s).shape is Shared ==> {
            &&& storage_shape(post, s).shape is Shared
            &&& pre.storages[s].owner == post.storages[s].owner
        })
    } by {
        if s != storage {
            assert(post.storages[s] == pre.storages[s]);
            assert(is_private_storage(post, s) == is_private_storage(pre, s));
            assert(storage_epochs(post, s) =~= storage_epochs(pre, s));
        }
    }
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_allocated_batch`: lends `PermissionMode::Whole` (`Lifetime::Completion`) on every
/// storage in `batch` to its requesting worker (exact budget = `batch.dom().len()`).
pub proof fn lemma_allocated_batch_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    batch: Map<StorageId, nat>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_allocated_batch(pre, post, batch),
        h_pre.next + batch.dom().len() <= u64::MAX,
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == batch.dom().len(),
        h_post.next == h_pre.next + batch.dom().len(),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    let (p, _d, _loc) = choose|p: ProcId, d: DeploymentId, loc: LocationId| {
        &&& pre.is_connected(p)
        &&& forall|s: StorageId| #[trigger] batch.contains_key(s) ==> {
            &&& pre.storages.contains_key(s)
            &&& pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(p))
            &&& pre.storages[s].owner == d
            &&& pre.storages[s].location == loc
            &&& pre.storages[s].size <= batch[s]
        }
        &&& post.storages == pre.storages.union_prefer_right(
            Map::new(
                batch.dom(),
                |s: StorageId| SpecStorage {
                    size: batch[s],
                    state: StorageState::Allocated(StorageHolder::Proc(p)),
                    ..pre.storages[s]
                },
            ),
        )
        &&& spec_fits_at(post, d, loc)
        &&& post.device_fits(loc)
    };
    assert(post.storages.dom() =~= pre.storages.dom());
    let target = storage_shapes(post);
    let kept = h_pre.slots.dom().intersect(target.dom());
    assert(kept =~= pre.storages.dom());
    let f = |s: ResourceId| slot_update_gens(h_pre.slots[s], target[s]);
    assert forall|s: StorageId| #[trigger] kept.contains(s) implies {
        &&& f(s) == (if batch.contains_key(s) { 1nat } else { 0nat })
        &&& pre.storages[s].location == post.storages[s].location
        &&& (storage_shape(pre, s).shape is Shared ==> {
            &&& storage_shape(post, s).shape is Shared
            &&& pre.storages[s].owner == post.storages[s].owner
        })
    } by {
        if batch.contains_key(s) {
            assert(storage_shape(pre, s).shape == SlotShape::Idle);
            assert(matches_shape(h_pre.slots[s], storage_shape(pre, s)));
            assert(h_pre.slots[s].state is Idle);
            assert(target[s].shape == SlotShape::Exclusive(p));
        } else {
            assert(post.storages[s] == pre.storages[s]);
            assert(is_private_storage(post, s) == is_private_storage(pre, s));
            assert(storage_epochs(post, s) =~= storage_epochs(pre, s));
            assert(target[s] == storage_shape(pre, s));
            lemma_same_shape_zero_gens(h_pre.slots[s], target[s]);
        }
    }
    let ind = |s: ResourceId| if batch.contains_key(s) { 1nat } else { 0nat };
    lemma_set_sum_eq(kept, kept, f, ind);
    assert(batch.dom().subset_of(kept));
    lemma_set_sum_indicator(kept, batch.dom());
    assert(step_loan_budget(h_pre, post) == batch.dom().len());
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Helper: summing the indicator of `sub ⊆ all` over `all` yields `sub.len()`.
proof fn lemma_set_sum_indicator<K>(all: Set<K>, sub: Set<K>)
    requires
        sub.subset_of(all),
    ensures
        set_sum(all, |x: K| if sub.contains(x) { 1nat } else { 0nat }) == sub.len(),
    decreases all.len(),
{
    let ind = |x: K| if sub.contains(x) { 1nat } else { 0nat };
    if all.is_empty() {
        assert(sub =~= Set::<K>::empty());
        lemma_set_sum_empty(ind);
    } else {
        let x0 = all.choose();
        let rest_all = all.remove(x0);
        if sub.contains(x0) {
            let rest_sub = sub.remove(x0);
            assert(rest_sub.subset_of(rest_all));
            lemma_set_sum_indicator(rest_all, rest_sub);
            let ind2 = |x: K| if rest_sub.contains(x) { 1nat } else { 0nat };
            lemma_set_sum_eq(rest_all, rest_all, ind, ind2);
        } else {
            assert(sub.subset_of(rest_all));
            lemma_set_sum_indicator(rest_all, sub);
        }
    }
}

/// Refinement of `spec_unallocate`: frees one pending storage (0 generations).
pub proof fn lemma_unallocate_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    storage: StorageId,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_unallocate(pre, post, storage),
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert(post.storages.dom().subset_of(pre.storages.dom()));
    vstd::set_lib::lemma_len_subset(post.storages.dom(), pre.storages.dom());
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies storage_shape(post, s) == storage_shape(pre, s)
        && slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0
    by {
        assert(post.storages[s] == pre.storages[s]);
        assert(is_private_storage(post, s) == is_private_storage(pre, s));
        assert(storage_epochs(post, s) =~= storage_epochs(pre, s));
        lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
    }
    lemma_zero_loan_budget(pre, post, h_pre);
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_unallocate_batch`: frees a pending batch (0 generations).
pub proof fn lemma_unallocate_batch_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    storages: Set<StorageId>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_unallocate_batch(pre, post, storages),
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert(post.storages.dom().subset_of(pre.storages.dom()));
    vstd::set_lib::lemma_len_subset(post.storages.dom(), pre.storages.dom());
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies storage_shape(post, s) == storage_shape(pre, s)
        && slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0
    by {
        assert(post.storages[s] == pre.storages[s]);
        assert(is_private_storage(post, s) == is_private_storage(pre, s));
        assert(storage_epochs(post, s) =~= storage_epochs(pre, s));
        lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
    }
    lemma_zero_loan_budget(pre, post, h_pre);
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_disconnect_proc`: returns and frees all un-put `Allocated(Proc(proc_id))`
/// storages held by the disconnecting worker (0 generations).
pub proof fn lemma_disconnect_proc_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_disconnect_proc(pre, post, proc_id),
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert(post.storages.dom().subset_of(pre.storages.dom()));
    vstd::set_lib::lemma_len_subset(post.storages.dom(), pre.storages.dom());
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies storage_shape(post, s) == storage_shape(pre, s)
        && slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0
    by {
        assert(post.storages[s] == pre.storages[s]);
        assert(is_private_storage(post, s) == is_private_storage(pre, s));
        assert(storage_epochs(post, s) =~= storage_epochs(pre, s));
        lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
    }
    lemma_zero_loan_budget(pre, post, h_pre);
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_move_begin`: draws fresh `Idle` target storages (0 generations).
pub proof fn lemma_move_begin_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    head: HeadId,
    targets: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_move_begin(pre, post, head, targets),
        post.storages.dom().len() <= u64::MAX,
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies storage_shape(post, s) == storage_shape(pre, s)
        && slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0
    by {
        assert(!targets.contains_key(s) && post.storages[s] == pre.storages[s]);
        assert(is_private_storage(post, s) == is_private_storage(pre, s));
        assert(storage_epochs(post, s) =~= storage_epochs(pre, s));
        lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
    }
    lemma_zero_loan_budget(pre, post, h_pre);
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_derive`: draws one fresh `Idle` derivation storage (0 generations).
pub proof fn lemma_derive_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
    storage: StorageId,
    key: TensorKey,
    location: LocationId,
    bytes: nat,
    len: nat,
    sources: Set<TensorId>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_derive(pre, post, proc_id, storage, key, location, bytes, len, sources),
        post.storages.dom().len() <= u64::MAX,
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies storage_shape(post, s) == storage_shape(pre, s)
        && slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0
    by {
        assert(s != storage && post.storages[s] == pre.storages[s]);
        assert(is_private_storage(post, s) == is_private_storage(pre, s));
        assert(storage_epochs(post, s) =~= storage_epochs(pre, s));
        lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
    }
    lemma_zero_loan_budget(pre, post, h_pre);
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_release_write`: voluntarily returns the worker's `PermissionMode::Whole` loans
/// (`Step::Return`, 0 generations).
pub proof fn lemma_release_write_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
    keys: Set<TensorKey>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_release_write(pre, post, proc_id, keys),
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies {
        &&& pre.storages[s].location == post.storages[s].location
        &&& (storage_shape(pre, s).shape is Shared ==> {
            &&& storage_shape(post, s).shape is Shared
            &&& pre.storages[s].owner == post.storages[s].owner
        })
        &&& slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0
    } by {
        assert(post.storages[s] == pre.storages[s]);
        assert(matches_shape(h_pre.slots[s], storage_shape(pre, s)));
        assert(is_private_storage(post, s) == is_private_storage(pre, s)) by {
            assert forall|id: TensorId|
                (post.tensors.contains_key(id) && post.tensors[id].storage == s
                    && post.tensors[id].access == TensorAccess::Private)
                <==> (pre.tensors.contains_key(id) && pre.tensors[id].storage == s
                    && pre.tensors[id].access == TensorAccess::Private)
            by {}
        }
        assert(storage_epochs(post, s) =~= storage_epochs(pre, s)) by {
            assert forall|ep: EpochId| storage_epochs(post, s).contains(ep) <==> storage_epochs(pre, s).contains(ep) by {
                if storage_epochs(post, s).contains(ep) {
                    let (id, r) = choose|id: TensorId, r: Retainer|
                        #[trigger] post.tensors.contains_key(id)
                        && post.tensors[id].storage == s
                        && #[trigger] post.tensors[id].retainers.contains(r)
                        && r.2 == ep;
                    assert(pre.tensors.contains_key(id) && pre.tensors[id].storage == s
                        && pre.tensors[id].retainers.contains(r));
                }
                if storage_epochs(pre, s).contains(ep) {
                    let (id, r) = choose|id: TensorId, r: Retainer|
                        #[trigger] pre.tensors.contains_key(id)
                        && pre.tensors[id].storage == s
                        && #[trigger] pre.tensors[id].retainers.contains(r)
                        && r.2 == ep;
                    assert(post.tensors.contains_key(id) && post.tensors[id].storage == s
                        && post.tensors[id].retainers.contains(r));
                }
            }
        }
        if pre.storages[s].state == StorageState::Retained && is_private_storage(pre, s) {
            let id = private_tensor_of(pre, s);
            let pid = private_tensor_of(post, s);
            if pid != id {
                assert(pre.tensors[pid].storage != pre.tensors[id].storage);
            }
            if keys.contains(id.0) && pre.tensors[id].writer == Some(proc_id) {
                assert(storage_shape(post, s).shape == SlotShape::Idle);
            } else {
                assert(storage_shape(post, s) == storage_shape(pre, s));
                lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
            }
        } else {
            assert(storage_shape(post, s) == storage_shape(pre, s));
            lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
        }
    }
    lemma_zero_loan_budget(pre, post, h_pre);
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_shoot_done`: uses process-exit evidence (`!pre.procs[proc_id].alive`) to
/// end every `PermissionMode::Whole` loan held by `proc_id` via `Step::End { status: Some(0) }` (0
/// generations).
pub proof fn lemma_shoot_done_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_shoot_done(pre, post, proc_id),
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies {
        &&& pre.storages[s].location == post.storages[s].location
        &&& (storage_shape(pre, s).shape is Shared ==> {
            &&& storage_shape(post, s).shape is Shared
            &&& pre.storages[s].owner == post.storages[s].owner
        })
        &&& slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0
    } by {
        assert(post.storages[s] == pre.storages[s]);
        assert(matches_shape(h_pre.slots[s], storage_shape(pre, s)));
        assert(is_private_storage(post, s) == is_private_storage(pre, s)) by {
            assert forall|id: TensorId|
                (post.tensors.contains_key(id) && post.tensors[id].storage == s
                    && post.tensors[id].access == TensorAccess::Private)
                <==> (pre.tensors.contains_key(id) && pre.tensors[id].storage == s
                    && pre.tensors[id].access == TensorAccess::Private)
            by {}
        }
        assert(storage_epochs(post, s) =~= storage_epochs(pre, s)) by {
            assert forall|ep: EpochId| storage_epochs(post, s).contains(ep) <==> storage_epochs(pre, s).contains(ep) by {
                if storage_epochs(post, s).contains(ep) {
                    let (id, r) = choose|id: TensorId, r: Retainer|
                        #[trigger] post.tensors.contains_key(id)
                        && post.tensors[id].storage == s
                        && #[trigger] post.tensors[id].retainers.contains(r)
                        && r.2 == ep;
                    assert(pre.tensors.contains_key(id) && pre.tensors[id].storage == s
                        && pre.tensors[id].retainers.contains(r));
                }
                if storage_epochs(pre, s).contains(ep) {
                    let (id, r) = choose|id: TensorId, r: Retainer|
                        #[trigger] pre.tensors.contains_key(id)
                        && pre.tensors[id].storage == s
                        && #[trigger] pre.tensors[id].retainers.contains(r)
                        && r.2 == ep;
                    assert(post.tensors.contains_key(id) && post.tensors[id].storage == s
                        && post.tensors[id].retainers.contains(r));
                }
            }
        }
        if pre.storages[s].state == StorageState::Retained && is_private_storage(pre, s) {
            let id = private_tensor_of(pre, s);
            let pid = private_tensor_of(post, s);
            if pid != id {
                assert(pre.tensors[pid].storage != pre.tensors[id].storage);
            }
            if pre.tensors[id].writer == Some(proc_id) {
                assert(storage_shape(post, s).shape == SlotShape::Idle);
            } else {
                assert(storage_shape(post, s) == storage_shape(pre, s));
                lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
            }
        } else {
            assert(storage_shape(post, s) == storage_shape(pre, s));
            lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
        }
    }
    lemma_zero_loan_budget(pre, post, h_pre);
    lemma_spec_transition(pre, post, h_pre, writer_storages(pre, proc_id))
}

/// Refinement of `spec_fenced`: `Die(proc_id)` followed by `ShootDone(proc_id)` ends every
/// `PermissionMode::Whole` loan of `proc_id` via `Step::End { status: Some(0) }` (0 generations).
pub proof fn lemma_fenced_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_fenced(pre, post, proc_id),
    ensures
        track_inv(post, h_post),
        step_loan_budget(h_pre, post) == 0,
        h_post.next == h_pre.next,
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    let mid = choose|mid: SpecDeviceStorage|
        spec_proc_died(pre, mid, proc_id) && #[trigger] spec_shoot_done(mid, post, proc_id);
    assert(mid.storages == pre.storages && mid.tensors == pre.tensors);
    assert(post.storages == pre.storages);
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies {
        &&& pre.storages[s].location == post.storages[s].location
        &&& (storage_shape(pre, s).shape is Shared ==> {
            &&& storage_shape(post, s).shape is Shared
            &&& pre.storages[s].owner == post.storages[s].owner
        })
        &&& slot_update_gens(h_pre.slots[s], storage_shape(post, s)) == 0
    } by {
        assert(post.storages[s] == pre.storages[s]);
        assert(matches_shape(h_pre.slots[s], storage_shape(pre, s)));
        assert(is_private_storage(post, s) == is_private_storage(pre, s)) by {
            assert forall|id: TensorId|
                (post.tensors.contains_key(id) && post.tensors[id].storage == s
                    && post.tensors[id].access == TensorAccess::Private)
                <==> (pre.tensors.contains_key(id) && pre.tensors[id].storage == s
                    && pre.tensors[id].access == TensorAccess::Private)
            by {}
        }
        assert(storage_epochs(post, s) =~= storage_epochs(pre, s)) by {
            assert forall|ep: EpochId| storage_epochs(post, s).contains(ep) <==> storage_epochs(pre, s).contains(ep) by {
                if storage_epochs(post, s).contains(ep) {
                    let (id, r) = choose|id: TensorId, r: Retainer|
                        #[trigger] post.tensors.contains_key(id)
                        && post.tensors[id].storage == s
                        && #[trigger] post.tensors[id].retainers.contains(r)
                        && r.2 == ep;
                    assert(pre.tensors.contains_key(id) && pre.tensors[id].storage == s
                        && pre.tensors[id].retainers.contains(r));
                }
                if storage_epochs(pre, s).contains(ep) {
                    let (id, r) = choose|id: TensorId, r: Retainer|
                        #[trigger] pre.tensors.contains_key(id)
                        && pre.tensors[id].storage == s
                        && #[trigger] pre.tensors[id].retainers.contains(r)
                        && r.2 == ep;
                    assert(post.tensors.contains_key(id) && post.tensors[id].storage == s
                        && post.tensors[id].retainers.contains(r));
                }
            }
        }
        if pre.storages[s].state == StorageState::Retained && is_private_storage(pre, s) {
            let id = private_tensor_of(pre, s);
            let pid = private_tensor_of(post, s);
            if pid != id {
                assert(pre.tensors[pid].storage != pre.tensors[id].storage);
            }
            if pre.tensors[id].writer == Some(proc_id) {
                assert(storage_shape(post, s).shape == SlotShape::Idle);
            } else {
                assert(storage_shape(post, s) == storage_shape(pre, s));
                lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
            }
        } else {
            assert(storage_shape(post, s) == storage_shape(pre, s));
            lemma_same_shape_zero_gens(h_pre.slots[s], storage_shape(post, s));
        }
    }
    lemma_zero_loan_budget(pre, post, h_pre);
    lemma_spec_transition(pre, post, h_pre, writer_storages(pre, proc_id))
}

/// Refinement of `spec_get`: adds retaining epoch shares on `Shared` tensors and, under
/// `GetMode::Write`, lends `PermissionMode::Whole` to `proc_id` (ending any fenced dead prior writer's
/// loan via `Step::End { status: Some(0) }`).
pub proof fn lemma_get_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
    keys: Set<(TensorKey, LocationId)>,
    mode: GetMode,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_get(pre, post, proc_id, keys, mode),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        track_inv(post, h_post),
        h_post.next == h_pre.next + step_loan_budget(h_pre, post),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies {
        &&& pre.storages[s].location == post.storages[s].location
        &&& (storage_shape(pre, s).shape is Shared ==> {
            &&& storage_shape(post, s).shape is Shared
            &&& pre.storages[s].owner == post.storages[s].owner
        })
    } by {
        assert(post.storages[s] == pre.storages[s]);
        if storage_shape(pre, s).shape is Shared {
            assert(pre.storages[s].state == StorageState::Retained);
            assert(!is_private_storage(pre, s));
            assert(!is_private_storage(post, s)) by {
                if is_private_storage(post, s) {
                    let id = private_tensor_of(post, s);
                    assert(pre.tensors.contains_key(id));
                    assert(pre.tensors[id].storage == s
                        && pre.tensors[id].access == TensorAccess::Private);
                }
            }
        }
    }
    lemma_spec_transition(pre, post, h_pre, fenced_writer_storages(pre))
}

/// Refinement of `spec_promote`: lends `PermissionMode::Whole` to the promoted standby worker (ending any
/// fenced dead prior writer's loan via `Step::End { status: Some(0) }`).
pub proof fn lemma_promote_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
    ids: Set<(TensorKey, LocationId)>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_promote(pre, post, proc_id, ids),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        track_inv(post, h_post),
        h_post.next == h_pre.next + step_loan_budget(h_pre, post),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies {
        &&& pre.storages[s].location == post.storages[s].location
        &&& (storage_shape(pre, s).shape is Shared ==> {
            &&& storage_shape(post, s).shape is Shared
            &&& pre.storages[s].owner == post.storages[s].owner
        })
    } by {
        assert(post.storages[s] == pre.storages[s]);
        if storage_shape(pre, s).shape is Shared {
            assert(pre.storages[s].state == StorageState::Retained);
            assert(!is_private_storage(pre, s));
            assert(!is_private_storage(post, s)) by {
                if is_private_storage(post, s) {
                    let id = private_tensor_of(post, s);
                    assert(pre.tensors.contains_key(id));
                    assert(pre.tensors[id].storage == s
                        && pre.tensors[id].access == TensorAccess::Private);
                }
            }
        }
    }
    lemma_spec_transition(pre, post, h_pre, fenced_writer_storages(pre))
}

/// Refinement of `spec_put`: carries `Private` allocations directly under the same whole loan,
/// returns/commits/publishes `Shared` allocations and lends epoch shares, deduplicates existing
/// `Shared` tensors, and frees unsettled allocations.
pub proof fn lemma_put_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
    puts: Map<(TensorKey, LocationId), SpecPut>,
    named: Set<StorageId>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_put(pre, post, proc_id, puts, named),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        track_inv(post, h_post),
        h_post.next == h_pre.next + step_loan_budget(h_pre, post),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    let mid_stos = spec_put_storages(pre.storages, puts, named);
    assert(mid_stos.dom() =~= pre.storages.dom());
    assert(post.storages.dom().subset_of(pre.storages.dom()));
    vstd::set_lib::lemma_len_subset(post.storages.dom(), pre.storages.dom());
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies {
        &&& pre.storages[s].location == post.storages[s].location
        &&& (storage_shape(pre, s).shape is Shared ==> {
            &&& storage_shape(post, s).shape is Shared
            &&& pre.storages[s].owner == post.storages[s].owner
        })
    } by {
        assert(post.storages[s] == mid_stos[s]);
        assert(post.storages[s].location == pre.storages[s].location);
        assert(post.storages[s].owner == pre.storages[s].owner);
        if storage_shape(pre, s).shape is Shared {
            assert(pre.storages[s].state == StorageState::Retained);
            assert(!is_private_storage(pre, s));
            assert(post.storages[s].state == StorageState::Retained);
            assert(!is_private_storage(post, s)) by {
                if is_private_storage(post, s) {
                    let id = private_tensor_of(post, s);
                    if !puts.contains_key(id) {
                        assert(pre.tensors.contains_key(id));
                        assert(pre.tensors[id].storage == s
                            && pre.tensors[id].access == TensorAccess::Private);
                    } else if !pre.tensors.contains_key(id) {
                        let pt = puts[id];
                        assert(spec_put_fits(pre, proc_id, id, pt));
                        assert(pt.storage == s);
                        assert(pre.storages[s].state
                            == StorageState::Allocated(StorageHolder::Proc(proc_id)));
                    } else {
                        assert(pre.tensors[id].access == TensorAccess::Shared);
                        assert(post.tensors[id].access == TensorAccess::Shared);
                    }
                }
            }
        }
    }
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_relocate`: returns shares and frees `source`, publishes `target` (or frees
/// it if all copies merged), and adds merged epoch shares to surviving `Shared` storages.
pub proof fn lemma_relocate_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    source: StorageId,
    target: StorageId,
    observed: nat,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_relocate(pre, post, source, target, observed),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        track_inv(post, h_post),
        h_post.next == h_pre.next + step_loan_budget(h_pre, post),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    let d = pre.storages[target].owner;
    let loc = pre.storages[target].location;
    let from = pre.storages[source].location;
    assert(post.storages.dom().subset_of(pre.storages.dom()));
    vstd::set_lib::lemma_len_subset(post.storages.dom(), pre.storages.dom());
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies {
        &&& pre.storages[s].location == post.storages[s].location
        &&& (storage_shape(pre, s).shape is Shared ==> {
            &&& storage_shape(post, s).shape is Shared
            &&& pre.storages[s].owner == post.storages[s].owner
        })
    } by {
        assert(s != source);
        if s == target {
            assert(pre.storages[target].state == StorageState::Allocating(StorageHolder::Move));
            assert(storage_shape(pre, target).shape == SlotShape::Idle);
        } else {
            assert(post.storages[s] == pre.storages[s]);
            if storage_shape(pre, s).shape is Shared {
                assert(pre.storages[s].state == StorageState::Retained);
                assert(!is_private_storage(pre, s));
                assert(!is_private_storage(post, s)) by {
                    if is_private_storage(post, s) {
                        let id = private_tensor_of(post, s);
                        let src_id = (id.0, from);
                        if id.1 == loc && pre.tensors.contains_key(src_id)
                            && pre.tensors[src_id].storage == source
                        {
                            if pre.tensors.contains_key(id) {
                                assert(post.tensors[id].storage == pre.tensors[id].storage);
                                assert(post.tensors[id].access == pre.tensors[id].access);
                                assert(pre.tensors[id].storage == s
                                    && pre.tensors[id].access == TensorAccess::Private);
                            } else {
                                assert(post.tensors[id].storage == target);
                                assert(s == target);
                            }
                        } else {
                            assert(pre.tensors.contains_key(id));
                            assert(post.tensors[id] == pre.tensors[id]);
                            assert(pre.tensors[id].storage == s
                                && pre.tensors[id].access == TensorAccess::Private);
                        }
                    }
                }
            }
        }
    }
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

/// Refinement of `spec_derived`: either frees the failed derivation storage (0 generations), or
/// commits/publishes the derived storage as `Shared` and lends its worker's epoch share.
pub proof fn lemma_derived_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    storage: StorageId,
    observed: Option<nat>,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_derived(pre, post, storage, observed),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        track_inv(post, h_post),
        h_post.next == h_pre.next + step_loan_budget(h_pre, post),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    assert(post.storages.dom().subset_of(pre.storages.dom()));
    vstd::set_lib::lemma_len_subset(post.storages.dom(), pre.storages.dom());
    assert forall|s: StorageId|
        #[trigger] pre.storages.contains_key(s) && #[trigger] post.storages.contains_key(s)
    implies {
        &&& pre.storages[s].location == post.storages[s].location
        &&& (storage_shape(pre, s).shape is Shared ==> {
            &&& storage_shape(post, s).shape is Shared
            &&& pre.storages[s].owner == post.storages[s].owner
        })
    } by {
        if s == storage {
            assert(pre.storages[storage].state is Allocating);
            assert(storage_shape(pre, storage).shape == SlotShape::Idle);
        } else {
            assert(post.storages[s] == pre.storages[s]);
            if storage_shape(pre, s).shape is Shared {
                assert(pre.storages[s].state == StorageState::Retained);
                assert(!is_private_storage(pre, s));
                assert(!is_private_storage(post, s)) by {
                    if is_private_storage(post, s) {
                        let id = private_tensor_of(post, s);
                        if pre.tensors.contains_key(id) && post.tensors[id] == pre.tensors[id] {
                            assert(pre.tensors[id].storage == s
                                && pre.tensors[id].access == TensorAccess::Private);
                        } else {
                            assert(post.tensors[id].access == TensorAccess::Shared);
                        }
                    }
                }
            }
        }
    }
    lemma_spec_transition(pre, post, h_pre, Set::empty())
}

// ---------------------------------------------------------------------------
// Master Specification & Machine Refinement Theorems
// ---------------------------------------------------------------------------

/// **Master Spec Refinement**: every step of [`spec_next`] (all 41 `DeviceStorage.tla` actions)
/// refines a valid sequence of permission-ledger steps (`model::reachable`) preserving
/// [`track_inv`] and [`model::inv`].
pub proof fn lemma_spec_next_refines(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_next(pre, post),
        post.storages.dom().len() <= u64::MAX,
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        track_inv(post, h_post),
        model::inv(abstraction(h_post)),
        h_post.next == h_pre.next + step_loan_budget(h_pre, post),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    let h_post = if exists|h: HeadId, d: DeploymentId| spec_head_connect(pre, post, h, d) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|h: HeadId| spec_head_disconnect(pre, post, h) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|f: HeadId, t: HeadId| spec_head_move(pre, post, f, t) {
        // A head move rewrites only the deployment's head; storages and tensors stay.
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|h: HeadId| spec_claim_wait(pre, post, h) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|h: HeadId, cl: ClaimantId, scopes: Set<ScopeId>, ep: EpochId, ret: Set<EpochId>|
        spec_claim(pre, post, h, cl, scopes, ep, ret)
    {
        let (h, cl, scopes, ep, ret) = choose|
            h: HeadId, cl: ClaimantId, scopes: Set<ScopeId>, ep: EpochId, ret: Set<EpochId>|
            spec_claim(pre, post, h, cl, scopes, ep, ret);
        lemma_claim_refines(pre, post, h_pre, h, cl, scopes, ep, ret)
    } else if exists|h: HeadId, ep: EpochId, scopes: Set<ScopeId>|
        spec_unclaim(pre, post, h, ep, scopes)
    {
        let (h, ep, scopes) = choose|h: HeadId, ep: EpochId, scopes: Set<ScopeId>|
            spec_unclaim(pre, post, h, ep, scopes);
        lemma_unclaim_refines(pre, post, h_pre, h, ep, scopes)
    } else if exists|h: HeadId, eps: Set<EpochId>| spec_publish(pre, post, h, eps) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|h: HeadId, eps: Set<EpochId>, keep_ex: Set<TensorKey>|
        spec_keep_weights(pre, post, h, eps, keep_ex)
    {
        let (h, eps, keep_ex) = choose|h: HeadId, eps: Set<EpochId>, keep_ex: Set<TensorKey>|
            spec_keep_weights(pre, post, h, eps, keep_ex);
        lemma_keep_weights_refines(pre, post, h_pre, h, eps, keep_ex)
    } else if exists|p: ProcId, id: ProcIdentity, ep: EpochId, c: nat|
        spec_launch_proc(pre, post, p, id, ep, c)
    {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|p: ProcId| spec_connect_proc(pre, post, p) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|p: ProcId| spec_disconnect_proc(pre, post, p) {
        let p = choose|p: ProcId| spec_disconnect_proc(pre, post, p);
        lemma_disconnect_proc_refines(pre, post, h_pre, p)
    } else if exists|p: ProcId| spec_proc_died(pre, post, p) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|p: ProcId| spec_shoot_done(pre, post, p) {
        let p = choose|p: ProcId| spec_shoot_done(pre, post, p);
        lemma_shoot_done_refines(pre, post, h_pre, p)
    } else if exists|p: ProcId, puts: Map<(TensorKey, LocationId), SpecPut>, named: Set<StorageId>|
        spec_put(pre, post, p, puts, named)
    {
        let (p, puts, named) = choose|
            p: ProcId, puts: Map<(TensorKey, LocationId), SpecPut>, named: Set<StorageId>|
            spec_put(pre, post, p, puts, named);
        lemma_put_refines(pre, post, h_pre, p, puts, named)
    } else if exists|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_get_wait(pre, post, p, ks) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|p: ProcId, ks: Set<(TensorKey, LocationId)>, m: GetMode|
        spec_get(pre, post, p, ks, m)
    {
        let (p, ks, m) = choose|p: ProcId, ks: Set<(TensorKey, LocationId)>, m: GetMode|
            spec_get(pre, post, p, ks, m);
        lemma_get_refines(pre, post, h_pre, p, ks, m)
    } else if exists|p: ProcId, ids: Set<(TensorKey, LocationId)>|
        spec_promote_wait(pre, post, p, ids)
    {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|p: ProcId, ids: Set<(TensorKey, LocationId)>|
        spec_promote(pre, post, p, ids)
    {
        let (p, ids) = choose|p: ProcId, ids: Set<(TensorKey, LocationId)>|
            spec_promote(pre, post, p, ids);
        lemma_promote_refines(pre, post, h_pre, p, ids)
    } else if exists|p: ProcId, ks: Set<TensorKey>| spec_release_write(pre, post, p, ks) {
        let (p, ks) = choose|p: ProcId, ks: Set<TensorKey>| spec_release_write(pre, post, p, ks);
        lemma_release_write_refines(pre, post, h_pre, p, ks)
    } else if exists|p: ProcId, g: LocationId, lim: Option<nat>, items: Map<ItemId, nat>|
        spec_reserve(pre, post, p, g, lim, items)
    {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|g: LocationId, items: Map<ItemId, nat>| spec_ts_reserve(pre, post, g, items) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if spec_ts_reset(pre, post) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|p: ProcId, sto: StorageId, loc: LocationId, b: nat|
        spec_allocate(pre, post, p, sto, loc, b)
    {
        let (p, sto, loc, b) = choose|p: ProcId, sto: StorageId, loc: LocationId, b: nat|
            spec_allocate(pre, post, p, sto, loc, b);
        lemma_allocate_refines(pre, post, h_pre, p, sto, loc, b)
    } else if exists|sto: StorageId, b: nat| spec_allocated(pre, post, sto, b) {
        let (sto, b) = choose|sto: StorageId, b: nat| spec_allocated(pre, post, sto, b);
        // `step_loan_budget == 1` implies `h_pre.next < u64::MAX`.
        assert(pre.storages.contains_key(sto) && post.storages.contains_key(sto));
        let target = storage_shapes(post);
        let kept = h_pre.slots.dom().intersect(target.dom());
        let f = |s: ResourceId| slot_update_gens(h_pre.slots[s], target[s]);
        assert(kept.contains(sto));
        lemma_set_sum_remove(kept, sto, f);
        assert(matches_shape(h_pre.slots[sto], storage_shape(pre, sto)));
        assert(h_pre.slots[sto].state is Idle);
        assert(target[sto].shape is Exclusive);
        assert(f(sto) == 1);
        assert(h_pre.next < u64::MAX);
        lemma_allocated_refines(pre, post, h_pre, sto, b)
    } else if exists|sto: StorageId| spec_unallocate(pre, post, sto) {
        let sto = choose|sto: StorageId| spec_unallocate(pre, post, sto);
        lemma_unallocate_refines(pre, post, h_pre, sto)
    } else if exists|p: ProcId, loc: LocationId, batch: Map<StorageId, nat>|
        spec_allocate_batch(pre, post, p, loc, batch)
    {
        let (p, loc, batch) = choose|p: ProcId, loc: LocationId, batch: Map<StorageId, nat>|
            spec_allocate_batch(pre, post, p, loc, batch);
        lemma_allocate_batch_refines(pre, post, h_pre, p, loc, batch)
    } else if exists|batch: Map<StorageId, nat>| spec_allocated_batch(pre, post, batch) {
        let batch = choose|batch: Map<StorageId, nat>| spec_allocated_batch(pre, post, batch);
        let (p, _d, _loc) = choose|p: ProcId, d: DeploymentId, loc: LocationId| {
            &&& pre.is_connected(p)
            &&& forall|s: StorageId| #[trigger] batch.contains_key(s) ==> {
                &&& pre.storages.contains_key(s)
                &&& pre.storages[s].state == StorageState::Allocating(StorageHolder::Proc(p))
                &&& pre.storages[s].owner == d
                &&& pre.storages[s].location == loc
                &&& pre.storages[s].size <= batch[s]
            }
            &&& post.storages == pre.storages.union_prefer_right(
                Map::new(
                    batch.dom(),
                    |s: StorageId| SpecStorage {
                        size: batch[s],
                        state: StorageState::Allocated(StorageHolder::Proc(p)),
                        ..pre.storages[s]
                    },
                ),
            )
            &&& spec_fits_at(post, d, loc)
            &&& post.device_fits(loc)
        };
        let target = storage_shapes(post);
        let kept = h_pre.slots.dom().intersect(target.dom());
        let f = |s: ResourceId| slot_update_gens(h_pre.slots[s], target[s]);
        let ind = |s: ResourceId| if batch.contains_key(s) { 1nat } else { 0nat };
        assert(batch.dom().subset_of(kept));
        assert forall|s: ResourceId| kept.contains(s) implies ind(s) <= f(s) by {
            if batch.contains_key(s) {
                assert(matches_shape(h_pre.slots[s], storage_shape(pre, s)));
                assert(h_pre.slots[s].state is Idle);
                assert(target[s].shape == SlotShape::Exclusive(p));
            }
        }
        lemma_set_sum_le(kept, ind, f);
        lemma_set_sum_indicator(kept, batch.dom());
        assert(batch.dom().len() <= step_loan_budget(h_pre, post));
        lemma_allocated_batch_refines(pre, post, h_pre, batch)
    } else if exists|stos: Set<StorageId>| spec_unallocate_batch(pre, post, stos) {
        let stos = choose|stos: Set<StorageId>| spec_unallocate_batch(pre, post, stos);
        lemma_unallocate_batch_refines(pre, post, h_pre, stos)
    } else if exists|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_retain(pre, post, p, ks) {
        let (p, ks) = choose|p: ProcId, ks: Set<(TensorKey, LocationId)>|
            spec_retain(pre, post, p, ks);
        lemma_retain_refines(pre, post, h_pre, p, ks)
    } else if exists|p: ProcId, ks: Set<(TensorKey, LocationId)>| spec_unretain(pre, post, p, ks) {
        let (p, ks) = choose|p: ProcId, ks: Set<(TensorKey, LocationId)>|
            spec_unretain(pre, post, p, ks);
        lemma_unretain_refines(pre, post, h_pre, p, ks)
    } else if exists|p: ProcId| spec_fenced(pre, post, p) {
        let p = choose|p: ProcId| spec_fenced(pre, post, p);
        lemma_fenced_refines(pre, post, h_pre, p)
    } else if exists|p: ProcId| spec_shoot_failed(pre, post, p) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|h: HeadId, ts: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>|
        spec_move_begin(pre, post, h, ts)
    {
        let (h, ts) = choose|
            h: HeadId, ts: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>|
            spec_move_begin(pre, post, h, ts);
        lemma_move_begin_refines(pre, post, h_pre, h, ts)
    } else if exists|src: StorageId, tgt: StorageId, b: nat| spec_relocate(pre, post, src, tgt, b) {
        let (src, tgt, b) = choose|src: StorageId, tgt: StorageId, b: nat|
            spec_relocate(pre, post, src, tgt, b);
        lemma_relocate_refines(pre, post, h_pre, src, tgt, b)
    } else if exists|p: ProcId, sto: StorageId, k: TensorKey, loc: LocationId, b: nat, len: nat, srcs: Set<TensorId>|
        spec_derive(pre, post, p, sto, k, loc, b, len, srcs)
    {
        let (p, sto, k, loc, b, len, srcs) = choose|
            p: ProcId, sto: StorageId, k: TensorKey, loc: LocationId, b: nat, len: nat, srcs: Set<TensorId>|
            spec_derive(pre, post, p, sto, k, loc, b, len, srcs);
        lemma_derive_refines(pre, post, h_pre, p, sto, k, loc, b, len, srcs)
    } else if exists|sto: StorageId, b: Option<nat>| spec_derived(pre, post, sto, b) {
        let (sto, b) = choose|sto: StorageId, b: Option<nat>| spec_derived(pre, post, sto, b);
        lemma_derived_refines(pre, post, h_pre, sto, b)
    } else if exists|h: HeadId, e: EpochId, g: u64, c: nat| spec_open_session(pre, post, h, e, g, c) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|h: HeadId, k: SessionId| spec_close_session(pre, post, h, k) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|k: SessionId| spec_session_end(pre, post, k) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|ps: Set<ProcId>, hs: Set<HeadId>| spec_prune(pre, post, ps, hs) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else if exists|g: LocationId, b: nat| spec_calibrate(pre, post, g, b) {
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    } else {
        assert(exists|d: DeploymentId, g: LocationId, b: nat| spec_set_outside_limit(pre, post, d, g, b));
        lemma_unchanged_storages_tensors_refines(pre, post, h_pre)
    };
    lemma_slots_abstraction_inv(h_post.slots, h_post.next);
    h_post
}

/// Every [`spec_take`] input transition is either a stuttering no-op (`post == pre`) or a step of
/// [`spec_next`].
pub(crate) proof fn lemma_spec_take_implies_next(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    input: Input,
)
    requires
        spec_take(pre, post, input),
    ensures
        post == pre || spec_next(pre, post),
{
    if post != pre {
        match input {
            Input::HeadConnect { head, deployment } => {
                assert(spec_head_connect(pre, post, head, deployment));
            }
            Input::HeadDisconnect { head } => {
                assert(spec_head_disconnect(pre, post, head));
            }
            Input::HeadMove { from, to } => {
                assert(spec_head_move(pre, post, from, to));
            }
            Input::Claim { head, claimant, scopes, epoch, retire, .. } => {
                if spec_claim(pre, post, head, claimant, scopes@.to_set(), epoch, retire@.to_set()) {
                    assert(spec_claim(pre, post, head, claimant, scopes@.to_set(), epoch, retire@.to_set()));
                } else {
                    assert(spec_claim_wait(pre, post, head));
                }
            }
            Input::Unclaim { head, epoch, scopes } => {
                assert(spec_unclaim(pre, post, head, epoch, scopes@.to_set()));
            }
            Input::Publish { head, epochs } => {
                assert(spec_publish(pre, post, head, epochs@.to_set()));
            }
            Input::KeepWeights { head, epochs, keep_exclusive } => {
                assert(spec_keep_weights(pre, post, head, epochs@.to_set(), keep_exclusive@.to_set()));
            }
            Input::LaunchProc { proc_id, identity, epoch, .. } => {
                let c = choose|c: nat| spec_launch_proc(pre, post, proc_id, identity, epoch, c);
                assert(spec_launch_proc(pre, post, proc_id, identity, epoch, c));
            }
            Input::ConnectProc { proc_id } => {
                assert(spec_connect_proc(pre, post, proc_id));
            }
            Input::DisconnectProc { proc_id } => {
                assert(spec_disconnect_proc(pre, post, proc_id));
            }
            Input::ProcDied { proc_id } => {
                assert(spec_proc_died(pre, post, proc_id));
            }
            Input::Fenced(f) => {
                if f.exited {
                    assert(spec_fenced(pre, post, f.proc_id));
                } else {
                    assert(spec_shoot_failed(pre, post, f.proc_id));
                }
            }
            Input::Allocate { proc_id, location, bytes, .. } => {
                let s = choose|s: StorageId| spec_allocate(pre, post, proc_id, s, location, bytes as nat);
                assert(spec_allocate(pre, post, proc_id, s, location, bytes as nat));
            }
            Input::Allocated(a) => match a.bytes {
                Some(b) => {
                    if spec_allocated(pre, post, a.storage, b as nat) {
                        assert(spec_allocated(pre, post, a.storage, b as nat));
                    } else {
                        assert(spec_unallocate(pre, post, a.storage));
                    }
                }
                None => {
                    assert(spec_unallocate(pre, post, a.storage));
                }
            },
            Input::AllocateBatch { proc_id, location, sizes, .. } => {
                let ids = choose|ids: Seq<StorageId>|
                    ids.len() == sizes@.len()
                    && super::ops::seq_unique(ids)
                    && spec_allocate_batch(pre, post, proc_id, location, super::actions::batch_map(ids, sizes@));
                let b = super::actions::batch_map(ids, sizes@);
                assert(spec_allocate_batch(pre, post, proc_id, location, b));
            }
            Input::AllocatedBatch(ab) => match ab.bytes {
                Some(obs) => {
                    if obs@.len() == ab.storages@.len()
                        && super::ops::seq_unique(ab.storages@)
                        && spec_allocated_batch(pre, post, super::actions::batch_map(ab.storages@, obs@))
                    {
                        let b = super::actions::batch_map(ab.storages@, obs@);
                        assert(spec_allocated_batch(pre, post, b));
                    } else {
                        assert(spec_unallocate_batch(pre, post, ab.storages@.to_set()));
                    }
                }
                None => {
                    assert(spec_unallocate_batch(pre, post, ab.storages@.to_set()));
                }
            },
            Input::Put { proc_id, tensors, storages } => {
                let puts = super::actions::puts_view(pre, tensors@);
                let named = storages@.to_set();
                assert(spec_put(pre, post, proc_id, puts, named));
            }
            Input::Get { proc_id, keys, at, mode } => {
                let ks = super::actions::named_ids(pre, keys@, at@);
                if spec_get(pre, post, proc_id, ks, mode) {
                    assert(spec_get(pre, post, proc_id, ks, mode));
                } else {
                    assert(spec_get_wait(pre, post, proc_id, ks));
                }
            }
            Input::Retain { proc_id, keys, at } => {
                let ks = super::actions::named_ids(pre, keys@, at@);
                assert(spec_retain(pre, post, proc_id, ks));
            }
            Input::Unretain { proc_id, keys, at } => {
                let ks = super::actions::named_ids(pre, keys@, at@);
                assert(spec_unretain(pre, post, proc_id, ks));
            }
            Input::Promote { proc_id, keys } => {
                let ids = choose|ids: Set<TensorId>|
                    ids.subset_of(super::actions::named_ids(pre, keys@, Seq::empty()))
                    && (spec_promote(pre, post, proc_id, ids) || spec_promote_wait(pre, post, proc_id, ids));
                if spec_promote(pre, post, proc_id, ids) {
                    assert(spec_promote(pre, post, proc_id, ids));
                } else {
                    assert(spec_promote_wait(pre, post, proc_id, ids));
                }
            }
            Input::ReleaseWrite { proc_id, keys } => {
                assert(spec_release_write(pre, post, proc_id, keys@.to_set()));
            }
            Input::Reserve { proc_id, gpu, limit, items } => {
                let lim = match limit { Some(l) => Some(l as nat), None => None };
                let iv = super::actions::items_view(items@);
                assert(spec_reserve(pre, post, proc_id, gpu, lim, iv));
            }
            Input::TransferServerReserve { gpu, items } => {
                let iv = super::actions::items_view(items@);
                assert(spec_ts_reserve(pre, post, gpu, iv));
            }
            Input::TransferServerReset => {
                assert(spec_ts_reset(pre, post));
            }
            Input::Offload { head, .. } => {
                let ts = choose|targets: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>|
                    spec_move_begin(pre, post, head, targets);
                assert(spec_move_begin(pre, post, head, ts));
            }
            Input::Restore { head, .. } => {
                let ts = choose|targets: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>|
                    spec_move_begin(pre, post, head, targets);
                assert(spec_move_begin(pre, post, head, ts));
            }
            Input::Moved(m) => match m.bytes {
                Some(b) => {
                    if spec_relocate(pre, post, m.source, m.target, b as nat) {
                        assert(spec_relocate(pre, post, m.source, m.target, b as nat));
                    } else {
                        assert(spec_unallocate(pre, post, m.target));
                    }
                }
                None => {
                    assert(spec_unallocate(pre, post, m.target));
                }
            },
            Input::Derive { proc_id, key, location, bytes, len, sources, .. } => {
                let s = choose|s: StorageId|
                    spec_derive(pre, post, proc_id, s, key, location, bytes as nat, len as nat, sources@.to_set());
                assert(spec_derive(pre, post, proc_id, s, key, location, bytes as nat, len as nat, sources@.to_set()));
            }
            Input::Derived(dv) => {
                let obs = match dv.bytes { Some(b) => Some(b as nat), None => None };
                assert(spec_derived(pre, post, dv.storage, obs));
            }
            Input::OpenSession { head, epoch, generation, .. } => {
                let c = choose|c: nat| spec_open_session(pre, post, head, epoch, generation, c);
                assert(spec_open_session(pre, post, head, epoch, generation, c));
            }
            Input::CloseSession { head, epoch, generation } => {
                assert(spec_close_session(pre, post, head, (pre.heads[head].0, epoch, generation)));
            }
            Input::Session(e) => {
                assert(spec_session_end(pre, post, e.session));
            }
            Input::Calibrate { gpu, bytes } => {
                assert(spec_calibrate(pre, post, gpu, bytes as nat));
            }
            Input::SetOutsideLimit { deployment, gpu, bytes } => {
                assert(spec_set_outside_limit(pre, post, deployment, gpu, bytes as nat));
            }
            Input::Prune => {
                let (ps, hs) = choose|ps: Set<ProcId>, hs: Set<HeadId>| spec_prune(pre, post, ps, hs);
                assert(spec_prune(pre, post, ps, hs));
            }
        }
    }
}

/// **Executable Initial-State Refinement**: every fresh machine returned by [`DeviceStorage::new`]
/// refines `model::initial(initial_quotas())`.
pub proof fn lemma_machine_init_refines(m: DeviceStorage)
    requires
        m.machine_inv(),
        spec_init(m.abstract_state()),
    ensures
        track_inv(m.abstract_state(), StorageLedger::empty()),
        model::inv(abstraction(StorageLedger::empty())),
        abstraction(StorageLedger::empty()) == model::initial(initial_quotas()),
{
    lemma_init_refines(m.abstract_state());
}

/// **Executable Machine Step Refinement**: every [`DeviceStorage::take`] step (`machine_step`)
/// refines a valid sequence of permission-ledger steps (`model::reachable`), with no extra
/// storage-count assumption (derived automatically from `post.machine_inv()`).
pub proof fn lemma_machine_step_refines(
    pre: DeviceStorage,
    post: DeviceStorage,
    input: Input,
    h_pre: StorageLedger,
) -> (h_post: StorageLedger)
    requires
        pre.machine_inv(),
        post.machine_inv(),
        DeviceStorage::machine_step(pre, post, input),
        track_inv(pre.abstract_state(), h_pre),
        h_pre.next + step_loan_budget(h_pre, post.abstract_state()) <= u64::MAX,
    ensures
        track_inv(post.abstract_state(), h_post),
        model::inv(abstraction(h_post)),
        h_post.next == h_pre.next + step_loan_budget(h_pre, post.abstract_state()),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g)
                ==> (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g))
                    || h_pre.next <= g,
{
    pre.lemma_inv();
    post.lemma_inv();
    pre.lemma_abstract_state();
    post.lemma_abstract_state();
    DeviceStorage::lemma_machine_step(pre, post, input);
    let s_pre = pre.abstract_state();
    let s_post = post.abstract_state();
    lemma_spec_take_implies_next(s_pre, s_post, input);
    lemma_machine_storage_ids_bounded(post);
    if s_post == s_pre {
        let h_post = lemma_unchanged_storages_tensors_refines(s_pre, s_post, h_pre);
        lemma_slots_abstraction_inv(h_post.slots, h_post.next);
        h_post
    } else {
        lemma_spec_next_refines(s_pre, s_post, h_pre)
    }
}

// ---------------------------------------------------------------------------
// Lifted Theorems: Size Update Before First Loan, Isolation, Fencing, Reclamation
// ---------------------------------------------------------------------------

/// Helper: across all 41 actions of `spec_next`, any storage whose `size` changes between `pre`
/// and `post` must be in `StorageState::Allocating(_)` in `pre`.
proof fn lemma_size_change_requires_allocating(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    s: StorageId,
)
    requires
        spec_next(pre, post),
        pre.storages.contains_key(s),
        post.storages.contains_key(s),
        post.storages[s].size != pre.storages[s].size,
    ensures
        pre.storages[s].state is Allocating,
{
    if exists|sto: StorageId, b: nat| spec_allocated(pre, post, sto, b) {
        let (sto, b) = choose|sto: StorageId, b: nat| spec_allocated(pre, post, sto, b);
        assert(s == sto);
    } else if exists|batch: Map<StorageId, nat>| spec_allocated_batch(pre, post, batch) {
        let batch = choose|batch: Map<StorageId, nat>| spec_allocated_batch(pre, post, batch);
        let (p, _d, _loc) = choose|p: ProcId, d: DeploymentId, loc: LocationId| {
            &&& pre.is_connected(p)
            &&& forall|x: StorageId| #[trigger] batch.contains_key(x) ==> {
                &&& pre.storages.contains_key(x)
                &&& pre.storages[x].state == StorageState::Allocating(StorageHolder::Proc(p))
                &&& pre.storages[x].owner == d
                &&& pre.storages[x].location == loc
                &&& pre.storages[x].size <= batch[x]
            }
            &&& post.storages == pre.storages.union_prefer_right(
                Map::new(
                    batch.dom(),
                    |x: StorageId| SpecStorage {
                        size: batch[x],
                        state: StorageState::Allocated(StorageHolder::Proc(p)),
                        ..pre.storages[x]
                    },
                ),
            )
            &&& spec_fits_at(post, d, loc)
            &&& post.device_fits(loc)
        };
        assert(batch.contains_key(s));
    } else if exists|src: StorageId, tgt: StorageId, b: nat| spec_relocate(pre, post, src, tgt, b) {
        let (_src, tgt, _b) = choose|src: StorageId, tgt: StorageId, b: nat|
            spec_relocate(pre, post, src, tgt, b);
        assert(s == tgt);
    } else if exists|sto: StorageId, b: Option<nat>| spec_derived(pre, post, sto, b) {
        let (sto, _b) = choose|sto: StorageId, b: Option<nat>| spec_derived(pre, post, sto, b);
        assert(s == sto);
    } else if exists|p: ProcId, puts: Map<(TensorKey, LocationId), SpecPut>, named: Set<StorageId>|
        spec_put(pre, post, p, puts, named)
    {
        let (p, puts, named) = choose|
            p: ProcId, puts: Map<(TensorKey, LocationId), SpecPut>, named: Set<StorageId>|
            spec_put(pre, post, p, puts, named);
        let mid_stos = spec_put_storages(pre.storages, puts, named);
        assert(post.storages[s] == mid_stos[s]);
        assert(mid_stos[s].size == pre.storages[s].size);
    } else if exists|p: ProcId, sto: StorageId, loc: LocationId, b: nat|
        spec_allocate(pre, post, p, sto, loc, b)
    {
        let (_p, sto, _loc, _b) = choose|p: ProcId, sto: StorageId, loc: LocationId, b: nat|
            spec_allocate(pre, post, p, sto, loc, b);
        assert(s != sto);
    } else if exists|p: ProcId, loc: LocationId, batch: Map<StorageId, nat>|
        spec_allocate_batch(pre, post, p, loc, batch)
    {
        let (_p, _loc, batch) = choose|p: ProcId, loc: LocationId, batch: Map<StorageId, nat>|
            spec_allocate_batch(pre, post, p, loc, batch);
        assert(!batch.contains_key(s));
    } else if exists|h: HeadId, ts: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>|
        spec_move_begin(pre, post, h, ts)
    {
        let (_h, ts) = choose|
            h: HeadId, ts: Map<StorageId, (StorageId, LocationId, Option<LocationId>)>|
            spec_move_begin(pre, post, h, ts);
        assert(!ts.contains_key(s));
    } else if exists|p: ProcId, sto: StorageId, k: TensorKey, loc: LocationId, b: nat, len: nat, srcs: Set<TensorId>|
        spec_derive(pre, post, p, sto, k, loc, b, len, srcs)
    {
        let (_p, sto, _k, _loc, _b, _len, _srcs) = choose|
            p: ProcId, sto: StorageId, k: TensorKey, loc: LocationId, b: nat, len: nat, srcs: Set<TensorId>|
            spec_derive(pre, post, p, sto, k, loc, b, len, srcs);
        assert(s != sto);
    } else {
        assert(post.storages[s] == pre.storages[s]);
    }
}

/// **Formal resolution of `HANDOFF.md:591` (size update before first loan)**:
/// Across every transition of [`spec_next`], a storage's size changes from requested to observed
/// bytes ONLY while `pre.storages[s].state is Allocating` — strictly before any loan is lent on
/// it (`SlotState::Idle`, `lent == Carrier::Unit`, `content is Excl`, zero fragments out,
/// `can_free(m, s)`). Combined with [`lemma_unlent_resize_free_draw`], resizing an unlent storage
/// refines `Free -> Draw` with no loan revocation.
pub proof fn theorem_size_update_before_first_loan(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    s: StorageId,
)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_next(pre, post),
        pre.storages.contains_key(s),
        post.storages.contains_key(s),
        post.storages[s].size != pre.storages[s].size,
    ensures
        pre.storages[s].state is Allocating,
        h_pre.slots[s].state is Idle,
        ({
            let m = abstraction(h_pre);
            &&& m.resources.contains_key(s)
            &&& m.resources[s].lent == Carrier::<Value>::Unit
            &&& m.resources[s].content is Excl
            &&& forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) ==> k.1 != s
            &&& can_free(m, s)
        }),
{
    lemma_size_change_requires_allocating(pre, post, s);
    let m = abstraction(h_pre);
    lemma_abstraction_of_facts(h_pre.slots, h_pre.next);
    assert(storage_shape(pre, s).shape == SlotShape::Idle);
    assert(matches_shape(h_pre.slots[s], storage_shape(pre, s)));
    assert(h_pre.slots[s].state is Idle);
    assert(m.resources.contains_key(s));
    assert(m.resources[s] == slot_record(s, h_pre.slots[s]));
    assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) implies k.1 != s by {
        if k.1 == s {
            assert(slot_has_loan(h_pre.slots[s], k.0));
        }
    }
    assert(can_free(m, s));
}

/// **Lifted Isolation Theorem** (via `ledger::model::allowed` and `theorems::theorem_isolation`):
/// - Every active writer (or granted allocation holder `w`) holds a live `Lifetime::Completion`
///   `PermissionMode::Whole` loan authorized for `Step::Act(..., PermissionMode::Whole)`, excluding every other
///   loan or fragment on the storage.
/// - Every retaining epoch `ep` of a `Shared` tensor holds a live `Lifetime::Completion`
///   `PermissionMode::Share` loan authorized for `Step::Act(..., PermissionMode::Share)`, and no loan holds
///   `PermissionMode::Whole` on the storage.
/// - Every `Allocating` storage or unowned `Private` storage has zero live fragments and satisfies
///   `can_free`.
pub proof fn theorem_device_storage_isolation(s: SpecDeviceStorage, h: StorageLedger)
    requires
        s.spec_inv(),
        track_inv(s, h),
    ensures
        ({
            let m = abstraction(h);
            // (a) Granted `Allocated(Proc(w))` holder owns the exclusive `Whole` loan.
            &&& forall|sto: StorageId|
                #[trigger] s.storages.contains_key(sto) ==> match s.storages[sto].state {
                    StorageState::Allocated(StorageHolder::Proc(w)) => exists|g: Generation| {
                        &&& #[trigger] m.loans.contains_key(g)
                        &&& m.loans[g].holder == writer_holder(w)
                        &&& m.loans[g].term == Lifetime::Completion
                        &&& allowed(m, writer_holder(w), g, sto, PermissionMode::Whole)
                        &&& forall|g2: Generation|
                            #[trigger] m.fragments.contains_key((g2, sto)) ==> g2 == g
                    },
                    _ => true,
                }
            // (b) Active writer `w` of a `Private` tensor owns the exclusive `Whole` loan.
            &&& forall|id: TensorId|
                #[trigger] s.tensors.contains_key(id)
                && s.tensors[id].access == TensorAccess::Private ==> match s.tensors[id].writer {
                    Some(w) => {
                        let sto = s.tensors[id].storage;
                        exists|g: Generation| {
                            &&& #[trigger] m.loans.contains_key(g)
                            &&& m.loans[g].holder == writer_holder(w)
                            &&& m.loans[g].term == Lifetime::Completion
                            &&& allowed(m, writer_holder(w), g, sto, PermissionMode::Whole)
                            &&& forall|g2: Generation|
                                #[trigger] m.fragments.contains_key((g2, sto)) ==> g2 == g
                        }
                    }
                    None => true,
                }
            // (c) Retaining epoch `r.2` of a `Shared` tensor holds a `Share` loan; no `Whole` loan exists.
            &&& forall|id: TensorId, r: Retainer|
                #[trigger] s.tensors.contains_key(id)
                && s.tensors[id].access == TensorAccess::Shared
                && #[trigger] s.tensors[id].retainers.contains(r) ==> {
                    let sto = s.tensors[id].storage;
                    let ep = r.2;
                    &&& exists|g: Generation| {
                        &&& #[trigger] m.loans.contains_key(g)
                        &&& m.loans[g].holder == epoch_holder(ep)
                        &&& m.loans[g].term == Lifetime::Completion
                        &&& allowed(m, epoch_holder(ep), g, sto, PermissionMode::Share)
                    }
                    &&& forall|g2: Generation|
                        #[trigger] m.fragments.contains_key((g2, sto)) ==>
                            m.fragments[(g2, sto)].access == PermissionMode::Share
                }
            // (d) Pending `Allocating` storage has zero fragments and is immediately freeable.
            &&& forall|sto: StorageId|
                #[trigger] s.storages.contains_key(sto) && s.storages[sto].state is Allocating ==> {
                    &&& can_free(m, sto)
                    &&& forall|k: (Generation, ResourceId)|
                        #[trigger] m.fragments.contains_key(k) ==> k.1 != sto
                }
        }),
{
    let m = abstraction(h);
    lemma_abstraction_of_facts(h.slots, h.next);

    // (a) Granted `Allocated(Proc(w))`
    assert forall|sto: StorageId|
        #[trigger] s.storages.contains_key(sto)
    implies match s.storages[sto].state {
        StorageState::Allocated(StorageHolder::Proc(w)) => exists|g: Generation| {
            &&& #[trigger] m.loans.contains_key(g)
            &&& m.loans[g].holder == writer_holder(w)
            &&& m.loans[g].term == Lifetime::Completion
            &&& allowed(m, writer_holder(w), g, sto, PermissionMode::Whole)
            &&& forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, sto)) ==> g2 == g
        },
        _ => true,
    } by {
        match s.storages[sto].state {
            StorageState::Allocated(StorageHolder::Proc(w)) => {
                assert(storage_shape(s, sto).shape == SlotShape::Exclusive(w));
                assert(matches_shape(h.slots[sto], storage_shape(s, sto)));
                let g = h.slots[sto].state->loan;
                lemma_loan_owner(h.slots, h.next, sto, g);
                assert(m.loans.contains_key(g));
                assert(m.fragments.contains_key((g, sto)));
                assert(allowed(m, writer_holder(w), g, sto, PermissionMode::Whole));
                assert forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, sto)) implies g2 == g by {
                    assert(slot_has_loan(h.slots[sto], g2));
                }
            }
            _ => {}
        }
    }

    // (b) Active writer of a `Private` tensor
    assert forall|id: TensorId|
        #[trigger] s.tensors.contains_key(id) && s.tensors[id].access == TensorAccess::Private
    implies match s.tensors[id].writer {
        Some(w) => {
            let sto = s.tensors[id].storage;
            exists|g: Generation| {
                &&& #[trigger] m.loans.contains_key(g)
                &&& m.loans[g].holder == writer_holder(w)
                &&& m.loans[g].term == Lifetime::Completion
                &&& allowed(m, writer_holder(w), g, sto, PermissionMode::Whole)
                &&& forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, sto)) ==> g2 == g
            }
        }
        None => true,
    } by {
        match s.tensors[id].writer {
            Some(w) => {
                let sto = s.tensors[id].storage;
                lemma_private_storage_unique(s, sto, id);
                assert(s.storages.contains_key(sto));
                assert(s.storages[sto].state == StorageState::Retained);
                assert(storage_shape(s, sto).shape == SlotShape::Exclusive(w));
                assert(matches_shape(h.slots[sto], storage_shape(s, sto)));
                let g = h.slots[sto].state->loan;
                lemma_loan_owner(h.slots, h.next, sto, g);
                assert(m.loans.contains_key(g));
                assert(m.fragments.contains_key((g, sto)));
                assert(allowed(m, writer_holder(w), g, sto, PermissionMode::Whole));
                assert forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, sto)) implies g2 == g by {
                    assert(slot_has_loan(h.slots[sto], g2));
                }
            }
            None => {}
        }
    }

    // (c) Retaining epoch of a `Shared` tensor
    assert forall|id: TensorId, r: Retainer|
        #[trigger] s.tensors.contains_key(id)
        && s.tensors[id].access == TensorAccess::Shared
        && #[trigger] s.tensors[id].retainers.contains(r)
    implies {
        let sto = s.tensors[id].storage;
        let ep = r.2;
        &&& exists|g: Generation| {
            &&& #[trigger] m.loans.contains_key(g)
            &&& m.loans[g].holder == epoch_holder(ep)
            &&& m.loans[g].term == Lifetime::Completion
            &&& allowed(m, epoch_holder(ep), g, sto, PermissionMode::Share)
        }
        &&& forall|g2: Generation|
            #[trigger] m.fragments.contains_key((g2, sto)) ==>
                m.fragments[(g2, sto)].access == PermissionMode::Share
    } by {
        let sto = s.tensors[id].storage;
        let ep = r.2;
        lemma_shared_storage_non_private(s, sto, id);
        assert(s.storages.contains_key(sto));
        assert(s.storages[sto].state == StorageState::Retained);
        assert(storage_epochs(s, sto).contains(ep));
        assert(storage_shape(s, sto).shape is Shared);
        assert(matches_shape(h.slots[sto], storage_shape(s, sto)));
        let epochs = h.slots[sto].state->epochs;
        assert(epochs.contains_key(ep));
        let g = epochs[ep];
        lemma_loan_owner(h.slots, h.next, sto, g);
        lemma_loan_epoch(h.slots, h.next, sto, ep);
        assert(m.loans.contains_key(g));
        assert(m.fragments.contains_key((g, sto)));
        assert(m.loans[g].holder == epoch_holder(ep));
        assert(allowed(m, epoch_holder(ep), g, sto, PermissionMode::Share));
        assert forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, sto)) implies
            m.fragments[(g2, sto)].access == PermissionMode::Share
        by {}
    }

    // (d) Pending `Allocating` storage
    assert forall|sto: StorageId|
        #[trigger] s.storages.contains_key(sto) && s.storages[sto].state is Allocating
    implies {
        &&& can_free(m, sto)
        &&& forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) ==> k.1 != sto
    } by {
        assert(storage_shape(s, sto).shape == SlotShape::Idle);
        assert(matches_shape(h.slots[sto], storage_shape(s, sto)));
        assert(h.slots[sto].state is Idle);
        assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) implies k.1 != sto by {
            if k.1 == sto {
                assert(slot_has_loan(h.slots[sto], k.0));
            }
        }
    }
}

/// **Lifted Fencing Theorem (`spec_shoot_done`)**:
/// When fencing completes for dead process `proc_id` (`!pre.procs[proc_id].alive`), every
/// `Private` tensor `id` written by `proc_id` has its `Lifetime::Completion` `PermissionMode::Whole` loan `g`
/// ended by the accepted ledger step `Step::End { generation: g, status: Some(0) }`. By
/// `theorems::theorem_reclamation` and `model::lemma_reachable`, fragment `(g, sto)` is reclaimed
/// immediately, `g` is dead in `h_post` and in EVERY future reachable ledger state, and any late
/// `Act`/`Return`/`End` under `g` is refused with zero effect.
pub proof fn theorem_device_storage_fencing_ends_loan(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
    id: TensorId,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_shoot_done(pre, post, proc_id),
        pre.tensors.contains_key(id),
        pre.tensors[id].writer == Some(proc_id),
    ensures
        track_inv(post, h_post),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        !pre.procs[proc_id].alive,
        ({
            let sto = pre.tensors[id].storage;
            let g = h_pre.slots[sto].state->loan;
            let m_pre = abstraction(h_pre);
            let m_post = abstraction(h_post);
            let st = Step::End { generation: g, status: Some(0) };
            &&& h_pre.slots.contains_key(sto)
            &&& h_pre.slots[sto].state is Exclusive
            &&& m_pre.loans.contains_key(g)
            &&& m_pre.loans[g].holder == writer_holder(proc_id)
            &&& m_pre.loans[g].term == Lifetime::Completion
            &&& model::accepted(m_pre, st)
            &&& !m_post.loans.contains_key(g)
            &&& !m_post.fragments.contains_key((g, sto))
            &&& forall|m_future: View| #[trigger] model::reachable(m_post, m_future) ==> {
                &&& !m_future.loans.contains_key(g)
                &&& !m_future.fragments.contains_key((g, sto))
                &&& forall|s2: Step, m2: View|
                    completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                        !model::accepted(m_future, s2) && m2 == m_future
            }
        }),
{
    let sto = pre.tensors[id].storage;
    assert(pre.tensors[id].access == TensorAccess::Private);
    lemma_private_storage_unique(pre, sto, id);
    assert(pre.storages.contains_key(sto));
    assert(pre.storages[sto].state == StorageState::Retained);
    assert(storage_shape(pre, sto).shape == SlotShape::Exclusive(proc_id));
    assert(matches_shape(h_pre.slots[sto], storage_shape(pre, sto)));
    assert(h_pre.slots[sto].state is Exclusive);
    let g = h_pre.slots[sto].state->loan;
    let m_pre = abstraction(h_pre);
    lemma_abstraction_of_facts(h_pre.slots, h_pre.next);
    lemma_loan_owner(h_pre.slots, h_pre.next, sto, g);
    // Witness the exact accepted `Step::End { generation: g, status: Some(0) }` step.
    lemma_slots_end_exclusive(h_pre.slots, h_pre.next, sto, true);
    let st = Step::End { generation: g, status: Some(0) };
    assert(model::accepted(m_pre, st));

    // Refine the full `spec_shoot_done` transition.
    let h_post = lemma_shoot_done_refines(pre, post, h_pre, proc_id);
    let m_post = abstraction(h_post);
    lemma_slots_abstraction_inv(h_post.slots, h_post.next);
    lemma_abstraction_of_facts(h_post.slots, h_post.next);

    // Show `g` is dead in `m_post` and cannot revive in any future reachable state.
    assert(post.tensors.contains_key(id) && post.tensors[id].storage == sto
        && post.tensors[id].access == TensorAccess::Private);
    assert(is_private_storage(post, sto));
    let pid = private_tensor_of(post, sto);
    if pid != id {
        assert(pre.tensors[pid].storage != pre.tensors[id].storage);
    }
    assert(post.tensors[pid].writer is None);
    assert(storage_shape(post, sto).shape == SlotShape::Idle);
    assert(matches_shape(h_post.slots[sto], storage_shape(post, sto)));
    assert(h_post.slots[sto].state is Idle);
    assert(!m_post.loans.contains_key(g)) by {
        if m_post.loans.contains_key(g) {
            let x = choose|x: ResourceId| #[trigger] h_post.slots.contains_key(x) && slot_has_loan(h_post.slots[x], g);
            assert(x != sto);
            assert(g < h_pre.next);
            assert(h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g));
            assert(!slot_has_loan(h_pre.slots[x], g));
        }
    }
    assert(!m_post.fragments.contains_key((g, sto)));
    assert forall|m_future: View| #[trigger] model::reachable(m_post, m_future) implies {
        &&& !m_future.loans.contains_key(g)
        &&& !m_future.fragments.contains_key((g, sto))
        &&& forall|s2: Step, m2: View|
            completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                !model::accepted(m_future, s2) && m2 == m_future
    } by {
        model::lemma_reachable(m_post, m_future);
        assert(g < m_post.next);
        assert(!m_future.loans.contains_key(g));
        if m_future.fragments.contains_key((g, sto)) {
            assert(fragment_valid(m_future, (g, sto)));
        }
        assert forall|s2: Step, m2: View|
            completes(s2, g) && #[trigger] model::step(m_future, m2, s2)
        implies !model::accepted(m_future, s2) && m2 == m_future by {
            theorems::theorem_reclamation(m_future, m2, s2);
        }
    }
    h_post
}

/// **Lifted Fencing Theorem (`spec_fenced`)**:
/// Companion to [`theorem_device_storage_fencing_ends_loan`] for the combined `Die + ShootDone`
/// input `Input::Fenced { exited: true }`.
pub proof fn theorem_device_storage_fenced_ends_loan(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
    proc_id: ProcId,
    id: TensorId,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_fenced(pre, post, proc_id),
        pre.tensors.contains_key(id),
        pre.tensors[id].writer == Some(proc_id),
    ensures
        track_inv(post, h_post),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        !post.procs[proc_id].alive,
        post.procs[proc_id].shoot == RevocationState::Done,
        ({
            let sto = pre.tensors[id].storage;
            let g = h_pre.slots[sto].state->loan;
            let m_pre = abstraction(h_pre);
            let m_post = abstraction(h_post);
            let st = Step::End { generation: g, status: Some(0) };
            &&& h_pre.slots.contains_key(sto)
            &&& h_pre.slots[sto].state is Exclusive
            &&& model::accepted(m_pre, st)
            &&& !m_post.loans.contains_key(g)
            &&& !m_post.fragments.contains_key((g, sto))
            &&& forall|m_future: View| #[trigger] model::reachable(m_post, m_future) ==> {
                &&& !m_future.loans.contains_key(g)
                &&& !m_future.fragments.contains_key((g, sto))
                &&& forall|s2: Step, m2: View|
                    completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                        !model::accepted(m_future, s2) && m2 == m_future
            }
        }),
{
    let mid = choose|mid: SpecDeviceStorage|
        spec_proc_died(pre, mid, proc_id) && #[trigger] spec_shoot_done(mid, post, proc_id);
    assert(!mid.procs[proc_id].alive);
    assert(!post.procs[proc_id].alive && post.procs[proc_id].shoot == RevocationState::Done);
    let sto = pre.tensors[id].storage;
    assert(pre.tensors[id].access == TensorAccess::Private);
    lemma_private_storage_unique(pre, sto, id);
    assert(storage_shape(pre, sto).shape == SlotShape::Exclusive(proc_id));
    assert(matches_shape(h_pre.slots[sto], storage_shape(pre, sto)));
    let g = h_pre.slots[sto].state->loan;
    lemma_slots_end_exclusive(h_pre.slots, h_pre.next, sto, true);

    let h_post = lemma_fenced_refines(pre, post, h_pre, proc_id);
    let m_post = abstraction(h_post);
    lemma_slots_abstraction_inv(h_post.slots, h_post.next);
    lemma_abstraction_of_facts(h_post.slots, h_post.next);
    assert(post.tensors.contains_key(id) && post.tensors[id].storage == sto
        && post.tensors[id].access == TensorAccess::Private);
    assert(is_private_storage(post, sto));
    let pid = private_tensor_of(post, sto);
    if pid != id {
        assert(pre.tensors[pid].storage != pre.tensors[id].storage);
    }
    assert(post.tensors[pid].writer is None);
    assert(storage_shape(post, sto).shape == SlotShape::Idle);
    assert(matches_shape(h_post.slots[sto], storage_shape(post, sto)));
    assert(h_post.slots[sto].state is Idle);
    assert(!m_post.loans.contains_key(g)) by {
        if m_post.loans.contains_key(g) {
            let x = choose|x: ResourceId| #[trigger] h_post.slots.contains_key(x) && slot_has_loan(h_post.slots[x], g);
            assert(x != sto);
            assert(g < h_pre.next);
            assert(h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g));
            assert(!slot_has_loan(h_pre.slots[x], g));
        }
    }
    assert(!m_post.fragments.contains_key((g, sto)));
    assert forall|m_future: View| #[trigger] model::reachable(m_post, m_future) implies {
        &&& !m_future.loans.contains_key(g)
        &&& !m_future.fragments.contains_key((g, sto))
        &&& forall|s2: Step, m2: View|
            completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                !model::accepted(m_future, s2) && m2 == m_future
    } by {
        model::lemma_reachable(m_post, m_future);
        assert(g < m_post.next);
        assert(!m_future.loans.contains_key(g));
        if m_future.fragments.contains_key((g, sto)) {
            assert(fragment_valid(m_future, (g, sto)));
        }
        assert forall|s2: Step, m2: View|
            completes(s2, g) && #[trigger] model::step(m_future, m2, s2)
        implies !model::accepted(m_future, s2) && m2 == m_future by {
            theorems::theorem_reclamation(m_future, m2, s2);
        }
    }
    h_post
}

/// **Lifted Reclamation Theorem** (via `model::lemma_reachable` and `theorems::theorem_reclamation`):
/// Across any [`spec_next`] transition:
/// - Every freed storage is removed from `m_post.resources` and carries zero live fragments.
/// - Loan generations increase monotonically (`m_post.next >= m_pre.next`).
/// - Every loan `g` ended during the step (`m_pre.loans.contains_key(g) && !m_post.loans.contains_key(g)`)
///   remains dead across every future reachable ledger state `m_future`, and any late action or
///   completion under `g` is refused and leaves the ledger unchanged.
pub proof fn theorem_device_storage_reclamation(
    pre: SpecDeviceStorage,
    post: SpecDeviceStorage,
    h_pre: StorageLedger,
) -> (h_post: StorageLedger)
    requires
        pre.spec_inv(),
        track_inv(pre, h_pre),
        spec_next(pre, post),
        post.storages.dom().len() <= u64::MAX,
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        track_inv(post, h_post),
        model::reachable(abstraction(h_pre), abstraction(h_post)),
        ({
            let m_pre = abstraction(h_pre);
            let m_post = abstraction(h_post);
            &&& m_post.next >= m_pre.next
            &&& forall|sto: StorageId|
                #[trigger] pre.storages.contains_key(sto) && !post.storages.contains_key(sto) ==> {
                    &&& !m_post.resources.contains_key(sto)
                    &&& forall|k: (Generation, ResourceId)|
                        #[trigger] m_post.fragments.contains_key(k) ==> k.1 != sto
                }
            &&& forall|g: Generation|
                #[trigger] m_pre.loans.contains_key(g) && !m_post.loans.contains_key(g) ==> {
                    &&& g < m_post.next
                    &&& forall|m_future: View| #[trigger] model::reachable(m_post, m_future) ==> {
                        &&& !m_future.loans.contains_key(g)
                        &&& forall|s2: Step, m2: View|
                            completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                                !model::accepted(m_future, s2) && m2 == m_future
                    }
                }
        }),
{
    let h_post = lemma_spec_next_refines(pre, post, h_pre);
    let m_pre = abstraction(h_pre);
    let m_post = abstraction(h_post);
    lemma_slots_abstraction_inv(h_pre.slots, h_pre.next);
    lemma_slots_abstraction_inv(h_post.slots, h_post.next);
    lemma_abstraction_of_facts(h_pre.slots, h_pre.next);
    lemma_abstraction_of_facts(h_post.slots, h_post.next);
    model::lemma_reachable(m_pre, m_post);

    assert forall|sto: StorageId|
        #[trigger] pre.storages.contains_key(sto) && !post.storages.contains_key(sto)
    implies {
        &&& !m_post.resources.contains_key(sto)
        &&& forall|k: (Generation, ResourceId)| #[trigger] m_post.fragments.contains_key(k) ==> k.1 != sto
    } by {
        assert(!h_post.slots.contains_key(sto));
        assert forall|k: (Generation, ResourceId)| #[trigger] m_post.fragments.contains_key(k) implies k.1 != sto by {
            assert(fragment_valid(m_post, k));
        }
    }

    assert forall|g: Generation|
        #[trigger] m_pre.loans.contains_key(g) && !m_post.loans.contains_key(g)
    implies {
        &&& g < m_post.next
        &&& forall|m_future: View| #[trigger] model::reachable(m_post, m_future) ==> {
            &&& !m_future.loans.contains_key(g)
            &&& forall|s2: Step, m2: View|
                completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                    !model::accepted(m_future, s2) && m2 == m_future
        }
    } by {
        assert(g < m_pre.next);
        assert(g < m_post.next);
        assert forall|m_future: View| #[trigger] model::reachable(m_post, m_future) implies {
            &&& !m_future.loans.contains_key(g)
            &&& forall|s2: Step, m2: View|
                completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                    !model::accepted(m_future, s2) && m2 == m_future
        } by {
            model::lemma_reachable(m_post, m_future);
            assert(!m_future.loans.contains_key(g));
            assert forall|s2: Step, m2: View|
                completes(s2, g) && #[trigger] model::step(m_future, m2, s2)
            implies !model::accepted(m_future, s2) && m2 == m_future by {
                theorems::theorem_reclamation(m_future, m2, s2);
            }
        }
    }
    h_post
}

} // verus!
