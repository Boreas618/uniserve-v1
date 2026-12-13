//! Refinement from [`GraphLifecycle`] and [`CaptureCoordinator`] to the single runtime
//! address-region authority [`PermissionMap`] (`crate::regions`) and transitively to the shared
//! permission ledger [`crate::ledger::model`] and device model [`DeviceModel`].
//!
//! Each tracked graph-lease range `r: RangeId` (and each tracked capture generation `g: Generation`)
//! with `slot < u64::MAX` maps to the unit device address slot `[slot, slot + 1)` with
//! [`RegionAccess::ReadWrite`] inside [`PermissionMap`]. Pairwise distinct slots yield pairwise
//! disjoint address ranges automatically, so every active range or undrained generation owns a
//! unique [`Region`] whose [`RegionState`] tracks lease retirement:
//!
//! - **GraphLifecycle (`coupled_lifecycle_pm`)**:
//!   - `MapRange(r)` / `RemapRange(r)` (`Ok`) -> `PermissionMap::Map { start: r, bytes: 1, access: ReadWrite }`
//!     (refines `LedgerStep::Draw` + `LedgerStep::Lend` with a strictly fresh region/loan ID);
//!   - `GiveBackRange(r)` (`Ok`) -> `PermissionMap::Retire { region: ids[r] }` (`Mapped -> Retiring`,
//!     0 ledger steps);
//!   - `ReleaseRange(r)` (`Ok`, guarded by zero live `graph_leases` on `r`) ->
//!     `PermissionMap::Drain { region: ids[r] }` (`LedgerStep::Return`) followed by
//!     `PermissionMap::Unmap { region: ids[r] }` (`LedgerStep::Free`), permanently reclaiming loan
//!     `ids[r]`;
//!   - all other 14 `LifecycleInput` variants and every refused range step -> 0 `PermissionMap`
//!     steps and 0 ledger steps.
//! - **CaptureCoordinator (`coupled_capture_pm`)**:
//!   - registering a fresh generation `g` -> `PermissionMap::Map { start: g, bytes: 1, access: ReadWrite }`;
//!   - `CancelAndDrain(g)` on a tracked, non-retired generation -> `PermissionMap::Retire { region: ids[g] }`;
//!   - `DispatchNext -> CompleteDrain(g)` (or `complete_drain_for(g) -> true`, guarded by
//!     `spec_is_retired(g) && !spec_gen_lease_held(g)`) on a tracked, undrained generation ->
//!     `PermissionMap::Drain { region: ids[g] }` + `PermissionMap::Unmap { region: ids[g] }`,
//!     permanently reclaiming loan `ids[g]`;
//!   - all other `CaptureInput` steps -> 0 `PermissionMap` steps and 0 ledger steps.
//!
//! Constructive [`RegionView`] witness lemmas (`lemma_lifecycle_step_witness`,
//! `lemma_capture_step_witness`) establish that every coupled transition admits an actual
//! well-formed post-state region table (non-vacuity). Composing the coupling with
//! [`regions::theorem_regions_no_unmap_before_drain`],
//! [`regions::theorem_regions_unmap_requires_drained`],
//! [`regions::theorem_regions_reclamation`], and [`regions::abstracts`] lifts the shared ledger
//! isolation and reclamation theorems directly to graph leases, retarget lease inheritance, and
//! capture-thread generation leases.

use vstd::prelude::*;

use crate::device::{DeviceModel, Mapping};
use crate::graph_lease::capture::{
    CaptureAction, CaptureCoordinator, CaptureInput, CaptureOutput, ColdState, Generation,
    RunnerId, WorkerKey,
};
use crate::graph_lease::lifecycle::{
    GraphId, GraphLifecycle, GraphState, LifecycleInput, LifecycleOutput, RangeId, RangeMapping,
    StreamItemKind,
};
use crate::ledger::model::{
    self, Access as LedgerAccess, Holder, Quota, Step as LedgerStep, View as LedgerView,
};
use crate::machine::Machine;
use crate::regions::{
    self, PermissionMap, REGIONS, Region, RegionAccess, RegionError, RegionInput, RegionOutput,
    RegionState, absent, disjoint, permits, well_formed,
};

verus! {

// ---------------------------------------------------------------------------
// Shared region-table transition vocabulary and `PermissionMap` step helpers
// ---------------------------------------------------------------------------

/// Sequence of [`PermissionMap`] steps refined by one [`GraphLifecycle`] or [`CaptureCoordinator`]
/// transition.
pub ghost enum RegionTransition {
    /// No address-region change (0 [`PermissionMap`] steps, 0 ledger steps).
    Stutter,
    /// One [`PermissionMap`] operation (`Map` or `Retire`).
    One(RegionInput),
    /// Atomic release of a retired region whose leases reached zero: `Drain` followed by `Unmap`.
    DrainUnmap(u64),
}

/// Concrete region-table state projection `(regions, next_id)` used to construct explicit
/// non-vacuity witnesses for every refined transition.
pub ghost struct RegionView {
    pub regions: Seq<Region>,
    pub next_id: u64,
}

/// Whether `pre` and `post` satisfy the [`PermissionMap`] transition described by `trans`.
pub open spec fn pm_executes(
    pre: PermissionMap,
    post: PermissionMap,
    trans: RegionTransition,
) -> bool {
    match trans {
        RegionTransition::Stutter => post == pre,
        RegionTransition::One(input) => {
            &&& PermissionMap::spec_step(pre, post, input)
            &&& post.spec_outputs_wf()
        }
        RegionTransition::DrainUnmap(id) => exists|mid: PermissionMap| {
            &&& PermissionMap::spec_step(pre, mid, RegionInput::Drain { region: id })
            &&& mid.spec_outputs_wf()
            &&& PermissionMap::spec_step(mid, post, RegionInput::Unmap { region: id })
            &&& post.spec_outputs_wf()
        },
    }
}

/// Unit-interval disjointness: two distinct 1-byte intervals `[a, a + 1)` and `[b, b + 1)` never
/// overlap.
proof fn lemma_unit_intervals_disjoint(a: Region, b: Region)
    requires
        a.start < u64::MAX,
        b.start < u64::MAX,
        a.end == (a.start + 1) as u64,
        b.end == (b.start + 1) as u64,
        a.start != b.start,
    ensures
        disjoint(a, b),
{}

/// Uniqueness of the region index holding `id` inside a well-formed region sequence.
proof fn lemma_well_formed_id_unique(regions: Seq<Region>, next_id: u64, i: int, j: int)
    requires
        well_formed(regions, next_id),
        0 <= i < regions.len(),
        0 <= j < regions.len(),
        regions[i].id == regions[j].id,
    ensures
        i == j,
{
    if i != j {
        assert(regions[i].id != regions[j].id);
    }
}

/// Mapping a fresh unit interval `[slot, slot + 1)` that collides with no existing unit region is
/// guaranteed granted by [`PermissionMap`], preserves [`PermissionMap::inv`], and refines a
/// reachable [`crate::ledger::model`] transition (`Draw` + `Lend`).
proof fn lemma_unit_map_granted(
    pm_pre: PermissionMap,
    pm_post: PermissionMap,
    slot: u64,
    holder: Holder,
)
    requires
        pm_pre.inv(),
        pm_post.spec_outputs_wf(),
        slot < u64::MAX,
        pm_pre.spec_next_id() < u64::MAX,
        forall|i: int|
            0 <= i < pm_pre.spec_regions().len() ==> {
                let reg = #[trigger] pm_pre.spec_regions()[i];
                reg.start < u64::MAX && reg.end == (reg.start + 1) as u64 && reg.start != slot
            },
        PermissionMap::spec_step(
            pm_pre,
            pm_post,
            RegionInput::Map {
                start: slot,
                bytes: 1,
                access: RegionAccess::ReadWrite,
            },
        ),
    ensures
        pm_post.inv(),
        pm_post.spec_regions() == pm_pre.spec_regions().push(
            Region {
                id: pm_pre.spec_next_id(),
                start: slot,
                end: (slot + 1) as u64,
                access: RegionAccess::ReadWrite,
                state: RegionState::Mapped,
            },
        ),
        pm_post.spec_next_id() == (pm_pre.spec_next_id() + 1) as u64,
        pm_post.spec_outputs().last() == (RegionOutput::Granted {
            region: pm_pre.spec_next_id(),
        }),
        model::reachable(pm_pre.abstraction(holder), pm_post.abstraction(holder)),
        model::inv(pm_post.abstraction(holder)),
{
    let fresh = Region {
        id: pm_pre.spec_next_id(),
        start: slot,
        end: (slot + 1) as u64,
        access: RegionAccess::ReadWrite,
        state: RegionState::Mapped,
    };
    assert forall|i: int| 0 <= i < pm_pre.spec_regions().len() implies disjoint(
        pm_pre.spec_regions()[i],
        fresh,
    ) by {
        lemma_unit_intervals_disjoint(pm_pre.spec_regions()[i], fresh);
    };
    assert(!(exists|i: int|
        0 <= i < pm_pre.spec_regions().len() && !disjoint(pm_pre.spec_regions()[i], fresh)));
    assert(pm_post.spec_regions() == pm_pre.spec_regions().push(fresh));
    assert(pm_post.spec_next_id() == (pm_pre.spec_next_id() + 1) as u64);
    assert(pm_post.spec_outputs().last() == (RegionOutput::Granted { region: fresh.id }));
    assert(well_formed(pm_post.spec_regions(), pm_post.spec_next_id())) by {
        let before = pm_pre.spec_regions();
        let after = pm_post.spec_regions();
        assert forall|i: int| 0 <= i < after.len() implies after[i].start < after[i].end
            && after[i].id < pm_post.spec_next_id() by {
            if i < before.len() {
                assert(after[i] == before[i]);
            }
        };
        assert forall|i: int, j: int|
            0 <= i < after.len() && 0 <= j < after.len() && i != j implies after[i].id
                != after[j].id && disjoint(after[i], after[j]) by {
            if i < before.len() && j < before.len() {
                assert(after[i] == before[i] && after[j] == before[j]);
            } else if i < before.len() {
                assert(j == before.len() && after[i] == before[i] && after[j] == fresh);
                assert(disjoint(before[i], fresh));
            } else {
                assert(i == before.len() && after[j] == before[j] && after[i] == fresh);
                assert(disjoint(before[j], fresh));
            }
        };
    };
    regions::lemma_map_refines(
        pm_pre,
        pm_post,
        slot,
        1,
        RegionAccess::ReadWrite,
        holder,
    );
    pm_post.lemma_abstraction_inv(holder);
}

/// Retiring a `Mapped` region `id` at index `idx` is guaranteed granted by [`PermissionMap`],
/// updates only index `idx` to [`RegionState::Retiring`], and preserves the ledger state in 0
/// steps.
proof fn lemma_retire_granted(
    pm_pre: PermissionMap,
    pm_post: PermissionMap,
    id: u64,
    idx: int,
    holder: Holder,
)
    requires
        pm_pre.inv(),
        pm_post.spec_outputs_wf(),
        0 <= idx < pm_pre.spec_regions().len(),
        pm_pre.spec_regions()[idx].id == id,
        pm_pre.spec_regions()[idx].state == RegionState::Mapped,
        PermissionMap::spec_step(pm_pre, pm_post, RegionInput::Retire { region: id }),
    ensures
        pm_post.inv(),
        pm_post.spec_next_id() == pm_pre.spec_next_id(),
        pm_post.spec_regions() == pm_pre.spec_regions().update(
            idx,
            Region { state: RegionState::Retiring, ..pm_pre.spec_regions()[idx] },
        ),
        pm_post.spec_outputs().last() == (RegionOutput::Granted { region: id }),
        pm_post.abstraction(holder) == pm_pre.abstraction(holder),
        model::reachable(pm_pre.abstraction(holder), pm_post.abstraction(holder)),
        model::inv(pm_post.abstraction(holder)),
{
    let input = RegionInput::Retire { region: id };
    assert(!absent(pm_pre.spec_regions(), id));
    let k = choose|k: int|
        0 <= k < pm_pre.spec_regions().len() && pm_pre.spec_regions()[k].id == id && {
            let region = pm_pre.spec_regions()[k];
            if !permits(input, region) {
                PermissionMap::spec_refused(pm_pre, pm_post, RegionError::State)
            } else {
                &&& pm_post.spec_regions() == pm_pre.spec_regions().update(
                    k,
                    Region {
                        state: regions::target(input, region.state),
                        access: regions::target_access(input, region.access),
                        ..region
                    },
                )
                &&& pm_post.spec_next_id() == pm_pre.spec_next_id()
                &&& pm_post.spec_outputs() == pm_pre.spec_outputs().push(
                    RegionOutput::Granted { region: id },
                )
            }
        };
    lemma_well_formed_id_unique(pm_pre.spec_regions(), pm_pre.spec_next_id(), k, idx);
    assert(k == idx);
    assert(permits(input, pm_pre.spec_regions()[idx]));
    let updated = Region { state: RegionState::Retiring, ..pm_pre.spec_regions()[idx] };
    assert(pm_post.spec_regions() == pm_pre.spec_regions().update(idx, updated));
    assert(well_formed(pm_post.spec_regions(), pm_post.spec_next_id())) by {
        let before = pm_pre.spec_regions();
        let after = pm_post.spec_regions();
        assert forall|a: int| 0 <= a < after.len() implies after[a].start < after[a].end
            && after[a].id < pm_post.spec_next_id() by {
            assert(after[a].id == before[a].id && after[a].start == before[a].start
                && after[a].end == before[a].end);
        };
        assert forall|a: int, b: int|
            0 <= a < after.len() && 0 <= b < after.len() && a != b implies after[a].id
                != after[b].id && disjoint(after[a], after[b]) by {
            assert(after[a].id == before[a].id && after[a].start == before[a].start
                && after[a].end == before[a].end);
            assert(after[b].id == before[b].id && after[b].start == before[b].start
                && after[b].end == before[b].end);
        };
    };
    regions::lemma_retire_refines(pm_pre, pm_post, id, holder);
    pm_post.lemma_abstraction_inv(holder);
}

/// Draining a `Retiring` region `id` at index `idx` is guaranteed granted by [`PermissionMap`],
/// moves index `idx` to [`RegionState::Drained`], and refines `LedgerStep::Return { generation: id }`.
proof fn lemma_drain_granted(
    pm_pre: PermissionMap,
    pm_mid: PermissionMap,
    id: u64,
    idx: int,
    holder: Holder,
)
    requires
        pm_pre.inv(),
        pm_mid.spec_outputs_wf(),
        0 <= idx < pm_pre.spec_regions().len(),
        pm_pre.spec_regions()[idx].id == id,
        pm_pre.spec_regions()[idx].state == RegionState::Retiring,
        PermissionMap::spec_step(pm_pre, pm_mid, RegionInput::Drain { region: id }),
    ensures
        pm_mid.inv(),
        pm_mid.spec_next_id() == pm_pre.spec_next_id(),
        pm_mid.spec_regions() == pm_pre.spec_regions().update(
            idx,
            Region { state: RegionState::Drained, ..pm_pre.spec_regions()[idx] },
        ),
        pm_mid.spec_outputs().last() == (RegionOutput::Granted { region: id }),
        model::step(
            pm_pre.abstraction(holder),
            pm_mid.abstraction(holder),
            LedgerStep::Return { generation: id },
        ),
        model::reachable(pm_pre.abstraction(holder), pm_mid.abstraction(holder)),
{
    let drain = RegionInput::Drain { region: id };
    assert(!absent(pm_pre.spec_regions(), id));
    let k1 = choose|k: int|
        0 <= k < pm_pre.spec_regions().len() && pm_pre.spec_regions()[k].id == id && {
            let region = pm_pre.spec_regions()[k];
            if !permits(drain, region) {
                PermissionMap::spec_refused(pm_pre, pm_mid, RegionError::State)
            } else {
                &&& pm_mid.spec_regions() == pm_pre.spec_regions().update(
                    k,
                    Region {
                        state: regions::target(drain, region.state),
                        access: regions::target_access(drain, region.access),
                        ..region
                    },
                )
                &&& pm_mid.spec_next_id() == pm_pre.spec_next_id()
                &&& pm_mid.spec_outputs() == pm_pre.spec_outputs().push(
                    RegionOutput::Granted { region: id },
                )
            }
        };
    lemma_well_formed_id_unique(pm_pre.spec_regions(), pm_pre.spec_next_id(), k1, idx);
    assert(k1 == idx);
    assert(permits(drain, pm_pre.spec_regions()[idx]));
    let drained_reg = Region { state: RegionState::Drained, ..pm_pre.spec_regions()[idx] };
    assert(pm_mid.spec_regions() == pm_pre.spec_regions().update(idx, drained_reg));
    assert(well_formed(pm_mid.spec_regions(), pm_mid.spec_next_id())) by {
        let before = pm_pre.spec_regions();
        let after = pm_mid.spec_regions();
        assert forall|a: int| 0 <= a < after.len() implies after[a].start < after[a].end
            && after[a].id < pm_mid.spec_next_id() by {
            assert(after[a].id == before[a].id && after[a].start == before[a].start
                && after[a].end == before[a].end);
        };
        assert forall|a: int, b: int|
            0 <= a < after.len() && 0 <= b < after.len() && a != b implies after[a].id
                != after[b].id && disjoint(after[a], after[b]) by {
            assert(after[a].id == before[a].id && after[a].start == before[a].start
                && after[a].end == before[a].end);
            assert(after[b].id == before[b].id && after[b].start == before[b].start
                && after[b].end == before[b].end);
        };
    };
    regions::lemma_drain_refines(pm_pre, pm_mid, id, holder);
}

/// Unmapping a `Drained` region `id` at index `idx` is guaranteed granted by [`PermissionMap`],
/// removes index `idx` from `spec_regions()`, and refines `LedgerStep::Free { resource: id }`.
proof fn lemma_unmap_granted(
    pm_mid: PermissionMap,
    pm_post: PermissionMap,
    id: u64,
    idx: int,
    holder: Holder,
)
    requires
        pm_mid.inv(),
        pm_post.spec_outputs_wf(),
        0 <= idx < pm_mid.spec_regions().len(),
        pm_mid.spec_regions()[idx].id == id,
        pm_mid.spec_regions()[idx].state == RegionState::Drained,
        PermissionMap::spec_step(pm_mid, pm_post, RegionInput::Unmap { region: id }),
    ensures
        pm_post.inv(),
        pm_post.spec_next_id() == pm_mid.spec_next_id(),
        pm_post.spec_regions() == pm_mid.spec_regions().remove(idx),
        pm_post.spec_outputs().last() == (RegionOutput::Granted { region: id }),
        model::step(
            pm_mid.abstraction(holder),
            pm_post.abstraction(holder),
            LedgerStep::Free { resource: id },
        ),
        model::reachable(pm_mid.abstraction(holder), pm_post.abstraction(holder)),
        model::inv(pm_post.abstraction(holder)),
{
    let unmap = RegionInput::Unmap { region: id };
    assert(!absent(pm_mid.spec_regions(), id));
    let k2 = choose|k: int|
        0 <= k < pm_mid.spec_regions().len() && pm_mid.spec_regions()[k].id == id && {
            let region = pm_mid.spec_regions()[k];
            if !permits(unmap, region) {
                PermissionMap::spec_refused(pm_mid, pm_post, RegionError::State)
            } else {
                &&& pm_post.spec_regions() == pm_mid.spec_regions().remove(k)
                &&& pm_post.spec_next_id() == pm_mid.spec_next_id()
                &&& pm_post.spec_outputs() == pm_mid.spec_outputs().push(
                    RegionOutput::Granted { region: id },
                )
            }
        };
    lemma_well_formed_id_unique(pm_mid.spec_regions(), pm_mid.spec_next_id(), k2, idx);
    assert(k2 == idx);
    assert(permits(unmap, pm_mid.spec_regions()[idx]));
    assert(well_formed(pm_post.spec_regions(), pm_post.spec_next_id())) by {
        let before = pm_mid.spec_regions();
        let after = pm_post.spec_regions();
        assert forall|a: int| 0 <= a < after.len() implies after[a].start < after[a].end
            && after[a].id < pm_post.spec_next_id() by {
            let a0 = if a < idx { a } else { a + 1 };
            assert(after[a] == before[a0]);
        };
        assert forall|a: int, b: int|
            0 <= a < after.len() && 0 <= b < after.len() && a != b implies after[a].id
                != after[b].id && disjoint(after[a], after[b]) by {
            let a0 = if a < idx { a } else { a + 1 };
            let b0 = if b < idx { b } else { b + 1 };
            assert(after[a] == before[a0] && after[b] == before[b0] && a0 != b0);
        };
    };
    regions::lemma_unmap_refines(pm_mid, pm_post, id, holder);
    pm_post.lemma_abstraction_inv(holder);
}

/// Draining and unmapping a `Retiring` region `id` at index `idx` is guaranteed granted in two
/// [`PermissionMap`] steps (`Drain` then `Unmap`), refines `LedgerStep::Return` followed by
/// `LedgerStep::Free`, removes index `idx` from `spec_regions()`, and permanently reclaims loan
/// `id` in every future reachable ledger state.
proof fn lemma_drain_unmap_granted(
    pm_pre: PermissionMap,
    pm_mid: PermissionMap,
    pm_post: PermissionMap,
    id: u64,
    idx: int,
    holder: Holder,
)
    requires
        pm_pre.inv(),
        pm_mid.spec_outputs_wf(),
        pm_post.spec_outputs_wf(),
        0 <= idx < pm_pre.spec_regions().len(),
        pm_pre.spec_regions()[idx].id == id,
        pm_pre.spec_regions()[idx].state == RegionState::Retiring,
        PermissionMap::spec_step(pm_pre, pm_mid, RegionInput::Drain { region: id }),
        PermissionMap::spec_step(pm_mid, pm_post, RegionInput::Unmap { region: id }),
    ensures
        pm_mid.inv(),
        pm_post.inv(),
        pm_mid.spec_outputs().last() == (RegionOutput::Granted { region: id }),
        pm_post.spec_outputs().last() == (RegionOutput::Granted { region: id }),
        pm_post.spec_next_id() == pm_pre.spec_next_id(),
        pm_post.spec_regions() == pm_pre.spec_regions().remove(idx),
        model::step(
            pm_pre.abstraction(holder),
            pm_mid.abstraction(holder),
            LedgerStep::Return { generation: id },
        ),
        model::step(
            pm_mid.abstraction(holder),
            pm_post.abstraction(holder),
            LedgerStep::Free { resource: id },
        ),
        model::reachable(pm_pre.abstraction(holder), pm_post.abstraction(holder)),
        model::inv(pm_post.abstraction(holder)),
        forall|later: LedgerView| #[trigger]
            model::reachable(pm_post.abstraction(holder), later)
                ==> !later.loans.contains_key(id),
{
    lemma_drain_granted(pm_pre, pm_mid, id, idx, holder);
    lemma_unmap_granted(pm_mid, pm_post, id, idx, holder);
    assert(pm_post.spec_regions() =~= pm_pre.spec_regions().remove(idx));
    model::lemma_reachable_trans(
        pm_pre.abstraction(holder),
        pm_mid.abstraction(holder),
        pm_post.abstraction(holder),
    );

    // Permanent reclamation via `regions::theorem_regions_reclamation`.
    regions::lemma_region_map(pm_pre.spec_regions(), pm_pre.spec_next_id());
    regions::lemma_abstraction(pm_pre.spec_regions(), pm_pre.spec_next_id(), holder);
    assert(regions::region_map(pm_pre.spec_regions()).contains_key(id));
    assert(pm_pre.abstraction(holder).loans.contains_key(id));

    regions::lemma_region_map(pm_post.spec_regions(), pm_post.spec_next_id());
    regions::lemma_abstraction(pm_post.spec_regions(), pm_post.spec_next_id(), holder);
    assert(!regions::region_map(pm_post.spec_regions()).contains_key(id)) by {
        if regions::region_map(pm_post.spec_regions()).contains_key(id) {
            let j = choose|j: int|
                0 <= j < pm_post.spec_regions().len() && pm_post.spec_regions()[j].id == id;
            let j0 = if j < idx { j } else { j + 1 };
            assert(pm_post.spec_regions()[j] == pm_pre.spec_regions()[j0]);
            assert(j0 != idx);
            assert(pm_pre.spec_regions()[j0].id != pm_pre.spec_regions()[idx].id);
        }
    };
    assert(!pm_post.abstraction(holder).loans.contains_key(id));
    regions::theorem_regions_reclamation(pm_pre, pm_post, holder, id);
}

// ---------------------------------------------------------------------------
// Part 1: `GraphLifecycle` -> `PermissionMap` -> `crate::ledger::model`
// ---------------------------------------------------------------------------

/// [`RegionState`] corresponding to a mapped [`GraphLifecycle`] range record.
pub open spec fn lifecycle_range_state(rec: RangeMapping) -> RegionState {
    if rec.owned {
        RegionState::Mapped
    } else {
        RegionState::Retiring
    }
}

/// Authoritative [`Region`] record representing mapped range `r` under region identifier `id`.
pub open spec fn lifecycle_region_for(r: RangeId, id: u64, rec: RangeMapping) -> Region {
    Region {
        id,
        start: r,
        end: (r + 1) as u64,
        access: RegionAccess::ReadWrite,
        state: lifecycle_range_state(rec),
    }
}

/// Coupling invariant between [`GraphLifecycle`] and a region-table projection `(regions, next_id)`
/// via the active range-to-region-ID bijection `ids`.
pub open(in crate::graph_lease) spec fn coupled_lifecycle_regions(
    lc: GraphLifecycle,
    regions: Seq<Region>,
    next_id: u64,
    ids: Map<RangeId, u64>,
) -> bool {
    &&& well_formed(regions, next_id)
    &&& forall|r: RangeId|
        #![trigger lc.ranges.dom_spec().contains(r)]
        lc.ranges.dom_spec().contains(r) && lc.ranges.map_view()[r].mapped ==> {
            &&& r < u64::MAX
            &&& ids.contains_key(r)
            &&& exists|i: int|
                0 <= i < regions.len()
                    && regions[i] == lifecycle_region_for(r, ids[r], lc.ranges.map_view()[r])
        }
    &&& forall|r: RangeId|
        #![trigger ids.contains_key(r)]
        ids.contains_key(r) ==> (
            lc.ranges.dom_spec().contains(r) && lc.ranges.map_view()[r].mapped
        )
    &&& forall|i: int|
        0 <= i < regions.len() ==> {
            let region = #[trigger] regions[i];
            let r = region.start;
            &&& r < u64::MAX
            &&& lc.ranges.dom_spec().contains(r)
            &&& lc.ranges.map_view()[r].mapped
            &&& ids.contains_key(r)
            &&& region == lifecycle_region_for(r, ids[r], lc.ranges.map_view()[r])
        }
}

/// Coupling invariant between [`GraphLifecycle`] and the runtime [`PermissionMap`].
pub open(in crate::graph_lease) spec fn coupled_lifecycle_pm(
    lc: GraphLifecycle,
    pm: PermissionMap,
    ids: Map<RangeId, u64>,
) -> bool {
    &&& pm.inv()
    &&& coupled_lifecycle_regions(lc, pm.spec_regions(), pm.spec_next_id(), ids)
}

/// Deterministic [`PermissionMap`] transition matching one [`GraphLifecycle`] machine step.
pub open(in crate::graph_lease) spec fn lifecycle_region_transition(
    lc_post: GraphLifecycle,
    input: LifecycleInput,
    ids: Map<RangeId, u64>,
) -> RegionTransition {
    let out = lc_post.outputs.view().last();
    match input {
        LifecycleInput::MapRange { range } | LifecycleInput::RemapRange { range } => {
            if out == LifecycleOutput::Ok {
                RegionTransition::One(RegionInput::Map {
                    start: range,
                    bytes: 1,
                    access: RegionAccess::ReadWrite,
                })
            } else {
                RegionTransition::Stutter
            }
        }
        LifecycleInput::GiveBackRange { range } => {
            if out == LifecycleOutput::Ok {
                RegionTransition::One(RegionInput::Retire { region: ids[range] })
            } else {
                RegionTransition::Stutter
            }
        }
        LifecycleInput::ReleaseRange { range } => {
            if out == LifecycleOutput::Ok {
                RegionTransition::DrainUnmap(ids[range])
            } else {
                RegionTransition::Stutter
            }
        }
        _ => RegionTransition::Stutter,
    }
}

/// Deterministic post-step range-to-region-ID map for one [`GraphLifecycle`] machine step.
pub open(in crate::graph_lease) spec fn lifecycle_next_ids(
    lc_post: GraphLifecycle,
    input: LifecycleInput,
    ids: Map<RangeId, u64>,
    next_id: u64,
) -> Map<RangeId, u64> {
    let out = lc_post.outputs.view().last();
    match input {
        LifecycleInput::MapRange { range } | LifecycleInput::RemapRange { range } => {
            if out == LifecycleOutput::Ok {
                ids.insert(range, next_id)
            } else {
                ids
            }
        }
        LifecycleInput::ReleaseRange { range } => {
            if out == LifecycleOutput::Ok {
                ids.remove(range)
            } else {
                ids
            }
        }
        _ => ids,
    }
}

/// Capacity premise required only when `MapRange` or `RemapRange` allocates a new region slot.
pub open(in crate::graph_lease) spec fn lifecycle_step_has_capacity(
    lc_post: GraphLifecycle,
    input: LifecycleInput,
    next_id: u64,
) -> bool {
    match input {
        LifecycleInput::MapRange { range } | LifecycleInput::RemapRange { range } => {
            lc_post.outputs.view().last() == LifecycleOutput::Ok
                ==> (range < u64::MAX && next_id < u64::MAX)
        }
        _ => true,
    }
}

/// Initial state refinement: an empty [`GraphLifecycle`] couples with an empty [`PermissionMap`]
/// and refines the initial [`crate::ledger::model`] state.
pub(crate) proof fn theorem_lifecycle_init_refines(
    lc: GraphLifecycle,
    pm: PermissionMap,
    holder: Holder,
)
    requires
        lc.inv(),
        lc.ranges.dom_spec() =~= Set::empty(),
        pm.inv(),
        pm.spec_regions().len() == 0,
        pm.spec_next_id() == 0,
    ensures
        coupled_lifecycle_pm(lc, pm, Map::empty()),
        pm.abstraction(holder) == model::initial(
            Map::empty().insert(REGIONS, Quota { limit: u64::MAX, drawn: 0 }),
        ),
        model::inv(pm.abstraction(holder)),
{
    regions::lemma_new_abstraction(pm, holder);
}

/// Preservation of [`coupled_lifecycle_regions`] across a `MapRange` or `RemapRange` push.
proof fn lemma_coupled_lifecycle_after_map(
    lc_pre: GraphLifecycle,
    lc_post: GraphLifecycle,
    regions_pre: Seq<Region>,
    next_id_pre: u64,
    ids_pre: Map<RangeId, u64>,
    range: RangeId,
)
    requires
        coupled_lifecycle_regions(lc_pre, regions_pre, next_id_pre, ids_pre),
        range < u64::MAX,
        next_id_pre < u64::MAX,
        !lc_pre.ranges.dom_spec().contains(range) || !lc_pre.ranges.map_view()[range].mapped,
        lc_post.ranges.dom_spec() =~= lc_pre.ranges.dom_spec().insert(range),
        lc_post.ranges.map_view().contains_key(range),
        lc_post.ranges.map_view()[range].mapped,
        lc_post.ranges.map_view()[range].owned,
        forall|r: RangeId|
            r != range && lc_pre.ranges.dom_spec().contains(r) ==> (
                lc_post.ranges.dom_spec().contains(r)
                    && lc_post.ranges.map_view()[r] == lc_pre.ranges.map_view()[r]
            ),
    ensures
        ({
            let fresh = lifecycle_region_for(range, next_id_pre, lc_post.ranges.map_view()[range]);
            coupled_lifecycle_regions(
                lc_post,
                regions_pre.push(fresh),
                (next_id_pre + 1) as u64,
                ids_pre.insert(range, next_id_pre),
            )
        }),
{
    let fresh = lifecycle_region_for(range, next_id_pre, lc_post.ranges.map_view()[range]);
    let after = regions_pre.push(fresh);
    let next_id_post = (next_id_pre + 1) as u64;
    let ids_post = ids_pre.insert(range, next_id_pre);

    assert(well_formed(after, next_id_post)) by {
        assert forall|i: int| 0 <= i < after.len() implies after[i].start < after[i].end
            && after[i].id < next_id_post by {
            if i < regions_pre.len() {
                assert(after[i] == regions_pre[i]);
            }
        };
        assert forall|i: int, j: int|
            0 <= i < after.len() && 0 <= j < after.len() && i != j implies after[i].id
                != after[j].id && disjoint(after[i], after[j]) by {
            if i < regions_pre.len() && j < regions_pre.len() {
                assert(after[i] == regions_pre[i] && after[j] == regions_pre[j]);
            } else if i < regions_pre.len() {
                assert(j == regions_pre.len() && after[i] == regions_pre[i] && after[j] == fresh);
                assert(regions_pre[i].start != range);
                lemma_unit_intervals_disjoint(regions_pre[i], fresh);
            } else {
                assert(i == regions_pre.len() && after[j] == regions_pre[j] && after[i] == fresh);
                assert(regions_pre[j].start != range);
                lemma_unit_intervals_disjoint(regions_pre[j], fresh);
            }
        };
    };

    assert forall|r: RangeId|
        #![trigger lc_post.ranges.dom_spec().contains(r)]
        lc_post.ranges.dom_spec().contains(r) && lc_post.ranges.map_view()[r].mapped implies {
            &&& r < u64::MAX
            &&& ids_post.contains_key(r)
            &&& exists|i: int|
                0 <= i < after.len()
                    && after[i] == lifecycle_region_for(r, ids_post[r], lc_post.ranges.map_view()[r])
        } by {
        if r == range {
            assert(after[regions_pre.len() as int] == fresh);
        } else {
            assert(lc_pre.ranges.dom_spec().contains(r));
            assert(lc_pre.ranges.map_view()[r].mapped);
            let i = choose|i: int|
                0 <= i < regions_pre.len()
                    && regions_pre[i] == lifecycle_region_for(
                        r,
                        ids_pre[r],
                        lc_pre.ranges.map_view()[r],
                    );
            assert(after[i] == regions_pre[i]);
            assert(ids_post[r] == ids_pre[r]);
        }
    };

    assert forall|r: RangeId| #![trigger ids_post.contains_key(r)] ids_post.contains_key(r) implies (
        lc_post.ranges.dom_spec().contains(r) && lc_post.ranges.map_view()[r].mapped
    ) by {
        if r != range {
            assert(ids_pre.contains_key(r));
        }
    };

    assert forall|i: int| 0 <= i < after.len() implies {
        let region = #[trigger] after[i];
        let r = region.start;
        &&& r < u64::MAX
        &&& lc_post.ranges.dom_spec().contains(r)
        &&& lc_post.ranges.map_view()[r].mapped
        &&& ids_post.contains_key(r)
        &&& region == lifecycle_region_for(r, ids_post[r], lc_post.ranges.map_view()[r])
    } by {
        if i < regions_pre.len() {
            assert(after[i] == regions_pre[i]);
            let r = regions_pre[i].start;
            assert(r != range);
            assert(ids_post[r] == ids_pre[r]);
        } else {
            assert(after[i] == fresh);
        }
    };
}

/// Preservation of [`coupled_lifecycle_regions`] across a `GiveBackRange` in-place retire.
proof fn lemma_coupled_lifecycle_after_retire(
    lc_pre: GraphLifecycle,
    lc_post: GraphLifecycle,
    regions_pre: Seq<Region>,
    next_id: u64,
    ids: Map<RangeId, u64>,
    range: RangeId,
    idx: int,
)
    requires
        coupled_lifecycle_regions(lc_pre, regions_pre, next_id, ids),
        0 <= idx < regions_pre.len(),
        regions_pre[idx] == lifecycle_region_for(range, ids[range], lc_pre.ranges.map_view()[range]),
        lc_pre.ranges.dom_spec().contains(range),
        lc_pre.ranges.map_view()[range].mapped,
        lc_pre.ranges.map_view()[range].owned,
        lc_post.ranges.dom_spec() =~= lc_pre.ranges.dom_spec(),
        lc_post.ranges.map_view() =~= lc_pre.ranges.map_view().insert(
            range,
            RangeMapping {
                mapped: true,
                epoch: lc_pre.ranges.map_view()[range].epoch,
                owned: false,
            },
        ),
    ensures
        coupled_lifecycle_regions(
            lc_post,
            regions_pre.update(idx, Region { state: RegionState::Retiring, ..regions_pre[idx] }),
            next_id,
            ids,
        ),
{
    let updated = Region { state: RegionState::Retiring, ..regions_pre[idx] };
    let after = regions_pre.update(idx, updated);
    assert(well_formed(after, next_id)) by {
        assert forall|a: int| 0 <= a < after.len() implies after[a].start < after[a].end
            && after[a].id < next_id by {
            assert(after[a].id == regions_pre[a].id && after[a].start == regions_pre[a].start
                && after[a].end == regions_pre[a].end);
        };
        assert forall|a: int, b: int|
            0 <= a < after.len() && 0 <= b < after.len() && a != b implies after[a].id
                != after[b].id && disjoint(after[a], after[b]) by {
            assert(after[a].id == regions_pre[a].id && after[a].start == regions_pre[a].start
                && after[a].end == regions_pre[a].end);
            assert(after[b].id == regions_pre[b].id && after[b].start == regions_pre[b].start
                && after[b].end == regions_pre[b].end);
        };
    };

    assert forall|r: RangeId|
        #![trigger lc_post.ranges.dom_spec().contains(r)]
        lc_post.ranges.dom_spec().contains(r) && lc_post.ranges.map_view()[r].mapped implies {
            &&& r < u64::MAX
            &&& ids.contains_key(r)
            &&& exists|i: int|
                0 <= i < after.len()
                    && after[i] == lifecycle_region_for(r, ids[r], lc_post.ranges.map_view()[r])
        } by {
        if r == range {
            assert(after[idx] == updated);
            assert(updated == lifecycle_region_for(range, ids[range], lc_post.ranges.map_view()[range]));
        } else {
            let i = choose|i: int|
                0 <= i < regions_pre.len()
                    && regions_pre[i] == lifecycle_region_for(r, ids[r], lc_pre.ranges.map_view()[r]);
            assert(i != idx) by {
                if i == idx {
                    assert(regions_pre[i].start == range);
                }
            };
            assert(after[i] == regions_pre[i]);
        }
    };

    assert forall|i: int| 0 <= i < after.len() implies {
        let region = #[trigger] after[i];
        let r = region.start;
        &&& r < u64::MAX
        &&& lc_post.ranges.dom_spec().contains(r)
        &&& lc_post.ranges.map_view()[r].mapped
        &&& ids.contains_key(r)
        &&& region == lifecycle_region_for(r, ids[r], lc_post.ranges.map_view()[r])
    } by {
        if i == idx {
            assert(after[i] == updated);
        } else {
            assert(after[i] == regions_pre[i]);
            assert(regions_pre[i].start != range) by {
                if regions_pre[i].start == range {
                    assert(!disjoint(regions_pre[i], regions_pre[idx]));
                }
            };
        }
    };
}

/// Preservation of [`coupled_lifecycle_regions`] across a `ReleaseRange` drain-and-unmap removal.
proof fn lemma_coupled_lifecycle_after_unmap(
    lc_pre: GraphLifecycle,
    lc_post: GraphLifecycle,
    regions_pre: Seq<Region>,
    next_id: u64,
    ids_pre: Map<RangeId, u64>,
    range: RangeId,
    idx: int,
)
    requires
        coupled_lifecycle_regions(lc_pre, regions_pre, next_id, ids_pre),
        0 <= idx < regions_pre.len(),
        regions_pre[idx] == lifecycle_region_for(
            range,
            ids_pre[range],
            lc_pre.ranges.map_view()[range],
        ),
        lc_pre.ranges.dom_spec().contains(range),
        lc_pre.ranges.map_view()[range].mapped,
        !lc_pre.ranges.map_view()[range].owned,
        lc_post.ranges.dom_spec() =~= lc_pre.ranges.dom_spec(),
        lc_post.ranges.map_view() =~= lc_pre.ranges.map_view().insert(
            range,
            RangeMapping {
                mapped: false,
                epoch: lc_pre.ranges.map_view()[range].epoch,
                owned: false,
            },
        ),
    ensures
        coupled_lifecycle_regions(
            lc_post,
            regions_pre.remove(idx),
            next_id,
            ids_pre.remove(range),
        ),
{
    let after = regions_pre.remove(idx);
    let ids_post = ids_pre.remove(range);

    assert(well_formed(after, next_id)) by {
        assert forall|a: int| 0 <= a < after.len() implies after[a].start < after[a].end
            && after[a].id < next_id by {
            let a0 = if a < idx { a } else { a + 1 };
            assert(after[a] == regions_pre[a0]);
        };
        assert forall|a: int, b: int|
            0 <= a < after.len() && 0 <= b < after.len() && a != b implies after[a].id
                != after[b].id && disjoint(after[a], after[b]) by {
            let a0 = if a < idx { a } else { a + 1 };
            let b0 = if b < idx { b } else { b + 1 };
            assert(after[a] == regions_pre[a0] && after[b] == regions_pre[b0] && a0 != b0);
        };
    };

    assert forall|r: RangeId|
        #![trigger lc_post.ranges.dom_spec().contains(r)]
        lc_post.ranges.dom_spec().contains(r) && lc_post.ranges.map_view()[r].mapped implies {
            &&& r < u64::MAX
            &&& ids_post.contains_key(r)
            &&& exists|i: int|
                0 <= i < after.len()
                    && after[i] == lifecycle_region_for(r, ids_post[r], lc_post.ranges.map_view()[r])
        } by {
        assert(r != range);
        let i0 = choose|i: int|
            0 <= i < regions_pre.len()
                && regions_pre[i] == lifecycle_region_for(
                    r,
                    ids_pre[r],
                    lc_pre.ranges.map_view()[r],
                );
        assert(i0 != idx) by {
            if i0 == idx {
                assert(regions_pre[i0].start == range);
            }
        };
        let i = if i0 < idx { i0 } else { i0 - 1 };
        assert(0 <= i < after.len());
        assert(after[i] == regions_pre[i0]);
        assert(ids_post[r] == ids_pre[r]);
    };

    assert forall|r: RangeId| #![trigger ids_post.contains_key(r)] ids_post.contains_key(r) implies (
        lc_post.ranges.dom_spec().contains(r) && lc_post.ranges.map_view()[r].mapped
    ) by {
        assert(r != range);
        assert(ids_pre.contains_key(r));
    };

    assert forall|i: int| 0 <= i < after.len() implies {
        let region = #[trigger] after[i];
        let r = region.start;
        &&& r < u64::MAX
        &&& lc_post.ranges.dom_spec().contains(r)
        &&& lc_post.ranges.map_view()[r].mapped
        &&& ids_post.contains_key(r)
        &&& region == lifecycle_region_for(r, ids_post[r], lc_post.ranges.map_view()[r])
    } by {
        let i0 = if i < idx { i } else { i + 1 };
        assert(after[i] == regions_pre[i0]);
        assert(i0 != idx);
        let r = regions_pre[i0].start;
        assert(r != range) by {
            if r == range {
                assert(!disjoint(regions_pre[i0], regions_pre[idx]));
            }
        };
        assert(ids_post[r] == ids_pre[r]);
    };
}

/// **Constructive non-vacuity witness for [`GraphLifecycle`]:** every coupled step admits an
/// explicit well-formed post-state [`RegionView`] preserving [`coupled_lifecycle_regions`].
pub proof fn lemma_lifecycle_step_witness(
    lc_pre: GraphLifecycle,
    lc_post: GraphLifecycle,
    input: LifecycleInput,
    view_pre: RegionView,
    ids_pre: Map<RangeId, u64>,
) -> (view_post: RegionView)
    requires
        <GraphLifecycle as Machine>::spec_step(lc_pre, lc_post, input),
        coupled_lifecycle_regions(lc_pre, view_pre.regions, view_pre.next_id, ids_pre),
        lifecycle_step_has_capacity(lc_post, input, view_pre.next_id),
    ensures
        coupled_lifecycle_regions(
            lc_post,
            view_post.regions,
            view_post.next_id,
            lifecycle_next_ids(lc_post, input, ids_pre, view_pre.next_id),
        ),
{
    GraphLifecycle::lemma_spec_step_facts(lc_pre, lc_post, input);
    let out = lc_post.outputs.view().last();
    match input {
        LifecycleInput::MapRange { range } | LifecycleInput::RemapRange { range } => {
            if out == LifecycleOutput::Ok {
                let fresh = lifecycle_region_for(
                    range,
                    view_pre.next_id,
                    lc_post.ranges.map_view()[range],
                );
                lemma_coupled_lifecycle_after_map(
                    lc_pre,
                    lc_post,
                    view_pre.regions,
                    view_pre.next_id,
                    ids_pre,
                    range,
                );
                RegionView {
                    regions: view_pre.regions.push(fresh),
                    next_id: (view_pre.next_id + 1) as u64,
                }
            } else {
                assert(lc_post.ranges == lc_pre.ranges);
                view_pre
            }
        }
        LifecycleInput::GiveBackRange { range } => {
            if out == LifecycleOutput::Ok {
                let idx = choose|i: int|
                    0 <= i < view_pre.regions.len()
                        && view_pre.regions[i] == lifecycle_region_for(
                            range,
                            ids_pre[range],
                            lc_pre.ranges.map_view()[range],
                        );
                lemma_coupled_lifecycle_after_retire(
                    lc_pre,
                    lc_post,
                    view_pre.regions,
                    view_pre.next_id,
                    ids_pre,
                    range,
                    idx,
                );
                RegionView {
                    regions: view_pre.regions.update(
                        idx,
                        Region { state: RegionState::Retiring, ..view_pre.regions[idx] },
                    ),
                    next_id: view_pre.next_id,
                }
            } else {
                assert(lc_post.ranges == lc_pre.ranges);
                view_pre
            }
        }
        LifecycleInput::ReleaseRange { range } => {
            if out == LifecycleOutput::Ok {
                let idx = choose|i: int|
                    0 <= i < view_pre.regions.len()
                        && view_pre.regions[i] == lifecycle_region_for(
                            range,
                            ids_pre[range],
                            lc_pre.ranges.map_view()[range],
                        );
                lemma_coupled_lifecycle_after_unmap(
                    lc_pre,
                    lc_post,
                    view_pre.regions,
                    view_pre.next_id,
                    ids_pre,
                    range,
                    idx,
                );
                RegionView {
                    regions: view_pre.regions.remove(idx),
                    next_id: view_pre.next_id,
                }
            } else {
                assert(lc_post.ranges == lc_pre.ranges);
                view_pre
            }
        }
        _ => {
            assert(lc_post.ranges == lc_pre.ranges);
            view_pre
        }
    }
}

/// **Master step refinement for [`GraphLifecycle`]:** every step of `<GraphLifecycle as Machine>`
/// refines its corresponding [`PermissionMap`] transition (`Map`, `Retire`, `Drain`+`Unmap`, or
/// stutter) and a reachable sequence of steps in [`crate::ledger::model`], preserving
/// [`coupled_lifecycle_pm`] and permanently reclaiming the loan of every released range.
pub(crate) proof fn theorem_lifecycle_step_refines_regions_and_ledger(
    lc_pre: GraphLifecycle,
    lc_post: GraphLifecycle,
    input: LifecycleInput,
    pm_pre: PermissionMap,
    pm_post: PermissionMap,
    ids_pre: Map<RangeId, u64>,
    holder: Holder,
)
    requires
        <GraphLifecycle as Machine>::spec_step(lc_pre, lc_post, input),
        coupled_lifecycle_pm(lc_pre, pm_pre, ids_pre),
        lifecycle_step_has_capacity(lc_post, input, pm_pre.spec_next_id()),
        pm_executes(pm_pre, pm_post, lifecycle_region_transition(lc_post, input, ids_pre)),
    ensures
        coupled_lifecycle_pm(
            lc_post,
            pm_post,
            lifecycle_next_ids(lc_post, input, ids_pre, pm_pre.spec_next_id()),
        ),
        model::reachable(pm_pre.abstraction(holder), pm_post.abstraction(holder)),
        model::inv(pm_post.abstraction(holder)),
        match input {
            LifecycleInput::MapRange { range } | LifecycleInput::RemapRange { range } => {
                lc_post.outputs.view().last() == LifecycleOutput::Ok ==> (
                    pm_post.spec_outputs().last()
                        == (RegionOutput::Granted { region: pm_pre.spec_next_id() })
                )
            }
            LifecycleInput::GiveBackRange { range } => {
                lc_post.outputs.view().last() == LifecycleOutput::Ok ==> (
                    pm_post.spec_outputs().last()
                        == (RegionOutput::Granted { region: ids_pre[range] })
                        && pm_post.abstraction(holder) == pm_pre.abstraction(holder)
                )
            }
            LifecycleInput::ReleaseRange { range } => {
                lc_post.outputs.view().last() == LifecycleOutput::Ok ==> (
                    pm_post.spec_outputs().last()
                        == (RegionOutput::Granted { region: ids_pre[range] })
                        && forall|later: LedgerView| #[trigger]
                            model::reachable(pm_post.abstraction(holder), later)
                                ==> !later.loans.contains_key(ids_pre[range])
                )
            }
            _ => pm_post == pm_pre,
        },
{
    GraphLifecycle::lemma_spec_step_facts(lc_pre, lc_post, input);
    let out = lc_post.outputs.view().last();
    match input {
        LifecycleInput::MapRange { range } | LifecycleInput::RemapRange { range } => {
            if out == LifecycleOutput::Ok {
                assert forall|i: int| 0 <= i < pm_pre.spec_regions().len() implies {
                    let reg = #[trigger] pm_pre.spec_regions()[i];
                    reg.start < u64::MAX && reg.end == (reg.start + 1) as u64 && reg.start != range
                } by {
                    let reg = pm_pre.spec_regions()[i];
                    assert(reg.start != range);
                };
                lemma_unit_map_granted(pm_pre, pm_post, range, holder);
                lemma_coupled_lifecycle_after_map(
                    lc_pre,
                    lc_post,
                    pm_pre.spec_regions(),
                    pm_pre.spec_next_id(),
                    ids_pre,
                    range,
                );
            } else {
                assert(lc_post.ranges == lc_pre.ranges);
                assert(pm_post == pm_pre);
                model::lemma_reachable_refl(pm_pre.abstraction(holder));
                pm_post.lemma_abstraction_inv(holder);
            }
        }
        LifecycleInput::GiveBackRange { range } => {
            if out == LifecycleOutput::Ok {
                let id = ids_pre[range];
                let idx = choose|i: int|
                    0 <= i < pm_pre.spec_regions().len()
                        && pm_pre.spec_regions()[i] == lifecycle_region_for(
                            range,
                            id,
                            lc_pre.ranges.map_view()[range],
                        );
                lemma_retire_granted(pm_pre, pm_post, id, idx, holder);
                lemma_coupled_lifecycle_after_retire(
                    lc_pre,
                    lc_post,
                    pm_pre.spec_regions(),
                    pm_pre.spec_next_id(),
                    ids_pre,
                    range,
                    idx,
                );
            } else {
                assert(lc_post.ranges == lc_pre.ranges);
                assert(pm_post == pm_pre);
                model::lemma_reachable_refl(pm_pre.abstraction(holder));
                pm_post.lemma_abstraction_inv(holder);
            }
        }
        LifecycleInput::ReleaseRange { range } => {
            if out == LifecycleOutput::Ok {
                let id = ids_pre[range];
                let idx = choose|i: int|
                    0 <= i < pm_pre.spec_regions().len()
                        && pm_pre.spec_regions()[i] == lifecycle_region_for(
                            range,
                            id,
                            lc_pre.ranges.map_view()[range],
                        );
                let pm_mid = choose|mid: PermissionMap| {
                    &&& PermissionMap::spec_step(pm_pre, mid, RegionInput::Drain { region: id })
                    &&& mid.spec_outputs_wf()
                    &&& PermissionMap::spec_step(mid, pm_post, RegionInput::Unmap { region: id })
                    &&& pm_post.spec_outputs_wf()
                };
                lemma_drain_unmap_granted(pm_pre, pm_mid, pm_post, id, idx, holder);
                lemma_coupled_lifecycle_after_unmap(
                    lc_pre,
                    lc_post,
                    pm_pre.spec_regions(),
                    pm_pre.spec_next_id(),
                    ids_pre,
                    range,
                    idx,
                );
            } else {
                assert(lc_post.ranges == lc_pre.ranges);
                assert(pm_post == pm_pre);
                model::lemma_reachable_refl(pm_pre.abstraction(holder));
                pm_post.lemma_abstraction_inv(holder);
            }
        }
        _ => {
            assert(lc_post.ranges == lc_pre.ranges);
            assert(pm_post == pm_pre);
            model::lemma_reachable_refl(pm_pre.abstraction(holder));
            pm_post.lemma_abstraction_inv(holder);
        }
    }
}

/// **End-to-end graph-lease isolation theorem:** whenever range `r` is addressed by any live
/// graph, any unobserved dropped graph, or any queued stream replay in [`GraphLifecycle`]:
///
/// 1. `GraphLifecycle` refuses `ReleaseRange(r)` without changing any range state;
/// 2. the coupled [`PermissionMap`] holds `ids[r]` in a non-`Drained` state and refuses
///    `RegionInput::Unmap { region: ids[r] }` with [`RegionError::State`];
/// 3. the [`crate::ledger::model`] abstraction grants `Whole` access on `(ids[r], ids[r])`,
///    forbids `Free` (`!model::can_free`), and preserves resource `ids[r]` across every ledger step;
/// 4. under [`regions::abstracts`], the underlying [`DeviceModel`] range is never [`Mapping::Free`].
pub(crate) proof fn theorem_graph_lease_blocks_region_unmap(
    lc: GraphLifecycle,
    lc_post: GraphLifecycle,
    pm: PermissionMap,
    pm_post: PermissionMap,
    ids: Map<RangeId, u64>,
    holder: Holder,
    gid: GraphId,
    r: RangeId,
    device: DeviceModel,
    dev_range: spec_fn(u64) -> usize,
)
    requires
        lc.inv(),
        coupled_lifecycle_pm(lc, pm, ids),
        lc.graph_names.dom_spec().contains((gid, r)),
        // `gid` is live, or dropped-but-unobserved, or has a queued stream replay.
        (lc.graphs.dom_spec().contains(gid) && lc.graphs.map_view()[gid].state == GraphState::Live)
            || (lc.graphs.dom_spec().contains(gid)
                && lc.graphs.map_view()[gid].state == GraphState::Dropped
                && !lc.graphs.map_view()[gid].observed)
            || (exists|k: int|
                0 <= k < lc.stream_queue@.len()
                    && lc.stream_queue@[k].kind == StreamItemKind::Replay
                    && lc.stream_queue@[k].graph == gid),
    ensures
        lc.graph_leases.dom_spec().contains((gid, r)),
        lc.ranges.dom_spec().contains(r) && lc.ranges.map_view()[r].mapped,
        ids.contains_key(r),
        <GraphLifecycle as Machine>::spec_step(
            lc,
            lc_post,
            LifecycleInput::ReleaseRange { range: r },
        ) ==> (lc_post.outputs.view().last() != LifecycleOutput::Ok && lc_post.ranges == lc.ranges),
        model::allowed(pm.abstraction(holder), holder, ids[r], ids[r], LedgerAccess::Whole),
        !model::can_free(pm.abstraction(holder), ids[r]),
        forall|next_view: LedgerView, s: LedgerStep| #[trigger]
            model::step(pm.abstraction(holder), next_view, s)
                ==> next_view.resources.contains_key(ids[r]),
        PermissionMap::spec_step(pm, pm_post, RegionInput::Unmap { region: ids[r] })
            ==> PermissionMap::spec_refused(pm, pm_post, RegionError::State),
        regions::abstracts(pm, device, dev_range) ==> {
            let x = dev_range(ids[r]);
            x < device.spec_ranges().len() && device.spec_ranges()[x as int].mapping != Mapping::Free
        },
{
    lc.lemma_inv_facts();
    assert(lc.graph_leases.dom_spec().contains((gid, r)));
    assert(lc.ranges.dom_spec().contains(r) && lc.ranges.map_view()[r].mapped);
    assert(ids.contains_key(r));
    let id = ids[r];
    let idx = choose|i: int|
        0 <= i < pm.spec_regions().len()
            && pm.spec_regions()[i] == lifecycle_region_for(r, id, lc.ranges.map_view()[r]);
    assert(pm.spec_regions()[idx].id == id);
    assert(pm.spec_regions()[idx].state != RegionState::Drained);
    assert(pm.spec_regions()[idx].access == RegionAccess::ReadWrite);

    if <GraphLifecycle as Machine>::spec_step(
        lc,
        lc_post,
        LifecycleInput::ReleaseRange { range: r },
    ) {
        GraphLifecycle::lemma_spec_step_facts(
            lc,
            lc_post,
            LifecycleInput::ReleaseRange { range: r },
        );
        assert(lc_post.outputs.view().last() != LifecycleOutput::Ok);
        assert(lc_post.ranges == lc.ranges);
    }

    regions::theorem_regions_no_unmap_before_drain(pm, pm_post, holder, id, idx);

    if regions::abstracts(pm, device, dev_range) {
        let _ = pm.spec_regions()[idx];
    }
}

/// **Retarget inheritance preserves region & ledger protection:** after `retarget_graph(src_gid)`
/// creates live `dst_gid`, every range `r` addressed by `src_gid` is leased by `dst_gid` and
/// therefore continues to block `ReleaseRange(r)`, `PermissionMap::Unmap`, and `ledger::Free`
/// independently of `src_gid`'s subsequent drop or lease return.
pub(crate) proof fn theorem_retarget_inherits_region_protection(
    lc_pre: GraphLifecycle,
    lc_post: GraphLifecycle,
    lc_after_release: GraphLifecycle,
    pm: PermissionMap,
    pm_post: PermissionMap,
    ids: Map<RangeId, u64>,
    holder: Holder,
    src_gid: GraphId,
    dst_gid: GraphId,
    r: RangeId,
    device: DeviceModel,
    dev_range: spec_fn(u64) -> usize,
)
    requires
        lc_post.inv(),
        coupled_lifecycle_pm(lc_post, pm, ids),
        lc_pre.graph_names.dom_spec().contains((src_gid, r)),
        // Postconditions delivered directly by `GraphLifecycle::retarget_graph(src_gid) -> Ok(dst_gid)`.
        lc_post.graphs.dom_spec().contains(dst_gid),
        lc_post.graphs.map_view()[dst_gid].state == GraphState::Live,
        forall|rr: RangeId|
            lc_pre.graph_names.dom_spec().contains((src_gid, rr)) ==> (
                lc_post.graph_names.dom_spec().contains((dst_gid, rr))
                    && lc_post.graph_leases.dom_spec().contains((dst_gid, rr))
            ),
    ensures
        lc_post.graph_leases.dom_spec().contains((dst_gid, r)),
        ids.contains_key(r),
        <GraphLifecycle as Machine>::spec_step(
            lc_post,
            lc_after_release,
            LifecycleInput::ReleaseRange { range: r },
        ) ==> (lc_after_release.outputs.view().last() != LifecycleOutput::Ok
            && lc_after_release.ranges == lc_post.ranges),
        model::allowed(pm.abstraction(holder), holder, ids[r], ids[r], LedgerAccess::Whole),
        !model::can_free(pm.abstraction(holder), ids[r]),
        PermissionMap::spec_step(pm, pm_post, RegionInput::Unmap { region: ids[r] })
            ==> PermissionMap::spec_refused(pm, pm_post, RegionError::State),
        regions::abstracts(pm, device, dev_range) ==> {
            let x = dev_range(ids[r]);
            x < device.spec_ranges().len() && device.spec_ranges()[x as int].mapping != Mapping::Free
        },
{
    theorem_graph_lease_blocks_region_unmap(
        lc_post,
        lc_after_release,
        pm,
        pm_post,
        ids,
        holder,
        dst_gid,
        r,
        device,
        dev_range,
    );
}

/// **Released-range reclamation & fresh remap ID:** after `ReleaseRange(r)` drains and unmaps
/// `ids_pre[r]`, that loan ID is dead forever, and any subsequent `RemapRange(r)` allocates a
/// strictly distinct new region/loan identifier (`new_id != old_id`).
pub(crate) proof fn theorem_released_range_reclaimed_and_remapped_fresh(
    lc_pre: GraphLifecycle,
    lc_released: GraphLifecycle,
    lc_remapped: GraphLifecycle,
    pm_pre: PermissionMap,
    pm_released: PermissionMap,
    pm_remapped: PermissionMap,
    ids_pre: Map<RangeId, u64>,
    holder: Holder,
    range: RangeId,
)
    requires
        <GraphLifecycle as Machine>::spec_step(
            lc_pre,
            lc_released,
            LifecycleInput::ReleaseRange { range },
        ),
        lc_released.outputs.view().last() == LifecycleOutput::Ok,
        coupled_lifecycle_pm(lc_pre, pm_pre, ids_pre),
        pm_executes(
            pm_pre,
            pm_released,
            lifecycle_region_transition(
                lc_released,
                LifecycleInput::ReleaseRange { range },
                ids_pre,
            ),
        ),
        <GraphLifecycle as Machine>::spec_step(
            lc_released,
            lc_remapped,
            LifecycleInput::RemapRange { range },
        ),
        lc_remapped.outputs.view().last() == LifecycleOutput::Ok,
        range < u64::MAX,
        pm_released.spec_next_id() < u64::MAX,
        pm_executes(
            pm_released,
            pm_remapped,
            lifecycle_region_transition(
                lc_remapped,
                LifecycleInput::RemapRange { range },
                ids_pre.remove(range),
            ),
        ),
    ensures
        ids_pre.contains_key(range),
        forall|later: LedgerView| #[trigger]
            model::reachable(pm_released.abstraction(holder), later)
                ==> !later.loans.contains_key(ids_pre[range]),
        !pm_remapped.abstraction(holder).loans.contains_key(ids_pre[range]),
        pm_released.spec_next_id() != ids_pre[range],
        coupled_lifecycle_pm(
            lc_remapped,
            pm_remapped,
            ids_pre.remove(range).insert(range, pm_released.spec_next_id()),
        ),
{
    let old_id = ids_pre[range];
    GraphLifecycle::lemma_spec_step_facts(
        lc_pre,
        lc_released,
        LifecycleInput::ReleaseRange { range },
    );
    let idx = choose|i: int|
        0 <= i < pm_pre.spec_regions().len()
            && pm_pre.spec_regions()[i] == lifecycle_region_for(
                range,
                old_id,
                lc_pre.ranges.map_view()[range],
            );
    assert(old_id < pm_pre.spec_next_id());
    theorem_lifecycle_step_refines_regions_and_ledger(
        lc_pre,
        lc_released,
        LifecycleInput::ReleaseRange { range },
        pm_pre,
        pm_released,
        ids_pre,
        holder,
    );
    let ids_mid = ids_pre.remove(range);
    theorem_lifecycle_step_refines_regions_and_ledger(
        lc_released,
        lc_remapped,
        LifecycleInput::RemapRange { range },
        pm_released,
        pm_remapped,
        ids_mid,
        holder,
    );
    assert(pm_released.spec_next_id() == pm_pre.spec_next_id()) by {
        let pm_mid = choose|mid: PermissionMap| {
            &&& PermissionMap::spec_step(pm_pre, mid, RegionInput::Drain { region: old_id })
            &&& mid.spec_outputs_wf()
            &&& PermissionMap::spec_step(mid, pm_released, RegionInput::Unmap { region: old_id })
            &&& pm_released.spec_outputs_wf()
        };
        lemma_drain_unmap_granted(pm_pre, pm_mid, pm_released, old_id, idx, holder);
    };
    assert(old_id < pm_released.spec_next_id());
}

// ---------------------------------------------------------------------------
// Part 2: `CaptureCoordinator` -> `PermissionMap` -> `crate::ledger::model`
// ---------------------------------------------------------------------------

/// [`RegionState`] corresponding to a tracked, undrained generation `g` in [`CaptureCoordinator`].
pub open spec fn capture_gen_state(cc: CaptureCoordinator, g: Generation) -> RegionState {
    if cc.spec_is_retired(g) {
        RegionState::Retiring
    } else {
        RegionState::Mapped
    }
}

/// Authoritative [`Region`] record representing tracked generation `g` under region identifier `id`.
pub open spec fn capture_region_for(cc: CaptureCoordinator, g: Generation, id: u64) -> Region {
    Region {
        id,
        start: g,
        end: (g + 1) as u64,
        access: RegionAccess::ReadWrite,
        state: capture_gen_state(cc, g),
    }
}

/// Coupling invariant between [`CaptureCoordinator`], its set `gens` of registered weight
/// generations, and a region-table projection `(regions, next_id)` via `ids`.
pub open spec fn coupled_capture_regions(
    cc: CaptureCoordinator,
    gens: Set<Generation>,
    regions: Seq<Region>,
    next_id: u64,
    ids: Map<Generation, u64>,
) -> bool {
    &&& well_formed(regions, next_id)
    &&& forall|g: Generation|
        #![trigger gens.contains(g)]
        gens.contains(g) && !cc.spec_is_drained(g) ==> {
            &&& g < u64::MAX
            &&& ids.contains_key(g)
            &&& exists|i: int|
                0 <= i < regions.len() && regions[i] == capture_region_for(cc, g, ids[g])
        }
    &&& forall|g: Generation|
        #![trigger ids.contains_key(g)]
        ids.contains_key(g) ==> (gens.contains(g) && !cc.spec_is_drained(g))
    &&& forall|i: int|
        0 <= i < regions.len() ==> {
            let region = #[trigger] regions[i];
            let g = region.start;
            &&& g < u64::MAX
            &&& gens.contains(g)
            &&& !cc.spec_is_drained(g)
            &&& ids.contains_key(g)
            &&& region == capture_region_for(cc, g, ids[g])
        }
}

/// Coupling invariant between [`CaptureCoordinator`] and the runtime [`PermissionMap`].
pub open spec fn coupled_capture_pm(
    cc: CaptureCoordinator,
    gens: Set<Generation>,
    pm: PermissionMap,
    ids: Map<Generation, u64>,
) -> bool {
    &&& pm.inv()
    &&& coupled_capture_regions(cc, gens, pm.spec_regions(), pm.spec_next_id(), ids)
}

/// Generation drained by one [`CaptureCoordinator`] machine step, if any.
pub open spec fn capture_drained_gen(
    input: CaptureInput,
    out: CaptureOutput,
) -> Option<Generation> {
    match input {
        CaptureInput::DispatchNext => match out {
            CaptureOutput::Action(CaptureAction::CompleteDrain { generation }) => Some(generation),
            _ => None,
        },
        CaptureInput::CompleteDrainFor { generation } => match out {
            CaptureOutput::Ack => Some(generation),
            _ => None,
        },
        CaptureInput::CompleteNextDrain => match out {
            CaptureOutput::Drained(g) => g,
            _ => None,
        },
        _ => None,
    }
}

/// Deterministic [`PermissionMap`] transition matching one [`CaptureCoordinator`] machine step.
pub open(in crate::graph_lease) spec fn capture_region_transition(
    cc_pre: CaptureCoordinator,
    cc_post: CaptureCoordinator,
    gens: Set<Generation>,
    input: CaptureInput,
    ids: Map<Generation, u64>,
) -> RegionTransition {
    match input {
        CaptureInput::CancelAndDrain { generation } => {
            if gens.contains(generation) && !cc_pre.spec_is_retired(generation) {
                RegionTransition::One(RegionInput::Retire { region: ids[generation] })
            } else {
                RegionTransition::Stutter
            }
        }
        _ => match capture_drained_gen(input, cc_post.outputs.view().last()) {
            Some(generation) => {
                if gens.contains(generation) && !cc_pre.spec_is_drained(generation) {
                    RegionTransition::DrainUnmap(ids[generation])
                } else {
                    RegionTransition::Stutter
                }
            }
            None => RegionTransition::Stutter,
        },
    }
}

/// Deterministic post-step generation-to-region-ID map for one [`CaptureCoordinator`] machine step.
pub open(in crate::graph_lease) spec fn capture_next_ids(
    cc_pre: CaptureCoordinator,
    cc_post: CaptureCoordinator,
    gens: Set<Generation>,
    input: CaptureInput,
    ids: Map<Generation, u64>,
) -> Map<Generation, u64> {
    match capture_drained_gen(input, cc_post.outputs.view().last()) {
        Some(generation) => {
            if gens.contains(generation) && !cc_pre.spec_is_drained(generation) {
                ids.remove(generation)
            } else {
                ids
            }
        }
        None => ids,
    }
}

/// Initial state refinement for [`CaptureCoordinator`].
pub proof fn theorem_capture_init_refines(
    cc: CaptureCoordinator,
    pm: PermissionMap,
    holder: Holder,
)
    requires
        cc.inv(),
        pm.inv(),
        pm.spec_regions().len() == 0,
        pm.spec_next_id() == 0,
    ensures
        coupled_capture_pm(cc, Set::empty(), pm, Map::empty()),
        pm.abstraction(holder) == model::initial(
            Map::empty().insert(REGIONS, Quota { limit: u64::MAX, drawn: 0 }),
        ),
        model::inv(pm.abstraction(holder)),
{
    regions::lemma_new_abstraction(pm, holder);
}

/// Registering a fresh, non-retired generation `g` into `gens` refines `PermissionMap::Map`
/// (`Draw` + `Lend`) and preserves [`coupled_capture_pm`].
pub proof fn theorem_capture_track_generation_refines(
    cc: CaptureCoordinator,
    gens: Set<Generation>,
    pm_pre: PermissionMap,
    pm_post: PermissionMap,
    ids_pre: Map<Generation, u64>,
    g: Generation,
    holder: Holder,
)
    requires
        cc.inv(),
        coupled_capture_pm(cc, gens, pm_pre, ids_pre),
        !gens.contains(g),
        !cc.spec_is_retired(g),
        !cc.spec_is_drained(g),
        g < u64::MAX,
        pm_pre.spec_next_id() < u64::MAX,
        pm_executes(
            pm_pre,
            pm_post,
            RegionTransition::One(RegionInput::Map {
                start: g,
                bytes: 1,
                access: RegionAccess::ReadWrite,
            }),
        ),
    ensures
        coupled_capture_pm(
            cc,
            gens.insert(g),
            pm_post,
            ids_pre.insert(g, pm_pre.spec_next_id()),
        ),
        pm_post.spec_outputs().last()
            == (RegionOutput::Granted { region: pm_pre.spec_next_id() }),
        model::reachable(pm_pre.abstraction(holder), pm_post.abstraction(holder)),
        model::inv(pm_post.abstraction(holder)),
{
    assert forall|i: int| 0 <= i < pm_pre.spec_regions().len() implies {
        let reg = #[trigger] pm_pre.spec_regions()[i];
        reg.start < u64::MAX && reg.end == (reg.start + 1) as u64 && reg.start != g
    } by {
        let reg = pm_pre.spec_regions()[i];
        assert(gens.contains(reg.start));
        assert(reg.start != g);
    };
    lemma_unit_map_granted(pm_pre, pm_post, g, holder);
    let fresh = capture_region_for(cc, g, pm_pre.spec_next_id());
    let after = pm_post.spec_regions();
    let gens_post = gens.insert(g);
    let ids_post = ids_pre.insert(g, pm_pre.spec_next_id());
    assert(after == pm_pre.spec_regions().push(fresh));

    assert forall|x: Generation|
        #![trigger gens_post.contains(x)]
        gens_post.contains(x) && !cc.spec_is_drained(x) implies {
            &&& x < u64::MAX
            &&& ids_post.contains_key(x)
            &&& exists|i: int|
                0 <= i < after.len() && after[i] == capture_region_for(cc, x, ids_post[x])
        } by {
        if x == g {
            assert(after[pm_pre.spec_regions().len() as int] == fresh);
        } else {
            let i = choose|i: int|
                0 <= i < pm_pre.spec_regions().len()
                    && pm_pre.spec_regions()[i] == capture_region_for(cc, x, ids_pre[x]);
            assert(after[i] == pm_pre.spec_regions()[i]);
            assert(ids_post[x] == ids_pre[x]);
        }
    };

    assert forall|x: Generation| #![trigger ids_post.contains_key(x)] ids_post.contains_key(x) implies (
        gens_post.contains(x) && !cc.spec_is_drained(x)
    ) by {
        if x != g {
            assert(ids_pre.contains_key(x));
        }
    };

    assert forall|i: int| 0 <= i < after.len() implies {
        let region = #[trigger] after[i];
        let x = region.start;
        &&& x < u64::MAX
        &&& gens_post.contains(x)
        &&& !cc.spec_is_drained(x)
        &&& ids_post.contains_key(x)
        &&& region == capture_region_for(cc, x, ids_post[x])
    } by {
        if i < pm_pre.spec_regions().len() {
            assert(after[i] == pm_pre.spec_regions()[i]);
            let x = pm_pre.spec_regions()[i].start;
            assert(x != g);
            assert(ids_post[x] == ids_pre[x]);
        } else {
            assert(after[i] == fresh);
        }
    };
}

/// Preservation of [`coupled_capture_regions`] when `g` transitions from non-retired to retired.
proof fn lemma_coupled_capture_after_retire(
    cc_pre: CaptureCoordinator,
    cc_post: CaptureCoordinator,
    gens: Set<Generation>,
    regions_pre: Seq<Region>,
    next_id: u64,
    ids: Map<Generation, u64>,
    g: Generation,
    idx: int,
)
    requires
        coupled_capture_regions(cc_pre, gens, regions_pre, next_id, ids),
        gens.contains(g),
        !cc_pre.spec_is_retired(g),
        !cc_pre.spec_is_drained(g),
        cc_post.spec_is_retired(g),
        forall|g2: Generation| g2 != g ==> (cc_post.spec_is_retired(g2) <==> cc_pre.spec_is_retired(g2)),
        forall|g2: Generation| cc_post.spec_is_drained(g2) <==> cc_pre.spec_is_drained(g2),
        0 <= idx < regions_pre.len(),
        regions_pre[idx] == capture_region_for(cc_pre, g, ids[g]),
    ensures
        coupled_capture_regions(
            cc_post,
            gens,
            regions_pre.update(idx, Region { state: RegionState::Retiring, ..regions_pre[idx] }),
            next_id,
            ids,
        ),
{
    let updated = Region { state: RegionState::Retiring, ..regions_pre[idx] };
    let after = regions_pre.update(idx, updated);
    assert(well_formed(after, next_id)) by {
        assert forall|a: int| 0 <= a < after.len() implies after[a].start < after[a].end
            && after[a].id < next_id by {
            assert(after[a].id == regions_pre[a].id && after[a].start == regions_pre[a].start
                && after[a].end == regions_pre[a].end);
        };
        assert forall|a: int, b: int|
            0 <= a < after.len() && 0 <= b < after.len() && a != b implies after[a].id
                != after[b].id && disjoint(after[a], after[b]) by {
            assert(after[a].id == regions_pre[a].id && after[a].start == regions_pre[a].start
                && after[a].end == regions_pre[a].end);
            assert(after[b].id == regions_pre[b].id && after[b].start == regions_pre[b].start
                && after[b].end == regions_pre[b].end);
        };
    };

    assert forall|x: Generation|
        #![trigger gens.contains(x)]
        gens.contains(x) && !cc_post.spec_is_drained(x) implies {
            &&& x < u64::MAX
            &&& ids.contains_key(x)
            &&& exists|i: int|
                0 <= i < after.len() && after[i] == capture_region_for(cc_post, x, ids[x])
        } by {
        if x == g {
            assert(after[idx] == updated);
            assert(updated == capture_region_for(cc_post, g, ids[g]));
        } else {
            let i = choose|i: int|
                0 <= i < regions_pre.len()
                    && regions_pre[i] == capture_region_for(cc_pre, x, ids[x]);
            assert(i != idx) by {
                if i == idx {
                    assert(regions_pre[i].start == g);
                }
            };
            assert(after[i] == regions_pre[i]);
        }
    };

    assert forall|i: int| 0 <= i < after.len() implies {
        let region = #[trigger] after[i];
        let x = region.start;
        &&& x < u64::MAX
        &&& gens.contains(x)
        &&& !cc_post.spec_is_drained(x)
        &&& ids.contains_key(x)
        &&& region == capture_region_for(cc_post, x, ids[x])
    } by {
        if i == idx {
            assert(after[i] == updated);
        } else {
            assert(after[i] == regions_pre[i]);
            assert(regions_pre[i].start != g) by {
                if regions_pre[i].start == g {
                    assert(!disjoint(regions_pre[i], regions_pre[idx]));
                }
            };
        }
    };
}

/// Preservation of [`coupled_capture_regions`] when retired generation `g` completes drain and
/// unmaps from the region table.
proof fn lemma_coupled_capture_after_unmap(
    cc_pre: CaptureCoordinator,
    cc_post: CaptureCoordinator,
    gens: Set<Generation>,
    regions_pre: Seq<Region>,
    next_id: u64,
    ids_pre: Map<Generation, u64>,
    g: Generation,
    idx: int,
)
    requires
        coupled_capture_regions(cc_pre, gens, regions_pre, next_id, ids_pre),
        gens.contains(g),
        cc_pre.spec_is_retired(g),
        !cc_pre.spec_is_drained(g),
        cc_post.spec_is_drained(g),
        forall|g2: Generation| cc_post.spec_is_retired(g2) <==> cc_pre.spec_is_retired(g2),
        forall|g2: Generation| g2 != g ==> (cc_post.spec_is_drained(g2) <==> cc_pre.spec_is_drained(g2)),
        0 <= idx < regions_pre.len(),
        regions_pre[idx] == capture_region_for(cc_pre, g, ids_pre[g]),
    ensures
        coupled_capture_regions(
            cc_post,
            gens,
            regions_pre.remove(idx),
            next_id,
            ids_pre.remove(g),
        ),
{
    let after = regions_pre.remove(idx);
    let ids_post = ids_pre.remove(g);
    assert(well_formed(after, next_id)) by {
        assert forall|a: int| 0 <= a < after.len() implies after[a].start < after[a].end
            && after[a].id < next_id by {
            let a0 = if a < idx { a } else { a + 1 };
            assert(after[a] == regions_pre[a0]);
        };
        assert forall|a: int, b: int|
            0 <= a < after.len() && 0 <= b < after.len() && a != b implies after[a].id
                != after[b].id && disjoint(after[a], after[b]) by {
            let a0 = if a < idx { a } else { a + 1 };
            let b0 = if b < idx { b } else { b + 1 };
            assert(after[a] == regions_pre[a0] && after[b] == regions_pre[b0] && a0 != b0);
        };
    };

    assert forall|x: Generation|
        #![trigger gens.contains(x)]
        gens.contains(x) && !cc_post.spec_is_drained(x) implies {
            &&& x < u64::MAX
            &&& ids_post.contains_key(x)
            &&& exists|i: int|
                0 <= i < after.len() && after[i] == capture_region_for(cc_post, x, ids_post[x])
        } by {
        assert(x != g);
        let i0 = choose|i: int|
            0 <= i < regions_pre.len()
                && regions_pre[i] == capture_region_for(cc_pre, x, ids_pre[x]);
        assert(i0 != idx) by {
            if i0 == idx {
                assert(regions_pre[i0].start == g);
            }
        };
        let i = if i0 < idx { i0 } else { i0 - 1 };
        assert(0 <= i < after.len());
        assert(after[i] == regions_pre[i0]);
        assert(ids_post[x] == ids_pre[x]);
    };

    assert forall|x: Generation| #![trigger ids_post.contains_key(x)] ids_post.contains_key(x) implies (
        gens.contains(x) && !cc_post.spec_is_drained(x)
    ) by {
        assert(x != g);
        assert(ids_pre.contains_key(x));
    };

    assert forall|i: int| 0 <= i < after.len() implies {
        let region = #[trigger] after[i];
        let x = region.start;
        &&& x < u64::MAX
        &&& gens.contains(x)
        &&& !cc_post.spec_is_drained(x)
        &&& ids_post.contains_key(x)
        &&& region == capture_region_for(cc_post, x, ids_post[x])
    } by {
        let i0 = if i < idx { i } else { i + 1 };
        assert(after[i] == regions_pre[i0]);
        assert(i0 != idx);
        let x = regions_pre[i0].start;
        assert(x != g) by {
            if x == g {
                assert(!disjoint(regions_pre[i0], regions_pre[idx]));
            }
        };
        assert(ids_post[x] == ids_pre[x]);
    };
}

/// Preservation of [`coupled_capture_regions`] when `spec_is_retired` and `spec_is_drained` are
/// unchanged on every tracked generation (stutter step).
proof fn lemma_coupled_capture_stutter(
    cc_pre: CaptureCoordinator,
    cc_post: CaptureCoordinator,
    gens: Set<Generation>,
    regions: Seq<Region>,
    next_id: u64,
    ids: Map<Generation, u64>,
)
    requires
        coupled_capture_regions(cc_pre, gens, regions, next_id, ids),
        forall|g: Generation| gens.contains(g) ==> (cc_post.spec_is_retired(g) <==> cc_pre.spec_is_retired(g)),
        forall|g: Generation| gens.contains(g) ==> (cc_post.spec_is_drained(g) <==> cc_pre.spec_is_drained(g)),
    ensures
        coupled_capture_regions(cc_post, gens, regions, next_id, ids),
{
    assert forall|g: Generation|
        #![trigger gens.contains(g)]
        gens.contains(g) && !cc_post.spec_is_drained(g) implies {
            &&& g < u64::MAX
            &&& ids.contains_key(g)
            &&& exists|i: int|
                0 <= i < regions.len() && regions[i] == capture_region_for(cc_post, g, ids[g])
        } by {
        let i = choose|i: int|
            0 <= i < regions.len() && regions[i] == capture_region_for(cc_pre, g, ids[g]);
        assert(regions[i] == capture_region_for(cc_post, g, ids[g]));
    };
    assert forall|i: int| 0 <= i < regions.len() implies {
        let region = #[trigger] regions[i];
        let g = region.start;
        &&& g < u64::MAX
        &&& gens.contains(g)
        &&& !cc_post.spec_is_drained(g)
        &&& ids.contains_key(g)
        &&& region == capture_region_for(cc_post, g, ids[g])
    } by {
        let g = regions[i].start;
        assert(capture_gen_state(cc_post, g) == capture_gen_state(cc_pre, g));
    };
}

/// **Constructive non-vacuity witness for [`CaptureCoordinator`]:** every coupled step admits an
/// explicit well-formed post-state [`RegionView`] preserving [`coupled_capture_regions`].
pub proof fn lemma_capture_step_witness(
    cc_pre: CaptureCoordinator,
    cc_post: CaptureCoordinator,
    gens: Set<Generation>,
    input: CaptureInput,
    view_pre: RegionView,
    ids_pre: Map<Generation, u64>,
) -> (view_post: RegionView)
    requires
        <CaptureCoordinator as Machine>::spec_step(cc_pre, cc_post, input),
        coupled_capture_regions(cc_pre, gens, view_pre.regions, view_pre.next_id, ids_pre),
    ensures
        coupled_capture_regions(
            cc_post,
            gens,
            view_post.regions,
            view_post.next_id,
            capture_next_ids(cc_pre, cc_post, gens, input, ids_pre),
        ),
{
    CaptureCoordinator::lemma_spec_step_facts(cc_pre, cc_post, input);
    cc_pre.lemma_inv_facts();
    match input {
        CaptureInput::CancelAndDrain { generation } => {
            if gens.contains(generation) && !cc_pre.spec_is_retired(generation) {
                assert(!cc_pre.spec_is_drained(generation));
                let idx = choose|i: int|
                    0 <= i < view_pre.regions.len()
                        && view_pre.regions[i]
                            == capture_region_for(cc_pre, generation, ids_pre[generation]);
                lemma_coupled_capture_after_retire(
                    cc_pre,
                    cc_post,
                    gens,
                    view_pre.regions,
                    view_pre.next_id,
                    ids_pre,
                    generation,
                    idx,
                );
                RegionView {
                    regions: view_pre.regions.update(
                        idx,
                        Region { state: RegionState::Retiring, ..view_pre.regions[idx] },
                    ),
                    next_id: view_pre.next_id,
                }
            } else {
                lemma_coupled_capture_stutter(
                    cc_pre,
                    cc_post,
                    gens,
                    view_pre.regions,
                    view_pre.next_id,
                    ids_pre,
                );
                view_pre
            }
        }
        _ => match capture_drained_gen(input, cc_post.outputs.view().last()) {
            Some(generation) => {
                if gens.contains(generation) && !cc_pre.spec_is_drained(generation) {
                    let idx = choose|i: int|
                        0 <= i < view_pre.regions.len()
                            && view_pre.regions[i]
                                == capture_region_for(cc_pre, generation, ids_pre[generation]);
                    lemma_coupled_capture_after_unmap(
                        cc_pre,
                        cc_post,
                        gens,
                        view_pre.regions,
                        view_pre.next_id,
                        ids_pre,
                        generation,
                        idx,
                    );
                    RegionView {
                        regions: view_pre.regions.remove(idx),
                        next_id: view_pre.next_id,
                    }
                } else {
                    lemma_coupled_capture_stutter(
                        cc_pre,
                        cc_post,
                        gens,
                        view_pre.regions,
                        view_pre.next_id,
                        ids_pre,
                    );
                    view_pre
                }
            }
            None => {
                lemma_coupled_capture_stutter(
                    cc_pre,
                    cc_post,
                    gens,
                    view_pre.regions,
                    view_pre.next_id,
                    ids_pre,
                );
                view_pre
            }
        },
    }
}

/// **Master step refinement for [`CaptureCoordinator`]:** every step of
/// `<CaptureCoordinator as Machine>` refines its corresponding [`PermissionMap`] transition
/// (`Retire`, `Drain`+`Unmap`, or stutter) and a reachable sequence of [`crate::ledger::model`]
/// steps, permanently reclaiming the loan of every drained generation.
pub(crate) proof fn theorem_capture_step_refines_regions_and_ledger(
    cc_pre: CaptureCoordinator,
    cc_post: CaptureCoordinator,
    gens: Set<Generation>,
    input: CaptureInput,
    pm_pre: PermissionMap,
    pm_post: PermissionMap,
    ids_pre: Map<Generation, u64>,
    holder: Holder,
)
    requires
        <CaptureCoordinator as Machine>::spec_step(cc_pre, cc_post, input),
        coupled_capture_pm(cc_pre, gens, pm_pre, ids_pre),
        pm_executes(
            pm_pre,
            pm_post,
            capture_region_transition(cc_pre, cc_post, gens, input, ids_pre),
        ),
    ensures
        coupled_capture_pm(
            cc_post,
            gens,
            pm_post,
            capture_next_ids(cc_pre, cc_post, gens, input, ids_pre),
        ),
        model::reachable(pm_pre.abstraction(holder), pm_post.abstraction(holder)),
        model::inv(pm_post.abstraction(holder)),
        match input {
            CaptureInput::CancelAndDrain { generation } => {
                (gens.contains(generation) && !cc_pre.spec_is_retired(generation)) ==> (
                    pm_post.spec_outputs().last()
                        == (RegionOutput::Granted { region: ids_pre[generation] })
                        && pm_post.abstraction(holder) == pm_pre.abstraction(holder)
                )
            }
            _ => match capture_drained_gen(input, cc_post.outputs.view().last()) {
                Some(generation) => {
                    (gens.contains(generation) && !cc_pre.spec_is_drained(generation)) ==> (
                        pm_post.spec_outputs().last()
                            == (RegionOutput::Granted { region: ids_pre[generation] })
                            && forall|later: LedgerView| #[trigger]
                                model::reachable(pm_post.abstraction(holder), later)
                                    ==> !later.loans.contains_key(ids_pre[generation])
                    )
                }
                None => pm_post == pm_pre,
            },
        },
{
    CaptureCoordinator::lemma_spec_step_facts(cc_pre, cc_post, input);
    cc_pre.lemma_inv_facts();
    match input {
        CaptureInput::CancelAndDrain { generation } => {
            if gens.contains(generation) && !cc_pre.spec_is_retired(generation) {
                assert(!cc_pre.spec_is_drained(generation));
                let id = ids_pre[generation];
                let idx = choose|i: int|
                    0 <= i < pm_pre.spec_regions().len()
                        && pm_pre.spec_regions()[i] == capture_region_for(cc_pre, generation, id);
                lemma_retire_granted(pm_pre, pm_post, id, idx, holder);
                lemma_coupled_capture_after_retire(
                    cc_pre,
                    cc_post,
                    gens,
                    pm_pre.spec_regions(),
                    pm_pre.spec_next_id(),
                    ids_pre,
                    generation,
                    idx,
                );
            } else {
                assert(pm_post == pm_pre);
                lemma_coupled_capture_stutter(
                    cc_pre,
                    cc_post,
                    gens,
                    pm_pre.spec_regions(),
                    pm_pre.spec_next_id(),
                    ids_pre,
                );
                model::lemma_reachable_refl(pm_pre.abstraction(holder));
                pm_post.lemma_abstraction_inv(holder);
            }
        }
        _ => match capture_drained_gen(input, cc_post.outputs.view().last()) {
            Some(generation) => {
                if gens.contains(generation) && !cc_pre.spec_is_drained(generation) {
                    let id = ids_pre[generation];
                    let idx = choose|i: int|
                        0 <= i < pm_pre.spec_regions().len()
                            && pm_pre.spec_regions()[i]
                                == capture_region_for(cc_pre, generation, id);
                    let pm_mid = choose|mid: PermissionMap| {
                        &&& PermissionMap::spec_step(pm_pre, mid, RegionInput::Drain { region: id })
                        &&& mid.spec_outputs_wf()
                        &&& PermissionMap::spec_step(
                            mid,
                            pm_post,
                            RegionInput::Unmap { region: id },
                        )
                        &&& pm_post.spec_outputs_wf()
                    };
                    lemma_drain_unmap_granted(pm_pre, pm_mid, pm_post, id, idx, holder);
                    lemma_coupled_capture_after_unmap(
                        cc_pre,
                        cc_post,
                        gens,
                        pm_pre.spec_regions(),
                        pm_pre.spec_next_id(),
                        ids_pre,
                        generation,
                        idx,
                    );
                } else {
                    assert(pm_post == pm_pre);
                    lemma_coupled_capture_stutter(
                        cc_pre,
                        cc_post,
                        gens,
                        pm_pre.spec_regions(),
                        pm_pre.spec_next_id(),
                        ids_pre,
                    );
                    model::lemma_reachable_refl(pm_pre.abstraction(holder));
                    pm_post.lemma_abstraction_inv(holder);
                }
            }
            None => {
                assert(pm_post == pm_pre);
                lemma_coupled_capture_stutter(
                    cc_pre,
                    cc_post,
                    gens,
                    pm_pre.spec_regions(),
                    pm_pre.spec_next_id(),
                    ids_pre,
                );
                model::lemma_reachable_refl(pm_pre.abstraction(holder));
                pm_post.lemma_abstraction_inv(holder);
            }
        },
    }
}

/// Direct refinement for callers of [`CaptureCoordinator::complete_drain_for`]: a successful
/// targeted drain of a tracked, undrained generation `g` refines `PermissionMap::Drain` +
/// `PermissionMap::Unmap` (`LedgerStep::Return` + `LedgerStep::Free`) and permanently reclaims
/// loan `ids_pre[g]`.
pub proof fn theorem_capture_complete_drain_for_refines(
    cc_pre: CaptureCoordinator,
    cc_post: CaptureCoordinator,
    gens: Set<Generation>,
    g: Generation,
    pm_pre: PermissionMap,
    pm_post: PermissionMap,
    ids_pre: Map<Generation, u64>,
    holder: Holder,
)
    requires
        cc_pre.inv(),
        cc_post.inv(),
        coupled_capture_pm(cc_pre, gens, pm_pre, ids_pre),
        gens.contains(g),
        !cc_pre.spec_is_drained(g),
        // Postconditions delivered directly by `CaptureCoordinator::complete_drain_for(g) -> true`.
        cc_pre.spec_is_retired(g),
        !cc_pre.spec_gen_lease_held(g),
        cc_post.spec_is_drained(g),
        forall|g2: Generation| cc_post.spec_is_retired(g2) <==> cc_pre.spec_is_retired(g2),
        forall|g2: Generation| g2 != g ==> (cc_post.spec_is_drained(g2) <==> cc_pre.spec_is_drained(g2)),
        pm_executes(pm_pre, pm_post, RegionTransition::DrainUnmap(ids_pre[g])),
    ensures
        coupled_capture_pm(cc_post, gens, pm_post, ids_pre.remove(g)),
        pm_post.spec_outputs().last() == (RegionOutput::Granted { region: ids_pre[g] }),
        model::reachable(pm_pre.abstraction(holder), pm_post.abstraction(holder)),
        model::inv(pm_post.abstraction(holder)),
        forall|later: LedgerView| #[trigger]
            model::reachable(pm_post.abstraction(holder), later)
                ==> !later.loans.contains_key(ids_pre[g]),
{
    let id = ids_pre[g];
    let idx = choose|i: int|
        0 <= i < pm_pre.spec_regions().len()
            && pm_pre.spec_regions()[i] == capture_region_for(cc_pre, g, id);
    let pm_mid = choose|mid: PermissionMap| {
        &&& PermissionMap::spec_step(pm_pre, mid, RegionInput::Drain { region: id })
        &&& mid.spec_outputs_wf()
        &&& PermissionMap::spec_step(mid, pm_post, RegionInput::Unmap { region: id })
        &&& pm_post.spec_outputs_wf()
    };
    lemma_drain_unmap_granted(pm_pre, pm_mid, pm_post, id, idx, holder);
    lemma_coupled_capture_after_unmap(
        cc_pre,
        cc_post,
        gens,
        pm_pre.spec_regions(),
        pm_pre.spec_next_id(),
        ids_pre,
        g,
        idx,
    );
}

/// **End-to-end capture-lease isolation theorem:** whenever the capture thread still holds any
/// lease of tracked generation `g` (in `active_work`, `active_cold`, `queued_work`, `stash`,
/// `cold_state[Stashed]`, or `default_instances`):
///
/// 1. `CaptureCoordinator` has not drained `g` (`!cc.spec_is_drained(g)`);
/// 2. the coupled [`PermissionMap`] holds `ids[g]` in `Mapped` or `Retiring` (`!= Drained`) and
///    refuses `RegionInput::Unmap { region: ids[g] }` with [`RegionError::State`];
/// 3. the [`crate::ledger::model`] abstraction grants `Whole` access on `(ids[g], ids[g])`,
///    forbids `Free` (`!model::can_free`), and preserves resource `ids[g]` across every ledger step;
/// 4. under [`regions::abstracts`], the underlying [`DeviceModel`] range is never [`Mapping::Free`].
pub(crate) proof fn theorem_capture_lease_blocks_region_unmap(
    cc: CaptureCoordinator,
    gens: Set<Generation>,
    pm: PermissionMap,
    pm_post: PermissionMap,
    ids: Map<Generation, u64>,
    holder: Holder,
    g: Generation,
    device: DeviceModel,
    dev_range: spec_fn(u64) -> usize,
)
    requires
        cc.inv(),
        coupled_capture_pm(cc, gens, pm, ids),
        gens.contains(g),
        cc.active_work == Some(g)
            || cc.active_cold == Some(g)
            || cc.queued_work@.contains(g)
            || (exists|k: WorkerKey| cc.stash.dom_spec().contains((g, k)))
            || (exists|k: WorkerKey|
                cc.cold_state.dom_spec().contains((g, k))
                    && cc.cold_state.map_view()[(g, k)] == ColdState::Stashed)
            || (exists|r: RunnerId|
                cc.default_instances.dom_spec().contains(r)
                    && cc.default_instances.map_view()[r] == g),
    ensures
        cc.spec_gen_lease_held(g),
        !cc.spec_is_drained(g),
        ids.contains_key(g),
        model::allowed(pm.abstraction(holder), holder, ids[g], ids[g], LedgerAccess::Whole),
        !model::can_free(pm.abstraction(holder), ids[g]),
        forall|next_view: LedgerView, s: LedgerStep| #[trigger]
            model::step(pm.abstraction(holder), next_view, s)
                ==> next_view.resources.contains_key(ids[g]),
        PermissionMap::spec_step(pm, pm_post, RegionInput::Unmap { region: ids[g] })
            ==> PermissionMap::spec_refused(pm, pm_post, RegionError::State),
        regions::abstracts(pm, device, dev_range) ==> {
            let x = dev_range(ids[g]);
            x < device.spec_ranges().len() && device.spec_ranges()[x as int].mapping != Mapping::Free
        },
{
    cc.lemma_inv_facts();
    assert(cc.spec_gen_lease_held(g));
    assert(!cc.spec_is_drained(g));
    assert(ids.contains_key(g));
    let id = ids[g];
    let idx = choose|i: int|
        0 <= i < pm.spec_regions().len()
            && pm.spec_regions()[i] == capture_region_for(cc, g, id);
    assert(pm.spec_regions()[idx].id == id);
    assert(pm.spec_regions()[idx].state != RegionState::Drained);
    assert(pm.spec_regions()[idx].access == RegionAccess::ReadWrite);

    regions::theorem_regions_no_unmap_before_drain(pm, pm_post, holder, id, idx);

    if regions::abstracts(pm, device, dev_range) {
        let _ = pm.spec_regions()[idx];
    }
}

} // verus!
