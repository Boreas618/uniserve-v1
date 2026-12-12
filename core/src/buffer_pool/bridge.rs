//! Refinement bridge connecting executable [`BufferPool`] directly to [`super::spec`].
//!
//! Defines [`BufferPool::spec_view`], the projection of the concrete arena, region run lists, and
//! hash-indexed [`crate::collections::DenseMap`] tables onto [`spec::SpecPoolState`], and proves:
//! - [`BufferPool::new`] satisfies [`spec::spec_init`], [`spec::spec_inv`], and all seven
//!   abstract safety properties P1–P3, P5–P8 via [`spec::lemma_spec_init_implies_inv`] and
//!   [`spec::lemma_spec_inv_implies_safety`].
//! - Every concrete state satisfying [`BufferPool::inv`] satisfies [`spec_kv_conserved`] on its
//!   [`BufferPool::spec_view`]: P3 disjointness and bounds and exact P6/P7 region free and member
//!   cardinalities (`lemma_inv_refines_spec_conservation`), invoked by every
//!   [`crate::Machine::take`].
//! - Every such state's projection satisfies P1 isolation ([`spec::spec_p1_isolation`]) and P2
//!   integrity apart from its pin clause ([`spec_p2_integrity_except_pins`])
//!   (`lemma_inv_refines_spec_isolation`), and its pin clause apart from validity: a pin names a
//!   cached unit and its owner's group exists ([`spec_p2_pins_except_validity`],
//!   `lemma_inv_refines_spec_pins_except_validity`), also invoked by every
//!   [`crate::Machine::take`].
//! - Every such state's projection satisfies P5 trial visibility
//!   ([`spec::spec_p5_trial_visibility`]): an owner pins a device copy only when its session
//!   sees the copy's maker (`lemma_inv_refines_spec_visibility`), also invoked by every
//!   [`crate::Machine::take`].
//! - The memory the code places a run in, [`BufferPool::lies_in_spec`], is the one the model
//!   names, [`spec::spec_lies_in`] (`lemma_lies_in_refines`).
//!
//! The projection states the regions and the memory of each region that lies in one, owners, slots, host copies, trial,
//! epochs, capacity words, owner tables, device copies with their makers, validity, and the
//! region each named block lies in (`unit_region`: a paged block lies in its arena, which holds
//! no units, so its device-cache pair is by its arena while a unit of its runs names it); it does
//! not project deferred work, copies, or tasks (they project to empty), and its unit roles are
//! only `Free` and `Retired`. `KvCore`'s inductive invariant [`spec::spec_inv`] therefore does not hold of
//! the projection of a pool that holds blocks, and the model's per-action refinement lemmas do
//! not apply to it: a block of the pool has several units and runs where the model's has one,
//! and one handler is a path of several model steps (a load of several keys, an open's `Grow`
//! of each unit, the evictions before a store), so the machine's steps are stated over
//! [`super::machine::PoolView`] instead.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::key::Key;
#[cfg(verus_keep_ghost)]
use crate::storage::GroupId;

use super::BufferPool;
#[cfg(verus_keep_ghost)]
use super::region::{Region, Run, lemma_runs_sum_bounds, runs_contains_unit, runs_sum, runs_wf};
#[cfg(verus_keep_ghost)]
use super::spec::{
    self, SpecCopy, SpecDeferred, SpecGroup, SpecInFlight, SpecOwner, SpecOwnerState,
    SpecPoolState, SpecRole, SpecSessions, SpecTableEntry, SpecTask, SpecTopology, SpecTrial,
    SpecUnit, SpecUnits,
};
#[cfg(verus_keep_ghost)]
use super::{Block, BlockId, ClientId, Held, Memories, Owner, Validity, memories_indices_wf};
#[cfg(verus_keep_ghost)]
use crate::collections::{DenseMap, TableKey, lemma_seq_sum_at, lemma_seq_sum_two_at, seq_sum};

verus! {

/// Finite set of region ids `0..n`.
pub open spec fn spec_region_id_set(n: nat) -> Set<u8>
    decreases n,
{
    if n == 0 {
        Set::empty()
    } else {
        spec_region_id_set((n - 1) as nat).insert((n - 1) as u8)
    }
}

proof fn lemma_region_id_set_membership(n: nat)
    requires
        n <= 255,
    ensures
        forall|r: u8| #[trigger] spec_region_id_set(n).contains(r) <==> (r as nat) < n,
    decreases n,
{
    if n > 0 {
        let prev = (n - 1) as nat;
        lemma_region_id_set_membership(prev);
        let top = prev as u8;
        assert(spec_region_id_set(n) =~= spec_region_id_set(prev).insert(top));
        assert forall|r: u8|
            #[trigger] spec_region_id_set(n).contains(r) <==> (r as nat) < n
        by {
            if r == top {
                assert(r as nat == prev);
            }
        };
    }
}

/// Finite set of `(region, unit)` pairs covering `[first, first + count)`.
pub open spec fn spec_unit_range(region: u8, first: int, count: nat) -> Set<SpecUnit>
    decreases count,
{
    if count == 0 {
        Set::empty()
    } else {
        spec_unit_range(region, first, (count - 1) as nat)
            .insert((region, (first + count - 1) as u32))
    }
}

/// Exact membership and cardinality of [`spec_unit_range`].
pub proof fn lemma_unit_range_props(region: u8, first: int, count: nat)
    requires
        0 <= first,
        first + count <= u32::MAX as int + 1,
    ensures
        forall|u: SpecUnit|
            #[trigger] spec_unit_range(region, first, count).contains(u)
                <==> (u.0 == region && first <= u.1 as int && (u.1 as int) < first + count),
        spec_unit_range(region, first, count).len() == count,
    decreases count,
{
    if count == 0 {
    } else {
        let prev_count = (count - 1) as nat;
        let prev = spec_unit_range(region, first, prev_count);
        let elem: SpecUnit = (region, (first + prev_count) as u32);
        lemma_unit_range_props(region, first, prev_count);
        assert(!prev.contains(elem));
        assert(spec_unit_range(region, first, count) =~= prev.insert(elem));
        assert forall|u: SpecUnit|
            #[trigger] spec_unit_range(region, first, count).contains(u)
                <==> (u.0 == region && first <= u.1 as int && (u.1 as int) < first + count)
        by {
            if u == elem {
                assert(u.0 == region && u.1 as int == first + prev_count);
            }
        };
    }
}

/// Finite union of unit pairs across a sequence of runs.
pub(crate) open spec fn spec_runs_units(runs: Seq<Run>) -> Set<SpecUnit>
    decreases runs.len(),
{
    if runs.len() == 0 {
        Set::empty()
    } else {
        let last = runs.last();
        spec_runs_units(runs.drop_last()).union(
            spec_unit_range(last.region, last.first as int, last.count as nat),
        )
    }
}

/// Membership of [`spec_runs_units`] for any sequence of valid runs (even across regions).
pub(crate) proof fn lemma_runs_units_membership(runs: Seq<Run>)
    requires
        forall|i: int|
            0 <= i < runs.len() ==> (#[trigger] runs[i]).end_spec() <= u32::MAX as int + 1,
    ensures
        forall|u: SpecUnit|
            #[trigger] spec_runs_units(runs).contains(u) <==> exists|i: int|
                0 <= i < runs.len()
                    && (#[trigger] runs[i]).region == u.0
                    && runs[i].first as int <= u.1 as int
                    && (u.1 as int) < runs[i].end_spec(),
    decreases runs.len(),
{
    if runs.len() == 0 {
    } else {
        let prefix = runs.drop_last();
        let last = runs.last();
        assert forall|i: int|
            0 <= i < prefix.len() implies (#[trigger] prefix[i]).end_spec() <= u32::MAX as int + 1
        by {
            assert(prefix[i] == runs[i]);
        };
        lemma_runs_units_membership(prefix);
        lemma_unit_range_props(last.region, last.first as int, last.count as nat);
        assert forall|u: SpecUnit|
            #[trigger] spec_runs_units(runs).contains(u) <==> exists|i: int|
                0 <= i < runs.len()
                    && (#[trigger] runs[i]).region == u.0
                    && runs[i].first as int <= u.1 as int
                    && (u.1 as int) < runs[i].end_spec()
        by {
            if spec_runs_units(runs).contains(u) {
                if spec_runs_units(prefix).contains(u) {
                    let i = choose|i: int|
                        0 <= i < prefix.len()
                            && (#[trigger] prefix[i]).region == u.0
                            && prefix[i].first as int <= u.1 as int
                            && (u.1 as int) < prefix[i].end_spec();
                    assert(runs[i] == prefix[i]);
                } else {
                    assert(runs[runs.len() - 1] == last);
                }
            }
            if exists|i: int|
                0 <= i < runs.len()
                    && (#[trigger] runs[i]).region == u.0
                    && runs[i].first as int <= u.1 as int
                    && (u.1 as int) < runs[i].end_spec()
            {
                let i = choose|i: int|
                    0 <= i < runs.len()
                        && (#[trigger] runs[i]).region == u.0
                        && runs[i].first as int <= u.1 as int
                        && (u.1 as int) < runs[i].end_spec();
                if i < prefix.len() {
                    assert(prefix[i] == runs[i]);
                    assert(spec_runs_units(prefix).contains(u));
                } else {
                    assert(i == runs.len() - 1);
                    assert(spec_unit_range(last.region, last.first as int, last.count as nat).contains(u));
                }
            }
        };
    }
}

/// Exact membership, subset, and cardinality for a well-formed single-region run sequence.
pub(crate) proof fn lemma_runs_units_wf_props(runs: Seq<Run>, region: u8, lo: u32, hi: u32)
    requires
        runs_wf(runs, region, lo, hi),
        lo <= hi,
    ensures
        forall|u: SpecUnit|
            #[trigger] spec_runs_units(runs).contains(u)
                <==> (u.0 == region && runs_contains_unit(runs, u.1 as int)),
        spec_runs_units(runs).len() == runs_sum(runs) as nat,
        spec_runs_units(runs).subset_of(spec_unit_range(region, lo as int, (hi - lo) as nat)),
    decreases runs.len(),
{
    lemma_unit_range_props(region, lo as int, (hi - lo) as nat);
    if runs.len() == 0 {
    } else {
        let prefix = runs.drop_last();
        let last = runs.last();
        assert(runs_wf(prefix, region, lo, hi)) by {
            assert forall|i: int| 0 <= i < prefix.len() implies (#[trigger] prefix[i]).wf(region, lo, hi) by {
                assert(prefix[i] == runs[i]);
            };
            assert forall|i: int, j: int|
                #![trigger prefix[i], prefix[j]]
                0 <= i < j < prefix.len() implies prefix[i].end_spec() < prefix[j].first as int
            by {
                assert(prefix[i] == runs[i] && prefix[j] == runs[j]);
            };
        };
        lemma_runs_units_wf_props(prefix, region, lo, hi);
        lemma_runs_sum_bounds(prefix, region, lo, hi);
        lemma_runs_sum_bounds(runs, region, lo, hi);
        assert(last == runs[runs.len() - 1]);
        assert(last.wf(region, lo, hi));
        lemma_unit_range_props(last.region, last.first as int, last.count as nat);

        let ps = spec_runs_units(prefix);
        let ls = spec_unit_range(last.region, last.first as int, last.count as nat);
        assert(ps.disjoint(ls)) by {
            assert forall|u: SpecUnit| !(ps.contains(u) && ls.contains(u)) by {
                if ps.contains(u) && ls.contains(u) {
                    let i = choose|i: int|
                        0 <= i < prefix.len()
                            && (#[trigger] prefix[i]).first as int <= u.1 as int
                            && (u.1 as int) < prefix[i].end_spec();
                    assert(runs[i] == prefix[i]);
                    assert(runs[i].end_spec() < runs[runs.len() - 1].first as int);
                }
            };
        };
        vstd::set_lib::lemma_set_disjoint_lens(ps, ls);
        assert(spec_runs_units(runs) =~= ps.union(ls));
        assert(runs_sum(runs) == runs_sum(prefix) + last.count as int);
        assert(spec_runs_units(runs).len() == runs_sum(runs) as nat);
        assert forall|u: SpecUnit|
            #[trigger] spec_runs_units(runs).contains(u)
                <==> (u.0 == region && runs_contains_unit(runs, u.1 as int))
        by {
            if spec_runs_units(runs).contains(u) {
                if ps.contains(u) {
                    let i = choose|i: int|
                        0 <= i < prefix.len()
                            && (#[trigger] prefix[i]).first as int <= u.1 as int
                            && (u.1 as int) < prefix[i].end_spec();
                    assert(runs[i] == prefix[i]);
                } else {
                    assert(runs[runs.len() - 1] == last);
                }
            }
            if u.0 == region && runs_contains_unit(runs, u.1 as int) {
                let i = choose|i: int|
                    0 <= i < runs.len()
                        && (#[trigger] runs[i]).first as int <= u.1 as int
                        && (u.1 as int) < runs[i].end_spec();
                if i < prefix.len() {
                    assert(prefix[i] == runs[i]);
                    assert(runs_contains_unit(prefix, u.1 as int));
                    assert(ps.contains(u));
                } else {
                    assert(i == runs.len() - 1);
                    assert(ls.contains(u));
                }
            }
        };
    }
}

/// Finite member unit set of one region (`span \ outside`).
pub(crate) open spec fn spec_region_member_units(reg: Region) -> Set<SpecUnit> {
    spec_unit_range(reg.id, reg.span_spec().0 as int, (reg.span_spec().1 - reg.span_spec().0) as nat)
        .difference(spec_runs_units(reg.outside_seq()))
}

/// Finite free unit set of one region.
pub(crate) open spec fn spec_region_free_units(reg: Region) -> Set<SpecUnit> {
    spec_runs_units(reg.free_seq())
}

/// Exact region-level unit conservation: member count == `reg.units`, free count == `reg.free_units`,
/// and `free ⊆ member`.
pub(crate) proof fn lemma_region_units_props(reg: Region, rid: u8)
    requires
        reg.wf(rid),
    ensures
        forall|u: SpecUnit|
            #[trigger] spec_region_member_units(reg).contains(u)
                <==> (u.0 == rid && reg.member_set().contains(u.1 as int)),
        forall|u: SpecUnit|
            #[trigger] spec_region_free_units(reg).contains(u)
                <==> (u.0 == rid && reg.free_set().contains(u.1 as int)),
        spec_region_member_units(reg).len() == reg.units_spec() as nat,
        spec_region_free_units(reg).len() == reg.free_units_spec() as nat,
        spec_region_free_units(reg).subset_of(spec_region_member_units(reg)),
{
    let span_set = spec_unit_range(
        reg.id,
        reg.span_spec().0 as int,
        (reg.span_spec().1 - reg.span_spec().0) as nat,
    );
    let out_set = spec_runs_units(reg.outside_seq());
    let free_set = spec_runs_units(reg.free_seq());
    let mem_set = spec_region_member_units(reg);

    lemma_unit_range_props(
        reg.id,
        reg.span_spec().0 as int,
        (reg.span_spec().1 - reg.span_spec().0) as nat,
    );
    lemma_runs_units_wf_props(reg.outside_seq(), rid, reg.span_spec().0, reg.span_spec().1);
    lemma_runs_sum_bounds(reg.outside_seq(), rid, reg.span_spec().0, reg.span_spec().1);
    lemma_runs_units_wf_props(reg.free_seq(), rid, reg.span_spec().0, reg.span_spec().1);
    lemma_runs_sum_bounds(reg.free_seq(), rid, reg.span_spec().0, reg.span_spec().1);

    assert(mem_set.disjoint(out_set));
    assert(mem_set.union(out_set) =~= span_set);
    vstd::set_lib::lemma_set_disjoint_lens(mem_set, out_set);
    assert(mem_set.len() + out_set.len() == span_set.len());
    assert(out_set.len() as int == runs_sum(reg.outside_seq()));
    assert(span_set.len() as int == reg.span_spec().1 as int - reg.span_spec().0 as int);
    assert(mem_set.len() == reg.units_spec() as nat);

    assert(free_set.subset_of(mem_set)) by {
        assert forall|u: SpecUnit| free_set.contains(u) implies mem_set.contains(u) by {
            assert(span_set.contains(u));
            assert(reg.free_set().contains(u.1 as int));
            assert(!reg.outside_set().contains(u.1 as int));
            assert(!out_set.contains(u));
        };
    };
}

/// Union of member units across all regions `0..regions.len()`.
pub(crate) open spec fn spec_pool_member(regions: Seq<Region>) -> Set<SpecUnit>
    decreases regions.len(),
{
    if regions.len() == 0 {
        Set::empty()
    } else {
        spec_pool_member(regions.drop_last()).union(spec_region_member_units(regions.last()))
    }
}

/// Union of free units across all regions `0..regions.len()`.
pub(crate) open spec fn spec_pool_free(regions: Seq<Region>) -> Set<SpecUnit>
    decreases regions.len(),
{
    if regions.len() == 0 {
        Set::empty()
    } else {
        spec_pool_free(regions.drop_last()).union(spec_region_free_units(regions.last()))
    }
}

/// Union of units held by live arena blocks `0..blocks.len()`.
pub(crate) open spec fn spec_blocks_units(blocks: Seq<Option<Block>>) -> Set<SpecUnit>
    decreases blocks.len(),
{
    if blocks.len() == 0 {
        Set::empty()
    } else {
        match blocks.last() {
            Some(b) => spec_blocks_units(blocks.drop_last()).union(spec_runs_units(b.runs@)),
            None => spec_blocks_units(blocks.drop_last()),
        }
    }
}

/// Exact membership and per-region projection of [`spec_pool_member`] and [`spec_pool_free`].
proof fn lemma_pool_regions_sets(regions: Seq<Region>)
    requires
        regions.len() <= 255,
        forall|i: int| 0 <= i < regions.len() ==> (#[trigger] regions[i]).wf(i as u8),
    ensures
        forall|u: SpecUnit|
            #[trigger] spec_pool_member(regions).contains(u)
                <==> ((u.0 as int) < regions.len() && regions[u.0 as int].member_set().contains(u.1 as int)),
        forall|u: SpecUnit|
            #[trigger] spec_pool_free(regions).contains(u)
                <==> ((u.0 as int) < regions.len() && regions[u.0 as int].free_set().contains(u.1 as int)),
        spec_pool_free(regions).subset_of(spec_pool_member(regions)),
        forall|r: u8| (r as int) < regions.len() ==> {
            &&& spec::spec_region_units(spec_pool_member(regions), r)
                =~= spec_region_member_units(regions[r as int])
            &&& spec::spec_region_units(spec_pool_free(regions), r)
                =~= spec_region_free_units(regions[r as int])
        },
    decreases regions.len(),
{
    if regions.len() == 0 {
    } else {
        let prefix = regions.drop_last();
        let last_idx = regions.len() - 1;
        let last = regions.last();
        assert forall|i: int| 0 <= i < prefix.len() implies (#[trigger] prefix[i]).wf(i as u8) by {
            assert(prefix[i] == regions[i]);
        };
        lemma_pool_regions_sets(prefix);
        assert(last == regions[last_idx]);
        lemma_region_units_props(last, last_idx as u8);

        assert forall|u: SpecUnit|
            #[trigger] spec_pool_member(regions).contains(u)
                <==> ((u.0 as int) < regions.len() && regions[u.0 as int].member_set().contains(u.1 as int))
        by {
            if (u.0 as int) < prefix.len() {
                assert(prefix[u.0 as int] == regions[u.0 as int]);
                assert(!spec_region_member_units(last).contains(u));
            } else if u.0 as int == last_idx {
                assert(!spec_pool_member(prefix).contains(u));
            }
        };
        assert forall|u: SpecUnit|
            #[trigger] spec_pool_free(regions).contains(u)
                <==> ((u.0 as int) < regions.len() && regions[u.0 as int].free_set().contains(u.1 as int))
        by {
            if (u.0 as int) < prefix.len() {
                assert(prefix[u.0 as int] == regions[u.0 as int]);
                assert(!spec_region_free_units(last).contains(u));
            } else if u.0 as int == last_idx {
                assert(!spec_pool_free(prefix).contains(u));
            }
        };
        assert forall|r: u8| (r as int) < regions.len() implies {
            &&& spec::spec_region_units(spec_pool_member(regions), r)
                =~= spec_region_member_units(regions[r as int])
            &&& spec::spec_region_units(spec_pool_free(regions), r)
                =~= spec_region_free_units(regions[r as int])
        } by {
            lemma_region_units_props(regions[r as int], r);
        };
    }
}

/// Every live arena block unit lies inside `spec_pool_member` and is disjoint from `spec_pool_free`.
proof fn lemma_blocks_units_contained_and_disjoint(
    blocks: Seq<Option<Block>>,
    regions: Seq<Region>,
)
    requires
        regions.len() <= 255,
        forall|i: int| 0 <= i < regions.len() ==> (#[trigger] regions[i]).wf(i as u8),
        forall|bid: int| 0 <= bid < blocks.len() ==> match #[trigger] blocks[bid] {
            None => true,
            Some(b) => b.wf(regions),
        },
    ensures
        spec_blocks_units(blocks).subset_of(spec_pool_member(regions)),
        spec_pool_free(regions).disjoint(spec_blocks_units(blocks)),
    decreases blocks.len(),
{
    lemma_pool_regions_sets(regions);
    if blocks.len() == 0 {
    } else {
        let prefix = blocks.drop_last();
        assert forall|bid: int| 0 <= bid < prefix.len() implies match #[trigger] prefix[bid] {
            None => true,
            Some(b) => b.wf(regions),
        } by {
            assert(prefix[bid] == blocks[bid]);
        };
        lemma_blocks_units_contained_and_disjoint(prefix, regions);
        if let Some(b) = blocks.last() {
            assert(blocks[blocks.len() - 1] == Some(b));
            assert(b.wf(regions));
            assert forall|k: int|
                0 <= k < b.runs@.len() implies (#[trigger] b.runs@[k]).end_spec() <= u32::MAX as int + 1
            by {
                let run = b.runs@[k];
                assert(run.wf(
                    run.region,
                    regions[run.region as int].span_spec().0,
                    regions[run.region as int].span_spec().1,
                ));
            };
            lemma_runs_units_membership(b.runs@);
            assert forall|u: SpecUnit| spec_runs_units(b.runs@).contains(u) implies {
                &&& spec_pool_member(regions).contains(u)
                &&& !spec_pool_free(regions).contains(u)
            } by {
                let k = choose|k: int|
                    0 <= k < b.runs@.len()
                        && (#[trigger] b.runs@[k]).region == u.0
                        && b.runs@[k].first as int <= u.1 as int
                        && (u.1 as int) < b.runs@[k].end_spec();
                let run = b.runs@[k];
                assert(run.unit_set().contains(u.1 as int));
                assert((run.region as int) < regions.len());
                assert(regions[run.region as int].free_set().disjoint(run.unit_set()));
                assert(regions[run.region as int].outside_set().disjoint(run.unit_set()));
                assert(regions[run.region as int].span_set().contains(u.1 as int));
                assert(regions[run.region as int].member_set().contains(u.1 as int));
            };
        }
    }
}

/// Spec helper: union of memory-index sets across all classes' host parts of a group.
pub(crate) open spec fn spec_group_parts_union(parts: Seq<super::Memories>) -> Set<u8>
    decreases parts.len(),
{
    if parts.len() == 0 {
        Set::empty()
    } else {
        spec_group_parts_union(parts.drop_last()).union(parts.last().to_set_spec())
    }
}

/// Spec helper: whether `cache[k].device` holds a live unit-run block that lies in `r`
/// (`region_spec`: its arena for a paged block, its first run's region otherwise).
pub(crate) open spec fn spec_cache_has_region(
    blocks: Seq<Option<Block>>,
    device: Seq<(usize, Option<u64>)>,
    r: u8,
) -> bool {
    exists|d: int|
        0 <= d < device.len() && ({
            let bid = (#[trigger] device[d]).0;
            (bid as int) < blocks.len()
                && blocks[bid as int].is_some()
                && blocks[bid as int].unwrap().runs@.len() > 0
                && blocks[bid as int].unwrap().region_spec() == r
        })
}

/// Finite set of `(owner, class, pos)` entries in one owner table pointing to live unit-run blocks.
pub(crate) open spec fn spec_one_table_dom(
    o: SpecOwner,
    cls: u8,
    tbl: Seq<(u32, super::Held)>,
    blocks: Seq<Option<Block>>,
) -> Set<(SpecOwner, u8, u32)>
    decreases tbl.len(),
{
    if tbl.len() == 0 {
        Set::empty()
    } else {
        let prev = spec_one_table_dom(o, cls, tbl.drop_last(), blocks);
        let (pos, held) = tbl.last();
        let bid = match held {
            super::Held::Private(b) | super::Held::Shared(b) => b,
        };
        if (bid as int) < blocks.len()
            && blocks[bid as int].is_some()
            && blocks[bid as int].unwrap().runs@.len() > 0
        {
            prev.insert((o, cls, pos))
        } else {
            prev
        }
    }
}

/// Finite set of `(owner, class, pos)` entries across all classes of one owner.
pub(crate) open spec fn spec_owner_tables_dom(
    o: SpecOwner,
    tables: Seq<Vec<(u32, super::Held)>>,
    blocks: Seq<Option<Block>>,
) -> Set<(SpecOwner, u8, u32)>
    decreases tables.len(),
{
    if tables.len() == 0 {
        Set::empty()
    } else {
        let idx = (tables.len() - 1) as int;
        let prev = spec_owner_tables_dom(o, tables.drop_last(), blocks);
        if idx < 256 {
            prev.union(spec_one_table_dom(o, idx as u8, tables[idx]@, blocks))
        } else {
            prev
        }
    }
}

/// Finite set of `(owner, class, pos)` entries across all owners in the pool.
pub(crate) open spec fn spec_all_tables_dom(
    keys: Seq<SpecOwner>,
    vals: Seq<super::Owner>,
    blocks: Seq<Option<Block>>,
) -> Set<(SpecOwner, u8, u32)>
    decreases keys.len(),
{
    if keys.len() == 0 || vals.len() != keys.len() {
        Set::empty()
    } else {
        spec_all_tables_dom(keys.drop_last(), vals.drop_last(), blocks).union(
            spec_owner_tables_dom(keys.last(), vals.last().tables@, blocks),
        )
    }
}

/// Finite set of `(key, region)` pairs for one cache entry's live unit-run device blocks.
pub(crate) open spec fn spec_entry_device_dom(
    k: Key,
    dev: Seq<(usize, Option<u64>)>,
    blocks: Seq<Option<Block>>,
) -> Set<(Key, u8)>
    decreases dev.len(),
{
    if dev.len() == 0 {
        Set::empty()
    } else {
        let prev = spec_entry_device_dom(k, dev.drop_last(), blocks);
        let bid = dev.last().0;
        if (bid as int) < blocks.len()
            && blocks[bid as int].is_some()
            && blocks[bid as int].unwrap().runs@.len() > 0
        {
            prev.insert((k, blocks[bid as int].unwrap().region_spec()))
        } else {
            prev
        }
    }
}

/// Finite set of `(key, region)` pairs across the entire device cache.
pub(crate) open spec fn spec_all_cache_dom(
    keys: Seq<Key>,
    vals: Seq<super::Entry>,
    blocks: Seq<Option<Block>>,
) -> Set<(Key, u8)>
    decreases keys.len(),
{
    if keys.len() == 0 || vals.len() != keys.len() {
        Set::empty()
    } else {
        spec_all_cache_dom(keys.drop_last(), vals.drop_last(), blocks).union(
            spec_entry_device_dom(keys.last(), vals.last().device@, blocks),
        )
    }
}

proof fn lemma_one_table_dom_member(
    o: SpecOwner,
    cls: u8,
    tbl: Seq<(u32, super::Held)>,
    blocks: Seq<Option<Block>>,
    ocp: (SpecOwner, u8, u32),
)
    requires
        super::table_sorted(tbl),
        spec_one_table_dom(o, cls, tbl, blocks).contains(ocp),
    ensures
        ocp.0 == o && ocp.1 == cls,
        match super::table_lookup_spec(tbl, ocp.2) {
            Some(super::Held::Private(bid)) | Some(super::Held::Shared(bid)) =>
                (bid as int) < blocks.len()
                    && blocks[bid as int].is_some()
                    && blocks[bid as int].unwrap().runs@.len() > 0,
            None => false,
        },
    decreases tbl.len(),
{
    let n = tbl.len();
    let prefix = tbl.drop_last();
    let (pos, held) = tbl.last();
    assert(super::table_sorted(prefix)) by {
        assert forall|i: int, j: int|
            #![trigger prefix[i], prefix[j]]
            0 <= i < j < prefix.len() implies prefix[i].0 < prefix[j].0
        by {
            assert(prefix[i] == tbl[i] && prefix[j] == tbl[j]);
        };
    };
    if spec_one_table_dom(o, cls, prefix, blocks).contains(ocp) {
        lemma_one_table_dom_member(o, cls, prefix, blocks, ocp);
        assert(super::table_has_pos(prefix, ocp.2));
        let idx = choose|i: int| 0 <= i < prefix.len() && (#[trigger] prefix[i]).0 == ocp.2;
        assert(tbl[idx] == prefix[idx]);
        assert(super::table_has_pos(tbl, ocp.2));
        let chosen = choose|i: int| 0 <= i < tbl.len() && (#[trigger] tbl[i]).0 == ocp.2;
        assert(chosen == idx) by {
            if chosen < idx {
                assert(tbl[chosen].0 < tbl[idx].0);
            } else if chosen > idx {
                assert(tbl[idx].0 < tbl[chosen].0);
            }
        };
    } else {
        assert(ocp == (o, cls, pos));
        assert(tbl[n - 1].0 == pos);
        assert(super::table_has_pos(tbl, pos));
        let chosen = choose|i: int| 0 <= i < tbl.len() && (#[trigger] tbl[i]).0 == pos;
        assert(chosen == n - 1) by {
            if chosen < n - 1 {
                assert(tbl[chosen].0 < tbl[n - 1].0);
            }
        };
    }
}

proof fn lemma_owner_tables_dom_member(
    o: SpecOwner,
    tables: Seq<Vec<(u32, super::Held)>>,
    blocks: Seq<Option<Block>>,
    ocp: (SpecOwner, u8, u32),
)
    requires
        forall|c: int| 0 <= c < tables.len() ==> super::table_sorted((#[trigger] tables[c])@),
        spec_owner_tables_dom(o, tables, blocks).contains(ocp),
    ensures
        ocp.0 == o,
        (ocp.1 as int) < tables.len(),
        match super::table_lookup_spec(tables[ocp.1 as int]@, ocp.2) {
            Some(super::Held::Private(bid)) | Some(super::Held::Shared(bid)) =>
                (bid as int) < blocks.len()
                    && blocks[bid as int].is_some()
                    && blocks[bid as int].unwrap().runs@.len() > 0,
            None => false,
        },
    decreases tables.len(),
{
    let idx = (tables.len() - 1) as int;
    let prefix = tables.drop_last();
    if spec_owner_tables_dom(o, prefix, blocks).contains(ocp) {
        assert forall|c: int| 0 <= c < prefix.len() implies super::table_sorted((#[trigger] prefix[c])@) by {
            assert(prefix[c] == tables[c]);
        };
        lemma_owner_tables_dom_member(o, prefix, blocks, ocp);
        assert(tables[ocp.1 as int] == prefix[ocp.1 as int]);
    } else {
        assert(idx < 256);
        lemma_one_table_dom_member(o, idx as u8, tables[idx]@, blocks, ocp);
    }
}

proof fn lemma_all_tables_dom_member(
    owners: &crate::collections::DenseMap<SpecOwner, super::Owner>,
    n: int,
    blocks: Seq<Option<Block>>,
    ocp: (SpecOwner, u8, u32),
)
    requires
        owners.wf(),
        super::owner_tables_wf(owners.map_view()),
        0 <= n <= owners.keys_spec().len(),
        spec_all_tables_dom(
            owners.keys_spec().subrange(0, n),
            owners.vals_spec().subrange(0, n),
            blocks,
        ).contains(ocp),
    ensures
        owners.dom_spec().contains(ocp.0),
        (ocp.1 as int) < owners.map_view()[ocp.0].tables@.len(),
        match super::table_lookup_spec(owners.map_view()[ocp.0].tables@[ocp.1 as int]@, ocp.2) {
            Some(super::Held::Private(bid)) | Some(super::Held::Shared(bid)) =>
                (bid as int) < blocks.len()
                    && blocks[bid as int].is_some()
                    && blocks[bid as int].unwrap().runs@.len() > 0,
            None => false,
        },
    decreases n,
{
    owners.lemma_wf_lens();
    let ks = owners.keys_spec().subrange(0, n);
    let vs = owners.vals_spec().subrange(0, n);
    assert(ks.drop_last() =~= owners.keys_spec().subrange(0, n - 1));
    assert(vs.drop_last() =~= owners.vals_spec().subrange(0, n - 1));
    if spec_all_tables_dom(ks.drop_last(), vs.drop_last(), blocks).contains(ocp) {
        lemma_all_tables_dom_member(owners, n - 1, blocks, ocp);
    } else {
        owners.lemma_map_view_at(n - 1);
        let o = ks.last();
        assert(o == owners.keys_spec()[n - 1]);
        assert(vs.last() == owners.vals_spec()[n - 1]);
        assert(owners.map_view()[o] == vs.last());
        lemma_owner_tables_dom_member(o, vs.last().tables@, blocks, ocp);
    }
}

proof fn lemma_entry_device_dom_member(
    k: Key,
    dev: Seq<(usize, Option<u64>)>,
    blocks: Seq<Option<Block>>,
    kr: (Key, u8),
)
    requires
        spec_entry_device_dom(k, dev, blocks).contains(kr),
    ensures
        kr.0 == k,
        spec_cache_has_region(blocks, dev, kr.1),
    decreases dev.len(),
{
    let n = dev.len();
    let prefix = dev.drop_last();
    if spec_entry_device_dom(k, prefix, blocks).contains(kr) {
        lemma_entry_device_dom_member(k, prefix, blocks, kr);
        let d = choose|d: int|
            0 <= d < prefix.len() && ({
                let bid = (#[trigger] prefix[d]).0;
                (bid as int) < blocks.len()
                    && blocks[bid as int].is_some()
                    && blocks[bid as int].unwrap().runs@.len() > 0
                    && blocks[bid as int].unwrap().region_spec() == kr.1
            });
        assert(dev[d] == prefix[d]);
    } else {
        let bid = dev.last().0;
        assert(dev[n - 1] == dev.last());
        assert(kr == (k, blocks[bid as int].unwrap().region_spec()));
    }
}

proof fn lemma_all_cache_dom_member(
    cache: &crate::collections::DenseMap<Key, super::Entry>,
    n: int,
    blocks: Seq<Option<Block>>,
    kr: (Key, u8),
)
    requires
        cache.wf(),
        0 <= n <= cache.keys_spec().len(),
        spec_all_cache_dom(
            cache.keys_spec().subrange(0, n),
            cache.vals_spec().subrange(0, n),
            blocks,
        ).contains(kr),
    ensures
        cache.dom_spec().contains(kr.0),
        spec_cache_has_region(blocks, cache.map_view()[kr.0].device@, kr.1),
    decreases n,
{
    cache.lemma_wf_lens();
    let ks = cache.keys_spec().subrange(0, n);
    let vs = cache.vals_spec().subrange(0, n);
    assert(ks.drop_last() =~= cache.keys_spec().subrange(0, n - 1));
    assert(vs.drop_last() =~= cache.vals_spec().subrange(0, n - 1));
    if spec_all_cache_dom(ks.drop_last(), vs.drop_last(), blocks).contains(kr) {
        lemma_all_cache_dom_member(cache, n - 1, blocks, kr);
    } else {
        cache.lemma_map_view_at(n - 1);
        let k = ks.last();
        assert(k == cache.keys_spec()[n - 1]);
        assert(vs.last() == cache.vals_spec()[n - 1]);
        assert(cache.map_view()[k] == vs.last());
        lemma_entry_device_dom_member(k, vs.last().device@, blocks, kr);
    }
}

/// A device copy at `d` of a block with runs puts `(k, region it lies in)` in the entry's
/// projected domain.
proof fn lemma_entry_device_dom_has(
    k: Key,
    dev: Seq<(usize, Option<u64>)>,
    blocks: Seq<Option<Block>>,
    d: int,
)
    requires
        0 <= d < dev.len(),
        spec_block_live(blocks, dev[d].0),
    ensures
        spec_entry_device_dom(k, dev, blocks).contains((k, blocks[dev[d].0 as int].unwrap().region_spec())),
    decreases dev.len(),
{
    if d < dev.len() - 1 {
        assert(dev.drop_last()[d] == dev[d]);
        lemma_entry_device_dom_has(k, dev.drop_last(), blocks, d);
    } else {
        assert(dev.last() == dev[d]);
    }
}

/// An entry's projected `(key, region)` pair is in the projected domain of the whole cache.
proof fn lemma_all_cache_dom_has(
    cache: &crate::collections::DenseMap<Key, super::Entry>,
    n: int,
    blocks: Seq<Option<Block>>,
    ci: int,
    kr: (Key, u8),
)
    requires
        cache.wf(),
        0 <= ci < n <= cache.keys_spec().len(),
        spec_entry_device_dom(cache.keys_spec()[ci], cache.vals_spec()[ci].device@, blocks).contains(kr),
    ensures
        spec_all_cache_dom(
            cache.keys_spec().subrange(0, n),
            cache.vals_spec().subrange(0, n),
            blocks,
        ).contains(kr),
    decreases n,
{
    cache.lemma_wf_lens();
    let ks = cache.keys_spec().subrange(0, n);
    let vs = cache.vals_spec().subrange(0, n);
    assert(ks.drop_last() =~= cache.keys_spec().subrange(0, n - 1));
    assert(vs.drop_last() =~= cache.vals_spec().subrange(0, n - 1));
    if ci < n - 1 {
        lemma_all_cache_dom_has(cache, n - 1, blocks, ci, kr);
    } else {
        assert(ks.last() == cache.keys_spec()[ci]);
        assert(vs.last() == cache.vals_spec()[ci]);
    }
}

/// Spec helper: live block owning unit `u` in `blocks`, if any.
pub(crate) open spec fn spec_unit_block_exists(blocks: Seq<Option<Block>>, u: SpecUnit) -> bool {
    exists|bid: int|
        0 <= bid < blocks.len()
            && (#[trigger] blocks[bid]).is_some()
            && spec_runs_units(blocks[bid].unwrap().runs@).contains(u)
}

/// The design model's capacity conservation and projected structural safety of a state:
/// P3 unit disjointness and membership bounds, P6 free-word exactness, P7 member cardinality
/// and capacity bound, P2 device-cache region agreement and validity domain, and P1/P2
/// liveness of all projected owner-table, slot, and cache units (`⊂ held`, disjoint from `free`).
pub open spec fn spec_kv_conserved(s: SpecPoolState) -> bool {
    &&& s.units.free.subset_of(s.units.member)
    &&& s.units.held.subset_of(s.units.member)
    &&& s.units.free.disjoint(s.units.held)
    &&& forall|r: u8| #[trigger] s.topology.region_cap.dom().contains(r) ==> {
        &&& spec::spec_region_units(s.units.member, r).len() == s.topology.region_cap[r]
        &&& spec::spec_free_in(s, r).len() == s.topology.cap_free[r]
        &&& spec::spec_free_in(s, r).len() + spec::spec_held_in(s, r).len() <= s.topology.region_cap[r]
    }
    &&& forall|k: Key, r: u8|
        #[trigger] s.sessions.cache.dom().contains((k, r)) ==> {
            let u = s.sessions.cache[(k, r)];
            &&& s.units.unit_region.dom().contains(u) && s.units.unit_region[u] == r
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
            &&& s.units.valid.dom().contains(u)
        }
    &&& forall|k: Key|
        #[trigger] s.sessions.hcache.dom().contains(k) ==> {
            let u = s.sessions.hcache[k];
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
            &&& s.units.valid.dom().contains(u)
        }
    &&& forall|o: SpecOwner|
        #[trigger] s.sessions.oslot.dom().contains(o) ==> {
            let u = s.sessions.oslot[o];
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
        }
    &&& forall|o: SpecOwner, cls: u8, pos: u32|
        #[trigger] s.sessions.table.dom().contains((o, cls, pos)) ==> match s.sessions.table[(o, cls, pos)] {
            SpecTableEntry::Empty => true,
            SpecTableEntry::Private(u) | SpecTableEntry::Shared(u) => {
                &&& s.units.held.contains(u)
                &&& !s.units.free.contains(u)
                &&& s.units.valid.dom().contains(u)
            }
        }
}

impl BufferPool {
    /// Abstract TLA+ state view ([`spec::SpecPoolState`]) of this concrete [`BufferPool`].
    pub open(crate) spec fn spec_view(&self) -> SpecPoolState {
        let member = spec_pool_member(self.topology.regions@);
        let free = spec_pool_free(self.topology.regions@);
        let held = spec_blocks_units(self.store.blocks@);
        let reg_dom = spec_region_id_set(self.topology.regions@.len());
        let oslot_dom = self.workload.owners.dom_spec().filter(|o: SpecOwner|
            (self.workload.owners.map_view()[o].slot as int) < self.store.blocks@.len()
                && self.store.blocks@[self.workload.owners.map_view()[o].slot as int].is_some()
                && self.store.blocks@[self.workload.owners.map_view()[o].slot as int].unwrap().runs@.len() > 0
        );
        let table_dom = spec_all_tables_dom(
            self.workload.owners.keys_spec(),
            self.workload.owners.vals_spec(),
            self.store.blocks@,
        );
        let cache_dom = spec_all_cache_dom(
            self.store.cache.keys_spec(),
            self.store.cache.vals_spec(),
            self.store.blocks@,
        );
        let hcache_dom = self.store.cache.dom_spec().filter(|k: Key|
            self.store.cache.map_view()[k].host.is_some()
                && ({
                    let bid = self.store.cache.map_view()[k].host.unwrap().0;
                    (bid as int) < self.store.blocks@.len()
                        && self.store.blocks@[bid as int].is_some()
                        && self.store.blocks@[bid as int].unwrap().runs@.len() > 0
                })
        );
        let vis_h_dom = self.store.cache.dom_spec().filter(|k: Key|
            self.store.cache.map_view()[k].host.is_some()
        );
        let owner_epoch_dom = self.workload.owners.dom_spec().filter(|o: SpecOwner|
            self.topology.sessions.dom_spec().contains(o.0)
        );
        let imported_dom = held.filter(|u: SpecUnit|
            exists|i: int| 0 <= i < self.handoffs.imported_sources.vals_spec().len()
                && spec_block_live(self.store.blocks@, self.handoffs.imported_sources.vals_spec()[i])
                && spec_block_first(self.store.blocks@, self.handoffs.imported_sources.vals_spec()[i]) == u
        );
        SpecPoolState {
            units: SpecUnits {
                member,
                free,
                held,
                role: Map::new(
                    member,
                    |u: SpecUnit| if free.contains(u) { SpecRole::Free } else { SpecRole::Retired },
                ),
                valid: Map::new(
                    held,
                    |u: SpecUnit| {
                        let bid = choose|bid: int|
                            0 <= bid < self.store.blocks@.len()
                                && (#[trigger] self.store.blocks@[bid]).is_some()
                                && spec_runs_units(self.store.blocks@[bid].unwrap().runs@).contains(u);
                        self.store.blocks@[bid].unwrap().valid.to_set_spec()
                    },
                ),
                // The region the block a held unit belongs to lies in: a paged block's arena, the
                // region of its first run for any other block.
                unit_region: Map::new(
                    held,
                    |u: SpecUnit| {
                        let bid = choose|bid: int|
                            0 <= bid < self.store.blocks@.len()
                                && (#[trigger] self.store.blocks@[bid]).is_some()
                                && spec_runs_units(self.store.blocks@[bid].unwrap().runs@).contains(u);
                        self.store.blocks@[bid].unwrap().region_spec()
                    },
                ),
                host: held.filter(|u: SpecUnit| {
                    let bid = choose|bid: int|
                        0 <= bid < self.store.blocks@.len()
                            && (#[trigger] self.store.blocks@[bid]).is_some()
                            && spec_runs_units(self.store.blocks@[bid].unwrap().runs@).contains(u);
                    super::block_on_host(self.store.blocks@[bid].unwrap(), self.topology.regions@)
                }),
            },
            topology: SpecTopology {
                group_memory: Map::new(
                    self.workload.groups.dom_spec(),
                    |g: SpecGroup| self.workload.groups.map_view()[g].memory,
                ),
                group_parts: Map::new(
                    self.workload.groups.dom_spec(),
                    |g: SpecGroup| spec_group_parts_union(self.workload.groups.map_view()[g].parts@),
                ),
                // The regions whose units exist once lie in their own memory; every other region's
                // runs lie in the memory of the group that holds them, so it has no entry.
                region_memory: Map::new(
                    reg_dom.filter(|r: u8| self.topology.regions@[r as int].memory_spec().is_some()),
                    |r: u8| self.topology.regions@[r as int].memory_spec().unwrap(),
                ),
                region_cap: Map::new(
                    reg_dom,
                    |r: u8| self.topology.regions@[r as int].units_spec() as nat,
                ),
                cap_free: Map::new(
                    reg_dom,
                    |r: u8| self.topology.regions@[r as int].free_units_spec() as nat,
                ),
                // A region keeps no words of evictable or retired units: eviction is the
                // schedule's `Evict`, and retired bytes are the arena ledgers'.
                cap_evictable: Map::new(reg_dom, |r: u8| 0nat),
                cap_retiring: Map::new(reg_dom, |r: u8| 0nat),
            },
            sessions: SpecSessions {
                ostate: Map::new(
                    self.workload.owners.dom_spec(),
                    |_o: SpecOwner| SpecOwnerState::Live,
                ),
                ogroup: Map::new(
                    self.workload.owners.dom_spec(),
                    |o: SpecOwner| (o.0, self.workload.owners.map_view()[o].group),
                ),
                oslot: Map::new(
                    oslot_dom,
                    |o: SpecOwner| {
                        let r0 = self.store.blocks@[self.workload.owners.map_view()[o].slot as int].unwrap().runs@[0];
                        (r0.region, r0.first)
                    },
                ),
                owner_epoch: Map::new(
                    owner_epoch_dom,
                    |o: SpecOwner| self.topology.sessions.map_view()[o.0],
                ),
                table: Map::new(
                    table_dom,
                    |ocp: (SpecOwner, u8, u32)| {
                        let (o, cls, pos) = ocp;
                        match super::table_lookup_spec(self.workload.owners.map_view()[o].tables@[cls as int]@, pos) {
                            Some(super::Held::Private(bid)) => {
                                let r0 = self.store.blocks@[bid as int].unwrap().runs@[0];
                                SpecTableEntry::Private((r0.region, r0.first))
                            }
                            Some(super::Held::Shared(bid)) => {
                                let r0 = self.store.blocks@[bid as int].unwrap().runs@[0];
                                SpecTableEntry::Shared((r0.region, r0.first))
                            }
                            None => SpecTableEntry::Empty,
                        }
                    },
                ),
                cache: Map::new(
                    cache_dom,
                    |kr: (Key, u8)| {
                        let (k, r) = kr;
                        let dev = self.store.cache.map_view()[k].device@;
                        let d = choose|d: int|
                            0 <= d < dev.len() && ({
                                let bid = (#[trigger] dev[d]).0;
                                (bid as int) < self.store.blocks@.len()
                                    && self.store.blocks@[bid as int].is_some()
                                    && self.store.blocks@[bid as int].unwrap().runs@.len() > 0
                                    && self.store.blocks@[bid as int].unwrap().region_spec() == r
                            });
                        let bid = dev[d].0;
                        let r0 = self.store.blocks@[bid as int].unwrap().runs@[0];
                        (r0.region, r0.first)
                    },
                ),
                hcache: Map::new(
                    hcache_dom,
                    |k: Key| {
                        let bid = self.store.cache.map_view()[k].host.unwrap().0;
                        let r0 = self.store.blocks@[bid as int].unwrap().runs@[0];
                        (r0.region, r0.first)
                    },
                ),
                imported: Map::new(
                    imported_dom,
                    |u: SpecUnit| {
                        let i = choose|i: int| 0 <= i < self.handoffs.imported_sources.vals_spec().len()
                            && spec_block_live(self.store.blocks@, self.handoffs.imported_sources.vals_spec()[i])
                            && spec_block_first(self.store.blocks@, self.handoffs.imported_sources.vals_spec()[i]) == u;
                        self.handoffs.imported_sources.keys_spec()[i].client
                    },
                ),
                vis_d: Map::new(
                    cache_dom,
                    |kr: (Key, u8)| {
                        let (k, r) = kr;
                        let dev = self.store.cache.map_view()[k].device@;
                        let d = choose|d: int|
                            0 <= d < dev.len() && ({
                                let bid = (#[trigger] dev[d]).0;
                                (bid as int) < self.store.blocks@.len()
                                    && self.store.blocks@[bid as int].is_some()
                                    && self.store.blocks@[bid as int].unwrap().runs@.len() > 0
                                    && self.store.blocks@[bid as int].unwrap().region_spec() == r
                            });
                        dev[d].1
                    },
                ),
                vis_h: Map::new(
                    vis_h_dom,
                    |k: Key| self.store.cache.map_view()[k].host.unwrap().1,
                ),
                trial: Map::new(
                    self.topology.trial.dom_spec(),
                    |e: u64| if self.topology.trial.map_view()[e] { SpecTrial::Yes } else { SpecTrial::No },
                ),
                lent: self.handoffs.lends.dom_spec(),
            },
            in_flight: SpecInFlight {
                deferred: Set::<SpecDeferred>::empty(),
                copies: Set::<SpecCopy>::empty(),
                tasks: Set::<SpecTask>::empty(),
            },
            now: self.workload.now,
        }
    }

    /// Initial-state refinement theorem: an empty pool constructed by [`BufferPool::new`]
    /// satisfies [`spec::spec_init`], [`spec::spec_inv`], and all seven safety properties
    /// P1–P3, P5–P8 from [`super::spec`].
    pub(crate) proof fn lemma_new_refines_spec_safety(&self)
        requires
            self.inv(),
            self.topology.regions@.len() == 0,
            self.store.blocks@.len() == 0,
            self.workload.owners.keys_spec().len() == 0,
            self.store.cache.keys_spec().len() == 0,
            self.workload.now == 0,
        ensures
            spec::spec_init(self.spec_view()),
            spec::spec_inv(self.spec_view()),
            spec::spec_p1_isolation(self.spec_view()),
            spec::spec_p2_integrity(self.spec_view()),
            spec::spec_p3_conservation(self.spec_view()),
            spec::spec_p5_trial_visibility(self.spec_view()),
            spec::spec_p6_exactness(self.spec_view()),
            spec::spec_p7_capacity_identity(self.spec_view()),
            spec::spec_p8_copy_validity(self.spec_view()),
    {
        let s = self.spec_view();
        assert(s.units.member =~= Set::empty());
        assert(s.units.free =~= Set::empty());
        assert(s.units.held =~= Set::empty());
        assert(s.sessions.ogroup.dom() =~= Set::empty());
        assert(s.sessions.oslot.dom() =~= Set::empty());
        assert(s.sessions.table.dom() =~= Set::empty());
        assert(s.sessions.cache.dom() =~= Set::empty());
        assert(s.sessions.hcache.dom() =~= Set::empty());
        assert(s.units.valid.dom() =~= Set::empty());
        assert(s.sessions.vis_d.dom() =~= Set::empty());
        assert(s.topology.region_cap.dom() =~= Set::empty());
        assert(spec::spec_init(s));
        spec::lemma_spec_init_implies_inv(s);
        spec::lemma_spec_inv_implies_safety(s);
    }

    /// Helper: any unit in `blocks[bid].unwrap().runs` belongs to `spec_blocks_units(blocks)`.
    proof fn lemma_blocks_units_contains_block(blocks: Seq<Option<Block>>, bid: int, u: SpecUnit)
        requires
            0 <= bid < blocks.len(),
            blocks[bid].is_some(),
            spec_runs_units(blocks[bid].unwrap().runs@).contains(u),
        ensures
            spec_blocks_units(blocks).contains(u),
        decreases blocks.len(),
    {
        if bid < blocks.len() - 1 {
            let prefix = blocks.drop_last();
            assert(prefix[bid] == blocks[bid]);
            Self::lemma_blocks_units_contains_block(prefix, bid, u);
        } else {
            assert(blocks.last() == blocks[bid]);
        }
    }

    /// Helper: the first unit `(runs[0].region, runs[0].first)` of any live non-empty-runs block
    /// is one of its own units and is contained in `spec_blocks_units(self.store.blocks@)`.
    proof fn lemma_block_first_unit_in_held(&self, bid: usize)
        requires
            self.inv(),
            (bid as int) < self.store.blocks@.len(),
            self.store.blocks@[bid as int].is_some(),
            self.store.blocks@[bid as int].unwrap().runs@.len() > 0,
        ensures
            spec_runs_units(self.store.blocks@[bid as int].unwrap().runs@).contains(
                spec_block_first(self.store.blocks@, bid),
            ),
            ({
                let r0 = self.store.blocks@[bid as int].unwrap().runs@[0];
                spec_blocks_units(self.store.blocks@).contains((r0.region, r0.first))
            }),
    {
        let b = self.store.blocks@[bid as int].unwrap();
        let r0 = b.runs@[0];
        let u: SpecUnit = (r0.region, r0.first);
        self.lemma_block_runs_bounded(bid as int);
        lemma_runs_units_membership(b.runs@);
        assert(r0.count > 0);
        assert(r0.first as int <= u.1 as int && (u.1 as int) < r0.end_spec());
        assert(spec_runs_units(b.runs@).contains(u));
        Self::lemma_blocks_units_contains_block(self.store.blocks@, bid as int, u);
    }

    /// Every run of a live block ends within the `u32` unit index space.
    proof fn lemma_block_runs_bounded(&self, bid: int)
        requires
            self.inv(),
            0 <= bid < self.store.blocks@.len(),
            self.store.blocks@[bid].is_some(),
        ensures
            forall|k: int|
                0 <= k < self.store.blocks@[bid].unwrap().runs@.len()
                    ==> (#[trigger] self.store.blocks@[bid].unwrap().runs@[k]).end_spec()
                    <= u32::MAX as int + 1,
    {
        let b = self.store.blocks@[bid].unwrap();
        assert(b.wf(self.topology.regions@));
        assert forall|k: int| 0 <= k < b.runs@.len() implies
            (#[trigger] b.runs@[k]).end_spec() <= u32::MAX as int + 1
        by {
            let rk = b.runs@[k];
            assert(rk.wf(
                rk.region,
                self.topology.regions@[rk.region as int].span_spec().0,
                self.topology.regions@[rk.region as int].span_spec().1,
            ));
        };
    }

    /// Full P3 unit coverage (`free ∪ held == member`) isolated from the remaining conservation
    /// obligations so its `regions_covered` witness search stays well within the default rlimit.
    proof fn lemma_free_union_held_eq_member(&self)
        requires
            self.inv(),
        ensures
            self.spec_view().units.free.union(self.spec_view().units.held) =~= self.spec_view().units.member,
    {
        let s = self.spec_view();
        lemma_pool_regions_sets(self.topology.regions@);
        lemma_blocks_units_contained_and_disjoint(self.store.blocks@, self.topology.regions@);
        assert forall|u: SpecUnit| s.units.member.contains(u) implies s.units.free.contains(u) || s.units.held.contains(u) by {
            assert((u.0 as int) < self.topology.regions@.len());
            assert(self.topology.regions@[u.0 as int].member_set().contains(u.1 as int));
            if !s.units.free.contains(u) {
                assert(!self.topology.regions@[u.0 as int].free_set().contains(u.1 as int));
                assert(!super::runs_hold_unit(Seq::empty(), u.0, u.1 as int));
                let bid = choose|bid: int|
                    0 <= bid < self.store.blocks@.len()
                        && (#[trigger] self.store.blocks@[bid]).is_some()
                        && super::runs_hold_unit(self.store.blocks@[bid].unwrap().runs@, u.0, u.1 as int);
                let b = self.store.blocks@[bid].unwrap();
                let k = choose|k: int|
                    0 <= k < b.runs@.len()
                        && (#[trigger] b.runs@[k]).region == u.0
                        && b.runs@[k].unit_set().contains(u.1 as int);
                assert forall|m: int| 0 <= m < b.runs@.len() implies
                    (#[trigger] b.runs@[m]).end_spec() <= u32::MAX as int + 1
                by {
                    let rm = b.runs@[m];
                    assert(rm.wf(
                        rm.region,
                        self.topology.regions@[rm.region as int].span_spec().0,
                        self.topology.regions@[rm.region as int].span_spec().1,
                    ));
                };
                lemma_runs_units_membership(b.runs@);
                assert(spec_runs_units(b.runs@).contains(u));
                Self::lemma_blocks_units_contains_block(self.store.blocks@, bid, u);
            }
        };
    }

    /// Concrete-to-abstract invariant bridge: for every reachable [`BufferPool`] satisfying
    /// [`BufferPool::inv`], its [`BufferPool::spec_view`] obeys [`spec_kv_conserved`], full P3
    /// conservation ([`spec::spec_p3_conservation`]), exact P7 capacity identity
    /// ([`spec::spec_p7_capacity_identity`]), plus concrete P8 fill-copy disjointness and sorted
    /// owner tables. Invoked by every [`crate::Machine::take`].
    pub proof fn lemma_inv_refines_spec_conservation(&self)
        requires
            self.inv(),
        ensures
            spec_kv_conserved(self.spec_view()),
            spec::spec_p3_conservation(self.spec_view()),
            spec::spec_p7_capacity_identity(self.spec_view()),
            self.fill_copies_disjoint_spec(),
            self.owner_tables_sorted_spec(),
            self.spec_view().now == self.now_spec(),
    {
        let s = self.spec_view();
        lemma_region_id_set_membership(self.topology.regions@.len());
        lemma_pool_regions_sets(self.topology.regions@);
        lemma_blocks_units_contained_and_disjoint(self.store.blocks@, self.topology.regions@);
        self.lemma_free_union_held_eq_member();

        assert forall|r: u8| #[trigger] s.topology.region_cap.dom().contains(r) implies {
            &&& spec::spec_region_units(s.units.member, r).len() == s.topology.region_cap[r]
            &&& spec::spec_free_in(s, r).len() == s.topology.cap_free[r]
            &&& spec::spec_free_in(s, r).len() + spec::spec_held_in(s, r).len()
                == s.topology.region_cap[r]
        } by {
            let reg = self.topology.regions@[r as int];
            lemma_region_units_props(reg, r);
            let ff = spec::spec_free_in(s, r);
            let fh = spec::spec_held_in(s, r);
            let fm = spec::spec_region_units(s.units.member, r);
            assert(ff =~= spec_region_free_units(reg));
            assert(fm =~= spec_region_member_units(reg));
            assert(ff.disjoint(fh));
            assert(ff.union(fh) =~= fm);
            vstd::set_lib::lemma_set_disjoint_lens(ff, fh);
        };

        assert forall|k: Key, r: u8| #[trigger] s.sessions.cache.dom().contains((k, r)) implies {
            let u = s.sessions.cache[(k, r)];
            &&& s.units.unit_region.dom().contains(u) && s.units.unit_region[u] == r
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
            &&& s.units.valid.dom().contains(u)
        } by {
            assert(self.store.cache.keys_spec().subrange(0, self.store.cache.keys_spec().len() as int) =~= self.store.cache.keys_spec());
            assert(self.store.cache.vals_spec().subrange(0, self.store.cache.vals_spec().len() as int) =~= self.store.cache.vals_spec());
            lemma_all_cache_dom_member(&self.store.cache, self.store.cache.keys_spec().len() as int, self.store.blocks@, (k, r));
            let dev = self.store.cache.map_view()[k].device@;
            let d = choose|d: int|
                0 <= d < dev.len() && ({
                    let bid = (#[trigger] dev[d]).0;
                    (bid as int) < self.store.blocks@.len()
                        && self.store.blocks@[bid as int].is_some()
                        && self.store.blocks@[bid as int].unwrap().runs@.len() > 0
                        && self.store.blocks@[bid as int].unwrap().region_spec() == r
                });
            let bid = dev[d].0;
            self.lemma_block_first_unit_in_held(bid);
            self.lemma_first_region(bid);
        };

        assert forall|k: Key| #[trigger] s.sessions.hcache.dom().contains(k) implies {
            let u = s.sessions.hcache[k];
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
            &&& s.units.valid.dom().contains(u)
        } by {
            let bid = self.store.cache.map_view()[k].host.unwrap().0;
            self.lemma_block_first_unit_in_held(bid);
        };

        assert forall|o: SpecOwner| #[trigger] s.sessions.oslot.dom().contains(o) implies {
            let u = s.sessions.oslot[o];
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
        } by {
            let bid = self.workload.owners.map_view()[o].slot;
            self.lemma_block_first_unit_in_held(bid);
        };

        assert forall|o: SpecOwner, cls: u8, pos: u32|
            #[trigger] s.sessions.table.dom().contains((o, cls, pos)) implies match s.sessions.table[(o, cls, pos)] {
                SpecTableEntry::Empty => true,
                SpecTableEntry::Private(u) | SpecTableEntry::Shared(u) => {
                    &&& s.units.held.contains(u)
                    &&& !s.units.free.contains(u)
                    &&& s.units.valid.dom().contains(u)
                }
            }
        by {
            assert(self.workload.owners.keys_spec().subrange(0, self.workload.owners.keys_spec().len() as int) =~= self.workload.owners.keys_spec());
            assert(self.workload.owners.vals_spec().subrange(0, self.workload.owners.vals_spec().len() as int) =~= self.workload.owners.vals_spec());
            lemma_all_tables_dom_member(&self.workload.owners, self.workload.owners.keys_spec().len() as int, self.store.blocks@, (o, cls, pos));
            match super::table_lookup_spec(self.workload.owners.map_view()[o].tables@[cls as int]@, pos) {
                Some(super::Held::Private(bid)) | Some(super::Held::Shared(bid)) => {
                    self.lemma_block_first_unit_in_held(bid);
                }
                None => {}
            }
        };
    }
}

// ============================================================================
// P1 isolation and P2 integrity of the projection
// ============================================================================
//
// The projection names each live block by its first unit `(runs[0].region, runs[0].first)`
// (`spec_block_first`). Live blocks have disjoint runs (`blocks_disjoint`), so that naming is
// injective, and every spec-level holder of a unit is a concrete holder of the one block it
// names. The per-block holder counts of `block_roles_ok_fields` (`sl + pr + cw + gp <= 1`, a
// private block has no cache or pin holder, `cr <= 1`) then give the spec's exclusivity clauses.

/// P2 (Integrity) of `s` apart from its pin clause (every `Shared` owner-table entry names a
/// cached unit valid in the memory the pinned run lies in, [`spec::spec_lies_in`]): each device- and host-cache unit belongs to one
/// key (and one region), is held and not free, is neither private nor a copy target, and is valid
/// (a device-cache unit in at least one memory); deferred work holds its units until due.
pub open spec fn spec_p2_integrity_except_pins(s: SpecPoolState) -> bool {
    &&& forall|k1: Key, r1: u8, k2: Key, r2: u8|
        #![trigger s.sessions.cache[(k1, r1)], s.sessions.cache[(k2, r2)]]
        s.sessions.cache.dom().contains((k1, r1)) && s.sessions.cache.dom().contains((k2, r2))
            && s.sessions.cache[(k1, r1)] == s.sessions.cache[(k2, r2)]
            ==> k1 == k2 && r1 == r2
    &&& forall|k1: Key, k2: Key|
        #![trigger s.sessions.hcache[k1], s.sessions.hcache[k2]]
        s.sessions.hcache.dom().contains(k1) && s.sessions.hcache.dom().contains(k2)
            && s.sessions.hcache[k1] == s.sessions.hcache[k2]
            ==> k1 == k2
    &&& forall|k: Key, r: u8|
        #[trigger] s.sessions.cache.dom().contains((k, r)) ==> {
            let u = s.sessions.cache[(k, r)];
            &&& s.units.unit_region.dom().contains(u) && s.units.unit_region[u] == r
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
            &&& !spec::spec_is_private_table(s, u)
            &&& !spec::spec_is_copy_target(s, u)
            &&& s.units.valid.dom().contains(u) && !s.units.valid[u].is_empty()
        }
    &&& forall|k: Key|
        #[trigger] s.sessions.hcache.dom().contains(k) ==> {
            let u = s.sessions.hcache[k];
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
            &&& !spec::spec_is_private_table(s, u)
            &&& !spec::spec_is_copy_target(s, u)
            &&& s.units.valid.dom().contains(u)
        }
    &&& forall|d: SpecDeferred|
        #[trigger] s.in_flight.deferred.contains(d) ==> {
            forall|u: SpecUnit| #[trigger] d.units.contains(u) ==> s.units.held.contains(u) && !s.units.free.contains(u)
        }
}

/// P2's pin clause apart from validity: every `Shared` owner-table entry names a cached unit,
/// and its owner's group has a memory.
pub open spec fn spec_p2_pins_except_validity(s: SpecPoolState) -> bool {
    forall|o: SpecOwner, c: u8, p: u32|
        #[trigger] s.sessions.table.dom().contains((o, c, p)) ==> match s.sessions.table[(o, c, p)] {
            SpecTableEntry::Shared(u) => {
                &&& (spec::spec_is_cached(s, u)
                    || (s.sessions.imported.dom().contains(u) && s.sessions.imported[u] == o.0))
                &&& s.sessions.ogroup.dom().contains(o)
                &&& s.topology.group_memory.dom().contains(s.sessions.ogroup[o])
            }
            _ => true,
        }
}

/// Whether `bid` names a live block with at least one run, the blocks the projection shows.
pub(crate) open spec fn spec_block_live(blocks: Seq<Option<Block>>, bid: BlockId) -> bool {
    &&& (bid as int) < blocks.len()
    &&& blocks[bid as int].is_some()
    &&& blocks[bid as int].unwrap().runs@.len() > 0
}

/// The unit that names block `bid` in the projection: the first unit of its first run.
pub(crate) open spec fn spec_block_first(blocks: Seq<Option<Block>>, bid: BlockId) -> SpecUnit {
    let r0 = blocks[bid as int].unwrap().runs@[0];
    (r0.region, r0.first)
}

/// Two distinct indices' contributions sum to at most `seq_sum`, in either order.
proof fn lemma_seq_sum_two_any<V>(s: Seq<V>, i: int, j: int, f: spec_fn(V) -> nat)
    requires
        0 <= i < s.len(),
        0 <= j < s.len(),
        i != j,
    ensures
        f(s[i]) + f(s[j]) <= seq_sum(s, f),
{
    if i < j {
        lemma_seq_sum_two_at(s, i, j, f);
    } else {
        lemma_seq_sum_two_at(s, j, i, f);
    }
}

/// The weight of one key's value in a well-formed dense map is bounded by the sum over its values.
proof fn lemma_dense_sum_at<K: TableKey, V>(m: &DenseMap<K, V>, k: K, f: spec_fn(V) -> nat)
    requires
        m.wf(),
        m.dom_spec().contains(k),
    ensures
        f(m.map_view()[k]) <= seq_sum(m.vals_spec(), f),
{
    m.lemma_wf_lens();
    assert(m.keys_spec().contains(k));
    let i = choose|i: int| 0 <= i < m.keys_spec().len() && m.keys_spec()[i] == k;
    m.lemma_map_view_at(i);
    lemma_seq_sum_at(m.vals_spec(), i, f);
}

/// The weights of two distinct keys' values in a well-formed dense map sum to at most the sum
/// over its values: distinct keys sit at distinct dense indices.
proof fn lemma_dense_sum_two<K: TableKey, V>(
    m: &DenseMap<K, V>,
    k1: K,
    k2: K,
    f: spec_fn(V) -> nat,
)
    requires
        m.wf(),
        m.dom_spec().contains(k1),
        m.dom_spec().contains(k2),
        k1 != k2,
    ensures
        f(m.map_view()[k1]) + f(m.map_view()[k2]) <= seq_sum(m.vals_spec(), f),
{
    m.lemma_wf_lens();
    assert(m.keys_spec().contains(k1));
    assert(m.keys_spec().contains(k2));
    let i = choose|i: int| 0 <= i < m.keys_spec().len() && m.keys_spec()[i] == k1;
    let j = choose|j: int| 0 <= j < m.keys_spec().len() && m.keys_spec()[j] == k2;
    m.lemma_map_view_at(i);
    m.lemma_map_view_at(j);
    lemma_seq_sum_two_any(m.vals_spec(), i, j, f);
}

/// The index of `pos` in a sorted owner table that holds it: the entry `table_lookup_spec`
/// reads, since sorted positions are distinct.
proof fn lemma_table_index(t: Seq<(u32, Held)>, pos: u32) -> (i: int)
    requires
        super::table_sorted(t),
        super::table_lookup_spec(t, pos).is_some(),
    ensures
        0 <= i < t.len(),
        t[i].0 == pos,
        super::table_lookup_spec(t, pos) == Some(t[i].1),
{
    let i = choose|i: int| 0 <= i < t.len() && (#[trigger] t[i]).0 == pos;
    assert forall|j: int| 0 <= j < t.len() && (#[trigger] t[j]).0 == pos implies j == i by {
        if j < i {
            assert(t[j].0 < t[i].0);
        } else if j > i {
            assert(t[i].0 < t[j].0);
        }
    };
    i
}

/// Private references to `bid` in one owner table: one per position that holds it privately.
proof fn lemma_table_priv_refs(t: Seq<(u32, Held)>, p1: u32, p2: u32, bid: BlockId)
    requires
        super::table_sorted(t),
        super::table_lookup_spec(t, p1) == Some(Held::Private(bid)),
        super::table_lookup_spec(t, p2) == Some(Held::Private(bid)),
    ensures
        super::owner_table_priv_refs(t, bid) >= if p1 == p2 { 1nat } else { 2nat },
{
    let f = super::f_held_priv_refs(bid);
    let i1 = lemma_table_index(t, p1);
    let i2 = lemma_table_index(t, p2);
    assert(f(t[i1]) == 1nat);
    if p1 == p2 {
        lemma_seq_sum_at(t, i1, f);
    } else {
        assert(f(t[i2]) == 1nat);
        lemma_seq_sum_two_any(t, i1, i2, f);
    }
}

/// Private references to `bid` in one owner: one per `(class, position)` that holds it privately.
proof fn lemma_owner_priv_refs(ow: Owner, c1: u8, p1: u32, c2: u8, p2: u32, bid: BlockId)
    requires
        (c1 as int) < ow.tables@.len(),
        (c2 as int) < ow.tables@.len(),
        super::table_sorted(ow.tables@[c1 as int]@),
        super::table_sorted(ow.tables@[c2 as int]@),
        super::table_lookup_spec(ow.tables@[c1 as int]@, p1) == Some(Held::Private(bid)),
        super::table_lookup_spec(ow.tables@[c2 as int]@, p2) == Some(Held::Private(bid)),
    ensures
        super::owner_priv_refs(ow, bid) >= if c1 == c2 && p1 == p2 { 1nat } else { 2nat },
{
    let f = super::f_owner_table_priv_refs(bid);
    if c1 == c2 {
        lemma_table_priv_refs(ow.tables@[c1 as int]@, p1, p2, bid);
        lemma_seq_sum_at(ow.tables@, c1 as int, f);
    } else {
        lemma_table_priv_refs(ow.tables@[c1 as int]@, p1, p1, bid);
        lemma_table_priv_refs(ow.tables@[c2 as int]@, p2, p2, bid);
        lemma_seq_sum_two_any(ow.tables@, c1 as int, c2 as int, f);
    }
}

/// A position holding `bid` shared is a shared reference to `bid` in its owner.
proof fn lemma_owner_shared_ref(ow: Owner, c: u8, p: u32, bid: BlockId)
    requires
        (c as int) < ow.tables@.len(),
        super::table_sorted(ow.tables@[c as int]@),
        super::table_lookup_spec(ow.tables@[c as int]@, p) == Some(Held::Shared(bid)),
    ensures
        super::owner_shared_refs(ow, bid) >= 1,
{
    let t = ow.tables@[c as int]@;
    let i = lemma_table_index(t, p);
    lemma_seq_sum_at(t, i, super::f_held_shared_refs(bid));
    lemma_seq_sum_at(ow.tables@, c as int, super::f_owner_table_shared_refs(bid));
}

/// A nonzero mask has a member in its `bits_set_below` set: the highest set bit below `n`.
proof fn lemma_bits_member(mask: u64, n: nat) -> (m: u8)
    requires
        n <= 64,
        (mask & Memories::low_bits(n as u8)) != 0,
    ensures
        (m as nat) < n,
        Memories::bits_set_below(mask, n).contains(m),
    decreases n,
{
    if n == 0 {
        let z = Memories::low_bits(0);
        assert(Memories::low_bits(0) == 0u64) by (bit_vector);
        assert((mask & z) == 0u64) by (bit_vector)
            requires
                z == 0u64,
        ;
        0
    } else {
        let top = (n - 1) as u8;
        let bit: u64 = 1u64 << (top as u64);
        let cur = Memories::low_bits(top);
        let next = Memories::low_bits(n as u8);
        assert(next == (cur | bit)) by (bit_vector)
            requires
                top < 64,
                bit == (1u64 << (top as u64)),
                cur == sub(1u64 << (top as u64), 1u64),
                next == (if top + 1 >= 64 {
                    u64::MAX
                } else {
                    sub(1u64 << ((top + 1) as u64), 1u64)
                }),
        ;
        if (mask & bit) != 0 {
            top
        } else {
            assert((mask & cur) != 0u64) by (bit_vector)
                requires
                    (mask & next) != 0u64,
                    next == (cur | bit),
                    (mask & bit) == 0u64,
            ;
            lemma_bits_member(mask, (n - 1) as nat)
        }
    }
}

/// The memory set of the single memory `m` holds exactly `m` among the memories below `n`.
proof fn lemma_one_bits_below(m: u8, n: nat)
    requires
        m < 64,
        n <= 64,
    ensures
        Memories::bits_set_below(1u64 << (m as u64), n)
            =~= (if (m as nat) < n { set![m] } else { Set::empty() }),
    decreases n,
{
    if n > 0 {
        lemma_one_bits_below(m, (n - 1) as nat);
        let j = (n - 1) as u8;
        let mm = m as u64;
        let jj = j as u64;
        // The single bit `m` is the only bit set in the mask.
        assert(((1u64 << mm) & (1u64 << jj)) != 0u64 <==> mm == jj) by (bit_vector)
            requires
                mm < 64,
                jj < 64,
        ;
    }
}

/// A validity that names a memory has a nonempty memory set.
proof fn lemma_validity_nonempty(v: Validity)
    requires
        v.nonempty_spec(),
    ensures
        !v.to_set_spec().is_empty(),
{
    let mask = match v {
        Validity::Everywhere => u64::MAX,
        Validity::In(valid) => valid.0,
    };
    let all = Memories::low_bits(64);
    assert(all == u64::MAX);
    assert((mask & all) != 0u64) by (bit_vector)
        requires
            mask != 0u64,
            all == u64::MAX,
    ;
    let m = lemma_bits_member(mask, 64);
    assert(v.to_set_spec().contains(m));
}

impl BufferPool {
    /// Slot references to `bid` across the pool's owners (`sl` of `block_roles_ok_fields`).
    spec fn spec_slot_refs(&self, bid: BlockId) -> nat {
        seq_sum(self.workload.owners.vals_spec(), super::f_owner_slot_refs(bid))
    }

    /// Private owner-table references to `bid` (`pr`).
    spec fn spec_priv_refs(&self, bid: BlockId) -> nat {
        seq_sum(self.workload.owners.vals_spec(), super::f_owner_priv_refs(bid))
    }

    /// Shared (pinning) owner-table references to `bid` (`sh`).
    spec fn spec_shared_refs(&self, bid: BlockId) -> nat {
        seq_sum(self.workload.owners.vals_spec(), super::f_owner_shared_refs(bid))
    }

    /// Device-cache references to `bid` (`cd`).
    spec fn spec_device_refs(&self, bid: BlockId) -> nat {
        seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(bid))
    }

    /// Host-cache references to `bid` (`ch`).
    spec fn spec_host_refs(&self, bid: BlockId) -> nat {
        seq_sum(self.store.cache.vals_spec(), super::f_entry_host_refs(bid))
    }

    /// The role exclusivity `roles_inv` keeps for `bid`: at most one private holder (slot or
    /// table), none of them beside a cache or pin holder, and at most one cache holder.
    proof fn lemma_block_roles(&self, bid: BlockId)
        requires
            self.inv(),
        ensures
            self.spec_slot_refs(bid) + self.spec_priv_refs(bid) <= 1,
            self.spec_slot_refs(bid) + self.spec_priv_refs(bid) > 0 ==> {
                &&& self.spec_device_refs(bid) + self.spec_host_refs(bid) == 0
                &&& self.spec_shared_refs(bid) == 0
            },
            self.spec_device_refs(bid) + self.spec_host_refs(bid) <= 1,
    {
        assert(super::block_roles_ok_fields(
            self.store.cache.vals_spec(),
            self.workload.owners.vals_spec(),
            self.workload.groups.vals_spec(),
            self.store.holds.vals_spec(),
            self.workload.copies.vals_spec(),
            self.handoffs.imported_sources.vals_spec(),
            self._ghost_held@,
            self._ghost_priv@,
            self._ghost_commit@,
            bid,
        ));
    }

    /// A unit lies in the runs of at most one live block (`blocks_disjoint`).
    proof fn lemma_unit_block_unique(&self, b1: int, b2: int, u: SpecUnit)
        requires
            self.inv(),
            0 <= b1 < self.store.blocks@.len(),
            0 <= b2 < self.store.blocks@.len(),
            self.store.blocks@[b1].is_some(),
            self.store.blocks@[b2].is_some(),
            spec_runs_units(self.store.blocks@[b1].unwrap().runs@).contains(u),
            spec_runs_units(self.store.blocks@[b2].unwrap().runs@).contains(u),
        ensures
            b1 == b2,
    {
        if b1 != b2 {
            let runs1 = self.store.blocks@[b1].unwrap().runs@;
            let runs2 = self.store.blocks@[b2].unwrap().runs@;
            self.lemma_block_runs_bounded(b1);
            self.lemma_block_runs_bounded(b2);
            lemma_runs_units_membership(runs1);
            lemma_runs_units_membership(runs2);
            let k1 = choose|k: int|
                0 <= k < runs1.len()
                    && (#[trigger] runs1[k]).region == u.0
                    && runs1[k].first as int <= u.1 as int
                    && (u.1 as int) < runs1[k].end_spec();
            let k2 = choose|k: int|
                0 <= k < runs2.len()
                    && (#[trigger] runs2[k]).region == u.0
                    && runs2[k].first as int <= u.1 as int
                    && (u.1 as int) < runs2[k].end_spec();
            assert(runs1[k1].unit_set().contains(u.1 as int));
            assert(runs2[k2].unit_set().contains(u.1 as int));
            assert(self.store.blocks@[b1].unwrap().runs@[k1].unit_set().disjoint(
                self.store.blocks@[b2].unwrap().runs@[k2].unit_set(),
            ));
        }
    }

    /// The projection's naming of live blocks by their first unit is injective.
    proof fn lemma_first_injective(&self, b1: BlockId, b2: BlockId)
        requires
            self.inv(),
            spec_block_live(self.store.blocks@, b1),
            spec_block_live(self.store.blocks@, b2),
            spec_block_first(self.store.blocks@, b1) == spec_block_first(self.store.blocks@, b2),
        ensures
            b1 == b2,
    {
        self.lemma_block_first_unit_in_held(b1);
        self.lemma_block_first_unit_in_held(b2);
        self.lemma_unit_block_unique(b1 as int, b2 as int, spec_block_first(self.store.blocks@, b1));
    }

    /// The projected validity of a live block's first unit is that block's own validity.
    proof fn lemma_first_valid(&self, b: BlockId)
        requires
            self.inv(),
            spec_block_live(self.store.blocks@, b),
        ensures
            self.spec_view().units.valid.dom().contains(spec_block_first(self.store.blocks@, b)),
            self.spec_view().units.valid[spec_block_first(self.store.blocks@, b)]
                == self.store.blocks@[b as int].unwrap().valid.to_set_spec(),
    {
        let u = spec_block_first(self.store.blocks@, b);
        self.lemma_block_first_unit_in_held(b);
        assert(0 <= b < self.store.blocks@.len()
            && (#[trigger] self.store.blocks@[b as int]).is_some()
            && spec_runs_units(self.store.blocks@[b as int].unwrap().runs@).contains(u));
        let bid = choose|bid: int|
            0 <= bid < self.store.blocks@.len()
                && (#[trigger] self.store.blocks@[bid]).is_some()
                && spec_runs_units(self.store.blocks@[bid].unwrap().runs@).contains(u);
        self.lemma_unit_block_unique(bid, b as int, u);
    }

    /// The projected region of a live block's first unit is the region the block lies in.
    proof fn lemma_first_region(&self, b: BlockId)
        requires
            self.inv(),
            spec_block_live(self.store.blocks@, b),
        ensures
            self.spec_view().units.unit_region.dom().contains(spec_block_first(self.store.blocks@, b)),
            self.spec_view().units.unit_region[spec_block_first(self.store.blocks@, b)]
                == self.store.blocks@[b as int].unwrap().region_spec(),
    {
        let u = spec_block_first(self.store.blocks@, b);
        self.lemma_block_first_unit_in_held(b);
        assert(0 <= b < self.store.blocks@.len()
            && (#[trigger] self.store.blocks@[b as int]).is_some()
            && spec_runs_units(self.store.blocks@[b as int].unwrap().runs@).contains(u));
        let bid = choose|bid: int|
            0 <= bid < self.store.blocks@.len()
                && (#[trigger] self.store.blocks@[bid]).is_some()
                && spec_runs_units(self.store.blocks@[bid].unwrap().runs@).contains(u);
        self.lemma_unit_block_unique(bid, b as int, u);
    }

    /// The block behind a projected owner-table entry, and the table position that holds it.
    proof fn lemma_table_block(&self, o: SpecOwner, c: u8, p: u32) -> (bid: BlockId)
        requires
            self.inv(),
            self.spec_view().sessions.table.dom().contains((o, c, p)),
        ensures
            self.workload.owners.dom_spec().contains(o),
            (c as int) < self.workload.owners.map_view()[o].tables@.len(),
            spec_block_live(self.store.blocks@, bid),
            match self.spec_view().sessions.table[(o, c, p)] {
                SpecTableEntry::Private(u) => {
                    &&& u == spec_block_first(self.store.blocks@, bid)
                    &&& super::table_lookup_spec(self.workload.owners.map_view()[o].tables@[c as int]@, p)
                        == Some(Held::Private(bid))
                }
                SpecTableEntry::Shared(u) => {
                    &&& u == spec_block_first(self.store.blocks@, bid)
                    &&& super::table_lookup_spec(self.workload.owners.map_view()[o].tables@[c as int]@, p)
                        == Some(Held::Shared(bid))
                }
                SpecTableEntry::Empty => false,
            },
    {
        assert(self.workload.owners.keys_spec().subrange(0, self.workload.owners.keys_spec().len() as int) =~= self.workload.owners.keys_spec());
        assert(self.workload.owners.vals_spec().subrange(0, self.workload.owners.vals_spec().len() as int) =~= self.workload.owners.vals_spec());
        lemma_all_tables_dom_member(&self.workload.owners, self.workload.owners.keys_spec().len() as int, self.store.blocks@, (o, c, p));
        match super::table_lookup_spec(self.workload.owners.map_view()[o].tables@[c as int]@, p) {
            Some(Held::Private(b)) => b,
            Some(Held::Shared(b)) => b,
            None => 0,
        }
    }

    /// The block behind a projected device-cache entry, valid somewhere and referenced by the
    /// entry's key.
    proof fn lemma_cache_block(&self, k: Key, r: u8) -> (bid: BlockId)
        requires
            self.inv(),
            self.spec_view().sessions.cache.dom().contains((k, r)),
        ensures
            self.store.cache.dom_spec().contains(k),
            spec_block_live(self.store.blocks@, bid),
            self.spec_view().sessions.cache[(k, r)] == spec_block_first(self.store.blocks@, bid),
            self.store.blocks@[bid as int].unwrap().region_spec() == r,
            self.store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
            super::entry_device_refs(self.store.cache.map_view()[k], bid) >= 1,
            // The projected visibility is the maker of that block's device copy.
            exists|d: int|
                0 <= d < self.store.cache.map_view()[k].device@.len()
                    && (#[trigger] self.store.cache.map_view()[k].device@[d]).0 == bid
                    && self.spec_view().sessions.vis_d[(k, r)] == self.store.cache.map_view()[k].device@[d].1,
    {
        assert(self.store.cache.keys_spec().subrange(0, self.store.cache.keys_spec().len() as int) =~= self.store.cache.keys_spec());
        assert(self.store.cache.vals_spec().subrange(0, self.store.cache.vals_spec().len() as int) =~= self.store.cache.vals_spec());
        lemma_all_cache_dom_member(&self.store.cache, self.store.cache.keys_spec().len() as int, self.store.blocks@, (k, r));
        let dev = self.store.cache.map_view()[k].device@;
        let d = choose|d: int|
            0 <= d < dev.len() && ({
                let bid = (#[trigger] dev[d]).0;
                (bid as int) < self.store.blocks@.len()
                    && self.store.blocks@[bid as int].is_some()
                    && self.store.blocks@[bid as int].unwrap().runs@.len() > 0
                    && self.store.blocks@[bid as int].unwrap().region_spec() == r
            });
        let bid = dev[d].0;
        lemma_seq_sum_at(dev, d, super::f_device_refs(bid));

        // `cache_entries_wf` speaks of the dense value sequence; find the key's index in it.
        self.store.cache.lemma_wf_lens();
        assert(self.store.cache.keys_spec().contains(k));
        let ci = choose|i: int| 0 <= i < self.store.cache.keys_spec().len() && self.store.cache.keys_spec()[i] == k;
        self.store.cache.lemma_map_view_at(ci);
        assert(self.store.cache.vals_spec()[ci].device@[d].0 == bid);
        assert(self.spec_view().sessions.vis_d[(k, r)] == dev[d].1);
        bid
    }

    /// The block behind a projected host-cache entry, referenced by the entry's key.
    proof fn lemma_hcache_block(&self, k: Key) -> (bid: BlockId)
        requires
            self.inv(),
            self.spec_view().sessions.hcache.dom().contains(k),
        ensures
            self.store.cache.dom_spec().contains(k),
            spec_block_live(self.store.blocks@, bid),
            self.spec_view().sessions.hcache[k] == spec_block_first(self.store.blocks@, bid),
            super::entry_host_refs(self.store.cache.map_view()[k], bid) >= 1,
    {
        self.store.cache.map_view()[k].host.unwrap().0
    }

    /// The pool has at least one (and at most one, by `roles_inv`) private holder at a position
    /// `(o1, c1, p1)`, and two when a second distinct position also holds `bid` privately.
    proof fn lemma_priv_refs_pair(
        &self,
        o1: SpecOwner,
        c1: u8,
        p1: u32,
        o2: SpecOwner,
        c2: u8,
        p2: u32,
        bid: BlockId,
    )
        requires
            self.inv(),
            self.workload.owners.dom_spec().contains(o1),
            self.workload.owners.dom_spec().contains(o2),
            (c1 as int) < self.workload.owners.map_view()[o1].tables@.len(),
            (c2 as int) < self.workload.owners.map_view()[o2].tables@.len(),
            super::table_lookup_spec(self.workload.owners.map_view()[o1].tables@[c1 as int]@, p1)
                == Some(Held::Private(bid)),
            super::table_lookup_spec(self.workload.owners.map_view()[o2].tables@[c2 as int]@, p2)
                == Some(Held::Private(bid)),
        ensures
            self.spec_priv_refs(bid) >= if o1 == o2 && c1 == c2 && p1 == p2 { 1nat } else { 2nat },
    {
        let f = super::f_owner_priv_refs(bid);
        let ow1 = self.workload.owners.map_view()[o1];
        let ow2 = self.workload.owners.map_view()[o2];
        assert(super::table_sorted(ow1.tables@[c1 as int]@));
        assert(super::table_sorted(ow2.tables@[c2 as int]@));
        if o1 == o2 {
            lemma_owner_priv_refs(ow1, c1, p1, c2, p2, bid);
            lemma_dense_sum_at(&self.workload.owners, o1, f);
        } else {
            lemma_owner_priv_refs(ow1, c1, p1, c1, p1, bid);
            lemma_owner_priv_refs(ow2, c2, p2, c2, p2, bid);
            lemma_dense_sum_two(&self.workload.owners, o1, o2, f);
        }
    }

    /// A position holding `bid` shared is a pinning reference to `bid`.
    proof fn lemma_shared_ref(&self, o: SpecOwner, c: u8, p: u32, bid: BlockId)
        requires
            self.inv(),
            self.workload.owners.dom_spec().contains(o),
            (c as int) < self.workload.owners.map_view()[o].tables@.len(),
            super::table_lookup_spec(self.workload.owners.map_view()[o].tables@[c as int]@, p)
                == Some(Held::Shared(bid)),
        ensures
            self.spec_shared_refs(bid) >= 1,
    {
        assert(super::table_sorted(self.workload.owners.map_view()[o].tables@[c as int]@));
        lemma_owner_shared_ref(self.workload.owners.map_view()[o], c, p, bid);
        lemma_dense_sum_at(&self.workload.owners, o, super::f_owner_shared_refs(bid));
    }

    /// P1 table clause: a unit held privately at two positions is one position, and a unit held
    /// privately is not held shared anywhere.
    proof fn lemma_spec_table_pair_isolated(
        &self,
        o1: SpecOwner,
        c1: u8,
        p1: u32,
        o2: SpecOwner,
        c2: u8,
        p2: u32,
    )
        requires
            self.inv(),
            self.spec_view().sessions.table.dom().contains((o1, c1, p1)),
            self.spec_view().sessions.table.dom().contains((o2, c2, p2)),
        ensures
            match (self.spec_view().sessions.table[(o1, c1, p1)], self.spec_view().sessions.table[(o2, c2, p2)]) {
                (SpecTableEntry::Private(u1), SpecTableEntry::Private(u2)) =>
                    u1 == u2 ==> (o1 == o2 && c1 == c2 && p1 == p2),
                (SpecTableEntry::Private(u1), SpecTableEntry::Shared(u2)) => u1 != u2,
                _ => true,
            },
    {
        let s = self.spec_view();
        let b1 = self.lemma_table_block(o1, c1, p1);
        let b2 = self.lemma_table_block(o2, c2, p2);
        match (s.sessions.table[(o1, c1, p1)], s.sessions.table[(o2, c2, p2)]) {
            (SpecTableEntry::Private(u1), SpecTableEntry::Private(u2)) => {
                if u1 == u2 {
                    self.lemma_first_injective(b1, b2);
                    self.lemma_priv_refs_pair(o1, c1, p1, o2, c2, p2, b1);
                    self.lemma_block_roles(b1);
                }
            }
            (SpecTableEntry::Private(u1), SpecTableEntry::Shared(u2)) => {
                if u1 == u2 {
                    self.lemma_first_injective(b1, b2);
                    self.lemma_priv_refs_pair(o1, c1, p1, o1, c1, p1, b1);
                    self.lemma_shared_ref(o2, c2, p2, b1);
                    self.lemma_block_roles(b1);
                }
            }
            _ => {}
        }
    }

    /// P1 slot clause: two owners never project the same slot unit.
    proof fn lemma_spec_oslot_injective(&self, o1: SpecOwner, o2: SpecOwner)
        requires
            self.inv(),
            self.spec_view().sessions.oslot.dom().contains(o1),
            self.spec_view().sessions.oslot.dom().contains(o2),
            self.spec_view().sessions.oslot[o1] == self.spec_view().sessions.oslot[o2],
        ensures
            o1 == o2,
    {
        let b1 = self.workload.owners.map_view()[o1].slot;
        let b2 = self.workload.owners.map_view()[o2].slot;
        self.lemma_first_injective(b1, b2);
        if o1 != o2 {
            lemma_dense_sum_two(&self.workload.owners, o1, o2, super::f_owner_slot_refs(b1));
            self.lemma_block_roles(b1);
        }
    }

    /// A privately held projected unit names a block with a private (slot or table) holder.
    proof fn lemma_spec_private_unit_block(&self, u: SpecUnit) -> (b: BlockId)
        requires
            self.inv(),
            spec::spec_is_private_table(self.spec_view(), u),
        ensures
            spec_block_live(self.store.blocks@, b),
            spec_block_first(self.store.blocks@, b) == u,
            self.spec_slot_refs(b) + self.spec_priv_refs(b) > 0,
    {
        let s = self.spec_view();
        if exists|o: SpecOwner| #[trigger] s.sessions.oslot.dom().contains(o) && s.sessions.oslot[o] == u {
            let o = choose|o: SpecOwner| #[trigger] s.sessions.oslot.dom().contains(o) && s.sessions.oslot[o] == u;
            let b = self.workload.owners.map_view()[o].slot;
            lemma_dense_sum_at(&self.workload.owners, o, super::f_owner_slot_refs(b));
            b
        } else {
            let (o, c, p) = choose|o: SpecOwner, c: u8, p: u32|
                #[trigger] s.sessions.table.dom().contains((o, c, p))
                    && s.sessions.table[(o, c, p)] == SpecTableEntry::Private(u);
            let b = self.lemma_table_block(o, c, p);
            self.lemma_priv_refs_pair(o, c, p, o, c, p, b);
            b
        }
    }

    /// A cached projected unit is a cache reference to the block it names.
    proof fn lemma_spec_cached_unit_refs(&self, u: SpecUnit, b: BlockId)
        requires
            self.inv(),
            spec_block_live(self.store.blocks@, b),
            spec_block_first(self.store.blocks@, b) == u,
            spec::spec_is_cached(self.spec_view(), u),
        ensures
            self.spec_device_refs(b) + self.spec_host_refs(b) > 0,
    {
        let s = self.spec_view();
        if exists|k: Key, r: u8| #[trigger] s.sessions.cache.dom().contains((k, r)) && s.sessions.cache[(k, r)] == u {
            let (k, r) = choose|k: Key, r: u8|
                #[trigger] s.sessions.cache.dom().contains((k, r)) && s.sessions.cache[(k, r)] == u;
            let b2 = self.lemma_cache_block(k, r);
            self.lemma_first_injective(b, b2);
            lemma_dense_sum_at(&self.store.cache, k, super::f_entry_device_refs(b));
        } else {
            let k = choose|k: Key| #[trigger] s.sessions.hcache.dom().contains(k) && s.sessions.hcache[k] == u;
            let b2 = self.lemma_hcache_block(k);
            self.lemma_first_injective(b, b2);
            lemma_dense_sum_at(&self.store.cache, k, super::f_entry_host_refs(b));
        }
    }

    /// A pinned projected unit is a shared reference to the block it names.
    proof fn lemma_spec_pinned_unit_refs(&self, u: SpecUnit, b: BlockId)
        requires
            self.inv(),
            spec_block_live(self.store.blocks@, b),
            spec_block_first(self.store.blocks@, b) == u,
            spec::spec_is_pinned(self.spec_view(), u),
        ensures
            self.spec_shared_refs(b) > 0,
    {
        let s = self.spec_view();
        let (o, c, p) = choose|o: SpecOwner, c: u8, p: u32|
            #[trigger] s.sessions.table.dom().contains((o, c, p))
                && s.sessions.table[(o, c, p)] == SpecTableEntry::Shared(u);
        let b2 = self.lemma_table_block(o, c, p);
        self.lemma_first_injective(b, b2);
        self.lemma_shared_ref(o, c, p, b);
    }

    /// P2 pin clause, cached/imported part: a projected `Shared` owner-table entry names either
    /// the unit of a device-cache pair `(k, r)` or a session-scoped `imported_sources` entry owned
    /// by `o.0` (`SessionScopedImportDedup`).
    proof fn lemma_spec_pin_cached(&self, o: SpecOwner, c: u8, p: u32)
        requires
            self.inv(),
            self.spec_view().sessions.table.dom().contains((o, c, p)),
            self.spec_view().sessions.table[(o, c, p)] is Shared,
        ensures
            spec::spec_is_cached(self.spec_view(), self.spec_view().sessions.table[(o, c, p)]->Shared_0)
                || (self.spec_view().sessions.imported.dom().contains(self.spec_view().sessions.table[(o, c, p)]->Shared_0)
                    && self.spec_view().sessions.imported[self.spec_view().sessions.table[(o, c, p)]->Shared_0] == o.0),
            self.spec_view().units.unit_region.dom().contains(self.spec_view().sessions.table[(o, c, p)]->Shared_0),
    {
        let s = self.spec_view();
        let b = self.lemma_table_block(o, c, p);
        let u = spec_block_first(self.store.blocks@, b);
        self.lemma_shared_ref(o, c, p, b);
        assert(super::block_roles_ok_fields(
            self.store.cache.vals_spec(),
            self.workload.owners.vals_spec(),
            self.workload.groups.vals_spec(),
            self.store.holds.vals_spec(),
            self.workload.copies.vals_spec(),
            self.handoffs.imported_sources.vals_spec(),
            self._ghost_held@,
            self._ghost_priv@,
            self._ghost_commit@,
            b,
        ));
        if seq_sum(self.store.cache.vals_spec(), super::f_entry_device_refs(b)) == 1 {
            // The entry `k`, at dense index `ci`, holds `b` at device position `d`.
            let vals = self.store.cache.vals_spec();
            crate::collections::lemma_seq_sum_pos(vals, super::f_entry_device_refs(b));
            let ci = choose|i: int| 0 <= i < vals.len() && super::f_entry_device_refs(b)(#[trigger] vals[i]) > 0;
            let dev = vals[ci].device@;
            crate::collections::lemma_seq_sum_pos(dev, super::f_device_refs(b));
            let d = choose|i: int| 0 <= i < dev.len() && super::f_device_refs(b)(#[trigger] dev[i]) > 0;
            assert(dev[d].0 == b);
            self.store.cache.lemma_wf_lens();
            let k = self.store.cache.keys_spec()[ci];
            self.store.cache.lemma_map_view_at(ci);
            let r = self.store.blocks@[b as int].unwrap().region_spec();

            // `(k, r)` is in the projected device cache.
            lemma_entry_device_dom_has(k, dev, self.store.blocks@, d);
            lemma_all_cache_dom_has(&self.store.cache, vals.len() as int, self.store.blocks@, ci, (k, r));
            assert(self.store.cache.keys_spec().subrange(0, vals.len() as int) =~= self.store.cache.keys_spec());
            assert(vals.subrange(0, vals.len() as int) =~= vals);
            assert(s.sessions.cache.dom().contains((k, r)));

            // The projection's choice at `(k, r)` is `b`: every other block of the entry lies elsewhere.
            let b2 = self.lemma_cache_block(k, r);
            let d2 = choose|i: int|
                0 <= i < self.store.cache.map_view()[k].device@.len()
                    && (#[trigger] self.store.cache.map_view()[k].device@[i]).0 == b2
                    && s.sessions.vis_d[(k, r)] == self.store.cache.map_view()[k].device@[i].1;
            assert(dev[d2].0 == b2);
            if b2 != b {
                assert(super::cache_entries_wf(vals, self.store.blocks@));
                if d < d2 {
                    assert(self.store.blocks@[dev[d].0 as int].unwrap().region_spec()
                        != self.store.blocks@[dev[d2].0 as int].unwrap().region_spec());
                } else {
                    assert(self.store.blocks@[dev[d2].0 as int].unwrap().region_spec()
                        != self.store.blocks@[dev[d].0 as int].unwrap().region_spec());
                }
            }
            assert(s.sessions.cache[(k, r)] == u);
            assert(s.sessions.table[(o, c, p)]->Shared_0 == u);
        } else {
            // `b` is held via session-scoped `imported_sources` (`imp == 1`).
            let ivals = self.handoffs.imported_sources.vals_spec();
            crate::collections::lemma_seq_sum_pos(ivals, super::f_bid_count(b));
            let idx = choose|i: int| 0 <= i < ivals.len() && super::f_bid_count(b)(#[trigger] ivals[i]) > 0;
            assert(ivals[idx] == b);
            assert(spec_block_live(self.store.blocks@, b));
            self.lemma_block_first_unit_in_held(b);
            assert(s.sessions.imported.dom().contains(u));
            let chosen = choose|i: int| 0 <= i < ivals.len()
                && spec_block_live(self.store.blocks@, ivals[i])
                && spec_block_first(self.store.blocks@, ivals[i]) == u;
            let b2 = ivals[chosen];
            self.lemma_first_injective(b, b2);
            assert(b2 == b);
            reveal(super::imported_sources_wf);
            assert(super::owner_pins(self.workload.owners.map_view(), o, b)) by {
                let ow = self.workload.owners.map_view()[o];
                lemma_owner_shared_ref(ow, c, p, b);
            };
            assert(self.handoffs.imported_sources.keys_spec()[chosen].client == o.0);
            assert(s.sessions.imported[u] == o.0);
            assert(s.sessions.table[(o, c, p)]->Shared_0 == u);
        }
        self.lemma_first_region(b);
    }

    /// A privately held projected unit is neither cached nor pinned.
    proof fn lemma_spec_private_exclusive(&self, u: SpecUnit)
        requires
            self.inv(),
            spec::spec_is_private_table(self.spec_view(), u),
        ensures
            !spec::spec_is_cached(self.spec_view(), u),
            !spec::spec_is_pinned(self.spec_view(), u),
    {
        let b = self.lemma_spec_private_unit_block(u);
        self.lemma_block_roles(b);
        if spec::spec_is_cached(self.spec_view(), u) {
            self.lemma_spec_cached_unit_refs(u, b);
        }
        if spec::spec_is_pinned(self.spec_view(), u) {
            self.lemma_spec_pinned_unit_refs(u, b);
        }
    }

    /// A free projected unit has no private, pin, cache, or copy holder: every such holder's
    /// unit is held, and free and held units are disjoint.
    proof fn lemma_spec_free_unheld(&self, u: SpecUnit)
        requires
            self.inv(),
            spec_kv_conserved(self.spec_view()),
            self.spec_view().units.free.contains(u),
        ensures
            !spec::spec_is_private_table(self.spec_view(), u),
            !spec::spec_is_pinned(self.spec_view(), u),
            !spec::spec_is_cached(self.spec_view(), u),
            !spec::spec_is_copy_target(self.spec_view(), u),
    {
        let s = self.spec_view();
        if exists|o: SpecOwner| #[trigger] s.sessions.oslot.dom().contains(o) && s.sessions.oslot[o] == u {
            let o = choose|o: SpecOwner| #[trigger] s.sessions.oslot.dom().contains(o) && s.sessions.oslot[o] == u;
            assert(s.units.held.contains(s.sessions.oslot[o]));
        }
        if exists|o: SpecOwner, c: u8, p: u32|
            #[trigger] s.sessions.table.dom().contains((o, c, p))
                && (s.sessions.table[(o, c, p)] == SpecTableEntry::Private(u)
                    || s.sessions.table[(o, c, p)] == SpecTableEntry::Shared(u))
        {
            let (o, c, p) = choose|o: SpecOwner, c: u8, p: u32|
                #[trigger] s.sessions.table.dom().contains((o, c, p))
                    && (s.sessions.table[(o, c, p)] == SpecTableEntry::Private(u)
                        || s.sessions.table[(o, c, p)] == SpecTableEntry::Shared(u));
            assert(s.units.held.contains(u));
        }
        if exists|k: Key, r: u8| #[trigger] s.sessions.cache.dom().contains((k, r)) && s.sessions.cache[(k, r)] == u {
            let (k, r) = choose|k: Key, r: u8|
                #[trigger] s.sessions.cache.dom().contains((k, r)) && s.sessions.cache[(k, r)] == u;
            assert(s.units.held.contains(s.sessions.cache[(k, r)]));
        }
        if exists|k: Key| #[trigger] s.sessions.hcache.dom().contains(k) && s.sessions.hcache[k] == u {
            let k = choose|k: Key| #[trigger] s.sessions.hcache.dom().contains(k) && s.sessions.hcache[k] == u;
            assert(s.units.held.contains(s.sessions.hcache[k]));
        }
    }

    /// P2 device-cache clause for one entry: a cached unit is neither private nor a copy target,
    /// and is valid in at least one memory.
    proof fn lemma_spec_cache_entry_integrity(&self, k: Key, r: u8)
        requires
            self.inv(),
            self.spec_view().sessions.cache.dom().contains((k, r)),
        ensures
            !spec::spec_is_private_table(self.spec_view(), self.spec_view().sessions.cache[(k, r)]),
            !spec::spec_is_copy_target(self.spec_view(), self.spec_view().sessions.cache[(k, r)]),
            self.spec_view().units.valid.dom().contains(self.spec_view().sessions.cache[(k, r)]),
            !self.spec_view().units.valid[self.spec_view().sessions.cache[(k, r)]].is_empty(),
            self.spec_view().units.unit_region.dom().contains(self.spec_view().sessions.cache[(k, r)]),
            self.spec_view().units.unit_region[self.spec_view().sessions.cache[(k, r)]] == r,
    {
        let s = self.spec_view();
        let u = s.sessions.cache[(k, r)];
        let b = self.lemma_cache_block(k, r);
        self.lemma_first_valid(b);
        self.lemma_first_region(b);
        lemma_validity_nonempty(self.store.blocks@[b as int].unwrap().valid);
        assert(spec::spec_is_cached(s, u));
        if spec::spec_is_private_table(s, u) {
            self.lemma_spec_private_exclusive(u);
        }
    }

    /// P2 host-cache clause for one entry: a host-cached unit is neither private nor a copy target.
    proof fn lemma_spec_hcache_entry_integrity(&self, k: Key)
        requires
            self.inv(),
            self.spec_view().sessions.hcache.dom().contains(k),
        ensures
            !spec::spec_is_private_table(self.spec_view(), self.spec_view().sessions.hcache[k]),
            !spec::spec_is_copy_target(self.spec_view(), self.spec_view().sessions.hcache[k]),
    {
        let s = self.spec_view();
        let u = s.sessions.hcache[k];
        assert(spec::spec_is_cached(s, u));
        if spec::spec_is_private_table(s, u) {
            self.lemma_spec_private_exclusive(u);
        }
    }

    /// P2 key clauses: a device-cache unit belongs to one `(key, region)` and a host-cache unit
    /// to one key, since a block has at most one cache holder.
    proof fn lemma_spec_cache_injective(&self, k1: Key, r1: u8, k2: Key, r2: u8)
        requires
            self.inv(),
            self.spec_view().sessions.cache.dom().contains((k1, r1)),
            self.spec_view().sessions.cache.dom().contains((k2, r2)),
            self.spec_view().sessions.cache[(k1, r1)] == self.spec_view().sessions.cache[(k2, r2)],
        ensures
            k1 == k2 && r1 == r2,
    {
        let b1 = self.lemma_cache_block(k1, r1);
        let b2 = self.lemma_cache_block(k2, r2);
        self.lemma_first_injective(b1, b2);
        if k1 != k2 {
            lemma_dense_sum_two(&self.store.cache, k1, k2, super::f_entry_device_refs(b1));
            self.lemma_block_roles(b1);
        }
    }

    /// See [`Self::lemma_spec_cache_injective`].
    proof fn lemma_spec_hcache_injective(&self, k1: Key, k2: Key)
        requires
            self.inv(),
            self.spec_view().sessions.hcache.dom().contains(k1),
            self.spec_view().sessions.hcache.dom().contains(k2),
            self.spec_view().sessions.hcache[k1] == self.spec_view().sessions.hcache[k2],
        ensures
            k1 == k2,
    {
        let b1 = self.lemma_hcache_block(k1);
        let b2 = self.lemma_hcache_block(k2);
        self.lemma_first_injective(b1, b2);
        if k1 != k2 {
            lemma_dense_sum_two(&self.store.cache, k1, k2, super::f_entry_host_refs(b1));
            self.lemma_block_roles(b1);
        }
    }

    /// P2 apart from its pin clause holds of the projection of every pool satisfying
    /// [`BufferPool::inv`].
    pub proof fn lemma_inv_refines_spec_integrity(&self)
        requires
            self.inv(),
        ensures
            spec_p2_integrity_except_pins(self.spec_view()),
    {
        let s = self.spec_view();
        self.lemma_inv_refines_spec_conservation();
        assert forall|k1: Key, r1: u8, k2: Key, r2: u8|
            #![trigger s.sessions.cache[(k1, r1)], s.sessions.cache[(k2, r2)]]
            s.sessions.cache.dom().contains((k1, r1)) && s.sessions.cache.dom().contains((k2, r2))
                && s.sessions.cache[(k1, r1)] == s.sessions.cache[(k2, r2)]
            implies k1 == k2 && r1 == r2
        by {
            self.lemma_spec_cache_injective(k1, r1, k2, r2);
        };
        assert forall|k1: Key, k2: Key|
            #![trigger s.sessions.hcache[k1], s.sessions.hcache[k2]]
            s.sessions.hcache.dom().contains(k1) && s.sessions.hcache.dom().contains(k2)
                && s.sessions.hcache[k1] == s.sessions.hcache[k2]
            implies k1 == k2
        by {
            self.lemma_spec_hcache_injective(k1, k2);
        };
        assert forall|k: Key, r: u8| #[trigger] s.sessions.cache.dom().contains((k, r)) implies {
            let u = s.sessions.cache[(k, r)];
            &&& s.units.unit_region.dom().contains(u) && s.units.unit_region[u] == r
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
            &&& !spec::spec_is_private_table(s, u)
            &&& !spec::spec_is_copy_target(s, u)
            &&& s.units.valid.dom().contains(u) && !s.units.valid[u].is_empty()
        } by {
            self.lemma_spec_cache_entry_integrity(k, r);
        };
        assert forall|k: Key| #[trigger] s.sessions.hcache.dom().contains(k) implies {
            let u = s.sessions.hcache[k];
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
            &&& !spec::spec_is_private_table(s, u)
            &&& !spec::spec_is_copy_target(s, u)
            &&& s.units.valid.dom().contains(u)
        } by {
            self.lemma_spec_hcache_entry_integrity(k);
        };
    }

    /// P5 pin clause for one pin of one device-cache entry: an owner pinning the unit of a device
    /// copy that an epoch on trial made is of a session of that epoch (`pins_visible_wf`).
    proof fn lemma_spec_pin_visible(&self, k: Key, r: u8, o: SpecOwner, c: u8, p: u32)
        requires
            self.inv(),
            self.spec_view().sessions.cache.dom().contains((k, r)),
            self.spec_view().sessions.vis_d[(k, r)].is_some(),
            self.spec_view().sessions.table.dom().contains((o, c, p)),
            self.spec_view().sessions.table[(o, c, p)] == SpecTableEntry::Shared(self.spec_view().sessions.cache[(k, r)]),
        ensures
            self.spec_view().sessions.owner_epoch.dom().contains(o),
            self.spec_view().sessions.owner_epoch[o] == self.spec_view().sessions.vis_d[(k, r)].unwrap(),
    {
        let s = self.spec_view();
        let b = self.lemma_cache_block(k, r);
        let b2 = self.lemma_table_block(o, c, p);
        self.lemma_first_injective(b, b2);
        let dev = self.store.cache.map_view()[k].device@;
        let d = choose|d: int|
            0 <= d < dev.len() && (#[trigger] dev[d]).0 == b && s.sessions.vis_d[(k, r)] == dev[d].1;
        let owners = self.workload.owners.map_view();
        assert(super::table_sorted(owners[o].tables@[c as int]@));
        lemma_owner_shared_ref(owners[o], c, p, b);
        assert(super::owner_pins(owners, o, b));
        assert(self.store.cache.map_view().dom().contains(k));
        reveal(super::pins_visible_wf);
        assert(super::device_pins_visible(owners, self.topology.sessions.map_view(), dev[d]));
        assert(super::spec_visible_client(self.topology.sessions.map_view(), dev[d].1, o.0));
    }

    /// P5 (trial visibility) holds of the projection of every pool satisfying
    /// [`BufferPool::inv`]: an owner pins a device copy that an epoch on trial made only while its
    /// session is of that epoch. The projection has no copies or tasks, so P5's clauses about them
    /// hold of it vacuously.
    pub proof fn lemma_inv_refines_spec_visibility(&self)
        requires
            self.inv(),
        ensures
            spec::spec_p5_trial_visibility(self.spec_view()),
    {
        let s = self.spec_view();
        assert forall|k: Key, r: u8|
            #[trigger] s.sessions.cache.dom().contains((k, r))
                && s.sessions.vis_d.dom().contains((k, r))
                && s.sessions.vis_d[(k, r)].is_some()
        implies {
            let u = s.sessions.cache[(k, r)];
            let maker = s.sessions.vis_d[(k, r)].unwrap();
            &&& forall|o: SpecOwner, cls: u8, pos: u32|
                #[trigger] s.sessions.table.dom().contains((o, cls, pos))
                    && s.sessions.table[(o, cls, pos)] == SpecTableEntry::Shared(u)
                    ==> s.sessions.owner_epoch.dom().contains(o) && s.sessions.owner_epoch[o] == maker
            &&& forall|cp: SpecCopy|
                #[trigger] s.in_flight.copies.contains(cp) && cp.read == u ==> cp.epoch == maker
        } by {
            let u = s.sessions.cache[(k, r)];
            assert forall|o: SpecOwner, cls: u8, pos: u32|
                #[trigger] s.sessions.table.dom().contains((o, cls, pos))
                    && s.sessions.table[(o, cls, pos)] == SpecTableEntry::Shared(u)
            implies s.sessions.owner_epoch.dom().contains(o) && s.sessions.owner_epoch[o] == s.sessions.vis_d[(k, r)].unwrap()
            by {
                self.lemma_spec_pin_visible(k, r, o, cls, pos);
            };
        };
    }

    /// [`BufferPool::lies_in_spec`] refines [`spec::spec_lies_in`]: for a group whose memory is
    /// `g`, the code places a run of `region` in exactly the one memory the model names, the
    /// region's own memory when its units exist once and `g` otherwise.
    pub(crate) proof fn lemma_lies_in_refines(&self, region: u8, g: u8)
        requires
            g < 64,
            self.topology.regions@.len() <= 255,
            memories_indices_wf(self.workload.groups.vals_spec(), self.topology.regions@),
        ensures
            self.lies_in_spec(region, Memories::one_spec(g)).to_set_spec()
                == set![spec::spec_lies_in(self.spec_view(), region, g)],
    {
        let s = self.spec_view();
        let m = spec::spec_lies_in(s, region, g);
        lemma_region_id_set_membership(self.topology.regions@.len());
        if (region as int) < self.topology.regions@.len() && self.topology.regions@[region as int].memory_spec().is_some() {
            assert(s.topology.region_memory.dom().contains(region));
            assert(m == self.topology.regions@[region as int].memory_spec().unwrap());
            // `memories_indices_wf` bounds a region's own memory like a group's.
            assert(m < 64);
        } else {
            assert(!s.topology.region_memory.dom().contains(region));
            assert(m == g);
        }
        assert(self.lies_in_spec(region, Memories::one_spec(g)) == Memories::one_spec(m));
        lemma_one_bits_below(m, 64);
    }

    /// The projection of every pool satisfying [`BufferPool::inv`] with no session part-way
    /// through `close` obeys P2's pin clause apart from validity
    /// ([`spec_p2_pins_except_validity`]): a pin names a cached unit, and the pinning owner's group
    /// exists (`sessions_meta_wf`). Invoked by every [`crate::Machine::take`].
    pub proof fn lemma_inv_refines_spec_pins_except_validity(&self)
        requires
            self.inv(),
            self.closing_idle(),
        ensures
            spec_p2_pins_except_validity(self.spec_view()),
    {
        let s = self.spec_view();
        assert forall|o: SpecOwner, c: u8, p: u32| #[trigger] s.sessions.table.dom().contains((o, c, p))
            implies match s.sessions.table[(o, c, p)] {
                SpecTableEntry::Shared(u) => {
                    &&& (spec::spec_is_cached(s, u)
                        || (s.sessions.imported.dom().contains(u) && s.sessions.imported[u] == o.0))
                    &&& s.sessions.ogroup.dom().contains(o)
                    &&& s.topology.group_memory.dom().contains(s.sessions.ogroup[o])
                }
                _ => true,
            }
        by {
            if s.sessions.table[(o, c, p)] is Shared {
                self.lemma_spec_pin_cached(o, c, p);
                let _ = self.lemma_table_block(o, c, p);
                assert(self.workload.owners.map_view().dom().contains(o));
                assert(self.workload.groups.map_view().dom().contains((o.0, self.workload.owners.map_view()[o].group)));
            }
        };
    }

    /// P9 (host isolation) holds of the projection of every pool satisfying [`BufferPool::inv`]:
    /// a table entry whose unit lies in a host region names a block of that region
    /// (`lemma_first_region`), which only a lent owner names ([`super::host_blocks_lent_wf`]).
    /// Invoked by every [`crate::Machine::take`].
    pub proof fn lemma_inv_refines_spec_host_isolation(&self)
        requires
            self.inv(),
        ensures
            spec::spec_p9_host_isolation(self.spec_view()),
    {
        let s = self.spec_view();
        assert forall|o: SpecOwner, c: u8, p: u32| #[trigger] s.sessions.table.dom().contains((o, c, p))
            implies match s.sessions.table[(o, c, p)] {
                SpecTableEntry::Private(u) | SpecTableEntry::Shared(u) =>
                    spec::spec_on_host(s, u) ==> s.sessions.lent.contains(o),
                SpecTableEntry::Empty => true,
            }
        by {
            let b = self.lemma_table_block(o, c, p);
            let u = spec_block_first(self.store.blocks@, b);
            if spec::spec_on_host(s, u) {
                // The block whose units hold `u` is the table's block `b`, its first unit's.
                self.lemma_block_first_unit_in_held(b);
                let bid = choose|bid: int|
                    0 <= bid < self.store.blocks@.len()
                        && (#[trigger] self.store.blocks@[bid]).is_some()
                        && spec_runs_units(self.store.blocks@[bid].unwrap().runs@).contains(u);
                self.lemma_unit_block_unique(bid, b as int, u);
                let blk = self.store.blocks@[b as int].unwrap();
                assert(super::block_on_host(blk, self.topology.regions@));
                assert(super::owner_names_host(
                    self.workload.owners.map_view()[o],
                    c as int,
                    p,
                    self.store.blocks@,
                    self.topology.regions@,
                ));
                reveal(super::host_blocks_lent_wf);
            }
        };
    }

    /// Concrete-to-abstract isolation bridge: the projection of every pool satisfying
    /// [`BufferPool::inv`] obeys P1 ([`spec::spec_p1_isolation`]) and P2 apart from its pin
    /// clause ([`spec_p2_integrity_except_pins`]). Invoked by every [`crate::Machine::take`].
    pub proof fn lemma_inv_refines_spec_isolation(&self)
        requires
            self.inv(),
        ensures
            spec::spec_p1_isolation(self.spec_view()),
            spec_p2_integrity_except_pins(self.spec_view()),
    {
        let s = self.spec_view();
        self.lemma_inv_refines_spec_conservation();
        self.lemma_inv_refines_spec_integrity();
        assert forall|u: SpecUnit| #[trigger] s.units.free.contains(u) implies {
            &&& !spec::spec_is_private_table(s, u)
            &&& !spec::spec_is_pinned(s, u)
            &&& !spec::spec_is_cached(s, u)
            &&& !spec::spec_is_copy_target(s, u)
        } by {
            self.lemma_spec_free_unheld(u);
        };
        assert forall|o1: SpecOwner, c1: u8, p1: u32, o2: SpecOwner, c2: u8, p2: u32|
            #![trigger s.sessions.table[(o1, c1, p1)], s.sessions.table[(o2, c2, p2)]]
            s.sessions.table.dom().contains((o1, c1, p1)) && s.sessions.table.dom().contains((o2, c2, p2))
            implies match (s.sessions.table[(o1, c1, p1)], s.sessions.table[(o2, c2, p2)]) {
                (SpecTableEntry::Private(u1), SpecTableEntry::Private(u2)) =>
                    u1 == u2 ==> (o1 == o2 && c1 == c2 && p1 == p2),
                (SpecTableEntry::Private(u1), SpecTableEntry::Shared(u2)) => u1 != u2,
                _ => true,
            }
        by {
            self.lemma_spec_table_pair_isolated(o1, c1, p1, o2, c2, p2);
        };
        assert forall|o1: SpecOwner, o2: SpecOwner|
            #![trigger s.sessions.oslot[o1], s.sessions.oslot[o2]]
            s.sessions.oslot.dom().contains(o1) && s.sessions.oslot.dom().contains(o2) && s.sessions.oslot[o1] == s.sessions.oslot[o2]
            implies o1 == o2
        by {
            self.lemma_spec_oslot_injective(o1, o2);
        };
        // The projection has no copies, so no unit is a copy target.
        assert forall|u: SpecUnit|
            spec::spec_is_private_table(s, u) || spec::spec_is_copy_target(s, u)
            implies !spec::spec_is_cached(s, u) && !spec::spec_is_pinned(s, u)
        by {
            if spec::spec_is_private_table(s, u) {
                self.lemma_spec_private_exclusive(u);
            }
        };
    }
}

} // verus!
