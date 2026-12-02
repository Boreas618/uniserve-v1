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
//!
//! The projection states the regions, owners, slots, host copies, trial, `completed` words,
//! epochs, and capacity words; it does not project owner tables, device copies, validity,
//! deferred work, copies, or tasks (they project to empty), and its unit roles are only `Free`
//! and `Retired`. `KvCore`'s inductive invariant [`spec::spec_inv`] therefore does not hold of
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
    self, SpecCopy, SpecDeferred, SpecGroup, SpecOwner, SpecOwnerState, SpecPoolState, SpecRole,
    SpecTableEntry, SpecTask, SpecTrial, SpecUnit,
};
#[cfg(verus_keep_ghost)]
use super::{Block, ClientId};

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

/// Spec helper: whether `cache[k].device` holds a live unit-run block whose first run lies in `r`.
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
                && blocks[bid as int].unwrap().runs@[0].region == r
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
            prev.insert((k, blocks[bid as int].unwrap().runs@[0].region))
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
                    && blocks[bid as int].unwrap().runs@[0].region == kr.1
            });
        assert(dev[d] == prefix[d]);
    } else {
        let bid = dev.last().0;
        assert(dev[n - 1] == dev.last());
        assert(kr == (k, blocks[bid as int].unwrap().runs@[0].region));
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
    &&& s.free.subset_of(s.member)
    &&& s.held.subset_of(s.member)
    &&& s.free.disjoint(s.held)
    &&& forall|r: u8| #[trigger] s.region_cap.dom().contains(r) ==> {
        &&& spec::spec_region_units(s.member, r).len() == s.region_cap[r]
        &&& spec::spec_free_in(s, r).len() == s.cap_free[r]
        &&& spec::spec_free_in(s, r).len() + spec::spec_held_in(s, r).len() <= s.region_cap[r]
    }
    &&& forall|k: Key, r: u8|
        #[trigger] s.cache.dom().contains((k, r)) ==> {
            let u = s.cache[(k, r)];
            &&& u.0 == r
            &&& s.held.contains(u)
            &&& !s.free.contains(u)
            &&& s.valid.dom().contains(u)
        }
    &&& forall|k: Key|
        #[trigger] s.hcache.dom().contains(k) ==> {
            let u = s.hcache[k];
            &&& s.held.contains(u)
            &&& !s.free.contains(u)
            &&& s.valid.dom().contains(u)
        }
    &&& forall|o: SpecOwner|
        #[trigger] s.oslot.dom().contains(o) ==> {
            let u = s.oslot[o];
            &&& s.held.contains(u)
            &&& !s.free.contains(u)
        }
    &&& forall|o: SpecOwner, cls: u8, pos: u32|
        #[trigger] s.table.dom().contains((o, cls, pos)) ==> match s.table[(o, cls, pos)] {
            SpecTableEntry::Empty => true,
            SpecTableEntry::Private(u) | SpecTableEntry::Shared(u) => {
                &&& s.held.contains(u)
                &&& !s.free.contains(u)
                &&& s.valid.dom().contains(u)
            }
        }
}

impl BufferPool {
    /// Abstract TLA+ state view ([`spec::SpecPoolState`]) of this concrete [`BufferPool`].
    pub open(crate) spec fn spec_view(&self) -> SpecPoolState {
        let member = spec_pool_member(self.regions@);
        let free = spec_pool_free(self.regions@);
        let held = spec_blocks_units(self.blocks@);
        let reg_dom = spec_region_id_set(self.regions@.len());
        let oslot_dom = self.owners.dom_spec().filter(|o: SpecOwner|
            (self.owners.map_view()[o].slot as int) < self.blocks@.len()
                && self.blocks@[self.owners.map_view()[o].slot as int].is_some()
                && self.blocks@[self.owners.map_view()[o].slot as int].unwrap().runs@.len() > 0
        );
        let table_dom = spec_all_tables_dom(
            self.owners.keys_spec(),
            self.owners.vals_spec(),
            self.blocks@,
        );
        let cache_dom = spec_all_cache_dom(
            self.cache.keys_spec(),
            self.cache.vals_spec(),
            self.blocks@,
        );
        let hcache_dom = self.cache.dom_spec().filter(|k: Key|
            self.cache.map_view()[k].host.is_some()
                && ({
                    let bid = self.cache.map_view()[k].host.unwrap().0;
                    (bid as int) < self.blocks@.len()
                        && self.blocks@[bid as int].is_some()
                        && self.blocks@[bid as int].unwrap().runs@.len() > 0
                })
        );
        let vis_h_dom = self.cache.dom_spec().filter(|k: Key|
            self.cache.map_view()[k].host.is_some()
        );
        let group_epoch_dom = self.groups.dom_spec().filter(|g: SpecGroup|
            self.sessions.dom_spec().contains(g.0)
        );
        let owner_epoch_dom = self.owners.dom_spec().filter(|o: SpecOwner|
            self.sessions.dom_spec().contains(o.0)
        );
        SpecPoolState {
            member,
            free,
            held,
            role: Map::new(
                member,
                |u: SpecUnit| if free.contains(u) { SpecRole::Free } else { SpecRole::Retired },
            ),
            ostate: Map::new(
                self.owners.dom_spec(),
                |_o: SpecOwner| SpecOwnerState::Live,
            ),
            ogroup: Map::new(
                self.owners.dom_spec(),
                |o: SpecOwner| (o.0, self.owners.map_view()[o].group),
            ),
            oslot: Map::new(
                oslot_dom,
                |o: SpecOwner| {
                    let r0 = self.blocks@[self.owners.map_view()[o].slot as int].unwrap().runs@[0];
                    (r0.region, r0.first)
                },
            ),
            table: Map::new(
                table_dom,
                |ocp: (SpecOwner, u8, u32)| {
                    let (o, cls, pos) = ocp;
                    match super::table_lookup_spec(self.owners.map_view()[o].tables@[cls as int]@, pos) {
                        Some(super::Held::Private(bid)) => {
                            let r0 = self.blocks@[bid as int].unwrap().runs@[0];
                            SpecTableEntry::Private((r0.region, r0.first))
                        }
                        Some(super::Held::Shared(bid)) => {
                            let r0 = self.blocks@[bid as int].unwrap().runs@[0];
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
                    let dev = self.cache.map_view()[k].device@;
                    let d = choose|d: int|
                        0 <= d < dev.len() && ({
                            let bid = (#[trigger] dev[d]).0;
                            (bid as int) < self.blocks@.len()
                                && self.blocks@[bid as int].is_some()
                                && self.blocks@[bid as int].unwrap().runs@.len() > 0
                                && self.blocks@[bid as int].unwrap().runs@[0].region == r
                        });
                    let bid = dev[d].0;
                    let r0 = self.blocks@[bid as int].unwrap().runs@[0];
                    (r0.region, r0.first)
                },
            ),
            hcache: Map::new(
                hcache_dom,
                |k: Key| {
                    let bid = self.cache.map_view()[k].host.unwrap().0;
                    let r0 = self.blocks@[bid as int].unwrap().runs@[0];
                    (r0.region, r0.first)
                },
            ),
            valid: Map::new(
                held,
                |u: SpecUnit| {
                    let bid = choose|bid: int|
                        0 <= bid < self.blocks@.len()
                            && (#[trigger] self.blocks@[bid]).is_some()
                            && spec_runs_units(self.blocks@[bid].unwrap().runs@).contains(u);
                    self.blocks@[bid].unwrap().valid.to_set_spec()
                },
            ),
            vis_d: Map::new(
                cache_dom,
                |kr: (Key, u8)| {
                    let (k, r) = kr;
                    let dev = self.cache.map_view()[k].device@;
                    let d = choose|d: int|
                        0 <= d < dev.len() && ({
                            let bid = (#[trigger] dev[d]).0;
                            (bid as int) < self.blocks@.len()
                                && self.blocks@[bid as int].is_some()
                                && self.blocks@[bid as int].unwrap().runs@.len() > 0
                                && self.blocks@[bid as int].unwrap().runs@[0].region == r
                        });
                    dev[d].1
                },
            ),
            vis_h: Map::new(
                vis_h_dom,
                |k: Key| self.cache.map_view()[k].host.unwrap().1,
            ),
            trial: Map::new(
                self.trial.dom_spec(),
                |e: u64| if self.trial.map_view()[e] { SpecTrial::Yes } else { SpecTrial::No },
            ),
            completed: Map::new(
                self.groups.dom_spec(),
                |g: SpecGroup| self.groups.map_view()[g].completed,
            ),
            deferred: Set::<SpecDeferred>::empty(),
            copies: Set::<SpecCopy>::empty(),
            ncopy: 0,
            tasks: Set::<SpecTask>::empty(),
            next_id: 0,
            remote: self.cache.dom_spec().filter(|k: Key| self.cache.map_view()[k].remote),
            lost: Set::<u64>::empty(),
            group_epoch: Map::new(
                group_epoch_dom,
                |g: SpecGroup| self.sessions.map_view()[g.0],
            ),
            group_memory: Map::new(
                self.groups.dom_spec(),
                |g: SpecGroup| self.groups.map_view()[g].memory,
            ),
            group_parts: Map::new(
                self.groups.dom_spec(),
                |g: SpecGroup| spec_group_parts_union(self.groups.map_view()[g].parts@),
            ),
            owner_epoch: Map::new(
                owner_epoch_dom,
                |o: SpecOwner| self.sessions.map_view()[o.0],
            ),
            region_cap: Map::new(
                reg_dom,
                |r: u8| self.regions@[r as int].units_spec() as nat,
            ),
            cap_free: Map::new(
                reg_dom,
                |r: u8| self.regions@[r as int].free_units_spec() as nat,
            ),
            // A region keeps no words of evictable or retired units: eviction is the schedule's
            // `Evict`, and retired bytes are the arena ledgers'.
            cap_evictable: Map::new(reg_dom, |r: u8| 0nat),
            cap_retiring: Map::new(reg_dom, |r: u8| 0nat),
            now: self.now,
        }
    }

    /// Initial-state refinement theorem: an empty pool constructed by [`BufferPool::new`]
    /// satisfies [`spec::spec_init`], [`spec::spec_inv`], and all seven safety properties
    /// P1–P3, P5–P8 from [`super::spec`].
    pub(crate) proof fn lemma_new_refines_spec_safety(&self)
        requires
            self.inv(),
            self.regions@.len() == 0,
            self.blocks@.len() == 0,
            self.owners.keys_spec().len() == 0,
            self.cache.keys_spec().len() == 0,
            self.now == 0,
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
        assert(s.member =~= Set::empty());
        assert(s.free =~= Set::empty());
        assert(s.held =~= Set::empty());
        assert(s.ogroup.dom() =~= Set::empty());
        assert(s.oslot.dom() =~= Set::empty());
        assert(s.table.dom() =~= Set::empty());
        assert(s.cache.dom() =~= Set::empty());
        assert(s.hcache.dom() =~= Set::empty());
        assert(s.valid.dom() =~= Set::empty());
        assert(s.vis_d.dom() =~= Set::empty());
        assert(s.remote =~= Set::empty());
        assert(s.region_cap.dom() =~= Set::empty());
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
    /// is contained in `spec_blocks_units(self.blocks@)`.
    proof fn lemma_block_first_unit_in_held(&self, bid: usize)
        requires
            self.inv(),
            (bid as int) < self.blocks@.len(),
            self.blocks@[bid as int].is_some(),
            self.blocks@[bid as int].unwrap().runs@.len() > 0,
        ensures
            ({
                let r0 = self.blocks@[bid as int].unwrap().runs@[0];
                spec_blocks_units(self.blocks@).contains((r0.region, r0.first))
            }),
    {
        let b = self.blocks@[bid as int].unwrap();
        let r0 = b.runs@[0];
        let u: SpecUnit = (r0.region, r0.first);
        assert forall|k: int| 0 <= k < b.runs@.len() implies
            (#[trigger] b.runs@[k]).end_spec() <= u32::MAX as int + 1
        by {
            let rk = b.runs@[k];
            assert(rk.wf(
                rk.region,
                self.regions@[rk.region as int].span_spec().0,
                self.regions@[rk.region as int].span_spec().1,
            ));
        };
        lemma_runs_units_membership(b.runs@);
        assert(r0.count > 0);
        assert(r0.first as int <= u.1 as int && (u.1 as int) < r0.end_spec());
        assert(spec_runs_units(b.runs@).contains(u));
        Self::lemma_blocks_units_contains_block(self.blocks@, bid as int, u);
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
        lemma_region_id_set_membership(self.regions@.len());
        lemma_pool_regions_sets(self.regions@);
        lemma_blocks_units_contained_and_disjoint(self.blocks@, self.regions@);

        // Full P3 coverage (`free ∪ held == member`) from `regions_covered`.
        assert(s.free.union(s.held) =~= s.member) by {
            assert forall|u: SpecUnit| s.member.contains(u) implies s.free.contains(u) || s.held.contains(u) by {
                assert((u.0 as int) < self.regions@.len());
                assert(self.regions@[u.0 as int].member_set().contains(u.1 as int));
                if !s.free.contains(u) {
                    assert(!self.regions@[u.0 as int].free_set().contains(u.1 as int));
                    assert(!super::runs_hold_unit(Seq::empty(), u.0, u.1 as int));
                    let bid = choose|bid: int|
                        0 <= bid < self.blocks@.len()
                            && (#[trigger] self.blocks@[bid]).is_some()
                            && super::runs_hold_unit(self.blocks@[bid].unwrap().runs@, u.0, u.1 as int);
                    let b = self.blocks@[bid].unwrap();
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
                            self.regions@[rm.region as int].span_spec().0,
                            self.regions@[rm.region as int].span_spec().1,
                        ));
                    };
                    lemma_runs_units_membership(b.runs@);
                    assert(spec_runs_units(b.runs@).contains(u));
                    Self::lemma_blocks_units_contains_block(self.blocks@, bid, u);
                }
            };
        };

        assert forall|r: u8| #[trigger] s.region_cap.dom().contains(r) implies {
            &&& spec::spec_region_units(s.member, r).len() == s.region_cap[r]
            &&& spec::spec_free_in(s, r).len() == s.cap_free[r]
            &&& spec::spec_free_in(s, r).len() + spec::spec_held_in(s, r).len()
                == s.region_cap[r]
        } by {
            let reg = self.regions@[r as int];
            lemma_region_units_props(reg, r);
            let ff = spec::spec_free_in(s, r);
            let fh = spec::spec_held_in(s, r);
            let fm = spec::spec_region_units(s.member, r);
            assert(ff =~= spec_region_free_units(reg));
            assert(fm =~= spec_region_member_units(reg));
            assert(ff.disjoint(fh));
            assert(ff.union(fh) =~= fm);
            vstd::set_lib::lemma_set_disjoint_lens(ff, fh);
        };

        assert forall|k: Key, r: u8| #[trigger] s.cache.dom().contains((k, r)) implies {
            let u = s.cache[(k, r)];
            &&& u.0 == r
            &&& s.held.contains(u)
            &&& !s.free.contains(u)
            &&& s.valid.dom().contains(u)
        } by {
            assert(self.cache.keys_spec().subrange(0, self.cache.keys_spec().len() as int) =~= self.cache.keys_spec());
            assert(self.cache.vals_spec().subrange(0, self.cache.vals_spec().len() as int) =~= self.cache.vals_spec());
            lemma_all_cache_dom_member(&self.cache, self.cache.keys_spec().len() as int, self.blocks@, (k, r));
            let dev = self.cache.map_view()[k].device@;
            let d = choose|d: int|
                0 <= d < dev.len() && ({
                    let bid = (#[trigger] dev[d]).0;
                    (bid as int) < self.blocks@.len()
                        && self.blocks@[bid as int].is_some()
                        && self.blocks@[bid as int].unwrap().runs@.len() > 0
                        && self.blocks@[bid as int].unwrap().runs@[0].region == r
                });
            let bid = dev[d].0;
            self.lemma_block_first_unit_in_held(bid);
        };

        assert forall|k: Key| #[trigger] s.hcache.dom().contains(k) implies {
            let u = s.hcache[k];
            &&& s.held.contains(u)
            &&& !s.free.contains(u)
            &&& s.valid.dom().contains(u)
        } by {
            let bid = self.cache.map_view()[k].host.unwrap().0;
            self.lemma_block_first_unit_in_held(bid);
        };

        assert forall|o: SpecOwner| #[trigger] s.oslot.dom().contains(o) implies {
            let u = s.oslot[o];
            &&& s.held.contains(u)
            &&& !s.free.contains(u)
        } by {
            let bid = self.owners.map_view()[o].slot;
            self.lemma_block_first_unit_in_held(bid);
        };

        assert forall|o: SpecOwner, cls: u8, pos: u32|
            #[trigger] s.table.dom().contains((o, cls, pos)) implies match s.table[(o, cls, pos)] {
                SpecTableEntry::Empty => true,
                SpecTableEntry::Private(u) | SpecTableEntry::Shared(u) => {
                    &&& s.held.contains(u)
                    &&& !s.free.contains(u)
                    &&& s.valid.dom().contains(u)
                }
            }
        by {
            assert(self.owners.keys_spec().subrange(0, self.owners.keys_spec().len() as int) =~= self.owners.keys_spec());
            assert(self.owners.vals_spec().subrange(0, self.owners.vals_spec().len() as int) =~= self.owners.vals_spec());
            lemma_all_tables_dom_member(&self.owners, self.owners.keys_spec().len() as int, self.blocks@, (o, cls, pos));
            match super::table_lookup_spec(self.owners.map_view()[o].tables@[cls as int]@, pos) {
                Some(super::Held::Private(bid)) | Some(super::Held::Shared(bid)) => {
                    self.lemma_block_first_unit_in_held(bid);
                }
                None => {}
            }
        };
    }
}

} // verus!
