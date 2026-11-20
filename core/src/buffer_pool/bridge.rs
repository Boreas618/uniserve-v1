//! Refinement bridge connecting executable [`BufferPool`] directly to [`super::spec`].
//!
//! Defines [`BufferPool::spec_view`] projecting the concrete arena, region run lists, and
//! hash-indexed [`crate::collections::DenseMap`] tables onto [`spec::SpecPoolState`], and
//! proves:
//! - [`BufferPool::new`] satisfies [`spec::spec_init`], [`spec::spec_inv`], and all seven
//!   abstract safety properties P1–P3, P5–P8 via [`spec::lemma_spec_init_implies_inv`] and
//!   [`spec::lemma_spec_inv_implies_safety`].
//! - Every reachable concrete state satisfying [`BufferPool::inv`] satisfies abstract P3
//!   disjointness/bounds and exact P6/P7 region free and member cardinalities on its
//!   [`BufferPool::spec_view`] (`lemma_inv_refines_spec_conservation`).
//! - Concrete transitions refine [`spec::spec_next`] (stutter transitions on metadata/queue
//!   drains, `spec_tick`, and `spec_advance`), chaining directly into
//!   [`spec::lemma_spec_next_preserves_inv`] and [`spec::lemma_spec_inv_implies_safety`].

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::key::Key;
#[cfg(verus_keep_ghost)]
use crate::storage::GroupId;

#[cfg(verus_keep_ghost)]
use super::region::{
    Region, Run, lemma_runs_sum_bounds, runs_contains_unit, runs_sum, runs_wf,
};
#[cfg(verus_keep_ghost)]
use super::spec::{
    self, SpecCopy, SpecDeferred, SpecGroup, SpecOwner, SpecOwnerState, SpecPoolState, SpecRole,
    SpecTableEntry, SpecTask, SpecTrial, SpecUnit,
};
#[cfg(verus_keep_ghost)]
use super::{Block, ClientId};
use super::BufferPool;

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
            table: Map::<(SpecOwner, u8, u32), SpecTableEntry>::empty(),
            cache: Map::<(Key, u8), SpecUnit>::empty(),
            hcache: Map::new(
                hcache_dom,
                |k: Key| {
                    let bid = self.cache.map_view()[k].host.unwrap().0;
                    let r0 = self.blocks@[bid as int].unwrap().runs@[0];
                    (r0.region, r0.first)
                },
            ),
            valid: Map::<SpecUnit, Set<u8>>::empty(),
            vis_d: Map::<(Key, u8), Option<u64>>::empty(),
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
            group_parts: Map::<SpecGroup, Set<u8>>::empty(),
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
            cap_evictable: Map::new(
                reg_dom,
                |r: u8| self.regions@[r as int].evictable as nat,
            ),
            cap_retiring: Map::new(
                reg_dom,
                |r: u8| self.regions@[r as int].retiring as nat,
            ),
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
        assert(s.hcache.dom() =~= Set::empty());
        assert(s.remote =~= Set::empty());
        assert(s.region_cap.dom() =~= Set::empty());
        assert(spec::spec_init(s));
        spec::lemma_spec_init_implies_inv(s);
        spec::lemma_spec_inv_implies_safety(s);
    }

    /// Concrete-to-abstract invariant bridge: for every reachable [`BufferPool`] satisfying
    /// [`BufferPool::inv`], its [`BufferPool::spec_view`] obeys abstract P3 unit disjointness
    /// and membership bounds, exact P6 free-unit accounting (`cap_free[r] == |free_in(r)|`),
    /// exact P7 region member cardinality (`region_cap[r] == |member_in(r)|`), and capacity
    /// conservation (`|free_in(r)| + |held_in(r)| <= region_cap[r]`).
    pub proof fn lemma_inv_refines_spec_conservation(&self)
        requires
            self.inv(),
        ensures
            ({
                let s = self.spec_view();
                &&& s.free.subset_of(s.member)
                &&& s.held.subset_of(s.member)
                &&& s.free.disjoint(s.held)
                &&& s.now == self.now_spec()
                &&& forall|r: u8| #[trigger] s.region_cap.dom().contains(r) ==> {
                    &&& spec::spec_region_units(s.member, r).len() == s.region_cap[r]
                    &&& spec::spec_free_in(s, r).len() == s.cap_free[r]
                    &&& spec::spec_free_in(s, r).len() + spec::spec_held_in(s, r).len()
                        <= s.region_cap[r]
                }
            }),
    {
        let s = self.spec_view();
        lemma_region_id_set_membership(self.regions@.len());
        lemma_pool_regions_sets(self.regions@);
        lemma_blocks_units_contained_and_disjoint(self.blocks@, self.regions@);

        assert forall|r: u8| #[trigger] s.region_cap.dom().contains(r) implies {
            &&& spec::spec_region_units(s.member, r).len() == s.region_cap[r]
            &&& spec::spec_free_in(s, r).len() == s.cap_free[r]
            &&& spec::spec_free_in(s, r).len() + spec::spec_held_in(s, r).len()
                <= s.region_cap[r]
        } by {
            let reg = self.regions@[r as int];
            lemma_region_units_props(reg, r);
            let ff = spec::spec_free_in(s, r);
            let fh = spec::spec_held_in(s, r);
            let fm = spec::spec_region_units(s.member, r);
            assert(ff =~= spec_region_free_units(reg));
            assert(fm =~= spec_region_member_units(reg));
            assert(ff.disjoint(fh));
            assert(ff.union(fh).subset_of(fm));
            vstd::set_lib::lemma_set_disjoint_lens(ff, fh);
            vstd::set_lib::lemma_len_subset(ff.union(fh), fm);
        };
    }

    /// Stutter-step refinement: any concrete operation that leaves [`BufferPool::spec_view`]
    /// unchanged refines [`spec::spec_next`] and preserves [`spec::spec_inv`] and safety P1–P8.
    pub proof fn lemma_stutter_refines_spec_next(pre: BufferPool, post: BufferPool)
        requires
            pre.spec_view() == post.spec_view(),
            spec::spec_inv(pre.spec_view()),
        ensures
            spec::spec_next(pre.spec_view(), post.spec_view()),
            spec::spec_inv(post.spec_view()),
            spec::spec_p1_isolation(post.spec_view()),
            spec::spec_p2_integrity(post.spec_view()),
            spec::spec_p3_conservation(post.spec_view()),
            spec::spec_p5_trial_visibility(post.spec_view()),
            spec::spec_p6_exactness(post.spec_view()),
            spec::spec_p7_capacity_identity(post.spec_view()),
            spec::spec_p8_copy_validity(post.spec_view()),
    {
        spec::lemma_spec_next_preserves_inv(pre.spec_view(), post.spec_view());
        spec::lemma_spec_inv_implies_safety(post.spec_view());
    }

    /// Clock-step refinement: a pure clock advance to `now` refines [`spec::spec_tick`] and
    /// [`spec::spec_next`], preserving [`spec::spec_inv`] and all safety properties P1–P8.
    pub proof fn lemma_tick_refines_spec_tick(pre: BufferPool, post: BufferPool, now: u64)
        requires
            spec::spec_inv(pre.spec_view()),
            post.spec_view() == (SpecPoolState { now, ..pre.spec_view() }),
        ensures
            spec::spec_tick(pre.spec_view(), post.spec_view(), now),
            spec::spec_next(pre.spec_view(), post.spec_view()),
            spec::spec_inv(post.spec_view()),
            spec::spec_p1_isolation(post.spec_view()),
            spec::spec_p2_integrity(post.spec_view()),
            spec::spec_p3_conservation(post.spec_view()),
            spec::spec_p5_trial_visibility(post.spec_view()),
            spec::spec_p6_exactness(post.spec_view()),
            spec::spec_p7_capacity_identity(post.spec_view()),
            spec::spec_p8_copy_validity(post.spec_view()),
    {
        let pre_s = pre.spec_view();
        let post_s = post.spec_view();
        assert(post_s.tasks =~= pre_s.tasks.map(|t: SpecTask|
            if (t.kind == spec::SpecTaskKind::Prefetch || t.kind == spec::SpecTaskKind::Put) && t.deadline <= now {
                SpecTask { expired: true, ..t }
            } else {
                t
            }
        ));
        assert(spec::spec_capacities_match(post_s)) by {
            assert forall|r: u8| #[trigger] post_s.region_cap.dom().contains(r) implies {
                &&& post_s.cap_free.dom().contains(r)
                &&& post_s.cap_evictable.dom().contains(r)
                &&& post_s.cap_retiring.dom().contains(r)
                &&& post_s.cap_free[r] == spec::spec_free_in(post_s, r).len()
                &&& post_s.cap_evictable[r] == spec::spec_evictable_in(post_s, r).len()
                &&& post_s.cap_retiring[r] == spec::spec_retired_in(post_s, r).len()
            } by {
                assert(spec::spec_free_in(post_s, r) =~= spec::spec_free_in(pre_s, r));
                assert(spec::spec_evictable_in(post_s, r) =~= spec::spec_evictable_in(pre_s, r));
                assert(spec::spec_retired_in(post_s, r) =~= spec::spec_retired_in(pre_s, r));
            };
        };
        assert(spec::spec_tick(pre_s, post_s, now));
        assert(spec::spec_next(pre_s, post_s));
        spec::lemma_spec_next_preserves_inv(pre_s, post_s);
        spec::lemma_spec_inv_implies_safety(post_s);
    }

    /// Monotonic `completed` advance refinement: advancing `(client, group)`'s `completed` word
    /// with no due deferred work refines [`spec::spec_advance`] and [`spec::spec_next`],
    /// preserving [`spec::spec_inv`] and all safety properties P1–P8.
    pub proof fn lemma_advance_refines_spec_advance(
        pre: BufferPool,
        post: BufferPool,
        client: ClientId,
        group: GroupId,
        completed: u64,
    )
        requires
            spec::spec_inv(pre.spec_view()),
            pre.spec_view().completed.dom().contains((client, group)),
            completed > pre.spec_view().completed[(client, group)],
            post.spec_view() == (SpecPoolState {
                completed: pre.spec_view().completed.insert((client, group), completed),
                ..pre.spec_view()
            }),
        ensures
            spec::spec_advance(pre.spec_view(), post.spec_view(), (client, group), completed),
            spec::spec_next(pre.spec_view(), post.spec_view()),
            spec::spec_inv(post.spec_view()),
            spec::spec_p1_isolation(post.spec_view()),
            spec::spec_p2_integrity(post.spec_view()),
            spec::spec_p3_conservation(post.spec_view()),
            spec::spec_p5_trial_visibility(post.spec_view()),
            spec::spec_p6_exactness(post.spec_view()),
            spec::spec_p7_capacity_identity(post.spec_view()),
            spec::spec_p8_copy_validity(post.spec_view()),
    {
        let pre_s = pre.spec_view();
        let post_s = post.spec_view();
        assert(spec::spec_capacities_match(post_s)) by {
            assert forall|r: u8| #[trigger] post_s.region_cap.dom().contains(r) implies {
                &&& post_s.cap_free.dom().contains(r)
                &&& post_s.cap_evictable.dom().contains(r)
                &&& post_s.cap_retiring.dom().contains(r)
                &&& post_s.cap_free[r] == spec::spec_free_in(post_s, r).len()
                &&& post_s.cap_evictable[r] == spec::spec_evictable_in(post_s, r).len()
                &&& post_s.cap_retiring[r] == spec::spec_retired_in(post_s, r).len()
            } by {
                assert(spec::spec_free_in(post_s, r) =~= spec::spec_free_in(pre_s, r));
                assert(spec::spec_evictable_in(post_s, r) =~= spec::spec_evictable_in(pre_s, r));
                assert(spec::spec_retired_in(post_s, r) =~= spec::spec_retired_in(pre_s, r));
            };
        };
        assert(spec::spec_advance(pre_s, post_s, (client, group), completed));
        assert(spec::spec_next(pre_s, post_s));
        spec::lemma_spec_next_preserves_inv(pre_s, post_s);
        spec::lemma_spec_inv_implies_safety(post_s);
    }
}

} // verus!
