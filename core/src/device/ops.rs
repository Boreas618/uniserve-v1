//! Executable `DeviceModel` transitions, dynamic growth methods, queries, and `Machine` impl.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use super::invariants::*;
#[cfg(verus_keep_ghost)]
use super::proofs::*;
#[cfg(verus_keep_ghost)]
use super::types::PointView;
use super::types::{
    DeviceInput, DeviceModel, DeviceOutput, Item, LeaseRecord, Mapping, PendingItem, PointRecord,
    RangeRecord, Rule, TableSlot, TableWrite, UnitRecord, UseRecord, vec_replace,
};
use crate::collections::{DenseMap, FifoQueue};
use crate::machine::Machine;

verus! {

#[derive(Clone, Copy)]
struct IssueArgs {
    stream: usize,
    rank: Option<usize>,
    batch: u64,
    range: usize,
    write: bool,
    fill: bool,
    moved: bool,
    lease: Option<usize>,
    tables: bool,
}

// ----------------------------------------------------------------------------------------------
// The executable machine.
// ----------------------------------------------------------------------------------------------

impl DeviceModel {
    /// A machine with `streams` streams, `ranks` ranks, one range per entry of `direct` (directly
    /// addressed and unmapped where it is true, a page otherwise), `units` held arena units, and
    /// one device-table entry per element of `entry_streams` (naming the entry's owning stream).
    pub fn new(
        streams: usize,
        ranks: usize,
        direct: &Vec<bool>,
        units: usize,
        entry_streams: &Vec<usize>,
    ) -> (m: Self)
        requires
            forall|e: int| 0 <= e < entry_streams@.len() ==> entry_streams@[e] < streams,
        ensures
            m.inv(),
            Self::spec_init(m, streams as nat, ranks as nat, direct@, units as nat, entry_streams@),
    {
        let mut pending_items: Vec<FifoQueue<PendingItem>> = Vec::new();
        let mut items_len: Vec<usize> = Vec::new();
        let mut passed: Vec<usize> = Vec::new();
        let mut lost: Vec<bool> = Vec::new();
        let mut horizon: Vec<Vec<usize>> = Vec::new();
        let mut observed: Vec<usize> = Vec::new();
        let mut stream_has_entries: Vec<bool> = Vec::new();
        let mut s = 0;
        while s < streams
            invariant
                s <= streams,
                pending_items@.len() == s,
                items_len@.len() == s,
                passed@.len() == s,
                lost@.len() == s,
                horizon@.len() == s,
                observed@.len() == s,
                stream_has_entries@.len() == s,
                forall|i: int| 0 <= i < s ==> (#[trigger] pending_items@[i]).wf()
                    && pending_items@[i].view() == Seq::<PendingItem>::empty(),
                forall|i: int| 0 <= i < s ==> #[trigger] items_len@[i] == 0,
                forall|i: int| 0 <= i < s ==> #[trigger] passed@[i] == 0,
                forall|i: int| 0 <= i < s ==> !(#[trigger] lost@[i]),
                forall|i: int| 0 <= i < s ==> #[trigger] observed@[i] == 0,
                forall|i: int| 0 <= i < s ==> !(#[trigger] stream_has_entries@[i]),
                forall|i: int| 0 <= i < s ==> (#[trigger] horizon@[i])@ == Seq::new(streams as nat, |t: int| 0usize),
            decreases streams - s,
        {
            let mut row: Vec<usize> = Vec::new();
            let mut t = 0;
            while t < streams
                invariant
                    t <= streams,
                    row@ == Seq::new(t as nat, |k: int| 0usize),
                decreases streams - t,
            {
                row.push(0);
                t += 1;
                proof {
                    assert(row@ =~= Seq::new(t as nat, |k: int| 0usize));
                }
            }
            pending_items.push(FifoQueue::new());
            items_len.push(0);
            passed.push(0);
            lost.push(false);
            horizon.push(row);
            observed.push(0);
            stream_has_entries.push(false);
            s += 1;
        }

        let mut reported: Vec<u64> = Vec::new();
        let mut r = 0;
        while r < ranks
            invariant
                r <= ranks,
                reported@ == Seq::new(r as nat, |k: int| 0u64),
            decreases ranks - r,
        {
            reported.push(0);
            r += 1;
            proof {
                assert(reported@ =~= Seq::new(r as nat, |k: int| 0u64));
            }
        }

        let mut ranges: Vec<RangeRecord> = Vec::new();
        let mut range_first: Vec<Option<(usize, UseRecord)>> = Vec::new();
        let mut range_extra: Vec<Vec<(usize, UseRecord)>> = Vec::new();
        let mut x = 0;
        while x < direct.len()
            invariant
                x <= direct@.len(),
                ranges@ == Seq::new(
                    x as nat,
                    |k: int| RangeRecord {
                        direct: direct@[k],
                        read_only: false,
                        guard: false,
                        table_slot: false,
                        mapping: if direct@[k] { Mapping::Free } else { Mapping::Owned },
                        epoch: 0,
                        written: None,
                        remapped: 0,
                    },
                ),
                range_first@.len() == x,
                forall|k: int| 0 <= k < x ==> #[trigger] range_first@[k] is None,
                range_extra@.len() == x,
                forall|k: int| 0 <= k < x ==> (#[trigger] range_extra@[k])@.len() == 0,
            decreases direct@.len() - x,
        {
            let leased = direct[x];
            ranges.push(RangeRecord {
                direct: leased,
                read_only: false,
                guard: false,
                table_slot: false,
                mapping: if leased { Mapping::Free } else { Mapping::Owned },
                epoch: 0,
                written: None,
                remapped: 0,
            });
            range_first.push(None);
            range_extra.push(Vec::new());
            x += 1;
            proof {
                assert(ranges@ =~= Seq::new(
                    x as nat,
                    |k: int| RangeRecord {
                        direct: direct@[k],
                        read_only: false,
                        guard: false,
                        table_slot: false,
                        mapping: if direct@[k] { Mapping::Free } else { Mapping::Owned },
                        epoch: 0,
                        written: None,
                        remapped: 0,
                    },
                ));
            }
        }

        let mut unit_records: Vec<UnitRecord> = Vec::new();
        let mut tbl_refs: Vec<usize> = Vec::new();
        let mut dtbl_refs: Vec<usize> = Vec::new();
        let mut u = 0;
        while u < units
            invariant
                u <= units,
                unit_records@ == Seq::new(u as nat, |k: int| UnitRecord { held: true, grown: 0, stamp: 0 }),
                tbl_refs@ == Seq::new(u as nat, |k: int| 0usize),
                dtbl_refs@ == Seq::new(u as nat, |k: int| 0usize),
            decreases units - u,
        {
            unit_records.push(UnitRecord { held: true, grown: 0, stamp: 0 });
            tbl_refs.push(0);
            dtbl_refs.push(0);
            u += 1;
            proof {
                assert(unit_records@ =~= Seq::new(u as nat, |k: int| UnitRecord { held: true, grown: 0, stamp: 0 }));
                assert(tbl_refs@ =~= Seq::new(u as nat, |k: int| 0usize));
                assert(dtbl_refs@ =~= Seq::new(u as nat, |k: int| 0usize));
            }
        }

        let mut owned_entry_streams: Vec<usize> = Vec::new();
        let mut tbl: Vec<TableSlot> = Vec::new();
        let mut dtbl: Vec<TableSlot> = Vec::new();
        let mut e = 0;
        while e < entry_streams.len()
            invariant
                e <= entry_streams@.len(),
                forall|k: int| 0 <= k < entry_streams@.len() ==> entry_streams@[k] < streams,
                stream_has_entries@.len() == streams,
                owned_entry_streams@ == entry_streams@.subrange(0, e as int),
                tbl@ == Seq::new(e as nat, |k: int| TableSlot { unit: None, grown: 0 }),
                dtbl@ == Seq::new(e as nat, |k: int| TableSlot { unit: None, grown: 0 }),
                forall|k: int| 0 <= k < streams ==>
                    #[trigger] stream_has_entries@[k] == (exists|j: int| 0 <= j < e && entry_streams@[j] == k),
            decreases entry_streams@.len() - e,
        {
            let owner = entry_streams[e];
            owned_entry_streams.push(owner);
            tbl.push(TableSlot { unit: None, grown: 0 });
            dtbl.push(TableSlot { unit: None, grown: 0 });
            stream_has_entries.set(owner, true);
            let ghost prev_e = e as int;
            e += 1;
            proof {
                assert(owned_entry_streams@ =~= entry_streams@.subrange(0, e as int));
                assert(tbl@ =~= Seq::new(e as nat, |k: int| TableSlot { unit: None, grown: 0 }));
                assert(dtbl@ =~= Seq::new(e as nat, |k: int| TableSlot { unit: None, grown: 0 }));
                assert forall|k: int| 0 <= k < streams implies
                    #[trigger] stream_has_entries@[k] == (exists|j: int| 0 <= j < e && entry_streams@[j] == k) by {
                    if k == owner as int {
                        assert(0 <= prev_e < e && entry_streams@[prev_e] == k);
                    } else if stream_has_entries@[k] {
                        let j = choose|j: int| 0 <= j < prev_e && entry_streams@[j] == k;
                        assert(0 <= j < e && entry_streams@[j] == k);
                    } else {
                        assert forall|j: int| 0 <= j < e implies entry_streams@[j] != k by {};
                    }
                };
            }
        }

        let m = DeviceModel {
            pending_items,
            items_len,
            passed,
            lost,
            horizon,
            observed,
            live_uses: Vec::new(),
            range_first,
            range_extra,
            active_ranges: Vec::new(),
            uses_len: 0,
            live_points: DenseMap::new(),
            points_len: 0,
            reported,
            live_leases: DenseMap::new(),
            leases_len: 0,
            ranges,
            entry_streams: owned_entry_streams,
            stream_has_entries,
            units: unit_records,
            tbl,
            dtbl,
            tbl_refs,
            dtbl_refs,
            twrites_len: 0,
            fault: false,
            outputs: FifoQueue::new(),
            ghost_items: Ghost(Seq::new(streams as nat, |_s: int| Seq::<Item>::empty())),
            ghost_uses: Ghost(Seq::<UseRecord>::empty()),
            ghost_points: Ghost(Seq::<PointView>::empty()),
            ghost_forgotten: Ghost(Set::<usize>::empty()),
            ghost_leases: Ghost(Seq::<LeaseRecord>::empty()),
            ghost_twrites: Ghost(Seq::<TableWrite>::empty()),
        };
        proof {
            let n = streams as nat;
            assert(m.spec_items() =~= Seq::new(n, |s: int| Seq::<Item>::empty()));
            assert(m.spec_horizon() =~= Seq::new(n, |s: int| Seq::new(n, |t: int| 0usize)));
            assert(m.spec_passed() =~= Seq::new(n, |s: int| 0usize));
            assert(m.spec_lost() =~= Seq::new(n, |s: int| false));
            assert(m.spec_observed() =~= Seq::new(n, |s: int| 0usize));
            assert(m.spec_points() =~= Seq::<PointView>::empty());
            assert(m.spec_entry_streams() =~= entry_streams@);
            reveal(shape);
            reveal(bounded);
            reveal(items_named);
            reveal(uses_placed);
            reveal(uses_valid);
            reveal(points_placed);
            reveal(leases_valid);
            reveal(ranges_valid);
            reveal(covers_recorded);
            reveal(horizons);
            reveal(waits_passed);
            reveal(covers_passed);
            reveal(truth);
            reveal(ordered);
            reveal(completion);
            reveal(leased);
            reveal(sourced);
            reveal(issued_after_remap);
            reveal(no_ro_writes);
            reveal(table_overwrite_after_leased);
            reveal(stream_ordered);
            reveal(tables_shape);
            reveal(uses_tables_valid);
            reveal(twrites_valid);
            reveal(tbl_current);
            reveal(dtbl_passed);
            reveal(tbl_held);
            reveal(entries_safe);
            reveal(items_compacted);
            reveal(pending_waits_valid);
            reveal(uses_compacted);
            reveal(range_uses_compacted);
            reveal(points_compacted);
            reveal(leases_compacted);
            reveal(table_refs_valid);
            assert forall|k: int, t: int| #![trigger m.spec_horizon()[k][t]] 0 <= k < n && 0 <= t < n implies
                m.spec_horizon()[k][t] as int == horizon_at(m.spec_items(), m.spec_points(), k, m.spec_items()[k].len() as int, t) by {
                assert(m.spec_items()[k].len() == 0);
            };
            assert forall|idx: int| #![trigger m.spec_tbl()[idx]] 0 <= idx < m.spec_entry_streams().len() implies
                m.spec_tbl()[idx] == tbl_at(m.spec_items(), m.spec_twrites(), m.spec_entry_streams()[idx] as int, idx, m.spec_items()[m.spec_entry_streams()[idx] as int].len() as int) by {
                assert(m.spec_items()[m.spec_entry_streams()[idx] as int].len() == 0);
            };
            assert forall|idx: int| #![trigger m.spec_dtbl()[idx]] 0 <= idx < m.spec_entry_streams().len() implies
                m.spec_dtbl()[idx] == tbl_at(m.spec_items(), m.spec_twrites(), m.spec_entry_streams()[idx] as int, idx, m.spec_passed()[m.spec_entry_streams()[idx] as int] as int) by {
                assert(m.spec_passed()[m.spec_entry_streams()[idx] as int] == 0);
            };
            assert forall|k: int| 0 <= k < units implies
                #[trigger] m.tbl_refs@[k] as int == count_unit(m.tbl@, k as usize, m.tbl@.len() as int) by {
                lemma_count_unit_zero(m.tbl@, k as usize, m.tbl@.len() as int);
            };
            assert forall|k: int| 0 <= k < units implies
                #[trigger] m.dtbl_refs@[k] as int == count_unit(m.dtbl@, k as usize, m.dtbl@.len() as int) by {
                lemma_count_unit_zero(m.dtbl@, k as usize, m.dtbl@.len() as int);
            };
            assert(m.live_points.dom_spec() =~= Set::empty());
            assert(m.live_leases.dom_spec() =~= Set::empty());
        }
        m
    }

    /// Refuses the input: the state stays, and the refusal is the next output.
    fn refuse(&mut self, rule: Rule)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_refused(*old(self), *final(self), rule),
    {
        let ghost pre = *self;
        self.outputs.push_back(DeviceOutput::Refused { rule });
        proof {
            lemma_same(pre, *self);
        }
    }

    /// Whether a use record is ordered before the next item of stream `s` (`Known`).
    fn known(&self, s: usize, use_: UseRecord) -> (known: bool)
        requires
            self.inv(),
            s < self.spec_items().len(),
            use_.stream < self.spec_items().len(),
            match use_.rank {
                Some(r) => r < self.reported@.len(),
                None => true,
            },
        ensures
            known == (
                use_.pos < self.spec_horizon()[s as int][use_.stream as int]
                    || use_.pos < self.spec_observed()[use_.stream as int]
                    || match use_.rank {
                        Some(r) => use_.batch <= self.spec_reported()[r as int],
                        None => false,
                    }
            ),
    {
        proof {
            lemma_bounds(*self);
        }
        if use_.pos < self.horizon[s][use_.stream] || use_.pos < self.observed[use_.stream] {
            return true;
        }
        match use_.rank {
            Some(r) => use_.batch <= self.reported[r],
            None => false,
        }
    }

    /// The order rule's scan for a use on stream `s` of range `x` (writing if `w`): the number of
    /// an unended use of `x` on another stream, one of the two writing, that `s` is not ordered
    /// after (`None` when every such use is known). Reads only the per-range live index, so the
    /// scan costs the live uses of `x`, not every live use.
    fn unordered_use(&self, s: usize, x: usize, w: bool) -> (found: Option<usize>)
        requires
            self.inv(),
            s < self.spec_items().len(),
            x < self.ranges@.len(),
        ensures
            match found {
                Some(a) => {
                    &&& (a as int) < self.spec_uses().len()
                    &&& self.spec_uses()[a as int].stream != s
                    &&& self.spec_uses()[a as int].range == x
                    &&& (self.spec_uses()[a as int].write || w)
                    &&& !self.spec_known(s as int, a as int)
                },
                None => forall|a: int|
                    0 <= a < self.spec_uses().len()
                        && self.spec_uses()[a].stream != s
                        && self.spec_uses()[a].range == x
                        && (self.spec_uses()[a].write || w) ==> self.spec_known(s as int, a),
            },
    {
        proof {
            lemma_bounds(*self);
        }
        if let Some((id, other)) = self.range_first[x] {
            if other.stream != s && other.range == x && (other.write || w) && !self.known(s, other) {
                proof {
                    assert(self.spec_uses()[id as int] == other);
                }
                return Some(id);
            }
        }
        let mut i = 0;
        while i < self.range_extra[x].len()
            invariant
                self.inv(),
                s < self.spec_items().len(),
                x < self.ranges@.len(),
                self.range_first@.len() == self.ranges@.len(),
                self.range_extra@.len() == self.ranges@.len(),
                i <= self.range_extra@[x as int]@.len(),
                forall|k: int|
                    0 <= k < i && (#[trigger] self.range_extra@[x as int]@[k]).1.stream != s
                        && self.range_extra@[x as int]@[k].1.range == x
                        && (self.range_extra@[x as int]@[k].1.write || w) ==>
                        self.spec_known(s as int, self.range_extra@[x as int]@[k].0 as int),
            decreases self.range_extra@[x as int]@.len() - i,
        {
            proof {
                lemma_bounds(*self);
            }
            let (id, other) = self.range_extra[x][i];
            if other.stream != s && other.range == x && (other.write || w) && !self.known(s, other) {
                proof {
                    assert(self.spec_uses()[id as int] == other);
                }
                return Some(id);
            }
            i += 1;
        }
        proof {
            reveal(range_uses_compacted);
            assert forall|a: int|
                0 <= a < self.spec_uses().len()
                    && self.spec_uses()[a].stream != s
                    && self.spec_uses()[a].range == x
                    && (self.spec_uses()[a].write || w) implies self.spec_known(s as int, a) by {
                if !self.spec_ended(a) {
                    let in_first = match self.range_first@[x as int] {
                        Some(entry) => entry.0 == a,
                        None => false,
                    };
                    if in_first {
                        assert(self.range_first@[x as int].unwrap().1 == self.spec_uses()[a]);
                    } else {
                        let k = choose|k: int|
                            0 <= k < self.range_extra@[x as int]@.len()
                                && (#[trigger] self.range_extra@[x as int]@[k]).0 == a;
                        assert(self.range_extra@[x as int]@[k].1 == self.spec_uses()[a]);
                    }
                }
            };
        }
        None
    }

    fn has_other_live_lease(&self, x: usize, my_lease: usize) -> (other: bool)
        requires
            self.inv(),
            x < self.spec_ranges().len(),
        ensures
            other == exists|l: int|
                0 <= l < self.spec_leases().len()
                    && l != my_lease as int
                    && self.spec_leases()[l].range == x
                    && self.spec_leases()[l].live,
    {
        proof {
            reveal(leases_compacted);
            self.live_leases.lemma_wf_lens();
        }
        let mut idx = 0;
        while idx < self.live_leases.len()
            invariant
                self.inv(),
                x < self.spec_ranges().len(),
                self.live_leases.wf(),
                idx <= self.live_leases.keys_spec().len(),
                forall|k: int| 0 <= k < idx ==>
                    #[trigger] self.live_leases.keys_spec()[k] == my_lease
                        || self.live_leases.vals_spec()[k].range != x,
            decreases self.live_leases.keys_spec().len() - idx,
        {
            let key = *self.live_leases.key_at(idx);
            let rec = *self.live_leases.val_at(idx);
            if key != my_lease && rec.range == x {
                proof {
                    self.live_leases.lemma_map_view_at(idx as int);
                    reveal(leases_compacted);
                    assert((key as int) < self.spec_leases().len());
                    assert(self.spec_leases()[key as int] == rec);
                    assert(self.spec_leases()[key as int].live);
                }
                return true;
            }
            idx += 1;
        }
        proof {
            reveal(leases_compacted);
            assert forall|l: int| 0 <= l < self.spec_leases().len()
                && l != my_lease as int && self.spec_leases()[l].range == x implies
                !self.spec_leases()[l].live by {
                if self.spec_leases()[l].live {
                    let lu = l as usize;
                    assert(self.live_leases.dom_spec().contains(lu));
                    assert(self.live_leases.keys_spec().contains(lu));
                    let k = choose|k: int| 0 <= k < self.live_leases.keys_spec().len()
                        && self.live_leases.keys_spec()[k] == lu;
                    self.live_leases.lemma_map_view_at(k);
                    assert(self.live_leases.vals_spec()[k] == self.spec_leases()[l]);
                }
            };
        }
        false
    }

    fn check_issue_refusal(&self, args: IssueArgs) -> (res: Option<Rule>)
        requires
            self.inv(),
        ensures
            res == self.spec_issue_refusal(
                args.stream,
                args.rank,
                args.batch,
                args.range,
                args.write,
                args.fill,
                args.lease,
            ),
            res is None ==> args.stream < self.items_len.len()
                && args.range < self.ranges.len()
                && self.items_len[args.stream as int] < usize::MAX - 1
                && self.uses_len < usize::MAX - 1,
    {
        let (s, r, b, x, w, f, l) = (
            args.stream,
            args.rank,
            args.batch,
            args.range,
            args.write,
            args.fill,
            args.lease,
        );
        proof {
            lemma_bounds(*self);
        }
        if s >= self.items_len.len() || x >= self.ranges.len() {
            return Some(Rule::Unknown);
        }
        if self.items_len[s] >= usize::MAX - 1 || self.uses_len >= usize::MAX - 1 {
            return Some(Rule::Capacity);
        }
        if f && !w {
            return Some(Rule::Access);
        }
        if self.ranges[x].guard {
            return Some(Rule::Guard);
        }
        if w && self.ranges[x].read_only {
            return Some(Rule::ReadOnly);
        }
        let batched = match r {
            None => b == 0,
            Some(rank) => rank < self.reported.len() && b != 0 && b > self.reported[rank],
        };
        if !batched {
            return Some(Rule::Batch);
        }
        let direct = self.ranges[x].direct;
        if direct {
            let leased = match l {
                Some(lease) => match self.live_leases.get(&lease) {
                    Some(rec) => rec.range == x,
                    None => false,
                },
                None => false,
            };
            if !leased {
                proof {
                    reveal(leases_compacted);
                }
                return Some(Rule::Lease);
            }
        } else if l.is_some() {
            return Some(Rule::Lease);
        }
        if w && self.ranges[x].table_slot {
            proof {
                reveal(ranges_valid);
            }
            let my_lease = match l {
                Some(lease) => lease,
                None => return Some(Rule::Lease),
            };
            if self.has_other_live_lease(x, my_lease) {
                return Some(Rule::TableLease);
            }
        }
        let last = self.ranges[x].written;
        if !w && last.is_none() {
            return Some(Rule::Unwritten);
        }
        if self.unordered_use(s, x, w).is_some() {
            return Some(Rule::Order);
        }
        proof {
            reveal(leases_compacted);
        }
        None
    }

    #[verifier::loop_isolation(false)]
    fn issue(&mut self, args: IssueArgs)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_issue(
                *old(self),
                *final(self),
                args.stream,
                args.rank,
                args.batch,
                args.range,
                args.write,
                args.fill,
                args.moved,
                args.lease,
                args.tables,
            ),
    {
        if let Some(rule) = self.check_issue_refusal(args) {
            return self.refuse(rule);
        }
        let (s, r, b, x, w, f, m, l, tables) = (
            args.stream,
            args.rank,
            args.batch,
            args.range,
            args.write,
            args.fill,
            args.moved,
            args.lease,
            args.tables,
        );
        proof {
            lemma_bounds(*self);
        }

        let ghost pre = *self;
        let last = self.ranges[x].written;
        let pos = self.items_len[s];
        let number = self.uses_len;
        let epoch = self.ranges[x].epoch;
        let source = if w { None } else { last };
        let reads_tables = tables && self.stream_has_entries[s];
        let use_ = UseRecord {
            stream: s,
            rank: r,
            batch: b,
            range: x,
            write: w,
            fill: f,
            moved: m,
            lease: l,
            epoch,
            pos,
            source,
            tables: reads_tables,
        };
        self.live_uses.push((number, use_));
        if self.range_first[x].is_none() {
            if self.range_extra[x].is_empty() {
                self.active_ranges.push(x);
            }
            self.range_first.set(x, Some((number, use_)));
        } else {
            let mut bucket = vec_replace(&mut self.range_extra, x, Vec::new());
            bucket.push((number, use_));
            self.range_extra.set(x, bucket);
        }
        self.uses_len = number + 1;
        self.ghost_uses = Ghost(self.ghost_uses@.push(use_));
        if w && f {
            let mut range = self.ranges[x];
            range.written = Some(number);
            self.ranges.set(x, range);
        }
        let mut row = vec_replace(&mut self.pending_items, s, FifoQueue::new());
        row.push_back(PendingItem::Use(number));
        self.pending_items.set(s, row);
        self.items_len.set(s, pos + 1);
        self.ghost_items = Ghost(self.ghost_items@.update(s as int, self.ghost_items@[s as int].push(Item::Use(number))));
        proof {
            assert(pre.spec_issue_refusal(s, r, b, x, w, f, l) is None);
            assert(self.spec_uses() == pre.spec_uses().push(use_));
            if w && f {
                assert(self.spec_ranges() =~= pre.spec_ranges().update(
                    x as int,
                    RangeRecord { written: Some(pre.spec_uses().len() as usize), ..pre.spec_ranges()[x as int] },
                ));
            }
            assert(self.spec_items() =~= pre.spec_items().update(
                s as int,
                pre.spec_items()[s as int].push(Item::Use(number)),
            ));
            lemma_issue(pre, *self, s, r, b, x, w, f, m, l, tables);
            assert(items_compacted(
                self.pending_items@,
                self.items_len@,
                self.passed@,
                self.twrites_len,
                self.ghost_items@,
                self.ghost_twrites@,
            )) by {
                reveal(items_compacted);
                assert forall|st: int| 0 <= st < self.ghost_items@.len() implies {
                    &&& (#[trigger] self.pending_items@[st]).wf()
                    &&& self.items_len@[st] as nat == self.ghost_items@[st].len()
                    &&& self.passed@[st] <= self.items_len@[st]
                    &&& self.pending_items@[st].view().len() == self.ghost_items@[st].len() - self.passed@[st]
                    &&& forall|k: int| 0 <= k < self.pending_items@[st].view().len() ==> {
                        let pitem = #[trigger] self.pending_items@[st].view()[k];
                        &&& pitem.spec_item() == self.ghost_items@[st][self.passed@[st] as int + k]
                        &&& match pitem {
                            PendingItem::Table(tw, wt) => tw < self.ghost_twrites@.len() && self.ghost_twrites@[tw as int] == wt,
                            _ => true,
                        }
                    }
                } by {
                    if st == s as int {
                        assert(self.pending_items@[st].view() =~= pre.pending_items@[st].view().push(PendingItem::Use(number)));
                        assert forall|k: int| 0 <= k < self.pending_items@[st].view().len() implies {
                            let pitem = #[trigger] self.pending_items@[st].view()[k];
                            &&& pitem.spec_item() == self.ghost_items@[st][self.passed@[st] as int + k]
                            &&& match pitem {
                                PendingItem::Table(tw, wt) => tw < self.ghost_twrites@.len() && self.ghost_twrites@[tw as int] == wt,
                                _ => true,
                            }
                        } by {
                            if k < pre.pending_items@[st].view().len() {
                                assert(self.pending_items@[st].view()[k] == pre.pending_items@[st].view()[k]);
                            }
                        };
                    }
                };
            };
            assert(pending_waits_valid(self.pending_items@, self.ghost_points@)) by {
                reveal(pending_waits_valid);
                assert forall|st: int, k: int|
                    0 <= st < self.pending_items@.len() && 0 <= k < self.pending_items@[st].view().len() implies
                    match (#[trigger] self.pending_items@[st].view()[k]) {
                        PendingItem::Wait(p, ps, ppos) =>
                            p < self.ghost_points@.len()
                                && self.ghost_points@[p as int].0 == ps
                                && self.ghost_points@[p as int].1 == ppos,
                        _ => true,
                    } by {
                    if st == s as int && k < pre.pending_items@[st].view().len() {
                        assert(self.pending_items@[st].view()[k] == pre.pending_items@[st].view()[k]);
                    }
                };
            };
            assert(uses_compacted(self.live_uses@, self.uses_len, self.ghost_uses@, self.observed@)) by {
                reveal(uses_compacted);
                assert forall|a: int| #![trigger self.ghost_uses@[a]]
                    0 <= a < self.ghost_uses@.len() && !ended(self.ghost_uses@, self.observed@, a) implies
                    exists|k: int| 0 <= k < self.live_uses@.len() && (#[trigger] self.live_uses@[k]).0 == a by {
                    if a == number as int {
                        let k = pre.live_uses@.len() as int;
                        assert(self.live_uses@[k].0 == number);
                    } else {
                        assert(self.ghost_uses@[a] == pre.ghost_uses@[a]);
                        let k = choose|k: int| 0 <= k < pre.live_uses@.len() && (#[trigger] pre.live_uses@[k]).0 == a;
                        assert(self.live_uses@[k] == pre.live_uses@[k]);
                    }
                };
            };
            assert(range_uses_compacted(
                self.range_first@,
                self.range_extra@,
                self.active_ranges@,
                self.ghost_uses@,
                self.observed@,
                self.ranges@.len(),
            )) by {
                lemma_range_uses_push(
                    pre.range_first@,
                    pre.range_extra@,
                    pre.active_ranges@,
                    pre.ghost_uses@,
                    self.range_first@,
                    self.range_extra@,
                    self.active_ranges@,
                    self.observed@,
                    self.ranges@.len(),
                    x,
                    number,
                    use_,
                );
            };
        }
    }

    fn record(&mut self, s: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_record(*old(self), *final(self), s),
    {
        proof {
            lemma_bounds(*self);
        }
        if s >= self.items_len.len() {
            return self.refuse(Rule::Unknown);
        }
        if self.items_len[s] >= usize::MAX - 1 || self.points_len >= usize::MAX - 1 {
            return self.refuse(Rule::Capacity);
        }
        let ghost pre = *self;
        let pos = self.items_len[s];
        let number = self.points_len;
        let mut cover = self.horizon[s].clone();
        cover.set(s, pos);
        let ghost cover_view = cover@;
        let point = PointRecord { stream: s, pos, cover };
        let _ = self.live_points.insert(number, point);
        self.points_len = number + 1;
        self.ghost_points = Ghost(self.ghost_points@.push((s, pos, cover_view)));
        let mut row = vec_replace(&mut self.pending_items, s, FifoQueue::new());
        row.push_back(PendingItem::Record(number));
        self.pending_items.set(s, row);
        self.items_len.set(s, pos + 1);
        self.ghost_items = Ghost(self.ghost_items@.update(s as int, self.ghost_items@[s as int].push(Item::Record(number))));
        proof {
            assert(cover_view =~= pre.spec_horizon()[s as int].update(s as int, pos));
            assert(self.spec_points() =~= pre.spec_points().push((s, pos, pre.spec_horizon()[s as int].update(s as int, pos))));
            assert(self.spec_items() =~= pre.spec_items().update(
                s as int,
                pre.spec_items()[s as int].push(Item::Record(number)),
            ));
            lemma_record(pre, *self, s);
            reveal(items_compacted);
            reveal(pending_waits_valid);
            reveal(points_compacted);
            assert(items_compacted(
                self.pending_items@,
                self.items_len@,
                self.passed@,
                self.twrites_len,
                self.ghost_items@,
                self.ghost_twrites@,
            )) by {
                assert forall|st: int| 0 <= st < self.ghost_items@.len() implies {
                    &&& (#[trigger] self.pending_items@[st]).wf()
                    &&& self.items_len@[st] as nat == self.ghost_items@[st].len()
                    &&& self.passed@[st] <= self.items_len@[st]
                    &&& self.pending_items@[st].view().len() == self.ghost_items@[st].len() - self.passed@[st]
                    &&& forall|k: int| 0 <= k < self.pending_items@[st].view().len() ==> {
                        let pitem = #[trigger] self.pending_items@[st].view()[k];
                        &&& pitem.spec_item() == self.ghost_items@[st][self.passed@[st] as int + k]
                        &&& match pitem {
                            PendingItem::Table(tw, wt) => tw < self.ghost_twrites@.len() && self.ghost_twrites@[tw as int] == wt,
                            _ => true,
                        }
                    }
                } by {
                    if st == s as int {
                        assert(self.pending_items@[st].view() =~= pre.pending_items@[st].view().push(PendingItem::Record(number)));
                        assert forall|k: int| 0 <= k < self.pending_items@[st].view().len() implies {
                            let pitem = #[trigger] self.pending_items@[st].view()[k];
                            &&& pitem.spec_item() == self.ghost_items@[st][self.passed@[st] as int + k]
                            &&& match pitem {
                                PendingItem::Table(tw, wt) => tw < self.ghost_twrites@.len() && self.ghost_twrites@[tw as int] == wt,
                                _ => true,
                            }
                        } by {
                            if k < pre.pending_items@[st].view().len() {
                                assert(self.pending_items@[st].view()[k] == pre.pending_items@[st].view()[k]);
                            }
                        };
                    }
                };
            };
            assert(pending_waits_valid(self.pending_items@, self.ghost_points@)) by {
                assert forall|st: int, k: int|
                    0 <= st < self.pending_items@.len() && 0 <= k < self.pending_items@[st].view().len() implies
                    match (#[trigger] self.pending_items@[st].view()[k]) {
                        PendingItem::Wait(p, ps, ppos) =>
                            p < self.ghost_points@.len()
                                && self.ghost_points@[p as int].0 == ps
                                && self.ghost_points@[p as int].1 == ppos,
                        _ => true,
                    } by {
                    if st == s as int && k < pre.pending_items@[st].view().len() {
                        assert(self.pending_items@[st].view()[k] == pre.pending_items@[st].view()[k]);
                    }
                };
            };
            assert(points_compacted(
                self.live_points,
                self.points_len,
                self.ghost_points@,
                self.ghost_forgotten@,
            )) by {
                assert(self.live_points.map_view().dom() == self.live_points.dom_spec());
                assert(pre.live_points.map_view().dom() == pre.live_points.dom_spec());
                assert(!self.ghost_forgotten@.contains(number));
                assert forall|p: usize| #[trigger] self.live_points.dom_spec().contains(p) <==>
                    ((p as int) < self.ghost_points@.len() && !self.ghost_forgotten@.contains(p)) by {
                    assert(self.live_points.map_view().contains_key(p) <==> self.live_points.dom_spec().contains(p));
                    assert(pre.live_points.map_view().contains_key(p) <==> pre.live_points.dom_spec().contains(p));
                };
                assert forall|p: usize| #[trigger] self.live_points.dom_spec().contains(p) implies {
                    let rec = self.live_points.map_view()[p];
                    self.ghost_points@[p as int] == (rec.stream, rec.pos, rec.cover@)
                } by {
                    if p == number {
                        assert(self.live_points.map_view()[number] == point);
                    } else {
                        assert(pre.live_points.dom_spec().contains(p));
                        assert(self.live_points.map_view()[p] == pre.live_points.map_view()[p]);
                    }
                };
            };
        }
    }

    fn wait(&mut self, s: usize, p: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_wait(*old(self), *final(self), s, p),
    {
        proof {
            lemma_bounds(*self);
        }
        if s >= self.items_len.len() {
            return self.refuse(Rule::Unknown);
        }
        let idx = match self.live_points.find(&p) {
            Some(i) => i,
            None => {
                proof {
                    reveal(points_compacted);
                }
                return self.refuse(Rule::Unknown);
            },
        };
        proof {
            self.live_points.lemma_map_view_at(idx as int);
        }
        if self.items_len[s] >= usize::MAX - 1 {
            return self.refuse(Rule::Capacity);
        }
        let p_stream = self.live_points.val_at(idx).stream;
        let p_pos = self.live_points.val_at(idx).pos;
        if p_stream == s {
            return self.refuse(Rule::Wait);
        }
        let ghost pre = *self;
        let n = self.items_len.len();
        let mut raised = vec_replace(&mut self.horizon, s, Vec::new());
        let mut t = 0;
        while t < n
            invariant
                n == pre.spec_items().len(),
                s < n,
                self.live_points == pre.live_points,
                self.live_points.wf(),
                idx < self.live_points.keys_spec().len(),
                self.live_points.keys_spec()[idx as int] == p,
                self.live_points.dom_spec().contains(p),
                self.live_points.vals_spec()[idx as int] == self.live_points.map_view()[p],
                pre.live_points.map_view()[p].cover@.len() == n,
                pre.horizon@[s as int]@.len() == n,
                t <= n,
                raised@.len() == n,
                forall|k: int| 0 <= k < t ==> #[trigger] raised@[k] as int == spec_max(
                    pre.horizon@[s as int]@[k] as int,
                    pre.live_points.map_view()[p].cover@[k] as int,
                ),
                forall|k: int| t <= k < n ==> #[trigger] raised@[k] == pre.horizon@[s as int]@[k],
            decreases n - t,
        {
            let covered = self.live_points.val_at(idx).cover[t];
            if covered > raised[t] {
                raised.set(t, covered);
            }
            t += 1;
        }
        self.horizon.set(s, raised);
        let pos = self.items_len[s];
        let mut row = vec_replace(&mut self.pending_items, s, FifoQueue::new());
        row.push_back(PendingItem::Wait(p, p_stream, p_pos));
        self.pending_items.set(s, row);
        self.items_len.set(s, pos + 1);
        self.ghost_items = Ghost(self.ghost_items@.update(s as int, self.ghost_items@[s as int].push(Item::Wait(p))));
        proof {
            let raised_view = Seq::new(
                pre.spec_streams() as nat,
                |t: int| spec_max(pre.spec_horizon()[s as int][t] as int, pre.spec_points()[p as int].2[t] as int) as usize,
            );
            assert(raised@ =~= raised_view);
            assert(self.spec_horizon() =~= pre.spec_horizon().update(s as int, raised_view));
            assert(self.spec_items() =~= pre.spec_items().update(
                s as int,
                pre.spec_items()[s as int].push(Item::Wait(p)),
            ));
            assert(self.spec_points() == pre.spec_points());
            lemma_wait(pre, *self, s, p);
            reveal(items_compacted);
            reveal(pending_waits_valid);
            assert(items_compacted(
                self.pending_items@,
                self.items_len@,
                self.passed@,
                self.twrites_len,
                self.ghost_items@,
                self.ghost_twrites@,
            )) by {
                assert forall|st: int| 0 <= st < self.ghost_items@.len() implies {
                    &&& (#[trigger] self.pending_items@[st]).wf()
                    &&& self.items_len@[st] as nat == self.ghost_items@[st].len()
                    &&& self.passed@[st] <= self.items_len@[st]
                    &&& self.pending_items@[st].view().len() == self.ghost_items@[st].len() - self.passed@[st]
                    &&& forall|k: int| 0 <= k < self.pending_items@[st].view().len() ==> {
                        let pitem = #[trigger] self.pending_items@[st].view()[k];
                        &&& pitem.spec_item() == self.ghost_items@[st][self.passed@[st] as int + k]
                        &&& match pitem {
                            PendingItem::Table(tw, wt) => tw < self.ghost_twrites@.len() && self.ghost_twrites@[tw as int] == wt,
                            _ => true,
                        }
                    }
                } by {
                    if st == s as int {
                        assert(self.pending_items@[st].view() =~= pre.pending_items@[st].view().push(PendingItem::Wait(p, p_stream, p_pos)));
                        assert forall|k: int| 0 <= k < self.pending_items@[st].view().len() implies {
                            let pitem = #[trigger] self.pending_items@[st].view()[k];
                            &&& pitem.spec_item() == self.ghost_items@[st][self.passed@[st] as int + k]
                            &&& match pitem {
                                PendingItem::Table(tw, wt) => tw < self.ghost_twrites@.len() && self.ghost_twrites@[tw as int] == wt,
                                _ => true,
                            }
                        } by {
                            if k < pre.pending_items@[st].view().len() {
                                assert(self.pending_items@[st].view()[k] == pre.pending_items@[st].view()[k]);
                            }
                        };
                    }
                };
            };
            assert(pending_waits_valid(self.pending_items@, self.ghost_points@)) by {
                assert forall|st: int, k: int|
                    0 <= st < self.pending_items@.len() && 0 <= k < self.pending_items@[st].view().len() implies
                    match (#[trigger] self.pending_items@[st].view()[k]) {
                        PendingItem::Wait(q, ps, ppos) =>
                            q < self.ghost_points@.len()
                                && self.ghost_points@[q as int].0 == ps
                                && self.ghost_points@[q as int].1 == ppos,
                        _ => true,
                    } by {
                    if st == s as int && k < pre.pending_items@[st].view().len() {
                        assert(self.pending_items@[st].view()[k] == pre.pending_items@[st].view()[k]);
                    }
                };
            };
        }
    }

    fn pass(&mut self, s: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_pass(*old(self), *final(self), s),
    {
        proof {
            lemma_bounds(*self);
            reveal(items_named);
            reveal(items_compacted);
            reveal(pending_waits_valid);
        }
        if s >= self.items_len.len() {
            return self.refuse(Rule::Unknown);
        }
        if self.lost[s] {
            return self.refuse(Rule::Lost);
        }
        let at = self.passed[s];
        if at >= self.items_len[s] {
            return self.refuse(Rule::Passed);
        }
        let front = match self.pending_items[s].peek_front() {
            Some(it) => *it,
            None => return self.refuse(Rule::Passed),
        };
        proof {
            assert(self.pending_items@[s as int].view().len() > 0);
            assert(front == self.pending_items@[s as int].view()[0]);
            assert(front.spec_item() == self.spec_items()[s as int][at as int]);
        }
        match front {
            PendingItem::Wait(_q, ps, ppos) => {
                proof {
                    reveal(points_placed);
                    assert(self.spec_items()[s as int][at as int] == Item::Wait(_q));
                    assert(_q < self.spec_points().len());
                    assert(self.spec_points()[_q as int].0 == ps && self.spec_points()[_q as int].1 == ppos);
                    assert(ps < self.passed@.len());
                }
                if ppos >= self.passed[ps] {
                    return self.refuse(Rule::Passed);
                }
            },
            _ => {},
        }
        let ghost pre = *self;
        let mut row = vec_replace(&mut self.pending_items, s, FifoQueue::new());
        let _ = row.pop_front();
        self.pending_items.set(s, row);
        self.passed.set(s, at + 1);
        match front {
            PendingItem::Table(_tw, write) => {
                proof {
                    reveal(twrites_valid);
                    reveal(table_refs_valid);
                    assert(pre.spec_items()[s as int][at as int] == Item::Table(_tw));
                    assert(_tw < pre.spec_twrites().len() && pre.spec_twrites()[_tw as int] == write);
                    assert(write.entry < pre.dtbl@.len());
                }
                let prev = self.dtbl[write.entry].unit;
                let same = match (prev, write.unit) {
                    (Some(a), Some(b)) => a == b,
                    (None, None) => true,
                    _ => false,
                };
                if !same {
                    match prev {
                        Some(old_u) => {
                            proof {
                                reveal(table_refs_valid);
                                lemma_count_unit_gt_zero(pre.dtbl@, old_u, write.entry as int, pre.dtbl@.len() as int);
                            }
                            let c = self.dtbl_refs[old_u];
                            self.dtbl_refs.set(old_u, c - 1);
                        },
                        None => {},
                    }
                    match write.unit {
                        Some(new_u) => {
                            let _dtbl_len = self.dtbl.len();
                            proof {
                                reveal(table_refs_valid);
                                assert(self.dtbl_refs@[new_u as int] == pre.dtbl_refs@[new_u as int]);
                                lemma_count_unit_lt(pre.dtbl@, new_u, write.entry as int, pre.dtbl@.len() as int);
                            }
                            let c = self.dtbl_refs[new_u];
                            self.dtbl_refs.set(new_u, c + 1);
                        },
                        None => {},
                    }
                }
                let new_slot = TableSlot { unit: write.unit, grown: write.grown };
                self.dtbl.set(write.entry, new_slot);
                let _n_units = self.units.len();
                proof {
                    reveal(table_refs_valid);
                    assert(self.dtbl@ =~= pre.dtbl@.update(write.entry as int, new_slot));
                    assert forall|k: int| 0 <= k < _n_units implies
                        #[trigger] self.tbl_refs@[k] as int == count_unit(self.tbl@, k as usize, self.tbl@.len() as int) by {};
                    assert forall|k: int| 0 <= k < _n_units implies
                        #[trigger] self.dtbl_refs@[k] as int == count_unit(self.dtbl@, k as usize, self.dtbl@.len() as int) by {
                        lemma_count_unit_update(pre.dtbl@, write.entry as int, new_slot, k as usize, pre.dtbl@.len() as int);
                    };
                }
            },
            _ => {},
        }
        proof {
            assert(self.spec_passed() == pre.spec_passed().update(s as int, (at + 1) as usize));
            // Under `pre.inv()`, no table-reading step passing now can see a stale entry, so
            // `step_fault` in `spec_pass` is false and `self.fault` stays false.
            match front {
                PendingItem::Use(u) => {
                    reveal(truth);
                    reveal(dtbl_passed);
                    reveal(entries_safe);
                    if pre.spec_uses()[u as int].tables {
                        assert(pre.spec_uses()[u as int].stream == s && pre.spec_uses()[u as int].pos == at);
                        assert(pre.spec_observed()[s as int] <= pre.spec_passed()[s as int]);
                        assert(!ended(pre.spec_uses(), pre.spec_observed(), u as int));
                        assert forall|e: int|
                            0 <= e < pre.spec_entry_streams().len() && pre.spec_entry_streams()[e] == s implies
                            match pre.spec_dtbl()[e].unit {
                                Some(unit) => pre.spec_units()[unit as int].held
                                    && pre.spec_units()[unit as int].grown == pre.spec_dtbl()[e].grown,
                                None => true,
                            } by {
                            assert(pre.spec_dtbl()[e] == tbl_at(pre.spec_items(), pre.spec_twrites(), s as int, e, at as int));
                        };
                    }
                },
                PendingItem::Table(tw, write) => {
                    let w = pre.spec_twrites()[tw as int];
                    assert(w == write);
                    assert(self.spec_dtbl() =~= pre.spec_dtbl().update(
                        w.entry as int,
                        TableSlot { unit: w.unit, grown: w.grown },
                    ));
                },
                _ => {},
            }
            lemma_pass(pre, *self, s);
            assert(items_compacted(
                self.pending_items@,
                self.items_len@,
                self.passed@,
                self.twrites_len,
                self.ghost_items@,
                self.ghost_twrites@,
            )) by {
                assert forall|st: int| 0 <= st < self.ghost_items@.len() implies {
                    &&& (#[trigger] self.pending_items@[st]).wf()
                    &&& self.items_len@[st] as nat == self.ghost_items@[st].len()
                    &&& self.passed@[st] <= self.items_len@[st]
                    &&& self.pending_items@[st].view().len() == self.ghost_items@[st].len() - self.passed@[st]
                    &&& forall|k: int| 0 <= k < self.pending_items@[st].view().len() ==> {
                        let pitem = #[trigger] self.pending_items@[st].view()[k];
                        &&& pitem.spec_item() == self.ghost_items@[st][self.passed@[st] as int + k]
                        &&& match pitem {
                            PendingItem::Table(tw, wt) => tw < self.ghost_twrites@.len() && self.ghost_twrites@[tw as int] == wt,
                            _ => true,
                        }
                    }
                } by {
                    if st == s as int {
                        assert(self.pending_items@[st].view() =~= pre.pending_items@[st].view().subrange(1, pre.pending_items@[st].view().len() as int));
                        assert forall|k: int| 0 <= k < self.pending_items@[st].view().len() implies {
                            let pitem = #[trigger] self.pending_items@[st].view()[k];
                            &&& pitem.spec_item() == self.ghost_items@[st][self.passed@[st] as int + k]
                            &&& match pitem {
                                PendingItem::Table(tw, wt) => tw < self.ghost_twrites@.len() && self.ghost_twrites@[tw as int] == wt,
                                _ => true,
                            }
                        } by {
                            assert(self.pending_items@[st].view()[k] == pre.pending_items@[st].view()[k + 1]);
                        };
                    }
                };
            };
            assert(pending_waits_valid(self.pending_items@, self.ghost_points@)) by {
                assert forall|st: int, k: int|
                    0 <= st < self.pending_items@.len() && 0 <= k < self.pending_items@[st].view().len() implies
                    match (#[trigger] self.pending_items@[st].view()[k]) {
                        PendingItem::Wait(q, ps, ppos) =>
                            q < self.ghost_points@.len()
                                && self.ghost_points@[q as int].0 == ps
                                && self.ghost_points@[q as int].1 == ppos,
                        _ => true,
                    } by {
                    if st == s as int {
                        assert(self.pending_items@[st].view()[k] == pre.pending_items@[st].view()[k + 1]);
                    }
                };
            };
        }
    }

    fn lose(&mut self, s: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_lose(*old(self), *final(self), s),
    {
        proof {
            lemma_bounds(*self);
        }
        if s >= self.items_len.len() {
            return self.refuse(Rule::Unknown);
        }
        if self.lost[s] {
            return self.refuse(Rule::Lost);
        }
        let ghost pre = *self;
        self.lost.set(s, true);
        proof {
            reveal(shape);
            assert(self.spec_lost() == pre.spec_lost().update(s as int, true));
            assert(shape(self.spec_items(), self.spec_passed(), self.spec_lost(), self.spec_horizon(), self.spec_observed()));
        }
    }

    #[verifier::loop_isolation(false)]
    fn observe(&mut self, p: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_observe(*old(self), *final(self), p),
    {
        proof {
            lemma_bounds(*self);
        }
        let idx = match self.live_points.find(&p) {
            Some(i) => i,
            None => {
                proof {
                    reveal(points_compacted);
                }
                return self.refuse(Rule::Unknown);
            },
        };
        proof {
            self.live_points.lemma_map_view_at(idx as int);
        }
        let pt_stream = self.live_points.val_at(idx).stream;
        let pt_pos = self.live_points.val_at(idx).pos;
        if pt_pos >= self.passed[pt_stream] {
            return self.refuse(Rule::Passed);
        }
        let ghost pre = *self;
        let n = self.observed.len();
        let mut t = 0;
        while t < n
            invariant
                n == pre.spec_items().len(),
                n == pre.observed@.len(),
                self.observed@.len() == n,
                self.pending_items == pre.pending_items,
                self.items_len == pre.items_len,
                self.passed == pre.passed,
                self.lost == pre.lost,
                self.horizon == pre.horizon,
                self.live_uses == pre.live_uses,
                self.range_first == pre.range_first,
                self.range_extra == pre.range_extra,
                self.active_ranges == pre.active_ranges,
                self.uses_len == pre.uses_len,
                self.live_points == pre.live_points,
                self.points_len == pre.points_len,
                self.reported == pre.reported,
                self.live_leases == pre.live_leases,
                self.leases_len == pre.leases_len,
                self.ranges == pre.ranges,
                self.entry_streams == pre.entry_streams,
                self.stream_has_entries == pre.stream_has_entries,
                self.units == pre.units,
                self.tbl == pre.tbl,
                self.dtbl == pre.dtbl,
                self.tbl_refs == pre.tbl_refs,
                self.dtbl_refs == pre.dtbl_refs,
                self.twrites_len == pre.twrites_len,
                self.fault == pre.fault,
                self.outputs == pre.outputs,
                self.ghost_items == pre.ghost_items,
                self.ghost_uses == pre.ghost_uses,
                self.ghost_points == pre.ghost_points,
                self.ghost_forgotten == pre.ghost_forgotten,
                self.ghost_leases == pre.ghost_leases,
                self.ghost_twrites == pre.ghost_twrites,
                self.live_points.wf(),
                idx < self.live_points.keys_spec().len(),
                self.live_points.keys_spec()[idx as int] == p,
                self.live_points.dom_spec().contains(p),
                self.live_points.vals_spec()[idx as int] == self.live_points.map_view()[p],
                pre.live_points.map_view()[p].cover@.len() == n,
                t <= n,
                forall|k: int| 0 <= k < t ==> #[trigger] self.observed@[k] as int == spec_max(
                    pre.observed@[k] as int,
                    pre.live_points.map_view()[p].cover@[k] as int,
                ),
                forall|k: int| t <= k < n ==> #[trigger] self.observed@[k] == pre.observed@[k],
            decreases n - t,
        {
            let covered = self.live_points.val_at(idx).cover[t];
            if covered > self.observed[t] {
                self.observed.set(t, covered);
            }
            t += 1;
        }
        proof {
            assert(self.spec_observed() =~= Seq::new(
                pre.spec_streams() as nat,
                |k: int| spec_max(pre.spec_observed()[k] as int, pre.spec_points()[p as int].2[k] as int) as usize,
            ));
            reveal(uses_compacted);
            reveal(uses_placed);
            assert forall|a: int| #![trigger self.ghost_uses@[a]]
                0 <= a < self.ghost_uses@.len() && !ended(self.ghost_uses@, self.observed@, a) implies
                exists|k: int| 0 <= k < self.live_uses@.len() && (#[trigger] self.live_uses@[k]).0 == a by {
                assert(self.observed@[self.ghost_uses@[a].stream as int] >= pre.observed@[self.ghost_uses@[a].stream as int]);
                assert(!ended(pre.ghost_uses@, pre.observed@, a));
            };
        }
        // Compact out uses now known to have ended.
        let ghost raised_obs = self.observed@;
        let mut i: usize = 0;
        while i < self.live_uses.len()
            invariant
                self.observed@ == raised_obs,
                self.observed@.len() == n,
                self.pending_items == pre.pending_items,
                self.items_len == pre.items_len,
                self.passed == pre.passed,
                self.lost == pre.lost,
                self.horizon == pre.horizon,
                self.range_first == pre.range_first,
                self.range_extra == pre.range_extra,
                self.active_ranges == pre.active_ranges,
                self.uses_len == pre.uses_len,
                self.live_points == pre.live_points,
                self.points_len == pre.points_len,
                self.reported == pre.reported,
                self.live_leases == pre.live_leases,
                self.leases_len == pre.leases_len,
                self.ranges == pre.ranges,
                self.entry_streams == pre.entry_streams,
                self.stream_has_entries == pre.stream_has_entries,
                self.units == pre.units,
                self.tbl == pre.tbl,
                self.dtbl == pre.dtbl,
                self.tbl_refs == pre.tbl_refs,
                self.dtbl_refs == pre.dtbl_refs,
                self.twrites_len == pre.twrites_len,
                self.fault == pre.fault,
                self.outputs == pre.outputs,
                self.ghost_items == pre.ghost_items,
                self.ghost_uses == pre.ghost_uses,
                self.ghost_points == pre.ghost_points,
                self.ghost_forgotten == pre.ghost_forgotten,
                self.ghost_leases == pre.ghost_leases,
                self.ghost_twrites == pre.ghost_twrites,
                i <= self.live_uses@.len(),
                forall|j: int| #![trigger self.live_uses@[j]] 0 <= j < self.live_uses@.len() ==> {
                    &&& (self.live_uses@[j].0 as int) < self.ghost_uses@.len()
                    &&& self.live_uses@[j].1 == self.ghost_uses@[self.live_uses@[j].0 as int]
                    &&& self.live_uses@[j].1.stream < n
                },
                forall|a: int| #![trigger self.ghost_uses@[a]]
                    0 <= a < self.ghost_uses@.len() && !ended(self.ghost_uses@, self.observed@, a) ==>
                        exists|j: int| 0 <= j < self.live_uses@.len() && (#[trigger] self.live_uses@[j]).0 == a,
            decreases self.live_uses@.len() - i,
        {
            let (_, rec) = self.live_uses[i];
            if rec.pos < self.observed[rec.stream] {
                let ghost old_live = self.live_uses@;
                if let Some(last) = self.live_uses.pop() {
                    if i < self.live_uses.len() {
                        self.live_uses.set(i, last);
                    }
                    proof {
                        assert(ended(self.ghost_uses@, self.observed@, old_live[i as int].0 as int));
                        assert forall|a: int| #![trigger self.ghost_uses@[a]]
                            0 <= a < self.ghost_uses@.len() && !ended(self.ghost_uses@, self.observed@, a) implies
                            exists|j: int| 0 <= j < self.live_uses@.len() && (#[trigger] self.live_uses@[j]).0 == a by {
                            let k = choose|k: int| 0 <= k < old_live.len() && (#[trigger] old_live[k]).0 == a;
                            assert(k != i as int);
                            if k == old_live.len() - 1 {
                                assert(i < self.live_uses@.len());
                                assert(self.live_uses@[i as int] == last);
                                assert(self.live_uses@[i as int].0 == a);
                            } else {
                                assert(0 <= k < self.live_uses@.len());
                                assert(self.live_uses@[k] == old_live[k]);
                            }
                        };
                    }
                }
            } else {
                i += 1;
            }
        }
        proof {
            reveal(range_uses_compacted);
            reveal(uses_placed);
            assert forall|a: int| #![trigger self.ghost_uses@[a]]
                0 <= a < self.ghost_uses@.len() && !ended(self.ghost_uses@, self.observed@, a) implies {
                    let rx = self.ghost_uses@[a].range as int;
                    &&& 0 <= rx < self.range_first@.len()
                    &&& (match self.range_first@[rx] {
                            Some(entry) => entry.0 == a,
                            None => false,
                        }
                        || exists|k: int|
                            0 <= k < self.range_extra@[rx]@.len()
                                && (#[trigger] self.range_extra@[rx]@[k]).0 == a)
                } by {
                assert(self.observed@[self.ghost_uses@[a].stream as int]
                    >= pre.observed@[self.ghost_uses@[a].stream as int]);
                assert(!ended(pre.ghost_uses@, pre.observed@, a));
            };
        }
        // Compact out ended uses from every active range's inline slot and overflow bucket.
        self.compact_range_uses();
        proof {
            lemma_observe(pre, *self, p);
            reveal(uses_compacted);
            reveal(range_uses_compacted);
        }
    }

    /// Compacts ended uses out of every range's inline slot and overflow bucket listed in
    /// `active_ranges`, keeping per-range live indices bounded by in-flight uses.
    fn compact_range_uses(&mut self)
        requires
            old(self).observed@.len() == old(self).spec_items().len(),
            forall|a: int| #![trigger old(self).ghost_uses@[a]]
                0 <= a < old(self).ghost_uses@.len() ==> old(self).ghost_uses@[a].stream < old(self).observed@.len(),
            range_uses_compacted(
                old(self).range_first@,
                old(self).range_extra@,
                old(self).active_ranges@,
                old(self).ghost_uses@,
                old(self).observed@,
                old(self).ranges@.len(),
            ),
        ensures
            final(self).pending_items == old(self).pending_items,
            final(self).items_len == old(self).items_len,
            final(self).passed == old(self).passed,
            final(self).lost == old(self).lost,
            final(self).horizon == old(self).horizon,
            final(self).observed == old(self).observed,
            final(self).live_uses == old(self).live_uses,
            final(self).uses_len == old(self).uses_len,
            final(self).live_points == old(self).live_points,
            final(self).points_len == old(self).points_len,
            final(self).reported == old(self).reported,
            final(self).live_leases == old(self).live_leases,
            final(self).leases_len == old(self).leases_len,
            final(self).ranges == old(self).ranges,
            final(self).entry_streams == old(self).entry_streams,
            final(self).stream_has_entries == old(self).stream_has_entries,
            final(self).units == old(self).units,
            final(self).tbl == old(self).tbl,
            final(self).dtbl == old(self).dtbl,
            final(self).tbl_refs == old(self).tbl_refs,
            final(self).dtbl_refs == old(self).dtbl_refs,
            final(self).twrites_len == old(self).twrites_len,
            final(self).fault == old(self).fault,
            final(self).outputs == old(self).outputs,
            final(self).ghost_items == old(self).ghost_items,
            final(self).ghost_uses == old(self).ghost_uses,
            final(self).ghost_points == old(self).ghost_points,
            final(self).ghost_forgotten == old(self).ghost_forgotten,
            final(self).ghost_leases == old(self).ghost_leases,
            final(self).ghost_twrites == old(self).ghost_twrites,
            range_uses_compacted(
                final(self).range_first@,
                final(self).range_extra@,
                final(self).active_ranges@,
                final(self).ghost_uses@,
                final(self).observed@,
                final(self).ranges@.len(),
            ),
    {
        proof {
            reveal(range_uses_compacted);
        }
        let ghost n = self.observed@.len();
        let mut r_idx: usize = 0;
        while r_idx < self.active_ranges.len()
            invariant
                self.pending_items == old(self).pending_items,
                self.items_len == old(self).items_len,
                self.passed == old(self).passed,
                self.lost == old(self).lost,
                self.horizon == old(self).horizon,
                self.observed == old(self).observed,
                self.observed@.len() == n,
                self.live_uses == old(self).live_uses,
                self.uses_len == old(self).uses_len,
                self.live_points == old(self).live_points,
                self.points_len == old(self).points_len,
                self.reported == old(self).reported,
                self.live_leases == old(self).live_leases,
                self.leases_len == old(self).leases_len,
                self.ranges == old(self).ranges,
                self.entry_streams == old(self).entry_streams,
                self.stream_has_entries == old(self).stream_has_entries,
                self.units == old(self).units,
                self.tbl == old(self).tbl,
                self.dtbl == old(self).dtbl,
                self.tbl_refs == old(self).tbl_refs,
                self.dtbl_refs == old(self).dtbl_refs,
                self.twrites_len == old(self).twrites_len,
                self.fault == old(self).fault,
                self.outputs == old(self).outputs,
                self.ghost_items == old(self).ghost_items,
                self.ghost_uses == old(self).ghost_uses,
                self.ghost_points == old(self).ghost_points,
                self.ghost_forgotten == old(self).ghost_forgotten,
                self.ghost_leases == old(self).ghost_leases,
                self.ghost_twrites == old(self).ghost_twrites,
                forall|a: int| #![trigger self.ghost_uses@[a]]
                    0 <= a < self.ghost_uses@.len() ==> self.ghost_uses@[a].stream < n,
                r_idx <= self.active_ranges@.len(),
                self.range_first@.len() == self.ranges@.len(),
                self.range_extra@.len() == self.ranges@.len(),
                forall|j: int| 0 <= j < self.active_ranges@.len() ==>
                    (#[trigger] self.active_ranges@[j] as int) < self.range_first@.len(),
                forall|rx: int| 0 <= rx < self.range_first@.len() ==> match #[trigger] self.range_first@[rx] {
                    Some(entry) => {
                        &&& (entry.0 as int) < self.ghost_uses@.len()
                        &&& entry.1 == self.ghost_uses@[entry.0 as int]
                        &&& entry.1.range == rx
                    },
                    None => true,
                },
                forall|rx: int, k: int|
                    0 <= rx < self.range_extra@.len() && 0 <= k < (#[trigger] self.range_extra@[rx])@.len() ==> {
                        let entry = #[trigger] self.range_extra@[rx]@[k];
                        &&& (entry.0 as int) < self.ghost_uses@.len()
                        &&& entry.1 == self.ghost_uses@[entry.0 as int]
                        &&& entry.1.range == rx
                    },
                forall|a: int| #![trigger self.ghost_uses@[a]]
                    0 <= a < self.ghost_uses@.len() && !ended(self.ghost_uses@, self.observed@, a) ==> {
                        let rx = self.ghost_uses@[a].range as int;
                        &&& 0 <= rx < self.range_first@.len()
                        &&& (match self.range_first@[rx] {
                                Some(entry) => entry.0 == a,
                                None => false,
                            }
                            || exists|k: int|
                                0 <= k < self.range_extra@[rx]@.len()
                                    && (#[trigger] self.range_extra@[rx]@[k]).0 == a)
                    },
            decreases self.active_ranges@.len() - r_idx,
        {
            let rx = self.active_ranges[r_idx];
            if let Some((_fid, rec)) = self.range_first[rx] {
                if rec.pos < self.observed[rec.stream] {
                    let ghost prev_first = self.range_first@;
                    proof {
                        assert(prev_first[rx as int] == Some((_fid, rec)));
                        assert(ended(self.ghost_uses@, self.observed@, _fid as int));
                    }
                    self.range_first.set(rx, None);
                    proof {
                        assert forall|a: int| #![trigger self.ghost_uses@[a]]
                            0 <= a < self.ghost_uses@.len() && !ended(self.ghost_uses@, self.observed@, a) implies {
                                let r = self.ghost_uses@[a].range as int;
                                &&& 0 <= r < self.range_first@.len()
                                &&& (match self.range_first@[r] {
                                        Some(entry) => entry.0 == a,
                                        None => false,
                                    }
                                    || exists|k: int|
                                        0 <= k < self.range_extra@[r]@.len()
                                            && (#[trigger] self.range_extra@[r]@[k]).0 == a)
                            } by {
                            let r = self.ghost_uses@[a].range as int;
                            if r == rx as int {
                                assert(a != _fid as int);
                                assert(prev_first[r] == Some((_fid, rec)));
                                let k = choose|k: int|
                                    0 <= k < self.range_extra@[r]@.len()
                                        && (#[trigger] self.range_extra@[r]@[k]).0 == a;
                                assert(self.range_extra@[r]@[k].0 == a);
                            } else {
                                assert(self.range_first@[r] == prev_first[r]);
                            }
                        };
                    }
                }
            }
            if !self.range_extra[rx].is_empty() {
                let mut bucket = vec_replace(&mut self.range_extra, rx, Vec::new());
                let ghost orig_bucket = bucket@;
                let mut bi: usize = 0;
                while bi < bucket.len()
                    invariant
                        self.observed == old(self).observed,
                        self.observed@.len() == n,
                        forall|a: int| #![trigger self.ghost_uses@[a]]
                            0 <= a < self.ghost_uses@.len() ==> self.ghost_uses@[a].stream < n,
                        bi <= bucket@.len(),
                        forall|k: int| #![trigger bucket@[k]] 0 <= k < bucket@.len() ==> {
                            &&& (bucket@[k].0 as int) < self.ghost_uses@.len()
                            &&& bucket@[k].1 == self.ghost_uses@[bucket@[k].0 as int]
                            &&& bucket@[k].1.range == rx
                        },
                        forall|a: int| #![trigger self.ghost_uses@[a]]
                            0 <= a < self.ghost_uses@.len()
                                && !ended(self.ghost_uses@, self.observed@, a)
                                && (exists|k: int| 0 <= k < orig_bucket.len() && (#[trigger] orig_bucket[k]).0 == a) ==>
                                exists|k: int| 0 <= k < bucket@.len() && (#[trigger] bucket@[k]).0 == a,
                    decreases bucket@.len() - bi,
                {
                    let (_, rec) = bucket[bi];
                    if rec.pos < self.observed[rec.stream] {
                        let ghost old_bucket = bucket@;
                        if let Some(last) = bucket.pop() {
                            if bi < bucket.len() {
                                bucket.set(bi, last);
                            }
                            proof {
                                assert(ended(self.ghost_uses@, self.observed@, old_bucket[bi as int].0 as int));
                                assert forall|a: int| #![trigger self.ghost_uses@[a]]
                                    0 <= a < self.ghost_uses@.len()
                                        && !ended(self.ghost_uses@, self.observed@, a)
                                        && (exists|k: int| 0 <= k < orig_bucket.len() && (#[trigger] orig_bucket[k]).0 == a) implies
                                    exists|k: int| 0 <= k < bucket@.len() && (#[trigger] bucket@[k]).0 == a by {
                                    let k = choose|k: int| 0 <= k < old_bucket.len() && (#[trigger] old_bucket[k]).0 == a;
                                    assert(k != bi as int);
                                    if k == old_bucket.len() - 1 {
                                        assert(bi < bucket@.len());
                                        assert(bucket@[bi as int] == last);
                                        assert(bucket@[bi as int].0 == a);
                                    } else {
                                        assert(0 <= k < bucket@.len());
                                        assert(bucket@[k] == old_bucket[k]);
                                    }
                                };
                            }
                        }
                    } else {
                        bi += 1;
                    }
                }
                let ghost prev_extra = self.range_extra@;
                self.range_extra.set(rx, bucket);
                proof {
                    assert forall|a: int| #![trigger self.ghost_uses@[a]]
                        0 <= a < self.ghost_uses@.len() && !ended(self.ghost_uses@, self.observed@, a) implies {
                            let r = self.ghost_uses@[a].range as int;
                            &&& 0 <= r < self.range_first@.len()
                            &&& (match self.range_first@[r] {
                                    Some(entry) => entry.0 == a,
                                    None => false,
                                }
                                || exists|k: int|
                                    0 <= k < self.range_extra@[r]@.len()
                                        && (#[trigger] self.range_extra@[r]@[k]).0 == a)
                        } by {
                        let r = self.ghost_uses@[a].range as int;
                        if r == rx as int {
                            let in_first = match self.range_first@[r] {
                                Some(entry) => entry.0 == a,
                                None => false,
                            };
                            if !in_first {
                                assert(self.range_extra@[r]@ == bucket@);
                                let k = choose|k: int| 0 <= k < orig_bucket.len() && (#[trigger] orig_bucket[k]).0 == a;
                                assert(orig_bucket[k].0 == a);
                            }
                        } else {
                            assert(self.range_extra@[r] == prev_extra[r]);
                        }
                    };
                }
            }
            if self.range_first[rx].is_none() && self.range_extra[rx].is_empty() {
                if let Some(last) = self.active_ranges.pop() {
                    if r_idx < self.active_ranges.len() {
                        self.active_ranges.set(r_idx, last);
                    }
                }
            } else {
                r_idx += 1;
            }
        }
        proof {
            reveal(range_uses_compacted);
        }
    }

    #[verifier::loop_isolation(false)]
    fn report(&mut self, r: usize, n: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_report(*old(self), *final(self), r, n),
    {
        proof {
            lemma_bounds(*self);
        }
        if r >= self.reported.len() {
            return self.refuse(Rule::Unknown);
        }
        let last = self.reported[r];
        if n <= last {
            return self.refuse(Rule::Batch);
        }
        let ghost before = *self;
        let mut i = 0;
        while i < self.live_uses.len()
            invariant
                *self == before,
                self.inv(),
                r < self.reported@.len(),
                last == self.reported@[r as int],
                i <= self.live_uses@.len(),
                forall|k: int|
                    0 <= k < i && (#[trigger] self.live_uses@[k]).1.rank == Some(r) && last < self.live_uses@[k].1.batch
                        && self.live_uses@[k].1.batch <= n ==> self.spec_ended(self.live_uses@[k].0 as int),
            decreases self.live_uses@.len() - i,
        {
            proof {
                lemma_bounds(*self);
            }
            let (_id, use_) = self.live_uses[i];
            let ranked = match use_.rank {
                Some(q) => q == r,
                None => false,
            };
            if ranked && last < use_.batch && use_.batch <= n && use_.pos >= self.observed[use_.stream] {
                proof {
                    assert(self.spec_uses()[_id as int] == use_);
                    assert(!self.spec_ended(_id as int));
                }
                return self.refuse(Rule::Completion);
            }
            i += 1;
        }
        proof {
            reveal(uses_compacted);
            assert forall|u: int|
                0 <= u < self.spec_uses().len()
                    && self.spec_uses()[u].rank == Some(r)
                    && last < self.spec_uses()[u].batch
                    && self.spec_uses()[u].batch <= n implies self.spec_ended(u) by {
                if !self.spec_ended(u) {
                    let k = choose|k: int| 0 <= k < self.live_uses@.len() && (#[trigger] self.live_uses@[k]).0 == u;
                    assert(self.live_uses@[k].1 == self.spec_uses()[u]);
                }
            };
        }
        let ghost pre = *self;
        self.reported.set(r, n);
        proof {
            lemma_report(pre, *self, r, n);
        }
    }

    fn grant(&mut self, x: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_grant(*old(self), *final(self), x),
    {
        proof {
            lemma_bounds(*self);
        }
        if x >= self.ranges.len() {
            return self.refuse(Rule::Unknown);
        }
        let range = self.ranges[x];
        if !range.direct || !matches!(range.mapping, Mapping::Owned) {
            return self.refuse(Rule::Owner);
        }
        if self.leases_len >= usize::MAX - 1 {
            return self.refuse(Rule::Capacity);
        }
        let ghost pre = *self;
        let number = self.leases_len;
        let lease = LeaseRecord { range: x, epoch: range.epoch, live: true };
        let _ = self.live_leases.insert(number, lease);
        self.leases_len = number + 1;
        self.ghost_leases = Ghost(self.ghost_leases@.push(lease));
        proof {
            lemma_grant(pre, *self, x);
            reveal(leases_compacted);
            assert(leases_compacted(self.live_leases, self.leases_len, self.ghost_leases@)) by {
                assert(self.live_leases.map_view().dom() == self.live_leases.dom_spec());
                assert(pre.live_leases.map_view().dom() == pre.live_leases.dom_spec());
                assert forall|l: usize| #[trigger] self.live_leases.dom_spec().contains(l) <==>
                    ((l as int) < self.ghost_leases@.len() && self.ghost_leases@[l as int].live) by {
                    assert(self.live_leases.map_view().contains_key(l) <==> self.live_leases.dom_spec().contains(l));
                    assert(pre.live_leases.map_view().contains_key(l) <==> pre.live_leases.dom_spec().contains(l));
                };
                assert forall|l: usize| #[trigger] self.live_leases.dom_spec().contains(l) implies
                    self.live_leases.map_view()[l] == self.ghost_leases@[l as int] by {
                    if l == number {
                        assert(self.live_leases.map_view()[number] == lease);
                    } else {
                        assert(pre.live_leases.dom_spec().contains(l));
                        assert(self.live_leases.map_view()[l] == pre.live_leases.map_view()[l]);
                    }
                };
            };
        }
    }

    #[verifier::loop_isolation(false)]
    fn return_lease(&mut self, l: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_return(*old(self), *final(self), l),
    {
        proof {
            lemma_bounds(*self);
        }
        if !self.live_leases.contains_key(&l) {
            proof {
                reveal(leases_compacted);
            }
            return self.refuse(Rule::Unknown);
        }
        let ghost before = *self;
        let mut i = 0;
        while i < self.live_uses.len()
            invariant
                *self == before,
                self.inv(),
                self.live_leases.dom_spec().contains(l),
                (l as int) < self.spec_leases().len(),
                self.spec_leases()[l as int].live,
                i <= self.live_uses@.len(),
                forall|k: int|
                    0 <= k < i && (#[trigger] self.live_uses@[k]).1.lease == Some(l) ==>
                        self.spec_ended(self.live_uses@[k].0 as int),
            decreases self.live_uses@.len() - i,
        {
            proof {
                lemma_bounds(*self);
            }
            let (_id, use_) = self.live_uses[i];
            let held = match use_.lease {
                Some(k) => k == l,
                None => false,
            };
            if held && use_.pos >= self.observed[use_.stream] {
                proof {
                    assert(self.spec_uses()[_id as int] == use_);
                    assert(!self.spec_ended(_id as int));
                }
                return self.refuse(Rule::Return);
            }
            i += 1;
        }
        proof {
            reveal(uses_compacted);
            assert forall|u: int|
                0 <= u < self.spec_uses().len() && self.spec_uses()[u].lease == Some(l) implies self.spec_ended(u) by {
                if !self.spec_ended(u) {
                    let k = choose|k: int| 0 <= k < self.live_uses@.len() && (#[trigger] self.live_uses@[k]).0 == u;
                    assert(self.live_uses@[k].1 == self.spec_uses()[u]);
                }
            };
        }
        let ghost pre = *self;
        let _ = self.live_leases.remove(&l);
        self.ghost_leases = Ghost(self.ghost_leases@.update(
            l as int,
            LeaseRecord { live: false, ..self.ghost_leases@[l as int] },
        ));
        proof {
            assert(self.spec_leases() =~= pre.spec_leases().update(
                l as int,
                LeaseRecord { live: false, ..pre.spec_leases()[l as int] },
            ));
            lemma_return(pre, *self, l);
            reveal(leases_compacted);
            assert(leases_compacted(self.live_leases, self.leases_len, self.ghost_leases@)) by {
                assert(self.live_leases.map_view().dom() == self.live_leases.dom_spec());
                assert(pre.live_leases.map_view().dom() == pre.live_leases.dom_spec());
                assert forall|k: usize| #[trigger] self.live_leases.dom_spec().contains(k) <==>
                    ((k as int) < self.ghost_leases@.len() && self.ghost_leases@[k as int].live) by {
                    assert(self.live_leases.map_view().contains_key(k) <==> self.live_leases.dom_spec().contains(k));
                    assert(pre.live_leases.map_view().contains_key(k) <==> pre.live_leases.dom_spec().contains(k));
                };
                assert forall|k: usize| #[trigger] self.live_leases.dom_spec().contains(k) implies
                    self.live_leases.map_view()[k] == self.ghost_leases@[k as int] by {
                    assert(k != l);
                    assert(pre.live_leases.dom_spec().contains(k));
                    assert(self.live_leases.map_view()[k] == pre.live_leases.map_view()[k]);
                };
            };
        }
    }

    /// Changes range `x` to `range`; the caller's refusal check passed.
    fn set_range(&mut self, x: usize, range: RangeRecord)
        requires
            old(self).inv(),
            x < old(self).spec_ranges().len(),
            range.direct == old(self).spec_ranges()[x as int].direct,
            range.read_only == old(self).spec_ranges()[x as int].read_only,
            range.guard == old(self).spec_ranges()[x as int].guard,
            range.table_slot == old(self).spec_ranges()[x as int].table_slot,
            !range.direct ==> range.mapping == Mapping::Owned,
            range.guard ==> range.mapping == Mapping::Free,
            range.epoch == old(self).spec_ranges()[x as int].epoch ==>
                range.written == old(self).spec_ranges()[x as int].written,
            range.epoch != old(self).spec_ranges()[x as int].epoch ==> range.written is None,
            range.direct && (range.mapping == Mapping::Free || range.epoch != old(self).spec_ranges()[x as int].epoch) ==>
                forall|l: int| 0 <= l < old(self).spec_leases().len() && old(self).spec_leases()[l].range == x ==>
                    !old(self).spec_leases()[l].live,
            range.remapped == old(self).spec_ranges()[x as int].remapped || {
                &&& range.remapped == old(self).spec_uses().len()
                &&& forall|u: int| #![trigger old(self).spec_uses()[u]]
                    0 <= u < old(self).spec_uses().len() && old(self).spec_uses()[u].range == x ==>
                        old(self).spec_ended(u)
            },
        ensures
            final(self).inv(),
            Self::spec_remapped(*old(self), *final(self), x, range),
    {
        let ghost pre = *self;
        self.ranges.set(x, range);
        proof {
            lemma_remap(pre, *self, x, range);
        }
    }

    fn map(&mut self, x: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_map(*old(self), *final(self), x),
    {
        if x >= self.ranges.len() {
            return self.refuse(Rule::Unknown);
        }
        let range = self.ranges[x];
        if range.guard {
            return self.refuse(Rule::Guard);
        }
        if !range.direct || !matches!(range.mapping, Mapping::Free) {
            return self.refuse(Rule::Address);
        }
        if range.epoch == u64::MAX {
            return self.refuse(Rule::Capacity);
        }
        proof {
            // A live lease's range is mapped, so a free range has none.
            reveal(leased);
        }
        self.set_range(
            x,
            RangeRecord {
                direct: true,
                read_only: range.read_only,
                guard: range.guard,
                table_slot: range.table_slot,
                mapping: Mapping::Owned,
                epoch: range.epoch + 1,
                written: None,
                remapped: range.remapped,
            },
        );
    }

    fn release(&mut self, x: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_release(*old(self), *final(self), x),
    {
        if x >= self.ranges.len() {
            return self.refuse(Rule::Unknown);
        }
        let range = self.ranges[x];
        if !range.direct || !matches!(range.mapping, Mapping::Owned) {
            return self.refuse(Rule::Owner);
        }
        proof {
            reveal(ranges_valid);
        }
        self.set_range(x, RangeRecord { mapping: Mapping::Retiring, ..range });
    }

    #[verifier::loop_isolation(false)]
    fn unmap(&mut self, x: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_unmap(*old(self), *final(self), x),
    {
        proof {
            lemma_bounds(*self);
        }
        if x >= self.ranges.len() {
            return self.refuse(Rule::Unknown);
        }
        let range = self.ranges[x];
        if !range.direct || !matches!(range.mapping, Mapping::Retiring) {
            return self.refuse(Rule::Leased);
        }
        let ghost before = *self;
        let mut idx = 0;
        while idx < self.live_leases.len()
            invariant
                *self == before,
                self.inv(),
                x < self.ranges@.len(),
                self.live_leases.wf(),
                idx <= self.live_leases.keys_spec().len(),
                forall|k: int| 0 <= k < idx ==> (#[trigger] self.live_leases.vals_spec()[k]).range != x,
            decreases self.live_leases.keys_spec().len() - idx,
        {
            let rec = *self.live_leases.val_at(idx);
            if rec.range == x {
                proof {
                    self.live_leases.lemma_map_view_at(idx as int);
                    let l = self.live_leases.keys_spec()[idx as int];
                    reveal(leases_compacted);
                    assert((l as int) < self.spec_leases().len());
                    assert(self.spec_leases()[l as int] == rec);
                    assert(self.spec_leases()[l as int].live);
                }
                return self.refuse(Rule::Leased);
            }
            idx += 1;
        }
        proof {
            reveal(leases_compacted);
            assert forall|l: int| 0 <= l < self.spec_leases().len() && self.spec_leases()[l].range == x implies
                !self.spec_leases()[l].live by {
                if self.spec_leases()[l].live {
                    let lu = l as usize;
                    assert(self.live_leases.dom_spec().contains(lu));
                    assert(self.live_leases.keys_spec().contains(lu));
                    let k = choose|k: int| 0 <= k < self.live_leases.keys_spec().len()
                        && self.live_leases.keys_spec()[k] == lu;
                    self.live_leases.lemma_map_view_at(k);
                    assert(self.live_leases.vals_spec()[k] == self.spec_leases()[l]);
                }
            };
        }
        self.set_range(x, RangeRecord { mapping: Mapping::Free, ..range });
    }

    fn place(&mut self, x: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_place(*old(self), *final(self), x),
    {
        if x >= self.ranges.len() {
            return self.refuse(Rule::Unknown);
        }
        let range = self.ranges[x];
        if range.direct {
            return self.refuse(Rule::Page);
        }
        if range.epoch == u64::MAX {
            return self.refuse(Rule::Capacity);
        }
        proof {
            reveal(ranges_valid);
        }
        self.set_range(x, RangeRecord { epoch: range.epoch + 1, written: None, ..range });
    }

    /// Whether range `x` has a use not observed ended. Reads only the per-range live index, so
    /// the scan costs the live uses of `x`, not every use.
    fn unended_use(&self, x: usize) -> (found: bool)
        requires
            self.inv(),
            x < self.ranges@.len(),
        ensures
            found == exists|a: int|
                0 <= a < self.spec_uses().len() && self.spec_uses()[a].range == x && !self.spec_ended(a),
    {
        proof {
            lemma_bounds(*self);
        }
        // Each index entry is (use number, use); the number is read only by the proof.
        if let Some(entry) = self.range_first[x] {
            let other = entry.1;
            if other.pos >= self.observed[other.stream] {
                proof {
                    assert(self.spec_uses()[entry.0 as int] == other);
                    assert(other.range == x);
                    assert(!self.spec_ended(entry.0 as int));
                }
                return true;
            }
        }
        let mut i = 0;
        while i < self.range_extra[x].len()
            invariant
                self.inv(),
                x < self.ranges@.len(),
                self.range_first@.len() == self.ranges@.len(),
                self.range_extra@.len() == self.ranges@.len(),
                i <= self.range_extra@[x as int]@.len(),
                forall|k: int| 0 <= k < i ==>
                    self.spec_ended(#[trigger] self.range_extra@[x as int]@[k].0 as int),
            decreases self.range_extra@[x as int]@.len() - i,
        {
            proof {
                lemma_bounds(*self);
            }
            let entry = self.range_extra[x][i];
            let other = entry.1;
            if other.pos >= self.observed[other.stream] {
                proof {
                    assert(self.spec_uses()[entry.0 as int] == other);
                    assert(other.range == x);
                    assert(!self.spec_ended(entry.0 as int));
                }
                return true;
            }
            proof {
                assert(self.spec_uses()[entry.0 as int] == other);
            }
            i += 1;
        }
        proof {
            reveal(range_uses_compacted);
            assert forall|a: int|
                0 <= a < self.spec_uses().len() && self.spec_uses()[a].range == x implies self.spec_ended(a) by {
                if !self.spec_ended(a) {
                    let in_first = match self.range_first@[x as int] {
                        Some(entry) => entry.0 == a,
                        None => false,
                    };
                    if in_first {
                        assert(self.range_first@[x as int].unwrap().1 == self.spec_uses()[a]);
                    } else {
                        let k = choose|k: int|
                            0 <= k < self.range_extra@[x as int]@.len()
                                && (#[trigger] self.range_extra@[x as int]@[k]).0 == a;
                        assert(self.range_extra@[x as int]@[k].1 == self.spec_uses()[a]);
                    }
                }
            };
        }
        false
    }

    /// `Remap(x)`: the owner of mapped direct range `x` replaces its backing in place once every
    /// use of it ended; its mapping, epoch, last write and leases stay as they were.
    fn remap(&mut self, x: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_remap(*old(self), *final(self), x),
    {
        proof {
            lemma_bounds(*self);
        }
        if x >= self.ranges.len() {
            return self.refuse(Rule::Unknown);
        }
        let range = self.ranges[x];
        if !range.direct || !matches!(range.mapping, Mapping::Owned) {
            return self.refuse(Rule::Owner);
        }
        if self.unended_use(x) {
            return self.refuse(Rule::Unended);
        }
        proof {
            reveal(ranges_valid);
        }
        self.set_range(x, RangeRecord { remapped: self.uses_len, ..range });
    }

    fn set_entry(&mut self, e: usize, u: Option<usize>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_set_entry(*old(self), *final(self), e, u),
    {
        proof {
            lemma_bounds(*self);
        }
        if e >= self.entry_streams.len() {
            return self.refuse(Rule::Unknown);
        }
        let unit_ok = match u {
            Some(unit) => unit < self.units.len(),
            None => true,
        };
        if !unit_ok {
            return self.refuse(Rule::Unknown);
        }
        let s = self.entry_streams[e];
        if self.items_len[s] >= usize::MAX - 1 || self.twrites_len >= usize::MAX - 1 {
            return self.refuse(Rule::Capacity);
        }
        let grown = match u {
            Some(unit) => {
                if !self.units[unit].held {
                    return self.refuse(Rule::Unit);
                }
                self.units[unit].grown
            },
            None => 0u64,
        };
        let ghost pre = *self;
        let tw_id = self.twrites_len;
        let tw = TableWrite { entry: e, unit: u, grown };
        let slot = TableSlot { unit: u, grown };
        let prev = self.tbl[e].unit;
        let same = match (prev, u) {
            (Some(a), Some(b)) => a == b,
            (None, None) => true,
            _ => false,
        };
        if !same {
            match prev {
                Some(old_u) => {
                    proof {
                        reveal(table_refs_valid);
                        lemma_count_unit_gt_zero(pre.tbl@, old_u, e as int, pre.tbl@.len() as int);
                    }
                    let c = self.tbl_refs[old_u];
                    self.tbl_refs.set(old_u, c - 1);
                },
                None => {},
            }
            match u {
                Some(new_u) => {
                    proof {
                        reveal(table_refs_valid);
                        lemma_count_unit_lt(pre.tbl@, new_u, e as int, pre.tbl@.len() as int);
                    }
                    let c = self.tbl_refs[new_u];
                    self.tbl_refs.set(new_u, c + 1);
                },
                None => {},
            }
        }
        self.twrites_len = tw_id + 1;
        self.ghost_twrites = Ghost(self.ghost_twrites@.push(tw));
        let pos = self.items_len[s];
        let mut row = vec_replace(&mut self.pending_items, s, FifoQueue::new());
        row.push_back(PendingItem::Table(tw_id, tw));
        self.pending_items.set(s, row);
        self.items_len.set(s, pos + 1);
        self.ghost_items = Ghost(self.ghost_items@.update(s as int, self.ghost_items@[s as int].push(Item::Table(tw_id))));
        self.tbl.set(e, slot);
        match prev {
            Some(old_u) => {
                if !same {
                    let mut record = self.units[old_u];
                    record.stamp = self.uses_len;
                    self.units.set(old_u, record);
                }
            },
            None => {},
        }
        proof {
            assert(pre.spec_set_entry_refusal(e, u) is None);
            assert(self.spec_twrites() == pre.spec_twrites().push(tw));
            assert(self.spec_items() =~= pre.spec_items().update(
                s as int,
                pre.spec_items()[s as int].push(Item::Table(tw_id)),
            ));
            assert(self.spec_tbl() =~= pre.spec_tbl().update(e as int, slot));
            match prev {
                Some(old_u) => {
                    if prev != u {
                        assert(self.spec_units() =~= pre.spec_units().update(
                            old_u as int,
                            UnitRecord { stamp: pre.spec_uses().len() as usize, ..pre.spec_units()[old_u as int] },
                        ));
                    } else {
                        assert(self.spec_units() == pre.spec_units());
                    }
                },
                None => {
                    assert(self.spec_units() == pre.spec_units());
                },
            }
            lemma_set_entry(pre, *self, e, u);
            reveal(items_compacted);
            reveal(pending_waits_valid);
            reveal(table_refs_valid);
            assert(items_compacted(
                self.pending_items@,
                self.items_len@,
                self.passed@,
                self.twrites_len,
                self.ghost_items@,
                self.ghost_twrites@,
            )) by {
                assert forall|st: int| 0 <= st < self.ghost_items@.len() implies {
                    &&& (#[trigger] self.pending_items@[st]).wf()
                    &&& self.items_len@[st] as nat == self.ghost_items@[st].len()
                    &&& self.passed@[st] <= self.items_len@[st]
                    &&& self.pending_items@[st].view().len() == self.ghost_items@[st].len() - self.passed@[st]
                    &&& forall|k: int| 0 <= k < self.pending_items@[st].view().len() ==> {
                        let pitem = #[trigger] self.pending_items@[st].view()[k];
                        &&& pitem.spec_item() == self.ghost_items@[st][self.passed@[st] as int + k]
                        &&& match pitem {
                            PendingItem::Table(id, wt) => id < self.ghost_twrites@.len() && self.ghost_twrites@[id as int] == wt,
                            _ => true,
                        }
                    }
                } by {
                    if st == s as int {
                        assert(self.pending_items@[st].view() =~= pre.pending_items@[st].view().push(PendingItem::Table(tw_id, tw)));
                        assert forall|k: int| 0 <= k < self.pending_items@[st].view().len() implies {
                            let pitem = #[trigger] self.pending_items@[st].view()[k];
                            &&& pitem.spec_item() == self.ghost_items@[st][self.passed@[st] as int + k]
                            &&& match pitem {
                                PendingItem::Table(id, wt) => id < self.ghost_twrites@.len() && self.ghost_twrites@[id as int] == wt,
                                _ => true,
                            }
                        } by {
                            if k < pre.pending_items@[st].view().len() {
                                assert(self.pending_items@[st].view()[k] == pre.pending_items@[st].view()[k]);
                            }
                        };
                    } else {
                        assert forall|k: int| 0 <= k < self.pending_items@[st].view().len() implies {
                            let pitem = #[trigger] self.pending_items@[st].view()[k];
                            &&& pitem.spec_item() == self.ghost_items@[st][self.passed@[st] as int + k]
                            &&& match pitem {
                                PendingItem::Table(id, wt) => id < self.ghost_twrites@.len() && self.ghost_twrites@[id as int] == wt,
                                _ => true,
                            }
                        } by {
                            assert(self.pending_items@[st].view()[k] == pre.pending_items@[st].view()[k]);
                        };
                    }
                };
            };
            assert(pending_waits_valid(self.pending_items@, self.ghost_points@)) by {
                assert forall|st: int, k: int|
                    0 <= st < self.pending_items@.len() && 0 <= k < self.pending_items@[st].view().len() implies
                    match (#[trigger] self.pending_items@[st].view()[k]) {
                        PendingItem::Wait(p, ps, ppos) =>
                            p < self.ghost_points@.len()
                                && self.ghost_points@[p as int].0 == ps
                                && self.ghost_points@[p as int].1 == ppos,
                        _ => true,
                    } by {
                    if st == s as int && k < pre.pending_items@[st].view().len() {
                        assert(self.pending_items@[st].view()[k] == pre.pending_items@[st].view()[k]);
                    }
                };
            };
            assert(table_refs_valid(
                self.tbl@,
                self.dtbl@,
                self.tbl_refs@,
                self.dtbl_refs@,
                self.units@.len(),
            )) by {
                assert forall|k: int| 0 <= k < self.units@.len() implies
                    #[trigger] self.tbl_refs@[k] as int == count_unit(self.tbl@, k as usize, self.tbl@.len() as int) by {
                    lemma_count_unit_update(pre.tbl@, e as int, slot, k as usize, pre.tbl@.len() as int);
                };
                assert forall|k: int| 0 <= k < self.units@.len() implies
                    #[trigger] self.dtbl_refs@[k] as int == count_unit(self.dtbl@, k as usize, self.dtbl@.len() as int) by {};
            };
        }
    }

    #[verifier::loop_isolation(false)]
    fn give_back(&mut self, u: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_give_back(*old(self), *final(self), u),
    {
        proof {
            lemma_bounds(*self);
        }
        if u >= self.units.len() {
            return self.refuse(Rule::Unknown);
        }
        if !self.units[u].held {
            return self.refuse(Rule::Unit);
        }
        if self.tbl_refs[u] != 0 {
            proof {
                reveal(table_refs_valid);
                lemma_count_unit_zero(self.tbl@, u, self.tbl@.len() as int);
            }
            return self.refuse(Rule::Table);
        }
        proof {
            reveal(table_refs_valid);
            lemma_count_unit_zero(self.tbl@, u, self.tbl@.len() as int);
        }
        let ghost before = *self;
        let stamp = self.units[u].stamp;
        let mut i = 0;
        while i < self.live_uses.len()
            invariant
                *self == before,
                self.inv(),
                u < self.units@.len(),
                self.spec_units()[u as int].held,
                forall|e: int| 0 <= e < self.spec_tbl().len() ==> (#[trigger] self.spec_tbl()[e]).unit != Some(u),
                stamp == self.spec_units()[u as int].stamp,
                i <= self.live_uses@.len(),
                forall|k: int|
                    0 <= k < i && (#[trigger] self.live_uses@[k]).0 < stamp && self.live_uses@[k].1.tables ==>
                        self.spec_ended(self.live_uses@[k].0 as int),
            decreases self.live_uses@.len() - i,
        {
            proof {
                lemma_bounds(*self);
            }
            let (id, use_) = self.live_uses[i];
            if id < stamp && use_.tables && use_.pos >= self.observed[use_.stream] {
                proof {
                    assert(self.spec_uses()[id as int] == use_);
                    assert(!self.spec_ended(id as int));
                }
                return self.refuse(Rule::Stamp);
            }
            i += 1;
        }
        proof {
            reveal(uses_compacted);
            assert forall|a: int|
                0 <= a < self.spec_uses().len()
                    && a < stamp
                    && self.spec_uses()[a].tables implies self.spec_ended(a) by {
                if !self.spec_ended(a) {
                    let k = choose|k: int| 0 <= k < self.live_uses@.len() && (#[trigger] self.live_uses@[k]).0 == a;
                    assert(self.live_uses@[k].1 == self.spec_uses()[a]);
                }
            };
        }
        let ghost pre = *self;
        let mut record = self.units[u];
        record.held = false;
        self.units.set(u, record);
        proof {
            assert(pre.spec_give_back_refusal(u) is None);
            assert(self.spec_units() =~= pre.spec_units().update(
                u as int,
                UnitRecord { held: false, ..pre.spec_units()[u as int] },
            ));
            lemma_give_back(pre, *self, u);
        }
    }

    fn grow(&mut self, u: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_grow(*old(self), *final(self), u),
    {
        proof {
            lemma_bounds(*self);
        }
        if u >= self.units.len() {
            return self.refuse(Rule::Unknown);
        }
        let record = self.units[u];
        if record.held {
            return self.refuse(Rule::Unit);
        }
        if record.grown == u64::MAX {
            return self.refuse(Rule::Capacity);
        }
        if self.tbl_refs[u] != 0 || self.dtbl_refs[u] != 0 {
            proof {
                reveal(table_refs_valid);
                lemma_count_unit_zero(self.tbl@, u, self.tbl@.len() as int);
                lemma_count_unit_zero(self.dtbl@, u, self.dtbl@.len() as int);
            }
            return self.refuse(Rule::Table);
        }
        proof {
            reveal(table_refs_valid);
            lemma_count_unit_zero(self.tbl@, u, self.tbl@.len() as int);
            lemma_count_unit_zero(self.dtbl@, u, self.dtbl@.len() as int);
        }
        let ghost pre = *self;
        self.units.set(u, UnitRecord { held: true, grown: record.grown + 1, ..record });
        proof {
            assert(pre.spec_grow_refusal(u) is None);
            assert(self.spec_units() =~= pre.spec_units().update(
                u as int,
                UnitRecord { held: true, grown: (record.grown + 1) as u64, ..pre.spec_units()[u as int] },
            ));
            lemma_grow(pre, *self, u);
        }
    }

    /// Drops point `p` from live executable state without altering any `Device.tla` variable.
    ///
    /// Safe to call as soon as the caller will emit no future `Wait(_, p)` or `Observe(p)`.
    /// Any already-queued `Wait(_, p)` retains `(stream, pos)` inline so `Pass` does not need `p`.
    pub fn forget_point(&mut self, p: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_forget_point(*old(self), *final(self), p),
    {
        proof {
            lemma_bounds(*self);
        }
        if p >= self.points_len {
            return;
        }
        let ghost pre = *self;
        let _ = self.live_points.remove(&p);
        self.ghost_forgotten = Ghost(self.ghost_forgotten@.insert(p));
        proof {
            reveal(points_compacted);
            assert(points_compacted(
                self.live_points,
                self.points_len,
                self.ghost_points@,
                self.ghost_forgotten@,
            )) by {
                assert(self.live_points.map_view().dom() == self.live_points.dom_spec());
                assert(pre.live_points.map_view().dom() == pre.live_points.dom_spec());
                assert forall|q: usize| #[trigger] self.live_points.dom_spec().contains(q) <==>
                    ((q as int) < self.ghost_points@.len() && !self.ghost_forgotten@.contains(q)) by {
                    assert(self.live_points.map_view().contains_key(q) <==> self.live_points.dom_spec().contains(q));
                    assert(pre.live_points.map_view().contains_key(q) <==> pre.live_points.dom_spec().contains(q));
                };
                assert forall|q: usize| #[trigger] self.live_points.dom_spec().contains(q) implies {
                    let rec = self.live_points.map_view()[q];
                    self.ghost_points@[q as int] == (rec.stream, rec.pos, rec.cover@)
                } by {
                    assert(q != p);
                    assert(pre.live_points.dom_spec().contains(q));
                    assert(self.live_points.map_view()[q] == pre.live_points.map_view()[q]);
                };
            };
        }
    }

    /// Dynamically registers a fresh rank (with reported batch `0`), preserving `inv()`.
    pub fn add_rank(&mut self) -> (rank: Option<usize>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match rank {
                Some(r) => r as nat == old(self).spec_reported().len()
                    && final(self).spec_reported() == old(self).spec_reported().push(0u64),
                None => *final(self) == *old(self),
            },
    {
        if self.reported.len() >= usize::MAX - 1 {
            return None;
        }
        let ghost pre = *self;
        let r = self.reported.len();
        self.reported.push(0);
        proof {
            reveal(uses_valid);
            reveal(completion);
            assert(self.spec_reported() == pre.spec_reported().push(0u64));
        }
        Some(r)
    }

    /// Dynamically registers a fresh range (`direct` or page), preserving `inv()`.
    pub fn add_range(&mut self, direct: bool) -> (range: Option<usize>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match range {
                Some(x) => x as nat == old(self).spec_ranges().len()
                    && final(self).spec_ranges() == old(self).spec_ranges().push(RangeRecord {
                        direct,
                        read_only: false,
                        guard: false,
                        table_slot: false,
                        mapping: if direct { Mapping::Free } else { Mapping::Owned },
                        epoch: 0,
                        written: None,
                        remapped: 0,
                    }),
                None => *final(self) == *old(self),
            },
    {
        self.add_range_with(direct, false, false, false)
    }

    /// Dynamically registers a hardware read-only alias range (`ImmutableArena` `ro` /
    /// `TableRing` `table_ro`), preserving `inv()`.
    pub fn add_read_only_range(&mut self, direct: bool) -> (range: Option<usize>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match range {
                Some(x) => x as nat == old(self).spec_ranges().len()
                    && final(self).spec_ranges() == old(self).spec_ranges().push(RangeRecord {
                        direct,
                        read_only: true,
                        guard: false,
                        table_slot: false,
                        mapping: if direct { Mapping::Free } else { Mapping::Owned },
                        epoch: 0,
                        written: None,
                        remapped: 0,
                    }),
                None => *final(self) == *old(self),
            },
    {
        self.add_range_with(direct, true, false, false)
    }

    /// Dynamically registers a permanently unmapped `GuardPage` boundary range, preserving `inv()`.
    pub fn add_guard_range(&mut self) -> (range: Option<usize>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match range {
                Some(x) => x as nat == old(self).spec_ranges().len()
                    && final(self).spec_ranges() == old(self).spec_ranges().push(RangeRecord {
                        direct: true,
                        read_only: false,
                        guard: true,
                        table_slot: false,
                        mapping: Mapping::Free,
                        epoch: 0,
                        written: None,
                        remapped: 0,
                    }),
                None => *final(self) == *old(self),
            },
    {
        self.add_range_with(true, false, true, false)
    }

    /// Dynamically registers a `TableRing` slot range (direct, exclusive-write against other live
    /// read leases), preserving `inv()`.
    pub fn add_table_slot_range(&mut self) -> (range: Option<usize>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match range {
                Some(x) => x as nat == old(self).spec_ranges().len()
                    && final(self).spec_ranges() == old(self).spec_ranges().push(RangeRecord {
                        direct: true,
                        read_only: false,
                        guard: false,
                        table_slot: true,
                        mapping: Mapping::Free,
                        epoch: 0,
                        written: None,
                        remapped: 0,
                    }),
                None => *final(self) == *old(self),
            },
    {
        self.add_range_with(true, false, false, true)
    }

    fn add_range_with(
        &mut self,
        direct: bool,
        read_only: bool,
        guard: bool,
        table_slot: bool,
    ) -> (range: Option<usize>)
        requires
            old(self).inv(),
            guard ==> direct,
            table_slot ==> direct,
        ensures
            final(self).inv(),
            match range {
                Some(x) => x as nat == old(self).spec_ranges().len()
                    && final(self).spec_ranges() == old(self).spec_ranges().push(RangeRecord {
                        direct,
                        read_only,
                        guard,
                        table_slot,
                        mapping: if direct { Mapping::Free } else { Mapping::Owned },
                        epoch: 0,
                        written: None,
                        remapped: 0,
                    }),
                None => *final(self) == *old(self),
            },
    {
        if self.ranges.len() >= usize::MAX - 1 {
            return None;
        }
        let ghost pre = *self;
        let x = self.ranges.len();
        let rec = RangeRecord {
            direct,
            read_only,
            guard,
            table_slot,
            mapping: if direct { Mapping::Free } else { Mapping::Owned },
            epoch: 0,
            written: None,
            remapped: 0,
        };
        self.ranges.push(rec);
        self.range_first.push(None);
        self.range_extra.push(Vec::new());
        proof {
            assert(self.spec_ranges() == pre.spec_ranges().push(rec));
            assert(range_uses_compacted(
                self.range_first@,
                self.range_extra@,
                self.active_ranges@,
                self.ghost_uses@,
                self.observed@,
                self.ranges@.len(),
            )) by {
                reveal(range_uses_compacted);
                assert forall|rx: int| 0 <= rx < self.range_first@.len() implies match #[trigger] self.range_first@[rx] {
                    Some(entry) => (entry.0 as int) < self.ghost_uses@.len()
                        && entry.1 == self.ghost_uses@[entry.0 as int]
                        && entry.1.range == rx,
                    None => true,
                } by {
                    if rx < pre.range_first@.len() {
                        assert(self.range_first@[rx] == pre.range_first@[rx]);
                    }
                };
                assert forall|rx: int, k: int|
                    0 <= rx < self.range_extra@.len() && 0 <= k < (#[trigger] self.range_extra@[rx])@.len() implies {
                        let entry = #[trigger] self.range_extra@[rx]@[k];
                        &&& (entry.0 as int) < self.ghost_uses@.len()
                        &&& entry.1 == self.ghost_uses@[entry.0 as int]
                        &&& entry.1.range == rx
                    } by {
                    assert(rx < pre.range_extra@.len());
                    assert(self.range_extra@[rx] == pre.range_extra@[rx]);
                };
                assert forall|a: int| #![trigger self.ghost_uses@[a]]
                    0 <= a < self.ghost_uses@.len() && !ended(self.ghost_uses@, self.observed@, a) implies {
                        let rx = self.ghost_uses@[a].range as int;
                        &&& 0 <= rx < self.range_first@.len()
                        &&& (match self.range_first@[rx] {
                                Some(entry) => entry.0 == a,
                                None => false,
                            }
                            || exists|k: int|
                                0 <= k < self.range_extra@[rx]@.len()
                                    && (#[trigger] self.range_extra@[rx]@[k]).0 == a)
                    } by {
                    let rx = self.ghost_uses@[a].range as int;
                    assert(rx < pre.range_first@.len());
                    assert(self.range_first@[rx] == pre.range_first@[rx]);
                    assert(self.range_extra@[rx] == pre.range_extra@[rx]);
                };
            };
            assert(uses_valid(self.spec_uses(), self.spec_ranges(), self.spec_reported(), self.spec_leases())) by {
                reveal(uses_valid);
                assert forall|u: int| #![trigger self.spec_uses()[u]] 0 <= u < self.spec_uses().len() implies
                    self.spec_ranges()[self.spec_uses()[u].range as int] == pre.spec_ranges()[pre.spec_uses()[u].range as int] by {};
            };
            assert(leases_valid(self.spec_leases(), self.spec_ranges())) by {
                reveal(leases_valid);
                assert forall|l: int| #![trigger self.spec_leases()[l]] 0 <= l < self.spec_leases().len() implies
                    self.spec_ranges()[self.spec_leases()[l].range as int] == pre.spec_ranges()[pre.spec_leases()[l].range as int] by {};
            };
            assert(ranges_valid(self.spec_ranges())) by {
                reveal(ranges_valid);
                assert forall|y: int| #![trigger self.spec_ranges()[y]] 0 <= y < self.spec_ranges().len() implies {
                    &&& (!self.spec_ranges()[y].direct ==> self.spec_ranges()[y].mapping == Mapping::Owned)
                    &&& (self.spec_ranges()[y].guard ==> self.spec_ranges()[y].direct && self.spec_ranges()[y].mapping == Mapping::Free)
                    &&& (self.spec_ranges()[y].table_slot ==> self.spec_ranges()[y].direct)
                } by {
                    if y < pre.spec_ranges().len() {
                        assert(self.spec_ranges()[y] == pre.spec_ranges()[y]);
                    }
                };
            };
            assert(sourced(self.spec_uses(), self.spec_ranges())) by {
                reveal(sourced);
                assert forall|y: int| #![trigger self.spec_ranges()[y]] 0 <= y < self.spec_ranges().len() implies match self.spec_ranges()[y].written {
                    Some(k) => k < self.spec_uses().len() && self.spec_uses()[k as int].write && self.spec_uses()[k as int].fill
                        && self.spec_uses()[k as int].range == y
                        && self.spec_uses()[k as int].epoch == self.spec_ranges()[y].epoch,
                    None => true,
                } by {
                    if y < pre.spec_ranges().len() {
                        assert(self.spec_ranges()[y] == pre.spec_ranges()[y]);
                    }
                };
            };
            assert(leased(self.spec_uses(), self.spec_ranges(), self.spec_leases(), self.spec_observed())) by {
                reveal(leased);
                reveal(uses_valid);
                reveal(leases_valid);
                assert forall|u: int| #![trigger self.spec_uses()[u]]
                    0 <= u < self.spec_uses().len() && self.spec_ranges()[self.spec_uses()[u].range as int].direct
                        && !ended(self.spec_uses(), self.spec_observed(), u) implies
                    self.spec_leases()[self.spec_uses()[u].lease.unwrap() as int].live by {
                    assert(self.spec_ranges()[self.spec_uses()[u].range as int] == pre.spec_ranges()[pre.spec_uses()[u].range as int]);
                };
                assert forall|l: int| #![trigger self.spec_leases()[l]]
                    0 <= l < self.spec_leases().len() && self.spec_leases()[l].live implies
                    self.spec_ranges()[self.spec_leases()[l].range as int].mapping != Mapping::Free
                        && self.spec_ranges()[self.spec_leases()[l].range as int].epoch == self.spec_leases()[l].epoch by {
                    assert(self.spec_ranges()[self.spec_leases()[l].range as int] == pre.spec_ranges()[pre.spec_leases()[l].range as int]);
                };
            };
            assert(issued_after_remap(self.spec_uses(), self.spec_ranges(), self.spec_observed())) by {
                reveal(issued_after_remap);
                reveal(uses_valid);
                assert forall|y: int| #![trigger self.spec_ranges()[y]] 0 <= y < self.spec_ranges().len() implies
                    self.spec_ranges()[y].remapped <= self.spec_uses().len() by {
                    if y < pre.spec_ranges().len() {
                        assert(self.spec_ranges()[y] == pre.spec_ranges()[y]);
                    }
                };
                assert forall|u: int| #![trigger self.spec_uses()[u]]
                    0 <= u < self.spec_uses().len() && self.spec_ranges()[self.spec_uses()[u].range as int].direct
                        && !ended(self.spec_uses(), self.spec_observed(), u) implies
                    u >= self.spec_ranges()[self.spec_uses()[u].range as int].remapped by {
                    assert(self.spec_ranges()[self.spec_uses()[u].range as int] == pre.spec_ranges()[pre.spec_uses()[u].range as int]);
                };
            };
            assert(no_ro_writes(self.spec_uses(), self.spec_ranges())) by {
                reveal(no_ro_writes);
                reveal(uses_valid);
                assert forall|u: int| #![trigger self.spec_uses()[u]] 0 <= u < self.spec_uses().len() implies {
                    &&& !self.spec_ranges()[self.spec_uses()[u].range as int].guard
                    &&& (self.spec_ranges()[self.spec_uses()[u].range as int].read_only ==> !self.spec_uses()[u].write)
                } by {
                    assert(self.spec_ranges()[self.spec_uses()[u].range as int] == pre.spec_ranges()[pre.spec_uses()[u].range as int]);
                };
            };
            assert(table_overwrite_after_leased(self.spec_uses(), self.spec_ranges(), self.spec_passed())) by {
                reveal(table_overwrite_after_leased);
                reveal(uses_valid);
                assert forall|r: int, u: int| #![trigger self.spec_uses()[r], self.spec_uses()[u]]
                    0 <= r < u < self.spec_uses().len()
                        && self.spec_ranges()[self.spec_uses()[u].range as int].table_slot
                        && self.spec_uses()[u].range == self.spec_uses()[r].range
                        && self.spec_uses()[u].write
                        && self.spec_uses()[r].lease != self.spec_uses()[u].lease implies
                    use_passed(self.spec_uses(), self.spec_passed(), r) by {
                    assert(self.spec_ranges()[self.spec_uses()[u].range as int] == pre.spec_ranges()[pre.spec_uses()[u].range as int]);
                };
            };
        }
        Some(x)
    }

    /// Dynamically registers a fresh held arena unit, preserving `inv()`.
    pub fn add_unit(&mut self) -> (unit: Option<usize>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match unit {
                Some(u) => u as nat == old(self).spec_units().len()
                    && final(self).spec_units() == old(self).spec_units().push(UnitRecord { held: true, grown: 0, stamp: 0 }),
                None => *final(self) == *old(self),
            },
    {
        proof {
            lemma_bounds(*self);
        }
        if self.units.len() >= usize::MAX - 1 {
            return None;
        }
        let ghost pre = *self;
        let u = self.units.len();
        self.units.push(UnitRecord { held: true, grown: 0, stamp: 0 });
        self.tbl_refs.push(0);
        self.dtbl_refs.push(0);
        proof {
            reveal(twrites_valid);
            reveal(tbl_held);
            reveal(entries_safe);
            reveal(table_refs_valid);
            assert(self.spec_units() == pre.spec_units().push(UnitRecord { held: true, grown: 0, stamp: 0 }));
            assert(twrites_valid(self.spec_twrites(), self.spec_entry_streams(), self.spec_units()));
            assert(tbl_held(self.spec_tbl(), self.spec_units())) by {
                assert forall|e: int| #![trigger self.spec_tbl()[e]] 0 <= e < self.spec_tbl().len() implies
                    match self.spec_tbl()[e].unit {
                        Some(k) => k < self.spec_units().len() && self.spec_units()[k as int].held
                            && self.spec_units()[k as int].grown == self.spec_tbl()[e].grown,
                        None => true,
                    } by {
                    match self.spec_tbl()[e].unit {
                        Some(k) => assert(self.spec_units()[k as int] == pre.spec_units()[k as int]),
                        None => {},
                    }
                };
            };
            assert(entries_safe(
                self.spec_uses(),
                self.spec_items(),
                self.spec_twrites(),
                self.spec_entry_streams(),
                self.spec_tbl(),
                self.spec_units(),
                self.spec_observed(),
            )) by {
                assert forall|a: int, e: int| #![trigger self.spec_uses()[a], self.spec_entry_streams()[e]]
                    0 <= a < self.spec_uses().len()
                        && self.spec_uses()[a].tables
                        && !ended(self.spec_uses(), self.spec_observed(), a)
                        && 0 <= e < self.spec_entry_streams().len()
                        && self.spec_entry_streams()[e] == self.spec_uses()[a].stream implies {
                        let slot = tbl_at(self.spec_items(), self.spec_twrites(), self.spec_uses()[a].stream as int, e, self.spec_uses()[a].pos as int);
                        match slot.unit {
                            Some(k) => k < self.spec_units().len()
                                && self.spec_units()[k as int].held
                                && self.spec_units()[k as int].grown == slot.grown
                                && (self.spec_tbl()[e] == slot || a < self.spec_units()[k as int].stamp),
                            None => true,
                        }
                    } by {
                    let slot = tbl_at(self.spec_items(), self.spec_twrites(), self.spec_uses()[a].stream as int, e, self.spec_uses()[a].pos as int);
                    match slot.unit {
                        Some(k) => assert(self.spec_units()[k as int] == pre.spec_units()[k as int]),
                        None => {},
                    }
                };
            };
            assert(table_refs_valid(self.tbl@, self.dtbl@, self.tbl_refs@, self.dtbl_refs@, self.units@.len())) by {
                assert forall|e: int| 0 <= e < self.tbl@.len() implies (#[trigger] self.tbl@[e]).unit != Some(u) by {
                    match self.tbl@[e].unit {
                        Some(k) => assert(k < u),
                        None => {},
                    }
                };
                assert forall|e: int| 0 <= e < self.dtbl@.len() implies (#[trigger] self.dtbl@[e]).unit != Some(u) by {
                    match self.dtbl@[e].unit {
                        Some(k) => assert(k < u),
                        None => {},
                    }
                };
                lemma_count_unit_zero(self.tbl@, u, self.tbl@.len() as int);
                lemma_count_unit_zero(self.dtbl@, u, self.dtbl@.len() as int);
            };
        }
        Some(u)
    }

    /// Dynamically registers a fresh empty device-table entry owned by `stream`, preserving `inv()`.
    pub fn add_entry(&mut self, stream: usize) -> (entry: Option<usize>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match entry {
                Some(e) => stream < old(self).spec_items().len()
                    && e as nat == old(self).spec_entry_streams().len()
                    && final(self).spec_entry_streams() == old(self).spec_entry_streams().push(stream),
                None => *final(self) == *old(self),
            },
    {
        proof {
            lemma_bounds(*self);
        }
        if stream >= self.items_len.len() || self.entry_streams.len() >= usize::MAX - 1 {
            return None;
        }
        let ghost pre = *self;
        let e = self.entry_streams.len();
        self.entry_streams.push(stream);
        self.stream_has_entries.set(stream, true);
        self.tbl.push(TableSlot { unit: None, grown: 0 });
        self.dtbl.push(TableSlot { unit: None, grown: 0 });
        let _n_units = self.units.len();
        proof {
            reveal(items_named);
            reveal(uses_placed);
            reveal(shape);
            reveal(tables_shape);
            reveal(uses_tables_valid);
            reveal(twrites_valid);
            reveal(tbl_current);
            reveal(dtbl_passed);
            reveal(tbl_held);
            reveal(entries_safe);
            reveal(table_refs_valid);
            assert(self.spec_entry_streams() == pre.spec_entry_streams().push(stream));
            assert(tables_shape(
                self.spec_items(),
                self.spec_entry_streams(),
                self.spec_stream_has_entries(),
                self.spec_tbl(),
                self.spec_dtbl(),
            )) by {
                assert forall|s: int| 0 <= s < self.spec_items().len() implies
                    #[trigger] self.spec_stream_has_entries()[s]
                        == (exists|idx: int| 0 <= idx < self.spec_entry_streams().len() && self.spec_entry_streams()[idx] == s) by {
                    if s == stream as int {
                        assert(self.spec_entry_streams()[e as int] == stream);
                    } else if pre.spec_stream_has_entries()[s] {
                        let idx = choose|idx: int| 0 <= idx < pre.spec_entry_streams().len() && pre.spec_entry_streams()[idx] == s;
                        assert(self.spec_entry_streams()[idx] == s);
                    } else {
                        assert forall|idx: int| 0 <= idx < self.spec_entry_streams().len() implies self.spec_entry_streams()[idx] != s by {
                            if idx < e as int {
                                assert(self.spec_entry_streams()[idx] == pre.spec_entry_streams()[idx]);
                            }
                        };
                    }
                };
            };
            assert(uses_tables_valid(self.spec_uses(), self.spec_stream_has_entries())) by {
                assert forall|u: int| #![trigger self.spec_uses()[u]]
                    0 <= u < self.spec_uses().len() && self.spec_uses()[u].tables implies
                    self.spec_stream_has_entries()[self.spec_uses()[u].stream as int] by {
                    assert(pre.spec_stream_has_entries()[self.spec_uses()[u].stream as int]);
                };
            };
            assert(tbl_current(self.spec_items(), self.spec_twrites(), self.spec_entry_streams(), self.spec_tbl())) by {
                assert forall|idx: int| #![trigger self.spec_tbl()[idx]] 0 <= idx < self.spec_entry_streams().len() implies
                    self.spec_tbl()[idx] == tbl_at(
                        self.spec_items(),
                        self.spec_twrites(),
                        self.spec_entry_streams()[idx] as int,
                        idx,
                        self.spec_items()[self.spec_entry_streams()[idx] as int].len() as int,
                    ) by {
                    if idx == e as int {
                        lemma_tbl_at_absent(
                            pre.spec_items(),
                            pre.spec_uses(),
                            pre.spec_points(),
                            pre.spec_twrites(),
                            pre.spec_entry_streams(),
                            stream as int,
                            idx,
                            pre.spec_items()[stream as int].len() as int,
                        );
                    } else {
                        assert(self.spec_entry_streams()[idx] == pre.spec_entry_streams()[idx]);
                    }
                };
            };
            assert(dtbl_passed(self.spec_items(), self.spec_passed(), self.spec_twrites(), self.spec_entry_streams(), self.spec_dtbl())) by {
                assert forall|idx: int| #![trigger self.spec_dtbl()[idx]] 0 <= idx < self.spec_entry_streams().len() implies
                    self.spec_dtbl()[idx] == tbl_at(
                        self.spec_items(),
                        self.spec_twrites(),
                        self.spec_entry_streams()[idx] as int,
                        idx,
                        self.spec_passed()[self.spec_entry_streams()[idx] as int] as int,
                    ) by {
                    if idx == e as int {
                        lemma_tbl_at_absent(
                            pre.spec_items(),
                            pre.spec_uses(),
                            pre.spec_points(),
                            pre.spec_twrites(),
                            pre.spec_entry_streams(),
                            stream as int,
                            idx,
                            pre.spec_passed()[stream as int] as int,
                        );
                    } else {
                        assert(self.spec_entry_streams()[idx] == pre.spec_entry_streams()[idx]);
                    }
                };
            };
            assert(entries_safe(
                self.spec_uses(),
                self.spec_items(),
                self.spec_twrites(),
                self.spec_entry_streams(),
                self.spec_tbl(),
                self.spec_units(),
                self.spec_observed(),
            )) by {
                assert forall|a: int, idx: int| #![trigger self.spec_uses()[a], self.spec_entry_streams()[idx]]
                    0 <= a < self.spec_uses().len()
                        && self.spec_uses()[a].tables
                        && !ended(self.spec_uses(), self.spec_observed(), a)
                        && 0 <= idx < self.spec_entry_streams().len()
                        && self.spec_entry_streams()[idx] == self.spec_uses()[a].stream implies {
                        let slot = tbl_at(self.spec_items(), self.spec_twrites(), self.spec_uses()[a].stream as int, idx, self.spec_uses()[a].pos as int);
                        match slot.unit {
                            Some(unit) => unit < self.spec_units().len()
                                && self.spec_units()[unit as int].held
                                && self.spec_units()[unit as int].grown == slot.grown
                                && (self.spec_tbl()[idx] == slot || a < self.spec_units()[unit as int].stamp),
                            None => true,
                        }
                    } by {
                    if idx == e as int {
                        lemma_tbl_at_absent(
                            pre.spec_items(),
                            pre.spec_uses(),
                            pre.spec_points(),
                            pre.spec_twrites(),
                            pre.spec_entry_streams(),
                            self.spec_uses()[a].stream as int,
                            idx,
                            self.spec_uses()[a].pos as int,
                        );
                    } else {
                        assert(self.spec_entry_streams()[idx] == pre.spec_entry_streams()[idx]);
                        assert(self.spec_tbl()[idx] == pre.spec_tbl()[idx]);
                    }
                };
            };
            assert(table_refs_valid(self.tbl@, self.dtbl@, self.tbl_refs@, self.dtbl_refs@, self.units@.len())) by {
                assert forall|u: int| 0 <= u < _n_units implies
                    #[trigger] self.tbl_refs@[u] as int == count_unit(self.tbl@, u as usize, self.tbl@.len() as int) by {
                    lemma_count_unit_eq(self.tbl@, pre.tbl@, u as usize, e as int);
                };
                assert forall|u: int| 0 <= u < _n_units implies
                    #[trigger] self.dtbl_refs@[u] as int == count_unit(self.dtbl@, u as usize, self.dtbl@.len() as int) by {
                    lemma_count_unit_eq(self.dtbl@, pre.dtbl@, u as usize, e as int);
                };
            };
        }
        Some(e)
    }

    /// Dynamically registers a fresh empty stream, extending every horizon row and live point's
    /// cover with `0`, preserving `inv()`.
    pub fn add_stream(&mut self) -> (stream: Option<usize>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match stream {
                Some(s) => s as nat == old(self).spec_items().len()
                    && final(self).spec_items() == old(self).spec_items().push(Seq::<Item>::empty()),
                None => *final(self) == *old(self),
            },
    {
        proof {
            lemma_bounds(*self);
            self.live_points.lemma_wf_facts();
        }
        let old_n = self.items_len.len();
        if old_n >= usize::MAX - 1 {
            return None;
        }
        let ghost pre = *self;
        let new_n = old_n + 1;

        let mut k = 0;
        while k < old_n
            invariant
                pre.inv(),
                old_n == pre.horizon@.len(),
                old_n as nat == pre.spec_items().len(),
                k <= old_n,
                self.horizon@.len() == old_n,
                forall|j: int| 0 <= j < k ==> (#[trigger] self.horizon@[j])@ == pre.horizon@[j]@.push(0usize),
                forall|j: int| k <= j < old_n ==> (#[trigger] self.horizon@[j])@ == pre.horizon@[j]@,
                self.pending_items == pre.pending_items,
                self.items_len == pre.items_len,
                self.passed == pre.passed,
                self.lost == pre.lost,
                self.observed == pre.observed,
                self.live_uses == pre.live_uses,
                self.range_first == pre.range_first,
                self.range_extra == pre.range_extra,
                self.active_ranges == pre.active_ranges,
                self.uses_len == pre.uses_len,
                self.live_points == pre.live_points,
                self.points_len == pre.points_len,
                self.reported == pre.reported,
                self.live_leases == pre.live_leases,
                self.leases_len == pre.leases_len,
                self.ranges == pre.ranges,
                self.entry_streams == pre.entry_streams,
                self.stream_has_entries == pre.stream_has_entries,
                self.units == pre.units,
                self.tbl == pre.tbl,
                self.dtbl == pre.dtbl,
                self.tbl_refs == pre.tbl_refs,
                self.dtbl_refs == pre.dtbl_refs,
                self.twrites_len == pre.twrites_len,
                self.fault == pre.fault,
                self.outputs == pre.outputs,
                self.ghost_items == pre.ghost_items,
                self.ghost_uses == pre.ghost_uses,
                self.ghost_points == pre.ghost_points,
                self.ghost_forgotten == pre.ghost_forgotten,
                self.ghost_leases == pre.ghost_leases,
                self.ghost_twrites == pre.ghost_twrites,
            decreases old_n - k,
        {
            let mut row = vec_replace(&mut self.horizon, k, Vec::new());
            row.push(0);
            self.horizon.set(k, row);
            k += 1;
        }

        let mut new_row: Vec<usize> = Vec::new();
        let mut t = 0;
        while t < new_n
            invariant
                t <= new_n,
                new_row@ == Seq::new(t as nat, |_j: int| 0usize),
            decreases new_n - t,
        {
            new_row.push(0);
            t += 1;
            proof {
                assert(new_row@ =~= Seq::new(t as nat, |_j: int| 0usize));
            }
        }
        self.horizon.push(new_row);

        let pt_count = self.live_points.len();
        let mut idx = 0;
        while idx < pt_count
            invariant
                pre.inv(),
                old_n as nat == pre.spec_items().len(),
                new_n == old_n + 1,
                pt_count == pre.live_points.keys_spec().len(),
                pre.live_points.wf(),
                pre.live_points.vals_spec().len() == pt_count,
                idx <= pt_count,
                self.live_points.wf(),
                self.live_points.keys_spec() == pre.live_points.keys_spec(),
                self.live_points.vals_spec().len() == pt_count,
                forall|j: int| 0 <= j < idx ==> {
                    let old_rec = pre.live_points.vals_spec()[j];
                    let new_rec = #[trigger] self.live_points.vals_spec()[j];
                    new_rec.stream == old_rec.stream
                        && new_rec.pos == old_rec.pos
                        && new_rec.cover@ == old_rec.cover@.push(0usize)
                },
                forall|j: int| idx <= j < pt_count ==>
                    #[trigger] self.live_points.vals_spec()[j] == pre.live_points.vals_spec()[j],
                self.horizon@.len() == new_n,
                pre.horizon@.len() == old_n,
                forall|j: int| 0 <= j < old_n ==> (#[trigger] self.horizon@[j])@ == pre.horizon@[j]@.push(0usize),
                self.horizon@[old_n as int]@ == Seq::new(new_n as nat, |_j: int| 0usize),
                self.pending_items == pre.pending_items,
                self.items_len == pre.items_len,
                self.passed == pre.passed,
                self.lost == pre.lost,
                self.observed == pre.observed,
                self.live_uses == pre.live_uses,
                self.range_first == pre.range_first,
                self.range_extra == pre.range_extra,
                self.active_ranges == pre.active_ranges,
                self.uses_len == pre.uses_len,
                self.points_len == pre.points_len,
                self.reported == pre.reported,
                self.live_leases == pre.live_leases,
                self.leases_len == pre.leases_len,
                self.ranges == pre.ranges,
                self.entry_streams == pre.entry_streams,
                self.stream_has_entries == pre.stream_has_entries,
                self.units == pre.units,
                self.tbl == pre.tbl,
                self.dtbl == pre.dtbl,
                self.tbl_refs == pre.tbl_refs,
                self.dtbl_refs == pre.dtbl_refs,
                self.twrites_len == pre.twrites_len,
                self.fault == pre.fault,
                self.outputs == pre.outputs,
                self.ghost_items == pre.ghost_items,
                self.ghost_uses == pre.ghost_uses,
                self.ghost_points == pre.ghost_points,
                self.ghost_forgotten == pre.ghost_forgotten,
                self.ghost_leases == pre.ghost_leases,
                self.ghost_twrites == pre.ghost_twrites,
            decreases pt_count - idx,
        {
            let mut rec = PointRecord { stream: 0, pos: 0, cover: Vec::new() };
            self.live_points.swap_val(idx, &mut rec);
            rec.cover.push(0);
            self.live_points.swap_val(idx, &mut rec);
            idx += 1;
        }

        self.pending_items.push(FifoQueue::new());
        self.items_len.push(0);
        self.passed.push(0);
        self.lost.push(false);
        self.observed.push(0);
        self.stream_has_entries.push(false);
        self.ghost_items = Ghost(self.ghost_items@.push(Seq::<Item>::empty()));
        self.ghost_points = Ghost(self.ghost_points@.map_values(|p: PointView| (p.0, p.1, p.2.push(0usize))));

        proof {
            assert(self.spec_horizon().len() == new_n);
            assert forall|s: int| 0 <= s < old_n implies
                #[trigger] self.spec_horizon()[s] == pre.spec_horizon()[s].push(0usize) by {
                assert(self.spec_horizon()[s] == self.horizon@[s]@);
                assert(pre.spec_horizon()[s] == pre.horizon@[s]@);
            };
            assert(self.spec_horizon()[old_n as int] == Seq::new(new_n as nat, |_j: int| 0usize));
            lemma_add_stream(pre, *self);

            assert(items_compacted(
                self.pending_items@,
                self.items_len@,
                self.passed@,
                self.twrites_len,
                self.ghost_items@,
                self.ghost_twrites@,
            )) by {
                reveal(items_compacted);
                assert forall|s: int| 0 <= s < new_n implies {
                    &&& (#[trigger] self.pending_items@[s]).wf()
                    &&& self.items_len@[s] as nat == self.ghost_items@[s].len()
                    &&& self.passed@[s] <= self.items_len@[s]
                    &&& self.pending_items@[s].view().len() == self.ghost_items@[s].len() - self.passed@[s]
                    &&& forall|j: int| 0 <= j < self.pending_items@[s].view().len() ==> {
                        let pitem = #[trigger] self.pending_items@[s].view()[j];
                        &&& pitem.spec_item() == self.ghost_items@[s][self.passed@[s] as int + j]
                        &&& match pitem {
                            PendingItem::Table(tw, wt) => tw < self.ghost_twrites@.len() && self.ghost_twrites@[tw as int] == wt,
                            _ => true,
                        }
                    }
                } by {
                    if s < old_n {
                        assert(self.pending_items@[s] == pre.pending_items@[s]);
                        assert(self.ghost_items@[s] == pre.ghost_items@[s]);
                    }
                };
            };
            assert(pending_waits_valid(self.pending_items@, self.ghost_points@)) by {
                reveal(pending_waits_valid);
                assert forall|s: int, j: int|
                    0 <= s < self.pending_items@.len() && 0 <= j < self.pending_items@[s].view().len() implies
                    match (#[trigger] self.pending_items@[s].view()[j]) {
                        PendingItem::Wait(p, ps, ppos) =>
                            p < self.ghost_points@.len()
                                && self.ghost_points@[p as int].0 == ps
                                && self.ghost_points@[p as int].1 == ppos,
                        _ => true,
                    } by {
                    assert(s < old_n);
                    assert(self.pending_items@[s] == pre.pending_items@[s]);
                    match self.pending_items@[s].view()[j] {
                        PendingItem::Wait(p, _, _) => {
                            assert(self.ghost_points@[p as int].0 == pre.ghost_points@[p as int].0);
                            assert(self.ghost_points@[p as int].1 == pre.ghost_points@[p as int].1);
                        },
                        _ => {},
                    }
                };
            };
            assert(uses_compacted(self.live_uses@, self.uses_len, self.ghost_uses@, self.observed@)) by {
                reveal(uses_compacted);
                reveal(uses_placed);
                assert forall|a: int| #![trigger self.ghost_uses@[a]]
                    0 <= a < self.ghost_uses@.len() && !ended(self.ghost_uses@, self.observed@, a) implies
                    exists|j: int| 0 <= j < self.live_uses@.len() && (#[trigger] self.live_uses@[j]).0 == a by {
                    assert(pre.ghost_uses@[a] == self.ghost_uses@[a]);
                    assert(self.observed@[self.ghost_uses@[a].stream as int] == pre.observed@[self.ghost_uses@[a].stream as int]);
                    assert(!ended(pre.ghost_uses@, pre.observed@, a));
                    let j = choose|j: int| 0 <= j < pre.live_uses@.len() && (#[trigger] pre.live_uses@[j]).0 == a;
                    assert(self.live_uses@[j] == pre.live_uses@[j]);
                };
            };
            assert(range_uses_compacted(
                self.range_first@,
                self.range_extra@,
                self.active_ranges@,
                self.ghost_uses@,
                self.observed@,
                self.ranges@.len(),
            )) by {
                reveal(range_uses_compacted);
                reveal(uses_placed);
                assert forall|a: int| #![trigger self.ghost_uses@[a]]
                    0 <= a < self.ghost_uses@.len() && !ended(self.ghost_uses@, self.observed@, a) implies {
                        let rx = self.ghost_uses@[a].range as int;
                        &&& 0 <= rx < self.range_first@.len()
                        &&& (match self.range_first@[rx] {
                                Some(entry) => entry.0 == a,
                                None => false,
                            }
                            || exists|j: int|
                                0 <= j < self.range_extra@[rx]@.len()
                                    && (#[trigger] self.range_extra@[rx]@[j]).0 == a)
                    } by {
                    assert(pre.ghost_uses@[a] == self.ghost_uses@[a]);
                    assert(self.observed@[self.ghost_uses@[a].stream as int]
                        == pre.observed@[self.ghost_uses@[a].stream as int]);
                    assert(!ended(pre.ghost_uses@, pre.observed@, a));
                    let rx = self.ghost_uses@[a].range as int;
                    assert(self.range_first@[rx] == pre.range_first@[rx]);
                    assert(self.range_extra@[rx] == pre.range_extra@[rx]);
                };
            };
            assert(points_compacted(self.live_points, self.points_len, self.ghost_points@, self.ghost_forgotten@)) by {
                reveal(points_compacted);
                assert(self.live_points.dom_spec() == pre.live_points.dom_spec());
                assert forall|p: usize| #[trigger] self.live_points.dom_spec().contains(p) implies {
                    let rec = self.live_points.map_view()[p];
                    self.ghost_points@[p as int] == (rec.stream, rec.pos, rec.cover@)
                } by {
                    assert(pre.live_points.dom_spec().contains(p));
                    assert(pre.live_points.keys_spec().contains(p));
                    let j = choose|j: int| 0 <= j < pre.live_points.keys_spec().len()
                        && pre.live_points.keys_spec()[j] == p;
                    pre.live_points.lemma_map_view_at(j);
                    self.live_points.lemma_map_view_at(j);
                    let old_rec = pre.live_points.vals_spec()[j];
                    let new_rec = self.live_points.vals_spec()[j];
                    assert(new_rec.stream == old_rec.stream && new_rec.pos == old_rec.pos);
                    assert(new_rec.cover@ == old_rec.cover@.push(0usize));
                    assert(pre.ghost_points@[p as int] == (old_rec.stream, old_rec.pos, old_rec.cover@));
                    assert(self.ghost_points@[p as int] == (old_rec.stream, old_rec.pos, old_rec.cover@.push(0usize)));
                };
            };
        }
        Some(old_n)
    }

    /// Whether arena unit `u` is currently held.
    pub fn unit_held(&self, u: usize) -> (held: bool)
        requires
            self.inv(),
        ensures
            held == (u < self.spec_units().len() && self.spec_units()[u as int].held),
    {
        u < self.units.len() && self.units[u].held
    }

    /// The unit host device-table entry `e` currently names, if any.
    pub fn tbl_unit(&self, e: usize) -> (unit: Option<usize>)
        requires
            self.inv(),
        ensures
            unit == if e < self.spec_tbl().len() { self.spec_tbl()[e as int].unit } else { None },
    {
        if e < self.tbl.len() {
            self.tbl[e].unit
        } else {
            None
        }
    }

    /// The unit device-side table entry `e` currently holds, if any.
    pub fn dtbl_unit(&self, e: usize) -> (unit: Option<usize>)
        requires
            self.inv(),
        ensures
            unit == if e < self.spec_dtbl().len() { self.spec_dtbl()[e as int].unit } else { None },
    {
        if e < self.dtbl.len() {
            self.dtbl[e].unit
        } else {
            None
        }
    }

    /// Number of host device-table entries currently naming arena unit `u`, in O(1).
    pub fn unit_tbl_refs(&self, u: usize) -> (refs: usize)
        requires
            self.inv(),
        ensures
            u < self.spec_units().len() ==>
                (refs == 0 <==> forall|e: int| 0 <= e < self.spec_tbl().len() ==> (#[trigger] self.spec_tbl()[e]).unit != Some(u)),
    {
        proof {
            lemma_bounds(*self);
            if u < self.units@.len() {
                reveal(table_refs_valid);
                lemma_count_unit_zero(self.tbl@, u, self.tbl@.len() as int);
            }
        }
        if u < self.tbl_refs.len() {
            self.tbl_refs[u]
        } else {
            0
        }
    }

    /// Number of device-side table entries currently naming arena unit `u`, in O(1).
    pub fn unit_dtbl_refs(&self, u: usize) -> (refs: usize)
        requires
            self.inv(),
        ensures
            u < self.spec_units().len() ==>
                (refs == 0 <==> forall|e: int| 0 <= e < self.spec_dtbl().len() ==> (#[trigger] self.spec_dtbl()[e]).unit != Some(u)),
    {
        proof {
            lemma_bounds(*self);
            if u < self.units@.len() {
                reveal(table_refs_valid);
                lemma_count_unit_zero(self.dtbl@, u, self.dtbl@.len() as int);
            }
        }
        if u < self.dtbl_refs.len() {
            self.dtbl_refs[u]
        } else {
            0
        }
    }

    /// The number of device-table entries.
    pub fn entries_len(&self) -> (len: usize)
        ensures
            len == self.spec_tbl().len(),
    {
        self.tbl.len()
    }

    /// Whether the device ever passed a table-reading step over a stale entry (`!NoStaleEntry`).
    pub fn faulted(&self) -> (faulted: bool)
        ensures
            faulted == self.spec_fault(),
    {
        self.fault
    }

    /// The number of streams, points, uses and leases: what the next `Record` and `Grant` are
    /// numbered by, for a replay that names them.
    pub fn counts(&self) -> (counts: (usize, usize, usize, usize))
        requires
            self.inv(),
        ensures
            counts == (
                self.spec_items().len() as usize,
                self.spec_points().len() as usize,
                self.spec_uses().len() as usize,
                self.spec_leases().len() as usize,
            ),
    {
        proof {
            lemma_bounds(*self);
        }
        (self.items_len.len(), self.points_len, self.uses_len, self.leases_len)
    }

    /// Live executable container sizes: `(pending_items, live_points, live_uses, live_leases)`.
    pub fn live_counts(&self) -> (usize, usize, usize, usize)
        requires
            self.inv(),
    {
        proof {
            lemma_bounds(*self);
        }
        let mut pending: usize = 0;
        let mut s = 0;
        while s < self.pending_items.len()
            invariant
                self.inv(),
                s <= self.pending_items@.len(),
            decreases self.pending_items@.len() - s,
        {
            proof {
                lemma_bounds(*self);
            }
            pending = pending.saturating_add(self.pending_items[s].len());
            s += 1;
        }
        (pending, self.live_points.len(), self.live_uses.len(), self.live_leases.len())
    }

    /// The next item stream `s` has not passed, if any.
    pub fn next_item(&self, s: usize) -> (res: Option<Item>)
        requires
            self.inv(),
        ensures
            res == if s < self.spec_items().len() && self.spec_passed()[s as int] < self.spec_items()[s as int].len() {
                Some(self.spec_items()[s as int][self.spec_passed()[s as int] as int])
            } else {
                None
            },
    {
        proof {
            lemma_bounds(*self);
            reveal(items_compacted);
        }
        if s >= self.pending_items.len() {
            return None;
        }
        match self.pending_items[s].peek_front() {
            Some(front) => Some(front.item()),
            None => None,
        }
    }

    /// When stream `s`'s next unpassed item is a `Wait` whose waited point has not yet passed,
    /// returns that point's stream so a driver can advance it before `Pass(s)` without looking up
    /// the waited point (which may already have been forgotten).
    pub fn next_wait_blocker(&self, s: usize) -> (blocker: Option<usize>)
        requires
            self.inv(),
        ensures
            match blocker {
                Some(ps) => ps < self.spec_items().len(),
                None => true,
            },
    {
        proof {
            lemma_bounds(*self);
            reveal(items_compacted);
            reveal(pending_waits_valid);
            reveal(points_placed);
        }
        if s >= self.pending_items.len() {
            return None;
        }
        let front = match self.pending_items[s].peek_front() {
            Some(it) => *it,
            None => return None,
        };
        match front {
            PendingItem::Wait(_, ps, ppos) => {
                proof {
                    assert(front == self.pending_items@[s as int].view()[0]);
                }
                if ppos >= self.passed[ps] {
                    Some(ps)
                } else {
                    None
                }
            },
            _ => None,
        }
    }

    /// The stream point `p` is on, and whether the device passed it (or `None` if unknown or
    /// forgotten).
    pub fn point(&self, p: usize) -> Option<(usize, bool)>
        requires
            self.inv(),
    {
        proof {
            lemma_bounds(*self);
        }
        match self.live_points.get(&p) {
            Some(rec) => Some((rec.stream, rec.pos < self.passed[rec.stream])),
            None => None,
        }
    }

    /// Whether use `u` ended: the host observed a point that covers it.
    pub fn ended(&self, u: usize) -> (ended: bool)
        requires
            self.inv(),
        ensures
            ended == (u < self.spec_uses().len() && self.spec_ended(u as int)),
    {
        proof {
            lemma_bounds(*self);
        }
        if u >= self.uses_len {
            return false;
        }
        let mut i = 0;
        while i < self.live_uses.len()
            invariant
                self.inv(),
                u < self.uses_len,
                i <= self.live_uses@.len(),
                forall|k: int| 0 <= k < i ==> (#[trigger] self.live_uses@[k]).0 != u,
            decreases self.live_uses@.len() - i,
        {
            proof {
                lemma_bounds(*self);
            }
            let (id, use_) = self.live_uses[i];
            if id == u {
                return use_.pos < self.observed[use_.stream];
            }
            i += 1;
        }
        proof {
            reveal(uses_compacted);
        }
        true
    }

    /// Whether stream `s` was lost.
    pub fn is_lost(&self, s: usize) -> bool
        requires
            self.inv(),
    {
        proof {
            lemma_bounds(*self);
        }
        s < self.lost.len() && self.lost[s]
    }
}

impl Machine for DeviceModel {
    type Input = DeviceInput;
    type Output = DeviceOutput;

    open spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::spec_device_next(pre, post, input)
    }

    fn take(&mut self, input: DeviceInput) {
        match input {
            DeviceInput::Issue { stream, rank, batch, range, write, fill, moved, lease, tables } =>
                self.issue(IssueArgs {
                    stream,
                    rank,
                    batch,
                    range,
                    write,
                    fill,
                    moved,
                    lease,
                    tables,
                }),
            DeviceInput::Record { stream } => self.record(stream),
            DeviceInput::Wait { stream, point } => self.wait(stream, point),
            DeviceInput::Pass { stream } => self.pass(stream),
            DeviceInput::Lose { stream } => self.lose(stream),
            DeviceInput::Observe { point } => self.observe(point),
            DeviceInput::Report { rank, batch } => self.report(rank, batch),
            DeviceInput::Grant { range } => self.grant(range),
            DeviceInput::Return { lease } => self.return_lease(lease),
            DeviceInput::Map { range } => self.map(range),
            DeviceInput::Release { range } => self.release(range),
            DeviceInput::Unmap { range } => self.unmap(range),
            DeviceInput::Place { range } => self.place(range),
            DeviceInput::Remap { range } => self.remap(range),
            DeviceInput::SetEntry { entry, unit } => self.set_entry(entry, unit),
            DeviceInput::GiveBack { unit } => self.give_back(unit),
            DeviceInput::Grow { unit } => self.grow(unit),
        }
    }

    fn next(&mut self) -> Option<DeviceOutput> {
        let ghost pre = *self;
        let out = self.outputs.pop_front();
        proof {
            lemma_same(pre, *self);
        }
        out
    }
}

} // verus!
