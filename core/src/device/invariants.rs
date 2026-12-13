//! `Device.tla` view projections, refusal/action specifications, safety properties, and
//! inductive/representation invariants.

use vstd::prelude::*;

use super::types::{
    DeviceInput, DeviceModel, DeviceOutput, Item, LeaseRecord, Mapping, PendingItem, PointRecord,
    PointView, RangeRecord, Rule, TableSlot, TableWrite, UnitRecord, UseRecord,
};
use crate::collections::{DenseMap, FifoQueue};

verus! {

/// The larger of two positions.
pub open spec fn spec_max(a: int, b: int) -> int {
    if a >= b { a } else { b }
}


impl DeviceModel {
    // ------------------------------------------------------------------------------------------
    // Views: the variables of `Device.tla`.
    // ------------------------------------------------------------------------------------------

    /// `items`: per stream, its items.
    pub open(super) spec fn spec_items(&self) -> Seq<Seq<Item>> {
        self.ghost_items@
    }

    /// `passed`.
    pub open(super) spec fn spec_passed(&self) -> Seq<usize> {
        self.passed@
    }

    /// `lost`.
    pub open(super) spec fn spec_lost(&self) -> Seq<bool> {
        self.lost@
    }

    /// `horizon`.
    pub open(super) spec fn spec_horizon(&self) -> Seq<Seq<usize>> {
        self.horizon@.map_values(|v: Vec<usize>| v@)
    }

    /// `observed`.
    pub open(super) spec fn spec_observed(&self) -> Seq<usize> {
        self.observed@
    }

    /// `uses`.
    pub open(super) spec fn spec_uses(&self) -> Seq<UseRecord> {
        self.ghost_uses@
    }

    /// `points`: each one's stream, position and cover.
    pub open(super) spec fn spec_points(&self) -> Seq<(usize, usize, Seq<usize>)> {
        self.ghost_points@
    }

    /// Points dropped from live executable state via [`DeviceModel::forget_point`].
    pub open(super) spec fn spec_forgotten(&self) -> Set<usize> {
        self.ghost_forgotten@
    }

    /// `reported`.
    pub open(super) spec fn spec_reported(&self) -> Seq<u64> {
        self.reported@
    }

    /// `leases`.
    pub open(super) spec fn spec_leases(&self) -> Seq<LeaseRecord> {
        self.ghost_leases@
    }

    /// `mapping` and `epoch`, with whether each range is directly addressed.
    pub open(super) spec fn spec_ranges(&self) -> Seq<RangeRecord> {
        self.ranges@
    }

    /// Per entry, its owning stream.
    pub open(super) spec fn spec_entry_streams(&self) -> Seq<usize> {
        self.entry_streams@
    }

    /// Per stream, whether any entry belongs to it.
    pub open(super) spec fn spec_stream_has_entries(&self) -> Seq<bool> {
        self.stream_has_entries@
    }

    /// `held`, `grown` and `stamp` per arena unit.
    pub open(super) spec fn spec_units(&self) -> Seq<UnitRecord> {
        self.units@
    }

    /// `tbl`: each entry as the host last wrote it.
    pub open(super) spec fn spec_tbl(&self) -> Seq<TableSlot> {
        self.tbl@
    }

    /// `dtbl`: each entry as the device holds it.
    pub open(super) spec fn spec_dtbl(&self) -> Seq<TableSlot> {
        self.dtbl@
    }

    /// `twrites`: every device-table write issued.
    pub open(super) spec fn spec_twrites(&self) -> Seq<TableWrite> {
        self.ghost_twrites@
    }

    /// `fault`: whether the device passed a step over a stale table entry.
    pub open(super) spec fn spec_fault(&self) -> bool {
        self.fault
    }

    /// The refusals not yet taken.
    pub open(super) spec fn spec_outputs(&self) -> Seq<DeviceOutput> {
        self.outputs.view()
    }

    pub open spec fn spec_streams(&self) -> int {
        self.spec_items().len() as int
    }

    // ------------------------------------------------------------------------------------------
    // Derived predicates of `Device.tla`.
    // ------------------------------------------------------------------------------------------

    /// `UsePassed(u)`.
    pub open spec fn spec_use_passed(&self, u: int) -> bool {
        use_passed(self.spec_uses(), self.spec_passed(), u)
    }

    /// `PointPassed(p)`.
    pub open spec fn spec_point_passed(&self, p: int) -> bool {
        point_passed(self.spec_points(), self.spec_passed(), p)
    }

    /// `Ended(u)`.
    pub open spec fn spec_ended(&self, u: int) -> bool {
        ended(self.spec_uses(), self.spec_observed(), u)
    }

    /// `Conflict(a, b)`.
    pub open spec fn spec_conflict(&self, a: int, b: int) -> bool {
        conflict(self.spec_uses(), a, b)
    }

    /// `Known(s, a)`.
    pub open spec fn spec_known(&self, s: int, a: int) -> bool {
        let use_ = self.spec_uses()[a];
        ||| use_.pos < self.spec_horizon()[s][use_.stream as int]
        ||| self.spec_ended(a)
        ||| match use_.rank {
            Some(r) => use_.batch <= self.spec_reported()[r as int],
            None => false,
        }
    }

    /// What stream `s` waited for on stream `t` before its position `i`.
    pub open spec fn spec_horizon_at(&self, s: int, i: int, t: int) -> int {
        horizon_at(self.spec_items(), self.spec_points(), s, i, t)
    }

    // ------------------------------------------------------------------------------------------
    // The rules: why an input is refused, `None` when it is taken (the action's enabling
    // condition in `Device.tla`).
    // ------------------------------------------------------------------------------------------

    pub open spec fn spec_issue_refusal(
        &self,
        s: usize,
        r: Option<usize>,
        b: u64,
        x: usize,
        w: bool,
        f: bool,
        l: Option<usize>,
    ) -> Option<Rule> {
        if s >= self.spec_streams() || x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if self.spec_items()[s as int].len() >= usize::MAX - 1 || self.spec_uses().len() >= usize::MAX - 1 {
            Some(Rule::Capacity)
        } else if f && !w {
            Some(Rule::Access)
        } else if self.spec_ranges()[x as int].guard {
            Some(Rule::Guard)
        } else if w && self.spec_ranges()[x as int].read_only {
            Some(Rule::ReadOnly)
        } else if match r {
            None => b != 0,
            Some(rank) => rank >= self.spec_reported().len() || b == 0 || b <= self.spec_reported()[rank as int],
        } {
            Some(Rule::Batch)
        } else if self.spec_ranges()[x as int].direct && !(match l {
            Some(lease) => lease < self.spec_leases().len()
                && self.spec_leases()[lease as int].live
                && self.spec_leases()[lease as int].range == x,
            None => false,
        }) {
            Some(Rule::Lease)
        } else if !self.spec_ranges()[x as int].direct && l.is_some() {
            Some(Rule::Lease)
        } else if !w && !self.spec_ranges()[x as int].read_only
            && self.spec_ranges()[x as int].written is None {
            Some(Rule::Unwritten)
        } else if !(forall|a: int|
            0 <= a < self.spec_uses().len()
                && self.spec_uses()[a].stream != s
                && self.spec_uses()[a].range == x
                && (self.spec_uses()[a].write || w) ==> self.spec_known(s as int, a)) {
            Some(Rule::Order)
        } else {
            None
        }
    }

    pub open spec fn spec_record_refusal(&self, s: usize) -> Option<Rule> {
        if s >= self.spec_streams() {
            Some(Rule::Unknown)
        } else if self.spec_items()[s as int].len() >= usize::MAX - 1 || self.spec_points().len() >= usize::MAX - 1 {
            Some(Rule::Capacity)
        } else {
            None
        }
    }

    pub open spec fn spec_wait_refusal(&self, s: usize, p: usize) -> Option<Rule> {
        if s >= self.spec_streams() || p >= self.spec_points().len() || self.spec_forgotten().contains(p) {
            Some(Rule::Unknown)
        } else if self.spec_items()[s as int].len() >= usize::MAX - 1 {
            Some(Rule::Capacity)
        } else if self.spec_points()[p as int].0 == s {
            Some(Rule::Wait)
        } else {
            None
        }
    }

    pub open spec fn spec_pass_refusal(&self, s: usize) -> Option<Rule> {
        if s >= self.spec_streams() {
            Some(Rule::Unknown)
        } else if self.spec_lost()[s as int] {
            Some(Rule::Lost)
        } else if self.spec_passed()[s as int] >= self.spec_items()[s as int].len() {
            Some(Rule::Passed)
        } else if match self.spec_items()[s as int][self.spec_passed()[s as int] as int] {
            Item::Wait(q) => !self.spec_point_passed(q as int),
            _ => false,
        } {
            Some(Rule::Passed)
        } else {
            None
        }
    }

    pub open spec fn spec_lose_refusal(&self, s: usize) -> Option<Rule> {
        if s >= self.spec_streams() {
            Some(Rule::Unknown)
        } else if self.spec_lost()[s as int] {
            Some(Rule::Lost)
        } else {
            None
        }
    }

    pub open spec fn spec_observe_refusal(&self, p: usize) -> Option<Rule> {
        if p >= self.spec_points().len() || self.spec_forgotten().contains(p) {
            Some(Rule::Unknown)
        } else if !self.spec_point_passed(p as int) {
            Some(Rule::Passed)
        } else {
            None
        }
    }

    pub open spec fn spec_report_refusal(&self, r: usize, n: u64) -> Option<Rule> {
        if r >= self.spec_reported().len() {
            Some(Rule::Unknown)
        } else if n <= self.spec_reported()[r as int] {
            Some(Rule::Batch)
        } else if !(forall|u: int|
            0 <= u < self.spec_uses().len()
                && self.spec_uses()[u].rank == Some(r)
                && self.spec_reported()[r as int] < self.spec_uses()[u].batch
                && self.spec_uses()[u].batch <= n ==> self.spec_ended(u)) {
            Some(Rule::Completion)
        } else {
            None
        }
    }

    pub open spec fn spec_grant_refusal(&self, x: usize) -> Option<Rule> {
        if x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if !self.spec_ranges()[x as int].direct || self.spec_ranges()[x as int].mapping != Mapping::Owned {
            Some(Rule::Owner)
        } else if self.spec_leases().len() >= usize::MAX - 1 {
            Some(Rule::Capacity)
        } else {
            None
        }
    }

    pub open spec fn spec_return_refusal(&self, l: usize) -> Option<Rule> {
        if l >= self.spec_leases().len() || !self.spec_leases()[l as int].live {
            Some(Rule::Unknown)
        } else if !(forall|u: int|
            0 <= u < self.spec_uses().len() && self.spec_uses()[u].lease == Some(l) ==> self.spec_ended(u)) {
            Some(Rule::Return)
        } else {
            None
        }
    }

    pub open spec fn spec_map_refusal(&self, x: usize) -> Option<Rule> {
        if x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if self.spec_ranges()[x as int].guard {
            Some(Rule::Guard)
        } else if !self.spec_ranges()[x as int].direct || self.spec_ranges()[x as int].mapping != Mapping::Free {
            Some(Rule::Address)
        } else if self.spec_ranges()[x as int].epoch == u64::MAX {
            Some(Rule::Capacity)
        } else {
            None
        }
    }

    pub open spec fn spec_release_refusal(&self, x: usize) -> Option<Rule> {
        if x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if !self.spec_ranges()[x as int].direct || self.spec_ranges()[x as int].mapping != Mapping::Owned {
            Some(Rule::Owner)
        } else {
            None
        }
    }

    pub open spec fn spec_unmap_refusal(&self, x: usize) -> Option<Rule> {
        if x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if !self.spec_ranges()[x as int].direct || self.spec_ranges()[x as int].mapping != Mapping::Retiring {
            Some(Rule::Leased)
        } else if !(forall|l: int|
            0 <= l < self.spec_leases().len() && self.spec_leases()[l].range == x ==> !self.spec_leases()[l].live) {
            Some(Rule::Leased)
        } else {
            None
        }
    }

    pub open spec fn spec_remap_refusal(&self, x: usize) -> Option<Rule> {
        if x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if !self.spec_ranges()[x as int].direct || self.spec_ranges()[x as int].mapping != Mapping::Owned {
            Some(Rule::Owner)
        } else if !(forall|u: int|
            0 <= u < self.spec_uses().len() && self.spec_uses()[u].range == x ==> self.spec_ended(u)) {
            Some(Rule::Unended)
        } else {
            None
        }
    }

    pub open spec fn spec_place_refusal(&self, x: usize) -> Option<Rule> {
        if x >= self.spec_ranges().len() {
            Some(Rule::Unknown)
        } else if self.spec_ranges()[x as int].direct {
            Some(Rule::Page)
        } else if self.spec_ranges()[x as int].epoch == u64::MAX {
            Some(Rule::Capacity)
        } else {
            None
        }
    }

    pub open spec fn spec_set_entry_refusal(&self, e: usize, u: Option<usize>) -> Option<Rule> {
        if e >= self.spec_entry_streams().len()
            || match u {
                Some(unit) => unit >= self.spec_units().len(),
                None => false,
            } {
            Some(Rule::Unknown)
        } else if self.spec_items()[self.spec_entry_streams()[e as int] as int].len() >= usize::MAX - 1
            || self.spec_twrites().len() >= usize::MAX - 1 {
            Some(Rule::Capacity)
        } else if match u {
            Some(unit) => !self.spec_units()[unit as int].held,
            None => false,
        } {
            Some(Rule::Unit)
        } else {
            None
        }
    }

    pub open spec fn spec_give_back_refusal(&self, u: usize) -> Option<Rule> {
        if u >= self.spec_units().len() {
            Some(Rule::Unknown)
        } else if !self.spec_units()[u as int].held {
            Some(Rule::Unit)
        } else if !(forall|e: int|
            0 <= e < self.spec_tbl().len() ==> self.spec_tbl()[e].unit != Some(u)) {
            Some(Rule::Table)
        } else if !(forall|a: int|
            0 <= a < self.spec_uses().len()
                && a < self.spec_units()[u as int].stamp
                && self.spec_uses()[a].tables ==> self.spec_ended(a)) {
            Some(Rule::Stamp)
        } else {
            None
        }
    }

    pub open spec fn spec_grow_refusal(&self, u: usize) -> Option<Rule> {
        if u >= self.spec_units().len() {
            Some(Rule::Unknown)
        } else if self.spec_units()[u as int].held {
            Some(Rule::Unit)
        } else if self.spec_units()[u as int].grown == u64::MAX {
            Some(Rule::Capacity)
        } else if !(forall|e: int|
            0 <= e < self.spec_tbl().len() ==>
                self.spec_tbl()[e].unit != Some(u) && self.spec_dtbl()[e].unit != Some(u)) {
            Some(Rule::Table)
        } else {
            None
        }
    }

    // ------------------------------------------------------------------------------------------
    // The actions of `Device.tla`, each taken when its refusal is `None`.
    // ------------------------------------------------------------------------------------------

    /// Every device-table variable is as in `pre` (`UNCHANGED tables`).
    pub open spec fn spec_same_tables(pre: DeviceModel, post: DeviceModel) -> bool {
        &&& post.spec_entry_streams() == pre.spec_entry_streams()
        &&& post.spec_stream_has_entries() == pre.spec_stream_has_entries()
        &&& post.spec_units() == pre.spec_units()
        &&& post.spec_tbl() == pre.spec_tbl()
        &&& post.spec_dtbl() == pre.spec_dtbl()
        &&& post.spec_twrites() == pre.spec_twrites()
        &&& post.spec_fault() == pre.spec_fault()
    }

    /// Everything but the outputs is as in `pre`.
    pub open spec fn spec_same(pre: DeviceModel, post: DeviceModel) -> bool {
        &&& post.spec_items() == pre.spec_items()
        &&& post.spec_passed() == pre.spec_passed()
        &&& post.spec_lost() == pre.spec_lost()
        &&& post.spec_horizon() == pre.spec_horizon()
        &&& post.spec_observed() == pre.spec_observed()
        &&& post.spec_uses() == pre.spec_uses()
        &&& post.spec_points() == pre.spec_points()
        &&& post.spec_forgotten() == pre.spec_forgotten()
        &&& post.spec_reported() == pre.spec_reported()
        &&& post.spec_leases() == pre.spec_leases()
        &&& post.spec_ranges() == pre.spec_ranges()
        &&& Self::spec_same_tables(pre, post)
    }

    /// A refused input: the state is as it was, and the refusal is the next output.
    pub open spec fn spec_refused(pre: DeviceModel, post: DeviceModel, rule: Rule) -> bool {
        &&& Self::spec_same(pre, post)
        &&& post.spec_outputs() == pre.spec_outputs().push(DeviceOutput::Refused { rule })
    }

    /// `Issue(s, r, b, x, w, f, m, l, E)` where `E` is the stream's entries when `tables` is true.
    pub open spec fn spec_issue(
        pre: DeviceModel,
        post: DeviceModel,
        s: usize,
        r: Option<usize>,
        b: u64,
        x: usize,
        w: bool,
        f: bool,
        m: bool,
        l: Option<usize>,
        tables: bool,
    ) -> bool {
        match pre.spec_issue_refusal(s, r, b, x, w, f, l) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                let pos = pre.spec_items()[s as int].len() as usize;
                let use_ = UseRecord {
                    stream: s,
                    rank: r,
                    batch: b,
                    range: x,
                    write: w,
                    fill: f,
                    moved: m,
                    lease: l,
                    epoch: pre.spec_ranges()[x as int].epoch,
                    pos,
                    source: if w || pre.spec_ranges()[x as int].read_only {
                        None
                    } else {
                        pre.spec_ranges()[x as int].written
                    },
                    tables: tables && pre.spec_stream_has_entries()[s as int],
                };
                let range = pre.spec_ranges()[x as int];
                &&& post.spec_uses() == pre.spec_uses().push(use_)
                &&& post.spec_items() == pre.spec_items().update(
                    s as int,
                    pre.spec_items()[s as int].push(Item::Use(pre.spec_uses().len() as usize)),
                )
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_forgotten() == pre.spec_forgotten()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == if w && f {
                    pre.spec_ranges().update(
                        x as int,
                        RangeRecord { written: Some(pre.spec_uses().len() as usize), ..range },
                    )
                } else {
                    pre.spec_ranges()
                }
                &&& Self::spec_same_tables(pre, post)
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Record(s)`.
    pub open spec fn spec_record(pre: DeviceModel, post: DeviceModel, s: usize) -> bool {
        match pre.spec_record_refusal(s) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                let pos = pre.spec_items()[s as int].len() as usize;
                let cover = pre.spec_horizon()[s as int].update(s as int, pos);
                &&& post.spec_points() == pre.spec_points().push((s, pos, cover))
                &&& post.spec_forgotten() == pre.spec_forgotten()
                &&& post.spec_items() == pre.spec_items().update(
                    s as int,
                    pre.spec_items()[s as int].push(Item::Record(pre.spec_points().len() as usize)),
                )
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& Self::spec_same_tables(pre, post)
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Wait(s, p)`.
    pub open spec fn spec_wait(pre: DeviceModel, post: DeviceModel, s: usize, p: usize) -> bool {
        match pre.spec_wait_refusal(s, p) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                let cover = pre.spec_points()[p as int].2;
                let raised = Seq::new(
                    pre.spec_streams() as nat,
                    |t: int| spec_max(pre.spec_horizon()[s as int][t] as int, cover[t] as int) as usize,
                );
                &&& post.spec_horizon() == pre.spec_horizon().update(s as int, raised)
                &&& post.spec_items() == pre.spec_items().update(
                    s as int,
                    pre.spec_items()[s as int].push(Item::Wait(p)),
                )
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_forgotten() == pre.spec_forgotten()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& Self::spec_same_tables(pre, post)
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Pass(s)`.
    pub open spec fn spec_pass(pre: DeviceModel, post: DeviceModel, s: usize) -> bool {
        match pre.spec_pass_refusal(s) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                let at = pre.spec_passed()[s as int] as int;
                let item = pre.spec_items()[s as int][at];
                let dtbl2 = match item {
                    Item::Table(tw) => {
                        let w = pre.spec_twrites()[tw as int];
                        pre.spec_dtbl().update(w.entry as int, TableSlot { unit: w.unit, grown: w.grown })
                    },
                    _ => pre.spec_dtbl(),
                };
                let step_fault = match item {
                    Item::Use(u) => pre.spec_uses()[u as int].tables
                        && exists|e: int|
                            0 <= e < pre.spec_entry_streams().len()
                                && pre.spec_entry_streams()[e] == s
                                && match pre.spec_dtbl()[e].unit {
                                    Some(unit) => !pre.spec_units()[unit as int].held
                                        || pre.spec_units()[unit as int].grown != pre.spec_dtbl()[e].grown,
                                    None => false,
                                },
                    _ => false,
                };
                &&& post.spec_passed() == pre.spec_passed().update(
                    s as int,
                    (pre.spec_passed()[s as int] + 1) as usize,
                )
                &&& post.spec_dtbl() == dtbl2
                &&& post.spec_fault() == (pre.spec_fault() || step_fault)
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_forgotten() == pre.spec_forgotten()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& post.spec_entry_streams() == pre.spec_entry_streams()
                &&& post.spec_stream_has_entries() == pre.spec_stream_has_entries()
                &&& post.spec_units() == pre.spec_units()
                &&& post.spec_tbl() == pre.spec_tbl()
                &&& post.spec_twrites() == pre.spec_twrites()
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Lose(s)`.
    pub open spec fn spec_lose(pre: DeviceModel, post: DeviceModel, s: usize) -> bool {
        match pre.spec_lose_refusal(s) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                &&& post.spec_lost() == pre.spec_lost().update(s as int, true)
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_forgotten() == pre.spec_forgotten()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& Self::spec_same_tables(pre, post)
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Observe(p)`.
    pub open spec fn spec_observe(pre: DeviceModel, post: DeviceModel, p: usize) -> bool {
        match pre.spec_observe_refusal(p) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                let cover = pre.spec_points()[p as int].2;
                &&& post.spec_observed() == Seq::new(
                    pre.spec_streams() as nat,
                    |t: int| spec_max(pre.spec_observed()[t] as int, cover[t] as int) as usize,
                )
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_forgotten() == pre.spec_forgotten()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& Self::spec_same_tables(pre, post)
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Report(r, n)`.
    pub open spec fn spec_report(pre: DeviceModel, post: DeviceModel, r: usize, n: u64) -> bool {
        match pre.spec_report_refusal(r, n) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                &&& post.spec_reported() == pre.spec_reported().update(r as int, n)
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_forgotten() == pre.spec_forgotten()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& Self::spec_same_tables(pre, post)
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Grant(x)`.
    pub open spec fn spec_grant(pre: DeviceModel, post: DeviceModel, x: usize) -> bool {
        match pre.spec_grant_refusal(x) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                &&& post.spec_leases() == pre.spec_leases().push(
                    LeaseRecord { range: x, epoch: pre.spec_ranges()[x as int].epoch, live: true },
                )
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_forgotten() == pre.spec_forgotten()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& Self::spec_same_tables(pre, post)
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Return(l)`.
    pub open spec fn spec_return(pre: DeviceModel, post: DeviceModel, l: usize) -> bool {
        match pre.spec_return_refusal(l) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                &&& post.spec_leases() == pre.spec_leases().update(
                    l as int,
                    LeaseRecord { live: false, ..pre.spec_leases()[l as int] },
                )
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_forgotten() == pre.spec_forgotten()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& Self::spec_same_tables(pre, post)
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// The ranges after range `x` changed to `mapping` under `epoch`, the rest unchanged.
    pub open spec fn spec_remapped(
        pre: DeviceModel,
        post: DeviceModel,
        x: usize,
        range: RangeRecord,
    ) -> bool {
        &&& post.spec_ranges() == pre.spec_ranges().update(x as int, range)
        &&& post.spec_items() == pre.spec_items()
        &&& post.spec_passed() == pre.spec_passed()
        &&& post.spec_lost() == pre.spec_lost()
        &&& post.spec_horizon() == pre.spec_horizon()
        &&& post.spec_observed() == pre.spec_observed()
        &&& post.spec_uses() == pre.spec_uses()
        &&& post.spec_points() == pre.spec_points()
        &&& post.spec_forgotten() == pre.spec_forgotten()
        &&& post.spec_reported() == pre.spec_reported()
        &&& post.spec_leases() == pre.spec_leases()
        &&& Self::spec_same_tables(pre, post)
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `Map(x)`.
    pub open spec fn spec_map(pre: DeviceModel, post: DeviceModel, x: usize) -> bool {
        match pre.spec_map_refusal(x) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => Self::spec_remapped(
                pre,
                post,
                x,
                RangeRecord {
                    direct: true,
                    read_only: pre.spec_ranges()[x as int].read_only,
                    guard: pre.spec_ranges()[x as int].guard,
                    mapping: Mapping::Owned,
                    epoch: (pre.spec_ranges()[x as int].epoch + 1) as u64,
                    written: None,
                    remapped: pre.spec_ranges()[x as int].remapped,
                },
            ),
        }
    }

    /// `Release(x)`.
    pub open spec fn spec_release(pre: DeviceModel, post: DeviceModel, x: usize) -> bool {
        match pre.spec_release_refusal(x) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => Self::spec_remapped(
                pre,
                post,
                x,
                RangeRecord { mapping: Mapping::Retiring, ..pre.spec_ranges()[x as int] },
            ),
        }
    }

    /// `Unmap(x)`.
    pub open spec fn spec_unmap(pre: DeviceModel, post: DeviceModel, x: usize) -> bool {
        match pre.spec_unmap_refusal(x) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => Self::spec_remapped(
                pre,
                post,
                x,
                RangeRecord { mapping: Mapping::Free, ..pre.spec_ranges()[x as int] },
            ),
        }
    }

    /// `Place(x)`.
    pub open spec fn spec_place(pre: DeviceModel, post: DeviceModel, x: usize) -> bool {
        match pre.spec_place_refusal(x) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => Self::spec_remapped(
                pre,
                post,
                x,
                RangeRecord {
                    epoch: (pre.spec_ranges()[x as int].epoch + 1) as u64,
                    written: None,
                    ..pre.spec_ranges()[x as int]
                },
            ),
        }
    }

    /// `Remap(x)`: the range keeps its mapping, epoch and last write (the new backing holds the
    /// bytes the old one held), and records the uses issued so far.
    pub open spec fn spec_remap(pre: DeviceModel, post: DeviceModel, x: usize) -> bool {
        match pre.spec_remap_refusal(x) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => Self::spec_remapped(
                pre,
                post,
                x,
                RangeRecord { remapped: pre.spec_uses().len() as usize, ..pre.spec_ranges()[x as int] },
            ),
        }
    }

    /// `SetEntry(e, u)`.
    pub open spec fn spec_set_entry(pre: DeviceModel, post: DeviceModel, e: usize, u: Option<usize>) -> bool {
        match pre.spec_set_entry_refusal(e, u) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                let s = pre.spec_entry_streams()[e as int];
                let grown = match u {
                    Some(unit) => pre.spec_units()[unit as int].grown,
                    None => 0u64,
                };
                let tw = TableWrite { entry: e, unit: u, grown };
                let slot = TableSlot { unit: u, grown };
                let prev = pre.spec_tbl()[e as int].unit;
                let units2 = match prev {
                    Some(old_u) => if prev != u {
                        pre.spec_units().update(
                            old_u as int,
                            UnitRecord { stamp: pre.spec_uses().len() as usize, ..pre.spec_units()[old_u as int] },
                        )
                    } else {
                        pre.spec_units()
                    },
                    None => pre.spec_units(),
                };
                &&& post.spec_twrites() == pre.spec_twrites().push(tw)
                &&& post.spec_items() == pre.spec_items().update(
                    s as int,
                    pre.spec_items()[s as int].push(Item::Table(pre.spec_twrites().len() as usize)),
                )
                &&& post.spec_tbl() == pre.spec_tbl().update(e as int, slot)
                &&& post.spec_units() == units2
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_forgotten() == pre.spec_forgotten()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& post.spec_entry_streams() == pre.spec_entry_streams()
                &&& post.spec_stream_has_entries() == pre.spec_stream_has_entries()
                &&& post.spec_dtbl() == pre.spec_dtbl()
                &&& post.spec_fault() == pre.spec_fault()
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `GiveBack(u)`.
    pub open spec fn spec_give_back(pre: DeviceModel, post: DeviceModel, u: usize) -> bool {
        match pre.spec_give_back_refusal(u) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                &&& post.spec_units() == pre.spec_units().update(
                    u as int,
                    UnitRecord { held: false, ..pre.spec_units()[u as int] },
                )
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_forgotten() == pre.spec_forgotten()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& post.spec_entry_streams() == pre.spec_entry_streams()
                &&& post.spec_stream_has_entries() == pre.spec_stream_has_entries()
                &&& post.spec_tbl() == pre.spec_tbl()
                &&& post.spec_dtbl() == pre.spec_dtbl()
                &&& post.spec_twrites() == pre.spec_twrites()
                &&& post.spec_fault() == pre.spec_fault()
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// `Grow(u)`.
    pub open spec fn spec_grow(pre: DeviceModel, post: DeviceModel, u: usize) -> bool {
        match pre.spec_grow_refusal(u) {
            Some(rule) => Self::spec_refused(pre, post, rule),
            None => {
                let unit = pre.spec_units()[u as int];
                &&& post.spec_units() == pre.spec_units().update(
                    u as int,
                    UnitRecord { held: true, grown: (unit.grown + 1) as u64, ..unit },
                )
                &&& post.spec_items() == pre.spec_items()
                &&& post.spec_passed() == pre.spec_passed()
                &&& post.spec_lost() == pre.spec_lost()
                &&& post.spec_horizon() == pre.spec_horizon()
                &&& post.spec_observed() == pre.spec_observed()
                &&& post.spec_uses() == pre.spec_uses()
                &&& post.spec_points() == pre.spec_points()
                &&& post.spec_forgotten() == pre.spec_forgotten()
                &&& post.spec_reported() == pre.spec_reported()
                &&& post.spec_leases() == pre.spec_leases()
                &&& post.spec_ranges() == pre.spec_ranges()
                &&& post.spec_entry_streams() == pre.spec_entry_streams()
                &&& post.spec_stream_has_entries() == pre.spec_stream_has_entries()
                &&& post.spec_tbl() == pre.spec_tbl()
                &&& post.spec_dtbl() == pre.spec_dtbl()
                &&& post.spec_twrites() == pre.spec_twrites()
                &&& post.spec_fault() == pre.spec_fault()
                &&& post.spec_outputs() == pre.spec_outputs()
            },
        }
    }

    /// Drops point `p` from live executable state without changing any `Device.tla` variable.
    pub open spec fn spec_forget_point(pre: DeviceModel, post: DeviceModel, p: usize) -> bool {
        &&& post.spec_items() == pre.spec_items()
        &&& post.spec_passed() == pre.spec_passed()
        &&& post.spec_lost() == pre.spec_lost()
        &&& post.spec_horizon() == pre.spec_horizon()
        &&& post.spec_observed() == pre.spec_observed()
        &&& post.spec_uses() == pre.spec_uses()
        &&& post.spec_points() == pre.spec_points()
        &&& post.spec_reported() == pre.spec_reported()
        &&& post.spec_leases() == pre.spec_leases()
        &&& post.spec_ranges() == pre.spec_ranges()
        &&& Self::spec_same_tables(pre, post)
        &&& post.spec_outputs() == pre.spec_outputs()
        &&& post.spec_forgotten() == if p < pre.spec_points().len() {
            pre.spec_forgotten().insert(p)
        } else {
            pre.spec_forgotten()
        }
    }

    /// Dynamic registration of a fresh rank (`reported` batch `0`), or `Rule::Capacity` if full.
    pub open spec fn spec_add_rank(pre: DeviceModel, post: DeviceModel) -> bool {
        if pre.spec_reported().len() >= usize::MAX - 1 {
            Self::spec_refused(pre, post, Rule::Capacity)
        } else {
            &&& post.spec_items() == pre.spec_items()
            &&& post.spec_passed() == pre.spec_passed()
            &&& post.spec_lost() == pre.spec_lost()
            &&& post.spec_horizon() == pre.spec_horizon()
            &&& post.spec_observed() == pre.spec_observed()
            &&& post.spec_uses() == pre.spec_uses()
            &&& post.spec_points() == pre.spec_points()
            &&& post.spec_forgotten() == pre.spec_forgotten()
            &&& post.spec_reported() == pre.spec_reported().push(0u64)
            &&& post.spec_leases() == pre.spec_leases()
            &&& post.spec_ranges() == pre.spec_ranges()
            &&& Self::spec_same_tables(pre, post)
            &&& post.spec_outputs() == pre.spec_outputs()
        }
    }

    /// Dynamic registration of a fresh range, or `Rule::Capacity` if full.
    pub open spec fn spec_add_range(
        pre: DeviceModel,
        post: DeviceModel,
        direct: bool,
        read_only: bool,
        guard: bool,
    ) -> bool {
        if pre.spec_ranges().len() >= usize::MAX - 1 {
            Self::spec_refused(pre, post, Rule::Capacity)
        } else {
            &&& post.spec_items() == pre.spec_items()
            &&& post.spec_passed() == pre.spec_passed()
            &&& post.spec_lost() == pre.spec_lost()
            &&& post.spec_horizon() == pre.spec_horizon()
            &&& post.spec_observed() == pre.spec_observed()
            &&& post.spec_uses() == pre.spec_uses()
            &&& post.spec_points() == pre.spec_points()
            &&& post.spec_forgotten() == pre.spec_forgotten()
            &&& post.spec_reported() == pre.spec_reported()
            &&& post.spec_leases() == pre.spec_leases()
            &&& post.spec_ranges() == pre.spec_ranges().push(RangeRecord {
                direct,
                read_only,
                guard,
                mapping: if direct { Mapping::Free } else { Mapping::Owned },
                epoch: 0,
                written: None,
                remapped: 0,
            })
            &&& Self::spec_same_tables(pre, post)
            &&& post.spec_outputs() == pre.spec_outputs()
        }
    }

    /// Dynamic registration of a fresh held arena unit, or `Rule::Capacity` if full.
    pub open spec fn spec_add_unit(pre: DeviceModel, post: DeviceModel) -> bool {
        if pre.spec_units().len() >= usize::MAX - 1 {
            Self::spec_refused(pre, post, Rule::Capacity)
        } else {
            &&& post.spec_items() == pre.spec_items()
            &&& post.spec_passed() == pre.spec_passed()
            &&& post.spec_lost() == pre.spec_lost()
            &&& post.spec_horizon() == pre.spec_horizon()
            &&& post.spec_observed() == pre.spec_observed()
            &&& post.spec_uses() == pre.spec_uses()
            &&& post.spec_points() == pre.spec_points()
            &&& post.spec_forgotten() == pre.spec_forgotten()
            &&& post.spec_reported() == pre.spec_reported()
            &&& post.spec_leases() == pre.spec_leases()
            &&& post.spec_ranges() == pre.spec_ranges()
            &&& post.spec_entry_streams() == pre.spec_entry_streams()
            &&& post.spec_stream_has_entries() == pre.spec_stream_has_entries()
            &&& post.spec_units() == pre.spec_units().push(UnitRecord { held: true, grown: 0, stamp: 0 })
            &&& post.spec_tbl() == pre.spec_tbl()
            &&& post.spec_dtbl() == pre.spec_dtbl()
            &&& post.spec_twrites() == pre.spec_twrites()
            &&& post.spec_fault() == pre.spec_fault()
            &&& post.spec_outputs() == pre.spec_outputs()
        }
    }

    /// Dynamic registration of a fresh empty device-table entry owned by `stream`, or
    /// `Rule::Capacity` if `stream` is out of bounds or the table is full.
    pub open spec fn spec_add_entry(pre: DeviceModel, post: DeviceModel, stream: usize) -> bool {
        if stream >= pre.spec_items().len() || pre.spec_entry_streams().len() >= usize::MAX - 1 {
            Self::spec_refused(pre, post, Rule::Capacity)
        } else {
            &&& post.spec_items() == pre.spec_items()
            &&& post.spec_passed() == pre.spec_passed()
            &&& post.spec_lost() == pre.spec_lost()
            &&& post.spec_horizon() == pre.spec_horizon()
            &&& post.spec_observed() == pre.spec_observed()
            &&& post.spec_uses() == pre.spec_uses()
            &&& post.spec_points() == pre.spec_points()
            &&& post.spec_forgotten() == pre.spec_forgotten()
            &&& post.spec_reported() == pre.spec_reported()
            &&& post.spec_leases() == pre.spec_leases()
            &&& post.spec_ranges() == pre.spec_ranges()
            &&& post.spec_entry_streams() == pre.spec_entry_streams().push(stream)
            &&& post.spec_stream_has_entries() == pre.spec_stream_has_entries().update(stream as int, true)
            &&& post.spec_units() == pre.spec_units()
            &&& post.spec_tbl() == pre.spec_tbl().push(TableSlot { unit: None, grown: 0 })
            &&& post.spec_dtbl() == pre.spec_dtbl().push(TableSlot { unit: None, grown: 0 })
            &&& post.spec_twrites() == pre.spec_twrites()
            &&& post.spec_fault() == pre.spec_fault()
            &&& post.spec_outputs() == pre.spec_outputs()
        }
    }

    /// Dynamic registration of a fresh empty stream, or `Rule::Capacity` if full.
    pub open spec fn spec_add_stream(pre: DeviceModel, post: DeviceModel) -> bool {
        if pre.spec_items().len() >= usize::MAX - 1 {
            Self::spec_refused(pre, post, Rule::Capacity)
        } else {
            let old_n = pre.spec_items().len();
            let new_n = (old_n + 1) as nat;
            &&& post.spec_items() == pre.spec_items().push(Seq::<Item>::empty())
            &&& post.spec_passed() == pre.spec_passed().push(0usize)
            &&& post.spec_lost() == pre.spec_lost().push(false)
            &&& post.spec_horizon().len() == new_n
            &&& forall|s: int| 0 <= s < old_n ==>
                #[trigger] post.spec_horizon()[s] == pre.spec_horizon()[s].push(0usize)
            &&& post.spec_horizon()[old_n as int] == Seq::new(new_n, |_j: int| 0usize)
            &&& post.spec_observed() == pre.spec_observed().push(0usize)
            &&& post.spec_uses() == pre.spec_uses()
            &&& post.spec_points().len() == pre.spec_points().len()
            &&& forall|p: int| 0 <= p < pre.spec_points().len() ==>
                #[trigger] post.spec_points()[p] == (
                    pre.spec_points()[p].0,
                    pre.spec_points()[p].1,
                    pre.spec_points()[p].2.push(0usize),
                )
            &&& post.spec_forgotten() == pre.spec_forgotten()
            &&& post.spec_reported() == pre.spec_reported()
            &&& post.spec_leases() == pre.spec_leases()
            &&& post.spec_ranges() == pre.spec_ranges()
            &&& post.spec_entry_streams() == pre.spec_entry_streams()
            &&& post.spec_stream_has_entries() == pre.spec_stream_has_entries().push(false)
            &&& post.spec_units() == pre.spec_units()
            &&& post.spec_tbl() == pre.spec_tbl()
            &&& post.spec_dtbl() == pre.spec_dtbl()
            &&& post.spec_twrites() == pre.spec_twrites()
            &&& post.spec_fault() == pre.spec_fault()
            &&& post.spec_outputs() == pre.spec_outputs()
        }
    }

    /// `Next` of `Device.tla`, by input.
    pub open spec fn spec_device_next(pre: DeviceModel, post: DeviceModel, input: DeviceInput) -> bool {
        match input {
            DeviceInput::Issue { stream, rank, batch, range, write, fill, moved, lease, tables } =>
                Self::spec_issue(pre, post, stream, rank, batch, range, write, fill, moved, lease, tables),
            DeviceInput::Record { stream } => Self::spec_record(pre, post, stream),
            DeviceInput::Wait { stream, point } => Self::spec_wait(pre, post, stream, point),
            DeviceInput::Pass { stream } => Self::spec_pass(pre, post, stream),
            DeviceInput::Lose { stream } => Self::spec_lose(pre, post, stream),
            DeviceInput::Observe { point } => Self::spec_observe(pre, post, point),
            DeviceInput::Report { rank, batch } => Self::spec_report(pre, post, rank, batch),
            DeviceInput::Grant { range } => Self::spec_grant(pre, post, range),
            DeviceInput::Return { lease } => Self::spec_return(pre, post, lease),
            DeviceInput::Map { range } => Self::spec_map(pre, post, range),
            DeviceInput::Release { range } => Self::spec_release(pre, post, range),
            DeviceInput::Unmap { range } => Self::spec_unmap(pre, post, range),
            DeviceInput::Place { range } => Self::spec_place(pre, post, range),
            DeviceInput::Remap { range } => Self::spec_remap(pre, post, range),
            DeviceInput::SetEntry { entry, unit } => Self::spec_set_entry(pre, post, entry, unit),
            DeviceInput::GiveBack { unit } => Self::spec_give_back(pre, post, unit),
            DeviceInput::Grow { unit } => Self::spec_grow(pre, post, unit),
            DeviceInput::ForgetPoint { point } => Self::spec_forget_point(pre, post, point),
            DeviceInput::AddRank => Self::spec_add_rank(pre, post),
            DeviceInput::AddRange { direct } => Self::spec_add_range(pre, post, direct, false, false),
            DeviceInput::AddReadOnlyRange { direct } => Self::spec_add_range(pre, post, direct, true, false),
            DeviceInput::AddGuardRange => Self::spec_add_range(pre, post, true, false, true),
            DeviceInput::AddUnit => Self::spec_add_unit(pre, post),
            DeviceInput::AddEntry { stream } => Self::spec_add_entry(pre, post, stream),
            DeviceInput::AddStream => Self::spec_add_stream(pre, post),
        }
    }

    /// `Init` of `Device.tla`: `streams` streams, `ranks` ranks, one range per entry of `direct`
    /// (directly addressed where true), `units` arena units (all held), and one device-table entry
    /// per element of `entry_streams`, owned by that stream.
    pub open spec fn spec_init(
        m: DeviceModel,
        streams: nat,
        ranks: nat,
        direct: Seq<bool>,
        units: nat,
        entry_streams: Seq<usize>,
    ) -> bool {
        &&& m.spec_items() == Seq::new(streams, |s: int| Seq::<Item>::empty())
        &&& m.spec_passed() == Seq::new(streams, |s: int| 0usize)
        &&& m.spec_lost() == Seq::new(streams, |s: int| false)
        &&& m.spec_horizon() == Seq::new(streams, |s: int| Seq::new(streams, |t: int| 0usize))
        &&& m.spec_observed() == Seq::new(streams, |s: int| 0usize)
        &&& m.spec_uses() == Seq::<UseRecord>::empty()
        &&& m.spec_points() == Seq::<(usize, usize, Seq<usize>)>::empty()
        &&& m.spec_forgotten() == Set::<usize>::empty()
        &&& m.spec_reported() == Seq::new(ranks, |r: int| 0u64)
        &&& m.spec_leases() == Seq::<LeaseRecord>::empty()
        &&& m.spec_ranges() == Seq::new(
            direct.len(),
            |x: int| RangeRecord {
                direct: direct[x],
                read_only: false,
                guard: false,
                mapping: if direct[x] { Mapping::Free } else { Mapping::Owned },
                epoch: 0,
                written: None,
                remapped: 0,
            },
        )
        &&& m.spec_entry_streams() == entry_streams
        &&& m.spec_stream_has_entries().len() == streams
        &&& forall|s: int| 0 <= s < streams ==>
            m.spec_stream_has_entries()[s] == (exists|e: int| 0 <= e < entry_streams.len() && entry_streams[e] == s)
        &&& m.spec_units() == Seq::new(units, |u: int| UnitRecord { held: true, grown: 0, stamp: 0 })
        &&& m.spec_tbl() == Seq::new(entry_streams.len(), |e: int| TableSlot { unit: None, grown: 0 })
        &&& m.spec_dtbl() == Seq::new(entry_streams.len(), |e: int| TableSlot { unit: None, grown: 0 })
        &&& m.spec_twrites() == Seq::<TableWrite>::empty()
        &&& !m.spec_fault()
        &&& m.spec_outputs() == Seq::<DeviceOutput>::empty()
    }

    // ------------------------------------------------------------------------------------------
    // What the device does (`DeviceSafety.tla`).
    // ------------------------------------------------------------------------------------------

    /// `NoUnmappedUse`.
    pub open spec fn spec_no_unmapped_use(&self) -> bool {
        forall|u: int| #![trigger self.spec_uses()[u]]
            0 <= u < self.spec_uses().len()
                && self.spec_ranges()[self.spec_uses()[u].range as int].direct
                && !self.spec_use_passed(u) ==> {
                let range = self.spec_ranges()[self.spec_uses()[u].range as int];
                &&& range.mapping != Mapping::Free
                &&& range.epoch == self.spec_uses()[u].epoch
                &&& u >= range.remapped
            }
    }

    /// `ReportCovers`.
    pub open spec fn spec_report_covers(&self) -> bool {
        forall|u: int|
            0 <= u < self.spec_uses().len() ==> match (#[trigger] self.spec_uses()[u]).rank {
                Some(r) => self.spec_uses()[u].batch <= self.spec_reported()[r as int] ==> self.spec_use_passed(u),
                None => true,
            }
    }

    /// `NoRace`.
    pub open spec fn spec_no_race(&self) -> bool {
        forall|a: int, b: int|
            0 <= a < b < self.spec_uses().len()
                && self.spec_conflict(a, b)
                && self.spec_use_passed(b) ==> self.spec_use_passed(a)
    }

    /// `NoUninitRead`.
    pub open spec fn spec_no_uninit_read(&self) -> bool {
        forall|u: int| #![trigger self.spec_uses()[u]]
            0 <= u < self.spec_uses().len()
                && !self.spec_uses()[u].write
                && !self.spec_ranges()[self.spec_uses()[u].range as int].read_only
                && self.spec_use_passed(u) ==>
                match self.spec_uses()[u].source {
                    Some(w) => w < self.spec_uses().len() && self.spec_uses()[w as int].write
                        && self.spec_uses()[w as int].fill
                        && self.spec_uses()[w as int].range == self.spec_uses()[u].range
                        && self.spec_uses()[w as int].epoch == self.spec_uses()[u].epoch
                        && self.spec_use_passed(w as int),
                    None => false,
                }
    }

    /// `NoStaleEntry`.
    pub open spec fn spec_no_stale_entry(&self) -> bool {
        !self.spec_fault()
    }

    /// `NoWriteToReadOnlyAlias`: no issued use writes to a hardware read-only range.
    pub open spec fn spec_no_write_to_read_only_alias(&self) -> bool {
        forall|u: int| #![trigger self.spec_uses()[u]]
            0 <= u < self.spec_uses().len()
                && self.spec_ranges()[self.spec_uses()[u].range as int].read_only ==>
                !self.spec_uses()[u].write
    }

    /// `GuardPageIsolation`: every guard range remains permanently unmapped and receives no use.
    pub open spec fn spec_guard_page_isolation(&self) -> bool {
        &&& forall|x: int| #![trigger self.spec_ranges()[x]]
            0 <= x < self.spec_ranges().len() && self.spec_ranges()[x].guard ==>
                self.spec_ranges()[x].mapping == Mapping::Free
        &&& forall|u: int| #![trigger self.spec_uses()[u]]
            0 <= u < self.spec_uses().len() ==> !self.spec_ranges()[self.spec_uses()[u].range as int].guard
    }

    /// The `Device.tla` inductive invariant over the machine's logical history views.
    pub open(super) spec fn spec_model_inv(&self) -> bool {
        let (items, passed, lost, horizon, observed) = (
            self.spec_items(),
            self.spec_passed(),
            self.spec_lost(),
            self.spec_horizon(),
            self.spec_observed(),
        );
        let (uses, points, reported, leases, ranges) = (
            self.spec_uses(),
            self.spec_points(),
            self.spec_reported(),
            self.spec_leases(),
            self.spec_ranges(),
        );
        let (entry_streams, stream_has_entries, units, tbl, dtbl, twrites) = (
            self.spec_entry_streams(),
            self.spec_stream_has_entries(),
            self.spec_units(),
            self.spec_tbl(),
            self.spec_dtbl(),
            self.spec_twrites(),
        );
        &&& shape(items, passed, lost, horizon, observed)
        &&& bounded(items, uses.len(), points.len(), leases.len(), twrites.len())
        &&& items_named(items, uses, points, twrites, entry_streams)
        &&& uses_placed(uses, items)
        &&& uses_valid(uses, ranges, reported, leases)
        &&& points_placed(points, items)
        &&& leases_valid(leases, ranges)
        &&& ranges_valid(ranges)
        &&& covers_recorded(items, points)
        &&& horizons(items, points, horizon)
        &&& waits_passed(items, passed, points)
        &&& covers_passed(points, passed)
        &&& truth(observed, passed)
        &&& ordered(uses, passed, items, points)
        &&& completion(uses, reported, observed)
        &&& leased(uses, ranges, leases, observed)
        &&& sourced(uses, ranges)
        &&& issued_after_remap(uses, ranges, observed)
        &&& no_ro_writes(uses, ranges)
        &&& stream_ordered(uses)
        &&& tables_shape(items, entry_streams, stream_has_entries, tbl, dtbl)
        &&& uses_tables_valid(uses, stream_has_entries)
        &&& twrites_valid(twrites, entry_streams, units)
        &&& tbl_current(items, twrites, entry_streams, tbl)
        &&& dtbl_passed(items, passed, twrites, entry_streams, dtbl)
        &&& tbl_held(tbl, units)
        &&& entries_safe(uses, items, twrites, entry_streams, tbl, units, observed)
        &&& !self.spec_fault()
    }

    /// Concrete-to-ghost representation invariant linking compacted live containers to full
    /// `Device.tla` history.
    pub open(super) spec fn spec_rep_inv(&self) -> bool {
        &&& self.outputs.wf()
        &&& items_compacted(
            self.pending_items@,
            self.items_len@,
            self.passed@,
            self.twrites_len,
            self.ghost_items@,
            self.ghost_twrites@,
        )
        &&& pending_waits_valid(self.pending_items@, self.ghost_points@)
        &&& uses_compacted(self.live_uses@, self.uses_len, self.ghost_uses@, self.observed@)
        &&& range_uses_compacted(
            self.range_first@,
            self.range_extra@,
            self.active_ranges@,
            self.ghost_uses@,
            self.observed@,
            self.ranges@.len(),
        )
        &&& points_compacted(
            self.live_points,
            self.points_len,
            self.ghost_points@,
            self.ghost_forgotten@,
        )
        &&& leases_compacted(self.live_leases, self.leases_len, self.ghost_leases@)
        &&& table_refs_valid(
            self.tbl@,
            self.dtbl@,
            self.tbl_refs@,
            self.dtbl_refs@,
            self.units@.len(),
        )
    }

    /// The full inductive invariant: `Device.tla` safety invariant plus compacted representation.
    pub open(super) spec fn spec_inv(&self) -> bool {
        self.spec_model_inv() && self.spec_rep_inv()
    }
}

// ----------------------------------------------------------------------------------------------
// Predicates over the variables, each a function of the variables it reads, so a step that
// leaves those variables keeps it.
// ----------------------------------------------------------------------------------------------

/// `UsePassed(u)`.
pub open spec fn use_passed(uses: Seq<UseRecord>, passed: Seq<usize>, u: int) -> bool {
    uses[u].pos < passed[uses[u].stream as int]
}

/// `PointPassed(p)`.
pub open spec fn point_passed(points: Seq<PointView>, passed: Seq<usize>, p: int) -> bool {
    points[p].1 < passed[points[p].0 as int]
}

/// `Ended(u)`.
pub open spec fn ended(uses: Seq<UseRecord>, observed: Seq<usize>, u: int) -> bool {
    uses[u].pos < observed[uses[u].stream as int]
}

/// `Conflict(a, b)`.
pub open spec fn conflict(uses: Seq<UseRecord>, a: int, b: int) -> bool {
    &&& uses[a].stream != uses[b].stream
    &&& uses[a].range == uses[b].range
    &&& uses[a].write || uses[b].write
}

/// What stream `s` waited for on stream `t` before its position `i`: the largest cover on `t` of
/// the points its waits below `i` name (0 for none).
pub open spec fn horizon_at(items: Seq<Seq<Item>>, points: Seq<PointView>, s: int, i: int, t: int) -> int
    decreases i,
{
    if i <= 0 {
        0
    } else {
        let before = horizon_at(items, points, s, i - 1, t);
        match items[s][i - 1] {
            Item::Wait(q) => spec_max(before, points[q as int].2[t] as int),
            _ => before,
        }
    }
}

/// What device-table entry `e` (owned by stream `s`) holds after the first `i` items of `s`.
pub open spec fn tbl_at(
    items: Seq<Seq<Item>>,
    twrites: Seq<TableWrite>,
    s: int,
    e: int,
    i: int,
) -> TableSlot
    decreases i,
{
    if i <= 0 {
        TableSlot { unit: None, grown: 0 }
    } else {
        match items[s][i - 1] {
            Item::Table(tw) => if twrites[tw as int].entry == e {
                TableSlot { unit: twrites[tw as int].unit, grown: twrites[tw as int].grown }
            } else {
                tbl_at(items, twrites, s, e, i - 1)
            },
            _ => tbl_at(items, twrites, s, e, i - 1),
        }
    }
}

/// Every per-stream variable has one entry per stream, and a stream passed no more than it holds.
#[verifier::opaque]
pub(super) open spec fn shape(
    items: Seq<Seq<Item>>,
    passed: Seq<usize>,
    lost: Seq<bool>,
    horizon: Seq<Seq<usize>>,
    observed: Seq<usize>,
) -> bool {
    let n = items.len();
    &&& passed.len() == n
    &&& lost.len() == n
    &&& horizon.len() == n
    &&& observed.len() == n
    &&& forall|s: int| 0 <= s < n ==> (#[trigger] horizon[s]).len() == n
    &&& forall|s: int| 0 <= s < n ==> #[trigger] passed[s] <= items[s].len()
}

/// Every count stays below what a position or a number is stored in.
#[verifier::opaque]
pub(super) open spec fn bounded(items: Seq<Seq<Item>>, uses: nat, points: nat, leases: nat, twrites: nat) -> bool {
    &&& forall|s: int| 0 <= s < items.len() ==> (#[trigger] items[s]).len() < usize::MAX
    &&& uses < usize::MAX
    &&& points < usize::MAX
    &&& leases < usize::MAX
    &&& twrites < usize::MAX
}

/// Every item names the use, point or table write at its position, or a point of another stream it waits.
#[verifier::opaque]
pub(super) open spec fn items_named(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
) -> bool {
    forall|s: int, i: int| 0 <= s < items.len() && 0 <= i < items[s].len() ==>
        match (#[trigger] items[s][i]) {
            Item::Use(u) => u < uses.len() && uses[u as int].stream == s && uses[u as int].pos == i,
            Item::Record(p) => p < points.len() && points[p as int].0 == s && points[p as int].1 == i,
            Item::Wait(p) => p < points.len() && points[p as int].0 != s,
            Item::Table(tw) => tw < twrites.len()
                && twrites[tw as int].entry < entry_streams.len()
                && entry_streams[twrites[tw as int].entry as int] == s,
        }
}

/// Every use is the item at its position.
#[verifier::opaque]
pub(super) open spec fn uses_placed(uses: Seq<UseRecord>, items: Seq<Seq<Item>>) -> bool {
    forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==> {
        &&& uses[u].stream < items.len()
        &&& uses[u].pos < items[uses[u].stream as int].len()
        &&& items[uses[u].stream as int][uses[u].pos as int] == Item::Use(u as usize)
    }
}

/// Every use names a range, a batch of a rank or none, and for a direct range a lease of it under
/// the use's mapping.
#[verifier::opaque]
pub(super) open spec fn uses_valid(
    uses: Seq<UseRecord>,
    ranges: Seq<RangeRecord>,
    reported: Seq<u64>,
    leases: Seq<LeaseRecord>,
) -> bool {
    forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==> {
        &&& uses[u].range < ranges.len()
        &&& match uses[u].rank {
            Some(r) => r < reported.len() && uses[u].batch >= 1,
            None => uses[u].batch == 0,
        }
        &&& if ranges[uses[u].range as int].direct {
            match uses[u].lease {
                Some(l) => l < leases.len() && leases[l as int].range == uses[u].range
                    && leases[l as int].epoch == uses[u].epoch,
                None => false,
            }
        } else {
            uses[u].lease is None
        }
    }
}

/// Every point is the item at its position, and covers its own stream up to it.
#[verifier::opaque]
pub(super) open spec fn points_placed(points: Seq<PointView>, items: Seq<Seq<Item>>) -> bool {
    forall|p: int| #![trigger points[p]] 0 <= p < points.len() ==> {
        &&& points[p].0 < items.len()
        &&& points[p].1 < items[points[p].0 as int].len()
        &&& items[points[p].0 as int][points[p].1 as int] == Item::Record(p as usize)
        &&& points[p].2.len() == items.len()
        &&& points[p].2[points[p].0 as int] == points[p].1
    }
}

/// Every lease is of a direct range.
#[verifier::opaque]
pub(super) open spec fn leases_valid(leases: Seq<LeaseRecord>, ranges: Seq<RangeRecord>) -> bool {
    forall|l: int| #![trigger leases[l]] 0 <= l < leases.len() ==>
        leases[l].range < ranges.len() && ranges[leases[l].range as int].direct
}

/// A page is always mapped; a guard range is direct and stays unmapped.
#[verifier::opaque]
pub(super) open spec fn ranges_valid(ranges: Seq<RangeRecord>) -> bool {
    forall|x: int| #![trigger ranges[x]] 0 <= x < ranges.len() ==> {
        &&& (!ranges[x].direct ==> ranges[x].mapping == Mapping::Owned)
        &&& (ranges[x].guard ==> ranges[x].direct && ranges[x].mapping == Mapping::Free)
    }
}

/// No issued use touches a guard range or writes to a hardware read-only range.
#[verifier::opaque]
pub(super) open spec fn no_ro_writes(uses: Seq<UseRecord>, ranges: Seq<RangeRecord>) -> bool {
    forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==> {
        &&& !ranges[uses[u].range as int].guard
        &&& (ranges[uses[u].range as int].read_only ==> !uses[u].write)
    }
}

/// A point's cover of another stream is what its stream had waited for when it was recorded.
#[verifier::opaque]
pub(super) open spec fn covers_recorded(items: Seq<Seq<Item>>, points: Seq<PointView>) -> bool {
    forall|p: int, t: int| #![trigger points[p].2[t]]
        0 <= p < points.len() && 0 <= t < items.len() && t != points[p].0 ==>
            points[p].2[t] as int == horizon_at(items, points, points[p].0 as int, points[p].1 as int, t)
}

/// A stream's horizon is what it waited for so far.
#[verifier::opaque]
pub(super) open spec fn horizons(items: Seq<Seq<Item>>, points: Seq<PointView>, horizon: Seq<Seq<usize>>) -> bool {
    forall|s: int, t: int| #![trigger horizon[s][t]]
        0 <= s < items.len() && 0 <= t < items.len() ==>
            horizon[s][t] as int == horizon_at(items, points, s, items[s].len() as int, t)
}

/// The device passed a wait only after its point.
#[verifier::opaque]
pub(super) open spec fn waits_passed(items: Seq<Seq<Item>>, passed: Seq<usize>, points: Seq<PointView>) -> bool {
    forall|s: int, i: int| 0 <= s < items.len() && 0 <= i < passed[s] ==>
        match (#[trigger] items[s][i]) {
            Item::Wait(q) => point_passed(points, passed, q as int),
            _ => true,
        }
}

/// The device passed a point only after everything it covers.
#[verifier::opaque]
pub(super) open spec fn covers_passed(points: Seq<PointView>, passed: Seq<usize>) -> bool {
    forall|p: int, t: int| #![trigger points[p].2[t]]
        0 <= p < points.len() && 0 <= t < passed.len() && point_passed(points, passed, p) ==>
            points[p].2[t] <= passed[t]
}

/// `Truth`.
#[verifier::opaque]
pub(super) open spec fn truth(observed: Seq<usize>, passed: Seq<usize>) -> bool {
    forall|t: int| #![trigger observed[t]] 0 <= t < observed.len() ==> observed[t] <= passed[t]
}

/// Of two conflicting uses, the earlier passed, or the later's stream waited for it first.
#[verifier::opaque]
pub(super) open spec fn ordered(uses: Seq<UseRecord>, passed: Seq<usize>, items: Seq<Seq<Item>>, points: Seq<PointView>) -> bool {
    forall|a: int, b: int| #![trigger uses[a], uses[b]]
        0 <= a < b < uses.len() && conflict(uses, a, b) ==>
            use_passed(uses, passed, a) || (uses[a].pos as int) < horizon_at(
                items,
                points,
                uses[b].stream as int,
                uses[b].pos as int,
                uses[a].stream as int,
            )
}

/// `CompletionRule`.
#[verifier::opaque]
pub(super) open spec fn completion(uses: Seq<UseRecord>, reported: Seq<u64>, observed: Seq<usize>) -> bool {
    forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==> match uses[u].rank {
        Some(r) => uses[u].batch <= reported[r as int] ==> ended(uses, observed, u),
        None => true,
    }
}

/// `LeaseRule`.
#[verifier::opaque]
pub(super) open spec fn leased(
    uses: Seq<UseRecord>,
    ranges: Seq<RangeRecord>,
    leases: Seq<LeaseRecord>,
    observed: Seq<usize>,
) -> bool {
    &&& forall|u: int| #![trigger uses[u]]
        0 <= u < uses.len() && ranges[uses[u].range as int].direct && !ended(uses, observed, u) ==>
            leases[uses[u].lease.unwrap() as int].live
    &&& forall|l: int| #![trigger leases[l]] 0 <= l < leases.len() && leases[l].live ==>
        ranges[leases[l].range as int].mapping != Mapping::Free
            && ranges[leases[l].range as int].epoch == leases[l].epoch
}

/// Every read of a writable range names as its source an earlier write of its range under the
/// same mapping or placement, a write or a read of a read-only alias names none, and a range's
/// last write is a write of it under its current mapping or placement.
#[verifier::opaque]
pub(super) open spec fn sourced(uses: Seq<UseRecord>, ranges: Seq<RangeRecord>) -> bool {
    &&& forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==>
        if uses[u].write || ranges[uses[u].range as int].read_only {
            uses[u].source is None
        } else {
            match uses[u].source {
                Some(w) => w < u && uses[w as int].write && uses[w as int].fill
                    && uses[w as int].range == uses[u].range && uses[w as int].epoch == uses[u].epoch,
                None => false,
            }
        }
    &&& forall|x: int| #![trigger ranges[x]] 0 <= x < ranges.len() ==> match ranges[x].written {
        Some(w) => w < uses.len() && uses[w as int].write && uses[w as int].fill && uses[w as int].range == x
            && uses[w as int].epoch == ranges[x].epoch,
        None => true,
    }
}

/// A range's last remap counts no more uses than were issued, and a use of a direct range that has
/// not ended was issued after its range's last remap (`IssuedAfterRemap` of `DeviceInductive.tla`).
#[verifier::opaque]
pub(super) open spec fn issued_after_remap(uses: Seq<UseRecord>, ranges: Seq<RangeRecord>, observed: Seq<usize>) -> bool {
    &&& forall|x: int| #![trigger ranges[x]] 0 <= x < ranges.len() ==> ranges[x].remapped <= uses.len()
    &&& forall|u: int| #![trigger uses[u]]
        0 <= u < uses.len() && ranges[uses[u].range as int].direct && !ended(uses, observed, u) ==>
            u >= ranges[uses[u].range as int].remapped
}

/// Uses of one stream lie on it in the order they were issued.
#[verifier::opaque]
pub(super) open spec fn stream_ordered(uses: Seq<UseRecord>) -> bool {
    forall|a: int, b: int| #![trigger uses[a], uses[b]]
        0 <= a < b < uses.len() && uses[a].stream == uses[b].stream ==> uses[a].pos < uses[b].pos
}

/// Device-table sizes and stream ownership.
#[verifier::opaque]
pub(super) open spec fn tables_shape(
    items: Seq<Seq<Item>>,
    entry_streams: Seq<usize>,
    stream_has_entries: Seq<bool>,
    tbl: Seq<TableSlot>,
    dtbl: Seq<TableSlot>,
) -> bool {
    &&& tbl.len() == entry_streams.len()
    &&& dtbl.len() == entry_streams.len()
    &&& stream_has_entries.len() == items.len()
    &&& forall|e: int| 0 <= e < entry_streams.len() ==> #[trigger] entry_streams[e] < items.len()
    &&& forall|s: int| 0 <= s < items.len() ==>
        #[trigger] stream_has_entries[s] == (exists|e: int| 0 <= e < entry_streams.len() && entry_streams[e] == s)
}

/// Only a stream that owns at least one entry issues table-reading uses.
#[verifier::opaque]
pub(super) open spec fn uses_tables_valid(uses: Seq<UseRecord>, stream_has_entries: Seq<bool>) -> bool {
    forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() && uses[u].tables ==>
        stream_has_entries[uses[u].stream as int]
}

/// Every table write names an entry and either a unit or none.
#[verifier::opaque]
pub(super) open spec fn twrites_valid(
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    units: Seq<UnitRecord>,
) -> bool {
    forall|tw: int| #![trigger twrites[tw]] 0 <= tw < twrites.len() ==> {
        &&& twrites[tw].entry < entry_streams.len()
        &&& match twrites[tw].unit {
            Some(u) => u < units.len(),
            None => true,
        }
    }
}

/// `tbl[e]` is the result of every table write for `e` issued on its stream.
#[verifier::opaque]
pub(super) open spec fn tbl_current(
    items: Seq<Seq<Item>>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    tbl: Seq<TableSlot>,
) -> bool {
    forall|e: int| #![trigger tbl[e]] 0 <= e < entry_streams.len() ==>
        tbl[e] == tbl_at(items, twrites, entry_streams[e] as int, e, items[entry_streams[e] as int].len() as int)
}

/// `dtbl[e]` is the result of every table write for `e` that the device has passed on its stream.
#[verifier::opaque]
pub(super) open spec fn dtbl_passed(
    items: Seq<Seq<Item>>,
    passed: Seq<usize>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    dtbl: Seq<TableSlot>,
) -> bool {
    forall|e: int| #![trigger dtbl[e]] 0 <= e < entry_streams.len() ==>
        dtbl[e] == tbl_at(items, twrites, entry_streams[e] as int, e, passed[entry_streams[e] as int] as int)
}

/// Every host table entry naming a unit names a held unit at that mapping count.
#[verifier::opaque]
pub(super) open spec fn tbl_held(tbl: Seq<TableSlot>, units: Seq<UnitRecord>) -> bool {
    forall|e: int| #![trigger tbl[e]] 0 <= e < tbl.len() ==> match tbl[e].unit {
        Some(u) => u < units.len() && units[u as int].held && units[u as int].grown == tbl[e].grown,
        None => true,
    }
}

/// Every unended table-reading step sees held, unregrown units in every entry of its stream at its
/// position, and either the host entry still matches that slot or the unit was stamped past the
/// step when replaced.
#[verifier::opaque]
pub(super) open spec fn entries_safe(
    uses: Seq<UseRecord>,
    items: Seq<Seq<Item>>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    tbl: Seq<TableSlot>,
    units: Seq<UnitRecord>,
    observed: Seq<usize>,
) -> bool {
    forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
        0 <= a < uses.len()
            && uses[a].tables
            && !ended(uses, observed, a)
            && 0 <= e < entry_streams.len()
            && entry_streams[e] == uses[a].stream ==> {
            let slot = tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int);
            match slot.unit {
                Some(u) => u < units.len()
                    && units[u as int].held
                    && units[u as int].grown == slot.grown
                    && (tbl[e] == slot || a < units[u as int].stamp),
                None => true,
            }
        }
}

/// How many of the first `n` entries in `slots` name arena unit `u`.
pub(super) open spec fn count_unit(slots: Seq<TableSlot>, u: usize, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        count_unit(slots, u, n - 1) + if slots[n - 1].unit == Some(u) { 1int } else { 0int }
    }
}

/// Each stream's pending queue holds exactly its unpassed items `passed[s]..ghost_items[s].len()`,
/// with `items_len[s]` tracking `ghost_items[s].len()` and every queued table write carrying its
/// exact `TableWrite` payload.
#[verifier::opaque]
pub(super) open spec fn items_compacted(
    pending_items: Seq<FifoQueue<PendingItem>>,
    items_len: Seq<usize>,
    passed: Seq<usize>,
    twrites_len: usize,
    ghost_items: Seq<Seq<Item>>,
    ghost_twrites: Seq<TableWrite>,
) -> bool {
    let n = ghost_items.len();
    &&& pending_items.len() == n
    &&& items_len.len() == n
    &&& passed.len() == n
    &&& twrites_len as nat == ghost_twrites.len()
    &&& forall|s: int| 0 <= s < n ==> {
        &&& (#[trigger] pending_items[s]).wf()
        &&& items_len[s] as nat == ghost_items[s].len()
        &&& passed[s] <= items_len[s]
        &&& pending_items[s].view().len() == ghost_items[s].len() - passed[s]
        &&& forall|k: int| 0 <= k < pending_items[s].view().len() ==> {
            let pitem = #[trigger] pending_items[s].view()[k];
            &&& pitem.spec_item() == ghost_items[s][passed[s] as int + k]
            &&& match pitem {
                PendingItem::Table(tw, w) => tw < ghost_twrites.len() && ghost_twrites[tw as int] == w,
                _ => true,
            }
        }
    }
}

/// Every queued `PendingItem::Wait(p, ps, ppos)` carries point `p`'s stream and position.
#[verifier::opaque]
pub(super) open spec fn pending_waits_valid(
    pending_items: Seq<FifoQueue<PendingItem>>,
    ghost_points: Seq<PointView>,
) -> bool {
    forall|s: int, k: int|
        0 <= s < pending_items.len() && 0 <= k < pending_items[s].view().len() ==>
            match (#[trigger] pending_items[s].view()[k]) {
                PendingItem::Wait(p, ps, ppos) =>
                    p < ghost_points.len()
                        && ghost_points[p as int].0 == ps
                        && ghost_points[p as int].1 == ppos,
                _ => true,
            }
}

/// `live_uses` contains every unended use (paired with its use number), every stored entry matches
/// `ghost_uses`, and `uses_len == ghost_uses.len()`.
#[verifier::opaque]
pub(super) open spec fn uses_compacted(
    live_uses: Seq<(usize, UseRecord)>,
    uses_len: usize,
    ghost_uses: Seq<UseRecord>,
    observed: Seq<usize>,
) -> bool {
    &&& uses_len as nat == ghost_uses.len()
    &&& forall|i: int| #![trigger live_uses[i]] 0 <= i < live_uses.len() ==> {
        &&& (live_uses[i].0 as int) < ghost_uses.len()
        &&& live_uses[i].1 == ghost_uses[live_uses[i].0 as int]
    }
    &&& forall|a: int| #![trigger ghost_uses[a]]
        0 <= a < ghost_uses.len() && !ended(ghost_uses, observed, a) ==>
            exists|i: int| 0 <= i < live_uses.len() && (#[trigger] live_uses[i]).0 == a
}

/// Per-range live-use index: every inline or overflow entry matches `ghost_uses` and belongs to
/// its range, every unended use appears in its range's inline slot or overflow bucket, and every
/// `active_ranges` index is in range.
#[verifier::opaque]
pub(super) open spec fn range_uses_compacted(
    range_first: Seq<Option<(usize, UseRecord)>>,
    range_extra: Seq<Vec<(usize, UseRecord)>>,
    active_ranges: Seq<usize>,
    ghost_uses: Seq<UseRecord>,
    observed: Seq<usize>,
    ranges_len: nat,
) -> bool {
    &&& range_first.len() == ranges_len
    &&& range_extra.len() == ranges_len
    &&& forall|x: int| 0 <= x < range_first.len() ==> match #[trigger] range_first[x] {
        Some(entry) => (entry.0 as int) < ghost_uses.len()
            && entry.1 == ghost_uses[entry.0 as int]
            && entry.1.range == x,
        None => true,
    }
    &&& forall|x: int, k: int| 0 <= x < range_extra.len() && 0 <= k < (#[trigger] range_extra[x])@.len() ==> {
        let entry = #[trigger] range_extra[x]@[k];
        &&& (entry.0 as int) < ghost_uses.len()
        &&& entry.1 == ghost_uses[entry.0 as int]
        &&& entry.1.range == x
    }
    &&& forall|a: int| #![trigger ghost_uses[a]]
        0 <= a < ghost_uses.len() && !ended(ghost_uses, observed, a) ==> {
            let x = ghost_uses[a].range as int;
            &&& 0 <= x < range_first.len()
            &&& (match range_first[x] {
                    Some(entry) => entry.0 == a,
                    None => false,
                }
                || exists|k: int| 0 <= k < range_extra[x]@.len() && (#[trigger] range_extra[x]@[k]).0 == a)
        }
    &&& forall|j: int| 0 <= j < active_ranges.len() ==> (#[trigger] active_ranges[j] as int) < range_first.len()
}

/// `live_points` holds every unforgotten point in `0..points_len`, matching `ghost_points`, and
/// every forgotten id is strictly below `points_len`.
#[verifier::opaque]
pub(super) open spec fn points_compacted(
    live_points: DenseMap<usize, PointRecord>,
    points_len: usize,
    ghost_points: Seq<PointView>,
    ghost_forgotten: Set<usize>,
) -> bool {
    &&& live_points.wf()
    &&& points_len as nat == ghost_points.len()
    &&& forall|p: usize| #[trigger] ghost_forgotten.contains(p) ==> (p as int) < ghost_points.len()
    &&& forall|p: usize| #[trigger] live_points.dom_spec().contains(p) <==>
        ((p as int) < ghost_points.len() && !ghost_forgotten.contains(p))
    &&& forall|p: usize| #[trigger] live_points.dom_spec().contains(p) ==> {
        let rec = live_points.map_view()[p];
        ghost_points[p as int] == (rec.stream, rec.pos, rec.cover@)
    }
}

/// `live_leases` holds every live lease in `0..leases_len`, matching `ghost_leases`.
#[verifier::opaque]
pub(super) open spec fn leases_compacted(
    live_leases: DenseMap<usize, LeaseRecord>,
    leases_len: usize,
    ghost_leases: Seq<LeaseRecord>,
) -> bool {
    &&& live_leases.wf()
    &&& leases_len as nat == ghost_leases.len()
    &&& forall|l: usize| #[trigger] live_leases.dom_spec().contains(l) <==>
        ((l as int) < ghost_leases.len() && ghost_leases[l as int].live)
    &&& forall|l: usize| #[trigger] live_leases.dom_spec().contains(l) ==>
        live_leases.map_view()[l] == ghost_leases[l as int]
}

/// Per-unit entry reference counts match `tbl` and `dtbl`.
#[verifier::opaque]
pub(super) open spec fn table_refs_valid(
    tbl: Seq<TableSlot>,
    dtbl: Seq<TableSlot>,
    tbl_refs: Seq<usize>,
    dtbl_refs: Seq<usize>,
    units: nat,
) -> bool {
    &&& tbl_refs.len() == units
    &&& dtbl_refs.len() == units
    &&& forall|u: int| 0 <= u < units ==>
        #[trigger] tbl_refs[u] as int == count_unit(tbl, u as usize, tbl.len() as int)
    &&& forall|u: int| 0 <= u < units ==>
        #[trigger] dtbl_refs[u] as int == count_unit(dtbl, u as usize, dtbl.len() as int)
}

} // verus!
