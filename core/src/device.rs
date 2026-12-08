//! `DeviceModel`: the device interface between the core and its backends, as a machine.
//!
//! A backend's device work is a sequence of *uses* of named ranges on streams. A stream runs its
//! items (uses, *points* recorded on it, waits on another stream's point) in the order they were
//! issued; the device passes them one by one ([`DeviceInput::Pass`]) and never passes a wait
//! whose point it has not passed. The host knows that a use ended only by *observing* a point
//! that covers it ([`DeviceInput::Observe`]): one recorded after it on its stream, or after a
//! wait of that stream that covers it.
//!
//! The machine takes the interface's operations as inputs and refuses each one whose rule does
//! not hold, leaving its state as it was and stating the rule ([`Rule`]) as its output:
//!
//! - completion: a rank reports batches ended ([`DeviceInput::Report`]) only when every use of
//!   them on that rank was observed;
//! - order: a use of a range that a use on another stream touches, one of the two writing, is
//!   issued only once that use ended, is covered by a wait of the issuing stream, or belongs to a
//!   batch its rank reported ended (the buffer pool's stamps);
//! - lease: a use of a directly addressed range holds a live lease of the range's mapping, a
//!   lease returns only once every use that held it ended, and an owner unmaps a range only
//!   while no lease of it is live;
//! - address: a range is mapped again only once it was unmapped;
//! - truth: nothing but an observed point makes a use ended;
//! - contents: a use reads a range only once a write that fills it was issued since it was mapped
//!   or placed;
//! - tables: a device-table entry names only a held arena unit; a step reads the entries written on
//!   its stream when it runs; a unit is given back only once no entry names it and every
//!   table-reading step issued while one did ended; a unit is grown again only while no entry names
//!   it.
//!
//! Index-addressed ranges (pages reached through device tables) take no lease: the stamps of the
//! buffer pool protect them, which the order and tables rules state.
//!
//! The machine is `Device.tla` (`tools/verification/device/`), one `spec fn` per action, and
//! Verus proves in place that every input keeps the inductive invariant ([`Machine::inv`]),
//! which implies what the device then does: no use the device has not passed names an unmapped
//! or remapped range, every use of a reported batch was passed, of two conflicting uses on two
//! streams the later passes only after the earlier, every passed read reads a passed filling
//! write, and no passed table-reading step sees an entry naming an unheld or regrown unit
//! ([`lemma_inv_implies_device`]).
//!
//! Backends can drive this machine both offline (replaying recorded device traces) and online
//! via `backends/platform/src/{ledger,trace}.rs` (`Mode::Report` / `Mode::Enforce`), refusing the
//! first operation whose rule does not hold.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::machine::Machine;

verus! {

/// An item of a stream, by the number of what it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    /// A use, by its number.
    Use(usize),
    /// A point recorded on the stream, by its number.
    Record(usize),
    /// A wait on another stream's point, by the point's number.
    Wait(usize),
    /// A device-table write, by its number.
    Table(usize),
}

/// The state of a mapping of a directly addressed range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mapping {
    /// Not mapped: its address may be mapped again.
    Free,
    /// Mapped and held by its owner, who may lend leases of it.
    Owned,
    /// Given up by its owner and still mapped: it is unmapped once no lease of it is live.
    Retiring,
}

/// One use: an operation on one range on one stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UseRecord {
    pub stream: usize,
    /// The rank whose batch the use belongs to; `None` for work no batch numbers.
    pub rank: Option<usize>,
    /// The batch's number (0 for work no batch numbers).
    pub batch: u64,
    pub range: usize,
    pub write: bool,
    /// Whether the use writes every byte of the range (a clear, a whole-page copy); a partial
    /// write, such as a token's slots of a page, fills nothing.
    pub fill: bool,
    /// Whether the use is a page move's copy.
    pub moved: bool,
    /// The lease the use holds, for a directly addressed range.
    pub lease: Option<usize>,
    /// The mapping of the range the use was issued under.
    pub epoch: u64,
    /// The use's position on its stream.
    pub pos: usize,
    /// For a read, the write of the range since its mapping or placement that it reads after;
    /// `None` for a write.
    pub source: Option<usize>,
    /// Whether this use reads the device-table entries owned by its stream (true only when the
    /// stream owns at least one entry).
    pub tables: bool,
}

/// What a device-table entry holds: the arena unit it names and that unit's mapping number, or
/// `None` when cleared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableSlot {
    pub unit: Option<usize>,
    pub grown: u64,
}

/// One device-table write issued on an entry's stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableWrite {
    pub entry: usize,
    pub unit: Option<usize>,
    pub grown: u64,
}

/// One arena unit that the buffer pool gives back and grows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitRecord {
    /// Whether the unit is mapped for the pool.
    pub held: bool,
    /// The number of the unit's current or last mapping.
    pub grown: u64,
    /// The count of uses issued when an entry last stopped naming this unit; every table-reading
    /// use numbered below it may have read an entry naming this unit.
    pub stamp: usize,
}

/// One point: a record of a fresh event at position `pos` of `stream`. It covers every item of
/// its stream before it, and on each other stream `t` every position below `cover[t]`, which its
/// stream waited for before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointRecord {
    pub stream: usize,
    pub pos: usize,
    pub cover: Vec<usize>,
}

/// One lease of a directly addressed range's mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaseRecord {
    pub range: usize,
    pub epoch: u64,
    pub live: bool,
}

/// One named range: directly addressed (leased) or index-addressed (a page).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeRecord {
    pub direct: bool,
    /// Hardware read-only alias (`ImmutableArena` `ro` / `TableRing` `table_ro`): writes refused.
    pub read_only: bool,
    /// Unmapped `GuardPage` VA boundary: mapping and access permanently refused.
    pub guard: bool,
    /// `TableRing` slot range (`direct == true`): writes require exclusive ownership (no other
    /// live read lease on this slot).
    pub table_slot: bool,
    pub mapping: Mapping,
    /// The number of the range's current or last mapping or placement.
    pub epoch: u64,
    /// The last write of the range since that mapping or placement, if any.
    pub written: Option<usize>,
    /// The number of uses issued when the range's backing was last replaced in place (0 for
    /// never): every use numbered below it ended before that remap.
    pub remapped: usize,
}

/// The rule an input broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// It names a stream, rank, range, point or lease the machine does not have.
    Unknown,
    /// A use's batch: a use of no rank has batch 0, a rank's use a batch above the last the rank
    /// reported ended.
    Batch,
    /// A use of a directly addressed range without a live lease of it, or a page with one.
    Lease,
    /// A use unordered against a conflicting use on another stream.
    Order,
    /// A report of batches with a use not observed ended.
    Completion,
    /// A lease returned before every use that held it ended.
    Return,
    /// A grant, release or remap of a range its owner does not hold mapped, or of a page.
    Owner,
    /// An unmap of a range not given up, or with a live lease.
    Leased,
    /// A mapping of a range that is mapped.
    Address,
    /// A wait on a point of the waiting stream.
    Wait,
    /// A pass with nothing to pass, or of a wait whose point was not passed; an observation of a
    /// point not passed.
    Passed,
    /// A pass or a loss of a stream that was lost.
    Lost,
    /// A number past what the machine counts.
    Capacity,
    /// A read of a range no write was issued for since it was mapped or placed.
    Unwritten,
    /// A placement of a range that is no page.
    Page,
    /// A read that states it fills its range.
    Access,
    /// A table write naming an unheld unit, a give-back of an unheld unit, or a grow of a held
    /// unit.
    Unit,
    /// A give-back or a grow of a unit while a device-table entry still names it.
    Table,
    /// A give-back of a unit before every table-reading step issued while an entry named it ended.
    Stamp,
    /// A remap of a range with a use not observed ended.
    Unended,
    /// A write issued to a hardware read-only alias (`NoWriteToReadOnlyAlias`).
    ReadOnly,
    /// A map or access targeting a permanently unmapped `GuardPage` (`GuardPageIsolation`).
    Guard,
    /// A write to a `TableRing` slot while another read lease still holds it
    /// (`NoTableOverwriteWhileLeased`).
    TableLease,
}

/// An operation of the interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceInput {
    /// A use of `range` on `stream`, for `batch` of `rank`, holding `lease`; `fill` for a write
    /// of every byte of the range; `tables` when the step reads the device tables of `stream`.
    Issue {
        stream: usize,
        rank: Option<usize>,
        batch: u64,
        range: usize,
        write: bool,
        fill: bool,
        moved: bool,
        lease: Option<usize>,
        tables: bool,
    },
    /// A fresh point on `stream`; its number is the count of points before it.
    Record { stream: usize },
    /// `stream` waits `point`.
    Wait { stream: usize, point: usize },
    /// The device passes the next item of `stream`.
    Pass { stream: usize },
    /// The device of `stream` met a sticky error.
    Lose { stream: usize },
    /// The host saw the device pass `point`.
    Observe { point: usize },
    /// `rank` states every batch up to `batch` ended.
    Report { rank: usize, batch: u64 },
    /// The owner of `range` lends a lease of its mapping; its number is the count of leases
    /// before it.
    Grant { range: usize },
    /// `lease` comes back.
    Return { lease: usize },
    /// The owner maps `range`.
    Map { range: usize },
    /// The owner gives `range` up.
    Release { range: usize },
    /// `range` is unmapped.
    Unmap { range: usize },
    /// Page `range` is given to a new holder: its bytes are unwritten for it.
    Place { range: usize },
    /// The owner replaces the backing of directly addressed `range` in place, at unchanged
    /// addresses and with its contents carried over (a suspend or restore, a weight rebind); its
    /// leases stay live.
    Remap { range: usize },
    /// The host writes device-table entry `entry` on its stream to name `unit` (`None` clears).
    SetEntry { entry: usize, unit: Option<usize> },
    /// The buffer pool gives arena unit `unit` back (unmaps it).
    GiveBack { unit: usize },
    /// The buffer pool maps arena unit `unit` again for a new holder.
    Grow { unit: usize },
}

/// What the machine states: an input it refused, with the rule it broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceOutput {
    Refused { rule: Rule },
}

/// An unpassed item queued on a stream, carrying the payloads `Pass` needs so passed items,
/// historical table writes, and forgotten points need not stay in executable memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingItem {
    Use(usize),
    Record(usize),
    /// `(point_id, point_stream, point_pos)`.
    Wait(usize, usize, usize),
    /// `(twrite_id, table_write)`.
    Table(usize, TableWrite),
}

impl PendingItem {
    spec fn spec_item(self) -> Item {
        match self {
            PendingItem::Use(u) => Item::Use(u),
            PendingItem::Record(p) => Item::Record(p),
            PendingItem::Wait(p, _, _) => Item::Wait(p),
            PendingItem::Table(tw, _) => Item::Table(tw),
        }
    }

    fn item(self) -> (res: Item)
        ensures
            res == self.spec_item(),
    {
        match self {
            PendingItem::Use(u) => Item::Use(u),
            PendingItem::Record(p) => Item::Record(p),
            PendingItem::Wait(p, _, _) => Item::Wait(p),
            PendingItem::Table(tw, _) => Item::Table(tw),
        }
    }
}

/// The device interface as a machine (module documentation).
///
/// Executable state retains only live data (unpassed stream items, unended uses, unforgotten
/// points, live leases, and per-unit entry reference counts); the full `Device.tla` history stays
/// as ghost state, and Verus proves that every check over live data equals the spec check over
/// all history.
#[derive(Clone)]
pub struct DeviceModel {
    /// Per stream, its unpassed items (`passed[s]..items_len[s]`).
    pending_items: Vec<FifoQueue<PendingItem>>,
    /// Per stream, total items issued (`spec_items()[s].len()`).
    items_len: Vec<usize>,
    /// Per stream, how many of its items the device passed.
    passed: Vec<usize>,
    /// Per stream, whether its device met a sticky error.
    lost: Vec<bool>,
    /// Per stream `s`, per stream `t`: the positions of `t` below it are ordered before the next
    /// item of `s` by the waits of `s`.
    horizon: Vec<Vec<usize>>,
    /// Per stream: the positions below it ended, as the host knows.
    observed: Vec<usize>,
    /// Unended uses (compacted on `Observe`), each paired with its use number.
    live_uses: Vec<(usize, UseRecord)>,
    /// Per range, first unended use touching that range (inline, zero heap allocation for the
    /// common single-use case; cleared on `Observe` via `active_ranges`).
    range_first: Vec<Option<(usize, UseRecord)>>,
    /// Per range, overflow unended uses when two or more live uses touch the same range
    /// simultaneously (empty `Vec::new()` with zero allocation otherwise).
    range_extra: Vec<Vec<(usize, UseRecord)>>,
    /// Ranges whose `range_first` or `range_extra` may be non-empty, swept and emptied on `Observe`.
    active_ranges: Vec<usize>,
    /// Total uses issued (`spec_uses().len()`).
    uses_len: usize,
    /// Unforgotten points (`PointRecord` dropped by `forget_point`).
    live_points: DenseMap<usize, PointRecord>,
    /// Total points recorded (`spec_points().len()`).
    points_len: usize,
    /// Per rank: the last batch it reported ended.
    reported: Vec<u64>,
    /// Live leases (returned leases dropped on `Return`).
    live_leases: DenseMap<usize, LeaseRecord>,
    /// Total leases granted (`spec_leases().len()`).
    leases_len: usize,
    ranges: Vec<RangeRecord>,
    /// Per device-table entry, the stream its writes and the steps reading it run on.
    entry_streams: Vec<usize>,
    /// Per stream, whether at least one device-table entry belongs to it.
    stream_has_entries: Vec<bool>,
    /// Per arena unit: whether it is held, its mapping number, and its last unreferenced stamp.
    units: Vec<UnitRecord>,
    /// Per entry: the unit and mapping number the host last wrote.
    tbl: Vec<TableSlot>,
    /// Per entry: what the entry holds on the device as passed table writes applied.
    dtbl: Vec<TableSlot>,
    /// Per arena unit: number of host table entries currently naming it.
    tbl_refs: Vec<usize>,
    /// Per arena unit: number of device table entries currently naming it.
    dtbl_refs: Vec<usize>,
    /// Total device-table writes issued (`spec_twrites().len()`).
    twrites_len: usize,
    /// Whether the device passed a step over an entry naming an unheld or regrown unit.
    fault: bool,
    outputs: FifoQueue<DeviceOutput>,
    /// Full historical views, kept as ghost state for `Device.tla` specifications and proofs.
    ghost_items: Ghost<Seq<Seq<Item>>>,
    ghost_uses: Ghost<Seq<UseRecord>>,
    ghost_points: Ghost<Seq<PointView>>,
    ghost_forgotten: Ghost<Set<usize>>,
    ghost_leases: Ghost<Seq<LeaseRecord>>,
    ghost_twrites: Ghost<Seq<TableWrite>>,
}

/// The larger of two positions.
pub open spec fn spec_max(a: int, b: int) -> int {
    if a >= b { a } else { b }
}

fn vec_replace<T>(v: &mut Vec<T>, idx: usize, val: T) -> (old_val: T)
    requires
        idx < old(v)@.len(),
    ensures
        old_val == old(v)@[idx as int],
        final(v)@ =~= old(v)@.update(idx as int, val),
{
    let mut slot = val;
    v.set_and_swap(idx, &mut slot);
    slot
}

impl DeviceModel {
    // ------------------------------------------------------------------------------------------
    // Views: the variables of `Device.tla`.
    // ------------------------------------------------------------------------------------------

    /// `items`: per stream, its items.
    pub closed spec fn spec_items(&self) -> Seq<Seq<Item>> {
        self.ghost_items@
    }

    /// `passed`.
    pub closed spec fn spec_passed(&self) -> Seq<usize> {
        self.passed@
    }

    /// `lost`.
    pub closed spec fn spec_lost(&self) -> Seq<bool> {
        self.lost@
    }

    /// `horizon`.
    pub closed spec fn spec_horizon(&self) -> Seq<Seq<usize>> {
        self.horizon@.map_values(|v: Vec<usize>| v@)
    }

    /// `observed`.
    pub closed spec fn spec_observed(&self) -> Seq<usize> {
        self.observed@
    }

    /// `uses`.
    pub closed spec fn spec_uses(&self) -> Seq<UseRecord> {
        self.ghost_uses@
    }

    /// `points`: each one's stream, position and cover.
    pub closed spec fn spec_points(&self) -> Seq<(usize, usize, Seq<usize>)> {
        self.ghost_points@
    }

    /// Points dropped from live executable state via [`DeviceModel::forget_point`].
    pub closed spec fn spec_forgotten(&self) -> Set<usize> {
        self.ghost_forgotten@
    }

    /// `reported`.
    pub closed spec fn spec_reported(&self) -> Seq<u64> {
        self.reported@
    }

    /// `leases`.
    pub closed spec fn spec_leases(&self) -> Seq<LeaseRecord> {
        self.ghost_leases@
    }

    /// `mapping` and `epoch`, with whether each range is directly addressed.
    pub closed spec fn spec_ranges(&self) -> Seq<RangeRecord> {
        self.ranges@
    }

    /// Per entry, its owning stream.
    pub closed spec fn spec_entry_streams(&self) -> Seq<usize> {
        self.entry_streams@
    }

    /// Per stream, whether any entry belongs to it.
    pub closed spec fn spec_stream_has_entries(&self) -> Seq<bool> {
        self.stream_has_entries@
    }

    /// `held`, `grown` and `stamp` per arena unit.
    pub closed spec fn spec_units(&self) -> Seq<UnitRecord> {
        self.units@
    }

    /// `tbl`: each entry as the host last wrote it.
    pub closed spec fn spec_tbl(&self) -> Seq<TableSlot> {
        self.tbl@
    }

    /// `dtbl`: each entry as the device holds it.
    pub closed spec fn spec_dtbl(&self) -> Seq<TableSlot> {
        self.dtbl@
    }

    /// `twrites`: every device-table write issued.
    pub closed spec fn spec_twrites(&self) -> Seq<TableWrite> {
        self.ghost_twrites@
    }

    /// `fault`: whether the device passed a step over a stale table entry.
    pub closed spec fn spec_fault(&self) -> bool {
        self.fault
    }

    /// The refusals not yet taken.
    pub closed spec fn spec_outputs(&self) -> Seq<DeviceOutput> {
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
        } else if w && self.spec_ranges()[x as int].table_slot && (exists|other_l: int|
            0 <= other_l < self.spec_leases().len()
                && Some(other_l as usize) != l
                && self.spec_leases()[other_l].range == x
                && self.spec_leases()[other_l].live) {
            Some(Rule::TableLease)
        } else if !w && self.spec_ranges()[x as int].written is None {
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
                    source: if w { None } else { pre.spec_ranges()[x as int].written },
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
                    table_slot: pre.spec_ranges()[x as int].table_slot,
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
                table_slot: false,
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
            0 <= u < self.spec_uses().len() && !self.spec_uses()[u].write && self.spec_use_passed(u) ==>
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

    /// `NoTableOverwriteWhileLeased`: whenever a write is issued to a `table_slot` range, every
    /// earlier use on that slot under any other lease has already passed on the device.
    pub open spec fn spec_no_table_overwrite_while_leased(&self) -> bool {
        forall|r: int, u: int| #![trigger self.spec_uses()[r], self.spec_uses()[u]]
            0 <= r < u < self.spec_uses().len()
                && self.spec_ranges()[self.spec_uses()[u].range as int].table_slot
                && self.spec_uses()[u].range == self.spec_uses()[r].range
                && self.spec_uses()[u].write
                && self.spec_uses()[r].lease != self.spec_uses()[u].lease ==>
                self.spec_use_passed(r)
    }

    /// The `Device.tla` inductive invariant over the machine's logical history views.
    pub closed spec fn spec_model_inv(&self) -> bool {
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
        &&& table_overwrite_after_leased(uses, ranges, passed)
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
    pub closed spec fn spec_rep_inv(&self) -> bool {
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
    pub closed spec fn spec_inv(&self) -> bool {
        self.spec_model_inv() && self.spec_rep_inv()
    }
}

// ----------------------------------------------------------------------------------------------
// Predicates over the variables, each a function of the variables it reads, so a step that
// leaves those variables keeps it.
// ----------------------------------------------------------------------------------------------

/// A point's stream, position and cover.
pub type PointView = (usize, usize, Seq<usize>);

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
spec fn shape(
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
spec fn bounded(items: Seq<Seq<Item>>, uses: nat, points: nat, leases: nat, twrites: nat) -> bool {
    &&& forall|s: int| 0 <= s < items.len() ==> (#[trigger] items[s]).len() < usize::MAX
    &&& uses < usize::MAX
    &&& points < usize::MAX
    &&& leases < usize::MAX
    &&& twrites < usize::MAX
}

/// Every item names the use, point or table write at its position, or a point of another stream it waits.
#[verifier::opaque]
spec fn items_named(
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
spec fn uses_placed(uses: Seq<UseRecord>, items: Seq<Seq<Item>>) -> bool {
    forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==> {
        &&& uses[u].stream < items.len()
        &&& uses[u].pos < items[uses[u].stream as int].len()
        &&& items[uses[u].stream as int][uses[u].pos as int] == Item::Use(u as usize)
    }
}

/// Every use names a range, a batch of a rank or none, and for a direct range a lease of it under
/// the use's mapping.
#[verifier::opaque]
spec fn uses_valid(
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
spec fn points_placed(points: Seq<PointView>, items: Seq<Seq<Item>>) -> bool {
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
spec fn leases_valid(leases: Seq<LeaseRecord>, ranges: Seq<RangeRecord>) -> bool {
    forall|l: int| #![trigger leases[l]] 0 <= l < leases.len() ==>
        leases[l].range < ranges.len() && ranges[leases[l].range as int].direct
}

/// A page is always mapped; a guard range is direct and stays unmapped; a table slot is direct.
#[verifier::opaque]
spec fn ranges_valid(ranges: Seq<RangeRecord>) -> bool {
    forall|x: int| #![trigger ranges[x]] 0 <= x < ranges.len() ==> {
        &&& (!ranges[x].direct ==> ranges[x].mapping == Mapping::Owned)
        &&& (ranges[x].guard ==> ranges[x].direct && ranges[x].mapping == Mapping::Free)
        &&& (ranges[x].table_slot ==> ranges[x].direct)
    }
}

/// No issued use touches a guard range or writes to a hardware read-only range.
#[verifier::opaque]
spec fn no_ro_writes(uses: Seq<UseRecord>, ranges: Seq<RangeRecord>) -> bool {
    forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==> {
        &&& !ranges[uses[u].range as int].guard
        &&& (ranges[uses[u].range as int].read_only ==> !uses[u].write)
    }
}

/// Every write to a `table_slot` range is issued only after every earlier use on that slot under
/// any other lease has already passed on the device.
#[verifier::opaque]
spec fn table_overwrite_after_leased(
    uses: Seq<UseRecord>,
    ranges: Seq<RangeRecord>,
    passed: Seq<usize>,
) -> bool {
    forall|r: int, u: int| #![trigger uses[r], uses[u]]
        0 <= r < u < uses.len()
            && ranges[uses[u].range as int].table_slot
            && uses[u].range == uses[r].range
            && uses[u].write
            && uses[r].lease != uses[u].lease ==>
            use_passed(uses, passed, r)
}

/// A point's cover of another stream is what its stream had waited for when it was recorded.
#[verifier::opaque]
spec fn covers_recorded(items: Seq<Seq<Item>>, points: Seq<PointView>) -> bool {
    forall|p: int, t: int| #![trigger points[p].2[t]]
        0 <= p < points.len() && 0 <= t < items.len() && t != points[p].0 ==>
            points[p].2[t] as int == horizon_at(items, points, points[p].0 as int, points[p].1 as int, t)
}

/// A stream's horizon is what it waited for so far.
#[verifier::opaque]
spec fn horizons(items: Seq<Seq<Item>>, points: Seq<PointView>, horizon: Seq<Seq<usize>>) -> bool {
    forall|s: int, t: int| #![trigger horizon[s][t]]
        0 <= s < items.len() && 0 <= t < items.len() ==>
            horizon[s][t] as int == horizon_at(items, points, s, items[s].len() as int, t)
}

/// The device passed a wait only after its point.
#[verifier::opaque]
spec fn waits_passed(items: Seq<Seq<Item>>, passed: Seq<usize>, points: Seq<PointView>) -> bool {
    forall|s: int, i: int| 0 <= s < items.len() && 0 <= i < passed[s] ==>
        match (#[trigger] items[s][i]) {
            Item::Wait(q) => point_passed(points, passed, q as int),
            _ => true,
        }
}

/// The device passed a point only after everything it covers.
#[verifier::opaque]
spec fn covers_passed(points: Seq<PointView>, passed: Seq<usize>) -> bool {
    forall|p: int, t: int| #![trigger points[p].2[t]]
        0 <= p < points.len() && 0 <= t < passed.len() && point_passed(points, passed, p) ==>
            points[p].2[t] <= passed[t]
}

/// `Truth`.
#[verifier::opaque]
spec fn truth(observed: Seq<usize>, passed: Seq<usize>) -> bool {
    forall|t: int| #![trigger observed[t]] 0 <= t < observed.len() ==> observed[t] <= passed[t]
}

/// Of two conflicting uses, the earlier passed, or the later's stream waited for it first.
#[verifier::opaque]
spec fn ordered(uses: Seq<UseRecord>, passed: Seq<usize>, items: Seq<Seq<Item>>, points: Seq<PointView>) -> bool {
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
spec fn completion(uses: Seq<UseRecord>, reported: Seq<u64>, observed: Seq<usize>) -> bool {
    forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==> match uses[u].rank {
        Some(r) => uses[u].batch <= reported[r as int] ==> ended(uses, observed, u),
        None => true,
    }
}

/// `LeaseRule`.
#[verifier::opaque]
spec fn leased(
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

/// Every read names as its source an earlier write of its range under the same mapping or
/// placement, a write names none, and a range's last write is a write of it under its current
/// mapping or placement.
#[verifier::opaque]
spec fn sourced(uses: Seq<UseRecord>, ranges: Seq<RangeRecord>) -> bool {
    &&& forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() ==> if uses[u].write {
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
spec fn issued_after_remap(uses: Seq<UseRecord>, ranges: Seq<RangeRecord>, observed: Seq<usize>) -> bool {
    &&& forall|x: int| #![trigger ranges[x]] 0 <= x < ranges.len() ==> ranges[x].remapped <= uses.len()
    &&& forall|u: int| #![trigger uses[u]]
        0 <= u < uses.len() && ranges[uses[u].range as int].direct && !ended(uses, observed, u) ==>
            u >= ranges[uses[u].range as int].remapped
}

/// Uses of one stream lie on it in the order they were issued.
#[verifier::opaque]
spec fn stream_ordered(uses: Seq<UseRecord>) -> bool {
    forall|a: int, b: int| #![trigger uses[a], uses[b]]
        0 <= a < b < uses.len() && uses[a].stream == uses[b].stream ==> uses[a].pos < uses[b].pos
}

/// Device-table sizes and stream ownership.
#[verifier::opaque]
spec fn tables_shape(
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
spec fn uses_tables_valid(uses: Seq<UseRecord>, stream_has_entries: Seq<bool>) -> bool {
    forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() && uses[u].tables ==>
        stream_has_entries[uses[u].stream as int]
}

/// Every table write names an entry and either a unit or none.
#[verifier::opaque]
spec fn twrites_valid(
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
spec fn tbl_current(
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
spec fn dtbl_passed(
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
spec fn tbl_held(tbl: Seq<TableSlot>, units: Seq<UnitRecord>) -> bool {
    forall|e: int| #![trigger tbl[e]] 0 <= e < tbl.len() ==> match tbl[e].unit {
        Some(u) => u < units.len() && units[u as int].held && units[u as int].grown == tbl[e].grown,
        None => true,
    }
}

/// Every unended table-reading step sees held, unregrown units in every entry of its stream at its
/// position, and either the host entry still matches that slot or the unit was stamped past the
/// step when replaced.
#[verifier::opaque]
spec fn entries_safe(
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
spec fn count_unit(slots: Seq<TableSlot>, u: usize, n: int) -> int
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
spec fn items_compacted(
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
spec fn pending_waits_valid(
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
spec fn uses_compacted(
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
spec fn range_uses_compacted(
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

proof fn lemma_range_uses_push(
    old_first: Seq<Option<(usize, UseRecord)>>,
    old_extra: Seq<Vec<(usize, UseRecord)>>,
    old_active: Seq<usize>,
    old_uses: Seq<UseRecord>,
    new_first: Seq<Option<(usize, UseRecord)>>,
    new_extra: Seq<Vec<(usize, UseRecord)>>,
    new_active: Seq<usize>,
    observed: Seq<usize>,
    ranges_len: nat,
    x: usize,
    number: usize,
    use_: UseRecord,
)
    requires
        range_uses_compacted(old_first, old_extra, old_active, old_uses, observed, ranges_len),
        (x as int) < ranges_len,
        number as nat == old_uses.len(),
        use_.range == x,
        new_first.len() == ranges_len,
        new_extra.len() == ranges_len,
        forall|j: int| 0 <= j < new_active.len() ==> (#[trigger] new_active[j] as int) < ranges_len,
        if old_first[x as int] is None {
            new_first == old_first.update(x as int, Some((number, use_))) && new_extra == old_extra
        } else {
            new_first == old_first
                && new_extra[x as int]@ == old_extra[x as int]@.push((number, use_))
                && forall|rx: int| 0 <= rx < ranges_len && rx != x as int ==> new_extra[rx] == old_extra[rx]
        },
    ensures
        range_uses_compacted(new_first, new_extra, new_active, old_uses.push(use_), observed, ranges_len),
{
    reveal(range_uses_compacted);
    let new_uses = old_uses.push(use_);
    assert forall|rx: int| 0 <= rx < new_first.len() implies match #[trigger] new_first[rx] {
        Some(entry) => (entry.0 as int) < new_uses.len()
            && entry.1 == new_uses[entry.0 as int]
            && entry.1.range == rx,
        None => true,
    } by {
        if !(old_first[x as int] is None && rx == x as int) {
            assert(new_first[rx] == old_first[rx]);
        }
    };
    assert forall|rx: int, k: int|
        0 <= rx < new_extra.len() && 0 <= k < (#[trigger] new_extra[rx])@.len() implies {
            let entry = #[trigger] new_extra[rx]@[k];
            &&& (entry.0 as int) < new_uses.len()
            &&& entry.1 == new_uses[entry.0 as int]
            &&& entry.1.range == rx
        } by {
        if old_first[x as int] is Some && rx == x as int && k == old_extra[x as int]@.len() {
            assert(new_extra[rx]@[k] == (number, use_));
        } else {
            assert(new_extra[rx]@[k] == old_extra[rx]@[k]);
        }
    };
    assert forall|a: int| #![trigger new_uses[a]]
        0 <= a < new_uses.len() && !ended(new_uses, observed, a) implies {
            let rx = new_uses[a].range as int;
            &&& 0 <= rx < new_first.len()
            &&& (match new_first[rx] {
                    Some(entry) => entry.0 == a,
                    None => false,
                }
                || exists|k: int| 0 <= k < new_extra[rx]@.len() && (#[trigger] new_extra[rx]@[k]).0 == a)
        } by {
        if a == number as int {
            if old_first[x as int] is None {
                assert(new_first[x as int] == Some((number, use_)));
            } else {
                let k = old_extra[x as int]@.len() as int;
                assert(new_extra[x as int]@[k].0 == number);
            }
        } else {
            assert(new_uses[a] == old_uses[a]);
            let rx = old_uses[a].range as int;
            if let Some(entry) = old_first[rx] {
                if entry.0 == a {
                    assert(new_first[rx] == old_first[rx]);
                } else {
                    let k = choose|k: int|
                        0 <= k < old_extra[rx]@.len() && (#[trigger] old_extra[rx]@[k]).0 == a;
                    assert(new_extra[rx]@[k] == old_extra[rx]@[k]);
                }
            } else {
                let k = choose|k: int|
                    0 <= k < old_extra[rx]@.len() && (#[trigger] old_extra[rx]@[k]).0 == a;
                assert(new_extra[rx]@[k] == old_extra[rx]@[k]);
            }
        }
    };
}

/// `live_points` holds every unforgotten point in `0..points_len`, matching `ghost_points`, and
/// every forgotten id is strictly below `points_len`.
#[verifier::opaque]
spec fn points_compacted(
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
spec fn leases_compacted(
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
spec fn table_refs_valid(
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

// ----------------------------------------------------------------------------------------------
// Lemmas.
// ----------------------------------------------------------------------------------------------

proof fn lemma_count_unit_bounds(slots: Seq<TableSlot>, u: usize, n: int)
    requires
        0 <= n <= slots.len(),
    ensures
        0 <= count_unit(slots, u, n) <= n,
    decreases n,
{
    if n > 0 {
        lemma_count_unit_bounds(slots, u, n - 1);
    }
}

proof fn lemma_count_unit_eq(s1: Seq<TableSlot>, s2: Seq<TableSlot>, u: usize, n: int)
    requires
        0 <= n <= s1.len(),
        n <= s2.len(),
        forall|i: int| 0 <= i < n ==> s1[i] == s2[i],
    ensures
        count_unit(s1, u, n) == count_unit(s2, u, n),
    decreases n,
{
    if n > 0 {
        lemma_count_unit_eq(s1, s2, u, n - 1);
        assert(s1[n - 1] == s2[n - 1]);
    }
}

proof fn lemma_count_unit_zero(slots: Seq<TableSlot>, u: usize, n: int)
    requires
        0 <= n <= slots.len(),
    ensures
        (count_unit(slots, u, n) == 0) <==> (forall|e: int| 0 <= e < n ==> (#[trigger] slots[e]).unit != Some(u)),
    decreases n,
{
    if n > 0 {
        lemma_count_unit_bounds(slots, u, n - 1);
        lemma_count_unit_zero(slots, u, n - 1);
    }
}

proof fn lemma_count_unit_lt(slots: Seq<TableSlot>, u: usize, e: int, n: int)
    requires
        0 <= e < n <= slots.len(),
        slots[e].unit != Some(u),
    ensures
        count_unit(slots, u, n) < n,
    decreases n,
{
    lemma_count_unit_bounds(slots, u, n - 1);
    if e < n - 1 {
        lemma_count_unit_lt(slots, u, e, n - 1);
    }
}

proof fn lemma_count_unit_gt_zero(slots: Seq<TableSlot>, u: usize, e: int, n: int)
    requires
        0 <= e < n <= slots.len(),
        slots[e].unit == Some(u),
    ensures
        count_unit(slots, u, n) >= 1,
    decreases n,
{
    lemma_count_unit_bounds(slots, u, n - 1);
    if e < n - 1 {
        lemma_count_unit_gt_zero(slots, u, e, n - 1);
    }
}

proof fn lemma_count_unit_update(slots: Seq<TableSlot>, e: int, val: TableSlot, u: usize, n: int)
    requires
        0 <= e < n <= slots.len(),
    ensures
        count_unit(slots.update(e, val), u, n)
            == count_unit(slots, u, n)
                - (if slots[e].unit == Some(u) { 1int } else { 0int })
                + (if val.unit == Some(u) { 1int } else { 0int }),
    decreases n,
{
    let upd = slots.update(e, val);
    if e == n - 1 {
        assert forall|i: int| 0 <= i < n - 1 implies upd[i] == slots[i] by {};
        lemma_count_unit_eq(upd, slots, u, n - 1);
        assert(upd[n - 1] == val);
    } else {
        lemma_count_unit_update(slots, e, val, u, n - 1);
        assert(upd[n - 1] == slots[n - 1]);
    }
}

/// Every unit named by `tbl_at` is a valid arena unit index.
proof fn lemma_tbl_at_unit_bound(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    units: Seq<UnitRecord>,
    s: int,
    e: int,
    i: int,
)
    requires
        items_named(items, uses, points, twrites, entry_streams),
        twrites_valid(twrites, entry_streams, units),
        0 <= s < items.len(),
        0 <= i <= items[s].len(),
    ensures
        match tbl_at(items, twrites, s, e, i).unit {
            Some(u) => u < units.len(),
            None => true,
        },
    decreases i,
{
    if i > 0 {
        reveal(items_named);
        reveal(twrites_valid);
        match items[s][i - 1] {
            Item::Table(tw) => {
                if twrites[tw as int].entry == e {
                    assert(tw < twrites.len());
                } else {
                    lemma_tbl_at_unit_bound(items, uses, points, twrites, entry_streams, units, s, e, i - 1);
                }
            },
            _ => lemma_tbl_at_unit_bound(items, uses, points, twrites, entry_streams, units, s, e, i - 1),
        }
    }
}

/// An entry index that no issued table write names evaluates to the empty slot at every position.
proof fn lemma_tbl_at_absent(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    s: int,
    new_e: int,
    i: int,
)
    requires
        items_named(items, uses, points, twrites, entry_streams),
        0 <= s < items.len(),
        0 <= i <= items[s].len(),
        new_e >= entry_streams.len(),
    ensures
        tbl_at(items, twrites, s, new_e, i) == (TableSlot { unit: None, grown: 0 }),
    decreases i,
{
    if i > 0 {
        reveal(items_named);
        match items[s][i - 1] {
            Item::Table(tw) => {
                assert(twrites[tw as int].entry < entry_streams.len());
                assert(twrites[tw as int].entry != new_e);
                lemma_tbl_at_absent(items, uses, points, twrites, entry_streams, s, new_e, i - 1);
            },
            _ => lemma_tbl_at_absent(items, uses, points, twrites, entry_streams, s, new_e, i - 1),
        }
    }
}

/// Appending a fresh empty stream and extending every point's cover with `0` preserves `horizon_at`
/// on every existing stream and evaluates to `0` for the new stream index.
proof fn lemma_horizon_add_stream(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    items2: Seq<Seq<Item>>,
    points2: Seq<PointView>,
    s: int,
    i: int,
    t: int,
)
    requires
        items_named(items, uses, points, twrites, entry_streams),
        points_placed(points, items),
        items2 == items.push(Seq::<Item>::empty()),
        points2 == points.map_values(|p: PointView| (p.0, p.1, p.2.push(0usize))),
        0 <= s < items.len(),
        0 <= i <= items[s].len(),
        0 <= t <= items.len(),
    ensures
        t < items.len() ==> horizon_at(items2, points2, s, i, t) == horizon_at(items, points, s, i, t),
        t == items.len() ==> horizon_at(items2, points2, s, i, t) == 0,
    decreases i,
{
    if i > 0 {
        reveal(items_named);
        reveal(points_placed);
        lemma_horizon_add_stream(items, uses, points, twrites, entry_streams, items2, points2, s, i - 1, t);
        assert(items2[s][i - 1] == items[s][i - 1]);
        match items[s][i - 1] {
            Item::Wait(q) => {
                assert(q < points.len());
                assert(points2[q as int] == (points[q as int].0, points[q as int].1, points[q as int].2.push(0usize)));
                if t < items.len() {
                    assert(points2[q as int].2[t] == points[q as int].2[t]);
                } else {
                    assert(points2[q as int].2[t] == 0usize);
                }
            },
            _ => {},
        }
    }
}

/// Appending a fresh empty stream preserves `tbl_at` on every existing stream.
proof fn lemma_tbl_add_stream(
    items: Seq<Seq<Item>>,
    twrites: Seq<TableWrite>,
    items2: Seq<Seq<Item>>,
    s: int,
    e: int,
    i: int,
)
    requires
        items2 == items.push(Seq::<Item>::empty()),
        0 <= s < items.len(),
        0 <= i <= items[s].len(),
    ensures
        tbl_at(items2, twrites, s, e, i) == tbl_at(items, twrites, s, e, i),
    decreases i,
{
    if i > 0 {
        lemma_tbl_add_stream(items, twrites, items2, s, e, i - 1);
        assert(items2[s][i - 1] == items[s][i - 1]);
    }
}

/// Model-invariant preservation across `add_stream`.
proof fn lemma_add_stream(pre: DeviceModel, post: DeviceModel)
    requires
        pre.spec_model_inv(),
        pre.spec_horizon().len() == pre.spec_items().len(),
        post.spec_items() == pre.spec_items().push(Seq::<Item>::empty()),
        post.spec_passed() == pre.spec_passed().push(0usize),
        post.spec_lost() == pre.spec_lost().push(false),
        post.spec_observed() == pre.spec_observed().push(0usize),
        post.spec_stream_has_entries() == pre.spec_stream_has_entries().push(false),
        post.spec_horizon().len() == pre.spec_items().len() + 1,
        forall|s: int| 0 <= s < pre.spec_items().len() ==>
            #[trigger] post.spec_horizon()[s] == pre.spec_horizon()[s].push(0usize),
        post.spec_horizon()[pre.spec_items().len() as int]
            == Seq::new((pre.spec_items().len() + 1) as nat, |_j: int| 0usize),
        post.spec_points() == pre.spec_points().map_values(|p: PointView| (p.0, p.1, p.2.push(0usize))),
        post.spec_uses() == pre.spec_uses(),
        post.spec_reported() == pre.spec_reported(),
        post.spec_leases() == pre.spec_leases(),
        post.spec_ranges() == pre.spec_ranges(),
        post.spec_entry_streams() == pre.spec_entry_streams(),
        post.spec_units() == pre.spec_units(),
        post.spec_tbl() == pre.spec_tbl(),
        post.spec_dtbl() == pre.spec_dtbl(),
        post.spec_twrites() == pre.spec_twrites(),
        post.spec_fault() == pre.spec_fault(),
    ensures
        post.spec_model_inv(),
{
    let items = pre.spec_items();
    let points = pre.spec_points();
    let items2 = post.spec_items();
    let points2 = post.spec_points();
    let passed2 = post.spec_passed();
    let horizon2 = post.spec_horizon();
    let observed2 = post.spec_observed();
    let uses = post.spec_uses();
    let twrites = post.spec_twrites();
    let entry_streams = post.spec_entry_streams();
    let old_n = items.len();
    let new_n = old_n + 1;

    assert(shape(items2, passed2, post.spec_lost(), horizon2, observed2)) by {
        reveal(shape);
        assert forall|s: int| 0 <= s < new_n implies (#[trigger] horizon2[s]).len() == new_n by {};
        assert forall|s: int| 0 <= s < new_n implies #[trigger] passed2[s] <= items2[s].len() by {};
    };
    assert(bounded(items2, uses.len(), points2.len(), post.spec_leases().len(), twrites.len())) by {
        reveal(bounded);
        assert forall|s: int| 0 <= s < new_n implies (#[trigger] items2[s]).len() < usize::MAX by {};
    };
    assert(items_named(items2, uses, points2, twrites, entry_streams)) by {
        reveal(items_named);
        assert forall|s: int, i: int| 0 <= s < new_n && 0 <= i < items2[s].len() implies
            match (#[trigger] items2[s][i]) {
                Item::Use(u) => u < uses.len() && uses[u as int].stream == s && uses[u as int].pos == i,
                Item::Record(p) => p < points2.len() && points2[p as int].0 == s && points2[p as int].1 == i,
                Item::Wait(p) => p < points2.len() && points2[p as int].0 != s,
                Item::Table(tw) => tw < twrites.len()
                    && twrites[tw as int].entry < entry_streams.len()
                    && entry_streams[twrites[tw as int].entry as int] == s,
            } by {
            assert(s < old_n);
            assert(items2[s][i] == items[s][i]);
            match items[s][i] {
                Item::Record(p) => assert(points2[p as int].0 == points[p as int].0 && points2[p as int].1 == points[p as int].1),
                Item::Wait(p) => assert(points2[p as int].0 == points[p as int].0),
                _ => {},
            }
        };
    };
    assert(uses_placed(uses, items2)) by {
        reveal(uses_placed);
        assert forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() implies {
            &&& uses[u].stream < items2.len()
            &&& uses[u].pos < items2[uses[u].stream as int].len()
            &&& items2[uses[u].stream as int][uses[u].pos as int] == Item::Use(u as usize)
        } by {
            assert(items2[uses[u].stream as int] == items[uses[u].stream as int]);
        };
    };
    assert(points_placed(points2, items2)) by {
        reveal(points_placed);
        assert forall|p: int| #![trigger points2[p]] 0 <= p < points2.len() implies {
            &&& points2[p].0 < items2.len()
            &&& points2[p].1 < items2[points2[p].0 as int].len()
            &&& items2[points2[p].0 as int][points2[p].1 as int] == Item::Record(p as usize)
            &&& points2[p].2.len() == items2.len()
            &&& points2[p].2[points2[p].0 as int] == points2[p].1
        } by {
            assert(points2[p] == (points[p].0, points[p].1, points[p].2.push(0usize)));
            assert(items2[points[p].0 as int] == items[points[p].0 as int]);
        };
    };
    assert(covers_recorded(items2, points2)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|p: int, j: int| #![trigger points2[p].2[j]]
            0 <= p < points2.len() && 0 <= j < new_n && j != points2[p].0 implies
            points2[p].2[j] as int == horizon_at(items2, points2, points2[p].0 as int, points2[p].1 as int, j) by {
            assert(points2[p] == (points[p].0, points[p].1, points[p].2.push(0usize)));
            lemma_horizon_add_stream(items, uses, points, twrites, entry_streams, items2, points2, points[p].0 as int, points[p].1 as int, j);
        };
    };
    assert(horizons(items2, points2, horizon2)) by {
        reveal(horizons);
        reveal(shape);
        assert forall|s: int, j: int| #![trigger horizon2[s][j]] 0 <= s < new_n && 0 <= j < new_n implies
            horizon2[s][j] as int == horizon_at(items2, points2, s, items2[s].len() as int, j) by {
            if s < old_n {
                assert(items2[s] == items[s]);
                lemma_horizon_add_stream(items, uses, points, twrites, entry_streams, items2, points2, s, items[s].len() as int, j);
                if j < old_n {
                    assert(horizon2[s][j] == pre.spec_horizon()[s][j]);
                } else {
                    assert(horizon2[s][j] == 0usize);
                }
            } else {
                assert(items2[s].len() == 0);
                assert(horizon2[s][j] == 0usize);
            }
        };
    };
    assert(waits_passed(items2, passed2, points2)) by {
        reveal(waits_passed);
        reveal(items_named);
        reveal(points_placed);
        reveal(shape);
        assert forall|s: int, i: int| 0 <= s < new_n && 0 <= i < passed2[s] implies
            match (#[trigger] items2[s][i]) {
                Item::Wait(q) => point_passed(points2, passed2, q as int),
                _ => true,
            } by {
            assert(s < old_n);
            assert(items2[s][i] == items[s][i]);
            match items[s][i] {
                Item::Wait(q) => {
                    assert(q < points.len());
                    assert(points2[q as int] == (points[q as int].0, points[q as int].1, points[q as int].2.push(0usize)));
                    assert(points[q as int].0 < old_n);
                    assert(passed2[points[q as int].0 as int] == pre.spec_passed()[points[q as int].0 as int]);
                },
                _ => {},
            }
        };
    };
    assert(covers_passed(points2, passed2)) by {
        reveal(covers_passed);
        reveal(points_placed);
        reveal(shape);
        assert forall|p: int, j: int| #![trigger points2[p].2[j]]
            0 <= p < points2.len() && 0 <= j < passed2.len() && point_passed(points2, passed2, p) implies
            points2[p].2[j] <= passed2[j] by {
            assert(points2[p] == (points[p].0, points[p].1, points[p].2.push(0usize)));
            assert(points[p].0 < old_n);
            assert(points[p].2.len() == old_n);
            assert(passed2[points[p].0 as int] == pre.spec_passed()[points[p].0 as int]);
            assert(point_passed(points, pre.spec_passed(), p));
            if j < old_n {
                assert(points2[p].2[j] == points[p].2[j]);
                assert(passed2[j] == pre.spec_passed()[j]);
            } else {
                assert(j == old_n);
                assert(points2[p].2[j] == 0usize);
            }
        };
    };
    assert(truth(observed2, passed2)) by {
        reveal(truth);
        reveal(shape);
        assert forall|t: int| #![trigger observed2[t]] 0 <= t < observed2.len() implies observed2[t] <= passed2[t] by {
            if t < old_n {
                assert(observed2[t] == pre.spec_observed()[t]);
                assert(passed2[t] == pre.spec_passed()[t]);
            }
        };
    };
    assert(ordered(uses, passed2, items2, points2)) by {
        reveal(ordered);
        reveal(uses_placed);
        reveal(shape);
        assert forall|a: int, b: int| #![trigger uses[a], uses[b]]
            0 <= a < b < uses.len() && conflict(uses, a, b) implies
            use_passed(uses, passed2, a) || (uses[a].pos as int) < horizon_at(
                items2, points2, uses[b].stream as int, uses[b].pos as int, uses[a].stream as int) by {
            assert(passed2[uses[a].stream as int] == pre.spec_passed()[uses[a].stream as int]);
            lemma_horizon_add_stream(
                items, uses, points, twrites, entry_streams, items2, points2,
                uses[b].stream as int, uses[b].pos as int, uses[a].stream as int,
            );
        };
    };
    assert(completion(uses, post.spec_reported(), observed2)) by {
        reveal(completion);
        reveal(uses_placed);
        reveal(shape);
        assert forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() implies match uses[u].rank {
            Some(r) => uses[u].batch <= post.spec_reported()[r as int] ==> ended(uses, observed2, u),
            None => true,
        } by {
            assert(observed2[uses[u].stream as int] == pre.spec_observed()[uses[u].stream as int]);
        };
    };
    assert(issued_after_remap(uses, post.spec_ranges(), observed2)) by {
        reveal(issued_after_remap);
        reveal(uses_placed);
        reveal(shape);
        assert forall|u: int| #![trigger uses[u]]
            0 <= u < uses.len() && post.spec_ranges()[uses[u].range as int].direct && !ended(uses, observed2, u) implies
            u >= post.spec_ranges()[uses[u].range as int].remapped by {
            assert(observed2[uses[u].stream as int] == pre.spec_observed()[uses[u].stream as int]);
        };
    };
    assert(table_overwrite_after_leased(uses, post.spec_ranges(), post.spec_passed())) by {
        reveal(table_overwrite_after_leased);
        reveal(uses_placed);
        reveal(shape);
        assert forall|r: int, u: int| #![trigger uses[r], uses[u]]
            0 <= r < u < uses.len()
                && post.spec_ranges()[uses[u].range as int].table_slot
                && uses[u].range == uses[r].range
                && uses[u].write
                && uses[r].lease != uses[u].lease implies
            use_passed(uses, post.spec_passed(), r) by {
            assert(post.spec_passed()[uses[r].stream as int] == pre.spec_passed()[uses[r].stream as int]);
        };
    };
    assert(leased(uses, post.spec_ranges(), post.spec_leases(), observed2)) by {
        reveal(leased);
        reveal(uses_placed);
        reveal(shape);
        assert forall|u: int| #![trigger uses[u]]
            0 <= u < uses.len() && post.spec_ranges()[uses[u].range as int].direct && !ended(uses, observed2, u) implies
            post.spec_leases()[uses[u].lease.unwrap() as int].live by {
            assert(observed2[uses[u].stream as int] == pre.spec_observed()[uses[u].stream as int]);
        };
    };
    assert(tables_shape(items2, entry_streams, post.spec_stream_has_entries(), post.spec_tbl(), post.spec_dtbl())) by {
        reveal(tables_shape);
        assert forall|s: int| 0 <= s < new_n implies
            #[trigger] post.spec_stream_has_entries()[s]
                == (exists|e: int| 0 <= e < entry_streams.len() && entry_streams[e] == s) by {
            if s == old_n {
                assert forall|e: int| 0 <= e < entry_streams.len() implies entry_streams[e] != s by {};
            }
        };
    };
    assert(uses_tables_valid(uses, post.spec_stream_has_entries())) by {
        reveal(uses_tables_valid);
        reveal(uses_placed);
        reveal(tables_shape);
        assert forall|u: int| #![trigger uses[u]] 0 <= u < uses.len() && uses[u].tables implies
            post.spec_stream_has_entries()[uses[u].stream as int] by {};
    };
    assert(tbl_current(items2, twrites, entry_streams, post.spec_tbl())) by {
        reveal(tbl_current);
        reveal(tables_shape);
        assert forall|e: int| #![trigger post.spec_tbl()[e]] 0 <= e < entry_streams.len() implies
            post.spec_tbl()[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, items2[entry_streams[e] as int].len() as int) by {
            let s = entry_streams[e] as int;
            assert(items2[s] == items[s]);
            lemma_tbl_add_stream(items, twrites, items2, s, e, items[s].len() as int);
        };
    };
    assert(dtbl_passed(items2, passed2, twrites, entry_streams, post.spec_dtbl())) by {
        reveal(dtbl_passed);
        reveal(tables_shape);
        reveal(shape);
        assert forall|e: int| #![trigger post.spec_dtbl()[e]] 0 <= e < entry_streams.len() implies
            post.spec_dtbl()[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, passed2[entry_streams[e] as int] as int) by {
            let s = entry_streams[e] as int;
            assert(passed2[s] == pre.spec_passed()[s]);
            lemma_tbl_add_stream(items, twrites, items2, s, e, passed2[s] as int);
        };
    };
    assert(entries_safe(uses, items2, twrites, entry_streams, post.spec_tbl(), post.spec_units(), observed2)) by {
        reveal(entries_safe);
        reveal(uses_placed);
        reveal(shape);
        assert forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, observed2, a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses[a].stream implies {
                let slot = tbl_at(items2, twrites, uses[a].stream as int, e, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < post.spec_units().len()
                        && post.spec_units()[unit as int].held
                        && post.spec_units()[unit as int].grown == slot.grown
                        && (post.spec_tbl()[e] == slot || a < post.spec_units()[unit as int].stamp),
                    None => true,
                }
            } by {
            assert(observed2[uses[a].stream as int] == pre.spec_observed()[uses[a].stream as int]);
            lemma_tbl_add_stream(items, twrites, items2, uses[a].stream as int, e, uses[a].pos as int);
        };
    };
}

/// `horizon_at` reads only the first `i` items of `s` and the covers of the points they wait: a
/// state that keeps both keeps it.
proof fn lemma_horizon_extend(
    items: Seq<Seq<Item>>,
    points: Seq<PointView>,
    items2: Seq<Seq<Item>>,
    points2: Seq<PointView>,
    s: int,
    i: int,
    t: int,
)
    requires
        0 <= s < items.len(),
        s < items2.len(),
        0 <= i <= items[s].len(),
        i <= items2[s].len(),
        forall|j: int| 0 <= j < i ==> items2[s][j] == items[s][j],
        forall|j: int| 0 <= j < i ==> match #[trigger] items[s][j] {
            Item::Wait(q) => q < points.len(),
            _ => true,
        },
        points.len() <= points2.len(),
        forall|q: int| 0 <= q < points.len() ==> points2[q] == points[q],
    ensures
        horizon_at(items2, points2, s, i, t) == horizon_at(items, points, s, i, t),
    decreases i,
{
    if i > 0 {
        lemma_horizon_extend(items, points, items2, points2, s, i - 1, t);
        assert(items2[s][i - 1] == items[s][i - 1]);
        match items[s][i - 1] {
            Item::Wait(q) => assert(points2[q as int] == points[q as int]),
            _ => {},
        }
    }
}

/// `horizon_at` of every stream at every position up to its old length is kept when items are
/// appended to one stream and points to the points.
proof fn lemma_horizon_append(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    items2: Seq<Seq<Item>>,
    points2: Seq<PointView>,
    s: int,
    item: Item,
)
    requires
        items_named(items, uses, points, twrites, entry_streams),
        0 <= s < items.len(),
        items2 == items.update(s, items[s].push(item)),
        points.len() <= points2.len(),
        forall|q: int| 0 <= q < points.len() ==> points2[q] == points[q],
    ensures
        forall|k: int, i: int, t: int| 0 <= k < items.len() && 0 <= i <= items[k].len() ==>
            #[trigger] horizon_at(items2, points2, k, i, t) == horizon_at(items, points, k, i, t),
{
    reveal(items_named);
    assert forall|k: int, i: int, t: int| 0 <= k < items.len() && 0 <= i <= items[k].len() implies
        #[trigger] horizon_at(items2, points2, k, i, t) == horizon_at(items, points, k, i, t) by {
        assert forall|j: int| 0 <= j < i implies items2[k][j] == items[k][j] by {
            if k == s {
                assert(items2[s] == items[s].push(item));
            }
        };
        assert forall|j: int| 0 <= j < i implies match #[trigger] items[k][j] {
            Item::Wait(q) => q < points.len(),
            _ => true,
        } by {
            match items[k][j] {
                Item::Wait(q) => {},
                _ => {},
            }
        };
        lemma_horizon_extend(items, points, items2, points2, k, i, t);
    };
}

/// `tbl_at` reads only the first `i` items of `s` and the table writes they name: a state that
/// keeps both keeps it.
proof fn lemma_tbl_extend(
    items: Seq<Seq<Item>>,
    twrites: Seq<TableWrite>,
    items2: Seq<Seq<Item>>,
    twrites2: Seq<TableWrite>,
    s: int,
    e: int,
    i: int,
)
    requires
        0 <= s < items.len(),
        s < items2.len(),
        0 <= i <= items[s].len(),
        i <= items2[s].len(),
        forall|j: int| 0 <= j < i ==> items2[s][j] == items[s][j],
        forall|j: int| 0 <= j < i ==> match #[trigger] items[s][j] {
            Item::Table(tw) => tw < twrites.len(),
            _ => true,
        },
        twrites.len() <= twrites2.len(),
        forall|tw: int| 0 <= tw < twrites.len() ==> twrites2[tw] == twrites[tw],
    ensures
        tbl_at(items2, twrites2, s, e, i) == tbl_at(items, twrites, s, e, i),
    decreases i,
{
    if i > 0 {
        lemma_tbl_extend(items, twrites, items2, twrites2, s, e, i - 1);
        assert(items2[s][i - 1] == items[s][i - 1]);
        match items[s][i - 1] {
            Item::Table(tw) => assert(twrites2[tw as int] == twrites[tw as int]),
            _ => {},
        }
    }
}

/// `tbl_at` of every stream and entry at every position up to the stream's old length is kept
/// when an item is appended to one stream and `twrites` is extended.
proof fn lemma_tbl_append(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    items2: Seq<Seq<Item>>,
    twrites2: Seq<TableWrite>,
    s: int,
    item: Item,
)
    requires
        items_named(items, uses, points, twrites, entry_streams),
        0 <= s < items.len(),
        items2 == items.update(s, items[s].push(item)),
        twrites.len() <= twrites2.len(),
        forall|tw: int| 0 <= tw < twrites.len() ==> twrites2[tw] == twrites[tw],
    ensures
        forall|k: int, e: int, i: int| 0 <= k < items.len() && 0 <= i <= items[k].len() ==>
            #[trigger] tbl_at(items2, twrites2, k, e, i) == tbl_at(items, twrites, k, e, i),
{
    reveal(items_named);
    assert forall|k: int, e: int, i: int| 0 <= k < items.len() && 0 <= i <= items[k].len() implies
        #[trigger] tbl_at(items2, twrites2, k, e, i) == tbl_at(items, twrites, k, e, i) by {
        assert forall|j: int| 0 <= j < i implies items2[k][j] == items[k][j] by {
            if k == s {
                assert(items2[s] == items[s].push(item));
            }
        };
        assert forall|j: int| 0 <= j < i implies match #[trigger] items[k][j] {
            Item::Table(tw) => tw < twrites.len(),
            _ => true,
        } by {
            match items[k][j] {
                Item::Table(tw) => {},
                _ => {},
            }
        };
        lemma_tbl_extend(items, twrites, items2, twrites2, k, e, i);
    };
}

/// Everything a stream waited for before a position it passed was passed.
proof fn lemma_horizon_passed(
    items: Seq<Seq<Item>>,
    uses: Seq<UseRecord>,
    points: Seq<PointView>,
    twrites: Seq<TableWrite>,
    entry_streams: Seq<usize>,
    passed: Seq<usize>,
    s: int,
    i: int,
    t: int,
)
    requires
        items_named(items, uses, points, twrites, entry_streams),
        waits_passed(items, passed, points),
        covers_passed(points, passed),
        passed.len() == items.len(),
        0 <= s < items.len(),
        0 <= t < items.len(),
        0 <= i <= passed[s],
        passed[s] <= items[s].len(),
    ensures
        horizon_at(items, points, s, i, t) <= passed[t],
    decreases i,
{
    if i > 0 {
        lemma_horizon_passed(items, uses, points, twrites, entry_streams, passed, s, i - 1, t);
        reveal(items_named);
        reveal(waits_passed);
        reveal(covers_passed);
        match items[s][i - 1] {
            Item::Wait(q) => {
                assert(point_passed(points, passed, q as int));
                assert(points[q as int].2[t] <= passed[t]);
            },
            _ => {},
        }
    }
}

/// The invariant implies what the device does: `NoUnmappedUse`, `ReportCovers`, `NoRace`,
/// `NoUninitRead` and `NoStaleEntry`.
pub proof fn lemma_inv_implies_device(m: DeviceModel)
    requires
        m.inv(),
    ensures
        m.spec_no_unmapped_use(),
        m.spec_report_covers(),
        m.spec_no_race(),
        m.spec_no_uninit_read(),
        m.spec_no_stale_entry(),
        m.spec_no_write_to_read_only_alias(),
        m.spec_guard_page_isolation(),
        m.spec_no_table_overwrite_while_leased(),
{
    let (items, passed, observed) = (m.spec_items(), m.spec_passed(), m.spec_observed());
    let (uses, points, ranges, leases) = (m.spec_uses(), m.spec_points(), m.spec_ranges(), m.spec_leases());
    let (twrites, entry_streams) = (m.spec_twrites(), m.spec_entry_streams());
    reveal(shape);
    reveal(truth);
    reveal(uses_placed);
    reveal(uses_valid);
    reveal(ranges_valid);
    reveal(no_ro_writes);
    reveal(table_overwrite_after_leased);
    reveal(leased);
    reveal(completion);
    reveal(ordered);
    reveal(issued_after_remap);
    assert forall|u: int| #![trigger m.spec_uses()[u]]
        0 <= u < uses.len() && ranges[uses[u].range as int].direct && !m.spec_use_passed(u) implies {
            let range = ranges[uses[u].range as int];
            &&& range.mapping != Mapping::Free
            &&& range.epoch == uses[u].epoch
            &&& u >= range.remapped
        } by {
        assert(observed[uses[u].stream as int] <= passed[uses[u].stream as int]);
        assert(!ended(uses, observed, u));
        let l = uses[u].lease.unwrap() as int;
        assert(leases[l].live);
    };
    assert forall|u: int| 0 <= u < uses.len() implies match (#[trigger] m.spec_uses()[u]).rank {
        Some(r) => m.spec_uses()[u].batch <= m.spec_reported()[r as int] ==> m.spec_use_passed(u),
        None => true,
    } by {
        assert(observed[uses[u].stream as int] <= passed[uses[u].stream as int]);
    };
    assert forall|a: int, b: int|
        0 <= a < b < uses.len() && m.spec_conflict(a, b) && m.spec_use_passed(b) implies m.spec_use_passed(a) by {
        lemma_horizon_passed(
            items, uses, points, twrites, entry_streams, passed,
            uses[b].stream as int, uses[b].pos as int, uses[a].stream as int,
        );
    };
    reveal(sourced);
    reveal(stream_ordered);
    assert forall|u: int| #![trigger m.spec_uses()[u]]
        0 <= u < uses.len() && !uses[u].write && m.spec_use_passed(u) implies match uses[u].source {
            Some(w) => w < uses.len() && uses[w as int].write && uses[w as int].fill
                && uses[w as int].range == uses[u].range
                && uses[w as int].epoch == uses[u].epoch && m.spec_use_passed(w as int),
            None => false,
        } by {
        let w = uses[u].source.unwrap() as int;
        if uses[w].stream == uses[u].stream {
            assert(uses[w].pos < uses[u].pos);
        } else {
            assert(m.spec_conflict(w, u));
        }
    };
}

/// The facts an executable step reads its indices by.
proof fn lemma_bounds(m: DeviceModel)
    requires
        m.inv(),
    ensures
        m.pending_items@.len() == m.spec_items().len(),
        m.items_len@.len() == m.spec_items().len(),
        m.passed@.len() == m.spec_items().len(),
        m.lost@.len() == m.spec_items().len(),
        m.horizon@.len() == m.spec_items().len(),
        m.observed@.len() == m.spec_items().len(),
        m.stream_has_entries@.len() == m.spec_items().len(),
        m.tbl@.len() == m.entry_streams@.len(),
        m.dtbl@.len() == m.entry_streams@.len(),
        m.tbl_refs@.len() == m.units@.len(),
        m.dtbl_refs@.len() == m.units@.len(),
        m.uses_len as nat == m.spec_uses().len(),
        m.points_len as nat == m.spec_points().len(),
        m.leases_len as nat == m.spec_leases().len(),
        m.twrites_len as nat == m.spec_twrites().len(),
        m.live_points.wf(),
        m.live_leases.wf(),
        forall|s: int| 0 <= s < m.spec_items().len() ==> (#[trigger] m.pending_items@[s]).wf(),
        forall|s: int| 0 <= s < m.spec_items().len() ==> #[trigger] m.items_len@[s] as nat == m.spec_items()[s].len(),
        forall|s: int| 0 <= s < m.spec_items().len() ==> (#[trigger] m.horizon@[s])@.len() == m.spec_items().len(),
        forall|s: int| 0 <= s < m.spec_items().len() ==> #[trigger] m.passed@[s] <= m.items_len@[s],
        forall|e: int| 0 <= e < m.entry_streams@.len() ==> #[trigger] m.entry_streams@[e] < m.spec_items().len(),
        forall|i: int| #![trigger m.live_uses@[i]] 0 <= i < m.live_uses@.len() ==> {
            &&& (m.live_uses@[i].0 as int) < m.spec_uses().len()
            &&& m.live_uses@[i].1 == m.spec_uses()[m.live_uses@[i].0 as int]
            &&& m.live_uses@[i].1.stream < m.spec_items().len()
            &&& m.live_uses@[i].1.range < m.ranges@.len()
            &&& match m.live_uses@[i].1.rank {
                Some(r) => r < m.reported@.len(),
                None => true,
            }
        },
        m.range_first@.len() == m.ranges@.len(),
        m.range_extra@.len() == m.ranges@.len(),
        forall|x: int| 0 <= x < m.range_first@.len() ==> match #[trigger] m.range_first@[x] {
            Some(entry) => {
                &&& (entry.0 as int) < m.spec_uses().len()
                &&& entry.1 == m.spec_uses()[entry.0 as int]
                &&& entry.1.stream < m.spec_items().len()
                &&& entry.1.range == x
                &&& match entry.1.rank {
                    Some(r) => r < m.reported@.len(),
                    None => true,
                }
            },
            None => true,
        },
        forall|x: int, k: int|
            0 <= x < m.range_extra@.len() && 0 <= k < (#[trigger] m.range_extra@[x])@.len() ==> {
                let entry = #[trigger] m.range_extra@[x]@[k];
                &&& (entry.0 as int) < m.spec_uses().len()
                &&& entry.1 == m.spec_uses()[entry.0 as int]
                &&& entry.1.stream < m.spec_items().len()
                &&& entry.1.range == x
                &&& match entry.1.rank {
                    Some(r) => r < m.reported@.len(),
                    None => true,
                }
            },
        forall|j: int| 0 <= j < m.active_ranges@.len() ==> (#[trigger] m.active_ranges@[j] as int) < m.range_first@.len(),
        forall|p: usize| #[trigger] m.live_points.dom_spec().contains(p) ==> {
            let rec = m.live_points.map_view()[p];
            &&& (p as int) < m.spec_points().len()
            &&& !m.spec_forgotten().contains(p)
            &&& rec.stream < m.spec_items().len()
            &&& rec.cover@.len() == m.spec_items().len()
            &&& m.spec_points()[p as int] == (rec.stream, rec.pos, rec.cover@)
        },
        forall|l: usize| #[trigger] m.live_leases.dom_spec().contains(l) ==> {
            let rec = m.live_leases.map_view()[l];
            &&& (l as int) < m.spec_leases().len()
            &&& rec.live
            &&& rec.range < m.ranges@.len()
            &&& m.spec_leases()[l as int] == rec
        },
        forall|e: int| #![trigger m.tbl@[e]] 0 <= e < m.tbl@.len() ==> match m.tbl@[e].unit {
            Some(u) => u < m.units@.len(),
            None => true,
        },
        forall|e: int| #![trigger m.dtbl@[e]] 0 <= e < m.dtbl@.len() ==> match m.dtbl@[e].unit {
            Some(u) => u < m.units@.len(),
            None => true,
        },
{
    reveal(shape);
    reveal(uses_placed);
    reveal(uses_valid);
    reveal(points_placed);
    reveal(leases_valid);
    reveal(tables_shape);
    reveal(twrites_valid);
    reveal(tbl_held);
    reveal(dtbl_passed);
    reveal(items_compacted);
    reveal(uses_compacted);
    reveal(range_uses_compacted);
    reveal(points_compacted);
    reveal(leases_compacted);
    reveal(table_refs_valid);
    assert forall|s: int| 0 <= s < m.spec_items().len() implies {
        &&& #[trigger] m.items_len@[s] as nat == m.spec_items()[s].len()
        &&& m.passed@[s] <= m.items_len@[s]
    } by {
        assert(m.pending_items@[s].wf());
    };
    assert forall|s: int| 0 <= s < m.spec_items().len() implies (#[trigger] m.horizon@[s])@.len() == m.spec_items().len() by {
        assert(m.spec_horizon()[s] == m.horizon@[s]@);
    };
    assert forall|i: int| #![trigger m.live_uses@[i]] 0 <= i < m.live_uses@.len() implies {
        &&& (m.live_uses@[i].0 as int) < m.spec_uses().len()
        &&& m.live_uses@[i].1 == m.spec_uses()[m.live_uses@[i].0 as int]
        &&& m.live_uses@[i].1.stream < m.spec_items().len()
        &&& m.live_uses@[i].1.range < m.ranges@.len()
        &&& match m.live_uses@[i].1.rank {
            Some(r) => r < m.reported@.len(),
            None => true,
        }
    } by {
        let u = m.live_uses@[i].0 as int;
        assert(m.spec_uses()[u] == m.live_uses@[i].1);
    };
    assert forall|x: int| 0 <= x < m.range_first@.len() implies match #[trigger] m.range_first@[x] {
        Some(entry) => {
            &&& (entry.0 as int) < m.spec_uses().len()
            &&& entry.1 == m.spec_uses()[entry.0 as int]
            &&& entry.1.stream < m.spec_items().len()
            &&& entry.1.range == x
            &&& match entry.1.rank {
                Some(r) => r < m.reported@.len(),
                None => true,
            }
        },
        None => true,
    } by {
        if let Some(entry) = m.range_first@[x] {
            let u = entry.0 as int;
            assert(m.spec_uses()[u] == entry.1);
        }
    };
    assert forall|x: int, k: int|
        0 <= x < m.range_extra@.len() && 0 <= k < (#[trigger] m.range_extra@[x])@.len() implies {
            let entry = #[trigger] m.range_extra@[x]@[k];
            &&& (entry.0 as int) < m.spec_uses().len()
            &&& entry.1 == m.spec_uses()[entry.0 as int]
            &&& entry.1.stream < m.spec_items().len()
            &&& entry.1.range == x
            &&& match entry.1.rank {
                Some(r) => r < m.reported@.len(),
                None => true,
            }
        } by {
        let entry = m.range_extra@[x]@[k];
        let u = entry.0 as int;
        assert(m.spec_uses()[u] == entry.1);
    };
    assert forall|p: usize| #[trigger] m.live_points.dom_spec().contains(p) implies {
        let rec = m.live_points.map_view()[p];
        &&& (p as int) < m.spec_points().len()
        &&& !m.spec_forgotten().contains(p)
        &&& rec.stream < m.spec_items().len()
        &&& rec.cover@.len() == m.spec_items().len()
        &&& m.spec_points()[p as int] == (rec.stream, rec.pos, rec.cover@)
    } by {
        let rec = m.live_points.map_view()[p];
        assert(m.spec_points()[p as int] == (rec.stream, rec.pos, rec.cover@));
    };
    assert forall|l: usize| #[trigger] m.live_leases.dom_spec().contains(l) implies {
        let rec = m.live_leases.map_view()[l];
        &&& (l as int) < m.spec_leases().len()
        &&& rec.live
        &&& rec.range < m.ranges@.len()
        &&& m.spec_leases()[l as int] == rec
    } by {
        assert(m.spec_leases()[l as int] == m.live_leases.map_view()[l]);
    };
    assert forall|e: int| #![trigger m.dtbl@[e]] 0 <= e < m.dtbl@.len() implies match m.dtbl@[e].unit {
        Some(u) => u < m.units@.len(),
        None => true,
    } by {
        let s = m.entry_streams@[e] as int;
        assert(m.dtbl@[e] == tbl_at(m.spec_items(), m.spec_twrites(), s, e, m.passed@[s] as int));
        lemma_tbl_at_unit_bound(
            m.spec_items(),
            m.spec_uses(),
            m.spec_points(),
            m.spec_twrites(),
            m.spec_entry_streams(),
            m.spec_units(),
            s,
            e,
            m.passed@[s] as int,
        );
    };
}

/// The model invariant after a refusal or unchanged step: the `Device.tla` variables are as they were.
proof fn lemma_same(pre: DeviceModel, post: DeviceModel)
    requires
        pre.spec_model_inv(),
        DeviceModel::spec_same(pre, post),
    ensures
        post.spec_model_inv(),
{
}

// ----------------------------------------------------------------------------------------------
// The invariant across each action, over the variables the action changes.
// ----------------------------------------------------------------------------------------------

proof fn lemma_issue_dual_arena(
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
)
    requires
        pre.spec_model_inv(),
        pre.spec_issue_refusal(s, r, b, x, w, f, l) is None,
        DeviceModel::spec_issue(pre, post, s, r, b, x, w, f, m, l, tables),
    ensures
        ranges_valid(post.spec_ranges()),
        no_ro_writes(post.spec_uses(), post.spec_ranges()),
        table_overwrite_after_leased(post.spec_uses(), post.spec_ranges(), post.spec_passed()),
{
    let (passed, observed) = (pre.spec_passed(), pre.spec_observed());
    let (uses, leases, ranges) = (pre.spec_uses(), pre.spec_leases(), pre.spec_ranges());
    let (uses2, ranges2) = (post.spec_uses(), post.spec_ranges());
    let u = uses.len() as int;
    let use_ = uses2[u];
    assert(use_.range == x && use_.write == w && use_.lease == l);
    assert(ranges2.len() == ranges.len());
    assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges.len() implies {
        &&& ranges2[y].direct == ranges[y].direct
        &&& ranges2[y].read_only == ranges[y].read_only
        &&& ranges2[y].guard == ranges[y].guard
        &&& ranges2[y].table_slot == ranges[y].table_slot
        &&& ranges2[y].mapping == ranges[y].mapping
    } by {};

    assert(ranges_valid(ranges2)) by {
        reveal(ranges_valid);
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies {
            &&& (!ranges2[y].direct ==> ranges2[y].mapping == Mapping::Owned)
            &&& (ranges2[y].guard ==> ranges2[y].direct && ranges2[y].mapping == Mapping::Free)
            &&& (ranges2[y].table_slot ==> ranges2[y].direct)
        } by {};
    };
    assert(no_ro_writes(uses2, ranges2)) by {
        reveal(no_ro_writes);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies {
            &&& !ranges2[uses2[v].range as int].guard
            &&& (ranges2[uses2[v].range as int].read_only ==> !uses2[v].write)
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
            }
        };
    };
    assert(table_overwrite_after_leased(uses2, ranges2, passed)) by {
        reveal(table_overwrite_after_leased);
        reveal(uses_placed);
        reveal(shape);
        reveal(uses_valid);
        reveal(leased);
        reveal(truth);
        reveal(ranges_valid);
        assert forall|r0: int, v: int| #![trigger uses2[r0], uses2[v]]
            0 <= r0 < v < uses2.len()
                && ranges2[uses2[v].range as int].table_slot
                && uses2[v].range == uses2[r0].range
                && uses2[v].write
                && uses2[r0].lease != uses2[v].lease implies
            use_passed(uses2, passed, r0) by {
            assert(uses2[r0] == uses[r0]);
            if v < u {
                assert(uses2[v] == uses[v]);
                assert(use_passed(uses, passed, r0));
            } else {
                assert(v == u);
                assert(uses2[v].range == x && uses2[v].write && uses2[v].lease == l);
                assert(ranges[x as int].table_slot);
                assert(ranges[x as int].direct);
                let lr = uses[r0].lease.unwrap() as int;
                assert(0 <= lr < leases.len() && leases[lr].range == x);
                assert(Some(lr as usize) != l);
                assert(!leases[lr].live);
                assert(ended(uses, observed, r0));
                assert(observed[uses[r0].stream as int] <= passed[uses[r0].stream as int]);
                assert(use_passed(uses, passed, r0));
            }
        };
    };
}

proof fn lemma_issue(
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
)
    requires
        pre.spec_model_inv(),
        pre.spec_issue_refusal(s, r, b, x, w, f, l) is None,
        DeviceModel::spec_issue(pre, post, s, r, b, x, w, f, m, l, tables),
    ensures
        post.spec_model_inv(),
{
    let (items, passed, horizon, observed) = (pre.spec_items(), pre.spec_passed(), pre.spec_horizon(), pre.spec_observed());
    let (uses, points, reported, leases, ranges) = (pre.spec_uses(), pre.spec_points(), pre.spec_reported(), pre.spec_leases(), pre.spec_ranges());
    let (entry_streams, stream_has_entries, units, tbl, dtbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_stream_has_entries(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_dtbl(),
        pre.spec_twrites(),
    );
    let (items2, uses2) = (post.spec_items(), post.spec_uses());
    let n = items.len();
    let u = uses.len() as int;
    let len = items[s as int].len() as int;
    reveal(bounded);
    let use_ = uses2[u];
    assert(use_.stream == s && use_.pos == len && use_.range == x && use_.lease == l);
    assert(use_.write == w && use_.fill == f && use_.epoch == ranges[x as int].epoch);
    // A write changes only its range's last write.
    let ranges2 = post.spec_ranges();
    assert(ranges2.len() == ranges.len());
    assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges.len() implies {
        &&& ranges2[y].direct == ranges[y].direct
        &&& ranges2[y].read_only == ranges[y].read_only
        &&& ranges2[y].guard == ranges[y].guard
        &&& ranges2[y].table_slot == ranges[y].table_slot
        &&& ranges2[y].mapping == ranges[y].mapping
        &&& ranges2[y].epoch == ranges[y].epoch
        &&& (y != x as int || !(w && f) ==> ranges2[y].written == ranges[y].written)
        &&& (y == x as int && w && f ==> ranges2[y].written == Some(u as usize))
    } by {};

    lemma_horizon_append(items, uses, points, twrites, entry_streams, items2, points, s as int, Item::Use(u as usize));
    lemma_tbl_append(items, uses, points, twrites, entry_streams, items2, twrites, s as int, Item::Use(u as usize));
    assert(bounded(items2, uses2.len(), points.len(), leases.len(), twrites.len())) by {
        assert forall|k: int| 0 <= k < n implies (#[trigger] items2[k]).len() < usize::MAX by {};
    };

    assert(shape(items2, passed, pre.spec_lost(), horizon, observed)) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed[k] <= items2[k].len() by {};
    };
    assert(items_named(items2, uses2, points, twrites, entry_streams)) by {
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < items2[k].len() implies
            match (#[trigger] items2[k][i]) {
                Item::Use(v) => v < uses2.len() && uses2[v as int].stream == k && uses2[v as int].pos == i,
                Item::Record(p) => p < points.len() && points[p as int].0 == k && points[p as int].1 == i,
                Item::Wait(p) => p < points.len() && points[p as int].0 != k,
                Item::Table(tw) => tw < twrites.len()
                    && twrites[tw as int].entry < entry_streams.len()
                    && entry_streams[twrites[tw as int].entry as int] == k,
            } by {
            if !(k == s && i == len) {
                assert(items2[k][i] == items[k][i]);
                match items[k][i] {
                    Item::Use(v) => assert(uses2[v as int] == uses[v as int]),
                    _ => {},
                }
            }
        };
    };
    assert(uses_placed(uses2, items2)) by {
        reveal(uses_placed);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies {
            &&& uses2[v].stream < items2.len()
            &&& uses2[v].pos < items2[uses2[v].stream as int].len()
            &&& items2[uses2[v].stream as int][uses2[v].pos as int] == Item::Use(v as usize)
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
                let k = uses[v].stream as int;
                assert(items2[k][uses[v].pos as int] == items[k][uses[v].pos as int]);
            }
        };
    };
    assert(leases_valid(leases, ranges2)) by {
        reveal(leases_valid);
        assert forall|k: int| #![trigger leases[k]] 0 <= k < leases.len() implies
            leases[k].range < ranges2.len() && ranges2[leases[k].range as int].direct by {
            assert(ranges2[leases[k].range as int].direct == ranges[leases[k].range as int].direct);
        };
    };
    lemma_issue_dual_arena(pre, post, s, r, b, x, w, f, m, l, tables);
    assert(sourced(uses2, ranges2)) by {
        reveal(sourced);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies if uses2[v].write {
            uses2[v].source is None
        } else {
            match uses2[v].source {
                Some(k) => k < v && uses2[k as int].write && uses2[k as int].fill
                    && uses2[k as int].range == uses2[v].range
                    && uses2[k as int].epoch == uses2[v].epoch,
                None => false,
            }
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
                match uses[v].source {
                    Some(k) => assert(uses2[k as int] == uses[k as int]),
                    None => {},
                }
            } else if !w {
                let k = ranges[x as int].written.unwrap() as int;
                assert(uses2[k] == uses[k]);
            }
        };
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies match ranges2[y].written {
            Some(k) => k < uses2.len() && uses2[k as int].write && uses2[k as int].fill
                && uses2[k as int].range == y
                && uses2[k as int].epoch == ranges2[y].epoch,
            None => true,
        } by {
            match ranges2[y].written {
                Some(k) => {
                    if k < u {
                        assert(uses2[k as int] == uses[k as int]);
                    }
                },
                None => {},
            }
        };
    };
    assert(stream_ordered(uses2)) by {
        reveal(stream_ordered);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses2[a], uses2[c]]
            0 <= a < c < uses2.len() && uses2[a].stream == uses2[c].stream implies uses2[a].pos < uses2[c].pos by {
            assert(uses2[a] == uses[a]);
            if c < u {
                assert(uses2[c] == uses[c]);
            }
        };
    };
    assert(uses_valid(uses2, ranges2, reported, leases)) by {
        reveal(uses_valid);
        reveal(leases_valid);
        reveal(leased);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies {
            &&& uses2[v].range < ranges.len()
            &&& match uses2[v].rank {
                Some(q) => q < reported.len() && uses2[v].batch >= 1,
                None => uses2[v].batch == 0,
            }
            &&& if ranges[uses2[v].range as int].direct {
                match uses2[v].lease {
                    Some(k) => k < leases.len() && leases[k as int].range == uses2[v].range
                        && leases[k as int].epoch == uses2[v].epoch,
                    None => false,
                }
            } else {
                uses2[v].lease is None
            }
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
            } else if ranges[x as int].direct {
                let k = l.unwrap() as int;
                assert(leases[k].live);
                assert(leases_valid(leases, ranges));
            }
        };
    };
    assert(points_placed(points, items2)) by {
        reveal(points_placed);
        assert forall|p: int| #![trigger points[p]] 0 <= p < points.len() implies
            items2[points[p].0 as int][points[p].1 as int] == Item::Record(p as usize) by {
            assert(items2[points[p].0 as int][points[p].1 as int] == items[points[p].0 as int][points[p].1 as int]);
        };
    };
    assert(covers_recorded(items2, points)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|p: int, t: int| #![trigger points[p].2[t]]
            0 <= p < points.len() && 0 <= t < n && t != points[p].0 implies
            points[p].2[t] as int == horizon_at(items2, points, points[p].0 as int, points[p].1 as int, t) by {
            assert(horizon_at(items2, points, points[p].0 as int, points[p].1 as int, t)
                == horizon_at(items, points, points[p].0 as int, points[p].1 as int, t));
        };
    };
    assert(horizons(items2, points, horizon)) by {
        reveal(horizons);
        assert forall|k: int, t: int| #![trigger horizon[k][t]] 0 <= k < n && 0 <= t < n implies
            horizon[k][t] as int == horizon_at(items2, points, k, items2[k].len() as int, t) by {
            if k == s as int {
                assert(items2[k][len] == Item::Use(u as usize));
                assert(horizon_at(items2, points, k, len + 1, t) == horizon_at(items2, points, k, len, t));
                assert(horizon_at(items2, points, k, len, t) == horizon_at(items, points, k, len, t));
            } else {
                assert(items2[k] == items[k]);
                assert(horizon_at(items2, points, k, items[k].len() as int, t) == horizon_at(items, points, k, items[k].len() as int, t));
            }
        };
    };
    assert(waits_passed(items2, passed, points)) by {
        reveal(waits_passed);
        reveal(shape);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed[k] implies
            match (#[trigger] items2[k][i]) {
                Item::Wait(q) => point_passed(points, passed, q as int),
                _ => true,
            } by {
            assert(items2[k][i] == items[k][i]);
            match items[k][i] {
                Item::Wait(q) => {},
                _ => {},
            }
        };
    };
    assert(ordered(uses2, passed, items2, points)) by {
        reveal(ordered);
        reveal(truth);
        reveal(completion);
        reveal(horizons);
        reveal(uses_valid);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses2[a], uses2[c]]
            0 <= a < c < uses2.len() && conflict(uses2, a, c) implies
            use_passed(uses2, passed, a) || (uses2[a].pos as int) < horizon_at(
                items2, points, uses2[c].stream as int, uses2[c].pos as int, uses2[a].stream as int) by {
            assert(uses2[a] == uses[a]);
            if c < u {
                assert(uses2[c] == uses[c]);
                assert(conflict(uses, a, c));
                assert(horizon_at(items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int)
                    == horizon_at(items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int));
            } else {
                // The order rule held when the use was issued.
                let ta = uses[a].stream as int;
                assert(c == u);
                assert(uses2[c] == use_);
                assert(uses[a].stream != s && uses[a].range == x && (uses[a].write || w));
                assert(pre.spec_known(s as int, a));
                assert(0 <= ta < n);
                assert(horizon_at(items2, points, s as int, len, ta) == horizon_at(items, points, s as int, len, ta));
                if (uses[a].pos as int) < horizon[s as int][ta] as int {
                    assert(horizon[s as int][ta] as int == horizon_at(items, points, s as int, len, ta));
                } else if ended(uses, observed, a) {
                    reveal(shape);
                    assert(observed[ta] <= passed[ta]);
                } else {
                    match uses[a].rank {
                        Some(q) => {
                            assert(uses[a].batch <= reported[q as int]);
                            assert(ended(uses, observed, a));
                        },
                        None => {},
                    }
                }
            }
        };
    };
    assert(completion(uses2, reported, observed)) by {
        reveal(completion);
        reveal(uses_valid);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() implies match uses2[v].rank {
            Some(q) => uses2[v].batch <= reported[q as int] ==> ended(uses2, observed, v),
            None => true,
        } by {
            if v < u {
                assert(uses2[v] == uses[v]);
            }
        };
    };
    assert(issued_after_remap(uses2, ranges2, observed)) by {
        reveal(issued_after_remap);
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies
            ranges2[y].remapped <= uses2.len() by {
            assert(ranges2[y].remapped == ranges[y].remapped);
        };
        assert forall|v: int| #![trigger uses2[v]]
            0 <= v < uses2.len() && ranges2[uses2[v].range as int].direct && !ended(uses2, observed, v) implies
            v >= ranges2[uses2[v].range as int].remapped by {
            if v < u {
                assert(uses2[v] == uses[v]);
            }
            assert(ranges2[uses2[v].range as int].remapped == ranges[uses2[v].range as int].remapped);
        };
    };
    assert(leased(uses2, ranges2, leases, observed)) by {
        reveal(leased);
        assert forall|v: int| #![trigger uses2[v]]
            0 <= v < uses2.len() && ranges2[uses2[v].range as int].direct && !ended(uses2, observed, v) implies
            leases[uses2[v].lease.unwrap() as int].live by {
            if v < u {
                assert(uses2[v] == uses[v]);
            }
        };
        assert forall|k: int| #![trigger leases[k]] 0 <= k < leases.len() && leases[k].live implies
            ranges2[leases[k].range as int].mapping != Mapping::Free
                && ranges2[leases[k].range as int].epoch == leases[k].epoch by {
            reveal(leases_valid);
        };
    };
    assert(tables_shape(items2, entry_streams, stream_has_entries, tbl, dtbl)) by {
        reveal(tables_shape);
    };
    assert(uses_tables_valid(uses2, stream_has_entries)) by {
        reveal(uses_tables_valid);
        assert forall|v: int| #![trigger uses2[v]] 0 <= v < uses2.len() && uses2[v].tables implies
            stream_has_entries[uses2[v].stream as int] by {
            if v < u {
                assert(uses2[v] == uses[v]);
            }
        };
    };
    assert(tbl_current(items2, twrites, entry_streams, tbl)) by {
        reveal(tbl_current);
        reveal(tables_shape);
        assert forall|e: int| #![trigger tbl[e]] 0 <= e < entry_streams.len() implies
            tbl[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, items2[entry_streams[e] as int].len() as int) by {
            let k = entry_streams[e] as int;
            if k == s as int {
                assert(items2[k][len] == Item::Use(u as usize));
                assert(tbl_at(items2, twrites, k, e, len + 1) == tbl_at(items2, twrites, k, e, len));
                assert(tbl_at(items2, twrites, k, e, len) == tbl_at(items, twrites, k, e, len));
            } else {
                assert(items2[k] == items[k]);
                assert(tbl_at(items2, twrites, k, e, items[k].len() as int)
                    == tbl_at(items, twrites, k, e, items[k].len() as int));
            }
        };
    };
    assert(dtbl_passed(items2, passed, twrites, entry_streams, dtbl)) by {
        reveal(dtbl_passed);
        reveal(tables_shape);
        reveal(shape);
        assert forall|e: int| #![trigger dtbl[e]] 0 <= e < entry_streams.len() implies
            dtbl[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, passed[entry_streams[e] as int] as int) by {
            let k = entry_streams[e] as int;
            assert(tbl_at(items2, twrites, k, e, passed[k] as int) == tbl_at(items, twrites, k, e, passed[k] as int));
        };
    };
    assert(entries_safe(uses2, items2, twrites, entry_streams, tbl, units, observed)) by {
        reveal(entries_safe);
        reveal(uses_placed);
        reveal(tables_shape);
        reveal(tbl_current);
        reveal(tbl_held);
        assert forall|a: int, e: int| #![trigger uses2[a], entry_streams[e]]
            0 <= a < uses2.len()
                && uses2[a].tables
                && !ended(uses2, observed, a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses2[a].stream implies {
                let slot = tbl_at(items2, twrites, uses2[a].stream as int, e, uses2[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units.len()
                        && units[unit as int].held
                        && units[unit as int].grown == slot.grown
                        && (tbl[e] == slot || a < units[unit as int].stamp),
                    None => true,
                }
            } by {
            if a < u {
                assert(uses2[a] == uses[a]);
                assert(tbl_at(items2, twrites, uses[a].stream as int, e, uses[a].pos as int)
                    == tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int));
            } else {
                assert(uses2[a] == use_);
                assert(tbl_at(items2, twrites, s as int, e, len) == tbl_at(items, twrites, s as int, e, len));
                assert(tbl_at(items, twrites, s as int, e, len) == tbl[e]);
            }
        };
    };
}

proof fn lemma_record(pre: DeviceModel, post: DeviceModel, s: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_record_refusal(s) is None,
        DeviceModel::spec_record(pre, post, s),
    ensures
        post.spec_model_inv(),
{
    let (items, passed, horizon) = (pre.spec_items(), pre.spec_passed(), pre.spec_horizon());
    let (uses, points) = (pre.spec_uses(), pre.spec_points());
    let (entry_streams, stream_has_entries, units, tbl, dtbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_stream_has_entries(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_dtbl(),
        pre.spec_twrites(),
    );
    let (items2, points2) = (post.spec_items(), post.spec_points());
    let n = items.len();
    let p = points.len() as int;
    let len = items[s as int].len() as int;
    reveal(bounded);

    lemma_horizon_append(items, uses, points, twrites, entry_streams, items2, points2, s as int, Item::Record(p as usize));
    lemma_tbl_append(items, uses, points, twrites, entry_streams, items2, twrites, s as int, Item::Record(p as usize));
    assert(bounded(items2, uses.len(), points2.len(), pre.spec_leases().len(), twrites.len())) by {
        assert forall|k: int| 0 <= k < n implies (#[trigger] items2[k]).len() < usize::MAX by {};
    };

    assert(shape(items2, passed, pre.spec_lost(), horizon, pre.spec_observed())) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed[k] <= items2[k].len() by {};
    };
    assert(items_named(items2, uses, points2, twrites, entry_streams)) by {
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < items2[k].len() implies
            match (#[trigger] items2[k][i]) {
                Item::Use(v) => v < uses.len() && uses[v as int].stream == k && uses[v as int].pos == i,
                Item::Record(q) => q < points2.len() && points2[q as int].0 == k && points2[q as int].1 == i,
                Item::Wait(q) => q < points2.len() && points2[q as int].0 != k,
                Item::Table(tw) => tw < twrites.len()
                    && twrites[tw as int].entry < entry_streams.len()
                    && entry_streams[twrites[tw as int].entry as int] == k,
            } by {
            if !(k == s && i == len) {
                assert(items2[k][i] == items[k][i]);
                match items[k][i] {
                    Item::Record(q) => assert(points2[q as int] == points[q as int]),
                    Item::Wait(q) => assert(points2[q as int] == points[q as int]),
                    _ => {},
                }
            }
        };
    };
    assert(uses_placed(uses, items2)) by {
        reveal(uses_placed);
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies
            items2[uses[v].stream as int][uses[v].pos as int] == Item::Use(v as usize) by {
            assert(items2[uses[v].stream as int][uses[v].pos as int] == items[uses[v].stream as int][uses[v].pos as int]);
        };
    };
    assert(points_placed(points2, items2)) by {
        reveal(points_placed);
        reveal(shape);
        assert forall|q: int| #![trigger points2[q]] 0 <= q < points2.len() implies {
            &&& points2[q].0 < items2.len()
            &&& points2[q].1 < items2[points2[q].0 as int].len()
            &&& items2[points2[q].0 as int][points2[q].1 as int] == Item::Record(q as usize)
            &&& points2[q].2.len() == items2.len()
            &&& points2[q].2[points2[q].0 as int] == points2[q].1
        } by {
            if q < p {
                assert(points2[q] == points[q]);
                assert(items2[points[q].0 as int][points[q].1 as int] == items[points[q].0 as int][points[q].1 as int]);
            }
        };
    };
    assert(covers_recorded(items2, points2)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        reveal(horizons);
        assert forall|q: int, t: int| #![trigger points2[q].2[t]]
            0 <= q < points2.len() && 0 <= t < n && t != points2[q].0 implies
            points2[q].2[t] as int == horizon_at(items2, points2, points2[q].0 as int, points2[q].1 as int, t) by {
            if q < p {
                assert(points2[q] == points[q]);
                assert(horizon_at(items2, points2, points[q].0 as int, points[q].1 as int, t)
                    == horizon_at(items, points, points[q].0 as int, points[q].1 as int, t));
            } else {
                assert(points2[q].2[t] == horizon[s as int][t]);
                assert(horizon_at(items2, points2, s as int, len, t) == horizon_at(items, points, s as int, len, t));
            }
        };
    };
    assert(horizons(items2, points2, horizon)) by {
        reveal(horizons);
        assert forall|k: int, t: int| #![trigger horizon[k][t]] 0 <= k < n && 0 <= t < n implies
            horizon[k][t] as int == horizon_at(items2, points2, k, items2[k].len() as int, t) by {
            if k == s as int {
                assert(items2[k][len] == Item::Record(p as usize));
                assert(horizon_at(items2, points2, k, len + 1, t) == horizon_at(items2, points2, k, len, t));
                assert(horizon_at(items2, points2, k, len, t) == horizon_at(items, points, k, len, t));
            } else {
                assert(items2[k] == items[k]);
                assert(horizon_at(items2, points2, k, items[k].len() as int, t) == horizon_at(items, points, k, items[k].len() as int, t));
            }
        };
    };
    assert(waits_passed(items2, passed, points2)) by {
        reveal(waits_passed);
        reveal(shape);
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed[k] implies
            match (#[trigger] items2[k][i]) {
                Item::Wait(q) => point_passed(points2, passed, q as int),
                _ => true,
            } by {
            assert(items2[k][i] == items[k][i]);
            match items[k][i] {
                Item::Wait(q) => assert(points2[q as int] == points[q as int]),
                _ => {},
            }
        };
    };
    assert(covers_passed(points2, passed)) by {
        reveal(covers_passed);
        reveal(covers_recorded);
        reveal(points_placed);
        reveal(shape);
        assert forall|q: int, t: int| #![trigger points2[q].2[t]]
            0 <= q < points2.len() && 0 <= t < passed.len() && point_passed(points2, passed, q) implies
            points2[q].2[t] <= passed[t] by {
            if q < p {
                assert(points2[q] == points[q]);
            } else {
                assert(points2[q].0 == s && points2[q].1 as int == len);
                assert(passed[s as int] <= len);
            }
        };
    };
    assert(ordered(uses, passed, items2, points2)) by {
        reveal(ordered);
        reveal(truth);
        reveal(completion);
        reveal(horizons);
        reveal(uses_valid);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses[a], uses[c]]
            0 <= a < c < uses.len() && conflict(uses, a, c) implies
            use_passed(uses, passed, a) || (uses[a].pos as int) < horizon_at(
                items2, points2, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int) by {
            assert(horizon_at(items2, points2, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int)
                == horizon_at(items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int));
        };
    };
    assert(tables_shape(items2, entry_streams, stream_has_entries, tbl, dtbl)) by {
        reveal(tables_shape);
    };
    assert(tbl_current(items2, twrites, entry_streams, tbl)) by {
        reveal(tbl_current);
        reveal(tables_shape);
        assert forall|e: int| #![trigger tbl[e]] 0 <= e < entry_streams.len() implies
            tbl[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, items2[entry_streams[e] as int].len() as int) by {
            let k = entry_streams[e] as int;
            if k == s as int {
                assert(items2[k][len] == Item::Record(p as usize));
                assert(tbl_at(items2, twrites, k, e, len + 1) == tbl_at(items2, twrites, k, e, len));
                assert(tbl_at(items2, twrites, k, e, len) == tbl_at(items, twrites, k, e, len));
            } else {
                assert(items2[k] == items[k]);
                assert(tbl_at(items2, twrites, k, e, items[k].len() as int)
                    == tbl_at(items, twrites, k, e, items[k].len() as int));
            }
        };
    };
    assert(dtbl_passed(items2, passed, twrites, entry_streams, dtbl)) by {
        reveal(dtbl_passed);
        reveal(tables_shape);
        reveal(shape);
        assert forall|e: int| #![trigger dtbl[e]] 0 <= e < entry_streams.len() implies
            dtbl[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, passed[entry_streams[e] as int] as int) by {
            let k = entry_streams[e] as int;
            assert(tbl_at(items2, twrites, k, e, passed[k] as int) == tbl_at(items, twrites, k, e, passed[k] as int));
        };
    };
    assert(entries_safe(uses, items2, twrites, entry_streams, tbl, units, pre.spec_observed())) by {
        reveal(entries_safe);
        reveal(uses_placed);
        assert forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, pre.spec_observed(), a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses[a].stream implies {
                let slot = tbl_at(items2, twrites, uses[a].stream as int, e, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units.len()
                        && units[unit as int].held
                        && units[unit as int].grown == slot.grown
                        && (tbl[e] == slot || a < units[unit as int].stamp),
                    None => true,
                }
            } by {
            assert(tbl_at(items2, twrites, uses[a].stream as int, e, uses[a].pos as int)
                == tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int));
        };
    };
}

proof fn lemma_wait(pre: DeviceModel, post: DeviceModel, s: usize, p: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_wait_refusal(s, p) is None,
        DeviceModel::spec_wait(pre, post, s, p),
    ensures
        post.spec_model_inv(),
{
    let (items, passed, horizon) = (pre.spec_items(), pre.spec_passed(), pre.spec_horizon());
    let (uses, points) = (pre.spec_uses(), pre.spec_points());
    let (entry_streams, stream_has_entries, units, tbl, dtbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_stream_has_entries(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_dtbl(),
        pre.spec_twrites(),
    );
    let (items2, horizon2) = (post.spec_items(), post.spec_horizon());
    let n = items.len();
    let len = items[s as int].len() as int;
    reveal(bounded);

    lemma_horizon_append(items, uses, points, twrites, entry_streams, items2, points, s as int, Item::Wait(p));
    lemma_tbl_append(items, uses, points, twrites, entry_streams, items2, twrites, s as int, Item::Wait(p));
    assert(bounded(items2, uses.len(), points.len(), pre.spec_leases().len(), twrites.len())) by {
        assert forall|k: int| 0 <= k < n implies (#[trigger] items2[k]).len() < usize::MAX by {};
    };

    assert(shape(items2, passed, pre.spec_lost(), horizon2, pre.spec_observed())) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed[k] <= items2[k].len() by {};
        assert forall|k: int| 0 <= k < n implies (#[trigger] horizon2[k]).len() == n by {};
    };
    assert(items_named(items2, uses, points, twrites, entry_streams)) by {
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < items2[k].len() implies
            match (#[trigger] items2[k][i]) {
                Item::Use(v) => v < uses.len() && uses[v as int].stream == k && uses[v as int].pos == i,
                Item::Record(q) => q < points.len() && points[q as int].0 == k && points[q as int].1 == i,
                Item::Wait(q) => q < points.len() && points[q as int].0 != k,
                Item::Table(tw) => tw < twrites.len()
                    && twrites[tw as int].entry < entry_streams.len()
                    && entry_streams[twrites[tw as int].entry as int] == k,
            } by {
            if !(k == s && i == len) {
                assert(items2[k][i] == items[k][i]);
            }
        };
    };
    assert(uses_placed(uses, items2)) by {
        reveal(uses_placed);
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies
            items2[uses[v].stream as int][uses[v].pos as int] == Item::Use(v as usize) by {
            assert(items2[uses[v].stream as int][uses[v].pos as int] == items[uses[v].stream as int][uses[v].pos as int]);
        };
    };
    assert(points_placed(points, items2)) by {
        reveal(points_placed);
        assert forall|q: int| #![trigger points[q]] 0 <= q < points.len() implies
            items2[points[q].0 as int][points[q].1 as int] == Item::Record(q as usize) by {
            assert(items2[points[q].0 as int][points[q].1 as int] == items[points[q].0 as int][points[q].1 as int]);
        };
    };
    assert(covers_recorded(items2, points)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|q: int, t: int| #![trigger points[q].2[t]]
            0 <= q < points.len() && 0 <= t < n && t != points[q].0 implies
            points[q].2[t] as int == horizon_at(items2, points, points[q].0 as int, points[q].1 as int, t) by {
            assert(horizon_at(items2, points, points[q].0 as int, points[q].1 as int, t)
                == horizon_at(items, points, points[q].0 as int, points[q].1 as int, t));
        };
    };
    assert(horizons(items2, points, horizon2)) by {
        reveal(horizons);
        assert forall|k: int, t: int| #![trigger horizon2[k][t]] 0 <= k < n && 0 <= t < n implies
            horizon2[k][t] as int == horizon_at(items2, points, k, items2[k].len() as int, t) by {
            if k == s as int {
                assert(items2[k][len] == Item::Wait(p));
                assert(horizon_at(items2, points, k, len, t) == horizon_at(items, points, k, len, t));
                let cover = pre.spec_points()[p as int].2;
                let raised = Seq::new(
                    pre.spec_streams() as nat,
                    |j: int| spec_max(pre.spec_horizon()[s as int][j] as int, cover[j] as int) as usize,
                );
                reveal(shape);
                assert(horizon2 == pre.spec_horizon().update(s as int, raised));
                assert(horizon2[k] == raised);
                assert(raised[t] == spec_max(horizon[k][t] as int, points[p as int].2[t] as int) as usize);
                assert(horizon2[k][t] as int == spec_max(horizon[k][t] as int, points[p as int].2[t] as int));
            } else {
                assert(items2[k] == items[k]);
                assert(horizon2[k] == horizon[k]);
                assert(horizon_at(items2, points, k, items[k].len() as int, t) == horizon_at(items, points, k, items[k].len() as int, t));
            }
        };
    };
    assert(waits_passed(items2, passed, points)) by {
        reveal(waits_passed);
        reveal(shape);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed[k] implies
            match (#[trigger] items2[k][i]) {
                Item::Wait(q) => point_passed(points, passed, q as int),
                _ => true,
            } by {
            assert(items2[k][i] == items[k][i]);
            match items[k][i] {
                Item::Wait(q) => {},
                _ => {},
            }
        };
    };
    assert(ordered(uses, passed, items2, points)) by {
        reveal(ordered);
        reveal(truth);
        reveal(completion);
        reveal(horizons);
        reveal(uses_valid);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses[a], uses[c]]
            0 <= a < c < uses.len() && conflict(uses, a, c) implies
            use_passed(uses, passed, a) || (uses[a].pos as int) < horizon_at(
                items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int) by {
            assert(horizon_at(items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int)
                == horizon_at(items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int));
        };
    };
    assert(tables_shape(items2, entry_streams, stream_has_entries, tbl, dtbl)) by {
        reveal(tables_shape);
    };
    assert(tbl_current(items2, twrites, entry_streams, tbl)) by {
        reveal(tbl_current);
        reveal(tables_shape);
        assert forall|e: int| #![trigger tbl[e]] 0 <= e < entry_streams.len() implies
            tbl[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, items2[entry_streams[e] as int].len() as int) by {
            let k = entry_streams[e] as int;
            if k == s as int {
                assert(items2[k][len] == Item::Wait(p));
                assert(tbl_at(items2, twrites, k, e, len + 1) == tbl_at(items2, twrites, k, e, len));
                assert(tbl_at(items2, twrites, k, e, len) == tbl_at(items, twrites, k, e, len));
            } else {
                assert(items2[k] == items[k]);
                assert(tbl_at(items2, twrites, k, e, items[k].len() as int)
                    == tbl_at(items, twrites, k, e, items[k].len() as int));
            }
        };
    };
    assert(dtbl_passed(items2, passed, twrites, entry_streams, dtbl)) by {
        reveal(dtbl_passed);
        reveal(tables_shape);
        reveal(shape);
        assert forall|e: int| #![trigger dtbl[e]] 0 <= e < entry_streams.len() implies
            dtbl[e] == tbl_at(items2, twrites, entry_streams[e] as int, e, passed[entry_streams[e] as int] as int) by {
            let k = entry_streams[e] as int;
            assert(tbl_at(items2, twrites, k, e, passed[k] as int) == tbl_at(items, twrites, k, e, passed[k] as int));
        };
    };
    assert(entries_safe(uses, items2, twrites, entry_streams, tbl, units, pre.spec_observed())) by {
        reveal(entries_safe);
        reveal(uses_placed);
        assert forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, pre.spec_observed(), a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses[a].stream implies {
                let slot = tbl_at(items2, twrites, uses[a].stream as int, e, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units.len()
                        && units[unit as int].held
                        && units[unit as int].grown == slot.grown
                        && (tbl[e] == slot || a < units[unit as int].stamp),
                    None => true,
                }
            } by {
            assert(tbl_at(items2, twrites, uses[a].stream as int, e, uses[a].pos as int)
                == tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int));
        };
    };
}

proof fn lemma_pass(pre: DeviceModel, post: DeviceModel, s: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_pass_refusal(s) is None,
        DeviceModel::spec_pass(pre, post, s),
    ensures
        post.spec_model_inv(),
{
    let (items, passed, observed) = (pre.spec_items(), pre.spec_passed(), pre.spec_observed());
    let (uses, points) = (pre.spec_uses(), pre.spec_points());
    let (entry_streams, stream_has_entries, units, tbl, dtbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_stream_has_entries(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_dtbl(),
        pre.spec_twrites(),
    );
    let (passed2, dtbl2) = (post.spec_passed(), post.spec_dtbl());
    let n = items.len();
    let at = passed[s as int] as int;
    reveal(bounded);
    reveal(shape);
    assert(at < items[s as int].len() && items[s as int].len() < usize::MAX);
    assert(passed2[s as int] as int == at + 1);
    assert forall|k: int| 0 <= k < n implies #[trigger] passed2[k] >= passed[k] by {};

    assert(shape(items, passed2, pre.spec_lost(), pre.spec_horizon(), observed)) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed2[k] <= items[k].len() by {};
    };
    assert(waits_passed(items, passed2, points)) by {
        reveal(waits_passed);
        reveal(shape);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed2[k] implies
            match (#[trigger] items[k][i]) {
                Item::Wait(q) => point_passed(points, passed2, q as int),
                _ => true,
            } by {
            match items[k][i] {
                Item::Wait(q) => {
                    if !(k == s as int && i == at) {
                        assert(point_passed(points, passed, q as int));
                    }
                },
                _ => {},
            }
        };
    };
    assert(covers_passed(points, passed2)) by {
        reveal(covers_passed);
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|q: int, t: int| #![trigger points[q].2[t]]
            0 <= q < points.len() && 0 <= t < passed2.len() && point_passed(points, passed2, q) implies
            points[q].2[t] <= passed2[t] by {
            if !point_passed(points, passed, q) {
                // The point passed now: it is the item at `at` of `s`.
                assert(points[q].0 == s && points[q].1 == at);
                if t != s as int {
                    lemma_horizon_passed(items, uses, points, twrites, entry_streams, passed, s as int, at, t);
                }
            }
        };
    };
    assert(truth(observed, passed2)) by {
        reveal(truth);
        assert forall|t: int| #![trigger observed[t]] 0 <= t < observed.len() implies observed[t] <= passed2[t] by {};
    };
    assert(ordered(uses, passed2, items, points)) by {
        reveal(ordered);
        reveal(truth);
        reveal(completion);
        reveal(horizons);
        reveal(uses_valid);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses[a], uses[c]]
            0 <= a < c < uses.len() && conflict(uses, a, c) implies
            use_passed(uses, passed2, a) || (uses[a].pos as int) < horizon_at(
                items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int) by {};
    };
    assert(tables_shape(items, entry_streams, stream_has_entries, tbl, dtbl2)) by {
        reveal(tables_shape);
    };
    assert(dtbl_passed(items, passed2, twrites, entry_streams, dtbl2)) by {
        reveal(dtbl_passed);
        reveal(tables_shape);
        reveal(items_named);
        assert forall|e: int| #![trigger dtbl2[e]] 0 <= e < entry_streams.len() implies
            dtbl2[e] == tbl_at(items, twrites, entry_streams[e] as int, e, passed2[entry_streams[e] as int] as int) by {
            let k = entry_streams[e] as int;
            if k == s as int {
                match items[s as int][at] {
                    Item::Table(tw) => {
                        let w = twrites[tw as int];
                        assert(dtbl2 == dtbl.update(w.entry as int, TableSlot { unit: w.unit, grown: w.grown }));
                        if w.entry as int == e {
                            assert(dtbl2[e] == TableSlot { unit: w.unit, grown: w.grown });
                        } else {
                            assert(dtbl2[e] == dtbl[e]);
                        }
                    },
                    _ => {
                        assert(dtbl2[e] == dtbl[e]);
                    },
                }
            } else {
                match items[s as int][at] {
                    Item::Table(tw) => {
                        let w = twrites[tw as int];
                        assert(entry_streams[w.entry as int] == s);
                        assert(w.entry as int != e);
                        assert(dtbl2[e] == dtbl[e]);
                    },
                    _ => {
                        assert(dtbl2[e] == dtbl[e]);
                    },
                }
            }
        };
    };
    assert(table_overwrite_after_leased(uses, pre.spec_ranges(), passed2)) by {
        reveal(table_overwrite_after_leased);
        assert forall|r: int, u: int| #![trigger uses[r], uses[u]]
            0 <= r < u < uses.len()
                && pre.spec_ranges()[uses[u].range as int].table_slot
                && uses[u].range == uses[r].range
                && uses[u].write
                && uses[r].lease != uses[u].lease implies
            use_passed(uses, passed2, r) by {
            assert(use_passed(uses, passed, r));
            assert(passed[uses[r].stream as int] <= passed2[uses[r].stream as int]);
        };
    };
    assert(!post.spec_fault()) by {
        reveal(items_named);
        reveal(truth);
        reveal(dtbl_passed);
        reveal(entries_safe);
        match items[s as int][at] {
            Item::Use(u) => {
                if uses[u as int].tables {
                    assert(uses[u as int].stream == s && uses[u as int].pos == at);
                    assert(observed[s as int] <= passed[s as int]);
                    assert(!ended(uses, observed, u as int));
                    assert forall|e: int|
                        0 <= e < entry_streams.len() && entry_streams[e] == s implies
                        match dtbl[e].unit {
                            Some(unit) => units[unit as int].held && units[unit as int].grown == dtbl[e].grown,
                            None => true,
                        } by {
                        assert(dtbl[e] == tbl_at(items, twrites, s as int, e, at));
                    };
                }
            },
            _ => {},
        }
    };
}

proof fn lemma_observe(pre: DeviceModel, post: DeviceModel, p: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_observe_refusal(p) is None,
        DeviceModel::spec_observe(pre, post, p),
    ensures
        post.spec_model_inv(),
{
    let (items, passed, observed) = (pre.spec_items(), pre.spec_passed(), pre.spec_observed());
    let (uses, points, ranges, leases) = (pre.spec_uses(), pre.spec_points(), pre.spec_ranges(), pre.spec_leases());
    let (entry_streams, units, tbl, twrites) = (pre.spec_entry_streams(), pre.spec_units(), pre.spec_tbl(), pre.spec_twrites());
    let observed2 = post.spec_observed();
    let n = items.len();
    reveal(shape);
    reveal(points_placed);
    reveal(covers_passed);
    reveal(truth);
    reveal(completion);
    reveal(leased);
    assert(observed2.len() == n);
    assert(truth(observed2, passed)) by {
        assert forall|t: int| #![trigger observed2[t]] 0 <= t < observed2.len() implies observed2[t] <= passed[t] by {
            assert(points[p as int].2[t] <= passed[t]);
        };
    };
    assert(completion(uses, pre.spec_reported(), observed2)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies match uses[v].rank {
            Some(q) => uses[v].batch <= pre.spec_reported()[q as int] ==> ended(uses, observed2, v),
            None => true,
        } by {
            reveal(uses_placed);
            assert(observed2[uses[v].stream as int] >= observed[uses[v].stream as int]);
        };
    };
    assert(issued_after_remap(uses, ranges, observed2)) by {
        reveal(issued_after_remap);
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges[uses[v].range as int].direct && !ended(uses, observed2, v) implies
            v >= ranges[uses[v].range as int].remapped by {
            reveal(uses_placed);
            assert(observed2[uses[v].stream as int] >= observed[uses[v].stream as int]);
        };
    };
    assert(leased(uses, ranges, leases, observed2)) by {
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges[uses[v].range as int].direct && !ended(uses, observed2, v) implies
            leases[uses[v].lease.unwrap() as int].live by {
            reveal(uses_placed);
            assert(observed2[uses[v].stream as int] >= observed[uses[v].stream as int]);
        };
    };
    assert(entries_safe(uses, items, twrites, entry_streams, tbl, units, observed2)) by {
        reveal(entries_safe);
        reveal(uses_placed);
        assert forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, observed2, a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses[a].stream implies {
                let slot = tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units.len()
                        && units[unit as int].held
                        && units[unit as int].grown == slot.grown
                        && (tbl[e] == slot || a < units[unit as int].stamp),
                    None => true,
                }
            } by {
            assert(observed2[uses[a].stream as int] >= observed[uses[a].stream as int]);
            assert(!ended(uses, observed, a));
        };
    };
}

proof fn lemma_report(pre: DeviceModel, post: DeviceModel, r: usize, n: u64)
    requires
        pre.spec_model_inv(),
        pre.spec_report_refusal(r, n) is None,
        DeviceModel::spec_report(pre, post, r, n),
    ensures
        post.spec_model_inv(),
{
    let (uses, observed, reported) = (pre.spec_uses(), pre.spec_observed(), pre.spec_reported());
    let reported2 = post.spec_reported();
    reveal(uses_valid);
    reveal(completion);
    assert(uses_valid(uses, pre.spec_ranges(), reported2, pre.spec_leases()));
    assert(completion(uses, reported2, observed)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies match uses[v].rank {
            Some(q) => uses[v].batch <= reported2[q as int] ==> ended(uses, observed, v),
            None => true,
        } by {
            match uses[v].rank {
                Some(q) => {
                    if q == r && uses[v].batch <= reported2[q as int] && uses[v].batch > reported[q as int] {
                        assert(pre.spec_ended(v));
                    }
                },
                None => {},
            }
        };
    };
}

proof fn lemma_grant(pre: DeviceModel, post: DeviceModel, x: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_grant_refusal(x) is None,
        DeviceModel::spec_grant(pre, post, x),
    ensures
        post.spec_model_inv(),
{
    let (uses, ranges, leases, observed) = (pre.spec_uses(), pre.spec_ranges(), pre.spec_leases(), pre.spec_observed());
    let leases2 = post.spec_leases();
    reveal(uses_valid);
    reveal(leases_valid);
    reveal(leased);
    assert(bounded(pre.spec_items(), uses.len(), pre.spec_points().len(), leases2.len(), pre.spec_twrites().len())) by {
        reveal(bounded);
    };
    assert(uses_valid(uses, ranges, pre.spec_reported(), leases2)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() && ranges[uses[v].range as int].direct implies
            match uses[v].lease {
                Some(k) => k < leases2.len() && leases2[k as int].range == uses[v].range
                    && leases2[k as int].epoch == uses[v].epoch,
                None => false,
            } by {
            match uses[v].lease {
                Some(k) => assert(leases2[k as int] == leases[k as int]),
                None => {},
            }
        };
    };
    assert(leases_valid(leases2, ranges)) by {
        assert forall|k: int| #![trigger leases2[k]] 0 <= k < leases2.len() implies
            leases2[k].range < ranges.len() && ranges[leases2[k].range as int].direct by {
            if k < leases.len() {
                assert(leases2[k] == leases[k]);
            }
        };
    };
    assert(leased(uses, ranges, leases2, observed)) by {
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges[uses[v].range as int].direct && !ended(uses, observed, v) implies
            leases2[uses[v].lease.unwrap() as int].live by {
            assert(leases2[uses[v].lease.unwrap() as int] == leases[uses[v].lease.unwrap() as int]);
        };
        assert forall|k: int| #![trigger leases2[k]] 0 <= k < leases2.len() && leases2[k].live implies
            ranges[leases2[k].range as int].mapping != Mapping::Free
                && ranges[leases2[k].range as int].epoch == leases2[k].epoch by {
            if k < leases.len() {
                assert(leases2[k] == leases[k]);
            }
        };
    };
}

proof fn lemma_return(pre: DeviceModel, post: DeviceModel, l: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_return_refusal(l) is None,
        DeviceModel::spec_return(pre, post, l),
    ensures
        post.spec_model_inv(),
{
    let (uses, ranges, leases, observed) = (pre.spec_uses(), pre.spec_ranges(), pre.spec_leases(), pre.spec_observed());
    let leases2 = post.spec_leases();
    reveal(uses_valid);
    reveal(leases_valid);
    reveal(leased);
    assert(uses_valid(uses, ranges, pre.spec_reported(), leases2)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() && ranges[uses[v].range as int].direct implies
            match uses[v].lease {
                Some(k) => k < leases2.len() && leases2[k as int].range == uses[v].range
                    && leases2[k as int].epoch == uses[v].epoch,
                None => false,
            } by {};
    };
    assert(leases_valid(leases2, ranges)) by {
        assert forall|k: int| #![trigger leases2[k]] 0 <= k < leases2.len() implies
            leases2[k].range < ranges.len() && ranges[leases2[k].range as int].direct by {
            assert(leases2[k].range == leases[k].range);
        };
    };
    assert(leased(uses, ranges, leases2, observed)) by {
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges[uses[v].range as int].direct && !ended(uses, observed, v) implies
            leases2[uses[v].lease.unwrap() as int].live by {
            if uses[v].lease == Some(l) {
                assert(pre.spec_ended(v));
            }
        };
        assert forall|k: int| #![trigger leases2[k]] 0 <= k < leases2.len() && leases2[k].live implies
            ranges[leases2[k].range as int].mapping != Mapping::Free
                && ranges[leases2[k].range as int].epoch == leases2[k].epoch by {
            assert(leases[k].live);
        };
    };
}

/// The invariant after range `x` changed to `mapping` under `epoch`: a change that frees the
/// range or changes its mapping leaves no live lease of it.
/// The invariant after range `x` became `range` (`Map`, `Release`, `Unmap`, `Place`): it keeps
/// whether it is directly addressed; a page stays mapped; a change that frees a direct range or
/// changes its mapping leaves no live lease of it; and a range whose mapping or placement changes
/// is unwritten for it; a range whose backing is replaced in place (`Remap`) has no unended use
/// and records the uses issued so far.
proof fn lemma_remap(pre: DeviceModel, post: DeviceModel, x: usize, range: RangeRecord)
    requires
        pre.spec_model_inv(),
        x < pre.spec_ranges().len(),
        range.direct == pre.spec_ranges()[x as int].direct,
        range.read_only == pre.spec_ranges()[x as int].read_only,
        range.guard == pre.spec_ranges()[x as int].guard,
        range.table_slot == pre.spec_ranges()[x as int].table_slot,
        !range.direct ==> range.mapping == Mapping::Owned,
        range.guard ==> range.mapping == Mapping::Free,
        range.epoch == pre.spec_ranges()[x as int].epoch ==> range.written == pre.spec_ranges()[x as int].written,
        range.epoch != pre.spec_ranges()[x as int].epoch ==> range.written is None,
        range.direct && (range.mapping == Mapping::Free || range.epoch != pre.spec_ranges()[x as int].epoch) ==>
            forall|l: int| 0 <= l < pre.spec_leases().len() && pre.spec_leases()[l].range == x ==>
                !pre.spec_leases()[l].live,
        range.remapped == pre.spec_ranges()[x as int].remapped || {
            &&& range.remapped == pre.spec_uses().len()
            &&& forall|u: int| #![trigger pre.spec_uses()[u]]
                0 <= u < pre.spec_uses().len() && pre.spec_uses()[u].range == x ==> pre.spec_ended(u)
        },
        DeviceModel::spec_remapped(pre, post, x, range),
    ensures
        post.spec_model_inv(),
{
    let (uses, ranges, leases, observed) = (pre.spec_uses(), pre.spec_ranges(), pre.spec_leases(), pre.spec_observed());
    let ranges2 = post.spec_ranges();
    reveal(uses_valid);
    reveal(leases_valid);
    reveal(ranges_valid);
    reveal(leased);
    reveal(sourced);
    assert forall|y: int| 0 <= y < ranges.len() implies {
        &&& (#[trigger] ranges2[y]).direct == ranges[y].direct
        &&& ranges2[y].read_only == ranges[y].read_only
        &&& ranges2[y].guard == ranges[y].guard
        &&& ranges2[y].table_slot == ranges[y].table_slot
    } by {};
    assert(uses_valid(uses, ranges2, pre.spec_reported(), leases)) by {
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies
            ranges2[uses[v].range as int].direct == ranges[uses[v].range as int].direct by {};
    };
    assert(leases_valid(leases, ranges2)) by {
        assert forall|k: int| #![trigger leases[k]] 0 <= k < leases.len() implies
            ranges2[leases[k].range as int].direct by {};
    };
    assert(ranges_valid(ranges2)) by {
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies {
            &&& (!ranges2[y].direct ==> ranges2[y].mapping == Mapping::Owned)
            &&& (ranges2[y].guard ==> ranges2[y].direct && ranges2[y].mapping == Mapping::Free)
            &&& (ranges2[y].table_slot ==> ranges2[y].direct)
        } by {};
    };
    assert(no_ro_writes(uses, ranges2)) by {
        reveal(no_ro_writes);
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies {
            &&& !ranges2[uses[v].range as int].guard
            &&& (ranges2[uses[v].range as int].read_only ==> !uses[v].write)
        } by {};
    };
    assert(table_overwrite_after_leased(uses, ranges2, pre.spec_passed())) by {
        reveal(table_overwrite_after_leased);
        assert forall|r: int, v: int| #![trigger uses[r], uses[v]]
            0 <= r < v < uses.len()
                && ranges2[uses[v].range as int].table_slot
                && uses[v].range == uses[r].range
                && uses[v].write
                && uses[r].lease != uses[v].lease implies
            use_passed(uses, pre.spec_passed(), r) by {};
    };
    assert(leased(uses, ranges2, leases, observed)) by {
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges2[uses[v].range as int].direct && !ended(uses, observed, v) implies
            leases[uses[v].lease.unwrap() as int].live by {
            assert(ranges[uses[v].range as int].direct);
        };
        assert forall|k: int| #![trigger leases[k]] 0 <= k < leases.len() && leases[k].live implies
            ranges2[leases[k].range as int].mapping != Mapping::Free
                && ranges2[leases[k].range as int].epoch == leases[k].epoch by {
            assert(ranges[leases[k].range as int].direct);
        };
    };
    assert(issued_after_remap(uses, ranges2, observed)) by {
        reveal(issued_after_remap);
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies
            ranges2[y].remapped <= uses.len() by {};
        assert forall|v: int| #![trigger uses[v]]
            0 <= v < uses.len() && ranges2[uses[v].range as int].direct && !ended(uses, observed, v) implies
            v >= ranges2[uses[v].range as int].remapped by {
            assert(ranges[uses[v].range as int].direct);
        };
    };
    assert(sourced(uses, ranges2)) by {
        assert forall|y: int| #![trigger ranges2[y]] 0 <= y < ranges2.len() implies match ranges2[y].written {
            Some(w) => w < uses.len() && uses[w as int].write && uses[w as int].fill
                && uses[w as int].range == y
                && uses[w as int].epoch == ranges2[y].epoch,
            None => true,
        } by {};
    };
}

proof fn lemma_set_entry(pre: DeviceModel, post: DeviceModel, e: usize, u: Option<usize>)
    requires
        pre.spec_model_inv(),
        pre.spec_set_entry_refusal(e, u) is None,
        DeviceModel::spec_set_entry(pre, post, e, u),
    ensures
        post.spec_model_inv(),
{
    let (items, passed, horizon, observed) = (pre.spec_items(), pre.spec_passed(), pre.spec_horizon(), pre.spec_observed());
    let (uses, points) = (pre.spec_uses(), pre.spec_points());
    let (entry_streams, stream_has_entries, units, tbl, dtbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_stream_has_entries(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_dtbl(),
        pre.spec_twrites(),
    );
    let (items2, twrites2, tbl2, units2) = (post.spec_items(), post.spec_twrites(), post.spec_tbl(), post.spec_units());
    let n = items.len();
    reveal(tables_shape);
    let s = entry_streams[e as int];
    let len = items[s as int].len() as int;
    let tw = twrites.len() as int;
    reveal(bounded);

    lemma_horizon_append(items, uses, points, twrites, entry_streams, items2, points, s as int, Item::Table(tw as usize));
    lemma_tbl_append(items, uses, points, twrites, entry_streams, items2, twrites2, s as int, Item::Table(tw as usize));

    assert(bounded(items2, uses.len(), points.len(), pre.spec_leases().len(), twrites2.len())) by {
        assert forall|k: int| 0 <= k < n implies (#[trigger] items2[k]).len() < usize::MAX by {};
    };
    assert(shape(items2, passed, pre.spec_lost(), horizon, observed)) by {
        reveal(shape);
        assert forall|k: int| 0 <= k < n implies #[trigger] passed[k] <= items2[k].len() by {};
    };
    assert(items_named(items2, uses, points, twrites2, entry_streams)) by {
        reveal(items_named);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < items2[k].len() implies
            match (#[trigger] items2[k][i]) {
                Item::Use(v) => v < uses.len() && uses[v as int].stream == k && uses[v as int].pos == i,
                Item::Record(q) => q < points.len() && points[q as int].0 == k && points[q as int].1 == i,
                Item::Wait(q) => q < points.len() && points[q as int].0 != k,
                Item::Table(id) => id < twrites2.len()
                    && twrites2[id as int].entry < entry_streams.len()
                    && entry_streams[twrites2[id as int].entry as int] == k,
            } by {
            if !(k == s && i == len) {
                assert(items2[k][i] == items[k][i]);
                match items[k][i] {
                    Item::Table(id) => assert(twrites2[id as int] == twrites[id as int]),
                    _ => {},
                }
            }
        };
    };
    assert(uses_placed(uses, items2)) by {
        reveal(uses_placed);
        assert forall|v: int| #![trigger uses[v]] 0 <= v < uses.len() implies
            items2[uses[v].stream as int][uses[v].pos as int] == Item::Use(v as usize) by {
            assert(items2[uses[v].stream as int][uses[v].pos as int] == items[uses[v].stream as int][uses[v].pos as int]);
        };
    };
    assert(points_placed(points, items2)) by {
        reveal(points_placed);
        assert forall|q: int| #![trigger points[q]] 0 <= q < points.len() implies
            items2[points[q].0 as int][points[q].1 as int] == Item::Record(q as usize) by {
            assert(items2[points[q].0 as int][points[q].1 as int] == items[points[q].0 as int][points[q].1 as int]);
        };
    };
    assert(covers_recorded(items2, points)) by {
        reveal(covers_recorded);
        reveal(points_placed);
        assert forall|q: int, t: int| #![trigger points[q].2[t]]
            0 <= q < points.len() && 0 <= t < n && t != points[q].0 implies
            points[q].2[t] as int == horizon_at(items2, points, points[q].0 as int, points[q].1 as int, t) by {
            assert(horizon_at(items2, points, points[q].0 as int, points[q].1 as int, t)
                == horizon_at(items, points, points[q].0 as int, points[q].1 as int, t));
        };
    };
    assert(horizons(items2, points, horizon)) by {
        reveal(horizons);
        assert forall|k: int, t: int| #![trigger horizon[k][t]] 0 <= k < n && 0 <= t < n implies
            horizon[k][t] as int == horizon_at(items2, points, k, items2[k].len() as int, t) by {
            if k == s as int {
                assert(items2[k][len] == Item::Table(tw as usize));
                assert(horizon_at(items2, points, k, len + 1, t) == horizon_at(items2, points, k, len, t));
                assert(horizon_at(items2, points, k, len, t) == horizon_at(items, points, k, len, t));
            } else {
                assert(items2[k] == items[k]);
                assert(horizon_at(items2, points, k, items[k].len() as int, t)
                    == horizon_at(items, points, k, items[k].len() as int, t));
            }
        };
    };
    assert(waits_passed(items2, passed, points)) by {
        reveal(waits_passed);
        reveal(shape);
        assert forall|k: int, i: int| 0 <= k < n && 0 <= i < passed[k] implies
            match (#[trigger] items2[k][i]) {
                Item::Wait(q) => point_passed(points, passed, q as int),
                _ => true,
            } by {
            assert(items2[k][i] == items[k][i]);
            match items[k][i] {
                Item::Wait(q) => {},
                _ => {},
            }
        };
    };
    assert(ordered(uses, passed, items2, points)) by {
        reveal(ordered);
        reveal(uses_placed);
        assert forall|a: int, c: int| #![trigger uses[a], uses[c]]
            0 <= a < c < uses.len() && conflict(uses, a, c) implies
            use_passed(uses, passed, a) || (uses[a].pos as int) < horizon_at(
                items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int) by {
            assert(horizon_at(items2, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int)
                == horizon_at(items, points, uses[c].stream as int, uses[c].pos as int, uses[a].stream as int));
        };
    };
    assert(tables_shape(items2, entry_streams, stream_has_entries, tbl2, dtbl));
    assert(twrites_valid(twrites2, entry_streams, units2)) by {
        reveal(twrites_valid);
        assert forall|id: int| #![trigger twrites2[id]] 0 <= id < twrites2.len() implies {
            &&& twrites2[id].entry < entry_streams.len()
            &&& match twrites2[id].unit {
                Some(unit) => unit < units2.len(),
                None => true,
            }
        } by {
            if id < tw {
                assert(twrites2[id] == twrites[id]);
            }
        };
    };
    assert(tbl_current(items2, twrites2, entry_streams, tbl2)) by {
        reveal(tbl_current);
        assert forall|e2: int| #![trigger tbl2[e2]] 0 <= e2 < entry_streams.len() implies
            tbl2[e2] == tbl_at(items2, twrites2, entry_streams[e2] as int, e2, items2[entry_streams[e2] as int].len() as int) by {
            let k = entry_streams[e2] as int;
            if k == s as int {
                assert(items2[k][len] == Item::Table(tw as usize));
                assert(twrites2[tw].entry == e);
                if e2 == e as int {
                    assert(tbl2[e2] == TableSlot { unit: twrites2[tw].unit, grown: twrites2[tw].grown });
                } else {
                    assert(tbl2[e2] == tbl[e2]);
                    assert(tbl_at(items2, twrites2, k, e2, len + 1) == tbl_at(items2, twrites2, k, e2, len));
                    assert(tbl_at(items2, twrites2, k, e2, len) == tbl_at(items, twrites, k, e2, len));
                }
            } else {
                assert(e2 != e as int);
                assert(tbl2[e2] == tbl[e2]);
                assert(items2[k] == items[k]);
                assert(tbl_at(items2, twrites2, k, e2, items[k].len() as int)
                    == tbl_at(items, twrites, k, e2, items[k].len() as int));
            }
        };
    };
    assert(dtbl_passed(items2, passed, twrites2, entry_streams, dtbl)) by {
        reveal(dtbl_passed);
        reveal(shape);
        assert forall|e2: int| #![trigger dtbl[e2]] 0 <= e2 < entry_streams.len() implies
            dtbl[e2] == tbl_at(items2, twrites2, entry_streams[e2] as int, e2, passed[entry_streams[e2] as int] as int) by {
            let k = entry_streams[e2] as int;
            assert(tbl_at(items2, twrites2, k, e2, passed[k] as int)
                == tbl_at(items, twrites, k, e2, passed[k] as int));
        };
    };
    assert(tbl_held(tbl2, units2)) by {
        reveal(tbl_held);
        assert forall|e2: int| #![trigger tbl2[e2]] 0 <= e2 < tbl2.len() implies match tbl2[e2].unit {
            Some(unit) => unit < units2.len() && units2[unit as int].held && units2[unit as int].grown == tbl2[e2].grown,
            None => true,
        } by {
            match tbl2[e2].unit {
                Some(unit) => {
                    assert(units2[unit as int].held == units[unit as int].held);
                    assert(units2[unit as int].grown == units[unit as int].grown);
                },
                None => {},
            }
        };
    };
    assert(entries_safe(uses, items2, twrites2, entry_streams, tbl2, units2, observed)) by {
        reveal(entries_safe);
        reveal(uses_placed);
        reveal(tbl_held);
        assert forall|a: int, e2: int| #![trigger uses[a], entry_streams[e2]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, observed, a)
                && 0 <= e2 < entry_streams.len()
                && entry_streams[e2] == uses[a].stream implies {
                let slot = tbl_at(items2, twrites2, uses[a].stream as int, e2, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units2.len()
                        && units2[unit as int].held
                        && units2[unit as int].grown == slot.grown
                        && (tbl2[e2] == slot || a < units2[unit as int].stamp),
                    None => true,
                }
            } by {
            assert(tbl_at(items2, twrites2, uses[a].stream as int, e2, uses[a].pos as int)
                == tbl_at(items, twrites, uses[a].stream as int, e2, uses[a].pos as int));
            let slot = tbl_at(items, twrites, uses[a].stream as int, e2, uses[a].pos as int);
            match slot.unit {
                Some(unit) => {
                    assert(units2[unit as int].held == units[unit as int].held);
                    assert(units2[unit as int].grown == units[unit as int].grown);
                    if e2 != e as int {
                        assert(tbl2[e2] == tbl[e2]);
                        if tbl[e2] != slot {
                            assert(a < units[unit as int].stamp);
                            if units2[unit as int].stamp != units[unit as int].stamp {
                                assert(units2[unit as int].stamp == uses.len() as usize);
                            }
                        }
                    } else if tbl[e as int] == slot {
                        if u == Some(unit) {
                            assert(tbl2[e as int] == TableSlot { unit: Some(unit), grown: units[unit as int].grown });
                            assert(tbl2[e as int] == slot);
                        } else {
                            assert(tbl[e as int].unit == Some(unit));
                            assert(units2[unit as int].stamp == uses.len() as usize);
                        }
                    } else {
                        assert(a < units[unit as int].stamp);
                        if units2[unit as int].stamp != units[unit as int].stamp {
                            assert(units2[unit as int].stamp == uses.len() as usize);
                        }
                    }
                },
                None => {},
            }
        };
    };
}

proof fn lemma_give_back(pre: DeviceModel, post: DeviceModel, u: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_give_back_refusal(u) is None,
        DeviceModel::spec_give_back(pre, post, u),
    ensures
        post.spec_model_inv(),
{
    let (items, observed, uses) = (pre.spec_items(), pre.spec_observed(), pre.spec_uses());
    let (entry_streams, units, tbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_twrites(),
    );
    let units2 = post.spec_units();
    assert(twrites_valid(twrites, entry_streams, units2)) by {
        reveal(twrites_valid);
        assert(units2.len() == units.len());
    };
    assert(tbl_held(tbl, units2)) by {
        reveal(tbl_held);
        assert forall|e: int| #![trigger tbl[e]] 0 <= e < tbl.len() implies match tbl[e].unit {
            Some(unit) => unit < units2.len() && units2[unit as int].held && units2[unit as int].grown == tbl[e].grown,
            None => true,
        } by {
            match tbl[e].unit {
                Some(unit) => {
                    assert(tbl[e].unit != Some(u));
                    assert(unit != u);
                    assert(units2[unit as int] == units[unit as int]);
                },
                None => {},
            }
        };
    };
    assert(entries_safe(uses, items, twrites, entry_streams, tbl, units2, observed)) by {
        reveal(entries_safe);
        reveal(tables_shape);
        assert forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, observed, a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses[a].stream implies {
                let slot = tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units2.len()
                        && units2[unit as int].held
                        && units2[unit as int].grown == slot.grown
                        && (tbl[e] == slot || a < units2[unit as int].stamp),
                    None => true,
                }
            } by {
            let slot = tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int);
            match slot.unit {
                Some(unit) => {
                    if unit == u {
                        assert(tbl[e].unit != Some(u));
                        assert(tbl[e] != slot);
                        assert(a < units[u as int].stamp);
                        assert(pre.spec_ended(a));
                    }
                    assert(unit != u);
                    assert(units2[unit as int] == units[unit as int]);
                },
                None => {},
            }
        };
    };
}

proof fn lemma_grow(pre: DeviceModel, post: DeviceModel, u: usize)
    requires
        pre.spec_model_inv(),
        pre.spec_grow_refusal(u) is None,
        DeviceModel::spec_grow(pre, post, u),
    ensures
        post.spec_model_inv(),
{
    let (items, observed, uses) = (pre.spec_items(), pre.spec_observed(), pre.spec_uses());
    let (entry_streams, units, tbl, twrites) = (
        pre.spec_entry_streams(),
        pre.spec_units(),
        pre.spec_tbl(),
        pre.spec_twrites(),
    );
    let units2 = post.spec_units();
    assert(twrites_valid(twrites, entry_streams, units2)) by {
        reveal(twrites_valid);
        assert(units2.len() == units.len());
    };
    assert(tbl_held(tbl, units2)) by {
        reveal(tbl_held);
        assert forall|e: int| #![trigger tbl[e]] 0 <= e < tbl.len() implies match tbl[e].unit {
            Some(unit) => unit < units2.len() && units2[unit as int].held && units2[unit as int].grown == tbl[e].grown,
            None => true,
        } by {
            match tbl[e].unit {
                Some(unit) => {
                    assert(units[unit as int].held);
                    assert(!units[u as int].held);
                    assert(unit != u);
                    assert(units2[unit as int] == units[unit as int]);
                },
                None => {},
            }
        };
    };
    assert(entries_safe(uses, items, twrites, entry_streams, tbl, units2, observed)) by {
        reveal(entries_safe);
        assert forall|a: int, e: int| #![trigger uses[a], entry_streams[e]]
            0 <= a < uses.len()
                && uses[a].tables
                && !ended(uses, observed, a)
                && 0 <= e < entry_streams.len()
                && entry_streams[e] == uses[a].stream implies {
                let slot = tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int);
                match slot.unit {
                    Some(unit) => unit < units2.len()
                        && units2[unit as int].held
                        && units2[unit as int].grown == slot.grown
                        && (tbl[e] == slot || a < units2[unit as int].stamp),
                    None => true,
                }
            } by {
            let slot = tbl_at(items, twrites, uses[a].stream as int, e, uses[a].pos as int);
            match slot.unit {
                Some(unit) => {
                    assert(units[unit as int].held);
                    assert(!units[u as int].held);
                    assert(unit != u);
                    assert(units2[unit as int] == units[unit as int]);
                },
                None => {},
            }
        };
    };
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

    fn check_issue_refusal(
        &self,
        s: usize,
        r: Option<usize>,
        b: u64,
        x: usize,
        w: bool,
        f: bool,
        l: Option<usize>,
    ) -> (res: Option<Rule>)
        requires
            self.inv(),
        ensures
            res == self.spec_issue_refusal(s, r, b, x, w, f, l),
            res is None ==> s < self.items_len.len()
                && x < self.ranges.len()
                && self.items_len[s as int] < usize::MAX - 1
                && self.uses_len < usize::MAX - 1,
    {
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
    fn issue(
        &mut self,
        s: usize,
        r: Option<usize>,
        b: u64,
        x: usize,
        w: bool,
        f: bool,
        m: bool,
        l: Option<usize>,
        tables: bool,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_issue(*old(self), *final(self), s, r, b, x, w, f, m, l, tables),
    {
        if let Some(rule) = self.check_issue_refusal(s, r, b, x, w, f, l) {
            return self.refuse(rule);
        }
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
                self.issue(stream, rank, batch, range, write, fill, moved, lease, tables),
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

impl std::fmt::Debug for DeviceModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceModel")
            .field("streams", &self.items_len.len())
            .field("uses_len", &self.uses_len)
            .field("live_uses", &self.live_uses.len())
            .field("points_len", &self.points_len)
            .field("live_points", &self.live_points.len())
            .field("leases_len", &self.leases_len)
            .field("live_leases", &self.live_leases.len())
            .field("units", &self.units.len())
            .field("entries", &self.tbl.len())
            .field("fault", &self.fault)
            .finish()
    }
}

#[cfg(all(test, not(verus_keep_ghost)))]
mod tests {
    use super::{DeviceInput, DeviceModel, DeviceOutput, Rule};
    use crate::machine::Machine;

    fn step(model: &mut DeviceModel, input: DeviceInput) -> Option<Rule> {
        model.take(input);
        let mut refused = None;
        while let Some(DeviceOutput::Refused { rule }) = model.next() {
            refused = Some(rule);
        }
        refused
    }

    #[test]
    fn dynamic_growth_preserves_ordering_init_lease_and_table_rules() {
        let mut model = DeviceModel::new(0, 0, &Vec::new(), 0, &Vec::new());

        // Out-of-bounds stream cannot own a new table entry.
        assert_eq!(model.add_entry(0), None);

        let s0 = model.add_stream().expect("first stream");
        let r0 = model.add_rank().expect("first rank");
        let page = model.add_range(false).expect("page range");
        let direct = model.add_range(true).expect("direct range");
        let u0 = model.add_unit().expect("first unit");
        let e0 = model.add_entry(s0).expect("entry on stream 0");
        assert_eq!((s0, r0, page, direct, u0, e0), (0, 0, 0, 1, 0, 0));

        // Uninitialized page after Place refuses read even after a partial write.
        assert_eq!(step(&mut model, DeviceInput::Place { range: page }), None);
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: s0,
                    rank: Some(r0),
                    batch: 1,
                    range: page,
                    write: true,
                    fill: false,
                    moved: false,
                    lease: None,
                    tables: false,
                },
            ),
            None
        );
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: s0,
                    rank: Some(r0),
                    batch: 1,
                    range: page,
                    write: false,
                    fill: false,
                    moved: false,
                    lease: None,
                    tables: false,
                },
            ),
            Some(Rule::Unwritten)
        );
        // Filling write initializes the page so a subsequent read succeeds.
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: s0,
                    rank: Some(r0),
                    batch: 1,
                    range: page,
                    write: true,
                    fill: true,
                    moved: false,
                    lease: None,
                    tables: false,
                },
            ),
            None
        );
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: s0,
                    rank: Some(r0),
                    batch: 1,
                    range: page,
                    write: false,
                    fill: false,
                    moved: false,
                    lease: None,
                    tables: false,
                },
            ),
            None
        );

        // Record a point on s0 BEFORE dynamically adding s1; s0's live point must have its cover
        // extended so cross-stream synchronization and conflict detection remain exact.
        let p0 = model.counts().1;
        assert_eq!(step(&mut model, DeviceInput::Record { stream: s0 }), None);

        let s1 = model.add_stream().expect("second stream");
        assert_eq!(s1, 1);

        // Unordered cross-stream write on s1 conflicts with s0's read/write.
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: s1,
                    rank: None,
                    batch: 0,
                    range: page,
                    write: true,
                    fill: true,
                    moved: false,
                    lease: None,
                    tables: false,
                },
            ),
            Some(Rule::Order)
        );

        // Waiting s1 on p0 orders the cross-stream write cleanly.
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Wait {
                    stream: s1,
                    point: p0
                }
            ),
            None
        );
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: s1,
                    rank: None,
                    batch: 0,
                    range: page,
                    write: true,
                    fill: true,
                    moved: false,
                    lease: None,
                    tables: false,
                },
            ),
            None
        );

        // Dynamically added unit + table entry on s1 enforce Table and Stamp rules.
        let u1 = model.add_unit().expect("second unit");
        let e1 = model.add_entry(s1).expect("entry on stream 1");
        assert_eq!(step(&mut model, DeviceInput::Map { range: direct }), None);
        let l0 = model.counts().3;
        assert_eq!(step(&mut model, DeviceInput::Grant { range: direct }), None);
        assert_eq!(
            step(
                &mut model,
                DeviceInput::SetEntry {
                    entry: e1,
                    unit: Some(u1),
                },
            ),
            None
        );
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: s1,
                    rank: Some(r0),
                    batch: 2,
                    range: direct,
                    write: true,
                    fill: false,
                    moved: false,
                    lease: Some(l0),
                    tables: true,
                },
            ),
            None
        );
        assert_eq!(
            step(&mut model, DeviceInput::GiveBack { unit: u1 }),
            Some(Rule::Table)
        );
        assert_eq!(
            step(
                &mut model,
                DeviceInput::SetEntry {
                    entry: e1,
                    unit: None,
                },
            ),
            None
        );
        assert_eq!(
            step(&mut model, DeviceInput::GiveBack { unit: u1 }),
            Some(Rule::Stamp)
        );

        // Advance s0 through p0, then s1 through Wait + Issue + SetEntry + p1, and observe p1.
        let p1 = model.counts().1;
        assert_eq!(step(&mut model, DeviceInput::Record { stream: s1 }), None);
        while model.point(p0).is_some_and(|(_, passed)| !passed) {
            assert_eq!(step(&mut model, DeviceInput::Pass { stream: s0 }), None);
        }
        while model.point(p1).is_some_and(|(_, passed)| !passed) {
            assert_eq!(step(&mut model, DeviceInput::Pass { stream: s1 }), None);
        }
        assert_eq!(step(&mut model, DeviceInput::Observe { point: p1 }), None);
        model.forget_point(p0);
        model.forget_point(p1);

        // Observing p1 ended the table-reading step on s1, the leased use, and batch 2 of r0.
        assert_eq!(step(&mut model, DeviceInput::GiveBack { unit: u1 }), None);
        assert_eq!(step(&mut model, DeviceInput::Grow { unit: u1 }), None);
        assert_eq!(step(&mut model, DeviceInput::Return { lease: l0 }), None);
        assert_eq!(
            step(&mut model, DeviceInput::Report { rank: r0, batch: 2 }),
            None
        );
    }

    #[test]
    fn read_only_guard_and_table_slot_rules_enforce_dual_arena_invariants() {
        let mut model = DeviceModel::new(1, 0, &Vec::new(), 0, &Vec::new());
        let ro_page = model.add_read_only_range(false).expect("ro page");
        let guard = model.add_guard_range().expect("guard range");
        let slot = model.add_table_slot_range().expect("table slot");

        // GuardPage permanently refuses mapping and any access.
        assert_eq!(
            step(&mut model, DeviceInput::Map { range: guard }),
            Some(Rule::Guard)
        );
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: 0,
                    rank: None,
                    batch: 0,
                    range: guard,
                    write: false,
                    fill: false,
                    moved: false,
                    lease: None,
                    tables: false,
                },
            ),
            Some(Rule::Guard)
        );

        // ReadOnly alias refuses any write.
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: 0,
                    rank: None,
                    batch: 0,
                    range: ro_page,
                    write: true,
                    fill: true,
                    moved: false,
                    lease: None,
                    tables: false,
                },
            ),
            Some(Rule::ReadOnly)
        );

        // TableRing slot refuses overwrite while another read lease is live.
        assert_eq!(step(&mut model, DeviceInput::Map { range: slot }), None);
        let l_write = model.counts().3;
        assert_eq!(step(&mut model, DeviceInput::Grant { range: slot }), None);
        // Initial fill write succeeds when sole live lease.
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: 0,
                    rank: None,
                    batch: 0,
                    range: slot,
                    write: true,
                    fill: true,
                    moved: false,
                    lease: Some(l_write),
                    tables: false,
                },
            ),
            None
        );
        // Grant a read lease for an in-flight batch.
        let l_read = model.counts().3;
        assert_eq!(step(&mut model, DeviceInput::Grant { range: slot }), None);
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: 0,
                    rank: None,
                    batch: 0,
                    range: slot,
                    write: false,
                    fill: false,
                    moved: false,
                    lease: Some(l_read),
                    tables: false,
                },
            ),
            None
        );
        // Overwriting the slot while `l_read` is live MUST be refused with `Rule::TableLease`.
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: 0,
                    rank: None,
                    batch: 0,
                    range: slot,
                    write: true,
                    fill: true,
                    moved: false,
                    lease: Some(l_write),
                    tables: false,
                },
            ),
            Some(Rule::TableLease)
        );
        // Once the read finishes and `l_read` returns, overwrite succeeds cleanly.
        let p = model.counts().1;
        assert_eq!(step(&mut model, DeviceInput::Record { stream: 0 }), None);
        while model.point(p).is_some_and(|(_, passed)| !passed) {
            assert_eq!(step(&mut model, DeviceInput::Pass { stream: 0 }), None);
        }
        assert_eq!(step(&mut model, DeviceInput::Observe { point: p }), None);
        assert_eq!(
            step(&mut model, DeviceInput::Return { lease: l_read }),
            None
        );
        assert_eq!(
            step(
                &mut model,
                DeviceInput::Issue {
                    stream: 0,
                    rank: None,
                    batch: 0,
                    range: slot,
                    write: true,
                    fill: true,
                    moved: false,
                    lease: Some(l_write),
                    tables: false,
                },
            ),
            None
        );
    }
}
