//! Public types, inputs, outputs, and `DeviceModel` state representation.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};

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
    /// Hardware read-only alias (`ImmutableArena` `ro`, retained weights): writes refused;
    /// reads permitted without a write on this alias because backing was published beforehand.
    pub read_only: bool,
    /// Unmapped `GuardPage` VA boundary: mapping and access permanently refused.
    pub guard: bool,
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
    /// Drops point `point` from live executable state without altering `Device.tla` history.
    ForgetPoint { point: usize },
    /// Dynamically registers a fresh rank (with reported batch `0`); its number is `ranks_len()`
    /// before the step, or refused with [`Rule::Capacity`] at capacity.
    AddRank,
    /// Dynamically registers a fresh writable range (`direct` or page); its number is
    /// `ranges_len()` before the step, or refused with [`Rule::Capacity`] at capacity.
    AddRange { direct: bool },
    /// Dynamically registers a hardware read-only alias range (`direct` or page); its number is
    /// `ranges_len()` before the step, or refused with [`Rule::Capacity`] at capacity.
    AddReadOnlyRange { direct: bool },
    /// Dynamically registers a permanently unmapped `GuardPage` boundary range; its number is
    /// `ranges_len()` before the step, or refused with [`Rule::Capacity`] at capacity.
    AddGuardRange,
    /// Dynamically registers a fresh held arena unit; its number is `units_len()` before the step,
    /// or refused with [`Rule::Capacity`] at capacity.
    AddUnit,
    /// Dynamically registers a fresh empty device-table entry owned by `stream`; its number is
    /// `entries_len()` before the step, or refused with [`Rule::Capacity`] if `stream` is out of
    /// bounds or at capacity.
    AddEntry { stream: usize },
    /// Dynamically registers a fresh empty stream; its number is `streams_len()` before the step,
    /// or refused with [`Rule::Capacity`] at capacity.
    AddStream,
}

/// What the machine states: an input it refused, with the rule it broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceOutput {
    Refused { rule: Rule },
}

/// An unpassed item queued on a stream, carrying the payloads `Pass` needs so passed items,
/// historical table writes, and forgotten points need not stay in executable memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PendingItem {
    Use(usize),
    Record(usize),
    /// `(point_id, point_stream, point_pos)`.
    Wait(usize, usize, usize),
    /// `(twrite_id, table_write)`.
    Table(usize, TableWrite),
}

impl PendingItem {
    pub(super) open spec fn spec_item(self) -> Item {
        match self {
            PendingItem::Use(u) => Item::Use(u),
            PendingItem::Record(p) => Item::Record(p),
            PendingItem::Wait(p, _, _) => Item::Wait(p),
            PendingItem::Table(tw, _) => Item::Table(tw),
        }
    }

    pub(super) fn item(self) -> (res: Item)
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
    pub(super) pending_items: Vec<FifoQueue<PendingItem>>,
    /// Per stream, total items issued (`spec_items()[s].len()`).
    pub(super) items_len: Vec<usize>,
    /// Per stream, how many of its items the device passed.
    pub(super) passed: Vec<usize>,
    /// Per stream, whether its device met a sticky error.
    pub(super) lost: Vec<bool>,
    /// Per stream `s`, per stream `t`: the positions of `t` below it are ordered before the next
    /// item of `s` by the waits of `s`.
    pub(super) horizon: Vec<Vec<usize>>,
    /// Per stream: the positions below it ended, as the host knows.
    pub(super) observed: Vec<usize>,
    /// Unended uses (compacted on `Observe`), each paired with its use number.
    pub(super) live_uses: Vec<(usize, UseRecord)>,
    /// Per range, first unended use touching that range (inline, zero heap allocation for the
    /// common single-use case; cleared on `Observe` via `active_ranges`).
    pub(super) range_first: Vec<Option<(usize, UseRecord)>>,
    /// Per range, overflow unended uses when two or more live uses touch the same range
    /// simultaneously (empty `Vec::new()` with zero allocation otherwise).
    pub(super) range_extra: Vec<Vec<(usize, UseRecord)>>,
    /// Ranges whose `range_first` or `range_extra` may be non-empty, swept and emptied on `Observe`.
    pub(super) active_ranges: Vec<usize>,
    /// Total uses issued (`spec_uses().len()`).
    pub(super) uses_len: usize,
    /// Unforgotten points (`PointRecord` dropped by `forget_point`).
    pub(super) live_points: DenseMap<usize, PointRecord>,
    /// Total points recorded (`spec_points().len()`).
    pub(super) points_len: usize,
    /// Per rank: the last batch it reported ended.
    pub(super) reported: Vec<u64>,
    /// Live leases (returned leases dropped on `Return`).
    pub(super) live_leases: DenseMap<usize, LeaseRecord>,
    /// Total leases granted (`spec_leases().len()`).
    pub(super) leases_len: usize,
    pub(super) ranges: Vec<RangeRecord>,
    /// Per device-table entry, the stream its writes and the steps reading it run on.
    pub(super) entry_streams: Vec<usize>,
    /// Per stream, whether at least one device-table entry belongs to it.
    pub(super) stream_has_entries: Vec<bool>,
    /// Per arena unit: whether it is held, its mapping number, and its last unreferenced stamp.
    pub(super) units: Vec<UnitRecord>,
    /// Per entry: the unit and mapping number the host last wrote.
    pub(super) tbl: Vec<TableSlot>,
    /// Per entry: what the entry holds on the device as passed table writes applied.
    pub(super) dtbl: Vec<TableSlot>,
    /// Per arena unit: number of host table entries currently naming it.
    pub(super) tbl_refs: Vec<usize>,
    /// Per arena unit: number of device table entries currently naming it.
    pub(super) dtbl_refs: Vec<usize>,
    /// Total device-table writes issued (`spec_twrites().len()`).
    pub(super) twrites_len: usize,
    /// Whether the device passed a step over an entry naming an unheld or regrown unit.
    pub(super) fault: bool,
    pub(super) outputs: FifoQueue<DeviceOutput>,
    /// Full historical views, kept as ghost state for `Device.tla` specifications and proofs.
    pub(super) ghost_items: Ghost<Seq<Seq<Item>>>,
    pub(super) ghost_uses: Ghost<Seq<UseRecord>>,
    pub(super) ghost_points: Ghost<Seq<PointView>>,
    pub(super) ghost_forgotten: Ghost<Set<usize>>,
    pub(super) ghost_leases: Ghost<Seq<LeaseRecord>>,
    pub(super) ghost_twrites: Ghost<Seq<TableWrite>>,
}

/// A point's stream, position and cover.
pub type PointView = (usize, usize, Seq<usize>);


pub(super) fn vec_replace<T>(v: &mut Vec<T>, idx: usize, val: T) -> (old_val: T)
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

} // verus!

impl Rule {
    /// Parses the canonical variant name emitted in conformance logs back into a [`Rule`].
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "Unknown" => Some(Self::Unknown),
            "Batch" => Some(Self::Batch),
            "Lease" => Some(Self::Lease),
            "Order" => Some(Self::Order),
            "Completion" => Some(Self::Completion),
            "Return" => Some(Self::Return),
            "Owner" => Some(Self::Owner),
            "Leased" => Some(Self::Leased),
            "Address" => Some(Self::Address),
            "Wait" => Some(Self::Wait),
            "Passed" => Some(Self::Passed),
            "Lost" => Some(Self::Lost),
            "Capacity" => Some(Self::Capacity),
            "Unwritten" => Some(Self::Unwritten),
            "Page" => Some(Self::Page),
            "Access" => Some(Self::Access),
            "Unit" => Some(Self::Unit),
            "Table" => Some(Self::Table),
            "Stamp" => Some(Self::Stamp),
            "Unended" => Some(Self::Unended),
            "ReadOnly" => Some(Self::ReadOnly),
            "Guard" => Some(Self::Guard),
            _ => None,
        }
    }

    /// Returns `(category, statement)` explaining the invariant enforced by this rule.
    #[must_use]
    pub const fn explanation(self) -> (&'static str, &'static str) {
        match self {
            Self::Unknown | Self::Batch | Self::Capacity => {
                ("well-formedness", "it names what the ledger does not hold")
            }
            Self::Completion | Self::Unended => (
                "completion",
                "a rank reports batches ended or a range is remapped only once every use of it was observed",
            ),
            Self::Order | Self::Wait => (
                "order",
                "a use that conflicts with another stream's use is issued only once that use ended or a wait covers it",
            ),
            Self::Lease | Self::Return | Self::Owner | Self::Leased => (
                "lease",
                "a direct range is used under a live lease of its mapping, a lease returns once its uses ended, a range is unmapped once given up with no live lease",
            ),
            Self::Passed | Self::Lost => (
                "truth",
                "only an observed point ends a use, and a point is observed only once the device passed it",
            ),
            Self::Address => (
                "address",
                "a range is mapped again only once it was unmapped",
            ),
            Self::Unwritten | Self::Access | Self::Page => (
                "contents",
                "a use reads a range only after a write that fills it since it was mapped or placed",
            ),
            Self::Unit | Self::Table | Self::Stamp => (
                "tables",
                "a table entry names only a held unit; a unit is given back or grown once no entry names it and every step that read one ended",
            ),
            Self::ReadOnly => (
                "read-only",
                "a read-only range is read only and never written through the device interface",
            ),
            Self::Guard => (
                "guard",
                "a guard page range is never mapped, leased, read, or written",
            ),
        }
    }
}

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
