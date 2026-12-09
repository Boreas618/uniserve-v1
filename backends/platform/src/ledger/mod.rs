//! Live device-interface ledger backed by the Verus-verified [`DeviceModel`].
//!
//! Every device operation (`crate::trace`) — uses, points, waits, observations, batch reports,
//! leases, mappings, page placements, and device-table writes — can be checked on the fly against
//! [`DeviceModel`] rather than only after an offline trace run (`device-verify`).
//!
//! Dynamic registration ([`DeviceModel::add_stream`], [`DeviceModel::add_rank`],
//! [`DeviceModel::add_range`], [`DeviceModel::add_unit`], [`DeviceModel::add_entry`]) interns
//! streams, ranks, ranges, units, and per-stream table entries as integer keys on first sight,
//! without string allocation on the hot path. Points are forgotten when their owning event drops
//! ([`DeviceLedger::forget_point`]) or swept automatically once a later observation on the same
//! stream covers an overwritten event record ([`DeviceLedger::retire_point`]), keeping live state
//! bounded by in-flight work.
//!
//! Set `HLSE_DEVICE_LEDGER=1` to activate the process-wide ledger on its own; full
//! `HLSE_MEMORY_TRACE` runs (without a `HLSE_MEMORY_TRACE_RECORDS` filter) also run the
//! ledger unless `HLSE_DEVICE_LEDGER=0` is set explicitly. A ledger the environment activates
//! [enforces](Mode::Enforce) the model: a refused operation fails, which is what a GPU suite
//! checks. A deployment that states `worker_config.device_check` activates it in its engine
//! processes ([`crate::trace::check_device_interface`]) to [report](Mode::Report): a refused
//! operation is counted and its first instances kept with the operation in the process's names
//! ([`Refused`]), and serving goes on, so a live server is checked without being disturbed.

mod format;
mod points;
mod ranges;
mod tables;

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};

use hlse_core::device::{DeviceInput, DeviceModel, DeviceOutput, Item};
use hlse_core::machine::Machine;

use self::points::StreamPoints;
use self::ranges::{
    FLAG_FOLLOWED, FLAG_IMPLICIT_FOLLOWED, FLAG_UNOBSERVED_WRITE, FLAG_WRITTEN, Held, RangeRegistry,
};
use self::tables::{TableRegistry, UNSET_ENTRY};
use crate::trace::{EntryWrite, IssueOp, Range, Rank};

pub use hlse_core::device::Rule;

/// What a refused operation does to the operation itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The operation fails with the refusal (`crate::Error::Ledger`).
    Enforce,
    /// The operation goes on; the refusal is only counted and kept.
    Report,
}

/// How many refusals a ledger keeps with their operation: the first ones, which name the defect;
/// the later ones are counted alone, since one defect on a serving path refuses again at every
/// step and a kept record of each would grow without bound.
pub const KEPT: usize = 16;

/// A refusal kept with the operation it refused: the operation as the memory trace would record
/// it, in the process's names (streams by driver handle, ranges by address or page, points and
/// leases by their process numbers), so the record reads beside a trace of the same run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub refusal: Refusal,
    pub input: String,
}

/// Fast non-cryptographic hasher for trusted internal ledger keys (handles, addresses, offsets).
#[derive(Default)]
struct FxHasher(u64);

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // Avalanche high bits down into the low bucket bits so power-of-2 aligned page offsets
        // (e.g. 4 KiB / 64 KiB / 2 MiB multiples) never collide into bucket 0 in hashbrown.
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let mut chunk = [0u8; 8];
            chunk.copy_from_slice(&bytes[..8]);
            self.mix(u64::from_ne_bytes(chunk));
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let mut chunk = [0u8; 4];
            chunk.copy_from_slice(&bytes[..4]);
            self.mix(u64::from(u32::from_ne_bytes(chunk)));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let mut chunk = [0u8; 2];
            chunk.copy_from_slice(&bytes[..2]);
            self.mix(u64::from(u16::from_ne_bytes(chunk)));
            bytes = &bytes[2..];
        }
        if let Some(&byte) = bytes.first() {
            self.mix(u64::from(byte));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
type FastSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

/// Environment variable controlling the process-wide device ledger:
/// - `1` / `true` / `on` / `strict`: enable the ledger even without `HLSE_MEMORY_TRACE`;
/// - `0` / `false` / `off`: disable the ledger even when `HLSE_MEMORY_TRACE` is set;
/// - unset: enabled when full `HLSE_MEMORY_TRACE` is active (no `HLSE_MEMORY_TRACE_RECORDS`
///   filter), disabled otherwise.
pub const ENV: &str = "HLSE_DEVICE_LEDGER";

/// Dedicated model stream used to synthesize an initial observed fill for a read of memory whose
/// contents predate the ledger (never mapped or placed through the ledger).
const UNTRACKED_STREAM: usize = 0;

/// A single refusal produced by [`DeviceModel`] when an operation breaks a device-interface rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// Operation name (e.g. `"issue"`, `"return"`, `"report"`, `"unmap"`, `"entry"`).
    pub op: &'static str,
    /// The verified rule broken by the operation.
    pub rule: Rule,
}

impl fmt::Display for Refusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} (rule {:?})", self.op, self.rule)
    }
}

impl std::error::Error for Refusal {}

/// Snapshot of counters and live container sizes inside a [`DeviceLedger`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LedgerStats {
    pub inputs: usize,
    pub refusals: usize,
    pub passes: usize,
    pub untracked_maps: usize,
    pub untracked_fills: usize,
    pub unknown_points: usize,
    pub own_waits: usize,
    pub streams: usize,
    pub ranges: usize,
    pub units: usize,
    pub entries: usize,
    pub pending_items: usize,
    pub live_points: usize,
    pub live_uses: usize,
    pub live_leases: usize,
}

/// Bidirectional mapping between process [`Rank`] keys and `DeviceModel` rank ids.
struct RankIndex {
    ids: FastMap<Rank, usize>,
    keys: Vec<Rank>,
}

impl RankIndex {
    fn new() -> Self {
        Self {
            ids: FastMap::default(),
            keys: Vec::new(),
        }
    }

    fn get(&self, rank: &Rank) -> Option<usize> {
        self.ids.get(rank).copied()
    }

    fn insert(&mut self, rank: Rank, id: usize) {
        self.ids.insert(rank, id);
        self.keys.push(rank);
    }

    pub(super) fn key(&self, id: usize) -> Option<Rank> {
        self.keys.get(id).copied()
    }
}

/// Refusal policy, cumulative count, bounded diagnostic log, and latched infallible refusal.
struct RefusalLog {
    mode: Mode,
    count: usize,
    kept: Vec<Refused>,
    pending: Option<Refusal>,
}

impl RefusalLog {
    fn new(mode: Mode) -> Self {
        Self {
            mode,
            count: 0,
            kept: Vec::new(),
            pending: None,
        }
    }

    fn record(&mut self, refusal: Refusal, format_input: impl FnOnce() -> String) {
        self.count += 1;
        if self.kept.len() < KEPT {
            self.kept.push(Refused {
                refusal,
                input: format_input(),
            });
        }
    }

    fn record_infallible(&mut self, refusal: Refusal) {
        // A reporting ledger fails no later operation for an earlier refusal.
        if self.mode == Mode::Enforce && self.pending.is_none() {
            self.pending = Some(refusal);
        }
    }

    fn verdict(
        &self,
        result: std::result::Result<(), Refusal>,
    ) -> std::result::Result<(), Refusal> {
        match self.mode {
            Mode::Enforce => result,
            Mode::Report => Ok(()),
        }
    }
}

/// Operational event counters reported via [`DeviceLedger::stats`].
#[derive(Default)]
struct LedgerCounters {
    inputs: usize,
    passes: usize,
    untracked_maps: usize,
    untracked_fills: usize,
    unknown_points: usize,
    own_waits: usize,
}

/// Live in-process state machine checking device operations against [`DeviceModel`].
pub struct DeviceLedger {
    model: DeviceModel,
    streams: StreamPoints,
    ranges: RangeRegistry,
    tables: TableRegistry,
    ranks: RankIndex,
    /// Live process lease id -> `model_lease_id`.
    leases: FastMap<u64, usize>,
    refusals: RefusalLog,
    counters: LedgerCounters,
}

impl Default for DeviceLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceLedger {
    /// Creates an empty enforcing ledger with stream 0 reserved for untracked-content fills.
    pub fn new() -> Self {
        Self::with_mode(Mode::Enforce)
    }

    /// Creates an empty ledger in `mode`, with stream 0 reserved for untracked-content fills.
    pub fn with_mode(mode: Mode) -> Self {
        let model = DeviceModel::new(1, 0, &Vec::new(), 0, &Vec::new());
        Self {
            model,
            streams: StreamPoints::new(),
            ranges: RangeRegistry::new(),
            tables: TableRegistry::new(),
            ranks: RankIndex::new(),
            leases: FastMap::default(),
            refusals: RefusalLog::new(mode),
            counters: LedgerCounters::default(),
        }
    }

    fn take(&mut self, op: &'static str, input: DeviceInput) -> std::result::Result<(), Refusal> {
        self.counters.inputs += 1;
        self.model.take(input);
        let mut refused = None;
        while let Some(DeviceOutput::Refused { rule }) = self.model.next() {
            refused = Some(rule);
        }
        if let Some(rule) = refused {
            let refusal = Refusal { op, rule };
            let formatted = (self.refusals.kept.len() < KEPT).then(|| self.describe(op, &input));
            self.refusals
                .record(refusal, || formatted.unwrap_or_default());
            return Err(refusal);
        }
        Ok(())
    }

    /// What a refusal does to the operation it refused: the refusal itself for an enforcing
    /// ledger, nothing for a reporting one, which counted and kept it already.
    ///
    /// # Errors
    ///
    /// The refusal of `result`, in [`Mode::Enforce`].
    pub fn verdict(
        &self,
        result: std::result::Result<(), Refusal>,
    ) -> std::result::Result<(), Refusal> {
        self.refusals.verdict(result)
    }

    /// Takes and clears any refusal previously recorded at an infallible (e.g. `Drop`) site.
    pub fn take_pending_refusal(&mut self) -> Option<Refusal> {
        self.refusals.pending.take()
    }

    fn ensure_stream(&mut self, handle: usize) -> std::result::Result<usize, Refusal> {
        if let Some(id) = self.streams.get_stream(handle) {
            return Ok(id);
        }
        let Some(id) = self.model.add_stream() else {
            let refusal = Refusal {
                op: "stream",
                rule: Rule::Capacity,
            };
            self.refusals
                .record(refusal, || format!("stream s={handle:#x}"));
            return Err(refusal);
        };
        self.streams.insert_stream(handle, id);
        Ok(id)
    }

    fn ensure_rank(&mut self, rank: Rank) -> std::result::Result<usize, Refusal> {
        if let Some(id) = self.ranks.get(&rank) {
            return Ok(id);
        }
        let Some(id) = self.model.add_rank() else {
            let refusal = Refusal {
                op: "rank",
                rule: Rule::Capacity,
            };
            self.refusals
                .record(refusal, || format!("rank rank={rank}"));
            return Err(refusal);
        };
        self.ranks.insert(rank, id);
        Ok(id)
    }

    fn ensure_range(&mut self, range: Range) -> std::result::Result<usize, Refusal> {
        match range {
            Range::Address(address) => {
                if let Some(id) = self.ranges.get_direct(address) {
                    return Ok(id);
                }
                let Some(id) = self.model.add_range(true) else {
                    let refusal = Refusal {
                        op: "range",
                        rule: Rule::Capacity,
                    };
                    self.refusals
                        .record(refusal, || format!("range range={range}"));
                    return Err(refusal);
                };
                self.ranges.insert_direct(address, id);
                Ok(id)
            }
            Range::Page {
                base,
                arena,
                offset,
            } => {
                if let Some(id) = self.ranges.get_page(base, arena, offset) {
                    return Ok(id);
                }
                let Some(id) = self.model.add_range(false) else {
                    let refusal = Refusal {
                        op: "range",
                        rule: Rule::Capacity,
                    };
                    self.refusals
                        .record(refusal, || format!("range range={range}"));
                    return Err(refusal);
                };
                self.ranges.insert_page(base, arena, offset, id);
                Ok(id)
            }
        }
    }

    fn ensure_unit(&mut self, unit_address: u64) -> std::result::Result<usize, Refusal> {
        if let Some(id) = self.tables.get_unit(unit_address) {
            return Ok(id);
        }
        let Some(id) = self.model.add_unit() else {
            let refusal = Refusal {
                op: "unit",
                rule: Rule::Capacity,
            };
            self.refusals.record(refusal, || {
                format!("unit unit={}", Range::Address(unit_address))
            });
            return Err(refusal);
        };
        self.tables.insert_unit(unit_address, id);
        Ok(id)
    }

    fn ensure_entry(
        &mut self,
        stream_handle: usize,
        arena: u64,
        entry: (u8, u32, u32),
    ) -> std::result::Result<usize, Refusal> {
        let stream = self.ensure_stream(stream_handle)?;
        if let Some(id) = self.tables.get_entry(stream_handle, arena, entry) {
            return Ok(id);
        }
        let (class, slot, position) = entry;
        let Some(id) = self.model.add_entry(stream) else {
            let refusal = Refusal {
                op: "entry",
                rule: Rule::Capacity,
            };
            self.refusals.record(refusal, || {
                format!(
                    "entry s={stream_handle:#x} arena={} e={class}.{slot}.{position}",
                    Range::Address(arena)
                )
            });
            return Err(refusal);
        };
        self.tables
            .insert_entry(stream_handle, stream, arena, entry, id);
        Ok(id)
    }

    fn follow(&mut self, range: usize) -> std::result::Result<(), Refusal> {
        if self.ranges.flags(range) & FLAG_FOLLOWED == 0 {
            self.ranges
                .add_flags(range, FLAG_FOLLOWED | FLAG_IMPLICIT_FOLLOWED);
            self.counters.untracked_maps += 1;
            self.take("map", DeviceInput::Map { range })?;
        }
        Ok(())
    }

    fn pass_one(&mut self, stream: usize) -> std::result::Result<bool, Refusal> {
        if self.model.is_lost(stream) {
            return Ok(false);
        }
        while let Some(blocker) = self.model.next_wait_blocker(stream) {
            if !self.pass_one(blocker)? {
                return Ok(false);
            }
        }
        self.counters.passes += 1;
        self.take("pass", DeviceInput::Pass { stream })?;
        Ok(true)
    }

    fn pass_to(&mut self, point: usize) -> std::result::Result<bool, Refusal> {
        loop {
            let Some((stream, passed)) = self.model.point(point) else {
                return Ok(false);
            };
            if passed {
                return Ok(true);
            }
            if !self.pass_one(stream)? {
                return Ok(false);
            }
        }
    }

    fn fill_untracked(
        &mut self,
        on_stream: usize,
        range: usize,
        lease: Option<usize>,
    ) -> std::result::Result<(), Refusal> {
        if self.ranges.flags(range) & FLAG_WRITTEN != 0 {
            return Ok(());
        }
        self.counters.untracked_fills += 1;
        if self.ranges.flags(range) & FLAG_UNOBSERVED_WRITE != 0 {
            // An unobserved partial write (such as a forward `step` on its runner region) already
            // exists on `range`: issue the synthetic fill on the reader's own stream so same-stream
            // readback succeeds while a cross-stream read without a wait still triggers Rule::Order.
            self.take(
                "untracked-fill",
                DeviceInput::Issue {
                    stream: on_stream,
                    rank: None,
                    batch: 0,
                    range,
                    write: true,
                    fill: true,
                    moved: false,
                    lease,
                    tables: false,
                },
            )?;
            self.ranges.add_flags(range, FLAG_WRITTEN);
            return Ok(());
        }
        self.take(
            "untracked-fill",
            DeviceInput::Issue {
                stream: UNTRACKED_STREAM,
                rank: None,
                batch: 0,
                range,
                write: true,
                fill: true,
                moved: false,
                lease,
                tables: false,
            },
        )?;
        self.ranges.add_flags(range, FLAG_WRITTEN);
        let point = self.model.counts().1;
        self.take(
            "untracked-record",
            DeviceInput::Record {
                stream: UNTRACKED_STREAM,
            },
        )?;
        self.pass_to(point)?;
        self.take("untracked-observe", DeviceInput::Observe { point })?;
        self.model.forget_point(point);
        Ok(())
    }

    /// Passes table writes sitting at the head of streams whose host entries already cleared
    /// `unit`, before a `Grow` of `unit` (`Grow` requires neither `tbl` nor `dtbl` to name it).
    fn pass_cleared_tables(&mut self, unit: usize) -> std::result::Result<(), Refusal> {
        if self.model.unit_dtbl_refs(unit) == 0 {
            return Ok(());
        }
        for entry in self.tables.unit_entries_snapshot(unit) {
            if self.model.dtbl_unit(entry) == Some(unit) && self.model.tbl_unit(entry) != Some(unit)
            {
                let stream = self.tables.entry_stream(entry);
                while !self.model.is_lost(stream)
                    && matches!(self.model.next_item(stream), Some(Item::Table(_)))
                {
                    self.counters.passes += 1;
                    self.take("pass", DeviceInput::Pass { stream })?;
                    if self.model.dtbl_unit(entry) != Some(unit) {
                        break;
                    }
                }
            }
            if self.model.tbl_unit(entry) != Some(unit) && self.model.dtbl_unit(entry) != Some(unit)
            {
                self.tables.remove_unit_entry(unit, entry);
            }
            if self.model.unit_dtbl_refs(unit) == 0 {
                break;
            }
        }
        Ok(())
    }

    /// Shared core for [`Self::issue`] and [`Self::issue_batch`]: resolves the lease, updates
    /// range fill/write flags, synthesizes untracked fills for pre-existing contents, and feeds
    /// `DeviceInput::Issue` to `DeviceModel`.
    fn apply_issue(
        &mut self,
        stream: usize,
        rank: Option<usize>,
        batch: u64,
        range_id: usize,
        op: IssueOp,
        tables: bool,
    ) -> std::result::Result<(), Refusal> {
        let lease =
            (op.lease != 0).then(|| self.leases.get(&op.lease).copied().unwrap_or(usize::MAX));
        if op.fill {
            let flags = (self.ranges.flags(range_id) | FLAG_WRITTEN) & !FLAG_UNOBSERVED_WRITE;
            self.ranges.set_flags(range_id, flags);
        } else if op.write {
            self.ranges.add_flags(range_id, FLAG_UNOBSERVED_WRITE);
        } else if self.ranges.flags(range_id) & FLAG_WRITTEN == 0 {
            self.fill_untracked(stream, range_id, lease)?;
        }
        self.take(
            if tables { "step" } else { "issue" },
            DeviceInput::Issue {
                stream,
                rank,
                batch,
                range: range_id,
                write: op.write,
                fill: op.fill,
                moved: op.moved,
                lease,
                tables,
            },
        )
    }

    /// Issues one use `op` on `stream` for optional `(rank, batch)`; `tables` is true for
    /// table-reading forward steps.
    pub fn issue(
        &mut self,
        stream: usize,
        rank: Option<(Rank, u64)>,
        op: IssueOp,
        tables: bool,
    ) -> std::result::Result<(), Refusal> {
        let stream = self.ensure_stream(stream)?;
        let range_id = self.ensure_range(op.range)?;
        let (rank, batch) = match rank {
            Some((r, b)) => (Some(self.ensure_rank(r)?), b),
            None => (None, 0),
        };
        self.apply_issue(stream, rank, batch, range_id, op, tables)
    }

    /// Issues a batch of non-table uses on `stream` for `(rank, batch)`, resolving `stream` and
    /// `rank` once instead of per item, and amortizing per-arena page table lookups across
    /// consecutive page ops in the same `(base, arena)`.
    pub fn issue_batch(
        &mut self,
        stream: usize,
        rank: Option<(Rank, u64)>,
        ops: &[IssueOp],
    ) -> std::result::Result<(), Refusal> {
        if ops.is_empty() {
            return Ok(());
        }
        let stream = self.ensure_stream(stream)?;
        let (rank, batch) = match rank {
            Some((r, b)) => (Some(self.ensure_rank(r)?), b),
            None => (None, 0),
        };
        let mut idx = 0;
        while idx < ops.len() {
            if let Range::Page { base, arena, .. } = ops[idx].range {
                let mut end = idx + 1;
                while end < ops.len() {
                    if !matches!(
                        ops[end].range,
                        Range::Page {
                            base: b,
                            arena: a,
                            ..
                        } if b == base && a == arena
                    ) {
                        break;
                    }
                    end += 1;
                }
                let mut table = self.ranges.take_page_table(base, arena);
                let result = (|| -> std::result::Result<(), Refusal> {
                    for &op in &ops[idx..end] {
                        let Range::Page { offset, .. } = op.range else {
                            unreachable!();
                        };
                        let range_id = if let Some(&id) = table.get(&offset) {
                            id
                        } else {
                            let Some(id) = self.model.add_range(false) else {
                                let refusal = Refusal {
                                    op: "range",
                                    rule: Rule::Capacity,
                                };
                                self.refusals
                                    .record(refusal, || format!("range range={}", op.range));
                                return Err(refusal);
                            };
                            table.insert(offset, id);
                            self.ranges.push_range_slot(op.range);
                            id
                        };
                        self.apply_issue(stream, rank, batch, range_id, op, false)?;
                    }
                    Ok(())
                })();
                self.ranges.restore_page_table(base, arena, table);
                result?;
                idx = end;
                continue;
            }
            let op = ops[idx];
            let range_id = self.ensure_range(op.range)?;
            self.apply_issue(stream, rank, batch, range_id, op, false)?;
            idx += 1;
        }
        Ok(())
    }

    /// Records traced point `point` on `stream`.
    pub fn record(&mut self, stream: usize, point: u64) -> std::result::Result<(), Refusal> {
        let stream = self.ensure_stream(stream)?;
        let model_point = self.model.counts().1;
        self.take("record", DeviceInput::Record { stream })?;
        if let Some(previous) = self.streams.record(point, model_point, stream) {
            self.model.forget_point(previous);
        }
        Ok(())
    }

    /// Orders `stream` behind traced `point`.
    pub fn wait(&mut self, stream: usize, point: u64) -> std::result::Result<(), Refusal> {
        let stream = self.ensure_stream(stream)?;
        let Some((model_point, on_stream)) = self.streams.get_point(point) else {
            self.counters.unknown_points += 1;
            return Ok(());
        };
        if on_stream == stream {
            self.counters.own_waits += 1;
            return Ok(());
        }
        self.take(
            "wait",
            DeviceInput::Wait {
                stream,
                point: model_point,
            },
        )
    }

    /// Observes that the device passed traced `point`, advancing stream items up to it and
    /// sweeping any retired overwritten points on the same stream that this observation covers.
    pub fn observe(&mut self, point: u64) -> std::result::Result<(), Refusal> {
        let Some((model_point, stream)) = self.streams.get_point(point) else {
            self.counters.unknown_points += 1;
            return Ok(());
        };
        self.pass_to(model_point)?;
        self.take("observe", DeviceInput::Observe { point: model_point })?;
        self.streams
            .mark_observed_and_sweep(point, model_point, stream, |old_mp| {
                self.model.forget_point(old_mp);
            });
        Ok(())
    }

    /// Unconditionally forgets traced `point` once no handle can ever wait on or observe it again
    /// (for example on `Event::drop`, or right after `Stream::synchronize`'s observation).
    pub fn forget_point(&mut self, point: u64) {
        if let Some(model_point) = self.streams.forget(point) {
            self.model.forget_point(model_point);
        }
    }

    /// Retires traced `point` when a reused `Event` overwrites it with a newer record.
    ///
    /// If `point` was already observed, it is forgotten immediately; otherwise it stays in
    /// `points` until observed or until a later observation on the same stream passes it, avoiding
    /// any race with a concurrent `synchronize`/`query` that read `point` before the overwrite.
    pub fn retire_point(&mut self, point: u64) {
        if let Some(model_point) = self.streams.retire(point) {
            self.model.forget_point(model_point);
        }
    }

    /// Reports that `rank` ended every batch up to `batch`.
    pub fn report(&mut self, rank: Rank, batch: u64) -> std::result::Result<(), Refusal> {
        let rank = self.ensure_rank(rank)?;
        self.take("report", DeviceInput::Report { rank, batch })
    }

    /// Grants traced lease `lease` of directly addressed `range`.
    pub fn grant(&mut self, lease: u64, range: Range) -> std::result::Result<(), Refusal> {
        let range_id = self.ensure_range(range)?;
        if let Range::Address(address) = range {
            self.ranges.clear_unmapped(address);
        }
        self.follow(range_id)?;
        let model_lease = self.model.counts().3;
        self.take("grant", DeviceInput::Grant { range: range_id })?;
        self.leases.insert(lease, model_lease);
        Ok(())
    }

    /// Returns traced lease `lease`, removing it from live lease state when accepted.
    pub fn return_lease(&mut self, lease: u64) -> std::result::Result<(), Refusal> {
        let model_lease = self.leases.get(&lease).copied().unwrap_or(usize::MAX);
        self.take("return", DeviceInput::Return { lease: model_lease })?;
        self.leases.remove(&lease);
        Ok(())
    }

    /// Maps directly addressed `range` for a new holder, unmapping a retiring block first if a pool
    /// reused it, and issuing `Grow` when a previously given-back arena unit is mapped again.
    pub fn map(&mut self, range: Range) -> std::result::Result<(), Refusal> {
        let Range::Address(address) = range else {
            return Ok(());
        };
        if self.ranges.mapping_state(address) == Some(Held::Retiring) {
            self.unmap(range, false)?;
        }
        self.ranges.clear_unmapped(address);
        if let Some(unit) = self.tables.get_unit(address) {
            let first_seen = self.tables.mark_unit_seen(unit);
            if !(first_seen && self.model.unit_held(unit)) {
                self.pass_cleared_tables(unit)?;
                self.take("grow", DeviceInput::Grow { unit })?;
            }
        }
        let range_id = self.ensure_range(range)?;
        if self.ranges.flags(range_id) & FLAG_IMPLICIT_FOLLOWED != 0 {
            self.ranges.clear_flags(range_id, FLAG_IMPLICIT_FOLLOWED);
            self.take("release", DeviceInput::Release { range: range_id })?;
            self.ranges.set_mapping(address, Held::Retiring);
            self.take("unmap", DeviceInput::Unmap { range: range_id })?;
            self.ranges.clear_flags(range_id, FLAG_FOLLOWED);
        }
        self.take("map", DeviceInput::Map { range: range_id })?;
        self.ranges.set_mapping(address, Held::Owned);
        // Direct ranges may be populated by uninstrumented CUDA kernels, CPU writes into
        // page-locked buffers, or imported cross-epoch storage; do not prohibit their first read
        // via `fill_untracked`, while `place` on pages still enforces strict `NoUninitRead`.
        let flags =
            (self.ranges.flags(range_id) | FLAG_FOLLOWED) & !(FLAG_WRITTEN | FLAG_UNOBSERVED_WRITE);
        self.ranges.set_flags(range_id, flags);
        Ok(())
    }

    /// Gives up directly addressed `range` (stays mapped until `unmap`).
    pub fn release(&mut self, range: Range) -> std::result::Result<(), Refusal> {
        let Range::Address(address) = range else {
            return Ok(());
        };
        if self.ranges.mapping_state(address) == Some(Held::Retiring)
            || self.ranges.is_unmapped(address)
        {
            return Ok(());
        }
        let range_id = self.ensure_range(range)?;
        self.follow(range_id)?;
        self.ranges.set_mapping(address, Held::Retiring);
        self.take("release", DeviceInput::Release { range: range_id })
    }

    /// Replaces the backing of directly addressed `range` in place, at unchanged addresses: refused
    /// with `Rule::Unended` while a use of the range is not observed ended, and with
    /// `Rule::Owner` unless its owner holds it mapped. Its mapping, contents and leases stay as
    /// they were, so the range's fill state is left unchanged.
    pub fn remap(&mut self, range: Range) -> std::result::Result<(), Refusal> {
        if !matches!(range, Range::Address(_)) {
            return Ok(());
        }
        let range_id = self.ensure_range(range)?;
        self.follow(range_id)?;
        self.take("remap", DeviceInput::Remap { range: range_id })
    }

    /// Unmaps directly addressed `range`. When `dropped` is true (owner teardown), entries still
    /// naming an arena unit at `range` are cleared before `GiveBack`, so in-flight steps still
    /// enforce `Rule::Stamp` while teardown does not spuriously trip `Rule::Table`.
    pub fn unmap(&mut self, range: Range, dropped: bool) -> std::result::Result<(), Refusal> {
        let Range::Address(address) = range else {
            return Ok(());
        };
        if self.ranges.is_unmapped(address) {
            return Ok(());
        }
        if let Some(unit) = self.tables.get_unit(address) {
            let _ = self.tables.mark_unit_seen(unit);
            if dropped && self.model.unit_tbl_refs(unit) != 0 {
                for entry in self.tables.unit_entries_snapshot(unit) {
                    if self.model.tbl_unit(entry) == Some(unit) {
                        self.take("entry", DeviceInput::SetEntry { entry, unit: None })?;
                    }
                    if self.model.tbl_unit(entry) != Some(unit)
                        && self.model.dtbl_unit(entry) != Some(unit)
                    {
                        self.tables.remove_unit_entry(unit, entry);
                    }
                    if self.model.unit_tbl_refs(unit) == 0 {
                        break;
                    }
                }
            }
            self.take("giveback", DeviceInput::GiveBack { unit })?;
        }
        let range_id = self.ensure_range(range)?;
        self.follow(range_id)?;
        self.take("unmap", DeviceInput::Unmap { range: range_id })?;
        self.ranges.mark_unmapped(address);
        self.ranges
            .clear_flags(range_id, FLAG_FOLLOWED | FLAG_IMPLICIT_FOLLOWED);
        Ok(())
    }

    /// Places page `range` for a new holder: its contents are uninitialized until a filling write
    /// covers it.
    pub fn place(&mut self, range: Range) -> std::result::Result<(), Refusal> {
        let range_id = self.ensure_range(range)?;
        self.ranges.add_flags(range_id, FLAG_WRITTEN);
        self.take("place", DeviceInput::Place { range: range_id })
    }

    /// Writes device-table `entry` of `arena` on `stream` to name arena unit `unit` (`None` clears
    /// the entry).
    pub fn entry(
        &mut self,
        stream: usize,
        arena: u64,
        entry: (u8, u32, u32),
        unit: Option<u64>,
    ) -> std::result::Result<(), Refusal> {
        let entry_id = self.ensure_entry(stream, arena, entry)?;
        let unit_id = match unit {
            Some(address) => {
                let id = self.ensure_unit(address)?;
                let _ = self.tables.mark_unit_seen(id);
                self.tables.record_unit_entry(id, entry_id);
                Some(id)
            }
            None => None,
        };
        self.take(
            "entry",
            DeviceInput::SetEntry {
                entry: entry_id,
                unit: unit_id,
            },
        )
    }

    /// Places a batch of pages for new holders.
    pub fn place_batch(&mut self, ranges: &[Range]) -> std::result::Result<(), Refusal> {
        for &range in ranges {
            self.place(range)?;
        }
        Ok(())
    }

    /// Writes a batch of device-table entries of `arena` on `stream`, resolving `stream` once,
    /// caching the last resolved arena unit across consecutive entries in the same unit, and
    /// indexing per `(class, slot)` position array directly.
    pub fn entry_batch(
        &mut self,
        stream: usize,
        arena: u64,
        entries: &[EntryWrite],
    ) -> std::result::Result<(), Refusal> {
        if entries.is_empty() {
            return Ok(());
        }
        let stream_id = self.ensure_stream(stream)?;
        let mut last_unit: Option<(u64, usize)> = None;
        let mut idx = 0;
        while idx < entries.len() {
            let (class, slot, _) = entries[idx].entry;
            let mut end = idx + 1;
            while end < entries.len() {
                let (c, s, _) = entries[end].entry;
                if c != class || s != slot {
                    break;
                }
                end += 1;
            }
            let max_pos = entries[idx..end]
                .iter()
                .map(|w| w.entry.2 as usize)
                .max()
                .unwrap_or(0);
            let key = (stream, arena, class, slot);
            let mut positions = self.tables.take_slot_positions(key, max_pos + 1);
            let result = (|| -> std::result::Result<(), Refusal> {
                for &EntryWrite {
                    entry: (_, _, position),
                    unit,
                } in &entries[idx..end]
                {
                    let pos = position as usize;
                    let entry_id = if positions[pos] != UNSET_ENTRY {
                        positions[pos]
                    } else {
                        let Some(id) = self.model.add_entry(stream_id) else {
                            let refusal = Refusal {
                                op: "entry",
                                rule: Rule::Capacity,
                            };
                            self.refusals.record(refusal, || {
                                format!(
                                    "entry s={stream:#x} arena={} e={class}.{slot}.{position}",
                                    Range::Address(arena)
                                )
                            });
                            return Err(refusal);
                        };
                        self.tables
                            .push_entry_metadata(stream_id, (stream, arena, class, slot, position));
                        positions[pos] = id;
                        id
                    };
                    let unit_id = match unit {
                        Some(address) => {
                            let id = if let Some((prev_addr, prev_id)) = last_unit
                                && prev_addr == address
                            {
                                prev_id
                            } else {
                                let id = self.ensure_unit(address)?;
                                let _ = self.tables.mark_unit_seen(id);
                                last_unit = Some((address, id));
                                id
                            };
                            self.tables.record_unit_entry(id, entry_id);
                            Some(id)
                        }
                        None => None,
                    };
                    self.take(
                        "entry",
                        DeviceInput::SetEntry {
                            entry: entry_id,
                            unit: unit_id,
                        },
                    )?;
                }
                Ok(())
            })();
            self.tables.restore_slot_positions(key, positions);
            result?;
            idx = end;
        }
        Ok(())
    }

    /// Records the result of an operation invoked from an infallible site (such as `Drop`): an
    /// enforcing ledger keeps the first refusal so the next fallible device call surfaces it as an
    /// error; a reporting one counted and kept it already.
    pub fn note_infallible(&mut self, result: std::result::Result<(), Refusal>) {
        if let Err(refusal) = result {
            self.refusals.record_infallible(refusal);
        }
    }

    /// Whether the underlying [`DeviceModel`] has observed a sticky device-table fault.
    pub fn faulted(&self) -> bool {
        self.model.faulted()
    }

    /// What a refusal does to the operation it refused.
    pub fn mode(&self) -> Mode {
        self.refusals.mode
    }

    /// The first [`KEPT`] refusals, with the operations they refused, in the order they came.
    pub fn kept(&self) -> &[Refused] {
        &self.refusals.kept
    }

    /// Counters and current compacted live sizes.
    pub fn stats(&self) -> LedgerStats {
        let (pending_items, live_points, live_uses, live_leases) = self.model.live_counts();
        LedgerStats {
            inputs: self.counters.inputs,
            refusals: self.refusals.count,
            passes: self.counters.passes,
            untracked_maps: self.counters.untracked_maps,
            untracked_fills: self.counters.untracked_fills,
            unknown_points: self.counters.unknown_points,
            own_waits: self.counters.own_waits,
            streams: self.streams.stream_count(),
            ranges: self.ranges.len(),
            units: self.tables.unit_count(),
            entries: self.tables.entry_count(),
            pending_items,
            live_points,
            live_uses,
            live_leases,
        }
    }
}

/// Resolves whether the process-wide ledger is enabled from an explicit override value (e.g.
/// `HLSE_DEVICE_LEDGER`) and whether full `HLSE_MEMORY_TRACE` is active without a record filter.
pub(crate) fn parse_enabled(env_override: Option<&str>, full_trace: bool) -> bool {
    if let Some(value) = env_override {
        let trimmed = value.trim();
        return !trimmed.is_empty()
            && !matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            );
    }
    full_trace
}

#[cfg(test)]
mod tests;
