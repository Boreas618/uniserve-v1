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
//! Set `EVOSERVE_DEVICE_LEDGER=1` to activate the process-wide ledger on its own; full
//! `EVOSERVE_MEMORY_TRACE` runs (without a `EVOSERVE_MEMORY_TRACE_RECORDS` filter) also run the
//! ledger unless `EVOSERVE_DEVICE_LEDGER=0` is set explicitly.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;

use evoserve_core::device::{DeviceInput, DeviceModel, DeviceOutput, Item};
use evoserve_core::machine::Machine;

use crate::trace::{Range, Rank};

pub use evoserve_core::device::Rule;

/// Environment variable controlling the process-wide device ledger:
/// - `1` / `true` / `on` / `strict`: enable the ledger even without `EVOSERVE_MEMORY_TRACE`;
/// - `0` / `false` / `off`: disable the ledger even when `EVOSERVE_MEMORY_TRACE` is set;
/// - unset: enabled when full `EVOSERVE_MEMORY_TRACE` is active (no `EVOSERVE_MEMORY_TRACE_RECORDS`
///   filter), disabled otherwise.
pub const ENV: &str = "EVOSERVE_DEVICE_LEDGER";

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Held {
    Owned,
    Retiring,
    Unmapped,
}

/// Live in-process state machine checking device operations against [`DeviceModel`].
pub struct DeviceLedger {
    model: DeviceModel,
    streams: HashMap<usize, usize>,
    ranks: HashMap<Rank, usize>,
    ranges: HashMap<Range, usize>,
    units: HashMap<u64, usize>,
    entries: HashMap<(usize, u64, u8, u32, u32), usize>,
    /// Model stream index owning each model table entry, for `pass_cleared_tables`.
    entry_streams: Vec<usize>,
    /// Live process point id -> `(model_point_id, model_stream_id)`.
    points: HashMap<u64, (usize, usize)>,
    /// Process point ids that have already been observed at least once and can be forgotten
    /// immediately if overwritten by a reused event.
    observed_points: HashSet<u64>,
    /// Overwritten-but-unobserved point ids per model stream, ordered by ascending `model_point`.
    /// Swept whenever a later observation on the same stream passes them.
    retiring_by_stream: Vec<VecDeque<(u64, usize)>>,
    /// Live process lease id -> `model_lease_id`.
    leases: HashMap<u64, usize>,
    /// Mapping lifecycle of directly addressed ranges seen through `map`/`release`/`unmap`.
    mapped: HashMap<u64, Held>,
    /// Direct model ranges whose `Map` has already been submitted to `model`.
    followed: HashSet<usize>,
    /// Subset of `followed` mapped only implicitly via `follow` (untracked allocations or
    /// narrowed slice leases without explicit `map`/`unmap`), so a later tracked `map` reusing the
    /// same virtual address cleanly retires the implicit mapping (while still refusing
    /// `Rule::Leased` if any lease of the old holder lives).
    implicit_followed: HashSet<usize>,
    /// Model ranges whose contents are tracked by the ledger (`place` or a filling write).
    written: HashSet<usize>,
    /// Model ranges that have a non-filling write issued since their last full observation/map, so
    /// an untracked-content fill before a read runs on the reader's stream rather than conflicting
    /// with the reader's own unobserved partial write.
    unobserved_writes: HashSet<usize>,
    /// Arena units already seen by an entry, map, or unmap: the startup `map` of an untouched held
    /// unit needs no `Grow` because `add_unit` starts a unit held.
    units_seen: HashSet<usize>,
    /// All refusals recorded since creation or the last [`Self::clear_refusals`].
    refusals: Vec<Refusal>,
    /// First refusal recorded by an infallible (`Drop`) site not yet surfaced to a fallible call.
    pending_refusal: Option<Refusal>,
    inputs: usize,
    passes: usize,
    untracked_maps: usize,
    untracked_fills: usize,
    unknown_points: usize,
    own_waits: usize,
}

impl Default for DeviceLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceLedger {
    /// Creates an empty ledger with stream 0 reserved for untracked-content fills.
    pub fn new() -> Self {
        let model = DeviceModel::new(1, 0, &Vec::new(), 0, &Vec::new());
        Self {
            model,
            streams: HashMap::new(),
            ranks: HashMap::new(),
            ranges: HashMap::new(),
            units: HashMap::new(),
            entries: HashMap::new(),
            entry_streams: Vec::new(),
            points: HashMap::new(),
            observed_points: HashSet::new(),
            retiring_by_stream: vec![VecDeque::new()],
            leases: HashMap::new(),
            mapped: HashMap::new(),
            followed: HashSet::new(),
            implicit_followed: HashSet::new(),
            written: HashSet::new(),
            unobserved_writes: HashSet::new(),
            units_seen: HashSet::new(),
            refusals: Vec::new(),
            pending_refusal: None,
            inputs: 0,
            passes: 0,
            untracked_maps: 0,
            untracked_fills: 0,
            unknown_points: 0,
            own_waits: 0,
        }
    }

    fn take(&mut self, op: &'static str, input: DeviceInput) -> std::result::Result<(), Refusal> {
        self.inputs += 1;
        self.model.take(input);
        let mut refused = None;
        while let Some(DeviceOutput::Refused { rule }) = self.model.next() {
            refused = Some(rule);
        }
        if let Some(rule) = refused {
            let refusal = Refusal { op, rule };
            self.refusals.push(refusal);
            return Err(refusal);
        }
        Ok(())
    }

    fn record_infallible_refusal(&mut self, refusal: Refusal) {
        if self.pending_refusal.is_none() {
            self.pending_refusal = Some(refusal);
        }
    }

    /// Takes and clears any refusal previously recorded at an infallible (e.g. `Drop`) site.
    pub fn take_pending_refusal(&mut self) -> Option<Refusal> {
        self.pending_refusal.take()
    }

    fn ensure_stream(&mut self, handle: usize) -> std::result::Result<usize, Refusal> {
        if let Some(&id) = self.streams.get(&handle) {
            return Ok(id);
        }
        let Some(id) = self.model.add_stream() else {
            let refusal = Refusal {
                op: "stream",
                rule: Rule::Capacity,
            };
            self.refusals.push(refusal);
            return Err(refusal);
        };
        self.streams.insert(handle, id);
        self.retiring_by_stream.push(VecDeque::new());
        Ok(id)
    }

    fn ensure_rank(&mut self, rank: Rank) -> std::result::Result<usize, Refusal> {
        if let Some(&id) = self.ranks.get(&rank) {
            return Ok(id);
        }
        let Some(id) = self.model.add_rank() else {
            let refusal = Refusal {
                op: "rank",
                rule: Rule::Capacity,
            };
            self.refusals.push(refusal);
            return Err(refusal);
        };
        self.ranks.insert(rank, id);
        Ok(id)
    }

    fn ensure_range(&mut self, range: Range) -> std::result::Result<usize, Refusal> {
        if let Some(&id) = self.ranges.get(&range) {
            return Ok(id);
        }
        let direct = matches!(range, Range::Address(_));
        let Some(id) = self.model.add_range(direct) else {
            let refusal = Refusal {
                op: "range",
                rule: Rule::Capacity,
            };
            self.refusals.push(refusal);
            return Err(refusal);
        };
        self.ranges.insert(range, id);
        Ok(id)
    }

    fn ensure_unit(&mut self, unit_address: u64) -> std::result::Result<usize, Refusal> {
        if let Some(&id) = self.units.get(&unit_address) {
            return Ok(id);
        }
        let Some(id) = self.model.add_unit() else {
            let refusal = Refusal {
                op: "unit",
                rule: Rule::Capacity,
            };
            self.refusals.push(refusal);
            return Err(refusal);
        };
        self.units.insert(unit_address, id);
        Ok(id)
    }

    fn ensure_entry(
        &mut self,
        stream_handle: usize,
        arena: u64,
        entry: (u8, u32, u32),
    ) -> std::result::Result<usize, Refusal> {
        let key = (stream_handle, arena, entry.0, entry.1, entry.2);
        if let Some(&id) = self.entries.get(&key) {
            return Ok(id);
        }
        let stream = self.ensure_stream(stream_handle)?;
        let Some(id) = self.model.add_entry(stream) else {
            let refusal = Refusal {
                op: "entry",
                rule: Rule::Capacity,
            };
            self.refusals.push(refusal);
            return Err(refusal);
        };
        self.entry_streams.push(stream);
        self.entries.insert(key, id);
        Ok(id)
    }

    fn follow(&mut self, range: usize) -> std::result::Result<(), Refusal> {
        if self.followed.insert(range) {
            self.implicit_followed.insert(range);
            self.untracked_maps += 1;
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
        self.passes += 1;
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
        if self.written.contains(&range) {
            return Ok(());
        }
        self.untracked_fills += 1;
        if self.unobserved_writes.contains(&range) {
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
            self.written.insert(range);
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
        self.written.insert(range);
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
        for entry in 0..self.model.entries_len() {
            if self.model.dtbl_unit(entry) == Some(unit) && self.model.tbl_unit(entry) != Some(unit)
            {
                let stream = self.entry_streams[entry];
                while !self.model.is_lost(stream)
                    && matches!(self.model.next_item(stream), Some(Item::Table(_)))
                {
                    self.passes += 1;
                    self.take("pass", DeviceInput::Pass { stream })?;
                    if self.model.dtbl_unit(entry) != Some(unit) {
                        break;
                    }
                }
                if self.model.unit_dtbl_refs(unit) == 0 {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Issues a use of `range` on `stream`, for optional `(rank, batch)`, with `(write, fill)`,
    /// page-move flag `moved`, optional traced `lease` id, and `tables` (true for table-reading
    /// forward steps).
    #[allow(clippy::too_many_arguments)]
    pub fn issue(
        &mut self,
        stream: usize,
        rank: Option<(Rank, u64)>,
        range: Range,
        (write, fill): (bool, bool),
        moved: bool,
        lease: Option<u64>,
        tables: bool,
    ) -> std::result::Result<(), Refusal> {
        let stream = self.ensure_stream(stream)?;
        let range = self.ensure_range(range)?;
        let (rank, batch) = match rank {
            Some((r, b)) => (Some(self.ensure_rank(r)?), b),
            None => (None, 0),
        };
        let lease = lease.map(|id| self.leases.get(&id).copied().unwrap_or(usize::MAX));
        if fill {
            self.written.insert(range);
            self.unobserved_writes.remove(&range);
        } else if write {
            self.unobserved_writes.insert(range);
        } else {
            self.fill_untracked(stream, range, lease)?;
        }
        self.take(
            if tables { "step" } else { "issue" },
            DeviceInput::Issue {
                stream,
                rank,
                batch,
                range,
                write,
                fill,
                moved,
                lease,
                tables,
            },
        )
    }

    /// Records traced point `point` on `stream`.
    pub fn record(&mut self, stream: usize, point: u64) -> std::result::Result<(), Refusal> {
        let stream = self.ensure_stream(stream)?;
        let model_point = self.model.counts().1;
        self.take("record", DeviceInput::Record { stream })?;
        if let Some((previous, _)) = self.points.insert(point, (model_point, stream)) {
            self.observed_points.remove(&point);
            self.model.forget_point(previous);
        }
        Ok(())
    }

    /// Orders `stream` behind traced `point`.
    pub fn wait(&mut self, stream: usize, point: u64) -> std::result::Result<(), Refusal> {
        let stream = self.ensure_stream(stream)?;
        let Some(&(model_point, on_stream)) = self.points.get(&point) else {
            self.unknown_points += 1;
            return Ok(());
        };
        if on_stream == stream {
            self.own_waits += 1;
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
        let Some(&(model_point, stream)) = self.points.get(&point) else {
            self.unknown_points += 1;
            return Ok(());
        };
        self.pass_to(model_point)?;
        self.take("observe", DeviceInput::Observe { point: model_point })?;
        self.observed_points.insert(point);

        // Any earlier overwritten point on `stream` has strictly smaller `model_point` (and thus
        // earlier stream position and <= cover across all streams), so this observation covers it.
        if let Some(queue) = self.retiring_by_stream.get_mut(stream) {
            while let Some(&(old_id, old_mp)) = queue.front() {
                if old_mp > model_point {
                    break;
                }
                queue.pop_front();
                if self.points.get(&old_id).copied() == Some((old_mp, stream)) {
                    self.points.remove(&old_id);
                    self.observed_points.remove(&old_id);
                    self.model.forget_point(old_mp);
                }
            }
        }
        Ok(())
    }

    /// Unconditionally forgets traced `point` once no handle can ever wait on or observe it again
    /// (for example on `Event::drop`, or right after `Stream::synchronize`'s observation).
    pub fn forget_point(&mut self, point: u64) {
        self.observed_points.remove(&point);
        if let Some((model_point, _)) = self.points.remove(&point) {
            self.model.forget_point(model_point);
        }
    }

    /// Retires traced `point` when a reused `Event` overwrites it with a newer record.
    ///
    /// If `point` was already observed, it is forgotten immediately; otherwise it stays in
    /// `points` until observed or until a later observation on the same stream passes it, avoiding
    /// any race with a concurrent `synchronize`/`query` that read `point` before the overwrite.
    pub fn retire_point(&mut self, point: u64) {
        if self.observed_points.remove(&point) {
            if let Some((model_point, _)) = self.points.remove(&point) {
                self.model.forget_point(model_point);
            }
            return;
        }
        if let Some(&(model_point, stream)) = self.points.get(&point)
            && let Some(queue) = self.retiring_by_stream.get_mut(stream)
        {
            queue.push_back((point, model_point));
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
        if let Range::Address(address) = range
            && self.mapped.get(&address) == Some(&Held::Unmapped)
        {
            self.mapped.remove(&address);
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
        if self.mapped.get(&address) == Some(&Held::Retiring) {
            self.unmap(range, false)?;
        }
        if let Some(&unit) = self.units.get(&address)
            && !(self.units_seen.insert(unit) && self.model.unit_held(unit))
        {
            self.pass_cleared_tables(unit)?;
            self.take("grow", DeviceInput::Grow { unit })?;
        }
        let range_id = self.ensure_range(range)?;
        if self.implicit_followed.remove(&range_id) {
            self.take("release", DeviceInput::Release { range: range_id })?;
            self.mapped.insert(address, Held::Retiring);
            self.take("unmap", DeviceInput::Unmap { range: range_id })?;
            self.followed.remove(&range_id);
        }
        self.take("map", DeviceInput::Map { range: range_id })?;
        self.mapped.insert(address, Held::Owned);
        self.followed.insert(range_id);
        // Direct ranges may be populated by uninstrumented CUDA kernels, CPU writes into
        // page-locked buffers, or imported cross-epoch storage; do not prohibit their first read
        // via `fill_untracked`, while `place` on pages still enforces strict `NoUninitRead`.
        self.written.remove(&range_id);
        self.unobserved_writes.remove(&range_id);
        Ok(())
    }

    /// Gives up directly addressed `range` (stays mapped until `unmap`).
    pub fn release(&mut self, range: Range) -> std::result::Result<(), Refusal> {
        let Range::Address(address) = range else {
            return Ok(());
        };
        if matches!(
            self.mapped.get(&address),
            Some(Held::Retiring | Held::Unmapped)
        ) {
            return Ok(());
        }
        let range_id = self.ensure_range(range)?;
        self.follow(range_id)?;
        self.mapped.insert(address, Held::Retiring);
        self.take("release", DeviceInput::Release { range: range_id })
    }

    /// Unmaps directly addressed `range`. When `dropped` is true (owner teardown), entries still
    /// naming an arena unit at `range` are cleared before `GiveBack`, so in-flight steps still
    /// enforce `Rule::Stamp` while teardown does not spuriously trip `Rule::Table`.
    pub fn unmap(&mut self, range: Range, dropped: bool) -> std::result::Result<(), Refusal> {
        let Range::Address(address) = range else {
            return Ok(());
        };
        if self.mapped.get(&address) == Some(&Held::Unmapped) {
            return Ok(());
        }
        if let Some(&unit) = self.units.get(&address) {
            self.units_seen.insert(unit);
            if dropped && self.model.unit_tbl_refs(unit) != 0 {
                for entry in 0..self.model.entries_len() {
                    if self.model.tbl_unit(entry) == Some(unit) {
                        self.take("entry", DeviceInput::SetEntry { entry, unit: None })?;
                        if self.model.unit_tbl_refs(unit) == 0 {
                            break;
                        }
                    }
                }
            }
            self.take("giveback", DeviceInput::GiveBack { unit })?;
        }
        let range_id = self.ensure_range(range)?;
        self.follow(range_id)?;
        self.take("unmap", DeviceInput::Unmap { range: range_id })?;
        self.mapped.insert(address, Held::Unmapped);
        self.followed.remove(&range_id);
        self.implicit_followed.remove(&range_id);
        Ok(())
    }

    /// Places page `range` for a new holder: its contents are uninitialized until a filling write
    /// covers it.
    pub fn place(&mut self, range: Range) -> std::result::Result<(), Refusal> {
        let range_id = self.ensure_range(range)?;
        self.written.insert(range_id);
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
                self.units_seen.insert(id);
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

    /// Records the result of an operation invoked from an infallible site (such as `Drop`),
    /// preserving the first refusal so the next fallible device call surfaces it as an error.
    pub fn note_infallible(&mut self, result: std::result::Result<(), Refusal>) {
        if let Err(refusal) = result {
            self.record_infallible_refusal(refusal);
        }
    }

    /// Whether the underlying [`DeviceModel`] has observed a sticky device-table fault.
    pub fn faulted(&self) -> bool {
        self.model.faulted()
    }

    /// All refusals recorded by this ledger.
    pub fn refusals(&self) -> &[Refusal] {
        &self.refusals
    }

    /// Drains and returns all refusals recorded so far.
    pub fn clear_refusals(&mut self) -> Vec<Refusal> {
        self.pending_refusal = None;
        std::mem::take(&mut self.refusals)
    }

    /// Counters and current compacted live sizes.
    pub fn stats(&self) -> LedgerStats {
        let (pending_items, live_points, live_uses, live_leases) = self.model.live_counts();
        LedgerStats {
            inputs: self.inputs,
            refusals: self.refusals.len(),
            passes: self.passes,
            untracked_maps: self.untracked_maps,
            untracked_fills: self.untracked_fills,
            unknown_points: self.unknown_points,
            own_waits: self.own_waits,
            streams: self.streams.len(),
            ranges: self.ranges.len(),
            units: self.units.len(),
            entries: self.entries.len(),
            pending_items,
            live_points,
            live_uses,
            live_leases,
        }
    }
}

/// Whether the process-wide ledger is configured on via environment variables.
pub(crate) fn configured_enabled() -> bool {
    if let Ok(value) = std::env::var(ENV) {
        let trimmed = value.trim();
        return !trimmed.is_empty()
            && !matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            );
    }
    std::env::var_os(crate::trace::DIRECTORY).is_some()
        && std::env::var_os(crate::trace::RECORDS).is_none()
}

/// Whether the process-wide ledger is active.
pub fn enabled() -> bool {
    crate::trace::ledger_enabled()
}

/// Returns the first refusal recorded at an infallible (`Drop`) site on the process-wide ledger,
/// if any, clearing the pending slot.
pub fn check_pending() -> crate::Result<()> {
    crate::trace::check_ledger_pending()
}

/// Drains and returns every refusal recorded on the process-wide ledger.
pub fn take_refusals() -> Vec<Refusal> {
    crate::trace::take_ledger_refusals()
}

/// Current statistics of the process-wide ledger, or `None` if it is inactive.
pub fn stats() -> Option<LedgerStats> {
    crate::trace::ledger_stats()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rank(r: u32) -> Rank {
        Rank {
            instance: 1,
            group: 0,
            rank: r,
        }
    }

    #[test]
    fn catches_uninitialized_placed_page_read_even_after_partial_write() {
        let mut ledger = DeviceLedger::new();
        let page = Range::Page {
            base: 0x1000_0000,
            arena: 0,
            offset: 4096,
        };
        let stream = 0x10;

        assert_eq!(ledger.place(page), Ok(()));
        // Partial write does not fill every byte of a placed block.
        assert_eq!(
            ledger.issue(
                stream,
                Some((rank(0), 1)),
                page,
                (true, false),
                false,
                None,
                false
            ),
            Ok(())
        );
        // Reading the placed page before a filling write breaks NoUninitRead.
        assert_eq!(
            ledger.issue(
                stream,
                Some((rank(0), 1)),
                page,
                (false, false),
                false,
                None,
                false
            ),
            Err(Refusal {
                op: "issue",
                rule: Rule::Unwritten,
            })
        );
        // Clearing/filling the page initializes it so reads succeed.
        assert_eq!(
            ledger.issue(stream, None, page, (true, true), false, None, false),
            Ok(())
        );
        assert_eq!(
            ledger.issue(
                stream,
                Some((rank(0), 1)),
                page,
                (false, false),
                false,
                None,
                false
            ),
            Ok(())
        );
    }

    #[test]
    fn catches_unawaited_move_report_early_lease_return_and_cross_stream_race() {
        let mut ledger = DeviceLedger::new();
        let s0 = 0x10;
        let s1 = 0x20;
        let page = Range::Page {
            base: 0x1000_0000,
            arena: 0,
            offset: 8192,
        };
        let direct = Range::Address(0x7f00_0000);

        // Move read+write on s0 cannot be reported before observed.
        assert_eq!(ledger.place(page), Ok(()));
        assert_eq!(
            ledger.issue(s0, None, page, (true, true), false, None, false),
            Ok(())
        );
        assert_eq!(
            ledger.issue(
                s0,
                Some((rank(0), 1)),
                page,
                (false, false),
                true,
                None,
                false
            ),
            Ok(())
        );
        assert_eq!(
            ledger.report(rank(0), 1),
            Err(Refusal {
                op: "report",
                rule: Rule::Completion,
            })
        );

        // Conflicting write on s1 without waiting a point from s0 breaks Order.
        assert_eq!(
            ledger.issue(s1, None, page, (true, true), false, None, false),
            Err(Refusal {
                op: "issue",
                rule: Rule::Order,
            })
        );

        // Recording p1 on s0 and waiting s1 on p1 orders the cross-stream write.
        assert_eq!(ledger.record(s0, 1), Ok(()));
        assert_eq!(ledger.wait(s1, 1), Ok(()));
        assert_eq!(
            ledger.issue(s1, None, page, (true, true), false, None, false),
            Ok(())
        );

        // Direct range lease cannot return while a use holding it has not been observed.
        assert_eq!(ledger.map(direct), Ok(()));
        assert_eq!(ledger.grant(10, direct), Ok(()));
        assert_eq!(
            ledger.issue(s1, None, direct, (true, true), false, Some(10), false),
            Ok(())
        );
        assert_eq!(
            ledger.return_lease(10),
            Err(Refusal {
                op: "return",
                rule: Rule::Return,
            })
        );
        // Unmap while lease lives breaks Leased (after release).
        assert_eq!(ledger.release(direct), Ok(()));
        assert_eq!(
            ledger.unmap(direct, false),
            Err(Refusal {
                op: "unmap",
                rule: Rule::Leased,
            })
        );

        // Observe s1 behind all work; now report, lease return, and unmap succeed.
        assert_eq!(ledger.record(s1, 2), Ok(()));
        assert_eq!(ledger.observe(2), Ok(()));
        ledger.forget_point(1);
        ledger.forget_point(2);
        assert_eq!(ledger.report(rank(0), 1), Ok(()));
        assert_eq!(ledger.return_lease(10), Ok(()));
        assert_eq!(ledger.unmap(direct, false), Ok(()));
    }

    #[test]
    fn catches_stale_table_giveback_and_allows_regrow_after_clear_and_observe() {
        let mut ledger = DeviceLedger::new();
        let s0 = 0x10;
        let region = Range::Address(0x1000_0000);
        let unit_addr = 0x2000_0000;
        let unit_range = Range::Address(unit_addr);
        let arena_addr = 0x2000_0000;

        assert_eq!(ledger.map(region), Ok(()));
        assert_eq!(ledger.map(unit_range), Ok(()));
        assert_eq!(ledger.grant(1, region), Ok(()));
        assert_eq!(
            ledger.entry(s0, arena_addr, (0, 0, 0), Some(unit_addr)),
            Ok(())
        );
        assert_eq!(
            ledger.issue(
                s0,
                Some((rank(0), 1)),
                region,
                (true, false),
                false,
                Some(1),
                true
            ),
            Ok(())
        );

        // Unmapping the unit while an entry still names it breaks Rule::Table.
        assert_eq!(ledger.release(unit_range), Ok(()));
        assert_eq!(
            ledger.unmap(unit_range, false),
            Err(Refusal {
                op: "giveback",
                rule: Rule::Table,
            })
        );

        // Clearing the entry without observing the step breaks Rule::Stamp.
        assert_eq!(ledger.entry(s0, arena_addr, (0, 0, 0), None), Ok(()));
        assert_eq!(
            ledger.unmap(unit_range, false),
            Err(Refusal {
                op: "giveback",
                rule: Rule::Stamp,
            })
        );

        // Observing a point behind the step and clear permits give-back and subsequent grow.
        assert_eq!(ledger.record(s0, 1), Ok(()));
        assert_eq!(ledger.observe(1), Ok(()));
        ledger.forget_point(1);
        assert_eq!(ledger.unmap(unit_range, false), Ok(()));
        assert_eq!(ledger.map(unit_range), Ok(()));
        assert_eq!(
            ledger.entry(s0, arena_addr, (0, 0, 0), Some(unit_addr)),
            Ok(())
        );
    }

    #[test]
    fn retiring_overwritten_points_and_compaction_keep_live_state_bounded() {
        let mut ledger = DeviceLedger::new();
        let s0 = 0x10;
        let region = Range::Address(0x3000_0000);

        assert_eq!(ledger.map(region), Ok(()));
        assert_eq!(ledger.grant(1, region), Ok(()));

        // Simulate 10,000 steps reusing an event (some overwritten before observation, some
        // observed normally) and confirm live_points, live_uses, and pending_items stay O(1).
        let mut pid: u64 = 1;
        for step in 1..=10_000u64 {
            assert_eq!(
                ledger.issue(
                    s0,
                    Some((rank(0), step)),
                    region,
                    (true, false),
                    false,
                    Some(1),
                    false,
                ),
                Ok(())
            );
            // Record an unobserved fence point that gets overwritten by the step's completion point.
            let fence = pid;
            pid += 1;
            assert_eq!(ledger.record(s0, fence), Ok(()));
            ledger.retire_point(fence);

            let done = pid;
            pid += 1;
            assert_eq!(ledger.record(s0, done), Ok(()));
            assert_eq!(ledger.observe(done), Ok(()));
            ledger.retire_point(done);
            assert_eq!(ledger.report(rank(0), step), Ok(()));
        }

        let stats = ledger.stats();
        assert_eq!(stats.refusals, 0);
        assert_eq!(stats.pending_items, 0);
        assert_eq!(stats.live_uses, 0);
        assert_eq!(stats.live_points, 0);
        assert_eq!(stats.live_leases, 1);
    }

    #[test]
    fn multi_rank_pages_with_distinct_bases_do_not_collide_while_same_base_does() {
        let mut ledger = DeviceLedger::new();
        let rank0_page = Range::Page {
            base: 0x1000_0000,
            arena: 0,
            offset: 4096,
        };
        let rank1_page = Range::Page {
            base: 0x2000_0000,
            arena: 0,
            offset: 4096,
        };
        assert_eq!(
            ledger.issue(0x10, None, rank0_page, (true, true), false, None, false),
            Ok(())
        );
        // Distinct arena bases on distinct streams (TP ranks in one process) do not conflict.
        assert_eq!(
            ledger.issue(0x20, None, rank1_page, (true, true), false, None, false),
            Ok(())
        );
        // Same base and offset on another stream without waiting still conflicts.
        assert_eq!(
            ledger.issue(0x20, None, rank0_page, (true, true), false, None, false),
            Err(Refusal {
                op: "issue",
                rule: Rule::Order,
            })
        );
    }

    #[test]
    fn direct_range_partial_write_permits_same_stream_read_and_refuses_cross_stream_race() {
        let mut ledger = DeviceLedger::new();
        let region = Range::Address(0x5000_0000);
        assert_eq!(ledger.map(region), Ok(()));
        assert_eq!(ledger.grant(1, region), Ok(()));
        // Forward step writes region partially on s0.
        assert_eq!(
            ledger.issue(0x10, None, region, (true, false), false, Some(1), false),
            Ok(())
        );
        // Unordered read on s1 refuses with Order.
        assert_eq!(
            ledger.issue(0x20, None, region, (false, false), false, Some(1), false),
            Err(Refusal {
                op: "untracked-fill",
                rule: Rule::Order,
            })
        );
        // Same-stream readback on s0 succeeds cleanly.
        assert_eq!(
            ledger.issue(0x10, None, region, (false, false), false, Some(1), false),
            Ok(())
        );
    }

    #[test]
    fn va_reuse_between_untracked_and_tracked_mappings_enforces_leases_and_double_map() {
        let mut ledger = DeviceLedger::new();
        let va = Range::Address(0x6000_0000);

        // Untracked allocation grants and returns a lease at `va`.
        assert_eq!(ledger.grant(1, va), Ok(()));
        assert_eq!(ledger.return_lease(1), Ok(()));

        // Tracked mapping reusing `va` retires the implicit mapping and maps cleanly.
        assert_eq!(ledger.map(va), Ok(()));

        // Double explicit map of a tracked mapping still refuses `Rule::Address`.
        assert_eq!(
            ledger.map(va),
            Err(Refusal {
                op: "map",
                rule: Rule::Address,
            })
        );

        // Explicit release + unmap frees `va`.
        assert_eq!(ledger.release(va), Ok(()));
        assert_eq!(ledger.unmap(va, false), Ok(()));

        // A later untracked allocation reusing `va` can grant a lease without hitting `Rule::Owner`.
        assert_eq!(ledger.grant(2, va), Ok(()));

        // While lease 2 is still live, a tracked map over `va` refuses `Rule::Leased`.
        assert_eq!(
            ledger.map(va),
            Err(Refusal {
                op: "unmap",
                rule: Rule::Leased,
            })
        );

        // Once lease 2 returns, the tracked map succeeds.
        assert_eq!(ledger.return_lease(2), Ok(()));
        assert_eq!(ledger.map(va), Ok(()));
    }

    #[test]
    fn between_batches_copy_after_report_is_allowed_while_batched_copy_before_report_refuses() {
        let mut ledger = DeviceLedger::new();
        let s0 = 0x10;
        let host = Range::Address(0x7000_0000);
        let dev = Range::Address(0x7100_0000);

        assert_eq!(ledger.grant(1, host), Ok(()));
        assert_eq!(ledger.grant(2, dev), Ok(()));
        // An unawaited copy tagged with batch 1 prevents reporting batch 1 completed.
        assert_eq!(
            ledger.issue(
                s0,
                Some((rank(0), 1)),
                dev,
                (false, false),
                false,
                Some(2),
                false
            ),
            Ok(())
        );
        assert_eq!(
            ledger.issue(
                s0,
                Some((rank(0), 1)),
                host,
                (true, true),
                false,
                Some(1),
                false
            ),
            Ok(())
        );
        assert_eq!(
            ledger.report(rank(0), 1),
            Err(Refusal {
                op: "report",
                rule: Rule::Completion,
            })
        );

        // Once the point behind batch 1 is observed, batch 1 reports cleanly and a subsequent
        // between-batches (`None`) async copy may remain in flight while batch 2 runs and ends.
        assert_eq!(ledger.record(s0, 1), Ok(()));
        assert_eq!(ledger.observe(1), Ok(()));
        assert_eq!(ledger.return_lease(1), Ok(()));
        assert_eq!(ledger.return_lease(2), Ok(()));
        assert_eq!(ledger.report(rank(0), 1), Ok(()));

        assert_eq!(ledger.grant(3, host), Ok(()));
        assert_eq!(ledger.grant(4, dev), Ok(()));
        assert_eq!(
            ledger.issue(s0, None, dev, (false, false), false, Some(4), false),
            Ok(())
        );
        assert_eq!(
            ledger.issue(s0, None, host, (true, true), false, Some(3), false),
            Ok(())
        );
        // Batch 2 can report completed without waiting for the unbatched background copy.
        assert_eq!(ledger.report(rank(0), 2), Ok(()));

        // Observing the background copy's point lets its leases return cleanly.
        assert_eq!(ledger.record(s0, 2), Ok(()));
        assert_eq!(ledger.observe(2), Ok(()));
        assert_eq!(ledger.return_lease(3), Ok(()));
        assert_eq!(ledger.return_lease(4), Ok(()));
    }
}
