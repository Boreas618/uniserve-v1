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
//! ([`DeviceMonitor::forget_point`]) or swept automatically once a later observation on the same
//! stream covers an overwritten event record ([`DeviceMonitor::retire_point`]), keeping live state
//! bounded by in-flight work.
//!
//! Set `HLSE_DEVICE_LEDGER=1` to activate the process-wide ledger on its own; full
//! `HLSE_MEMORY_TRACE` runs (without a `HLSE_MEMORY_TRACE_RECORDS` filter) also run the
//! ledger unless `HLSE_DEVICE_LEDGER=0` is set explicitly. A ledger the environment activates
//! [enforces](Mode::Enforce) the model: a refused operation fails, which is what a GPU suite
//! checks. A deployment that states `worker_config.device_check` activates it in its engine
//! processes ([`crate::trace::check_device_interface`]) to [report](Mode::Report): a refused
//! operation is counted and its first instances kept with the operation in the process's names
//! ([`crate::trace::Refused`]), and serving goes on, so a live server is checked without being
//! disturbed.

mod format;
mod points;
mod ranges;
mod tables;

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::Write;

use hlse_core::device::{DeviceInput, DeviceModel, DeviceOutput, Item};
use hlse_core::machine::Machine;

use self::points::StreamPoints;
use self::ranges::{
    FLAG_FOLLOWED, FLAG_IMPLICIT_FOLLOWED, FLAG_UNOBSERVED_WRITE, FLAG_WRITTEN,
};
use self::tables::{TableRegistry, UNSET_ENTRY};
use crate::trace::{EntryWrite, IssueOp, KEPT, Range, Rank, RefusalLog, Refused};

pub use self::ranges::RangeRegistry;
pub use hlse_core::device::Rule;
pub use hlse_core::regions::RegionAccess;

pub(crate) use self::ranges::MapState;
#[cfg(test)]
pub(crate) use self::ranges::MAX_UNMAPPED_TOMBSTONES;

/// What a refused operation does to the operation itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The operation fails with the refusal (`crate::Error::Ledger`).
    Enforce,
    /// The operation goes on; the refusal is only counted and kept.
    Report,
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
pub struct DeviceRuleError {
    /// Operation name (e.g. `"issue"`, `"return"`, `"report"`, `"unmap"`, `"entry"`).
    pub op: &'static str,
    /// The verified rule broken by the operation.
    pub rule: Rule,
}

impl fmt::Display for DeviceRuleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} (rule {:?})", self.op, self.rule)
    }
}

impl std::error::Error for DeviceRuleError {}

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

/// Operational event counters summarized by [`DeviceMonitor::summary`] and [`DeviceMonitor::inputs`].
#[derive(Default)]
struct LedgerCounters {
    inputs: u64,
    uses: u64,
    moves: u64,
    reports: u64,
    observations: u64,
    leases: u64,
    unmaps: u64,
    passes: u64,
    untracked_maps: u64,
    untracked_fills: u64,
    unknown_points: u64,
    own_waits: u64,
}

/// Live and offline device-interface checker backed by [`DeviceModel`].
pub struct DeviceMonitor {
    model: DeviceModel,
    streams: StreamPoints,
    tables: TableRegistry,
    ranks: RankIndex,
    /// Live process lease id -> `(model_lease_id, model_range_id)`.
    leases: FastMap<u64, (usize, usize)>,
    mode: Mode,
    refusals: RefusalLog,
    pending: Option<DeviceRuleError>,
    counters: LedgerCounters,
    /// Whether `resolve_access` consults the process-wide `AddressSpace` (`crate::regions`).
    /// Enabled for the process live ledger (`Self::live`), disabled for standalone unit tests and
    /// offline trace replay (`Self::new` / `Self::with_mode`).
    use_permission_map: bool,
    /// Optional buffer of every `(DeviceInput, refused)` step sent to `DeviceModel`, written out
    /// by [`Self::write_steps`] for `tools/verification/device/scripts/trace.py`.
    steps: Option<Vec<(DeviceInput, bool)>>,
}

impl Default for DeviceMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceMonitor {
    /// Creates an empty enforcing ledger with stream 0 reserved for untracked-content fills.
    pub fn new() -> Self {
        Self::with_mode(Mode::Enforce)
    }

    /// Creates an empty standalone ledger in `mode`, with stream 0 reserved for untracked-content
    /// fills (does not consult process-global [`crate::regions`] state).
    pub fn with_mode(mode: Mode) -> Self {
        Self::build(mode, false)
    }

    /// Creates the process-wide live ledger in `mode`, consulting [`crate::regions`] to resolve
    /// read-only and guard region permissions for directly addressed ranges on first sight.
    pub(crate) fn live(mode: Mode) -> Self {
        Self::build(mode, true)
    }

    fn build(mode: Mode, use_permission_map: bool) -> Self {
        let model = DeviceModel::new(1, 0, &Vec::new(), 0, &Vec::new());
        Self {
            model,
            streams: StreamPoints::new(),
            tables: TableRegistry::new(),
            ranks: RankIndex::new(),
            leases: FastMap::default(),
            mode,
            refusals: RefusalLog::default(),
            pending: None,
            counters: LedgerCounters::default(),
            use_permission_map,
            steps: None,
        }
    }

    /// Enables recording of every [`DeviceInput`] step (and whether `DeviceModel` refused it) so
    /// [`Self::write_steps`] can emit a `.steps` file for `tools/verification/device/scripts/trace.py`.
    pub fn enable_step_recording(&mut self) {
        self.steps = Some(Vec::new());
    }

    /// Writes the model header (`streams=... ranks=... direct=... read_only=... guard=... units=...
    /// entries=...`) followed by every recorded step line.
    ///
    /// # Errors
    ///
    /// Propagates I/O errors from `writer`.
    pub fn write_steps(&self, writer: &mut dyn Write) -> std::io::Result<()> {
        let streams = self.model.counts().0;
        let ranks = self.model.ranks_len();
        let ranges_len = self.model.ranges_len();
        let units = self.model.units_len();
        let entries_len = self.model.entries_len();

        let mut direct = String::with_capacity(ranges_len);
        let mut read_only = String::with_capacity(ranges_len);
        let mut guard = String::with_capacity(ranges_len);
        for range in 0..ranges_len {
            direct.push(if self.model.is_direct(range) {
                '1'
            } else {
                '0'
            });
            read_only.push(if self.model.is_read_only(range) {
                '1'
            } else {
                '0'
            });
            guard.push(if self.model.is_guard(range) { '1' } else { '0' });
        }

        let entries = if entries_len == 0 {
            "-".to_owned()
        } else {
            (0..entries_len)
                .map(|entry| self.model.entry_stream(entry).unwrap_or(0).to_string())
                .collect::<Vec<_>>()
                .join(",")
        };

        writeln!(
            writer,
            "streams={streams} ranks={ranks} direct={direct} read_only={read_only} guard={guard} \
             units={units} entries={entries}",
        )?;
        if let Some(steps) = self.steps.as_deref() {
            for (input, refused) in steps {
                let mark = if *refused { " refused" } else { "" };
                writeln!(writer, "{}{mark}", format_step(input))?;
            }
        }
        Ok(())
    }

    fn record_refusal(&mut self, refusal: DeviceRuleError, format_input: impl FnOnce() -> String) {
        if self.refusals.kept().len() < KEPT {
            self.refusals
                .record(refusal.op, format!("{:?}", refusal.rule), format_input());
        } else {
            self.refusals.record_overflow();
        }
    }

    fn take(
        &mut self,
        ranges: &RangeRegistry,
        op: &'static str,
        input: DeviceInput,
    ) -> std::result::Result<(), DeviceRuleError> {
        self.counters.inputs += 1;
        self.model.take(input);
        let mut refused = None;
        while let Some(DeviceOutput::Refused { rule }) = self.model.next() {
            refused = Some(rule);
        }
        if let Some(steps) = self.steps.as_mut() {
            steps.push((input, refused.is_some()));
        }
        if let Some(rule) = refused {
            let refusal = DeviceRuleError { op, rule };
            let formatted =
                (self.refusals.kept().len() < KEPT).then(|| self.describe(ranges, op, &input));
            self.record_refusal(refusal, || formatted.unwrap_or_default());
            return Err(refusal);
        }
        Ok(())
    }

    /// Routes a dynamic registration or point-compaction input through [`Machine::take`],
    /// draining any refusal without recording it as a `Device.tla` trace step.
    fn take_admin(&mut self, input: DeviceInput) -> Option<Rule> {
        self.model.take(input);
        let mut refused = None;
        while let Some(DeviceOutput::Refused { rule }) = self.model.next() {
            refused = Some(rule);
        }
        refused
    }

    /// What a refusal does to the operation it refused: the refusal itself for an enforcing
    /// ledger, nothing for a reporting one, which counted and kept it already.
    ///
    /// # Errors
    ///
    /// The refusal of `result`, in [`Mode::Enforce`].
    pub fn verdict(
        &self,
        result: std::result::Result<(), DeviceRuleError>,
    ) -> std::result::Result<(), DeviceRuleError> {
        match self.mode {
            Mode::Enforce => result,
            Mode::Report => Ok(()),
        }
    }

    /// Takes and clears any refusal previously recorded at an infallible (e.g. `Drop`) site.
    pub fn take_pending_refusal(&mut self) -> Option<DeviceRuleError> {
        self.pending.take()
    }

    fn range_access(&self, range_id: usize) -> RegionAccess {
        if self.model.is_guard(range_id) {
            RegionAccess::Guard
        } else if self.model.is_read_only(range_id) {
            RegionAccess::ReadOnly
        } else {
            RegionAccess::ReadWrite
        }
    }

    fn resolve_access(
        &self,
        ranges: &RangeRegistry,
        address: u64,
        hint: Option<RegionAccess>,
    ) -> RegionAccess {
        if let Some(access) = hint {
            return access;
        }
        if self.use_permission_map
            && let Some((_, _, access)) = crate::regions::lookup(address)
        {
            return access;
        }
        ranges
            .span_containing(address)
            .map_or(RegionAccess::ReadWrite, |(_, _, access)| access)
    }

    fn alloc_direct_range(
        &mut self,
        ranges: &mut RangeRegistry,
        address: u64,
        access: RegionAccess,
    ) -> std::result::Result<usize, DeviceRuleError> {
        let id = self.model.ranges_len();
        let input = match access {
            RegionAccess::ReadWrite => DeviceInput::AddRange { direct: true },
            RegionAccess::ReadOnly => DeviceInput::AddReadOnlyRange { direct: true },
            RegionAccess::Guard => DeviceInput::AddGuardRange,
        };
        if let Some(rule) = self.take_admin(input) {
            let refusal = DeviceRuleError { op: "range", rule };
            self.record_refusal(refusal, || {
                format!("range range={}", Range::Address(address))
            });
            return Err(refusal);
        }
        ranges.insert_direct(address, id);
        Ok(id)
    }

    fn ensure_stream(&mut self, handle: usize) -> std::result::Result<usize, DeviceRuleError> {
        if let Some(id) = self.streams.get_stream(handle) {
            return Ok(id);
        }
        let id = self.model.streams_len();
        if let Some(rule) = self.take_admin(DeviceInput::AddStream) {
            let refusal = DeviceRuleError { op: "stream", rule };
            self.record_refusal(refusal, || format!("stream s={handle:#x}"));
            return Err(refusal);
        }
        self.streams.insert_stream(handle, id);
        Ok(id)
    }

    fn ensure_rank(&mut self, rank: Rank) -> std::result::Result<usize, DeviceRuleError> {
        if let Some(id) = self.ranks.get(&rank) {
            return Ok(id);
        }
        let id = self.model.ranks_len();
        if let Some(rule) = self.take_admin(DeviceInput::AddRank) {
            let refusal = DeviceRuleError { op: "rank", rule };
            self.record_refusal(refusal, || format!("rank rank={rank}"));
            return Err(refusal);
        }
        self.ranks.insert(rank, id);
        Ok(id)
    }

    fn ensure_direct_range(
        &mut self,
        ranges: &mut RangeRegistry,
        address: u64,
        hint: Option<RegionAccess>,
    ) -> std::result::Result<usize, DeviceRuleError> {
        let desired = self.resolve_access(ranges, address, hint);
        if let Some(id) = ranges.get_direct(address) {
            if self.range_access(id) == desired {
                return Ok(id);
            }
            if ranges.flags(id) & FLAG_FOLLOWED == 0 && !self.model.is_guard(id) {
                // Previously unmapped at a different permission (for example a freed read-only
                // VA reused as read-write): allocate a fresh model range with `desired` access.
                ranges.remove_direct(address);
            } else {
                // Still live (mapped or active guard): keep the live model range so the model
                // enforces `Rule::Guard`, `Rule::Address`, or `Rule::ReadOnly`.
                return Ok(id);
            }
        }
        self.alloc_direct_range(ranges, address, desired)
    }

    fn ensure_range(
        &mut self,
        ranges: &mut RangeRegistry,
        range: Range,
    ) -> std::result::Result<usize, DeviceRuleError> {
        match range {
            Range::Address(address) => self.ensure_direct_range(ranges, address, None),
            Range::Page {
                base,
                arena,
                offset,
            } => {
                if let Some(id) = ranges.get_page(base, arena, offset) {
                    return Ok(id);
                }
                // Logical KV/state pages stay writable regardless of the surrounding arena VA's
                // kernel-alias protection.
                let id = self.model.ranges_len();
                if let Some(rule) = self.take_admin(DeviceInput::AddRange { direct: false }) {
                    let refusal = DeviceRuleError { op: "range", rule };
                    self.record_refusal(refusal, || format!("range range={range}"));
                    return Err(refusal);
                }
                ranges.insert_page(base, arena, offset, id);
                Ok(id)
            }
        }
    }

    fn ensure_unit(&mut self, unit_address: u64) -> std::result::Result<usize, DeviceRuleError> {
        if let Some(id) = self.tables.get_unit(unit_address) {
            return Ok(id);
        }
        let id = self.model.units_len();
        if let Some(rule) = self.take_admin(DeviceInput::AddUnit) {
            let refusal = DeviceRuleError { op: "unit", rule };
            self.record_refusal(refusal, || {
                format!("unit unit={}", Range::Address(unit_address))
            });
            return Err(refusal);
        }
        self.tables.insert_unit(unit_address, id);
        Ok(id)
    }

    fn ensure_entry(
        &mut self,
        stream_handle: usize,
        arena: u64,
        entry: (u8, u32, u32),
    ) -> std::result::Result<usize, DeviceRuleError> {
        let stream = self.ensure_stream(stream_handle)?;
        if let Some(id) = self.tables.get_entry(stream_handle, arena, entry) {
            return Ok(id);
        }
        let (class, slot, position) = entry;
        let id = self.model.entries_len();
        if let Some(rule) = self.take_admin(DeviceInput::AddEntry { stream }) {
            let refusal = DeviceRuleError { op: "entry", rule };
            self.record_refusal(refusal, || {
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

    fn follow(
        &mut self,
        ranges: &mut RangeRegistry,
        range: usize,
    ) -> std::result::Result<(), DeviceRuleError> {
        if ranges.flags(range) & FLAG_FOLLOWED == 0 {
            self.counters.untracked_maps += 1;
            self.take(ranges, "map", DeviceInput::Map { range })?;
            ranges.add_flags(range, FLAG_FOLLOWED | FLAG_IMPLICIT_FOLLOWED);
        }
        Ok(())
    }

    /// Migrates an already-registered direct range at `address` from `old_id` to a new model
    /// range carrying `new_access` while preserving all live traced leases across the change.
    ///
    /// When `old_id` is mapped, executes `Remap(old_id)` first so `Rule::Owner` and
    /// `Rule::Unended` are enforced before returning leases, releasing and unmapping `old_id`,
    /// mapping `new_id`, and re-granting each live lease on `new_id`. Every step emitted is a
    /// legal `Device.tla` transition.
    fn migrate_range_access(
        &mut self,
        ranges: &mut RangeRegistry,
        address: u64,
        old_id: usize,
        new_access: RegionAccess,
    ) -> std::result::Result<usize, DeviceRuleError> {
        if ranges.flags(old_id) & FLAG_FOLLOWED == 0 {
            return self.alloc_direct_range(ranges, address, new_access);
        }

        // Enforce `Rule::Owner` and `Rule::Unended` on `old_id` before changing any state.
        self.take(ranges, "remap", DeviceInput::Remap { range: old_id })?;

        let mut live_leases: Vec<(u64, usize)> = self
            .leases
            .iter()
            .filter_map(|(&traced, &(model_lease, rid))| {
                (rid == old_id).then_some((traced, model_lease))
            })
            .collect();
        live_leases.sort_unstable_by_key(|&(traced, _)| traced);

        for &(_, model_lease) in &live_leases {
            self.take(ranges, "return", DeviceInput::Return { lease: model_lease })?;
        }
        self.take(ranges, "release", DeviceInput::Release { range: old_id })?;
        self.take(ranges, "unmap", DeviceInput::Unmap { range: old_id })?;
        let old_flags = ranges.flags(old_id);
        ranges.clear_flags(old_id, FLAG_FOLLOWED | FLAG_IMPLICIT_FOLLOWED);

        let new_id = self.alloc_direct_range(ranges, address, new_access)?;
        self.take(ranges, "map", DeviceInput::Map { range: new_id })?;
        // `new_id` starts unwritten in `DeviceModel`; leave `FLAG_WRITTEN` clear so a read after
        // transitioning back to `ReadWrite` synthesizes an untracked fill cleanly.
        ranges.set_flags(new_id, FLAG_FOLLOWED | (old_flags & FLAG_IMPLICIT_FOLLOWED));

        for &(traced, _) in &live_leases {
            let new_model_lease = self.model.counts().3;
            self.take(ranges, "grant", DeviceInput::Grant { range: new_id })?;
            self.leases.insert(traced, (new_model_lease, new_id));
        }
        Ok(new_id)
    }

    fn pass_one(
        &mut self,
        ranges: &RangeRegistry,
        stream: usize,
    ) -> std::result::Result<bool, DeviceRuleError> {
        if self.model.is_lost(stream) {
            return Ok(false);
        }
        while let Some(blocker) = self.model.next_wait_blocker(stream) {
            if !self.pass_one(ranges, blocker)? {
                return Ok(false);
            }
        }
        self.counters.passes += 1;
        self.take(ranges, "pass", DeviceInput::Pass { stream })?;
        Ok(true)
    }

    fn pass_to(
        &mut self,
        ranges: &RangeRegistry,
        point: usize,
    ) -> std::result::Result<bool, DeviceRuleError> {
        loop {
            let Some((stream, passed)) = self.model.point(point) else {
                return Ok(false);
            };
            if passed {
                return Ok(true);
            }
            if !self.pass_one(ranges, stream)? {
                return Ok(false);
            }
        }
    }

    fn fill_untracked(
        &mut self,
        ranges: &mut RangeRegistry,
        on_stream: usize,
        range: usize,
        lease: Option<usize>,
    ) -> std::result::Result<(), DeviceRuleError> {
        if ranges.flags(range) & FLAG_WRITTEN != 0 {
            return Ok(());
        }
        self.counters.untracked_fills += 1;
        if ranges.flags(range) & FLAG_UNOBSERVED_WRITE != 0 {
            // An unobserved partial write (such as a forward `step` on its runner region) already
            // exists on `range`: issue the synthetic fill on the reader's own stream so same-stream
            // readback succeeds while a cross-stream read without a wait still triggers Rule::Order.
            self.take(
                ranges,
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
            ranges.add_flags(range, FLAG_WRITTEN);
            return Ok(());
        }
        self.take(
            ranges,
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
        ranges.add_flags(range, FLAG_WRITTEN);
        let point = self.model.counts().1;
        self.take(
            ranges,
            "untracked-record",
            DeviceInput::Record {
                stream: UNTRACKED_STREAM,
            },
        )?;
        self.pass_to(ranges, point)?;
        self.take(ranges, "untracked-observe", DeviceInput::Observe { point })?;
        let _ = self.take_admin(DeviceInput::ForgetPoint { point });
        Ok(())
    }

    /// Passes table writes sitting at the head of streams whose host entries already cleared
    /// `unit`, before a `Grow` of `unit` (`Grow` requires neither `tbl` nor `dtbl` to name it).
    fn pass_cleared_tables(
        &mut self,
        ranges: &RangeRegistry,
        unit: usize,
    ) -> std::result::Result<(), DeviceRuleError> {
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
                    self.take(ranges, "pass", DeviceInput::Pass { stream })?;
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
    /// range fill/write flags, synthesizes untracked fills for writable pre-existing contents,
    /// and feeds `DeviceInput::Issue` to `DeviceModel`.
    fn apply_issue(
        &mut self,
        ranges: &mut RangeRegistry,
        stream: usize,
        rank_batch: Option<(usize, u64)>,
        range_id: usize,
        op: IssueOp,
        tables: bool,
    ) -> std::result::Result<(), DeviceRuleError> {
        let (rank, batch) = match rank_batch {
            Some((r, b)) => (Some(r), b),
            None => (None, 0),
        };
        let lease = (op.lease != 0).then(|| {
            self.leases
                .get(&op.lease)
                .map_or(usize::MAX, |&(model_lease, _)| model_lease)
        });
        // Read-only and guard ranges never accept synthetic writes: reads of read-only ranges are
        // allowed directly by `DeviceModel` without a prior write, while any access to a guard
        // range or write to a read-only range flows directly to `DeviceModel` to produce the
        // exact `Rule::Guard` / `Rule::ReadOnly` refusal on `"issue"`.
        if !self.model.is_read_only(range_id) && !self.model.is_guard(range_id) {
            if op.fill {
                let flags = (ranges.flags(range_id) | FLAG_WRITTEN) & !FLAG_UNOBSERVED_WRITE;
                ranges.set_flags(range_id, flags);
            } else if op.write {
                ranges.add_flags(range_id, FLAG_UNOBSERVED_WRITE);
            } else if ranges.flags(range_id) & FLAG_WRITTEN == 0 {
                self.fill_untracked(ranges, stream, range_id, lease)?;
            }
        }
        self.counters.uses += 1;
        self.counters.moves += u64::from(op.moved);
        self.take(
            ranges,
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
        ranges: &mut RangeRegistry,
        stream: usize,
        rank: Option<(Rank, u64)>,
        op: IssueOp,
        tables: bool,
    ) -> std::result::Result<(), DeviceRuleError> {
        let stream = self.ensure_stream(stream)?;
        let range_id = self.ensure_range(ranges, op.range)?;
        let rank_batch = match rank {
            Some((r, b)) => Some((self.ensure_rank(r)?, b)),
            None => None,
        };
        self.apply_issue(ranges, stream, rank_batch, range_id, op, tables)
    }

    /// Issues a batch of non-table uses on `stream` for `(rank, batch)`, resolving `stream` and
    /// `rank` once instead of per item, and amortizing per-arena page table lookups across
    /// consecutive page ops in the same `(base, arena)`.
    pub fn issue_batch(
        &mut self,
        ranges: &mut RangeRegistry,
        stream: usize,
        rank: Option<(Rank, u64)>,
        ops: &[IssueOp],
    ) -> std::result::Result<(), DeviceRuleError> {
        if ops.is_empty() {
            return Ok(());
        }
        let stream = self.ensure_stream(stream)?;
        let rank_batch = match rank {
            Some((r, b)) => Some((self.ensure_rank(r)?, b)),
            None => None,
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
                let mut table = ranges.take_page_table(base, arena);
                let result = (|| -> std::result::Result<(), DeviceRuleError> {
                    for &op in &ops[idx..end] {
                        let Range::Page { offset, .. } = op.range else {
                            unreachable!();
                        };
                        let range_id = if let Some(&id) = table.get(&offset) {
                            id
                        } else {
                            let id = self.model.ranges_len();
                            if let Some(rule) =
                                self.take_admin(DeviceInput::AddRange { direct: false })
                            {
                                let refusal = DeviceRuleError { op: "range", rule };
                                self.record_refusal(refusal, || {
                                    format!("range range={}", op.range)
                                });
                                return Err(refusal);
                            }
                            table.insert(offset, id);
                            ranges.push_range_slot(op.range);
                            id
                        };
                        self.apply_issue(ranges, stream, rank_batch, range_id, op, false)?;
                    }
                    Ok(())
                })();
                ranges.restore_page_table(base, arena, table);
                result?;
                idx = end;
                continue;
            }
            let op = ops[idx];
            let range_id = self.ensure_range(ranges, op.range)?;
            self.apply_issue(ranges, stream, rank_batch, range_id, op, false)?;
            idx += 1;
        }
        Ok(())
    }

    /// Records traced point `point` on `stream`.
    pub fn record(
        &mut self,
        ranges: &RangeRegistry,
        stream: usize,
        point: u64,
    ) -> std::result::Result<(), DeviceRuleError> {
        let stream = self.ensure_stream(stream)?;
        let model_point = self.model.counts().1;
        self.take(ranges, "record", DeviceInput::Record { stream })?;
        if let Some(previous) = self.streams.record(point, model_point, stream) {
            let _ = self.take_admin(DeviceInput::ForgetPoint { point: previous });
        }
        Ok(())
    }

    /// Orders `stream` behind traced `point`.
    pub fn wait(
        &mut self,
        ranges: &RangeRegistry,
        stream: usize,
        point: u64,
    ) -> std::result::Result<(), DeviceRuleError> {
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
            ranges,
            "wait",
            DeviceInput::Wait {
                stream,
                point: model_point,
            },
        )
    }

    /// Observes that the device passed traced `point`, advancing stream items up to it and
    /// sweeping any retired overwritten points on the same stream that this observation covers.
    pub fn observe(
        &mut self,
        ranges: &RangeRegistry,
        point: u64,
    ) -> std::result::Result<(), DeviceRuleError> {
        let Some((model_point, stream)) = self.streams.get_point(point) else {
            self.counters.unknown_points += 1;
            return Ok(());
        };
        self.counters.observations += 1;
        self.pass_to(ranges, model_point)?;
        self.take(
            ranges,
            "observe",
            DeviceInput::Observe { point: model_point },
        )?;
        self.streams
            .mark_observed_and_sweep(point, model_point, stream, |old_mp| {
                forget_model_point(&mut self.model, old_mp);
            });
        Ok(())
    }

    /// Unconditionally forgets traced `point` once no handle can ever wait on or observe it again
    /// (for example on `Event::drop`, or right after `Stream::synchronize`'s observation).
    pub fn forget_point(&mut self, point: u64) {
        if let Some(model_point) = self.streams.forget(point) {
            let _ = self.take_admin(DeviceInput::ForgetPoint { point: model_point });
        }
    }

    /// Retires traced `point` when a reused `Event` overwrites it with a newer record.
    ///
    /// If `point` was already observed, it is forgotten immediately; otherwise it stays in
    /// `points` until observed or until a later observation on the same stream passes it, avoiding
    /// any race with a concurrent `synchronize`/`query` that read `point` before the overwrite.
    pub fn retire_point(&mut self, point: u64) {
        if let Some(model_point) = self.streams.retire(point) {
            let _ = self.take_admin(DeviceInput::ForgetPoint { point: model_point });
        }
    }

    /// Reports that `rank` ended every batch up to `batch`.
    pub fn report(
        &mut self,
        ranges: &RangeRegistry,
        rank: Rank,
        batch: u64,
    ) -> std::result::Result<(), DeviceRuleError> {
        let rank = self.ensure_rank(rank)?;
        self.counters.reports += 1;
        self.take(ranges, "report", DeviceInput::Report { rank, batch })
    }

    /// Grants traced lease `lease` of directly addressed `range`.
    pub fn grant(
        &mut self,
        ranges: &mut RangeRegistry,
        lease: u64,
        range: Range,
    ) -> std::result::Result<(), DeviceRuleError> {
        let range_id = self.ensure_range(ranges, range)?;
        if let Range::Address(address) = range {
            ranges.clear_unmapped(address);
        }
        self.follow(ranges, range_id)?;
        let model_lease = self.model.counts().3;
        self.counters.leases += 1;
        self.take(ranges, "grant", DeviceInput::Grant { range: range_id })?;
        self.leases.insert(lease, (model_lease, range_id));
        Ok(())
    }

    /// Returns traced lease `lease`, removing it from live lease state when accepted.
    pub fn return_lease(
        &mut self,
        ranges: &RangeRegistry,
        lease: u64,
    ) -> std::result::Result<(), DeviceRuleError> {
        let model_lease = self
            .leases
            .get(&lease)
            .map_or(usize::MAX, |&(model_lease, _)| model_lease);
        self.take(ranges, "return", DeviceInput::Return { lease: model_lease })?;
        self.leases.remove(&lease);
        Ok(())
    }

    /// Declares an unmapped guard VA region `[start, start + bytes)` so any subsequent `map`,
    /// `grant`, or `issue` addressing `[start, start + bytes)` is refused with [`Rule::Guard`].
    pub fn declare_guard(
        &mut self,
        ranges: &mut RangeRegistry,
        start: u64,
        bytes: u64,
    ) -> std::result::Result<(), DeviceRuleError> {
        ranges.clear_unmapped(start);
        let end = start.saturating_add(bytes);
        if bytes > 0 {
            let stale: Vec<(u64, usize)> = ranges
                .direct_addresses_in(start, end)
                .into_iter()
                .filter(|&(_, id)| {
                    !self.model.is_guard(id) && ranges.flags(id) & FLAG_FOLLOWED == 0
                })
                .collect();
            for (addr, _) in stale {
                ranges.remove_direct(addr);
            }
            ranges.insert_span(start, bytes, RegionAccess::Guard);
        }
        if let Some(old_id) = ranges.get_direct(start)
            && !self.model.is_guard(old_id)
            && ranges.flags(old_id) & FLAG_IMPLICIT_FOLLOWED != 0
        {
            ranges.clear_flags(old_id, FLAG_IMPLICIT_FOLLOWED);
            self.take(ranges, "release", DeviceInput::Release { range: old_id })?;
            self.take(ranges, "unmap", DeviceInput::Unmap { range: old_id })?;
            ranges.clear_flags(old_id, FLAG_FOLLOWED);
            ranges.remove_direct(start);
        }
        let _ = self.ensure_direct_range(ranges, start, Some(RegionAccess::Guard))?;
        Ok(())
    }

    /// Maps directly addressed `range` for a new holder, resolving its access permission from the
    /// live permission map or recorded region spans.
    pub fn map(
        &mut self,
        ranges: &mut RangeRegistry,
        range: Range,
    ) -> std::result::Result<(), DeviceRuleError> {
        let Range::Address(address) = range else {
            return Ok(());
        };
        let access = self.resolve_access(ranges, address, None);
        self.map_with(ranges, range, 0, access)
    }

    /// Maps directly addressed `range` covering `bytes` with `access` for a new holder, unmapping
    /// a retiring block first if a pool reused it and issuing `Grow` when a previously given-back
    /// arena unit is mapped again.
    pub fn map_with(
        &mut self,
        ranges: &mut RangeRegistry,
        range: Range,
        bytes: u64,
        access: RegionAccess,
    ) -> std::result::Result<(), DeviceRuleError> {
        let Range::Address(address) = range else {
            return Ok(());
        };
        if ranges.mapping_state(address) == Some(MapState::Retiring) {
            self.unmap(ranges, range, false)?;
        }
        ranges.clear_unmapped(address);
        if let Some(unit) = self.tables.get_unit(address) {
            let first_seen = self.tables.mark_unit_seen(unit);
            if !(first_seen && self.model.unit_held(unit)) {
                self.pass_cleared_tables(ranges, unit)?;
                self.take(ranges, "grow", DeviceInput::Grow { unit })?;
            }
        }
        // Keep `Guard` if an active guard region already covers `address` so `DeviceModel::map`
        // refuses with `Rule::Guard` rather than overwriting the guard span.
        let effective_access = if self.resolve_access(ranges, address, None) == RegionAccess::Guard
        {
            RegionAccess::Guard
        } else {
            access
        };
        let range_id = self.ensure_direct_range(ranges, address, Some(effective_access))?;
        if ranges.flags(range_id) & FLAG_IMPLICIT_FOLLOWED != 0 {
            ranges.clear_flags(range_id, FLAG_IMPLICIT_FOLLOWED);
            self.take(ranges, "release", DeviceInput::Release { range: range_id })?;
            ranges.set_mapping(address, MapState::Retiring);
            self.take(ranges, "unmap", DeviceInput::Unmap { range: range_id })?;
            ranges.clear_flags(range_id, FLAG_FOLLOWED);
        }
        let range_id = self.ensure_direct_range(ranges, address, Some(effective_access))?;
        self.take(ranges, "map", DeviceInput::Map { range: range_id })?;
        ranges.set_mapping(address, MapState::Owned);
        if bytes > 0 {
            ranges.insert_span(address, bytes, effective_access);
        }
        // Direct ranges may be populated by uninstrumented CUDA kernels, CPU writes into
        // page-locked buffers, or imported cross-epoch storage; do not prohibit their first read
        // via `fill_untracked`, while `place` on pages still enforces strict `NoUninitRead`.
        let flags =
            (ranges.flags(range_id) | FLAG_FOLLOWED) & !(FLAG_WRITTEN | FLAG_UNOBSERVED_WRITE);
        ranges.set_flags(range_id, flags);
        Ok(())
    }

    /// Gives up directly addressed `range` (stays mapped until `unmap`).
    pub fn release(
        &mut self,
        ranges: &mut RangeRegistry,
        range: Range,
    ) -> std::result::Result<(), DeviceRuleError> {
        let Range::Address(address) = range else {
            return Ok(());
        };
        if ranges.mapping_state(address) == Some(MapState::Retiring) || ranges.is_unmapped(address) {
            return Ok(());
        }
        let range_id = self.ensure_range(ranges, range)?;
        self.follow(ranges, range_id)?;
        self.take(ranges, "release", DeviceInput::Release { range: range_id })?;
        ranges.set_mapping(address, MapState::Retiring);
        Ok(())
    }

    /// Replaces the backing of directly addressed `range` in place, at unchanged addresses: refused
    /// with `Rule::Unended` while a use of the range is not observed ended, and with
    /// `Rule::Owner` unless its owner holds it mapped.
    pub fn remap(
        &mut self,
        ranges: &mut RangeRegistry,
        range: Range,
    ) -> std::result::Result<(), DeviceRuleError> {
        let Range::Address(address) = range else {
            return Ok(());
        };
        let access = ranges
            .get_direct(address)
            .map(|id| self.range_access(id))
            .unwrap_or_else(|| self.resolve_access(ranges, address, None));
        self.remap_with(ranges, range, 0, access)
    }

    /// Replaces the backing and/or access permission of directly addressed `range` (and any
    /// registered sub-slices inside `[address, address + bytes)`) in place while preserving live
    /// leases.
    pub fn remap_with(
        &mut self,
        ranges: &mut RangeRegistry,
        range: Range,
        bytes: u64,
        access: RegionAccess,
    ) -> std::result::Result<(), DeviceRuleError> {
        let Range::Address(address) = range else {
            return Ok(());
        };
        if access == RegionAccess::Guard {
            let refusal = DeviceRuleError {
                op: "remap",
                rule: Rule::Guard,
            };
            self.record_refusal(refusal, || format!("remap range={range}"));
            return Err(refusal);
        }
        let range_id = self.ensure_range(ranges, range)?;
        self.follow(ranges, range_id)?;
        if self.range_access(range_id) != access {
            let _ = self.migrate_range_access(ranges, address, range_id, access)?;
        } else {
            self.take(ranges, "remap", DeviceInput::Remap { range: range_id })?;
        }
        if bytes > 0 {
            ranges.insert_span(address, bytes, access);
            let mut subs = ranges.direct_addresses_in(address, address.saturating_add(bytes));
            subs.sort_unstable_by_key(|&(addr, _)| addr);
            for (sub_addr, sub_id) in subs {
                if sub_addr == address {
                    continue;
                }
                if self.range_access(sub_id) != access {
                    let _ = self.migrate_range_access(ranges, sub_addr, sub_id, access)?;
                }
            }
        }
        Ok(())
    }

    /// Updates the recorded span `[start, start + bytes)` to `access` after `AddressSpace`
    /// authorized an in-place rebind, migrating only already-registered direct addresses inside
    /// that span so untouched reservations emit zero model inputs.
    pub(crate) fn on_region_rebind(
        &mut self,
        ranges: &mut RangeRegistry,
        start: u64,
        bytes: u64,
        access: RegionAccess,
    ) -> std::result::Result<(), DeviceRuleError> {
        if bytes == 0 || access == RegionAccess::Guard {
            return Ok(());
        }
        ranges.insert_span(start, bytes, access);
        let mut entries = ranges.direct_addresses_in(start, start.saturating_add(bytes));
        entries.sort_unstable_by_key(|&(addr, _)| addr);
        for (addr, id) in entries {
            if self.range_access(id) != access {
                let _ = self.migrate_range_access(ranges, addr, id, access)?;
            }
        }
        Ok(())
    }

    /// Cleans up a region span `[start, start + bytes)` after `AddressSpace` granted its unmap.
    ///
    /// Guard ranges and implicitly-followed sub-slices with no live leases are retired so future
    /// VA reuse starts clean; explicitly-mapped ranges are left for the immediately following
    /// `trace::release` / `trace::unmap` calls.
    pub(crate) fn on_region_unmap(
        &mut self,
        ranges: &mut RangeRegistry,
        start: u64,
        bytes: u64,
        access: RegionAccess,
    ) -> std::result::Result<(), DeviceRuleError> {
        ranges.remove_span(start);
        if bytes == 0 {
            return Ok(());
        }
        let mut entries = ranges.direct_addresses_in(start, start.saturating_add(bytes));
        entries.sort_unstable_by_key(|&(addr, _)| addr);
        for (addr, id) in entries {
            if self.model.is_guard(id) || access == RegionAccess::Guard {
                ranges.remove_direct(addr);
                continue;
            }
            let flags = ranges.flags(id);
            if flags & FLAG_FOLLOWED == 0 {
                ranges.remove_direct(addr);
            } else if flags & FLAG_IMPLICIT_FOLLOWED != 0 {
                let has_lease = self.leases.values().any(|&(_, rid)| rid == id);
                if !has_lease {
                    if ranges.mapping_state(addr) != Some(MapState::Retiring) {
                        self.take(ranges, "release", DeviceInput::Release { range: id })?;
                        ranges.set_mapping(addr, MapState::Retiring);
                    }
                    self.take(ranges, "unmap", DeviceInput::Unmap { range: id })?;
                    ranges.clear_mapping(addr);
                    ranges.clear_flags(id, FLAG_FOLLOWED | FLAG_IMPLICIT_FOLLOWED);
                    ranges.remove_direct(addr);
                }
            }
        }
        Ok(())
    }

    /// Unmaps directly addressed `range`. When `dropped` is true (owner teardown), entries still
    /// naming an arena unit at `range` are cleared before `GiveBack`, so in-flight steps still
    /// enforce `Rule::Stamp` while teardown does not spuriously trip `Rule::Table`.
    pub fn unmap(
        &mut self,
        ranges: &mut RangeRegistry,
        range: Range,
        dropped: bool,
    ) -> std::result::Result<(), DeviceRuleError> {
        let Range::Address(address) = range else {
            return Ok(());
        };
        if ranges.is_unmapped(address) {
            return Ok(());
        }
        // Teardown of a declared guard region (emitted when a guard `Region` drops): guards stay
        // `Mapping::Free` in `DeviceModel`, so clear the guard span and its registered addresses
        // without issuing an illegal `DeviceInput::Unmap` on a free range.
        if let Some((end, RegionAccess::Guard)) = ranges.span_starting_at(address) {
            ranges.remove_span(address);
            for (addr, id) in ranges.direct_addresses_in(address, end) {
                if self.model.is_guard(id) {
                    ranges.remove_direct(addr);
                }
            }
            ranges.mark_unmapped(address);
            return Ok(());
        }
        if let Some(unit) = self.tables.get_unit(address) {
            let _ = self.tables.mark_unit_seen(unit);
            if dropped && self.model.unit_tbl_refs(unit) != 0 {
                for entry in self.tables.unit_entries_snapshot(unit) {
                    if self.model.tbl_unit(entry) == Some(unit) {
                        self.take(ranges, "entry", DeviceInput::SetEntry { entry, unit: None })?;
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
            self.take(ranges, "giveback", DeviceInput::GiveBack { unit })?;
        }
        // Retire any implicitly-followed sub-slices inside this region span first so an active
        // sub-slice lease is caught by `Rule::Leased` and clean sub-slices are freed for reuse.
        if let Some((end, _)) = ranges.span_starting_at(address) {
            let mut subs = ranges.direct_addresses_in(address, end);
            subs.sort_unstable_by_key(|&(addr, _)| addr);
            for (sub_addr, sub_id) in subs {
                if sub_addr == address {
                    continue;
                }
                if ranges.flags(sub_id) & FLAG_IMPLICIT_FOLLOWED != 0 {
                    if ranges.mapping_state(sub_addr) != Some(MapState::Retiring) {
                        self.take(ranges, "release", DeviceInput::Release { range: sub_id })?;
                        ranges.set_mapping(sub_addr, MapState::Retiring);
                    }
                    self.take(ranges, "unmap", DeviceInput::Unmap { range: sub_id })?;
                    ranges.clear_mapping(sub_addr);
                    ranges.clear_flags(sub_id, FLAG_FOLLOWED | FLAG_IMPLICIT_FOLLOWED);
                }
            }
        }
        let range_id = self.ensure_range(ranges, range)?;
        self.follow(ranges, range_id)?;
        self.counters.unmaps += 1;
        self.take(ranges, "unmap", DeviceInput::Unmap { range: range_id })?;
        ranges.remove_span(address);
        ranges.mark_unmapped(address);
        ranges.clear_flags(range_id, FLAG_FOLLOWED | FLAG_IMPLICIT_FOLLOWED);
        Ok(())
    }

    /// Places page `range` for a new holder: its contents are uninitialized until a filling write
    /// covers it.
    pub fn place(
        &mut self,
        ranges: &mut RangeRegistry,
        range: Range,
    ) -> std::result::Result<(), DeviceRuleError> {
        let range_id = self.ensure_range(ranges, range)?;
        ranges.add_flags(range_id, FLAG_WRITTEN);
        self.take(ranges, "place", DeviceInput::Place { range: range_id })
    }

    /// Writes device-table `entry` of `arena` on `stream` to name arena unit `unit` (`None` clears
    /// the entry).
    pub fn entry(
        &mut self,
        ranges: &RangeRegistry,
        stream: usize,
        arena: u64,
        entry: (u8, u32, u32),
        unit: Option<u64>,
    ) -> std::result::Result<(), DeviceRuleError> {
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
            ranges,
            "entry",
            DeviceInput::SetEntry {
                entry: entry_id,
                unit: unit_id,
            },
        )
    }

    /// Places a batch of pages for new holders.
    pub fn place_batch(
        &mut self,
        ranges: &mut RangeRegistry,
        pages: &[Range],
    ) -> std::result::Result<(), DeviceRuleError> {
        for &range in pages {
            self.place(ranges, range)?;
        }
        Ok(())
    }

    /// Writes a batch of device-table entries of `arena` on `stream`, resolving `stream` once,
    /// caching the last resolved arena unit across consecutive entries in the same unit, and
    /// indexing per `(class, slot)` position array directly.
    pub fn entry_batch(
        &mut self,
        ranges: &RangeRegistry,
        stream: usize,
        arena: u64,
        entries: &[EntryWrite],
    ) -> std::result::Result<(), DeviceRuleError> {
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
            let result = (|| -> std::result::Result<(), DeviceRuleError> {
                for &EntryWrite {
                    entry: (_, _, position),
                    unit,
                } in &entries[idx..end]
                {
                    let pos = position as usize;
                    let entry_id = if positions[pos] != UNSET_ENTRY {
                        positions[pos]
                    } else {
                        let id = self.model.entries_len();
                        if let Some(rule) =
                            self.take_admin(DeviceInput::AddEntry { stream: stream_id })
                        {
                            let refusal = DeviceRuleError { op: "entry", rule };
                            self.record_refusal(refusal, || {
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
                        ranges,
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
    pub fn note_infallible(&mut self, result: std::result::Result<(), DeviceRuleError>) {
        if let Err(refusal) = result
            && self.mode == Mode::Enforce
            && self.pending.is_none()
        {
            self.pending = Some(refusal);
        }
    }

    /// Whether the underlying [`DeviceModel`] has observed a sticky device-table fault.
    pub fn faulted(&self) -> bool {
        self.model.faulted()
    }

    /// What a refusal does to the operation it refused.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Total operations fed to [`DeviceModel`] since this ledger was created.
    pub fn inputs(&self) -> u64 {
        self.counters.inputs
    }

    /// Total operations refused since this ledger was created.
    pub fn refusals(&self) -> u64 {
        self.refusals.total()
    }

    /// The first [`KEPT`] refusals, with the operations they refused, in the order they came.
    pub fn kept(&self) -> &[Refused] {
        self.refusals.kept()
    }

    /// Current compacted live counts `(pending_items, live_points, live_uses, live_leases)`.
    pub fn live_counts(&self) -> (usize, usize, usize, usize) {
        self.model.live_counts()
    }

    /// One-line summary of the operations checked over `records` trace records.
    pub fn summary(&self, records: usize) -> String {
        format!(
            "{records} records, {} inputs ({} uses of which {} page-move copies, {} reports, {} \
             observations, {} leases, {} unmaps, {} passes added), {} untracked mappings, {} \
             untracked contents, {} unknown points, {} own-stream waits",
            self.counters.inputs,
            self.counters.uses,
            self.counters.moves,
            self.counters.reports,
            self.counters.observations,
            self.counters.leases,
            self.counters.unmaps,
            self.counters.passes,
            self.counters.untracked_maps,
            self.counters.untracked_fills,
            self.counters.unknown_points,
            self.counters.own_waits,
        )
    }
}

/// Formats one [`DeviceInput`] as a line of the `.steps` file read by
/// `tools/verification/device/scripts/trace.py`.
fn format_step(input: &DeviceInput) -> String {
    let optional = |value: Option<usize>| value.map_or("-".to_owned(), |value| value.to_string());
    match *input {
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
        } => format!(
            "issue {stream} {} {batch} {range} {} {} {} {} {}",
            optional(rank),
            u8::from(write),
            u8::from(fill),
            u8::from(moved),
            optional(lease),
            u8::from(tables)
        ),
        DeviceInput::Record { stream } => format!("record {stream}"),
        DeviceInput::Wait { stream, point } => format!("wait {stream} {point}"),
        DeviceInput::Pass { stream } => format!("pass {stream}"),
        DeviceInput::Lose { stream } => format!("lose {stream}"),
        DeviceInput::Observe { point } => format!("observe {point}"),
        DeviceInput::Report { rank, batch } => format!("report {rank} {batch}"),
        DeviceInput::Grant { range } => format!("grant {range}"),
        DeviceInput::Return { lease } => format!("return {lease}"),
        DeviceInput::Map { range } => format!("map {range}"),
        DeviceInput::Release { range } => format!("release {range}"),
        DeviceInput::Unmap { range } => format!("unmap {range}"),
        DeviceInput::Place { range } => format!("place {range}"),
        DeviceInput::Remap { range } => format!("remap {range}"),
        DeviceInput::SetEntry { entry, unit } => format!("entry {entry} {}", optional(unit)),
        DeviceInput::GiveBack { unit } => format!("giveback {unit}"),
        DeviceInput::Grow { unit } => format!("grow {unit}"),
        DeviceInput::ForgetPoint { point } => format!("forget {point}"),
        DeviceInput::AddRank => "addrank".to_owned(),
        DeviceInput::AddRange { direct } => format!("addrange {}", u8::from(direct)),
        DeviceInput::AddReadOnlyRange { direct } => format!("addrorange {}", u8::from(direct)),
        DeviceInput::AddGuardRange => "addguard".to_owned(),
        DeviceInput::AddUnit => "addunit".to_owned(),
        DeviceInput::AddEntry { stream } => format!("addentry {stream}"),
        DeviceInput::AddStream => "addstream".to_owned(),
    }
}

fn forget_model_point(model: &mut DeviceModel, point: usize) {
    model.take(DeviceInput::ForgetPoint { point });
    while model.next().is_some() {}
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
