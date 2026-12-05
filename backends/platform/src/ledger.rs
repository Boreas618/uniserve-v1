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

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};

use hlse_core::device::{DeviceInput, DeviceModel, DeviceOutput, Item};
use hlse_core::machine::Machine;

use crate::trace::{EntryWrite, IssueOp, Range, Rank};

pub use hlse_core::device::Rule;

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

/// Bit flags per model range index (`range_flags[range_id]`).
const FLAG_FOLLOWED: u8 = 1 << 0;
const FLAG_IMPLICIT_FOLLOWED: u8 = 1 << 1;
const FLAG_WRITTEN: u8 = 1 << 2;
const FLAG_UNOBSERVED_WRITE: u8 = 1 << 3;

/// Sentinel stored in `entries_by_slot` for positions not yet registered with `DeviceModel`.
const UNSET_ENTRY: usize = usize::MAX;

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Held {
    Owned,
    Retiring,
    Unmapped,
}

/// Live in-process state machine checking device operations against [`DeviceModel`].
pub struct DeviceLedger {
    model: DeviceModel,
    streams: FastMap<usize, usize>,
    ranks: FastMap<Rank, usize>,
    /// Directly addressed range (`Range::Address(addr)`) -> `model_range_id`.
    direct_ranges: FastMap<u64, usize>,
    /// Arena page ranges grouped by `(base, arena)` so batched reads hash only one `u64` offset.
    page_ranges: FastMap<(u64, u32), FastMap<u64, usize>>,
    units: FastMap<u64, usize>,
    /// Device-table entries grouped by `(stream_handle, arena, class, slot)` and indexed directly
    /// by `position` (`UNSET_ENTRY` when unregistered) so batched slot table writes do one map
    /// lookup per slot instead of one per block.
    entries_by_slot: FastMap<(usize, u64, u8, u32), Vec<usize>>,
    /// Model stream index owning each model table entry, for `pass_cleared_tables`.
    entry_streams: Vec<usize>,
    /// Live process point id -> `(model_point_id, model_stream_id)`.
    points: FastMap<u64, (usize, usize)>,
    /// Process point ids that have already been observed at least once and can be forgotten
    /// immediately if overwritten by a reused event.
    observed_points: FastSet<u64>,
    /// Overwritten-but-unobserved point ids per model stream, ordered by ascending `model_point`.
    /// Swept whenever a later observation on the same stream passes them.
    retiring_by_stream: Vec<VecDeque<(u64, usize)>>,
    /// Live process lease id -> `model_lease_id`.
    leases: FastMap<u64, usize>,
    /// Mapping lifecycle of directly addressed ranges seen through `map`/`release`/`unmap`.
    mapped: FastMap<u64, Held>,
    /// Per-model-range bit flags (`FLAG_FOLLOWED`, `FLAG_IMPLICIT_FOLLOWED`, `FLAG_WRITTEN`,
    /// `FLAG_UNOBSERVED_WRITE`).
    range_flags: Vec<u8>,
    /// Per-model-unit flag: whether the arena unit was already seen by an entry, map, or unmap
    /// (the startup `map` of an untouched held unit needs no `Grow`).
    units_seen: Vec<bool>,
    /// What a refusal does to the operation it refuses.
    mode: Mode,
    /// The refusals since creation.
    refused: usize,
    /// The first [`KEPT`] refusals with the operations they refused.
    kept: Vec<Refused>,
    /// First refusal recorded by an infallible (`Drop`) site not yet surfaced to a fallible call
    /// (enforcing ledgers only).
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
    /// Creates an empty enforcing ledger with stream 0 reserved for untracked-content fills.
    pub fn new() -> Self {
        Self::with_mode(Mode::Enforce)
    }

    /// Creates an empty ledger in `mode`, with stream 0 reserved for untracked-content fills.
    pub fn with_mode(mode: Mode) -> Self {
        let model = DeviceModel::new(1, 0, &Vec::new(), 0, &Vec::new());
        Self {
            model,
            streams: FastMap::default(),
            ranks: FastMap::default(),
            direct_ranges: FastMap::default(),
            page_ranges: FastMap::default(),
            units: FastMap::default(),
            entries_by_slot: FastMap::default(),
            entry_streams: Vec::new(),
            points: FastMap::default(),
            observed_points: FastSet::default(),
            retiring_by_stream: vec![VecDeque::new()],
            leases: FastMap::default(),
            mapped: FastMap::default(),
            range_flags: Vec::new(),
            units_seen: Vec::new(),
            mode,
            refused: 0,
            kept: Vec::new(),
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
            self.refuse(refusal, |ledger| ledger.describe(op, &input));
            return Err(refusal);
        }
        Ok(())
    }

    /// Counts `refusal` and, while fewer than [`KEPT`] are kept, keeps it with the operation
    /// `input` states. `input` runs only for a refusal that is kept, so a run past its first
    /// refusals formats nothing more.
    fn refuse(&mut self, refusal: Refusal, input: impl FnOnce(&Self) -> String) {
        self.refused += 1;
        if self.kept.len() < KEPT {
            let input = input(self);
            self.kept.push(Refused { refusal, input });
        }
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
        match self.mode {
            Mode::Enforce => result,
            Mode::Report => Ok(()),
        }
    }

    fn record_infallible_refusal(&mut self, refusal: Refusal) {
        // A reporting ledger fails no later operation for an earlier refusal.
        if self.mode == Mode::Enforce && self.pending_refusal.is_none() {
            self.pending_refusal = Some(refusal);
        }
    }

    /// The refused operation `input` named `op`, in the memory trace's terms and the process's
    /// names: every model number is mapped back to the stream handle, rank, range, point, lease,
    /// unit or table entry it interns. A number the ledger no longer maps (a forgotten point) is
    /// stated as the model's.
    fn describe(&self, op: &str, input: &DeviceInput) -> String {
        let stream = |id: usize| -> String {
            if id == UNTRACKED_STREAM {
                return "untracked".to_owned();
            }
            self.streams
                .iter()
                .find(|&(_, &model)| model == id)
                .map_or_else(|| format!("#{id}"), |(handle, _)| format!("{handle:#x}"))
        };
        let range = |id: usize| -> String {
            let direct = self
                .direct_ranges
                .iter()
                .find(|&(_, &model)| model == id)
                .map(|(&address, _)| Range::Address(address));
            let page = || {
                self.page_ranges.iter().find_map(|(&(base, arena), table)| {
                    table
                        .iter()
                        .find(|&(_, &model)| model == id)
                        .map(|(&offset, _)| Range::Page {
                            base,
                            arena,
                            offset,
                        })
                })
            };
            direct
                .or_else(page)
                .map_or_else(|| format!("#{id}"), |range| range.to_string())
        };
        let rank = |id: usize| -> String {
            self.ranks
                .iter()
                .find(|&(_, &model)| model == id)
                .map_or_else(|| format!("#{id}"), |(rank, _)| rank.to_string())
        };
        let point = |id: usize| -> String {
            self.points
                .iter()
                .find(|&(_, &(model, _))| model == id)
                .map_or_else(|| format!("#{id}"), |(point, _)| point.to_string())
        };
        let lease = |id: usize| -> String {
            self.leases
                .iter()
                .find(|&(_, &model)| model == id)
                .map_or_else(|| format!("#{id}"), |(lease, _)| lease.to_string())
        };
        let unit = |id: usize| -> String {
            self.units
                .iter()
                .find(|&(_, &model)| model == id)
                .map_or_else(
                    || format!("#{id}"),
                    |(&address, _)| Range::Address(address).to_string(),
                )
        };
        let entry = |id: usize| -> String {
            self.entries_by_slot
                .iter()
                .find_map(|(&(handle, arena, class, slot), positions)| {
                    let position = positions.iter().position(|&model| model == id)?;
                    Some(format!(
                        "{handle:#x}/{}/{class}.{slot}.{position}",
                        Range::Address(arena)
                    ))
                })
                .unwrap_or_else(|| format!("#{id}"))
        };
        let flag = |set: bool| u8::from(set);

        match *input {
            DeviceInput::Issue {
                stream: s,
                rank: r,
                batch,
                range: x,
                write,
                fill,
                moved,
                lease: l,
                tables,
            } => format!(
                "{op} s={} rank={} batch={batch} range={} w={} fill={} move={} lease={} tables={}",
                stream(s),
                r.map_or_else(|| "-".to_owned(), rank),
                range(x),
                flag(write),
                flag(fill),
                flag(moved),
                l.map_or_else(|| "-".to_owned(), lease),
                flag(tables),
            ),
            DeviceInput::Record { stream: s } => format!("{op} s={}", stream(s)),
            DeviceInput::Wait {
                stream: s,
                point: p,
            } => format!("{op} s={} p={}", stream(s), point(p)),
            DeviceInput::Pass { stream: s } => format!("{op} s={}", stream(s)),
            DeviceInput::Lose { stream: s } => format!("{op} s={}", stream(s)),
            DeviceInput::Observe { point: p } => format!("{op} p={}", point(p)),
            DeviceInput::Report { rank: r, batch } => {
                format!("{op} rank={} batch={batch}", rank(r))
            }
            DeviceInput::Grant { range: x } => format!("{op} range={}", range(x)),
            DeviceInput::Return { lease: l } => format!("{op} l={}", lease(l)),
            DeviceInput::Map { range: x }
            | DeviceInput::Release { range: x }
            | DeviceInput::Unmap { range: x }
            | DeviceInput::Remap { range: x }
            | DeviceInput::Place { range: x } => format!("{op} range={}", range(x)),
            DeviceInput::SetEntry { entry: e, unit: u } => format!(
                "{op} e={} unit={}",
                entry(e),
                u.map_or_else(|| "-".to_owned(), unit)
            ),
            DeviceInput::GiveBack { unit: u } | DeviceInput::Grow { unit: u } => {
                format!("{op} unit={}", unit(u))
            }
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
            self.refuse(refusal, |_| format!("stream s={handle:#x}"));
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
            self.refuse(refusal, |_| format!("rank rank={rank}"));
            return Err(refusal);
        };
        self.ranks.insert(rank, id);
        Ok(id)
    }

    fn ensure_range(&mut self, range: Range) -> std::result::Result<usize, Refusal> {
        match range {
            Range::Address(address) => {
                if let Some(&id) = self.direct_ranges.get(&address) {
                    return Ok(id);
                }
                let Some(id) = self.model.add_range(true) else {
                    let refusal = Refusal {
                        op: "range",
                        rule: Rule::Capacity,
                    };
                    self.refuse(refusal, |_| format!("range range={range}"));
                    return Err(refusal);
                };
                self.direct_ranges.insert(address, id);
                self.range_flags.push(0);
                Ok(id)
            }
            Range::Page {
                base,
                arena,
                offset,
            } => {
                let table = self.page_ranges.entry((base, arena)).or_default();
                if let Some(&id) = table.get(&offset) {
                    return Ok(id);
                }
                let Some(id) = self.model.add_range(false) else {
                    let refusal = Refusal {
                        op: "range",
                        rule: Rule::Capacity,
                    };
                    self.refuse(refusal, |_| format!("range range={range}"));
                    return Err(refusal);
                };
                table.insert(offset, id);
                self.range_flags.push(0);
                Ok(id)
            }
        }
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
            self.refuse(refusal, |_| {
                format!("unit unit={}", Range::Address(unit_address))
            });
            return Err(refusal);
        };
        self.units.insert(unit_address, id);
        self.units_seen.push(false);
        Ok(id)
    }

    fn ensure_entry_on_stream(
        &mut self,
        stream_handle: usize,
        stream: usize,
        arena: u64,
        entry: (u8, u32, u32),
    ) -> std::result::Result<usize, Refusal> {
        let (class, slot, position) = entry;
        let pos = position as usize;
        let positions = self
            .entries_by_slot
            .entry((stream_handle, arena, class, slot))
            .or_default();
        if let Some(&id) = positions.get(pos)
            && id != UNSET_ENTRY
        {
            return Ok(id);
        }
        let Some(id) = self.model.add_entry(stream) else {
            let refusal = Refusal {
                op: "entry",
                rule: Rule::Capacity,
            };
            self.refuse(refusal, |_| {
                format!(
                    "entry s={stream_handle:#x} arena={} e={class}.{slot}.{position}",
                    Range::Address(arena)
                )
            });
            return Err(refusal);
        };
        self.entry_streams.push(stream);
        if pos >= positions.len() {
            positions.resize(pos + 1, UNSET_ENTRY);
        }
        positions[pos] = id;
        Ok(id)
    }

    fn ensure_entry(
        &mut self,
        stream_handle: usize,
        arena: u64,
        entry: (u8, u32, u32),
    ) -> std::result::Result<usize, Refusal> {
        let stream = self.ensure_stream(stream_handle)?;
        self.ensure_entry_on_stream(stream_handle, stream, arena, entry)
    }

    fn follow(&mut self, range: usize) -> std::result::Result<(), Refusal> {
        if self.range_flags[range] & FLAG_FOLLOWED == 0 {
            self.range_flags[range] |= FLAG_FOLLOWED | FLAG_IMPLICIT_FOLLOWED;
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
        if self.range_flags[range] & FLAG_WRITTEN != 0 {
            return Ok(());
        }
        self.untracked_fills += 1;
        if self.range_flags[range] & FLAG_UNOBSERVED_WRITE != 0 {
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
            self.range_flags[range] |= FLAG_WRITTEN;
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
        self.range_flags[range] |= FLAG_WRITTEN;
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
            self.range_flags[range] =
                (self.range_flags[range] | FLAG_WRITTEN) & !FLAG_UNOBSERVED_WRITE;
        } else if write {
            self.range_flags[range] |= FLAG_UNOBSERVED_WRITE;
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
                let mut table = std::mem::take(self.page_ranges.entry((base, arena)).or_default());
                let result = (|| -> std::result::Result<(), Refusal> {
                    for &IssueOp {
                        range,
                        write,
                        fill,
                        moved,
                        lease: lease_id,
                    } in &ops[idx..end]
                    {
                        let Range::Page { offset, .. } = range else {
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
                                self.refuse(refusal, |_| format!("range range={range}"));
                                return Err(refusal);
                            };
                            table.insert(offset, id);
                            self.range_flags.push(0);
                            id
                        };
                        let lease = (lease_id != 0)
                            .then(|| self.leases.get(&lease_id).copied().unwrap_or(usize::MAX));
                        if fill {
                            self.range_flags[range_id] = (self.range_flags[range_id]
                                | FLAG_WRITTEN)
                                & !FLAG_UNOBSERVED_WRITE;
                        } else if write {
                            self.range_flags[range_id] |= FLAG_UNOBSERVED_WRITE;
                        } else if self.range_flags[range_id] & FLAG_WRITTEN == 0 {
                            self.fill_untracked(stream, range_id, lease)?;
                        }
                        self.take(
                            "issue",
                            DeviceInput::Issue {
                                stream,
                                rank,
                                batch,
                                range: range_id,
                                write,
                                fill,
                                moved,
                                lease,
                                tables: false,
                            },
                        )?;
                    }
                    Ok(())
                })();
                self.page_ranges.insert((base, arena), table);
                result?;
                idx = end;
                continue;
            }
            let IssueOp {
                range,
                write,
                fill,
                moved,
                lease: lease_id,
            } = ops[idx];
            let range_id = self.ensure_range(range)?;
            let lease =
                (lease_id != 0).then(|| self.leases.get(&lease_id).copied().unwrap_or(usize::MAX));
            if fill {
                self.range_flags[range_id] =
                    (self.range_flags[range_id] | FLAG_WRITTEN) & !FLAG_UNOBSERVED_WRITE;
            } else if write {
                self.range_flags[range_id] |= FLAG_UNOBSERVED_WRITE;
            } else if self.range_flags[range_id] & FLAG_WRITTEN == 0 {
                self.fill_untracked(stream, range_id, lease)?;
            }
            self.take(
                "issue",
                DeviceInput::Issue {
                    stream,
                    rank,
                    batch,
                    range: range_id,
                    write,
                    fill,
                    moved,
                    lease,
                    tables: false,
                },
            )?;
            idx += 1;
        }
        Ok(())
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
        if let Some(&unit) = self.units.get(&address) {
            let first_seen = !std::mem::replace(&mut self.units_seen[unit], true);
            if !(first_seen && self.model.unit_held(unit)) {
                self.pass_cleared_tables(unit)?;
                self.take("grow", DeviceInput::Grow { unit })?;
            }
        }
        let range_id = self.ensure_range(range)?;
        if self.range_flags[range_id] & FLAG_IMPLICIT_FOLLOWED != 0 {
            self.range_flags[range_id] &= !FLAG_IMPLICIT_FOLLOWED;
            self.take("release", DeviceInput::Release { range: range_id })?;
            self.mapped.insert(address, Held::Retiring);
            self.take("unmap", DeviceInput::Unmap { range: range_id })?;
            self.range_flags[range_id] &= !FLAG_FOLLOWED;
        }
        self.take("map", DeviceInput::Map { range: range_id })?;
        self.mapped.insert(address, Held::Owned);
        // Direct ranges may be populated by uninstrumented CUDA kernels, CPU writes into
        // page-locked buffers, or imported cross-epoch storage; do not prohibit their first read
        // via `fill_untracked`, while `place` on pages still enforces strict `NoUninitRead`.
        self.range_flags[range_id] =
            (self.range_flags[range_id] | FLAG_FOLLOWED) & !(FLAG_WRITTEN | FLAG_UNOBSERVED_WRITE);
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
        if self.mapped.get(&address) == Some(&Held::Unmapped) {
            return Ok(());
        }
        if let Some(&unit) = self.units.get(&address) {
            self.units_seen[unit] = true;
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
        self.range_flags[range_id] &= !(FLAG_FOLLOWED | FLAG_IMPLICIT_FOLLOWED);
        Ok(())
    }

    /// Places page `range` for a new holder: its contents are uninitialized until a filling write
    /// covers it.
    pub fn place(&mut self, range: Range) -> std::result::Result<(), Refusal> {
        let range_id = self.ensure_range(range)?;
        self.range_flags[range_id] |= FLAG_WRITTEN;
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
                self.units_seen[id] = true;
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
            let mut positions = std::mem::take(self.entries_by_slot.entry(key).or_default());
            if max_pos >= positions.len() {
                positions.resize(max_pos + 1, UNSET_ENTRY);
            }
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
                            self.refuse(refusal, |_| {
                                format!(
                                    "entry s={stream:#x} arena={} e={class}.{slot}.{position}",
                                    Range::Address(arena)
                                )
                            });
                            return Err(refusal);
                        };
                        self.entry_streams.push(stream_id);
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
                                self.units_seen[id] = true;
                                last_unit = Some((address, id));
                                id
                            };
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
            self.entries_by_slot.insert(key, positions);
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
            self.record_infallible_refusal(refusal);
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

    /// The first [`KEPT`] refusals, with the operations they refused, in the order they came.
    pub fn kept(&self) -> &[Refused] {
        &self.kept
    }

    /// Counters and current compacted live sizes.
    pub fn stats(&self) -> LedgerStats {
        let (pending_items, live_points, live_uses, live_leases) = self.model.live_counts();
        LedgerStats {
            inputs: self.inputs,
            refusals: self.refused,
            passes: self.passes,
            untracked_maps: self.untracked_maps,
            untracked_fills: self.untracked_fills,
            unknown_points: self.unknown_points,
            own_waits: self.own_waits,
            streams: self.streams.len(),
            ranges: self.range_flags.len(),
            units: self.units.len(),
            entries: self.entry_streams.len(),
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
    fn refuses_remap_under_unobserved_use_and_keeps_leases_across_it() {
        let mut ledger = DeviceLedger::new();
        let s0 = 0x10;
        let direct = Range::Address(0x7f00_0000);

        assert_eq!(ledger.map(direct), Ok(()));
        assert_eq!(ledger.grant(1, direct), Ok(()));
        assert_eq!(
            ledger.issue(s0, None, direct, (true, true), false, Some(1), false),
            Ok(())
        );

        // A use of the range is in flight: its backing cannot be replaced.
        assert_eq!(
            ledger.remap(direct),
            Err(Refusal {
                op: "remap",
                rule: Rule::Unended,
            })
        );

        // Once the use is observed ended the backing is replaced while lease 1 stays live, and a
        // later use under that lease is taken.
        assert_eq!(ledger.record(s0, 1), Ok(()));
        assert_eq!(ledger.observe(1), Ok(()));
        ledger.forget_point(1);
        assert_eq!(ledger.remap(direct), Ok(()));
        assert_eq!(
            ledger.issue(s0, None, direct, (false, false), false, Some(1), false),
            Ok(())
        );

        // A range given up is no longer its owner's to remap.
        assert_eq!(ledger.release(direct), Ok(()));
        assert_eq!(
            ledger.remap(direct),
            Err(Refusal {
                op: "remap",
                rule: Rule::Owner,
            })
        );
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

    #[test]
    fn batched_place_issue_and_entry_enforce_uninit_read_and_cross_stream_order() {
        let mut ledger = DeviceLedger::new();
        let s0 = 0x10;
        let s1 = 0x20;
        let arena = 0x5000_0000;
        let p0 = Range::Page {
            base: arena,
            arena: 0,
            offset: 0,
        };
        let p1 = Range::Page {
            base: arena,
            arena: 0,
            offset: 4096,
        };

        assert_eq!(ledger.place_batch(&[p0, p1]), Ok(()));
        let op = |range, write, fill| IssueOp {
            range,
            write,
            fill,
            moved: false,
            lease: 0,
        };
        // Reading placed pages before a filling write must still refuse `Rule::Unwritten`.
        assert_eq!(
            ledger.issue_batch(s0, Some((rank(0), 1)), &[op(p0, false, false)]),
            Err(Refusal {
                op: "issue",
                rule: Rule::Unwritten,
            })
        );

        // Filling writes + entries + reads on `s0` succeed cleanly.
        assert_eq!(
            ledger.issue_batch(
                s0,
                Some((rank(0), 1)),
                &[op(p0, true, true), op(p1, true, true)]
            ),
            Ok(())
        );
        assert_eq!(
            ledger.entry_batch(
                s0,
                arena,
                &[
                    EntryWrite {
                        entry: (0, 0, 0),
                        unit: Some(arena),
                    },
                    EntryWrite {
                        entry: (0, 0, 1),
                        unit: Some(arena),
                    },
                ]
            ),
            Ok(())
        );
        assert_eq!(
            ledger.issue_batch(
                s0,
                Some((rank(0), 1)),
                &[op(p0, false, false), op(p1, false, false)]
            ),
            Ok(())
        );

        // Unordered cross-stream read of `p1` on `s1` while `s0`'s fill is live must refuse `Order`.
        assert_eq!(
            ledger.issue_batch(s1, None, &[op(p1, false, false)]),
            Err(Refusal {
                op: "issue",
                rule: Rule::Order,
            })
        );

        // Observing `s0` ends all live uses and allows `s1` to read `p1`.
        assert_eq!(ledger.record(s0, 1), Ok(()));
        assert_eq!(ledger.observe(1), Ok(()));
        assert_eq!(ledger.stats().live_uses, 0);
        assert_eq!(
            ledger.issue_batch(s1, None, &[op(p1, false, false)]),
            Ok(())
        );
    }

    #[test]
    fn batched_reads_of_registered_pages_compact_once_observed() {
        let mut ledger = DeviceLedger::new();
        let blocks = 7_808usize;
        let ranks = 4usize;

        // Register every rank's arena, units and filled pages once.
        let mut rank_entries: Vec<Vec<EntryWrite>> = Vec::with_capacity(ranks);
        let mut rank_reads: Vec<Vec<IssueOp>> = Vec::with_capacity(ranks);
        for r in 0..ranks {
            let stream = 0x100 + r;
            let base = 0x1000_0000_0000u64 + (r as u64) * 0x1_0000_0000u64;
            let mut entries = Vec::with_capacity(blocks);
            let mut fills = Vec::with_capacity(blocks);
            let mut reads = Vec::with_capacity(blocks);
            for b in 0..blocks {
                let offset = (b as u64) * 65_536;
                let unit = base + (offset / (64 * 1024 * 1024)) * (64 * 1024 * 1024);
                let page = Range::Page {
                    base,
                    arena: 0,
                    offset,
                };
                entries.push(EntryWrite {
                    entry: (0, 0, b as u32),
                    unit: Some(unit),
                });
                fills.push(IssueOp {
                    range: page,
                    write: true,
                    fill: true,
                    moved: false,
                    lease: 0,
                });
                reads.push(IssueOp {
                    range: page,
                    write: false,
                    fill: false,
                    moved: false,
                    lease: 0,
                });
            }
            assert_eq!(
                ledger.issue_batch(stream, Some((rank(r as u32), 1)), &fills),
                Ok(())
            );
            assert_eq!(ledger.record(stream, (r + 1) as u64), Ok(()));
            assert_eq!(ledger.observe((r + 1) as u64), Ok(()));
            rank_entries.push(entries);
            rank_reads.push(reads);
        }

        // Two rounds of table writes and reads over the same pages: the first registers each
        // slot, the second reuses it.
        for wave in [0u64, 1u64] {
            for (r, entries) in rank_entries.iter().enumerate() {
                let stream = 0x100 + r;
                let base = 0x1000_0000_0000u64 + (r as u64) * 0x1_0000_0000u64;
                assert_eq!(ledger.entry_batch(stream, base, entries), Ok(()));
            }
            for (r, reads) in rank_reads.iter().enumerate() {
                let stream = 0x100 + r;
                assert_eq!(
                    ledger.issue_batch(stream, Some((rank(r as u32), 2 + wave)), reads),
                    Ok(())
                );
            }
            assert_eq!(ledger.stats().live_uses, blocks * ranks);
            for r in 0..ranks {
                let stream = 0x100 + r;
                let pt = ((wave as usize + 1) * ranks + r + 1) as u64;
                assert_eq!(ledger.record(stream, pt), Ok(()));
                assert_eq!(ledger.observe(pt), Ok(()));
            }
            assert_eq!(ledger.stats().live_uses, 0);
        }
    }

    /// A reporting ledger lets a refused operation go on, counts it and keeps it with the
    /// operation in the process's names; an enforcing one fails the operation.
    #[test]
    fn a_reporting_ledger_counts_and_keeps_a_refusal_an_enforcing_one_fails() {
        let va = Range::Address(0x6000_0000);
        let unmap_leased = |ledger: &mut DeviceLedger| {
            assert_eq!(ledger.map(va), Ok(()));
            assert_eq!(ledger.grant(1, va), Ok(()));
            assert_eq!(ledger.release(va), Ok(()));
            let refused = ledger.unmap(va, false);
            ledger.verdict(refused)
        };

        let mut reporting = DeviceLedger::with_mode(Mode::Report);
        assert_eq!(unmap_leased(&mut reporting), Ok(()));
        assert_eq!(reporting.stats().refusals, 1);
        assert_eq!(
            reporting.kept(),
            [Refused {
                refusal: Refusal {
                    op: "unmap",
                    rule: Rule::Leased,
                },
                input: "unmap range=addr:0x60000000".to_owned(),
            }]
        );
        // A refusal at an infallible site fails no later operation of a reporting ledger.
        reporting.note_infallible(Err(Refusal {
            op: "return",
            rule: Rule::Return,
        }));
        assert_eq!(reporting.take_pending_refusal(), None);

        let mut enforcing = DeviceLedger::with_mode(Mode::Enforce);
        assert_eq!(
            unmap_leased(&mut enforcing),
            Err(Refusal {
                op: "unmap",
                rule: Rule::Leased,
            })
        );
        assert_eq!(enforcing.stats().refusals, 1);
    }

    /// Past its first [`KEPT`] refusals a ledger counts each refusal without keeping it.
    #[test]
    fn a_ledger_keeps_its_first_refusals_and_counts_the_rest() {
        let mut ledger = DeviceLedger::with_mode(Mode::Report);
        let va = Range::Address(0x7000_0000);
        assert_eq!(ledger.map(va), Ok(()));

        // Every map of a mapped range is refused by the address rule.
        let refused = KEPT + 3;
        for _ in 0..refused {
            let result = ledger.map(va);
            assert_eq!(ledger.verdict(result), Ok(()));
        }
        assert_eq!(ledger.stats().refusals, refused);
        assert_eq!(ledger.kept().len(), KEPT);
        assert!(
            ledger
                .kept()
                .iter()
                .all(|kept| kept.refusal.rule == Rule::Address
                    && kept.input == "map range=addr:0x70000000")
        );
    }
}
