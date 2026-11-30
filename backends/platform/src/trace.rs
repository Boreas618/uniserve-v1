//! The memory trace: the device operations of a traced run, in the terms of the device
//! interface's model (`tools/verification/device`, `evoserve_core::device::DeviceModel`).
//!
//! A run is traced when the process starts with `EVOSERVE_MEMORY_TRACE` naming a directory:
//! the process appends one line per operation to `memory-<pid>-<start>.trace` there, through a
//! writer of its own that every thread shares, so the file's order is an order of the operations
//! every thread made. A process without the variable writes nothing and pays one load of a
//! cached flag per operation. The trace is a verification instrument of GPU suites, end-to-end
//! and live-matrix runs; serving does not trace.
//!
//! Each line is a record kind followed by `key=value` fields, the first `t`, the nanoseconds
//! since the Unix epoch when the record was written (which joins the trace with the buffer
//! pool's, whose records carry the same clock):
//!
//! | Record | Fields | What happened |
//! | --- | --- | --- |
//! | `issue` | `s`, `rank`, `batch`, `range`, `w`, `fill`, `move`, `lease` | a use of `range` was enqueued on stream `s`, for batch `batch` of rank `rank` (`-` and 0 for work no batch numbers), writing when `w=1` (every byte of the range when `fill=1`), a page move's copy when `move=1`, holding lease `lease` (`-` for none) |
//! | `record` | `s`, `p` | point `p`, a fresh number, was recorded on `s` behind everything issued on it |
//! | `wait` | `s`, `p` | `s` waits point `p` |
//! | `observe` | `p` | the host saw the device pass `p` (a query or a synchronize that succeeded) |
//! | `report` | `rank`, `batch` | `rank` stated every batch up to `batch` ended |
//! | `grant` | `l`, `range` | lease `l` of `range`'s mapping was taken |
//! | `return` | `l` | lease `l` was given back |
//! | `map`, `release`, `unmap` | `range` | `range` was mapped; its owner gave it up; it was unmapped |
//! | `place` | `range` | page `range` was given to a new holder, whose bytes it is not until written |
//! | `entry` | `s`, `arena`, `e`, `unit` | the host wrote entry `e` (class.slot.position) of the device tables of the arena at `arena`, read by later work on `s`, to name the arena unit at `unit` (`-`: none) |
//! | `issue … tables=1` | as `issue` | a step that reads the device tables written on its stream |
//! | `spare` | `op`, `device`, `segment`, `range`, `bytes` | an arena's spare segment was mapped (`op=map`) for a shape's step pages, or given up (`op=drop`) |
//! | `capture`, `captured` | `g`, `region`, `bucket`, `generation` | graph `g` of a runner over `region` began and ended its capture |
//! | `view` | `g`, `range`, `bytes`, `offset` | graph `g`'s capture took an arena view of `bytes` from `range`, the arena's byte `offset` |
//!
//! A range is `page:<arena>:<offset>` for a page of the buffer pool's memory (reached through
//! device tables, protected by stamps) or `addr:<address>` for a directly addressed range
//! (protected by leases), named by its first byte. Streams are named by their driver handle.
//!
//! Records are written where the operation is made, after it was made: a use before the point
//! recorded behind it, an observation after the wait that saw it, a report before the word it
//! raises is stored, a return after the release it permits is decided.

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::fs::{File, OpenOptions};
use std::io::{LineWriter, Write as _};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::lock;

/// The variable that names the directory a traced process writes its trace into.
pub const DIRECTORY: &str = "EVOSERVE_MEMORY_TRACE";

/// The variable that limits a trace to the record kinds it names, comma-separated (all when
/// unset): a diagnostic run that must disturb the process as little as possible keeps only the
/// layout records (`arena,spare,capture,captured,view`). A trace so limited is no run
/// `device-verify` can check.
pub const RECORDS: &str = "EVOSERVE_MEMORY_TRACE_RECORDS";

/// A named range of memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Range {
    /// A page of the buffer pool's memory `arena` (qualified by its mapping's `base` address so
    /// multiple ranks in one process do not collide on region number 0), starting at byte `offset`.
    Page { base: u64, arena: u32, offset: u64 },
    /// A directly addressed range, by its first device address.
    Address(u64),
}

impl fmt::Display for Range {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Page {
                base: 0,
                arena,
                offset,
            } => write!(formatter, "page:{arena}:{offset}"),
            Self::Page {
                base,
                arena,
                offset,
            } => write!(formatter, "page:{base:#x}:{arena}:{offset}"),
            Self::Address(address) => write!(formatter, "addr:{address:#x}"),
        }
    }
}

/// A rank whose batches are numbered: the process's numbering of its batches (`instance`, one
/// per worker group's sequences), its worker group and its place in it. Named
/// `<instance>:<group>.<rank>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rank {
    pub instance: u32,
    pub group: u32,
    pub rank: u32,
}

impl fmt::Display for Rank {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}.{}", self.instance, self.group, self.rank)
    }
}

/// A fresh number of a numbering of batches, never reused in a process.
pub fn instance() -> u32 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    u32::try_from(NEXT.fetch_add(1, Ordering::Relaxed)).unwrap_or(u32::MAX)
}

/// The state of a directly addressed range as the trace stated it, so a block a pool gives out
/// again is stated unmapped before it is stated mapped.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Held {
    Owned,
    Retiring,
    Unmapped,
}

struct Trace {
    file: Option<LineWriter<File>>,
    /// The directly addressed ranges stated mapped and not unmapped, for the trace file.
    mapped: HashMap<u64, Held>,
    /// Optional live device-interface ledger checked under the same lock as the trace file so the
    /// ledger and the trace observe the exact same cross-thread total order.
    ledger: Option<crate::ledger::DeviceLedger>,
}

struct ProcessTrace {
    file_enabled: bool,
    ledger_enabled: bool,
    state: Option<Mutex<Trace>>,
}

/// The process's trace and/or live ledger, initialized once at first use.
fn process() -> &'static ProcessTrace {
    static PROCESS: OnceLock<ProcessTrace> = OnceLock::new();
    PROCESS.get_or_init(|| {
        let file = std::env::var_os(DIRECTORY).and_then(|dir| {
            let directory = PathBuf::from(dir);
            let start = now();
            let path = directory.join(format!("memory-{}-{start}.trace", std::process::id()));
            let opened = std::fs::create_dir_all(&directory)
                .and_then(|()| OpenOptions::new().create(true).append(true).open(&path));
            match opened {
                Ok(file) => Some(LineWriter::new(file)),
                Err(error) => {
                    // A trace that cannot be written stops the trace, not the run.
                    eprintln!(
                        "the memory trace {} cannot be written: {error}",
                        path.display()
                    );
                    None
                }
            }
        });
        let ledger = crate::ledger::configured_enabled().then(crate::ledger::DeviceLedger::new);
        let file_enabled = file.is_some();
        let ledger_enabled = ledger.is_some();
        let state = (file_enabled || ledger_enabled).then(|| {
            Mutex::new(Trace {
                file,
                mapped: HashMap::new(),
                ledger,
            })
        });
        ProcessTrace {
            file_enabled,
            ledger_enabled,
            state,
        }
    })
}

fn trace() -> Option<&'static Mutex<Trace>> {
    process().state.as_ref()
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| {
            u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
        })
}

/// Whether `kind` is checked by the live [`crate::ledger::DeviceLedger`] (everything except
/// diagnostic layout-only records `arena`/`spare`/`capture`/`captured`/`view`).
fn is_model_kind(kind: &str) -> bool {
    matches!(
        kind,
        "issue"
            | "record"
            | "wait"
            | "observe"
            | "report"
            | "grant"
            | "return"
            | "map"
            | "release"
            | "unmap"
            | "place"
            | "entry"
    )
}

/// Whether this process writes a memory trace file (`EVOSERVE_MEMORY_TRACE`).
pub fn enabled() -> bool {
    process().file_enabled
}

/// Whether the process-wide live [`crate::ledger::DeviceLedger`] is active.
pub(crate) fn ledger_enabled() -> bool {
    process().ledger_enabled
}

/// Whether this process writes file records of `kind` ([`RECORDS`]).
fn file_wants(kind: &str) -> bool {
    static KINDS: OnceLock<Option<Vec<String>>> = OnceLock::new();
    enabled()
        && KINDS
            .get_or_init(|| {
                let named = std::env::var(RECORDS).ok()?;
                Some(
                    named
                        .split(',')
                        .map(|kind| kind.trim().to_owned())
                        .collect(),
                )
            })
            .as_ref()
            .is_none_or(|kinds| kinds.iter().any(|named| named == kind))
}

/// Whether this process traces records of `kind` ([`RECORDS`]) or checks them in the live ledger.
pub fn wants(kind: &str) -> bool {
    file_wants(kind) || (ledger_enabled() && is_model_kind(kind))
}

fn write_record(file: &mut LineWriter<File>, kind: &str, fields: impl FnOnce(&mut String)) {
    let mut line = String::with_capacity(96);
    let _ = write!(line, "{kind} t={}", now());
    fields(&mut line);
    line.push('\n');
    if let Err(error) = file.write_all(line.as_bytes()) {
        eprintln!("the memory trace stopped: {error}");
    }
}

/// Appends one file-only record of `kind` (diagnostic layout records ignored by the ledger).
fn append(kind: &str, fields: impl FnOnce(&mut Trace, &mut String)) {
    if !file_wants(kind) {
        return;
    }
    let Some(trace) = trace() else {
        return;
    };
    let mut trace = lock(trace);
    let mut line = String::with_capacity(96);
    let _ = write!(line, "{kind} t={}", now());
    fields(&mut trace, &mut line);
    line.push('\n');
    if let Some(file) = trace.file.as_mut()
        && let Err(error) = file.write_all(line.as_bytes())
    {
        eprintln!("the memory trace stopped: {error}");
    }
}

/// Records `kind` in the trace file (if active for `kind`) and applies `op` to the live ledger
/// (if active), under one shared lock.
///
/// When `pre_effect` is true (operations checked *before* submitting GPU work, such as `issue`,
/// `step`, `entry`, `place`, `report`), any pending refusal from an earlier infallible site
/// aborts *before* recording or applying `op` so no phantom live use enters the model.
///
/// When `pre_effect` is false (facts that *already occurred* on the GPU, such as `observe` or
/// `wait`), the trace record and `op(ledger)` are applied first so the model stays faithful to
/// completed GPU state (preventing cascading `Rule::Return` errors when leases drop), and any
/// earlier pending refusal is surfaced afterwards.
fn apply_model_checked(
    kind: &str,
    pre_effect: bool,
    fields: impl FnOnce(&mut String),
    op: impl FnOnce(&mut crate::ledger::DeviceLedger) -> std::result::Result<(), crate::ledger::Refusal>,
) -> crate::Result<()> {
    let write_file = file_wants(kind);
    let run_ledger = ledger_enabled();
    if !write_file && !run_ledger {
        return Ok(());
    }
    let Some(trace) = trace() else {
        return Ok(());
    };
    let mut trace = lock(trace);
    let trace = &mut *trace;
    if let Some(ledger) = trace.ledger.as_mut() {
        let pending = ledger.take_pending_refusal();
        if pre_effect && let Some(refusal) = pending {
            return Err(crate::Error::Ledger(refusal));
        }
        if write_file && let Some(file) = trace.file.as_mut() {
            write_record(file, kind, fields);
        }
        let result = op(ledger);
        if let Some(refusal) = pending {
            return Err(crate::Error::Ledger(refusal));
        }
        result?;
    } else if write_file && let Some(file) = trace.file.as_mut() {
        write_record(file, kind, fields);
    }
    Ok(())
}

/// Pre-effect fallible model hook (`pre_effect = true`).
fn apply_model(
    kind: &str,
    fields: impl FnOnce(&mut String),
    op: impl FnOnce(&mut crate::ledger::DeviceLedger) -> std::result::Result<(), crate::ledger::Refusal>,
) -> crate::Result<()> {
    apply_model_checked(kind, true, fields, op)
}

/// Post-effect fallible model hook (`pre_effect = false`).
fn apply_model_observed(
    kind: &str,
    fields: impl FnOnce(&mut String),
    op: impl FnOnce(&mut crate::ledger::DeviceLedger) -> std::result::Result<(), crate::ledger::Refusal>,
) -> crate::Result<()> {
    apply_model_checked(kind, false, fields, op)
}

/// Infallible counterpart to [`apply_model`]: records any refusal in the ledger's pending slot so
/// the next fallible device operation surfaces it.
fn apply_model_infallible(
    kind: &str,
    fields: impl FnOnce(&mut String),
    op: impl FnOnce(&mut crate::ledger::DeviceLedger) -> std::result::Result<(), crate::ledger::Refusal>,
) {
    let write_file = file_wants(kind);
    let run_ledger = ledger_enabled();
    if !write_file && !run_ledger {
        return;
    }
    let Some(trace) = trace() else {
        return;
    };
    let mut trace = lock(trace);
    if write_file && let Some(file) = trace.file.as_mut() {
        write_record(file, kind, fields);
    }
    if let Some(ledger) = trace.ledger.as_mut() {
        let result = op(ledger);
        ledger.note_infallible(result);
    }
}

pub(crate) fn check_ledger_pending() -> crate::Result<()> {
    if !ledger_enabled() {
        return Ok(());
    }
    let Some(trace) = trace() else {
        return Ok(());
    };
    let mut trace = lock(trace);
    if let Some(ledger) = trace.ledger.as_mut()
        && let Some(refusal) = ledger.take_pending_refusal()
    {
        return Err(crate::Error::Ledger(refusal));
    }
    Ok(())
}

pub(crate) fn take_ledger_refusals() -> Vec<crate::ledger::Refusal> {
    if !ledger_enabled() {
        return Vec::new();
    }
    let Some(trace) = trace() else {
        return Vec::new();
    };
    let mut trace = lock(trace);
    trace
        .ledger
        .as_mut()
        .map_or_else(Vec::new, crate::ledger::DeviceLedger::clear_refusals)
}

pub(crate) fn ledger_stats() -> Option<crate::ledger::LedgerStats> {
    if !ledger_enabled() {
        return None;
    }
    let trace = trace()?;
    let trace = lock(trace);
    trace
        .ledger
        .as_ref()
        .map(crate::ledger::DeviceLedger::stats)
}

/// Fresh numbers of points and leases, never reused in a process.
fn fresh() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

thread_local! {
    /// The numbered batch the thread issues work for: its rank and its number.
    static BATCH: Cell<Option<(Rank, u64)>> = const { Cell::new(None) };
    /// The number of the graph the thread captures, 0 while it captures none.
    static CAPTURE: Cell<u64> = const { Cell::new(0) };
}

/// While the returned guard lives, the thread captures a graph: a `capture` record states its
/// number, the runner region its graphs address (`region`, a first address), its bucket and its
/// kernel generation, and every arena view the capture takes ([`view`]) names it; a `captured`
/// record states its end. Nothing in an untraced process.
pub fn capture(
    device: i32,
    region: u64,
    bucket: &dyn fmt::Display,
    generation: u64,
) -> CaptureScope {
    if !wants("capture") && !wants("view") {
        return CaptureScope { id: 0, previous: 0 };
    }
    let id = fresh();
    // A record's fields are separated by spaces, so the bucket's name carries none.
    let bucket = bucket.to_string().replace(char::is_whitespace, "_");
    append("capture", |_, line| {
        let _ = write!(
            line,
            " g={id} device={device} region={} bucket={bucket} generation={generation}",
            Range::Address(region)
        );
    });
    let previous = CAPTURE.with(|current| current.replace(id));
    CaptureScope { id, previous }
}

/// The scope of [`capture`].
pub struct CaptureScope {
    id: u64,
    previous: u64,
}

impl Drop for CaptureScope {
    fn drop(&mut self) {
        if self.id == 0 {
            return;
        }
        CAPTURE.with(|current| current.set(self.previous));
        let id = self.id;
        append("captured", |_, line| {
            let _ = write!(line, " g={id}");
        });
    }
}

/// States, when the thread captures a graph, the arena view the capture takes: `bytes` from
/// `address`, the arena's byte `offset` there. A view outside a capture states nothing.
pub fn view(address: u64, bytes: u64, offset: u64) {
    if !wants("view") {
        return;
    }
    let graph = CAPTURE.with(Cell::get);
    if graph == 0 {
        return;
    }
    append("view", |_, line| {
        let _ = write!(
            line,
            " g={graph} range={} bytes={bytes} offset={offset}",
            Range::Address(address)
        );
    });
}

/// States that a spare segment of an arena was mapped (`mapped`) for the step pages of a shape
/// of `tokens` token pages, or given up: segment `segment` of the arena's reservation on
/// `device`, `bytes` from `address`.
pub fn spare(mapped: bool, device: i32, segment: usize, (address, bytes): (u64, u64), tokens: u32) {
    let op = if mapped { "map" } else { "drop" };
    append("spare", |_, line| {
        let _ = write!(
            line,
            " op={op} device={device} segment={segment} range={} bytes={bytes} tokens={tokens}",
            Range::Address(address)
        );
    });
}

/// States an arena's reservation on `device`: its first address, where its region's units end,
/// where its step pages end, and each spare segment's first address and bytes.
pub fn arena(
    device: i32,
    (base, unit_bytes): (u64, u64),
    region_end: u64,
    step_end: u64,
    spares: &[(u64, u64)],
) {
    append("arena", |_, line| {
        let _ = write!(
            line,
            " device={device} base={} unit_bytes={unit_bytes} region_end={} step_end={} spares=",
            Range::Address(base),
            Range::Address(region_end),
            Range::Address(step_end)
        );
        for (index, (address, bytes)) in spares.iter().enumerate() {
            let comma = if index == 0 { "" } else { "," };
            let _ = write!(line, "{comma}{address:#x}+{bytes}");
        }
        if spares.is_empty() {
            line.push('-');
        }
    });
}

/// States that the host wrote entry `entry` of the device tables of the arena at `arena`, on
/// `stream` (whose later work reads it), to name the arena unit whose storage starts at `unit`
/// (`None`: no unit). Entries are named `<class>.<slot>.<position>` of the arena's tables, every
/// worker group's (a draft cache's included) that the arena holds.
pub fn entry(stream: usize, arena: u64, entry: (u8, u32, u32), unit: Option<u64>) {
    let (class, slot, position) = entry;
    apply_model_infallible(
        "entry",
        |line| {
            let _ = write!(
                line,
                " s={stream:#x} arena={} e={class}.{slot}.{position} unit=",
                Range::Address(arena)
            );
            match unit {
                Some(unit) => {
                    let _ = write!(line, "{}", Range::Address(unit));
                }
                None => line.push('-'),
            }
        },
        |ledger| ledger.entry(stream, arena, entry, unit),
    );
}

/// Fallible counterpart to [`entry`]: returns [`crate::Error::Ledger`] when the live ledger
/// refuses the device-table write.
pub fn try_entry(
    stream: usize,
    arena: u64,
    entry: (u8, u32, u32),
    unit: Option<u64>,
) -> crate::Result<()> {
    let (class, slot, position) = entry;
    apply_model(
        "entry",
        |line| {
            let _ = write!(
                line,
                " s={stream:#x} arena={} e={class}.{slot}.{position} unit=",
                Range::Address(arena)
            );
            match unit {
                Some(unit) => {
                    let _ = write!(line, "{}", Range::Address(unit));
                }
                None => line.push('-'),
            }
        },
        |ledger| ledger.entry(stream, arena, entry, unit),
    )
}

/// One device-table entry write in a batched [`try_entry_batch`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryWrite {
    pub entry: (u8, u32, u32),
    pub unit: Option<u64>,
}

/// One non-table use in a batched [`try_issue_batch`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IssueOp {
    pub range: Range,
    pub write: bool,
    pub fill: bool,
    pub moved: bool,
    pub lease: u64,
}

/// Fallible batched counterpart to [`try_entry`]: records and checks all `entries` under one
/// shared lock acquisition and one timestamp read.
pub fn try_entry_batch(stream: usize, arena: u64, entries: &[EntryWrite]) -> crate::Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let write_file = file_wants("entry");
    let run_ledger = ledger_enabled();
    if !write_file && !run_ledger {
        return Ok(());
    }
    let Some(trace) = trace() else {
        return Ok(());
    };
    let mut trace = lock(trace);
    let trace = &mut *trace;
    if let Some(ledger) = trace.ledger.as_mut()
        && let Some(refusal) = ledger.take_pending_refusal()
    {
        return Err(crate::Error::Ledger(refusal));
    }
    if write_file && let Some(file) = trace.file.as_mut() {
        let t = now();
        let mut buf = String::with_capacity(entries.len().saturating_mul(80));
        for &EntryWrite {
            entry: (class, slot, position),
            unit,
        } in entries
        {
            let _ = write!(
                buf,
                "entry t={t} s={stream:#x} arena={} e={class}.{slot}.{position} unit=",
                Range::Address(arena)
            );
            match unit {
                Some(unit) => {
                    let _ = writeln!(buf, "{}", Range::Address(unit));
                }
                None => buf.push_str("-\n"),
            }
        }
        if let Err(error) = file.write_all(buf.as_bytes()) {
            eprintln!("the memory trace stopped: {error}");
        }
    }
    if let Some(ledger) = trace.ledger.as_mut() {
        ledger.entry_batch(stream, arena, entries)?;
    }
    Ok(())
}

/// States a step enqueued on `stream` that reads the device tables written on it (a forward of
/// a runner over its region `range`, holding `lease`), for the thread's batch.
pub fn step(stream: usize, range: Range, lease: u64) {
    if !wants("issue") {
        return;
    }
    let batch = BATCH.with(Cell::get);
    let lease_opt = (lease != 0).then_some(lease);
    apply_model_infallible(
        "issue",
        |line| {
            let _ = write!(line, " s={stream:#x}");
            match batch {
                Some((rank, number)) => {
                    let _ = write!(line, " rank={rank} batch={number}");
                }
                None => line.push_str(" rank=- batch=0"),
            }
            let _ = write!(line, " range={range} w=1 fill=0 move=0 tables=1");
            if lease == 0 {
                line.push_str(" lease=-");
            } else {
                let _ = write!(line, " lease={lease}");
            }
        },
        |ledger| ledger.issue(stream, batch, range, (true, false), false, lease_opt, true),
    );
}

/// Fallible counterpart to [`step`].
pub fn try_step(stream: usize, range: Range, lease: u64) -> crate::Result<()> {
    if !wants("issue") {
        return Ok(());
    }
    let batch = BATCH.with(Cell::get);
    let lease_opt = (lease != 0).then_some(lease);
    apply_model(
        "issue",
        |line| {
            let _ = write!(line, " s={stream:#x}");
            match batch {
                Some((rank, number)) => {
                    let _ = write!(line, " rank={rank} batch={number}");
                }
                None => line.push_str(" rank=- batch=0"),
            }
            let _ = write!(line, " range={range} w=1 fill=0 move=0 tables=1");
            if lease == 0 {
                line.push_str(" lease=-");
            } else {
                let _ = write!(line, " lease={lease}");
            }
        },
        |ledger| ledger.issue(stream, batch, range, (true, false), false, lease_opt, true),
    )
}

/// While the returned guard lives, the uses this thread issues belong to batch `batch` of
/// `rank`.
pub fn batch(rank: Rank, batch: u64) -> BatchScope {
    let previous = BATCH.with(|current| current.replace(Some((rank, batch))));
    BatchScope { previous }
}

/// The scope of [`batch`]: the thread's batch before it comes back when it drops.
pub struct BatchScope {
    previous: Option<(Rank, u64)>,
}

impl Drop for BatchScope {
    fn drop(&mut self) {
        BATCH.with(|current| current.set(self.previous));
    }
}

/// States a use of `range` enqueued on `stream`, writing when `write` (every byte of the range
/// when `fill`), a page move's copy when `moved`, holding `lease` (0 for none), for the thread's
/// batch.
pub fn issue(stream: usize, range: Range, (write, fill): (bool, bool), moved: bool, lease: u64) {
    if !wants("issue") {
        return;
    }
    let batch = BATCH.with(Cell::get);
    let lease_opt = (lease != 0).then_some(lease);
    apply_model_infallible(
        "issue",
        |line| {
            let _ = write!(line, " s={stream:#x}");
            match batch {
                Some((rank, number)) => {
                    let _ = write!(line, " rank={rank} batch={number}");
                }
                None => line.push_str(" rank=- batch=0"),
            }
            let _ = write!(
                line,
                " range={range} w={} fill={} move={}",
                u8::from(write),
                u8::from(fill),
                u8::from(moved)
            );
            if lease == 0 {
                line.push_str(" lease=-");
            } else {
                let _ = write!(line, " lease={lease}");
            }
        },
        |ledger| ledger.issue(stream, batch, range, (write, fill), moved, lease_opt, false),
    );
}

/// Fallible counterpart to [`issue`].
pub fn try_issue(
    stream: usize,
    range: Range,
    (write, fill): (bool, bool),
    moved: bool,
    lease: u64,
) -> crate::Result<()> {
    if !wants("issue") {
        return Ok(());
    }
    let batch = BATCH.with(Cell::get);
    let lease_opt = (lease != 0).then_some(lease);
    apply_model(
        "issue",
        |line| {
            let _ = write!(line, " s={stream:#x}");
            match batch {
                Some((rank, number)) => {
                    let _ = write!(line, " rank={rank} batch={number}");
                }
                None => line.push_str(" rank=- batch=0"),
            }
            let _ = write!(
                line,
                " range={range} w={} fill={} move={}",
                u8::from(write),
                u8::from(fill),
                u8::from(moved)
            );
            if lease == 0 {
                line.push_str(" lease=-");
            } else {
                let _ = write!(line, " lease={lease}");
            }
        },
        |ledger| ledger.issue(stream, batch, range, (write, fill), moved, lease_opt, false),
    )
}

/// Fallible batched counterpart to [`try_issue`]: records and checks all `ops` on `stream` for the
/// current thread's batch under one shared lock acquisition and one timestamp read.
pub fn try_issue_batch(stream: usize, ops: &[IssueOp]) -> crate::Result<()> {
    if ops.is_empty() {
        return Ok(());
    }
    let write_file = file_wants("issue");
    let run_ledger = ledger_enabled();
    if !write_file && !run_ledger {
        return Ok(());
    }
    let Some(trace) = trace() else {
        return Ok(());
    };
    let batch = BATCH.with(Cell::get);
    let mut trace = lock(trace);
    let trace = &mut *trace;
    if let Some(ledger) = trace.ledger.as_mut()
        && let Some(refusal) = ledger.take_pending_refusal()
    {
        return Err(crate::Error::Ledger(refusal));
    }
    if write_file && let Some(file) = trace.file.as_mut() {
        let t = now();
        let mut buf = String::with_capacity(ops.len().saturating_mul(96));
        for &IssueOp {
            range,
            write,
            fill,
            moved,
            lease,
        } in ops
        {
            let _ = write!(buf, "issue t={t} s={stream:#x}");
            match batch {
                Some((rank, number)) => {
                    let _ = write!(buf, " rank={rank} batch={number}");
                }
                None => buf.push_str(" rank=- batch=0"),
            }
            let _ = write!(
                buf,
                " range={range} w={} fill={} move={}",
                u8::from(write),
                u8::from(fill),
                u8::from(moved)
            );
            if lease == 0 {
                buf.push_str(" lease=-\n");
            } else {
                let _ = writeln!(buf, " lease={lease}");
            }
        }
        if let Err(error) = file.write_all(buf.as_bytes()) {
            eprintln!("the memory trace stopped: {error}");
        }
    }
    if let Some(ledger) = trace.ledger.as_mut() {
        ledger.issue_batch(stream, batch, ops)?;
    }
    Ok(())
}

/// States a point recorded on `stream`; returns its number (0 when neither trace nor ledger is
/// active).
pub fn record(stream: usize) -> u64 {
    if !wants("record") {
        return 0;
    }
    let point = fresh();
    apply_model_infallible(
        "record",
        |line| {
            let _ = write!(line, " s={stream:#x} p={point}");
        },
        |ledger| ledger.record(stream, point),
    );
    point
}

/// Fallible counterpart to [`record`].
pub fn try_record(stream: usize) -> crate::Result<u64> {
    if !wants("record") {
        return Ok(0);
    }
    let point = fresh();
    apply_model(
        "record",
        |line| {
            let _ = write!(line, " s={stream:#x} p={point}");
        },
        |ledger| ledger.record(stream, point),
    )?;
    Ok(point)
}

/// States that `stream` waits `point` (none for 0).
pub fn wait(stream: usize, point: u64) {
    if point == 0 {
        return;
    }
    apply_model_infallible(
        "wait",
        |line| {
            let _ = write!(line, " s={stream:#x} p={point}");
        },
        |ledger| ledger.wait(stream, point),
    );
}

/// Fallible counterpart to [`wait`]. Called after `cuStreamWaitEvent` succeeded on the device.
pub fn try_wait(stream: usize, point: u64) -> crate::Result<()> {
    if point == 0 {
        return Ok(());
    }
    apply_model_observed(
        "wait",
        |line| {
            let _ = write!(line, " s={stream:#x} p={point}");
        },
        |ledger| ledger.wait(stream, point),
    )
}

/// States that the host saw the device pass `point` (none for 0).
pub fn observe(point: u64) {
    if point == 0 {
        return;
    }
    apply_model_infallible(
        "observe",
        |line| {
            let _ = write!(line, " p={point}");
        },
        |ledger| ledger.observe(point),
    );
}

/// Fallible counterpart to [`observe`]. Called after `cuEventSynchronize` / `cuEventQuery`
/// observed `point` passed on the device.
pub fn try_observe(point: u64) -> crate::Result<()> {
    if point == 0 {
        return Ok(());
    }
    apply_model_observed(
        "observe",
        |line| {
            let _ = write!(line, " p={point}");
        },
        |ledger| ledger.observe(point),
    )
}

/// Forgets `point` in the live ledger once no handle can ever wait on or observe it again.
pub fn forget(point: u64) {
    if point == 0 || !ledger_enabled() {
        return;
    }
    let Some(trace) = trace() else {
        return;
    };
    let mut trace = lock(trace);
    if let Some(ledger) = trace.ledger.as_mut() {
        ledger.forget_point(point);
    }
}

/// Retires `point` in the live ledger when a reused `Event` overwrites its recorded point.
pub fn retire(point: u64) {
    if point == 0 || !ledger_enabled() {
        return;
    }
    let Some(trace) = trace() else {
        return;
    };
    let mut trace = lock(trace);
    if let Some(ledger) = trace.ledger.as_mut() {
        ledger.retire_point(point);
    }
}

/// States that `rank` ended every batch up to `batch`.
pub fn report(rank: Rank, batch: u64) {
    apply_model_infallible(
        "report",
        |line| {
            let _ = write!(line, " rank={rank} batch={batch}");
        },
        |ledger| ledger.report(rank, batch),
    );
}

/// Fallible counterpart to [`report`].
pub fn try_report(rank: Rank, batch: u64) -> crate::Result<()> {
    apply_model(
        "report",
        |line| {
            let _ = write!(line, " rank={rank} batch={batch}");
        },
        |ledger| ledger.report(rank, batch),
    )
}

/// States that `range` was mapped for a new holder. A range a pool gave out before and took back
/// without unmapping it (a freed block given out again) is stated unmapped first, so the model
/// checks that no lease of its previous holder lives.
pub fn map(range: Range) {
    let Range::Address(address) = range else {
        return;
    };
    let Some(trace) = trace() else {
        return;
    };
    let write_unmap = file_wants("unmap");
    let write_map = file_wants("map");
    let mut trace = lock(trace);
    if trace.mapped.get(&address) == Some(&Held::Retiring) {
        trace.mapped.insert(address, Held::Unmapped);
        if write_unmap && let Some(file) = trace.file.as_mut() {
            write_record(file, "unmap", |line| {
                let _ = write!(line, " range={range}");
            });
        }
    }
    trace.mapped.insert(address, Held::Owned);
    if write_map && let Some(file) = trace.file.as_mut() {
        write_record(file, "map", |line| {
            let _ = write!(line, " range={range}");
        });
    }
    if let Some(ledger) = trace.ledger.as_mut() {
        let result = ledger.map(range);
        ledger.note_infallible(result);
    }
}

/// States that page `range` was given to a new holder: its bytes are the previous holder's
/// until the new one writes them.
pub fn place(range: Range) {
    apply_model_infallible(
        "place",
        |line| {
            let _ = write!(line, " range={range}");
        },
        |ledger| ledger.place(range),
    );
}

/// Fallible counterpart to [`place`].
pub fn try_place(range: Range) -> crate::Result<()> {
    apply_model(
        "place",
        |line| {
            let _ = write!(line, " range={range}");
        },
        |ledger| ledger.place(range),
    )
}

/// Fallible batched counterpart to [`try_place`]: records and checks all page placements under one
/// shared lock acquisition and one timestamp read.
pub fn try_place_batch(ranges: &[Range]) -> crate::Result<()> {
    if ranges.is_empty() {
        return Ok(());
    }
    let write_file = file_wants("place");
    let run_ledger = ledger_enabled();
    if !write_file && !run_ledger {
        return Ok(());
    }
    let Some(trace) = trace() else {
        return Ok(());
    };
    let mut trace = lock(trace);
    let trace = &mut *trace;
    if let Some(ledger) = trace.ledger.as_mut()
        && let Some(refusal) = ledger.take_pending_refusal()
    {
        return Err(crate::Error::Ledger(refusal));
    }
    if write_file && let Some(file) = trace.file.as_mut() {
        let t = now();
        let mut buf = String::with_capacity(ranges.len().saturating_mul(48));
        for &range in ranges {
            let _ = writeln!(buf, "place t={t} range={range}");
        }
        if let Err(error) = file.write_all(buf.as_bytes()) {
            eprintln!("the memory trace stopped: {error}");
        }
    }
    if let Some(ledger) = trace.ledger.as_mut() {
        ledger.place_batch(ranges)?;
    }
    Ok(())
}

/// States that `range`'s owner gave it up; it stays mapped until [`unmap`]. A range given up
/// or unmapped already is not stated again.
pub fn release(range: Range) {
    let Range::Address(address) = range else {
        return;
    };
    let Some(trace) = trace() else {
        return;
    };
    let write_release = file_wants("release");
    let mut trace = lock(trace);
    if matches!(
        trace.mapped.get(&address),
        Some(Held::Retiring | Held::Unmapped)
    ) {
        return;
    }
    trace.mapped.insert(address, Held::Retiring);
    if write_release && let Some(file) = trace.file.as_mut() {
        write_record(file, "release", |line| {
            let _ = write!(line, " range={range}");
        });
    }
    if let Some(ledger) = trace.ledger.as_mut() {
        let result = ledger.release(range);
        ledger.note_infallible(result);
    }
}

/// States that `range` was unmapped because its owner dropped (a pool or a segmented mapping
/// torn down with what maps it): the tables that named it went with the owner, so no entry is
/// left to clear, but steps in flight must still have passed. A range unmapped already is not
/// stated again.
pub fn unmap_dropped(range: Range) {
    unmapped(range, true);
}

/// States that `range` was unmapped. A range unmapped already is not stated again.
pub fn unmap(range: Range) {
    unmapped(range, false);
}

/// Fallible counterpart to [`unmap`].
pub fn try_unmap(range: Range) -> crate::Result<()> {
    try_unmapped(range, false)
}

fn unmapped(range: Range, dropped: bool) {
    let Range::Address(address) = range else {
        return;
    };
    let Some(trace) = trace() else {
        return;
    };
    let write_unmap = file_wants("unmap");
    let mut trace = lock(trace);
    if trace.mapped.get(&address) == Some(&Held::Unmapped) {
        return;
    }
    trace.mapped.insert(address, Held::Unmapped);
    if write_unmap && let Some(file) = trace.file.as_mut() {
        write_record(file, "unmap", |line| {
            let _ = write!(line, " range={range}");
            if dropped {
                line.push_str(" drop=1");
            }
        });
    }
    if let Some(ledger) = trace.ledger.as_mut() {
        let result = ledger.unmap(range, dropped);
        ledger.note_infallible(result);
    }
}

fn try_unmapped(range: Range, dropped: bool) -> crate::Result<()> {
    let Range::Address(address) = range else {
        return Ok(());
    };
    let Some(trace) = trace() else {
        return Ok(());
    };
    let write_unmap = file_wants("unmap");
    let mut trace = lock(trace);
    if trace.mapped.get(&address) == Some(&Held::Unmapped) {
        return Ok(());
    }
    trace.mapped.insert(address, Held::Unmapped);
    if write_unmap && let Some(file) = trace.file.as_mut() {
        write_record(file, "unmap", |line| {
            let _ = write!(line, " range={range}");
            if dropped {
                line.push_str(" drop=1");
            }
        });
    }
    if let Some(ledger) = trace.ledger.as_mut() {
        let pending = ledger.take_pending_refusal();
        let result = ledger.unmap(range, dropped);
        if let Some(refusal) = pending {
            return Err(crate::Error::Ledger(refusal));
        }
        result?;
    }
    Ok(())
}

/// A lease of a directly addressed range's mapping, given back when dropped: what a holder of
/// work over the range keeps for as long as that work may run.
pub struct Lease {
    id: u64,
    /// The stream the holder's work runs on, for a lease given back only once the device passed
    /// that work ([`Lease::behind`]).
    behind: Option<crate::Stream>,
}

impl Lease {
    /// Takes a lease of `range` (none when neither trace nor ledger is active).
    pub fn grant(range: Range) -> Self {
        if !wants("grant") {
            return Self {
                id: 0,
                behind: None,
            };
        }
        let id = fresh();
        apply_model_infallible(
            "grant",
            |line| {
                let _ = write!(line, " l={id} range={range}");
            },
            |ledger| ledger.grant(id, range),
        );
        Self { id, behind: None }
    }

    /// This lease given back, when dropped, only once the device passed everything issued on
    /// `stream` by then: a point recorded there at the drop is observed on the reclaimer before
    /// the return is stated, as a captured graph's recording returns the leases of the memory it
    /// addresses only after its last replay.
    pub fn behind(self, stream: crate::Stream) -> Self {
        let mut lease = self;
        if lease.id != 0 {
            lease.behind = Some(stream);
        }
        lease
    }

    /// The lease's number, which a use holding it states (0 in an untraced process).
    pub fn id(&self) -> u64 {
        self.id
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if self.id == 0 {
            return;
        }
        let id = self.id;
        let give_back = move || {
            apply_model_infallible(
                "return",
                |line| {
                    let _ = write!(line, " l={id}");
                },
                |ledger| ledger.return_lease(id),
            );
        };
        let Some(stream) = self.behind.take() else {
            return give_back();
        };
        let point = crate::Event::new(crate::EventFlags::default());
        if point.record(&stream).is_err() {
            // A stream that takes no record never passes the holder's work: the lease stays out.
            return;
        }
        crate::reclaim::defer(move || {
            // A point the device never passes keeps the lease out, as its memory would be kept.
            point.synchronize()?;
            give_back();
            Ok(())
        });
    }
}
