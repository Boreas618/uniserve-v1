//! The memory trace: the device operations of a traced run, in the terms of the device
//! interface's model (`tools/verification/device`, `hlse_core::device::DeviceModel`).
//!
//! A run is traced when the process starts with `HLSE_MEMORY_TRACE` naming a directory:
//! the process appends one line per operation to `memory-<pid>-<start>.trace` there, through a
//! writer of its own that every thread shares, so the file's order is an order of the operations
//! every thread made. A process without the variable writes nothing and pays one load of a
//! cached flag per operation. The trace is a verification instrument of GPU suites, end-to-end
//! and live-matrix runs; serving does not trace. A serving deployment that states
//! `worker_config.device_check` runs the live ledger alone in its engine processes
//! ([`check_device_interface`]), which checks the same operations as they are made and reports what
//! it refused ([`conformance`]).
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
//! | `map`, `release`, `remap`, `unmap` | `range` (`bytes`, `access` on `map`/`remap`) | `range` was mapped (`rw`/`ro`/`guard`); its owner gave it up; its backing/access changed in place; it was unmapped |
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
use std::fmt::{self, Write as _};
use std::fs::{File, OpenOptions};
use std::io::{LineWriter, Write as _};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use hlse_core::regions::RegionAccess;

use crate::ledger::{DeviceMonitor, DeviceRuleError, MapState, Mode, RangeRegistry};
use crate::lock;

/// The variable that names the directory a traced process writes its trace into.
pub const DIRECTORY: &str = "HLSE_MEMORY_TRACE";

/// The variable that limits a trace to the record kinds it names, comma-separated (all when
/// unset): a diagnostic run that must disturb the process as little as possible keeps only the
/// layout records (`arena,spare,capture,captured,view`). A trace so limited is no run
/// `device-verify` can check.
pub const RECORDS: &str = "HLSE_MEMORY_TRACE_RECORDS";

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

struct Trace {
    file: Option<LineWriter<File>>,
    /// Single shared range and mapping-lifecycle registry owned by the process trace and borrowed
    /// by the live [`DeviceMonitor`], so file tracing works identically whether or not the ledger
    /// is enabled.
    ranges: RangeRegistry,
    /// Optional live device-interface ledger checked under the same lock as the trace file so the
    /// ledger and the trace observe the exact same cross-thread total order.
    ledger: Option<DeviceMonitor>,
}

impl Trace {
    fn new(file: Option<LineWriter<File>>, ledger: Option<DeviceMonitor>) -> Self {
        Self {
            file,
            ranges: RangeRegistry::new(),
            ledger,
        }
    }
}

fn access_label(access: RegionAccess) -> &'static str {
    match access {
        RegionAccess::ReadWrite => "rw",
        RegionAccess::ReadOnly => "ro",
        RegionAccess::Guard => "guard",
    }
}

struct ProcessTrace {
    file_active: AtomicBool,
    ledger_active: AtomicBool,
    /// True once any real device operation has executed while `ledger` was inactive.
    unchecked_ops: AtomicBool,
    state: Mutex<Trace>,
}

impl ProcessTrace {
    fn new(file: Option<LineWriter<File>>, ledger: Option<DeviceMonitor>) -> Self {
        let file_active = file.is_some();
        let ledger_active = ledger.is_some();
        Self {
            file_active: AtomicBool::new(file_active),
            ledger_active: AtomicBool::new(ledger_active),
            unchecked_ops: AtomicBool::new(false),
            state: Mutex::new(Trace::new(file, ledger)),
        }
    }

    /// Checks fast-path flags for a real device operation, marking `unchecked_ops` if the ledger
    /// is currently inactive so a subsequent `check_device_interface()` cannot silently start mid-
    /// stream with missing history.
    #[inline]
    fn begin_device_op(&self) -> (bool, bool) {
        let file = self.file_active.load(Ordering::Acquire);
        let ledger = self.ledger_active.load(Ordering::Acquire);
        if !ledger && !self.unchecked_ops.load(Ordering::Relaxed) {
            self.unchecked_ops.store(true, Ordering::Release);
        }
        (file, ledger)
    }

    /// Dynamically attaches a reporting [`DeviceMonitor`] unless real device operations have
    /// already executed without one.
    fn enable_device_check(&self) -> crate::Result<()> {
        let mut trace = lock(&self.state);
        if trace.ledger.is_some() {
            return Ok(());
        }
        if self.unchecked_ops.load(Ordering::Acquire) {
            return Err(crate::Error::invalid(
                "the device interface is checked from a process's first device operation on, \
                 which this process made already",
            ));
        }
        trace.ledger = Some(DeviceMonitor::live(Mode::Report));
        self.ledger_active.store(true, Ordering::Release);
        Ok(())
    }

    /// Writes `bytes` to `trace.file`; on the first I/O failure logs once and permanently
    /// disables file writing so stderr is never spammed on subsequent GPU operations.
    fn write_bytes(&self, trace: &mut Trace, bytes: &[u8]) {
        if let Some(file) = trace.file.as_mut()
            && let Err(error) = file.write_all(bytes)
        {
            eprintln!("the memory trace stopped: {error}");
            trace.file = None;
            self.file_active.store(false, Ordering::Release);
        }
    }
}

/// The process's trace and/or live ledger, initialized once on first use.
static PROCESS: OnceLock<ProcessTrace> = OnceLock::new();

/// The process's trace and/or live ledger, initialized once from process startup environment
/// variables; [`check_device_interface`] may subsequently attach a reporting ledger before the
/// first real device operation regardless of earlier queries (`enabled`, `wants`, `conformance`).
fn process() -> &'static ProcessTrace {
    PROCESS.get_or_init(|| {
        let trace_dir = std::env::var_os(DIRECTORY);
        let full_trace = trace_dir.is_some() && std::env::var_os(RECORDS).is_none();
        let ledger_env = std::env::var(crate::ledger::ENV).ok();
        let file = trace_dir.and_then(|dir| {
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
        // The environment's ledger enforces (a GPU suite's); a deployment's reports.
        let ledger = crate::ledger::parse_enabled(ledger_env.as_deref(), full_trace)
            .then(|| DeviceMonitor::live(Mode::Enforce));
        ProcessTrace::new(file, ledger)
    })
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| {
            u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
        })
}

/// Whether `kind` is checked by the live [`crate::ledger::DeviceMonitor`] (everything except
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
            | "remap"
            | "entry"
    )
}

/// Whether this process writes a memory trace file (`HLSE_MEMORY_TRACE`).
pub fn enabled() -> bool {
    process().file_active.load(Ordering::Acquire)
}

/// Whether the process-wide live [`crate::ledger::DeviceMonitor`] is active.
pub(crate) fn ledger_enabled() -> bool {
    process().ledger_active.load(Ordering::Acquire)
}

/// Checks every device operation of this process against the device interface's model from here
/// on, in a ledger that reports ([`crate::ledger::Mode::Report`]): what a deployment that states
/// `worker_config.device_check` asks of its engine processes. A ledger the environment activated
/// already (`HLSE_DEVICE_LEDGER`, a full `HLSE_MEMORY_TRACE`) stays the one that enforces.
///
/// The ledger interns streams, ranges and leases as it first sees them, so it knows the process's
/// device state only if it sees every operation: the call comes before the process's first
/// device operation (earlier non-mutating queries such as [`enabled`] or [`wants`] do not prevent
/// activating it).
///
/// # Errors
///
/// [`crate::Error::InvalidArgument`] when the process already made a device operation without a
/// ledger.
pub fn check_device_interface() -> crate::Result<()> {
    process().enable_device_check()
}

/// What one checker of the device interface found since the process started: the operations it
/// checked, those it refused, and the refused ones it keeps with their operations (the first
/// sixteen).
///
/// The counts only grow over the process's life, so each report states the checker's whole
/// record: a report that is lost, or a reader that starts after the process did (a daemon's next
/// image), loses nothing the next report states.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MonitorStats {
    /// The checker's name: `device_model` for the live ledger over the Verus `DeviceModel`,
    /// `permission_map` for the region permission map over the Verus `AddressSpace`.
    pub checker: &'static str,
    /// Operations checked since the process started.
    pub inputs: u64,
    /// Operations refused since the process started.
    pub refusals: u64,
    /// The refused operations kept, in the order they came.
    pub refused: Vec<Refused>,
}

/// How many refusals a checker keeps with their operation: the first ones, which name the defect;
/// the later ones are counted alone, since one defect on a serving path refuses again at every
/// step and a kept record of each would grow without bound.
pub const KEPT: usize = 16;

/// One refused operation a checker kept: the operation, the rule it broke, and its input in the
/// process's names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub operation: &'static str,
    pub rule: String,
    pub input: String,
}

/// Bounded refusal counter and first-[`KEPT`] diagnostic log shared by [`crate::regions`] and
/// [`DeviceMonitor`].
#[derive(Default)]
pub(crate) struct RefusalLog {
    total: u64,
    kept: Vec<Refused>,
}

impl RefusalLog {
    pub(crate) fn record(&mut self, operation: &'static str, rule: String, input: String) {
        self.total += 1;
        if self.kept.len() < KEPT {
            self.kept.push(Refused {
                operation,
                rule,
                input,
            });
        }
    }

    pub(crate) fn record_overflow(&mut self) {
        self.total += 1;
    }

    pub(crate) fn total(&self) -> u64 {
        self.total
    }

    pub(crate) fn kept(&self) -> &[Refused] {
        &self.kept
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        self.total = self.total.saturating_add(other.total);
        for entry in &other.kept {
            if self.kept.len() >= KEPT {
                break;
            }
            self.kept.push(entry.clone());
        }
    }
}

/// What each checker of this process's device interface found since the process started: the
/// region permission map, which is always on, and the live device ledger when the process checks
/// the device interface. The process's metrics report states it once a period.
pub fn conformance() -> Vec<MonitorStats> {
    let (inputs, refusals, refused) = crate::regions::conformance();
    let permissions = MonitorStats {
        checker: "permission_map",
        inputs,
        refusals,
        refused,
    };

    let Some(process) = PROCESS.get() else {
        return vec![permissions];
    };
    if !process.ledger_active.load(Ordering::Acquire) {
        return vec![permissions];
    }
    let trace = lock(&process.state);
    let Some(ledger) = trace.ledger.as_ref() else {
        return vec![permissions];
    };

    let device = MonitorStats {
        checker: "device_model",
        inputs: ledger.inputs(),
        refusals: ledger.refusals(),
        refused: ledger.kept().to_vec(),
    };
    vec![device, permissions]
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

fn write_record(
    process: &ProcessTrace,
    trace: &mut Trace,
    kind: &str,
    fields: impl FnOnce(&mut String),
) {
    if trace.file.is_none() {
        return;
    }
    let mut line = String::with_capacity(96);
    let _ = write!(line, "{kind} t={}", now());
    fields(&mut line);
    line.push('\n');
    process.write_bytes(trace, line.as_bytes());
}

/// Appends one file-only record of `kind` (diagnostic layout records ignored by the ledger).
fn append(kind: &str, fields: impl FnOnce(&mut Trace, &mut String)) {
    if !file_wants(kind) {
        return;
    }
    let process = process();
    let mut trace = lock(&process.state);
    if trace.file.is_none() {
        return;
    }
    let mut line = String::with_capacity(96);
    let _ = write!(line, "{kind} t={}", now());
    fields(&mut trace, &mut line);
    line.push('\n');
    process.write_bytes(&mut trace, line.as_bytes());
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
    op: impl FnOnce(&mut DeviceMonitor, &mut RangeRegistry) -> std::result::Result<(), DeviceRuleError>,
) -> crate::Result<()> {
    let process = process();
    let (file_active, run_ledger) = process.begin_device_op();
    let write_file = file_active && file_wants(kind);
    if !write_file && !run_ledger {
        return Ok(());
    }
    let mut trace = lock(&process.state);
    let trace = &mut *trace;
    let pending = trace
        .ledger
        .as_mut()
        .and_then(DeviceMonitor::take_pending_refusal);
    if pre_effect && let Some(refusal) = pending {
        return Err(crate::Error::Ledger(refusal));
    }
    if write_file {
        write_record(process, trace, kind, fields);
    }
    let Trace { ranges, ledger, .. } = trace;
    if let Some(ledger) = ledger.as_mut() {
        let result = op(ledger, ranges);
        let result = ledger.verdict(result);
        if let Some(refusal) = pending {
            return Err(crate::Error::Ledger(refusal));
        }
        result?;
    }
    Ok(())
}

/// Pre-effect fallible batch hook shared by [`try_entry_batch`], [`try_issue_batch`], and
/// [`try_place_batch`]: checks pending refusals, formats and writes all batch lines under one
/// timestamp and lock acquisition (stopping file writes on the first I/O error), and checks the
/// batch against the live ledger.
fn apply_checked_batch(
    kind: &str,
    format_batch: impl FnOnce(u64, &mut String),
    capacity_hint: usize,
    op: impl FnOnce(&mut DeviceMonitor, &mut RangeRegistry) -> std::result::Result<(), DeviceRuleError>,
) -> crate::Result<()> {
    let process = process();
    let (file_active, run_ledger) = process.begin_device_op();
    let write_file = file_active && file_wants(kind);
    if !write_file && !run_ledger {
        return Ok(());
    }
    let mut trace = lock(&process.state);
    let trace = &mut *trace;
    if let Some(ledger) = trace.ledger.as_mut()
        && let Some(refusal) = ledger.take_pending_refusal()
    {
        return Err(crate::Error::Ledger(refusal));
    }
    if write_file && trace.file.is_some() {
        let t = now();
        let mut buf = String::with_capacity(capacity_hint);
        format_batch(t, &mut buf);
        process.write_bytes(trace, buf.as_bytes());
    }
    let Trace { ranges, ledger, .. } = trace;
    if let Some(ledger) = ledger.as_mut() {
        let result = op(ledger, ranges);
        ledger.verdict(result)?;
    }
    Ok(())
}

/// Pre-effect fallible model hook (`pre_effect = true`).
fn apply_model(
    kind: &str,
    fields: impl FnOnce(&mut String),
    op: impl FnOnce(&mut DeviceMonitor, &mut RangeRegistry) -> std::result::Result<(), DeviceRuleError>,
) -> crate::Result<()> {
    apply_model_checked(kind, true, fields, op)
}

/// Post-effect fallible model hook (`pre_effect = false`).
fn apply_model_observed(
    kind: &str,
    fields: impl FnOnce(&mut String),
    op: impl FnOnce(&mut DeviceMonitor, &mut RangeRegistry) -> std::result::Result<(), DeviceRuleError>,
) -> crate::Result<()> {
    apply_model_checked(kind, false, fields, op)
}

/// Infallible counterpart to [`apply_model`]: records any refusal in the ledger's pending slot so
/// the next fallible device operation surfaces it.
fn apply_model_infallible(
    kind: &str,
    fields: impl FnOnce(&mut String),
    op: impl FnOnce(&mut DeviceMonitor, &mut RangeRegistry) -> std::result::Result<(), DeviceRuleError>,
) {
    let process = process();
    let (file_active, run_ledger) = process.begin_device_op();
    let write_file = file_active && file_wants(kind);
    if !write_file && !run_ledger {
        return;
    }
    let mut trace = lock(&process.state);
    if write_file {
        write_record(process, &mut trace, kind, fields);
    }
    let Trace { ranges, ledger, .. } = &mut *trace;
    if let Some(ledger) = ledger.as_mut() {
        let result = op(ledger, ranges);
        ledger.note_infallible(result);
    }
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
/// of `tokens` spare pages, or given up: segment `segment` of the arena's reservation on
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

/// Records and checks a batch of device-table entry writes (`entry`) under one shared lock
/// acquisition and one timestamp read.
pub fn try_entry_batch(stream: usize, arena: u64, entries: &[EntryWrite]) -> crate::Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    apply_checked_batch(
        "entry",
        |t, buf| {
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
        },
        entries.len().saturating_mul(80),
        |ledger, ranges| ledger.entry_batch(ranges, stream, arena, entries),
    )
}

/// Records and checks one table-reading forward step (`issue ... tables=1`) on `stream` over
/// `region`, holding `region`'s own traced lease.
pub fn try_step(stream: &crate::Stream, region: &crate::Lease) -> crate::Result<()> {
    let stream_raw = stream.raw();
    let range = Range::Address(region.raw_address());
    let lease = region.trace_id();
    let batch = BATCH.with(Cell::get);
    let op = IssueOp {
        range,
        write: true,
        fill: false,
        moved: false,
        lease,
    };
    apply_model(
        "issue",
        |line| {
            let _ = write!(line, " s={stream_raw:#x}");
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
        |ledger, ranges| ledger.issue(ranges, stream_raw, batch, op, true),
    )
}

/// Records and checks filling writes (`write=true, fill=true`) on `stream` for every non-empty
/// output lease produced by a kernel or graph forward step so subsequent D2H/D2D reads observe
/// them initialized under `DeviceModel` (`NoUninitRead`) while still enforcing `ReadOnly`,
/// `Guard`, `Lease`, `Order`, and `Unended`.
///
/// No-op when neither memory tracing nor the live device ledger wants `issue` records.
pub fn try_step_outputs(stream: &crate::Stream, outputs: &[&crate::Lease]) -> crate::Result<()> {
    try_step_outputs_raw(stream.raw(), outputs)
}

pub(crate) fn try_step_outputs_raw(
    stream_raw: usize,
    outputs: &[&crate::Lease],
) -> crate::Result<()> {
    if outputs.is_empty() || !wants("issue") {
        return Ok(());
    }
    let ops: Vec<IssueOp> = outputs
        .iter()
        .filter(|lease| lease.bytes() > 0 && lease.raw_address() != 0)
        .map(|lease| IssueOp {
            range: Range::Address(lease.raw_address()),
            write: true,
            fill: true,
            moved: false,
            lease: lease.trace_id(),
        })
        .collect();
    try_issue_batch(stream_raw, &ops)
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

/// Records and checks one non-table device use (`issue`) on `stream` over `range` with
/// `(write, fill)`, page-move flag `moved`, and traced `lease` (`0` for none).
pub fn try_issue(
    stream: usize,
    range: Range,
    (write, fill): (bool, bool),
    moved: bool,
    lease: u64,
) -> crate::Result<()> {
    let batch = BATCH.with(Cell::get);
    let op = IssueOp {
        range,
        write,
        fill,
        moved,
        lease,
    };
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
        |ledger, ranges| ledger.issue(ranges, stream, batch, op, false),
    )
}

/// Fallible batched counterpart to [`try_issue`]: records and checks all `ops` on `stream` for the
/// current thread's batch under one shared lock acquisition and one timestamp read.
pub fn try_issue_batch(stream: usize, ops: &[IssueOp]) -> crate::Result<()> {
    if ops.is_empty() {
        return Ok(());
    }
    let batch = BATCH.with(Cell::get);
    apply_checked_batch(
        "issue",
        |t, buf| {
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
        },
        ops.len().saturating_mul(96),
        |ledger, ranges| ledger.issue_batch(ranges, stream, batch, ops),
    )
}

/// Records and checks a fresh traced point (`record`) on `stream`, returning its point id (`0`
/// when neither trace nor ledger is active).
pub fn try_record(stream: usize) -> crate::Result<u64> {
    let process = process();
    let (file_active, run_ledger) = process.begin_device_op();
    if !(file_active && file_wants("record")) && !run_ledger {
        return Ok(0);
    }
    let point = fresh();
    apply_model(
        "record",
        |line| {
            let _ = write!(line, " s={stream:#x} p={point}");
        },
        |ledger, ranges| ledger.record(ranges, stream, point),
    )?;
    Ok(point)
}

/// Records and checks a stream wait (`wait`) on traced `point`, called after `cuStreamWaitEvent`
/// succeeded on the device.
pub fn try_wait(stream: usize, point: u64) -> crate::Result<()> {
    if point == 0 {
        return Ok(());
    }
    apply_model_observed(
        "wait",
        |line| {
            let _ = write!(line, " s={stream:#x} p={point}");
        },
        |ledger, ranges| ledger.wait(ranges, stream, point),
    )
}

/// Records and checks host observation (`observe`) of traced `point`, called after
/// `cuEventSynchronize` / `cuEventQuery` observed `point` passed on the device.
pub fn try_observe(point: u64) -> crate::Result<()> {
    if point == 0 {
        return Ok(());
    }
    apply_model_observed(
        "observe",
        |line| {
            let _ = write!(line, " p={point}");
        },
        |ledger, ranges| ledger.observe(ranges, point),
    )
}

/// Forgets `point` in the live ledger once no handle can ever wait on or observe it again.
pub fn forget(point: u64) {
    if point == 0 || !ledger_enabled() {
        return;
    }
    let mut trace = lock(&process().state);
    if let Some(ledger) = trace.ledger.as_mut() {
        ledger.forget_point(point);
    }
}

/// Retires `point` in the live ledger when a reused `Event` overwrites its recorded point.
pub fn retire(point: u64) {
    if point == 0 || !ledger_enabled() {
        return;
    }
    let mut trace = lock(&process().state);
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
        |ledger, ranges| ledger.report(ranges, rank, batch),
    );
}

/// Declares a guard VA region `[start, start + bytes)` recorded by [`crate::regions::Region::map`]
/// so the live ledger and offline traces enforce `Rule::Guard` on any access to it.
pub(crate) fn declare_guard(start: u64, bytes: u64) {
    let process = process();
    let file_active = process.file_active.load(Ordering::Acquire);
    let run_ledger = process.ledger_active.load(Ordering::Acquire);
    if !file_active && !run_ledger {
        return;
    }
    let write_map = file_active && file_wants("map");
    let mut trace = lock(&process.state);
    if write_map {
        write_record(process, &mut trace, "map", |line| {
            let _ = write!(
                line,
                " range={} bytes={bytes} access=guard",
                Range::Address(start)
            );
        });
    }
    let Trace { ranges, ledger, .. } = &mut *trace;
    if let Some(ledger) = ledger.as_mut() {
        let result = ledger.declare_guard(ranges, start, bytes);
        ledger.note_infallible(result);
    } else {
        ranges.clear_unmapped(start);
        ranges.insert_span(start, bytes, RegionAccess::Guard);
    }
}

/// Notifies the trace and live ledger that [`crate::regions::Region::rebind_many`] changed the
/// access permission of `[start, start + bytes)` to `access` under `Quiet`.
pub(crate) fn on_region_rebind(start: u64, bytes: u64, access: RegionAccess) {
    let process = process();
    let file_active = process.file_active.load(Ordering::Acquire);
    let run_ledger = process.ledger_active.load(Ordering::Acquire);
    if !file_active && !run_ledger {
        return;
    }
    let write_remap = file_active && file_wants("remap");
    let mut trace = lock(&process.state);
    // Regions whose protection changed via `Region::rebind_many` (such as
    // `DeviceAllocation::protect` or `PeerMapping::protect`) do not emit a separate `trace::remap`
    // call: emit one here when the region span has tracked addresses.
    let emit_rebind_remap = write_remap
        && trace
            .ranges
            .has_direct_in(start, start.saturating_add(bytes));
    if emit_rebind_remap {
        write_record(process, &mut trace, "remap", |line| {
            let _ = write!(
                line,
                " range={} bytes={bytes} access={}",
                Range::Address(start),
                access_label(access)
            );
        });
    }
    let Trace { ranges, ledger, .. } = &mut *trace;
    if let Some(ledger) = ledger.as_mut() {
        let result = ledger.on_region_rebind(ranges, start, bytes, access);
        ledger.note_infallible(result);
    } else {
        ranges.insert_span(start, bytes, access);
    }
}

/// Notifies the trace and live ledger that [`crate::regions::Region`] unmapped
/// `[start, start + bytes)` with `access`.
pub(crate) fn on_region_unmap(start: u64, bytes: u64, access: RegionAccess) {
    let process = process();
    let file_active = process.file_active.load(Ordering::Acquire);
    let run_ledger = process.ledger_active.load(Ordering::Acquire);
    if !file_active && !run_ledger {
        return;
    }
    let write_unmap = access == RegionAccess::Guard && file_active && file_wants("unmap");
    let mut trace = lock(&process.state);
    if write_unmap {
        write_record(process, &mut trace, "unmap", |line| {
            let _ = write!(line, " range={}", Range::Address(start));
        });
    }
    let Trace { ranges, ledger, .. } = &mut *trace;
    if let Some(ledger) = ledger.as_mut() {
        let result = ledger.on_region_unmap(ranges, start, bytes, access);
        ledger.note_infallible(result);
    } else {
        ranges.remove_span(start);
    }
}

/// States that `range` was mapped for a new holder, resolving its span and access permission from
/// the live region permission map (`crate::regions`) when present.
pub fn map(range: Range) {
    let Range::Address(address) = range else {
        return;
    };
    let (bytes, access) = match crate::regions::lookup(address) {
        Some((start, span_bytes, access)) => {
            (if start == address { span_bytes } else { 0 }, access)
        }
        None => (0, RegionAccess::ReadWrite),
    };
    map_range(range, bytes, access);
}

/// States that `range` spanning `bytes` with `access` was mapped for a new holder (used by
/// allocation owners such as `PinnedBuffer`, `HostRegistration`, `PrivateAllocation`, and
/// `VirtualRange` that know their exact span and access permission directly).
pub(crate) fn map_range(range: Range, bytes: u64, access: RegionAccess) {
    let Range::Address(address) = range else {
        return;
    };
    let process = process();
    let (file_active, run_ledger) = process.begin_device_op();
    if !file_active && !run_ledger {
        return;
    }
    let write_unmap = file_active && file_wants("unmap");
    let write_map = file_active && file_wants("map");
    let mut trace = lock(&process.state);
    let was_retiring = trace.ranges.mapping_state(address) == Some(MapState::Retiring);
    if was_retiring && write_unmap {
        write_record(process, &mut trace, "unmap", |line| {
            let _ = write!(line, " range={range}");
        });
    }
    if write_map {
        write_record(process, &mut trace, "map", |line| {
            let _ = write!(line, " range={range}");
            if bytes > 0 {
                let _ = write!(line, " bytes={bytes}");
            }
            let _ = write!(line, " access={}", access_label(access));
        });
    }
    let Trace { ranges, ledger, .. } = &mut *trace;
    if let Some(ledger) = ledger.as_mut() {
        let result = ledger.map_with(ranges, range, bytes, access);
        ledger.note_infallible(result);
    } else {
        if was_retiring {
            ranges.mark_unmapped(address);
        }
        ranges.clear_unmapped(address);
        ranges.set_mapping(address, MapState::Owned);
        if bytes > 0 {
            ranges.insert_span(address, bytes, access);
        }
    }
}

/// Records and checks a batch of page placements (`place`) under one shared lock acquisition and
/// one timestamp read.
pub fn try_place_batch(ranges: &[Range]) -> crate::Result<()> {
    if ranges.is_empty() {
        return Ok(());
    }
    apply_checked_batch(
        "place",
        |t, buf| {
            for &range in ranges {
                let _ = writeln!(buf, "place t={t} range={range}");
            }
        },
        ranges.len().saturating_mul(48),
        |ledger, registry| ledger.place_batch(registry, ranges),
    )
}

/// States that `range`'s owner gave it up; it stays mapped until [`unmap`]. A range given up
/// or unmapped already is not stated again.
pub fn release(range: Range) {
    let Range::Address(address) = range else {
        return;
    };
    let process = process();
    let (file_active, run_ledger) = process.begin_device_op();
    if !file_active && !run_ledger {
        return;
    }
    let write_release = file_active && file_wants("release");
    let mut trace = lock(&process.state);
    if trace.ranges.mapping_state(address) == Some(MapState::Retiring)
        || trace.ranges.is_unmapped(address)
    {
        return;
    }
    if write_release {
        write_record(process, &mut trace, "release", |line| {
            let _ = write!(line, " range={range}");
        });
    }
    let Trace { ranges, ledger, .. } = &mut *trace;
    if let Some(ledger) = ledger.as_mut() {
        let result = ledger.release(ranges, range);
        ledger.note_infallible(result);
    } else {
        ranges.set_mapping(address, MapState::Retiring);
    }
}

/// States that the owner of directly addressed `range` replaced its backing in place, at
/// unchanged addresses and with its contents carried over (a graph pool's suspend or restore, an
/// expert weight rebind). The ledger refuses it (`Rule::Unended`) while a use of the range is not
/// observed ended; leases of the range stay live across it.
pub fn remap(range: Range) {
    let Range::Address(address) = range else {
        return;
    };
    let region_info = crate::regions::lookup(address);
    let (bytes, access) = match region_info {
        Some((start, span_bytes, access)) => {
            (if start == address { span_bytes } else { 0 }, Some(access))
        }
        None => (0, None),
    };
    apply_model_infallible(
        "remap",
        |line| {
            let _ = write!(line, " range={range}");
            if bytes > 0 {
                let _ = write!(line, " bytes={bytes}");
            }
            if let Some(access) = access {
                let _ = write!(line, " access={}", access_label(access));
            }
        },
        |ledger, ranges| match access {
            Some(access) => ledger.remap_with(ranges, range, bytes, access),
            None => ledger.remap(ranges, range),
        },
    );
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

fn unmapped(range: Range, dropped: bool) {
    let Range::Address(address) = range else {
        return;
    };
    let process = process();
    let (file_active, run_ledger) = process.begin_device_op();
    if !file_active && !run_ledger {
        return;
    }
    let write_unmap = file_active && file_wants("unmap");
    let mut trace = lock(&process.state);
    if trace.ranges.is_unmapped(address) {
        return;
    }
    if write_unmap {
        write_record(process, &mut trace, "unmap", |line| {
            let _ = write!(line, " range={range}");
            if dropped {
                line.push_str(" drop=1");
            }
        });
    }
    let Trace { ranges, ledger, .. } = &mut *trace;
    if let Some(ledger) = ledger.as_mut() {
        let result = ledger.unmap(ranges, range, dropped);
        ledger.note_infallible(result);
    } else {
        ranges.remove_span(address);
        ranges.mark_unmapped(address);
    }
}

/// A traced lease handle bound inside a [`crate::Lease`], returned to the trace/ledger strictly
/// before the lease's backing owner drops and unmaps its mapping.
pub(crate) struct TraceId {
    id: u64,
}

impl TraceId {
    /// Takes a trace lease of `range` (no-op id 0 when neither trace nor ledger is active).
    pub(crate) fn grant(range: Range) -> Self {
        let process = process();
        let (file_active, run_ledger) = process.begin_device_op();
        if !(file_active && file_wants("grant")) && !run_ledger {
            return Self { id: 0 };
        }
        let id = fresh();
        apply_model_infallible(
            "grant",
            |line| {
                let _ = write!(line, " l={id} range={range}");
            },
            |ledger, ranges| ledger.grant(ranges, id, range),
        );
        Self { id }
    }

    /// The lease's number, which a use holding it states (0 in an untraced process).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }
}

fn return_trace_lease(id: u64) {
    apply_model_infallible(
        "return",
        |line| {
            let _ = write!(line, " l={id}");
        },
        |ledger, ranges| ledger.return_lease(ranges, id),
    );
}

impl Drop for TraceId {
    fn drop(&mut self) {
        if self.id == 0 || crate::reclaim::discarding() {
            return;
        }
        return_trace_lease(self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enable_device_check_attaches_after_queries_and_rejects_after_unchecked_ops() {
        let pt = ProcessTrace::new(None, None);
        assert!(!pt.ledger_active.load(Ordering::Acquire));
        // Benign queries (equivalent to `enabled()` / `wants()`) do not set `unchecked_ops`, so
        // `enable_device_check()` attaches a reporting ledger dynamically.
        assert!(pt.enable_device_check().is_ok());
        assert!(pt.ledger_active.load(Ordering::Acquire));
        // Calling a second time is idempotent.
        assert!(pt.enable_device_check().is_ok());

        // Once a real device op executes without a ledger, `enable_device_check()` refuses.
        let late = ProcessTrace::new(None, None);
        let (file, ledger) = late.begin_device_op();
        assert!(!file && !ledger);
        assert!(late.enable_device_check().is_err());
        assert!(!late.ledger_active.load(Ordering::Acquire));
    }

    #[test]
    fn trace_write_error_stops_file_output_permanently_and_mapped_stays_bounded() {
        // Open `/dev/null` read-only so `write_all` deterministically returns EBADF.
        let ro = File::open("/dev/null").expect("open /dev/null read-only");
        let pt = ProcessTrace::new(Some(LineWriter::new(ro)), None);
        assert!(pt.file_active.load(Ordering::Acquire));
        {
            let mut trace = lock(&pt.state);
            pt.write_bytes(&mut trace, b"issue t=1\n");
            assert!(
                trace.file.is_none(),
                "write failure must clear `trace.file` to stop repeated stderr output"
            );
        }
        assert!(!pt.file_active.load(Ordering::Acquire));

        // 10,000 map/release/unmap cycles must bound `mapped` and `unmapped_set` in the shared
        // `RangeRegistry`.
        let mut trace = Trace::new(None, None);
        for i in 0..10_000u64 {
            let addr = 0x1000_0000 + i * 0x1000;
            trace.ranges.clear_unmapped(addr);
            trace.ranges.set_mapping(addr, MapState::Owned);
            trace.ranges.set_mapping(addr, MapState::Retiring);
            trace.ranges.mark_unmapped(addr);
        }
        assert!(trace.ranges.mapped_is_empty());
        assert_eq!(
            trace.ranges.tombstone_counts(),
            (
                crate::ledger::MAX_UNMAPPED_TOMBSTONES,
                crate::ledger::MAX_UNMAPPED_TOMBSTONES
            )
        );
    }

    /// Child helper invoked by [`step_outputs_under_live_device_ledger`] with
    /// `HLSE_DEVICE_LEDGER=1` (pure CPU, zero GPU opened).
    #[test]
    #[ignore = "[hw:helper] child helper invoked by step_outputs_under_live_device_ledger"]
    fn step_outputs_live_device_ledger_child() {
        if std::env::var("HLSE_TEST_STEP_OUTPUTS_LEDGER_CHILD").as_deref() != Ok("1") {
            return;
        }
        use crate::ledger::{DeviceRuleError, Rule};
        use crate::regions::RegionAccess;
        use crate::{DevicePtr, DeviceRange, Error, Lease};
        use std::sync::Arc;

        let stream_raw = 0x9999_0001usize;
        let region_base = 0x4468_0000_0000_u64;
        let region_bytes = 0x20_0000_usize;
        let out_offset = 0xd1300_u64;
        let out_bytes = 4096_u64;
        let owner = Arc::new(());

        map_range(
            Range::Address(region_base),
            region_bytes as u64,
            RegionAccess::ReadWrite,
        );
        // SAFETY: synthetic pure-CPU device range; never dereferenced.
        let region = unsafe {
            Lease::new(
                Arc::clone(&owner),
                DeviceRange::new(DevicePtr::from_address(region_base), region_bytes),
            )
        };
        let out_a = region
            .narrow(region_base + out_offset, out_bytes)
            .expect("narrow output sub-slice");

        // 1. Reading the output sub-slice before declaring the forward's output write refuses
        //    `Rule::Unwritten`.
        let err = try_issue(
            stream_raw,
            Range::Address(region_base + out_offset),
            (false, false),
            false,
            out_a.trace_id(),
        )
        .expect_err("unwritten output sub-slice read must refuse Unwritten");
        assert!(matches!(
            err,
            Error::Ledger(DeviceRuleError {
                op: "issue",
                rule: Rule::Unwritten,
            })
        ));

        // 2. Declaring the forward's output write via `try_step_outputs_raw` followed by a D2H
        //    read on the same stream passes with 0 refusals.
        try_step_outputs_raw(stream_raw, &[&out_a]).expect("step output write must pass");
        let read_lease = region
            .narrow(region_base + out_offset, out_bytes)
            .expect("readback lease");
        try_issue(
            stream_raw,
            Range::Address(region_base + out_offset),
            (false, false),
            false,
            read_lease.trace_id(),
        )
        .expect("D2H read after try_step_outputs must pass");

        let point = try_record(stream_raw).expect("record point");
        try_observe(point).expect("observe point");
        drop(read_lease);
        drop(out_a);
        drop(region);
        release(Range::Address(region_base));
        unmap(Range::Address(region_base));

        // 3. `try_step_outputs_raw` must STILL refuse writes into `ReadOnly` regions.
        let ro_base = 0x4469_0000_0000_u64;
        map_range(Range::Address(ro_base), 0x10000, RegionAccess::ReadOnly);
        // SAFETY: synthetic pure-CPU device range; never dereferenced.
        let ro_lease = unsafe {
            Lease::new(
                Arc::clone(&owner),
                DeviceRange::new(DevicePtr::from_address(ro_base), 0x10000),
            )
        };
        let ro_err = try_step_outputs_raw(stream_raw, &[&ro_lease])
            .expect_err("try_step_outputs into ReadOnly region must refuse ReadOnly");
        assert!(matches!(
            ro_err,
            Error::Ledger(DeviceRuleError {
                op: "issue",
                rule: Rule::ReadOnly,
            })
        ));
        drop(ro_lease);
        release(Range::Address(ro_base));
        unmap(Range::Address(ro_base));
        try_record(stream_raw).expect("clean teardown leaves zero pending refusals");
    }

    #[test]
    fn step_outputs_under_live_device_ledger() {
        let exe = std::env::current_exe().expect("current test binary");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "trace::tests::step_outputs_live_device_ledger_child",
                "--ignored",
                "--nocapture",
            ])
            .env(crate::ledger::ENV, "1")
            .env("HLSE_TEST_STEP_OUTPUTS_LEDGER_CHILD", "1")
            .status()
            .expect("spawn step_outputs live ledger child");
        assert!(
            status.success(),
            "step_outputs_live_device_ledger_child failed: {status}"
        );
    }
}
