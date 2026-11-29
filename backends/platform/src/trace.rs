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
    /// A page of the buffer pool's memory `arena`, starting at byte `offset` of it.
    Page { arena: u32, offset: u64 },
    /// A directly addressed range, by its first device address.
    Address(u64),
}

impl fmt::Display for Range {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Page { arena, offset } => write!(formatter, "page:{arena}:{offset}"),
            Self::Address(address) => write!(formatter, "addr:{address:#x}"),
        }
    }
}

/// A rank whose batches are numbered: the process's numbering of its batches (`instance`, one
/// per worker group's sequences), its worker group and its place in it. Named
/// `<instance>:<group>.<rank>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    file: LineWriter<File>,
    /// The directly addressed ranges stated mapped and not unmapped.
    mapped: HashMap<u64, Held>,
}

/// The process's trace, opened at its first record: `None` for an untraced process, or when the
/// file could not be opened.
fn trace() -> Option<&'static Mutex<Trace>> {
    static TRACE: OnceLock<Option<Mutex<Trace>>> = OnceLock::new();
    TRACE
        .get_or_init(|| {
            let directory = PathBuf::from(std::env::var_os(DIRECTORY)?);
            let start = now();
            let path = directory.join(format!("memory-{}-{start}.trace", std::process::id()));
            let opened = std::fs::create_dir_all(&directory)
                .and_then(|()| OpenOptions::new().create(true).append(true).open(&path));
            match opened {
                Ok(file) => Some(Mutex::new(Trace {
                    file: LineWriter::new(file),
                    mapped: HashMap::new(),
                })),
                Err(error) => {
                    // A trace that cannot be written stops the trace, not the run.
                    eprintln!(
                        "the memory trace {} cannot be written: {error}",
                        path.display()
                    );
                    None
                }
            }
        })
        .as_ref()
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| {
            u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
        })
}

/// Whether this process traces.
pub fn enabled() -> bool {
    trace().is_some()
}

/// Whether this process traces records of `kind` ([`RECORDS`]).
pub fn wants(kind: &str) -> bool {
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

/// Appends one record of `kind`, whose fields `fields` writes, under the trace's lock, which
/// also guards the ranges' state a mapping's record keeps.
fn append(kind: &str, fields: impl FnOnce(&mut Trace, &mut String)) {
    if !wants(kind) {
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
    if let Err(error) = trace.file.write_all(line.as_bytes()) {
        eprintln!("the memory trace stopped: {error}");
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
    append("entry", |_, line| {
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
    });
}

/// States a step enqueued on `stream` that reads the device tables written on it (a forward of
/// a runner over its region `range`, holding `lease`), for the thread's batch.
pub fn step(stream: usize, range: Range, lease: u64) {
    if !wants("issue") {
        return;
    }
    let batch = BATCH.with(Cell::get);
    append("issue", |_, line| {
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
    });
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
    if !enabled() {
        return;
    }
    let batch = BATCH.with(Cell::get);
    append("issue", |_, line| {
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
    });
}

/// States a point recorded on `stream`; returns its number (0 in an untraced process).
pub fn record(stream: usize) -> u64 {
    if !enabled() {
        return 0;
    }
    let point = fresh();
    append("record", |_, line| {
        let _ = write!(line, " s={stream:#x} p={point}");
    });
    point
}

/// States that `stream` waits `point` (none for 0).
pub fn wait(stream: usize, point: u64) {
    if point == 0 {
        return;
    }
    append("wait", |_, line| {
        let _ = write!(line, " s={stream:#x} p={point}");
    });
}

/// States that the host saw the device pass `point` (none for 0).
pub fn observe(point: u64) {
    if point == 0 {
        return;
    }
    append("observe", |_, line| {
        let _ = write!(line, " p={point}");
    });
}

/// States that `rank` ended every batch up to `batch`.
pub fn report(rank: Rank, batch: u64) {
    append("report", |_, line| {
        let _ = write!(line, " rank={rank} batch={batch}");
    });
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
    let retiring = lock(trace).mapped.get(&address) == Some(&Held::Retiring);
    if retiring {
        unmap(range);
    }
    append("map", |trace, line| {
        trace.mapped.insert(address, Held::Owned);
        let _ = write!(line, " range={range}");
    });
}

/// States that page `range` was given to a new holder: its bytes are the previous holder's
/// until the new one writes them.
pub fn place(range: Range) {
    append("place", |_, line| {
        let _ = write!(line, " range={range}");
    });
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
    let held = lock(trace).mapped.get(&address).copied();
    if matches!(held, Some(Held::Retiring | Held::Unmapped)) {
        return;
    }
    append("release", |trace, line| {
        trace.mapped.insert(address, Held::Retiring);
        let _ = write!(line, " range={range}");
    });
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
    let Some(trace) = trace() else {
        return;
    };
    if lock(trace).mapped.get(&address) == Some(&Held::Unmapped) {
        return;
    }
    append("unmap", |trace, line| {
        trace.mapped.insert(address, Held::Unmapped);
        let _ = write!(line, " range={range}");
        if dropped {
            line.push_str(" drop=1");
        }
    });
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
    /// Takes a lease of `range` (none in an untraced process).
    pub fn grant(range: Range) -> Self {
        if !enabled() {
            return Self {
                id: 0,
                behind: None,
            };
        }
        let id = fresh();
        append("grant", |_, line| {
            let _ = write!(line, " l={id} range={range}");
        });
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
            append("return", |_, line| {
                let _ = write!(line, " l={id}");
            });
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
