//! The device time of registered streams, from CUPTI's activity records.
//!
//! [`StreamActivity::start`] enables, on the process's subscription
//! ([`super::subscriber`]), CUPTI's records of kernels
//! (`CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL`), copies (`MEMCPY`, and
//! `MEMCPY2` for peer copies) and fills (`MEMSET`), and registers the
//! streams to account by name. A graph launch is one record of CUPTI's
//! graph-level kind (`GRAPH_TRACE`), which the recording holds enabled, and
//! whose interval is accounted the same way: recording each of a graph's
//! nodes instead costs every kernel timestamps, 11% of a Qwen3-30B-A3B decode
//! step on GB200, which an always-on counter cannot pay. A recording started
//! without it records a graph's nodes ([`hold_graph_trace`]).
//! The device timestamps each operation's start and end, and CUPTI collects
//! the records in buffers, which the subscription's flush thread has CUPTI
//! deliver every [`FLUSH_PERIOD`]; the delivery merges each registered
//! stream's operations into the union of their intervals. Records of other
//! streams are ignored.
//!
//! A stream's `busy` time is the length of that union: operations that
//! overlap (concurrent nodes of one graph) count once. Its `gap` time is the
//! rest of the span from its first operation to its latest end: the time
//! the stream had nothing to run,
//! whether it waited for the host, for another stream's event or for any
//! work at all. Idle time after the latest end is counted once the next
//! operation arrives.
//!
//! CUPTI does not deliver records in device order: a buffer is delivered
//! only once every record in it completed, so a later buffer can arrive
//! first. The union therefore keeps the last [`RETAINED_NS`] of device time
//! behind the stream's latest end, and a record arriving within that much of
//! the records delivered before it merges exactly. The part of a record that
//! starts before the retained time cannot be merged; it is counted as the
//! stream's `late` time, neither busy nor withdrawn from gap. A record that
//! fills a gap after it was reported lowers the stream's gap below what was
//! reported; the reported gap never decreases, and grows again once the
//! stream's gap exceeds it.
//!
//! [`take`] reads the time accumulated since the last take from atomics the
//! delivery callback publishes, so it never waits for the callback.
//!
//! [`record_kernels`] has the delivery also write every kernel record, of
//! any stream, to a file: one line per kernel with its device interval, its
//! stream and the graph launch and node it ran in. While graph launches are
//! recorded whole a graph's kernels have no record of their own, so a reader
//! of a step's kernels gives up the whole-graph record first
//! ([`hold_graph_trace`]).

use std::collections::{BTreeMap, HashMap};
use std::ffi::CStr;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use super::cupti;
pub use super::subscriber::FLUSH_PERIOD;
use super::subscriber::{self, GRAPH_TRACE};
use crate::sys::cupti as sys;
use crate::{Error, Result, Stream, lock};

/// How much device time behind a stream's latest end its union keeps for
/// records that arrive out of order, in nanoseconds.
pub const RETAINED_NS: u64 = 2_000_000_000;

/// The `CUpti_ActivityKind` values enabled by [`StreamActivity`].
///
/// Record fields are read directly through the bindgen-generated CUPTI 13 structs
/// (`CUpti_ActivityKernel10`, `CUpti_ActivityMemcpy6`, `CUpti_ActivityMemcpyPtoP4`,
/// `CUpti_ActivityMemset4`, `CUpti_ActivityGraphTrace2`), which embed compile-time
/// `size_of!`/`align_of!`/`offset_of!` assertions from the official headers.
const KINDS: &[u32] = &[
    sys::CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
    sys::CUPTI_ACTIVITY_KIND_MEMCPY,
    sys::CUPTI_ACTIVITY_KIND_MEMCPY2,
    sys::CUPTI_ACTIVITY_KIND_MEMSET,
];

/// The time of one stream that the delivery callback publishes, in whole
/// microseconds since the stream was registered, and what [`take`] took of
/// it.
#[derive(Default)]
struct Counters {
    busy_us: AtomicU64,
    gap_us: AtomicU64,
    late_us: AtomicU64,
    taken: [AtomicU64; 3],
}

/// One registered stream's union of operation intervals, which only the
/// delivery callback changes.
struct Timeline {
    counters: Arc<Counters>,
    /// The merged intervals of the retained time, start to end in CUPTI
    /// nanoseconds: disjoint and not adjacent.
    intervals: BTreeMap<u64, u64>,
    /// Intervals that ended before this were dropped; record time before it
    /// is late.
    retained_from: u64,
    /// The span of the stream's operations so far, once it has one.
    span: Option<(u64, u64)>,
    busy_ns: u64,
    late_ns: u64,
    /// The largest gap reported, which the reported gap never falls below.
    gap_ns: u64,
}

impl Timeline {
    fn new(counters: Arc<Counters>) -> Self {
        Self {
            counters,
            intervals: BTreeMap::new(),
            retained_from: 0,
            span: None,
            busy_ns: 0,
            late_ns: 0,
            gap_ns: 0,
        }
    }

    /// Merge one operation's interval `[start, end)` into the union.
    fn add(&mut self, mut start: u64, end: u64) {
        if start < self.retained_from {
            let merged_from = end.min(self.retained_from);
            self.late_ns += merged_from - start;
            start = merged_from;
        }
        if end <= start {
            return;
        }

        self.span = Some(match self.span {
            Some((first, latest)) => (first.min(start), latest.max(end)),
            None => (start, end),
        });

        // Remove every stored interval that overlaps or touches
        // `[start, end)`, searching back from the last one starting at or
        // before `end`, and store their union with it. Stored intervals are
        // disjoint, so only those overlap the merged interval.
        let (mut merged_start, mut merged_end, mut covered) = (start, end, 0);
        while let Some((&first, &last)) = self.intervals.range(..=end).next_back() {
            if last < start {
                break;
            }
            self.intervals.remove(&first);
            covered += last.min(end).saturating_sub(first.max(start));
            merged_start = merged_start.min(first);
            merged_end = merged_end.max(last);
        }
        self.intervals.insert(merged_start, merged_end);
        self.busy_ns += (end - start).saturating_sub(covered);

        if let Some((first, latest)) = self.span {
            let gap = (latest - first).saturating_sub(self.busy_ns);
            self.gap_ns = self.gap_ns.max(gap);
        }
    }

    /// Drop the intervals that ended more than [`RETAINED_NS`] before the
    /// latest end, and publish the stream's time.
    fn publish(&mut self) {
        if let Some((_, latest)) = self.span {
            let retained_from = latest.saturating_sub(RETAINED_NS);
            if retained_from > self.retained_from {
                let mut kept = self.intervals.split_off(&retained_from);
                // The last dropped interval may reach into the retained time.
                if let Some((first, last)) = self.intervals.pop_last()
                    && last > retained_from
                {
                    kept.insert(first, last);
                }
                self.intervals = kept;
                self.retained_from = retained_from;
            }
        }
        let counters = &self.counters;
        counters
            .busy_us
            .store(self.busy_ns / 1000, Ordering::Release);
        counters.gap_us.store(self.gap_ns / 1000, Ordering::Release);
        counters
            .late_us
            .store(self.late_ns / 1000, Ordering::Release);
    }
}

/// The registered streams' timelines by CUPTI context and stream id, while
/// a [`StreamActivity`] records.
static TIMELINES: Mutex<Option<HashMap<(u32, u32), Timeline>>> = Mutex::new(None);

/// The registered streams' counters by name, which [`take`] reads; they
/// stay readable after the recording stops, until the next start.
static STREAMS: Mutex<Vec<(String, Arc<Counters>)>> = Mutex::new(Vec::new());

/// Whether a [`StreamActivity`] records.
static RECORDING: AtomicBool = AtomicBool::new(false);

/// The time one stream accumulated since the last [`take`], in whole
/// microseconds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamTime {
    /// The name the stream was registered under.
    pub name: String,
    pub busy_us: u64,
    pub gap_us: u64,
    pub late_us: u64,
}

/// What [`take`] returns.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Taken {
    /// Every registered stream, in registration order.
    pub streams: Vec<StreamTime>,
    /// Activity records CUPTI dropped for lack of buffer space: their
    /// operations are missing from every stream's time.
    pub dropped_records: u64,
}

/// The time the registered streams accumulated since the last take. Reads
/// atomics only; the callback that merges records is never waited for.
pub fn take() -> Taken {
    let streams = lock(&STREAMS)
        .iter()
        .map(|(name, counters)| {
            let [busy, gap, late] = &counters.taken;
            StreamTime {
                name: name.clone(),
                busy_us: delta(&counters.busy_us, busy),
                gap_us: delta(&counters.gap_us, gap),
                late_us: delta(&counters.late_us, late),
            }
        })
        .collect();
    Taken {
        streams,
        dropped_records: subscriber::take_dropped(),
    }
}

/// The growth of the monotonic `total` since `taken`, which it then marks
/// as taken; concurrent takes count each part once.
fn delta(total: &AtomicU64, taken: &AtomicU64) -> u64 {
    let now = total.load(Ordering::Acquire);
    now.saturating_sub(taken.fetch_max(now, Ordering::AcqRel))
}

/// Whether the recording holds `GRAPH_TRACE` enabled now, serialized by a mutex
/// so concurrent callers cannot race and double-enable or double-disable the
/// kind's reference count in [`subscriber`].
static GRAPH_HELD: Mutex<bool> = Mutex::new(false);

fn transition_graph_trace(
    held: &Mutex<bool>,
    hold: bool,
    enable: impl FnOnce() -> Result<()>,
    disable: impl FnOnce(),
) -> Result<()> {
    let mut state = lock(held);
    if *state == hold {
        return Ok(());
    }
    if hold {
        enable()?;
    } else {
        disable();
    }
    *state = hold;
    Ok(())
}

/// Has the recording hold `GRAPH_TRACE` enabled, or give it up for a collector
/// that needs a graph's nodes recorded. Executables replayed afterwards are to
/// be instantiated for the mode this leaves.
///
/// # Errors
///
/// When CUPTI refuses the kind.
pub fn hold_graph_trace(hold: bool) -> Result<()> {
    transition_graph_trace(
        &GRAPH_HELD,
        hold,
        || subscriber::enable_kind(GRAPH_TRACE),
        || subscriber::disable_kind(GRAPH_TRACE),
    )
}

/// The process's recording of its registered streams' device activity;
/// stops on drop. One records at a time.
pub struct StreamActivity {
    /// The kinds this recording enabled, which its drop releases.
    enabled: Vec<u32>,
    /// Whether this recording published its `TIMELINES` / `STREAMS` tables.
    published: bool,
    /// Whether this recording actually acquired `GRAPH_HELD` in `start()`.
    held_graph_trace: bool,
}

impl StreamActivity {
    /// Record the device activity of `streams`, each under its name, which
    /// [`take`] reports, a graph's launch as one record when `whole_graphs`.
    /// Fails when the process could not subscribe to CUPTI
    /// ([`subscriber::subscribe`]), CUPTI refuses a record kind, or another
    /// recording is active.
    pub fn start<'a>(
        streams: impl IntoIterator<Item = (&'a str, &'a Stream)>,
        whole_graphs: bool,
    ) -> Result<Self> {
        subscriber::register_activity_handler(on_activity_buffer);
        subscriber::subscribe()?;
        let cupti = cupti()?;
        if RECORDING.swap(true, Ordering::AcqRel) {
            return Err(Error::ActivityRecorded);
        }
        // From here Drop cleans up any kinds enabled before an early error,
        // without dirtying `TIMELINES` or `STREAMS` until every step succeeds.
        let mut recording = Self {
            enabled: Vec::new(),
            published: false,
            held_graph_trace: false,
        };

        let mut registered = Vec::new();
        let mut timelines = HashMap::new();
        for (name, stream) in streams {
            let (context, id) = cupti.stream_ids(stream)?;
            let counters = Arc::new(Counters::default());
            timelines.insert((context, id), Timeline::new(Arc::clone(&counters)));
            registered.push((name.to_owned(), counters));
        }
        for &kind in KINDS {
            subscriber::enable_kind(kind)?;
            recording.enabled.push(kind);
        }
        if whole_graphs {
            hold_graph_trace(true)?;
            recording.held_graph_trace = true;
        }
        // Publish tables only after every fallible CUPTI call succeeded so a
        // partial failure never leaves stale entries in `TIMELINES` or `STREAMS`.
        *lock(&TIMELINES) = Some(timelines);
        *lock(&STREAMS) = registered;
        recording.published = true;
        Ok(recording)
    }
}

impl Drop for StreamActivity {
    fn drop(&mut self) {
        if self.held_graph_trace {
            let _ = hold_graph_trace(false);
        }
        for &kind in &self.enabled {
            subscriber::disable_kind(kind);
        }
        // Only flush and tear down `TIMELINES` if this recording actually
        // published tables or enabled activity kinds.
        if self.published || !self.enabled.is_empty() {
            // The forced flush delivers the remaining records, merged while the
            // streams are still registered.
            subscriber::flush(true);
            *lock(&TIMELINES) = None;
        }
        RECORDING.store(false, Ordering::Release);
    }
}

/// Safe decoded fields of one CUPTI activity interval record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActivitySpan {
    start: u64,
    end: u64,
    context: u32,
    stream: u32,
}

/// Safe decoded fields of one `CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL` record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KernelRecord<'a> {
    start: u64,
    end: u64,
    device: u32,
    stream: u32,
    correlation: u32,
    name: Option<&'a CStr>,
    node: u64,
    graph: u32,
    grid: [i32; 3],
    block: [i32; 3],
}

/// Decodes one raw CUPTI activity record pointer into safe typed fields, isolating all
/// unaligned FFI struct reads and `CStr::from_ptr` conversions to this single boundary.
///
/// # Safety
/// Either `record` is null, or it points to a complete CUPTI 13 activity record inside a live
/// buffer handed to `BufferCompleted`, whose lifetime covers `'a`.
unsafe fn decode_activity_record<'a>(
    record: *const u8,
) -> (Option<ActivitySpan>, Option<KernelRecord<'a>>) {
    macro_rules! read_span {
        ($ptr:expr, $ty:ty) => {{
            let rec = $ptr.cast::<$ty>();
            // SAFETY: caller guarantees `$ptr` points to a whole `$ty` (or ABI-preserving CUDA 13
            // prefix extension); every field is read unaligned.
            unsafe {
                ActivitySpan {
                    start: std::ptr::addr_of!((*rec).start).read_unaligned(),
                    end: std::ptr::addr_of!((*rec).end).read_unaligned(),
                    context: std::ptr::addr_of!((*rec).contextId).read_unaligned(),
                    stream: std::ptr::addr_of!((*rec).streamId).read_unaligned(),
                }
            }
        }};
    }

    if record.is_null() {
        return (None, None);
    }
    // SAFETY: every CUPTI activity record begins with its `CUpti_ActivityKind`.
    let kind = unsafe { record.cast::<sys::CUpti_ActivityKind>().read_unaligned() };
    match kind {
        sys::CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL => {
            let span = read_span!(record, sys::CUpti_ActivityKernel10);
            let rec = record.cast::<sys::CUpti_ActivityKernel10>();
            // SAFETY: `kind == CONCURRENT_KERNEL` identifies `CUpti_ActivityKernel10` (or
            // ABI-preserving CUDA 13 prefix extension); `name`, when non-null, is a NUL-terminated
            // string valid for the buffer callback's lifetime `'a`.
            let kernel = unsafe {
                let raw_name = std::ptr::addr_of!((*rec).name).read_unaligned();
                let name = (!raw_name.is_null()).then(|| CStr::from_ptr(raw_name));
                KernelRecord {
                    start: span.start,
                    end: span.end,
                    device: std::ptr::addr_of!((*rec).deviceId).read_unaligned(),
                    stream: span.stream,
                    correlation: std::ptr::addr_of!((*rec).correlationId).read_unaligned(),
                    name,
                    node: std::ptr::addr_of!((*rec).graphNodeId).read_unaligned(),
                    graph: std::ptr::addr_of!((*rec).graphId).read_unaligned(),
                    grid: [
                        std::ptr::addr_of!((*rec).gridX).read_unaligned(),
                        std::ptr::addr_of!((*rec).gridY).read_unaligned(),
                        std::ptr::addr_of!((*rec).gridZ).read_unaligned(),
                    ],
                    block: [
                        std::ptr::addr_of!((*rec).blockX).read_unaligned(),
                        std::ptr::addr_of!((*rec).blockY).read_unaligned(),
                        std::ptr::addr_of!((*rec).blockZ).read_unaligned(),
                    ],
                }
            };
            (Some(span), Some(kernel))
        }
        sys::CUPTI_ACTIVITY_KIND_MEMCPY => {
            (Some(read_span!(record, sys::CUpti_ActivityMemcpy6)), None)
        }
        sys::CUPTI_ACTIVITY_KIND_MEMCPY2 => (
            Some(read_span!(record, sys::CUpti_ActivityMemcpyPtoP4)),
            None,
        ),
        sys::CUPTI_ACTIVITY_KIND_MEMSET => {
            (Some(read_span!(record, sys::CUpti_ActivityMemset4)), None)
        }
        GRAPH_TRACE => (
            Some(read_span!(record, sys::CUpti_ActivityGraphTrace2)),
            None,
        ),
        _ => (None, None),
    }
}

/// Deliver one completed CUPTI activity buffer to the active stream timelines.
fn on_activity_buffer(buffer: &mut [u8]) {
    let Ok(cupti) = cupti() else {
        return;
    };
    let mut accounting = Delivery::begin();
    let mut record = std::ptr::null_mut();
    // SAFETY: `buffer` is the bounded valid slice from `on_buffer_completed`; CUPTI advances
    // `record` through complete activity records lying inside `buffer`.
    while unsafe { cupti.next_activity_record(buffer, &mut record) } {
        // SAFETY: `record` was returned non-null by `cuptiActivityGetNextRecord` for `buffer`,
        // which stays live for the duration of this iteration.
        let (span, kernel) = unsafe { decode_activity_record(record) };
        accounting.record(span, kernel);
    }
    accounting.end();
}

/// One delivered buffer's records, merged into the registered streams'
/// timelines while the delivery holds them.
struct Delivery {
    timelines: MutexGuard<'static, Option<HashMap<(u32, u32), Timeline>>>,
    /// Taken after `timelines`, the order every holder of both follows.
    kernels: MutexGuard<'static, Option<KernelFile>>,
}

impl Delivery {
    fn begin() -> Self {
        let timelines = lock(&TIMELINES);
        Self {
            timelines,
            kernels: lock(&KERNEL_FILE),
        }
    }

    /// Merge one decoded record of the buffer, and write it when it is a kernel's
    /// and [`record_kernels`] names a file.
    fn record(&mut self, span: Option<ActivitySpan>, kernel: Option<KernelRecord<'_>>) {
        if let (Some(timelines), Some(span)) = (self.timelines.as_mut(), span) {
            merge(timelines, span);
        }
        if let (Some(kernels), Some(kernel)) = (self.kernels.as_mut(), kernel) {
            kernels.write(kernel);
        }
    }

    /// Publish the merged time of every registered stream.
    fn end(mut self) {
        if let Some(timelines) = self.timelines.as_mut() {
            for timeline in timelines.values_mut() {
                timeline.publish();
            }
        }
    }
}

/// Merge one decoded activity span into the timeline of its stream, if registered.
fn merge(timelines: &mut HashMap<(u32, u32), Timeline>, span: ActivitySpan) {
    // A record a forced flush delivered before its operation ended has no
    // end; it is not counted.
    if span.start == 0 || span.end <= span.start {
        return;
    }
    if let Some(timeline) = timelines.get_mut(&(span.context, span.stream)) {
        timeline.add(span.start, span.end);
    }
}

/// The most kernel records one [`record_kernels`] file takes: about 600 MB of
/// lines, and on a GB200 rank decoding DeepSeek V4.1 Flash at one request
/// more than a thousand steps.
pub const KERNEL_RECORD_LIMIT: u64 = 1 << 22;

/// The file [`record_kernels`] writes the kernel records to, while it names
/// one.
static KERNEL_FILE: Mutex<Option<KernelFile>> = Mutex::new(None);

/// A file of kernel records, JSON lines in delivery order (which is not
/// device order). A kernel's name is written once, the first time a record
/// names it, as `{"kernel_id":K,"name":"..."}`; each record is then
/// `{"device":D,"stream":S,"start":NS,"end":NS,"correlation":C,"graph":G,
/// "node":N,"grid":[X,Y,Z],"block":[X,Y,Z],"kernel":K}` with CUPTI's
/// nanosecond timestamps. The kernels of one graph launch share its
/// `correlation`; `graph` and `node` are 0 for a kernel launched outside a
/// graph.
struct KernelFile {
    out: BufWriter<File>,
    /// The id each kernel's name was written under, keyed by name text rather
    /// than raw `const char *` pointer so hot-reloaded modules reusing a heap
    /// address can never misattribute a new kernel to an unloaded name.
    names: HashMap<String, u32>,
    written: u64,
    /// The first write error, after which nothing more is written.
    failed: Option<std::io::Error>,
}

impl KernelFile {
    /// Write one decoded kernel record.
    fn write(&mut self, rec: KernelRecord<'_>) {
        if self.written >= KERNEL_RECORD_LIMIT || self.failed.is_some() {
            return;
        }

        let result = (|| {
            let name = rec
                .name
                .map_or(std::borrow::Cow::Borrowed(""), CStr::to_string_lossy);
            let kernel = if let Some(&existing) = self.names.get(name.as_ref()) {
                existing
            } else {
                let id = self.names.len() as u32;
                writeln!(
                    self.out,
                    r#"{{"kernel_id":{id},"name":"{}"}}"#,
                    escape(name.as_ref())
                )?;
                self.names.insert(name.into_owned(), id);
                id
            };
            writeln!(
                self.out,
                r#"{{"device":{},"stream":{},"start":{},"end":{},"correlation":{},"graph":{},"node":{},"grid":[{},{},{}],"block":[{},{},{}],"kernel":{kernel}}}"#,
                rec.device,
                rec.stream,
                rec.start,
                rec.end,
                rec.correlation,
                rec.graph,
                rec.node,
                rec.grid[0],
                rec.grid[1],
                rec.grid[2],
                rec.block[0],
                rec.block[1],
                rec.block[2],
            )
        })();
        match result {
            Ok(()) => self.written += 1,
            Err(error) => self.failed = Some(error),
        }
    }
}

/// `text` as the inside of a JSON string.
fn escape(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            control if u32::from(control) < 0x20 => {
                escaped.push_str(&format!("\\u{:04x}", u32::from(control)));
            }
            other => escaped.push(other),
        }
    }
    escaped
}

/// What one [`record_kernels`] file took.
#[derive(Debug)]
pub struct KernelsWritten {
    pub records: u64,
    pub kernels: usize,
    /// Whether it reached [`KERNEL_RECORD_LIMIT`] and later records were left out.
    pub limited: bool,
    /// The write error that ended it early.
    pub error: Option<std::io::Error>,
}

/// Write every kernel record CUPTI delivers from now on to `file`, or with
/// `None` stop. Records reach the file as the subscription's flush thread
/// has CUPTI deliver them; a stop first has CUPTI deliver every buffer whose
/// records completed, so the file holds every kernel that ended before the
/// call. Returns what the file written until now took, if there was one.
///
/// Only the kernel kind enabled by a [`StreamActivity`] is delivered, and a
/// graph launch's kernels only while the whole-graph record is not held
/// ([`hold_graph_trace`]).
///
/// # Errors
///
/// A flush or close of the previous file that fails.
pub fn record_kernels(file: Option<File>) -> std::io::Result<Option<KernelsWritten>> {
    if file.is_none() {
        subscriber::flush(false);
    }
    let previous = std::mem::replace(
        &mut *lock(&KERNEL_FILE),
        file.map(|file| KernelFile {
            out: BufWriter::with_capacity(1 << 20, file),
            names: HashMap::new(),
            written: 0,
            failed: None,
        }),
    );
    let Some(mut previous) = previous else {
        return Ok(None);
    };
    previous.out.flush()?;
    Ok(Some(KernelsWritten {
        records: previous.written,
        kernels: previous.names.len(),
        limited: previous.written >= KERNEL_RECORD_LIMIT,
        error: previous.failed,
    }))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn timeline() -> Timeline {
        Timeline::new(Arc::new(Counters::default()))
    }

    #[test]
    fn overlapping_operations_count_once_and_idle_time_counts_as_gap() {
        let mut timeline = timeline();
        // Two concurrent nodes of a graph, one inside the other, then an
        // operation after an idle stream.
        timeline.add(1_000, 5_000);
        timeline.add(2_000, 3_000);
        timeline.add(8_000, 9_000);
        assert_eq!((timeline.busy_ns, timeline.gap_ns), (5_000, 3_000));
    }

    #[test]
    fn an_operation_delivered_after_later_ones_fills_their_gap() {
        let mut timeline = timeline();
        timeline.add(1_000, 2_000);
        timeline.add(6_000, 7_000);
        assert_eq!(timeline.gap_ns, 4_000);

        // The reported gap stays; it grows only beyond what was reported.
        timeline.add(3_000, 5_000);
        assert_eq!((timeline.busy_ns, timeline.gap_ns), (4_000, 4_000));
        timeline.add(10_000, 11_000);
        assert_eq!((timeline.busy_ns, timeline.gap_ns), (5_000, 5_000));
    }

    #[test]
    fn time_before_the_retained_span_counts_as_late() {
        let mut timeline = timeline();
        timeline.add(0, 1_000);
        timeline.add(RETAINED_NS + 5_000, RETAINED_NS + 6_000);
        timeline.publish();

        // The union retains the time from 6 us on.
        timeline.add(2_000, 8_000);
        assert_eq!((timeline.late_ns, timeline.busy_ns), (4_000, 4_000));
    }

    #[test]
    fn hold_graph_trace_serializes_concurrent_transitions() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;

        let held = Arc::new(Mutex::new(false));
        let enables = Arc::new(AtomicUsize::new(0));
        let disables = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));

        std::thread::scope(|scope| {
            for _ in 0..8 {
                let held = Arc::clone(&held);
                let enables = Arc::clone(&enables);
                let disables = Arc::clone(&disables);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    barrier.wait();
                    transition_graph_trace(
                        &held,
                        true,
                        || {
                            enables.fetch_add(1, Ordering::AcqRel);
                            Ok(())
                        },
                        || {
                            disables.fetch_add(1, Ordering::AcqRel);
                        },
                    )
                    .unwrap();
                });
            }
        });
        assert_eq!(enables.load(Ordering::Acquire), 1);
        assert_eq!(disables.load(Ordering::Acquire), 0);

        // A failed enable leaves state false so a retry can still enable.
        let held_fail = Mutex::new(false);
        let res = transition_graph_trace(
            &held_fail,
            true,
            || {
                Err(Error::Cupti {
                    call: "cuptiActivityEnable",
                    code: 1,
                })
            },
            || {},
        );
        assert!(res.is_err());
        assert!(!*lock(&held_fail));
    }

    #[test]
    fn decode_activity_record_parses_kernel_memcpy_graph_and_rejects_null_or_unknown() {
        // Null record pointer is safely ignored.
        // SAFETY: `decode_activity_record` explicitly checks for null before dereferencing.
        let decoded_null = unsafe { decode_activity_record(std::ptr::null()) };
        assert_eq!(decoded_null, (None, None));

        // Unknown kind yields no span or kernel.
        let unknown: sys::CUpti_ActivityKind = 0xDEAD_BEEF;
        let unknown_ptr = std::ptr::from_ref(&unknown).cast::<u8>();
        // SAFETY: `unknown_ptr` points to a valid aligned `CUpti_ActivityKind` tag.
        let decoded_unknown = unsafe { decode_activity_record(unknown_ptr) };
        assert_eq!(decoded_unknown, (None, None));

        // Concurrent kernel record decodes both span and full kernel metadata (including CStr name).
        let name = c"fused_flash_attn";
        // SAFETY: `CUpti_ActivityKernel10` is a C POD struct whose all-zero representation is valid.
        let mut kern = unsafe { std::mem::zeroed::<sys::CUpti_ActivityKernel10>() };
        kern.kind = sys::CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
        kern.start = 100;
        kern.end = 250;
        kern.contextId = 3;
        kern.streamId = 7;
        kern.deviceId = 1;
        kern.correlationId = 42;
        kern.graphId = 9;
        kern.graphNodeId = 11;
        kern.gridX = 16;
        kern.gridY = 2;
        kern.gridZ = 1;
        kern.blockX = 128;
        kern.blockY = 1;
        kern.blockZ = 1;
        kern.name = name.as_ptr();
        // SAFETY: `kern` is a live `CUpti_ActivityKernel10` matching its `kind` tag, with a valid NUL-terminated `name`.
        let (span, decoded) =
            unsafe { decode_activity_record(std::ptr::from_ref(&kern).cast::<u8>()) };
        assert_eq!(
            span,
            Some(ActivitySpan {
                start: 100,
                end: 250,
                context: 3,
                stream: 7,
            })
        );
        let decoded = decoded.expect("kernel record decoded");
        assert_eq!(decoded.name, Some(name));
        assert_eq!(decoded.device, 1);
        assert_eq!(decoded.correlation, 42);
        assert_eq!(decoded.graph, 9);
        assert_eq!(decoded.node, 11);
        assert_eq!(decoded.grid, [16, 2, 1]);
        assert_eq!(decoded.block, [128, 1, 1]);

        // Memcpy and graph-trace records decode spans without emitting kernel records.
        // SAFETY: `CUpti_ActivityMemcpy6` is a C POD struct whose all-zero representation is valid.
        let mut copy = unsafe { std::mem::zeroed::<sys::CUpti_ActivityMemcpy6>() };
        copy.kind = sys::CUPTI_ACTIVITY_KIND_MEMCPY;
        copy.start = 300;
        copy.end = 500;
        copy.contextId = 2;
        copy.streamId = 4;
        // SAFETY: `copy` is a live `CUpti_ActivityMemcpy6` matching its `kind` tag.
        let decoded_copy =
            unsafe { decode_activity_record(std::ptr::from_ref(&copy).cast::<u8>()) };
        assert_eq!(
            decoded_copy,
            (
                Some(ActivitySpan {
                    start: 300,
                    end: 500,
                    context: 2,
                    stream: 4,
                }),
                None,
            )
        );

        // SAFETY: `CUpti_ActivityGraphTrace2` is a C POD struct whose all-zero representation is valid.
        let mut graph = unsafe { std::mem::zeroed::<sys::CUpti_ActivityGraphTrace2>() };
        graph.kind = GRAPH_TRACE;
        graph.start = 600;
        graph.end = 900;
        graph.contextId = 5;
        graph.streamId = 8;
        // SAFETY: `graph` is a live `CUpti_ActivityGraphTrace2` matching its `kind` tag.
        let decoded_graph =
            unsafe { decode_activity_record(std::ptr::from_ref(&graph).cast::<u8>()) };
        assert_eq!(
            decoded_graph,
            (
                Some(ActivitySpan {
                    start: 600,
                    end: 900,
                    context: 5,
                    stream: 8,
                }),
                None,
            )
        );
    }

    /// The time of the stream registered as `name` that [`take`] reports once
    /// every record of the work that completed was delivered: the caller
    /// synchronized the stream, and a forced flush returns after CUPTI passed
    /// every buffer to the delivery callback.
    pub(crate) fn taken(name: &str) -> StreamTime {
        subscriber::flush(true);
        let mut sum = StreamTime {
            name: name.to_owned(),
            ..StreamTime::default()
        };
        for stream in take()
            .streams
            .into_iter()
            .filter(|stream| stream.name == name)
        {
            sum.busy_us += stream.busy_us;
            sum.gap_us += stream.gap_us;
            sum.late_us += stream.late_us;
        }
        sum
    }

    mod device {

        use super::super::*;
        use crate::memory::copy::memset_d32;
        use crate::{
            Capture, CaptureMode, CudaEvent, DeviceAllocation, DeviceId, EventFlags, GraphExec,
        };

        const FILL_BYTES: usize = 1 << 30;

        /// Queue `count` fills of `storage` on `stream` between two timing
        /// events, and return the events.
        fn fills(
            storage: &DeviceAllocation,
            stream: &Stream,
            count: usize,
        ) -> Result<[CudaEvent; 2]> {
            let flags = EventFlags {
                timing: true,
                ..EventFlags::default()
            };
            let events = [CudaEvent::new(flags), CudaEvent::new(flags)];
            events[0].record(stream)?;
            fill(storage, stream, count)?;
            events[1].record(stream)?;
            Ok(events)
        }

        fn fill(storage: &DeviceAllocation, stream: &Stream, count: usize) -> Result<()> {
            for value in 0..count {
                // SAFETY: the allocation holds `FILL_BYTES` and outlives the
                // stream's work, which the test synchronizes.
                unsafe { memset_d32(storage.address(), value as u32, FILL_BYTES / 4, stream)? };
            }
            Ok(())
        }

        fn elapsed_us([begin, end]: &[CudaEvent; 2]) -> Result<u64> {
            Ok((f64::from(begin.elapsed_ms(end)?) * 1000.0) as u64)
        }

        /// Capture `count` fills of `storage` on `stream` into a graph.
        fn captured(
            background: &crate::Background,
            storage: &DeviceAllocation,
            stream: &Stream,
            count: usize,
        ) -> Result<GraphExec> {
            let capture = Capture::begin(background, stream, CaptureMode::Relaxed)?;
            fill(storage, stream, count)?;
            capture.end()?.instantiate(background)
        }

        /// The records of a few operations, far fewer than a buffer holds, reach the stream's
        /// time within a few flush periods with no forced flush: the always-on counters read
        /// them so.
        #[test]
        #[ignore = "[hw:gpu1] requires a CUDA device"]
        fn completed_operations_are_delivered_without_a_forced_flush() -> Result<()> {
            crate::background::run(crate::Admission::Immediate, |background| {
                let _serial = lock(&crate::cupti::tests::SERIAL);
                let device = DeviceId(0);
                let stream = Stream::with_least_priority(device)?;
                let storage = DeviceAllocation::linear(background, device, FILL_BYTES)?;
                let activity = StreamActivity::start([("device", &stream)], false)?;
                let _ = take();

                fills(&storage, &stream, 4)?;
                stream.synchronize(background)?;
                let deadline = std::time::Instant::now() + 20 * FLUSH_PERIOD;
                let mut busy_us = 0;
                while busy_us == 0 && std::time::Instant::now() < deadline {
                    std::thread::sleep(FLUSH_PERIOD);
                    busy_us += take()
                        .streams
                        .iter()
                        .filter(|stream| stream.name == "device")
                        .map(|stream| stream.busy_us)
                        .sum::<u64>();
                }
                assert!(
                    busy_us > 0,
                    "no record arrived within {:?}",
                    20 * FLUSH_PERIOD
                );
                drop(activity);
                Ok(())
            })
        }

        #[test]
        #[ignore = "[hw:gpu1] requires a CUDA device"]
        fn a_stream_counts_its_operations_once_and_its_idle_time_as_gap() -> Result<()> {
            crate::background::run(crate::Admission::Immediate, |background| {
                let _serial = lock(&crate::cupti::tests::SERIAL);
                let device = DeviceId(0);
                let stream = Stream::with_least_priority(device)?;
                let other = Stream::with_least_priority(device)?;
                let storage = DeviceAllocation::linear(background, device, FILL_BYTES)?;
                let graph = captured(background, &storage, &stream, 16)?;
                let activity = StreamActivity::start([("device", &stream)], false)?;

                let first = fills(&storage, &stream, 16)?;
                stream.synchronize(background)?;
                // The stream stands idle while another stream, one that is not
                // registered, works: it waits on the other stream's last event,
                // so its idle time is the other's fills, timed on the device.
                let idle = fills(&storage, &other, 16)?;
                stream.wait_event(&idle[1])?;
                // The graph, instantiated before the recording started, is
                // recorded by its nodes.
                let flags = EventFlags {
                    timing: true,
                    ..EventFlags::default()
                };
                let launched = [CudaEvent::new(flags), CudaEvent::new(flags)];
                launched[0].record(&stream)?;
                graph.launch(&stream)?;
                launched[1].record(&stream)?;
                stream.synchronize(background)?;
                other.synchronize(background)?;

                let spanned = elapsed_us(&first)? + elapsed_us(&launched)?;
                let idle_us = elapsed_us(&idle)?;
                let stream_time = super::taken("device");
                // The events span the operations and the host's launch latency
                // before the first of each; the gap adds the host's issue of the
                // other stream's work after the first synchronization.
                assert!(
                    (spanned * 9 / 10..=spanned + 50).contains(&stream_time.busy_us),
                    "busy {} us, events {spanned} us",
                    stream_time.busy_us
                );
                assert!(
                    (idle_us * 9 / 10..idle_us + 20_000).contains(&stream_time.gap_us),
                    "gap {} us, the other stream's fills {idle_us} us",
                    stream_time.gap_us
                );
                assert_eq!((stream_time.late_us, take().dropped_records), (0, 0));
                drop(activity);
                Ok(())
            })
        }
    }
}
