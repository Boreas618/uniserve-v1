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
//! step on GB200, which an always-on counter cannot pay. A timeline that
//! traces nodes has the hold given up while it runs ([`hold_graph_trace`]), and
//! a process whose PC sampling refuses the kind records nodes throughout.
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

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

pub use super::subscriber::FLUSH_PERIOD;
use super::subscriber::{self, GRAPH_TRACE};
use super::{check, cupti};
use crate::{Error, Result, Stream, lock};

/// How much device time behind a stream's latest end its union keeps for
/// records that arrive out of order, in nanoseconds.
pub const RETAINED_NS: u64 = 2_000_000_000;

/// Where a record keeps its interval and its stream, in bytes from the
/// record's start (the `CUpti_Activity*` structs of the CUPTI headers the
/// loaded `libcupti.so` ships with).
#[derive(Clone, Copy)]
struct Fields {
    start: usize,
    end: usize,
    context: usize,
    stream: usize,
}

/// `CUpti_ActivityKernel13`.
const KERNEL: Fields = Fields {
    start: 16,
    end: 24,
    context: 44,
    stream: 48,
};

/// `CUpti_ActivityMemcpy7`, `CUpti_ActivityMemcpyPtoP4` and
/// `CUpti_ActivityMemset5`, which share these offsets.
const TRANSFER: Fields = Fields {
    start: 16,
    end: 24,
    context: 36,
    stream: 40,
};

/// The enabled `CUpti_ActivityKind`s and their records' fields.
const KINDS: &[(u32, Fields)] = &[
    (super::records::CONCURRENT_KERNEL, KERNEL),
    (super::records::MEMCPY, TRANSFER),
    (super::records::MEMCPY2, TRANSFER),
    (super::records::MEMSET, TRANSFER),
];

/// `CUpti_ActivityGraphTrace2`.
const GRAPH: Fields = Fields {
    start: 8,
    end: 16,
    context: 32,
    stream: 36,
};

/// The kinds accounted besides [`KINDS`] while another collector enables
/// them: a graph launch recorded whole.
const ACCOUNTED: &[(u32, Fields)] = &[(GRAPH_TRACE, GRAPH)];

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

/// The activity kinds of [`StreamActivity`] held enabled ahead of it.
///
/// CUPTI refuses to enable activity records once PC sampling is enabled on
/// a context (`CUPTI_ERROR_NOT_COMPATIBLE`) unless they were enabled before
/// it: a process that enables PC sampling for its life takes this hold
/// first, and the stream record and timelines it starts later find the
/// kinds enabled. Released on drop.
pub struct KindsHold(());

impl KindsHold {
    /// Enable the stream record's kinds.
    ///
    /// # Errors
    ///
    /// Fails when the process could not subscribe to CUPTI or CUPTI refuses
    /// a kind.
    pub fn take() -> Result<Self> {
        subscriber::subscribe()?;
        let mut enabled = Vec::new();
        for &(kind, _) in KINDS {
            if let Err(error) = subscriber::enable_kind(kind) {
                for kind in enabled {
                    subscriber::disable_kind(kind);
                }
                return Err(error);
            }
            enabled.push(kind);
        }
        Ok(Self(()))
    }
}

impl Drop for KindsHold {
    fn drop(&mut self) {
        for &(kind, _) in KINDS {
            subscriber::disable_kind(kind);
        }
    }
}

/// Whether the recording holds `GRAPH_TRACE` enabled now.
static GRAPH_HELD: AtomicBool = AtomicBool::new(false);

/// Has the recording hold `GRAPH_TRACE` enabled, or give it up for a collector
/// that needs a graph's nodes recorded. Executables replayed afterwards are to
/// be instantiated for the mode this leaves.
///
/// # Errors
///
/// When CUPTI refuses the kind.
pub fn hold_graph_trace(hold: bool) -> Result<()> {
    if GRAPH_HELD.load(Ordering::Acquire) == hold {
        return Ok(());
    }
    if hold {
        subscriber::enable_kind(GRAPH_TRACE)?;
    } else {
        subscriber::disable_kind(GRAPH_TRACE);
    }
    GRAPH_HELD.store(hold, Ordering::Release);
    Ok(())
}

/// The process's recording of its registered streams' device activity;
/// stops on drop. One records at a time.
pub struct StreamActivity {
    /// The kinds this recording enabled, which its drop releases.
    enabled: Vec<u32>,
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
        subscriber::subscribe()?;
        let cupti = cupti()?;
        if RECORDING.swap(true, Ordering::AcqRel) {
            return Err(Error::ActivityRecorded);
        }
        // From here the drop releases what was enabled.
        let mut recording = Self {
            enabled: Vec::new(),
        };

        let mut registered = Vec::new();
        let mut timelines = HashMap::new();
        for (name, stream) in streams {
            let (mut context, mut id) = (0, 0);
            // SAFETY: the stream and its context are live handles; CUPTI
            // writes one id to each local.
            unsafe {
                check(
                    (cupti.context_id)(stream.context(), &mut context),
                    "cuptiGetContextId",
                )?;
                check(
                    (cupti.stream_id)(stream.context(), stream.handle(), 0, &mut id),
                    "cuptiGetStreamIdEx",
                )?;
            }
            let counters = Arc::new(Counters::default());
            timelines.insert((context, id), Timeline::new(Arc::clone(&counters)));
            registered.push((name.to_owned(), counters));
        }
        *lock(&TIMELINES) = Some(timelines);
        *lock(&STREAMS) = registered;
        for &(kind, _) in KINDS {
            subscriber::enable_kind(kind)?;
            recording.enabled.push(kind);
        }
        if whole_graphs {
            hold_graph_trace(true)?;
        }
        Ok(recording)
    }
}

impl Drop for StreamActivity {
    fn drop(&mut self) {
        let _ = hold_graph_trace(false);
        for &kind in &self.enabled {
            subscriber::disable_kind(kind);
        }
        // The forced flush delivers the remaining records, merged while the
        // streams are still registered.
        subscriber::flush(true);
        *lock(&TIMELINES) = None;
        RECORDING.store(false, Ordering::Release);
    }
}

/// One delivered buffer's records, merged into the registered streams'
/// timelines while the delivery holds them.
pub(super) struct Delivery {
    timelines: MutexGuard<'static, Option<HashMap<(u32, u32), Timeline>>>,
}

impl Delivery {
    pub(super) fn begin() -> Self {
        Self {
            timelines: lock(&TIMELINES),
        }
    }

    /// Merge one record of the buffer.
    ///
    /// # Safety
    /// `record` points at a whole activity record.
    pub(super) unsafe fn record(&mut self, record: *const u8) {
        if let Some(timelines) = self.timelines.as_mut() {
            // SAFETY: forwarded from the caller.
            unsafe { merge(timelines, record) };
        }
    }

    /// Publish the merged time of every registered stream.
    pub(super) fn end(mut self) {
        if let Some(timelines) = self.timelines.as_mut() {
            for timeline in timelines.values_mut() {
                timeline.publish();
            }
        }
    }
}

/// Merge one record into the timeline of its stream, if registered.
///
/// # Safety
/// `record` points at a whole activity record.
unsafe fn merge(timelines: &mut HashMap<(u32, u32), Timeline>, record: *const u8) {
    // SAFETY: every record starts with its `CUpti_ActivityKind`.
    let kind = unsafe { read::<u32>(record, 0) };
    let Some(&(_, fields)) = KINDS
        .iter()
        .chain(ACCOUNTED)
        .find(|&&(enabled, _)| enabled == kind)
    else {
        return;
    };
    // SAFETY: the fields lie inside a record of this kind.
    let (start, end, context, stream) = unsafe {
        (
            read::<u64>(record, fields.start),
            read::<u64>(record, fields.end),
            read::<u32>(record, fields.context),
            read::<u32>(record, fields.stream),
        )
    };
    // A record a forced flush delivered before its operation ended has no
    // end; it is not counted.
    if start == 0 || end <= start {
        return;
    }
    if let Some(timeline) = timelines.get_mut(&(context, stream)) {
        timeline.add(start, end);
    }
}

/// # Safety
/// `offset` bytes past `record` lie `size_of::<T>()` readable bytes.
unsafe fn read<T: Copy>(record: *const u8, offset: usize) -> T {
    // SAFETY: forwarded from the caller.
    unsafe { record.add(offset).cast::<T>().read_unaligned() }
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

    /// The time of the stream registered as `name` that [`take`] reports once
    /// every record of the work that completed was delivered: the caller
    /// synchronized the stream, and a forced flush returns after CUPTI handed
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
        use crate::{
            Capture, CaptureMode, DeviceAllocation, DeviceId, Event, EventFlags, GraphExec,
            memset_d32,
        };

        const FILL_BYTES: usize = 1 << 30;

        /// Queue `count` fills of `storage` on `stream` between two timing
        /// events, and return the events.
        fn fills(storage: &DeviceAllocation, stream: &Stream, count: usize) -> Result<[Event; 2]> {
            let flags = EventFlags {
                timing: true,
                ..EventFlags::default()
            };
            let events = [Event::new(flags), Event::new(flags)];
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

        fn elapsed_us([begin, end]: &[Event; 2]) -> Result<u64> {
            Ok((f64::from(begin.elapsed_ms(end)?) * 1000.0) as u64)
        }

        /// Capture `count` fills of `storage` on `stream` into a graph.
        fn captured(
            storage: &DeviceAllocation,
            stream: &Stream,
            count: usize,
        ) -> Result<GraphExec> {
            let capture = Capture::begin(stream, CaptureMode::Relaxed)?;
            fill(storage, stream, count)?;
            capture.end()?.instantiate()
        }

        /// The records of a few operations, far fewer than a buffer holds, reach the stream's
        /// time within a few flush periods with no forced flush: the always-on counters read
        /// them so.
        #[test]
        #[ignore = "requires a CUDA device"]
        fn completed_operations_are_delivered_without_a_forced_flush() -> Result<()> {
            let _serial = lock(&crate::cupti::tests::SERIAL);
            let device = DeviceId(0);
            let stream = Stream::new(device)?;
            let storage = DeviceAllocation::linear(device, FILL_BYTES)?;
            let activity = StreamActivity::start([("device", &stream)], false)?;
            let _ = take();

            fills(&storage, &stream, 4)?;
            stream.synchronize()?;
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
        }

        #[test]
        #[ignore = "requires a CUDA device"]
        fn a_stream_counts_its_operations_once_and_its_idle_time_as_gap() -> Result<()> {
            let _serial = lock(&crate::cupti::tests::SERIAL);
            let device = DeviceId(0);
            let stream = Stream::new(device)?;
            let other = Stream::new(device)?;
            let storage = DeviceAllocation::linear(device, FILL_BYTES)?;
            let graph = captured(&storage, &stream, 16)?;
            let activity = StreamActivity::start([("device", &stream)], false)?;

            let first = fills(&storage, &stream, 16)?;
            stream.synchronize()?;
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
            let launched = [Event::new(flags), Event::new(flags)];
            launched[0].record(&stream)?;
            graph.launch(&stream)?;
            launched[1].record(&stream)?;
            stream.synchronize()?;
            other.synchronize()?;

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
        }
    }
}
