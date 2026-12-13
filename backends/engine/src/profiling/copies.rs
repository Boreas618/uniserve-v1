//! The device time of the host KV cache's copy streams, reported as the `copy` stream's `busy`
//! time of `ForwardStats::stream_us` ([`super::forward_stats`]).
//!
//! A rank's host tier issues its loads and stores as batches of copies (`cuMemcpyBatchAsync`),
//! which CUPTI's activity records do not report, so the copy streams are timed by CUDA events
//! instead: each issue of copies is bracketed by two timing events on its copy stream
//! ([`record`]), and the time between them is counted once both completed ([`take_us`]). A copy
//! stream runs nothing but these copies and waits for no other stream, so an issue's start event
//! completes when the stream reaches its first copy and its end event when the last copy ends:
//! the time between is the stream's busy time for that issue.

use std::cell::RefCell;

use platform::{CudaEvent, EventFlags};

/// Cap on cached event pairs per worker thread to keep driver handle count bounded.
const MAX_RECYCLED: usize = 32;

/// Per-worker-thread host-copy timing state.
///
/// Each rank's worker thread is bound to a single GPU device and drives both its host-tier
/// `KvStorage::copy` submissions and its `profiling::forward_stats` drain, so keeping timing
/// events thread-local eliminates cross-device `CudaEvent` recycling, prevents cross-worker
/// timing attribution theft, avoids mutex contention on the hot step path, and releases all
/// event handles automatically when a worker thread exits.
#[derive(Default)]
struct CopyTracker {
    /// Issues whose events have not both completed yet, as `(start, end)`, oldest first.
    pending: Vec<(CudaEvent, CudaEvent)>,
    /// Completed timing event pairs kept for reuse on this thread's device so frequent host-tier
    /// transfers do not churn `cuEventCreate` / `cuEventDestroy` on the hot step path.
    recycled: Vec<(CudaEvent, CudaEvent)>,
}

impl CopyTracker {
    const fn new() -> Self {
        Self {
            pending: Vec::new(),
            recycled: Vec::new(),
        }
    }

    fn take_pair(&mut self) -> (CudaEvent, CudaEvent) {
        if let Some(pair) = self.recycled.pop() {
            return pair;
        }
        let timing = EventFlags {
            timing: true,
            ..EventFlags::default()
        };
        (CudaEvent::new(timing), CudaEvent::new(timing))
    }

    fn record(&mut self, start: CudaEvent, end: CudaEvent) {
        self.pending.push((start, end));
    }

    fn take_us(&mut self) -> u64 {
        let pending = std::mem::take(&mut self.pending);
        let mut total_ms = 0.0_f64;

        for (start, end) in pending {
            match end.query() {
                Ok(false) => {
                    self.pending.push((start, end));
                    continue;
                }
                Ok(true) => {}
                Err(error) => {
                    tracing::warn!("a host copy's end could not be read: {error}");
                    continue;
                }
            }

            match start.elapsed_ms(&end) {
                Ok(milliseconds) => {
                    total_ms += f64::from(milliseconds);
                    if self.recycled.len() < MAX_RECYCLED {
                        self.recycled.push((start, end));
                    }
                }
                Err(error) => tracing::warn!("a host copy's time could not be read: {error}"),
            }
        }

        // Rounded once per take, so that issues shorter than a microsecond still add up.
        (total_ms * 1000.0).round() as u64
    }
}

thread_local! {
    static TRACKER: RefCell<CopyTracker> = const { RefCell::new(CopyTracker::new()) };
}

/// Returns a timing `(start, end)` event pair for the current worker thread's device, reusing a
/// completed pair from the same thread when available.
pub(crate) fn take_pair() -> (CudaEvent, CudaEvent) {
    TRACKER.with(|tracker| tracker.borrow_mut().take_pair())
}

/// Counts the copies between `start` and `end`, two timing events recorded on one copy stream
/// before and after them, once both completed on this worker thread.
pub(crate) fn record(start: CudaEvent, end: CudaEvent) {
    TRACKER.with(|tracker| tracker.borrow_mut().record(start, end));
}

/// The microseconds of the current worker thread's issues that completed since the last take,
/// which are then forgotten; an issue still running stays for a later take. Never waits for the
/// device. An issue whose time cannot be read (a device fault) is logged and dropped.
pub(crate) fn take_us() -> u64 {
    TRACKER.with(|tracker| tracker.borrow_mut().take_us())
}

#[cfg(test)]
mod tests {
    use super::*;
    use platform::{DeviceAllocation, DeviceId, EventFlags, PinnedBuffer, Stream};

    /// Timing pools and pending queues are isolated per worker thread so one worker's `take_us`
    /// never steals another worker's pending copy records and events are never recycled across
    /// threads (and therefore across GPUs).
    #[test]
    fn copy_tracking_is_isolated_per_worker_thread() {
        let (a, b) = take_pair();
        record(a, b);
        let pending_here = TRACKER.with(|t| t.borrow().pending.len());
        assert_eq!(pending_here, 1);

        // A second worker thread sees an empty pending queue and does not drain ours.
        let other_pending = std::thread::spawn(|| {
            let before = TRACKER.with(|t| t.borrow().pending.len());
            let _ = take_us();
            before
        })
        .join()
        .unwrap();
        assert_eq!(other_pending, 0);
        assert_eq!(TRACKER.with(|t| t.borrow().pending.len()), 1);

        // Drain the unrecorded test events cleanly on this thread.
        let _ = take_us();
        assert_eq!(TRACKER.with(|t| t.borrow().pending.len()), 0);
    }

    /// A batch of copies to pinned host memory, as the host tier stores pages, counts its
    /// device time once its end event completed, and only once.
    #[test]
    #[ignore = "[hw:gpu1] requires a CUDA device"]
    fn a_batch_of_host_copies_counts_its_device_time_once() -> platform::Result<()> {
        const BYTES: usize = 256 << 20;
        platform::background::run(platform::Admission::Immediate, |background| {
            let device = DeviceId(0);
            let stream = Stream::with_least_priority(device)?;
            let storage = std::sync::Arc::new(DeviceAllocation::linear(background, device, BYTES)?);
            let host = std::sync::Arc::new(PinnedBuffer::new(background, device, BYTES)?);
            let _ = take_us();

            let timing = EventFlags {
                timing: true,
                ..EventFlags::default()
            };
            let (start, end) = (CudaEvent::new(timing), CudaEvent::new(timing));
            start.record(&stream)?;
            let half = (BYTES / 2) as u64;
            let (host, storage) = (host.lease(), storage.lease());
            let mut batch = platform::CopyBatch::new();
            batch.push(host.slice(0, half)?, storage.slice(0, half)?)?;
            batch.push(host.slice(half, half)?, storage.slice(half, half)?)?;
            let copied = batch.submit(&stream)?;
            end.record(&stream)?;
            record(start, end);
            copied.wait()?;

            assert!(take_us() > 0, "the batch's copies were not counted");
            assert_eq!(take_us(), 0, "a batch's copies are counted once");
            Ok(())
        })
    }
}
