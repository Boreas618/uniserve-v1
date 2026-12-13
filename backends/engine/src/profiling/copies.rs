//! The device time of a rank's host KV cache copy streams, reported as the `copy` stream's `busy`
//! time of `ForwardStats::stream_us` ([`super::forward_stats`]).
//!
//! A rank's host tier issues its loads and stores as batches of copies (`cuMemcpyBatchAsync`),
//! which CUPTI's activity records do not report, so the copy streams are timed by CUDA events
//! instead: each issue of copies is bracketed by two timing events on its copy stream, and once
//! the rank's copy lander (`worker-{rank}-copies`, or the worker thread itself on fallback) has
//! observed completion of the copy set, the elapsed device time of every timed pair is folded
//! into the rank's [`CopyTiming`] and the completed event pairs are returned to a bounded
//! per-rank recycling pool.
//!
//! Ownership is strictly per-rank (`Arc<CopyTiming>` shared solely between one rank's worker
//! thread and that rank's copy lander), never thread-local or process-global:
//! - timing recorded on `worker-{rank}-copies` is drained accurately by `worker-{rank}` without
//!   cross-rank attribution theft or cross-device event reuse;
//! - timed event pairs stay owned by the in-flight copy landing until it finishes waiting, so
//!   there is no unbounded `pending` queue that could leak `CUevent` handles;
//! - completed pairs are recycled up to [`MAX_RECYCLED`] and excess or faulted pairs are dropped
//!   immediately so driver handle count stays strictly bounded.

use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, Ordering};

use platform::{Completed, CudaEvent, Event, EventFlags, Stream};
use service::lock;

/// Cap on cached event pairs per rank to keep driver handle count bounded.
const MAX_RECYCLED: usize = 32;

/// Nanoseconds per microsecond.
const NS_PER_US: i64 = 1_000;

/// Half-microsecond threshold (`0.5 us`, the hardware quantization floor of `cuEventElapsedTime`):
/// `take_us` rounds to the nearest whole microsecond (ties rounding up) and retains the signed
/// rounding residual in `[-HALF_US_NS, HALF_US_NS - 1]` so consecutive idle drains always return
/// `0` while long-run totals conserve nanoseconds with zero cumulative drift.
const HALF_US_NS: i64 = 500;

/// Non-`Copy`, non-`Clone` linear typestate holding a timing event pair whose `start` event has
/// already been recorded on a copy stream and whose `end` event is not yet recorded.
///
/// Dropping a [`StartedCopy`] without calling [`Self::finish`] (for example when copy submission
/// fails partway through) destroys both [`CudaEvent`] RAII handles cleanly without returning them
/// to the recycling pool.
#[must_use = "call finish(stream) after issuing the copy so its end event is recorded"]
pub(crate) struct StartedCopy {
    start: CudaEvent,
    end: CudaEvent,
}

impl StartedCopy {
    /// Records the closing timing event on `stream` and advances the typestate to [`TimedCopy`].
    pub(crate) fn finish(self, stream: &Stream) -> platform::Result<TimedCopy> {
        self.end.record(stream)?;
        Ok(TimedCopy {
            start: self.start,
            end: self.end,
        })
    }
}

/// Non-`Copy`, non-`Clone` linear typestate holding a timing event pair whose `start` and `end`
/// events have both been recorded around one host-tier copy issue.
///
/// The wrapped [`CudaEvent`] handles remain private to this module so no caller outside
/// `profiling::copies` can touch raw events, duplicate handles, or recycle an in-flight pair.
#[must_use = "hand completed TimedCopy values back to CopyTiming::complete_after or complete_on_error"]
pub(crate) struct TimedCopy {
    start: CudaEvent,
    end: CudaEvent,
}

/// Per-rank host-tier copy timing state shared between one rank's worker thread (`worker-{rank}`)
/// and its copy lander thread (`worker-{rank}-copies`).
#[derive(Default)]
pub(crate) struct CopyTiming {
    /// Observed device copy time in nanoseconds not yet settled into drained whole microseconds,
    /// including signed sub-microsecond rounding error (`[-HALF_US_NS, HALF_US_NS - 1]` after any
    /// drain) so long-run totals have zero drift and idle drains never emit a phantom `1 us`.
    accumulated_ns: AtomicI64,
    /// Completed timing event pairs kept for reuse on this rank's device so frequent host-tier
    /// transfers do not churn `cuEventCreate` / `cuEventDestroy` on the hot copy path.
    recycled: Mutex<Vec<(CudaEvent, CudaEvent)>>,
}

impl CopyTiming {
    /// Creates an empty per-rank copy timing state.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Returns a timing `(start, end)` event pair for this rank's device, reusing a completed pair
    /// from the rank's bounded pool when available. Never holds the pool lock across CUDA calls.
    fn take_pair(&self) -> (CudaEvent, CudaEvent) {
        if let Some(pair) = lock(&self.recycled).pop() {
            return pair;
        }
        let timing = EventFlags {
            timing: true,
            ..EventFlags::default()
        };
        (CudaEvent::new(timing), CudaEvent::new(timing))
    }

    /// Begins timing one host-tier copy issue on `stream`, returning a linear [`StartedCopy`]
    /// whose `start` event has been recorded on `stream`.
    pub(crate) fn start(&self, stream: &Stream) -> platform::Result<StartedCopy> {
        let (start, end) = self.take_pair();
        start.record(stream)?;
        Ok(StartedCopy { start, end })
    }

    /// Folds `pairs` recorded by one completed copy set into this rank's accumulated copy time
    /// and returns completed pairs to the bounded recycling pool.
    ///
    /// Requiring `&Event<Completed>` enforces at compile time that the caller waited on the
    /// completion event recorded behind every pair in `pairs` on the same stream before reading
    /// elapsed times or recycling handles.
    pub(crate) fn complete_after(&self, pairs: Vec<TimedCopy>, _completed: &Event<Completed>) {
        self.fold(pairs, true);
    }

    /// Folds any already-completed pairs after a partial submission or device wait failure,
    /// querying each pair non-blockingly and immediately dropping incomplete or faulted pairs so
    /// `CUevent` handles never leak and are never recycled while in flight.
    pub(crate) fn complete_on_error(&self, pairs: Vec<TimedCopy>) {
        self.fold(pairs, false);
    }

    fn fold(&self, pairs: Vec<TimedCopy>, waited: bool) {
        if pairs.is_empty() {
            return;
        }

        let mut total_ms = 0.0_f64;
        let mut reusable = Vec::new();

        for TimedCopy { start, end } in pairs {
            if !waited {
                match end.query() {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(error) => {
                        tracing::warn!("a host copy's end could not be read: {error}");
                        continue;
                    }
                }
            }

            match start.elapsed_ms(&end) {
                Ok(milliseconds) => {
                    if milliseconds.is_finite() && milliseconds > 0.0 {
                        total_ms += f64::from(milliseconds);
                    }
                    if reusable.len() < MAX_RECYCLED {
                        reusable.push((start, end));
                    }
                }
                Err(error) => tracing::warn!("a host copy's time could not be read: {error}"),
            }
        }

        self.add_ms(total_ms);

        if !reusable.is_empty() {
            let mut pool = lock(&self.recycled);
            let room = MAX_RECYCLED.saturating_sub(pool.len());
            pool.extend(reusable.into_iter().take(room));
        }
    }

    /// Adds observed device copy time in milliseconds to this rank's pending accumulator,
    /// preserving exact sub-microsecond residuals across drains.
    pub(crate) fn add_ms(&self, milliseconds: f64) {
        if !milliseconds.is_finite() || milliseconds <= 0.0 {
            return;
        }
        let raw_ns = (milliseconds * 1_000_000.0).round();
        let ns = if raw_ns >= i64::MAX as f64 {
            i64::MAX
        } else {
            (raw_ns as i64).max(1)
        };
        let _ = self
            .accumulated_ns
            .try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                Some(current.saturating_add(ns))
            });
    }

    /// Drains whole microseconds completed since the last take using nearest-microsecond rounding
    /// (ties rounding up at `HALF_US_NS`), retaining the signed residual in
    /// `[-HALF_US_NS, HALF_US_NS - 1]` (`[-500, +499]` ns).
    ///
    /// Guarantees:
    /// - an isolated transfer `>= 0.5 us` (CUDA event quantization floor) drains `>= 1 us` at once;
    /// - any second drain with no intervening `add_ms` always returns `0` (since the stored
    ///   residual is strictly below `HALF_US_NS`, preventing phantom `1 us` drains on `.5..9 us`
    ///   elapsed measurements);
    /// - `sum(drained_us) * 1000 + accumulated_ns == sum(added_ns)` with `|error| <= 500 ns`
    ///   across arbitrary sequences of drains (zero cumulative drift).
    ///
    /// Never blocks or touches the CUDA driver.
    pub(crate) fn take_us(&self) -> u64 {
        let mut drained = 0;
        let _ = self
            .accumulated_ns
            .try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                if current >= HALF_US_NS {
                    let us =
                        ((current as u64).saturating_add(HALF_US_NS as u64)) / (NS_PER_US as u64);
                    let remainder = i128::from(current) - i128::from(us) * i128::from(NS_PER_US);
                    drained = us;
                    Some(remainder as i64)
                } else {
                    drained = 0;
                    None
                }
            });
        drained
    }

    /// Drains completed host-copy time into a minimal [`proto::report::ForwardStats`] carrying
    /// only the `copy` stream's `busy` microseconds, or `None` when nothing completed since the
    /// last drain.
    pub(crate) fn forward_stats(&self) -> Option<proto::report::ForwardStats> {
        let copied_us = self.take_us();
        if copied_us == 0 {
            return None;
        }
        let mut stats = proto::report::ForwardStats::default();
        stats.stream_us.insert(
            proto::report::StreamTime {
                stream: "copy".to_owned(),
                state: "busy".to_owned(),
            },
            copied_us,
        );
        Some(stats)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use platform::{DeviceAllocation, DeviceId, EventFlags, PinnedBuffer, Stream};

    /// Timing recorded on a rank's copy lander thread (`worker-{rank}-copies`) is drained cleanly
    /// by that rank's worker thread (`worker-{rank}`), while independent ranks stay completely
    /// isolated from one another.
    #[test]
    fn copy_timing_crosses_copy_lander_to_worker_and_isolates_ranks() {
        let rank0 = Arc::new(CopyTiming::new());
        let rank1 = Arc::new(CopyTiming::new());

        let lander0 = Arc::clone(&rank0);
        let lander1 = Arc::clone(&rank1);
        let t0 = std::thread::spawn(move || {
            lander0.add_ms(1.250);
            lander0.add_ms(0.750);
        });
        let t1 = std::thread::spawn(move || {
            lander1.add_ms(3.500);
        });
        t0.join().unwrap();
        t1.join().unwrap();

        assert_eq!(rank0.take_us(), 2_000);
        assert_eq!(rank0.take_us(), 0);
        assert_eq!(rank1.take_us(), 3_500);
        assert_eq!(rank1.take_us(), 0);
    }

    /// Sub-microsecond remainders accumulate across bursts with zero cumulative drift, isolated
    /// transfers `>= 0.5 us` report immediately, and draining a multi-microsecond transfer whose
    /// fractional part is `>= 0.5 us` (such as CUDA's 0.5 us event quantization step) never emits
    /// a phantom `1 us` on the next idle `take_us` or `forward_stats` call.
    #[test]
    fn sub_microsecond_remainders_accumulate_and_round_without_drift() {
        // Isolated sub-microsecond accumulation below then above 0.5 us.
        let timing = CopyTiming::new();
        timing.add_ms(0.000_4);
        assert_eq!(timing.take_us(), 0);
        timing.add_ms(0.000_4);
        // 800 ns >= 500 ns rounds to 1 us, leaving -200 ns signed residual.
        assert_eq!(timing.take_us(), 1);
        assert_eq!(timing.take_us(), 0);

        // Multi-microsecond durations with fractional remainder >= 0.5 us (the CUDA event
        // quantization floor that previously left 500..999 ns and triggered a phantom 1 us on
        // the second idle drain) must drain once and return 0 on every subsequent idle call.
        for ms in [0.000_5, 0.001_5, 0.001_6, 1.234_5, 1.234_9] {
            let single = CopyTiming::new();
            single.add_ms(ms);
            assert!(single.take_us() > 0, "duration {ms} ms must drain positive");
            assert_eq!(
                single.take_us(),
                0,
                "duration {ms} ms must not emit a phantom 1 us on the second idle take_us"
            );
            assert!(
                single.forward_stats().is_none(),
                "duration {ms} ms must not emit phantom ForwardStats after drain"
            );
        }

        // Exact zero-drift conservation across 100 repeated drains for every fractional phase.
        for (ms, expected_total_us) in [
            (0.000_5, 50_u64),
            (0.001_4, 140),
            (0.001_5, 150),
            (0.001_6, 160),
        ] {
            let repeated = CopyTiming::new();
            let mut total = 0_u64;
            for _ in 0..100 {
                repeated.add_ms(ms);
                total += repeated.take_us();
                assert_eq!(
                    repeated.take_us(),
                    0,
                    "consecutive idle take_us must always be 0 for {ms} ms"
                );
            }
            assert_eq!(
                total, expected_total_us,
                "100 drains of {ms} ms must conserve total time without drift"
            );
        }
    }

    /// Recycling never exceeds `MAX_RECYCLED` pairs, reuses cached pairs across threads, and
    /// unrecorded or faulted pairs passed to `complete` are dropped cleanly without leaking.
    #[test]
    fn recycled_event_pool_is_strictly_bounded_and_drops_unrecorded_pairs() {
        let timing = Arc::new(CopyTiming::new());

        // Pre-fill the recycled pool above MAX_RECYCLED via the same cap logic used by `complete`.
        {
            let mut pool = lock(&timing.recycled);
            for _ in 0..MAX_RECYCLED {
                let flags = EventFlags {
                    timing: true,
                    ..EventFlags::default()
                };
                pool.push((CudaEvent::new(flags), CudaEvent::new(flags)));
            }
        }
        assert_eq!(lock(&timing.recycled).len(), MAX_RECYCLED);

        // Taking a pair pops from the pool; unrecorded pairs completed on another thread fail
        // `elapsed_ms` cleanly and are dropped (not leaked or re-inserted into any pending list).
        let lander = Arc::clone(&timing);
        std::thread::spawn(move || {
            let pairs: Vec<_> = (0..(MAX_RECYCLED * 3))
                .map(|_| {
                    let (start, end) = lander.take_pair();
                    TimedCopy { start, end }
                })
                .collect();
            let completed = Event::empty().wait().unwrap();
            lander.complete_after(pairs, &completed);
        })
        .join()
        .unwrap();

        assert!(
            lock(&timing.recycled).len() <= MAX_RECYCLED,
            "recycled pool exceeded MAX_RECYCLED"
        );
        assert_eq!(timing.take_us(), 0);
    }

    /// `forward_stats` emits `("copy", "busy")` once when positive time accumulated and `None`
    /// thereafter.
    #[test]
    fn forward_stats_reports_copy_busy_once() {
        let timing = CopyTiming::new();
        assert!(timing.forward_stats().is_none());

        timing.add_ms(2.345);
        let stats = timing
            .forward_stats()
            .expect("positive copy time must emit ForwardStats");
        assert_eq!(
            stats.stream_us.get(&proto::report::StreamTime {
                stream: "copy".to_owned(),
                state: "busy".to_owned(),
            }),
            Some(&2_345)
        );
        assert!(timing.forward_stats().is_none());
    }

    /// A batch of copies to pinned host memory submitted on a rank's copy lander thread counts
    /// its device time on the rank's worker thread once, and recycles its event pair.
    #[test]
    #[ignore = "[hw:gpu1] requires a CUDA device"]
    fn a_batch_of_host_copies_counts_its_device_time_once() -> platform::Result<()> {
        const BYTES: usize = 256 << 20;
        platform::background::run(platform::Admission::Immediate, |background| {
            let device = DeviceId(0);
            let stream = Stream::with_least_priority(device)?;
            let storage = Arc::new(DeviceAllocation::linear(background, device, BYTES)?);
            let host = Arc::new(PinnedBuffer::new(background, device, BYTES)?);
            let timing = Arc::new(CopyTiming::new());

            let lander_timing = Arc::clone(&timing);
            let lander_result: platform::Result<()> = std::thread::spawn(move || {
                let started = lander_timing.start(&stream)?;
                let half = (BYTES / 2) as u64;
                let (host, storage) = (host.lease(), storage.lease());
                let mut batch = platform::CopyBatch::new();
                batch.push(host.slice(0, half)?, storage.slice(0, half)?)?;
                batch.push(host.slice(half, half)?, storage.slice(half, half)?)?;
                let copied = batch.submit(&stream)?;
                let finished = started.finish(&stream)?;
                let completed = copied.record()?.wait()?;
                lander_timing.complete_after(vec![finished], &completed);
                Ok(())
            })
            .join()
            .unwrap();
            lander_result?;

            assert!(timing.take_us() > 0, "the batch's copies were not counted");
            assert_eq!(timing.take_us(), 0, "a batch's copies are counted once");
            assert_eq!(lock(&timing.recycled).len(), 1);
            Ok(())
        })
    }
}
