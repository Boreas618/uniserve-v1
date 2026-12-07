//! A one-shot timer the server's loop waits on as it waits on its sockets and pidfds: a
//! `timerfd(2)` on the monotonic clock, readable once the time it was armed for has come. Each
//! waiter that waits for a time (a child's restart, a shoot-down's next question to NVML) owns
//! one, so the loop's `poll(2)` waits on descriptors alone and computes no timeout.

use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rustix::time::{
    Itimerspec, TimerfdClockId, TimerfdFlags, TimerfdTimerFlags, Timespec, timerfd_create,
    timerfd_gettime, timerfd_settime,
};

use crate::Error;

/// A one-shot monotonic timer.
pub(crate) struct Timer(OwnedFd);

impl Timer {
    /// A timer that is not armed.
    ///
    /// # Errors
    ///
    /// Fails when the kernel cannot create the timer.
    pub(crate) fn new() -> io::Result<Self> {
        let flags = TimerfdFlags::CLOEXEC | TimerfdFlags::NONBLOCK;
        Ok(Self(timerfd_create(TimerfdClockId::Monotonic, flags)?))
    }

    /// Arms the timer to fire once `after` from now, replacing any earlier arming. A zero
    /// duration fires at once (the kernel reads a zero time as disarming, so it is one
    /// nanosecond).
    ///
    /// # Errors
    ///
    /// Fails when the duration does not fit the kernel's time.
    pub(crate) fn arm(&self, after: Duration) -> io::Result<()> {
        let after = after.max(Duration::from_nanos(1));
        let value = Timespec::try_from(after).map_err(|_| io::Error::other("a time too far"))?;
        let zero = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let spec = Itimerspec {
            it_interval: zero,
            it_value: value,
        };
        timerfd_settime(&self.0, TimerfdTimerFlags::empty(), &spec)?;
        Ok(())
    }

    /// Disarms the timer and forgets a firing not yet taken.
    pub(crate) fn disarm(&self) {
        let zero = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let spec = Itimerspec {
            it_interval: zero,
            it_value: zero,
        };
        // Disarming a timer the server created cannot fail.
        let _ = timerfd_settime(&self.0, TimerfdTimerFlags::empty(), &spec);
        let _ = self.fired();
    }

    /// Whether the timer fired since it was armed, taking the firing: it then reads as not
    /// fired until it is armed again and fires.
    pub(crate) fn fired(&self) -> bool {
        let mut expirations = [0_u8; 8];
        matches!(rustix::io::read(&self.0, &mut expirations), Ok(8))
    }

    /// The time left before the timer fires; `None` when it is not armed or already fired.
    pub(crate) fn remaining(&self) -> Option<Duration> {
        let spec = timerfd_gettime(&self.0).ok()?;
        let value = spec.it_value;
        let left = Duration::new(
            u64::try_from(value.tv_sec).ok()?,
            u32::try_from(value.tv_nsec).ok()?,
        );
        (!left.is_zero()).then_some(left)
    }
}

impl AsFd for Timer {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

/// The host's monotonic clock in nanoseconds, the clock of the buffer pool tasks' deadlines.
pub(crate) fn monotonic() -> u64 {
    let now = rustix::time::clock_gettime(rustix::time::ClockId::Monotonic);
    (now.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(now.tv_nsec as u64)
}

/// How long [`poll_until`] yields before switching to bounded exponential sleeps.
const POLL_YIELD_WINDOW: Duration = Duration::from_micros(50);

/// Initial sleep after [`POLL_YIELD_WINDOW`] elapses without completion.
const POLL_SLEEP_INITIAL: Duration = Duration::from_micros(50);

/// Upper bound on backoff sleeps in [`poll_until`].
const POLL_SLEEP_MAX: Duration = Duration::from_millis(1);

/// Maximum sleep slice before rechecking cancellation during the pre-`expected` wait.
const POLL_CANCEL_SLICE: Duration = Duration::from_millis(5);

/// Why [`poll_until`] returned without observing completion.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PollError<E> {
    /// The underlying poll callback failed.
    Inner(E),
    /// `deadline` passed before `poll` reported completion.
    TimedOut,
    /// The caller's cancellation flag became set.
    Cancelled,
}

/// Waits until `expected` (bounded by `deadline`), then polls `poll` until it returns `Ok(true)`,
/// fails, hits `deadline`, or observes `cancelled`.
///
/// For backends whose C API exposes no blocking wait or readable descriptor (NIXL, Mooncake
/// Transfer Engine), polls briefly with `yield_now()` so completions arriving right after
/// `expected` pay no timer-wakeup latency, then backs off exponentially (`50 us` to `1 ms`) so
/// congested or slow transfers do not peg a CPU core.
///
/// # Errors
///
/// Returns [`PollError::Inner`] on the first error from `poll`, [`PollError::Cancelled`] when
/// `cancelled` is set, or [`PollError::TimedOut`] when `deadline` elapses without completion.
pub(crate) fn poll_until<E>(
    expected: Instant,
    deadline: Instant,
    cancelled: Option<&AtomicBool>,
    mut poll: impl FnMut() -> Result<bool, E>,
) -> Result<(), PollError<E>> {
    let is_cancelled = || cancelled.is_some_and(|flag| flag.load(Ordering::Acquire));

    if is_cancelled() {
        return Err(PollError::Cancelled);
    }

    // Never sleep past `deadline`, and wake periodically when cancellation can arrive.
    let wake_at = expected.min(deadline);
    loop {
        let remaining = wake_at.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let step = if cancelled.is_some() {
            remaining.min(POLL_CANCEL_SLICE)
        } else {
            remaining
        };
        std::thread::sleep(step);
        if is_cancelled() {
            return Err(PollError::Cancelled);
        }
    }

    let started = Instant::now();
    let mut backoff = POLL_SLEEP_INITIAL;
    loop {
        if is_cancelled() {
            return Err(PollError::Cancelled);
        }
        if poll().map_err(PollError::Inner)? {
            return Ok(());
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(PollError::TimedOut);
        }
        let remaining = deadline.saturating_duration_since(now);
        if started.elapsed() < POLL_YIELD_WINDOW {
            std::thread::yield_now();
        } else {
            std::thread::sleep(backoff.min(remaining));
            backoff = (backoff * 2).min(POLL_SLEEP_MAX);
        }
    }
}

/// Polls an in-flight RDMA transfer with bounded exponential backoff from `expected` until
/// completion or timeout past `max(now, expected)`.
///
/// Both NIXL 1.5.1 and Mooncake Transfer Engine expose polling-only completion C APIs; this
/// helper is the single shared completion-wait implementation for both transports.
pub(crate) fn wait_poll<F>(expected: Instant, timeout: Duration, poll: F) -> Result<(), Error>
where
    F: FnMut() -> Result<bool, Error>,
{
    let deadline = Instant::now().max(expected) + timeout;
    // Nothing cancels the wait: only the poll's end, or the timeout, ends it.
    poll_until(expected, deadline, None, poll).map_err(|err| match err {
        PollError::Inner(error) => error,
        PollError::TimedOut | PollError::Cancelled => Error::TransferTimeout { timeout },
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn poll_until_returns_once_ready_and_propagates_errors() {
        let mut polls = 0usize;
        let now = Instant::now();
        poll_until::<&str>(now, now + Duration::from_secs(1), None, || {
            polls += 1;
            Ok(polls >= 4)
        })
        .unwrap();
        assert_eq!(polls, 4);

        let now = Instant::now();
        let err = poll_until(now, now + Duration::from_secs(1), None, || {
            Err("transport failed")
        })
        .unwrap_err();
        assert_eq!(err, PollError::Inner("transport failed"));
    }

    #[test]
    fn poll_until_times_out_when_deadline_passes() {
        let now = Instant::now();
        let err = poll_until::<&str>(now, now + Duration::from_millis(15), None, || Ok(false))
            .unwrap_err();
        assert_eq!(err, PollError::TimedOut);
        assert!(now.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn poll_until_observes_completion_at_deadline_even_when_expected_exceeds_deadline() {
        let now = Instant::now();
        let deadline = now + Duration::from_millis(5);
        let expected = now + Duration::from_secs(60);
        poll_until::<&str>(expected, deadline, None, || Ok(true)).unwrap();
        assert!(now.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn wait_poll_handles_completion_and_timeout() {
        let now = Instant::now();
        let mut polls = 0;
        wait_poll(now, Duration::from_secs(1), || {
            polls += 1;
            Ok(polls >= 2)
        })
        .unwrap();
        assert_eq!(polls, 2);

        let err = wait_poll(now, Duration::from_millis(5), || Ok(false)).unwrap_err();
        assert!(matches!(err, Error::TransferTimeout { .. }));
    }

    #[test]
    fn poll_until_interrupts_pre_expected_sleep_and_active_poll_on_cancellation() {
        // Cancellation during a long pre-expected sleep wakes promptly.
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancelled);
        let trigger = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            flag.store(true, Ordering::Release);
        });
        let now = Instant::now();
        let err = poll_until::<&str>(
            now + Duration::from_secs(30),
            now + Duration::from_secs(60),
            Some(&cancelled),
            || Ok(false),
        )
        .unwrap_err();
        trigger.join().unwrap();
        assert_eq!(err, PollError::Cancelled);
        assert!(now.elapsed() < Duration::from_secs(1));

        // Cancellation during active polling exits promptly too.
        let active_cancelled = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&active_cancelled);
        let trigger = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            flag.store(true, Ordering::Release);
        });
        let now = Instant::now();
        let err = poll_until::<&str>(
            now,
            now + Duration::from_secs(60),
            Some(&active_cancelled),
            || Ok(false),
        )
        .unwrap_err();
        trigger.join().unwrap();
        assert_eq!(err, PollError::Cancelled);
        assert!(now.elapsed() < Duration::from_secs(1));
    }
}
