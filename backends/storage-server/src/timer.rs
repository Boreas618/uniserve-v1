//! A one-shot timer the server's loop waits on as it waits on its sockets and pidfds: a
//! `timerfd(2)` on the monotonic clock, readable once the time it was armed for has come. Each
//! waiter that waits for a time (a child's restart, a shoot-down's next question to NVML) owns
//! one, so the loop's `poll(2)` waits on descriptors alone and computes no timeout.

use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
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

/// Initial sleep between consecutive status polls for polling-only RDMA C APIs.
const POLL_SLEEP_INITIAL: Duration = Duration::from_micros(50);

/// Upper bound on exponential backoff sleeps in [`poll_until`].
const POLL_SLEEP_MAX: Duration = Duration::from_millis(1);

/// Action returned by the sleep callback in [`poll_until_cancellable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WaitAction {
    /// Sleep slice elapsed normally without cancellation.
    Continue,
    /// Wake out of `pre_wait` early and poll immediately without aborting a still-running
    /// transfer (used on per-task cancel so a healthy in-flight RDMA chunk can finish cleanly).
    PollNow,
    /// Hard cancellation or server shutdown: run one final non-blocking poll for completion, then
    /// return [`PollError::Cancelled`].
    Cancel,
}

/// Why [`poll_until`] or [`poll_until_cancellable`] returned without observing completion.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PollError<E> {
    /// The underlying poll callback failed.
    Inner(E),
    /// `deadline` passed before `poll` reported completion.
    TimedOut,
    /// The wait was cancelled before `poll` reported completion.
    Cancelled,
}

/// Waits until `expected` (bounded by `deadline`), then polls `poll` with bounded exponential
/// backoff until it returns `Ok(true)`, fails, hits `deadline`, or `wait_slice` returns
/// [`WaitAction::Cancel`].
///
/// Used exclusively for third-party RDMA C APIs (NIXL 1.5.1, Mooncake Transfer Engine) that expose
/// no blocking wait or readable completion descriptor. Before returning [`PollError::Cancelled`],
/// invokes `poll` once so an already-completed transfer settles cleanly without escalating.
///
/// # Errors
///
/// Returns [`PollError::Inner`] on the first error from `poll`, [`PollError::TimedOut`] when
/// `deadline` elapses without completion, or [`PollError::Cancelled`] when `wait_slice` signals
/// [`WaitAction::Cancel`].
pub(crate) fn poll_until_cancellable<E>(
    expected: Instant,
    deadline: Instant,
    mut wait_slice: impl FnMut(Duration) -> WaitAction,
    mut poll: impl FnMut() -> Result<bool, E>,
) -> Result<(), PollError<E>> {
    let wake_at = expected.min(deadline);
    let pre_wait = wake_at.saturating_duration_since(Instant::now());
    if !pre_wait.is_zero() {
        match wait_slice(pre_wait) {
            WaitAction::Continue | WaitAction::PollNow => {}
            WaitAction::Cancel => {
                if poll().map_err(PollError::Inner)? {
                    return Ok(());
                }
                return Err(PollError::Cancelled);
            }
        }
    }

    let mut backoff = POLL_SLEEP_INITIAL;
    loop {
        if poll().map_err(PollError::Inner)? {
            return Ok(());
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(PollError::TimedOut);
        }
        let remaining = deadline.saturating_duration_since(now);
        if wait_slice(backoff.min(remaining)) == WaitAction::Cancel {
            if poll().map_err(PollError::Inner)? {
                return Ok(());
            }
            return Err(PollError::Cancelled);
        }
        backoff = (backoff * 2).min(POLL_SLEEP_MAX);
    }
}

/// Uncancellable convenience wrapper around [`poll_until_cancellable`] using `std::thread::sleep`.
pub(crate) fn poll_until<E>(
    expected: Instant,
    deadline: Instant,
    poll: impl FnMut() -> Result<bool, E>,
) -> Result<(), PollError<E>> {
    poll_until_cancellable(
        expected,
        deadline,
        |duration| {
            std::thread::sleep(duration);
            WaitAction::Continue
        },
        poll,
    )
}

/// Polls an in-flight RDMA transfer with bounded exponential backoff from `expected` until
/// completion, cancellation (`wait_slice`), or timeout past `max(now, expected)`.
///
/// Both NIXL 1.5.1 and Mooncake Transfer Engine expose polling-only completion C APIs; this
/// helper is the single shared completion-wait implementation for both transports.
pub(crate) fn wait_poll_cancellable<W, F>(
    expected: Instant,
    timeout: Duration,
    wait_slice: W,
    poll: F,
) -> Result<(), Error>
where
    W: FnMut(Duration) -> WaitAction,
    F: FnMut() -> Result<bool, Error>,
{
    let deadline = Instant::now().max(expected) + timeout;
    poll_until_cancellable(expected, deadline, wait_slice, poll).map_err(|err| match err {
        PollError::Inner(error) => error,
        PollError::TimedOut => Error::TransferTimeout { timeout },
        PollError::Cancelled => Error::TransferCancelled,
    })
}

/// Uncancellable convenience wrapper around [`wait_poll_cancellable`] for calibration and tests.
pub(crate) fn wait_poll<F>(expected: Instant, timeout: Duration, poll: F) -> Result<(), Error>
where
    F: FnMut() -> Result<bool, Error>,
{
    wait_poll_cancellable(
        expected,
        timeout,
        |duration| {
            std::thread::sleep(duration);
            WaitAction::Continue
        },
        poll,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poll_until_returns_once_ready_and_propagates_errors() {
        let mut polls = 0usize;
        let now = Instant::now();
        poll_until::<&str>(now, now + Duration::from_secs(1), || {
            polls += 1;
            Ok(polls >= 4)
        })
        .unwrap();
        assert_eq!(polls, 4);

        let now = Instant::now();
        let err = poll_until(now, now + Duration::from_secs(1), || {
            Err("transport failed")
        })
        .unwrap_err();
        assert_eq!(err, PollError::Inner("transport failed"));
    }

    #[test]
    fn poll_until_times_out_when_deadline_passes() {
        let now = Instant::now();
        let err =
            poll_until::<&str>(now, now + Duration::from_millis(15), || Ok(false)).unwrap_err();
        assert_eq!(err, PollError::TimedOut);
        assert!(now.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn poll_until_observes_completion_at_deadline_even_when_expected_exceeds_deadline() {
        let now = Instant::now();
        let deadline = now + Duration::from_millis(5);
        let expected = now + Duration::from_secs(60);
        poll_until::<&str>(expected, deadline, || Ok(true)).unwrap();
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
    fn wait_poll_cancellable_aborts_immediately_and_honors_poll_now_and_final_completion() {
        let now = Instant::now();
        // Cancel during a long pre-wait returns `TransferCancelled` immediately without sleeping.
        let mut polls = 0usize;
        let err = wait_poll_cancellable(
            now + Duration::from_secs(60),
            Duration::from_secs(60),
            |_| WaitAction::Cancel,
            || {
                polls += 1;
                Ok(false)
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::TransferCancelled));
        assert_eq!(
            polls, 1,
            "Cancel must perform one final poll before aborting"
        );
        assert!(now.elapsed() < Duration::from_secs(1));

        // If that final poll observes completion, return `Ok(())` cleanly instead of `Cancelled`.
        let now = Instant::now();
        wait_poll_cancellable(
            now + Duration::from_secs(60),
            Duration::from_secs(60),
            |_| WaitAction::Cancel,
            || Ok(true),
        )
        .unwrap();
        assert!(now.elapsed() < Duration::from_secs(1));

        // `PollNow` cuts `pre_wait` short to poll immediately without aborting a running transfer.
        let now = Instant::now();
        let mut polls = 0usize;
        wait_poll_cancellable(
            now + Duration::from_secs(60),
            Duration::from_secs(1),
            |_| WaitAction::PollNow,
            || {
                polls += 1;
                Ok(polls >= 3)
            },
        )
        .unwrap();
        assert_eq!(polls, 3);
        assert!(now.elapsed() < Duration::from_secs(1));
    }
}
