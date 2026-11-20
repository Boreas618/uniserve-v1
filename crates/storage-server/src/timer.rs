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

/// Waits until `expected`, then polls `poll` until it returns `Ok(true)` or fails.
///
/// For backends whose C API exposes no blocking wait or readable descriptor (NIXL, Mooncake
/// Transfer Engine), polls briefly with `yield_now()` so completions arriving right after
/// `expected` pay no timer-wakeup latency, then backs off exponentially (`50 us` to `1 ms`) so
/// congested or slow transfers do not peg a CPU core.
///
/// # Errors
///
/// Propagates the first error returned by `poll`.
pub(crate) fn poll_until<E>(
    expected: Instant,
    mut poll: impl FnMut() -> Result<bool, E>,
) -> Result<(), E> {
    let remaining = expected.saturating_duration_since(Instant::now());
    if !remaining.is_zero() {
        std::thread::sleep(remaining);
    }

    let started = Instant::now();
    let mut backoff = POLL_SLEEP_INITIAL;
    while !poll()? {
        if started.elapsed() < POLL_YIELD_WINDOW {
            std::thread::yield_now();
        } else {
            std::thread::sleep(backoff);
            backoff = (backoff * 2).min(POLL_SLEEP_MAX);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poll_until_returns_once_ready_and_propagates_errors() {
        let mut polls = 0usize;
        poll_until::<&str>(Instant::now(), || {
            polls += 1;
            Ok(polls >= 4)
        })
        .unwrap();
        assert_eq!(polls, 4);

        let err = poll_until(Instant::now(), || Err("transport failed")).unwrap_err();
        assert_eq!(err, "transport failed");
    }
}
