//! The wall clock the daemon states times on: nanoseconds since the Unix epoch, the clock of
//! `evoserve::time::Instant`, of the observation store's rows, of the events lent to controllers
//! and of the arrivals an exec hands its successor.

use std::time::SystemTime;

/// Nanoseconds since the Unix epoch at `time`: a time before the epoch (a clock set back) is the
/// epoch, and one past `u64::MAX` nanoseconds (the year 2554) saturates.
pub(crate) fn unix_nanos(time: SystemTime) -> u64 {
    time.duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |since| {
            u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
        })
}

/// [`unix_nanos`] now.
pub(crate) fn now_unix_nanos() -> u64 {
    unix_nanos(SystemTime::now())
}
