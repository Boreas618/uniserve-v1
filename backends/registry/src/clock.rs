//! The base's clock: the one clock every host lends a package (`evoserve::time::Instant::now`),
//! in nanoseconds since the UNIX epoch.
//!
//! A process reads the wall clock once, at its first reading of this clock, and advances it by
//! the monotonic clock from then on (`std::time::Instant`, `CLOCK_MONOTONIC`): an instant maps to
//! the same value whenever it is converted ([`at`]), readings never go backwards within a process
//! when the wall clock is stepped, and every process of a deployment states its instants in the
//! same epoch, as the daemon's observation store, the spans and the events do. Two processes'
//! readings differ by the wall clock's steps between their first readings and by the hosts'
//! clock synchronization, not by an offset of their own.

use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The process's one reading of the wall clock, in nanoseconds since the UNIX epoch, with the
/// monotonic instant it was taken at.
fn origin() -> (Instant, u64) {
    static ORIGIN: OnceLock<(Instant, u64)> = OnceLock::new();

    *ORIGIN.get_or_init(|| {
        let wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, nanoseconds);
        (Instant::now(), wall)
    })
}

/// `span` in whole nanoseconds, saturating.
fn nanoseconds(span: Duration) -> u64 {
    u64::try_from(span.as_nanos()).unwrap_or(u64::MAX)
}

/// The base's clock now: nanoseconds since the UNIX epoch.
pub fn now() -> u64 {
    at(Instant::now())
}

/// The monotonic instant `instant` on the base's clock: nanoseconds since the UNIX epoch. The
/// same instant always converts to the same value.
pub fn at(instant: Instant) -> u64 {
    let (origin, wall) = origin();
    if instant >= origin {
        wall.saturating_add(nanoseconds(instant - origin))
    } else {
        wall.saturating_sub(nanoseconds(origin - instant))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clock states nanoseconds since the UNIX epoch, as the wall clock does, never goes
    /// backwards, and converts an instant to one value.
    #[test]
    fn the_clock_is_unix_nanoseconds_and_monotone() {
        let wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(nanoseconds)
            .unwrap_or_default();
        let first = now();
        assert!(first.abs_diff(wall) < 1_000_000_000, "{first} vs {wall}");

        let instant = Instant::now();
        assert_eq!(at(instant), at(instant));
        assert!(now() >= first);
        assert!(at(instant - Duration::from_secs(1)) + 1_000_000_000 == at(instant));
    }
}
