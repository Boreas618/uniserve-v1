//! The base's clock.

use std::ops::Sub;

use serde::{Deserialize, Serialize};

pub use std::time::Duration;

/// An instant of the base's clock: nanoseconds since the UNIX epoch, the one clock of every
/// process and host of a deployment, so an instant one process states and one another states
/// compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Instant(pub(crate) u64);

impl Instant {
    /// The instant `nanos` nanoseconds after the UNIX epoch.
    pub const fn from_nanos(nanos: u64) -> Self {
        Self(nanos)
    }

    /// Nanoseconds since the UNIX epoch.
    pub const fn as_nanos(self) -> u64 {
        self.0
    }

    /// The base's clock now.
    pub fn now() -> Self {
        Self(crate::base::now())
    }
}

impl Sub for Instant {
    type Output = Duration;

    fn sub(self, earlier: Self) -> Duration {
        Duration::from_nanos(self.0.saturating_sub(earlier.0))
    }
}

/// `seconds` whole seconds.
pub const fn secs(seconds: u64) -> Duration {
    Duration::from_secs(seconds)
}
