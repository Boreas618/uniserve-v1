//! The resource limits of host media work: fixed bounds on what one media operation may hold,
//! whatever extents its caller states.
//!
//! The extents of host media work come from requests and from the packages a deployment runs, so
//! the work is refused, with [`crate::Error::Invalid`], before it allocates beyond these bounds.
//! FFmpeg work runs in the `evoserve-media` child ([`crate::subprocess`]), whose calls and
//! process the remaining limits bound.

use std::time::Duration;

use crate::{Error, Result};

/// The most bytes one media operation holds in one buffer: a resampled raster, the intermediate
/// pass and the filter bank it is computed with, a decoded clip or track. A reference video's
/// clip at the largest resolution and duration a deployment serves stays well inside it.
pub const OUTPUT_BYTES: usize = 4 << 30;

/// The number of `T` elements of the buffer `what` whose extents are `factors`.
///
/// # Errors
///
/// [`Error::Invalid`] when the product overflows or the buffer exceeds [`OUTPUT_BYTES`].
pub(crate) fn elements<T>(what: &str, factors: &[usize]) -> Result<usize> {
    factors
        .iter()
        .try_fold(1usize, |product, &factor| product.checked_mul(factor))
        .filter(|&count| {
            count
                .checked_mul(size_of::<T>())
                .is_some_and(|bytes| bytes <= OUTPUT_BYTES)
        })
        .ok_or_else(|| {
            Error::Invalid(format!(
                "{what} of extents {factors:?} exceeds the {OUTPUT_BYTES} bytes one media \
                 operation may hold"
            ))
        })
}

/// The longest one call to the `evoserve-media` child runs: the child stops reading and decoding
/// media at this deadline and fails the call, and the parent ends (kills and reaps) a child that
/// has not answered [`CALL_GRACE`] after it.
pub const CALL_DEADLINE: Duration = Duration::from_secs(60);

/// How long past a call's deadline the parent waits for the child's own answer before it ends the
/// child.
pub const CALL_GRACE: Duration = Duration::from_secs(1);

/// The address space of the `evoserve-media` child (`RLIMIT_AS`): its decoders' frame pools and
/// threads, the media it maps and the largest output it holds ([`OUTPUT_BYTES`]) fit inside it
/// several times over.
pub const CHILD_ADDRESS_SPACE: u64 = 32 << 30;

/// The most `evoserve-media` children one supervisor keeps for stateless calls
/// ([`crate::subprocess::SupervisedClient`]), beside the one holding mux and container sessions:
/// that many calls run at once, each on its own child, so a call that does not end holds one
/// child until its deadline rather than every call. Each child is bounded by
/// [`CHILD_ADDRESS_SPACE`] and holds at most an [`OUTPUT_BYTES`] result at a time.
pub const CHILD_PROCESSES: usize = 4;

/// The CPU time one call to the `evoserve-media` child may use (`RLIMIT_CPU`, rearmed before every
/// call): sixteen threads, FFmpeg's most automatic decoder threads, busy for the whole
/// [`CALL_DEADLINE`].
pub const CALL_CPU: Duration = Duration::from_secs(16 * CALL_DEADLINE.as_secs());
