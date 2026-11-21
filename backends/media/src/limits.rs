//! The resource limits of host media work: fixed bounds on what one media operation may hold,
//! whatever extents its caller states.
//!
//! The extents of host media work come from requests and from the packages a deployment runs, so
//! the work is refused, with [`crate::Error::Invalid`], before it allocates beyond these bounds.
//! FFmpeg work runs in the `uniserve-media` child ([`crate::subprocess`]), whose calls and
//! process the remaining limits bound.

use std::time::Duration;

/// The most bytes one media operation holds in one buffer: a resampled raster, the intermediate
/// pass and the filter bank it is computed with, a decoded clip or track. A reference video's
/// clip at the largest resolution and duration a deployment serves stays well inside it.
pub const OUTPUT_BYTES: usize = 4 << 30;

/// The longest one call to the `uniserve-media` child runs: the child stops reading and decoding
/// media at this deadline and fails the call, and the parent ends (kills and reaps) a child that
/// has not answered [`CALL_GRACE`] after it.
pub const CALL_DEADLINE: Duration = Duration::from_secs(60);

/// How long past a call's deadline the parent waits for the child's own answer before it ends the
/// child.
pub const CALL_GRACE: Duration = Duration::from_secs(1);

/// The address space of the `uniserve-media` child (`RLIMIT_AS`): its decoders' frame pools and
/// threads, the media it maps and the largest output it holds ([`OUTPUT_BYTES`]) fit inside it
/// several times over.
pub const CHILD_ADDRESS_SPACE: u64 = 32 << 30;

/// The CPU time one call to the `uniserve-media` child may use (`RLIMIT_CPU`, rearmed before every
/// call): sixteen threads, FFmpeg's most automatic decoder threads, busy for the whole
/// [`CALL_DEADLINE`].
pub const CALL_CPU: Duration = Duration::from_secs(16 * CALL_DEADLINE.as_secs());
