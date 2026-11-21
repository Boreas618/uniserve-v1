//! The resource limits of host media work: fixed bounds on what one media operation may hold,
//! whatever extents its caller states.
//!
//! The extents of host media work come from requests and from the packages a deployment runs, so
//! the work is refused, with [`crate::Error::Invalid`], before it allocates beyond these bounds.

/// The most bytes one media operation holds in one buffer: a resampled raster, the intermediate
/// pass and the filter bank it is computed with, a decoded clip or track. A reference video's
/// clip at the largest resolution and duration a deployment serves stays well inside it.
pub const OUTPUT_BYTES: usize = 4 << 30;
