//! `cross_fade`: the seam between two decoded tiles, blended over their overlap.
//!
//! A tiled decoder decodes overlapping tiles and blends their shared band so the seam does not
//! show. The reference's weights are not floats derived at run time but the integer ratio of the
//! position, `i/extent`, evaluated in the decoded dtype — which is what the reference's own arithmetic
//! does, and reproducing it exactly is the difference between a fade and a slightly different fade
//! (`.venv`/`uniserve` reference: `cross_fade` blends `previous[…, -extent + i, …] · (1 - i/extent)`
//! with `current[…, i, …] · (i/extent)` for the leading `extent` positions of one axis).
//!
//! ```text
//! for i < extent along `axis`:
//!     out[..., i, ...] = previous[..., -extent + i, ...] · (1 - i/extent)
//!                      + current [..., i,          ...] · (i/extent)
//! elsewhere along that axis:
//!     out[..., i, ...] = current[..., i, ...]
//! ```
//!
//! `out` may alias `current`: every blended position reads `current` at the same position it writes,
//! and `previous` only at the band, so a single buffer works — which is what the decoder wants, since
//! the tile it keeps is the one it just decoded.
//!
//! **All three views are addressed by their strides**, so an operand may be a view inside a larger
//! raster: a decoded tile sits at a stride of the raster's width, and the seam between two of them
//! is a band whose rows are that same stride apart. The decoder hands over the **seam** — the views
//! `extent` wide along the band axis — and the same program serves a whole tile, where the leading
//! `extent` positions blend and the rest copy. Every view is read or written a row at a time: its
//! last axis is unit-strided and its rows do not overlap.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of one blend.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[channels, frames, height, width]` the tile already written, or the seam band of it: a view
    /// inside the raster, read through its own strides.
    pub previous: Operand,
    /// `[channels, frames, height, width]` the tile just decoded, or the seam band of it; may be the
    /// same buffer as `out`.
    pub current: Operand,
    /// The blended tile, or the seam band written in place.
    #[written]
    pub out: Operand,
    /// Voxels of overlap, blended from `previous` into `current`: the divisor of the weights.
    pub extent: u32,
    /// Which axis of `[channels, frames, height, width]` the overlap runs along: `2` or `3`.
    pub axis: u32,
}

/// The seam between two decoded tiles.
pub struct CrossFade;

impl Operator for CrossFade {
    const NAME: &'static str = proto::module::operator::CROSS_FADE;

    type Args<'a> = Args;
}
