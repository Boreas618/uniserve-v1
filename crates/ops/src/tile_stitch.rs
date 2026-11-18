//! `tile_stitch`: a clip's decoded tiles straight from their tokens into its raster.
//!
//! A video decoder decodes overlapping tiles, each a run of token rows whose rows hold one patch of
//! pixels. The clip's raster is what the reference's unpack and `stitch_tiles` make of them: every
//! pixel belongs to exactly one tile, the first rows and columns of a tile fade against the tile above
//! it and the tile to its left, and what a later tile overlaps is cropped away. So a pixel of the raster
//! is a function of at most three token values, and this operator computes it from them directly:
//!
//! ```text
//! value = token value of the pixel's own tile
//! if the pixel is in the seam with the tile above:    value = fade(above, value, row, seam)
//! if the pixel is in the seam with the tile to the left: value = fade(left, value, column, seam)
//! ```
//!
//! `above` and `left` are those tiles as they were decoded, never as they were blended, which is the
//! stitching rule: a neighbour stays unmodified so a
//! corner is computed in the same order as an edge. `fade` is the overlap blend's arithmetic in the
//! element type at every step: `position / extent`
//! rounds, `1 - that` rounds, each product rounds and their sum rounds.
//!
//! The grid's geometry arrives as two tables, one row per pixel of each axis: the tile of that
//! position along the axis, the position inside that tile, and the width of the seam the position
//! lies in, zero outside one. A table is the model's arithmetic on its canvas, so the kernel holds no
//! tile logic and one module serves every canvas of one element type, channel count and patch.

use crate::Operator;
use crate::operand::Operand;

/// The words of one axis table's row: tile, position inside it, seam width.
pub const TABLE_WIDTH: u64 = 3;

/// The arguments of one stitch.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[tiles · token_rows, channels · patch_frames · patch_side²]`: each tile's tokens in turn.
    pub tokens: Operand,
    /// `[height, 3]` i32: each raster row's tile row, its row inside that tile and its seam.
    pub rows: Operand,
    /// `[width, 3]` i32: each raster column's tile column, its column inside that tile and its seam.
    pub columns: Operand,
    /// `[channels, frames, height, width]`: the clip's raster, possibly a window of a larger one.
    #[written]
    pub out: Operand,
    /// Frames one token carries.
    pub patch_frames: u32,
    /// Rows and columns one token carries.
    pub patch_side: u32,
    /// Tiles in one row of the grid.
    pub tile_columns: u32,
    /// Token rows between one tile's tokens and the next's.
    pub token_rows: u32,
    /// Pixel rows of a tile.
    pub tile_height: u32,
    /// Pixel columns of a tile.
    pub tile_width: u32,
}

/// A clip's tiles into its raster.
pub struct TileStitch;

impl Operator for TileStitch {
    const NAME: &'static str = proto::module::operator::TILE_STITCH;

    type Args<'a> = Args;
}
