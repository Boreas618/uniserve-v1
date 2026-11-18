//! `copy_block`: moving a logical block between two views of different layout.
//!
//! ```text
//! out[c, f, h, w] = source[c, f, h, w]      for every index of the block
//! ```
//!
//! Each side is addressed through its own strides, so one program copies, places a block inside a
//! larger buffer, and permutes axes — a permuted copy is the same kernel with the source's stride
//! vector in the destination's axis order. The strides are **launch scalars** and not compiled
//! constants: a clip's tile shape varies per request, and a module per stride vector would
//! compile one program per resolution, so a captured call would stop being the same program on the
//! next one. A block whose rows are unit-stride whole vectors on both sides is copied a vector at a
//! time when the call says so ([`Args::wide`]).
//!
//! The rank is the block's, four: `[channels, frames, height, width]` for a video latent and
//! `[frames, height, width, channels]` for the raster the media stage reads. A model with a batch axis
//! folds it into the first, which is the caller's business and not a second compilation.
//!
//! Two rules this operator deliberately does **not** have:
//!
//! - **No permutation field.** A permutation is the source's strides permuted; a mode would be a
//!   second way to say the same thing, and the two could disagree.
//! - **No unit-stride rule on the destination.** `crate::operand::row_writable` exists for operators
//!   that store one contiguous row per program; this one walks whatever strides it is given, so a
//!   destination whose innermost axis is not unit stride is legal.
//!
//! There is no arithmetic: the same bits arrive on the other side, which is what makes a reorder
//! bit-exact.

use crate::Operator;
use crate::operand::Operand;

/// The rank of every block this operator moves.
pub const RANK: usize = 4;

/// The arguments of one `copy_block`.
#[derive(Clone, crate::Args)]
pub struct Args<'a> {
    /// The source view, read through its own strides.
    pub source: Operand,
    /// The destination view, whose extents are the block's and whose element type is the
    /// source's.
    #[written]
    pub out: Operand,
    /// The destination's four strides, in the block's axis order.
    ///
    /// A launch value rather than a compiled constant, and stated by the caller rather than read
    /// off `out`, because a caller may address a region of a buffer whose view it built row-major:
    /// the strides say where each element lands, and a view's default strides would not.
    pub out_strides: &'a [i64; RANK],
    /// Whether the block's rows are unit-stride whole vectors on both sides, copied a vector at a
    /// time: every stride but the last's and the last extent a multiple of sixteen elements, both
    /// views on sixteen-byte addresses. A call that says so and holds another block is refused.
    pub wide: bool,
}

/// One block of one view into another.
pub struct CopyBlock;

impl Operator for CopyBlock {
    const NAME: &'static str = proto::module::operator::COPY_BLOCK;

    type Args<'a> = Args<'a>;
}
