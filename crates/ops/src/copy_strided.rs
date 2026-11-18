//! `copy_strided`: the elements of a strided source moved into a row-major window.
//!
//! ```text
//! destination[i] = source[i]                 both of one shape and one element type
//! ```
//!
//! The source is read through its strides, so it may be any view: permuted, stepped or broadcast.
//! The destination is a row-major window — a contiguous tensor, or a block of a larger contiguous
//! one, read with the larger one's strides — and its address is where the first element lands,
//! which is how a caller states an element offset. That one form is every copy a tensor library
//! makes:
//!
//! - `copy_strided_src` and `contiguous`: a strided source into a contiguous destination, at an
//!   offset;
//! - `copy2d`: `[rows, columns]` whose row strides differ on the two sides;
//! - `cat`, `pad` and `slice_set`: a source into the block of the result it occupies.
//!
//! No element is converted: the destination receives the source's bits. That holds for every
//! element a primitive moves: an FP8 (`f8e4m3`) tensor is copied, cloned, made contiguous and
//! concatenated as the bytes its elements are.
//!
//! The two operands do not overlap. A caller that moves elements within one tensor reads a
//! source its destination has not reached.


use crate::Operator;
use crate::operand::Operand;

/// The arguments of one `copy_strided`.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// The elements to move, at any strides.
    pub source: Operand,
    /// Where they land: the shape of `source`, a row-major window, starting at its address.
    #[written]
    pub destination: Operand,
}

/// A strided source moved into a row-major window.
pub struct CopyStrided;

impl Operator for CopyStrided {
    const NAME: &'static str = proto::module::operator::COPY_STRIDED;

    type Args<'a> = Args;
}
