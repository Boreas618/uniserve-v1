//! `fill`: one element stored at every position of a row-major window.
//!
//! ```text
//! destination[i] = value
//! ```
//!
//! The destination is a row-major window — a contiguous tensor, or a block of a larger contiguous
//! one, read with the larger one's strides — so a caller sets a whole tensor (`zeros`, a constant)
//! or a slice of one (`const_set`) with the same operator.
//!
//! The value travels as its bits: the caller states the element as it is stored, and a program
//! stores those bits without converting anything. A scalar of the host therefore becomes an
//! element once, on the host, by the host's own conversion, and every implementation of the
//! operator writes the same bytes.
//!
//! The destination holds any element a primitive moves: an FP8 (`f8e4m3`) element is its one
//! byte, so the bits of a zero are the zero byte.


use crate::Operator;
use crate::operand::Operand;

/// The arguments of one `fill`.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// The elements to set: a row-major window.
    #[written]
    pub destination: Operand,
    /// The element to store, as its bits in the low bytes: `f32::to_bits` for an FP32 element, the
    /// sixteen bits of a half-precision one, an integer's two's complement at the element's width.
    pub bits: u64,
}

/// One element stored over a row-major window.
pub struct Fill;

impl Operator for Fill {
    const NAME: &'static str = proto::module::operator::FILL;

    type Args<'a> = Args;
}
