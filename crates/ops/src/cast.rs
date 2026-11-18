//! `cast`: every element of a strided input converted to another element type.
//!
//! ```text
//! out[i] = convert(x[i])                     x of `input` elements, out of `output` elements
//! ```
//!
//! The input is read through its strides and the output is contiguous. The element types are
//! `u8`, `u32`, `i16`, `i32`, `i64`, `f16`, `bf16`, `f32` and `f64`.
//!
//! The conversion is the host's `as`:
//!
//! - into an integer from an integer, the low bits are kept, a signed source extending its sign;
//! - into an integer from a float, the value truncates toward zero. A NaN, or a value outside the
//!   target's range, leaves its element unspecified;
//! - into a float, the value rounds to nearest even.
//!
//! A conversion to or from a half-precision type goes through FP32, the one such conversion a
//! program lowers: `i64 → bf16` rounds into FP32 and then into BF16, which is what the tensor
//! library's host conversion does, and `f64 → f16` rounds twice where a direct conversion would
//! round once.
//!
//! A conversion between one type and itself moves elements and is `copy_strided`'s.


use crate::Operator;
use crate::operand::Operand;

/// The arguments of one `cast`.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// The values, at any strides.
    pub x: Operand,
    /// The result: the shape of `x`, contiguous, in the output's element type, which differs from
    /// the input's.
    #[written]
    pub out: Operand,
}

/// Element type conversion over a strided input.
pub struct Cast;

impl Operator for Cast {
    const NAME: &'static str = proto::module::operator::CAST;

    type Args<'a> = Args;
}
