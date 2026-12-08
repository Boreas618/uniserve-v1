//! The elementwise primitives: `elementwise_unary`, `elementwise_binary` and `elementwise_where`.
//!
//! ```text
//! elementwise_unary    out[i] = f(x[i])
//! elementwise_binary   out[i] = lhs[i] ∘ rhs[i]         (arithmetic, integer and bit operations,
//!                                                        or a comparison writing u8)
//! elementwise_where    out[i] = condition[i] ≠ 0 ? on_true[i] : on_false[i]
//! ```
//!
//! A selection converts nothing, so its values are any element a primitive moves, an FP8
//! (`f8e4m3`) element included; the other two operators compute, on `u8`, `u32`, `i16`, `i32`,
//! `i64`, `f16`, `bf16`, `f32` and `f64`.
//!
//! `i` ranges over one shape that every operand of a call has. An input is read through its
//! strides, so a permuted view needs no copy and a broadcast operand is one whose stride is zero
//! along the axes it repeats; the output is contiguous.
//!
//! # Arithmetic
//!
//! A half-precision element is widened to FP32, the function is evaluated in FP32, and the result
//! rounds to nearest even once into the element type; FP32 and FP64 evaluate in their own type.
//! An integer evaluates in its own type and wraps, and an integer quotient truncates toward zero;
//! a zero integer divisor leaves its element unspecified. `maximum` and `minimum` return the
//! left operand unless the right one is strictly beyond it, and a comparison with a NaN is false
//! (`ne` alone is true), as IEEE 754 orders them.
//!
//! Six binary functions exist on the integer element types alone (`hlse::primitives::Binary::integral`),
//! named as PyTorch names them and exact as all integer arithmetic is:
//!
//! ```text
//! remainder            lhs − rhs · ⌊lhs / rhs⌋: zero, or of the sign of rhs (torch.remainder)
//! bitwise_and          lhs & rhs          bitwise_or     lhs | rhs          bitwise_xor   lhs ^ rhs
//! bitwise_left_shift   lhs << rhs         bitwise_right_shift   lhs >> rhs
//! ```
//!
//! A right shift repeats the sign bit of a signed element and clears the high bits of an
//! unsigned one. A shift count that is negative or not below the element's width in bits, and a
//! zero divisor of a `remainder`, leave their element unspecified; the remainder of the smallest
//! signed value by minus one is zero.
//!
//! The unary functions follow the tensor library's host formulas:
//!
//! ```text
//! recip     1 / x                       sqr       x · x
//! relu      max(x, 0)                   sign      (x > 0) − (x < 0)
//! sigmoid   1 / (1 + exp(−x))           silu      x / (1 + exp(−x))
//! gelu      x / (1 + exp(−√(8/π) · x · (1 + 0.044715 · x²)))
//! gelu_erf  0.5 · x · erfc(−x / √2)
//! round     the nearest integer, a half away from zero
//! affine    x · a + b                   powf      xᵃ
//! elu       x > 0 ? x : (exp(x) − 1) · a
//! ```
//!
//! `gelu` is the tanh approximation `0.5·x·(1 + tanh(√(2/π)·x·(1 + 0.044715·x²)))` written as one
//! logistic, which is the same function with one exponential and no cancellation at either end.
//! `gelu_erf` is the exact GELU `x·Φ(x)` through the complementary error function, which keeps its
//! relative accuracy where `1 + erf(x/√2)` cancels (to exactly zero in FP32 below `x ≈ −5.5`). `a`
//! and `b` are the scalars of the call, converted to the type the function evaluates in. On an
//! integer element only the functions closed over the integers exist (`hlse::primitives::Unary::integral`).

use tensor::DType;

use hlse::primitives::{Binary, Unary};

use crate::Op;
use crate::Operand;

crate::listed_enumerations!(Unary, Binary);

/// The arguments of one `elementwise_unary`.
#[derive(Clone, crate::Args)]
#[listed]
pub(crate) struct UnaryArgs {
    /// The values, at any strides.
    pub x: Operand,
    /// The result: the shape of `x`, contiguous, in its element type.
    #[written]
    pub out: Operand,
    /// The function evaluated.
    pub function: Unary,
    /// The function's scalars `a` and `b`: affine's factor and addend, powf's exponent or elu's
    /// factor in the first. A function that takes none reads neither. An integer element takes
    /// them converted as a host cast converts them, saturating at the element type's bounds.
    pub scalars: [f64; 2],
}

/// `out[i] = f(x[i])` over a strided input.
pub(crate) struct ElementwiseUnary;

impl Op for ElementwiseUnary {
    const NAME: &'static str = "elementwise_unary";

    type Args<'a> = UnaryArgs;
}

/// The element type `function` writes over inputs of `dtype`: `u8` for a comparison, the inputs'
/// own otherwise.
pub(crate) fn output(function: Binary, dtype: DType) -> DType {
    if function.compares() {
        DType::U8
    } else {
        dtype
    }
}

/// The arguments of one `elementwise_binary`.
#[derive(Clone, crate::Args)]
#[listed]
pub(crate) struct BinaryArgs {
    /// The left operand, at any strides; a zero stride repeats an axis.
    pub lhs: Operand,
    /// The right operand, in the shape of `lhs`, at any strides.
    pub rhs: Operand,
    /// The result: the shape of `lhs`, contiguous; `u8` for a comparison.
    #[written]
    pub out: Operand,
    /// The function evaluated.
    pub function: Binary,
}

/// `out[i] = lhs[i] ∘ rhs[i]` over two strided inputs.
pub(crate) struct ElementwiseBinary;

impl Op for ElementwiseBinary {
    const NAME: &'static str = "elementwise_binary";

    type Args<'a> = BinaryArgs;
}

/// The arguments of one `elementwise_where`.
#[derive(Clone, crate::Args)]
#[listed]
pub(crate) struct WhereArgs {
    /// The condition, at any strides, of `u8`, `u32` or `i64` elements: an element is taken from
    /// `on_true` where it is not zero.
    pub condition: Operand,
    /// The values where the condition holds, in the shape of `condition`, at any strides.
    pub on_true: Operand,
    /// The values where it does not, in the shape of `condition`, at any strides.
    pub on_false: Operand,
    /// The result: the shape of `condition`, contiguous, in the values' element type.
    #[written]
    pub out: Operand,
}

/// `out[i] = condition[i] ≠ 0 ? on_true[i] : on_false[i]` over three strided inputs.
pub(crate) struct ElementwiseWhere;

impl Op for ElementwiseWhere {
    const NAME: &'static str = "elementwise_where";

    type Args<'a> = WhereArgs;
}
