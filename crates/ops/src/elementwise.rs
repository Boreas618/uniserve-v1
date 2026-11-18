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
//! Six binary functions exist on the integer element types alone ([`BinaryFunction::integral`]),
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
//! integer element only the functions closed over the integers exist ([`UnaryFunction::integral`]).

use std::fmt;

use tensor::DType;

use crate::operand::Operand;
use crate::Operator;

/// The function an `elementwise_unary` evaluates.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum UnaryFunction {
    Exp,
    Log,
    Sin,
    Cos,
    Tanh,
    Neg,
    Recip,
    Sqr,
    Sqrt,
    Abs,
    /// The tanh approximation of the Gaussian error linear unit.
    Gelu,
    /// The Gaussian error linear unit through the error function.
    GeluErf,
    Erf,
    Relu,
    Silu,
    Sigmoid,
    Ceil,
    Floor,
    /// The nearest integer, a half away from zero.
    Round,
    Sign,
    /// `x · a + b`, with the call's two scalars.
    Affine,
    /// `xᵃ`, with the call's first scalar.
    Powf,
    /// `x` where it is positive and `(exp(x) − 1) · a` elsewhere, with the call's first scalar.
    Elu,
}

impl UnaryFunction {
    /// Every function.
    pub const ALL: [Self; 23] = [
        Self::Exp,
        Self::Log,
        Self::Sin,
        Self::Cos,
        Self::Tanh,
        Self::Neg,
        Self::Recip,
        Self::Sqr,
        Self::Sqrt,
        Self::Abs,
        Self::Gelu,
        Self::GeluErf,
        Self::Erf,
        Self::Relu,
        Self::Silu,
        Self::Sigmoid,
        Self::Ceil,
        Self::Floor,
        Self::Round,
        Self::Sign,
        Self::Affine,
        Self::Powf,
        Self::Elu,
    ];

    /// Whether the function is closed over the integers, and so exists on an integer element.
    ///
    /// `ceil`, `floor` and `round` are the identity there; the rest wrap as integer arithmetic
    /// does.
    pub const fn integral(self) -> bool {
        matches!(
            self,
            Self::Neg
                | Self::Sqr
                | Self::Abs
                | Self::Relu
                | Self::Ceil
                | Self::Floor
                | Self::Round
                | Self::Sign
                | Self::Affine
        )
    }
}

impl fmt::Display for UnaryFunction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tanh => "tanh",
            Self::Neg => "neg",
            Self::Recip => "recip",
            Self::Sqr => "sqr",
            Self::Sqrt => "sqrt",
            Self::Abs => "abs",
            Self::Gelu => "gelu",
            Self::GeluErf => "gelu_erf",
            Self::Erf => "erf",
            Self::Relu => "relu",
            Self::Silu => "silu",
            Self::Sigmoid => "sigmoid",
            Self::Ceil => "ceil",
            Self::Floor => "floor",
            Self::Round => "round",
            Self::Sign => "sign",
            Self::Affine => "affine",
            Self::Powf => "powf",
            Self::Elu => "elu",
        })
    }
}

/// The arguments of one `elementwise_unary`.
#[derive(Clone, crate::Args)]
pub struct UnaryArgs {
    /// The values, at any strides.
    pub x: Operand,
    /// The result: the shape of `x`, contiguous, in its element type.
    #[written]
    pub out: Operand,
    /// The function evaluated.
    pub function: UnaryFunction,
    /// The function's scalars `a` and `b`: affine's factor and addend, powf's exponent or elu's
    /// factor in the first. A function that takes none reads neither. An integer element takes
    /// them converted as a host cast converts them, saturating at the element type's bounds.
    pub scalars: [f64; 2],
}

/// `out[i] = f(x[i])` over a strided input.
pub struct ElementwiseUnary;

impl Operator for ElementwiseUnary {
    const NAME: &'static str = proto::module::operator::ELEMENTWISE_UNARY;

    type Args<'a> = UnaryArgs;
}

/// The function an `elementwise_binary` evaluates.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BinaryFunction {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    /// The remainder of the floored quotient: zero, or of the sign of the right operand.
    Remainder,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    BitwiseLeftShift,
    /// A shift toward the low bits that repeats the sign bit of a signed element.
    BitwiseRightShift,
}

impl BinaryFunction {
    /// Every function.
    pub const ALL: [Self; 18] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Div,
        Self::Maximum,
        Self::Minimum,
        Self::Eq,
        Self::Ne,
        Self::Lt,
        Self::Le,
        Self::Gt,
        Self::Ge,
        Self::Remainder,
        Self::BitwiseAnd,
        Self::BitwiseOr,
        Self::BitwiseXor,
        Self::BitwiseLeftShift,
        Self::BitwiseRightShift,
    ];

    /// Whether the function exists on the integer element types alone.
    pub const fn integral(self) -> bool {
        matches!(
            self,
            Self::Remainder
                | Self::BitwiseAnd
                | Self::BitwiseOr
                | Self::BitwiseXor
                | Self::BitwiseLeftShift
                | Self::BitwiseRightShift
        )
    }

    /// Whether the function is a comparison, whose result is `u8`: one where it holds, zero
    /// where it does not.
    pub const fn compares(self) -> bool {
        matches!(
            self,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge
        )
    }

    /// The element type of the result over operands of `dtype`.
    pub const fn output(self, dtype: DType) -> DType {
        if self.compares() { DType::U8 } else { dtype }
    }
}

impl fmt::Display for BinaryFunction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Maximum => "maximum",
            Self::Minimum => "minimum",
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
            Self::Remainder => "remainder",
            Self::BitwiseAnd => "bitwise_and",
            Self::BitwiseOr => "bitwise_or",
            Self::BitwiseXor => "bitwise_xor",
            Self::BitwiseLeftShift => "bitwise_left_shift",
            Self::BitwiseRightShift => "bitwise_right_shift",
        })
    }
}

/// The arguments of one `elementwise_binary`.
#[derive(Clone, crate::Args)]
pub struct BinaryArgs {
    /// The left operand, at any strides; a zero stride repeats an axis.
    pub lhs: Operand,
    /// The right operand, in the shape of `lhs`, at any strides.
    pub rhs: Operand,
    /// The result: the shape of `lhs`, contiguous; `u8` for a comparison.
    #[written]
    pub out: Operand,
    /// The function evaluated.
    pub function: BinaryFunction,
}

/// `out[i] = lhs[i] ∘ rhs[i]` over two strided inputs.
pub struct ElementwiseBinary;

impl Operator for ElementwiseBinary {
    const NAME: &'static str = proto::module::operator::ELEMENTWISE_BINARY;

    type Args<'a> = BinaryArgs;
}

/// The arguments of one `elementwise_where`.
#[derive(Clone, crate::Args)]
pub struct WhereArgs {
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
pub struct ElementwiseWhere;

impl Operator for ElementwiseWhere {
    const NAME: &'static str = proto::module::operator::ELEMENTWISE_WHERE;

    type Args<'a> = WhereArgs;
}
