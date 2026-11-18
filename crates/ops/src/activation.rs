//! Gated activations: the fused activation-times-value pair a transformer's MLP applies.
//!
//! A gated MLP projects one hidden state into two halves and multiplies the activation of one half by
//! the other. Two packings occur, and each is an operator because it has its own stride rule:
//!
//! ```text
//! act_and_mul        out = act(gate) · value            gate and value are two views
//! value_first_swiglu out = value · silu(gate)          one packed [value, gate] view
//! ```
//!
//! Rows are the last axis. In `act_and_mul` the two inputs are arbitrary views whose rows each have
//! one stride (the two halves of a packed projection, or two separately written ones); in
//! `value_first_swiglu` a single contiguous view holds both halves, so a row of the packed input is
//! twice as wide as an output row. `value_first_swiglu` also adds the packed bias and, on request,
//! records each program's largest magnitude for the caller's reduction.
//!
//! The activation runs in FP32 and the product rounds to the output type, which is what the eager
//! expression does.
//!
//! A plain, ungated SiLU or GELU over one buffer (a timestep embedding's `Linear → SiLU → Linear`)
//! is not a gated pair: it is the tensor library's unary function, which `elementwise_unary`
//! computes (`elementwise::UnaryFunction`).

use std::fmt;

use crate::Operator;
use crate::operand::Operand;

/// The activation a gated pair applies to its gate half.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Activation {
    /// `x · sigmoid(x)`.
    Silu,
    /// The exact Gaussian error function's GELU.
    Gelu,
    /// The tanh approximation of GELU.
    GeluTanh,
    /// The logistic sigmoid alone, `1 / (1 + exp(−x))`: an attention's output gate, which no
    /// checkpoint names as an MLP activation.
    Sigmoid,
}

impl Activation {
    /// The name the kernel's activation argument takes.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Silu => "silu",
            Self::Gelu => "gelu",
            Self::GeluTanh => "gelu_tanh",
            Self::Sigmoid => "sigmoid",
        }
    }
}

impl fmt::Display for Activation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The arguments of `act_and_mul`.
#[derive(Clone, crate::Args)]
pub struct ActAndMulArgs {
    /// The gate half: `[..., width]`, its rows one stride apart and its last axis unit-strided.
    pub gate: Operand,
    /// The value half: `[..., width]`, its rows one stride apart and its last axis unit-strided.
    pub value: Operand,
    /// `[..., width]`, contiguous: receives `act(gate) · value`.
    #[written]
    pub out: Operand,
    /// The activation applied to the gate half.
    pub activation: Activation,
    /// Whether the activation is rounded to the gate's element type before the product, for a
    /// caller that needs the eager expression's rounding rather than the fused evaluation.
    pub stepwise: bool,
}

/// The activation of the gate half times the value half.
pub struct ActAndMul;

impl Operator for ActAndMul {
    const NAME: &'static str = proto::module::operator::ACT_AND_MUL;

    type Args<'a> = ActAndMulArgs;
}

/// The arguments of `value_first_swiglu`.
#[derive(Clone, crate::Args)]
pub struct ValueFirstSwigluArgs {
    /// `[..., 2 · width]`, value half first, its last axis unit-strided: the packed projection.
    pub value_gate: Operand,
    /// `[2 · width]`, contiguous: the packed `[value_bias, gate_bias]` bias, added when present.
    pub bias: Option<Operand>,
    /// `[..., width]`, contiguous: receives `value · silu(gate)`.
    #[written]
    pub out: Operand,
    /// `[programs]`, FP32: each program's largest output magnitude, recorded when present.
    #[written]
    pub partials: Option<Operand>,
}

/// `value · silu(gate)` over a packed `[value, gate]` projection.
pub struct ValueFirstSwiglu;

impl Operator for ValueFirstSwiglu {
    const NAME: &'static str = proto::module::operator::VALUE_FIRST_SWIGLU;

    type Args<'a> = ValueFirstSwigluArgs;
}

/// The arguments of `swiglu`.
#[derive(Clone, crate::Args)]
pub struct SwigluArgs {
    /// The value half: `[rows, width]`, its rows one stride apart and its last axis unit-strided.
    pub value: Operand,
    /// The gate half: `[rows, width]`, its rows one stride apart and its last axis unit-strided.
    pub gate: Operand,
    /// `[width]`: the value half's bias, added when present.
    pub value_bias: Option<Operand>,
    /// `[width]`: the gate half's bias, added when present.
    pub gate_bias: Option<Operand>,
    /// `[rows, width]`, contiguous: receives `(value + bias) · silu(gate + bias)`.
    #[written]
    pub out: Operand,
    /// `[programs]`, FP32: each program's largest output magnitude, recorded when present.
    #[written]
    pub partials: Option<Operand>,
}

/// SwiGLU over separate value and gate views, each with its own bias.
pub struct Swiglu;

impl Operator for Swiglu {
    const NAME: &'static str = proto::module::operator::SWIGLU;

    type Args<'a> = SwigluArgs;
}
