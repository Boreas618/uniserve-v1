//! The activation a gated product applies to its gate half: the vocabulary the routed expert
//! products name theirs by.

use std::fmt;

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
