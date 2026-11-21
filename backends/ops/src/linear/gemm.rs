//! Dense matrix products.
//!
//! `gemm` is one operator with one shape rule:
//!
//! ```text
//! input  [m, k]        row-major, k elements on the last axis
//! weight [k, n]        (WeightOrder::KxN) or [n, k] (WeightOrder::NxK), as the checkpoint stores it
//! bias   [n]           when the call adds one
//! out    [m, n]        row-major
//! ```
//!
//! The product accumulates in FP32 and rounds once into the output's type. The weight order is
//! an argument because it is the checkpoint's layout, not a choice of the kernel. A call's key is
//! the weight's element type (`gemm/bf16`), so a package that gives a weight another
//! representation registers the product that reads it beside the kernel that loads it.

use crate::Op;
use crate::abi;
use crate::operand::Operand;

/// How the weight matrix is stored.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum WeightOrder {
    /// `[k, n]`: the contraction axis first.
    KxN,
    /// `[n, k]`: the output axis first, as Hugging Face checkpoints store a projection.
    NxK,
}

impl std::fmt::Display for WeightOrder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::KxN => "kxn",
            Self::NxK => "nxk",
        })
    }
}

crate::listed_enumerations!(WeightOrder);

/// The arguments of one product.
#[derive(Clone, crate::Args)]
#[listed]
pub struct Args {
    /// Activations, `[m, k]`.
    pub input: Operand,
    /// The weight, in `order`.
    pub weight: Operand,
    /// The bias, `[n]`, when the product adds one.
    pub bias: Option<Operand>,
    /// The product, `[m, n]`.
    #[written]
    pub out: Operand,
    /// A scalar applied to the product before the bias.
    pub alpha: f32,
    /// How `weight` is stored.
    pub order: WeightOrder,
}

/// The dense product operator.
pub struct Gemm;

impl Op for Gemm {
    const NAME: &'static str = "gemm";

    type Args<'a> = Args;

    /// The weight's element type selects the kernel: `gemm/bf16`, `gemm/f16`.
    fn key(args: &Args) -> String {
        abi::name(args.weight.dtype).to_owned()
    }
}
