//! `difference`: what the comparison of an update's two sides measures a pair of tensors with
//! (`evoserve::primitives::Difference`, whose kernel a package registers).
//!
//! ```text
//! out[0] = max |candidate[i] − reference[i]|   over the positions where they disagree
//! out[1] = max |reference[i]|                  over the reference's finite elements
//! ```
//!
//! Both inputs are of one shape and element type, read through their strides, each element
//! compared as the FP32 number it denotes; two NaN agree as two equal values do, and a
//! disagreeing pair whose difference is NaN makes `out[0]` NaN. `out` is FP32 `[2]`, written
//! whole.

use crate::Op;
use crate::operand::Operand;

/// The arguments of one `difference`.
#[derive(Clone, crate::Args)]
#[listed]
pub struct Args {
    /// The tensor the serving side wrote.
    pub reference: Operand,
    /// The tensor the candidate wrote in its place.
    pub candidate: Operand,
    /// The difference and the reference's largest magnitude, FP32 `[2]`.
    #[written]
    pub out: Operand,
}

/// The difference of two tensors of one shape.
pub struct Difference;

impl Op for Difference {
    const NAME: &'static str = "difference";

    type Args<'a> = Args;
}
