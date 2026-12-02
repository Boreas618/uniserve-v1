//! `reduce`: a strided input folded along some of its axes.
//!
//! ```text
//! sum      out[k] = Σ x[k, r]                over every index r of the reduced axes
//! min      out[k] = min x[k, r]              max likewise
//! absmax   out[k] = max |x[k, r]|            the largest magnitude, of a floating input
//! argmin   out[k] = the first r at which x[k, r] is least, as u32; argmax likewise
//! ```
//!
//! `k` ranges over the axes the call keeps and `r` over the ones it reduces, both in row-major
//! order. The input is read through its strides; the output is contiguous and has the input's
//! shape with every reduced extent one. `sum`, `min` and `max` reduce one or more axes; `argmin`
//! and `argmax` reduce exactly one, and return its index.
//!
//! # Arithmetic
//!
//! A floating sum accumulates in FP32 (FP64 for an FP64 element) and rounds once into the element
//! type; an integer sum wraps. A minimum or a maximum is one of the input's own values, and a
//! largest magnitude the magnitude of one. The first of equal values wins an `argmin` or an
//! `argmax`. A NaN's place in an order is unspecified: a
//! comparison with it is false whichever way a program makes it.
//!
//! A sum over an axis of no element is zero, and its output is launched like any other. A
//! minimum, a maximum, a largest magnitude or an index over no element does not exist and is
//! refused.

use tensor::DType;

use evoserve::primitives::Reduction;

use crate::Op;
use crate::Operand;

crate::listed_enumerations!(Reduction);

/// The element type of `function`'s result over an input of `dtype`: `u32` for a position.
pub fn output(function: Reduction, dtype: DType) -> DType {
    if function.indexes() {
        DType::U32
    } else {
        dtype
    }
}

/// The arguments of one `reduce`.
#[derive(Clone, crate::Args)]
#[listed]
pub struct Args<'a> {
    /// The values, at any strides.
    pub x: Operand,
    /// The result: the shape of `x` with every reduced extent one, contiguous; `u32` for an
    /// index.
    #[written]
    pub out: Operand,
    /// The axes of `x` to reduce, each named once.
    pub axes: &'a [usize],
    /// The function folded with.
    pub function: Reduction,
}

/// A strided input folded along some of its axes.
pub struct Reduce;

impl Op for Reduce {
    const NAME: &'static str = "reduce";

    type Args<'a> = Args<'a>;
}
