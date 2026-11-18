//! The layout rule this crate's own operators still state of their operands: contiguity.
//!
//! The tensor primitives' strided operands, the axes their programs traverse and the words that
//! carry extents and strides are their kernels' (`crates/kernels`).

use crate::operand::Operand;

/// Whether an operand is contiguous: its elements follow each other in row-major order from its
/// address.
///
/// An axis of one element may carry any stride, since no step is ever taken along it.
pub(crate) fn is_contiguous(operand: &Operand) -> bool {
    let mut expected = 1;
    for axis in (0..operand.rank()).rev() {
        let extent = operand.dim(axis);
        if extent != 1 && operand.stride(axis) != expected {
            return false;
        }
        expected *= extent;
    }
    true
}
