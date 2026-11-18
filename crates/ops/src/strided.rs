//! The layout rules this crate's own operators still state of their operands: contiguity, and
//! the shadow buffer of a destination that is a row-major window.
//!
//! The tensor primitives' strided operands, the axes their programs traverse and the words that
//! carry extents and strides are their kernels' (`crates/kernels`).

use crate::operand::Operand;
use crate::Twins;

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

/// The elements from an operand's address to its last element, inclusive: the storage a strided
/// operand reaches.
pub(crate) fn span(operand: &Operand) -> u64 {
    let last = operand
        .dims()
        .iter()
        .zip(operand.strides())
        .map(|(&extent, &stride)| {
            (extent as u64)
                .saturating_sub(1)
                .saturating_mul(stride as u64)
        })
        .fold(0_u64, u64::saturating_add);
    last.saturating_add(1)
}

/// The shadow buffer of a destination that is a row-major window, for an operator's `shadow`.
///
/// A contiguous destination is written whole, so its shadow buffer needs none of its bytes. A
/// window leaves the elements between its own untouched: its shadow buffer is the storage the
/// window reaches, with that storage's bytes copied in, and the window keeps its strides inside
/// it. The two sides of the comparison then differ only where the operator wrote.
pub(crate) fn shadow_window(destination: Operand, twins: &mut Twins) -> Operand {
    if is_contiguous(&destination) {
        return twins.shadow_of(destination);
    }

    let reached = Operand::new(destination.ptr, destination.dtype, &[span(&destination)]);
    destination.at(twins.in_place(reached).ptr)
}
