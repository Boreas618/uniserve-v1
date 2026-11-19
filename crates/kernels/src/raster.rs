//! What the media kernels that traverse a raster a row at a time share: the rule a strided view meets
//! and the outer strides its program takes as words.
//!
//! A decoder writes each tile into its own sub-region of one bigger raster, and reads the seam
//! between two tiles as views inside it, so a raster operand is a strided block by construction.
//! What a row-at-a-time traversal needs of it, and no more: the innermost axis is unit-strided, so a row
//! is read or written contiguously and the inner loop vectorizes, and no two rows overlap, so each
//! outer stride is at least the sweep of the axes inside it. A transposed view is refused: nobody
//! synthesizes one, and allowing it would put a gather in the inner loop for no caller.

use ops::{Error, Operand, Result};

/// The outer strides of `view`, in elements and axis order (`[channel, frame, row]` of a four-axis
/// raster), once it meets the row rule; `role` names it in a refusal of `operator`'s.
///
/// The innermost stride is 1 by the rule and never travels.
///
/// # Errors
///
/// A view whose last axis is not unit-strided, or one whose rows overlap.
pub(crate) fn row_strides(view: &Operand, operator: &'static str, role: &str) -> Result<Vec<u64>> {
    if view.rank() == 0 || view.last_stride() != 1 {
        return Err(Error::argument(
            operator,
            format!(
                "a {role} read or written a row at a time must be unit-strided along its last \
                 axis; found strides {:?}",
                view.strides()
            ),
        ));
    }
    for axis in (0..view.rank() - 1).rev() {
        let inner = view.dim(axis + 1) * view.stride(axis + 1);
        if view.stride(axis) < inner {
            return Err(Error::argument(
                operator,
                format!(
                    "axis {axis} of the {role} advances by {} but its inner axes span {inner}: \
                     the rows would overlap",
                    view.stride(axis)
                ),
            ));
        }
    }
    Ok((0..view.rank() - 1).map(|axis| view.stride(axis)).collect())
}

/// `value`, a launch word the program reads as a `u32`, or the refusal naming `what`.
pub(crate) fn word(operator: &'static str, what: &str, value: u64) -> Result<u32> {
    u32::try_from(value).map_err(|_| {
        Error::argument(
            operator,
            format!("{what} of {value} does not fit a kernel parameter"),
        )
    })
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;
    use tensor::DType;

    use super::*;

    fn view(shape: &[u64], strides: &[u64]) -> Operand {
        Operand::with_strides(DevicePtr::from_address(0x1000), DType::BF16, shape, strides)
    }

    #[test]
    fn a_row_major_destination_is_writable_and_so_is_a_block_of_a_bigger_one() {
        // A contiguous `[2, 3, 8, 16]` raster: the outer strides are the row-major ones.
        let tile = view(&[2, 3, 8, 16], &[384, 128, 16, 1]);
        assert_eq!(
            row_strides(&tile, "test", "destination").unwrap(),
            [384, 128, 16]
        );

        // The same tile placed at an origin inside a `[2, 6, 64, 128]` parent: the parent's
        // strides are the tile's, and only the base address moved — the decoder's case.
        let placed = view(&[2, 3, 8, 16], &[49152, 8192, 128, 1]);
        assert_eq!(
            row_strides(&placed, "test", "destination").unwrap(),
            [49152, 8192, 128]
        );
    }

    #[test]
    fn a_transposed_or_overlapping_view_is_refused() {
        // The last axis is not unit-strided: a row would be a gather.
        assert!(row_strides(&view(&[2, 3, 8, 16], &[384, 128, 1, 8]), "test", "source").is_err());
        // The rows overlap: the row stride is shorter than a row.
        assert!(row_strides(&view(&[2, 3, 8, 16], &[384, 128, 8, 1]), "test", "source").is_err());
        // The planes overlap, which a row-size check alone would miss.
        assert!(row_strides(&view(&[2, 3, 8, 16], &[384, 64, 16, 1]), "test", "source").is_err());
    }
}
