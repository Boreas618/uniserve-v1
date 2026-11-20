//! Placing rows a batch's tokens leave in memory execution lends: per-request state that is
//! written by row and not by slot of a recurrent operator.
//!
//! ```text
//! destination[indices[j]] = source[j]        for indices[j] ≥ 0; a negative index writes nothing
//! ```
//!
//! A token that leaves no row, and a padding token of a bucket wider than its batch, state a
//! negative index: [`NO_SLOT`](crate::NO_SLOT) read as I32. The rows a launch names are
//! distinct; two tokens that name one row leave either's.

use ops::rows::{Args, Mode, Rows};
use tensor::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::functional::common::{Fused, compute};

/// Writes the rows of `source`, `[count, columns]`, into `destination`, `[rows, columns]` of
/// the same element type, in place: source row `j` at destination row `indices[j]`, an I32
/// column, and nowhere when the index is negative.
///
/// # Errors
///
/// Rows of another width or element type than the destination's, indices that are not one I32
/// per source row, a destination that is a strided view, or the operator's refusal.
pub fn place_rows_(destination: &Tensor, indices: &Tensor, source: &Tensor) -> Result<()> {
    const OWNER: &str = PlaceRowsCall::OWNER;

    let (&[_, columns], &[count, width]) = (destination.dims(), source.dims()) else {
        return Err(Error::shape(
            OWNER,
            format!(
                "a destination of {:?} and rows of {:?}: [rows, columns] and [count, columns] \
                 expected",
                destination.dims(),
                source.dims()
            ),
        ));
    };
    if width != columns
        || source.dtype() != destination.dtype()
        || indices.dims() != [count]
        || indices.dtype() != DType::I32
    {
        return Err(Error::shape(
            OWNER,
            format!(
                "{} rows of {:?} at {} indices of {:?} into {} rows of {columns}",
                ops::abi::name(source.dtype()),
                source.dims(),
                ops::abi::name(indices.dtype()),
                indices.dims(),
                ops::abi::name(destination.dtype()),
            ),
        ));
    }

    compute(PlaceRowsCall {
        destination,
        indices,
        source,
    })
}

/// A checked call of [`place_rows_`].
struct PlaceRowsCall<'t> {
    destination: &'t Tensor,
    indices: &'t Tensor,
    source: &'t Tensor,
}

impl PlaceRowsCall<'_> {
    const OWNER: &'static str = "place_rows";
}

impl Fused for PlaceRowsCall<'_> {
    type Output = ();

    fn device(&self) -> &Device {
        self.destination.device()
    }

    fn cpu(self) -> Result<()> {
        let Self {
            destination,
            indices,
            source,
        } = self;
        for (row, index) in indices.to_vec1::<i32>()?.into_iter().enumerate() {
            if index >= 0 {
                destination.slice_set(&source.narrow(0, row, 1)?, 0, index as usize)?;
            }
        }
        Ok(())
    }

    fn launch(self) -> Result<()> {
        let Self {
            destination,
            indices,
            source,
        } = self;
        ops::call::<Rows>(Args {
            source: ops::operand(source)?,
            destination: ops::operand(destination)?,
            indices: ops::operand(indices)?,
            source_indices: None,
            mode: Mode::Place,
        })?;
        Ok(())
    }
}

/// Copies rows directly from `source` into `destination` in place:
/// `destination[dst_indices[j]] = source[src_indices[j]]` for `dst_indices[j] >= 0` and
/// `src_indices[j] >= 0`, skipping negative indices and no-op self-copies without allocating an
/// intermediate gathered buffer.
pub fn copy_rows_(
    destination: &Tensor,
    dst_indices: &Tensor,
    source: &Tensor,
    src_indices: &Tensor,
) -> Result<()> {
    const OWNER: &str = CopyRowsCall::OWNER;

    let (&[_, dst_cols], &[_, src_cols]) = (destination.dims(), source.dims()) else {
        return Err(Error::shape(
            OWNER,
            format!(
                "a destination of {:?} and source of {:?}: 2D [rows, columns] expected",
                destination.dims(),
                source.dims()
            ),
        ));
    };
    let count = dst_indices.dims().first().copied().unwrap_or(0);
    if src_cols != dst_cols
        || source.dtype() != destination.dtype()
        || dst_indices.dims() != [count]
        || dst_indices.dtype() != DType::I32
        || src_indices.dims() != [count]
        || src_indices.dtype() != DType::I32
    {
        return Err(Error::shape(
            OWNER,
            format!(
                "copy_rows mismatch: src {} {:?} ({:?}) -> dst {} {:?} ({:?})",
                ops::abi::name(source.dtype()),
                source.dims(),
                src_indices.dims(),
                ops::abi::name(destination.dtype()),
                destination.dims(),
                dst_indices.dims(),
            ),
        ));
    }

    compute(CopyRowsCall {
        destination,
        dst_indices,
        source,
        src_indices,
    })
}

struct CopyRowsCall<'t> {
    destination: &'t Tensor,
    dst_indices: &'t Tensor,
    source: &'t Tensor,
    src_indices: &'t Tensor,
}

impl CopyRowsCall<'_> {
    const OWNER: &'static str = "copy_rows";
}

impl Fused for CopyRowsCall<'_> {
    type Output = ();

    fn device(&self) -> &Device {
        self.destination.device()
    }

    fn cpu(self) -> Result<()> {
        let dst_idx = self.dst_indices.to_vec1::<i32>()?;
        let src_idx = self.src_indices.to_vec1::<i32>()?;
        let gathered = self.source.copy()?;
        for (d, s) in dst_idx.into_iter().zip(src_idx) {
            if d >= 0 && s >= 0 {
                self.destination
                    .slice_set(&gathered.narrow(0, s as usize, 1)?, 0, d as usize)?;
            }
        }
        Ok(())
    }

    fn launch(self) -> Result<()> {
        ops::call::<Rows>(Args {
            source: ops::operand(self.source)?,
            destination: ops::operand(self.destination)?,
            indices: ops::operand(self.dst_indices)?,
            source_indices: Some(ops::operand(self.src_indices)?),
            mode: Mode::Place,
        })?;
        Ok(())
    }
}
