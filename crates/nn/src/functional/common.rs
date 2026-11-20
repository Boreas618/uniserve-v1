//! Shared operator dispatch traits and row-shape helpers for [`crate::functional`].

use tensor::{DType, Device, Shape, Tensor};

use crate::error::{Error, Result};

/// The accumulation element type of every floating-point operator here.
pub(crate) const ACCUMULATE: DType = DType::F32;

/// One checked call of a fused operator, with its implementation on each kind of device.
///
/// A function checks its arguments once, then states the call as a value of a type implementing
/// this trait and hands it to [`compute`]. Both implementations keep the function's specification: the
/// same output shapes and element types, and the same rounding points.
pub(crate) trait Fused {
    /// What the call returns.
    type Output;

    /// The device the call's tensors are on.
    fn device(&self) -> &Device;

    /// The call on CPU tensors: the operator's formula in the tensor library's operations.
    fn cpu(self) -> Result<Self::Output>;

    /// The call on tensors of the device backend: the operator's launches over outputs from the
    /// context's allocator.
    fn launch(self) -> Result<Self::Output>;
}

/// Computes `call` by the implementation of its tensors' device: the one place a fused operator's
/// implementation is chosen.
pub(crate) fn compute<F: Fused>(call: F) -> Result<F::Output> {
    match call.device() {
        Device::Cpu => call.cpu(),
        Device::Backend(_) => call.launch(),
    }
}

/// The width of `x`'s rows, its last extent, as a kernel's key states it.
pub(crate) fn columns(owner: &'static str, x: &Tensor) -> Result<u32> {
    let Some(last) = x.dims().last() else {
        return Err(Error::shape(
            owner,
            "a scalar has no rows to compute on".to_owned(),
        ));
    };

    u32::try_from(*last)
        .ok()
        .filter(|columns| *columns > 0)
        .ok_or_else(|| Error::shape(owner, format!("rows of {last} elements")))
}

/// `x` as its rows, `[rows, columns]`: itself when it has two axes, and a view of the same
/// elements otherwise (a copy when `x` is a strided view that has no such view).
pub(crate) fn as_rows(owner: &'static str, x: &Tensor) -> Result<Tensor> {
    let width = columns(owner, x)? as usize;

    if x.rank() == 2 {
        Ok(x.clone())
    } else {
        Ok(x.reshape((x.elem_count() / width, width))?)
    }
}

/// `rows`, `[rows, width]`, under the leading axes of `like`: the shape a row-wise function
/// returns for an input of `like`'s shape.
pub(crate) fn like_rows(rows: Tensor, like: &Tensor) -> Result<Tensor> {
    if like.rank() == 2 {
        return Ok(rows);
    }

    let width = rows.dims().last().copied().unwrap_or(0);
    let mut dims = like.dims().to_vec();
    if let Some(last) = dims.last_mut() {
        *last = width;
    }
    Ok(rows.reshape(Shape::from(dims))?)
}

/// Checks that `vector`, the per-channel parameter `name`, is one vector of `width` elements.
pub(crate) fn vector(owner: &'static str, name: &str, vector: &Tensor, width: u32) -> Result<()> {
    if vector.dims() != [width as usize] {
        return Err(Error::shape(
            owner,
            format!(
                "the {name} is {:?}, and rows of {width} elements take one vector of {width}",
                vector.dims()
            ),
        ));
    }
    Ok(())
}

/// Checks that `other`, the tensor `name`, has the shape and element type of `x`.
pub(crate) fn same_rows(owner: &'static str, name: &str, other: &Tensor, x: &Tensor) -> Result<()> {
    if other.dims() != x.dims() || other.dtype() != x.dtype() {
        return Err(Error::shape(
            owner,
            format!(
                "the {name} is {} {:?} against rows of {} {:?}",
                ops::abi::name(other.dtype()),
                other.dims(),
                ops::abi::name(x.dtype()),
                x.dims()
            ),
        ));
    }
    Ok(())
}
