//! The tensor operations of the layer library over [`evoserve::tensor::Tensor`] ([`TensorExt`]).
//!
//! Zero-copy view operations (`reshape`, `narrow`, `transpose`, `permute`, `broadcast_as`,
//! `view_as`, `flatten_from`) live directly on [`Tensor`] via the device backend's strided view
//! interface. Every operation that computes is one call of a tensor primitive
//! (`evoserve::primitives`) into a tensor it allocates: an elementwise function reads its operands
//! as broadcast views (NumPy's rule), a reduction folds an axis, a gather or scatter indexes one,
//! and a copy moves elements. A product is the one operator of its own ([`Matmul`]).

use evoserve::kernel::call;
use evoserve::primitives::{
    Arange, ArangeArgs, Binary, Cast, CastArgs, Conv, ConvArgs, CopyStrided, CopyStridedArgs,
    ElementwiseBinary, ElementwiseBinaryArgs, ElementwiseUnary, ElementwiseUnaryArgs,
    ElementwiseWhere, ElementwiseWhereArgs, Fill, FillArgs, Index, IndexArgs, Indexing,
    ProductPrecision, Reduce, ReduceArgs, Reduction, Unary,
};
use evoserve::tensor::{DType, Element, Tensor};
use evoserve::{Error, Result, base};

operator! {
    /// `out = lhs @ rhs`.
    Matmul, MatmulArgs = "matmul" { lhs: read, rhs: read, out: output }
}

/// The shape `left` and `right` broadcast to: aligned at their last axes, each extent the pair's
/// equal extent or the other where one is 1 (NumPy's rule).
fn broadcast(left: &[usize], right: &[usize]) -> Result<Vec<usize>> {
    let rank = left.len().max(right.len());
    let extent = |shape: &[usize], axis: usize| {
        (axis + shape.len())
            .checked_sub(rank)
            .map_or(1, |inner| shape[inner])
    };
    (0..rank)
        .map(|axis| match (extent(left, axis), extent(right, axis)) {
            (a, b) if a == b || b == 1 => Ok(a),
            (1, b) => Ok(b),
            _ => Err(Error::new(format!(
                "shapes {left:?} and {right:?} do not broadcast"
            ))),
        })
        .collect()
}

/// `tensor` read as `shape`: a view repeating it along the axes it broadcasts over, or `None`
/// where it has that shape and is read as it is.
fn viewed(tensor: &Tensor, shape: &[usize]) -> Result<Option<Tensor>> {
    match tensor.shape() == shape {
        true => Ok(None),
        false => tensor.broadcast_as(shape).map(Some),
    }
}

/// `indices`, `[n]`, read along `axis` of `shape` (whose extent there is `n`): repeated over
/// every other axis, as an indexing primitive reads an index per element it traverses. Indices of
/// `shape` itself are read as they are.
fn along(indices: &Tensor, axis: usize, shape: &[usize]) -> Result<Option<Tensor>> {
    if indices.shape() == shape {
        return Ok(None);
    }
    let mut column = vec![1; shape.len()];
    column[axis] = indices.len();
    indices.reshape(&column)?.broadcast_as(shape).map(Some)
}

/// `out[i] = x[i] ∘ rhs[i]` over the broadcast of both: `u8` for a comparison.
fn elementwise(lhs: &Tensor, rhs: &Tensor, function: Binary) -> Result<Tensor> {
    let shape = broadcast(&lhs.shape(), &rhs.shape())?;
    let dtype = match function.compares() {
        true => DType::U8,
        false => lhs.dtype(),
    };
    let mut out = Tensor::temporary(&shape, dtype);
    if !shape.contains(&0) {
        let (left, right) = (viewed(lhs, &shape)?, viewed(rhs, &shape)?);
        call::<ElementwiseBinary>(ElementwiseBinaryArgs {
            lhs: left.as_ref().unwrap_or(lhs),
            rhs: right.as_ref().unwrap_or(rhs),
            out: &mut out,
            function,
        })?;
    }
    Ok(out)
}

/// `out[i] = f(x[i])` with the function's scalars `a` and `b`.
fn mapped(x: &Tensor, function: Unary, (a, b): (f64, f64)) -> Result<Tensor> {
    let mut out = Tensor::temporary(&x.shape(), x.dtype());
    if !x.shape().contains(&0) {
        call::<ElementwiseUnary>(ElementwiseUnaryArgs {
            x,
            out: &mut out,
            function,
            a,
            b,
        })?;
    }
    Ok(out)
}

/// Whether `strides` is standard row-major contiguous for `shape` (unit-extent axes unconstrained).
fn is_row_major_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    if shape.len() != strides.len() {
        return false;
    }
    if shape.contains(&0) {
        return true;
    }
    let mut expected = 1usize;
    for (&dim, &stride) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && stride != expected {
            return false;
        }
        expected = expected.saturating_mul(dim);
    }
    true
}

/// The elements of `x` copied into `destination`, a row-major window of `x`'s shape.
fn copied(x: &Tensor, destination: &mut Tensor) -> Result<()> {
    if x.shape().contains(&0) {
        return Ok(());
    }
    call::<CopyStrided>(CopyStridedArgs {
        source: x,
        destination,
    })
}

/// `x` folded along `axis` by `function`, the axis removed.
fn folded(x: &Tensor, axis: usize, function: Reduction) -> Result<Tensor> {
    let shape = x.shape();
    if axis >= shape.len() {
        return Err(Error::new(format!(
            "axis {axis} is none of the axes of a tensor of shape {shape:?}"
        )));
    }
    let mut kept = shape.clone();
    kept[axis] = 1;
    let mut out = Tensor::temporary(&kept, x.dtype());
    if kept.contains(&0) {
        // No output element.
    } else if shape[axis] == 0 {
        // A sum over no element is zero.
        call::<Fill>(FillArgs {
            destination: &mut out,
            bits: 0,
        })?;
    } else {
        call::<Reduce>(ReduceArgs {
            x,
            out: &mut out,
            axes: vec![axis],
            function,
        })?;
    }
    kept.remove(axis);
    out.reshape(&kept)
}

/// `x` with `src` stored (`ScatterSet`) or added (`ScatterAdd`) at `indices` along `axis`, into a
/// copy of `x`.
fn scattered(
    x: &Tensor,
    (indices, src): (&Tensor, &Tensor),
    axis: usize,
    function: Indexing,
) -> Result<Tensor> {
    let mut out = x.duplicate()?;
    if !src.shape().contains(&0) {
        let repeated = along(indices, axis, &src.shape())?;
        call::<Index>(IndexArgs {
            source: src,
            indices: repeated.as_ref().unwrap_or(indices),
            destination: &mut out,
            axis,
            function,
        })?;
    }
    Ok(out)
}

/// A tensor a kernel binds: the output `launch` leaves in a tensor that names none yet.
pub fn made(launch: impl FnOnce(&mut Tensor) -> Result<()>) -> Result<Tensor> {
    let mut out = Tensor::unbound();
    launch(&mut out)?;
    Ok(out)
}

/// `inputs` joined along `axis`, every other extent equal: each input copied into its window of
/// the joined tensor.
pub fn concat(inputs: &[&Tensor], axis: usize) -> Result<Tensor> {
    let Some(first) = inputs.first() else {
        return Err(Error::new("concat joins at least one tensor"));
    };
    let mut shape = first.shape();
    if axis >= shape.len() {
        return Err(Error::new(format!(
            "concat along axis {axis} of tensors of shape {shape:?}"
        )));
    }
    shape[axis] = 0;
    for input in inputs {
        let extents = input.shape();
        let agree = extents.len() == shape.len()
            && (0..shape.len()).all(|other| other == axis || extents[other] == shape[other]);
        if !agree {
            return Err(Error::new(format!(
                "concat along axis {axis} of tensors of shapes {:?} and {extents:?}",
                first.shape()
            )));
        }
        shape[axis] += extents[axis];
    }
    let out = Tensor::temporary(&shape, first.dtype());
    let mut offset = 0;
    for input in inputs {
        let extent = input.shape()[axis];
        if extent > 0 {
            copied(input, &mut out.narrow(axis, offset, extent)?)?;
            offset += extent;
        }
    }
    Ok(out)
}

/// The window a convolution slides over its spatial axes, as XLA's convolution states it: the
/// step between output positions, the zero padding before and after the input, and the spacing
/// between filter taps. An axis past the input's rank steps 1, pads 0 and spaces its taps 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub stride: [u32; 3],
    pub padding: [u32; 3],
    pub dilation: [u32; 3],
}

impl Window {
    /// Stride 1, no padding and adjacent taps along every axis.
    pub const UNIT: Self = Self {
        stride: [1; 3],
        padding: [0; 3],
        dilation: [1; 3],
    };

    /// The window of a one-dimensional convolution: `stride`, `padding` and `dilation` along its
    /// one spatial axis.
    pub const fn linear(stride: u32, padding: u32, dilation: u32) -> Self {
        Self {
            stride: [stride, 1, 1],
            padding: [padding, 0, 0],
            dilation: [dilation, 1, 1],
        }
    }
}

/// The convolution of `input` by `weight`, one channel group, plus `bias` where there is one: the
/// tensor library's [`Conv`] into a tensor of `input`'s element type it allocates.
///
/// `input` is `[n, c, l]` or `[n, c, d, h, w]`. The filter is `[k, c, taps…]`, or `[c, k, taps…]`
/// for a `transposed` convolution, the backward-data pass of the convolution it transposes. Each
/// output extent is PyTorch's: `(x + 2p − d·(t − 1) − 1) / s + 1` forward and
/// `(x − 1)·s + d·(t − 1) + 1 − 2p` transposed.
///
/// # Errors
///
/// A rank other than 3 or 5, a filter of another rank, or a window the input is too short for.
pub fn conv(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    window: Window,
    transposed: bool,
    precision: ProductPrecision,
) -> Result<Tensor> {
    let (input_shape, weight_shape) = (input.shape(), weight.shape());
    if !matches!(input_shape.len(), 3 | 5) || weight_shape.len() != input_shape.len() {
        return Err(Error::new(format!(
            "a convolution of a [n, c, l] or [n, c, d, h, w] input by a filter of its rank, not \
             {input_shape:?} by {weight_shape:?}"
        )));
    }

    let mut shape = vec![input_shape[0], weight_shape[usize::from(transposed)]];
    for (axis, (&extent, &taps)) in input_shape[2..].iter().zip(&weight_shape[2..]).enumerate() {
        let (stride, padding, dilation) = (
            window.stride[axis] as usize,
            window.padding[axis] as usize,
            window.dilation[axis] as usize,
        );
        let span = dilation * taps.saturating_sub(1);
        let output = match transposed {
            false => (extent + 2 * padding)
                .checked_sub(span + 1)
                .map(|reach| reach / stride.max(1) + 1),
            true => (extent.saturating_sub(1) * stride + span + 1).checked_sub(2 * padding),
        };
        shape.push(output.ok_or_else(|| {
            Error::new(format!(
                "a convolution window of {window:?} over an input of shape {input_shape:?} by a \
                 filter of shape {weight_shape:?} has no output"
            ))
        })?);
    }

    let mut out = Tensor::temporary(&shape, input.dtype());
    if !shape.contains(&0) {
        call::<Conv>(ConvArgs {
            input,
            weight,
            bias,
            out: &mut out,
            transposed,
            stride: window.stride,
            padding: window.padding,
            dilation: window.dilation,
            groups: 1,
            precision,
        })?;
    }
    Ok(out)
}

/// The tensor operations of the layer library, each one primitive call into a tensor it
/// allocates (or, for [`TensorExt::slice_set`], into the tensor it is called on).
pub trait TensorExt {
    fn to_dtype(&self, dtype: DType) -> Result<Tensor>;
    /// Row-major contiguous view of `self`, zero-copy when `self` is already row-major contiguous.
    fn contiguous(&self) -> Result<Tensor>;

    /// Fresh row-major contiguous copy of `self` in newly allocated storage (safe for in-place
    /// mutation without aliasing `self`).
    fn duplicate(&self) -> Result<Tensor>;
    fn take(&self, indices: &Tensor, axis: usize) -> Result<Tensor>;
    fn slice_set(&mut self, src: &Tensor, axis: usize, offset: usize) -> Result<()>;
    fn broadcast_add(&self, rhs: &Tensor) -> Result<Tensor>;
    fn broadcast_sub(&self, rhs: &Tensor) -> Result<Tensor>;
    fn broadcast_mul(&self, rhs: &Tensor) -> Result<Tensor>;
    fn broadcast_div(&self, rhs: &Tensor) -> Result<Tensor>;
    fn where_cond(&self, on_true: &Tensor, on_false: &Tensor) -> Result<Tensor>;
    fn sum(&self, axis: usize) -> Result<Tensor>;
    fn scatter(&self, indices: &Tensor, src: &Tensor, axis: usize) -> Result<Tensor>;
    fn index_add(&self, indices: &Tensor, src: &Tensor, axis: usize) -> Result<Tensor>;
    fn matmul(&self, rhs: &Tensor) -> Result<Tensor>;
    fn to_device(&self, like: &Tensor) -> Result<Tensor>;
    fn zeros_on(&self, shape: &[usize], dtype: DType) -> Result<Tensor>;
    fn full(&self, shape: &[usize], dtype: DType, value: i64) -> Result<Tensor>;
    fn arange(&self, length: usize, dtype: DType) -> Result<Tensor>;
    fn unary(&self, function: Unary) -> Result<Tensor>;
    fn binary(&self, rhs: &Tensor, function: Binary) -> Result<Tensor>;
    fn scalar(&self, function: Binary, value: f32) -> Result<Tensor>;
    fn mean(&self, axis: usize) -> Result<Tensor>;
    fn affine(&self, mul: f32, add: f32) -> Result<Tensor>;
    fn clamp(&self, low: f32, high: f32) -> Result<Tensor>;
    fn constant<T: Element>(&self, values: &[T], shape: &[usize]) -> Result<Tensor>;
}

impl TensorExt for Tensor {
    fn to_dtype(&self, dtype: DType) -> Result<Tensor> {
        // A conversion to the element type the tensor holds moves its elements into fresh storage,
        // as callers may mutate the returned tensor in place; any other is the `cast` primitive.
        if self.dtype() == dtype {
            return self.duplicate();
        }
        let mut out = Tensor::temporary(&self.shape(), dtype);
        if !self.shape().contains(&0) {
            call::<Cast>(CastArgs {
                x: self,
                out: &mut out,
            })?;
        }
        Ok(out)
    }

    fn contiguous(&self) -> Result<Tensor> {
        let shape = self.shape();
        if is_row_major_contiguous(&shape, &self.strides()) {
            return self.reshape(&shape);
        }
        self.duplicate()
    }

    fn duplicate(&self) -> Result<Tensor> {
        let mut out = Tensor::temporary(&self.shape(), self.dtype());
        copied(self, &mut out)?;
        Ok(out)
    }

    /// `out[..., i, ...] = x[..., indices[i], ...]` along `axis`, `indices` `[n]`.
    fn take(&self, indices: &Tensor, axis: usize) -> Result<Tensor> {
        let mut shape = self.shape();
        if axis >= shape.len() {
            return Err(Error::new(format!(
                "take along axis {axis} of a tensor of shape {shape:?}"
            )));
        }
        shape[axis] = indices.len();
        let mut out = Tensor::temporary(&shape, self.dtype());
        if !shape.contains(&0) {
            let repeated = along(indices, axis, &shape)?;
            call::<Index>(IndexArgs {
                source: self,
                indices: repeated.as_ref().unwrap_or(indices),
                destination: &mut out,
                axis,
                function: Indexing::Gather,
            })?;
        }
        Ok(out)
    }

    /// `self[..., offset .. offset + n, ...] = src` along `axis`, in place.
    fn slice_set(&mut self, src: &Tensor, axis: usize, offset: usize) -> Result<()> {
        let extent = src.shape().get(axis).copied().ok_or_else(|| {
            Error::new(format!(
                "slice_set along axis {axis} of a source of shape {:?}",
                src.shape()
            ))
        })?;
        copied(src, &mut self.narrow(axis, offset, extent)?)
    }

    fn broadcast_add(&self, rhs: &Tensor) -> Result<Tensor> {
        elementwise(self, rhs, Binary::Add)
    }

    fn broadcast_sub(&self, rhs: &Tensor) -> Result<Tensor> {
        elementwise(self, rhs, Binary::Sub)
    }

    fn broadcast_mul(&self, rhs: &Tensor) -> Result<Tensor> {
        elementwise(self, rhs, Binary::Mul)
    }

    fn broadcast_div(&self, rhs: &Tensor) -> Result<Tensor> {
        elementwise(self, rhs, Binary::Div)
    }

    /// `out = self ≠ 0 ? on_true : on_false` over the broadcast of the three, of `on_false`'s
    /// element type.
    fn where_cond(&self, on_true: &Tensor, on_false: &Tensor) -> Result<Tensor> {
        let shape = broadcast(
            &broadcast(&self.shape(), &on_true.shape())?,
            &on_false.shape(),
        )?;
        let mut out = Tensor::temporary(&shape, on_false.dtype());
        if !shape.contains(&0) {
            let views = [
                viewed(self, &shape)?,
                viewed(on_true, &shape)?,
                viewed(on_false, &shape)?,
            ];
            call::<ElementwiseWhere>(ElementwiseWhereArgs {
                condition: views[0].as_ref().unwrap_or(self),
                on_true: views[1].as_ref().unwrap_or(on_true),
                on_false: views[2].as_ref().unwrap_or(on_false),
                out: &mut out,
            })?;
        }
        Ok(out)
    }

    fn sum(&self, axis: usize) -> Result<Tensor> {
        folded(self, axis, Reduction::Sum)
    }

    /// `self` with `src` stored at `indices` along `axis`.
    fn scatter(&self, indices: &Tensor, src: &Tensor, axis: usize) -> Result<Tensor> {
        scattered(self, (indices, src), axis, Indexing::ScatterSet)
    }

    /// `self` with `src` added at `indices` along `axis`.
    fn index_add(&self, indices: &Tensor, src: &Tensor, axis: usize) -> Result<Tensor> {
        scattered(self, (indices, src), axis, Indexing::ScatterAdd)
    }

    fn matmul(&self, rhs: &Tensor) -> Result<Tensor> {
        let mut out = Tensor::unbound();
        call::<Matmul>(MatmulArgs {
            lhs: self,
            rhs,
            out: &mut out,
        })?;
        Ok(out)
    }

    /// The host tensor `self` moved onto the device `like` resides on: a transfer of the base.
    fn to_device(&self, like: &Tensor) -> Result<Tensor> {
        let _ = like;
        let out = Tensor::temporary(&self.shape(), self.dtype());
        base::copy(out.handle(), self.handle())?;
        Ok(out)
    }

    fn zeros_on(&self, shape: &[usize], dtype: DType) -> Result<Tensor> {
        let mut out = Tensor::temporary(shape, dtype);
        if !shape.contains(&0) {
            call::<Fill>(FillArgs {
                destination: &mut out,
                bits: 0,
            })?;
        }
        Ok(out)
    }

    /// A tensor of `shape` whose every element is `value`, written on the device by the `fill`
    /// primitive: no host value, so a captured forward that makes one has no input copy to
    /// compute before a replay ([`TensorExt::constant`]). An integer element holds `value`
    /// exactly, and a floating one the element nearest it.
    ///
    /// # Errors
    ///
    /// A `value` an integer `dtype` does not hold.
    fn full(&self, shape: &[usize], dtype: DType, value: i64) -> Result<Tensor> {
        // An integer element's bits are its two's complement at its width, taken from the
        // integer itself rather than through `DType::bits`'s FP64, which rounds a large I64 and
        // saturates what an element does not hold: a value out of range is refused instead.
        let bits = match dtype {
            DType::U8 => u8::try_from(value).map(u64::from).ok(),
            DType::I16 => i16::try_from(value)
                .map(|value| u64::from(value as u16))
                .ok(),
            DType::U32 => u32::try_from(value).map(u64::from).ok(),
            DType::I32 => i32::try_from(value)
                .map(|value| u64::from(value as u32))
                .ok(),
            DType::I64 => Some(value as u64),
            floating => Some(floating.bits(value as f64)),
        }
        .ok_or_else(|| Error::new(format!("{value} is no {} element", dtype.name())))?;

        let mut out = Tensor::temporary(shape, dtype);
        if !shape.contains(&0) {
            call::<Fill>(FillArgs {
                destination: &mut out,
                bits,
            })?;
        }
        Ok(out)
    }

    /// `[length]` elements of the integer `dtype` holding `0 .. length`, written on the device by
    /// the `arange` primitive: no host value, so a captured forward that makes one has no input
    /// copy to compute before a replay ([`TensorExt::constant`]). Another offset, step or shape
    /// is an affine map or a view of it.
    ///
    /// # Errors
    ///
    /// A `dtype` the primitive refuses: a floating one, or one that cannot hold `length − 1`.
    fn arange(&self, length: usize, dtype: DType) -> Result<Tensor> {
        let last = length.saturating_sub(1) as i64;
        let held = match dtype {
            DType::U8 => u8::try_from(last).is_ok(),
            DType::I16 => i16::try_from(last).is_ok(),
            DType::U32 => u32::try_from(last).is_ok(),
            DType::I32 => i32::try_from(last).is_ok(),
            DType::I64 => true,
            _ => false,
        };
        if !held {
            return Err(Error::new(format!(
                "the positions 0 .. {length} as {} elements",
                dtype.name()
            )));
        }

        let mut out = Tensor::temporary(&[length], dtype);
        if length > 0 {
            call::<Arange>(ArangeArgs {
                destination: &mut out,
            })?;
        }
        Ok(out)
    }

    fn unary(&self, function: Unary) -> Result<Tensor> {
        mapped(self, function, (0.0, 0.0))
    }

    fn binary(&self, rhs: &Tensor, function: Binary) -> Result<Tensor> {
        elementwise(self, rhs, function)
    }

    /// `self ∘ value`: an addition, subtraction, product or quotient is the affine map it is;
    /// any other function reads `value` as a one-element tensor broadcast over `self`.
    fn scalar(&self, function: Binary, value: f32) -> Result<Tensor> {
        let value = f64::from(value);
        match function {
            Binary::Add => mapped(self, Unary::Affine, (1.0, value)),
            Binary::Sub => mapped(self, Unary::Affine, (1.0, -value)),
            Binary::Mul => mapped(self, Unary::Affine, (value, 0.0)),
            Binary::Div => mapped(self, Unary::Affine, (1.0 / value, 0.0)),
            other => {
                let mut rhs = Tensor::temporary(&[1], self.dtype());
                call::<Fill>(FillArgs {
                    destination: &mut rhs,
                    bits: self.dtype().bits(value),
                })?;
                elementwise(self, &rhs, other)
            }
        }
    }

    /// The mean along `axis`, the axis removed: the sum scaled by the reciprocal of its length.
    fn mean(&self, axis: usize) -> Result<Tensor> {
        let length = self.shape().get(axis).copied().unwrap_or(1);
        let sum = folded(self, axis, Reduction::Sum)?;
        match length {
            0 | 1 => Ok(sum),
            length => mapped(&sum, Unary::Affine, (1.0 / length as f64, 0.0)),
        }
    }

    /// `self · mul + add`.
    fn affine(&self, mul: f32, add: f32) -> Result<Tensor> {
        mapped(self, Unary::Affine, (f64::from(mul), f64::from(add)))
    }

    /// `min(max(self, low), high)`.
    fn clamp(&self, low: f32, high: f32) -> Result<Tensor> {
        self.scalar(Binary::Maximum, low)?
            .scalar(Binary::Minimum, high)
    }

    /// `values` of the extents `shape` on the device: a host tensor moved there
    /// ([`TensorExt::to_device`]).
    ///
    /// A host value is what a model computes on the host, and the base cannot tell one that is
    /// the same on every step from one a step's requests determine. A captured graph that moves
    /// any host value to the device therefore has its forward run again under the meta context
    /// before every replay, to compute the values its input copies read: a whole forward of host
    /// work per step. A forward that runs every step makes its literals on the device instead
    /// ([`TensorExt::full`], [`TensorExt::arange`]); this is for what a model makes once, when it
    /// loads, and for values that depend on a step's requests.
    fn constant<T: Element>(&self, values: &[T], shape: &[usize]) -> Result<Tensor> {
        Tensor::host(values, shape)?.to_device(self)
    }
}
