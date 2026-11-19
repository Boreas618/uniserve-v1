//! The tensor library's operators: element types, layouts, gathers and elementwise arithmetic,
//! each a method of [`Tensor`] as PyTorch states it, and each an operator a kernel package may
//! implement like any other.
//!
//! Every method returns a tensor the kernel makes ([`Arg::Output`]): its shape and element type
//! are the operation's, as PyTorch's are.

use crate::Result;
use crate::abi;
use crate::compute::Arg;
use crate::ops::{Contiguous, ContiguousArgs, Op, call};
use crate::tensor::{DType, Tensor};

operator! {
    /// `out = x` in another element type, each element rounded to nearest even.
    Cast, CastArgs = "cast" {
        x: read,
        /// The element type's boundary code ([`abi::dtype_code`]).
        dtype: integer,
        out: output,
    }
}

operator! {
    /// `out = x` with the axes `first` and `second` swapped, as a view.
    Transpose, TransposeArgs = "transpose" {
        x: read,
        first: integer,
        second: integer,
        out: output,
    }
}

operator! {
    /// `out[..., i, ...] = x[..., indices[i], ...]` along `axis` (NumPy's `take`, PyTorch's
    /// `index_select`).
    Take, TakeArgs = "take" {
        x: read,
        /// `[n]` U32 or I32.
        indices: read,
        axis: integer,
        out: output,
    }
}

operator! {
    /// `into[..., offset .. offset + n, ...] = src` along `axis`, in place.
    SliceSet, SliceSetArgs = "slice_set" {
        into: write,
        src: read,
        axis: integer,
        offset: integer,
    }
}

operator! {
    /// `out = lhs + rhs`, the shapes broadcast against each other.
    BroadcastAdd, BroadcastAddArgs = "broadcast_add" { lhs: read, rhs: read, out: output }
}

operator! {
    /// `out = mask ? on_true : on_false` elementwise (PyTorch's `where`), the U8 `mask` broadcast
    /// to the shape of the other two.
    WhereCond, WhereCondArgs = "where_cond" {
        mask: read,
        on_true: read,
        on_false: read,
        out: output,
    }
}

operator! {
    /// `out = lhs - rhs`, the shapes broadcast against each other.
    BroadcastSub, BroadcastSubArgs = "broadcast_sub" { lhs: read, rhs: read, out: output }
}

operator! {
    /// `out = lhs · rhs` elementwise, the shapes broadcast against each other.
    BroadcastMul, BroadcastMulArgs = "broadcast_mul" { lhs: read, rhs: read, out: output }
}

operator! {
    /// `out = lhs / rhs` elementwise, the shapes broadcast against each other.
    BroadcastDiv, BroadcastDivArgs = "broadcast_div" { lhs: read, rhs: read, out: output }
}

operator! {
    /// `out = Σ x` along `axis`, the axis removed.
    Sum, SumArgs = "sum" { x: read, axis: integer, out: output }
}

operator! {
    /// `out = x` with `out[..., indices[i], ...] = src[..., i, ...]` along `axis`
    /// (`Tensor.scatter`).
    Scatter, ScatterArgs = "scatter" {
        x: read,
        indices: read,
        src: read,
        axis: integer,
        out: output,
    }
}

operator! {
    /// `out = x` with `src`'s entries added at `indices` along `axis` (`Tensor.index_add`).
    IndexAdd, IndexAddArgs = "index_add" {
        x: read,
        indices: read,
        src: read,
        axis: integer,
        out: output,
    }
}

operator! {
    /// `out = lhs @ rhs`: the matrix product of the last two axes.
    Matmul, MatmulArgs = "matmul" { lhs: read, rhs: read, out: output }
}

operator! {
    /// `out = x` on the device `like` lies on: a host tensor's values moved, which a captured
    /// function records as an input copy and a replay writes again.
    ToDevice, ToDeviceArgs = "to_device" { x: read, like: read, out: output }
}

/// `out = x` broadcast to the extents `shape`, as a view (`Tensor.expand`).
pub struct BroadcastAs;

/// The arguments of [`BroadcastAs`].
pub struct BroadcastAsArgs<'a> {
    pub x: &'a Tensor,
    /// The extents, written `"4,5,2048"`.
    pub shape: &'a str,
    pub out: &'a mut Tensor,
}

impl Op for BroadcastAs {
    const NAME: &'static str = "broadcast_as";
    type Args<'a> = BroadcastAsArgs<'a>;

    fn arguments<'a>(arguments: &'a mut BroadcastAsArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Text(arguments.shape),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::compute::Arg<'a>>,
    ) -> crate::Result<BroadcastAsArgs<'a>> {
        let [x, shape, out] = crate::ops::listed(Self::NAME, arguments)?;
        Ok(BroadcastAsArgs {
            x: x.read()?,
            shape: shape.text()?,
            out: out.output()?,
        })
    }
}

/// A tensor of zeros of the extents `shape` and the element type `dtype` on the device `like`
/// lies on.
pub struct Zeros;

/// The arguments of [`Zeros`].
pub struct ZerosArgs<'a> {
    pub like: &'a Tensor,
    /// The extents, written `"4,1,2048"`.
    pub shape: &'a str,
    /// The element type's boundary code.
    pub dtype: usize,
    pub out: &'a mut Tensor,
}

impl Op for Zeros {
    const NAME: &'static str = "zeros";
    type Args<'a> = ZerosArgs<'a>;

    fn arguments<'a>(arguments: &'a mut ZerosArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.like),
            Arg::Text(arguments.shape),
            Arg::Integer(arguments.dtype),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<crate::compute::Arg<'a>>) -> crate::Result<ZerosArgs<'a>> {
        let [like, shape, dtype, out] = crate::ops::listed(Self::NAME, arguments)?;
        Ok(ZerosArgs {
            like: like.read()?,
            shape: shape.text()?,
            dtype: dtype.integer()?,
            out: out.output()?,
        })
    }
}

/// Extents written as an operator's text argument.
fn extents(shape: &[usize]) -> String {
    shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// `out = x` with its axes in the order `dims`, as a view.
pub struct Permute;

/// The arguments of [`Permute`].
pub struct PermuteArgs<'a> {
    pub x: &'a Tensor,
    /// The axis of `x` each axis of `out` is, written `"2,0,1"`.
    pub dims: &'a str,
    pub out: &'a mut Tensor,
}

impl Op for Permute {
    const NAME: &'static str = "permute";
    type Args<'a> = PermuteArgs<'a>;

    fn arguments<'a>(arguments: &'a mut PermuteArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Text(arguments.dims),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::compute::Arg<'a>>,
    ) -> crate::Result<PermuteArgs<'a>> {
        let [x, dims, out] = crate::ops::listed(Self::NAME, arguments)?;
        Ok(PermuteArgs {
            x: x.read()?,
            dims: dims.text()?,
            out: out.output()?,
        })
    }
}

/// `out = [inputs[0], inputs[1], ...]` along `axis`.
pub struct Concat;

/// The arguments of [`Concat`].
pub struct ConcatArgs<'a> {
    pub inputs: &'a [&'a Tensor],
    pub axis: usize,
    pub out: &'a mut Tensor,
}

impl Op for Concat {
    const NAME: &'static str = "concat";
    type Args<'a> = ConcatArgs<'a>;

    fn arguments<'a>(arguments: &'a mut ConcatArgs<'_>) -> Vec<Arg<'a>> {
        let mut list = vec![Arg::Integer(arguments.axis)];
        list.extend(arguments.inputs.iter().map(|tensor| Arg::Read(tensor)));
        list.push(Arg::Output(arguments.out));
        list
    }
}

/// A tensor the kernel `launch` binds: what every method below returns.
pub(crate) fn made(launch: impl FnOnce(&mut Tensor) -> Result<()>) -> Result<Tensor> {
    let mut out = Tensor::unbound();
    launch(&mut out)?;
    Ok(out)
}

impl Tensor {
    /// The tensor in the element type `dtype` (`Tensor.to(dtype)`).
    ///
    /// # Errors
    ///
    /// The kernel's refusal.
    pub fn to_dtype(&self, dtype: DType) -> Result<Tensor> {
        made(|out| {
            call::<Cast>(CastArgs {
                x: self,
                dtype: abi::dtype_code(dtype) as usize,
                out,
            })
        })
    }

    /// The tensor's elements in row-major order.
    ///
    /// # Errors
    ///
    /// The kernel's refusal.
    pub fn contiguous(&self) -> Result<Tensor> {
        made(|out| call::<Contiguous>(ContiguousArgs { x: self, out }))
    }

    /// The tensor with its axes in the order `dims`, as a view.
    ///
    /// # Errors
    ///
    /// Dims that are not a permutation of the axes.
    pub fn permute(&self, dims: &[usize]) -> Result<Tensor> {
        let dims = extents(dims);

        made(|out| {
            call::<Permute>(PermuteArgs {
                x: self,
                dims: &dims,
                out,
            })
        })
    }

    /// The tensor with two axes swapped, as a view.
    ///
    /// # Errors
    ///
    /// An axis past the tensor's.
    pub fn transpose(&self, first: usize, second: usize) -> Result<Tensor> {
        made(|out| {
            call::<Transpose>(TransposeArgs {
                x: self,
                first,
                second,
                out,
            })
        })
    }

    /// The entries `indices` names along `axis`.
    ///
    /// # Errors
    ///
    /// The kernel's refusal.
    pub fn take(&self, indices: &Tensor, axis: usize) -> Result<Tensor> {
        made(|out| {
            call::<Take>(TakeArgs {
                x: self,
                indices,
                axis,
                out,
            })
        })
    }

    /// `inputs` joined along `axis`.
    ///
    /// # Errors
    ///
    /// Inputs whose other extents or element types differ.
    pub fn concat(inputs: &[&Tensor], axis: usize) -> Result<Tensor> {
        made(|out| call::<Concat>(ConcatArgs { inputs, axis, out }))
    }

    /// Writes `src` into this tensor from `offset` along `axis`.
    ///
    /// # Errors
    ///
    /// A source that does not fit.
    pub fn slice_set(&mut self, src: &Tensor, axis: usize, offset: usize) -> Result<()> {
        call::<SliceSet>(SliceSetArgs {
            into: self,
            src,
            axis,
            offset,
        })
    }

    /// `self + rhs`, broadcast.
    ///
    /// # Errors
    ///
    /// Shapes that do not broadcast.
    pub fn broadcast_add(&self, rhs: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<BroadcastAdd>(BroadcastAddArgs {
                lhs: self,
                rhs,
                out,
            })
        })
    }

    /// `self - rhs`, broadcast.
    ///
    /// # Errors
    ///
    /// Shapes that do not broadcast.
    pub fn broadcast_sub(&self, rhs: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<BroadcastSub>(BroadcastSubArgs {
                lhs: self,
                rhs,
                out,
            })
        })
    }

    /// `self · rhs` elementwise, broadcast.
    ///
    /// # Errors
    ///
    /// Shapes that do not broadcast.
    pub fn broadcast_mul(&self, rhs: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<BroadcastMul>(BroadcastMulArgs {
                lhs: self,
                rhs,
                out,
            })
        })
    }

    /// `self / rhs` elementwise, broadcast.
    ///
    /// # Errors
    ///
    /// Shapes that do not broadcast.
    pub fn broadcast_div(&self, rhs: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<BroadcastDiv>(BroadcastDivArgs {
                lhs: self,
                rhs,
                out,
            })
        })
    }

    /// `on_true` where `self`, a U8 mask broadcast to their shape, is set, and `on_false`
    /// elsewhere (PyTorch's `torch.where(mask, on_true, on_false)`).
    ///
    /// # Errors
    ///
    /// A mask that does not broadcast, or two values of other shapes or element types.
    pub fn where_cond(&self, on_true: &Tensor, on_false: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<WhereCond>(WhereCondArgs {
                mask: self,
                on_true,
                on_false,
                out,
            })
        })
    }

    /// The sum along `axis`, the axis removed.
    ///
    /// # Errors
    ///
    /// An axis past the tensor's.
    pub fn sum(&self, axis: usize) -> Result<Tensor> {
        made(|out| call::<Sum>(SumArgs { x: self, axis, out }))
    }

    /// The tensor with `src` written at `indices` along `axis`.
    ///
    /// # Errors
    ///
    /// Indices or a source of other extents.
    pub fn scatter(&self, indices: &Tensor, src: &Tensor, axis: usize) -> Result<Tensor> {
        made(|out| {
            call::<Scatter>(ScatterArgs {
                x: self,
                indices,
                src,
                axis,
                out,
            })
        })
    }

    /// The tensor with `src` added at `indices` along `axis`.
    ///
    /// # Errors
    ///
    /// Indices or a source of other extents.
    pub fn index_add(&self, indices: &Tensor, src: &Tensor, axis: usize) -> Result<Tensor> {
        made(|out| {
            call::<IndexAdd>(IndexAddArgs {
                x: self,
                indices,
                src,
                axis,
                out,
            })
        })
    }

    /// `self @ rhs`.
    ///
    /// # Errors
    ///
    /// Inner extents that differ.
    pub fn matmul(&self, rhs: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<Matmul>(MatmulArgs {
                lhs: self,
                rhs,
                out,
            })
        })
    }

    /// This host tensor's values on the device `like` lies on.
    ///
    /// # Errors
    ///
    /// The kernel's refusal.
    pub fn to_device(&self, like: &Tensor) -> Result<Tensor> {
        made(|out| call::<ToDevice>(ToDeviceArgs { x: self, like, out }))
    }

    /// The tensor broadcast to `shape`, as a view.
    ///
    /// # Errors
    ///
    /// Extents the tensor's do not broadcast to.
    pub fn broadcast_as(&self, shape: &[usize]) -> Result<Tensor> {
        let shape = extents(shape);
        made(|out| {
            call::<BroadcastAs>(BroadcastAsArgs {
                x: self,
                shape: &shape,
                out,
            })
        })
    }

    /// Zeros of `shape` and `dtype` on the device this tensor lies on.
    ///
    /// # Errors
    ///
    /// The kernel's refusal.
    pub fn zeros_on(&self, shape: &[usize], dtype: DType) -> Result<Tensor> {
        let shape = extents(shape);
        made(|out| {
            call::<Zeros>(ZerosArgs {
                like: self,
                shape: &shape,
                dtype: abi::dtype_code(dtype) as usize,
                out,
            })
        })
    }

    /// The axes from `axis` on folded into one, as a view.
    ///
    /// # Errors
    ///
    /// A tensor whose layout cannot be viewed so.
    pub fn flatten_from(&self, axis: usize) -> Result<Tensor> {
        let shape = self.shape();
        let mut folded = shape[..axis.min(shape.len())].to_vec();
        folded.push(shape[axis.min(shape.len())..].iter().product());

        self.reshape(&folded)
    }
}
