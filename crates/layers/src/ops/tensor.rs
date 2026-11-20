//! Tensor operators and the [`TensorExt`] convenience trait over [`uniserve::tensor::Tensor`].
//!
//! Zero-copy view operations (`reshape`, `narrow`, `transpose`, `permute`, `broadcast_as`,
//! `view_as`, `flatten_from`) live directly on [`Tensor`] via the device backend's strided view
//! interface. Operations that allocate or launch device compute live here as operators.

use uniserve::Result;
use uniserve::abi;
use uniserve::kernel::{Arg, Op, call, listed};
use uniserve::tensor::{DType, Element, Tensor};

use super::core::{Contiguous, ContiguousArgs};
use super::functional::{Affine, AffineArgs};

operator! {
    /// `out = x` in another element type, each element rounded to nearest even.
    Cast, CastArgs = "cast" {
        x: read,
        dtype: integer,
        out: output,
    }
}

operator! {
    /// `out[..., i, ...] = x[..., indices[i], ...]` along `axis`.
    Take, TakeArgs = "take" {
        x: read,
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
    /// `out = lhs + rhs`, broadcast.
    BroadcastAdd, BroadcastAddArgs = "broadcast_add" { lhs: read, rhs: read, out: output }
}

operator! {
    /// `out = mask ? on_true : on_false` elementwise.
    WhereCond, WhereCondArgs = "where_cond" {
        mask: read,
        on_true: read,
        on_false: read,
        out: output,
    }
}

operator! {
    /// `out = lhs - rhs`, broadcast.
    BroadcastSub, BroadcastSubArgs = "broadcast_sub" { lhs: read, rhs: read, out: output }
}

operator! {
    /// `out = lhs · rhs`, broadcast.
    BroadcastMul, BroadcastMulArgs = "broadcast_mul" { lhs: read, rhs: read, out: output }
}

operator! {
    /// `out = lhs / rhs`, broadcast.
    BroadcastDiv, BroadcastDivArgs = "broadcast_div" { lhs: read, rhs: read, out: output }
}

operator! {
    /// `out = Σ x` along `axis`, the axis removed.
    Sum, SumArgs = "sum" { x: read, axis: integer, out: output }
}

operator! {
    /// `out = x` with `out[..., indices[i], ...] = src[..., i, ...]` along `axis`.
    Scatter, ScatterArgs = "scatter" {
        x: read,
        indices: read,
        src: read,
        axis: integer,
        out: output,
    }
}

operator! {
    /// `out = x` with `src`'s entries added at `indices` along `axis`.
    IndexAdd, IndexAddArgs = "index_add" {
        x: read,
        indices: read,
        src: read,
        axis: integer,
        out: output,
    }
}

operator! {
    /// `out = lhs @ rhs`.
    Matmul, MatmulArgs = "matmul" { lhs: read, rhs: read, out: output }
}

operator! {
    /// Moves host tensor `x` onto the device `like` resides on.
    ToDevice, ToDeviceArgs = "to_device" { x: read, like: read, out: output }
}

/// Unary function codes for [`Unary`].
pub mod unary {
    pub const SIGMOID: usize = 0;
    pub const SILU: usize = 1;
    pub const ABS: usize = 2;
    pub const SQRT: usize = 3;
    pub const SIGN: usize = 4;
}

operator! {
    /// `out = f(x)` elementwise for a function of [`unary`].
    Unary, UnaryArgs = "unary" { x: read, function: integer, out: output }
}

/// Binary function codes for [`Binary`] and [`Scalar`].
pub mod binary {
    pub const ADD: usize = 0;
    pub const SUB: usize = 1;
    pub const MUL: usize = 2;
    pub const DIV: usize = 3;
    pub const MAXIMUM: usize = 4;
    pub const MINIMUM: usize = 5;
    pub const REMAINDER: usize = 6;
    pub const XOR: usize = 7;
    pub const GE: usize = 8;
    pub const LT: usize = 9;
    pub const EQ: usize = 10;
}

operator! {
    /// `out = f(lhs, rhs)` elementwise, broadcast.
    Binary, BinaryArgs = "binary" { lhs: read, rhs: read, function: integer, out: output }
}

operator! {
    /// `out = f(x, value)` elementwise.
    Scalar, ScalarArgs = "scalar" { x: read, function: integer, value: float, out: output }
}

operator! {
    /// `out = mean(x)` along `axis`, the axis removed.
    Mean, MeanArgs = "mean" { x: read, axis: integer, out: output }
}

/// A tensor of zeros of `shape` and `dtype` on `like`'s device.
pub struct Zeros;

pub struct ZerosArgs<'a> {
    pub like: &'a Tensor,
    pub shape: &'a str,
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<ZerosArgs<'a>> {
        let [like, shape, dtype, out] = listed(Self::NAME, arguments)?;
        Ok(ZerosArgs {
            like: like.read()?,
            shape: shape.text()?,
            dtype: dtype.integer()?,
            out: out.output()?,
        })
    }
}

fn extents(shape: &[usize]) -> String {
    shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// `out = [inputs[0], inputs[1], ...]` along `axis`.
pub struct Concat;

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

    fn launch_listed(
        kernel: &dyn uniserve::kernel::Kernel<Self>,
        listed: &[abi::Argument],
    ) -> Result<Vec<u32>> {
        let (first, rest) = listed
            .split_first()
            .ok_or_else(|| uniserve::Error::new("`concat` expects [axis, inputs..., out]"))?;
        let abi::Argument::Integer(axis) = *first else {
            return Err(uniserve::Error::new("`concat`: first argument is axis"));
        };
        let (last, mid) = rest
            .split_last()
            .ok_or_else(|| uniserve::Error::new("`concat`: missing output argument"))?;
        if !matches!(last, abi::Argument::Output) {
            return Err(uniserve::Error::new("`concat`: last argument is output"));
        }

        // Borrow handles without dropping them when returning across the boundary.
        let owned: Vec<std::mem::ManuallyDrop<Tensor>> = mid
            .iter()
            .map(|arg| match arg {
                abi::Argument::Read(handle) => {
                    Ok(std::mem::ManuallyDrop::new(Tensor::from_handle_raw(*handle)))
                }
                _ => Err(uniserve::Error::new("`concat`: inputs must be read tensors")),
            })
            .collect::<Result<Vec<_>>>()?;
        let refs: Vec<&Tensor> = owned.iter().map(|t| &**t).collect();
        let mut out = Tensor::unbound();
        kernel.launch(ConcatArgs {
            inputs: &refs,
            axis: axis as usize,
            out: &mut out,
        })?;
        let out_handle = std::mem::ManuallyDrop::new(out).handle();
        Ok(vec![out_handle])
    }
}

/// Helper invoking an output-creating operator and returning its bound tensor.
pub fn made(launch: impl FnOnce(&mut Tensor) -> Result<()>) -> Result<Tensor> {
    let mut out = Tensor::unbound();
    launch(&mut out)?;
    Ok(out)
}

/// Joins `inputs` along `axis`.
pub fn concat(inputs: &[&Tensor], axis: usize) -> Result<Tensor> {
    made(|out| call::<Concat>(ConcatArgs { inputs, axis, out }))
}

/// Numerical tensor operations layered over [`Tensor`].
pub trait TensorExt {
    fn to_dtype(&self, dtype: DType) -> Result<Tensor>;
    fn contiguous(&self) -> Result<Tensor>;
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
    fn unary(&self, function: usize) -> Result<Tensor>;
    fn binary(&self, rhs: &Tensor, function: usize) -> Result<Tensor>;
    fn scalar(&self, function: usize, value: f32) -> Result<Tensor>;
    fn mean(&self, axis: usize) -> Result<Tensor>;
    fn affine(&self, mul: f32, add: f32) -> Result<Tensor>;
    fn constant<T: Element>(&self, values: &[T], shape: &[usize]) -> Result<Tensor>;
}

impl TensorExt for Tensor {
    fn to_dtype(&self, dtype: DType) -> Result<Tensor> {
        made(|out| {
            call::<Cast>(CastArgs {
                x: self,
                dtype: abi::dtype_code(dtype) as usize,
                out,
            })
        })
    }

    fn contiguous(&self) -> Result<Tensor> {
        made(|out| call::<Contiguous>(ContiguousArgs { x: self, out }))
    }

    fn take(&self, indices: &Tensor, axis: usize) -> Result<Tensor> {
        made(|out| {
            call::<Take>(TakeArgs {
                x: self,
                indices,
                axis,
                out,
            })
        })
    }

    fn slice_set(&mut self, src: &Tensor, axis: usize, offset: usize) -> Result<()> {
        call::<SliceSet>(SliceSetArgs {
            into: self,
            src,
            axis,
            offset,
        })
    }

    fn broadcast_add(&self, rhs: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<BroadcastAdd>(BroadcastAddArgs {
                lhs: self,
                rhs,
                out,
            })
        })
    }

    fn broadcast_sub(&self, rhs: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<BroadcastSub>(BroadcastSubArgs {
                lhs: self,
                rhs,
                out,
            })
        })
    }

    fn broadcast_mul(&self, rhs: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<BroadcastMul>(BroadcastMulArgs {
                lhs: self,
                rhs,
                out,
            })
        })
    }

    fn broadcast_div(&self, rhs: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<BroadcastDiv>(BroadcastDivArgs {
                lhs: self,
                rhs,
                out,
            })
        })
    }

    fn where_cond(&self, on_true: &Tensor, on_false: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<WhereCond>(WhereCondArgs {
                mask: self,
                on_true,
                on_false,
                out,
            })
        })
    }

    fn sum(&self, axis: usize) -> Result<Tensor> {
        made(|out| call::<Sum>(SumArgs { x: self, axis, out }))
    }

    fn scatter(&self, indices: &Tensor, src: &Tensor, axis: usize) -> Result<Tensor> {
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

    fn index_add(&self, indices: &Tensor, src: &Tensor, axis: usize) -> Result<Tensor> {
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

    fn matmul(&self, rhs: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<Matmul>(MatmulArgs {
                lhs: self,
                rhs,
                out,
            })
        })
    }

    fn to_device(&self, like: &Tensor) -> Result<Tensor> {
        made(|out| call::<ToDevice>(ToDeviceArgs { x: self, like, out }))
    }

    fn zeros_on(&self, shape: &[usize], dtype: DType) -> Result<Tensor> {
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

    fn unary(&self, function: usize) -> Result<Tensor> {
        made(|out| {
            call::<Unary>(UnaryArgs {
                x: self,
                function,
                out,
            })
        })
    }

    fn binary(&self, rhs: &Tensor, function: usize) -> Result<Tensor> {
        made(|out| {
            call::<Binary>(BinaryArgs {
                lhs: self,
                rhs,
                function,
                out,
            })
        })
    }

    fn scalar(&self, function: usize, value: f32) -> Result<Tensor> {
        made(|out| {
            call::<Scalar>(ScalarArgs {
                x: self,
                function,
                value,
                out,
            })
        })
    }

    fn mean(&self, axis: usize) -> Result<Tensor> {
        made(|out| call::<Mean>(MeanArgs { x: self, axis, out }))
    }

    fn affine(&self, mul: f32, add: f32) -> Result<Tensor> {
        made(|out| {
            call::<Affine>(AffineArgs {
                x: self,
                mul,
                add,
                out,
            })
        })
    }

    fn constant<T: Element>(&self, values: &[T], shape: &[usize]) -> Result<Tensor> {
        Tensor::host(values, shape)?.to_device(self)
    }
}
