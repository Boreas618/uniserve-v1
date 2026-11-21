//! Dense linear projection `out = x · weightᵀ + bias`.
//!
//! Accumulates in FP32 and rounds once into its input's element type; a bias joins the
//! accumulator.

use ops::gemm::{Args, Gemm};
use tensor::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::functional::common::{ACCUMULATE, Fused, as_rows, columns, compute, like_rows, vector};

pub use ops::gemm::WeightOrder;

/// `x · weightᵀ + bias` over a dense weight: `[..., n]` in `x`'s element type for `x` of
/// `[..., k]`.
///
/// `weight` is `[n, k]` in [`WeightOrder::NxK`], as a checkpoint stores a projection, or
/// `[k, n]` in [`WeightOrder::KxN`]; it has `x`'s element type. `bias`, when given, is `[n]`.
///
/// # Errors
///
/// When the weight is not a matrix whose contraction axis is `x`'s row width, the bias is
/// another width, or the operator refuses its arguments.
pub fn linear(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    order: WeightOrder,
) -> Result<Tensor> {
    linear_as(x, weight, bias, order, x.dtype())
}

/// `x · weightᵀ + bias` over a dense weight, rounded directly to `out_dtype`.
fn linear_as(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    order: WeightOrder,
    out_dtype: DType,
) -> Result<Tensor> {
    const OWNER: &str = LinearCall::OWNER;

    let k = columns(OWNER, x)?;
    let &[first, second] = weight.dims() else {
        return Err(Error::shape(
            OWNER,
            format!("a weight is a matrix, not {:?}", weight.dims()),
        ));
    };
    let (contraction, n) = match order {
        WeightOrder::KxN => (first, second),
        WeightOrder::NxK => (second, first),
    };
    if contraction != k as usize {
        return Err(Error::shape(
            OWNER,
            format!(
                "a weight of {:?} in {order} order has another contraction axis than rows of {k}",
                weight.dims()
            ),
        ));
    }
    let n = u32::try_from(n).map_err(|_| Error::shape(OWNER, format!("{n} output channels")))?;
    if let Some(bias) = bias {
        vector(OWNER, "bias", bias, n)?;
    }

    let rows = as_rows(OWNER, x)?;

    compute(LinearCall {
        x,
        rows,
        weight,
        bias,
        order,
        n,
        out_dtype,
    })
}

/// A checked call of [`linear`]: `rows` is `x` as its rows, and `n` the output channels.
struct LinearCall<'t> {
    x: &'t Tensor,
    rows: Tensor,
    weight: &'t Tensor,
    bias: Option<&'t Tensor>,
    order: WeightOrder,
    n: u32,
    out_dtype: DType,
}

impl LinearCall<'_> {
    const OWNER: &'static str = "linear";
}

impl Fused for LinearCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.x.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            x,
            rows,
            weight,
            bias,
            order,
            out_dtype,
            ..
        } = self;
        let weight = weight.to_dtype(ACCUMULATE)?;
        let weight = match order {
            WeightOrder::KxN => weight,
            WeightOrder::NxK => weight.t()?,
        };

        let mut product = rows.to_dtype(ACCUMULATE)?.matmul(&weight)?;
        if let Some(bias) = bias {
            product = product.broadcast_add(&bias.to_dtype(ACCUMULATE)?)?;
        }
        like_rows(product.to_dtype(out_dtype)?, x)
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            x,
            rows,
            weight,
            bias,
            order,
            n,
            out_dtype,
        } = self;
        let out = ops::empty((rows.dims()[0], n as usize), out_dtype)?;
        ops::call::<Gemm>(Args {
            input: ops::operand(&rows)?,
            weight: ops::operand(weight)?,
            bias: bias.map(ops::operand).transpose()?,
            out: ops::operand(&out)?,
            alpha: 1.0,
            order,
        })?;
        like_rows(out, x)
    }
}
