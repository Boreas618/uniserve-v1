//! Dense linear projection `out = x · weightᵀ + bias`.
//!
//! Accumulates in FP32 and rounds once into its input's element type; a bias joins the
//! accumulator.

use ops::dequant::{DequantGemm, DequantGemmArgs, Packing};
use ops::dynamic_scale::{self, DynamicScale, FLOOR};
use ops::fp4::{BLOCK_ELEMENTS, GemmArgs, Nvfp4Gemm, PACKED_M_CLASSES};
use ops::fp8::{E4M3_MAX, Fp8Gemm, Fp8GemmArgs, Fp8Quantize, Fp8QuantizeArgs};
use ops::gemm::{Args, Gemm};
use ops::reduce::{self, Reduce};
use uniserve::primitives::Reduction;
use tensor::{D, DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::functional::common::{ACCUMULATE, Fused, as_rows, columns, compute, like_rows, vector};
use crate::functional::nvfp4::{decoded, encoded, launch_quantize, weight_only_decoded};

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

/// `x · weightᵀ + bias` over a per-tensor FP8 weight (`[n, k]` F8_E4M3).
pub fn linear_fp8(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    encode: &Tensor,
    alpha: &Tensor,
) -> Result<Tensor> {
    const OWNER: &str = LinearFp8Call::OWNER;

    let k = columns(OWNER, x)?;
    let &[n, contraction] = weight.dims() else {
        return Err(Error::shape(
            OWNER,
            format!("a weight is a matrix, not {:?}", weight.dims()),
        ));
    };
    if contraction != k as usize || weight.dtype() != DType::F8E4M3 {
        return Err(Error::shape(
            OWNER,
            format!(
                "an FP8 weight is [n, {k}] F8_E4M3, not {} {:?}",
                ops::abi::name(weight.dtype()),
                weight.dims()
            ),
        ));
    }
    let n = u32::try_from(n).map_err(|_| Error::shape(OWNER, format!("{n} output channels")))?;
    if let Some(bias) = bias {
        vector(OWNER, "bias", bias, n)?;
    }
    factor(OWNER, "encode", encode)?;
    factor(OWNER, "alpha", alpha)?;

    let rows = as_rows(OWNER, x)?;

    compute(LinearFp8Call {
        x,
        rows,
        weight,
        bias,
        encode,
        alpha,
        n,
    })
}

struct LinearFp8Call<'t> {
    x: &'t Tensor,
    rows: Tensor,
    weight: &'t Tensor,
    bias: Option<&'t Tensor>,
    encode: &'t Tensor,
    alpha: &'t Tensor,
    n: u32,
}

impl LinearFp8Call<'_> {
    const OWNER: &'static str = "linear_fp8";
}

impl Fused for LinearFp8Call<'_> {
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
            encode,
            alpha,
            ..
        } = self;
        let limit = f64::from(E4M3_MAX);
        let encoded = rows
            .to_dtype(ACCUMULATE)?
            .broadcast_mul(&encode.reshape(())?)?
            .clamp(-limit, limit)?
            .to_dtype(DType::F8E4M3)?
            .to_dtype(ACCUMULATE)?;

        let mut product = encoded
            .matmul(&weight.to_dtype(ACCUMULATE)?.t()?)?
            .broadcast_mul(&alpha.reshape(())?)?;
        if let Some(bias) = bias {
            product = product.broadcast_add(&bias.to_dtype(ACCUMULATE)?)?;
        }
        like_rows(product.to_dtype(x.dtype())?, x)
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            x,
            rows,
            weight,
            bias,
            encode,
            alpha,
            n,
        } = self;
        let (m, k) = (rows.dims()[0], rows.dims()[1]);
        let codes = ops::empty((m, k), DType::F8E4M3)?;
        ops::call::<Fp8Quantize>(Fp8QuantizeArgs {
            input: ops::operand(&rows)?,
            out: ops::operand(&codes)?,
            encode: ops::operand(encode)?,
        })?;

        let out = ops::empty((m, n as usize), x.dtype())?;
        ops::call::<Fp8Gemm>(Fp8GemmArgs {
            input: ops::operand(&codes)?,
            weight: ops::operand(weight)?,
            bias: bias.map(ops::operand).transpose()?,
            out: ops::operand(&out)?,
            alpha: ops::operand(alpha)?,
        })?;
        like_rows(out, x)
    }
}

/// `x · decode(weight)ᵀ (+ bias)` over a weight-only quantized weight.
pub fn linear_dequant(
    x: &Tensor,
    (values, scales, tensor_scale): (&Tensor, &Tensor, Option<&Tensor>),
    bias: Option<&Tensor>,
    packing: Packing,
) -> Result<Tensor> {
    const OWNER: &str = LinearDequantCall::OWNER;
    let refuse = |problem: String| Error::shape(OWNER, problem);

    let k = columns(OWNER, x)?;
    let &[n, stored] = values.dims() else {
        return Err(refuse(format!(
            "an encoded weight is a matrix, not {:?}",
            values.dims()
        )));
    };
    let (contraction, table) = match packing {
        Packing::Nvfp4 => (stored * 2, vec![n, stored * 2 / BLOCK_ELEMENTS as usize]),
        Packing::Fp8Blocks { rows, columns } => (
            stored,
            vec![n.div_ceil(rows as usize), stored.div_ceil(columns as usize)],
        ),
    };
    if contraction != k as usize || scales.dims() != table.as_slice() {
        return Err(refuse(format!(
            "rows of {k} elements against a {} weight of {:?} with scales of {:?}",
            packing.as_str(),
            values.dims(),
            scales.dims()
        )));
    }
    match (packing, tensor_scale) {
        (Packing::Nvfp4, Some(scale)) => factor(OWNER, "tensor scale", scale)?,
        (Packing::Fp8Blocks { .. }, None) => {}
        _ => {
            return Err(refuse(format!(
                "a {} weight {} a tensor scale",
                packing.as_str(),
                if tensor_scale.is_some() {
                    "takes no"
                } else {
                    "is multiplied by"
                }
            )));
        }
    }
    if !matches!(x.dtype(), DType::BF16 | DType::F16) {
        return Err(refuse(format!(
            "{} activations; a weight-only product reads BF16 or FP16",
            ops::abi::name(x.dtype())
        )));
    }
    let outputs = u32::try_from(n).map_err(|_| refuse(format!("{n} output channels")))?;
    if let Some(bias) = bias {
        vector(OWNER, "bias", bias, outputs)?;
    }

    compute(LinearDequantCall {
        x,
        rows: as_rows(OWNER, x)?,
        fields: (values, scales, tensor_scale),
        bias,
        packing,
        n: outputs,
    })
}

struct LinearDequantCall<'t> {
    x: &'t Tensor,
    rows: Tensor,
    fields: (&'t Tensor, &'t Tensor, Option<&'t Tensor>),
    bias: Option<&'t Tensor>,
    packing: Packing,
    n: u32,
}

impl LinearDequantCall<'_> {
    const OWNER: &'static str = "linear_dequant";
}

impl Fused for LinearDequantCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.x.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            x,
            rows,
            fields: (values, scales, tensor_scale),
            bias,
            packing,
            ..
        } = self;

        let mut weight = weight_only_decoded(values, scales, packing)?;
        if let Some(scale) = tensor_scale {
            weight = weight.broadcast_mul(&scale.to_dtype(ACCUMULATE)?.reshape(())?)?;
        }
        let mut product = rows.to_dtype(ACCUMULATE)?.matmul(&weight.t()?)?;
        if let Some(bias) = bias {
            product = product.broadcast_add(&bias.to_dtype(ACCUMULATE)?)?;
        }
        like_rows(product.to_dtype(x.dtype())?, x)
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            x,
            rows,
            fields: (values, scales, tensor_scale),
            bias,
            packing,
            n,
        } = self;

        let out = ops::empty((rows.dims()[0], n as usize), x.dtype())?;
        ops::call::<DequantGemm>(DequantGemmArgs {
            input: ops::operand(&rows)?,
            values: ops::operand(values)?,
            scales: ops::operand(scales)?,
            tensor_scale: tensor_scale.map(ops::operand).transpose()?,
            bias: bias.map(ops::operand).transpose()?,
            out: ops::operand(&out)?,
            packing,
        })?;
        like_rows(out, x)
    }
}

/// Computes `(encode, alpha)` dynamically from `x`'s absmax against `weight_amax`.
pub fn dynamic_scales(x: &Tensor, weight_amax: &Tensor, range: f32) -> Result<(Tensor, Tensor)> {
    const OWNER: &str = DynamicScalesCall::OWNER;

    if !matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32) {
        return Err(Error::shape(
            OWNER,
            format!(
                "{} activations; a scale is measured from BF16, FP16 or FP32",
                ops::abi::name(x.dtype())
            ),
        ));
    }
    factor(OWNER, "weight's largest magnitude", weight_amax)?;
    let rows = as_rows(OWNER, x)?;
    let count = rows.dims()[0];
    if count == 0 {
        return Err(Error::shape(
            OWNER,
            "an activation of no rows has no magnitude".to_owned(),
        ));
    }

    compute(DynamicScalesCall {
        x,
        rows,
        weight_amax,
        range,
        count,
    })
}

struct DynamicScalesCall<'t> {
    x: &'t Tensor,
    rows: Tensor,
    weight_amax: &'t Tensor,
    range: f32,
    count: usize,
}

impl DynamicScalesCall<'_> {
    const OWNER: &'static str = "dynamic_scales";
}

impl Fused for DynamicScalesCall<'_> {
    type Output = (Tensor, Tensor);

    fn device(&self) -> &Device {
        self.x.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            rows,
            weight_amax,
            range,
            ..
        } = self;
        let amax = rows
            .to_dtype(ACCUMULATE)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?
            .max(FLOOR);
        let weight = weight_amax
            .to_dtype(ACCUMULATE)?
            .flatten_all()?
            .to_vec1::<f32>()?[0];

        let encode = Tensor::new(&[range / amax], &Device::Cpu)?;
        let alpha = Tensor::new(&[(amax / range) * (weight / range)], &Device::Cpu)?;
        Ok((encode, alpha))
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            x,
            rows,
            weight_amax,
            range,
            count,
        } = self;
        let partials = ops::empty((count, 1), x.dtype())?;
        ops::call::<Reduce>(reduce::Args {
            x: ops::operand(&rows)?,
            out: ops::operand(&partials)?,
            axes: &[1],
            function: Reduction::AbsMax,
        })?;

        let encode = ops::empty(1, DType::F32)?;
        let alpha = ops::empty(1, DType::F32)?;
        ops::call::<DynamicScale>(dynamic_scale::Args {
            partials: ops::operand(&partials.flatten_all()?)?,
            weight_amax: ops::operand(weight_amax)?,
            encode: ops::operand(&encode)?,
            alpha: ops::operand(&alpha)?,
            range,
            floor: FLOOR,
        })?;
        Ok((encode, alpha))
    }
}

fn factor(owner: &'static str, what: &str, tensor: &Tensor) -> Result<()> {
    if tensor.dtype() != DType::F32 || tensor.elem_count() != 1 {
        return Err(Error::shape(
            owner,
            format!(
                "the {what} is {} {:?}, and a product reads one FP32 number",
                ops::abi::name(tensor.dtype()),
                tensor.dims()
            ),
        ));
    }
    Ok(())
}

/// `x · weightᵀ + bias` over a packed NVFP4 weight.
pub fn linear_nvfp4(
    x: &Tensor,
    values: &Tensor,
    scales: &Tensor,
    bias: Option<&Tensor>,
    input_scale: &Tensor,
    alpha: &Tensor,
) -> Result<Tensor> {
    const OWNER: &str = "linear_nvfp4";
    let refuse = |problem: String| Error::shape(OWNER, problem);

    let &[n, packed] = values.dims() else {
        return Err(refuse(format!(
            "a packed weight is a U8 matrix, not {:?}",
            values.dims()
        )));
    };
    if values.dtype() != DType::U8 {
        return Err(refuse(format!(
            "a packed weight is a U8 matrix, not {} {:?}",
            ops::abi::name(values.dtype()),
            values.dims()
        )));
    }
    let k = columns(OWNER, x)?;
    if packed * 2 != k as usize || !k.is_multiple_of(BLOCK_ELEMENTS) {
        return Err(refuse(format!(
            "rows of {k} elements against a packed weight of {:?}: the contraction is whole \
             sixteen-element blocks, two codes a byte",
            values.dims()
        )));
    }

    let expected = Nvfp4Gemm::SCALE_LAYOUT.shape(n as u64, u64::from(k));
    let stated: Vec<u64> = scales.dims().iter().map(|dim| *dim as u64).collect();
    if stated != expected {
        return Err(refuse(format!(
            "the block scales are {:?}; {n} rows of {k} elements take {:?} in the {} layout",
            scales.dims(),
            expected,
            Nvfp4Gemm::SCALE_LAYOUT
        )));
    }
    factor(OWNER, "input scale", input_scale)?;
    factor(OWNER, "alpha", alpha)?;

    if !matches!(x.dtype(), DType::BF16 | DType::F16) {
        return Err(refuse(format!(
            "{} activations; NVFP4 encodes BF16 or FP16",
            ops::abi::name(x.dtype())
        )));
    }
    let outputs = u32::try_from(n).map_err(|_| refuse(format!("{n} output channels")))?;
    if let Some(bias) = bias {
        vector(OWNER, "bias", bias, outputs)?;
    }
    let rows = as_rows(OWNER, x)?;
    let count = rows.dims()[0];
    if count == 0 {
        return Err(refuse("a projection of no rows has no kernel".to_owned()));
    }

    let product = compute(LinearNvfp4Call {
        x,
        rows,
        values,
        scales,
        input_scale,
        alpha,
    })?;

    let out = match bias {
        Some(bias) => product.broadcast_add(&bias.to_dtype(x.dtype())?)?,
        None => product,
    };
    like_rows(out, x)
}

struct LinearNvfp4Call<'t> {
    x: &'t Tensor,
    rows: Tensor,
    values: &'t Tensor,
    scales: &'t Tensor,
    input_scale: &'t Tensor,
    alpha: &'t Tensor,
}

impl Fused for LinearNvfp4Call<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.x.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            x,
            rows,
            values,
            scales,
            input_scale,
            alpha,
        } = self;
        Ok(nvfp4_formula(&rows, values, scales, input_scale, alpha)?.to_dtype(x.dtype())?)
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            rows,
            values,
            scales,
            input_scale,
            alpha,
            ..
        } = self;
        packed_product(&rows, values, scales, input_scale, alpha)
    }
}

fn packed_product(
    rows: &Tensor,
    values: &Tensor,
    scales: &Tensor,
    input_scale: &Tensor,
    alpha: &Tensor,
) -> Result<Tensor> {
    let (count, k) = (rows.dims()[0], rows.dims()[1]);
    let (n, packed) = (values.dims()[0], values.dims()[1]);

    let largest = PACKED_M_CLASSES[PACKED_M_CLASSES.len() - 1] as usize;
    let mut blocks = Vec::with_capacity(count.div_ceil(largest));
    let mut first = 0;
    while first < count {
        let held = (count - first).min(largest);
        let class = ops::fp4::packed_rows(held as u32)? as usize;

        blocks.push((first, held, class));
        first += held;
    }

    let padded: usize = blocks.iter().map(|(_, _, class)| class).sum();
    let out = ops::empty((padded, n), rows.dtype())?;

    for (first, held, class) in blocks {
        let packed_rows = ops::empty((class, packed), DType::U8)?;
        let class_scales = Nvfp4Gemm::SCALE_LAYOUT.shape(class as u64, k as u64);
        let packed_scales = ops::empty(
            (class_scales[0] as usize, class_scales[1] as usize),
            DType::U8,
        )?;
        let token_scale = ops::empty(class, DType::F32)?;

        let row_scales = Nvfp4Gemm::SCALE_LAYOUT.shape(held as u64, k as u64);
        launch_quantize(
            &rows.narrow(0, first, held)?,
            input_scale,
            Nvfp4Gemm::SCALE_LAYOUT,
            (
                ops::operand(&packed_rows.narrow(0, 0, held)?)?,
                ops::operand(&packed_scales.narrow(0, 0, row_scales[0] as usize)?)?,
                ops::operand(&token_scale.narrow(0, 0, held)?)?,
            ),
        )?;

        ops::call::<Nvfp4Gemm>(GemmArgs {
            input: ops::operand(&packed_rows)?,
            weight: ops::operand(values)?,
            input_scales: ops::operand(&packed_scales)?,
            weight_scales: ops::operand(scales)?,
            alpha: ops::operand(alpha)?,
            bias: None,
            out: ops::operand(&out.narrow(0, first, class)?)?,
        })?;
    }
    Ok(out.narrow(0, 0, count)?)
}

fn nvfp4_formula(
    rows: &Tensor,
    values: &Tensor,
    scales: &Tensor,
    input_scale: &Tensor,
    alpha: &Tensor,
) -> Result<Tensor> {
    let (m, k) = (rows.dims()[0], rows.dims()[1]);

    let (codes, scale) = encoded(rows, input_scale)?;
    let activation = codes
        .broadcast_mul(&scale.unsqueeze(D::Minus1)?)?
        .reshape((m, k))?;
    let weight = decoded(values, scales, Nvfp4Gemm::SCALE_LAYOUT)?;

    Ok(activation
        .matmul(&weight.t()?)?
        .broadcast_mul(&alpha.reshape(())?)?)
}
