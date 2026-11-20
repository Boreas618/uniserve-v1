//! Activations: the gated activation of a transformer's MLP, and the plain GELU, SiLU and Snake.
//!
//! A gated MLP projects one hidden state into two halves and multiplies the activation of one
//! half by the other. Three operators state that product, and they differ in the FP32 evaluation
//! order and the points where they round ([`Rounding`]):
//!
//! ```text
//! act_and_mul                out = round(act(gate) · value)                    Rounding::Fused
//! act_and_mul, stepwise      out = round(round(act(gate)) · value)             Rounding::Stepwise
//! swiglu, value_first_swiglu out = round((value · gate) / (1 + exp(−gate)))    Rounding::ValueProduct
//! ```
//!
//! The three orders round differently, so a model keeps the one its reference computes: a
//! reference that evaluates the activation and the product as separate rounded steps keeps the
//! stepwise form; the SwiGLU kernels multiply value and gate before dividing by the sigmoid's
//! denominator.
//!
//! The plain activations are tensor operations ([`silu`], [`gelu`], [`gelu_tanh`]); [`snake`]
//! evaluates its whole expression in FP32 and rounds once, which a composition would not.

pub use ops::activation::Activation;
use ops::activation::{
    ActAndMul, ActAndMulArgs, Swiglu, SwigluArgs, ValueFirstSwiglu, ValueFirstSwigluArgs,
};
use ops::activation1d::{
    Activation1d, Args, BETA_FLOOR, crop, lowpass_pads, output_length, upsample_pad,
};
use tensor::{D, DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::functional::common::{Fused, as_rows, columns, compute, like_rows, same_rows, vector};

/// The FP32 evaluation order and rounding points of a gated product; see the module table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rounding {
    /// `act(gate) · value` in FP32, rounded once.
    Fused,
    /// `act(gate)` rounded to the gate's element type, then the product rounded.
    Stepwise,
    /// `(value · gate) / (1 + exp(−gate))` in FP32, rounded once: the SwiGLU kernels' order, SiLU
    /// only.
    ValueProduct,
}

/// The sigmoid linear unit, `x / (1 + exp(−x))`, elementwise.
///
/// # Errors
///
/// When `x` is not a floating-point tensor.
pub fn silu(x: &Tensor) -> Result<Tensor> {
    Ok(x.silu()?)
}

/// PyTorch's `gelu`, the exact one: `0.5x(1 + erf(x/√2))`, elementwise.
///
/// # Errors
///
/// When `x` is not a floating-point tensor.
pub fn gelu(x: &Tensor) -> Result<Tensor> {
    Ok(x.gelu_erf()?)
}

/// PyTorch's `gelu_pytorch_tanh`: `0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))`, elementwise.
///
/// A checkpoint whose configuration says `gelu_pytorch_tanh` takes this one and a checkpoint
/// that says plain `gelu` takes [`gelu`]: they are different functions.
///
/// # Errors
///
/// When `x` is not a floating-point tensor.
pub fn gelu_tanh(x: &Tensor) -> Result<Tensor> {
    Ok(x.gelu()?)
}

/// `activation` of the FP32 tensor `x`, elementwise.
pub(crate) fn activate(x: &Tensor, activation: Activation) -> Result<Tensor> {
    Ok(match activation {
        Activation::Silu => x.silu()?,
        Activation::Gelu => x.gelu_erf()?,
        Activation::GeluTanh => x.gelu()?,
        Activation::Sigmoid => x.sigmoid()?,
    })
}

/// The gated activation `act(gate) · value`, the activation evaluated in FP32.
///
/// `gate` and `value` are `[rows, width]` of one element type, each with unit stride along its
/// rows: two tensors, or the two halves of one packed projection as strided views of its rows.
/// With `stepwise` the activation is rounded into the element type before the product, the
/// eager expression's rounding; without it the product rounds once. The result is a contiguous
/// `[rows, width]` tensor of the same element type.
///
/// # Errors
///
/// When the halves differ in shape or element type, or the operator refuses its arguments.
pub fn act_and_mul(
    gate: &Tensor,
    value: &Tensor,
    activation: Activation,
    stepwise: bool,
) -> Result<Tensor> {
    const OWNER: &str = ActAndMulCall::OWNER;

    columns(OWNER, gate)?;
    same_rows(OWNER, "value half", value, gate)?;

    compute(ActAndMulCall {
        gate,
        value,
        activation,
        stepwise,
    })
}

/// A checked call of [`act_and_mul`].
struct ActAndMulCall<'t> {
    gate: &'t Tensor,
    value: &'t Tensor,
    activation: Activation,
    stepwise: bool,
}

impl ActAndMulCall<'_> {
    const OWNER: &'static str = "act_and_mul";
}

impl Fused for ActAndMulCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.gate.device()
    }

    fn cpu(self) -> Result<Tensor> {
        let Self { gate, value, .. } = self;
        let mut activated = activate(&gate.to_dtype(DType::F32)?, self.activation)?;
        if self.stepwise {
            activated = activated.to_dtype(gate.dtype())?.to_dtype(DType::F32)?;
        }
        let product = (activated * value.to_dtype(DType::F32)?)?;

        Ok(product.to_dtype(gate.dtype())?)
    }

    fn launch(self) -> Result<Tensor> {
        let Self { gate, value, .. } = self;
        let (gate_rows, value_rows) = (as_rows(Self::OWNER, gate)?, as_rows(Self::OWNER, value)?);
        let out = ops::empty(gate_rows.shape(), gate.dtype())?;
        ops::call::<ActAndMul>(ActAndMulArgs {
            gate: ops::operand(&gate_rows)?,
            value: ops::operand(&value_rows)?,
            out: ops::operand(&out)?,
            activation: self.activation,
            stepwise: self.stepwise,
        })?;
        like_rows(out, gate)
    }
}

/// The SwiGLU product in the value-product order over two halves:
/// `((value + value_bias) · (gate + gate_bias)) / (1 + exp(−(gate + gate_bias)))`, in FP32,
/// rounded once.
///
/// `value` and `gate` are `[rows, width]` of one element type with unit stride along their rows;
/// each bias, when given, is one `[width]` vector added to its half before the activation.
///
/// # Errors
///
/// When the halves differ in shape or element type, a bias is not one vector of the row width,
/// or the operator refuses its arguments.
pub fn swiglu(
    value: &Tensor,
    gate: &Tensor,
    value_bias: Option<&Tensor>,
    gate_bias: Option<&Tensor>,
) -> Result<Tensor> {
    const OWNER: &str = SwigluCall::OWNER;

    let width = columns(OWNER, value)?;
    same_rows(OWNER, "gate half", gate, value)?;
    for (name, bias) in [("value bias", value_bias), ("gate bias", gate_bias)] {
        if let Some(bias) = bias {
            vector(OWNER, name, bias, width)?;
        }
    }

    compute(SwigluCall {
        value,
        gate,
        value_bias,
        gate_bias,
    })
}

/// A checked call of [`swiglu`].
struct SwigluCall<'t> {
    value: &'t Tensor,
    gate: &'t Tensor,
    value_bias: Option<&'t Tensor>,
    gate_bias: Option<&'t Tensor>,
}

impl SwigluCall<'_> {
    const OWNER: &'static str = "swiglu";
}

impl Fused for SwigluCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.value.device()
    }

    fn cpu(self) -> Result<Tensor> {
        let biased = |half: &Tensor, bias: Option<&Tensor>| -> Result<Tensor> {
            let half = half.to_dtype(DType::F32)?;
            match bias {
                Some(bias) => Ok(half.broadcast_add(&bias.to_dtype(DType::F32)?)?),
                None => Ok(half),
            }
        };
        let (value32, gate32) = (
            biased(self.value, self.value_bias)?,
            biased(self.gate, self.gate_bias)?,
        );
        let denominator = (gate32.neg()?.exp()? + 1.0)?;

        Ok(((value32 * &gate32)? / denominator)?.to_dtype(self.value.dtype())?)
    }

    fn launch(self) -> Result<Tensor> {
        let Self { value, gate, .. } = self;
        let (value_rows, gate_rows) = (as_rows(Self::OWNER, value)?, as_rows(Self::OWNER, gate)?);
        let out = ops::empty(value_rows.shape(), value.dtype())?;
        ops::call::<Swiglu>(SwigluArgs {
            value: ops::operand(&value_rows)?,
            gate: ops::operand(&gate_rows)?,
            value_bias: self.value_bias.map(ops::operand).transpose()?,
            gate_bias: self.gate_bias.map(ops::operand).transpose()?,
            out: ops::operand(&out)?,
            partials: None,
        })?;
        like_rows(out, value)
    }
}

/// The SwiGLU product in the value-product order over one packed projection: `value_gate` is
/// `[rows, 2 · width]`, each row holding the value half and then the gate half, as a checkpoint
/// that fuses `[up, gate]` value-first stores it; `bias`, when given, is the packed
/// `[2 · width]` bias of the two halves. The result is `[rows, width]`, read in one pass.
///
/// # Errors
///
/// When the packed rows are not an even width, the bias is not one vector of the packed width,
/// or the operator refuses its arguments.
pub fn value_first_swiglu(value_gate: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    const OWNER: &str = ValueFirstSwigluCall::OWNER;

    let packed = columns(OWNER, value_gate)?;
    if !packed.is_multiple_of(2) {
        return Err(Error::shape(
            OWNER,
            format!("a packed row of {packed} elements does not hold two halves"),
        ));
    }
    if let Some(bias) = bias {
        vector(OWNER, "packed bias", bias, packed)?;
    }

    compute(ValueFirstSwigluCall {
        value_gate,
        bias,
        width: (packed / 2) as usize,
    })
}

/// A checked call of [`value_first_swiglu`]: `width` is the elements of one half of a packed row.
struct ValueFirstSwigluCall<'t> {
    value_gate: &'t Tensor,
    bias: Option<&'t Tensor>,
    width: usize,
}

impl ValueFirstSwigluCall<'_> {
    const OWNER: &'static str = "value_first_swiglu";
}

impl Fused for ValueFirstSwigluCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.value_gate.device()
    }

    fn cpu(self) -> Result<Tensor> {
        let Self {
            value_gate, width, ..
        } = self;
        let mut halves = as_rows(Self::OWNER, value_gate)?.to_dtype(DType::F32)?;
        if let Some(bias) = self.bias {
            halves = halves.broadcast_add(&bias.to_dtype(DType::F32)?)?;
        }
        let value = halves.narrow(D::Minus1, 0, width)?;
        let gate = halves.narrow(D::Minus1, width, width)?;
        let denominator = (gate.neg()?.exp()? + 1.0)?;

        let product = ((value * &gate)? / denominator)?.to_dtype(value_gate.dtype())?;
        like_rows(product, value_gate)
    }

    fn launch(self) -> Result<Tensor> {
        let Self { value_gate, .. } = self;
        let rows = as_rows(Self::OWNER, value_gate)?;
        let out = ops::empty((rows.dims()[0], self.width), value_gate.dtype())?;
        ops::call::<ValueFirstSwiglu>(ValueFirstSwigluArgs {
            value_gate: ops::operand(&rows)?,
            bias: self.bias.map(ops::operand).transpose()?,
            out: ops::operand(&out)?,
            partials: None,
        })?;
        like_rows(out, value_gate)
    }
}

/// The periodic activation `x + sin²(α·x) / (α + 1e-9)`, one frequency per channel, evaluated in
/// FP32 and rounded once.
///
/// `x` is `[rows, channels, width]` and `alpha` the checkpoint's raw per-channel parameter,
/// `[channels]` in `x`'s element type (not a log-space pair). The result has `x`'s shape and
/// element type.
///
/// # Errors
///
/// When `x` is not three axes, `alpha` is not one frequency per channel, or the operator
/// refuses its arguments.
pub fn snake(x: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    const OWNER: &str = SnakeCall::OWNER;

    let &[_, channels, _] = x.dims() else {
        return Err(Error::shape(
            OWNER,
            format!("{:?} is not [rows, channels, width]", x.dims()),
        ));
    };
    if channels == 0 || alpha.elem_count() != channels {
        return Err(Error::shape(
            OWNER,
            format!("{} frequencies for {channels} channels", alpha.elem_count()),
        ));
    }
    let channels = u32::try_from(channels)
        .map_err(|_| Error::shape(OWNER, format!("{channels} channels exceed a launch value")))?;

    compute(SnakeCall { x, alpha, channels })
}

/// A checked call of [`snake`]: `channels` is the frequencies of `alpha`.
struct SnakeCall<'t> {
    x: &'t Tensor,
    alpha: &'t Tensor,
    channels: u32,
}

impl SnakeCall<'_> {
    const OWNER: &'static str = "snake";
}

impl Fused for SnakeCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.x.device()
    }

    fn cpu(self) -> Result<Tensor> {
        let x32 = self.x.to_dtype(DType::F32)?;
        let alpha32 = self
            .alpha
            .to_dtype(DType::F32)?
            .reshape((1, self.channels as usize, 1))?;
        let periodic = x32
            .broadcast_mul(&alpha32)?
            .sin()?
            .sqr()?
            .broadcast_div(&(alpha32 + 1e-9)?)?;

        Ok((x32 + periodic)?.to_dtype(self.x.dtype())?)
    }

    fn launch(self) -> Result<Tensor> {
        let Self { x, alpha, .. } = self;
        let out = ops::empty(x.shape(), x.dtype())?;

        ops::call::<ops::snake::Snake>(ops::snake::Args {
            x: ops::operand(x)?,
            alpha: ops::operand(alpha)?,
            out: ops::operand(&out)?,
        })?;
        Ok(out)
    }
}

/// The alias-free SnakeBeta of `x`, `[channels, length]` or `[batch, channels, length]`: a
/// tensor of `x`'s shape and element type.
///
/// `alpha` and `beta` are SnakeBeta's `[channels]` parameters in log space, as the checkpoint
/// stores them, in FP32; `filter_up` and `filter_down` are the `[1, 1, kernel]` Kaiser-sinc
/// filters of the upsample and the low-pass, in `x`'s element type; `ratio` is the up- and
/// down-sampling ratio.
///
/// # Errors
///
/// When `x` is not a signal of the parameters' channels, the filters are not one even kernel
/// no shorter than the ratio, the signal is empty, or the operator refuses its arguments.
pub fn activation1d(
    x: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    filter_up: &Tensor,
    filter_down: &Tensor,
    ratio: u32,
) -> Result<Tensor> {
    const OWNER: &str = Activation1dCall::OWNER;

    let (batch, channels, length) = match *x.dims() {
        [channels, length] => (1, channels, length),
        [batch, channels, length] => (batch, channels, length),
        _ => {
            return Err(Error::shape(
                OWNER,
                format!(
                    "{:?} is neither [channels, samples] nor [batch, channels, samples]",
                    x.dims()
                ),
            ));
        }
    };
    let &[1, 1, kernel] = filter_up.dims() else {
        return Err(Error::shape(
            OWNER,
            format!("a filter is [1, 1, kernel], not {:?}", filter_up.dims()),
        ));
    };
    let step = ratio as usize;
    if length == 0
        || channels == 0
        || ratio == 0
        || kernel < 2
        || !kernel.is_multiple_of(2)
        || kernel < step
        || filter_down.dims() != filter_up.dims()
        || alpha.dims() != [channels]
        || beta.dims() != [channels]
    {
        return Err(Error::shape(
            OWNER,
            format!(
                "a signal of {:?} with {} and {} parameters and filters of {:?} and {:?} at \
                 ratio {ratio}",
                x.dims(),
                alpha.elem_count(),
                beta.elem_count(),
                filter_up.dims(),
                filter_down.dims()
            ),
        ));
    }
    let expected = output_length(length as u64, kernel as u64, u64::from(ratio))? as usize;

    compute(Activation1dCall {
        x,
        alpha,
        beta,
        filters: (filter_up, filter_down),
        ratio,
        extents: (batch, channels, length),
        expected,
    })
}

/// A checked call of [`activation1d`]: the filters' `ratio`, the signal's `(batch, channels,
/// length)` extents and the `expected` length of an output row.
struct Activation1dCall<'t> {
    x: &'t Tensor,
    alpha: &'t Tensor,
    beta: &'t Tensor,
    filters: (&'t Tensor, &'t Tensor),
    ratio: u32,
    extents: (usize, usize, usize),
    expected: usize,
}

impl Activation1dCall<'_> {
    const OWNER: &'static str = "activation1d";
}

impl Fused for Activation1dCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.x.device()
    }

    fn cpu(self) -> Result<Tensor> {
        let Self {
            x,
            alpha,
            beta,
            filters: (filter_up, filter_down),
            ratio,
            extents: (batch, channels, length),
            ..
        } = self;
        let step = ratio as usize;
        let taps = filter_up.elem_count() as u64;

        // Every channel reads the same filter, so the depthwise convolutions are one
        // single-channel convolution over the channels as rows.
        let signal = x
            .to_dtype(DType::F32)?
            .reshape((batch * channels, 1, length))?;
        let (up, down) = (
            filter_up.to_dtype(DType::F32)?,
            filter_down.to_dtype(DType::F32)?,
        );

        let pad = upsample_pad(taps, u64::from(ratio)) as usize;
        let upsampled = signal
            .pad_with_same(2, pad, pad)?
            .conv_transpose1d(&up, 0, 0, step, 1, 1)?
            .broadcast_mul(&Tensor::new(ratio as f32, &Device::Cpu)?)?
            .narrow(2, crop(taps, u64::from(ratio)) as usize, length * step)?
            .reshape((batch, channels, length * step))?;

        let per_channel = |parameter: &Tensor| -> Result<Tensor> {
            Ok(parameter
                .to_dtype(DType::F32)?
                .exp()?
                .reshape((1, channels, 1))?)
        };
        let periodic = upsampled
            .broadcast_mul(&per_channel(alpha)?)?
            .sin()?
            .sqr()?
            .broadcast_div(&(per_channel(beta)? + f64::from(BETA_FLOOR))?)?;
        let activated = (upsampled + periodic)?;

        let (left, right) = lowpass_pads(taps);
        let filtered = activated
            .reshape((batch * channels, 1, length * step))?
            .pad_with_same(2, left as usize, right as usize)?
            .conv1d(&down, 0, step, 1, 1)?;
        Ok(filtered.reshape(x.shape())?.to_dtype(x.dtype())?)
    }

    fn launch(self) -> Result<Tensor> {
        let Self {
            x,
            alpha,
            beta,
            filters: (filter_up, filter_down),
            ratio,
            extents: (batch, channels, length),
            expected,
        } = self;

        // A batch is the same channel set read again: one call per batch row.
        let signal = x.contiguous()?.reshape((batch, channels, length))?;
        let out = ops::empty((batch, channels, expected), x.dtype())?;

        for row in 0..batch {
            ops::call::<Activation1d>(Args {
                values: ops::operand(&signal.get(row)?)?,
                alpha: ops::operand(alpha)?,
                beta: ops::operand(beta)?,
                filter_up: ops::operand(filter_up)?,
                filter_down: ops::operand(filter_down)?,
                out: ops::operand(&out.get(row)?)?,
                ratio,
            })?;
        }
        Ok(out.reshape(x.shape())?)
    }
}
