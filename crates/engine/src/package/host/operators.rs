//! The base's kernels of the layer library's tensor and diffusion operators
//! (`uniserve::ops::tensor`, `uniserve::ops::functional`): each is the tensor library's method or
//! the `nn::functional` operation today's models launch, so a forward in a package's module
//! launches what the same forward written natively launches.

use nn::functional::{self as f, Activation};
use nn::modules::{Precision, RotaryConfig, Spectrum};
use registry::{Access, Argument, Handles, ObjectEntry};
use tensor::{DType, Device, Shape, Tensor};
use uniserve::ops::activation;

use super::{Projection, Slot, TensorHost, adopt_slot, dtype};

/// The element type of a boundary code passed as an integer argument.
fn element(code: u64) -> Result<DType, String> {
    dtype(u32::try_from(code).map_err(|_| format!("no element type has the code {code}"))?)
}

/// The activation an [`activation`] constant names.
fn activation_of(code: u64) -> Result<Activation, String> {
    match code as usize {
        activation::SILU => Ok(Activation::Silu),
        activation::GELU => Ok(Activation::Gelu),
        activation::GELU_TANH => Ok(Activation::GeluTanh),
        activation::SIGMOID => Ok(Activation::Sigmoid),
        other => Err(format!("no activation has the code {other}")),
    }
}

/// The spatial padding a text argument writes, `"top,bottom,left,right"`.
fn pads(key: &str, text: &str) -> Result<[usize; 4], String> {
    <[usize; 4]>::try_from(extents(key, text)?).map_err(|_| format!("{key}: padding {text}"))
}

/// The padding mode a [`uniserve::ops::padding`] constant names.
fn padding_of(code: u64) -> Result<f::Padding, String> {
    match code as usize {
        uniserve::ops::padding::REFLECT => Ok(f::Padding::Reflect),
        uniserve::ops::padding::REPLICATE => Ok(f::Padding::Replicate),
        other => Err(format!("no padding mode has the code {other}")),
    }
}

/// The product precision a [`uniserve::ops::precision`] constant names.
fn product_precision(code: u64) -> Result<f::ProductPrecision, String> {
    match code as usize {
        uniserve::ops::precision::EXACT => Ok(f::ProductPrecision::Exact),
        uniserve::ops::precision::TF32 => Ok(f::ProductPrecision::Tf32),
        other => Err(format!("no product precision has the code {other}")),
    }
}

/// The extents a text argument writes, `"4,5,2048"`.
fn extents(key: &str, text: &str) -> Result<Vec<usize>, String> {
    text.split(',')
        .map(|extent| {
            extent
                .parse::<usize>()
                .map_err(|_| format!("{key}: extents {text}"))
        })
        .collect()
}

/// The ranges a text argument writes, `"0..256,192..448"`.
fn ranges(key: &str, text: &str) -> Result<Vec<std::ops::Range<usize>>, String> {
    text.split(',')
        .map(|range| {
            let (start, end) = range
                .split_once("..")
                .ok_or_else(|| format!("{key}: ranges {text}"))?;
            let bound = |value: &str| {
                value
                    .parse::<usize>()
                    .map_err(|_| format!("{key}: ranges {text}"))
            };
            Ok(bound(start)?..bound(end)?)
        })
        .collect()
}

/// A host tensor of `shape` and `dtype` holding the little-endian elements `bytes`.
pub(super) fn host_tensor(shape: &[usize], dtype: DType, bytes: &[u8]) -> Result<Tensor, String> {
    let shape = Shape::from(shape.to_vec());
    let elements = shape.elem_count();
    let width = dtype
        .size_in_bytes()
        .ok_or_else(|| format!("{dtype:?} has no whole bytes an element"))?;
    if bytes.len() != elements * width {
        return Err(format!(
            "{} bytes for {elements} elements of {dtype:?}",
            bytes.len()
        ));
    }
    let words = |width: usize| bytes.chunks_exact(width);

    let made = match dtype {
        DType::F32 => Tensor::from_vec(
            words(4)
                .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect::<Vec<_>>(),
            shape,
            &Device::Cpu,
        ),
        DType::U32 => Tensor::from_vec(
            words(4)
                .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect::<Vec<_>>(),
            shape,
            &Device::Cpu,
        ),
        DType::I32 => Tensor::from_vec(
            words(4)
                .map(|word| i32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect::<Vec<_>>(),
            shape,
            &Device::Cpu,
        ),
        DType::I64 => Tensor::from_vec(
            words(8)
                .map(|word| {
                    i64::from_le_bytes([
                        word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
                    ])
                })
                .collect::<Vec<_>>(),
            shape,
            &Device::Cpu,
        ),
        DType::BF16 => Tensor::from_vec(
            words(2)
                .map(|word| half::bf16::from_bits(u16::from_le_bytes([word[0], word[1]])))
                .collect::<Vec<_>>(),
            shape,
            &Device::Cpu,
        ),
        DType::U8 => Tensor::from_vec(bytes.to_vec(), shape, &Device::Cpu),
        other => return Err(format!("a host tensor of {other:?} values")),
    };
    made.map_err(|error| format!("a host tensor: {error}"))
}

impl TensorHost {
    /// Whether `operator` names a layer-library operator covered by [`Self::launch_layer`].
    pub(super) fn covers_layer(operator: &str) -> bool {
        matches!(
            operator,
            "cast"
                | "contiguous"
                | "transpose"
                | "permute"
                | "take"
                | "concat"
                | "slice_set"
                | "broadcast_add"
                | "broadcast_sub"
                | "broadcast_mul"
                | "broadcast_div"
                | "unary"
                | "binary"
                | "scalar"
                | "mean"
                | "view_as"
                | "where_cond"
                | "matmul"
                | "to_device"
                | "linear"
                | "silu"
                | "act_and_mul"
                | "modulated_rms_norm"
                | "modulated_rms_norm_residual"
                | "dense_attention_varlen"
                | "rope_frequencies"
                | "rotary_factors"
                | "sinusoidal"
                | "euler_step"
                | "scale_noise"
                | "add_noise"
                | "vsa_prepare_tiles"
                | "vsa_scores"
                | "vsa_select_tiles"
                | "sparse_attention"
                | "vsa_zero_padding"
                | "vsa_compress_pooled"
                | "vsa_add_gated_tiles"
                | "vsa_compose_gated_rows"
                | "broadcast_as"
                | "zeros"
                | "rms_norm_as"
                | "scaled_residual_rms_norm"
                | "scaled_residual_layer_norm"
                | "value_first_swiglu"
                | "qk_rms_rope"
                | "grid_positions"
                | "stitch_tiles"
                | "conv1d"
                | "conv_transpose1d"
                | "activation1d"
                | "blend"
                | "conv3d"
                | "causal_pad"
                | "frame_norm_pad"
                | "philox_normal_like"
                | "clamp"
                | "exp"
                | "affine"
                | "sum"
                | "scatter"
                | "index_add"
                | "dense_attention"
                | "snake"
                | "adaptive_avg_pool"
                | "layer_norm"
                | "gelu"
                | "gelu_tanh"
                | "apply_rotary_emb"
        )
    }

    /// The base's kernel at `key` of the layer library's operators, or `None` when `key` names
    /// none of them with arguments of these kinds.
    pub(super) fn launch_layer(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Option<Result<Vec<u32>, String>> {
        LayerOps {
            host: self,
            handles,
        }
        .run(key, arguments)
    }
}

/// Scopes [`TensorHost`] alongside the active [`Handles`] table for layer-library operator
/// dispatch.
struct LayerOps<'a> {
    host: &'a mut TensorHost,
    handles: &'a mut Handles<ObjectEntry>,
}

impl LayerOps<'_> {
    fn tensor(&self, handle: u32) -> Result<&Tensor, String> {
        self.host.tensor(self.handles, handle)
    }

    fn storage(&mut self, handle: u32) -> Result<Tensor, String> {
        self.host.storage(self.handles, handle)
    }

    fn bind(&mut self, handle: u32, tensor: Tensor) -> Result<(), String> {
        self.host.bind(self.handles, handle, tensor)
    }

    fn made(&mut self, tensor: Tensor) -> u32 {
        adopt_slot(self.handles, Slot::Bound(tensor), Access::Write)
    }

    fn made_read(&mut self, tensor: Tensor) -> u32 {
        adopt_slot(self.handles, Slot::Bound(tensor), Access::Read)
    }

    fn projection_of(&self, weight: u32) -> Option<&std::sync::Arc<nn::modules::Linear>> {
        self.host.projection_of(self.handles, weight)
    }

    fn projection_slot(&self, weight: u32) -> Option<&Projection> {
        self.host.projection_slot(self.handles, weight)
    }

    fn projection_cast(&mut self, projection: &Projection, dtype: DType) -> Result<u32, String> {
        self.host.projection_cast(self.handles, projection, dtype)
    }

    fn is_stored(&self, tensor: u32) -> bool {
        self.host.is_stored(self.handles, tensor)
    }

    fn brought(&mut self, handle: u32, pinned: Option<DType>) -> Result<Tensor, String> {
        self.host.brought(self.handles, handle, pinned)
    }

    fn read_name(&self, tensor: u32) -> Option<&String> {
        self.host.read_name(tensor)
    }

    fn opening(&self) -> bool {
        self.host.opening()
    }

    fn opened_as(&mut self, name: &str, dtype: DType) -> Result<Tensor, String> {
        self.host.opened_as(name, dtype)
    }

    fn opened_values(&mut self, values: &Tensor) -> Result<Tensor, String> {
        self.host.opened_values(values)
    }

    fn opened_table(&mut self, shape: &[usize], dtype: DType) -> Result<Tensor, String> {
        self.host.opened_table(shape, dtype)
    }

    fn opened_constant(&mut self, name: String, values: &[f32]) -> Result<Tensor, String> {
        self.host.opened_constant(name, values)
    }

    fn run(&mut self, key: &str, arguments: &[Argument]) -> Option<Result<Vec<u32>, String>> {
        use Argument::{Float, Integer, Output, Read, Text, Write};

        let operator = key.split('/').next().unwrap_or(key);
        let fail = |error: nn::Error| format!("{key}: {error}");
        let tensor_fail = |error: tensor::Error| format!("{key}: {error}");

        let result = match (operator, arguments) {
            ("cast", [Read(x), Integer(code), Output]) => (|| {
                let dtype = element(*code)?;

                // A projection the base loaded is read again in the type its rows take.
                if let Some(projection) = self.projection_slot(*x).cloned() {
                    return Ok(vec![self.projection_cast(&projection, dtype)?]);
                }

                // A checkpoint tensor `open` casts is read converted: the model's representation
                // of a weight is decided at load, as a module's pinned type is. A read `load` has
                // not brought is read in that type alone, the stored one never on the device.
                if self.is_stored(*x) {
                    let made = self.brought(*x, Some(dtype))?;
                    return Ok(vec![self.made_read(made)]);
                }
                if let Some(name) = self.read_name(*x).cloned() {
                    let extents = self.tensor(*x)?.dims().to_vec();
                    let made = self
                        .opened_as(&name, dtype)?
                        .reshape(Shape::from(extents))
                        .map_err(tensor_fail)?;
                    return Ok(vec![self.made_read(made)]);
                }

                let cast = self.tensor(*x)?.to_dtype(dtype).map_err(tensor_fail)?;
                Ok(vec![self.made(cast)])
            })(),

            ("contiguous", [Read(x), Output]) => (|| {
                let made = self.tensor(*x)?.contiguous().map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("transpose", [Read(x), Integer(first), Integer(second), Output]) => (|| {
                let made = self
                    .tensor(*x)?
                    .transpose(*first as usize, *second as usize)
                    .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("permute", [Read(x), Text(dims), Output]) => (|| {
                let dims = dims
                    .split(',')
                    .map(|axis| {
                        axis.parse::<usize>()
                            .map_err(|_| format!("{key}: axes {dims}"))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let made = self.tensor(*x)?.permute(dims).map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("take", [Read(x), Read(indices), Integer(axis), Output]) => (|| {
                let made = self
                    .tensor(*x)?
                    .index_select(self.tensor(*indices)?, *axis as usize)
                    .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("concat", [Integer(axis), inputs @ .., Output]) => (|| {
                let tensors = inputs
                    .iter()
                    .map(|input| match input {
                        Read(handle) => self.tensor(*handle).cloned(),
                        _ => Err(format!("{key}: an input that is not a tensor read")),
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let made = Tensor::cat(&tensors, *axis as usize).map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            // A declared temporary takes its storage at its first write.
            ("slice_set", [Write(into), Read(src), Integer(axis), Integer(offset)]) => (|| {
                self.storage(*into)?
                    .slice_set(self.tensor(*src)?, *axis as usize, *offset as usize)
                    .map_err(tensor_fail)?;
                Ok(Vec::new())
            })(
            ),

            (
                "broadcast_add" | "broadcast_sub" | "broadcast_mul" | "broadcast_div",
                [Read(lhs), Read(rhs), Output],
            ) => (|| {
                let (lhs, rhs) = (self.tensor(*lhs)?, self.tensor(*rhs)?);
                let made = match operator {
                    "broadcast_add" => lhs.broadcast_add(rhs),
                    "broadcast_sub" => lhs.broadcast_sub(rhs),
                    "broadcast_div" => lhs.broadcast_div(rhs),
                    _ => lhs.broadcast_mul(rhs),
                }
                .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("unary", [Read(x), Integer(function), Output]) => (|| {
                use uniserve::ops::unary::{ABS, SIGMOID, SIGN, SILU, SQRT};

                let x = self.tensor(*x)?;
                let made = match *function as usize {
                    SIGMOID => x.sigmoid(),
                    SILU => x.silu(),
                    ABS => x.abs(),
                    SQRT => x.sqrt(),
                    SIGN => x.sign(),
                    other => return Err(format!("{key}: no unary function has the code {other}")),
                }
                .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("binary", [Read(lhs), Read(rhs), Integer(function), Output]) => (|| {
                use uniserve::ops::binary::{
                    ADD, DIV, EQ, GE, LT, MAXIMUM, MINIMUM, MUL, REMAINDER, SUB, XOR,
                };

                let (lhs, rhs) = (self.tensor(*lhs)?, self.tensor(*rhs)?);
                let made = match *function as usize {
                    ADD => lhs.broadcast_add(rhs),
                    SUB => lhs.broadcast_sub(rhs),
                    MUL => lhs.broadcast_mul(rhs),
                    DIV => lhs.broadcast_div(rhs),
                    MAXIMUM => lhs.broadcast_maximum(rhs),
                    MINIMUM => lhs.broadcast_minimum(rhs),
                    REMAINDER => lhs.broadcast_remainder(rhs),
                    XOR => lhs.broadcast_bitwise_xor(rhs),
                    GE => lhs.broadcast_ge(rhs),
                    LT => lhs.broadcast_lt(rhs),
                    EQ => lhs.broadcast_eq(rhs),
                    other => {
                        return Err(format!("{key}: no binary function has the code {other}"));
                    }
                }
                .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("scalar", [Read(x), Integer(function), Float(value), Output]) => (|| {
                use uniserve::ops::binary::{EQ, GE, LT, MAXIMUM, MINIMUM};

                let (x, value) = (self.tensor(*x)?, f64::from(*value));
                let made = match *function as usize {
                    MAXIMUM => x.maximum(value),
                    MINIMUM => x.minimum(value),
                    GE => x.ge(value),
                    LT => x.lt(value),
                    EQ => x.eq(value),
                    other => {
                        return Err(format!(
                            "{key}: no function of a scalar has the code {other}"
                        ));
                    }
                }
                .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("mean", [Read(x), Integer(axis), Output]) => (|| {
                let made = self.tensor(*x)?.mean(*axis as usize).map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("view_as", [Read(x), Integer(code), Output]) => (|| {
                let made = self
                    .tensor(*x)?
                    .view(element(*code)?)
                    .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("where_cond", [Read(mask), Read(on_true), Read(on_false), Output]) => (|| {
                let (on_true, on_false) = (self.tensor(*on_true)?, self.tensor(*on_false)?);
                let made = self
                    .tensor(*mask)?
                    .broadcast_as(on_false.shape())
                    .and_then(|mask| mask.where_cond(on_true, on_false))
                    .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("matmul", [Read(lhs), Read(rhs), Output]) => (|| {
                let made = self
                    .tensor(*lhs)?
                    .matmul(self.tensor(*rhs)?)
                    .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("to_device", [Read(x), Read(like), Output]) => (|| {
                // Host values `open` moves are a constant of the model, published at load; a
                // forward's are an input copy of its step.
                if self.opening() {
                    let values = self.tensor(*x)?.clone();
                    let made = self.opened_values(&values)?;
                    return Ok(vec![self.made_read(made)]);
                }

                let device = self.tensor(*like)?.device().clone();
                let made = self.tensor(*x)?.to_device(&device).map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("linear", [Read(x), Read(weight), Read(bias), Output]) => (|| {
                // A projection the base loaded adds the bias its module states inside its
                // product, as its representation rounds it.
                if let Some(projection) = self.projection_of(*weight) {
                    let made = projection.forward(self.tensor(*x)?).map_err(fail)?;
                    return Ok(vec![self.made(made)]);
                }
                let made = f::linear(
                    self.tensor(*x)?,
                    self.tensor(*weight)?,
                    Some(self.tensor(*bias)?),
                    f::WeightOrder::NxK,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("silu", [Read(x), Output]) => (|| {
                let made = f::silu(self.tensor(*x)?).map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "act_and_mul",
                [
                    Read(gate),
                    Read(value),
                    Integer(activation),
                    Integer(stepwise),
                    Output,
                ],
            ) => (|| {
                let made = f::act_and_mul(
                    self.tensor(*gate)?,
                    self.tensor(*value)?,
                    activation_of(*activation)?,
                    *stepwise != 0,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "modulated_rms_norm",
                [
                    Read(x),
                    Read(weight),
                    Read(shift),
                    Read(scale),
                    Read(rows),
                    Float(eps),
                    Output,
                ],
            ) => (|| {
                let x = self.tensor(*x)?;
                let made = f::modulated_rms_norm(
                    x,
                    self.tensor(*weight)?,
                    self.tensor(*shift)?,
                    self.tensor(*scale)?,
                    self.tensor(*rows)?,
                    *eps,
                    x.dtype(),
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "modulated_rms_norm_residual",
                [
                    Read(update),
                    Read(hidden),
                    Read(gate),
                    Read(weight),
                    Read(shift),
                    Read(scale),
                    Read(rows),
                    Float(eps),
                    Output,
                    Output,
                ],
            ) => (|| {
                let hidden = self.tensor(*hidden)?;
                let (normalized, residual) = f::modulated_rms_norm_(
                    self.tensor(*update)?.clone(),
                    hidden,
                    self.tensor(*gate)?,
                    self.tensor(*weight)?,
                    self.tensor(*shift)?,
                    self.tensor(*scale)?,
                    self.tensor(*rows)?,
                    *eps,
                    hidden.dtype(),
                )
                .map_err(fail)?;
                Ok(vec![self.made(normalized), self.made(residual)])
            })(),

            (
                "dense_attention_varlen",
                [
                    Read(query),
                    Read(key),
                    Read(value),
                    Read(queries),
                    Read(keys),
                    Integer(max_kv_len),
                    Integer(max_seqlen_q),
                    Float(scale),
                    Integer(causal),
                    Output,
                ],
            ) => (|| {
                let made = f::dense_attention_varlen(
                    self.tensor(*query)?,
                    self.tensor(*key)?,
                    self.tensor(*value)?,
                    self.tensor(*queries)?,
                    self.tensor(*keys)?,
                    (*max_seqlen_q > 0).then_some(*max_seqlen_q as u32),
                    *max_kv_len as u32,
                    *scale,
                    *causal != 0,
                    None,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("rope_frequencies", [Float(theta), Integer(dim), Integer(axes), Output]) => (|| {
                let config = RotaryConfig {
                    theta: *theta,
                    dim: *dim as u32,
                    spectrum: match *axes {
                        1 => Spectrum::Default,
                        axes => Spectrum::Repeated { axes: axes as u32 },
                    },
                    precision: Precision::F32,
                };
                let frequencies = config.inverse_frequencies().map_err(fail)?;
                let name = format!("rope_frequencies/{theta}/{dim}/{axes}");
                let made = self.opened_constant(name, &frequencies)?;
                Ok(vec![self.made_read(made)])
            })(
            ),

            (
                "rotary_factors",
                [
                    Read(positions),
                    Read(inv_freq),
                    Text(sections),
                    Integer(interleaved),
                    Output,
                    Output,
                ],
            ) => (|| {
                let sections: Vec<u32> = extents(key, sections)?
                    .into_iter()
                    .map(|width| width as u32)
                    .collect();
                let (cos, sin) = f::rotary_factors(
                    self.tensor(*positions)?,
                    self.tensor(*inv_freq)?,
                    &sections,
                    *interleaved != 0,
                )
                .map_err(fail)?;
                Ok(vec![self.made(cos), self.made(sin)])
            })(),

            ("sinusoidal", [Read(times), Integer(dim), Output]) => (|| {
                let made =
                    nn::diffusion::sinusoidal(self.tensor(*times)?, *dim as u32).map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "euler_step",
                [
                    Read(sample),
                    Read(velocity),
                    Float(sigma),
                    Float(sigma_next),
                    Output,
                ],
            ) => (|| {
                let step = nn::Step {
                    index: 0,
                    count: 1,
                    sigma: *sigma,
                    sigma_next: *sigma_next,
                };
                let made =
                    nn::diffusion::euler_step(self.tensor(*sample)?, self.tensor(*velocity)?, step)
                        .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("scale_noise", [Read(sample), Float(sigma), Output]) => (|| {
                let made =
                    nn::diffusion::scale_noise(self.tensor(*sample)?, *sigma).map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("add_noise", [Read(sample), Read(noise), Float(t), Output]) => (|| {
                let made =
                    nn::diffusion::add_noise(self.tensor(*sample)?, self.tensor(*noise)?, *t)
                        .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "vsa_prepare_tiles",
                [
                    Write(query),
                    Write(key),
                    Write(value),
                    Read(query_gain),
                    Read(key_gain),
                    Read(cos),
                    Read(sin),
                    Read(sizes),
                    Integer(tile_rows),
                    Integer(rotated),
                    Float(eps),
                    Output,
                ],
            ) => (|| {
                let rows = [
                    self.tensor(*query)?.clone(),
                    self.tensor(*key)?.clone(),
                    self.tensor(*value)?.clone(),
                ];
                let ([prepared_query, prepared_key, prepared_value], pooled) =
                    f::vsa_prepare_tiles_(
                        rows,
                        Some((self.tensor(*query_gain)?, self.tensor(*key_gain)?)),
                        Some((self.tensor(*cos)?, self.tensor(*sin)?)),
                        self.tensor(*sizes)?,
                        *tile_rows as u32,
                        *rotated as u32,
                        *eps,
                    )
                    .map_err(fail)?;
                self.bind(*query, prepared_query)?;
                self.bind(*key, prepared_key)?;
                self.bind(*value, prepared_value)?;
                Ok(vec![self.made(pooled)])
            })(),

            ("vsa_scores", [Read(query), Read(key), Output]) => (|| {
                let made = f::vsa_scores(self.tensor(*query)?, self.tensor(*key)?).map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "vsa_select_tiles",
                [
                    Read(scores),
                    Read(sizes),
                    Read(segments),
                    Read(keep),
                    Integer(offset),
                    Output,
                    Output,
                ],
            ) => (|| {
                let (indices, counts) = f::vsa_select_tiles(
                    self.tensor(*scores)?,
                    self.tensor(*sizes)?,
                    self.tensor(*segments)?,
                    self.tensor(*keep)?,
                    *offset as usize,
                )
                .map_err(fail)?;
                Ok(vec![self.made(indices), self.made(counts)])
            })(),

            (
                "sparse_attention",
                [
                    Read(query),
                    Read(key),
                    Read(value),
                    Read(indices),
                    Read(counts),
                    Read(sizes),
                    Integer(tile_rows),
                    Integer(max_keys),
                    Integer(code),
                    Output,
                ],
            ) => (|| {
                let made = f::sparse_attention(
                    (
                        self.tensor(*query)?,
                        self.tensor(*key)?,
                        self.tensor(*value)?,
                    ),
                    (self.tensor(*indices)?, self.tensor(*counts)?),
                    self.tensor(*sizes)?,
                    *tile_rows as u32,
                    *max_keys as u32,
                    element(*code)?,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("vsa_zero_padding", [Write(values), Read(sizes), Integer(tile_rows)]) => (|| {
                let zeroed = f::vsa_zero_padding_(
                    self.tensor(*values)?.clone(),
                    self.tensor(*sizes)?,
                    *tile_rows as u32,
                )
                .map_err(fail)?;
                self.bind(*values, zeroed)?;
                Ok(Vec::new())
            })(
            ),

            (
                "vsa_compress_pooled",
                [
                    Read(scores),
                    Read(values),
                    Read(sizes),
                    Integer(max_tiles),
                    Integer(code),
                    Output,
                ],
            ) => (|| {
                let made = f::vsa_compress_pooled(
                    self.tensor(*scores)?,
                    self.tensor(*values)?,
                    self.tensor(*sizes)?,
                    *max_tiles as u32,
                    element(*code)?,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "vsa_add_gated_tiles",
                [
                    Write(fine),
                    Read(compressed),
                    Read(gate),
                    Integer(tile_rows),
                ],
            ) => (|| {
                let folded = f::vsa_add_gated_tiles_(
                    self.tensor(*fine)?.clone(),
                    self.tensor(*compressed)?,
                    self.tensor(*gate)?,
                    *tile_rows as u32,
                )
                .map_err(fail)?;
                self.bind(*fine, folded)?;
                Ok(Vec::new())
            })(),

            (
                "vsa_compose_gated_rows",
                [
                    Read(fine),
                    Read(compressed),
                    Read(gate),
                    Integer(tile_rows),
                    Integer(first),
                    Integer(count),
                    Integer(members),
                    Output,
                ],
            ) => (|| {
                // Every member's rows land in its own block, in member order.
                let slots: Vec<u32> = (0..*members as u32).collect();
                let (first, count) = (*first as usize, *count as usize);
                let made = f::vsa_compose_gated_rows(
                    self.tensor(*fine)?,
                    self.tensor(*compressed)?,
                    self.tensor(*gate)?,
                    *tile_rows as u32,
                    first..first + count,
                    &slots,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("broadcast_as", [Read(x), Text(shape), Output]) => (|| {
                let shape = extents(key, shape)?;
                let made = self
                    .tensor(*x)?
                    .broadcast_as(Shape::from(shape))
                    .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("zeros", [Read(like), Text(shape), Integer(code), Output]) => (|| {
                let shape = extents(key, shape)?;

                // A table `open` makes is the model's, written in place after the load.
                if self.opening() {
                    let made = self.opened_table(&shape, element(*code)?)?;
                    return Ok(vec![self.made(made)]);
                }

                let device = self.tensor(*like)?.device().clone();
                let made = Tensor::zeros(Shape::from(shape), element(*code)?, &device)
                    .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("rms_norm_as", [Read(x), Read(weight), Float(eps), Integer(code), Output]) => (|| {
                let made = f::rms_norm(
                    self.tensor(*x)?,
                    self.tensor(*weight)?,
                    *eps,
                    false,
                    element(*code)?,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(
            ),

            (
                "scaled_residual_rms_norm",
                [
                    Read(hidden),
                    Read(update),
                    Read(scale),
                    Read(weight),
                    Float(eps),
                    Output,
                    Output,
                ],
            ) => (|| {
                let (normalized, residual) = f::scaled_residual_rms_norm_(
                    self.tensor(*hidden)?.clone(),
                    self.tensor(*update)?,
                    None,
                    self.tensor(*scale)?,
                    self.tensor(*weight)?,
                    *eps,
                )
                .map_err(fail)?;
                Ok(vec![self.made(normalized), self.made(residual)])
            })(),

            (
                "scaled_residual_layer_norm",
                [
                    Read(hidden),
                    Read(update),
                    Read(scale),
                    Read(weight),
                    Read(bias),
                    Float(eps),
                    Output,
                ],
            ) => (|| {
                let made = f::scaled_residual_layer_norm(
                    self.tensor(*hidden)?,
                    self.tensor(*update)?,
                    None,
                    self.tensor(*scale)?,
                    self.tensor(*weight)?,
                    self.tensor(*bias)?,
                    *eps,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("value_first_swiglu", [Read(packed), Output]) => (|| {
                let made = f::value_first_swiglu(self.tensor(*packed)?, None).map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("qk_rms_rope", [Write(query), Write(key), Read(cos), Read(sin), Float(eps)]) => {
                (|| {
                    let (turned_query, turned_key) = f::qk_norm_rope(
                        self.tensor(*query)?,
                        self.tensor(*key)?,
                        None,
                        self.tensor(*cos)?,
                        self.tensor(*sin)?,
                        *eps,
                        false,
                    )
                    .map_err(fail)?;
                    self.bind(*query, turned_query)?;
                    self.bind(*key, turned_key)?;
                    Ok(Vec::new())
                })()
            }

            (
                "grid_positions",
                [
                    Integer(frames),
                    Integer(height),
                    Integer(width),
                    Float(scale),
                    Output,
                ],
            ) => (|| {
                let made =
                    f::grid_positions(&[*frames as u32, *height as u32, *width as u32], *scale)
                        .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("stitch_tiles", [Read(rasters), Text(rows), Text(columns), Output]) => (|| {
                let (rows, columns) = (ranges(key, rows)?, ranges(key, columns)?);
                let rasters = self.tensor(*rasters)?;
                let blocks = (0..rows.len() * columns.len())
                    .map(|index| rasters.get(index))
                    .collect::<tensor::Result<Vec<Tensor>>>()
                    .map_err(tensor_fail)?;
                let made = nn::vae::stitch_tiles(&blocks, &rows, &columns).map_err(fail)?;
                Ok(vec![self.made(made)])
            })(
            ),

            (
                "conv1d" | "conv_transpose1d",
                [
                    Read(x),
                    Read(weight),
                    bias_arg @ (Read(_) | Integer(0)),
                    Integer(stride),
                    Integer(padding),
                    Integer(dilation),
                    Integer(groups),
                    Output,
                ],
            ) => (|| {
                let bias = match bias_arg {
                    Integer(0) | Read(0) => None,
                    Read(bias) => Some(self.tensor(*bias)?),
                    _ => None,
                };
                let convolve = match operator {
                    "conv1d" => f::conv1d,
                    _ => f::conv_transpose1d,
                };
                let made = convolve(
                    self.tensor(*x)?,
                    self.tensor(*weight)?,
                    bias,
                    *stride as u32,
                    *padding as u32,
                    *dilation as u32,
                    *groups as u32,
                    f::ProductPrecision::Exact,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "activation1d",
                [
                    Read(x),
                    Read(alpha),
                    Read(beta),
                    Read(filter_up),
                    Read(filter_down),
                    Integer(ratio),
                    Output,
                ],
            ) => (|| {
                let made = f::activation1d(
                    self.tensor(*x)?,
                    self.tensor(*alpha)?,
                    self.tensor(*beta)?,
                    self.tensor(*filter_up)?,
                    self.tensor(*filter_down)?,
                    *ratio as u32,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "blend",
                [
                    Read(previous),
                    Read(current),
                    Integer(extent),
                    Integer(axis),
                    Output,
                ],
            ) => (|| {
                let made = nn::vae::blend(
                    self.tensor(*previous)?,
                    self.tensor(*current)?,
                    *extent as usize,
                    *axis as usize,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "conv3d",
                [
                    Read(x),
                    Read(weight),
                    bias_arg @ (Read(_) | Integer(0)),
                    Text(config),
                    Integer(groups),
                    Integer(precision),
                    Output,
                ],
            ) => (|| {
                let axes = config
                    .split(';')
                    .map(|axes| {
                        let values = extents(key, axes)?;
                        <[usize; 3]>::try_from(values)
                            .map(|values| values.map(|value| value as u32))
                            .map_err(|_| format!("{key}: convolution config {config}"))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let &[stride, padding, dilation] = axes.as_slice() else {
                    return Err(format!("{key}: convolution config {config}"));
                };
                let bias = match bias_arg {
                    Integer(0) | Read(0) => None,
                    Read(bias) => Some(self.tensor(*bias)?),
                    _ => None,
                };
                let made = f::conv3d(
                    self.tensor(*x)?,
                    self.tensor(*weight)?,
                    bias,
                    stride,
                    padding,
                    dilation,
                    *groups as u32,
                    product_precision(*precision)?,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "causal_pad",
                [
                    Read(x),
                    Text(spatial),
                    Integer(front),
                    Integer(mode),
                    Output,
                ],
            ) => (|| {
                let made = f::causal_pad(
                    self.tensor(*x)?,
                    pads(key, spatial)?,
                    *front as usize,
                    padding_of(*mode)?,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "frame_norm_pad",
                [
                    Read(x),
                    Read(weight),
                    Read(bias),
                    Integer(groups),
                    Float(eps),
                    Text(spatial),
                    Integer(front),
                    Integer(mode),
                    Output,
                ],
            ) => (|| {
                let made = f::frame_norm_pad(
                    self.tensor(*x)?,
                    Some((self.tensor(*weight)?, self.tensor(*bias)?)),
                    *groups as u32,
                    *eps,
                    pads(key, spatial)?,
                    *front as usize,
                    padding_of(*mode)?,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "philox_normal_like",
                [
                    Read(like),
                    Integer(low),
                    Integer(high),
                    Integer(offset),
                    Output,
                ],
            ) => (|| {
                let seed = (*high << 32) | (*low & 0xffff_ffff);
                let made = f::philox_normal_like(self.tensor(*like)?, seed, 0, 0, *offset)
                    .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("clamp", [Read(x), Float(low), Float(high), Output]) => (|| {
                let made = self
                    .tensor(*x)?
                    .clamp(f64::from(*low), f64::from(*high))
                    .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("exp", [Read(x), Output]) => (|| {
                let made = self.tensor(*x)?.exp().map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("affine", [Read(x), Float(mul), Float(add), Output]) => (|| {
                let made = self
                    .tensor(*x)?
                    .affine(f64::from(*mul), f64::from(*add))
                    .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("sum", [Read(x), Integer(axis), Output]) => (|| {
                let made = self.tensor(*x)?.sum(*axis as usize).map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "scatter" | "index_add",
                [Read(x), Read(indices), Read(src), Integer(axis), Output],
            ) => (|| {
                let (x, indices, src) =
                    (self.tensor(*x)?, self.tensor(*indices)?, self.tensor(*src)?);
                let made = match operator {
                    "scatter" => x.scatter(indices, src, *axis as usize),
                    _ => x.index_add(indices, src, *axis as usize),
                }
                .map_err(tensor_fail)?;
                Ok(vec![self.made(made)])
            })(),

            (
                "dense_attention",
                [
                    Read(query),
                    Read(key),
                    Read(value),
                    Float(scale),
                    Integer(causal),
                    Output,
                ],
            ) => (|| {
                let made = f::dense_attention(
                    self.tensor(*query)?,
                    self.tensor(*key)?,
                    self.tensor(*value)?,
                    *scale,
                    *causal != 0,
                    None,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("snake", [Read(x), Read(alpha), Output]) => (|| {
                let made = f::snake(self.tensor(*x)?, self.tensor(*alpha)?).map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("adaptive_avg_pool", [Read(x), Integer(columns), Output]) => (|| {
                let made =
                    f::adaptive_avg_pool2d(self.tensor(*x)?, [1, *columns as u32]).map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("layer_norm", [Read(x), Read(weight), Read(bias), Float(eps), Output]) => (|| {
                let made = f::layer_norm(
                    self.tensor(*x)?,
                    self.tensor(*weight)?,
                    Some(self.tensor(*bias)?),
                    *eps,
                )
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(
            ),

            ("gelu" | "gelu_tanh", [Read(x), Output]) => (|| {
                let x = self.tensor(*x)?;
                let made = match operator {
                    "gelu" => f::gelu(x),
                    _ => f::gelu_tanh(x),
                }
                .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            ("apply_rotary_emb", [Read(x), Read(cos), Read(sin), Output]) => (|| {
                let made = f::rotary(self.tensor(*x)?, self.tensor(*cos)?, self.tensor(*sin)?)
                    .map_err(fail)?;
                Ok(vec![self.made(made)])
            })(),

            _ => return None,
        };
        Some(result)
    }
}
