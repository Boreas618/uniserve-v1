//! The gated delta layer's prompt steps with the rule in chunks (`chunked_gated_delta.py`): a
//! kernel registered at `gated_delta_conv/prefill`, so a step that computes several tokens of a
//! request launches it and a decode step keeps the kernel it had. It convolves the projections and
//! applies the gated output norm through the operators' own calls ([`CausalConv1d`],
//! [`GatedRmsNorm`]) and solves the rule between them with its own program.
//!
//! The program traverses a request's new tokens in chunks of `chunk` tokens aligned to absolute
//! positions and solves each chunk at once in its WY representation, the inverse of its unit
//! lower-triangular matrix by forward substitution, one row from the rows before it. The chunk is
//! the package's parameter, which the deployment states in its `register` call; the context's
//! checkpoints fall at chunk ends, so it divides the context's block of positions.

use hlse::compute::{self, Arg, Constant, Grid, Source, Value};
use hlse::context;
use hlse::kernel::{Kernel, call};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};
use layers::ops::{
    CausalConv1d, CausalConv1dArgs, GatedDelta, GatedDeltaArgs, GatedDeltaRuleArgs, GatedRmsNorm,
    GatedRmsNormArgs, MATRICES, TensorExt, axes,
};

/// The kernel's source: the Triton function `_chunked_gated_delta_kernel` of the module
/// `chunked_gated_delta`.
const SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "chunked_gated_delta.py",
        "chunked_gated_delta.py"
    )],
    module: "chunked_gated_delta",
    kernel: "_chunked_gated_delta_kernel",
};

/// The value columns one program owns of a head's state.
const BLOCK: usize = 64;

/// The gated delta layer of prompt steps, a request's tokens solved `chunk` at a time.
pub struct ChunkedGatedDelta {
    /// Tokens one chunk solves at once: a power of two of at least sixteen, a tensor-core
    /// product's least extent.
    pub chunk: usize,
}

/// Registers [`ChunkedGatedDelta`] for the prompt steps of `gated_delta_conv`, in chunks of
/// `chunk` tokens.
///
/// # Panics
///
/// A chunk that is not a power of two of at least sixteen.
pub fn register(chunk: usize) {
    assert!(
        chunk.is_power_of_two() && chunk >= 16,
        "the gated delta rule is solved in chunks of a power of two of at least sixteen tokens, \
         not {chunk}"
    );
    register::kernel::<GatedDelta>("prefill", ChunkedGatedDelta { chunk });
}

/// Triton's name of a pointer to elements of `dtype`, aligned: every operand is a contiguous
/// tensor the base allocated or a weight.
fn pointer(dtype: DType) -> Result<Value> {
    let name = match dtype {
        DType::Bf16 => "*bf16",
        DType::F16 => "*fp16",
        DType::F32 => "*fp32",
        other => {
            return Err(Error::new(format!(
                "gated_delta_rule computes no {} rows",
                other.name()
            )));
        }
    };
    Ok(Value::Type {
        name,
        aligned: true,
    })
}

/// The launch type of an integer argument, as the base passes every integer: an `i64`.
const INTEGER: Value = Value::Type {
    name: "i64",
    aligned: false,
};

impl Kernel<GatedDelta> for ChunkedGatedDelta {
    fn launch(&self, a: GatedDeltaArgs<'_>) -> Result<()> {
        let dtype = a.qkv.dtype();
        let [tokens, channels] = a.qkv.shape()[..] else {
            return Err(Error::new(format!(
                "gated_delta_conv over projections of {:?}: [tokens, channels] expected",
                a.qkv.shape()
            )));
        };
        let key_width = a.key_heads * a.key_dim;
        if a.key_dim == 0
            || a.value_dim == 0
            || channels != 2 * key_width + a.value_heads * a.value_dim
        {
            return Err(Error::new(format!(
                "projections of {channels} channels for {} key heads of {} and {} value heads of \
                 {}",
                a.key_heads, a.key_dim, a.value_heads, a.value_dim
            )));
        }

        // The convolved projections: each token's query, key and value heads, one row.
        let mut mixed = Tensor::temporary(&[tokens, channels], dtype);
        call::<CausalConv1d>(CausalConv1dArgs {
            x: a.qkv,
            weight: a.conv_weight,
            silu: true,
            dilation: 1,
            past: a.past,
            present: &mut *a.present,
            layer: a.layer,
            out: &mut mixed,
        })?;
        let heads = |first: usize, count: usize, dim: usize| -> Result<Tensor> {
            mixed
                .reshape(&[tokens, channels / dim, dim])?
                .narrow(1, first / dim, count)
        };
        let query = heads(0, a.key_heads, a.key_dim)?;
        let key = heads(key_width, a.key_heads, a.key_dim)?;
        let value = heads(2 * key_width, a.value_heads, a.value_dim)?;

        let mut core = Tensor::temporary(&[tokens, a.value_heads, a.value_dim], dtype);
        self.rule(GatedDeltaRuleArgs {
            query: &query,
            key: &key,
            value: &value,
            a: a.a,
            b: a.b,
            a_log: a.a_log,
            dt_bias: a.dt_bias,
            axes: a.axes,
            past: a.past,
            present: a.present,
            layer: a.layer,
            out: &mut core,
        })?;

        call::<GatedRmsNorm>(GatedRmsNormArgs {
            x: &core,
            gate: a.gate,
            weight: a.norm_weight,
            eps: a.eps,
            sigmoid: a.sigmoid_gate,
            out: a.out,
        })
    }
}

impl ChunkedGatedDelta {
    /// The rule over the convolved heads by the package's program, reading and writing the
    /// layer's state through the field the base lends.
    fn rule(&self, arguments: GatedDeltaRuleArgs<'_>) -> Result<()> {
        let GatedDeltaRuleArgs {
            query,
            key,
            value,
            a,
            b,
            a_log,
            dt_bias,
            axes,
            present,
            layer,
            out,
            ..
        } = arguments;

        let (&[_, key_heads, key_dim], &[_, value_heads, value_dim]) =
            (query.shape().as_slice(), value.shape().as_slice())
        else {
            return Err(Error::new(format!(
                "gated_delta_rule over queries of {:?} and values of {:?}: [tokens, heads, dim] \
                 expected",
                query.shape(),
                value.shape()
            )));
        };
        let block = value_dim.min(BLOCK);
        if key_heads == 0
            || !value_heads.is_multiple_of(key_heads)
            || !value_dim.is_multiple_of(block)
        {
            return Err(Error::new(format!(
                "{value_heads} value heads of {value_dim} over {key_heads} key heads of {key_dim}"
            )));
        }

        // The program reads each tensor's rows one after another: the heads of a token are the
        // convolved row's views, made contiguous, one token `heads · dim` apart.
        let (query, key, value) = (query.contiguous()?, key.contiguous()?, value.contiguous()?);
        let (a, b) = (a.contiguous()?, b.contiguous()?);
        if query.shape() != key.shape() {
            return Err(Error::new(format!(
                "queries of {:?} and keys of {:?}",
                query.shape(),
                key.shape()
            )));
        }

        // The field's view of the arena, which the program addresses by the pages' byte offsets.
        let field = context::field(present, layer, MATRICES)?;
        let requests = field.pages.len();

        let dtype = query.dtype();
        let element = pointer(dtype)?;
        // The span and checkpoint columns are u32, the page columns u64 byte offsets that the
        // program reads as `int64` (`context::Field`).
        let column = Value::Type {
            name: "*i32",
            aligned: false,
        };
        let pages = Value::Type {
            name: "*i64",
            aligned: false,
        };
        let constants: [Constant; 26] = [
            ("query_ptr", element.clone()),
            ("key_ptr", element.clone()),
            ("value_ptr", element.clone()),
            ("a_ptr", pointer(a.dtype())?),
            ("b_ptr", pointer(b.dtype())?),
            ("a_log_ptr", pointer(a_log.dtype())?),
            ("dt_bias_ptr", pointer(dt_bias.dtype())?),
            ("offsets_ptr", column.clone()),
            ("lengths_ptr", column.clone()),
            ("pages_ptr", pages.clone()),
            ("checkpoints_ptr", column),
            ("checkpoint_pages_ptr", pages),
            ("state_ptr", pointer(field.arena.dtype())?),
            ("out_ptr", element),
            ("row_stride", INTEGER),
            ("value_stride", INTEGER),
            ("gate_stride", INTEGER),
            (
                "scale",
                Value::Type {
                    name: "fp32",
                    aligned: false,
                },
            ),
            ("KEY_HEADS", Value::from(key_heads)),
            ("VALUE_HEADS", Value::from(value_heads)),
            ("KEY_DIM", Value::from(key_dim)),
            ("VALUE_DIM", Value::from(value_dim)),
            ("BLOCK", Value::from(block)),
            ("CHUNK", Value::from(self.chunk)),
            ("VALUE_ROWS", Value::Bool(axes == axes::VALUE_KEY)),
            ("num_warps", Value::Integer(8)),
        ];
        let module = compute::module(SOURCE, &constants)?;

        let mut arena: Tensor = field.arena;
        compute::launch(
            &module,
            Grid {
                blocks: [value_dim / block, value_heads, requests],
            },
            &mut [
                Arg::Read(&query),
                Arg::Read(&key),
                Arg::Read(&value),
                Arg::Read(&a),
                Arg::Read(&b),
                Arg::Read(a_log),
                Arg::Read(dt_bias),
                Arg::Read(&field.offsets),
                Arg::Read(&field.lengths),
                Arg::Read(&field.pages),
                Arg::Read(&field.checkpoints),
                Arg::Read(&field.checkpoint_pages),
                Arg::Write(&mut arena),
                Arg::Write(out),
                Arg::from(key_heads * key_dim),
                Arg::from(value_heads * value_dim),
                Arg::from(value_heads),
                Arg::from((key_dim as f32).sqrt().recip()),
            ],
        )
    }
}
