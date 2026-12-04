//! Recurrent token mixers: the short causal convolution and the gated delta rule.
//!
//! A recurrent layer keeps its state in a field of the layer's overwritten context. The base lends
//! that field for the step through [`context::field`], by the name the model declared it under:
//! the field's view of the device arena, each request's page and checkpoint page, and in a
//! verification the page after each token. These kernels compute on the lent tensors with the
//! modules they compile here, so the base knows neither operator, and a change of either kernel
//! is a change of this package.
//!
//! A request's state is the page at byte offset `pages[r]` of the arena, starting at element
//! `pages[r] / element_size` of the field's 1-D view of it ([`Field`]). Its new tokens are
//! `offsets[r] .. offsets[r + 1]` of the step; one that starts at position zero begins from a
//! zero state, any other from its page's. The programs read every page column as `int64`, a
//! negative offset ([`context::NO_PAGE`]) naming no page.

use hlse::compute::{self, Arg, File, Grid, Source, Value};
use hlse::context::{self, Field};
use hlse::kernel::{Kernel, call};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};
use layers::ops::{
    CausalConv1d, CausalConv1dArgs, GatedDelta, GatedDeltaArgs, GatedDeltaRule, GatedDeltaRuleArgs,
    GatedRmsNorm, GatedRmsNormArgs, MATRICES, WINDOW, axes::VALUE_KEY,
};

use crate::triton::{F32_ARG, I32_ARG, I32_PTR_UNALIGNED, I64_PTR_UNALIGNED, ptr, ptr_unaligned};

/// The most value columns one Triton recurrence program owns of a head's state.
const RULE_BLOCK: usize = 64;

/// The value columns one CTA of the chunked rule owns of a head's state.
const CHUNK_BLOCK: usize = 32;

/// The value columns one CTA of the chunked rule's segment scan owns.
const SCAN_COLUMNS: usize = 16;

/// FlashInfer's SM100 context-parallel split (`should_use_cp_host`, `choose_cp_chunk_len_host`,
/// `gdn_kernels/delta_rule_dsl/varlen_helper.py`): a step splits when its requests times value
/// heads, times this, is below the SM count.
const SPLIT_WORK: usize = 4;

/// The granularity of a split's segment length when one wave of segments bounds it.
const SPLIT_GRANULE: usize = 512;

/// The tokens one chunk of the chunked rule solves at once: a segment is whole chunks.
const SPLIT_CHUNK: usize = 64;

/// The most channels one Triton convolution program covers.
const CONV_BLOCK: usize = 256;

/// The tokens one Triton convolution program traverses at a time.
const CONV_TOKENS: usize = 16;

/// The most CTAs one thread-block cluster of the fused convolution and rule holds: the portable
/// cluster size, which every architecture with clusters schedules without opting in.
const MAX_CLUSTER: usize = 8;

const RULE_FILES: &[File] = &[hlse::kernel_file!(
    "gated_delta_rule.py",
    "recurrent/gated_delta_rule.py"
)];

const fn rule_program(kernel: &'static str) -> Source {
    Source::Triton {
        files: RULE_FILES,
        module: "gated_delta_rule",
        kernel,
    }
}

/// The recurrent rule on sm_100a: one CTA a tile of value columns of one head of one request.
const RULE_CUDA: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "recurrent/gdn_cuda_build.py"),
        hlse::kernel_file!("gdn_cuda.cu", "recurrent/gdn_cuda.cu"),
    ],
    module: "build",
};

/// The rule of a packed step on sm_100a: the chunked form with each head's state held on chip
/// across its chunks, the gated output norm optionally fused.
const CHUNK_CUDA: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "recurrent/gdn_chunk_build.py"),
        hlse::kernel_file!("gdn_chunk.cu", "recurrent/gdn_chunk.cu"),
    ],
    module: "build",
};

const CONV_PROGRAM: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "causal_conv1d.py",
        "recurrent/causal_conv1d.py"
    )],
    module: "causal_conv1d",
    kernel: "_causal_conv1d_kernel",
};

/// The convolution on sm_100a: a register ring over the history, and a token-parallel prefill.
const CONV_CUDA: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "recurrent/causal_conv1d_build.py"),
        hlse::kernel_file!("causal_conv1d_cuda.cu", "recurrent/causal_conv1d_cuda.cu"),
    ],
    module: "build",
};

/// The name the CUDA build modules take an element type by.
fn cuda_element(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::F32 => Some("fp32"),
        DType::Bf16 => Some("bf16"),
        DType::F16 => Some("fp16"),
        _ => None,
    }
}

/// The requests of a lent field, its columns checked against each other: the u32 span and
/// checkpoint columns and the I64 page columns, one entry a request and the offsets one more.
fn requests(operator: &str, field: &Field) -> Result<usize> {
    let count = field.lengths.len();
    for (name, column, length, dtype) in [
        ("offsets", &field.offsets, count + 1, DType::U32),
        ("lengths", &field.lengths, count, DType::U32),
        ("checkpoints", &field.checkpoints, count, DType::U32),
        ("pages", &field.pages, count, DType::I64),
        (
            "checkpoint_pages",
            &field.checkpoint_pages,
            count,
            DType::I64,
        ),
    ] {
        if column.shape() != [length] || column.dtype() != dtype {
            return Err(Error::new(format!(
                "{operator}: the field's {name} is {:?} of {:?}, [{length}] {dtype:?} expected",
                column.shape(),
                column.dtype()
            )));
        }
    }
    if count == 0 {
        return Err(Error::new(format!(
            "{operator}: a step of no requests has no state to advance"
        )));
    }
    Ok(count)
}

/// Checks the field's view of the arena: one contiguous axis of `dtype`, long enough to hold one
/// state of `elements` elements. The pages themselves are device columns the programs read; the
/// base places every page whole inside the arena.
fn arena(operator: &str, arena: &Tensor, dtype: DType, elements: usize) -> Result<()> {
    let shape = arena.shape();
    let [length] = shape[..] else {
        return Err(Error::new(format!(
            "{operator}: the arena is {shape:?}, [arena_bytes / element_size] expected"
        )));
    };
    if arena.dtype() != dtype || arena.strides() != [1] {
        return Err(Error::new(format!(
            "{operator}: the arena holds {:?} at strides {:?}, contiguous {dtype:?} expected",
            arena.dtype(),
            arena.strides()
        )));
    }
    if length < elements {
        return Err(Error::new(format!(
            "{operator}: an arena of {length} elements holds no state of {elements} elements"
        )));
    }
    Ok(())
}

/// The page-after-each-token column a program reads, and the flag that tells it to: the lent
/// column in a verification, otherwise the pages column, which the program then never reads.
fn token_pages<'f>(
    operator: &str,
    (token_pages, pages): (&'f Tensor, &'f Tensor),
    tokens: usize,
) -> Result<(&'f Tensor, usize)> {
    // Handle zero is the unbound tensor: the step keeps no state after each token.
    if token_pages.handle() == 0 {
        return Ok((pages, 0));
    }
    if token_pages.shape() != [tokens] || token_pages.dtype() != DType::I64 {
        return Err(Error::new(format!(
            "{operator}: the field names pages for {:?} tokens of {:?}, [{tokens}] I64 expected",
            token_pages.shape(),
            token_pages.dtype()
        )));
    }
    Ok((token_pages, 1))
}

/// Checks that the caller's output, which the programs write row after row, is a contiguous
/// `shape` of `dtype`.
fn contiguous_output(operator: &str, out: &Tensor, shape: &[usize], dtype: DType) -> Result<()> {
    let mut strides = vec![1; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    if out.shape() != shape || out.dtype() != dtype || out.strides() != strides {
        return Err(Error::new(format!(
            "{operator}: the output is {:?} {:?} at strides {:?}, a contiguous {shape:?} \
             {dtype:?} expected",
            out.shape(),
            out.dtype(),
            out.strides()
        )));
    }
    Ok(())
}

/// Refuses a strided extent the programs' 32-bit row arithmetic cannot address.
fn addressable(operator: &str, elements: usize) -> Result<()> {
    if elements > i32::MAX as usize {
        return Err(Error::new(format!(
            "{operator}: the inputs span {elements} elements, more than 32-bit rows address"
        )));
    }
    Ok(())
}

struct BuiltinCausalConv1d;

impl Kernel<CausalConv1d> for BuiltinCausalConv1d {
    fn launch(&self, a: CausalConv1dArgs<'_>) -> Result<()> {
        const NAME: &str = "causal_conv1d";

        let dtype = a.x.dtype();
        let [tokens, channels] = a.x.shape()[..] else {
            return Err(Error::new(format!(
                "{NAME}: x is {:?}, [tokens, channels] expected",
                a.x.shape()
            )));
        };
        let width = a.weight.width();
        if width < 2 || channels == 0 || a.dilation == 0 || a.weight.shape() != [channels, width] {
            return Err(Error::new(format!(
                "{NAME}: {:?} taps {} inputs apart over {channels} channels keep no state",
                a.weight.shape(),
                a.dilation
            )));
        }
        let Some(element) = cuda_element(dtype) else {
            return Err(Error::new(format!(
                "{NAME}: {dtype:?} inputs are not convolved"
            )));
        };
        // The channels of a row are contiguous; the taps of a channel are a contiguous row.
        if a.x.strides()[1] != 1 || a.weight.dtype() != dtype || a.weight.strides() != [width, 1] {
            return Err(Error::new(format!(
                "{NAME}: x at strides {:?} and {:?} taps at strides {:?}, unit-stride {dtype:?} \
                 rows expected",
                a.x.strides(),
                a.weight.dtype(),
                a.weight.strides()
            )));
        }

        let mut field = context::field(a.present, a.layer, WINDOW)?;
        let rows = requests(NAME, &field)?;
        // A page's window is the history, `(width − 1) · dilation` inputs of every channel.
        let history = (width - 1) * a.dilation;
        arena(NAME, &field.arena, dtype, history * channels)?;
        let (token_pages, per_token) =
            token_pages(NAME, (&field.token_pages, &field.pages), tokens)?;
        let row_stride = a.x.strides()[0];
        addressable(NAME, row_stride.max(tokens * channels))?;

        contiguous_output(NAME, a.out, &[tokens, channels], dtype)?;

        // A history that fits in registers takes the CUDA programs: a long prefill runs its
        // outputs token-parallel, the tile of each request's first token also advancing its
        // window; every other step runs one pass a request.
        if history <= 16 {
            let constants = |kernel: &'static str| {
                [
                    ("dtype", Value::Text(element)),
                    ("WIDTH", Value::from(width)),
                    ("DILATION", Value::from(a.dilation)),
                    ("ACTIVATION", Value::from(a.silu)),
                    ("KERNEL", Value::Text(kernel)),
                ]
            };

            if per_token == 0 && tokens > rows * 64 {
                let prefill = compute::module(CONV_CUDA, &constants("causal_conv1d_prefill"))?;
                return compute::launch(
                    &prefill,
                    Grid::new([channels.div_ceil(128), tokens.div_ceil(64), 1]),
                    &mut [
                        Arg::Read(a.x),
                        Arg::Read(a.weight),
                        Arg::Write(&mut *a.out),
                        Arg::Read(&field.offsets),
                        Arg::Read(&field.queries),
                        Arg::Read(&field.lengths),
                        Arg::Read(&field.pages),
                        Arg::Read(&field.checkpoints),
                        Arg::Read(&field.checkpoint_pages),
                        Arg::Write(&mut field.arena),
                        Arg::from(channels),
                        Arg::from(row_stride),
                        Arg::from(rows),
                        Arg::from(tokens),
                    ],
                );
            }

            let short = compute::module(CONV_CUDA, &constants("causal_conv1d_short"))?;
            return compute::launch(
                &short,
                Grid::new([channels.div_ceil(128), rows, 1]),
                &mut [
                    Arg::Read(a.x),
                    Arg::Read(a.weight),
                    Arg::Write(&mut *a.out),
                    Arg::Read(&field.offsets),
                    Arg::Read(&field.queries),
                    Arg::Read(&field.lengths),
                    Arg::Read(&field.pages),
                    Arg::Read(&field.checkpoints),
                    Arg::Read(&field.checkpoint_pages),
                    Arg::Read(token_pages),
                    Arg::Write(&mut field.arena),
                    Arg::from(channels),
                    Arg::from(row_stride),
                    Arg::from(per_token),
                ],
            );
        }

        // The Triton program covers any history. Whole channel rows are aligned loads; the taps,
        // read at a stride of `width`, are not. `KEPT` is the history rounded up to a power of
        // two, the lanes of one state tile.
        let block = channels.next_power_of_two().min(CONV_BLOCK);
        let program = compute::module(
            CONV_PROGRAM,
            &[
                ("x_ptr", ptr(dtype)),
                ("weight_ptr", ptr_unaligned(dtype)),
                ("out_ptr", ptr(dtype)),
                ("offsets_ptr", I32_PTR_UNALIGNED),
                ("queries_ptr", I32_PTR_UNALIGNED),
                ("seq_lens_ptr", I32_PTR_UNALIGNED),
                ("pages_ptr", I64_PTR_UNALIGNED),
                ("checkpoints_ptr", I32_PTR_UNALIGNED),
                ("checkpoint_pages_ptr", I64_PTR_UNALIGNED),
                ("token_pages_ptr", I64_PTR_UNALIGNED),
                ("state_ptr", ptr(dtype)),
                ("x_row_stride", I32_ARG),
                ("per_token", I32_ARG),
                ("CHANNELS", Value::from(channels)),
                ("WIDTH", Value::from(width)),
                ("DILATION", Value::from(a.dilation)),
                ("ACTIVATION", Value::from(a.silu)),
                ("KEPT", Value::from(history.next_power_of_two())),
                ("BLOCK", Value::from(block)),
                ("TOKENS", Value::from(CONV_TOKENS)),
                ("num_warps", Value::Integer(4)),
            ],
        )?;
        compute::launch(
            &program,
            Grid::new([channels.div_ceil(block), rows, 1]),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Write(&mut *a.out),
                Arg::Read(&field.offsets),
                Arg::Read(&field.queries),
                Arg::Read(&field.lengths),
                Arg::Read(&field.pages),
                Arg::Read(&field.checkpoints),
                Arg::Read(&field.checkpoint_pages),
                Arg::Read(token_pages),
                Arg::Write(&mut field.arena),
                Arg::from(row_stride),
                Arg::from(per_token),
            ],
        )
    }
}

struct BuiltinGatedDeltaRule;

impl Kernel<GatedDeltaRule> for BuiltinGatedDeltaRule {
    fn launch(&self, a: GatedDeltaRuleArgs<'_>) -> Result<()> {
        const NAME: &str = "gated_delta_rule";

        let dtype = a.query.dtype();
        let Some(element) = cuda_element(dtype) else {
            return Err(Error::new(format!(
                "{NAME}: {dtype:?} activations are not read"
            )));
        };
        let (query_shape, value_shape) = (a.query.shape(), a.value.shape());
        let (&[tokens, key_heads, key_dim], &[value_tokens, value_heads, value_dim]) =
            (&query_shape[..], &value_shape[..])
        else {
            return Err(Error::new(format!(
                "{NAME}: queries {:?} and values {:?}, [tokens, heads, dim] expected",
                a.query.shape(),
                a.value.shape()
            )));
        };
        // The head widths and the value block are `tl.arange` and `tl.dot` extents, which the
        // Triton programs' compilation holds to powers of two of at least sixteen.
        let block = value_dim.min(RULE_BLOCK);
        if a.key.shape() != a.query.shape()
            || value_tokens != tokens
            || key_heads == 0
            || !value_heads.is_multiple_of(key_heads)
            || key_dim == 0
            || value_dim == 0
            || !value_dim.is_multiple_of(block)
        {
            return Err(Error::new(format!(
                "{NAME}: {value_heads} value heads of {value_dim} over {key_heads} key heads of \
                 {key_dim}, in blocks of {block}"
            )));
        }
        // Queries, keys and values share one row stride, with their heads packed in a row; the
        // gates `a` and `b` share another.
        let row_stride = a.query.strides()[0];
        for (name, view, dim) in [
            ("query", a.query, key_dim),
            ("key", a.key, key_dim),
            ("value", a.value, value_dim),
        ] {
            if view.dtype() != dtype || view.strides() != [row_stride, dim, 1] {
                return Err(Error::new(format!(
                    "{NAME}: the {name} heads are {:?} apart, [{row_stride}, {dim}, 1] expected",
                    view.strides()
                )));
            }
        }
        let gate_stride = a.a.strides()[0];
        let gates = [a.a, a.b, a.a_log, a.dt_bias];
        if a.a.shape() != [tokens, value_heads]
            || a.b.shape() != [tokens, value_heads]
            || a.b.strides() != [gate_stride, 1]
            || a.a.strides()[1] != 1
            || a.a_log.shape() != [value_heads]
            || a.dt_bias.shape() != [value_heads]
            || gates.iter().any(|gate| gate.dtype() != dtype)
        {
            return Err(Error::new(format!(
                "{NAME}: a {:?} at {:?}, b {:?} at {:?}, A_log {:?} and dt_bias {:?}, of {:?}: \
                 [{tokens}, {value_heads}] rows one stride apart and [{value_heads}] vectors of \
                 {dtype:?} expected",
                a.a.shape(),
                a.a.strides(),
                a.b.shape(),
                a.b.strides(),
                a.a_log.shape(),
                a.dt_bias.shape(),
                gates.map(Tensor::dtype)
            )));
        }
        addressable(NAME, (row_stride * tokens).max(gate_stride * tokens))?;

        let value_rows = a.axes == VALUE_KEY;
        let mut field = context::field(a.present, a.layer, MATRICES)?;
        let rows = requests(NAME, &field)?;
        let state_dtype = field.arena.dtype();
        let state_element = match state_dtype {
            DType::F32 => "fp32",
            DType::Bf16 => "bf16",
            other => {
                return Err(Error::new(format!(
                    "{NAME}: {other:?} recurrent states are not supported (f32 or bf16 expected)"
                )));
            }
        };
        let elements = value_heads * key_dim * value_dim;
        arena(NAME, &field.arena, state_dtype, elements)?;
        let (_, per_token) = token_pages(NAME, (&field.token_pages, &field.pages), tokens)?;
        // The query is scaled by the inverse square root of its width before it reads the state.
        let scale = (key_dim as f32).sqrt().recip();

        contiguous_output(NAME, a.out, &[tokens, value_heads, value_dim], dtype)?;

        // A packed step (`span` zero) takes the chunked rule for every row, whatever its count:
        // the chunked form for a row of several new tokens, the FP32 recurrence for a row of one,
        // so each row's numbers follow from its own advance (gdn_chunk.cu). Every other step, a
        // decode or a verification, runs the recurrence below.
        if per_token == 0 && field.span == 0 {
            if !chunk_fits(
                dtype,
                key_dim,
                value_dim,
                row_stride,
                [a.query, a.key, a.value],
                a.out,
            ) {
                return Err(outside_chunked_rule(NAME, dtype, key_dim, value_dim));
            }
            let rule = Rule {
                query: a.query,
                key: a.key,
                value: a.value,
                a: a.a,
                b: a.b,
                a_log: a.a_log,
                dt_bias: a.dt_bias,
            };
            return chunked_rule(rule, &mut field, value_rows, None, a.out);
        }
        let (token_pages, _) = token_pages(NAME, (&field.token_pages, &field.pages), tokens)?;

        if key_dim == 128 && value_dim.is_multiple_of(32) {
            // Size TILE_V in {32, 16, 8} so the grid `(value_dim / tile) * rows * value_heads`
            // covers SMs while keeping register usage <= 66 regs/thread (avoiding TILE_V=64's
            // 129-reg occupancy cliff on wide batches).
            let sms = usize::try_from(compute::properties()?.multiprocessors)
                .unwrap_or(1)
                .max(1);
            let pairs = rows * value_heads;
            let tile = [32usize, 16, 8]
                .into_iter()
                .find(|&t| value_dim.is_multiple_of(t) && (value_dim / t) * pairs >= sms)
                .unwrap_or(8);
            let module = compute::module(
                RULE_CUDA,
                &[
                    ("dtype", Value::Text(element)),
                    ("state_dtype", Value::Text(state_element)),
                    ("KEY_HEADS", Value::from(key_heads)),
                    ("VALUE_HEADS", Value::from(value_heads)),
                    ("KEY_DIM", Value::from(key_dim)),
                    ("VALUE_DIM", Value::from(value_dim)),
                    ("TILE_V", Value::from(tile)),
                    ("VALUE_ROWS", Value::from(value_rows)),
                ],
            )?;
            return compute::launch(
                &module,
                Grid::new([value_dim / tile, value_heads, rows]),
                &mut [
                    Arg::Read(a.query),
                    Arg::Read(a.key),
                    Arg::Read(a.value),
                    Arg::Read(a.a),
                    Arg::Read(a.b),
                    Arg::Read(a.a_log),
                    Arg::Read(a.dt_bias),
                    Arg::Read(&field.offsets),
                    Arg::Read(&field.queries),
                    Arg::Read(&field.lengths),
                    Arg::Read(&field.pages),
                    Arg::Read(&field.checkpoints),
                    Arg::Read(&field.checkpoint_pages),
                    Arg::Read(token_pages),
                    Arg::Write(&mut field.arena),
                    Arg::Write(&mut *a.out),
                    Arg::from(row_stride),
                    Arg::from(gate_stride),
                    Arg::from(scale),
                    Arg::from(per_token),
                    Arg::from(tokens),
                ],
            );
        }

        // Any other shape takes the single Triton program in its recurrent form.
        let module = compute::module(
            rule_program("_gated_delta_rule_kernel"),
            &[
                ("query_ptr", ptr(dtype)),
                ("key_ptr", ptr(dtype)),
                ("value_ptr", ptr(dtype)),
                ("a_ptr", ptr_unaligned(dtype)),
                ("b_ptr", ptr_unaligned(dtype)),
                ("a_log_ptr", ptr_unaligned(dtype)),
                ("dt_bias_ptr", ptr_unaligned(dtype)),
                ("offsets_ptr", I32_PTR_UNALIGNED),
                ("queries_ptr", I32_PTR_UNALIGNED),
                ("seq_lens_ptr", I32_PTR_UNALIGNED),
                ("pages_ptr", I64_PTR_UNALIGNED),
                ("checkpoints_ptr", I32_PTR_UNALIGNED),
                ("checkpoint_pages_ptr", I64_PTR_UNALIGNED),
                ("token_pages_ptr", I64_PTR_UNALIGNED),
                ("state_ptr", ptr(state_dtype)),
                ("out_ptr", ptr(dtype)),
                ("row_stride", I32_ARG),
                ("gate_stride", I32_ARG),
                ("scale", F32_ARG),
                ("per_token", I32_ARG),
                ("tokens", I32_ARG),
                ("KEY_HEADS", Value::from(key_heads)),
                ("VALUE_HEADS", Value::from(value_heads)),
                ("KEY_DIM", Value::from(key_dim)),
                ("VALUE_DIM", Value::from(value_dim)),
                ("BLOCK", Value::from(block)),
                ("VALUE_ROWS", Value::from(value_rows)),
                ("num_warps", Value::Integer(4)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::new([value_dim / block, value_heads, rows]),
            &mut [
                Arg::Read(a.query),
                Arg::Read(a.key),
                Arg::Read(a.value),
                Arg::Read(a.a),
                Arg::Read(a.b),
                Arg::Read(a.a_log),
                Arg::Read(a.dt_bias),
                Arg::Read(&field.offsets),
                Arg::Read(&field.queries),
                Arg::Read(&field.lengths),
                Arg::Read(&field.pages),
                Arg::Read(&field.checkpoints),
                Arg::Read(&field.checkpoint_pages),
                Arg::Read(token_pages),
                Arg::Write(&mut field.arena),
                Arg::Write(&mut *a.out),
                Arg::from(row_stride),
                Arg::from(gate_stride),
                Arg::from(scale),
                Arg::from(per_token),
                Arg::from(tokens),
            ],
        )
    }
}

/// The activations, gates and gate parameters of one chunked rule, as [`GatedDeltaRuleArgs`]
/// states them.
struct Rule<'t> {
    query: &'t Tensor,
    key: &'t Tensor,
    value: &'t Tensor,
    a: &'t Tensor,
    b: &'t Tensor,
    a_log: &'t Tensor,
    dt_bias: &'t Tensor,
}

/// The gated output norm the chunked rule applies to its outputs, as [`GatedRmsNorm`] computes
/// it over each head's `value_dim` columns.
struct Norm<'t> {
    gate: &'t Tensor,
    weight: &'t Tensor,
    eps: f32,
    sigmoid: bool,
}

/// Whether the chunked rule computes these views: 16-bit activations (its products take 16-bit
/// operands), 128-wide keys, value heads of whole 32-column blocks within one portable cluster,
/// query, key and value rows it copies in whole 16-byte pieces, and an output of 4-byte pairs.
fn chunk_fits(
    dtype: DType,
    key_dim: usize,
    value_dim: usize,
    row_stride: usize,
    views: [&Tensor; 3],
    out: &Tensor,
) -> bool {
    let size = dtype.size();
    matches!(dtype, DType::Bf16 | DType::F16)
        && key_dim == 128
        && value_dim.is_multiple_of(CHUNK_BLOCK)
        && value_dim / CHUNK_BLOCK <= MAX_CLUSTER
        && (row_stride * size).is_multiple_of(16)
        && views
            .iter()
            .all(|view| (view.offset() * size).is_multiple_of(16))
        && (out.offset() * size).is_multiple_of(4)
}

/// The error of a packed step whose views the chunked rule does not compute ([`chunk_fits`]).
fn outside_chunked_rule(operator: &str, dtype: DType, key_dim: usize, value_dim: usize) -> Error {
    Error::new(format!(
        "{operator}: a packed step runs the chunked rule, which takes 16-bit activations, \
         128-wide keys, value heads of whole {CHUNK_BLOCK}-column blocks up to {} columns, rows \
         of whole 16-byte pieces and an output (and fused norm gate) of 4-byte pairs; these are \
         {dtype:?} activations, {key_dim}-wide keys and {value_dim}-wide values",
        CHUNK_BLOCK * MAX_CLUSTER
    ))
}

/// The segment length of FlashInfer's SM100 context-parallel split of a packed step of `rows`
/// requests and `tokens` tokens over `value_heads` heads on `sms` SMs, or `None` when the step
/// does not split.
///
/// FlashInfer splits when the requests times their heads (the CTAs of its unsplit kernel) are
/// under a quarter of the SMs. Its segment length then balances the scan against each segment's
/// chunks, `sqrt(longest · 64)` rounded up to whole chunks, when the step's 512-token pieces of
/// every head are under half the SMs; otherwise it is the shortest multiple of 512 tokens whose
/// segments of every head fit one wave. The longest request is bounded by `tokens`, the only
/// length the launch knows. A split none of whose requests can be longer than one segment is no
/// split.
fn segment_tokens(rows: usize, value_heads: usize, tokens: usize, sms: usize) -> Option<usize> {
    if rows * value_heads * SPLIT_WORK >= sms {
        return None;
    }
    let length = if tokens.div_ceil(SPLIT_GRANULE) * value_heads * 2 < sms {
        // The ceiling of the square root, in whole chunks.
        let square = tokens * SPLIT_CHUNK;
        let root = square.isqrt();
        let root = if root * root < square { root + 1 } else { root };
        root.next_multiple_of(SPLIT_CHUNK).max(SPLIT_CHUNK)
    } else {
        let wave = (sms / value_heads).max(1);
        tokens.div_ceil(wave).next_multiple_of(SPLIT_GRANULE)
    };
    (length < tokens).then_some(length)
}

/// The initial state of every segment of a split packed step whose requests are cut into
/// segments of `length` tokens (gdn_chunk.cu): the transfer kernel computes each segment's linear
/// map of the state, the transfer `A` (`[key, key]` a segment and head) and the local state `B`
/// (`[key, value]`), and the scan composes them in order into each segment's initial state, which
/// it stores in place of `B`. Returns those states, `[slots, value_heads, key, value]` FP32, their
/// `slots` (the launch's bound on the step's segments: one a request and one more for every
/// further `length` tokens), and `length`.
fn scan_segments(
    rule: &Rule<'_>,
    field: &Field,
    value_rows: bool,
    length: usize,
) -> Result<(Tensor, usize, usize)> {
    let [tokens, key_heads, key_dim] = rule.query.shape()[..] else {
        unreachable!("the caller checked the query's rank");
    };
    let [_, value_heads, value_dim] = rule.value.shape()[..] else {
        unreachable!("the caller checked the value's rank");
    };
    let rows = field.lengths.len();
    let Some(element) = cuda_element(rule.query.dtype()) else {
        unreachable!("chunk_fits admits 16-bit activations only");
    };
    let state_element = match field.arena.dtype() {
        DType::Bf16 => "bf16",
        _ => "fp32",
    };
    let slots = rows + (tokens - 1) / length;
    let mut transfers = Tensor::temporary(&[slots, value_heads, key_dim, key_dim], DType::F32);
    let mut states = Tensor::temporary(&[slots, value_heads, key_dim, value_dim], DType::F32);

    let transfer = compute::module(
        CHUNK_CUDA,
        &[
            ("KERNEL", Value::Text("gdn_chunk_transfer_kernel")),
            ("dtype", Value::Text(element)),
            ("KEY_HEADS", Value::from(key_heads)),
            ("VALUE_HEADS", Value::from(value_heads)),
            ("VALUE_DIM", Value::from(value_dim)),
        ],
    )?;
    compute::launch(
        &transfer,
        Grid::new([(key_dim + value_dim) / CHUNK_BLOCK, value_heads, slots]),
        &mut [
            Arg::Read(rule.key),
            Arg::Read(rule.value),
            Arg::Read(rule.a),
            Arg::Read(rule.b),
            Arg::Read(rule.a_log),
            Arg::Read(rule.dt_bias),
            Arg::Read(&field.offsets),
            Arg::Read(&field.queries),
            Arg::Read(&field.lengths),
            Arg::Read(&field.pages),
            Arg::Write(&mut transfers),
            Arg::Write(&mut states),
            Arg::from(rule.query.strides()[0]),
            Arg::from(rule.a.strides()[0]),
            Arg::from(rows),
            Arg::from(length),
        ],
    )?;

    let scan = compute::module(
        CHUNK_CUDA,
        &[
            ("KERNEL", Value::Text("gdn_chunk_fixup_kernel")),
            ("state_dtype", Value::Text(state_element)),
            ("VALUE_HEADS", Value::from(value_heads)),
            ("VALUE_DIM", Value::from(value_dim)),
            ("VALUE_ROWS", Value::from(value_rows)),
        ],
    )?;
    compute::launch(
        &scan,
        Grid::new([value_dim / SCAN_COLUMNS, value_heads, rows]),
        &mut [
            Arg::Read(&field.queries),
            Arg::Read(&field.lengths),
            Arg::Read(&field.pages),
            Arg::Read(&field.arena),
            Arg::Read(&transfers),
            Arg::Write(&mut states),
            Arg::from(length),
        ],
    )?;
    Ok((states, slots, length))
}

/// Launches the chunked rule of a packed step (gdn_chunk.cu) over views [`chunk_fits`] admits,
/// whose shapes and strides the caller has checked: one CTA a 32-column block of one value head
/// of one request, carrying the block's state across the request's chunks; with `norm` the
/// head's blocks form one cluster that applies the gated output norm before writing `out`.
///
/// A step of few requests is split ([`segment_tokens`]): each request's tokens are cut into
/// segments, whose initial states [`scan_segments`] computes, and the output kernel then advances
/// every segment at once, one CTA a block of one head of one segment.
fn chunked_rule(
    rule: Rule<'_>,
    field: &mut Field,
    value_rows: bool,
    norm: Option<Norm<'_>>,
    out: &mut Tensor,
) -> Result<()> {
    let dtype = rule.query.dtype();
    let [tokens, key_heads, key_dim] = rule.query.shape()[..] else {
        unreachable!("the caller checked the query's rank");
    };
    let [_, value_heads, value_dim] = rule.value.shape()[..] else {
        unreachable!("the caller checked the value's rank");
    };
    let rows = field.lengths.len();
    let Some(element) = cuda_element(dtype) else {
        unreachable!("chunk_fits admits 16-bit activations only");
    };
    let state_element = match field.arena.dtype() {
        DType::Bf16 => "bf16",
        _ => "fp32",
    };
    let row_stride = rule.query.strides()[0];
    let gate_stride = rule.a.strides()[0];
    // The query is scaled by the inverse square root of its width before it reads the state.
    let scale = (key_dim as f32).sqrt().recip();

    let sms = usize::try_from(compute::properties()?.multiprocessors)
        .unwrap_or(1)
        .max(1);
    let workspace = match segment_tokens(rows, value_heads, tokens, sms) {
        Some(length) => Some(scan_segments(&rule, field, value_rows, length)?),
        None => None,
    };

    let module = compute::module(
        CHUNK_CUDA,
        &[
            ("KERNEL", Value::Text("gdn_chunk_kernel")),
            ("dtype", Value::Text(element)),
            ("state_dtype", Value::Text(state_element)),
            ("KEY_HEADS", Value::from(key_heads)),
            ("VALUE_HEADS", Value::from(value_heads)),
            ("VALUE_DIM", Value::from(value_dim)),
            ("VALUE_ROWS", Value::from(value_rows)),
            ("NORM", Value::from(norm.is_some())),
            ("SPLIT", Value::from(workspace.is_some())),
        ],
    )?;
    // One CTA a block of a head of a row, or of a segment when the step splits.
    let slots = workspace.as_ref().map_or(rows, |&(_, slots, _)| slots);
    let grid = Grid::new([value_dim / CHUNK_BLOCK, value_heads, slots]);
    let mut args = vec![
        Arg::Read(rule.query),
        Arg::Read(rule.key),
        Arg::Read(rule.value),
        Arg::Read(rule.a),
        Arg::Read(rule.b),
        Arg::Read(rule.a_log),
        Arg::Read(rule.dt_bias),
        Arg::Read(&field.offsets),
        Arg::Read(&field.queries),
        Arg::Read(&field.lengths),
        Arg::Read(&field.pages),
        Arg::Read(&field.checkpoints),
        Arg::Read(&field.checkpoint_pages),
        Arg::Write(&mut field.arena),
        Arg::Write(out),
        Arg::from(row_stride),
        Arg::from(gate_stride),
        Arg::from(scale),
        Arg::from(tokens),
    ];
    if let Some((states, _, length)) = &workspace {
        args.extend([Arg::Read(states), Arg::from(rows), Arg::from(*length)]);
    }
    if let Some(norm) = norm {
        args.extend([
            Arg::Read(norm.gate),
            Arg::Read(norm.weight),
            Arg::from(norm.gate.strides()[0]),
            Arg::from(norm.eps),
            Arg::from(usize::from(norm.sigmoid)),
        ]);
    }
    compute::launch(&module, grid, &mut args)
}

/// Causal depthwise 1-D convolution + gated delta rule + gated output RMS norm. A packed step
/// (`span` zero) runs the convolution and then the chunked rule with the norm fused, two launches
/// for every token count, four when the chunked rule splits a step of few requests; a packed step
/// of views the chunked rule does not compute is an error. A decode or verification of `KeyValue`
/// steps with `K = V = 128` runs one fused convolution, recurrence and norm kernel, or the
/// convolution followed by the 8-warp `gdn_recurrent_norm_kernel` (one 256-thread CTA covering
/// all `V = 128` columns per `(head, request)`); any other decode or verification delegates to
/// `GatedDeltaRule` + `GatedRmsNorm`.
struct BuiltinGatedDelta;

impl Kernel<GatedDelta> for BuiltinGatedDelta {
    fn launch(&self, a: GatedDeltaArgs<'_>) -> Result<()> {
        const NAME: &str = "gated_delta_conv";

        let dtype = a.qkv.dtype();
        let Some(element) = cuda_element(dtype) else {
            return Err(Error::new(format!(
                "{NAME}: {dtype:?} activations are not read"
            )));
        };
        let [tokens, channels] = a.qkv.shape()[..] else {
            return Err(Error::new(format!(
                "{NAME}: qkv is {:?}, [tokens, channels] expected",
                a.qkv.shape()
            )));
        };
        let (key_heads, value_heads, key_dim, value_dim) =
            (a.key_heads, a.value_heads, a.key_dim, a.value_dim);
        let key_width = key_heads * key_dim;
        let expected_channels = 2 * key_width + value_heads * value_dim;
        let conv_width = a.conv_weight.width();
        if key_heads == 0
            || value_heads == 0
            || !value_heads.is_multiple_of(key_heads)
            || key_dim == 0
            || value_dim == 0
            || channels != expected_channels
            || conv_width < 2
            || a.conv_weight.shape() != [channels, conv_width]
        {
            return Err(Error::new(format!(
                "{NAME}: qkv {:?} and conv_weight {:?} do not match ({key_heads}x{key_dim}, {value_heads}x{value_dim})",
                a.qkv.shape(),
                a.conv_weight.shape()
            )));
        }

        let value_rows = a.axes == VALUE_KEY;
        let qkv_stride = a.qkv.strides()[0];
        let gate_stride = a.a.strides()[0];
        let z_width = value_heads * value_dim;
        let z_ok = a.gate.shape() == [tokens, z_width]
            && a.gate.dtype() == dtype
            && a.gate.strides()[1] == 1
            && a.norm_weight.shape() == [value_dim]
            && a.norm_weight.dtype() == dtype
            && a.norm_weight.strides() == [1];
        let qkv_ok = a.qkv.strides()[1] == 1
            && a.conv_weight.dtype() == dtype
            && a.conv_weight.strides() == [conv_width, 1]
            && a.a.shape() == [tokens, value_heads]
            && a.b.shape() == [tokens, value_heads]
            && a.a.strides() == [gate_stride, 1]
            && a.b.strides() == [gate_stride, 1]
            && a.a_log.shape() == [value_heads]
            && a.dt_bias.shape() == [value_heads]
            && [a.a, a.b, a.a_log, a.dt_bias]
                .iter()
                .all(|t| t.dtype() == dtype);
        let z_stride = a.gate.strides()[0];
        // A packed step advances each request by any number of tokens and keeps no state after
        // each one.
        let packed = {
            let matrices = context::field(a.present, a.layer, MATRICES)?;
            let (_, per_token) =
                token_pages(NAME, (&matrices.token_pages, &matrices.pages), tokens)?;
            per_token == 0 && matrices.span == 0
        };

        // Single-kernel fused `causal_conv1d (WIDTH=4, SiLU) + gdn_recurrent + gated_rms_norm`
        // for recurrent `KeyValue` steps (`K=V=128`), eliminating 30 `causal_conv1d` launches and
        // `[tokens, channels]` HBM round-trips per step.
        if !packed
            && qkv_ok
            && z_ok
            && !value_rows
            && key_dim == 128
            && value_dim == 128
            && conv_width == 4
        {
            addressable(
                NAME,
                (qkv_stride * tokens)
                    .max(gate_stride * tokens)
                    .max(z_stride * tokens),
            )?;
            let mut matrices = context::field(a.present, a.layer, MATRICES)?;
            let rows = requests(NAME, &matrices)?;
            let state_dtype = matrices.arena.dtype();
            let state_element = match state_dtype {
                DType::F32 => Some("fp32"),
                DType::Bf16 => Some("bf16"),
                _ => None,
            };
            let (mat_pages, per_token) =
                token_pages(NAME, (&matrices.token_pages, &matrices.pages), tokens)?;
            // The CTAs of one key head form one thread-block cluster (the kernels' comments):
            // its value heads, each split over `cluster_v` CTAs, within the portable cluster
            // size.
            let group = value_heads / key_heads;
            if group <= MAX_CLUSTER
                && let Some(state_element) = state_element
            {
                let mut window = context::field(a.present, a.layer, WINDOW)?;
                if requests(NAME, &window)? == rows && window.arena.dtype() == dtype {
                    let elements = value_heads * key_dim * value_dim;
                    arena(NAME, &matrices.arena, state_dtype, elements)?;
                    arena(NAME, &window.arena, dtype, (conv_width - 1) * channels)?;
                    let scale = (key_dim as f32).sqrt().recip();
                    contiguous_output(NAME, a.out, &[tokens, value_heads, value_dim], dtype)?;
                    let (conv_pages, conv_per_token) =
                        token_pages(NAME, (&window.token_pages, &window.pages), tokens)?;
                    // Choose the fused conv1d + GDN + Gated RMSNorm kernel by wave occupancy:
                    // - For BF16 state (`32 KiB`, `4 blk/SM = 592 CTAs/wave`), TMA SMEM
                    //   (`gdn_conv_recurrent_norm_smem_kernel`) fits all large batches in one
                    //   wave when `pairs > 2 * sms`.
                    // - For FP32 state (`64 KiB`) when `pairs > 2 * sms` and `group == 2`
                    //   (e.g. Qwen3.6 BS=64: `512` pairs -> `256` key-head CTAs <= `2 * sms` =
                    //   1 wave at `2 blk/SM`), `gdn_conv_recurrent_norm_khead_kernel` runs both
                    //   value heads of each key head in one CTA with zero cluster sync, 1x Q/K
                    //   conv1d, and overlapped L2 prefetch of head 1 during head 0 norm/writeback.
                    // - For register-resident `gdn_conv_recurrent_norm_kernel`, use `cluster_v = 4`
                    //   (`64` regs, `0 B` spills) only at tiny batches (`pairs * 8 <= sms`, BS=1..2)
                    //   where 8-CTA clusters fit without GPC cluster contention; use zero-spill
                    //   `cluster_v = 2` (`112` regs, `4`-CTA clusters) for mid batches
                    //   (`pairs * 2 <= sms`, BS=4..8 -> `-24..-36 us` / 30L vs `cv=4`); and
                    //   `cluster_v = 1` above that up to `2 * sms` (BS=16..32).
                    let sms = usize::try_from(compute::properties()?.multiprocessors)
                        .unwrap_or(1)
                        .max(1);
                    let pairs = rows * value_heads;
                    let use_smem =
                        dtype == DType::Bf16 && state_dtype == DType::Bf16 && pairs > 2 * sms;
                    let use_khead =
                        !use_smem && state_dtype == DType::F32 && group == 2 && pairs > 2 * sms;
                    let cluster_v = if use_smem || use_khead {
                        1usize
                    } else if pairs * 8 <= sms && 4 * group <= MAX_CLUSTER {
                        4usize
                    } else if pairs * 2 <= sms && 2 * group <= MAX_CLUSTER {
                        2usize
                    } else {
                        1usize
                    };
                    let kernel_name = if use_smem {
                        "gdn_conv_recurrent_norm_smem_kernel"
                    } else if use_khead {
                        "gdn_conv_recurrent_norm_khead_kernel"
                    } else {
                        "gdn_conv_recurrent_norm_kernel"
                    };
                    let grid_x = if use_khead { 1usize } else { cluster_v * group };
                    let single_chunk = (matrices.span > 0 && matrices.span <= 4) || tokens <= 4;
                    let module = compute::module(
                        RULE_CUDA,
                        &[
                            ("KERNEL", Value::Text(kernel_name)),
                            ("dtype", Value::Text(element)),
                            ("state_dtype", Value::Text(state_element)),
                            ("KEY_HEADS", Value::from(key_heads)),
                            ("VALUE_HEADS", Value::from(value_heads)),
                            ("KEY_DIM", Value::from(key_dim)),
                            ("VALUE_DIM", Value::from(value_dim)),
                            ("TILE_V", Value::from(32usize)),
                            ("VALUE_ROWS", Value::from(false)),
                            ("CLUSTER_V", Value::from(cluster_v)),
                            ("SINGLE_CHUNK", Value::from(single_chunk)),
                        ],
                    )?;
                    return compute::launch(
                        &module,
                        Grid::new([grid_x, key_heads, rows]),
                        &mut [
                            Arg::Read(a.qkv),
                            Arg::Read(a.conv_weight),
                            Arg::Read(a.a),
                            Arg::Read(a.b),
                            Arg::Read(a.a_log),
                            Arg::Read(a.dt_bias),
                            Arg::Read(&matrices.offsets),
                            Arg::Read(&matrices.queries),
                            Arg::Read(&matrices.lengths),
                            Arg::Read(&matrices.pages),
                            Arg::Read(&matrices.checkpoints),
                            Arg::Read(&matrices.checkpoint_pages),
                            Arg::Read(mat_pages),
                            Arg::Write(&mut matrices.arena),
                            Arg::Read(&window.pages),
                            Arg::Read(&window.checkpoint_pages),
                            Arg::Read(conv_pages),
                            Arg::Write(&mut window.arena),
                            Arg::Write(&mut *a.out),
                            Arg::from(qkv_stride),
                            Arg::from(gate_stride),
                            Arg::from(scale),
                            Arg::from(per_token),
                            Arg::from(conv_per_token),
                            Arg::from(tokens),
                            Arg::Read(a.gate),
                            Arg::Read(a.norm_weight),
                            Arg::from(z_stride),
                            Arg::from(a.eps),
                            Arg::from(usize::from(a.sigmoid_gate)),
                        ],
                    );
                }
            }
        }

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
        let slice_heads = |first: usize, heads: usize, dim: usize| -> Result<Tensor> {
            mixed
                .reshape(&[tokens, channels / dim, dim])?
                .narrow(1, first / dim, heads)
        };
        let query = slice_heads(0, key_heads, key_dim)?;
        let key = slice_heads(key_width, key_heads, key_dim)?;
        let value = slice_heads(2 * key_width, value_heads, value_dim)?;

        let row_stride = query.strides()[0];

        // The chunked rule with the gated norm fused reads the gate in 4-byte pairs.
        if packed
            && qkv_ok
            && z_ok
            && z_stride.is_multiple_of(2)
            && a.gate.offset().is_multiple_of(2)
            && chunk_fits(
                dtype,
                key_dim,
                value_dim,
                row_stride,
                [&query, &key, &value],
                a.out,
            )
        {
            addressable(
                NAME,
                (row_stride * tokens)
                    .max(gate_stride * tokens)
                    .max(z_stride * tokens),
            )?;
            let mut matrices = context::field(a.present, a.layer, MATRICES)?;
            requests(NAME, &matrices)?;
            let state_dtype = matrices.arena.dtype();
            if !matches!(state_dtype, DType::F32 | DType::Bf16) {
                return Err(Error::new(format!(
                    "{NAME}: {state_dtype:?} recurrent states are not supported (f32 or bf16 \
                     expected)"
                )));
            }
            arena(
                NAME,
                &matrices.arena,
                state_dtype,
                value_heads * key_dim * value_dim,
            )?;
            contiguous_output(NAME, a.out, &[tokens, value_heads, value_dim], dtype)?;
            let rule = Rule {
                query: &query,
                key: &key,
                value: &value,
                a: a.a,
                b: a.b,
                a_log: a.a_log,
                dt_bias: a.dt_bias,
            };
            let norm = Norm {
                gate: a.gate,
                weight: a.norm_weight,
                eps: a.eps,
                sigmoid: a.sigmoid_gate,
            };
            return chunked_rule(rule, &mut matrices, value_rows, Some(norm), a.out);
        }
        // A packed step runs only as the convolution and the chunked rule with its norm fused.
        if packed {
            return Err(outside_chunked_rule(NAME, dtype, key_dim, value_dim));
        }

        if !packed && qkv_ok && z_ok && !value_rows && key_dim == 128 && value_dim == 128 {
            addressable(
                NAME,
                (row_stride * tokens)
                    .max(gate_stride * tokens)
                    .max(z_stride * tokens),
            )?;
            let mut matrices = context::field(a.present, a.layer, MATRICES)?;
            let rows = requests(NAME, &matrices)?;
            let state_dtype = matrices.arena.dtype();
            let state_element = match state_dtype {
                DType::F32 => Some("fp32"),
                DType::Bf16 => Some("bf16"),
                _ => None,
            };
            let (_, per_token) =
                token_pages(NAME, (&matrices.token_pages, &matrices.pages), tokens)?;
            if let Some(state_element) = state_element {
                let elements = value_heads * key_dim * value_dim;
                arena(NAME, &matrices.arena, state_dtype, elements)?;
                let scale = (key_dim as f32).sqrt().recip();
                contiguous_output(NAME, a.out, &[tokens, value_heads, value_dim], dtype)?;
                let (token_pages, _) =
                    token_pages(NAME, (&matrices.token_pages, &matrices.pages), tokens)?;
                let module = compute::module(
                    RULE_CUDA,
                    &[
                        ("KERNEL", Value::Text("gdn_recurrent_norm_kernel")),
                        ("dtype", Value::Text(element)),
                        ("state_dtype", Value::Text(state_element)),
                        ("KEY_HEADS", Value::from(key_heads)),
                        ("VALUE_HEADS", Value::from(value_heads)),
                        ("KEY_DIM", Value::from(key_dim)),
                        ("VALUE_DIM", Value::from(value_dim)),
                        ("TILE_V", Value::from(32usize)),
                        ("VALUE_ROWS", Value::from(false)),
                    ],
                )?;
                return compute::launch(
                    &module,
                    Grid::new([1, value_heads, rows]),
                    &mut [
                        Arg::Read(&query),
                        Arg::Read(&key),
                        Arg::Read(&value),
                        Arg::Read(a.a),
                        Arg::Read(a.b),
                        Arg::Read(a.a_log),
                        Arg::Read(a.dt_bias),
                        Arg::Read(&matrices.offsets),
                        Arg::Read(&matrices.queries),
                        Arg::Read(&matrices.lengths),
                        Arg::Read(&matrices.pages),
                        Arg::Read(&matrices.checkpoints),
                        Arg::Read(&matrices.checkpoint_pages),
                        Arg::Read(token_pages),
                        Arg::Write(&mut matrices.arena),
                        Arg::Write(&mut *a.out),
                        Arg::from(row_stride),
                        Arg::from(gate_stride),
                        Arg::from(scale),
                        Arg::from(per_token),
                        Arg::from(tokens),
                        Arg::Read(a.gate),
                        Arg::Read(a.norm_weight),
                        Arg::from(z_stride),
                        Arg::from(a.eps),
                        Arg::from(usize::from(a.sigmoid_gate)),
                    ],
                );
            }
        }

        // Any other decode or verification: the gated delta rule, then the gated RMS norm.
        let mut core = Tensor::temporary(&[tokens, value_heads, value_dim], dtype);
        call::<GatedDeltaRule>(GatedDeltaRuleArgs {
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
        drop((query, key, value, mixed));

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

pub(crate) fn register() {
    register::kernel::<CausalConv1d>("", BuiltinCausalConv1d);
    register::kernel::<GatedDeltaRule>("", BuiltinGatedDeltaRule);
    register::kernel::<GatedDelta>("", BuiltinGatedDelta);
}
