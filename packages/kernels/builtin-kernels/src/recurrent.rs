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

use evoserve::compute::{self, Arg, File, Grid, Source, Value};
use evoserve::context::{self, Field};
use evoserve::kernel::{Kernel, call};
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, register};
use layers::ops::{
    CausalConv1d, CausalConv1dArgs, GatedDelta, GatedDeltaArgs, GatedDeltaRule, GatedDeltaRuleArgs,
    GatedRmsNorm, GatedRmsNormArgs, MATRICES, WINDOW, axes::VALUE_KEY,
};

use crate::triton::{F32_ARG, I32_ARG, I32_PTR_UNALIGNED, I64_PTR_UNALIGNED, ptr, ptr_unaligned};

/// The tokens one chunk of the chunked rule solves together. A page of the context must hold
/// whole chunks, so that every checkpoint, which lies at a page boundary, ends a chunk.
const CHUNK: usize = 64;

/// The most value columns one Triton rule program owns of a head's state. A chunk's products
/// hold their accumulators in tensor memory, two chunk-square sites and four block-wide ones,
/// `2 · 64 + 4 · 64 = 384` of a multiprocessor's 512 columns.
const RULE_BLOCK: usize = 64;

/// The most channels one Triton convolution program covers.
const CONV_BLOCK: usize = 256;

/// The tokens one Triton convolution program traverses at a time.
const CONV_TOKENS: usize = 16;

/// The most CTAs one thread-block cluster of the fused convolution and rule holds: the portable
/// cluster size, which every architecture with clusters schedules without opting in.
const MAX_CLUSTER: usize = 8;

/// The chunk-state table's bound, in `chunk slots × value heads`: above it the chunked rule runs
/// its two-stage form, which keeps no per-chunk state (at 128 × 128 BF16 states the table spans
/// 512 MiB at the bound).
const CHUNK_STATE_SLOTS: usize = 16_384;

const RULE_FILES: &[File] = &[evoserve::kernel_file!(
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
        evoserve::kernel_file!("build.py", "recurrent/gdn_cuda_build.py"),
        evoserve::kernel_file!("gdn_cuda.cu", "recurrent/gdn_cuda.cu"),
    ],
    module: "build",
};

const CONV_PROGRAM: Source = Source::Triton {
    files: &[evoserve::kernel_file!(
        "causal_conv1d.py",
        "recurrent/causal_conv1d.py"
    )],
    module: "causal_conv1d",
    kernel: "_causal_conv1d_kernel",
};

/// The convolution on sm_100a: a register ring over the history, and a token-parallel prefill.
const CONV_CUDA: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("build.py", "recurrent/causal_conv1d_build.py"),
        evoserve::kernel_file!("causal_conv1d_cuda.cu", "recurrent/causal_conv1d_cuda.cu"),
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
        // outputs token-parallel and then advances each request's window, every other step runs
        // one pass a request.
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
                let outputs = compute::module(CONV_CUDA, &constants("causal_conv1d_prefill_out"))?;
                compute::launch(
                    &outputs,
                    Grid::new([channels.div_ceil(128), tokens.div_ceil(64), 1]),
                    &mut [
                        Arg::Read(a.x),
                        Arg::Read(a.weight),
                        Arg::Write(&mut *a.out),
                        Arg::Read(&field.offsets),
                        Arg::Read(&field.queries),
                        Arg::Read(&field.lengths),
                        Arg::Read(&field.pages),
                        Arg::Read(&field.arena),
                        Arg::from(channels),
                        Arg::from(row_stride),
                        Arg::from(rows),
                        Arg::from(tokens),
                    ],
                )?;

                let windows =
                    compute::module(CONV_CUDA, &constants("causal_conv1d_prefill_state"))?;
                return compute::launch(
                    &windows,
                    Grid::new([channels.div_ceil(256), rows, 1]),
                    &mut [
                        Arg::Read(a.x),
                        Arg::Read(&field.offsets),
                        Arg::Read(&field.queries),
                        Arg::Read(&field.lengths),
                        Arg::Read(&field.pages),
                        Arg::Read(&field.checkpoints),
                        Arg::Read(&field.checkpoint_pages),
                        Arg::Write(&mut field.arena),
                        Arg::from(channels),
                        Arg::from(row_stride),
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
    fn launch(&self, mut a: GatedDeltaRuleArgs<'_>) -> Result<()> {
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

        // Each row takes the algorithm its own advance calls for, whatever else the step holds
        // (gated_delta_rule.py): a row of one new token, and every row of a step that keeps the
        // state after each token (a verification), runs the recurrence; a longer row runs the
        // chunked rule, which needs every checkpoint, at a page boundary, to end a chunk. Over a
        // packed step (`span` zero), whose rows can advance by more than one token, both are
        // launched, each kernel returning at once for the rows that are not its own; a step of
        // one stride (a decode, a verification) is the recurrence's alone.
        let chunked = per_token == 0 && field.span == 0 && field.page.is_multiple_of(CHUNK);
        let recurrent_tokens = if chunked { 1 } else { i32::MAX as usize };

        if chunked {
            let strides = (rows, row_stride, gate_stride);
            chunked_rule(
                &mut a,
                &mut field,
                state_dtype,
                strides,
                (scale, recurrent_tokens),
            )?;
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
                    Arg::from(recurrent_tokens),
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
                ("recurrent_tokens", I32_ARG),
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
                Arg::from(recurrent_tokens),
                Arg::from(tokens),
            ],
        )
    }
}

/// The chunked rule: stage one solves every chunk's triangular inverse and WY factors in
/// parallel; stage two scans the chunk states; stage three, when the per-chunk state table fits,
/// computes every chunk's output in parallel, and otherwise the scan writes the outputs itself.
fn chunked_rule(
    a: &mut GatedDeltaRuleArgs<'_>,
    field: &mut Field,
    state_dtype: DType,
    (rows, row_stride, gate_stride): (usize, usize, usize),
    (scale, recurrent_tokens): (f32, usize),
) -> Result<()> {
    let dtype = a.query.dtype();
    let [tokens, key_heads, key_dim] = a.query.shape()[..] else {
        unreachable!("the caller checked the query's rank");
    };
    let [_, value_heads, value_dim] = a.value.shape()[..] else {
        unreachable!("the caller checked the value's rank");
    };
    let value_rows = a.axes == VALUE_KEY;
    // BF16 and F16 inputs accumulate their products in TF32 on tensor cores.
    let fast_tf32 = dtype != DType::F32;
    let dot_mode: usize = match dtype {
        DType::Bf16 => 1,
        DType::F16 => 2,
        _ => 0,
    };
    let max_chunks = tokens.div_ceil(CHUNK) + 1;
    let levels = CHUNK.trailing_zeros() as usize;

    // Stage one's WY factors: `w` per key head width, `u` per value width, `gamma` the chunk's
    // cumulative decay, one row a token.
    let mut chunk_w = Tensor::temporary(&[tokens, value_heads, key_dim], dtype);
    let mut chunk_u = Tensor::temporary(&[tokens, value_heads, value_dim], dtype);
    let mut chunk_gamma = Tensor::temporary(&[tokens, value_heads], DType::F32);
    let common = |name: &'static str| -> (&'static str, Value) {
        match name {
            "KEY_HEADS" => (name, Value::from(key_heads)),
            "VALUE_HEADS" => (name, Value::from(value_heads)),
            "KEY_DIM" => (name, Value::from(key_dim)),
            "VALUE_DIM" => (name, Value::from(value_dim)),
            "CHUNK" => (name, Value::from(CHUNK)),
            "DOT_MODE" => (name, Value::from(dot_mode)),
            "VALUE_ROWS" => (name, Value::from(value_rows)),
            _ => unreachable!("no common constant {name}"),
        }
    };

    let prepare = compute::module(
        rule_program("_gdn_chunk_prepare_kernel"),
        &[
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
            ("w_ptr", ptr(dtype)),
            ("u_ptr", ptr(dtype)),
            ("gamma_ptr", ptr_unaligned(DType::F32)),
            ("row_stride", I32_ARG),
            ("gate_stride", I32_ARG),
            ("recurrent_tokens", I32_ARG),
            common("KEY_HEADS"),
            common("VALUE_HEADS"),
            common("KEY_DIM"),
            common("VALUE_DIM"),
            common("CHUNK"),
            ("LEVELS", Value::from(levels)),
            ("FAST_TF32", Value::from(fast_tf32)),
            common("DOT_MODE"),
            ("num_warps", Value::Integer(8)),
        ],
    )?;
    compute::launch(
        &prepare,
        Grid::new([max_chunks, value_heads, rows]),
        &mut [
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
            Arg::Write(&mut chunk_w),
            Arg::Write(&mut chunk_u),
            Arg::Write(&mut chunk_gamma),
            Arg::from(row_stride),
            Arg::from(gate_stride),
            Arg::from(recurrent_tokens),
        ],
    )?;

    // A chunk slot a chunk of the step, and two a request for its partial chunks at either end.
    let chunk_slots = tokens / CHUNK + 2 * rows;
    if chunk_slots * value_heads <= CHUNK_STATE_SLOTS {
        let mut chunk_states =
            Tensor::temporary(&[chunk_slots, value_heads, key_dim, value_dim], dtype);
        // Size stage two's value block so active CTAs cover the device's multiprocessors: by heads
        // alone on long single-sequence steps, and by heads * rows on shorter batched steps.
        let sms = usize::try_from(compute::properties()?.multiprocessors)
            .unwrap_or(1)
            .max(1);
        let active_heads = if tokens >= CHUNK * 64 {
            value_heads
        } else {
            value_heads * rows
        };
        let state_block = [64_usize, 32, 16]
            .into_iter()
            .find(|&b| value_dim.is_multiple_of(b) && (value_dim / b) * active_heads >= sms)
            .unwrap_or(16)
            .min(value_dim);
        let state = compute::module(
            rule_program("_gdn_chunk_state_kernel"),
            &[
                ("key_ptr", ptr(dtype)),
                ("w_ptr", ptr(dtype)),
                ("u_ptr", ptr(dtype)),
                ("gamma_ptr", ptr_unaligned(DType::F32)),
                ("offsets_ptr", I32_PTR_UNALIGNED),
                ("queries_ptr", I32_PTR_UNALIGNED),
                ("seq_lens_ptr", I32_PTR_UNALIGNED),
                ("pages_ptr", I64_PTR_UNALIGNED),
                ("checkpoints_ptr", I32_PTR_UNALIGNED),
                ("checkpoint_pages_ptr", I64_PTR_UNALIGNED),
                ("state_ptr", ptr(state_dtype)),
                ("chunk_states_ptr", ptr(dtype)),
                ("row_stride", I32_ARG),
                ("recurrent_tokens", I32_ARG),
                common("KEY_HEADS"),
                common("VALUE_HEADS"),
                common("KEY_DIM"),
                common("VALUE_DIM"),
                ("BLOCK", Value::from(state_block)),
                common("CHUNK"),
                common("VALUE_ROWS"),
                common("DOT_MODE"),
                (
                    "num_warps",
                    Value::Integer(if state_block >= 64 { 8 } else { 4 }),
                ),
                ("num_stages", Value::Integer(3)),
            ],
        )?;
        compute::launch(
            &state,
            Grid::new([value_dim / state_block, value_heads, rows]),
            &mut [
                Arg::Read(a.key),
                Arg::Read(&chunk_w),
                Arg::Write(&mut chunk_u),
                Arg::Read(&chunk_gamma),
                Arg::Read(&field.offsets),
                Arg::Read(&field.queries),
                Arg::Read(&field.lengths),
                Arg::Read(&field.pages),
                Arg::Read(&field.checkpoints),
                Arg::Read(&field.checkpoint_pages),
                Arg::Write(&mut field.arena),
                Arg::Write(&mut chunk_states),
                Arg::from(row_stride),
                Arg::from(recurrent_tokens),
            ],
        )?;

        let out_block = value_dim.min(64);
        let output = compute::module(
            rule_program("_gdn_chunk_output_kernel"),
            &[
                ("query_ptr", ptr(dtype)),
                ("key_ptr", ptr(dtype)),
                ("v_new_ptr", ptr(dtype)),
                ("gamma_ptr", ptr_unaligned(DType::F32)),
                ("chunk_states_ptr", ptr(dtype)),
                ("offsets_ptr", I32_PTR_UNALIGNED),
                ("queries_ptr", I32_PTR_UNALIGNED),
                ("seq_lens_ptr", I32_PTR_UNALIGNED),
                ("pages_ptr", I64_PTR_UNALIGNED),
                ("out_ptr", ptr(dtype)),
                ("row_stride", I32_ARG),
                ("scale", F32_ARG),
                ("recurrent_tokens", I32_ARG),
                common("KEY_HEADS"),
                common("VALUE_HEADS"),
                common("KEY_DIM"),
                common("VALUE_DIM"),
                ("BLOCK", Value::from(out_block)),
                common("CHUNK"),
                common("DOT_MODE"),
                ("num_warps", Value::Integer(8)),
            ],
        )?;
        return compute::launch(
            &output,
            Grid::new([max_chunks * (value_dim / out_block), value_heads, rows]),
            &mut [
                Arg::Read(a.query),
                Arg::Read(a.key),
                Arg::Read(&chunk_u),
                Arg::Read(&chunk_gamma),
                Arg::Read(&chunk_states),
                Arg::Read(&field.offsets),
                Arg::Read(&field.queries),
                Arg::Read(&field.lengths),
                Arg::Read(&field.pages),
                Arg::Write(&mut *a.out),
                Arg::from(row_stride),
                Arg::from(scale),
                Arg::from(recurrent_tokens),
            ],
        );
    }

    let block = value_dim.min(RULE_BLOCK);
    let scan = compute::module(
        rule_program("_gdn_chunk_recurrence_kernel"),
        &[
            ("query_ptr", ptr(dtype)),
            ("key_ptr", ptr(dtype)),
            ("w_ptr", ptr(dtype)),
            ("u_ptr", ptr(dtype)),
            ("gamma_ptr", ptr_unaligned(DType::F32)),
            ("offsets_ptr", I32_PTR_UNALIGNED),
            ("queries_ptr", I32_PTR_UNALIGNED),
            ("seq_lens_ptr", I32_PTR_UNALIGNED),
            ("pages_ptr", I64_PTR_UNALIGNED),
            ("checkpoints_ptr", I32_PTR_UNALIGNED),
            ("checkpoint_pages_ptr", I64_PTR_UNALIGNED),
            ("state_ptr", ptr(state_dtype)),
            ("out_ptr", ptr(dtype)),
            ("row_stride", I32_ARG),
            ("scale", F32_ARG),
            ("recurrent_tokens", I32_ARG),
            common("KEY_HEADS"),
            common("VALUE_HEADS"),
            common("KEY_DIM"),
            common("VALUE_DIM"),
            ("BLOCK", Value::from(block)),
            common("CHUNK"),
            common("VALUE_ROWS"),
            common("DOT_MODE"),
            ("num_warps", Value::Integer(8)),
        ],
    )?;
    compute::launch(
        &scan,
        Grid::new([value_dim / block, value_heads, rows]),
        &mut [
            Arg::Read(a.query),
            Arg::Read(a.key),
            Arg::Read(&chunk_w),
            Arg::Read(&chunk_u),
            Arg::Read(&chunk_gamma),
            Arg::Read(&field.offsets),
            Arg::Read(&field.queries),
            Arg::Read(&field.lengths),
            Arg::Read(&field.pages),
            Arg::Read(&field.checkpoints),
            Arg::Read(&field.checkpoint_pages),
            Arg::Write(&mut field.arena),
            Arg::Write(&mut *a.out),
            Arg::from(row_stride),
            Arg::from(scale),
            Arg::from(recurrent_tokens),
        ],
    )
}

/// Causal depthwise 1-D convolution + gated delta rule + gated output RMS norm: runs PDL-overlapped
/// `BuiltinCausalConv1d` followed by the 8-warp `gdn_recurrent_norm_kernel` (one 256-thread CTA
/// covering all `V = 128` columns per `(head, request)` on the full `(1, VALUE_HEADS, rows)` grid)
/// on recurrent `KeyValue` steps, and delegates chunked prefill or other shapes to `GatedDeltaRule`
/// + `GatedRmsNorm`.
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

        // Single-kernel fused `causal_conv1d (WIDTH=4, SiLU) + gdn_recurrent + gated_rms_norm`
        // for recurrent `KeyValue` steps (`K=V=128`), eliminating 30 `causal_conv1d` launches and
        // `[tokens, channels]` HBM round-trips per step.
        if qkv_ok && z_ok && !value_rows && key_dim == 128 && value_dim == 128 && conv_width == 4 {
            let z_stride = a.gate.strides()[0];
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
            let chunked =
                per_token == 0 && matrices.span == 0 && matrices.page.is_multiple_of(CHUNK);
            // The CTAs of one key head form one thread-block cluster (the kernels' comments):
            // its value heads, each split over `cluster_v` CTAs, within the portable cluster
            // size.
            let group = value_heads / key_heads;
            if !chunked
                && group <= MAX_CLUSTER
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
                            Arg::from(i32::MAX as usize),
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
        if qkv_ok && z_ok && !value_rows && key_dim == 128 && value_dim == 128 {
            let z_stride = a.gate.strides()[0];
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
            let chunked =
                per_token == 0 && matrices.span == 0 && matrices.page.is_multiple_of(CHUNK);
            if !chunked && let Some(state_element) = state_element {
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
                        Arg::from(i32::MAX as usize),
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

        // Chunked prefill or non-specialized shapes: run gated delta rule then gated RMS norm.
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
