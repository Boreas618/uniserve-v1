//! The kernels of `ops::recurrent`'s operators: the short causal convolution, one Triton program a
//! block of channels of a row, and the gated delta rule, one Triton program a block of value
//! columns of one head of a row, in its recurrent form or its chunked form.
//!
//! Both programs address a row's state as a block of the field's view of the cache's pool, at
//! `block · frame_elements` of a `[frames, frame_elements]` view: a convolution of any dilation,
//! with or without its SiLU, over a window that is its history, and a rule over states of key rows
//! or of value rows.

use ops::compute::{self, Arg, File, Source, Value};
use ops::recurrent::{
    CausalConv1d, CausalConv1dArgs, Form, GatedDeltaRule, GatedDeltaRuleArgs, RowColumns, StateAxes,
};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

/// `causal_conv1d`'s Triton program (fallback for non-CUDA targets or unusual widths).
const CAUSAL_CONV1D: Source = Source::Triton {
    files: &[File {
        path: "causal_conv1d.py",
        text: include_str!("causal_conv1d.py"),
    }],
    module: "causal_conv1d",
    kernel: "_causal_conv1d_kernel",
};

/// Native sm_100a CUDA `causal_conv1d` kernels (single-pass register ring buffer + token-parallel prefill).
const CAUSAL_CONV1D_CUDA: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("causal_conv1d_build.py"),
        },
        File {
            path: "causal_conv1d_cuda.cu",
            text: include_str!("causal_conv1d_cuda.cu"),
        },
    ],
    module: "build",
};

/// `gated_delta_rule`'s Triton programs: 2-stage parallel chunked prefill + single-kernel fallback.
const GATED_DELTA_RULE: Source = Source::Triton {
    files: &[File {
        path: "gated_delta_rule.py",
        text: include_str!("gated_delta_rule.py"),
    }],
    module: "gated_delta_rule",
    kernel: "_gated_delta_rule_kernel",
};

const GDN_CHUNK_PREPARE: Source = Source::Triton {
    files: &[File {
        path: "gated_delta_rule.py",
        text: include_str!("gated_delta_rule.py"),
    }],
    module: "gated_delta_rule",
    kernel: "_gdn_chunk_prepare_kernel",
};

const GDN_CHUNK_RECURRENCE: Source = Source::Triton {
    files: &[File {
        path: "gated_delta_rule.py",
        text: include_str!("gated_delta_rule.py"),
    }],
    module: "gated_delta_rule",
    kernel: "_gdn_chunk_recurrence_kernel",
};

const GDN_CHUNK_STATE: Source = Source::Triton {
    files: &[File {
        path: "gated_delta_rule.py",
        text: include_str!("gated_delta_rule.py"),
    }],
    module: "gated_delta_rule",
    kernel: "_gdn_chunk_state_kernel",
};

const GDN_CHUNK_OUTPUT: Source = Source::Triton {
    files: &[File {
        path: "gated_delta_rule.py",
        text: include_str!("gated_delta_rule.py"),
    }],
    module: "gated_delta_rule",
    kernel: "_gdn_chunk_output_kernel",
};

/// Native sm_100a CUDA recurrent `gated_delta_rule` kernels (zero-spill, both KeyValue and ValueKey).
const GATED_DELTA_RULE_CUDA: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("gdn_cuda_build.py"),
        },
        File {
            path: "gdn_cuda.cu",
            text: include_str!("gdn_cuda.cu"),
        },
    ],
    module: "build",
};

/// The most channels one `causal_conv1d` program covers.
const CONV_BLOCK: u64 = 256;

/// The tokens one `causal_conv1d` program traverses at a time: a tile of rows for every tap's loads.
const CONV_TOKENS: u64 = 16;

/// The most value columns one `gated_delta_rule` program owns of a head's state. A chunk's
/// products hold their accumulators in tensor memory, two chunk-square sites and four
/// block-wide ones, `2 · 64 + 4 · 64 = 384` of a multiprocessor's 512 columns.
const RULE_BLOCK: u64 = 64;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<CausalConv1d, _>(crate::PACKAGE, "", CausalConv1dTriton);
    registry.kernel::<GatedDeltaRule, _>(crate::PACKAGE, "", GatedDeltaRuleTriton);
}

/// The rows of a batch, its five columns checked against each other.
fn batch_rows(operator: &'static str, rows: &RowColumns) -> Result<u64> {
    rows.seq_lens.require_rank(operator, 1)?;
    let count = rows.seq_lens.dim(0);
    for (name, view, length) in [
        ("query_offsets", &rows.query_offsets, count + 1),
        ("seq_lens", &rows.seq_lens, count),
        ("blocks", &rows.blocks, count),
        ("checkpoints", &rows.checkpoints, count),
        ("checkpoint_blocks", &rows.checkpoint_blocks, count),
    ] {
        view.require_shape(operator, &[length])
            .and_then(|()| view.require_row(operator, DType::U32, length))
            .map_err(|error| Error::argument(operator, format!("{name}: {error}")))?;
    }
    if count == 0 {
        return Err(Error::argument(
            operator,
            "a batch of no rows has no state to advance".to_owned(),
        ));
    }
    Ok(count)
}

/// Checks that `state` is a field's view of the pool, `[frames, frame_elements]` of `dtype`,
/// contiguous, whose blocks each hold `elements` elements of one state, and returns the block
/// stride, `frame_elements`.
fn state_view(operator: &'static str, state: &Operand, dtype: DType, elements: u64) -> Result<u64> {
    let refuse = |problem: String| Error::argument(operator, format!("the state view {problem}"));
    if state.dtype != dtype {
        return Err(refuse(format!(
            "holds {}, not {}",
            ops::abi::name(state.dtype),
            ops::abi::name(dtype)
        )));
    }
    if state.rank() != 2 || !state.is_row_major() {
        return Err(refuse(format!(
            "is {:?}, a contiguous [frames, frame_elements] expected",
            state.dims()
        )));
    }
    let (frames, stride) = (state.dim(0), state.dim(1));
    // A block's state runs over the frames from its first: the view holds at least one.
    if stride == 0 || frames * stride < elements {
        return Err(refuse(format!(
            "of {frames} frames of {stride} elements holds no state of {elements} elements"
        )));
    }
    Ok(stride)
}

/// The token blocks operand of a launch and the flag the program tests: the column, or the blocks
/// column itself and a cleared flag when the batch keeps no state after each token, which the
/// program then never reads.
fn token_blocks_operand<'a>(
    token_blocks: Option<&'a Operand>,
    rows: &'a RowColumns,
) -> (&'a Operand, i32) {
    match token_blocks {
        Some(token_blocks) => (token_blocks, 1),
        None => (&rows.blocks, 0),
    }
}

/// Checks that the token blocks column, when the batch keeps one, names a block for each of its
/// `tokens`.
fn check_token_blocks(
    operator: &'static str,
    token_blocks: Option<&Operand>,
    tokens: u64,
) -> Result<()> {
    let Some(token_blocks) = token_blocks else {
        return Ok(());
    };
    token_blocks
        .require_shape(operator, &[tokens])
        .and_then(|()| token_blocks.require_row(operator, DType::U32, tokens))
        .map_err(|error| Error::argument(operator, format!("token_blocks: {error}")))
}

/// `causal_conv1d` on its Triton program: the convolution of any dilation, with or without its
/// SiLU, over a block's last inputs.
struct CausalConv1dTriton;

impl Kernel<CausalConv1d> for CausalConv1dTriton {
    fn launch(&self, args: CausalConv1dArgs) -> Result<()> {
        const NAME: &str = "causal_conv1d";

        let dtype = args.x.dtype;
        args.x.require_rank(NAME, 2)?;
        args.weight.require_rank(NAME, 2)?;
        let tokens = args.x.dim(0);
        let channels = args.x.last();
        let width = args.weight.last();
        if width < 2 || channels == 0 || args.dilation == 0 {
            return Err(Error::argument(
                NAME,
                format!(
                    "a convolution of {width} taps {} inputs apart over {channels} channels keeps \
                     no state",
                    args.dilation
                ),
            ));
        }
        if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(Error::argument(
                NAME,
                format!("{} inputs are not convolved", ops::abi::name(dtype)),
            ));
        }
        let rows = batch_rows(NAME, &args.rows)?;

        args.x.require_row(NAME, dtype, channels)?;
        args.out.require_shape(NAME, &[tokens, channels])?;
        args.out.require_row(NAME, dtype, channels)?;
        if !args.out.is_row_major() {
            return Err(Error::argument(
                NAME,
                "the output is not contiguous".to_owned(),
            ));
        }
        args.weight.require_shape(NAME, &[channels, width])?;
        args.weight.require_row(NAME, dtype, width)?;

        // A block's window is the history, `(K − 1) · dilation` inputs.
        let history = (width - 1) * u64::from(args.dilation);
        let block_stride = state_view(NAME, &args.state, dtype, history * channels)?;
        check_token_blocks(NAME, args.token_blocks.as_ref(), tokens)?;
        let row_stride = args.x.stride(0);
        if row_stride > i32::MAX as u64 || tokens * channels > i32::MAX as u64 {
            return Err(Error::argument(
                NAME,
                "the inputs span more elements than the kernel's 32-bit rows address".to_owned(),
            ));
        }

        let (token_blocks, per_token) =
            token_blocks_operand(args.token_blocks.as_ref(), &args.rows);

        // Prefer native sm_100a CUDA kernels when the target is a CUDA device and history fits in
        // registers (covers Qwen3.6 WIDTH=4 DILATION=1 and PLE WIDTH=4 DILATION=3).
        if history <= 16
            && let Some(dtype_name) = match dtype {
                DType::F32 => Some("fp32"),
                DType::BF16 => Some("bf16"),
                DType::F16 => Some("fp16"),
                _ => None,
            }
        {
            if per_token == 0 && tokens > rows.saturating_mul(64) {
                let out_mod = compute::module(
                    &CAUSAL_CONV1D_CUDA,
                    &[
                        ("dtype", Value::of(dtype_name)),
                        ("WIDTH", width.into()),
                        ("DILATION", u64::from(args.dilation).into()),
                        ("ACTIVATION", args.activation.into()),
                        ("KERNEL", "causal_conv1d_prefill_out".into()),
                    ],
                )?;
                compute::launch(
                    &out_mod,
                    LaunchGrid::new([channels.div_ceil(128), tokens.div_ceil(64), 1])?,
                    &mut [
                        Arg::Read(&args.x),
                        Arg::Read(&args.weight),
                        Arg::Write(&args.out),
                        Arg::Read(&args.rows.query_offsets),
                        Arg::Read(&args.rows.seq_lens),
                        Arg::Read(&args.rows.blocks),
                        Arg::Read(&args.state),
                        Arg::I32(channels as i32),
                        Arg::I32(row_stride as i32),
                        Arg::I64(block_stride as i64),
                        Arg::I32(rows as i32),
                        Arg::I32(tokens as i32),
                    ],
                )?;
                let state_mod = compute::module(
                    &CAUSAL_CONV1D_CUDA,
                    &[
                        ("dtype", Value::of(dtype_name)),
                        ("WIDTH", width.into()),
                        ("DILATION", u64::from(args.dilation).into()),
                        ("ACTIVATION", args.activation.into()),
                        ("KERNEL", "causal_conv1d_prefill_state".into()),
                    ],
                )?;
                return compute::launch(
                    &state_mod,
                    LaunchGrid::new([channels.div_ceil(256), rows, 1])?,
                    &mut [
                        Arg::Read(&args.x),
                        Arg::Read(&args.rows.query_offsets),
                        Arg::Read(&args.rows.seq_lens),
                        Arg::Read(&args.rows.blocks),
                        Arg::Read(&args.rows.checkpoints),
                        Arg::Read(&args.rows.checkpoint_blocks),
                        Arg::Write(&args.state),
                        Arg::I32(channels as i32),
                        Arg::I32(row_stride as i32),
                        Arg::I64(block_stride as i64),
                    ],
                );
            }

            let short_mod = compute::module(
                &CAUSAL_CONV1D_CUDA,
                &[
                    ("dtype", Value::of(dtype_name)),
                    ("WIDTH", width.into()),
                    ("DILATION", u64::from(args.dilation).into()),
                    ("ACTIVATION", args.activation.into()),
                    ("KERNEL", "causal_conv1d_short".into()),
                ],
            )?;
            return compute::launch(
                &short_mod,
                LaunchGrid::new([channels.div_ceil(256), rows, 1])?,
                &mut [
                    Arg::Read(&args.x),
                    Arg::Read(&args.weight),
                    Arg::Write(&args.out),
                    Arg::Read(&args.rows.query_offsets),
                    Arg::Read(&args.rows.seq_lens),
                    Arg::Read(&args.rows.blocks),
                    Arg::Read(&args.rows.checkpoints),
                    Arg::Read(&args.rows.checkpoint_blocks),
                    Arg::Read(token_blocks),
                    Arg::Write(&args.state),
                    Arg::I32(channels as i32),
                    Arg::I32(row_stride as i32),
                    Arg::I64(block_stride as i64),
                    Arg::I32(per_token),
                ],
            );
        }

        // The tensors read and written in whole channel rows are aligned; the taps, read at a
        // stride of `width`, are not. `KEPT` is the history rounded up to a power of two, the
        // lanes of one state tile; the program derives the history from the width and the
        // dilation.
        let block = channels.next_power_of_two().min(CONV_BLOCK);
        let module = compute::module(
            &CAUSAL_CONV1D,
            &[
                ("x_ptr", pointer(dtype, true)),
                ("weight_ptr", pointer(dtype, false)),
                ("out_ptr", pointer(dtype, true)),
                ("offsets_ptr", Value::of("*i32")),
                ("seq_lens_ptr", Value::of("*i32")),
                ("blocks_ptr", Value::of("*i32")),
                ("checkpoints_ptr", Value::of("*i32")),
                ("checkpoint_blocks_ptr", Value::of("*i32")),
                ("token_blocks_ptr", Value::of("*i32")),
                ("state_ptr", pointer(dtype, true)),
                ("x_row_stride", Value::of("i32")),
                ("block_stride", Value::of("i64")),
                ("per_token", Value::of("i32")),
                ("CHANNELS", channels.into()),
                ("WIDTH", width.into()),
                ("DILATION", u64::from(args.dilation).into()),
                ("ACTIVATION", args.activation.into()),
                ("KEPT", history.next_power_of_two().into()),
                ("BLOCK", block.into()),
                ("TOKENS", CONV_TOKENS.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::new([channels.div_ceil(block), rows, 1])?,
            &mut [
                Arg::Read(&args.x),
                Arg::Read(&args.weight),
                Arg::Write(&args.out),
                Arg::Read(&args.rows.query_offsets),
                Arg::Read(&args.rows.seq_lens),
                Arg::Read(&args.rows.blocks),
                Arg::Read(&args.rows.checkpoints),
                Arg::Read(&args.rows.checkpoint_blocks),
                Arg::Read(token_blocks),
                Arg::Write(&args.state),
                Arg::I32(row_stride as i32),
                Arg::I64(block_stride as i64),
                Arg::I32(per_token),
            ],
        )
    }
}

/// `gated_delta_rule` on its Triton program, over states of key rows or of value rows in blocks of
/// the pool.
struct GatedDeltaRuleTriton;

impl Kernel<GatedDeltaRule> for GatedDeltaRuleTriton {
    fn launch(&self, args: GatedDeltaRuleArgs) -> Result<()> {
        const NAME: &str = "gated_delta_rule";

        let dtype = args.query.dtype;
        if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(Error::argument(
                NAME,
                format!("{} activations are not read", ops::abi::name(dtype)),
            ));
        }
        args.query.require_rank(NAME, 3)?;
        args.value.require_rank(NAME, 3)?;
        let tokens = args.query.dim(0);
        let (key_heads, key_dim) = (args.query.dim(1), args.query.dim(2));
        let (value_heads, value_dim) = (args.value.dim(1), args.value.dim(2));
        // The head widths and the value block are `tl.arange` and `tl.dot` extents, which the
        // program's compilation holds to powers of two of at least sixteen.
        let block = value_dim.min(RULE_BLOCK);
        if key_heads == 0
            || value_heads == 0
            || !value_heads.is_multiple_of(key_heads)
            || key_dim == 0
            || value_dim == 0
            || !value_dim.is_multiple_of(block)
        {
            return Err(Error::argument(
                NAME,
                format!(
                    "{value_heads} value heads of {value_dim} over {key_heads} key heads of \
                     {key_dim}, in blocks of {block}"
                ),
            ));
        }
        let rows = batch_rows(NAME, &args.rows)?;

        let row_stride = args.query.stride(0);
        for (name, view, heads, dim) in [
            ("query", &args.query, key_heads, key_dim),
            ("key", &args.key, key_heads, key_dim),
            ("value", &args.value, value_heads, value_dim),
        ] {
            view.require_shape(NAME, &[tokens, heads, dim])
                .and_then(|()| view.require_row(NAME, dtype, dim))
                .map_err(|error| Error::argument(NAME, format!("{name}: {error}")))?;
            if view.stride(1) != dim || view.stride(0) != row_stride {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "the {name} heads are {:?} apart, [{row_stride}, {dim}, 1] expected",
                        view.strides()
                    ),
                ));
            }
        }
        let gate_stride = args.a.stride(0);
        for (name, view) in [("a", &args.a), ("b", &args.b)] {
            view.require_shape(NAME, &[tokens, value_heads])
                .and_then(|()| view.require_row(NAME, dtype, value_heads))
                .map_err(|error| Error::argument(NAME, format!("{name}: {error}")))?;
            if view.stride(0) != gate_stride {
                return Err(Error::argument(
                    NAME,
                    "the a and b rows are not one stride apart".to_owned(),
                ));
            }
        }
        for (name, view) in [("A_log", &args.a_log), ("dt_bias", &args.dt_bias)] {
            view.require_shape(NAME, &[value_heads])
                .and_then(|()| view.require_row(NAME, dtype, value_heads))
                .map_err(|error| Error::argument(NAME, format!("{name}: {error}")))?;
        }
        args.out
            .require_shape(NAME, &[tokens, value_heads, value_dim])?;
        args.out.require_row(NAME, dtype, value_dim)?;
        if !args.out.is_row_major() {
            return Err(Error::argument(
                NAME,
                "the output is not contiguous".to_owned(),
            ));
        }

        let dims = match args.axes {
            StateAxes::KeyValue => [value_heads, key_dim, value_dim],
            StateAxes::ValueKey => [value_heads, value_dim, key_dim],
        };
        let block_stride = state_view(NAME, &args.state, DType::F32, dims.iter().product())?;
        if args.token_blocks.is_some() && args.form != Form::Recurrent {
            return Err(Error::argument(
                NAME,
                "the chunked rule holds no state between its tokens, so it keeps none after each"
                    .to_owned(),
            ));
        }
        check_token_blocks(NAME, args.token_blocks.as_ref(), tokens)?;
        if row_stride * tokens > i32::MAX as u64 || gate_stride * tokens > i32::MAX as u64 {
            return Err(Error::argument(
                NAME,
                "the inputs span more elements than the kernel's 32-bit rows address".to_owned(),
            ));
        }

        // A chunk of one is the recurrent form; a chunk's tiles (its state, its keys, its
        // triangular solve, whose doubling levels are log2 of the chunk) need the wider warp set.
        let chunk = match args.form {
            Form::Recurrent => 1,
            Form::Chunked => u64::from(ops::recurrent::DELTA_RULE_CHUNK),
        };
        // The query is scaled by the inverse square root of its width before it reads the state.
        let scale = (key_dim as f64).sqrt().recip() as f32;
        let (token_blocks, per_token) =
            token_blocks_operand(args.token_blocks.as_ref(), &args.rows);

        // Native sm_100a CUDA kernel for recurrent decode/verify (KEY_DIM == 128, VALUE_DIM % 32 == 0).
        // Selects TILE_V dynamically so small batches saturate all 148 SMs without spilling registers.
        if args.form == Form::Recurrent
            && key_dim == 128
            && value_dim.is_multiple_of(32)
            && let Some(dtype_name) = match dtype {
                DType::F32 => Some("fp32"),
                DType::BF16 => Some("bf16"),
                DType::F16 => Some("fp16"),
                _ => None,
            }
        {
            let pairs = rows.saturating_mul(value_heads);
            let tile_v: u64 = if pairs <= 16 {
                8
            } else if pairs <= 64 {
                16
            } else {
                32
            };
            let module = compute::module(
                &GATED_DELTA_RULE_CUDA,
                &[
                    ("dtype", Value::of(dtype_name)),
                    ("KEY_HEADS", key_heads.into()),
                    ("VALUE_HEADS", value_heads.into()),
                    ("KEY_DIM", key_dim.into()),
                    ("VALUE_DIM", value_dim.into()),
                    ("TILE_V", tile_v.into()),
                    ("VALUE_ROWS", (args.axes == StateAxes::ValueKey).into()),
                ],
            )?;
            return compute::launch(
                &module,
                LaunchGrid::new([value_dim / tile_v, value_heads, rows])?,
                &mut [
                    Arg::Read(&args.query),
                    Arg::Read(&args.key),
                    Arg::Read(&args.value),
                    Arg::Read(&args.a),
                    Arg::Read(&args.b),
                    Arg::Read(&args.a_log),
                    Arg::Read(&args.dt_bias),
                    Arg::Read(&args.rows.query_offsets),
                    Arg::Read(&args.rows.seq_lens),
                    Arg::Read(&args.rows.blocks),
                    Arg::Read(&args.rows.checkpoints),
                    Arg::Read(&args.rows.checkpoint_blocks),
                    Arg::Read(token_blocks),
                    Arg::Write(&args.state),
                    Arg::Write(&args.out),
                    Arg::I32(row_stride as i32),
                    Arg::I32(gate_stride as i32),
                    Arg::I64(block_stride as i64),
                    Arg::F32(scale),
                    Arg::I32(per_token),
                ],
            );
        }

        // 2-stage parallel chunked prefill: Stage 1 solves all chunks' triangular inversions and
        // WY factors in parallel across all SMs; Stage 2 runs a 5-matmul state scan per chunk.
        if args.form == Form::Chunked
            && let (Some(chunk_w), Some(chunk_u), Some(chunk_gamma)) = (
                args.chunk_w.as_ref(),
                args.chunk_u.as_ref(),
                args.chunk_gamma.as_ref(),
            )
        {
            let fast_tf32 = dtype != DType::F32;
            let dot_mode: u64 = match dtype {
                DType::BF16 => 1,
                DType::F16 => 2,
                _ => 0,
            };
            let max_chunks = tokens.div_ceil(chunk) + 1;
            let prep_mod = compute::module(
                &GDN_CHUNK_PREPARE,
                &[
                    ("key_ptr", pointer(dtype, true)),
                    ("value_ptr", pointer(dtype, true)),
                    ("a_ptr", pointer(dtype, false)),
                    ("b_ptr", pointer(dtype, false)),
                    ("a_log_ptr", pointer(dtype, false)),
                    ("dt_bias_ptr", pointer(dtype, false)),
                    ("offsets_ptr", Value::of("*i32")),
                    ("seq_lens_ptr", Value::of("*i32")),
                    ("blocks_ptr", Value::of("*i32")),
                    ("w_ptr", pointer(chunk_w.dtype, true)),
                    ("u_ptr", pointer(chunk_u.dtype, true)),
                    ("gamma_ptr", pointer(DType::F32, false)),
                    ("row_stride", Value::of("i32")),
                    ("gate_stride", Value::of("i32")),
                    ("KEY_HEADS", key_heads.into()),
                    ("VALUE_HEADS", value_heads.into()),
                    ("KEY_DIM", key_dim.into()),
                    ("VALUE_DIM", value_dim.into()),
                    ("CHUNK", chunk.into()),
                    ("LEVELS", u64::from(chunk.trailing_zeros()).into()),
                    ("FAST_TF32", fast_tf32.into()),
                    ("DOT_MODE", dot_mode.into()),
                    ("num_warps", 8_i64.into()),
                ],
            )?;
            compute::launch(
                &prep_mod,
                LaunchGrid::new([max_chunks, value_heads, rows])?,
                &mut [
                    Arg::Read(&args.key),
                    Arg::Read(&args.value),
                    Arg::Read(&args.a),
                    Arg::Read(&args.b),
                    Arg::Read(&args.a_log),
                    Arg::Read(&args.dt_bias),
                    Arg::Read(&args.rows.query_offsets),
                    Arg::Read(&args.rows.seq_lens),
                    Arg::Read(&args.rows.blocks),
                    Arg::Write(chunk_w),
                    Arg::Write(chunk_u),
                    Arg::Write(chunk_gamma),
                    Arg::I32(row_stride as i32),
                    Arg::I32(gate_stride as i32),
                ],
            )?;

            if let Some(chunk_states) = args.chunk_states.as_ref() {
                // Size Stage-2's V-block to saturate Blackwell SMs across TP1 (32 heads) and TP4
                // (8 heads) during long chunked prefill: CUDA-graph prefill buckets pad `rows`
                // (inactive rows exit on `block_id < 0`), so for `tokens >= 4096` choose by
                // `value_heads` directly to keep 64–128 active CTAs on single-sequence 128K prefill.
                let active_heads = if tokens >= 4096 {
                    value_heads
                } else {
                    value_heads.saturating_mul(rows)
                };
                let state_block = if active_heads <= 8 && value_dim.is_multiple_of(16) {
                    value_dim.min(16)
                } else if active_heads <= 32 && value_dim.is_multiple_of(32) {
                    value_dim.min(32)
                } else {
                    value_dim.min(64)
                };
                let out_block = value_dim.min(64);
                let state_mod = compute::module(
                    &GDN_CHUNK_STATE,
                    &[
                        ("key_ptr", pointer(dtype, true)),
                        ("w_ptr", pointer(chunk_w.dtype, true)),
                        ("u_ptr", pointer(chunk_u.dtype, true)),
                        ("gamma_ptr", pointer(DType::F32, false)),
                        ("offsets_ptr", Value::of("*i32")),
                        ("seq_lens_ptr", Value::of("*i32")),
                        ("blocks_ptr", Value::of("*i32")),
                        ("checkpoints_ptr", Value::of("*i32")),
                        ("checkpoint_blocks_ptr", Value::of("*i32")),
                        ("state_ptr", pointer(DType::F32, true)),
                        ("chunk_states_ptr", pointer(chunk_states.dtype, true)),
                        ("row_stride", Value::of("i32")),
                        ("block_stride", Value::of("i64")),
                        ("KEY_HEADS", key_heads.into()),
                        ("VALUE_HEADS", value_heads.into()),
                        ("KEY_DIM", key_dim.into()),
                        ("VALUE_DIM", value_dim.into()),
                        ("BLOCK", state_block.into()),
                        ("CHUNK", chunk.into()),
                        ("VALUE_ROWS", (args.axes == StateAxes::ValueKey).into()),
                        ("DOT_MODE", dot_mode.into()),
                        (
                            "num_warps",
                            if state_block >= 64 { 8_i64 } else { 4_i64 }.into(),
                        ),
                        ("num_stages", 3_i64.into()),
                    ],
                )?;
                compute::launch(
                    &state_mod,
                    LaunchGrid::new([value_dim / state_block, value_heads, rows])?,
                    &mut [
                        Arg::Read(&args.key),
                        Arg::Read(chunk_w),
                        Arg::Write(chunk_u),
                        Arg::Read(chunk_gamma),
                        Arg::Read(&args.rows.query_offsets),
                        Arg::Read(&args.rows.seq_lens),
                        Arg::Read(&args.rows.blocks),
                        Arg::Read(&args.rows.checkpoints),
                        Arg::Read(&args.rows.checkpoint_blocks),
                        Arg::Write(&args.state),
                        Arg::Write(chunk_states),
                        Arg::I32(row_stride as i32),
                        Arg::I64(block_stride as i64),
                    ],
                )?;

                let out_mod = compute::module(
                    &GDN_CHUNK_OUTPUT,
                    &[
                        ("query_ptr", pointer(dtype, true)),
                        ("key_ptr", pointer(dtype, true)),
                        ("v_new_ptr", pointer(chunk_u.dtype, true)),
                        ("gamma_ptr", pointer(DType::F32, false)),
                        ("chunk_states_ptr", pointer(chunk_states.dtype, true)),
                        ("offsets_ptr", Value::of("*i32")),
                        ("seq_lens_ptr", Value::of("*i32")),
                        ("blocks_ptr", Value::of("*i32")),
                        ("out_ptr", pointer(dtype, true)),
                        ("row_stride", Value::of("i32")),
                        ("scale", Value::of("fp32")),
                        ("KEY_HEADS", key_heads.into()),
                        ("VALUE_HEADS", value_heads.into()),
                        ("KEY_DIM", key_dim.into()),
                        ("VALUE_DIM", value_dim.into()),
                        ("BLOCK", out_block.into()),
                        ("CHUNK", chunk.into()),
                        ("DOT_MODE", dot_mode.into()),
                        ("num_warps", 8_i64.into()),
                    ],
                )?;
                return compute::launch(
                    &out_mod,
                    LaunchGrid::new([max_chunks * (value_dim / out_block), value_heads, rows])?,
                    &mut [
                        Arg::Read(&args.query),
                        Arg::Read(&args.key),
                        Arg::Read(chunk_u),
                        Arg::Read(chunk_gamma),
                        Arg::Read(chunk_states),
                        Arg::Read(&args.rows.query_offsets),
                        Arg::Read(&args.rows.seq_lens),
                        Arg::Read(&args.rows.blocks),
                        Arg::Write(&args.out),
                        Arg::I32(row_stride as i32),
                        Arg::F32(scale),
                    ],
                );
            }

            let scan_mod = compute::module(
                &GDN_CHUNK_RECURRENCE,
                &[
                    ("query_ptr", pointer(dtype, true)),
                    ("key_ptr", pointer(dtype, true)),
                    ("w_ptr", pointer(chunk_w.dtype, true)),
                    ("u_ptr", pointer(chunk_u.dtype, true)),
                    ("gamma_ptr", pointer(DType::F32, false)),
                    ("offsets_ptr", Value::of("*i32")),
                    ("seq_lens_ptr", Value::of("*i32")),
                    ("blocks_ptr", Value::of("*i32")),
                    ("checkpoints_ptr", Value::of("*i32")),
                    ("checkpoint_blocks_ptr", Value::of("*i32")),
                    ("state_ptr", pointer(DType::F32, true)),
                    ("out_ptr", pointer(dtype, true)),
                    ("row_stride", Value::of("i32")),
                    ("block_stride", Value::of("i64")),
                    ("scale", Value::of("fp32")),
                    ("KEY_HEADS", key_heads.into()),
                    ("VALUE_HEADS", value_heads.into()),
                    ("KEY_DIM", key_dim.into()),
                    ("VALUE_DIM", value_dim.into()),
                    ("BLOCK", block.into()),
                    ("CHUNK", chunk.into()),
                    ("VALUE_ROWS", (args.axes == StateAxes::ValueKey).into()),
                    ("DOT_MODE", dot_mode.into()),
                    ("num_warps", 8_i64.into()),
                ],
            )?;
            return compute::launch(
                &scan_mod,
                LaunchGrid::new([value_dim / block, value_heads, rows])?,
                &mut [
                    Arg::Read(&args.query),
                    Arg::Read(&args.key),
                    Arg::Read(chunk_w),
                    Arg::Read(chunk_u),
                    Arg::Read(chunk_gamma),
                    Arg::Read(&args.rows.query_offsets),
                    Arg::Read(&args.rows.seq_lens),
                    Arg::Read(&args.rows.blocks),
                    Arg::Read(&args.rows.checkpoints),
                    Arg::Read(&args.rows.checkpoint_blocks),
                    Arg::Write(&args.state),
                    Arg::Write(&args.out),
                    Arg::I32(row_stride as i32),
                    Arg::I64(block_stride as i64),
                    Arg::F32(scale),
                ],
            );
        }

        let module = compute::module(
            &GATED_DELTA_RULE,
            &[
                ("query_ptr", pointer(dtype, true)),
                ("key_ptr", pointer(dtype, true)),
                ("value_ptr", pointer(dtype, true)),
                ("a_ptr", pointer(dtype, false)),
                ("b_ptr", pointer(dtype, false)),
                ("a_log_ptr", pointer(dtype, false)),
                ("dt_bias_ptr", pointer(dtype, false)),
                ("offsets_ptr", Value::of("*i32")),
                ("seq_lens_ptr", Value::of("*i32")),
                ("blocks_ptr", Value::of("*i32")),
                ("checkpoints_ptr", Value::of("*i32")),
                ("checkpoint_blocks_ptr", Value::of("*i32")),
                ("token_blocks_ptr", Value::of("*i32")),
                ("state_ptr", pointer(DType::F32, true)),
                ("out_ptr", pointer(dtype, true)),
                ("row_stride", Value::of("i32")),
                ("gate_stride", Value::of("i32")),
                ("block_stride", Value::of("i64")),
                ("scale", Value::of("fp32")),
                ("per_token", Value::of("i32")),
                ("KEY_HEADS", key_heads.into()),
                ("VALUE_HEADS", value_heads.into()),
                ("KEY_DIM", key_dim.into()),
                ("VALUE_DIM", value_dim.into()),
                ("BLOCK", block.into()),
                ("CHUNK", chunk.into()),
                ("LEVELS", u64::from(chunk.trailing_zeros()).into()),
                ("VALUE_ROWS", (args.axes == StateAxes::ValueKey).into()),
                ("num_warps", (if chunk >= 2 { 8_i64 } else { 4 }).into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::new([value_dim / block, value_heads, rows])?,
            &mut [
                Arg::Read(&args.query),
                Arg::Read(&args.key),
                Arg::Read(&args.value),
                Arg::Read(&args.a),
                Arg::Read(&args.b),
                Arg::Read(&args.a_log),
                Arg::Read(&args.dt_bias),
                Arg::Read(&args.rows.query_offsets),
                Arg::Read(&args.rows.seq_lens),
                Arg::Read(&args.rows.blocks),
                Arg::Read(&args.rows.checkpoints),
                Arg::Read(&args.rows.checkpoint_blocks),
                Arg::Read(token_blocks),
                Arg::Write(&args.state),
                Arg::Write(&args.out),
                Arg::I32(row_stride as i32),
                Arg::I32(gate_stride as i32),
                Arg::I64(block_stride as i64),
                Arg::F32(scale),
                Arg::I32(per_token),
            ],
        )
    }
}
