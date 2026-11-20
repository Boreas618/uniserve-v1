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

/// `causal_conv1d`'s Triton program.
const CAUSAL_CONV1D: Source = Source::Triton {
    files: &[File {
        path: "causal_conv1d.py",
        text: include_str!("causal_conv1d.py"),
    }],
    module: "causal_conv1d",
    kernel: "_causal_conv1d_kernel",
};

/// `gated_delta_rule`'s Triton program: both forms, the chunk compiled in.
const GATED_DELTA_RULE: Source = Source::Triton {
    files: &[File {
        path: "gated_delta_rule.py",
        text: include_str!("gated_delta_rule.py"),
    }],
    module: "gated_delta_rule",
    kernel: "_gated_delta_rule_kernel",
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

        let (token_blocks, per_token) =
            token_blocks_operand(args.token_blocks.as_ref(), &args.rows);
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

        let (token_blocks, per_token) =
            token_blocks_operand(args.token_blocks.as_ref(), &args.rows);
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
