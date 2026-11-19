//! The kernels of `ops::recurrent`'s operators: the short causal convolution, one Triton program a
//! block of channels of a row, and the gated delta rule, one Triton program a block of value
//! columns of one head of a row, in its recurrent form or its chunked form.
//!
//! Both programs keep one slot per request: a convolution of any dilation, with or without its
//! SiLU, over a window that is its history, and a rule over states of key rows or of value rows. A
//! call of a deployment whose requests own several slots is refused here; a package covers it by
//! registering a kernel at the operator.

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

/// The rows of a batch, its four columns checked against each other.
fn batch_rows(operator: &'static str, rows: &RowColumns) -> Result<u64> {
    rows.seq_lens.require_rank(operator, 1)?;
    let count = rows.seq_lens.dim(0);
    for (name, view, length) in [
        ("query_offsets", &rows.query_offsets, count + 1),
        ("seq_lens", &rows.seq_lens, count),
        ("slots", &rows.slots, count),
        ("checkpoints", &rows.checkpoints, count),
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

/// Checks that `buffer` is `[slots, dims…]` of `dtype`, contiguous, and returns its slot count.
fn buffer(
    operator: &'static str,
    name: &str,
    buffer: &Operand,
    dtype: DType,
    dims: &[u64],
) -> Result<u64> {
    let refuse =
        |problem: String| Error::argument(operator, format!("the {name} buffer {problem}"));
    if buffer.dtype != dtype {
        return Err(refuse(format!(
            "holds {}, not {}",
            ops::abi::name(buffer.dtype),
            ops::abi::name(dtype)
        )));
    }
    let slot_dims = buffer.dims().iter().skip(1).map(|&dim| dim as u64);
    if buffer.rank() != dims.len() + 1 || !slot_dims.eq(dims.iter().copied()) {
        return Err(refuse(format!(
            "is {:?}, [slots, {dims:?}] expected",
            buffer.dims()
        )));
    }
    if !buffer.is_row_major() {
        return Err(refuse("is not contiguous".to_owned()));
    }
    Ok(buffer.dim(0))
}

/// The trail operand of a launch and the flag the program tests: the buffer, or the state buffer
/// itself and a cleared flag when the batch keeps none, which the program then never writes.
fn trail_operand<'a>(trail: Option<&'a Operand>, state: &'a Operand) -> (&'a Operand, i32) {
    match trail {
        Some(trail) => (trail, 1),
        None => (state, 0),
    }
}

/// Checks that the trail, when the batch keeps one, is a contiguous buffer of `dims` with a row for
/// every one of the batch's `tokens`.
fn check_trail(
    operator: &'static str,
    trail: Option<&Operand>,
    dtype: DType,
    dims: &[u64],
    tokens: u64,
) -> Result<()> {
    let Some(trail) = trail else {
        return Ok(());
    };
    let rows = buffer(operator, "trail", trail, dtype, dims)?;
    if rows < tokens {
        return Err(Error::argument(
            operator,
            format!("a trail of {rows} rows for a batch of {tokens} tokens"),
        ));
    }
    Ok(())
}

/// Refuses a call this package's program does not compute, naming what it lacks.
fn unsupported(operator: &'static str, reason: &str) -> Error {
    Error::Unsupported {
        operation: operator,
        reason: reason.to_owned(),
    }
}

/// `causal_conv1d` on its Triton program: the convolution of any dilation, with or without its
/// SiLU, over a slot's last inputs.
struct CausalConv1dTriton;

impl Kernel<CausalConv1d> for CausalConv1dTriton {
    fn launch(&self, args: CausalConv1dArgs) -> Result<()> {
        const NAME: &str = "causal_conv1d";

        if args.slots.is_some() || args.stepwise {
            return Err(unsupported(
                NAME,
                "the built-in program keeps one window of the history per request",
            ));
        }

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

        // A window is the history alone, `(K − 1) · dilation` inputs: one slot per request.
        let history = (width - 1) * u64::from(args.dilation);
        let dims = [history, channels];
        let slots = buffer(NAME, "state", &args.state, dtype, &dims)?;
        let kept = buffer(NAME, "checkpoint", &args.checkpoint, dtype, &dims)?;
        if kept != slots {
            return Err(Error::argument(
                NAME,
                format!("{kept} checkpoint slots for {slots} state slots"),
            ));
        }
        check_trail(NAME, args.trail.as_ref(), dtype, &dims, tokens)?;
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
                ("slots_ptr", Value::of("*i32")),
                ("checkpoints_ptr", Value::of("*i32")),
                ("state_ptr", pointer(dtype, true)),
                ("checkpoint_ptr", pointer(dtype, true)),
                ("trail_ptr", pointer(dtype, true)),
                ("x_row_stride", Value::of("i32")),
                ("trailing", Value::of("i32")),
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

        let (trail, trailing) = trail_operand(args.trail.as_ref(), &args.state);
        compute::launch(
            &module,
            LaunchGrid::new([channels.div_ceil(block), rows, 1])?,
            &mut [
                Arg::Read(&args.x),
                Arg::Read(&args.weight),
                Arg::Write(&args.out),
                Arg::Read(&args.rows.query_offsets),
                Arg::Read(&args.rows.seq_lens),
                Arg::Read(&args.rows.slots),
                Arg::Read(&args.rows.checkpoints),
                Arg::Write(&args.state),
                Arg::Write(&args.checkpoint),
                Arg::Write(trail),
                Arg::I32(row_stride as i32),
                Arg::I32(trailing),
            ],
        )
    }
}

/// `gated_delta_rule` on its Triton program, over states of key rows or of value rows in one slot
/// per request.
struct GatedDeltaRuleTriton;

impl Kernel<GatedDeltaRule> for GatedDeltaRuleTriton {
    fn launch(&self, args: GatedDeltaRuleArgs) -> Result<()> {
        const NAME: &str = "gated_delta_rule";

        if args.slots.is_some() {
            return Err(unsupported(
                NAME,
                "the built-in program advances one state per request",
            ));
        }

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
        let slots = buffer(NAME, "state", &args.state, DType::F32, &dims)?;
        let kept = buffer(NAME, "checkpoint", &args.checkpoint, DType::F32, &dims)?;
        if kept != slots {
            return Err(Error::argument(
                NAME,
                format!("{kept} checkpoint slots for {slots} state slots"),
            ));
        }
        if args.trail.is_some() && args.form != Form::Recurrent {
            return Err(Error::argument(
                NAME,
                "the chunked rule holds no state between its tokens, so it keeps no trail"
                    .to_owned(),
            ));
        }
        check_trail(NAME, args.trail.as_ref(), DType::F32, &dims, tokens)?;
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
                ("slots_ptr", Value::of("*i32")),
                ("checkpoints_ptr", Value::of("*i32")),
                ("state_ptr", pointer(DType::F32, true)),
                ("checkpoint_ptr", pointer(DType::F32, true)),
                ("trail_ptr", pointer(DType::F32, true)),
                ("out_ptr", pointer(dtype, true)),
                ("row_stride", Value::of("i32")),
                ("gate_stride", Value::of("i32")),
                ("scale", Value::of("fp32")),
                ("trailing", Value::of("i32")),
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

        let (trail, trailing) = trail_operand(args.trail.as_ref(), &args.state);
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
                Arg::Read(&args.rows.slots),
                Arg::Read(&args.rows.checkpoints),
                Arg::Write(&args.state),
                Arg::Write(&args.checkpoint),
                Arg::Write(trail),
                Arg::Write(&args.out),
                Arg::I32(row_stride as i32),
                Arg::I32(gate_stride as i32),
                Arg::F32(scale),
                Arg::I32(trailing),
            ],
        )
    }
}
