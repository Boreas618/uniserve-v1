//! The kernels of `ops::sampler`'s operators: the shaping, selections and scores of a step's
//! logits, each a Triton program a row (or a block of a row), and the draw, a CUDA block a row.

use ops::compute::{self, Arg, File, Source, Value};
use ops::sampler::{
    ArgMax, ArgMaxArgs, GreedySample, GreedySampleArgs, INDEX, LogSoftmax, LogSoftmaxArgs,
    LogitsShape, LogprobArgs, LogprobGather, LogprobScore, LogprobScoreArgs, PARAMETER_COLUMNS,
    SamplingArgs, SamplingFromLogits, ShapeArgs, TOP_LOGPROBS_CHUNK, TOP_LOGPROBS_MAX_CHUNK, TopK,
    TopKArgs, TopLogprobs, TopLogprobsArgs, ban_words, top_k_workspace, top_logprobs_written,
};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

/// A Triton source of this module: the file `<name>.py` beside it and its kernel.
macro_rules! triton {
    ($name:literal, $kernel:literal) => {
        Source::Triton {
            files: &[File {
                path: concat!($name, ".py"),
                text: include_str!(concat!($name, ".py")),
            }],
            module: $name,
            kernel: $kernel,
        }
    };
}

/// `logits_shape`'s Triton program: one program shapes one block of one row.
const LOGITS_SHAPE: Source = triton!("logits_shape", "_logits_shape_kernel");

/// `top_k`'s Triton program: one program selects one row's largest by radix passes over its keys.
const TOP_K: Source = triton!("top_k", "_top_k_kernel");

/// `argmax`'s Triton program: one program traverses one row in tiles.
const ARGMAX: Source = triton!("argmax", "_argmax_kernel");

/// `log_softmax`'s Triton program: one program scores one row in three streaming passes.
const LOG_SOFTMAX: Source = triton!("log_softmax", "_log_softmax_kernel");

/// `logprob_gather`'s Triton program: one program reads one row's selected entry and ranks it.
const LOGPROB_GATHER: Source = triton!("logprob_gather", "_logprob_gather_kernel");

/// `logprob_score`'s Triton program: single-pass online log-softmax and rank from raw logits.
const LOGPROB_SCORE: Source = triton!("logprob_score", "_logprob_score_kernel");

/// `top_logprobs`' Triton program: one program keeps one chunk's largest entries.
const TOP_LOGPROBS: Source = triton!("top_logprobs", "_top_logprobs_kernel");

/// `sampling_from_logits`' CUDA source: its build module compiles the unit into a cubin.
const SAMPLING_FROM_LOGITS: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("sampling_from_logits/build.py"),
        },
        File {
            path: "sampling_from_logits.cu",
            text: include_str!("sampling_from_logits/sampling_from_logits.cu"),
        },
    ],
    module: "build",
};

/// `greedy_sample`'s CUDA source: fused logit shaping and greedy argmax cubin.
const GREEDY_SAMPLE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("greedy_sample/build.py"),
        },
        File {
            path: "greedy_sample.cu",
            text: include_str!("greedy_sample/greedy_sample.cu"),
        },
    ],
    module: "build",
};

/// The most lanes a row program holds in registers in one step: a wider row is traversed in more
/// steps, not in a wider tile. One program of `logits_shape` shapes this many columns, so a decode
/// step's few rows are shaped by `ceil(vocabulary / LANES)` programs side by side.
const LANES: u64 = 4096;

/// The lanes one ordering pass of `top_k` reads: two planes and a nibble's ranks of this many
/// lanes fit a block's registers at eight warps.
const TOP_K_TILE: u64 = 2048;

/// The tile `argmax` traverses a row in: 1024 f32 values fill one program's registers comfortably,
/// and every load is masked, so a tile that divides no width wastes nothing.
const ARGMAX_BLOCK: u64 = 1024;

/// The widest vocabulary `sampling_from_logits` draws from: the draw sums its row in at most one
/// segment of 1024 tokens per thread of its block of 1024.
const SAMPLING_MAX_VOCABULARY: u64 = 1 << 20;

/// The warps of a `sampling_from_logits` block, which draws one row: its threads split the
/// histogram's 2048 bins and the candidate list's 2048 slots evenly.
const SAMPLING_WARPS: i64 = 32;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<LogitsShape, _>(crate::PACKAGE, "", LogitsShapeTriton);
    registry.kernel::<GreedySample, _>(crate::PACKAGE, "", GreedySampleCuda);
    registry.kernel::<TopK, _>(crate::PACKAGE, "", TopKTriton);
    registry.kernel::<SamplingFromLogits, _>(crate::PACKAGE, "", SamplingCuda);
    registry.kernel::<ArgMax, _>(crate::PACKAGE, "", ArgMaxTriton);
    registry.kernel::<LogSoftmax, _>(crate::PACKAGE, "", LogSoftmaxTriton);
    registry.kernel::<LogprobGather, _>(crate::PACKAGE, "", LogprobGatherTriton);
    registry.kernel::<LogprobScore, _>(crate::PACKAGE, "", LogprobScoreTriton);
    registry.kernel::<TopLogprobs, _>(crate::PACKAGE, "", TopLogprobsTriton);
}

/// The lanes of one step through a row of `columns`: the row rounded up to a power of two, at
/// most [`LANES`].
fn step(columns: u64) -> u64 {
    columns.max(1).next_power_of_two().min(LANES)
}

/// The warps of a program that holds `lanes` lanes: eight from 2048 on, four below.
fn warps(lanes: u64) -> i64 {
    if lanes >= 2048 { 8 } else { 4 }
}

/// Refuses `view`, the call's `name`, unless it holds `expected` elements.
fn typed(operator: &'static str, name: &str, view: &Operand, expected: DType) -> Result<()> {
    if view.dtype == expected {
        return Ok(());
    }
    Err(Error::argument(
        operator,
        format!(
            "expected {} {name}, found {}",
            ops::abi::name(expected),
            ops::abi::name(view.dtype)
        ),
    ))
}

/// Refuses logits of an element type the row programs do not read.
fn logits_type(operator: &'static str, dtype: DType) -> Result<()> {
    if matches!(dtype, DType::F32 | DType::BF16 | DType::F16) {
        return Ok(());
    }
    Err(Error::argument(
        operator,
        format!("{} logits are not read", ops::abi::name(dtype)),
    ))
}

/// A row count or width as the `i32` a kernel parameter takes.
fn narrow(operator: &'static str, name: &str, value: u64) -> Result<i32> {
    i32::try_from(value).map_err(|_| {
        Error::argument(
            operator,
            format!("{value} {name} do not fit a kernel parameter"),
        )
    })
}

/// `logits_shape` on its Triton program.
struct LogitsShapeTriton;

impl Kernel<LogitsShape> for LogitsShapeTriton {
    fn launch(&self, args: ShapeArgs) -> Result<()> {
        const NAME: &str = "logits_shape";

        let dtype = args.logits.dtype;
        logits_type(NAME, dtype)?;
        let vocabulary = args.logits.last();
        let rows = args.logits.rows();
        args.logits.require_row(NAME, dtype, vocabulary)?;
        args.out.require_row(NAME, DType::F32, vocabulary)?;
        if args.out.rows() != rows {
            return Err(Error::argument(
                NAME,
                format!("{rows} logit rows but {} output rows", args.out.rows()),
            ));
        }
        args.slots.require_shape(NAME, &[rows])?;
        typed(NAME, "slots", &args.slots, INDEX)?;
        args.parameters
            .require_shape(NAME, &[rows, u64::from(PARAMETER_COLUMNS)])?;
        typed(NAME, "parameters", &args.parameters, DType::F32)?;
        args.counts.require_row(NAME, DType::I32, vocabulary)?;
        args.bias.require_row(NAME, DType::F32, vocabulary)?;
        if args.bias.rows() != args.counts.rows() {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} bias rows for {} count rows: both are one row per slot",
                    args.bias.rows(),
                    args.counts.rows()
                ),
            ));
        }
        args.adjustments.require_shape(NAME, &[rows, 2])?;
        typed(NAME, "adjustments", &args.adjustments, INDEX)?;
        let words = ban_words(narrow(NAME, "tokens", vocabulary)? as u32);
        args.bans.require_row(NAME, DType::I32, u64::from(words))?;
        let extras = match &args.extras {
            Some(extras) => {
                extras.require_rank(NAME, 2)?;
                extras.require_shape(NAME, &[rows, extras.dim(1)])?;
                typed(NAME, "extra tokens", extras, INDEX)?;
                extras.dim(1)
            }
            None => 0,
        };

        // One program shapes one block of a row; the shaping is one element at a time, so the
        // block changes no value. Every row is divided by its temperature, by one where it states
        // none.
        let block = step(vocabulary);
        let module = compute::module(
            &LOGITS_SHAPE,
            &[
                ("logits_ptr", pointer(dtype, false)),
                ("counts_ptr", Value::of("*i32")),
                ("slots_ptr", Value::of("*i32")),
                ("parameters_ptr", Value::of("*fp32")),
                ("extras_ptr", Value::of("*i32")),
                ("bias_ptr", Value::of("*fp32")),
                ("adjustments_ptr", Value::of("*i32")),
                ("bans_ptr", Value::of("*i32")),
                ("out_ptr", Value::of("*fp32")),
                ("rows", Value::of("i64")),
                ("vocabulary", Value::of("i32")),
                ("divide", Value::of("i32")),
                ("BLOCK", block.into()),
                ("STEP", block.into()),
                ("EXTRAS", extras.into()),
                ("DIVIDE", true.into()),
                ("PDL", false.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;

        // A call without extra tokens reads the slots in their place, never dereferenced.
        let extra_tokens = args.extras.as_ref().unwrap_or(&args.slots);
        compute::launch(
            &module,
            LaunchGrid::new([rows, vocabulary.div_ceil(block), 1])?,
            &mut [
                Arg::Read(&args.logits),
                Arg::Read(&args.counts),
                Arg::Read(&args.slots),
                Arg::Read(&args.parameters),
                Arg::Read(extra_tokens),
                Arg::Read(&args.bias),
                Arg::Read(&args.adjustments),
                Arg::Read(&args.bans),
                Arg::Write(&args.out),
                Arg::I64(rows as i64),
                Arg::I32(vocabulary as i32),
                Arg::I32(1),
            ],
        )
    }
}

/// `greedy_sample` on its fused CUDA block: shapes each row and takes its argmax in one pass.
struct GreedySampleCuda;

impl Kernel<GreedySample> for GreedySampleCuda {
    fn launch(&self, args: GreedySampleArgs) -> Result<()> {
        const NAME: &str = "greedy_sample";

        let dtype = args.logits.dtype;
        logits_type(NAME, dtype)?;
        let dtype_name = match dtype {
            DType::F32 => "fp32",
            DType::BF16 => "bf16",
            DType::F16 => "fp16",
            _ => unreachable!("checked by logits_type"),
        };
        let vocabulary = args.logits.last();
        let rows = args.logits.rows();
        args.logits.require_row(NAME, dtype, vocabulary)?;
        args.out.require_shape(NAME, &[rows])?;
        typed(NAME, "out", &args.out, INDEX)?;
        args.slots.require_shape(NAME, &[rows])?;
        typed(NAME, "slots", &args.slots, INDEX)?;
        args.parameters
            .require_shape(NAME, &[rows, u64::from(PARAMETER_COLUMNS)])?;
        typed(NAME, "parameters", &args.parameters, DType::F32)?;
        args.counts.require_row(NAME, DType::I32, vocabulary)?;
        args.bias.require_row(NAME, DType::F32, vocabulary)?;
        if args.bias.rows() != args.counts.rows() {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} bias rows for {} count rows: both are one row per slot",
                    args.bias.rows(),
                    args.counts.rows()
                ),
            ));
        }
        args.adjustments.require_shape(NAME, &[rows, 2])?;
        typed(NAME, "adjustments", &args.adjustments, INDEX)?;
        let words = ban_words(narrow(NAME, "tokens", vocabulary)? as u32);
        args.bans.require_row(NAME, DType::I32, u64::from(words))?;
        let extras = match &args.extras {
            Some(extras) => {
                extras.require_rank(NAME, 2)?;
                extras.require_shape(NAME, &[rows, extras.dim(1)])?;
                typed(NAME, "extra tokens", extras, INDEX)?;
                extras.dim(1)
            }
            None => 0,
        };

        // 16 warps (512 threads) for high-occupancy large-batch streaming; 32 warps (1024 threads)
        // for small row counts to maximize per-row memory parallelism.
        let warps: i64 = if rows <= 32 { 32 } else { 16 };
        let module = compute::module(
            &GREEDY_SAMPLE,
            &[
                ("dtype", Value::of(dtype_name)),
                ("extras", (extras as i64).into()),
                ("warps", warps.into()),
            ],
        )?;

        let extra_tokens = args.extras.as_ref().unwrap_or(&args.slots);
        compute::launch(
            &module,
            LaunchGrid::linear(rows)?,
            &mut [
                Arg::Read(&args.logits),
                Arg::Read(&args.counts),
                Arg::Read(&args.slots),
                Arg::Read(&args.parameters),
                Arg::Read(extra_tokens),
                Arg::Read(&args.bias),
                Arg::Read(&args.adjustments),
                Arg::Read(&args.bans),
                Arg::Write(&args.out),
                Arg::I64(rows as i64),
                Arg::I32(narrow(NAME, "tokens", vocabulary)?),
            ],
        )
    }
}

/// `top_k` on its Triton program.
struct TopKTriton;

impl Kernel<TopK> for TopKTriton {
    fn launch(&self, args: TopKArgs) -> Result<()> {
        const NAME: &str = "top_k";

        let dtype = args.logits.dtype;
        logits_type(NAME, dtype)?;
        let vocabulary = args.logits.last();
        let rows = args.logits.rows();
        args.logits.require_row(NAME, dtype, vocabulary)?;
        args.values.require_rank(NAME, 2)?;
        let width = args.values.last();
        if width == 0 || width > vocabulary {
            return Err(Error::argument(
                NAME,
                format!("a width of {width} is outside 1..={vocabulary}"),
            ));
        }
        args.values.require_shape(NAME, &[rows, width])?;
        // The program recovers the kept logits from its ordered keys as f32, and a narrower buffer
        // would round them a second time.
        typed(NAME, "kept logits", &args.values, DType::F32)?;
        args.ids.require_shape(NAME, &[rows, width])?;
        typed(NAME, "ids", &args.ids, INDEX)?;
        args.workspace
            .require_shape(NAME, &top_k_workspace(rows, width))?;
        typed(NAME, "ordering scratch", &args.workspace, DType::I32)?;

        // Nothing of the vocabulary or the kept count is compiled in: one module serves any.
        let module = compute::module(
            &TOP_K,
            &[
                ("logits_ptr", pointer(dtype, false)),
                ("values_ptr", Value::of("*fp32")),
                ("ids_ptr", Value::of("*i32")),
                ("workspace_ptr", Value::of("*i32")),
                ("rows", Value::of("i64")),
                ("vocabulary", Value::of("i32")),
                ("width", Value::of("i32")),
                ("TILE", TOP_K_TILE.into()),
                ("PDL", false.into()),
                ("num_warps", 8_i64.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(rows)?,
            &mut [
                Arg::Read(&args.logits),
                Arg::Write(&args.values),
                Arg::Write(&args.ids),
                Arg::Write(&args.workspace),
                Arg::I64(rows as i64),
                Arg::I32(narrow(NAME, "tokens", vocabulary)?),
                Arg::I32(width as i32),
            ],
        )
    }
}

/// `sampling_from_logits` on its CUDA block.
///
/// The block finds each filter's boundary by radix selection over the logits' order-preserving
/// keys and draws in one more pass over the row in token order (the source states the passes).
struct SamplingCuda;

impl Kernel<SamplingFromLogits> for SamplingCuda {
    fn launch(&self, args: SamplingArgs) -> Result<()> {
        const NAME: &str = "sampling_from_logits";

        if args.logits.rank() != 2 {
            return Err(Error::argument(
                NAME,
                format!("the logits are a matrix, found {:?}", args.logits.dims()),
            ));
        }
        let rows = args.logits.rows();
        let vocabulary = args.logits.last();
        if vocabulary == 0 || vocabulary > SAMPLING_MAX_VOCABULARY {
            return Err(Error::argument(
                NAME,
                format!(
                    "a vocabulary of {vocabulary} is outside 1..={SAMPLING_MAX_VOCABULARY}, the \
                     widest row the draw sums"
                ),
            ));
        }
        // The shaping writes FP32, and the draw reads nothing else.
        args.logits.require_row(NAME, DType::F32, vocabulary)?;
        let narrow_rows = narrow(NAME, "rows", rows)?;
        let row_stride = i64::try_from(args.logits.stride(0))
            .map_err(|_| Error::argument(NAME, "a row stride above i64::MAX"))?;
        args.parameters
            .require_shape(NAME, &[rows, u64::from(PARAMETER_COLUMNS)])?;
        if args.parameters.dtype != DType::F32 || !args.parameters.is_row_major() {
            return Err(Error::argument(
                NAME,
                "the parameters are row-major FP32 rows".to_owned(),
            ));
        }
        args.draws.require_shape(NAME, &[rows])?;
        typed(NAME, "draws", &args.draws, DType::F32)?;
        args.tokens.require_shape(NAME, &[rows])?;
        typed(NAME, "tokens", &args.tokens, INDEX)?;
        args.valid.require_shape(NAME, &[rows])?;
        typed(NAME, "validity flags", &args.valid, DType::I32)?;

        // The vocabulary and the row count are launch values: one module serves every model.
        let module = compute::module(&SAMPLING_FROM_LOGITS, &[("warps", SAMPLING_WARPS.into())])?;

        compute::launch(
            &module,
            LaunchGrid::linear(rows)?,
            &mut [
                Arg::Read(&args.logits),
                Arg::I64(row_stride),
                Arg::I32(narrow_rows),
                Arg::I32(vocabulary as i32),
                Arg::Read(&args.parameters),
                Arg::Read(&args.draws),
                Arg::Write(&args.tokens),
                Arg::Write(&args.valid),
            ],
        )
    }
}

/// `argmax` on its Triton program.
///
/// The program's running index starts at the width, and every tile's index is the smallest column
/// equal to that tile's largest value, falling back to the width: a row with no numeric value
/// returns the width.
struct ArgMaxTriton;

impl Kernel<ArgMax> for ArgMaxTriton {
    fn launch(&self, args: ArgMaxArgs) -> Result<()> {
        const NAME: &str = "argmax";

        let dtype = args.values.dtype;
        logits_type(NAME, dtype)?;
        let width = args.values.last();
        let rows = args.values.rows();
        args.values.require_row(NAME, dtype, width)?;
        args.out.require_shape(NAME, &[rows])?;
        typed(NAME, "ids", &args.out, INDEX)?;
        narrow(NAME, "columns", width)?;

        // The width is compiled in, so it is no launch word.
        let module = compute::module(
            &ARGMAX,
            &[
                ("values_ptr", pointer(dtype, false)),
                ("out_ptr", Value::of("*i32")),
                ("rows", Value::of("i64")),
                ("WIDTH", width.into()),
                ("BLOCK", ARGMAX_BLOCK.into()),
                ("PDL", false.into()),
                ("num_warps", warps(width).into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(rows)?,
            &mut [
                Arg::Read(&args.values),
                Arg::Write(&args.out),
                Arg::I64(rows as i64),
            ],
        )
    }
}

/// `log_softmax` on its Triton program.
struct LogSoftmaxTriton;

impl Kernel<LogSoftmax> for LogSoftmaxTriton {
    fn launch(&self, args: LogSoftmaxArgs) -> Result<()> {
        const NAME: &str = "log_softmax";

        let dtype = args.x.dtype;
        logits_type(NAME, dtype)?;
        let columns = args.x.last();
        args.x.require_row(NAME, dtype, columns)?;
        args.out.require_row(NAME, DType::F32, columns)?;
        if args.out.rows() != args.x.rows() {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} input rows but {} output rows",
                    args.x.rows(),
                    args.out.rows()
                ),
            ));
        }

        let step = step(columns);
        let module = compute::module(
            &LOG_SOFTMAX,
            &[
                ("x_ptr", pointer(dtype, false)),
                ("out_ptr", Value::of("*fp32")),
                ("columns", Value::of("i32")),
                ("STEP", step.into()),
                ("PDL", false.into()),
                ("num_warps", warps(step).into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(args.x.rows())?,
            &mut [
                Arg::Read(&args.x),
                Arg::Write(&args.out),
                Arg::I32(narrow(NAME, "columns", columns)?),
            ],
        )
    }
}

/// `logprob_gather` on its Triton program.
struct LogprobGatherTriton;

impl Kernel<LogprobGather> for LogprobGatherTriton {
    fn launch(&self, args: LogprobArgs) -> Result<()> {
        const NAME: &str = "logprob_gather";

        let columns = args.logprobabilities.last();
        let rows = args.logprobabilities.rows();
        args.logprobabilities
            .require_row(NAME, DType::F32, columns)?;
        args.tokens.require_shape(NAME, &[rows])?;
        typed(NAME, "tokens", &args.tokens, INDEX)?;
        args.out.require_shape(NAME, &[rows])?;
        typed(NAME, "log-probabilities", &args.out, DType::F32)?;
        args.ranks.require_shape(NAME, &[rows])?;
        typed(NAME, "ranks", &args.ranks, DType::I32)?;

        // The rank's count traverses the row in steps, so it costs the same registers at any width.
        let step = step(columns);
        let module = compute::module(
            &LOGPROB_GATHER,
            &[
                ("logprobabilities_ptr", Value::of("*fp32")),
                ("tokens_ptr", Value::of("*i32")),
                ("out_ptr", Value::of("*fp32")),
                ("ranks_ptr", Value::of("*i32")),
                ("rows", Value::of("i64")),
                ("columns", Value::of("i32")),
                ("STEP", step.into()),
                ("PDL", false.into()),
                ("num_warps", warps(step).into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(rows)?,
            &mut [
                Arg::Read(&args.logprobabilities),
                Arg::Read(&args.tokens),
                Arg::Write(&args.out),
                Arg::Write(&args.ranks),
                Arg::I64(rows as i64),
                Arg::I32(narrow(NAME, "columns", columns)?),
            ],
        )
    }
}

/// `logprob_score` on its single-pass online-softmax Triton program.
struct LogprobScoreTriton;

impl Kernel<LogprobScore> for LogprobScoreTriton {
    fn launch(&self, args: LogprobScoreArgs) -> Result<()> {
        const NAME: &str = "logprob_score";

        let dtype = args.logits.dtype;
        logits_type(NAME, dtype)?;
        let columns = args.logits.last();
        let rows = args.logits.rows();
        args.logits.require_row(NAME, dtype, columns)?;
        args.tokens.require_shape(NAME, &[rows])?;
        typed(NAME, "tokens", &args.tokens, INDEX)?;
        args.out.require_shape(NAME, &[rows])?;
        typed(NAME, "log-probabilities", &args.out, DType::F32)?;
        args.ranks.require_shape(NAME, &[rows])?;
        typed(NAME, "ranks", &args.ranks, DType::I32)?;

        let step = step(columns);
        let module = compute::module(
            &LOGPROB_SCORE,
            &[
                ("logits_ptr", pointer(dtype, false)),
                ("tokens_ptr", Value::of("*i32")),
                ("out_ptr", Value::of("*fp32")),
                ("ranks_ptr", Value::of("*i32")),
                ("rows", Value::of("i64")),
                ("columns", Value::of("i32")),
                ("STEP", step.into()),
                ("PDL", false.into()),
                ("num_warps", warps(step).into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(rows)?,
            &mut [
                Arg::Read(&args.logits),
                Arg::Read(&args.tokens),
                Arg::Write(&args.out),
                Arg::Write(&args.ranks),
                Arg::I64(rows as i64),
                Arg::I32(narrow(NAME, "columns", columns)?),
            ],
        )
    }
}

/// `top_logprobs` on its Triton program.
///
/// A direct selection reads its row in chunks of [`TOP_LOGPROBS_CHUNK`] columns, the chunks of a
/// row in parallel; a selection that reads ids reads its row as one chunk of the power of two that
/// holds it.
struct TopLogprobsTriton;

impl Kernel<TopLogprobs> for TopLogprobsTriton {
    fn launch(&self, args: TopLogprobsArgs) -> Result<()> {
        const NAME: &str = "top_logprobs";

        if args.candidates == 0 {
            return Err(Error::argument(NAME, "a selection keeps a candidate"));
        }
        let rows = args.values.rows();
        let width = args.values.last();
        args.values.require_row(NAME, DType::F32, width)?;
        let indirect = args.ids.is_some();
        let tile = if indirect {
            width.max(1).next_power_of_two()
        } else {
            TOP_LOGPROBS_CHUNK
        };
        if tile > TOP_LOGPROBS_MAX_CHUNK {
            return Err(Error::argument(
                NAME,
                format!(
                    "a row of {width} entries with ids is wider than one chunk of \
                     {TOP_LOGPROBS_MAX_CHUNK}"
                ),
            ));
        }
        if let Some(ids) = &args.ids {
            ids.require_shape(NAME, &[rows, width])?;
            typed(NAME, "ids", ids, DType::I32)?;
        }
        let kept = top_logprobs_written(width, args.candidates, indirect);
        args.out_values.require_shape(NAME, &[rows, kept])?;
        typed(NAME, "kept values", &args.out_values, DType::F32)?;
        args.out_ids.require_shape(NAME, &[rows, kept])?;
        typed(NAME, "kept ids", &args.out_ids, DType::I32)?;
        let chunks = width.div_ceil(tile);

        let module = compute::module(
            &TOP_LOGPROBS,
            &[
                ("values_ptr", Value::of("*fp32")),
                ("ids_ptr", Value::of("*i32")),
                ("out_values_ptr", Value::of("*fp32")),
                ("out_ids_ptr", Value::of("*i32")),
                ("width", Value::of("i32")),
                ("tiles", Value::of("i32")),
                ("CANDIDATES", args.candidates.into()),
                ("TILE", tile.into()),
                ("INDIRECT", indirect.into()),
                ("PDL", false.into()),
                ("num_warps", warps(tile).into()),
            ],
        )?;

        // A direct selection reads no ids; the slot still takes a device address.
        let ids = args.ids.as_ref().unwrap_or(&args.out_ids);
        compute::launch(
            &module,
            LaunchGrid::new([rows, chunks, 1])?,
            &mut [
                Arg::Read(&args.values),
                Arg::Read(ids),
                Arg::Write(&args.out_values),
                Arg::Write(&args.out_ids),
                Arg::I32(narrow(NAME, "entries", width)?),
                Arg::I32(chunks as i32),
            ],
        )
    }
}
