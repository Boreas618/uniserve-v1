//! The kernels of what a step does with the tokens it chooses (`evoserve::sampling`): the choice
//! of each row's token over the sampling record the step lends (`sample`), the scores of the
//! chosen tokens, and their commit into the slots' device state (`slot_commit`).

use layers::ops::{Sample, SampleArgs};
use evoserve::compute::{self, Arg, Grid, Source, Value};
use evoserve::kernel::Kernel;
use evoserve::sampling::commit::COMMIT_FIELDS;
use evoserve::sampling::{
    self, Logprobs, LogprobsArgs, Sampling, SlotCommit, SlotCommitArgs, VerifyCommit,
    VerifyCommitArgs,
};
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, kernel_file, register};

const SLOT_COMMIT: Source = Source::Triton {
    files: &[kernel_file!(
        "slot_commit.py",
        "sequence/commit/slot_commit.py"
    )],
    module: "slot_commit",
    kernel: "_slot_commit_kernel",
};

const VERIFY_COMMIT: Source = Source::Cuda {
    files: &[
        kernel_file!(
            "verify_commit_build.py",
            "sequence/commit/verify_commit_build.py"
        ),
        kernel_file!("verify_commit.cu", "sequence/commit/verify_commit.cu"),
    ],
    module: "verify_commit_build",
};

/// The integer type the commit's indices, positions and counts are read in.
const INDEX: Value = Value::Type {
    name: "*i32",
    aligned: false,
};

/// The type of a token id, which every token column of the base holds.
const TOKEN: Value = Value::Type {
    name: "*u32",
    aligned: false,
};

/// The Triton language type the commit's integers compute in.
const INT32: Value = Value::Type {
    name: "int32",
    aligned: false,
};

fn refused(reason: String) -> Error {
    Error::new(format!("slot_commit: {reason}"))
}

/// Check that `tensor` holds elements of one of `allowed`.
fn typed(name: &str, tensor: &Tensor, allowed: &[DType]) -> Result<()> {
    if allowed.contains(&tensor.dtype()) {
        return Ok(());
    }
    Err(refused(format!(
        "{name} are {}, the kernel reads {allowed:?}",
        tensor.dtype().name()
    )))
}

/// Check that `tensor` has `rank` axes.
fn ranked(name: &str, tensor: &Tensor, rank: usize) -> Result<Vec<usize>> {
    let dims = tensor.shape();
    if dims.len() != rank {
        return Err(refused(format!(
            "{name} are {dims:?}, of {rank} axes expected"
        )));
    }
    Ok(dims)
}

/// The launch type of a pointer to a flag column: whichever integer type the flags are in.
fn flags(tensor: &Tensor) -> Value {
    let name = match tensor.dtype() {
        DType::I64 => "*i64",
        DType::U8 => "*u8",
        _ => "*i32",
    };
    Value::Type {
        name,
        aligned: false,
    }
}

/// `slot_commit` on its Triton program: one program commits every row of the step. A token at or
/// above the vocabulary installs nothing.
struct SlotCommitTriton;

impl Kernel<SlotCommit> for SlotCommitTriton {
    fn launch(&self, args: SlotCommitArgs<'_>) -> Result<()> {
        if args.count == 0 {
            return Err(refused("a step of zero rows commits nothing".to_owned()));
        }
        let table = ranked("the commit table", args.columns, 2)?;
        if table[0] < COMMIT_FIELDS {
            return Err(refused(format!(
                "the commit table has {} fields, a row is {COMMIT_FIELDS}",
                table[0]
            )));
        }
        typed("the commit table", args.columns, &[DType::I32])?;
        let strides = args.columns.strides();
        if strides[1] != 1 {
            return Err(refused(format!(
                "the commit rows are {} elements apart within a field",
                strides[1]
            )));
        }
        let stride = strides[0];
        if table[1] < args.count {
            return Err(refused(format!(
                "the commit table holds {} rows, the step commits {}",
                table[1], args.count
            )));
        }
        // One program covers every row, a block of the table's whole row width.
        let block = stride.max(args.count).max(1).next_power_of_two();

        for (name, column) in [
            ("the tokens", args.tokens),
            ("the valid flags", args.valid),
            ("the active flags", args.active),
            ("the continuation", args.continuation),
            ("the points", args.points),
        ] {
            ranked(name, column, 1)?;
        }
        for (name, column) in [
            ("the valid flags", args.valid),
            ("the active flags", args.active),
        ] {
            typed(name, column, &[DType::I32, DType::I64, DType::U8])?;
        }
        typed("the tokens", args.tokens, &[DType::U32])?;
        typed("the points", args.points, &[DType::I32])?;
        typed("the continuation", args.continuation, &[DType::U8])?;
        typed("the next-input tokens", args.future, &[DType::U32])?;
        typed("the predicates", args.predicates, &[DType::U8])?;
        for (name, state) in [
            ("the logical positions", &*args.logical),
            ("the sampling positions", &*args.sampling),
            ("the verified lengths", &*args.verified),
            ("the penalty counts", &*args.penalties),
        ] {
            typed(name, state, &[DType::I32])?;
        }

        let future = ranked("the next-input tokens", args.future, 2)?;
        let slots = future[0];
        for (name, state) in [
            ("predicates", &*args.predicates),
            ("logical positions", &*args.logical),
            ("sampling positions", &*args.sampling),
            ("verified lengths", &*args.verified),
        ] {
            let held = ranked(name, state, 1)?[0];
            if held < slots {
                return Err(refused(format!(
                    "the {name} hold {held} slots, the next-input matrix {slots}"
                )));
            }
        }
        let penalties = ranked("the penalty counts", args.penalties, 2)?;
        let penalty_strides = args.penalties.strides();
        if penalties[0] < slots || penalty_strides[1] != 1 {
            return Err(refused(format!(
                "the penalty counts are not [{slots}, vocabulary] rows"
            )));
        }
        let vocabulary = penalties[1];
        if penalty_strides[0] != vocabulary {
            return Err(refused(format!(
                "the penalty rows are {} elements apart, {vocabulary} expected",
                penalty_strides[0]
            )));
        }

        let byte = Value::Type {
            name: "*u8",
            aligned: false,
        };
        let module = compute::module(
            SLOT_COMMIT,
            &[
                ("columns", INDEX),
                ("tokens", TOKEN),
                ("valid", flags(args.valid)),
                ("active", flags(args.active)),
                ("continuation", byte.clone()),
                ("points", INDEX),
                ("future", TOKEN),
                ("predicates", byte),
                ("logical", INDEX),
                ("sampling", INDEX),
                ("verified", INDEX),
                ("penalties", INDEX),
                (
                    "count",
                    Value::Type {
                        name: "i64",
                        aligned: false,
                    },
                ),
                ("INDEX", INT32),
                ("VERIFIED", INT32),
                ("PENALTY_DTYPE", INT32),
                ("STRIDE", Value::from(stride)),
                ("FUTURE_STRIDE", Value::from(args.future.strides()[0])),
                ("VOCAB", Value::from(vocabulary)),
                ("BLOCK", Value::from(block)),
                ("num_warps", Value::Integer(4)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::linear(1),
            &mut [
                Arg::Read(args.columns),
                Arg::Read(args.tokens),
                Arg::Read(args.valid),
                Arg::Read(args.active),
                Arg::Read(args.continuation),
                Arg::Read(args.points),
                Arg::Write(args.future),
                Arg::Write(args.predicates),
                Arg::Write(args.logical),
                Arg::Write(args.sampling),
                Arg::Write(args.verified),
                Arg::Write(args.penalties),
                Arg::from(args.count),
            ],
        )
    }
}

/// Fused verification epilogue (`verify_commit`) on a single-block CUDA kernel.
struct VerifyCommitCuda;

impl Kernel<VerifyCommit> for VerifyCommitCuda {
    fn launch(&self, args: VerifyCommitArgs<'_>) -> Result<()> {
        let rows = args.rows;
        let drafts = args.drafts;
        let frames = args.frames;
        let write_proposal = args.write_proposal;
        if rows == 0 || drafts == 0 {
            return Err(Error::new(
                "verify_commit: rows and drafts must both be positive".to_owned(),
            ));
        }
        let tokens = rows * (drafts + 1);
        let table = ranked("the commit table", args.columns, 2)?;
        if table[0] < COMMIT_FIELDS || table[1] < tokens {
            return Err(Error::new(format!(
                "verify_commit: commit table {table:?} too small for {tokens} tokens"
            )));
        }
        typed("the commit table", args.columns, &[DType::I32])?;
        let table_strides = args.columns.strides();
        if table_strides[1] != 1 {
            return Err(Error::new(format!(
                "verify_commit: commit rows are not unit-strided ({table_strides:?})"
            )));
        }
        let table_stride = table_strides[0];

        let future_shape = ranked("future", args.future, 2)?;
        let parents_shape = ranked("future_parents", args.future_parents, 2)?;
        if future_shape[1] != drafts + 1 || parents_shape != future_shape {
            return Err(Error::new(format!(
                "verify_commit: future {future_shape:?} / parents {parents_shape:?} mismatch for {drafts} drafts"
            )));
        }
        let num_slots = ranked("predicates", args.predicates, 1)?[0];
        let penalties_shape = ranked("penalties", args.penalties, 2)?;
        let penalties_strides = args.penalties.strides();
        let vocab = penalties_shape[1];
        if penalties_shape[0] < num_slots
            || penalties_strides[1] != 1
            || penalties_strides[0] != vocab
        {
            return Err(Error::new(format!(
                "verify_commit: penalties {penalties_shape:?} strides {penalties_strides:?} invalid for {num_slots} slots"
            )));
        }

        let future_stride = args.future.strides()[0];
        let parents_stride = args.future_parents.strides()[0];
        let has_valid = args.valid.shape().first().copied().unwrap_or(0) > 0;

        let module = compute::module(VERIFY_COMMIT, &[])?;
        let mut launch_args = vec![
            Arg::Read(args.columns),
            Arg::Read(args.commit_mask),
            Arg::Read(args.firsts),
            Arg::Read(args.committed),
            Arg::Read(args.ids),
            if has_valid {
                Arg::Read(args.valid)
            } else {
                Arg::from(0_u64)
            },
            Arg::Read(args.active),
            Arg::Read(args.continuation),
            Arg::Read(args.points),
            Arg::Read(args.call_slots),
            if write_proposal != 0 {
                Arg::Read(args.prop_tokens)
            } else {
                Arg::from(0_u64)
            },
            if write_proposal != 0 {
                Arg::Read(args.prop_parents)
            } else {
                Arg::from(0_u64)
            },
            if frames > 0 {
                Arg::Read(args.token_frames)
            } else {
                Arg::from(0_u64)
            },
            if frames > 0 {
                Arg::Read(args.state_frames)
            } else {
                Arg::from(0_u64)
            },
            Arg::Write(args.future),
            Arg::Write(args.future_parents),
            Arg::Write(args.predicates),
            Arg::Write(args.logical),
            Arg::Write(args.sampling),
            Arg::Write(args.verified),
            Arg::Write(args.penalties),
            Arg::Write(args.agreed_out),
            Arg::Write(args.last_out),
            Arg::Write(args.logical_out),
            Arg::Write(args.sampling_out),
            if frames > 0 {
                Arg::Write(args.from_frames)
            } else {
                Arg::from(0_u64)
            },
            if frames > 0 {
                Arg::Write(args.from_first)
            } else {
                Arg::from(0_u64)
            },
            if frames > 0 {
                Arg::Write(args.into_first)
            } else {
                Arg::from(0_u64)
            },
            Arg::from(rows),
            Arg::from(drafts),
            Arg::from(frames),
            Arg::from(num_slots),
            Arg::from(table_stride),
            Arg::from(future_stride),
            Arg::from(parents_stride),
            Arg::from(vocab),
            Arg::from(write_proposal),
        ];
        compute::launch(&module, Grid::linear(1), &mut launch_args)
    }
}

// ---------------------------------------------------------------------------
// The choice of each row's token
// ---------------------------------------------------------------------------

/// A Triton program among the sampler's sources: the module `name` of the file `path` in the
/// package's `kernels/linear/sampler` directory, and its kernel.
macro_rules! sampler_program {
    ($name:literal, $path:literal, $file:literal, $kernel:literal) => {
        Source::Triton {
            files: &[kernel_file!($path, $file)],
            module: $name,
            kernel: $kernel,
        }
    };
}

/// One program shapes one block of one row: the bias, the bans, the penalties and the temperature.
const LOGITS_SHAPE: Source = sampler_program!(
    "logits_shape",
    "logits_shape.py",
    "linear/sampler/logits_shape.py",
    "_logits_shape_kernel"
);

/// One program traverses one row in tiles for its largest value.
const ARGMAX: Source = sampler_program!(
    "argmax",
    "argmax.py",
    "linear/sampler/argmax.py",
    "_argmax_kernel"
);

/// One program scores one row in three streaming passes.
const LOG_SOFTMAX: Source = sampler_program!(
    "log_softmax",
    "log_softmax.py",
    "linear/sampler/log_softmax.py",
    "_log_softmax_kernel"
);

/// One program reads one row's selected entry and ranks it.
const LOGPROB_GATHER: Source = sampler_program!(
    "logprob_gather",
    "logprob_gather.py",
    "linear/sampler/logprob_gather.py",
    "_logprob_gather_kernel"
);

/// A single-pass online log-softmax and rank from raw logits.
const LOGPROB_SCORE: Source = sampler_program!(
    "logprob_score",
    "logprob_score.py",
    "linear/sampler/logprob_score.py",
    "_logprob_score_kernel"
);

/// One program keeps one chunk's largest entries.
const TOP_LOGPROBS: Source = sampler_program!(
    "top_logprobs",
    "top_logprobs.py",
    "linear/sampler/top_logprobs.py",
    "_top_logprobs_kernel"
);

/// The draw: radix selection of each filter's boundary, then one pass in token order.
const SAMPLING_FROM_LOGITS: Source = Source::Cuda {
    files: &[
        kernel_file!("build.py", "linear/sampler/sampling_from_logits/build.py"),
        kernel_file!(
            "sampling_from_logits.cu",
            "linear/sampler/sampling_from_logits/sampling_from_logits.cu"
        ),
    ],
    module: "build",
};

/// Fused shaping and greedy argmax in one pass over each row.
const GREEDY_SAMPLE: Source = Source::Cuda {
    files: &[
        kernel_file!("build.py", "linear/sampler/greedy_sample/build.py"),
        kernel_file!(
            "greedy_sample.cu",
            "linear/sampler/greedy_sample/greedy_sample.cu"
        ),
    ],
    module: "build",
};

/// The most lanes a row program holds in registers in one step: a wider row is traversed in more
/// steps, not in a wider tile.
const LANES: usize = 4096;

/// The tile `argmax` traverses a row in.
const ARGMAX_BLOCK: usize = 1024;

/// The widest vocabulary the draw sums: at most one segment of 1024 tokens per thread of its
/// block of 1024.
const SAMPLING_MAX_VOCABULARY: usize = 1 << 20;

/// The warps of a draw's block, which draws one row.
const SAMPLING_WARPS: i64 = 32;

/// The columns one chunk of the first `top_logprobs` selection reads.
const TOP_LOGPROBS_CHUNK: usize = 4096;

/// The widest row the second, indirect `top_logprobs` selection reads in one chunk.
const TOP_LOGPROBS_MAX_CHUNK: usize = 8192;

const I32: Value = Value::Type {
    name: "i32",
    aligned: false,
};

const I64: Value = Value::Type {
    name: "i64",
    aligned: false,
};

const FP32: Value = Value::Type {
    name: "*fp32",
    aligned: false,
};

/// A pointer to 32-bit integers, which the sampler reads every index column through: a token, a
/// slot or a mask index, `u32::MAX` read as the -1 that names nothing.
const INDICES: Value = Value::Type {
    name: "*i32",
    aligned: false,
};

/// The launch type of a pointer to `dtype` logits.
fn logits_pointer(dtype: DType) -> Result<Value> {
    let name = match dtype {
        DType::F32 => "*fp32",
        DType::Bf16 => "*bf16",
        DType::F16 => "*fp16",
        other => {
            return Err(Error::new(format!(
                "sample: {} logits are not read",
                other.name()
            )));
        }
    };
    Ok(Value::Type {
        name,
        aligned: false,
    })
}

/// The lanes of one step through a row of `columns`.
fn lanes(columns: usize) -> usize {
    columns.max(1).next_power_of_two().min(LANES)
}

/// The warps of a program that holds `lanes` lanes.
fn warps(lanes: usize) -> i64 {
    if lanes >= 2048 { 8 } else { 4 }
}

/// The step's rows and vocabulary: the logits are `[rows, vocabulary]`, unit-strided along a row.
fn matrix(logits: &Tensor) -> Result<(usize, usize)> {
    let (shape, strides) = (logits.shape(), logits.strides());
    match shape[..] {
        [rows, vocabulary] if strides[1] == 1 => Ok((rows, vocabulary)),
        _ => Err(Error::new(format!(
            "sample: the logits are [rows, vocabulary] rows, not {shape:?} at {strides:?}"
        ))),
    }
}

/// The tokens each row's penalties count besides its slot's, as the launch reads them: a strided
/// step's history (the stride, and its token ids and parents: each row's proposed tokens on its
/// path to its row's root), or else the extra tokens' columns and the tensor of them. A step that
/// counts neither passes the slots in their place, which the program never dereferences.
struct Counted<'a> {
    extras: usize,
    extra_tokens: &'a Tensor,
    stride: usize,
    inputs: &'a Tensor,
    parents: &'a Tensor,
}

/// What `record`'s `rows` rows count besides their slots' ([`Counted`]): a strided step's history
/// when the record lends one, which then stands in for the extra tokens.
///
/// # Errors
///
/// A history that is not `[requests, stride]` U32 ids and I32 parents, contiguous, of one token a
/// row of the step.
fn counted(record: &Sampling, rows: usize) -> Result<Counted<'_>> {
    let slots = &record.slots;
    if record.parents.is_bound() {
        let (inputs, parents) = (&record.inputs, &record.parents);
        let shape = parents.shape();
        let row_major = |tensor: &Tensor| tensor.strides() == [shape[1], 1];
        let held = matches!(shape[..], [requests, stride] if requests * stride == rows)
            && inputs.shape() == shape
            && inputs.dtype() == DType::U32
            && parents.dtype() == DType::I32
            && row_major(inputs)
            && row_major(parents);
        if !held {
            return Err(Error::new(format!(
                "sample: a history of {} {:?} ids and {} {shape:?} parents, where {rows} rows \
                 read contiguous U32 ids and I32 parents of [requests, stride]",
                inputs.dtype().name(),
                inputs.shape(),
                parents.dtype().name(),
            )));
        }
        return Ok(Counted {
            extras: 0,
            extra_tokens: slots,
            stride: shape[1],
            inputs,
            parents,
        });
    }
    let (extras, extra_tokens) = match record.extras.is_bound() {
        true => (
            record.extras.shape().get(1).copied().unwrap_or(0),
            &record.extras,
        ),
        false => (0, slots),
    };
    Ok(Counted {
        extras,
        extra_tokens,
        stride: 0,
        inputs: slots,
        parents: slots,
    })
}

/// The largest shaped logit of every row, written into `tokens`: one fused pass over each row.
fn greedy_sample(logits: &Tensor, record: &Sampling, tokens: &mut Tensor) -> Result<()> {
    let (rows, vocabulary) = matrix(logits)?;
    let dtype = match logits.dtype() {
        DType::F32 => "fp32",
        DType::Bf16 => "bf16",
        DType::F16 => "fp16",
        other => return Err(Error::new(format!("sample: {} logits", other.name()))),
    };
    let counted = counted(record, rows)?;
    // Use 32 warps per row when row count is well below SM capacity to saturate memory bandwidth,
    // and 16 warps once enough rows run concurrently to fill the device's multiprocessors.
    let sms = usize::try_from(compute::properties()?.multiprocessors)
        .unwrap_or(1)
        .max(1);
    let warps: i64 = if rows * 4 < sms { 32 } else { 16 };
    let module = compute::module(
        GREEDY_SAMPLE,
        &[
            (
                "dtype",
                Value::Type {
                    name: dtype,
                    aligned: false,
                },
            ),
            ("extras", Value::Integer(counted.extras as i64)),
            ("history", Value::Integer(counted.stride as i64)),
            ("warps", Value::Integer(warps)),
        ],
    )?;
    compute::launch(
        &module,
        Grid::linear(rows),
        &mut [
            Arg::Read(logits),
            Arg::Read(&record.counts),
            Arg::Read(&record.slots),
            Arg::Read(&record.parameters),
            Arg::Read(counted.extra_tokens),
            Arg::Read(counted.inputs),
            Arg::Read(counted.parents),
            Arg::Read(&record.bias),
            Arg::Read(&record.adjustments),
            Arg::Read(&record.bans),
            Arg::Write(tokens),
            Arg::from(rows),
            Arg::from(vocabulary),
        ],
    )
}

/// Every row's shaped logits, `[rows, vocabulary]` F32: biased, banned, penalized and divided by
/// its temperature.
fn logits_shape(logits: &Tensor, record: &Sampling) -> Result<Tensor> {
    let (rows, vocabulary) = matrix(logits)?;
    let counted = counted(record, rows)?;
    let block = lanes(vocabulary);
    let module = compute::module(
        LOGITS_SHAPE,
        &[
            ("logits_ptr", logits_pointer(logits.dtype())?),
            ("counts_ptr", INDICES),
            ("slots_ptr", INDICES),
            ("parameters_ptr", FP32),
            ("extras_ptr", INDICES),
            ("history_ids_ptr", INDICES),
            ("history_parents_ptr", INDICES),
            ("bias_ptr", FP32),
            ("adjustments_ptr", INDICES),
            ("bans_ptr", INDICES),
            ("out_ptr", FP32),
            ("rows", I64),
            ("vocabulary", I32),
            ("divide", I32),
            ("BLOCK", Value::from(block)),
            ("STEP", Value::from(block)),
            ("EXTRAS", Value::from(counted.extras)),
            ("HISTORY", Value::from(counted.stride)),
            ("DIVIDE", Value::Bool(true)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(4)),
        ],
    )?;
    let mut shaped = Tensor::temporary(&[rows, vocabulary], DType::F32);
    compute::launch(
        &module,
        Grid::new([rows, vocabulary.div_ceil(block), 1]),
        &mut [
            Arg::Read(logits),
            Arg::Read(&record.counts),
            Arg::Read(&record.slots),
            Arg::Read(&record.parameters),
            Arg::Read(counted.extra_tokens),
            Arg::Read(counted.inputs),
            Arg::Read(counted.parents),
            Arg::Read(&record.bias),
            Arg::Read(&record.adjustments),
            Arg::Read(&record.bans),
            Arg::Write(&mut shaped),
            Arg::from(rows),
            Arg::from(vocabulary),
            Arg::from(1),
        ],
    )?;
    Ok(shaped)
}

/// One token per row drawn from its shaped logits under its top-k width, nucleus and min-p, into
/// `tokens`, and whether each row's kept candidates formed a distribution, into `valid`.
fn sampling_from_logits(
    shaped: &Tensor,
    record: &Sampling,
    tokens: &mut Tensor,
    valid: &mut Tensor,
) -> Result<()> {
    let (rows, vocabulary) = matrix(shaped)?;
    if vocabulary == 0 || vocabulary > SAMPLING_MAX_VOCABULARY {
        return Err(Error::new(format!(
            "sample: a vocabulary of {vocabulary} is outside 1..={SAMPLING_MAX_VOCABULARY}"
        )));
    }
    let module = compute::module(
        SAMPLING_FROM_LOGITS,
        &[("warps", Value::Integer(SAMPLING_WARPS))],
    )?;
    compute::launch(
        &module,
        Grid::linear(rows),
        &mut [
            Arg::Read(shaped),
            Arg::from(shaped.strides()[0]),
            Arg::from(rows),
            Arg::from(vocabulary),
            Arg::Read(&record.parameters),
            Arg::Read(&record.draws),
            Arg::Write(tokens),
            Arg::Write(valid),
        ],
    )
}

/// The largest value's index of every row, written into `tokens`: the row's width for a row with
/// no numeric value.
fn argmax(values: &Tensor, tokens: &mut Tensor) -> Result<()> {
    let (rows, width) = matrix(values)?;
    let module = compute::module(
        ARGMAX,
        &[
            ("values_ptr", logits_pointer(values.dtype())?),
            ("out_ptr", INDICES),
            ("rows", I64),
            ("WIDTH", Value::from(width)),
            ("BLOCK", Value::from(ARGMAX_BLOCK)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(warps(width))),
        ],
    )?;
    compute::launch(
        &module,
        Grid::linear(rows),
        &mut [Arg::Read(values), Arg::Write(tokens), Arg::from(rows)],
    )
}

// ---------------------------------------------------------------------------
// The scores of the chosen tokens
// ---------------------------------------------------------------------------

/// Each of `tokens`' log-probability under its row's raw `logits` and its competition rank, in one
/// online pass that keeps no `[rows, vocabulary]` log-probabilities.
fn logprob_score(
    logits: &Tensor,
    tokens: &Tensor,
    (logprobs, ranks): (&mut Tensor, &mut Tensor),
    requested: Option<(&Tensor, usize)>,
) -> Result<()> {
    let (rows, columns) = matrix(logits)?;
    let step = lanes(columns);
    let (selected, stride) = match requested {
        Some((_, stride)) => (true, stride),
        None => (false, 0),
    };
    // An unselected call never dereferences `requested_ptr`; reuse an already-initialized input.
    let requested_tensor = requested.map_or(logits, |(tensor, _)| tensor);
    let module = compute::module(
        LOGPROB_SCORE,
        &[
            ("logits_ptr", logits_pointer(logits.dtype())?),
            ("tokens_ptr", INDICES),
            ("out_ptr", FP32),
            ("ranks_ptr", INDICES),
            ("rows", I64),
            ("columns", I32),
            ("STEP", Value::from(step)),
            ("requested_ptr", FP32),
            ("SELECTED", Value::Bool(selected)),
            ("REQUESTED_STRIDE", Value::from(stride)),
            ("LEAST", Value::from(1usize)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(warps(step))),
        ],
    )?;
    compute::launch(
        &module,
        Grid::linear(rows),
        &mut [
            Arg::Read(logits),
            Arg::Read(tokens),
            Arg::Write(logprobs),
            Arg::Write(ranks),
            Arg::from(rows),
            Arg::from(columns),
            Arg::Read(requested_tensor),
        ],
    )
}

/// Every row's log-probabilities, `[rows, columns]` F32.
fn log_softmax(logits: &Tensor, requested: Option<(&Tensor, usize)>) -> Result<Tensor> {
    let (rows, columns) = matrix(logits)?;
    let step = lanes(columns);
    let (selected, stride) = match requested {
        Some((_, stride)) => (true, stride),
        None => (false, 0),
    };
    // An unselected call never dereferences `requested_ptr`; reuse an already-initialized input.
    let requested_tensor = requested.map_or(logits, |(tensor, _)| tensor);
    let module = compute::module(
        LOG_SOFTMAX,
        &[
            ("x_ptr", logits_pointer(logits.dtype())?),
            ("out_ptr", FP32),
            ("columns", I32),
            ("STEP", Value::from(step)),
            ("requested_ptr", FP32),
            ("SELECTED", Value::Bool(selected)),
            ("REQUESTED_STRIDE", Value::from(stride)),
            ("LEAST", Value::from(1usize)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(warps(step))),
        ],
    )?;
    let mut out = Tensor::temporary(&[rows, columns], DType::F32);
    compute::launch(
        &module,
        Grid::linear(rows),
        &mut [
            Arg::Read(logits),
            Arg::Write(&mut out),
            Arg::from(columns),
            Arg::Read(requested_tensor),
        ],
    )?;
    Ok(out)
}

/// Each of `tokens`' entry of its row of `logprobabilities` and its rank.
fn logprob_gather(
    logprobabilities: &Tensor,
    tokens: &Tensor,
    (logprobs, ranks): (&mut Tensor, &mut Tensor),
    requested: Option<(&Tensor, usize)>,
) -> Result<()> {
    let (rows, columns) = matrix(logprobabilities)?;
    let step = lanes(columns);
    let (selected, stride) = match requested {
        Some((_, stride)) => (true, stride),
        None => (false, 0),
    };
    let requested_tensor = requested.map_or(logprobabilities, |(tensor, _)| tensor);
    let module = compute::module(
        LOGPROB_GATHER,
        &[
            ("logprobabilities_ptr", FP32),
            ("tokens_ptr", INDICES),
            ("out_ptr", FP32),
            ("ranks_ptr", INDICES),
            ("rows", I64),
            ("columns", I32),
            ("STEP", Value::from(step)),
            ("requested_ptr", FP32),
            ("SELECTED", Value::Bool(selected)),
            ("REQUESTED_STRIDE", Value::from(stride)),
            ("LEAST", Value::from(1usize)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(warps(step))),
        ],
    )?;
    compute::launch(
        &module,
        Grid::linear(rows),
        &mut [
            Arg::Read(logprobabilities),
            Arg::Read(tokens),
            Arg::Write(logprobs),
            Arg::Write(ranks),
            Arg::from(rows),
            Arg::from(columns),
            Arg::Read(requested_tensor),
        ],
    )
}

/// One selection of `top_logprobs`: the `candidates` largest entries of every chunk of every row
/// of `values` into `kept`, with their ids. A selection over a first selection's candidates reads
/// their `ids` beside them and its whole row as one chunk.
fn select_top(
    values: &Tensor,
    ids: Option<&Tensor>,
    candidates: usize,
    (kept, kept_ids): (&mut Tensor, &mut Tensor),
    requested: Option<(&Tensor, usize)>,
) -> Result<()> {
    let (rows, width) = matrix(values)?;
    let tile = match ids {
        Some(_) => width.max(1).next_power_of_two(),
        None => TOP_LOGPROBS_CHUNK,
    };
    if tile > TOP_LOGPROBS_MAX_CHUNK {
        return Err(Error::new(format!(
            "sample: {width} candidates are wider than one chunk of {TOP_LOGPROBS_MAX_CHUNK}"
        )));
    }
    let chunks = width.div_ceil(tile);
    let (selected, stride) = match requested {
        Some((_, stride)) => (true, stride),
        None => (false, 0),
    };
    let requested_tensor = requested.map_or(values, |(tensor, _)| tensor);
    let module = compute::module(
        TOP_LOGPROBS,
        &[
            ("values_ptr", FP32),
            ("ids_ptr", INDICES),
            ("out_values_ptr", FP32),
            ("out_ids_ptr", INDICES),
            ("width", I32),
            ("tiles", I32),
            ("CANDIDATES", Value::from(candidates)),
            ("TILE", Value::from(tile)),
            ("INDIRECT", Value::Bool(ids.is_some())),
            ("requested_ptr", FP32),
            ("SELECTED", Value::Bool(selected)),
            ("REQUESTED_STRIDE", Value::from(stride)),
            ("LEAST", Value::from(2usize)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(warps(tile))),
        ],
    )?;
    // A direct selection reads no ids: the values stand in their place, never dereferenced.
    compute::launch(
        &module,
        Grid::new([rows, chunks, 1]),
        &mut [
            Arg::Read(values),
            Arg::Read(ids.unwrap_or(values)),
            Arg::Write(kept),
            Arg::Write(kept_ids),
            Arg::from(width),
            Arg::from(chunks),
            Arg::Read(requested_tensor),
        ],
    )
}

/// The `candidates` most likely log-probabilities of every row and their tokens: a first selection
/// keeps each chunk's, and a second selects the row's from them.
fn top_logprobs(
    logprobabilities: &Tensor,
    (values, ids): (&mut Tensor, &mut Tensor),
    requested: Option<(&Tensor, usize)>,
) -> Result<()> {
    let (rows, width) = matrix(logprobabilities)?;
    let candidates = values.shape().get(1).copied().unwrap_or(0);
    let first = width.div_ceil(TOP_LOGPROBS_CHUNK) * candidates;
    if candidates == 0 || first > TOP_LOGPROBS_MAX_CHUNK {
        return Err(Error::new(format!(
            "sample: {candidates} candidates keep {first} of a row of {width}: one to \
             {TOP_LOGPROBS_MAX_CHUNK} expected"
        )));
    }
    let mut chunk_values = Tensor::temporary(&[rows, first], DType::F32);
    let mut chunk_ids = Tensor::temporary(&[rows, first], DType::U32);
    select_top(
        logprobabilities,
        None,
        candidates,
        (&mut chunk_values, &mut chunk_ids),
        requested,
    )?;
    select_top(
        &chunk_values,
        Some(&chunk_ids),
        candidates,
        (values, ids),
        requested,
    )
}

/// The scores of `tokens` under every row's raw `logits` into `logprobs` and `ranks`, and the most
/// likely candidates into `candidates` when the step reports them; `others` are further tokens
/// scored under the same rows (a verification's drafts).
fn score(
    logits: &Tensor,
    tokens: &Tensor,
    (logprobs, ranks): (&mut Tensor, &mut Tensor),
    candidates: Option<(&mut Tensor, &mut Tensor)>,
    others: Option<(&Tensor, &mut Tensor, &mut Tensor)>,
    requested: Option<(&Tensor, usize)>,
) -> Result<()> {
    match candidates {
        // Scores alone take one online pass over each row per scored token set.
        None => {
            logprob_score(logits, tokens, (logprobs, ranks), requested)?;
            if let Some((others, logprobs, ranks)) = others {
                logprob_score(logits, others, (logprobs, ranks), requested)?;
            }
            Ok(())
        }
        // Candidates need the rows' log-probabilities, which every scored set reads.
        Some((values, ids)) => {
            let logprobabilities = log_softmax(logits, requested)?;
            logprob_gather(&logprobabilities, tokens, (logprobs, ranks), requested)?;
            if let Some((others, logprobs, ranks)) = others {
                logprob_gather(&logprobabilities, others, (logprobs, ranks), requested)?;
            }
            top_logprobs(&logprobabilities, (values, ids), requested)
        }
    }
}

// ---------------------------------------------------------------------------
// The kernel
// ---------------------------------------------------------------------------

/// `sample` over the record the step lends (`evoserve::sampling::lent`): a step with no draws
/// takes each row's largest shaped logit in one fused pass; any other shapes its rows and draws
/// from them, writing each row's validity. A step that reports scores has its chosen tokens, and
/// a verification's drafts, scored under the rows' raw logits. A step that lends no record (a
/// drafter's) takes each row's largest raw logit.
struct SampleKernel;

impl Kernel<Sample> for SampleKernel {
    fn launch(&self, args: SampleArgs<'_>) -> Result<()> {
        let (rows, vocabulary) = matrix(args.logits)?;
        if rows == 0 || vocabulary == 0 {
            return Ok(());
        }
        let Some(mut record) = sampling::lent()? else {
            return argmax(args.logits, args.tokens);
        };

        match record.draws.is_bound() {
            false => greedy_sample(args.logits, &record, args.tokens)?,
            true => {
                let shaped = logits_shape(args.logits, &record)?;
                let mut valid = std::mem::replace(&mut record.valid, Tensor::unbound());
                sampling_from_logits(&shaped, &record, args.tokens, &mut valid)?;
                record.valid = valid;
            }
        }

        if record.logprobs.is_bound() {
            let requested = record
                .parameters
                .narrow(1, sampling::parameters::LOGPROBS as usize, 1)?;
            let stride = requested.strides()[0];
            let Sampling {
                logprobs,
                ranks,
                values,
                ids,
                drafts,
                draft_logprobs,
                draft_ranks,
                ..
            } = &mut record;
            let candidates = values.is_bound().then_some((values, ids));
            let others = drafts
                .is_bound()
                .then_some((&*drafts, draft_logprobs, draft_ranks));
            score(
                args.logits,
                args.tokens,
                (logprobs, ranks),
                candidates,
                others,
                Some((&requested, stride)),
            )?;
        }
        Ok(())
    }
}

/// `logprobs`: the scores of one token per row, and the most likely candidates when the call's
/// candidate outputs are wider than zero.
struct LogprobsKernel;

impl Kernel<Logprobs> for LogprobsKernel {
    fn launch(&self, args: LogprobsArgs<'_>) -> Result<()> {
        let (rows, vocabulary) = matrix(args.logits)?;
        if rows == 0 || vocabulary == 0 {
            return Ok(());
        }
        let candidates = args.values.shape().get(1).copied().unwrap_or(0);
        let candidates = (candidates > 0).then_some((args.values, args.ids));
        score(
            args.logits,
            args.tokens,
            (args.logprobs, args.ranks),
            candidates,
            None,
            None,
        )
    }
}

/// Registers the sampling kernels at their operators' names.
pub(crate) fn register() {
    register::kernel::<Sample>("", SampleKernel);
    register::kernel::<Logprobs>("", LogprobsKernel);
    register::kernel::<SlotCommit>("", SlotCommitTriton);
    register::kernel::<VerifyCommit>("", VerifyCommitCuda);
}
