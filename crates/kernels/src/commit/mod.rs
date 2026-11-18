//! The kernel of `ops::commit`'s operator: one Triton program applies a whole step's commit rows,
//! one lane per row.

use ops::commit::{COMMIT_FIELDS, CommitArgs, SlotCommit};
use ops::compute::{self, Arg, File, Source, Value};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result};
use tensor::DType;

use crate::triton::{language, pointer};

/// `slot_commit`'s Triton program.
const SLOT_COMMIT: Source = Source::Triton {
    files: &[File {
        path: "slot_commit.py",
        text: include_str!("slot_commit.py"),
    }],
    module: "slot_commit",
    kernel: "_slot_commit_kernel",
};

/// The element type of the commit table, the tokens, the accepted spans, the next input tokens,
/// the positions, the verified lengths and the penalty counts: the sampler emits i32 end to end.
const INDEX: DType = DType::I32;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<SlotCommit, _>(crate::PACKAGE, "", SlotCommitTriton);
}

/// Refuses `view`, the call's `name`, unless it holds `expected` elements.
fn typed(name: &str, view: &Operand, expected: DType) -> Result<()> {
    if view.dtype == expected {
        return Ok(());
    }
    Err(Error::argument(
        "slot_commit",
        format!(
            "{name} are {}, the kernel reads {}",
            ops::abi::name(view.dtype),
            ops::abi::name(expected)
        ),
    ))
}

/// `slot_commit` on its Triton program.
///
/// The refusals are the whole reason a wrong call fails loudly instead of corrupting a slot's
/// state, and they need no device.
struct SlotCommitTriton;

impl Kernel<SlotCommit> for SlotCommitTriton {
    fn launch(&self, args: CommitArgs) -> Result<()> {
        const NAME: &str = "slot_commit";

        if args.count == 0 {
            return Err(Error::argument(
                NAME,
                "a step of zero rows commits nothing".to_owned(),
            ));
        }
        args.columns.require_rank(NAME, 2)?;
        if args.columns.dim(0) < COMMIT_FIELDS as u64 {
            return Err(Error::argument(
                NAME,
                format!(
                    "the commit table has {} columns, a row is {COMMIT_FIELDS}",
                    args.columns.dim(0)
                ),
            ));
        }
        typed("the commit table", &args.columns, INDEX)?;
        if args.columns.stride(1) != 1 {
            return Err(Error::argument(
                NAME,
                format!(
                    "the commit rows are {} elements apart within a field",
                    args.columns.stride(1)
                ),
            ));
        }
        // The table's capacity is its field stride, the largest bucket's rows for every bucket,
        // so every step of a runner compiles one block.
        let stride = args.columns.stride(0);
        if args.columns.dim(1) < args.count {
            return Err(Error::argument(
                NAME,
                format!(
                    "the commit table holds {} rows, the step commits {}",
                    args.columns.dim(1),
                    args.count
                ),
            ));
        }
        let block = stride.max(args.count).max(1).next_power_of_two();

        for view in [
            &args.tokens,
            &args.valid,
            &args.active,
            &args.continuation,
            &args.points,
        ] {
            view.require_rank(NAME, 1)?;
        }
        // A selection counts when its flags are set, so they are integer: a float flag would
        // truncate. Each is read in its own element type.
        for (name, view) in [
            ("the valid flags", &args.valid),
            ("the active flags", &args.active),
        ] {
            if !matches!(view.dtype, DType::I32 | DType::I64 | DType::U8) {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "{name} are {}, an integer flag is i32, i64 or u8",
                        ops::abi::name(view.dtype)
                    ),
                ));
            }
        }
        for (name, view) in [
            ("the tokens", &args.tokens),
            ("the points", &args.points),
            ("the logical positions", &args.logical),
            ("the sampling positions", &args.sampling),
            ("the next-input tokens", &args.future),
            ("the verified lengths", &args.verified),
            ("the penalty counts", &args.penalties),
        ] {
            typed(name, view, INDEX)?;
        }
        typed("the continuation", &args.continuation, DType::U8)?;
        typed("the predicates", &args.predicates, DType::U8)?;

        args.future.require_rank(NAME, 2)?;
        let slots = args.future.dim(0);
        for (name, view) in [
            ("predicates", &args.predicates),
            ("logical positions", &args.logical),
            ("sampling positions", &args.sampling),
            ("verified lengths", &args.verified),
        ] {
            view.require_rank(NAME, 1)?;
            if view.dim(0) < slots {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "the {name} hold {} slots, the next-input matrix {slots}",
                        view.dim(0)
                    ),
                ));
            }
        }
        args.penalties.require_rank(NAME, 2)?;
        if args.penalties.dim(0) < slots || args.penalties.stride(1) != 1 {
            return Err(Error::argument(
                NAME,
                format!("the penalty counts are not [{slots}, vocabulary] rows"),
            ));
        }
        let vocabulary = args.penalties.dim(1);
        if args.penalties.stride(0) != vocabulary {
            return Err(Error::argument(
                NAME,
                format!(
                    "the penalty rows are {} elements apart, {vocabulary} expected",
                    args.penalties.stride(0)
                ),
            ));
        }

        let index = pointer(INDEX, false);
        let module = compute::module(
            &SLOT_COMMIT,
            &[
                ("columns", index.clone()),
                ("tokens", index.clone()),
                ("valid", pointer(args.valid.dtype, false)),
                ("active", pointer(args.active.dtype, false)),
                ("continuation", Value::of("*u8")),
                ("points", index.clone()),
                ("future", index.clone()),
                ("predicates", Value::of("*u8")),
                ("logical", index.clone()),
                ("sampling", index.clone()),
                ("verified", index.clone()),
                ("penalties", index),
                ("count", Value::of("i64")),
                ("INDEX", language(INDEX)),
                ("VERIFIED", language(INDEX)),
                ("PENALTY_DTYPE", language(INDEX)),
                ("STRIDE", stride.into()),
                ("FUTURE_STRIDE", args.future.stride(0).into()),
                ("VOCAB", vocabulary.into()),
                ("BLOCK", block.into()),
                // The commit is latency-bound state movement, not a throughput kernel.
                ("num_warps", 4_i64.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [
                Arg::Read(&args.columns),
                Arg::Read(&args.tokens),
                Arg::Read(&args.valid),
                Arg::Read(&args.active),
                Arg::Read(&args.continuation),
                Arg::Read(&args.points),
                Arg::Write(&args.future),
                Arg::Write(&args.predicates),
                Arg::Write(&args.logical),
                Arg::Write(&args.sampling),
                Arg::Write(&args.verified),
                Arg::Write(&args.penalties),
                Arg::I64(args.count as i64),
            ],
        )
    }
}
