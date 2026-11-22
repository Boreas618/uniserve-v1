//! The kernel of the operator every step begins with (`evoserve::progress::PrepareInputs`): a
//! step's inputs from the requests' progress on the device, one Triton program a row.

use evoserve::compute::{self, Arg, Grid, Source, Value};
use evoserve::kernel::Kernel;
use evoserve::progress::{PrepareArgs, PrepareInputs};
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, kernel_file, register};

const PREPARE_INPUTS: Source = Source::Triton {
    files: &[kernel_file!(
        "prepare_inputs.py",
        "sequence/progress/prepare_inputs.py"
    )],
    module: "prepare_inputs",
    kernel: "prepare_inputs",
};

/// The tokens one block of a row's program covers: a verification's tokens in one, a prompt
/// chunk's in turns.
const BLOCK: usize = 64;

fn refused(reason: String) -> Error {
    Error::new(format!("prepare_inputs: {reason}"))
}

/// A pointer of the launch to elements of `dtype`.
fn pointer(dtype: DType) -> Value {
    let name = match dtype {
        DType::U32 => "*u32",
        DType::I32 => "*i32",
        _ => "*fp32",
    };
    Value::Type {
        name,
        aligned: false,
    }
}

/// Refuses `tensor`, the operand `name`, unless it is contiguous `shape` of `dtype`, a `None`
/// extent matching any.
fn operand(name: &str, tensor: &Tensor, dtype: DType, shape: &[Option<usize>]) -> Result<()> {
    let dims = tensor.shape();
    let shaped = dims.len() == shape.len()
        && dims
            .iter()
            .zip(shape)
            .all(|(dim, expected)| expected.is_none_or(|expected| expected == *dim));
    let contiguous = {
        let mut stride = 1;
        let mut contiguous = true;
        for (dim, held) in dims.iter().zip(tensor.strides()).rev() {
            contiguous &= *dim == 1 || held == stride;
            stride *= dim;
        }
        contiguous
    };
    if tensor.dtype() != dtype || !shaped || !contiguous {
        return Err(refused(format!(
            "{name} are {} {dims:?}, the kernel reads contiguous {} {shape:?}",
            tensor.dtype().name(),
            dtype.name()
        )));
    }
    Ok(())
}

/// `prepare_inputs` on its Triton program.
struct PrepareInputsTriton;

impl Kernel<PrepareInputs> for PrepareInputsTriton {
    fn launch(&self, args: PrepareArgs<'_>) -> Result<()> {
        let slots = args.lengths.len();
        let rows = args.rows.len();
        let tokens = args.ids.len();
        let width = args.future.shape().get(1).copied().unwrap_or(0);
        let pages = args.tables.shape().get(1).copied().unwrap_or(0);
        let state_pages = args.state_tables.shape().get(1).copied().unwrap_or(0);
        if args.page == 0 || width == 0 || pages == 0 || state_pages == 0 {
            return Err(refused(format!(
                "pages of {} tokens, futures {width} wide, tables of {pages} pages and state \
                 tables of {state_pages} pages",
                args.page
            )));
        }

        operand("the lengths", args.lengths, DType::I32, &[Some(slots)])?;
        operand(
            "the logical positions",
            args.logical,
            DType::I32,
            &[Some(slots)],
        )?;
        operand(
            "the sampling positions",
            args.sampling,
            DType::I32,
            &[Some(slots)],
        )?;
        let future = [Some(slots), Some(width)];
        operand("the future tokens", args.future, DType::U32, &future)?;
        let parents = args.future_parents;
        operand("the future tokens' parents", parents, DType::I32, &future)?;
        operand("the rows", args.rows, DType::U32, &[Some(rows), Some(8)])?;
        operand("the staged ids", args.staged, DType::U32, &[Some(tokens)])?;
        let positions = args.staged_positions;
        operand(
            "the staged positions",
            positions,
            DType::I32,
            &[Some(tokens)],
        )?;
        operand(
            "the staged cache slots",
            args.staged_slots,
            DType::U32,
            &[Some(tokens)],
        )?;
        operand(
            "the page tables",
            args.tables,
            DType::U32,
            &[Some(rows), Some(pages)],
        )?;
        operand(
            "the writable bits",
            args.writable,
            DType::U32,
            &[Some(rows), Some(pages)],
        )?;
        operand("the seeds", args.seeds, DType::U32, &[Some(rows), Some(2)])?;
        operand(
            "the state tables",
            args.state_tables,
            DType::U32,
            &[Some(rows), Some(state_pages)],
        )?;
        operand(
            "the staged following tokens",
            args.staged_following,
            DType::U32,
            &[Some(rows)],
        )?;
        operand("the ids", args.ids, DType::U32, &[Some(tokens)])?;
        operand("the parents", args.parents, DType::I32, &[Some(tokens)])?;
        operand("the positions", args.positions, DType::I32, &[Some(tokens)])?;
        operand("the cache slots", args.slots, DType::U32, &[Some(tokens)])?;
        operand(
            "the draws",
            args.draws,
            DType::F32,
            &[Some(2), Some(tokens)],
        )?;
        operand(
            "the sequence lengths",
            args.seq_lens,
            DType::U32,
            &[Some(rows)],
        )?;
        operand(
            "the checkpoints",
            args.checkpoints,
            DType::U32,
            &[Some(rows)],
        )?;
        operand(
            "the checkpoint blocks",
            args.checkpoint_blocks,
            DType::U32,
            &[Some(rows)],
        )?;
        operand("the refusals", args.refused, DType::U32, &[Some(rows)])?;
        operand(
            "the following tokens",
            args.following,
            DType::U32,
            &[Some(tokens)],
        )?;
        operand(
            "the draw positions",
            args.drawn,
            DType::I32,
            &[Some(tokens)],
        )?;
        if rows == 0 {
            return Ok(());
        }

        let integer = Value::Type {
            name: "i64",
            aligned: false,
        };
        let module = compute::module(
            PREPARE_INPUTS,
            &[
                ("lengths", pointer(DType::I32)),
                ("future", pointer(DType::U32)),
                ("future_parents", pointer(DType::I32)),
                ("logical", pointer(DType::I32)),
                ("sampling", pointer(DType::I32)),
                ("rows", pointer(DType::U32)),
                ("staged", pointer(DType::U32)),
                ("staged_positions", pointer(DType::I32)),
                ("staged_slots", pointer(DType::U32)),
                ("tables", pointer(DType::U32)),
                ("writable", pointer(DType::U32)),
                ("seeds", pointer(DType::U32)),
                ("state_tables", pointer(DType::U32)),
                ("staged_following", pointer(DType::U32)),
                ("ids", pointer(DType::U32)),
                ("parents", pointer(DType::I32)),
                ("positions", pointer(DType::I32)),
                ("slots", pointer(DType::U32)),
                ("draws", pointer(DType::F32)),
                ("seq_lens", pointer(DType::U32)),
                ("checkpoints", pointer(DType::U32)),
                ("checkpoint_blocks", pointer(DType::U32)),
                ("refused", pointer(DType::U32)),
                ("following", pointer(DType::U32)),
                ("drawn", pointer(DType::I32)),
                ("tokens", integer.clone()),
                ("pages", integer.clone()),
                ("state_pages", integer.clone()),
                ("state_page", integer),
                ("width", Value::from(width)),
                ("page_tokens", Value::from(args.page)),
                ("block", Value::from(BLOCK)),
                ("num_warps", Value::Integer(2)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::linear(rows),
            &mut [
                Arg::Read(args.lengths),
                Arg::Read(args.future),
                Arg::Read(args.future_parents),
                Arg::Read(args.logical),
                Arg::Read(args.sampling),
                Arg::Read(args.rows),
                Arg::Read(args.staged),
                Arg::Read(args.staged_positions),
                Arg::Read(args.staged_slots),
                Arg::Read(args.tables),
                Arg::Read(args.writable),
                Arg::Read(args.seeds),
                Arg::Read(args.state_tables),
                Arg::Read(args.staged_following),
                Arg::Write(args.ids),
                Arg::Write(args.parents),
                Arg::Write(args.positions),
                Arg::Write(args.slots),
                Arg::Write(args.draws),
                Arg::Write(args.seq_lens),
                Arg::Write(args.checkpoints),
                Arg::Write(args.checkpoint_blocks),
                Arg::Write(args.refused),
                Arg::Write(args.following),
                Arg::Write(args.drawn),
                Arg::from(tokens),
                Arg::from(pages),
                Arg::from(state_pages),
                Arg::from(args.state_page),
            ],
        )
    }
}

/// Registers the kernel at its operator's name.
pub(crate) fn register() {
    register::kernel::<PrepareInputs>("", PrepareInputsTriton);
}
