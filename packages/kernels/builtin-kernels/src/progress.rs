//! The kernels of the requests' progress on the device (`evoserve::progress`): the operator every
//! step begins with (`PrepareInputs`), a step's inputs from the progress, one Triton program a row;
//! and the two the base calls after the step's forward, the commit of the step's commit flags and
//! proposal into the progress (`Commit`), one Triton program a row, with the copy of the proposal's
//! distributions into the slots that keep them, one Triton program a tile of a proposed column of a
//! row, and the moves of the cache
//! entries of a tree path it compacted (`CompactEntries`), one Triton program a row, field view and
//! chunk of an entry.

use std::collections::BTreeMap;

use evoserve::compute::{self, Arg, Grid, Source, Value};
use evoserve::kernel::{Kernel, Op};
use evoserve::progress::{
    Commit, CommitArgs, CompactEntries, CompactEntriesArgs, PrepareArgs, PrepareInputs,
};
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

const COMMIT: Source = Source::Triton {
    files: &[kernel_file!("commit.py", "sequence/commit/commit.py")],
    module: "commit",
    kernel: "commit",
};

const COMMIT_DISTRIBUTIONS: Source = Source::Triton {
    files: &[kernel_file!("commit.py", "sequence/commit/commit.py")],
    module: "commit",
    kernel: "commit_distributions",
};

const COMPACT_ENTRIES: Source = Source::Triton {
    files: &[kernel_file!(
        "compact_entries.py",
        "sequence/commit/compact_entries.py"
    )],
    module: "compact_entries",
    kernel: "compact_entries",
};

/// The tokens one block of a row's program covers: a verification's tokens in one, a prompt
/// chunk's in turns.
const BLOCK: usize = 64;

/// The fewest and the most tokens one pass of a `commit` program covers: a verification's row in
/// one pass, a prompt chunk's moves cleared in turns.
const COMMIT_BLOCK: (usize, usize) = (128, 1024);

/// The tokens of a distribution one `commit_distributions` program copies.
const DISTRIBUTION_BLOCK: usize = 2048;

/// The views one `compact_entries` launch moves the entries of: the program's pointer parameters.
const VIEWS: usize = 32;

/// The words of an entry one `compact_entries` program moves, and the tokens it reads for moves
/// at once.
const COMPACT_BLOCK: usize = 256;
const COMPACT_SCAN: usize = 64;

/// The layer fields one pass of a `prepare_inputs` program reads the state tables of.
const FIELD_BLOCK: usize = 64;

/// The fields of a row of a step's `rows`, and of a row of `commit`'s `sampled`.
const FIELDS: usize = 6;
const SAMPLED: usize = 3;

fn refused(operator: &str, reason: String) -> Error {
    Error::new(format!("{operator}: {reason}"))
}

/// A pointer of the launch to elements of `dtype`.
fn pointer(dtype: DType) -> Value {
    let name = match dtype {
        DType::U32 => "*u32",
        DType::I32 => "*i32",
        DType::U8 => "*u8",
        DType::I64 => "*i64",
        _ => "*fp32",
    };
    Value::Type {
        name,
        aligned: false,
    }
}

/// The launch type of a 64-bit integer argument.
const INTEGER: Value = Value::Type {
    name: "i64",
    aligned: false,
};

/// Whether `tensor` is row-major contiguous.
fn contiguous(tensor: &Tensor) -> bool {
    let mut stride = 1;
    let mut contiguous = true;
    for (dim, held) in tensor.shape().iter().zip(tensor.strides()).rev() {
        contiguous &= *dim == 1 || held == stride;
        stride *= dim;
    }
    contiguous
}

/// Refuses `tensor`, the operand `name` of `operator`, unless it is contiguous `shape` of `dtype`,
/// a `None` extent matching any.
fn operand(
    operator: &str,
    name: &str,
    tensor: &Tensor,
    dtype: DType,
    shape: &[Option<usize>],
) -> Result<()> {
    let dims = tensor.shape();
    let shaped = dims.len() == shape.len()
        && dims
            .iter()
            .zip(shape)
            .all(|(dim, expected)| expected.is_none_or(|expected| expected == *dim));
    if tensor.dtype() != dtype || !shaped || !contiguous(tensor) {
        return Err(refused(
            operator,
            format!(
                "{name} are {} {dims:?}, the kernel reads contiguous {} {shape:?}",
                tensor.dtype().name(),
                dtype.name()
            ),
        ));
    }
    Ok(())
}

/// `prepare_inputs` on its Triton program.
struct PrepareInputsTriton;

impl Kernel<PrepareInputs> for PrepareInputsTriton {
    fn launch(&self, args: PrepareArgs<'_>) -> Result<()> {
        let operand = |name: &str, tensor: &Tensor, dtype, shape: &[Option<usize>]| {
            operand(PrepareInputs::NAME, name, tensor, dtype, shape)
        };
        let slots = args.lengths.len();
        let rows = args.rows.len();
        let tokens = args.ids.len();
        let width = args.future.shape().get(1).copied().unwrap_or(0);
        let (layers, pages) = match args.tables.shape()[..] {
            [layers, _, pages] => (layers, pages),
            _ => (0, 0),
        };
        let (columns, fields) = match args.state_tables.shape()[..] {
            [_, columns, fields] => (columns, fields),
            _ => (0, 0),
        };
        if args.page == 0 || width == 0 || pages == 0 || columns == 0 {
            return Err(refused(
                PrepareInputs::NAME,
                format!(
                    "pages of {} positions, futures {width} wide, tables {:?} and state tables \
                     {:?}: [layers, rows, pages] and [rows, columns, fields] of at least one page \
                     and one column expected",
                    args.page,
                    args.tables.shape(),
                    args.state_tables.shape()
                ),
            ));
        }
        // A KV entry names the bytes `[index · align, index · align + page_bytes)` of the arena,
        // which the kernel checks against the bound: at no alignment every entry would name the
        // arena's first page, and a page of no bytes would be checked by its start alone.
        if args.align == 0 || args.page_bytes == 0 {
            return Err(refused(
                PrepareInputs::NAME,
                format!(
                    "pages of {} bytes at an alignment of {}: a page of bytes at an alignment \
                     expected",
                    args.page_bytes, args.align
                ),
            ));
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
        operand(
            "the rows",
            args.rows,
            DType::U32,
            &[Some(rows), Some(FIELDS)],
        )?;
        operand("the staged ids", args.staged, DType::U32, &[Some(tokens)])?;
        let positions = args.staged_positions;
        operand(
            "the staged positions",
            positions,
            DType::I32,
            &[Some(tokens)],
        )?;
        operand(
            "the page tables",
            args.tables,
            DType::U32,
            &[Some(layers), Some(rows), Some(pages)],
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
            &[Some(rows), Some(columns), Some(fields)],
        )?;
        operand(
            "the state alignments",
            args.state_aligns,
            DType::U32,
            &[Some(fields)],
        )?;
        operand(
            "the staged following tokens",
            args.staged_following,
            DType::U32,
            &[Some(rows)],
        )?;
        operand("the arena's bound", args.bound, DType::I64, &[Some(3)])?;
        operand(
            "the state page bytes",
            args.state_bytes,
            DType::I64,
            &[Some(fields)],
        )?;
        // A step keeps a token page of every field for every token, or none.
        let token_columns = args.token_pages.shape().get(1).copied().unwrap_or(0);
        if token_columns != 0 && token_columns != tokens {
            return Err(refused(
                PrepareInputs::NAME,
                format!(
                    "token pages of {token_columns} tokens for a step of {tokens}: every token's \
                     or none expected"
                ),
            ));
        }
        let token_shape = [Some(fields), Some(token_columns)];
        // The token pages are the head of the runner's pages of its largest strided step: each
        // field's row is contiguous, the rows `token_stride` apart.
        let token_pages = args.token_pages;
        let token_stride = token_pages.strides().first().copied().unwrap_or(0);
        if token_pages.dtype() != DType::I64
            || token_pages.shape() != [fields, token_columns]
            || (token_columns > 1 && token_pages.strides().get(1) != Some(&1))
        {
            return Err(refused(
                PrepareInputs::NAME,
                format!(
                    "the token pages are {} {:?} at strides {:?}, the kernel reads I64 \
                     {token_shape:?} of rows each contiguous",
                    token_pages.dtype().name(),
                    token_pages.shape(),
                    token_pages.strides()
                ),
            ));
        }
        operand("the step pages", args.step_pages, DType::I64, &token_shape)?;
        operand("the ids", args.ids, DType::U32, &[Some(tokens)])?;
        operand("the parents", args.parents, DType::I32, &[Some(tokens)])?;
        operand("the positions", args.positions, DType::I32, &[Some(tokens)])?;
        operand(
            "the cache slots",
            args.slots,
            DType::U32,
            &[Some(layers), Some(tokens)],
        )?;
        // Two draws a token, then the draft draws of a deployment whose drafter draws its
        // drafts, one a depth (`PrepareArgs::draws`).
        operand("the draws", args.draws, DType::F32, &[None, Some(tokens)])?;
        let draft_draws = match args.draws.shape()[..] {
            [stages, _] if stages >= 2 => stages - 2,
            _ => {
                return Err(refused(
                    PrepareInputs::NAME,
                    format!(
                        "draws {:?}: at least the sampling and acceptance draws of each token",
                        args.draws.shape()
                    ),
                ));
            }
        };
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
            "the state pages",
            args.state_pages,
            DType::I64,
            &[Some(fields), Some(rows)],
        )?;
        operand(
            "the checkpoint pages",
            args.checkpoint_pages,
            DType::I64,
            &[Some(fields), Some(rows)],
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
        operand(
            "the draft rows",
            args.draft_rows,
            DType::I32,
            &[Some(tokens)],
        )?;
        if rows == 0 {
            return Ok(());
        }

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
                ("tables", pointer(DType::U32)),
                ("writable", pointer(DType::U32)),
                ("seeds", pointer(DType::U32)),
                ("state_tables", pointer(DType::U32)),
                ("state_aligns", pointer(DType::U32)),
                ("staged_following", pointer(DType::U32)),
                ("ids", pointer(DType::U32)),
                ("parents", pointer(DType::I32)),
                ("positions", pointer(DType::I32)),
                ("slots", pointer(DType::U32)),
                ("draws", pointer(DType::F32)),
                ("seq_lens", pointer(DType::U32)),
                ("checkpoints", pointer(DType::U32)),
                ("state_pages", pointer(DType::I64)),
                ("checkpoint_pages", pointer(DType::I64)),
                ("refused", pointer(DType::U32)),
                ("following", pointer(DType::U32)),
                ("drawn", pointer(DType::I32)),
                ("draft_rows", pointer(DType::I32)),
                ("bound", pointer(DType::I64)),
                ("state_bytes", pointer(DType::I64)),
                ("token_pages", pointer(DType::I64)),
                ("step_pages", pointer(DType::I64)),
                ("token_columns", INTEGER),
                ("token_stride", INTEGER),
                ("align", INTEGER),
                ("page_bytes", INTEGER),
                ("tokens", INTEGER),
                ("layers", INTEGER),
                ("pages", INTEGER),
                ("fields", INTEGER),
                ("columns", INTEGER),
                ("width", Value::from(width)),
                ("page_tokens", Value::from(args.page)),
                ("block", Value::from(BLOCK)),
                ("FIELD_BLOCK", Value::from(FIELD_BLOCK)),
                ("DRAFT_DRAWS", Value::from(draft_draws)),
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
                Arg::Read(args.tables),
                Arg::Read(args.writable),
                Arg::Read(args.seeds),
                Arg::Read(args.state_tables),
                Arg::Read(args.state_aligns),
                Arg::Read(args.staged_following),
                Arg::Write(args.ids),
                Arg::Write(args.parents),
                Arg::Write(args.positions),
                Arg::Write(args.slots),
                Arg::Write(args.draws),
                Arg::Write(args.seq_lens),
                Arg::Write(args.checkpoints),
                Arg::Write(args.state_pages),
                Arg::Write(args.checkpoint_pages),
                Arg::Write(args.refused),
                Arg::Write(args.following),
                Arg::Write(args.drawn),
                Arg::Write(args.draft_rows),
                Arg::Read(args.bound),
                Arg::Read(args.state_bytes),
                Arg::Read(args.token_pages),
                Arg::Write(args.step_pages),
                Arg::from(token_columns),
                Arg::from(token_stride),
                Arg::from(args.align),
                Arg::from(args.page_bytes),
                Arg::from(tokens),
                Arg::from(layers),
                Arg::from(pages),
                Arg::from(fields),
                Arg::from(columns),
            ],
        )
    }
}

/// `commit` on its Triton program, one program a row. An unbound tensor the call lends none of
/// is never read, and a bound tensor of the same element type stands in its place at the launch.
struct CommitTriton;

impl Kernel<Commit> for CommitTriton {
    fn launch(&self, args: CommitArgs<'_>) -> Result<()> {
        let operand = |name: &str, tensor: &Tensor, dtype, shape: &[Option<usize>]| {
            operand(Commit::NAME, name, tensor, dtype, shape)
        };
        let rows = args.rows.len();
        let tokens = args.positions.len();
        let logits = args.tokens.len();
        let slots = args.penalties.len();
        let width = args.future.shape().get(1).copied().unwrap_or(0);
        if width == 0 || args.vocabulary == 0 {
            return Err(refused(
                Commit::NAME,
                format!(
                    "futures {width} wide over a vocabulary of {}",
                    args.vocabulary
                ),
            ));
        }

        operand(
            "the rows",
            args.rows,
            DType::U32,
            &[Some(rows), Some(FIELDS)],
        )?;
        operand(
            "the sampled rows",
            args.sampled,
            DType::U32,
            &[Some(rows), Some(SAMPLED)],
        )?;
        operand("the tokens", args.tokens, DType::U32, &[Some(logits)])?;
        let stands_all = !args.commit.is_bound();
        if !stands_all {
            operand("the commit flags", args.commit, DType::U32, &[Some(logits)])?;
        }
        let proposes = args.proposal.is_bound();
        if proposes != args.proposal_parents.is_bound() {
            return Err(refused(
                Commit::NAME,
                "a proposal's tokens and parents are lent together".to_owned(),
            ));
        }
        let proposal = [Some(rows), Some(width - 1)];
        if proposes {
            operand("the proposal", args.proposal, DType::U32, &proposal)?;
            let parents = args.proposal_parents;
            operand("the proposal's parents", parents, DType::I32, &proposal)?;
        }
        // The distributions a row's proposed tokens were drawn from and the slots' table of
        // them, `[rows, width − 1, vocabulary]` and `[slots + 1, width − 1, vocabulary]`: copied
        // when both are lent, nothing otherwise.
        let distributed = args.proposal_distributions.is_bound() && args.distributions.is_some();
        if args.proposal_distributions.is_bound() && !proposes {
            return Err(refused(
                Commit::NAME,
                "a proposal's distributions are lent with its tokens".to_owned(),
            ));
        }
        if distributed {
            let shape = [Some(rows), Some(width - 1), Some(args.vocabulary)];
            let drawn = args.proposal_distributions;
            operand("the proposal's distributions", drawn, DType::F32, &shape)?;
        }
        if let Some(table) = args.distributions.as_deref() {
            let shape = [Some(slots + 1), Some(width - 1), Some(args.vocabulary)];
            operand("the draft distributions", table, DType::F32, &shape)?;
        }
        operand("the positions", args.positions, DType::I32, &[Some(tokens)])?;
        operand(
            "the draw positions",
            args.drawn,
            DType::I32,
            &[Some(tokens)],
        )?;
        operand("the parents", args.parents, DType::I32, &[Some(tokens)])?;
        operand("the token ids", args.ids, DType::U32, &[Some(tokens)])?;
        operand("the lengths", args.lengths, DType::I32, &[Some(slots + 1)])?;
        let future = [Some(slots + 1), Some(width)];
        operand("the future tokens", args.future, DType::U32, &future)?;
        let parents = &*args.future_parents;
        operand("the future tokens' parents", parents, DType::I32, &future)?;
        let slot_rows = [Some(slots + 1)];
        operand(
            "the logical positions",
            args.logical,
            DType::I32,
            &slot_rows,
        )?;
        operand(
            "the sampling positions",
            args.sampling,
            DType::I32,
            &slot_rows,
        )?;
        let counted = [Some(slots), Some(args.vocabulary)];
        operand("the penalty counts", args.penalties, DType::I32, &counted)?;
        // The ids before each slot's next token, `[slots + 1, history]`: none for a model that
        // reads no token ids, whose launch reads and writes no history.
        let history = match args.history.as_deref() {
            Some(held) => {
                let history = held.shape().get(1).copied().unwrap_or(0);
                let shape = [Some(slots + 1), Some(history)];
                operand("the token history", held, DType::U32, &shape)?;
                if history == 0 {
                    return Err(refused(
                        Commit::NAME,
                        "a token history of no id a slot".to_owned(),
                    ));
                }
                history
            }
            None => 0,
        };
        operand(
            "the committed counts",
            args.committed,
            DType::U32,
            &[Some(rows)],
        )?;
        operand(
            "the state sources",
            args.state_from,
            DType::I32,
            &[Some(rows)],
        )?;
        operand(
            "the entry sources",
            args.cache_from,
            DType::I32,
            &[Some(tokens)],
        )?;
        operand(
            "the entry targets",
            args.cache_into,
            DType::I32,
            &[Some(tokens)],
        )?;
        if rows == 0 {
            return Ok(());
        }

        let block = width
            .next_power_of_two()
            .clamp(COMMIT_BLOCK.0, COMMIT_BLOCK.1);
        let columns = (width - 1).max(1).next_power_of_two();
        let history_block = history.max(1).next_power_of_two();
        let module = compute::module(
            COMMIT,
            &[
                ("rows", pointer(DType::U32)),
                ("sampled", pointer(DType::U32)),
                ("tokens", pointer(DType::U32)),
                ("commit", pointer(DType::U32)),
                ("proposal", pointer(DType::U32)),
                ("proposal_parents", pointer(DType::I32)),
                ("positions", pointer(DType::I32)),
                ("drawn", pointer(DType::I32)),
                ("parents", pointer(DType::I32)),
                ("ids", pointer(DType::U32)),
                ("lengths", pointer(DType::I32)),
                ("future", pointer(DType::U32)),
                ("future_parents", pointer(DType::I32)),
                ("logical", pointer(DType::I32)),
                ("sampling", pointer(DType::I32)),
                ("penalties", pointer(DType::I32)),
                ("history", pointer(DType::U32)),
                ("committed", pointer(DType::U32)),
                ("state_from", pointer(DType::I32)),
                ("cache_from", pointer(DType::I32)),
                ("cache_into", pointer(DType::I32)),
                ("slots", INTEGER),
                ("token_count", INTEGER),
                ("logit_count", INTEGER),
                ("vocabulary", INTEGER),
                ("WIDTH", Value::from(width)),
                ("STANDS_ALL", Value::Bool(stands_all)),
                ("PROPOSES", Value::Bool(proposes)),
                ("BLOCK", Value::from(block)),
                ("COLUMNS", Value::from(columns)),
                ("HISTORY", Value::from(history)),
                ("HISTORY_BLOCK", Value::from(history_block)),
                ("num_warps", Value::Integer(4)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::linear(rows),
            &mut [
                Arg::Read(args.rows),
                Arg::Read(args.sampled),
                Arg::Read(args.tokens),
                Arg::Read(stand_in(args.commit, !stands_all, args.tokens)),
                Arg::Read(stand_in(args.proposal, proposes, args.tokens)),
                Arg::Read(stand_in(args.proposal_parents, proposes, args.positions)),
                Arg::Read(args.positions),
                Arg::Read(args.drawn),
                Arg::Read(args.parents),
                Arg::Read(args.ids),
                Arg::Write(args.lengths),
                Arg::Write(args.future),
                Arg::Write(args.future_parents),
                Arg::Write(args.logical),
                Arg::Write(args.sampling),
                Arg::Write(args.penalties),
                // A model of no token history: the tokens stand in, which the program never
                // reads or writes.
                match args.history {
                    Some(history) => Arg::Write(history),
                    None => Arg::Read(args.tokens),
                },
                Arg::Write(args.committed),
                Arg::Write(args.state_from),
                Arg::Write(args.cache_from),
                Arg::Write(args.cache_into),
                Arg::from(slots),
                Arg::from(tokens),
                Arg::from(logits),
                Arg::from(args.vocabulary),
            ],
        )?;

        // Behind the commit on the stream, the distributions of every row whose proposal it
        // installed (`commit.py`, `commit_distributions`), which reads the rows' committed counts.
        let (Some(table), true) = (args.distributions, distributed) else {
            return Ok(());
        };
        if width < 2 {
            return Ok(());
        }
        let module = compute::module(
            COMMIT_DISTRIBUTIONS,
            &[
                ("rows", pointer(DType::U32)),
                ("sampled", pointer(DType::U32)),
                ("committed", pointer(DType::U32)),
                ("proposal_distributions", pointer(DType::F32)),
                ("distributions", pointer(DType::F32)),
                ("slots", INTEGER),
                ("vocabulary", INTEGER),
                ("WIDTH", Value::from(width)),
                ("BLOCK", Value::from(DISTRIBUTION_BLOCK)),
                ("num_warps", Value::Integer(4)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::new([
                rows,
                width - 1,
                args.vocabulary.div_ceil(DISTRIBUTION_BLOCK),
            ]),
            &mut [
                Arg::Read(args.rows),
                Arg::Read(args.sampled),
                Arg::Read(args.committed),
                Arg::Read(args.proposal_distributions),
                Arg::Write(table),
                Arg::from(slots),
                Arg::from(args.vocabulary),
            ],
        )
    }
}

/// The tensor a launch reads for `tensor`: itself when it is bound, else `other`, a bound tensor
/// of its element type, which the program never reads.
fn stand_in<'t>(tensor: &'t Tensor, held: bool, other: &'t Tensor) -> &'t Tensor {
    match held {
        true => tensor,
        false => other,
    }
}

/// The layout of a field view `compact_entries` moves the entries of, in the words the launch
/// reads it in: the units, the slots of a unit, the words of an entry, the words between two units
/// and between two entries of a unit, and whether a word is 32 bits (else a byte).
type Layout = (usize, usize, usize, usize, usize, bool);

/// The layout of `view`, a `[units, page, entry]` view whose entry is unit-strided: in 32-bit
/// words when its start, entries and strides are whole words, else in bytes.
fn layout(view: &Tensor) -> Result<Layout> {
    let (shape, strides) = (view.shape(), view.strides());
    let [units, page, entry] = shape[..] else {
        return Err(refused(
            CompactEntries::NAME,
            format!("a field view is [units, page, entry], not {shape:?}"),
        ));
    };
    if entry > 1 && strides[2] != 1 {
        return Err(refused(
            CompactEntries::NAME,
            format!(
                "an entry is unit-strided, not {} elements apart",
                strides[2]
            ),
        ));
    }
    let size = view.dtype().size();
    let bytes = [
        entry * size,
        strides[0] * size,
        strides[1] * size,
        view.offset() * size,
    ];
    let words = bytes.iter().all(|bytes| bytes % 4 == 0);
    let word = if words { 4 } else { 1 };
    Ok((
        units,
        page,
        bytes[0] / word,
        bytes[1] / word,
        bytes[2] / word,
        words,
    ))
}

/// `compact_entries` on its Triton program: the views of one layout move in one launch of up to
/// [`VIEWS`] views, each program a row's moves over one view and one chunk of the entry.
struct CompactEntriesTriton;

impl Kernel<CompactEntries> for CompactEntriesTriton {
    fn launch(&self, args: CompactEntriesArgs<'_>) -> Result<()> {
        let rows = args.rows.len();
        let tokens = args.into.len();
        let layers = args.slots.shape().first().copied().unwrap_or(0);
        let name = CompactEntries::NAME;
        operand(
            name,
            "the rows",
            args.rows,
            DType::U32,
            &[Some(rows), Some(FIELDS)],
        )?;
        operand(
            name,
            "the cache slots",
            args.slots,
            DType::U32,
            &[Some(layers), Some(tokens)],
        )?;
        // The views list each layer's fields in turn, so view `v` lies in layer `v / fields`.
        let views = args.views.len();
        if views > 0 && (layers == 0 || !views.is_multiple_of(layers)) {
            return Err(refused(
                name,
                format!("{views} field views do not list the fields of {layers} layers in turn"),
            ));
        }
        let fields = views / layers.max(1);
        operand(
            name,
            "the entry targets",
            args.into,
            DType::I32,
            &[Some(tokens)],
        )?;
        operand(
            name,
            "the entry sources",
            args.from,
            DType::I32,
            &[Some(tokens)],
        )?;

        // The views of one layout move together, each with its layer.
        let mut layouts: BTreeMap<Layout, Vec<(usize, &mut Tensor)>> = BTreeMap::new();
        for (index, view) in args.views.into_iter().enumerate() {
            layouts
                .entry(layout(view)?)
                .or_default()
                .push((index / fields, view));
        }
        if rows == 0 || tokens == 0 {
            return Ok(());
        }

        for ((units, page, entry, unit_stride, slot_stride, words), views) in layouts {
            if units == 0 || page == 0 || entry == 0 {
                continue;
            }
            let word = if words { DType::U32 } else { DType::U8 };
            // The launch binds each view as the words it moves: the same bytes of the field's
            // storage, the element type its pointers state (a bf16 field's entries as `u32`).
            let mut views = views
                .into_iter()
                .map(|(layer, view)| Ok((layer, view.view_as(word)?)))
                .collect::<Result<Vec<_>>>()?;
            let block = entry.next_power_of_two().min(COMPACT_BLOCK);
            let module = compute::module(
                COMPACT_ENTRIES,
                &(0..VIEWS)
                    .map(|v| (VIEW_NAMES[v], pointer(word)))
                    .chain((0..VIEWS).map(|v| (LAYER_NAMES[v], INTEGER)))
                    .chain([
                        ("rows", pointer(DType::U32)),
                        ("slots", pointer(DType::U32)),
                        ("cache_into", pointer(DType::I32)),
                        ("cache_from", pointer(DType::I32)),
                        ("unit_stride", INTEGER),
                        ("slot_stride", INTEGER),
                        ("units", INTEGER),
                        ("token_count", INTEGER),
                        ("ENTRY", Value::from(entry)),
                        ("PAGE", Value::from(page)),
                        ("BLOCK", Value::from(block)),
                        ("SCAN", Value::from(COMPACT_SCAN)),
                        ("num_warps", Value::Integer(4)),
                    ])
                    .collect::<Vec<_>>(),
            )?;
            for chunk in views.chunks_mut(VIEWS) {
                let held = chunk.len();
                let layers: Vec<usize> = chunk.iter().map(|(layer, _)| *layer).collect();
                let mut arguments: Vec<Arg<'_>> = Vec::with_capacity(2 * VIEWS + 8);
                arguments.extend(chunk.iter_mut().map(|(_, view)| Arg::Write(view)));
                // A view the launch binds none of is a null pointer, which no program selects.
                arguments.extend((held..VIEWS).map(|_| Arg::from(0_u64)));
                arguments.extend(layers.iter().map(|layer| Arg::from(*layer)));
                arguments.extend((held..VIEWS).map(|_| Arg::from(0_u64)));
                arguments.extend([
                    Arg::Read(args.rows),
                    Arg::Read(args.slots),
                    Arg::Read(args.into),
                    Arg::Read(args.from),
                    Arg::from(unit_stride),
                    Arg::from(slot_stride),
                    Arg::from(units),
                    Arg::from(tokens),
                ]);
                let grid = Grid::new([rows, held, entry.div_ceil(block)]);
                compute::launch(&module, grid, &mut arguments)?;
            }
        }
        Ok(())
    }
}

/// The names of `compact_entries`' view parameters.
const VIEW_NAMES: [&str; VIEWS] = [
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
    "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
    "v28", "v29", "v30", "v31",
];

/// The names of `compact_entries`' layer parameters, one a view.
const LAYER_NAMES: [&str; VIEWS] = [
    "l0", "l1", "l2", "l3", "l4", "l5", "l6", "l7", "l8", "l9", "l10", "l11", "l12", "l13", "l14",
    "l15", "l16", "l17", "l18", "l19", "l20", "l21", "l22", "l23", "l24", "l25", "l26", "l27",
    "l28", "l29", "l30", "l31",
];

/// Registers the kernels at their operators' names.
pub(crate) fn register() {
    register::kernel::<PrepareInputs>("", PrepareInputsTriton);
    register::kernel::<Commit>("", CommitTriton);
    register::kernel::<CompactEntries>("", CompactEntriesTriton);
}
