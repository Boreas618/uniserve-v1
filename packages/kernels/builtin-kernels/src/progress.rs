//! The kernels of the requests' progress on the device (`hlse::progress`): the operator every
//! step begins with (`PrepareInputs`), a step's inputs from the progress, one native PDL CUDA
//! kernel; and the two the base calls after the step's forward, the commit of the step's commit
//! flags and proposal into the progress (`Commit`), one warp per row, with the copy of the
//! proposal's distributions into the slots that keep them (`hlse_commit_distributions`), and
//! the moves of the cache entries of a tree path it compacted in every appended context
//! (`CompactEntries`), one warp per row, field view and chunk of an entry, and the writes of a
//! verification's standing drafts into the E4M3 fields (`CommitEntries`), one CTA per row and
//! field view.

use std::collections::BTreeMap;

use hlse::compute::{self, Arg, Grid, Source, Value};
use hlse::kernel::{Kernel, Op};
use hlse::progress::{
    Commit, CommitArgs, CommitEntries, CommitEntriesArgs, CompactEntries, CompactEntriesArgs,
    PrepareArgs, PrepareInputs,
};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, kernel_file, register};

use crate::triton::row_major;

const PREPARE_INPUTS: Source = Source::Cuda {
    files: &[
        kernel_file!("build.py", "sequence/progress/prepare_inputs_build.py"),
        kernel_file!("prepare_inputs.cu", "sequence/progress/prepare_inputs.cu"),
    ],
    module: "build",
};

const COMMIT: Source = Source::Cuda {
    files: &[
        kernel_file!("build.py", "sequence/commit/commit_build.py"),
        kernel_file!("commit.cu", "sequence/commit/commit.cu"),
    ],
    module: "build",
};

const COMPACT_ENTRIES: Source = Source::Cuda {
    files: &[
        kernel_file!("build.py", "sequence/commit/compact_entries_build.py"),
        kernel_file!("compact_entries.cu", "sequence/commit/compact_entries.cu"),
    ],
    module: "build",
};

/// The tokens of a distribution one `hlse_commit_distributions` CTA copies.
const DISTRIBUTION_BLOCK: usize = 2048;

/// The views one `compact_entries` launch moves the entries of: the kernel's view parameters.
const VIEWS: usize = 32;

/// The words of an entry one `compact_entries` CTA moves (`kBlock = 256`, 32 threads x 8 words).
const COMPACT_BLOCK: usize = 256;

/// The fields of a row of a step's `rows`, and of a row of `commit`'s `sampled`.
const FIELDS: usize = 6;
const SAMPLED: usize = 3;

fn refused(operator: &str, reason: String) -> Error {
    Error::new(format!("{operator}: {reason}"))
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
    if tensor.dtype() != dtype || !shaped || !row_major(&tensor.shape(), &tensor.strides()) {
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

/// `prepare_inputs` on its native Blackwell-PDL CUDA kernel.
struct PrepareInputsCuda;

impl Kernel<PrepareInputs> for PrepareInputsCuda {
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
        // A step keeps a ring page of every field for every token, or none.
        let token_columns = args.step_pages.shape().get(1).copied().unwrap_or(0);
        if token_columns != 0 && token_columns != tokens {
            return Err(refused(
                PrepareInputs::NAME,
                format!(
                    "step pages of {token_columns} tokens for a step of {tokens}: every token's \
                     or none expected"
                ),
            ));
        }
        let token_shape = [Some(fields), Some(token_columns)];
        // Each request slot's spare pages, `[fields, slots − 1, ring − 1]`: the slots' state
        // rings of `ring` pages, the live block first. A model of no field keeps none.
        let spare_slots = slots.saturating_sub(1);
        let ring = match args.spares.shape()[..] {
            [_, _, spares] => spares + 1,
            _ => 0,
        };
        if ring == 0 {
            return Err(refused(
                PrepareInputs::NAME,
                format!(
                    "spare pages {:?}: [fields, slots − 1, ring − 1] expected",
                    args.spares.shape()
                ),
            ));
        }
        let spare_shape = [Some(fields), Some(spare_slots), Some(ring - 1)];
        operand("the spare pages", args.spares, DType::I64, &spare_shape)?;
        operand(
            "the ring rotations",
            args.rotation,
            DType::U32,
            &[Some(slots)],
        )?;
        operand("the step pages", args.step_pages, DType::I64, &token_shape)?;
        operand("the ids", args.ids, DType::U32, &[Some(tokens)])?;
        operand("the parents", args.parents, DType::I32, &[Some(tokens)])?;
        operand("the positions", args.positions, DType::I32, &[Some(tokens)])?;
        operand(
            "the cache slots",
            args.slots,
            DType::I64,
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

        let module = compute::module(PREPARE_INPUTS, &[])?;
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
                Arg::Read(args.spares),
                Arg::Read(args.rotation),
                Arg::Write(args.step_pages),
                Arg::from(token_columns),
                Arg::from(spare_slots),
                Arg::from(ring),
                Arg::from(args.align),
                Arg::from(args.page_bytes),
                Arg::from(tokens),
                Arg::from(layers),
                Arg::from(pages),
                Arg::from(fields),
                Arg::from(columns),
                Arg::from(width),
                Arg::from(args.page),
                Arg::from(draft_draws),
            ],
        )
    }
}

/// `commit` on its native PDL CUDA cubins: one warp a row (`hlse_commit`), followed when draft
/// distributions are bound by `hlse_commit_distributions`. An unbound tensor the call lends
/// none of is never read, and a bound tensor of the same element type stands in its place at the
/// launch.
struct CommitCuda;

impl Kernel<Commit> for CommitCuda {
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
        let max_proposal = width - 1;
        let proposal_cols = if proposes {
            let cols = args.proposal.shape().get(1).copied().unwrap_or(usize::MAX);
            if cols > max_proposal {
                return Err(refused(
                    Commit::NAME,
                    format!(
                        "a proposal of {cols} tokens a row exceeds the slots' capacity of \
                         {max_proposal}"
                    ),
                ));
            }
            let proposal = [Some(rows), Some(cols)];
            operand("the proposal", args.proposal, DType::U32, &proposal)?;
            let parents = args.proposal_parents;
            operand("the proposal's parents", parents, DType::I32, &proposal)?;
            cols
        } else {
            0
        };
        // The distributions a row's proposed tokens were drawn from and the slots' table of
        // them, `[rows, proposal_cols, vocabulary]` and `[slots + 1, width − 1, vocabulary]`:
        // copied when both are lent and `proposal_cols > 0`, nothing otherwise.
        let distributed = proposal_cols > 0
            && args.proposal_distributions.is_bound()
            && args.distributions.is_some();
        if args.proposal_distributions.is_bound() && !proposes {
            return Err(refused(
                Commit::NAME,
                "a proposal's distributions are lent with its tokens".to_owned(),
            ));
        }
        if distributed {
            let shape = [Some(rows), Some(proposal_cols), Some(args.vocabulary)];
            let drawn = args.proposal_distributions;
            operand("the proposal's distributions", drawn, DType::F32, &shape)?;
        }
        if let Some(table) = args.distributions.as_deref() {
            let shape = [Some(slots + 1), Some(max_proposal), Some(args.vocabulary)];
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
            "the ring rotations",
            args.rotation,
            DType::U32,
            &[Some(slots + 1)],
        )?;
        if args.ring == 0 || i32::try_from(args.ring).is_err() {
            return Err(refused(
                Commit::NAME,
                format!("state rings of {} pages", args.ring),
            ));
        }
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

        let module = compute::module(COMMIT, &[("KERNEL", Value::Text("hlse_commit"))])?;
        compute::launch(
            &module,
            Grid::linear(rows),
            &mut [
                Arg::Read(args.rows),
                Arg::Read(args.sampled),
                Arg::Read(args.tokens),
                Arg::Read(stand_in(args.commit, !stands_all, args.tokens)),
                Arg::Read(stand_in(args.proposal, proposal_cols > 0, args.tokens)),
                Arg::Read(stand_in(
                    args.proposal_parents,
                    proposal_cols > 0,
                    args.positions,
                )),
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
                // A model of no token history: the tokens stand in, which the kernel never
                // reads or writes.
                match args.history {
                    Some(history) => Arg::Write(history),
                    None => Arg::Read(args.tokens),
                },
                Arg::Write(args.committed),
                Arg::Write(args.rotation),
                Arg::Write(args.cache_from),
                Arg::Write(args.cache_into),
                Arg::from(slots),
                Arg::from(tokens),
                Arg::from(logits),
                Arg::from(args.vocabulary),
                Arg::from(width as i32),
                Arg::from(i32::from(stands_all)),
                Arg::from(proposal_cols as i32),
                Arg::from(history as i32),
                Arg::from(args.ring as i32),
            ],
        )?;

        // Behind the commit on the stream, the distributions of every row whose proposal it
        // installed (`commit.cu`, `hlse_commit_distributions`), which reads the rows'
        // committed counts.
        let (Some(table), true) = (args.distributions, distributed) else {
            return Ok(());
        };
        if proposal_cols == 0 || width < 2 {
            return Ok(());
        }
        let module = compute::module(
            COMMIT,
            &[("KERNEL", Value::Text("hlse_commit_distributions"))],
        )?;
        compute::launch(
            &module,
            Grid::new([
                rows,
                proposal_cols,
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
                Arg::from(width),
                Arg::from(proposal_cols),
                Arg::from(DISTRIBUTION_BLOCK),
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

/// `compact_entries` on its native PDL CUDA cubin: the views of every appended context move in
/// one launch of up to [`VIEWS`] views of one word width, each view with its own layout and its
/// layer's slots, each warp owning a row's moves over one view and one 256-word chunk.
struct CompactEntriesCuda;

impl Kernel<CompactEntries> for CompactEntriesCuda {
    fn launch(&self, args: CompactEntriesArgs<'_>) -> Result<()> {
        let rows = args.rows.len();
        let tokens = args.into.len();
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
        if args.slots.len() != args.views.len() {
            return Err(refused(
                name,
                format!(
                    "{} field views state {} slots columns, one a view",
                    args.views.len(),
                    args.slots.len()
                ),
            ));
        }
        for slots in &args.slots {
            operand(name, "the cache slots", slots, DType::I64, &[Some(tokens)])?;
        }

        // The views of one word width move together, each bound as the words it moves (the same
        // bytes of the field's storage, the element type its pointers state: a bf16 field's
        // entries as `u32`) with its layout and its layer's slots.
        let mut widths: BTreeMap<bool, Vec<(Layout, Tensor, &Tensor)>> = BTreeMap::new();
        for (view, slots) in args.views.into_iter().zip(args.slots) {
            let shape = layout(view)?;
            let (units, page, entry, _, _, words) = shape;
            if units == 0 || page == 0 || entry == 0 {
                continue;
            }
            let word = if words { DType::U32 } else { DType::U8 };
            widths
                .entry(words)
                .or_default()
                .push((shape, view.view_as(word)?, slots));
        }
        if rows == 0 || tokens == 0 {
            return Ok(());
        }

        for (words, mut views) in widths {
            let kernel = if words {
                "hlse_compact_entries_u32"
            } else {
                "hlse_compact_entries_u8"
            };
            let module = compute::module(COMPACT_ENTRIES, &[("KERNEL", Value::Text(kernel))])?;
            for chunk in views.chunks_mut(VIEWS) {
                let held = chunk.len();
                // The chunks of the widest entry: a narrower view's excess CTAs move nothing.
                let widest = chunk.iter().map(|((.., entry, _, _, _), ..)| *entry).max();
                let chunks = widest.unwrap_or(0).div_ceil(COMPACT_BLOCK);
                let mut arguments: Vec<Arg<'_>> = Vec::with_capacity(7 * VIEWS + 4);
                for ((units, page, entry, unit_stride, slot_stride, _), view, slots) in
                    chunk.iter_mut()
                {
                    arguments.extend([
                        Arg::Write(view),
                        Arg::Read(slots),
                        Arg::from(*unit_stride),
                        Arg::from(*slot_stride),
                        Arg::from(*units),
                        Arg::from(*entry),
                        Arg::from(*page),
                    ]);
                }
                // A view the launch binds none of is null pointers and zero extents (a page of
                // one), which no CTA selects.
                for _ in held..VIEWS {
                    arguments.extend([
                        Arg::from(0_u64),
                        Arg::from(0_u64),
                        Arg::from(0_u64),
                        Arg::from(0_u64),
                        Arg::from(0_u64),
                        Arg::from(0_u64),
                        Arg::from(1_u64),
                    ]);
                }
                arguments.extend([
                    Arg::Read(args.rows),
                    Arg::Read(args.into),
                    Arg::Read(args.from),
                    Arg::from(tokens),
                ]);
                let grid = Grid::new([rows, held, chunks]);
                compute::launch(&module, grid, &mut arguments)?;
            }
        }
        Ok(())
    }
}

/// The layout of an E4M3 field view `commit_entries` writes: its units, the positions of a unit,
/// the bytes of an entry and between two units.
type ScaledLayout = (usize, usize, usize, usize);

/// `commit_entries` on the quantizing write's CUDA cubin (`hlse_kv_commit_scaled` of
/// `kernels/attention/kv_write_scaled_cuda.cu`): the views of one layout in one launch of up to
/// [`VIEWS`] views, one CTA per row and view.
struct CommitEntriesCuda;

impl Kernel<CommitEntries> for CommitEntriesCuda {
    fn launch(&self, args: CommitEntriesArgs<'_>) -> Result<()> {
        let name = CommitEntries::NAME;
        let rows = args.rows.len();
        let tokens = args.from.len();
        let layers = args.slots.shape().first().copied().unwrap_or(0);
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
            DType::I64,
            &[Some(layers), Some(tokens)],
        )?;
        operand(
            name,
            "the committed counts",
            args.committed,
            DType::U32,
            &[Some(rows)],
        )?;
        operand(
            name,
            "the entry sources",
            args.from,
            DType::I32,
            &[Some(tokens)],
        )?;
        let views = args.views.len();
        if args.scales.len() != views || args.entries.len() != views {
            return Err(refused(
                name,
                format!(
                    "{views} field views with {} scales and {} step entries: one each expected",
                    args.scales.len(),
                    args.entries.len()
                ),
            ));
        }
        // The views list each layer's fields in turn, so view `v` lies in layer `v / fields`.
        if views > 0 && (layers == 0 || !views.is_multiple_of(layers)) {
            return Err(refused(
                name,
                format!("{views} field views do not list the fields of {layers} layers in turn"),
            ));
        }
        let fields = views / layers.max(1);

        // Each view is `[units, page, entry]` E4M3 with its entries contiguous in a unit, its
        // scales `[units]` F32 and its step entries `[tokens, entry]` F32.
        let mut layouts: BTreeMap<ScaledLayout, Vec<_>> = BTreeMap::new();
        let viewed = args.views.into_iter().zip(args.scales).zip(args.entries);
        for (index, ((view, scales), entries)) in viewed.enumerate() {
            let (shape, strides) = (view.shape(), view.strides());
            let [units, page, entry] = shape[..] else {
                return Err(refused(
                    name,
                    format!("a field view is [units, page, entry], not {shape:?}"),
                ));
            };
            if view.dtype() != DType::Fp8 || strides[1] != entry || (entry > 1 && strides[2] != 1) {
                return Err(refused(
                    name,
                    format!(
                        "a field view is {} {shape:?} at strides {strides:?}, E4M3 entries \
                         contiguous in a unit expected",
                        view.dtype().name()
                    ),
                ));
            }
            operand(name, "the block scales", scales, DType::F32, &[Some(units)])?;
            operand(
                name,
                "the step entries",
                entries,
                DType::F32,
                &[Some(tokens), Some(entry)],
            )?;
            layouts
                .entry((units, page, entry, strides[0]))
                .or_default()
                .push((index / fields.max(1), view, scales, entries));
        }
        operand(name, "the written flags", args.written, DType::U8, &[None])?;
        if rows == 0 || tokens == 0 {
            return Ok(());
        }

        let module = compute::module(
            crate::attention::KV_WRITE_SCALED_CUDA,
            &[("KERNEL", Value::Text("hlse_kv_commit_scaled"))],
        )?;
        for ((units, page, entry, unit_stride), mut views) in layouts {
            if args.written.shape()[0] < units {
                return Err(refused(
                    name,
                    format!(
                        "written flags of {:?} blocks for field views of {units}",
                        args.written.shape()
                    ),
                ));
            }
            for chunk in views.chunks_mut(VIEWS) {
                let held = chunk.len();
                let mut arguments: Vec<Arg<'_>> = Vec::with_capacity(4 * VIEWS + 10);
                for (layer, view, scales, entries) in chunk.iter_mut() {
                    arguments.extend([
                        Arg::Write(view),
                        Arg::Write(scales),
                        Arg::Read(entries),
                        Arg::from(*layer),
                    ]);
                }
                // A view the launch binds none of is a null pointer, which no CTA selects.
                for _ in held..VIEWS {
                    arguments.extend([0_u64, 0, 0, 0].map(Arg::from));
                }
                arguments.extend([
                    Arg::Write(args.written),
                    Arg::Read(args.rows),
                    Arg::Read(args.slots),
                    Arg::Read(args.committed),
                    Arg::Read(args.from),
                    Arg::from(tokens),
                    Arg::from(page),
                    Arg::from(units),
                    Arg::from(unit_stride),
                    Arg::from(entry),
                ]);
                compute::launch(&module, Grid::new([rows, held, 1]), &mut arguments)?;
            }
        }
        Ok(())
    }
}

/// Registers the kernels at their operators' names.
pub(crate) fn register() {
    register::kernel::<PrepareInputs>("", PrepareInputsCuda);
    register::kernel::<Commit>("", CommitCuda);
    register::kernel::<CompactEntries>("", CompactEntriesCuda);
    register::kernel::<CommitEntries>("", CommitEntriesCuda);
}
