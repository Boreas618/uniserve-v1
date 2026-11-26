//! The input tensors of a causal runner: their layout in the input block, and the padding rules
//! that turn a batch's host columns into their bytes.
//!
//! Every forward of the runner reads the same columns at the same addresses. The layout is
//! computed once, from the most rows, logits rows and tokens any bucket holds, and every column
//! starts at an aligned offset of the runner's input block; a bucket narrower than the largest
//! reads the head of each column.
//!
//! ## The rows of a step
//!
//! A bucket lays its rows out in one of two ways (`Bucket::stride`):
//!
//! - a **packed** bucket (a prompt's chunks) packs its rows' spans by their query offsets, and
//!   every row is **staged**: the host stages its token ids, rotary positions, cache slots, the
//!   draw position of its first token and the prompt token after its last, and a row that
//!   samples has one logits row, its last token's;
//! - a **strided** bucket of stride `s` lays row `r` at tokens `r · s .. (r + 1) · s`, and every
//!   row **continues from its slot's progress on the device**: `prepare_inputs` computes its
//!   ids, parents, positions, cache slots and draws from the slot's length and future tokens,
//!   and every token is a logits row, the token chosen after it. A row of fewer tokens than the
//!   stride leaves the rest of its span as padding.
//!
//! After the forward the step's commit (`evoserve::progress::Commit`) advances each row's slot by
//! what the function stated, reading the rows' `prepare_inputs` fields ([`Column::Progress`])
//! and their logits rows ([`Column::Sampled`]).
//!
//! ## The columns
//!
//! `T` is the layout's tokens, `R` its rows and `L` its logits rows: a strided bucket's tokens, a
//! packed bucket's rows. `W` is the most tokens a slot's next step holds (`Layout::width`). A
//! *padding entry* is what a column holds past the batch's own tokens or rows, up to the
//! bucket's.
//!
//! | Column | Type and extent | Holds | Padding entry |
//! | --- | --- | --- | --- |
//! | [`Column::Positions`] | I32 `[T]` | the rotary positions of the staged tokens | `0` |
//! | [`Column::Targets`] | U32 `[T]` | the prompt token each token's logits score | [`NO_SLOT`] |
//! | [`Column::QueryOffsets`] | U32 `[R + 1]` | where each row's span of tokens begins | the batch's last |
//! | [`Column::Queries`] | U32 `[R]` | the queries each row holds, the first tokens of its span | `0` |
//! | [`Column::LogitsRows`] | U32 `[L]` | the hidden row each logits row is computed from: a packed bucket's row `r`'s last token, so the rows' entries rise strictly, and a strided bucket's token `t` itself | `0` |
//! | [`Column::Slots`] | U32 `[L]` | the request slot each logits row samples on, as the sampler reads it | [`NO_SLOT`] |
//! | [`Column::TableRows`] | U32 `[R]` | each row's row of the page tables the forward gathers | the padding row |
//! | [`Column::SlotRows`] | U32 `[R]` | each row's row of the slot tables | the padding row |
//! | [`Column::Parameters`] | F32 `[L, PARAMETER_COLUMNS]` | each logits row's sampling parameters | zeros |
//! | [`Column::Adjustments`] | U32 `[L, 2]` | each logits row's bias flag and ban mask index | `0`, [`NO_SLOT`] |
//! | [`Column::Sampled`] | U32 `[R, 3]` | each row's first logits row, its logits rows and its flags (bit 0: its committed tokens count toward its penalties), as the commit reads them | zeros |
//! | [`Column::LiveTokens`] | U32 `[1]` | the tokens the batch lays out | |
//! | [`Column::NextContext`] | U32 `[R, w]` | where the `w` token ids its slot's next row continues from lie in the id history | the row's own context |
//! | [`Column::Progress`] | U32 `[R, 6]` | each row's `prepare_inputs` row: its slot row, first token, tokens, extent, and a staged row's draw and cache positions ([`progress_row`]) | the padding row, no token |
//! | [`Column::Seeds`] | U32 `[R, 2]` | each row's random stream, its key's low and high words | `0` |
//! | [`Column::StagedIds`] | U32 `[T]` | the ids the host stages, a prompt's; [`NOT_STAGED`] for a token its slot's progress supplies | [`NOT_STAGED`] |
//! | [`Column::StagedFollowing`] | U32 `[R]` | the prompt token after each staged row's last token (`evoserve::progress::PrepareArgs::staged_following`); [`NO_SLOT`] where the row's own choice comes next | [`NO_SLOT`] |
//!
//! ## Token ids
//!
//! A model whose layers read token ids (`crate::runner::model::TextModel::token_history`) reads the `w`
//! ids before each row's first token its history declares (`nn::TokenBatch::token_history`),
//! which the request slots keep (`slots`). A forward reads them from its **id history**,
//! `[w · rows + tokens]` U32: the context of each of the bucket's rows, gathered by its slot,
//! then the bucket's token ids. Each row's slot continues from the row's last `w` ids in it,
//! which [`Column::NextContext`] names: the row's last tokens, preceded by its context's later
//! ids when it holds fewer than `w`, or, for a row of no token, its own context. The forward
//! writes them into the slot as the commit advances the slot's other state. A row of a stride
//! above one commits as many of its tokens as stand, which the host does not know, so a runner
//! of such a bucket serves no model that reads token ids (`StepRunner::new`).
//!
//! ## Recurrent state
//!
//! A model that keeps a recurrent state keeps each request's state in pages of the arena, which
//! its row of the state table names (`crate::memory::pool`): `prepare_inputs` reads the row's
//! live pages and the pages of the checkpoint it keeps from the table of the row's slot, so no
//! column states them. A row of a stride above one keeps the state after each token in the
//! rank's token pages, and the commit copies the state after the last token that stands into
//! the row's live pages (`copy_pages`).
//!
//! The scheduler states indices as `i32` with `-1` for "none". On the device an index column
//! is U32, and what `-1` becomes follows from the kernel that reads the entry:
//!
//! - where the kernel defines an entry that addresses nothing, `-1` becomes [`NO_SLOT`]: a
//!   token that writes no cache slot, a row the sampler and the recurrent state skip, a token
//!   that scores no target, a row that bans nothing;
//! - where the entry feeds a gather, it stays a valid index: a row without a slot gathers the
//!   padding row of the pooled page tables and of the slot state (the row past the last request
//!   slot), and a row whose logits nothing reads gathers hidden row `0`, whose sample is
//!   discarded.
//!
//! ## Cache slots
//!
//! A batch names the cache position each token writes its key and value at, `-1` for none
//! (`Rows::cache_positions`), never a page. `prepare_inputs` computes every token's cache slot in
//! each layer on the device, from its row's cache start and the layer's page table. The host
//! checks a staged call against the rank's tables first ([`refusals`]): a call one of whose
//! tokens names a position whose entry is missing or read-only is refused, and its rows are laid
//! out on no request slot ([`without_writes`]), so they gather the padding row of every table,
//! whose entries name no page, and write nothing; neither does the commit or the recurrent state
//! of any of its rows.
//!
//! ## Request slots
//!
//! The scheduler numbers request slots from one: slot `s` of `1..=slots`. On the device a
//! request slot owns **row `s - 1`** of every per-slot buffer (the runner's slot state, the
//! sampler's count and bias tables, the pooled page tables, the recurrent state's buffers),
//! and the padding row of the buffers that have one is the last, row `slots`. [`slot_row`]
//! is that rule, applied where each of the scheduler's values enters: the rows' slots (the
//! sampler's slot column, the table rows, the slot rows and the `prepare_inputs` rows) and the
//! slots a batch starts (`slots`). Slot zero and a slot past `slots` name no request slot and
//! are refused.
//!
//! ## Padding
//!
//! A padding token writes no cache slot. A row the batch does not fill is an empty sequence on
//! the padding row: `prepare_inputs` states it zero keys, since a row that names the padding
//! page and claims a key would have the attention kernel read that page as a request's, and the
//! commit writes nothing for it. The query offsets end at the batch's own tokens, so padding
//! lies inside no row's span and the batch's live token count is what bounds an operator over
//! the token axis.
//!
//! ## A paired forward
//!
//! A paired forward computes a served batch again beside the kernels of another generation,
//! and must write nothing a serving request reads. Its rows share one scratch page set, which
//! hands them its pages in row order, each row the pages of the context it reads
//! ([`scratch_spans`]); a batch whose rows need more pages than the set holds is paired on its
//! leading calls that the set holds together (`Scratch::calls`). Its columns are the batch's with
//! one difference ([`fill`] of a paired forward): each row gathers the row of the set's page
//! tables that begins at its first page, through which `prepare_inputs` places its tokens. The
//! forward commits nothing (`StepRunner::forward`).

use std::ops::Range;

use crate::batch::{Columns, Row, Rows};
use evoserve::sampling::parameters::PARAMETER_COLUMNS;
use nn::NO_SLOT;
use tensor::DType;

use crate::batch::columns;
use crate::error::{Error, Result};
use crate::memory::tables::BlockTables;
use crate::runner::buckets::Bucket;
use ops::allocator::ALIGNMENT;
use strum::{EnumCount, EnumIter, IntoEnumIterator as _};

/// One input tensor of the runner (module documentation), declared in the order the layout
/// places them: [`Column::iter`] traverses them in that order, and a column's discriminant is its
/// place among them.
#[derive(Clone, Copy, PartialEq, Eq, Debug, EnumCount, EnumIter)]
pub(crate) enum Column {
    Positions,
    Targets,
    QueryOffsets,
    Queries,
    LogitsRows,
    Slots,
    TableRows,
    SlotRows,
    Parameters,
    Adjustments,
    Sampled,
    LiveTokens,
    NextContext,
    Progress,
    Seeds,
    StagedIds,
    StagedFollowing,
}

/// The fields of a row of [`Column::Sampled`], as `evoserve::progress::CommitArgs::sampled`
/// states them.
pub(crate) const SAMPLED_FIELDS: usize = 3;

impl Column {
    /// The element type of the column's tensor.
    pub(crate) const fn dtype(self) -> DType {
        match self {
            Self::Positions => DType::I32,
            Self::Parameters => DType::F32,
            _ => DType::U32,
        }
    }

    /// The bytes of one element: every column's elements are four bytes.
    const fn element(self) -> u64 {
        4
    }

    /// The elements of the column in a layout of `rows` rows, `logits` logits rows and `tokens`
    /// tokens, for a model that reads `history` ids before each token.
    const fn elements(
        self,
        (rows, logits, tokens): (usize, usize, usize),
        history: usize,
    ) -> usize {
        match self {
            Self::Positions | Self::Targets | Self::StagedIds => tokens,
            Self::QueryOffsets => rows + 1,
            Self::LogitsRows | Self::Slots => logits,
            Self::Parameters => logits * PARAMETER_COLUMNS as usize,
            Self::Adjustments => logits * 2,
            Self::Sampled => rows * SAMPLED_FIELDS,
            Self::NextContext => rows * history,
            Self::LiveTokens => 1,
            Self::Progress => rows * PROGRESS_FIELDS,
            Self::Seeds => rows * 2,
            _ => rows,
        }
    }
}

/// Where each input tensor lies in the runner's input block.
///
/// It is computed once, for the most rows, the most logits rows and the most tokens any bucket
/// of the runner holds, which may come from different buckets: a long narrow prefill and a short
/// wide decode.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    /// The rows a row column holds.
    rows: usize,
    /// The logits rows a logits column holds.
    logits: usize,
    /// The tokens a token column holds.
    tokens: usize,
    /// The most tokens a slot's next step holds: the widest stride of the buckets, one for a
    /// runner of packed and decode buckets alone.
    width: usize,
    /// The ids before a token the model reads (`nn::family::TokenHistory::width`); zero for a
    /// model that reads no token ids.
    history: usize,
    /// Each column's offset in the block, by the column's discriminant.
    offsets: [u64; Column::COUNT],
    /// The bytes of the block.
    bytes: u64,
}

impl Layout {
    /// The layout of columns of `rows` rows, `logits` logits rows and `tokens` tokens, for slots
    /// whose next step holds at most `width` tokens and a model that reads `history` ids before
    /// each token.
    pub(crate) fn new(
        (rows, logits, tokens): (usize, usize, usize),
        width: usize,
        history: usize,
    ) -> Self {
        let mut offsets = [0; Column::COUNT];
        let mut bytes = 0_u64;

        for (offset, column) in offsets.iter_mut().zip(Column::iter()) {
            *offset = bytes;

            let elements = column.elements((rows, logits, tokens), history) as u64;
            bytes += (elements * column.element()).next_multiple_of(ALIGNMENT);
        }

        Self {
            rows,
            logits,
            tokens,
            width,
            history,
            offsets,
            bytes,
        }
    }

    /// The layout that holds every bucket of `buckets`, for a model that reads `history` ids
    /// before each token: its width is the widest stride among them ([`Bucket::stride`]).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for an empty set.
    pub(crate) fn of<'a>(
        buckets: impl IntoIterator<Item = &'a Bucket>,
        history: u32,
    ) -> Result<Self> {
        let (mut rows, mut logits, mut tokens, mut width) = (0, 0, 0, 1);
        for bucket in buckets {
            rows = rows.max(bucket.rows as usize);
            logits = logits.max(bucket.logits() as usize);
            tokens = tokens.max(bucket.tokens as usize);
            width = width.max(bucket.stride() as usize);
        }

        if rows == 0 || tokens == 0 {
            return Err(Error::Invalid(
                "a causal runner with no bucket has no input tensor to lay out".into(),
            ));
        }
        Ok(Self::new((rows, logits, tokens), width, history as usize))
    }

    /// The tokens a token column holds.
    pub(crate) const fn tokens(&self) -> usize {
        self.tokens
    }

    /// The most tokens a slot's next step holds: its next token and the tokens a function may
    /// propose after it.
    pub(crate) const fn width(&self) -> usize {
        self.width
    }

    /// The ids before a token the model reads; zero for a model that reads no token ids.
    pub(crate) const fn history(&self) -> usize {
        self.history
    }

    /// The logits rows a logits column holds: the most rows a step samples, which the ban mask
    /// table holds a mask for each of.
    pub(crate) const fn logits(&self) -> usize {
        self.logits
    }

    /// The rows a row column holds: the most rows of any bucket the layout holds.
    pub(crate) const fn rows(&self) -> usize {
        self.rows
    }

    /// The bytes of the input block.
    pub(crate) const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The leading bytes of the input block transferred for a step of `bucket`.
    pub(crate) const fn active_bytes(&self, _bucket: &Bucket) -> u64 {
        self.bytes
    }

    /// The offset of `column` in the input block.
    pub(crate) const fn offset(&self, column: Column) -> u64 {
        self.offsets[column as usize]
    }

    /// The bytes `column` holds in the block.
    const fn capacity(&self, column: Column) -> usize {
        let elements = column.elements((self.rows, self.logits, self.tokens), self.history);
        elements * column.element() as usize
    }

    /// Mutable typed slice covering the leading `count` elements of `column` inside `block`.
    pub(crate) fn slice_mut<'a, T: bytemuck::Pod>(
        &self,
        block: &'a mut [u8],
        column: Column,
        count: usize,
    ) -> Result<&'a mut [T]> {
        let len_bytes = count * size_of::<T>();
        let start = self.offset(column) as usize;
        let capacity = self.capacity(column);

        if len_bytes > capacity || start + len_bytes > block.len() {
            return Err(Error::Invariant(format!(
                "{len_bytes} bytes of {column:?} do not fit its {capacity} bytes at offset \
                 {start} of an input block of {} bytes",
                block.len()
            )));
        }

        Ok(bytemuck::cast_slice_mut(
            &mut block[start..start + len_bytes],
        ))
    }

    /// Writes `values` at the head of `column` in `block`, the bytes of the input block.
    pub(crate) fn put<T: bytemuck::Pod>(
        &self,
        block: &mut [u8],
        column: Column,
        values: &[T],
    ) -> Result<()> {
        let source: &[u8] = bytemuck::cast_slice(values);
        let start = self.offset(column) as usize;
        let capacity = self.capacity(column);

        if source.len() > capacity || start + source.len() > block.len() {
            return Err(Error::Invariant(format!(
                "{} bytes of {column:?} do not fit its {capacity} bytes at offset {start} of an \
                 input block of {} bytes",
                source.len(),
                block.len()
            )));
        }

        block[start..start + source.len()].copy_from_slice(source);
        Ok(())
    }
}

/// Moves the step of `bucket` laid out in `block` from the slot rows of a runner of `slots`
/// request slots onto the rows of a snapshot of slot state of `snapshot` slots
/// (`Slots::snapshot`): row `r` of the bucket that continues a slot reads the snapshot's row `r`,
/// and a row on no slot the snapshot's padding row, row `snapshot`. Every column that names a
/// slot row is rewritten so: each row's slot row ([`Column::SlotRows`]), its `prepare_inputs` row
/// ([`Column::Progress`]) and each logits row's sampling slot ([`Column::Slots`]). The page
/// tables' rows ([`Column::TableRows`]) of a paired forward are its scratch set's and stay.
///
/// Returns, for each row on a slot, its slot row in the runner's tables and its row in the
/// snapshot: the rows the snapshot copies ([`Slots::copy_rows`]).
///
/// # Errors
///
/// A block that holds no such step, a row past the snapshot's rows, or a logits row on a slot no
/// row of the bucket continues.
pub(crate) fn compact_slots(
    layout: &Layout,
    block: &mut [u8],
    bucket: &Bucket,
    (slots, snapshot): (u32, u32),
) -> Result<Vec<(u32, u32)>> {
    let rows = bucket.rows as usize;
    if rows > snapshot as usize {
        return Err(Error::Invalid(format!(
            "a step of {rows} rows over a snapshot of slot state of {snapshot} rows"
        )));
    }

    let mut moved = Vec::with_capacity(rows);
    let mut row_of = std::collections::HashMap::with_capacity(rows);
    let slot_rows = layout.slice_mut::<u32>(block, Column::SlotRows, rows)?;
    for (row, slot) in slot_rows.iter_mut().enumerate() {
        if *slot == slots {
            *slot = snapshot;
            continue;
        }
        moved.push((*slot, row as u32));
        row_of.insert(*slot, row as u32);
        *slot = row as u32;
    }

    let progress = layout.slice_mut::<u32>(block, Column::Progress, rows * PROGRESS_FIELDS)?;
    for fields in progress.as_chunks_mut::<PROGRESS_FIELDS>().0 {
        fields[0] = match fields[0] {
            slot if slot == slots => snapshot,
            slot => *row_of.get(&slot).ok_or_else(|| {
                Error::Invariant(format!(
                    "a row continues slot row {slot}, which no row holds"
                ))
            })?,
        };
    }

    let logits = bucket.logits() as usize;
    let sampler = layout.slice_mut::<u32>(block, Column::Slots, logits)?;
    for slot in sampler.iter_mut().filter(|slot| **slot != NO_SLOT) {
        *slot = *row_of.get(slot).ok_or_else(|| {
            Error::Invariant(format!(
                "a logits row samples on slot row {slot}, which no row of the step continues"
            ))
        })?;
    }
    Ok(moved)
}

/// The unsigned index a kernel reads for the scheduler's `value`: `value` itself, or `none` for
/// a negative one.
const fn index(value: i32, none: u32) -> u32 {
    if value < 0 { none } else { value as u32 }
}

/// The fields of a row of [`Column::Progress`], as `evoserve::progress::PrepareArgs::rows`
/// states them.
pub(crate) const PROGRESS_FIELDS: usize = 6;

/// A staged id, or a staged cache start, the host leaves to the slot's progress on the device.
pub(crate) const NOT_STAGED: u32 = u32::MAX;

/// One row of [`Column::Progress`]: the row continues slot row `slot` (the padding row for a row
/// on no slot), takes `count` tokens from `first` in a span of `extent`, and when its ids are
/// staged `staged` states the draw and cache positions of its first token. Where the row keeps a
/// checkpoint of its recurrent state is the device's: the last block boundary of its tokens whose
/// column of the slot's state table holds a page of every field.
pub(crate) const fn progress_row(
    slot: u32,
    (first, count, extent): (u32, u32, u32),
    staged: Option<(u32, u32)>,
) -> [u32; PROGRESS_FIELDS] {
    let (draw, start) = match staged {
        Some(staged) => staged,
        None => (0, NOT_STAGED),
    };
    [slot, first, count, extent, draw, start]
}

/// The row request slot `slot` owns in every per-slot buffer of a runner of `slots` request
/// slots: `slot - 1` (module documentation).
///
/// # Errors
///
/// [`Error::Invalid`] for slot zero and for a slot past `slots`.
pub(crate) fn slot_row(slot: u32, slots: u32) -> Result<u32> {
    if slot == 0 || slot > slots {
        return Err(Error::Invalid(format!(
            "request slot {slot} is none of a runner's {slots}, which are numbered from one"
        )));
    }
    Ok(slot - 1)
}

/// A count the scheduler states signed, which no batch states negative.
fn count(name: &str, value: i32) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| Error::Invalid(format!("the batch states a negative {name} of {value}")))
}

/// A call [`refusals`] refused: its index among the batch's calls, and why.
pub(crate) type Refusal = (usize, String);

/// The calls of `rows` a staged token of which names an entry it may not write (module
/// documentation, cache slots), each with its index among the batch's calls and why.
///
/// `tables` is the rank's host tables and `page_size` the positions of a block. A token at a
/// negative cache position writes nothing. A token at position `p` of a call on slot `s` writes
/// the block at position `p / page_size` of the slot's table of the call's class, which must be
/// an entry a batch may write ([`BlockTables::writable`]); a call one of whose tokens names an
/// entry that is missing or read-only is refused.
///
/// # Errors
///
/// [`Error::Invalid`] for rows whose offsets or calls do not describe its tokens, or a call of a
/// class past `classes`.
pub(crate) fn refusals(
    rows: &Rows,
    tables: &BlockTables,
    page_size: u32,
    classes: u32,
) -> Result<Vec<Refusal>> {
    let tokens = rows.tokens();
    if page_size == 0 || rows.cache_positions.len() != tokens {
        return Err(Error::Invalid(format!(
            "a batch of {tokens} tokens states {} cache positions over pages of {page_size} \
             tokens",
            rows.cache_positions.len()
        )));
    }

    let offset = |row: u32| -> Result<usize> {
        rows.query_offsets
            .get(row as usize)
            .and_then(|offset| usize::try_from(*offset).ok())
            .filter(|offset| *offset <= tokens)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "row {row}'s query offset is none of the batch's {tokens} tokens"
                ))
            })
    };

    let mut refused = Vec::new();
    for (index, call) in rows.calls.iter().enumerate() {
        let (first, last) = (offset(call.rows.start)?, offset(call.rows.end)?);
        let class = u8::try_from(call.cache_group)
            .ok()
            .filter(|_| call.cache_group < classes)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "call {index} on slot {} writes class {}, and the forward writes {classes}",
                    call.slot, call.cache_group
                ))
            })?;

        for token in first..last {
            let Ok(position) = u32::try_from(rows.cache_positions[token]) else {
                continue;
            };
            let block = position / page_size;
            let reason = match (
                tables.pages(call.slot, class, block).is_empty(),
                tables.writable(call.slot, class, block),
            ) {
                (true, _) => "holds no entry",
                (false, false) => "is read-only",
                (false, true) => continue,
            };
            refused.push((
                index,
                format!(
                    "call {index} on slot {} writes cache position {position}, whose block at \
                     position {block} of class {class} {reason}",
                    call.slot
                ),
            ));
            break;
        }
    }
    Ok(refused)
}

/// `columns` with the calls `refused` names ([`refusals`]) laid out to write nothing: each
/// such call's rows run on no request slot, its tokens write no cache position, its rows commit
/// nothing and keep no recurrent-state checkpoint, and no state copy restores its slot.
///
/// A row on no slot gathers the padding row of the pooled page tables and of the slot state
/// (module documentation), so the device computes no cache slot from the call's table, writes
/// none of its state blocks and advances none of its slot state: the rows of a refused call run
/// as padding rows do, and the call fails alone with what the host refused. The other calls are
/// laid out as they were.
///
/// # Errors
///
/// [`Error::Invalid`] for a refusal that names no call of `columns`, or a call whose rows or
/// tokens are none of the columns'.
pub(crate) fn without_writes(columns: &Columns, refused: &[Refusal]) -> Result<Columns> {
    let mut inert = columns.clone();
    let calls = columns.rows.calls.len();

    for &(index, _) in refused {
        let call = columns.rows.calls.get(index).ok_or_else(|| {
            Error::Invalid(format!(
                "a refusal names call {index} of a batch of {calls} calls"
            ))
        })?;
        let owned = call.rows.start as usize..call.rows.end as usize;
        let offset = |row: usize| {
            columns
                .rows
                .query_offsets
                .get(row)
                .and_then(|offset| usize::try_from(*offset).ok())
                .filter(|offset| *offset <= columns.rows.tokens())
        };
        let (Some(first), Some(last), true) = (
            offset(owned.start),
            offset(owned.end),
            owned.end <= inert.slots.len(),
        ) else {
            return Err(Error::Invalid(format!(
                "refused call {index} owns rows {:?}, which the batch's columns do not hold",
                call.rows
            )));
        };

        inert.slots[owned.clone()].fill(-1);
        if let Some(positions) = inert.rows.cache_positions.get_mut(first..last) {
            positions.fill(-1);
        }
        inert.state_copies.retain(|copy| copy.slot != call.slot);
    }
    Ok(inert)
}

/// Writes into `block`, the bytes of the input block, the columns of `columns` padded to
/// `bucket` (module documentation), returning the encoded ban masks (`sampler::adjustments`,
/// empty when no row bans a token).
///
/// `slots` is the runner's request slots, whose count is also the padding row of the pooled
/// page tables and of the slot state; `vocabulary` is the width of a logit row. `scratch` is the
/// scratch pages each row of a paired forward takes ([`scratch_spans`]), and `None` for every
/// other step.
///
/// # Errors
///
/// [`Error::Invalid`] for a batch the bucket does not hold (more rows or tokens than it, a row of
/// a strided bucket of no token or of more tokens than its stride, or a call of more than one
/// row there), a row whose slot the runner holds no state for, a negative staged token id,
/// length or offset, or columns the sampler's encoders refuse; [`Error::Invariant`] for a
/// bucket larger than the layout or a mapping of more tokens than the bucket's.
pub(crate) fn fill(
    (layout, slots, vocabulary): (&Layout, u32, u32),
    columns: &Columns,
    bucket: &Bucket,
    scratch: Option<&[Range<u32>]>,
    block: &mut [u8],
) -> Result<Vec<u32>> {
    let rows = &columns.rows;
    let (tokens, sequences, calls) = (rows.tokens(), rows.rows(), rows.calls.len());
    let (bucket_tokens, bucket_rows) = (bucket.tokens as usize, bucket.rows as usize);
    let (stride, logits) = (bucket.stride() as usize, bucket.logits() as usize);

    let fits = match stride {
        0 => tokens <= bucket_tokens,
        _ => true,
    };
    if !fits || sequences > bucket_rows || calls > bucket_rows {
        return Err(Error::Invalid(format!(
            "a batch of {sequences} rows, {calls} calls and {tokens} tokens does not fit bucket \
             {bucket}"
        )));
    }
    if bucket_tokens > layout.tokens || bucket_rows > layout.rows || logits > layout.logits {
        return Err(Error::Invariant(format!(
            "bucket {bucket} is larger than the {} rows, {} logits rows and {} tokens the input \
             tensors hold",
            layout.rows, layout.logits, layout.tokens
        )));
    }
    let spans = spans(rows)?;

    // A strided bucket's rows are its calls', one each, every one of at least one token and at
    // most the stride.
    if stride > 0 {
        let one_each = rows
            .calls
            .iter()
            .enumerate()
            .all(|(index, call)| call.rows.start as usize == index && call.rows.len() == 1);
        let held = spans
            .iter()
            .position(|&(_, count)| count == 0 || count > stride);
        if !one_each || held.is_some() || calls != sequences {
            return Err(Error::Invalid(format!(
                "a batch of bucket {bucket} lays each of its calls out as one row of 1 to \
                 {stride} tokens, and its {calls} calls hold rows of {:?} tokens",
                spans.iter().map(|span| span.1).collect::<Vec<_>>()
            )));
        }
    }

    // Each row's request slot row, the padding row for a row on no slot.
    let slot_rows = (0..bucket_rows)
        .map(
            |row| match columns.slots.get(row).copied().map(u32::try_from) {
                Some(Ok(slot)) if row < sequences => slot_row(slot, slots),
                _ => Ok(slots),
            },
        )
        .collect::<Result<Vec<u32>>>()?;

    // Where each of the bucket's rows lies in the step's layout, its first token and extent,
    // and the tokens it holds: every token in `0..bucket_tokens` lies in some row's `[first,
    // first + extent)`, so `prepare_inputs` writes padding values into the bucket's tokens past
    // the batch's. A strided row takes its stride; a packed bucket's trailing padding is spread
    // over its unused rows, or extends its last row when every row is the batch's.
    let laid: Vec<(u32, u32, u32)> = match stride {
        0 => {
            let pad_rows = bucket_rows.saturating_sub(sequences);
            let pad_tokens = bucket_tokens.saturating_sub(tokens);
            (0..bucket_rows)
                .map(|row| match spans.get(row) {
                    Some(&(first, count)) if pad_rows == 0 && row + 1 == bucket_rows => {
                        (first as u32, count as u32, (bucket_tokens - first) as u32)
                    }
                    Some(&(first, count)) => (first as u32, count as u32, count as u32),
                    None => {
                        let index = row - sequences;
                        let start = tokens + (index * pad_tokens) / pad_rows;
                        let end = tokens + ((index + 1) * pad_tokens) / pad_rows;
                        (start as u32, 0, (end - start) as u32)
                    }
                })
                .collect()
        }
        _ => (0..bucket_rows)
            .map(|row| {
                let count = spans.get(row).map_or(0, |span| span.1);
                ((row * stride) as u32, count as u32, stride as u32)
            })
            .collect(),
    };

    // ---- Token columns: a staged row's values; a strided row's are the device's ----

    {
        let positions = layout.slice_mut::<i32>(block, Column::Positions, bucket_tokens)?;
        positions.fill(0);
        if stride == 0 {
            positions[..tokens].copy_from_slice(&rows.positions);
        }
    }
    {
        let targets = layout.slice_mut::<u32>(block, Column::Targets, bucket_tokens)?;
        targets.fill(NO_SLOT);
        if stride == 0 {
            for (target, held) in targets.iter_mut().zip(&columns.targets) {
                *target = index(*held, NO_SLOT);
            }
        }
    }
    {
        let staged = layout.slice_mut::<u32>(block, Column::StagedIds, bucket_tokens)?;
        staged.fill(NOT_STAGED);
        if stride == 0 {
            for (token, (id, held)) in staged.iter_mut().zip(&columns.input_ids).enumerate() {
                *id = u32::try_from(*held).map_err(|_| {
                    Error::Invalid(format!(
                        "token {token} of the batch states the id {held}, which is no token"
                    ))
                })?;
            }
        }
    }
    let live = match stride {
        0 => tokens,
        _ => calls * stride,
    };
    layout.slice_mut::<u32>(block, Column::LiveTokens, 1)?[0] = live as u32;

    // ---- Row columns: the batch's rows, then empty sequences ----

    // The offsets end where the batch's own tokens end: every row past the batch's holds no
    // query, and the padding tokens belong to no row.
    {
        let offsets = layout.slice_mut::<u32>(block, Column::QueryOffsets, bucket_rows + 1)?;
        for (row, offset) in offsets.iter_mut().enumerate() {
            *offset = match stride {
                0 => spans.get(row).map_or(tokens, |span| span.0) as u32,
                _ => (row.min(calls) * stride) as u32,
            };
        }
        let queries = layout.slice_mut::<u32>(block, Column::Queries, bucket_rows)?;
        for (row, queries) in queries.iter_mut().enumerate() {
            *queries = spans.get(row).map_or(0, |span| span.1) as u32;
        }
    }

    // A serving row's pages are its slot's row of the pooled tables. A paired forward's row
    // gathers the row of the scratch set's table that begins at its first page.
    layout.put(block, Column::SlotRows, &slot_rows)?;
    match scratch {
        Some(spans) => {
            let first = layout.slice_mut::<u32>(block, Column::TableRows, bucket_rows)?;
            first.fill(0);
            for (row, span) in first.iter_mut().zip(spans) {
                *row = if span.is_empty() { 0 } else { span.start };
            }
        }
        None => layout.put(block, Column::TableRows, &slot_rows)?,
    }

    // ---- Progress rows (`prepare_inputs`) and what the commit reads of them ----

    // A strided row continues its slot's progress on the device. A staged row's ids are the
    // host's, with their positions and cache slots, its keys ending at its stated length, and
    // its draws in its request's stream at its tokens' positions, its last token's the one it
    // samples. Each row's logits rows are what its commit reads: a strided row's every token, a
    // staged row's last when it samples.
    {
        let mut progress = Vec::with_capacity(bucket_rows * PROGRESS_FIELDS);
        let mut seeds = Vec::with_capacity(bucket_rows * 2);
        let mut sampled = Vec::with_capacity(bucket_rows * SAMPLED_FIELDS);
        let mut following = Vec::with_capacity(bucket_rows);
        for (row, &(first, count, extent)) in laid.iter().enumerate() {
            let ours = row < sequences;
            let address = columns.draws.get(row).copied().unwrap_or_default();
            let staged = match (stride, ours) {
                (0, true) => {
                    let length = rows
                        .seq_lens
                        .get(row)
                        .map_or(0, |held| (*held).max(0) as u32);
                    let draw = (address.position as u32).saturating_sub(count.saturating_sub(1));
                    Some((draw, length.saturating_sub(count)))
                }
                (0, false) => Some((0, 0)),
                _ => None,
            };
            progress.extend(progress_row(slot_rows[row], (first, count, extent), staged));
            seeds.extend([address.key as u32, (address.key >> 32) as u32]);

            let penalties = u32::from(ours && columns.penalties.get(row).copied().unwrap_or(false));
            let samples = ours && rows.logits_rows.get(row).is_some_and(|held| *held >= 0);
            // A packed bucket's logits row `r` is its row `r`'s last token's.
            sampled.extend(match (stride, samples) {
                (0, true) => [row as u32, 1, penalties],
                (0, false) => [0, 0, 0],
                _ => [first, count, penalties],
            });

            let after = match (stride, ours) {
                (0, true) => columns
                    .following
                    .get(row)
                    .map_or(NO_SLOT, |held| index(*held, NO_SLOT)),
                _ => NO_SLOT,
            };
            following.push(after);
        }
        layout.put(block, Column::Progress, &progress)?;
        layout.put(block, Column::Seeds, &seeds)?;
        layout.put(block, Column::Sampled, &sampled)?;
        layout.put(block, Column::StagedFollowing, &following)?;
    }

    // ---- Logits columns: what each logits row samples under ----

    // A packed step's logits row `r` is its row `r`'s, the logits of the last token of the row's
    // own span, whether the row samples or not (the commit discards the sample of a row that
    // samples nothing, `Column::Sampled`): the rows' entries rise strictly and a padding row's,
    // hidden row zero, is no greater than the last of them, so a model finds a token's logits row
    // by bisection over `Batch::logits`. A strided step's logits row `t` is its token `t`, of row
    // `t / stride`; a token past its row's count is padding. Each logits row samples on its
    // row's slot, under its row's parameters and adjustments.
    let owner = |logit: usize| -> Option<usize> {
        match stride {
            0 => (logit < sequences).then_some(logit),
            _ => {
                let row = logit / stride;
                (row < sequences && logit % stride < spans[row].1).then_some(row)
            }
        }
    };
    {
        let gathered = layout.slice_mut::<u32>(block, Column::LogitsRows, logits)?;
        for (logit, hidden) in gathered.iter_mut().enumerate() {
            *hidden = match (stride, owner(logit)) {
                (0, Some(row)) => (spans[row].0 + spans[row].1).saturating_sub(1) as u32,
                (0, None) => 0,
                _ => logit as u32,
            };
        }
    }
    {
        let sampler = layout.slice_mut::<u32>(block, Column::Slots, logits)?;
        for (logit, slot) in sampler.iter_mut().enumerate() {
            *slot = match owner(logit).map(|row| slot_rows[row]) {
                Some(own) if own != slots => own,
                _ => NO_SLOT,
            };
        }
    }

    // The parameters, bias flags and bans of each logits row: a staged row's own, each of a
    // strided row's tokens its row's.
    let width = PARAMETER_COLUMNS as usize;
    let mut parameters = Vec::with_capacity(logits * width);
    let mut biased = Vec::with_capacity(logits);
    let mut banned = Vec::with_capacity(logits);
    for logit in 0..logits {
        let Some(row) = owner(logit) else {
            parameters.extend([0.0; PARAMETER_COLUMNS as usize]);
            biased.push(false);
            banned.push(Vec::new());
            continue;
        };
        let stated = columns
            .parameters
            .get(row * width..(row + 1) * width)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "row {row} of the batch states no sampling parameters"
                ))
            })?;
        parameters.extend_from_slice(stated);
        biased.push(columns.biased.get(row).copied().unwrap_or(false));
        banned.push(columns.banned.get(row).cloned().unwrap_or_default());
    }
    {
        let encoded = layout.slice_mut::<f32>(block, Column::Parameters, logits * width)?;
        columns::write_parameters(&parameters, encoded)?;
    }
    let masks = {
        let adjustments = layout.slice_mut::<u32>(block, Column::Adjustments, 2 * logits)?;
        columns::write_adjustments(&biased, &banned, vocabulary, adjustments)?
    };

    // ---- What a row's slot continues from: its token ids ----

    let history_width = layout.history();
    if history_width > 0 {
        let w = history_width as u32;
        let mut next = Vec::with_capacity(bucket_rows * history_width);
        for (row, &(first, held, _)) in laid.iter().enumerate() {
            for entry in 0..w {
                let back = w - entry;
                next.push(match held.checked_sub(back) {
                    Some(token) => w * bucket_rows as u32 + first + token,
                    None => w * row as u32 + w - (back - held),
                });
            }
        }
        layout.put(block, Column::NextContext, &next)?;
    }

    Ok(masks)
}

/// Each row's span of `rows`' tokens as the host packs them: its first token and its tokens.
///
/// # Errors
///
/// [`Error::Invalid`] for offsets that are not one more than the rows, negative, decreasing or
/// past the batch's tokens.
fn spans(rows: &Rows) -> Result<Vec<(usize, usize)>> {
    let (tokens, sequences) = (rows.tokens(), rows.rows());
    if rows.query_offsets.len() != sequences + 1 {
        return Err(Error::Invalid(format!(
            "the batch states {} query offsets for its {sequences} rows",
            rows.query_offsets.len()
        )));
    }

    rows.query_offsets
        .windows(2)
        .enumerate()
        .map(|(row, span)| {
            let (first, end) = (
                count("query offset", span[0])? as usize,
                count("query offset", span[1])? as usize,
            );
            if end < first || end > tokens {
                return Err(Error::Invalid(format!(
                    "row {row} spans tokens {first}..{end} of a batch of {tokens}"
                )));
            }
            Ok((first, end - first))
        })
        .collect()
}

/// The columns of an idle step of `bucket`: a batch of the bucket's size whose rows address no
/// slot, page, token or request, at the page size `page_size` and under the key bound
/// `max_kv_len` every step of the runner states.
///
/// Every token writes no cache slot and every row is an empty sequence over no request slot,
/// which samples a token nothing reads and commits nothing. The query spans are the ones a
/// full batch of the bucket has: a strided row holds its stride, and a prefill's first row
/// holds the bucket's whole run. A forward over these makes the launches of a serving step of
/// the bucket and changes no request's state.
pub(crate) fn idle(bucket: &Bucket, page_size: u32, max_kv_len: u32) -> Columns {
    let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
    let stride = bucket.stride();

    // One call per row for a strided bucket, whose row is one request's; one call over the run
    // for a prefill. Slot zero is no request slot: the calls name none.
    let call = |rows: std::ops::Range<u32>| Row {
        slot: 0,
        function: bucket.function.clone(),
        cache_group: 0,
        rows,
    };
    let (calls, query_offsets): (Vec<Row>, Vec<i32>) = match stride {
        0 => {
            let mut offsets = vec![bucket.tokens as i32; rows + 1];
            offsets[0] = 0;
            (vec![call(0..bucket.rows)], offsets)
        }
        _ => (
            (0..bucket.rows).map(|row| call(row..row + 1)).collect(),
            (0..=bucket.rows).map(|row| (row * stride) as i32).collect(),
        ),
    };

    Columns {
        rows: Rows {
            positions: vec![0; tokens],
            cache_positions: vec![-1; tokens],
            seq_lens: vec![0; rows],
            query_offsets,
            logits_rows: vec![-1; rows],
            calls,
        },
        input_ids: vec![0; tokens],
        slots: vec![-1; rows],
        parameters: vec![0.0; rows * PARAMETER_COLUMNS as usize],
        draws: vec![crate::batch::philox::DrawAddress::default(); rows],
        page_size,
        max_kv_len,
        ..Columns::default()
    }
}

/// The pages of the scratch page set each row of a paired forward of `rows` takes, as ranges of
/// the set's numbering, for pages of `page_size` tokens (module documentation, a paired
/// forward).
///
/// The set hands its pages to the rows in order: row `r` takes `ceil(reach / page_size)` pages
/// from the first page row `r − 1` left, where `reach` is the context the row reads, its keys
/// (`seq_lens`), or the position after the last token it writes when that lies further, and
/// `ahead` positions more for a model whose step writes a context past its last position
/// (`evoserve::context::Context::ahead`). A row that reads and writes nothing takes no page. The
/// end of the last range is the pages the rows take together, which a set of fewer pages cannot
/// hold.
///
/// # Errors
///
/// [`Error::Invariant`] for a page size of zero, or offsets, lengths and cache positions that
/// describe different rows or token counts; [`Error::Invalid`] for a negative length or offset,
/// or rows that take more pages than a page number holds.
pub(crate) fn scratch_spans(rows: &Rows, page_size: u32, ahead: u32) -> Result<Vec<Range<u32>>> {
    if page_size == 0 {
        return Err(Error::Invariant(
            "a scratch page set needs a page size above zero".into(),
        ));
    }

    let offsets = &rows.query_offsets;
    let tokens = rows.cache_positions.len();
    let closes = offsets
        .last()
        .is_some_and(|end| usize::try_from(*end).is_ok_and(|end| end == tokens));
    if offsets.len() != rows.seq_lens.len() + 1 || !closes {
        return Err(Error::Invariant(
            "the batch's offsets, lengths and cache positions describe different rows or token \
             counts"
                .into(),
        ));
    }

    let mut spans = Vec::with_capacity(rows.seq_lens.len());
    let mut next = 0_u32;
    for (row, (keys, span)) in rows.seq_lens.iter().zip(offsets.windows(2)).enumerate() {
        let start = count("query offset", span[0])? as usize;
        let end = count("query offset", span[1])? as usize;
        let positions = rows.cache_positions.get(start..end).ok_or_else(|| {
            Error::Invariant(format!(
                "row {row}'s packed query offsets are {start}..{end}"
            ))
        })?;

        // A token the row does not write states a negative position. A position is an `i32`,
        // so the one after it is a `u32`.
        let written = positions
            .iter()
            .filter_map(|position| u32::try_from(*position).ok())
            .map(|position| position + 1)
            .max()
            .unwrap_or(0);
        let reach = match count("sequence length", *keys)?.max(written) {
            0 => 0,
            reach => reach.saturating_add(ahead),
        };

        let end = next.checked_add(reach.div_ceil(page_size)).ok_or_else(|| {
            Error::Invalid(format!(
                "row {row} takes scratch pages past the {} a page number holds",
                u32::MAX
            ))
        })?;
        spans.push(next..end);
        next = end;
    }
    Ok(spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::philox::DrawAddress;
    use std::borrow::Cow;
    use storage::runtime::GroupId;

    /// A call of `function` on `slot` owning row `row`.
    fn call(function: &'static str, slot: u32, row: u32) -> Row {
        Row {
            slot,
            function: Cow::Borrowed(function),
            cache_group: 0,
            rows: row..row + 1,
        }
    }

    /// The columns of a progress step of rows of `counts` tokens, row `r` on slot `r + 1`,
    /// sampling every row, the second counting its penalties.
    fn progress(counts: &[u32]) -> Columns {
        let rows = counts.len();
        let mut offsets = vec![0];
        for count in counts {
            offsets.push(offsets.last().unwrap() + *count as i32);
        }
        let tokens = *offsets.last().unwrap() as usize;
        Columns {
            rows: Rows {
                calls: (0..rows as u32)
                    .map(|row| call("decode", row + 1, row))
                    .collect(),
                positions: vec![9; tokens],
                cache_positions: vec![9; tokens],
                seq_lens: vec![10; rows],
                query_offsets: offsets,
                logits_rows: (0..rows as i32).collect(),
            },
            input_ids: vec![-1; tokens],
            slots: (1..=rows as i32).collect(),
            parameters: vec![0.0; rows * PARAMETER_COLUMNS as usize],
            draws: vec![DrawAddress::default(); rows],
            penalties: (0..rows).map(|row| row == 1).collect(),
            page_size: 16,
            max_kv_len: 4096,
            ..Columns::default()
        }
    }

    fn read(layout: &Layout, block: &mut [u8], column: Column, count: usize) -> Vec<u32> {
        layout
            .slice_mut::<u32>(block, column, count)
            .unwrap()
            .to_vec()
    }

    /// A detached paired forward's rows read a snapshot of slot state in the batch's row order:
    /// row `r` on a slot reads the snapshot's row `r` wherever its slot's row lies in the
    /// runner's tables, a row on no slot reads the snapshot's padding row, every column that
    /// names a slot row says so, and each copied row is stated with its row in the runner's
    /// tables.
    #[test]
    fn a_detached_forward_reads_its_rows_slot_state_from_the_snapshot_in_row_order() {
        let bucket = Bucket::decode(4, false);
        let layout = Layout::of([&bucket], 0).unwrap();
        let mut block = vec![0xff; layout.bytes() as usize];
        let mut columns = progress(&[1, 1, 1]);
        // The rows continue slots 7, 2 and 5 of a runner of 8 slots.
        columns.slots = vec![7, 2, 5];
        fill((&layout, 8, 128), &columns, &bucket, None, &mut block).unwrap();

        let moved = compact_slots(&layout, &mut block, &bucket, (8, 4)).unwrap();

        assert_eq!(moved, [(6, 0), (1, 1), (4, 2)]);
        assert_eq!(read(&layout, &mut block, Column::SlotRows, 4), [0, 1, 2, 4]);
        let laid = read(&layout, &mut block, Column::Progress, 4 * PROGRESS_FIELDS);
        let slots: Vec<u32> = laid
            .as_chunks::<PROGRESS_FIELDS>()
            .0
            .iter()
            .map(|row| row[0])
            .collect();
        assert_eq!(slots, [0, 1, 2, 4]);
        assert_eq!(
            read(&layout, &mut block, Column::Slots, 4),
            [0, 1, 2, NO_SLOT]
        );

        // A step of more rows than the snapshot holds is refused.
        assert!(compact_slots(&layout, &mut block, &bucket, (8, 2)).is_err());
    }

    /// A staged call that writes a position whose block the slot does not hold, or holds
    /// read-only, is refused; one whose blocks are its own and writable is not.
    #[test]
    fn a_staged_call_is_refused_where_its_block_is_missing_or_read_only() {
        use storage::runtime::{Completion, OwnerId, Page, Request, RequestId};

        let mut tables = BlockTables::new(GroupId(0), &[(0, 1 << 20)], &[1]);
        let attach = Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        };
        tables
            .map(
                1,
                RequestId(0),
                Some(&attach),
                &Completion::Attached { slot: 1 },
            )
            .unwrap();
        let grow = Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 16)])],
        };
        let place = Completion::Place {
            owner: OwnerId(1),
            through: 16,
            blocks: vec![(
                0,
                0,
                vec![Page {
                    arena: 0,
                    offset: 0,
                    bytes: 4096,
                }],
            )],
        };
        tables.map(1, RequestId(1), Some(&grow), &place).unwrap();

        // Two staged calls of one token each on slot 1: at position 3 of block 0, and at
        // position 20 of block 1, which the slot does not hold.
        let mut columns = progress(&[1, 1]);
        columns.rows.calls = vec![call("prefill", 1, 0), call("prefill", 1, 1)];
        columns.rows.cache_positions = vec![3, 20];
        let refused = refusals(&columns.rows, &tables, 16, 1).unwrap();
        assert_eq!(refused.len(), 1);
        assert_eq!(refused[0].0, 1);
        assert!(refused[0].1.contains("holds no entry"), "{refused:?}");

        // A call of a class the forward writes none of is no call to lay out.
        assert!(refusals(&columns.rows, &tables, 16, 0).is_err());
    }

    /// `Column::Progress` partitions all `0..bucket.tokens` across its rows' `[first, first +
    /// extent)` intervals even when a batch holds fewer rows or fewer tokens than its bucket, so
    /// `prepare_inputs` initializes every padding token past the live tokens: a packed bucket's
    /// padding spread over its unused rows, a strided bucket's rows each one stride.
    #[test]
    fn progress_rows_partition_every_token_of_a_partial_bucket() {
        let prefill = |rows: u32, tokens: u32| {
            let mut columns = progress(&vec![1; rows as usize]);
            columns.rows.calls = (0..rows).map(|row| call("prefill", row + 1, row)).collect();
            columns.input_ids = vec![3; tokens as usize];
            (
                Bucket::prefill(8, 64, crate::batch::StepMode::PREFILL_WRITE),
                columns,
            )
        };
        let cases = [
            prefill(1, 1),
            prefill(8, 8),
            (Bucket::decode(8, true), progress(&[1])),
            (Bucket::strided("chain", 4, 4, true), progress(&[4, 2])),
        ];
        for (bucket, columns) in cases {
            let layout = Layout::of([&bucket], 0).unwrap();
            let mut block = vec![0xff; layout.bytes() as usize];
            fill((&layout, 16, 128), &columns, &bucket, None, &mut block).unwrap();

            let progress = read(
                &layout,
                &mut block,
                Column::Progress,
                bucket.rows as usize * PROGRESS_FIELDS,
            );
            let mut covered = vec![false; bucket.tokens as usize];
            let mut real = 0;
            for row in progress.as_chunks::<PROGRESS_FIELDS>().0 {
                let (first, count, extent) = (row[1], row[2], row[3]);
                real += count;
                for token in first..first + extent {
                    assert!(
                        !covered[token as usize],
                        "bucket {bucket}: token {token} twice"
                    );
                    covered[token as usize] = true;
                }
            }
            assert_eq!(real as usize, columns.tokens(), "bucket {bucket}");
            assert!(
                covered.iter().all(|&c| c),
                "bucket {bucket}: uncovered tokens"
            );
        }
    }

    /// A strided step lays row `r` at `r · stride` and continues it from the device: no id,
    /// position or cache slot is staged, every token of a row is a logits row on the row's slot,
    /// the commit reads each row's logits rows and penalty flag, and a row past the batch's is
    /// inert on the padding row.
    #[test]
    fn a_strided_row_continues_from_the_device_and_every_token_samples() {
        let bucket = Bucket::strided("chain", 4, 4, false);
        let layout = Layout::of([&bucket], 0).unwrap();
        let mut block = vec![0xff; layout.bytes() as usize];
        let columns = progress(&[4, 2]);
        fill((&layout, 16, 128), &columns, &bucket, None, &mut block).unwrap();

        let laid = read(&layout, &mut block, Column::Progress, 4 * PROGRESS_FIELDS);
        let (rows, _) = laid.as_chunks::<PROGRESS_FIELDS>();
        assert_eq!(rows[0][..6], [0, 0, 4, 4, 0, NOT_STAGED]);
        assert_eq!(rows[1][..6], [1, 4, 2, 4, 0, NOT_STAGED]);
        assert_eq!(
            rows[2][..4],
            [16, 8, 0, 4],
            "padding rows lie on the padding row"
        );

        assert_eq!(
            read(&layout, &mut block, Column::StagedIds, 16),
            [NOT_STAGED; 16]
        );
        assert_eq!(
            read(&layout, &mut block, Column::LogitsRows, 16),
            (0..16).collect::<Vec<_>>()
        );
        let slots = read(&layout, &mut block, Column::Slots, 16);
        assert_eq!(slots[..8], [0, 0, 0, 0, 1, 1, NO_SLOT, NO_SLOT]);
        assert!(slots[8..].iter().all(|slot| *slot == NO_SLOT));
        assert_eq!(
            read(&layout, &mut block, Column::Sampled, 4 * SAMPLED_FIELDS),
            [0, 4, 0, 4, 2, 1, 8, 0, 0, 12, 0, 0]
        );
        assert_eq!(
            read(&layout, &mut block, Column::QueryOffsets, 5),
            [0, 4, 8, 8, 8]
        );
        assert_eq!(read(&layout, &mut block, Column::Queries, 4), [4, 2, 0, 0]);
        assert_eq!(
            read(&layout, &mut block, Column::StagedFollowing, 4),
            [NO_SLOT; 4]
        );

        // A row of more tokens than the stride is refused.
        let mut block = vec![0; layout.bytes() as usize];
        let wide = progress(&[5]);
        assert!(fill((&layout, 16, 128), &wide, &bucket, None, &mut block).is_err());
    }

    /// A staged row states the prompt token after its last where its request holds it, and a
    /// row that states none, a row past the batch's and every row of a batch that states none
    /// read [`NO_SLOT`]; every staged row's logits row gathers its last token, and only the row
    /// that samples commits its sample.
    #[test]
    fn a_staged_row_states_the_token_after_it_and_samples_its_last() {
        let bucket = Bucket::prefill(4, 64, crate::batch::StepMode::PREFILL_OUTPUT);
        let layout = Layout::of([&bucket], 0).unwrap();
        let prefill = |following: Vec<i32>| Columns {
            rows: Rows {
                calls: (0..2).map(|row| call("prefill", row + 1, row)).collect(),
                positions: vec![0, 1, 0, 1],
                cache_positions: vec![0, 1, 0, 1],
                seq_lens: vec![2, 2],
                query_offsets: vec![0, 2, 4],
                logits_rows: vec![-1, 1],
            },
            input_ids: vec![42; 4],
            slots: vec![1, 2],
            parameters: vec![0.0; 2 * PARAMETER_COLUMNS as usize],
            draws: vec![DrawAddress::default(); 2],
            following,
            ..Columns::default()
        };

        for (following, expected) in [
            (vec![7, -1], [7, NO_SLOT, NO_SLOT, NO_SLOT]),
            (Vec::new(), [NO_SLOT; 4]),
        ] {
            let mut block = vec![0xff; layout.bytes() as usize];
            fill(
                (&layout, 16, 128),
                &prefill(following),
                &bucket,
                None,
                &mut block,
            )
            .unwrap();
            assert_eq!(
                read(&layout, &mut block, Column::StagedFollowing, 4),
                expected
            );
            assert_eq!(
                read(&layout, &mut block, Column::Sampled, 2 * SAMPLED_FIELDS),
                [0, 0, 0, 1, 1, 0]
            );
            assert_eq!(read(&layout, &mut block, Column::LogitsRows, 2), [1, 3]);
            assert_eq!(
                read(&layout, &mut block, Column::StagedIds, 5),
                [42, 42, 42, 42, NOT_STAGED]
            );
        }
    }

    /// A refused call's rows run on no request slot and write no cache position: the device
    /// computes no cache slot from its slot's table, and its commit writes nothing.
    #[test]
    fn a_refused_call_runs_on_no_slot_and_writes_nothing() {
        let columns = progress(&[1, 1]);
        let inert = without_writes(&columns, &[(1, "refused".to_owned())]).unwrap();

        assert_eq!(inert.slots, [1, -1]);
        assert_eq!(inert.rows.cache_positions, [9, -1]);

        let bucket = Bucket::decode(2, true);
        let layout = Layout::of([&bucket], 0).unwrap();
        let mut block = vec![0; layout.bytes() as usize];
        fill((&layout, 16, 128), &inert, &bucket, None, &mut block).unwrap();
        let progress = read(&layout, &mut block, Column::Progress, 2 * PROGRESS_FIELDS);
        assert_eq!(
            progress[PROGRESS_FIELDS], 16,
            "the refused row lies on the padding row"
        );
    }

    /// A paired forward computes the leading calls whose rows' contexts the scratch page set
    /// holds together: each row takes the pages of the keys it reads and of the positions a step
    /// writes past its last one, and a call is kept with every row it owns or not at all.
    #[test]
    fn a_paired_forward_computes_the_leading_calls_the_scratch_page_set_holds() {
        let columns = progress(&[1, 1, 1]);
        let batch = crate::batch::Batch {
            id: crate::batch::BatchId(1),
            group: GroupId(0),
            function: Cow::Borrowed("decode"),
            kernels: 0,
            schedule: 0,
            revision: 0,
            copy_budget: 0,
            shape: crate::batch::Shape::decode(3, true),
            requests: (0..3).map(proto::request::RequestId).collect(),
            columns,
            media: Vec::new(),
            new_slots: Vec::new(),
        };
        let scratch = |pages, ahead| crate::runner::step::Scratch {
            pages,
            page_size: 16,
            ahead,
        };

        // Every row reads 10 keys, one page of 16 tokens.
        assert_eq!(scratch(3, 0).calls(&batch).unwrap(), 3);
        assert_eq!(scratch(2, 0).calls(&batch).unwrap(), 2);
        assert_eq!(scratch(0, 0).calls(&batch).unwrap(), 0);
        // Seven positions ahead take each row past its first page.
        assert_eq!(scratch(3, 7).calls(&batch).unwrap(), 1);

        // The first call owns the first two rows: it is kept whole or not at all.
        let mut owning = batch.clone();
        owning.requests.pop();
        owning.columns.rows.calls = vec![call("decode", 1, 0), call("decode", 3, 2)];
        owning.columns.rows.calls[0].rows = 0..2;
        assert_eq!(scratch(1, 0).calls(&owning).unwrap(), 0);
        assert_eq!(scratch(2, 0).calls(&owning).unwrap(), 1);
    }
}
