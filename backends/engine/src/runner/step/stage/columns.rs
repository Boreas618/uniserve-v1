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
//! After the forward the step's commit (`hlse::progress::Commit`) advances each row's slot by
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
//! | [`Column::Progress`] | U32 `[R, 6]` | each row's `prepare_inputs` row: its slot row, first token, tokens, extent, and a staged row's draw and cache positions ([`progress_row`]) | the padding row, no token |
//! | [`Column::Seeds`] | U32 `[R, 2]` | each row's random stream, its key's low and high words | `0` |
//! | [`Column::StagedIds`] | U32 `[T]` | the ids the host stages, a prompt's; [`NOT_STAGED`] for a token its slot's progress supplies | [`NOT_STAGED`] |
//! | [`Column::StagedFollowing`] | U32 `[R]` | the prompt token after each staged row's last token (`hlse::progress::PrepareArgs::staged_following`); [`NO_SLOT`] where the row's own choice comes next | [`NO_SLOT`] |
//! | [`Column::Bound`] | I64 `[3]` | the bytes of the arena's region it held when the step was staged, which a table entry may name, then the first byte and the end of the mapped step pages the runner's spare ring pages lie in (`hlse::progress::PrepareArgs::bound`) | |
//!
//! ## Token ids
//!
//! A model whose layers read token ids (`crate::package::PackageModel::token_history`) reads the `w`
//! ids before each row's first token its history declares (`ops::ForwardBatch::token_history`),
//! which the request slots keep on the device (`slots`): the forward gathers each row's by its
//! slot row ([`Column::SlotRows`]), and the step's commit appends the ids of the positions the
//! row commits (`hlse::progress::Commit`), as many as stand of a strided row, so no column
//! states them and the host never learns them.
//!
//! ## Recurrent state
//!
//! A model that keeps a recurrent state keeps each request's state in pages of the arena, which
//! its row of the state table names (`crate::storage::pool`): `prepare_inputs` reads the row's
//! live pages and the pages of the checkpoint it keeps from the table of the row's slot, so no
//! column states them. Each request slot's state ring is its live pages and the runner's spares
//! for the slot, with the ring page that holds the state now in the slots' rotation table: a row
//! of a stride above one keeps the state after each token in a page of its ring, and the commit
//! turns the rotation to the page after the last token that stands, copying nothing.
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
//! Every page `prepare_inputs` turns into an address is checked on the device against
//! [`Column::Bound`]: a KV page or a state page against the extent of the arena's region it held
//! when the step was staged (`crate::storage::pool::Extent`), a spare ring page against the
//! mapped step pages the runner's state lies in, the arena's own or a spare segment's. A
//! column, not a word the arena writes, so every replay reads the bounds of its own step, in the
//! order the worker issued the steps and the arena's changes of segments: a give-back shrinks the
//! extent before it unmaps a segment, and a restore grows it only once the segment is mapped
//! again. A page outside them takes no slot and no page, and fails its row's call by name
//! (`output::deny`).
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

use crate::batch::{Columns, Row, Rows};
use hlse::sampling::parameters::PARAMETER_COLUMNS;
use ops::NO_SLOT;
use tensor::DType;

use crate::batch::columns;
use crate::error::{Error, Result};
use crate::runner::buckets::Bucket;
use crate::storage::pool::PageTable;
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
    Progress,
    Seeds,
    StagedIds,
    StagedFollowing,
    Bound,
}

/// The words of [`Column::Bound`]: the arena's held extent, then the first byte and the end of
/// the mapped step pages.
pub(crate) const BOUNDS: usize = 3;

/// The fields of a row of [`Column::Sampled`], as `hlse::progress::CommitArgs::sampled`
/// states them.
pub(crate) const SAMPLED_FIELDS: usize = 3;

impl Column {
    /// The element type of the column's tensor.
    pub(crate) const fn dtype(self) -> DType {
        match self {
            Self::Positions => DType::I32,
            Self::Parameters => DType::F32,
            Self::Bound => DType::I64,
            _ => DType::U32,
        }
    }

    /// The bytes of one element: four, but the arena's eight-byte extent.
    const fn element(self) -> u64 {
        match self {
            Self::Bound => 8,
            _ => 4,
        }
    }

    /// The elements of the column in a layout of `rows` rows, `logits` logits rows and `tokens`
    /// tokens.
    const fn elements(self, (rows, logits, tokens): (usize, usize, usize)) -> usize {
        match self {
            Self::Positions | Self::Targets | Self::StagedIds => tokens,
            Self::QueryOffsets => rows + 1,
            Self::LogitsRows | Self::Slots => logits,
            Self::Parameters => logits * PARAMETER_COLUMNS as usize,
            Self::Adjustments => logits * 2,
            Self::Sampled => rows * SAMPLED_FIELDS,
            Self::LiveTokens => 1,
            Self::Bound => BOUNDS,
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
    /// Each column's offset in the block, by the column's discriminant.
    offsets: [u64; Column::COUNT],
    /// The bytes of the block.
    bytes: u64,
}

impl Layout {
    /// The layout of columns of `rows` rows, `logits` logits rows and `tokens` tokens, for slots
    /// whose next step holds at most `width` tokens.
    pub(crate) fn new((rows, logits, tokens): (usize, usize, usize), width: usize) -> Self {
        let mut offsets = [0; Column::COUNT];
        let mut bytes = 0_u64;

        for (offset, column) in offsets.iter_mut().zip(Column::iter()) {
            *offset = bytes;

            let elements = column.elements((rows, logits, tokens)) as u64;
            bytes += (elements * column.element()).next_multiple_of(ALIGNMENT);
        }

        Self {
            rows,
            logits,
            tokens,
            width,
            offsets,
            bytes,
        }
    }

    /// The layout that holds every bucket of `buckets`: its width is the widest stride among them
    /// ([`Bucket::stride`]).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for an empty set.
    pub(crate) fn of<'a>(buckets: impl IntoIterator<Item = &'a Bucket>) -> Result<Self> {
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
        Ok(Self::new((rows, logits, tokens), width))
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

    /// The logits rows a logits column holds: the most rows a step samples, which the ban mask
    /// table holds a mask for each of.
    pub(crate) const fn logits(&self) -> usize {
        self.logits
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
        let elements = column.elements((self.rows, self.logits, self.tokens));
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

/// The unsigned index a kernel reads for the scheduler's `value`: `value` itself, or `none` for
/// a negative one.
const fn index(value: i32, none: u32) -> u32 {
    if value < 0 { none } else { value as u32 }
}

/// The fields of a row of [`Column::Progress`], as `hlse::progress::PrepareArgs::rows`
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
/// an entry a batch may write ([`PageTable::writable`]); a call one of whose tokens names an
/// entry that is missing or read-only is refused.
///
/// # Errors
///
/// [`Error::Invalid`] for rows whose offsets or calls do not describe its tokens, or a call of a
/// class past `classes`.
pub(crate) fn refusals(
    rows: &Rows,
    tables: &PageTable,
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
/// page tables and of the slot state; `vocabulary` is the width of a logit row; `bound` the
/// bounds of the step's pages ([`Column::Bound`]): the bytes of the arena's region it holds now,
/// then the first byte and the end of the mapped step pages.
///
/// # Errors
///
/// [`Error::Invalid`] for a batch the bucket does not hold (more rows or tokens than it, a row of
/// a strided bucket of no token or of more tokens than its stride, or a call of more than one
/// row there), a row whose slot the runner holds no state for, a negative staged token id,
/// length or offset, or columns the sampler's encoders refuse; [`Error::Invariant`] for a
/// bucket larger than the layout or a mapping of more tokens than the bucket's.
pub(crate) fn fill(
    (layout, slots, vocabulary, bound): (&Layout, u32, u32, [u64; BOUNDS]),
    columns: &Columns,
    bucket: &Bucket,
    block: &mut [u8],
) -> Result<Vec<u32>> {
    let rows = &columns.rows;
    let spans = validate_batch_for_bucket(layout, rows, bucket)?;
    let bucket_rows = bucket.rows as usize;
    let sequences = rows.rows();
    let stride = bucket.stride() as usize;

    // Each row's request slot row, the padding row for a row on no slot.
    let slot_rows = (0..bucket_rows)
        .map(
            |row| match columns.slots.get(row).copied().map(u32::try_from) {
                Some(Ok(slot)) if row < sequences => slot_row(slot, slots),
                _ => Ok(slots),
            },
        )
        .collect::<Result<Vec<u32>>>()?;
    let laid = layout_rows(&spans, bucket);

    write_token_columns(layout, columns, bucket, block)?;
    write_row_columns(layout, &spans, &slot_rows, rows.calls.len(), bucket, block)?;
    write_progress_columns(layout, columns, &slot_rows, &laid, stride, block)?;
    write_bounds(layout, bound, block)?;
    write_logits_columns(
        layout,
        columns,
        &spans,
        &slot_rows,
        (slots, vocabulary),
        bucket,
        block,
    )
}

/// Validates that `rows` fits `bucket` and `layout`, returning each row's `(first, count)` token
/// span in host order.
fn validate_batch_for_bucket(
    layout: &Layout,
    rows: &Rows,
    bucket: &Bucket,
) -> Result<Vec<(usize, usize)>> {
    let (tokens, sequences, calls) = (rows.tokens(), rows.rows(), rows.calls.len());
    let (bucket_tokens, bucket_rows) = (bucket.tokens as usize, bucket.rows as usize);
    let (stride, logits) = (bucket.stride() as usize, bucket.logits() as usize);

    let fits = stride != 0 || tokens <= bucket_tokens;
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
        let invalid = spans.iter().any(|&(_, count)| count == 0 || count > stride);
        if !one_each || invalid || calls != sequences {
            return Err(Error::Invalid(format!(
                "a batch of bucket {bucket} lays each of its calls out as one row of 1 to \
                 {stride} tokens, and its {calls} calls hold rows of {:?} tokens",
                spans.iter().map(|span| span.1).collect::<Vec<_>>()
            )));
        }
    }
    Ok(spans)
}

/// Computes each bucket row's `(first, count, extent)` span in `0..bucket.tokens` so every token
/// lies in some row's `[first, first + extent)` for `prepare_inputs` padding writes.
fn layout_rows(spans: &[(usize, usize)], bucket: &Bucket) -> Vec<(u32, u32, u32)> {
    let (bucket_tokens, bucket_rows) = (bucket.tokens as usize, bucket.rows as usize);
    let stride = bucket.stride() as usize;
    if stride > 0 {
        return (0..bucket_rows)
            .map(|row| {
                let count = spans.get(row).map_or(0, |span| span.1);
                ((row * stride) as u32, count as u32, stride as u32)
            })
            .collect();
    }
    let sequences = spans.len();
    let tokens = spans.last().map_or(0, |&(first, count)| first + count);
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

/// Writes per-token staged columns (`Positions`, `Targets`, `StagedIds`) and `LiveTokens`.
fn write_token_columns(
    layout: &Layout,
    columns: &Columns,
    bucket: &Bucket,
    block: &mut [u8],
) -> Result<()> {
    let rows = &columns.rows;
    let tokens = rows.tokens();
    let bucket_tokens = bucket.tokens as usize;
    let stride = bucket.stride() as usize;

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
        _ => rows.calls.len() * stride,
    };
    layout.slice_mut::<u32>(block, Column::LiveTokens, 1)?[0] = live as u32;
    Ok(())
}

/// Writes per-row query offsets, query counts, and pooled slot/table row indices.
fn write_row_columns(
    layout: &Layout,
    spans: &[(usize, usize)],
    slot_rows: &[u32],
    calls: usize,
    bucket: &Bucket,
    block: &mut [u8],
) -> Result<()> {
    let bucket_rows = bucket.rows as usize;
    let stride = bucket.stride() as usize;
    let tokens = spans.last().map_or(0, |&(first, count)| first + count);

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

    layout.put(block, Column::SlotRows, slot_rows)?;
    layout.put(block, Column::TableRows, slot_rows)
}

/// Writes per-row `Progress`, `Seeds`, `Sampled`, and `StagedFollowing` columns directly into
/// `block` with zero intermediate heap allocations.
fn write_progress_columns(
    layout: &Layout,
    columns: &Columns,
    slot_rows: &[u32],
    laid: &[(u32, u32, u32)],
    stride: usize,
    block: &mut [u8],
) -> Result<()> {
    let rows = &columns.rows;
    let sequences = rows.rows();
    let bucket_rows = laid.len();

    {
        let progress =
            layout.slice_mut::<u32>(block, Column::Progress, bucket_rows * PROGRESS_FIELDS)?;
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
            let dst = &mut progress[row * PROGRESS_FIELDS..(row + 1) * PROGRESS_FIELDS];
            dst.copy_from_slice(&progress_row(
                slot_rows[row],
                (first, count, extent),
                staged,
            ));
        }
    }
    {
        let seeds = layout.slice_mut::<u32>(block, Column::Seeds, bucket_rows * 2)?;
        for row in 0..bucket_rows {
            let address = columns.draws.get(row).copied().unwrap_or_default();
            seeds[row * 2] = address.key as u32;
            seeds[row * 2 + 1] = (address.key >> 32) as u32;
        }
    }
    {
        let sampled =
            layout.slice_mut::<u32>(block, Column::Sampled, bucket_rows * SAMPLED_FIELDS)?;
        for (row, &(first, count, _)) in laid.iter().enumerate() {
            let ours = row < sequences;
            let penalties = u32::from(ours && columns.penalties.get(row).copied().unwrap_or(false));
            let samples = ours && rows.logits_rows.get(row).is_some_and(|held| *held >= 0);
            let entry = match (stride, samples) {
                (0, true) => [row as u32, 1, penalties],
                (0, false) => [0, 0, 0],
                _ => [first, count, penalties],
            };
            sampled[row * SAMPLED_FIELDS..(row + 1) * SAMPLED_FIELDS].copy_from_slice(&entry);
        }
    }
    {
        let following = layout.slice_mut::<u32>(block, Column::StagedFollowing, bucket_rows)?;
        for (row, dst) in following.iter_mut().enumerate() {
            let ours = row < sequences;
            *dst = match (stride, ours) {
                (0, true) => columns
                    .following
                    .get(row)
                    .map_or(NO_SLOT, |held| index(*held, NO_SLOT)),
                _ => NO_SLOT,
            };
        }
    }
    Ok(())
}

/// Writes arena byte bounds into `Column::Bound`.
fn write_bounds(layout: &Layout, bound: [u64; BOUNDS], block: &mut [u8]) -> Result<()> {
    let mut bounds = [0_i64; BOUNDS];
    for (word, held) in bounds.iter_mut().zip(bound) {
        *word = i64::try_from(held)
            .map_err(|_| Error::Invariant(format!("an arena bound of {held} bytes")))?;
    }
    layout.put(block, Column::Bound, &bounds)
}

/// Writes per-logits-row hidden indices, slot indices, sampling parameters, and ban adjustments,
/// returning the packed ban bitmasks.
fn write_logits_columns(
    layout: &Layout,
    columns: &Columns,
    spans: &[(usize, usize)],
    slot_rows: &[u32],
    (slots, vocabulary): (u32, u32),
    bucket: &Bucket,
    block: &mut [u8],
) -> Result<Vec<u32>> {
    let sequences = columns.rows.rows();
    let stride = bucket.stride() as usize;
    let logits = bucket.logits() as usize;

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

    let width = PARAMETER_COLUMNS as usize;
    let mut parameters = Vec::with_capacity(logits * width);
    let mut biased = Vec::with_capacity(logits);
    let mut banned = Vec::with_capacity(logits);
    let mut ban_masks = Vec::with_capacity(logits);
    for logit in 0..logits {
        let Some(row) = owner(logit) else {
            parameters.extend([0.0; PARAMETER_COLUMNS as usize]);
            biased.push(false);
            banned.push(Vec::new());
            ban_masks.push(Vec::new());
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
        let row_ban_mask = columns.ban_masks.get(row).cloned().unwrap_or_default();
        // A single-state grammar ban mask is valid only for position 0 (`logit % stride == 0`)
        // of a row; applying state S_0's mask to trailing speculative positions `1..stride`
        // forces repeated S_0 tokens and corrupts structured outputs.
        if stride > 1 && logit % stride > 0 && !row_ban_mask.is_empty() {
            return Err(Error::Invariant(format!(
                "row {row} carries a single-state grammar ban mask across multi-token strided \
                 logit {logit} (stride {stride}, span {})",
                spans[row].1
            )));
        }
        ban_masks.push(row_ban_mask);
    }
    {
        let encoded = layout.slice_mut::<f32>(block, Column::Parameters, logits * width)?;
        columns::write_parameters(&parameters, encoded)?;
    }
    let adjustments = layout.slice_mut::<u32>(block, Column::Adjustments, 2 * logits)?;
    Ok(columns::write_adjustments(
        &biased,
        &banned,
        &ban_masks,
        vocabulary,
        adjustments,
    )?)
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

/// The columns of an expert-union join step: zero calls and zero live tokens over one padding row,
/// so `prepare_inputs` writes `seq_lens = [0]` and `refused = [0]` (attention issues no KV loads
/// against the unbacked padding row) while routed layers dispatch no local tokens and still
/// participate in the union's exchange.
pub(crate) fn join(page_size: u32, max_kv_len: u32) -> Columns {
    Columns {
        rows: Rows {
            query_offsets: vec![0],
            ..Rows::default()
        },
        page_size,
        max_kv_len,
        ..Columns::default()
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::philox::DrawAddress;
    use std::borrow::Cow;
    use storage::runtime::GroupId;

    /// The arena's extent the tests' steps are staged with.
    const BOUND: [u64; BOUNDS] = [1 << 40, 1 << 40, 1 << 41];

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

    /// A staged call that writes a position whose block the slot does not hold, or holds
    /// read-only, is refused; one whose blocks are its own and writable is not.
    #[test]
    fn a_staged_call_is_refused_where_its_block_is_missing_or_read_only() {
        use storage::runtime::{Completion, OwnerId, Page, Request, RequestId};

        let mut tables = PageTable::new(GroupId(0), &[(0, 1 << 20)], &[1]);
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
            let layout = Layout::of([&bucket]).unwrap();
            let mut block = vec![0xff; layout.bytes() as usize];
            fill((&layout, 16, 128, BOUND), &columns, &bucket, &mut block).unwrap();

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
        let layout = Layout::of([&bucket]).unwrap();
        let mut block = vec![0xff; layout.bytes() as usize];
        let columns = progress(&[4, 2]);
        fill((&layout, 16, 128, BOUND), &columns, &bucket, &mut block).unwrap();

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
        assert!(fill((&layout, 16, 128, BOUND), &wide, &bucket, &mut block).is_err());
    }

    /// A staged row states the prompt token after its last where its request holds it, and a
    /// row that states none, a row past the batch's and every row of a batch that states none
    /// read [`NO_SLOT`]; every staged row's logits row gathers its last token, and only the row
    /// that samples commits its sample.
    #[test]
    fn a_staged_row_states_the_token_after_it_and_samples_its_last() {
        let bucket = Bucket::prefill(4, 64, crate::batch::StepMode::PREFILL_OUTPUT);
        let layout = Layout::of([&bucket]).unwrap();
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
                (&layout, 16, 128, BOUND),
                &prefill(following),
                &bucket,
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
        let layout = Layout::of([&bucket]).unwrap();
        let mut block = vec![0; layout.bytes() as usize];
        fill((&layout, 16, 128, BOUND), &inert, &bucket, &mut block).unwrap();
        let progress = read(&layout, &mut block, Column::Progress, 2 * PROGRESS_FIELDS);
        assert_eq!(
            progress[PROGRESS_FIELDS], 16,
            "the refused row lies on the padding row"
        );
    }

    /// An expert-union join batch stages zero calls and zero live tokens on the padding row so
    /// `prepare_inputs` produces `seq_lens = [0]` (skipping KV attention loads on the unbacked
    /// padding row) and `refused = [0]`.
    #[test]
    fn join_columns_stage_zero_token_padding_row() {
        let bucket = Bucket::step("", crate::batch::StepMode::DECODE_GREEDY, 1, 1);
        let layout = Layout::of([&bucket]).unwrap();
        let mut block = vec![0xff; layout.bytes() as usize];
        fill(
            (&layout, 16, 128, BOUND),
            &join(64, 4096),
            &bucket,
            &mut block,
        )
        .unwrap();

        assert_eq!(read(&layout, &mut block, Column::LiveTokens, 1), [0]);
        assert_eq!(read(&layout, &mut block, Column::Queries, 1), [0]);
        assert_eq!(read(&layout, &mut block, Column::QueryOffsets, 2), [0, 0]);
        assert_eq!(read(&layout, &mut block, Column::SlotRows, 1), [16]);
        assert_eq!(read(&layout, &mut block, Column::TableRows, 1), [16]);
        assert_eq!(read(&layout, &mut block, Column::Slots, 1), [NO_SLOT]);
        // Progress row: `[slot=16 (padding), first=0, count=0, extent=1, staged_draw=0, staged_start=u32::MAX]`.
        assert_eq!(
            read(&layout, &mut block, Column::Progress, PROGRESS_FIELDS),
            [16, 0, 0, 1, 0, u32::MAX]
        );
    }

    /// A strided verification batch (`stride = 4`) accepts a constrained row clamped to 1 token
    /// (`span = 1`) alongside an unconstrained 4-token speculative row, applying the grammar ban
    /// mask solely to position 0 of the constrained row; any multi-token strided row carrying a
    /// single-state grammar ban mask is explicitly refused with `Error::Invariant`.
    #[test]
    fn strided_verify_accepts_single_token_grammar_row_and_refuses_multi_token_mask() {
        let bucket = Bucket::step("verify", crate::batch::StepMode::DECODE_SAMPLED, 2, 8);
        let layout = Layout::of([&bucket]).unwrap();
        let mut block = vec![0; layout.bytes() as usize];

        // Row 0: constrained 1-token row with grammar mask; Row 1: unconstrained 4-token row.
        let mut mixed = progress(&[1, 4]);
        mixed.ban_masks = vec![vec![0b1010_0101], Vec::new()];
        let staged = fill((&layout, 16, 32, BOUND), &mixed, &bucket, &mut block)
            .expect("bound=1 constrained row co-schedules cleanly inside stride=4 verify batch");
        assert_eq!(staged, vec![0b1010_0101]);
        let adj = read(&layout, &mut block, Column::Adjustments, 16);
        // Logit 0 (row 0, pos 0) uses ban mask 0; logits 1..3 (inactive tail of row 0) and
        // logits 4..7 (unconstrained row 1) carry NO_SLOT.
        assert_eq!(adj[1], 0);
        for logit in 1..8 {
            assert_eq!(adj[2 * logit + 1], NO_SLOT, "logit {logit}");
        }

        // Invalid: 4-token row carrying a single-state grammar ban mask must fail loudly.
        let mut bad = progress(&[4, 4]);
        bad.ban_masks = vec![vec![0b1010_0101], Vec::new()];
        let err = fill((&layout, 16, 32, BOUND), &bad, &bucket, &mut block)
            .expect_err("multi-token strided row with single-state ban mask must be refused");
        assert!(
            matches!(err, Error::Invariant(_)),
            "expected Error::Invariant, got {err:?}"
        );
    }
}
