//! The input tensors of a causal runner: their layout in the input block, and the padding rules
//! that turn a batch's host columns into their bytes.
//!
//! Every forward of the runner reads the same columns at the same addresses. The layout is
//! computed once, from the most rows and the most tokens any bucket holds, and every column
//! starts at an aligned offset of the runner's input block; a bucket narrower than the largest
//! reads the head of each column.
//!
//! ## The columns
//!
//! `T` is the layout's tokens and `R` its rows. A *padding entry* is what a column holds past
//! the batch's own tokens or rows, up to the bucket's.
//!
//! | Column | Type and extent | Holds | Padding entry |
//! | --- | --- | --- | --- |
//! | [`Column::InputIds`] | U32 `[T]` | the token ids a prefill embeds, which it stages ([`Column::StagedIds`]) | `0` |
//! | [`Column::Positions`] | I32 `[T]` | rotary positions | `0` |
//! | [`Column::SlotMapping`] | U32 `[T]` | the cache slot each token writes ([`slot_mapping`]) | [`NO_SLOT`] |
//! | [`Column::Targets`] | U32 `[T]` | the prompt token each token's logits score | [`NO_SLOT`] |
//! | [`Column::SeqLens`] | U32 `[R]` | keys visible to each row's last query | `0` |
//! | [`Column::QueryOffsets`] | U32 `[R + 1]` | where each row's span of tokens begins | the batch's token count |
//! | [`Column::Queries`] | U32 `[R]` | the queries each row holds, the first tokens of its span | `0` |
//! | [`Column::LogitsRows`] | U32 `[R]` | the hidden row each row's logits are computed from | `0` |
//! | [`Column::NextIds`] | U32 `[R]` | the input after each row's tokens where its request holds it, which a context that reads ahead of its positions embeds at the row's last one (`evoserve::model::Batch::next`); [`NO_SLOT`] where the row's own choice comes next | [`NO_SLOT`] |
//! | [`Column::Slots`] | U32 `[R]` | each row's request slot, as the sampler and the recurrent state read it | [`NO_SLOT`] |
//! | [`Column::TableRows`] | U32 `[R]` | each row's row of the page tables the forward gathers | the padding row |
//! | [`Column::SlotRows`] | U32 `[R]` | each row's row of the slots' next input tokens | the padding row |
//! | [`Column::CallSlots`] | U32 `[R]` | each call's row of the slots' positions | the padding row |
//! | [`Column::Parameters`] | F32 `[R, PARAMETER_COLUMNS]` | sampling parameters | zeros |
//! | [`Column::Adjustments`] | U32 `[R, 2]` | each row's bias flag and ban mask index | `0`, [`NO_SLOT`] |
//! | [`Column::Commit`] | I32 `[COMMIT_FIELDS, R]` | the commit table, one row per call | slot and task `-1` |
//! | [`Column::Valid`], [`Column::Active`] | I32 `[R]` | whether a task's token counts | `1` |
//! | [`Column::Continuation`] | U8 `[R]` | whether a task's request continues | `0` |
//! | [`Column::Points`] | I32 `[R]` | the span a verification accepted | `0` |
//! | [`Column::LiveTokens`] | U32 `[1]` | the tokens the batch itself holds | |
//! | [`Column::NextContext`] | U32 `[R, w]` | where the `w` token ids its slot's next row continues from lie in the id history | the row's own context |
//! | [`Column::StateBlocks`] | U32 `[R]` | each state row's live block, its first unit (`nn::TokenBatch::state_blocks`) | [`NO_SLOT`] |
//! | [`Column::StateFrames`] | U32 `[R, K]` | the frames of each state row's live block, from its first: the block and the `K − 1` after it | [`NO_SLOT`] |
//! | [`Column::Progress`] | U32 `[R, 8]` | each row's `prepare_inputs` row: its slot row, first token, tokens, extent, staged draw/cache positions, and state checkpoint policy ([`progress_row`]) | the padding row, no token |
//! | [`Column::Seeds`] | U32 `[R, 2]` | each row's random stream, its key's low and high words | `0` |
//! | [`Column::StagedIds`] | U32 `[T]` | the ids the host stages, a prompt's; [`NOT_STAGED`] for a token its slot's progress supplies | [`NOT_STAGED`] |
//! | [`Column::LiveFrames`], [`Column::AdvancedFrames`] | U32 `[R, K]` | in a paired forward, the frames of each state row's live block and of the block the forward advances in its place, which it copies the live block into first | [`NO_SLOT`] |
//!
//! A runner that verifies drafts lays out the verification columns below (`D` drafts at most; zero
//! without drafting). In a verification bucket the sampling row columns above hold one entry per
//! token, and the columns below describe its sequences.
//!
//! | Column | Type and extent | Holds | Padding entry |
//! | --- | --- | --- | --- |
//! | [`Column::StateOffsets`] | U32 `[R + 1]` | the packed token offsets of the batch's sequences | the batch's token count |
//! | [`Column::StateLens`] | U32 `[R]` | the tokens each sequence has seen, its own included | `0` |
//! | [`Column::StateSlots`] | U32 `[R]` | each sequence's request slot, as the slot state reads it | [`NO_SLOT`] |
//! | [`Column::TokenBlocks`] | U32 `[T]` | the block each token of a verification keeps the state after it in (`nn::TokenBatch::token_blocks`) | [`NO_SLOT`] |
//! | [`Column::TokenFrames`] | U32 `[T, K]` | the frames of each token's block, from its first | [`NO_SLOT`] |
//! | [`Column::DraftCells`] | U32 `[T]` | where the draft each token's sample is compared with, the id embedded after it in its row, lies among the step's drafts `[R, D]` | the cell past them |
//! | [`Column::Extras`] | U32 `[T, D]` | where the drafts before each token in its row, which its penalties count, lie among the step's drafts `[R, D]` | the cell past them |
//! | [`Column::Firsts`] | U32 `[R]` | each row's first token | `0` |
//! | [`Column::AcceptRates`] | F32 `[D]` | the conditional rate at which the draft at each offset stands under synthetic rejection sampling; `-1` under the standard method | |
//! | [`Column::NoSlot`] | U32 `[1]` | [`NO_SLOT`] sentinel cell for gathering past-end drafts | [`NO_SLOT`] |
//! | [`Column::TokenContext`] | U32 `[T, w]` | where the `w` token ids before each token lie in the id history | the token's own context |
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
//! writes them into the slot as the commit advances the slot's other state. A verification's
//! rows are its tokens, each of which reads its request's context through its slot;
//! [`Column::TokenContext`] names each token's `w` ids before it in that history, and the ids
//! its slot continues from are those of the token its acceptance ends on (`speculation`).
//!
//! ## Verify slots
//!
//! ## State blocks
//!
//! A model that keeps a recurrent state keeps each request's state in blocks of the cache's
//! pool, which its table of the state group names ([`fill_state`]): the live block at
//! `crate::batch::cache::LIVE`, a checkpoint at `(b − 1) / page` for the token count `b` it
//! holds the state after (the block that holds token `b − 1`: a block boundary, or a prompt's
//! end that a handoff continues from), and a verification's block of the state after its token at offset `t` at
//! `LIVE + 1 + t`. A block is named by its first unit, and its fields' frames by the `K` units
//! from there, `K` the most frames one state of a field spans (`StepConfig::state_frames`):
//! what a verification copies from the block of its last accepted token into the live block.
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
//! The commit table keeps the scheduler's signed form, because the commit kernel defines a
//! negative slot and a negative task as a row that commits nothing.
//!
//! ## Cache slots
//!
//! A batch names the cache position each token writes its key and value at, `-1` for none
//! (`Rows::cache_positions`), never a unit. The cache slot is computed here through the rank's
//! device block table ([`slot_mapping`]): position `p` of a call on slot `s` lies in the block
//! at position `p / page_size` of the slot's table of the call's cache group, whose run's unit
//! `u` gives the slot `u · page_size + p % page_size`. A token is written only into an entry
//! the table states writable: a call one of whose tokens names a position whose entry is
//! missing or read-only is refused, and none of its tokens writes. A refused call's rows are
//! laid out on no request slot ([`without_writes`]), so the rows whose cache slots the device
//! computes from their slot's table (a decode's, a verification's) write nothing either, and
//! neither does the commit or the recurrent state of any of its rows.
//!
//! ## Request slots
//!
//! The scheduler numbers request slots from one: slot `s` of `1..=slots`. On the device a
//! request slot owns **row `s - 1`** of every per-slot buffer (the runner's slot state, the
//! sampler's count and bias tables, the pooled page tables, the recurrent state's buffers),
//! and the padding row of the buffers that have one is the last, row `slots`. [`slot_row`]
//! is that rule, applied where each of the scheduler's values enters: the rows' slots (the
//! sampler's slot column, the table rows and the slot rows), the calls' slots, the slot field
//! of the commit table, and the slots a batch starts (`slots`). Slot zero and a slot past
//! `slots` name no request slot and are refused.
//!
//! ## Padding
//!
//! A padding token writes no cache slot. A row the batch does not fill is an empty sequence:
//! `seq_lens` states zero keys, since a row that names the padding page and claims a key would
//! have the attention kernel read that page as a request's. The query offsets end at the
//! batch's own tokens, so padding lies inside no row's span and the batch's live token count
//! is what bounds an operator over the token axis. The commit table's rows past the batch's
//! calls are inert.
//!
//! ## A paired forward
//!
//! A paired forward computes a served batch again beside the kernels of another generation,
//! and must write nothing a serving request reads. Its rows share one scratch page set, which
//! hands them its pages in row order, each row the pages of the context it reads
//! ([`scratch_spans`]); a batch whose rows need more pages than the set holds has no paired
//! forward. Its columns are the batch's with three differences ([`fill`] of a paired forward):
//! the tokens write their rows' scratch pages ([`scratch_column`]), each row gathers the row of
//! the set's page table that begins at its first page, and the commit table is inert.

use std::ops::Range;

use crate::batch::philox::DrawAddress;
use crate::batch::{Columns, Row, Rows};
use nn::NO_SLOT;
use tensor::{DType, Tensor};
use evoserve::sampling::commit::{COMMIT_FIELDS, column, mode};
use evoserve::sampling::parameters::PARAMETER_COLUMNS;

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
    InputIds,
    Positions,
    SlotMapping,
    Targets,
    SeqLens,
    QueryOffsets,
    Queries,
    LogitsRows,
    NextIds,
    Slots,
    TableRows,
    SlotRows,
    CallSlots,
    Parameters,
    Adjustments,
    Commit,
    Valid,
    Active,
    Continuation,
    Points,
    LiveTokens,
    StateOffsets,
    StateLens,
    StateSlots,
    DraftCells,
    Extras,
    Firsts,
    AcceptRates,
    NoSlot,
    NextContext,
    StateBlocks,
    StateFrames,
    TokenBlocks,
    TokenFrames,
    TokenContext,
    LiveFrames,
    AdvancedFrames,
    Progress,
    Seeds,
    StagedIds,
}

impl Column {
    /// The element type of the column's tensor.
    pub(crate) const fn dtype(self) -> DType {
        match self {
            Self::Positions
            | Self::Commit
            | Self::Valid
            | Self::Active
            | Self::Points => DType::I32,
            Self::Parameters | Self::AcceptRates => DType::F32,
            Self::Continuation => DType::U8,
            _ => DType::U32,
        }
    }

    /// The bytes of one element.
    const fn element(self) -> u64 {
        match self {
            Self::Continuation => 1,
            _ => 4,
        }
    }

    /// The elements of the column in a layout of `rows` rows and `tokens` tokens, for
    /// verifications of at most `drafts` drafts, a model that reads `history` ids before each
    /// token, and state blocks whose fields span at most `frames` frames.
    const fn elements(
        self,
        rows: usize,
        tokens: usize,
        drafts: usize,
        (history, frames): (usize, usize),
    ) -> usize {
        match self {
            Self::InputIds
            | Self::Positions
            | Self::SlotMapping
            | Self::Targets
            | Self::DraftCells
            | Self::TokenBlocks
            | Self::StagedIds => tokens,
            Self::QueryOffsets | Self::StateOffsets => rows + 1,
            Self::Parameters => rows * PARAMETER_COLUMNS as usize,
            Self::Adjustments => rows * 2,
            Self::NextContext => rows * history,
            Self::TokenContext => tokens * history,
            Self::Commit => rows * COMMIT_FIELDS,
            Self::LiveTokens | Self::NoSlot => 1,
            Self::Extras => tokens * drafts,
            Self::AcceptRates => drafts,
            Self::StateFrames | Self::LiveFrames | Self::AdvancedFrames => rows * frames,
            Self::TokenFrames => tokens * frames,
            Self::Progress => rows * PROGRESS_FIELDS,
            Self::Seeds => rows * 2,
            _ => rows,
        }
    }
}

/// Where each input tensor lies in the runner's input block.
///
/// It is computed once, for the most rows and the most tokens any bucket of the runner holds,
/// which may come from two buckets: a long narrow prefill and a short wide decode.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    /// The rows a row column holds.
    rows: usize,
    /// The tokens a token column holds.
    tokens: usize,
    /// The drafts a verification holds at most; zero for a runner that speculates nothing.
    drafts: usize,
    /// The ids before a token the model reads (`nn::family::TokenHistory::width`); zero for a
    /// model that reads no token ids.
    history: usize,
    /// The most frames one state of a field spans (`StepConfig::state_frames`); zero for a
    /// model that keeps no recurrent state.
    frames: usize,
    /// Each column's offset in the block, by the column's discriminant.
    offsets: [u64; Column::COUNT],
    /// The bytes of the block.
    bytes: u64,
}

impl Layout {
    /// The layout of columns of `rows` rows and `tokens` tokens, for verifications of at most
    /// `drafts` drafts, a model that reads `history` ids before each token, and state fields of
    /// at most `frames` frames.
    pub(crate) fn new(
        rows: usize,
        tokens: usize,
        drafts: usize,
        (history, frames): (usize, usize),
    ) -> Self {
        let mut offsets = [0; Column::COUNT];
        let mut bytes = 0_u64;

        for (offset, column) in offsets.iter_mut().zip(Column::iter()) {
            *offset = bytes;

            let elements = column.elements(rows, tokens, drafts, (history, frames)) as u64;
            bytes += (elements * column.element()).next_multiple_of(ALIGNMENT);
        }

        Self {
            rows,
            tokens,
            drafts,
            history,
            frames,
            offsets,
            bytes,
        }
    }

    /// The layout that holds every bucket of `buckets`, for verifications of at most `drafts`
    /// drafts, a model that reads `history` ids before each token, and state fields of at most
    /// `frames` frames.
    ///
    /// Each token of a verification is a sampling row, so a verification bucket's row columns hold
    /// its tokens.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for an empty set.
    pub(crate) fn of<'a>(
        buckets: impl IntoIterator<Item = &'a Bucket>,
        drafts: u32,
        (history, frames): (u32, u32),
    ) -> Result<Self> {
        let (mut rows, mut tokens) = (0, 0);
        for bucket in buckets {
            let sampled = if bucket.is_verify() {
                bucket.tokens
            } else {
                bucket.rows
            };

            rows = rows.max(sampled as usize);
            tokens = tokens.max(bucket.tokens as usize);
        }

        if rows == 0 || tokens == 0 {
            return Err(Error::Invalid(
                "a causal runner with no bucket has no input tensor to lay out".into(),
            ));
        }
        Ok(Self::new(
            rows,
            tokens,
            drafts as usize,
            (history as usize, frames as usize),
        ))
    }

    /// The tokens a token column holds.
    pub(crate) const fn tokens(&self) -> usize {
        self.tokens
    }

    /// The drafts a verification holds at most.
    pub(crate) const fn drafts(&self) -> usize {
        self.drafts
    }

    /// The ids before a token the model reads; zero for a model that reads no token ids.
    pub(crate) const fn history(&self) -> usize {
        self.history
    }

    /// The rows a row column holds: the capacity of the commit table.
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

    /// Mutable typed slice covering the leading `count` elements of `column` inside `block`.
    pub(crate) fn slice_mut<'a, T: bytemuck::Pod>(
        &self,
        block: &'a mut [u8],
        column: Column,
        count: usize,
    ) -> Result<&'a mut [T]> {
        let len_bytes = count * size_of::<T>();
        let start = self.offset(column) as usize;
        let elements = column.elements(
            self.rows,
            self.tokens,
            self.drafts,
            (self.history, self.frames),
        );
        let capacity = elements * column.element() as usize;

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
        let elements = column.elements(
            self.rows,
            self.tokens,
            self.drafts,
            (self.history, self.frames),
        );
        let capacity = elements * column.element() as usize;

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

/// The fields of a row of [`Column::Progress`], as `evoserve::progress::PrepareArgs::rows`
/// states them.
pub(crate) const PROGRESS_FIELDS: usize = 8;

/// A staged id, or a staged cache start, the host leaves to the slot's progress on the device.
pub(crate) const NOT_STAGED: u32 = u32::MAX;

/// One row of [`Column::Progress`]: the row continues slot row `slot` (the padding row for a row
/// on no slot), takes `count` tokens from `first` in a span of `extent`, when its ids are staged
/// `staged` states the draw and cache positions of its first token, and `(state_flags,
/// state_interval)` governs device-side recurrent-state checkpoint calculation.
pub(crate) const fn progress_row(
    slot: u32,
    (first, count, extent): (u32, u32, u32),
    staged: Option<(u32, u32)>,
    (state_flags, state_interval): (u32, u32),
) -> [u32; PROGRESS_FIELDS] {
    let (draw, start) = match staged {
        Some(staged) => staged,
        None => (0, NOT_STAGED),
    };
    [
        slot,
        first,
        count,
        extent,
        draw,
        start,
        state_flags,
        state_interval,
    ]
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

/// A call [`slot_mapping`] refused: its index among the batch's calls, and why.
pub(crate) type Refusal = (usize, String);

/// The cache slot each token of `rows` writes, as [`Column::SlotMapping`] holds it, and the
/// calls refused for a token whose entry may not be written (module documentation).
///
/// `tables` is the rank's device block table and `page_size` the tokens of a block of the
/// calls' cache groups, of which a call may write the first `groups`, the attention groups;
/// the class of cache group `g` is class `g`. A token at a negative cache
/// position writes nothing ([`NO_SLOT`]). A token at position `p` of a call on slot `s` writes
/// `u · page_size + p % page_size`, `u` the unit of the entry at position `p / page_size` of
/// the slot's table of the call's class, when that entry is writable
/// ([`BlockTables::writable`]). A call one of whose tokens names an entry that is missing or
/// read-only is returned among the refusals, with its index and the reason, and none of its
/// tokens writes.
///
/// # Errors
///
/// [`Error::Invalid`] for rows whose offsets or calls do not describe its tokens, a call that
/// writes a cache group past `groups`, or an entry whose block is not one unit: a token's cache
/// slot names one.
pub(crate) fn slot_mapping(
    rows: &Rows,
    tables: &BlockTables,
    page_size: u32,
    groups: u32,
) -> Result<(Vec<u32>, Vec<Refusal>)> {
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

    let mut mapping = vec![NO_SLOT; tokens];
    let mut refused = Vec::new();
    for (index, call) in rows.calls.iter().enumerate() {
        let (first, last) = (offset(call.rows.start)?, offset(call.rows.end)?);
        let class = u8::try_from(call.cache_group).map_err(|_| {
            Error::Invalid(format!(
                "call {index} writes cache group {}, which names no class",
                call.cache_group
            ))
        })?;

        // The call's slots, written only once every token of it is known to be writable.
        let mut written = Vec::with_capacity(last.saturating_sub(first));
        let mut refusal = None;
        for token in first..last {
            let Ok(position) = u32::try_from(rows.cache_positions[token]) else {
                continue;
            };
            if call.cache_group >= groups {
                return Err(Error::Invalid(format!(
                    "call {index} on slot {} writes cache group {}, and the forward writes {groups} \
                     attention groups",
                    call.slot, call.cache_group
                )));
            }
            let block = position / page_size;

            let reason = match tables.run_and_writable(call.slot, class, block) {
                None => Some("holds no entry"),
                Some((_, false)) => Some("is read-only"),
                Some(((_, unit, 1), true)) => {
                    let slot =
                        u64::from(unit) * u64::from(page_size) + u64::from(position % page_size);
                    let slot = u32::try_from(slot)
                        .ok()
                        .filter(|slot| *slot != NO_SLOT)
                        .ok_or_else(|| {
                            Error::Invalid(format!(
                                "cache slot {slot} lies outside the slots a cache column \
                                 addresses"
                            ))
                        })?;
                    written.push((token, slot));
                    None
                }
                Some(((_, _, units), true)) => {
                    return Err(Error::Invalid(format!(
                        "the block at position {block} of class {class} of slot {} spans \
                         {units} units, and a token's cache slot names one",
                        call.slot
                    )));
                }
            };

            if let Some(reason) = reason {
                refusal = Some(format!(
                    "call {index} on slot {} writes cache position {position}, whose block at \
                     position {block} of class {class} {reason}",
                    call.slot
                ));
                break;
            }
        }

        match refusal {
            Some(reason) => refused.push((index, reason)),
            None => {
                for (token, slot) in written {
                    mapping[token] = slot;
                }
            }
        }
    }
    Ok((mapping, refused))
}

/// `columns` with the calls `refused` names ([`slot_mapping`]) laid out to write nothing: each
/// such call's rows run on no request slot, its tokens write no cache position, its commit commits
/// nothing, its rows keep no recurrent-state checkpoint and no state copy restores its slot.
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
        // The optional row columns are empty when no row of the batch sets them.
        if let Some(kept) = inert.checkpoints.get_mut(owned.clone()) {
            kept.fill(0);
        }
        if let Some(flags) = inert.state_flags.get_mut(owned.clone()) {
            flags.fill(0);
        }
        if let Some(positions) = inert.rows.cache_positions.get_mut(first..last) {
            positions.fill(-1);
        }
        for field in [column::SLOT, column::TASK] {
            if let Some(cell) = inert.commit.get_mut(field * calls + index) {
                *cell = -1;
            }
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
/// page tables and of the slot state; `vocabulary` is the width of a logit row. `mapping` is
/// the cache slot each of the batch's tokens writes: [`slot_mapping`] for a serving step,
/// [`scratch_column`] for a paired forward, and empty for a step that writes none; the
/// bucket's tokens past it write nothing. `scratch` is the scratch pages each row of a paired
/// forward takes ([`scratch_spans`]), and `None` for every other step.
///
/// # Errors
///
/// [`Error::Invalid`] for a batch the bucket does not hold, a row whose slot the runner holds
/// no state for, a negative token id, length or offset, or columns the sampler's encoders
/// refuse; [`Error::Invariant`] for a commit table that is not one row per call or a mapping
/// of more tokens than the bucket's.
#[expect(
    clippy::too_many_arguments,
    reason = "the runner's shape, the batch, its bucket, the cache slots it writes and the block"
)]
pub(crate) fn fill(
    layout: &Layout,
    slots: u32,
    vocabulary: u32,
    columns: &Columns,
    bucket: &Bucket,
    mapping: &[u32],
    scratch: Option<&[Range<u32>]>,
    block: &mut [u8],
) -> Result<Vec<u32>> {
    let rows = &columns.rows;
    let (tokens, sequences, calls) = (rows.tokens(), rows.rows(), rows.calls.len());
    let (bucket_tokens, bucket_rows) = (bucket.tokens as usize, bucket.rows as usize);

    if tokens > bucket_tokens || sequences > bucket_rows || calls > bucket_rows {
        return Err(Error::Invalid(format!(
            "a batch of {sequences} rows, {calls} calls and {tokens} tokens does not fit bucket \
             {bucket}"
        )));
    }
    if bucket_tokens > layout.tokens || bucket_rows > layout.rows {
        return Err(Error::Invariant(format!(
            "bucket {bucket} is larger than the {} rows and {} tokens the input tensors hold",
            layout.rows, layout.tokens
        )));
    }
    if mapping.len() > bucket_tokens {
        return Err(Error::Invariant(format!(
            "a slot mapping of {} tokens for bucket {bucket}",
            mapping.len()
        )));
    }
    if rows.query_offsets.len() != sequences + 1 {
        return Err(Error::Invalid(format!(
            "the batch states {} query offsets for its {sequences} rows",
            rows.query_offsets.len()
        )));
    }

    // ---- Token columns: written directly into `block` to avoid per-step heap Vecs ----

    // A decode's ids are gathered from the slot state on the device and this column is not
    // read; a prefill embeds it, so each entry is a token of the vocabulary.
    {
        let ids = layout.slice_mut::<u32>(block, Column::InputIds, bucket_tokens)?;
        let n = columns.input_ids.len().min(bucket_tokens);
        for (token, (id, held)) in ids[..n].iter_mut().zip(&columns.input_ids).enumerate() {
            if *held < 0 && !bucket.is_decode() {
                return Err(Error::Invalid(format!(
                    "token {token} of the batch states the id {held}, which is no token"
                )));
            }
            *id = index(*held, 0);
        }
        ids[n..].fill(0);
    }

    {
        let positions = layout.slice_mut::<i32>(block, Column::Positions, bucket_tokens)?;
        positions[..tokens].copy_from_slice(&rows.positions);
        positions[tokens..].fill(0);
    }

    {
        let padded = layout.slice_mut::<u32>(block, Column::SlotMapping, bucket_tokens)?;
        padded[..mapping.len()].copy_from_slice(mapping);
        padded[mapping.len()..].fill(NO_SLOT);
    }

    {
        let targets = layout.slice_mut::<u32>(block, Column::Targets, bucket_tokens)?;
        let n = columns.targets.len().min(bucket_tokens);
        for (target, held) in targets[..n].iter_mut().zip(&columns.targets) {
            *target = index(*held, NO_SLOT);
        }
        targets[n..].fill(NO_SLOT);
    }

    layout.slice_mut::<u32>(block, Column::LiveTokens, 1)?[0] = tokens as u32;

    // ---- Row columns: the batch's rows, then empty sequences ----

    {
        let lengths = layout.slice_mut::<u32>(block, Column::SeqLens, bucket_rows)?;
        let n = rows.seq_lens.len().min(bucket_rows);
        for (length, held) in lengths[..n].iter_mut().zip(&rows.seq_lens) {
            *length = count("sequence length", *held)?;
        }
        lengths[n..].fill(0);
    }

    // The offsets end where the batch's own tokens end: every row past the batch's holds no
    // query, and the padding tokens belong to no row.
    {
        let offsets = layout.slice_mut::<u32>(block, Column::QueryOffsets, bucket_rows + 1)?;
        for (dst, held) in offsets[..=sequences].iter_mut().zip(&rows.query_offsets) {
            *dst = count("query offset", *held)?;
        }
        let end = offsets[sequences];
        offsets[sequences + 1..].fill(end);

        // A row this fill lays out holds its whole span, packed or one token a row; a
        // verification states each row's own ([`super::speculation::fill_verification`]).
        let spans: Vec<u32> = offsets.windows(2).map(|span| span[1] - span[0]).collect();
        layout
            .slice_mut::<u32>(block, Column::Queries, bucket_rows)?
            .copy_from_slice(&spans);
    }

    // The input after each row's tokens where its request holds it; a row past the batch's, and
    // one whose own choice comes next, states none.
    {
        let next = layout.slice_mut::<u32>(block, Column::NextIds, bucket_rows)?;
        let n = columns.next_ids.len().min(bucket_rows);
        for (id, held) in next[..n].iter_mut().zip(&columns.next_ids) {
            *id = index(*held, NO_SLOT);
        }
        next[n..].fill(NO_SLOT);
    }

    // ---- Progress rows (`prepare_inputs`) ----

    // A decode row continues its slot's progress on the device: its id is the token the step
    // before it committed, at the slot's length. A prompt row's ids are the host's, with their
    // positions and cache slots, its keys ending at its stated length. Each row draws in its
    // request's stream at the position of the token it samples, its last.
    {
        let decode = bucket.is_decode();
        let offsets = layout.slice_mut::<u32>(block, Column::QueryOffsets, bucket_rows + 1)?;
        let spans: Vec<(u32, u32)> = offsets
            .windows(2)
            .map(|span| (span[0], span[1] - span[0]))
            .collect();

        // Every token in `0..bucket_tokens` must lie in some row's `[first, first + extent)` so
        // `prepare_inputs` writes padding values (`ids = 0`, `slots = NO_SLOT`, ...) into the
        // uninitialized output buffers past the batch's live tokens. Distribute trailing padding
        // `[tokens, bucket_tokens)` across unused rows, or extend the last row when all rows are
        // occupied.
        let pad_rows = bucket_rows.saturating_sub(sequences);
        let pad_tokens = bucket_tokens.saturating_sub(tokens);

        let mut progress = Vec::with_capacity(bucket_rows * PROGRESS_FIELDS);
        let mut seeds = Vec::with_capacity(bucket_rows * 2);
        for (row, &(first, count)) in spans.iter().enumerate() {
            let slot = match columns.slots.get(row).copied().map(u32::try_from) {
                Some(Ok(slot)) if row < sequences => slot_row(slot, slots)?,
                _ => slots,
            };
            let address = columns.draws.get(row).copied().unwrap_or_default();
            let staged = match decode {
                true => None,
                false => {
                    let length = rows
                        .seq_lens
                        .get(row)
                        .map_or(0, |held| (*held).max(0) as u32);
                    let draw = (address.position as u32).saturating_sub(count.saturating_sub(1));
                    Some((draw, length.saturating_sub(count)))
                }
            };
            let (row_first, row_extent) = if row >= sequences && pad_rows > 0 {
                let pad_index = row - sequences;
                let start = tokens + (pad_index * pad_tokens) / pad_rows;
                let end = tokens + ((pad_index + 1) * pad_tokens) / pad_rows;
                (start as u32, (end - start) as u32)
            } else if pad_rows == 0 && row + 1 == bucket_rows {
                (first, (bucket_tokens as u32).saturating_sub(first))
            } else {
                (first, count)
            };
            let (state_flags, state_interval) = if row < sequences && scratch.is_none() {
                (
                    u32::from(columns.state_flags.get(row).copied().unwrap_or(0)),
                    columns.state_interval,
                )
            } else {
                (0, 0)
            };
            progress.extend(progress_row(
                slot,
                (row_first, count, row_extent),
                staged,
                (state_flags, state_interval),
            ));
            seeds.extend([address.key as u32, (address.key >> 32) as u32]);
        }
        layout.put(block, Column::Progress, &progress)?;
        layout.put(block, Column::Seeds, &seeds)?;

        let staged = layout.slice_mut::<u32>(block, Column::StagedIds, bucket_tokens)?;
        staged.fill(NOT_STAGED);
        if !decode {
            for (id, held) in staged.iter_mut().zip(&columns.input_ids) {
                *id = index(*held, 0);
            }
        }
    }

    let read_u32 = |block: &[u8], off: usize| -> u32 {
        u32::from_ne_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]])
    };

    // A row's logits are those of the last token of its own query span, which is its own
    // index only when every row holds one token. A row that samples nothing gathers hidden
    // row zero, and so does a padding row; their samples are discarded.
    {
        let logits_off = layout.offset(Column::LogitsRows) as usize;
        let query_off = layout.offset(Column::QueryOffsets) as usize;
        let logits_n = rows.logits_rows.len().min(bucket_rows);
        // Compute logits rows reading query_offsets directly from `block`.
        for row in 0..bucket_rows {
            let gathered = if row < logits_n && rows.logits_rows[row] >= 0 {
                let next_offset = read_u32(block, query_off + (row + 1) * 4);
                next_offset.min(tokens as u32).saturating_sub(1)
            } else {
                0
            };
            block[logits_off + row * 4..logits_off + (row + 1) * 4]
                .copy_from_slice(&gathered.to_ne_bytes());
        }
    }

    {
        let sampler_slots = layout.slice_mut::<u32>(block, Column::Slots, bucket_rows)?;
        sampler_slots.fill(NO_SLOT);
        for (row, held) in columns.slots.iter().enumerate().take(sequences) {
            let Ok(slot) = u32::try_from(*held) else {
                continue;
            };
            sampler_slots[row] = slot_row(slot, slots)?;
        }
    }

    // SlotRows and TableRows mirror Slots (with `slots` as the padding row instead of NO_SLOT).
    {
        let slots_off = layout.offset(Column::Slots) as usize;
        let slot_rows_off = layout.offset(Column::SlotRows) as usize;
        let call_slots_off = layout.offset(Column::CallSlots) as usize;
        for row in 0..bucket_rows {
            let s = read_u32(block, slots_off + row * 4);
            let sr = if s == NO_SLOT { slots } else { s };
            block[slot_rows_off + row * 4..slot_rows_off + (row + 1) * 4]
                .copy_from_slice(&sr.to_ne_bytes());
        }

        // A serving row's pages are its slot's row of the pooled tables. A paired forward's row
        // gathers the row of the scratch set's table that begins at its first page.
        match scratch {
            Some(spans) => {
                let first = layout.slice_mut::<u32>(block, Column::TableRows, bucket_rows)?;
                let n = spans.len().min(bucket_rows);
                for (row, span) in first[..n].iter_mut().zip(spans) {
                    *row = if span.is_empty() { 0 } else { span.start };
                }
                first[n..].fill(0);
            }
            None => {
                let table_rows_off = layout.offset(Column::TableRows) as usize;
                block.copy_within(
                    slot_rows_off..slot_rows_off + bucket_rows * 4,
                    table_rows_off,
                );
            }
        }

        // A call's state is its slot's, which its rows share: the slot of the first row it owns.
        for index in 0..bucket_rows {
            let sr = rows
                .calls
                .get(index)
                .map(|call| call.rows.start as usize)
                .filter(|&r| r < bucket_rows)
                .map_or(slots, |r| read_u32(block, slot_rows_off + r * 4));
            block[call_slots_off + index * 4..call_slots_off + (index + 1) * 4]
                .copy_from_slice(&sr.to_ne_bytes());
        }
    }

    {
        let width = PARAMETER_COLUMNS as usize;
        let encoded = layout.slice_mut::<f32>(block, Column::Parameters, bucket_rows * width)?;
        columns::write_parameters(&columns.parameters, encoded)?;
    }

    let masks = {
        let adj = layout.slice_mut::<u32>(block, Column::Adjustments, 2 * bucket_rows)?;
        columns::write_adjustments(&columns.biased, &columns.banned, vocabulary, adj)?
    };

    // ---- What a row's slot continues from: its token ids ----

    let history_width = layout.history();
    if history_width > 0 {
        let query_off = layout.offset(Column::QueryOffsets) as usize;
        let next_off = layout.offset(Column::NextContext) as usize;
        let w = history_width as u32;
        let r_total = bucket_rows as u32;
        for row in 0..bucket_rows {
            let first = read_u32(block, query_off + row * 4);
            let end = read_u32(block, query_off + (row + 1) * 4);
            let held = end.saturating_sub(first);
            for entry in 0..w {
                let back = w - entry;
                let value = match held.checked_sub(back) {
                    Some(token) => w * r_total + first + token,
                    None => w * row as u32 + w - (back - held),
                };
                let dst = next_off + (row * history_width + entry as usize) * 4;
                block[dst..dst + 4].copy_from_slice(&value.to_ne_bytes());
            }
        }
    }

    // ---- The commit: one row per call, the rest of the table inert ----

    {
        let cap = layout.rows;
        let table = layout.slice_mut::<i32>(block, Column::Commit, COMMIT_FIELDS * cap)?;
        if scratch.is_some() {
            table.fill(0);
            table[column::SLOT * cap..(column::SLOT + 1) * cap].fill(-1);
            table[column::TASK * cap..(column::TASK + 1) * cap].fill(-1);
        } else {
            if columns.commit.len() != COMMIT_FIELDS * calls || calls > cap {
                return Err(Error::Invariant(format!(
                    "a commit table of {} values for {COMMIT_FIELDS} fields of {calls} rows in a \
                     table of {cap}",
                    columns.commit.len()
                )));
            }
            table.fill(0);
            table[column::SLOT * cap + calls..(column::SLOT + 1) * cap].fill(-1);
            table[column::TASK * cap + calls..(column::TASK + 1) * cap].fill(-1);
            for field in 0..COMMIT_FIELDS {
                let dst_row = &mut table[field * cap..field * cap + calls];
                let src_row = &columns.commit[field * calls..(field + 1) * calls];
                for (dst, &value) in dst_row.iter_mut().zip(src_row) {
                    *dst = i32::try_from(value).map_err(|_| {
                        Error::Invalid(format!("a commit table value {value} does not fit i32"))
                    })?;
                }
            }
            for cell in &mut table[column::SLOT * cap..column::SLOT * cap + calls] {
                if let Ok(slot) = u32::try_from(*cell) {
                    *cell = slot_row(slot, slots)? as i32;
                }
            }
        }
    }

    // The per-task columns of a step that verifies no draft: every task's token counts, no
    // task's request is continued by a predicate, and no span is accepted.
    layout
        .slice_mut::<i32>(block, Column::Valid, layout.rows)?
        .fill(1);
    layout
        .slice_mut::<i32>(block, Column::Active, layout.rows)?
        .fill(1);
    layout
        .slice_mut::<u8>(block, Column::Continuation, layout.rows)?
        .fill(0);
    layout
        .slice_mut::<i32>(block, Column::Points, layout.rows)?
        .fill(0);

    Ok(masks)
}

/// The block of class `class` request slot `slot`'s table holds at `position` in the rank's
/// device block table, as its first unit, and whether a batch may write it.
fn block_of(tables: &BlockTables, slot: u32, class: u8, position: u32) -> Option<(u32, bool)> {
    let (_, first, _) = tables.run(slot, class, position)?;

    Some((first, tables.writable(slot, class, position)))
}

/// The frames of a block from its first unit `first`: `first` and the `frames − 1` units after
/// it, or [`NO_SLOT`] each for a row that names no block.
fn frames_of(first: u32, frames: usize) -> impl Iterator<Item = u32> {
    (0..frames as u32).map(move |frame| match first {
        NO_SLOT => NO_SLOT,
        first => first + frame,
    })
}

/// Writes into `block` the state columns of the batch `columns`, a token batch of a model that
/// keeps a recurrent state, padded to `bucket` (module documentation, state blocks): each state
/// row's live block and its checkpoint's block from the request's table of the state group,
/// class `class` of the rank's `tables`, and in a verification the block each token keeps the
/// state after it in. `page` is the state group's block size, which places a checkpoint, and
/// `frames` the frames of a field a copy moves. A verification's state rows are its calls; any
/// other batch's are its rows.
///
/// # Errors
///
/// [`Error::Invalid`] for a row whose request's table holds no live block, a checkpoint or a
/// verification's block, or holds one a batch may not write.
pub(crate) fn fill_state(
    layout: &Layout,
    tables: &BlockTables,
    (class, frames): (u8, usize),
    columns: &Columns,
    verify: bool,
    bucket: &Bucket,
    block: &mut [u8],
) -> Result<()> {
    let rows = &columns.rows;
    let bucket_rows = bucket.rows as usize;
    let bucket_tokens = bucket.tokens as usize;
    let refuse = |slot: u32, position: u32, what: &str| {
        Error::Invalid(format!(
            "request slot {slot} holds no writable {what} at position {position} of its state \
             table"
        ))
    };
    let writable = |slot: u32, position: u32, what: &str| -> Result<u32> {
        match block_of(tables, slot, class, position) {
            Some((first, true)) => Ok(first),
            _ => Err(refuse(slot, position, what)),
        }
    };

    let mut live = vec![NO_SLOT; bucket_rows];
    let mut token_blocks = vec![NO_SLOT; bucket_tokens];

    // A verification's state rows are its calls, each over its row's tokens; any other batch's
    // are its rows.
    let state_rows: Vec<(usize, usize)> = if verify {
        rows.calls
            .iter()
            .map(|call| call.rows.start as usize)
            .enumerate()
            .collect()
    } else {
        (0..rows.rows()).map(|row| (row, row)).collect()
    };
    for (index, row) in state_rows {
        let Some(Ok(slot)) = columns.slots.get(row).copied().map(u32::try_from) else {
            continue;
        };
        live[index] = writable(slot, crate::batch::cache::LIVE, "live block")?;

        if verify {
            let offset = |at: usize| {
                rows.query_offsets
                    .get(at)
                    .map_or(0, |at| (*at).max(0) as usize)
            };
            let stride_q = bucket_tokens / bucket_rows.max(1);
            let slot_base = index * stride_q;
            let (first, last) = (offset(row), offset(row + 1).min(rows.tokens()));
            let count = last.saturating_sub(first).min(stride_q);
            for ahead in 0..count {
                token_blocks[slot_base + ahead] = if ahead + 1 == count {
                    // Alias the final verification token's checkpoint onto `live[index]`:
                    // recurrent kernels (`gdn_cuda`, `causal_conv1d_cuda`) write directly to
                    // `live` once and skip the redundant trailing write, and when all drafts
                    // stand (`agreed == drafts`), `copy_rows_batch` sees `dst == src` and skips
                    // copying this row altogether.
                    live[index]
                } else {
                    let position = crate::batch::cache::LIVE + 1 + ahead as u32;
                    writable(slot, position, "verification's block")?
                };
            }
        }
    }

    let state_frames: Vec<u32> = live
        .iter()
        .flat_map(|&first| frames_of(first, frames))
        .collect();
    layout.put(block, Column::StateBlocks, &live)?;
    layout.put(block, Column::StateFrames, &state_frames)?;
    if verify {
        let token_frames: Vec<u32> = token_blocks
            .iter()
            .flat_map(|&first| frames_of(first, frames))
            .collect();
        layout.put(block, Column::TokenBlocks, &token_blocks)?;
        layout.put(block, Column::TokenFrames, &token_frames)?;
    }
    Ok(())
}

/// Writes into `block` the state columns of a paired forward of the verification `columns`
/// (`crate::runner::step`, paired forwards), over those [`fill_state`] wrote: the frames of
/// each state row's live block and of the block the paired forward advances in its place, the
/// block of its last token's state ([`Column::LiveFrames`], [`Column::AdvancedFrames`]). A paired forward reads
/// the state the step finds, which each side copies from the live block into that block before
/// it computes, so neither side writes the live block; it keeps no checkpoint and copies no
/// state into the live block after its acceptance. The served step writes every block named
/// here again after it.
///
/// # Errors
///
/// As [`fill_state`].
pub(crate) fn paired_state(
    layout: &Layout,
    tables: &BlockTables,
    (class, frames): (u8, usize),
    columns: &Columns,
    bucket: &Bucket,
    block: &mut [u8],
) -> Result<()> {
    let rows = &columns.rows;
    let bucket_rows = bucket.rows as usize;
    let bucket_tokens = bucket.tokens as usize;
    let writable = |slot: u32, position: u32, what: &str| -> Result<u32> {
        match block_of(tables, slot, class, position) {
            Some((first, true)) => Ok(first),
            _ => Err(Error::Invalid(format!(
                "request slot {slot} holds no writable {what} at position {position} of its \
                 state table"
            ))),
        }
    };

    let mut live = vec![NO_SLOT; bucket_rows];
    let mut advanced = vec![NO_SLOT; bucket_rows];
    for (index, call) in rows.calls.iter().enumerate() {
        let row = call.rows.start as usize;
        let Some(Ok(slot)) = columns.slots.get(row).copied().map(u32::try_from) else {
            continue;
        };
        let offset = |at: usize| {
            rows.query_offsets
                .get(at)
                .map_or(0, |at| (*at).max(0) as usize)
        };
        let (first, last) = (offset(row), offset(row + 1).min(bucket_tokens));
        if last <= first {
            continue;
        }

        live[index] = writable(slot, crate::batch::cache::LIVE, "live block")?;
        let ahead = (last - 1 - first) as u32;
        advanced[index] = writable(
            slot,
            crate::batch::cache::LIVE + 1 + ahead,
            "verification's block",
        )?;
    }

    let flat = |blocks: &[u32]| -> Vec<u32> {
        blocks
            .iter()
            .flat_map(|&first| frames_of(first, frames))
            .collect()
    };
    layout.put(block, Column::StateBlocks, &advanced)?;
    layout.put(
        block,
        Column::StateFrames,
        &vec![NO_SLOT; bucket_rows * frames],
    )?;
    // A paired forward advances `advanced` in place of `live` and compares outputs only, so it
    // keeps no state after each token, as a scratch forward keeps none (`scratch_state`).
    layout.put(block, Column::TokenBlocks, &vec![NO_SLOT; bucket_tokens])?;
    layout.put(
        block,
        Column::TokenFrames,
        &vec![NO_SLOT; bucket_tokens * frames],
    )?;
    layout.put(block, Column::LiveFrames, &flat(&live))?;
    layout.put(block, Column::AdvancedFrames, &flat(&advanced))
}

/// Writes into `block` the state columns of a paired forward of the decode or prompt `columns`
/// (`crate::runner::step`, paired forwards), over those [`fill_state`] wrote: each state
/// row advances its state in `blocks`' entry for it, a block of the scratch page set
/// ([`Column::StateBlocks`]), which the forward copies the row's live block of the cache into
/// first ([`Column::LiveFrames`] of the cache's views, [`Column::AdvancedFrames`] of the set's).
/// It keeps no checkpoint, so no block a serving request reads is written.
///
/// A row that names no request slot (an engine-formed row, `synthetic`) owns no live block: it
/// advances its scratch block in place from the state the forwards before it left there, which
/// a row that begins its context reads none of, and nothing is copied into it.
///
/// # Errors
///
/// A row whose request slot holds no live block in its table of the state group, class `class`
/// of `tables`, or a bucket of more state rows than `blocks` names.
pub(crate) fn scratch_state(
    layout: &Layout,
    tables: &BlockTables,
    (class, frames): (u8, usize),
    columns: &Columns,
    (bucket, blocks): (&Bucket, &[u32]),
    block: &mut [u8],
) -> Result<()> {
    let bucket_rows = bucket.rows as usize;
    if bucket_rows > blocks.len() {
        return Err(Error::Invalid(format!(
            "a paired forward of {bucket_rows} state rows over a scratch set of {} state blocks",
            blocks.len()
        )));
    }

    // `state` is the block each row's kernels advance; `live` and `advanced` are the copy that
    // brings a serving row's live state into it before the forward.
    let mut state = vec![NO_SLOT; bucket_rows];
    let mut live = vec![NO_SLOT; bucket_rows];
    let mut advanced = vec![NO_SLOT; bucket_rows];
    for row in 0..columns.rows.rows().min(bucket_rows) {
        state[row] = blocks[row];
        let Some(Ok(slot)) = columns.slots.get(row).copied().map(u32::try_from) else {
            continue;
        };
        let Some((first, _)) = block_of(tables, slot, class, crate::batch::cache::LIVE) else {
            return Err(Error::Invalid(format!(
                "request slot {slot} holds no live block in its state table"
            )));
        };
        live[row] = first;
        advanced[row] = blocks[row];
    }

    let flat = |blocks: &[u32]| -> Vec<u32> {
        blocks
            .iter()
            .flat_map(|&first| frames_of(first, frames))
            .collect()
    };
    layout.put(block, Column::StateBlocks, &state)?;
    layout.put(
        block,
        Column::StateFrames,
        &vec![NO_SLOT; bucket_rows * frames],
    )?;
    layout.put(block, Column::LiveFrames, &flat(&live))?;
    layout.put(block, Column::AdvancedFrames, &flat(&advanced))
}

/// Writes into `block` the state columns of an idle step of `bucket` (a capture's, a
/// rehearsal's or a warm-up's forward): every state row and every token names no block
/// ([`NO_SLOT`]), so the recurrent kernels read and write no request's state, and the step
/// changes none.
///
/// # Errors
///
/// When the layout holds no state columns for the bucket.
pub(crate) fn idle_state(
    layout: &Layout,
    frames: usize,
    verify: bool,
    bucket: &Bucket,
    block: &mut [u8],
) -> Result<()> {
    let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
    layout.put(block, Column::StateBlocks, &vec![NO_SLOT; rows])?;
    layout.put(block, Column::StateFrames, &vec![NO_SLOT; rows * frames])?;
    if verify {
        layout.put(block, Column::TokenBlocks, &vec![NO_SLOT; tokens])?;
        layout.put(block, Column::TokenFrames, &vec![NO_SLOT; tokens * frames])?;
    }
    Ok(())
}

/// The columns of an idle step of `bucket`: a batch of the bucket's size whose rows address no
/// slot, page, token or request, at the page size `page_size` and under the key bound
/// `max_kv_len` every step of the runner states.
///
/// Every token writes no cache slot and every row is an empty sequence over no request slot,
/// which samples a token nothing reads and commits nothing. The query spans are the ones a
/// full batch of the bucket has: a decode row holds its own token, and a prefill's first row
/// holds the bucket's whole run. A forward over these makes the launches of a serving step of
/// the bucket and changes no request's state.
pub(crate) fn idle(bucket: &Bucket, page_size: u32, max_kv_len: u32) -> Columns {
    let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
    let decode = bucket.is_decode();

    // One call per row for a decode, whose row is one request's one token; one call over the
    // run for a prefill. Slot zero is no request slot: the calls name none.
    let calls: Vec<Row> = if decode {
        (0..bucket.rows)
            .map(|row| Row {
                slot: 0,
                function: bucket.function.clone(),
                cache_group: 0,
                rows: row..row + 1,
            })
            .collect()
    } else {
        vec![Row {
            slot: 0,
            function: bucket.function.clone(),
            cache_group: 0,
            rows: 0..bucket.rows,
        }]
    };

    let query_offsets = if decode {
        (0..=bucket.rows as i32).collect()
    } else {
        let mut offsets = vec![bucket.tokens as i32; rows + 1];
        offsets[0] = 0;
        offsets
    };

    Columns {
        rows: Rows {
            positions: vec![0; tokens],
            cache_positions: vec![-1; tokens],
            seq_lens: vec![0; rows],
            query_offsets,
            logits_rows: vec![-1; rows],
            calls: calls.clone(),
        },
        input_ids: vec![0; tokens],
        slots: vec![-1; rows],
        parameters: vec![0.0; rows * PARAMETER_COLUMNS as usize],
        draws: vec![DrawAddress::default(); rows],
        commit: crate::batch::columns::inert_commit(calls.len()),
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
/// (`seq_lens`), or the position after the last token it writes when that lies further. A row
/// that reads and writes nothing takes no page. The end of the last range is the pages the
/// rows take together, which a set of fewer pages cannot hold.
///
/// # Errors
///
/// [`Error::Invariant`] for a page size of zero, or offsets, lengths and cache positions that
/// describe different rows or token counts; [`Error::Invalid`] for a negative length or offset,
/// or rows that take more pages than a page number holds.
pub(crate) fn scratch_spans(rows: &Rows, page_size: u32) -> Result<Vec<Range<u32>>> {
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
        let reach = count("sequence length", *keys)?.max(written);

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

/// The cache slots a paired forward writes for a batch whose rows take the scratch pages
/// `spans` ([`scratch_spans`]): the batch's own tokens, as `[tokens]` U32.
///
/// A slot is flat over one plane's pages, `page · page_size + offset`, so token `t` of row `r`
/// at cache position `p` writes `(spans[r].start + p / page_size) · page_size + p % page_size`:
/// a slot of the row's own scratch pages, and never one a serving request reads. A token the
/// batch does not write (a negative cache position) writes nothing here either and holds
/// [`NO_SLOT`].
///
/// `cache_positions` is the batch's `[tokens]` column and `query_offsets` its `[rows + 1]`
/// packed offsets.
///
/// # Errors
///
/// [`Error::Invariant`] for a page size of zero, spans of other rows than the offsets', columns
/// that describe different token counts, or a token whose position lies past its row's pages;
/// [`Error::Invalid`] for a slot past those a cache column addresses.
pub(crate) fn scratch_slot_mapping(
    cache_positions: &[i32],
    query_offsets: &[i32],
    spans: &[Range<u32>],
    page_size: u32,
) -> Result<Vec<u32>> {
    let tokens = cache_positions.len();
    let closes = query_offsets
        .last()
        .is_some_and(|end| usize::try_from(*end).is_ok_and(|end| end == tokens));
    if page_size == 0 || query_offsets.len() != spans.len() + 1 || !closes {
        return Err(Error::Invariant(
            "a paired forward's scratch pages, offsets and cache positions describe different \
             rows or token counts"
                .into(),
        ));
    }

    let mut mapping = vec![NO_SLOT; tokens];
    for (row, (span, offsets)) in spans.iter().zip(query_offsets.windows(2)).enumerate() {
        let (start, end) = (offsets[0], offsets[1]);
        if start < 0 || end < start {
            return Err(Error::Invariant(format!(
                "row {row}'s packed query offsets are {start}..{end}"
            )));
        }

        for token in start as usize..end as usize {
            let Ok(position) = u32::try_from(cache_positions[token]) else {
                continue;
            };
            let (page, offset) = (position / page_size, position % page_size);
            if page >= span.len() as u32 {
                return Err(Error::Invariant(format!(
                    "row {row} writes position {position}, which needs page {page} of the {} \
                     scratch pages it takes",
                    span.len()
                )));
            }

            let slot = u64::from(span.start + page) * u64::from(page_size) + u64::from(offset);
            mapping[token] = u32::try_from(slot)
                .ok()
                .filter(|slot| *slot != NO_SLOT)
                .ok_or_else(|| {
                    Error::Invalid(format!(
                        "a scratch slot of {slot} is outside the slots a cache column addresses"
                    ))
                })?;
        }
    }
    Ok(mapping)
}

/// The scratch slot column of a paired forward over a bucket of `tokens` tokens: the batch's
/// scratch slots ([`scratch_slot_mapping`]), then [`NO_SLOT`] for every token the batch does
/// not hold.
///
/// A forward addresses the whole column, so every token of the bucket states a value: a token
/// past the batch's own names no page, where a value an earlier batch left would send the
/// paired forward's writes into a page a serving request reads.
///
/// # Errors
///
/// As [`scratch_slot_mapping`], or [`Error::Invariant`] for a batch of more tokens than the
/// bucket.
pub(crate) fn scratch_column(
    cache_positions: &[i32],
    query_offsets: &[i32],
    tokens: usize,
    spans: &[Range<u32>],
    page_size: u32,
) -> Result<Vec<u32>> {
    if cache_positions.len() > tokens {
        return Err(Error::Invariant(format!(
            "a batch of {} tokens in a bucket of {tokens}",
            cache_positions.len()
        )));
    }

    let mut mapping = if cache_positions.is_empty() {
        Vec::new()
    } else {
        scratch_slot_mapping(cache_positions, query_offsets, spans, page_size)?
    };
    mapping.resize(tokens, NO_SLOT);
    Ok(mapping)
}

/// The sampling parameters of a row that states none: a greedy row.
const NO_PARAMETERS: [f32; PARAMETER_COLUMNS as usize] = [0.0; PARAMETER_COLUMNS as usize];

/// The rate [`Column::AcceptRates`] holds at every offset under the standard method: a negative
/// first rate selects token-equality acceptance (`evoserve::ops::Accept`).
const STANDARD_RATE: f32 = -1.0;

/// Whether `columns` verify: the batch's `shape` is a progress step (verification or decode,
/// which a speculating runner serves as a verification of no draft).
///
/// # Errors
///
/// [`Error::Invalid`] for a verification that is not one row, that samples nothing, or that holds
/// more than `drafts` drafts.
pub(crate) fn verifies(
    columns: &Columns,
    shape: &crate::batch::Shape,
    drafts: u32,
) -> Result<bool> {
    if !shape.mode.progress {
        return Ok(false);
    }
    let rows = &columns.rows;
    if rows.calls.is_empty() {
        return Ok(false);
    }

    for (index, call) in rows.calls.iter().enumerate() {
        let row = call.rows.start as usize;
        let span = rows.query_offsets.get(row..row + 2);
        let tokens = span.map_or(0, |span| (span[1] - span[0]).max(0) as u32);

        let sampled = rows.logits_rows.get(row).is_some_and(|logits| *logits >= 0);
        if call.rows.len() != 1 || row != index || tokens == 0 || !sampled {
            return Err(Error::Invalid(format!(
                "a verification of slot {} holds {} rows of {tokens} tokens: one row carries a \
                 committed token and its drafts, and samples each",
                call.slot,
                call.rows.len()
            )));
        }
        if tokens - 1 > drafts {
            return Err(Error::Invalid(format!(
                "a verification of slot {} carries {} drafts, and the deployment verifies \
                 {drafts}",
                call.slot,
                tokens - 1
            )));
        }
    }
    Ok(true)
}

/// The columns of a verification batch with one uniform `(drafts + 1)`-token slice per call.
pub(crate) fn token_rows(columns: &Columns, drafts: usize) -> Columns {
    let rows = &columns.rows;
    let width = drafts + 1;
    let param_width = PARAMETER_COLUMNS as usize;
    let total_tokens = rows.calls.len() * width;

    let mut expanded = Columns {
        rows: Rows {
            positions: Vec::with_capacity(total_tokens),
            cache_positions: Vec::with_capacity(total_tokens),
            query_offsets: (0..=total_tokens as i32).collect(),
            logits_rows: (0..total_tokens as i32).collect(),
            ..Rows::default()
        },
        input_ids: Vec::with_capacity(total_tokens),
        commit: columns.commit.clone(),
        checkpoints: columns.checkpoints.clone(),
        state_flags: columns.state_flags.clone(),
        state_interval: columns.state_interval,
        page_size: columns.page_size,
        max_kv_len: columns.max_kv_len,
        ..Columns::default()
    };

    let mut biased = Vec::with_capacity(total_tokens);
    let mut banned = Vec::with_capacity(total_tokens);

    for (index, call) in rows.calls.iter().enumerate() {
        let row = call.rows.start as usize;
        let span = |at: usize| rows.query_offsets.get(at).copied().unwrap_or(0).max(0);
        let (first, last) = (span(row), span(row + 1));
        let real_len = ((last - first).max(0) as usize).min(width);

        let end = rows.seq_lens.get(row).copied().unwrap_or(0);
        let start = rows.positions.get(first as usize).copied().unwrap_or(0);
        let key = columns.draws.get(row).map_or(0, |draw| draw.key);

        for ahead in 0..real_len {
            let token = first as usize + ahead;
            expanded
                .rows
                .positions
                .push(rows.positions.get(token).copied().unwrap_or(0));
            expanded
                .rows
                .cache_positions
                .push(rows.cache_positions.get(token).copied().unwrap_or(-1));
            expanded
                .input_ids
                .push(columns.input_ids.get(token).copied().unwrap_or(0));
            expanded
                .rows
                .seq_lens
                .push((end + 1 - (real_len - ahead) as i32).max(0));
            expanded
                .slots
                .push(columns.slots.get(row).copied().unwrap_or(-1));
            expanded.parameters.extend(
                columns
                    .parameters
                    .get(row * param_width..(row + 1) * param_width)
                    .unwrap_or(&NO_PARAMETERS),
            );
            expanded.draws.push(DrawAddress {
                key,
                position: (start.max(0) + ahead as i32 + 1) as u64,
            });

            biased.push(columns.biased.get(row).copied().unwrap_or(false));
            banned.push(columns.banned.get(row).cloned().unwrap_or_default());
        }

        for _ in real_len..width {
            expanded.rows.positions.push(0);
            expanded.rows.cache_positions.push(-1);
            expanded.input_ids.push(0);
            expanded.rows.seq_lens.push(0);
            expanded.slots.push(-1);
            expanded.parameters.extend(&NO_PARAMETERS);
            expanded.draws.push(DrawAddress::default());
            biased.push(false);
            banned.push(Vec::new());
        }

        let slot_base = (index * width) as u32;
        expanded.rows.calls.push(Row {
            rows: slot_base..slot_base + real_len as u32,
            ..call.clone()
        });
    }

    if biased.iter().any(|flag| *flag) {
        expanded.biased = biased;
    }
    if banned.iter().any(|tokens| !tokens.is_empty()) {
        expanded.banned = banned;
    }
    expanded
}

/// The columns of an idle verification of `bucket`: every row a committed token and `drafts`
/// drafts that address no slot, page or request.
pub(crate) fn idle_verification(
    bucket: &Bucket,
    drafts: u32,
    page_size: u32,
    max_kv_len: u32,
) -> Columns {
    let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
    let width = drafts + 1;

    let calls: Vec<Row> = (0..bucket.rows)
        .map(|row| Row {
            slot: 0,
            function: bucket.function.clone(),
            cache_group: 0,
            rows: row..row + 1,
        })
        .collect();

    Columns {
        rows: Rows {
            positions: vec![0; tokens],
            cache_positions: vec![-1; tokens],
            seq_lens: vec![0; rows],
            query_offsets: (0..=bucket.rows).map(|row| (row * width) as i32).collect(),
            logits_rows: vec![-1; rows],
            calls: calls.clone(),
        },
        input_ids: vec![0; tokens],
        slots: vec![-1; rows],
        parameters: vec![0.0; rows * PARAMETER_COLUMNS as usize],
        draws: vec![DrawAddress::default(); rows],
        commit: columns::inert_commit(calls.len()),
        page_size,
        max_kv_len,
        ..Columns::default()
    }
}

/// Writes the acceptance rule of the verification batch `columns` into [`Column::AcceptRates`].
fn write_acceptance(layout: &Layout, columns: &Columns, block: &mut [u8]) -> Result<()> {
    let stated = &columns.synthetic_conditional_rates;
    let rates = layout.slice_mut::<f32>(block, Column::AcceptRates, layout.drafts())?;
    if stated.is_empty() {
        rates.fill(STANDARD_RATE);
        return Ok(());
    }
    if let Some(rate) = stated.iter().find(|rate| !(0.0..=1.0).contains(*rate)) {
        return Err(Error::Invalid(format!(
            "a synthetic acceptance rate {rate} outside [0, 1]: {stated:?}"
        )));
    }
    for (offset, rate) in rates.iter_mut().enumerate() {
        *rate = stated.get(offset).copied().unwrap_or(0.0);
    }

    Ok(())
}

/// Writes into `block` the columns of the verification batch `columns` padded to `bucket`.
#[expect(
    clippy::too_many_arguments,
    reason = "the runner's shape, the batch in both forms, its bucket, its cache slots and the \
              block"
)]
pub(crate) fn fill_verification(
    layout: &Layout,
    slots: u32,
    vocabulary: u32,
    columns: &Columns,
    expanded: &Columns,
    bucket: &Bucket,
    (mapping, scratch): (&[u32], Option<&[Range<u32>]>),
    block: &mut [u8],
) -> Result<Vec<u32>> {
    let drafts = layout.drafts();
    let stride_q = drafts + 1;
    let (bucket_rows, bucket_tokens) = (bucket.rows as usize, bucket.tokens as usize);
    if drafts == 0 || bucket_tokens != bucket_rows * stride_q {
        return Err(Error::Invariant(format!(
            "bucket {bucket} is no verification of {drafts} drafts a row"
        )));
    }

    let rows = &columns.rows;
    let calls = rows.calls.len();
    let tokens = rows.tokens();
    if calls > bucket_rows {
        return Err(Error::Invalid(format!(
            "{calls} verifications do not fit bucket {bucket}"
        )));
    }
    let span = |call: &Row| {
        let row = call.rows.start as usize;
        let offset = |index: usize| rows.query_offsets.get(index).map_or(0, |at| *at as usize);

        (offset(row), offset(row + 1).min(tokens))
    };

    let already_aligned = mapping.is_empty()
        || rows.calls.iter().enumerate().all(|(index, call)| {
            let (first, last) = span(call);
            first == index * stride_q && last == (index + 1) * stride_q
        });
    let aligned_buf;
    let aligned_mapping: &[u32] = if already_aligned {
        mapping
    } else {
        let mut buf = vec![NO_SLOT; calls * stride_q];
        for (index, call) in rows.calls.iter().enumerate() {
            let (first, last) = span(call);
            let real_len = (last - first).min(stride_q);
            for ahead in 0..real_len {
                if let Some(&slot) = mapping.get(first + ahead) {
                    buf[index * stride_q + ahead] = slot;
                }
            }
        }
        aligned_buf = buf;
        &aligned_buf
    };

    // Pass `progress: true` so `fill` accepts `-1` placeholders in `expanded.input_ids` for
    // overlapped `queue_depth > 1` verification batches whose tokens live in device slot state
    // (populated below into `Column::Progress` and `Column::StagedIds = NOT_STAGED`).
    let rows_of_tokens = Bucket::step(
        bucket.function.clone(),
        crate::batch::StepMode {
            progress: true,
            verifies: false,
            ..bucket.mode
        },
        bucket.tokens,
        bucket.tokens,
    );
    let masks = fill(
        layout,
        slots,
        vocabulary,
        expanded,
        &rows_of_tokens,
        aligned_mapping,
        None,
        block,
    )?;

    layout
        .slice_mut::<u32>(block, Column::TableRows, bucket_rows)?
        .fill(slots);
    layout
        .slice_mut::<u32>(block, Column::SeqLens, bucket_rows)?
        .fill(0);
    layout
        .slice_mut::<u32>(block, Column::Queries, bucket_rows)?
        .fill(0);
    // A verification's next token is the one it commits: no row states one.
    layout
        .slice_mut::<u32>(block, Column::NextIds, bucket_rows)?
        .fill(NO_SLOT);
    {
        let query_offsets =
            layout.slice_mut::<u32>(block, Column::QueryOffsets, bucket_rows + 1)?;
        for (r, dst) in query_offsets.iter_mut().enumerate() {
            *dst = (r * stride_q) as u32;
        }
    }

    let stride = layout.rows();
    let width = layout.history() as u32;
    let history = width * bucket_tokens as u32;

    layout
        .slice_mut::<u32>(block, Column::StateOffsets, bucket_rows + 1)?
        .fill((calls * stride_q) as u32);
    layout
        .slice_mut::<u32>(block, Column::StateLens, bucket_rows)?
        .fill(0);
    layout
        .slice_mut::<u32>(block, Column::StateSlots, bucket_rows)?
        .fill(NO_SLOT);
    layout
        .slice_mut::<u32>(block, Column::Firsts, bucket_rows)?
        .fill(0);
    layout.slice_mut::<u32>(block, Column::NoSlot, 1)?[0] = NO_SLOT;
    let no_extra = (bucket_rows * drafts) as u32;
    layout
        .slice_mut::<u32>(block, Column::Extras, bucket_tokens * drafts)?
        .fill(no_extra);
    layout
        .slice_mut::<u32>(block, Column::DraftCells, bucket_tokens)?
        .fill(no_extra);

    {
        let progress =
            layout.slice_mut::<u32>(block, Column::Progress, bucket_rows * PROGRESS_FIELDS)?;
        for (index, row) in progress.chunks_exact_mut(PROGRESS_FIELDS).enumerate() {
            let first = (index * stride_q) as u32;
            row.copy_from_slice(&progress_row(
                slots,
                (first, 0, stride_q as u32),
                None,
                (0, 0),
            ));
        }
    }
    layout
        .slice_mut::<u32>(block, Column::Seeds, bucket_rows * 2)?
        .fill(0);
    layout
        .slice_mut::<u32>(block, Column::StagedIds, bucket_tokens)?
        .fill(NOT_STAGED);
    write_acceptance(layout, columns, block)?;
    if width > 0 {
        let contexts = layout.slice_mut::<u32>(block, Column::TokenContext, history as usize)?;
        for (i, dst) in contexts.iter_mut().enumerate() {
            *dst = i as u32;
        }
    }

    {
        if columns.commit.len() != COMMIT_FIELDS * calls || calls > stride {
            return Err(Error::Invariant(format!(
                "a commit table of {} values for {COMMIT_FIELDS} fields of {calls} rows in a \
                 table of {stride}",
                columns.commit.len()
            )));
        }
        let table = layout.slice_mut::<i32>(block, Column::Commit, COMMIT_FIELDS * stride)?;
        table.fill(0);
        table[column::SLOT * stride + calls..(column::SLOT + 1) * stride].fill(-1);
        table[column::TASK * stride + calls..(column::TASK + 1) * stride].fill(-1);
        for field in 0..COMMIT_FIELDS {
            let dst_row = &mut table[field * stride..field * stride + calls];
            let src_row = &columns.commit[field * calls..(field + 1) * calls];
            for (dst, &value) in dst_row.iter_mut().zip(src_row) {
                *dst = i32::try_from(value).map_err(|_| {
                    Error::Invalid(format!("a commit table value {value} does not fit i32"))
                })?;
            }
        }
    }

    let table_rows_off = layout.offset(Column::TableRows) as usize;
    let queries_off = layout.offset(Column::Queries) as usize;
    let state_offsets_off = layout.offset(Column::StateOffsets) as usize;
    let state_slots_off = layout.offset(Column::StateSlots) as usize;
    let firsts_off = layout.offset(Column::Firsts) as usize;
    let extras_off = layout.offset(Column::Extras) as usize;
    let cells_off = layout.offset(Column::DraftCells) as usize;
    let progress_off = layout.offset(Column::Progress) as usize;
    let seeds_off = layout.offset(Column::Seeds) as usize;
    let staged_off = layout.offset(Column::StagedIds) as usize;
    let contexts_off = layout.offset(Column::TokenContext) as usize;
    let commit_off = layout.offset(Column::Commit) as usize;

    let write_u32 = |block: &mut [u8], base: usize, idx: usize, val: u32| {
        let off = base + idx * 4;
        block[off..off + 4].copy_from_slice(&val.to_ne_bytes());
    };
    let read_i32 = |block: &[u8], base: usize, idx: usize| -> i32 {
        let off = base + idx * 4;
        i32::from_ne_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]])
    };
    let write_i32 = |block: &mut [u8], base: usize, idx: usize, val: i32| {
        let off = base + idx * 4;
        block[off..off + 4].copy_from_slice(&val.to_ne_bytes());
    };

    for (index, call) in rows.calls.iter().enumerate() {
        let row = call.rows.start as usize;
        let (first, last) = span(call);
        let real_len = (last - first).min(stride_q);
        let slot_base = index * stride_q;

        write_u32(block, state_offsets_off, index, slot_base as u32);
        write_u32(block, firsts_off, index, slot_base as u32);

        let own = match columns.slots.get(row).copied().map(u32::try_from) {
            Some(Ok(slot)) => Some(slot_row(slot, slots)?),
            _ => None,
        };

        // Respect the scheduler's `real_len` (which may be < `stride_q`, e.g. near `max_tokens`
        // under overlapped `queue_depth > 1`) so `prepare_inputs`, `accept`, `slot_commit`, and
        // `verification_output_from_slices` agree on the exact verifiable token count.
        let computed = real_len;
        write_u32(block, queries_off, index, computed as u32);
        let table_row = match scratch {
            Some(spans) => spans.get(index).map_or(0, |span| span.start),
            None => own.unwrap_or(slots),
        };
        write_u32(block, table_rows_off, index, table_row);
        write_u32(block, state_slots_off, index, own.unwrap_or(NO_SLOT));

        let staged = match scratch {
            Some(_) => {
                let ids = columns
                    .input_ids
                    .get(first..first + real_len)
                    .unwrap_or_default();
                for (ahead, id) in ids.iter().enumerate() {
                    write_u32(block, staged_off, slot_base + ahead, (*id).max(0) as u32);
                }
                let draw = expanded
                    .draws
                    .get(first)
                    .map_or(0, |address| address.position);
                let start = rows.cache_positions.get(first).copied().unwrap_or(0);
                Some((draw as u32, start.max(0) as u32))
            }
            None => None,
        };
        let state_flags = match scratch {
            Some(_) => 0,
            None => columns.state_flags.get(row).copied().unwrap_or(0),
        };
        let state_interval = match scratch {
            Some(_) => 0,
            None => columns.state_interval,
        };
        let progress = progress_row(
            own.unwrap_or(slots),
            (slot_base as u32, computed as u32, stride_q as u32),
            staged,
            (u32::from(state_flags), state_interval),
        );
        for (field, value) in progress.into_iter().enumerate() {
            write_u32(block, progress_off, index * PROGRESS_FIELDS + field, value);
        }
        if let Some(address) = columns.draws.get(row) {
            write_u32(block, seeds_off, 2 * index, address.key as u32);
            write_u32(block, seeds_off, 2 * index + 1, (address.key >> 32) as u32);
        }
        let drafted_len = real_len.saturating_sub(1);

        for ahead in 0..real_len {
            let token = slot_base + ahead;
            if ahead + 1 < real_len {
                write_u32(block, cells_off, token, (index * drafts + ahead) as u32);
            }
            for k in 0..ahead.min(drafts) {
                write_u32(
                    block,
                    extras_off,
                    token * drafts + k,
                    (index * drafts + k) as u32,
                );
            }

            if width > 0 {
                let (at, ahead_u32) = (token as u32, ahead as u32);
                for entry in 0..width {
                    let back = width - entry;
                    let val = match ahead_u32.checked_sub(back) {
                        Some(_) => history + at - back,
                        None => width * at + width - (back - ahead_u32),
                    };
                    write_u32(block, contexts_off, (width * at + entry) as usize, val);
                }
            }
        }

        let commits = read_i32(block, commit_off, column::TASK * stride + index) >= 0;
        let slot_idx = column::SLOT * stride + index;
        let slot_val = read_i32(block, commit_off, slot_idx);
        let mapped_slot = if let Ok(stated) = u32::try_from(slot_val) {
            let mapped = slot_row(stated, slots)? as i32;
            write_i32(block, commit_off, slot_idx, mapped);
            mapped
        } else {
            slot_val
        };
        if !commits {
            continue;
        }
        write_i32(
            block,
            commit_off,
            column::TASK * stride + index,
            index as i32,
        );

        let counts = read_i32(block, commit_off, column::PENALTIES * stride + index);
        for ahead in 0..drafted_len {
            let task = bucket_rows + index * drafts + ahead;
            write_i32(block, commit_off, column::SLOT * stride + task, mapped_slot);
            write_i32(
                block,
                commit_off,
                column::MODE * stride + task,
                mode::COUNT as i32,
            );
            write_i32(block, commit_off, column::TASK * stride + task, task as i32);
            write_i32(block, commit_off, column::PENALTIES * stride + task, counts);
        }
    }

    Ok(masks)
}

/// The `w` token ids each verification's slot continues from, `[rows, w]` U32: the `w − 1` ids
/// before `last`'s token and that token's own.
pub(crate) fn continued(before: &Tensor, ids: &Tensor, last: &Tensor) -> Result<Tensor> {
    let width = before.dim(1)?;
    let own = ids.index_select(last, 0)?.unsqueeze(1)?;
    if width == 1 {
        return Ok(own);
    }

    let earlier = before
        .index_select(last, 0)?
        .narrow(1, 1, width - 1)?
        .contiguous()?;
    Ok(Tensor::cat(&[earlier, own], 1)?)
}

/// The frames of `view`, a field's view of the pool, that one state of `field` spans.
pub(crate) fn field_frames(view: &Tensor, field: &crate::memory::context::StateField) -> usize {
    let elements: usize = field.dims.iter().product();
    let stride = view.dims().get(1).copied().unwrap_or(1).max(1);

    elements.div_ceil(stride)
}

/// Copies rows of many fields between blocks in one call of `copy_rows_batch`.
pub(crate) fn copy_rows(
    views: &[&Tensor],
    sources: &[&Tensor],
    into: &Tensor,
    from: &Tensor,
) -> Result<()> {
    let operands = |tensors: &[&Tensor]| -> Result<Vec<ops::Operand>> {
        tensors
            .iter()
            .map(|tensor| Ok(ops::operand(tensor)?))
            .collect()
    };
    ops::call::<ops::rows::CopyRowsBatch>(ops::rows::BatchArgs {
        views: operands(views)?,
        sources: operands(sources)?,
        dst_indices: ops::operand(into)?,
        src_indices: ops::operand(from)?,
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;
    use storage::runtime::GroupId;

    /// The frames each state field spans in these tests.
    const FRAMES: usize = 2;

    /// The columns of `rows` decode rows of one token each, none on a request slot.
    fn on_no_slot(rows: usize) -> Columns {
        Columns {
            rows: Rows {
                calls: (0..rows as u32)
                    .map(|row| Row {
                        slot: 9 + row,
                        function: Cow::Borrowed("decode"),
                        cache_group: 0,
                        rows: row..row + 1,
                    })
                    .collect(),
                positions: vec![4; rows],
                cache_positions: vec![4; rows],
                seq_lens: vec![5; rows],
                query_offsets: (0..=rows as i32).collect(),
                logits_rows: (0..rows as i32).collect(),
            },
            slots: vec![-1; rows],
            ..Columns::default()
        }
    }

    fn read(layout: &Layout, block: &mut [u8], column: Column, count: usize) -> Vec<u32> {
        layout
            .slice_mut::<u32>(block, column, count)
            .unwrap()
            .to_vec()
    }

    /// A row of a paired forward that names no request slot owns no live block: it advances its
    /// own block of the scratch set in place, nothing is copied into it, and no checkpoint is
    /// kept, so its state columns name no block outside the set.
    #[test]
    fn a_row_on_no_request_slot_advances_its_scratch_block_and_copies_nothing() {
        let bucket = Bucket::decode(2, true);
        let layout = Layout::of([&bucket], 0, (0, FRAMES as u32)).unwrap();
        let mut block = vec![0xff; layout.bytes() as usize];
        let tables = BlockTables::new(GroupId(0), &[0], &[(0, 64)]);
        let columns = on_no_slot(2);

        scratch_state(
            &layout,
            &tables,
            (1, FRAMES),
            &columns,
            (&bucket, &[40, 46]),
            &mut block,
        )
        .unwrap();

        assert_eq!(read(&layout, &mut block, Column::StateBlocks, 2), [40, 46]);
        for column in [
            Column::LiveFrames,
            Column::AdvancedFrames,
            Column::StateFrames,
        ] {
            assert_eq!(
                read(&layout, &mut block, column, 2 * FRAMES),
                [NO_SLOT; 2 * FRAMES],
                "{column:?}"
            );
        }
    }

    /// `Column::Progress` partitions all `0..bucket.tokens` across its rows' `[first, first +
    /// extent)` intervals even when a batch holds fewer rows or fewer tokens than its bucket, so
    /// `prepare_inputs` initializes every padding token past the live tokens.
    #[test]
    fn progress_rows_partition_every_token_of_a_partial_bucket() {
        let cases = [
            // Partial prefill: 1 row / 1 token in an 8 rows / 64 tokens bucket.
            (
                Bucket::prefill(8, 64, crate::batch::StepMode::PREFILL_WRITE),
                1usize,
                1usize,
            ),
            // Full rows, partial tokens prefill: 8 rows / 8 tokens in an 8 rows / 64 tokens bucket.
            (
                Bucket::prefill(8, 64, crate::batch::StepMode::PREFILL_WRITE),
                8usize,
                8usize,
            ),
            // Partial decode: 1 row / 1 token in an 8 rows / 8 tokens bucket.
            (Bucket::decode(8, true), 1usize, 1usize),
        ];
        for (bucket, sequences, tokens) in cases {
            let layout = Layout::of([&bucket], 0, (0, 0)).unwrap();
            let mut block = vec![0xff; layout.bytes() as usize];
            let columns = Columns {
                rows: Rows {
                    calls: (0..sequences as u32)
                        .map(|row| Row {
                            slot: row + 1,
                            function: Cow::Borrowed(if bucket.is_decode() {
                                "decode"
                            } else {
                                "prefill"
                            }),
                            cache_group: 0,
                            rows: row..row + 1,
                        })
                        .collect(),
                    positions: vec![0; tokens],
                    cache_positions: vec![0; tokens],
                    seq_lens: vec![1; sequences],
                    query_offsets: (0..=sequences as i32).collect(),
                    logits_rows: (0..sequences as i32).collect(),
                },
                input_ids: vec![42; tokens],
                slots: (1..=sequences as i32).collect(),
                parameters: vec![0.0; sequences * PARAMETER_COLUMNS as usize],
                draws: vec![DrawAddress::default(); sequences],
                commit: crate::batch::columns::inert_commit(sequences),
                ..Columns::default()
            };

            fill(
                &layout,
                16,
                128,
                &columns,
                &bucket,
                &vec![NO_SLOT; tokens],
                None,
                &mut block,
            )
            .unwrap();

            let progress = read(
                &layout,
                &mut block,
                Column::Progress,
                bucket.rows as usize * PROGRESS_FIELDS,
            );
            let mut covered = vec![false; bucket.tokens as usize];
            let mut real_tokens = 0_u32;
            for row in progress.chunks_exact(PROGRESS_FIELDS) {
                let (first, count, extent) = (row[1], row[2], row[3]);
                assert!(count <= extent, "bucket {bucket}: count {count} > extent {extent}");
                real_tokens += count;
                for idx in first..first + extent {
                    assert!(
                        !covered[idx as usize],
                        "bucket {bucket}: token {idx} covered twice"
                    );
                    covered[idx as usize] = true;
                }
            }
            assert_eq!(real_tokens, tokens as u32, "bucket {bucket}");
            assert!(
                covered.iter().all(|&c| c),
                "bucket {bucket}: uncovered tokens in progress"
            );
        }
    }

    /// Each row's input after its tokens reaches the device as its request stated it, and a row
    /// that states none, a row past the batch's and every row of a batch that states none read
    /// [`NO_SLOT`].
    #[test]
    fn the_next_input_of_each_row_is_stated_where_its_request_holds_it() {
        let bucket = Bucket::prefill(4, 64, crate::batch::StepMode::PREFILL_WRITE);
        let layout = Layout::of([&bucket], 0, (0, 0)).unwrap();
        let prefill = |next_ids: Vec<i32>| Columns {
            rows: Rows {
                calls: (0..2)
                    .map(|row| Row {
                        slot: row + 1,
                        function: Cow::Borrowed("prefill"),
                        cache_group: 0,
                        rows: row..row + 1,
                    })
                    .collect(),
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
            commit: crate::batch::columns::inert_commit(2),
            next_ids,
            ..Columns::default()
        };

        for (next_ids, expected) in [
            (vec![7, -1], [7, NO_SLOT, NO_SLOT, NO_SLOT]),
            (Vec::new(), [NO_SLOT; 4]),
        ] {
            let mut block = vec![0xff; layout.bytes() as usize];
            fill(
                &layout,
                16,
                128,
                &prefill(next_ids),
                &bucket,
                &[NO_SLOT; 4],
                None,
                &mut block,
            )
            .unwrap();
            assert_eq!(read(&layout, &mut block, Column::NextIds, 4), expected);
        }
    }

    #[test]
    fn the_rates_column_states_the_method_and_the_drafts_it_holds() {
        const DRAFTS: u32 = 3;
        const ROWS: u32 = 128;

        let read_f32 = |layout: &Layout, block: &mut [u8], column: Column, count: usize| {
            layout
                .slice_mut::<f32>(block, column, count)
                .unwrap()
                .to_vec()
        };
        let fill_rates = |rates: &[f32]| -> Result<(Layout, Vec<u8>)> {
            let bucket = Bucket::verify(ROWS, DRAFTS, false);
            let mut columns = idle_verification(&bucket, DRAFTS, 16, 1 << 17);
            columns.synthetic_conditional_rates = rates.to_vec();
            let layout = Layout::of([&bucket], DRAFTS, (0, 0)).unwrap();
            let mut block = vec![0; layout.bytes() as usize];
            let expanded = token_rows(&columns, DRAFTS as usize);
            fill_verification(
                &layout,
                1,
                32,
                &columns,
                &expanded,
                &bucket,
                (&[], None),
                &mut block,
            )?;
            Ok((layout, block))
        };

        let (layout, mut block) = fill_rates(&[]).unwrap();
        assert_eq!(
            read_f32(&layout, &mut block, Column::AcceptRates, 3),
            [STANDARD_RATE; 3]
        );

        let (layout, mut block) = fill_rates(&[1.0, 0.5]).unwrap();
        assert_eq!(
            read_f32(&layout, &mut block, Column::AcceptRates, 3),
            [1.0, 0.5, 0.0]
        );

        assert!(fill_rates(&[1.0, 1.5, 0.0]).is_err());
    }

    /// Overlapped `queue_depth > 1` verification rows may carry `-1` device-held token ids and
    /// fewer than `drafts + 1` tokens (for example near `max_tokens`); `fill_verification` must
    /// accept `-1` placeholders and state `real_len` in both `Queries` and `Progress.count`.
    #[test]
    fn partial_overlapped_verification_preserves_real_len_and_accepts_device_ids() {
        const DRAFTS: u32 = 3;
        let bucket = Bucket::verify(1, DRAFTS, false);
        let layout = Layout::of([&bucket], DRAFTS, (0, 0)).unwrap();
        let mut block = vec![0; layout.bytes() as usize];
        let columns = Columns {
            rows: Rows {
                calls: vec![Row {
                    slot: 1,
                    function: Cow::Borrowed("verify"),
                    cache_group: 0,
                    rows: 0..1,
                }],
                positions: vec![95],
                cache_positions: vec![95],
                seq_lens: vec![96],
                query_offsets: vec![0, 1],
                logits_rows: vec![0],
            },
            input_ids: vec![-1],
            slots: vec![1],
            parameters: vec![0.0; PARAMETER_COLUMNS as usize],
            draws: vec![DrawAddress::default()],
            commit: crate::batch::columns::inert_commit(1),
            ..Columns::default()
        };
        let expanded = token_rows(&columns, DRAFTS as usize);
        fill_verification(
            &layout,
            4,
            128,
            &columns,
            &expanded,
            &bucket,
            (&[NO_SLOT], None),
            &mut block,
        )
        .unwrap();

        assert_eq!(read(&layout, &mut block, Column::Queries, 1), [1]);
        let progress = read(&layout, &mut block, Column::Progress, PROGRESS_FIELDS);
        assert_eq!(progress[2], 1, "Progress.count must equal real_len");
        assert_eq!(progress[3], DRAFTS + 1, "Progress.extent must equal stride_q");
    }

    /// A decode call whose entry is read-only is refused, and its row is laid out on no request
    /// slot: the device gathers the padding row of the page tables and of the slot state for it,
    /// so it computes no cache slot from the call's table, and its commit commits nothing. The
    /// call beside it is laid out as it was.
    #[test]
    fn a_refused_decode_call_runs_on_no_slot_and_commits_nothing() {
        use storage::runtime::{Completion, OwnerId, Request, RequestId};

        const SLOTS: u32 = 4;
        let mut tables = BlockTables::new(GroupId(0), &[0], &[(0, 1024)]);
        for (owner, slot, unit) in [(1, 1, 5), (2, 2, 6)] {
            let attach = Request::Attach {
                owner: OwnerId(owner),
                group: GroupId(0),
            };
            tables
                .map(slot, RequestId(owner), &attach, &Completion::Attached { slot })
                .unwrap();
            let allocate = Request::Allocate {
                owner: OwnerId(owner),
                class: 0,
                at: 0,
                count: 1,
                units: 0,
            };
            let allocated = Completion::Allocated {
                runs: vec![(0, unit, 1)],
                evicted: Vec::new(),
            };
            tables
                .map(slot, RequestId(10 + owner), &allocate, &allocated)
                .unwrap();
        }
        // Owner 2's block is shared: no batch writes it.
        let commit = Request::Commit {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            key: storage::Key([2; 32]),
            tokens: 16,
            after: Vec::new(),
        };
        tables.apply(&commit).unwrap();

        let call = |slot: u32, row: u32| Row {
            slot,
            function: Cow::Borrowed("decode"),
            cache_group: 0,
            rows: row..row + 1,
        };
        let mut commit = vec![0; COMMIT_FIELDS * 2];
        commit[column::SLOT * 2..column::SLOT * 2 + 2].copy_from_slice(&[1, 2]);
        commit[column::TASK * 2..column::TASK * 2 + 2].copy_from_slice(&[0, 1]);
        let columns = Columns {
            rows: Rows {
                calls: vec![call(1, 0), call(2, 1)],
                positions: vec![3, 3],
                cache_positions: vec![3, 3],
                seq_lens: vec![4, 4],
                query_offsets: vec![0, 1, 2],
                logits_rows: vec![0, 1],
            },
            input_ids: vec![-1, -1],
            slots: vec![1, 2],
            parameters: vec![0.0; 2 * PARAMETER_COLUMNS as usize],
            draws: vec![DrawAddress::default(); 2],
            commit,
            page_size: 16,
            max_kv_len: 1024,
            ..Columns::default()
        };

        let (mapping, refused) = slot_mapping(&columns.rows, &tables, 16, 1).unwrap();
        assert_eq!(refused.len(), 1);
        assert_eq!(refused[0].0, 1);
        assert!(refused[0].1.contains("is read-only"), "{}", refused[0].1);
        let inert = without_writes(&columns, &refused).unwrap();

        let bucket = Bucket::decode(2, true);
        let layout = Layout::of([&bucket], 0, (0, 0)).unwrap();
        let mut block = vec![0; layout.bytes() as usize];
        fill(
            &layout,
            SLOTS,
            32,
            &inert,
            &bucket,
            &mapping,
            None,
            &mut block,
        )
        .unwrap();

        // Call 0 runs on its slot's row 0; call 1 on the padding row, row `SLOTS`.
        let progress = read(&layout, &mut block, Column::Progress, 2 * PROGRESS_FIELDS);
        assert_eq!((progress[0], progress[PROGRESS_FIELDS]), (0, SLOTS));
        assert_eq!(read(&layout, &mut block, Column::TableRows, 2), [0, SLOTS]);
        assert_eq!(read(&layout, &mut block, Column::CallSlots, 2), [0, SLOTS]);
        assert_eq!(read(&layout, &mut block, Column::Slots, 2), [0, NO_SLOT]);
        assert_eq!(
            read(&layout, &mut block, Column::SlotMapping, 2),
            [5 * 16 + 3, NO_SLOT]
        );
        let committed = layout
            .slice_mut::<i32>(&mut block, Column::Commit, COMMIT_FIELDS * layout.rows)
            .unwrap()
            .to_vec();
        let at = column::SLOT * layout.rows;
        assert_eq!(committed[at..at + 2], [0, -1]);
        let at = column::TASK * layout.rows;
        assert_eq!(committed[at..at + 2], [0, -1]);
    }
}
