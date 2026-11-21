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
//! | [`Column::TokenRows`] | U32 `[T]` | each token's own row, `0..T`: the rows a drafter that computes its steps whole proposes from | its row |
//! | [`Column::SeqLens`] | U32 `[R]` | keys visible to each row's last query | `0` |
//! | [`Column::QueryOffsets`] | U32 `[R + 1]` | where each row's span of tokens begins | the batch's token count |
//! | [`Column::Queries`] | U32 `[R]` | the queries each row holds, the first tokens of its span | `0` |
//! | [`Column::LogitsRows`] | U32 `[R]` | the hidden row each row's logits are computed from | `0` |
//! | [`Column::Slots`] | U32 `[R]` | each row's request slot, as the sampler and the recurrent state read it | [`NO_SLOT`] |
//! | [`Column::TableRows`] | U32 `[R]` | each row's row of the page tables the forward gathers | the padding row |
//! | [`Column::SlotRows`] | U32 `[R]` | each row's row of the slots' next input tokens | the padding row |
//! | [`Column::CallSlots`] | U32 `[R]` | each call's row of the slots' positions | the padding row |
//! | [`Column::Parameters`] | F32 `[R, PARAMETER_COLUMNS]` | sampling parameters | zeros |
//! | [`Column::Adjustments`] | U32 `[R, 2]` | each row's bias flag and ban mask index | `0`, [`NO_SLOT`] |
//! | [`Column::Checkpoints`] | U32 `[R]` | the token count each row's recurrent state is kept after | `0` |
//! | [`Column::Commit`] | I32 `[COMMIT_FIELDS, R]` | the commit table, one row per call | slot and task `-1` |
//! | [`Column::Valid`], [`Column::Active`] | I32 `[R]` | whether a task's token counts | `1` |
//! | [`Column::Continuation`] | U8 `[R]` | whether a task's request continues | `0` |
//! | [`Column::Points`] | I32 `[R]` | the span a verification accepted | `0` |
//! | [`Column::LiveTokens`] | U32 `[1]` | the tokens the batch itself holds | |
//! | [`Column::NextContext`] | U32 `[R, w]` | where the `w` token ids its slot's next row continues from lie in the id history | the row's own context |
//! | [`Column::StateBlocks`] | U32 `[R]` | each state row's live block, its first unit (`nn::TokenBatch::state_blocks`) | [`NO_SLOT`] |
//! | [`Column::CheckpointBlocks`] | U32 `[R]` | the block each state row's checkpoint is kept in | [`NO_SLOT`] |
//! | [`Column::StateFrames`] | U32 `[R, K]` | the frames of each state row's live block, from its first: the block and the `K − 1` after it | [`NO_SLOT`] |
//! | [`Column::Progress`] | U32 `[R, 6]` | each row's `prepare_inputs` row: its slot row, first token, tokens, extent, and a staged row's first draw and cache positions ([`progress_row`]) | the padding row, no token |
//! | [`Column::Seeds`] | U32 `[R, 2]` | each row's random stream, its key's low and high words | `0` |
//! | [`Column::StagedIds`] | U32 `[T]` | the ids the host stages, a prompt's; [`NOT_STAGED`] for a token its slot's progress supplies | [`NOT_STAGED`] |
//! | [`Column::LiveFrames`], [`Column::AdvancedFrames`] | U32 `[R, K]` | in a paired forward, the frames of each state row's live block and of the block the forward advances in its place, which it copies the live block into first: a verification's block of its last token's state ([`paired_state`]), a decode's or a prompt's block of the scratch page set ([`scratch_state`]); no other step reads them | [`NO_SLOT`] |
//!
//! A runner that speculates lays out the columns of its verifications and of the drafter's
//! forward behind them, which `speculation` states and fills. `D` is the drafts a verification
//! holds at most and `W` the pages of a row of the drafter's page table; without speculation
//! both are zero and the columns hold nothing. In a verification bucket the row columns above
//! are one entry per token, each token being an attention row and a sampling row, and the
//! columns below state its sequences.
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
//! | [`Column::Windows`] | U32 `[R, D + 1]` | the token of each row at each offset, its last one past its end | [`NO_SLOT`] |
//! | [`Column::Firsts`] | U32 `[R]` | each row's first token | `0` |
//! | [`Column::DraftSteps`] | U32 `[R, D]` | each draft's offset among its row's drafts | the offset |
//! | [`Column::AcceptRates`] | F32 `[D]` | the conditional rate at which the draft at each offset stands under synthetic rejection sampling; `-1` under the standard method, which accepts a draft its token's sample equals | |
//! | [`Column::TokenCap`] | U32 `[T]` | the largest token of the vocabulary | the same |
//! | [`Column::NextIds`] | U32 `[T]` | the token after each entry that the batch states | `0` |
//! | [`Column::NextRows`] | U32 `[T]` | the sampling row whose token is the token after each entry | [`NO_SLOT`] |
//! | [`Column::EntryRows`] | U32 `[T]` | the verification each entry belongs to | [`NO_SLOT`] |
//! | [`Column::EntrySteps`] | U32 `[T]` | each entry's offset in its verification; `0` for an entry of a prompt, `1` for a token that is no entry | `1` |
//! | [`Column::DraftSlots`] | U32 `[T]` | the draft cache slot each entry writes | [`NO_SLOT`] |
//! | [`Column::NoSlots`] | U32 `[T]` | [`NO_SLOT`] | the same |
//! | [`Column::DraftLens`] | U32 `[R]` | the keys visible to the last token of each drafter row | `0` |
//! | [`Column::DraftTables`] | U32 `[R, W]` | each drafter row's pages of the draft cache | the padding unit's pages |
//! | [`Column::LastEntries`] | U32 `[R]` | the last entry of each row a prompt states; a verification's first token | `0` |
//! | [`Column::ProposalRows`] | U32 `[R]` | the verification each row is | [`NO_SLOT`] |
//! | [`Column::ChainPositions`] | I32 `[D, R]` | the position each chained step of a row evaluates, before the drafts it accepted | `0` |
//! | [`Column::ChainLens`] | U32 `[D, R]` | the keys visible to it | `0` |
//! | [`Column::ChainSlots`] | U32 `[R, 3 D]` | the draft cache slots of the positions after a row's entries, then [`NO_SLOT`] | [`NO_SLOT`] |
//! | [`Column::ChainIndex`] | U32 `[D, R]` | where each chained step of a row reads its slot in [`Column::ChainSlots`] | a [`NO_SLOT`] cell |
//! | [`Column::ChainOffsets`] | U32 `[R + 1]` | the packed offsets of a chained step: one token a row | the batch's row count |
//! | [`Column::LiveRows`] | U32 `[1]` | the rows the batch itself holds | |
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
//! missing or read-only is refused, and none of its tokens writes.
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
use std::borrow::Cow;
use tensor::DType;
use uniserve::sampling::commit::{COMMIT_FIELDS, column};
use uniserve::sampling::parameters::PARAMETER_COLUMNS;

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
    TokenRows,
    SeqLens,
    QueryOffsets,
    Queries,
    LogitsRows,
    Slots,
    TableRows,
    SlotRows,
    CallSlots,
    Parameters,
    Adjustments,
    Checkpoints,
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
    Windows,
    Firsts,
    DraftSteps,
    AcceptRates,
    TokenCap,
    NextIds,
    NextRows,
    EntryRows,
    EntrySteps,
    DraftSlots,
    NoSlots,
    DraftLens,
    LastEntries,
    ProposalRows,
    ChainPositions,
    ChainLens,
    ChainSlots,
    ChainIndex,
    ChainOffsets,
    LiveRows,
    NextContext,
    StateBlocks,
    CheckpointBlocks,
    StateFrames,
    TokenBlocks,
    TokenFrames,
    TokenContext,
    LiveFrames,
    AdvancedFrames,
    Progress,
    Seeds,
    StagedIds,
    /// Placed last so non-max buckets transfer only their leading `bucket.rows * pages` entries
    /// instead of the full `[layout.rows, pages]` table on every step.
    DraftTables,
}

impl Column {
    /// The element type of the column's tensor.
    pub(crate) const fn dtype(self) -> DType {
        match self {
            Self::Positions
            | Self::Commit
            | Self::Valid
            | Self::Active
            | Self::Points
            | Self::ChainPositions => DType::I32,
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
    /// verifications of at most `drafts` drafts, a drafter's page table of `pages` pages a
    /// row, a model that reads `history` ids before each token and state blocks whose fields
    /// span at most `frames` frames.
    const fn elements(
        self,
        rows: usize,
        tokens: usize,
        drafts: usize,
        (pages, history, frames): (usize, usize, usize),
    ) -> usize {
        match self {
            Self::InputIds
            | Self::Positions
            | Self::SlotMapping
            | Self::Targets
            | Self::TokenRows
            | Self::DraftCells
            | Self::NextIds
            | Self::NextRows
            | Self::EntryRows
            | Self::EntrySteps
            | Self::DraftSlots
            | Self::NoSlots
            | Self::TokenBlocks
            | Self::StagedIds
            | Self::TokenCap => tokens,
            Self::QueryOffsets | Self::StateOffsets | Self::ChainOffsets => rows + 1,
            Self::Parameters => rows * PARAMETER_COLUMNS as usize,
            Self::Adjustments => rows * 2,
            Self::NextContext => rows * history,
            Self::TokenContext => tokens * history,
            Self::Commit => rows * COMMIT_FIELDS,
            Self::LiveTokens | Self::LiveRows => 1,
            Self::Extras => tokens * drafts,
            Self::AcceptRates => drafts,
            Self::Windows => rows * (drafts + 1),
            Self::StateFrames | Self::LiveFrames | Self::AdvancedFrames => rows * frames,
            Self::TokenFrames => tokens * frames,
            Self::DraftSteps | Self::ChainPositions | Self::ChainLens | Self::ChainIndex => {
                rows * drafts
            }
            Self::ChainSlots => rows * 3 * drafts,
            Self::DraftTables => rows * pages,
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
    /// The pages of a row of the drafter's page table; zero without speculation.
    pages: usize,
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
    /// `drafts` drafts, a drafter's page table of `pages` pages a row, a model that reads
    /// `history` ids before each token and state fields of at most `frames` frames.
    pub(crate) fn new(
        rows: usize,
        tokens: usize,
        drafts: usize,
        (pages, history, frames): (usize, usize, usize),
    ) -> Self {
        let mut offsets = [0; Column::COUNT];
        let mut bytes = 0_u64;

        for (offset, column) in offsets.iter_mut().zip(Column::iter()) {
            *offset = bytes;

            let elements = column.elements(rows, tokens, drafts, (pages, history, frames)) as u64;
            bytes += (elements * column.element()).next_multiple_of(ALIGNMENT);
        }

        Self {
            rows,
            tokens,
            drafts,
            pages,
            history,
            frames,
            offsets,
            bytes,
        }
    }

    /// The layout that holds every bucket of `buckets`, for verifications of at most `drafts`
    /// drafts, a drafter's page table of `pages` pages a row, a model that reads `history`
    /// ids before each token and state fields of at most `frames` frames.
    ///
    /// Each token of a verification is an attention row and a sampling row, so a verification
    /// bucket's row columns hold its tokens.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for an empty set.
    pub(crate) fn of<'a>(
        buckets: impl IntoIterator<Item = &'a Bucket>,
        drafts: u32,
        (pages, history, frames): (u32, u32, u32),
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
            (pages as usize, history as usize, frames as usize),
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

    /// The pages of a row of the drafter's page table.
    pub(crate) const fn pages(&self) -> usize {
        self.pages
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

    /// The leading bytes of the input block read by a step of `bucket`: everything before
    /// [`Column::DraftTables`] plus the `bucket.rows` rows of `DraftTables` the drafter reads.
    pub(crate) fn active_bytes(&self, bucket: &Bucket) -> u64 {
        if self.pages == 0 {
            return self.bytes;
        }
        let draft_bytes =
            u64::from(bucket.rows) * self.pages as u64 * Column::DraftTables.element();
        (self.offset(Column::DraftTables) + draft_bytes)
            .next_multiple_of(ALIGNMENT)
            .min(self.bytes)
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
            (self.pages, self.history, self.frames),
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
            (self.pages, self.history, self.frames),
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

/// The fields of a row of [`Column::Progress`], as `uniserve::progress::PrepareArgs::rows`
/// states them.
pub(crate) const PROGRESS_FIELDS: usize = 6;

/// A staged id, or a staged cache start, the host leaves to the slot's progress on the device.
pub(crate) const NOT_STAGED: u32 = u32::MAX;

/// One row of [`Column::Progress`]: the row continues slot row `slot` (the padding row for a row
/// on no slot), takes `count` tokens from `first` in a span of `extent`, and, when its ids are
/// staged, `staged` states the draw and cache positions of its first token. A row whose ids its
/// slot's progress supplies continues at the slot's length.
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

    {
        let token_rows = layout.slice_mut::<u32>(block, Column::TokenRows, bucket_tokens)?;
        for (i, dst) in token_rows.iter_mut().enumerate() {
            *dst = i as u32;
        }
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
            progress.extend(progress_row(slot, (row_first, count, row_extent), staged));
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

    {
        let checkpoints = layout.slice_mut::<u32>(block, Column::Checkpoints, bucket_rows)?;
        let n = columns.checkpoints.len().min(bucket_rows);
        for (checkpoint, held) in checkpoints[..n].iter_mut().zip(&columns.checkpoints) {
            *checkpoint = count("state checkpoint", *held)?;
        }
        checkpoints[n..].fill(0);
    }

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
    (class, page, frames): (u8, u32, usize),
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
    let mut kept = vec![NO_SLOT; bucket_rows];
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

        let checkpoint = columns.checkpoints.get(index).copied().unwrap_or(0);
        if checkpoint > 0 {
            // The block that holds the row's token `checkpoint − 1`.
            let position = (checkpoint as u32 - 1) / page.max(1);
            kept[index] = writable(slot, position, "checkpoint")?;
        }

        if verify {
            let offset = |at: usize| {
                rows.query_offsets
                    .get(at)
                    .map_or(0, |at| (*at).max(0) as usize)
            };
            let stride_q = bucket_tokens / bucket_rows.max(1);
            let slot_base = index * stride_q;
            let (first, last) = (offset(row), offset(row + 1).min(rows.tokens()));
            for ahead in 0..last.saturating_sub(first).min(stride_q) {
                let position = crate::batch::cache::LIVE + 1 + ahead as u32;
                token_blocks[slot_base + ahead] = writable(slot, position, "verification's block")?;
            }
        }
    }

    let state_frames: Vec<u32> = live
        .iter()
        .flat_map(|&first| frames_of(first, frames))
        .collect();
    layout.put(block, Column::StateBlocks, &live)?;
    layout.put(block, Column::CheckpointBlocks, &kept)?;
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
    layout.put(block, Column::CheckpointBlocks, &vec![NO_SLOT; bucket_rows])?;
    layout.put(block, Column::Checkpoints, &vec![0_u32; bucket_rows])?;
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
    layout.put(block, Column::CheckpointBlocks, &vec![NO_SLOT; bucket_rows])?;
    layout.put(block, Column::Checkpoints, &vec![0_u32; bucket_rows])?;
    layout.put(
        block,
        Column::StateFrames,
        &vec![NO_SLOT; bucket_rows * frames],
    )?;
    layout.put(block, Column::LiveFrames, &flat(&live))?;
    layout.put(block, Column::AdvancedFrames, &flat(&advanced))
}

/// Writes into `block` the state columns of a paired forward of the verification `columns`
/// whose rows name no request slot (an engine-formed verification, `synthetic`), over those
/// [`fill_state`] wrote: verification `i` advances its state in place in `blocks[i]`, a block
/// of the scratch page set holding the state the prompt before it left there
/// ([`Column::StateBlocks`]). Nothing is copied into it, no checkpoint is kept and no state is
/// kept after each token, as a paired verification keeps none ([`paired_state`]), so no block
/// outside the set is read or written.
///
/// # Errors
///
/// A batch of more verifications than `blocks` names.
pub(crate) fn scratch_verification_state(
    layout: &Layout,
    frames: usize,
    columns: &Columns,
    (bucket, blocks): (&Bucket, &[u32]),
    block: &mut [u8],
) -> Result<()> {
    let (bucket_rows, bucket_tokens) = (bucket.rows as usize, bucket.tokens as usize);
    let calls = columns.rows.calls.len();
    if calls > blocks.len() || calls > bucket_rows {
        return Err(Error::Invalid(format!(
            "a paired forward of {calls} verifications in bucket {bucket} over a scratch set of \
             {} state blocks",
            blocks.len()
        )));
    }

    let mut state = vec![NO_SLOT; bucket_rows];
    state[..calls].copy_from_slice(&blocks[..calls]);

    layout.put(block, Column::StateBlocks, &state)?;
    layout.put(block, Column::CheckpointBlocks, &vec![NO_SLOT; bucket_rows])?;
    layout.put(block, Column::Checkpoints, &vec![0_u32; bucket_rows])?;
    for column in [
        Column::StateFrames,
        Column::LiveFrames,
        Column::AdvancedFrames,
    ] {
        layout.put(block, column, &vec![NO_SLOT; bucket_rows * frames])?;
    }
    layout.put(block, Column::TokenBlocks, &vec![NO_SLOT; bucket_tokens])?;
    layout.put(
        block,
        Column::TokenFrames,
        &vec![NO_SLOT; bucket_tokens * frames],
    )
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
    layout.put(block, Column::CheckpointBlocks, &vec![NO_SLOT; rows])?;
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
                function: Cow::Borrowed("decode"),
                cache_group: 0,
                rows: row..row + 1,
            })
            .collect()
    } else {
        vec![Row {
            slot: 0,
            function: Cow::Borrowed("prefill"),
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

#[cfg(test)]
mod tests {
    use super::*;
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
        let layout = Layout::of([&bucket], 0, (0, 0, FRAMES as u32)).unwrap();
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
        assert_eq!(
            read(&layout, &mut block, Column::CheckpointBlocks, 2),
            [NO_SLOT; 2]
        );
        assert_eq!(read(&layout, &mut block, Column::Checkpoints, 2), [0; 2]);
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

    /// A verification of rows on no request slot advances verification `i`'s state in block
    /// `i` of the scratch set in place and keeps no state after each token.
    #[test]
    fn a_verification_on_no_request_slot_advances_its_scratch_blocks_in_place() {
        let bucket = Bucket::verify(2, 3, true);
        let layout = Layout::of([&bucket], 3, (0, 0, FRAMES as u32)).unwrap();
        let mut block = vec![0xff; layout.bytes() as usize];
        let columns = on_no_slot(1);

        scratch_verification_state(&layout, FRAMES, &columns, (&bucket, &[40, 46]), &mut block)
            .unwrap();

        assert_eq!(
            read(&layout, &mut block, Column::StateBlocks, 2),
            [40, NO_SLOT]
        );
        assert_eq!(
            read(&layout, &mut block, Column::TokenBlocks, 8),
            [NO_SLOT; 8]
        );
        for column in [Column::LiveFrames, Column::AdvancedFrames] {
            assert_eq!(
                read(&layout, &mut block, column, 2 * FRAMES),
                [NO_SLOT; 2 * FRAMES]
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
            let layout = Layout::of([&bucket], 0, (0, 0, 0)).unwrap();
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
}
