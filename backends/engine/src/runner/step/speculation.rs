//! Speculative decoding with the model's own drafter: the verification buckets, the drafter's
//! bucket, and the memory that joins them.
//!
//! A runner whose config states drafts ([`StepConfig::drafts`](super::StepConfig))
//! serves every step in two captured graphs, issued back to back on its stream:
//!
//! ```text
//! target    a prompt batch from its prefill bucket, or a verification batch from a
//!           verification bucket: each token of a verification is one attention row (the decode
//!           step at its position) and one sampling row, while one state row per verification
//!           advances the recurrent state through its tokens and keeps the state after each.
//!           The graph samples every token, accepts on the device the drafts its own samples
//!           agree with, makes the state after the last accepted token the slot's, and commits
//!           (`slot_commit`: the verification's row, then a count row per accepted draft).
//! drafter   the drafter's bucket of the same rows and tokens: its entries over the positions
//!           whose next token the target left, then the drafts each row proposes, each chained
//!           step embedding the proposal of the step before it.
//! ```
//!
//! Nothing is read back between the two. What the drafter's graph and the completion read of
//! the target's is kept in memory this module owns ([`Kept`]), because a forward's own tensors
//! are the allocator's and the next forward takes them again: the target's hidden rows, its
//! chosen tokens with their scores, and each verification's agreed length. Both forwards
//! depend on their bucket alone for their launches, shapes and copies: draft counts, accepted
//! lengths, entries, the draft cache's pages and the chained positions are input columns
//! ([`fill_verification`], [`fill_drafter`]) or are computed on the device from them.
//!
//! ## Acceptance keeps the target distribution
//!
//! The drafter proposes deterministically (the argmax of its logits), so the draft distribution `q`
//! is a point mass at the draft `d`. The rejection rule (Leviathan et al. 2023; vLLM's and SGLang's
//! rejection samplers) accepts `d` with probability `min(1, p(d) / q(d)) = p(d)` and on rejection
//! draws from `norm(max(0, p - q))`, which is `p` with `d` removed. Drawing `x ~ p` and accepting
//! exactly when `x = d` has the same law: `P(x = d) = p(d)`, and given `x ≠ d`, `x` is distributed
//! as `p` without `d`. Each position draws with the uniform of its request's stream at the
//! position's address (`crate::batch::philox`), the draw a decode at that position makes, so a
//! speculated run of a seeded request reproduces itself, and a greedy request's verification takes
//! the argmax a decode would.
//!
//! ## On the device
//!
//! ```text
//! agrees  [T]      = chosen == Drafts            a row's last token names no draft
//! run     [R, D+1] = agrees gathered by Windows  offset j of row r, zero from its last token on
//! agreed  [R]      = argmin(run)                 the first offset that disagrees
//! last    [R]      = Firsts + agreed             the token whose sample ends the accepted prefix
//! ```
//!
//! A verification commits `agreed + 1` tokens: its agreed drafts and the sample after them.
//! The drafter's entry at offset `j` of a verification is written when `j <= agreed`, reads
//! the token chosen at that offset, and the row's first proposal reads the entry at `agreed`.
//!
//! ## The recurrent state after a verification
//!
//! A model that keeps a recurrent state keeps the state after each token of a verification in
//! blocks of its request's table: the token at offset `t` of a verification writes the state
//! after it into the block at `LIVE + 1 + t` (`crate::batch::cache::state_blocks`;
//! `nn::TokenBatch::token_blocks`), and the graph copies the block of `last` into the request's
//! live block, the frames of each field (`columns`, state blocks), so the next step continues
//! from the state after the last token it accepted.
//!
//! A model that reads token ids continues each request from the two ids before the sample
//! after `last`: the token before `last` and `last` itself (`columns`, token ids).
//!
//! ## The draft cache
//!
//! The drafter's keys and values lie in the pool's draft group, which has no pooled page
//! table: a row's table is stated per step, from the entries of its request slot in the draft
//! group's class of the rank's device block table ([`DraftPool`]). The drafter reads every
//! entry and writes only the writable ones: an entry at a position it would write that is
//! missing or read-only is not written.
//!
//! ## The drafter's proposals
//!
//! The drafter's output is the rows its next chained step reads; the model's head projects the
//! drafter's own read of them (`crate::runner::model::Drafter::logits_rows`), whose argmax is the proposal.
//!
//! ## Paired verifications
//!
//! An update's paired forward of a verification ([`StepRunner::prepare_paired_verification`])
//! computes the target's verification twice, once by each side, before the served step, over
//! the step's own inputs: its tokens write the positions of their requests' pages the served
//! step writes again after it, the commit table is inert, and the slots' token contexts are not
//! continued. The recurrent state is read where the step finds it, in each request's live
//! block, which neither side writes: before each side computes, the live block's frames are
//! copied into the block that keeps the state after the verification's last token
//! (`columns::paired_state`), and the side advances that block in the live block's place; it keeps no
//! checkpoint and copies nothing into the live block after its acceptance. Every block a side
//! writes the served step writes again, and the acceptance (`accept`) is computed by both sides
//! too, so a changed `accept` is compared on a verification's real inputs.
//!
//! ## What is refused
//!
//! A runner that speculates joins no expert union, and refuses a draft cache refill of a model
//! whose layers keep a recurrent state, which would need a scratch state per refill row.

use crate::memory::pool::Blocks;
use std::sync::Arc;

use crate::batch::philox::DrawAddress;
use crate::batch::{Batch, CallOutput, CallStatus, Columns, DraftWork, Row, Rows};
use nn::{NO_SLOT, TokenBatch, functional};
use platform::Stream;
use proto::module::commit::{COMMIT_FIELDS, column, mode};
use proto::module::sampler::PARAMETER_COLUMNS;
use std::borrow::Cow;
use tensor::{DType, Shape, Tensor};

use super::columns::{self, Column, Layout, slot_row};
use super::{StepRunner, history_ids, write_rows};
use crate::batch::columns as batch_columns;
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::pool::CacheLayout;
use crate::memory::tables::BlockTables;
use crate::runner::buckets::Bucket;
use crate::runner::model::StateViews;
use ops::allocator::ALIGNMENT;
use strum::{EnumCount, EnumIter, IntoEnumIterator as _};

/// One kept tensor, declared in the order the tensors lie in their memory: [`Entry::iter`]
/// traverses them in that order, and an entry's discriminant is its place among them. The first
/// twelve are the entries of a sampling forward's outputs in their order (`output`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, EnumCount, EnumIter)]
pub(crate) enum Entry {
    Chosen,
    Logprobs,
    Ranks,
    Logical,
    Sampling,
    TopValues,
    TopIds,
    Valid,
    PromptLogprobs,
    PromptRanks,
    PromptValues,
    PromptIds,
    Agreed,
    Hidden,
}

impl Entry {
    /// The shape and the element type of the entry's tensor, for sampling rows `rows`, `tokens`
    /// tokens, `width` reported candidates per row and hidden rows of `hidden` elements of
    /// `dtype`.
    fn shape(
        self,
        rows: usize,
        tokens: usize,
        width: usize,
        hidden: usize,
        dtype: DType,
    ) -> (Shape, DType) {
        match self {
            Self::Chosen | Self::Agreed => (rows.into(), DType::U32),
            Self::Logprobs => (rows.into(), DType::F32),
            Self::Ranks | Self::Logical | Self::Sampling | Self::Valid => (rows.into(), DType::I32),
            Self::TopValues => ((rows, width).into(), DType::F32),
            Self::TopIds => ((rows, width).into(), DType::U32),
            Self::PromptLogprobs => (tokens.into(), DType::F32),
            Self::PromptRanks => (tokens.into(), DType::I32),
            Self::PromptValues => ((tokens, width).into(), DType::F32),
            Self::PromptIds => ((tokens, width).into(), DType::U32),
            Self::Hidden => ((tokens, hidden).into(), dtype),
        }
    }
}

/// The sampling parameters of a row that states none: a greedy row.
const NO_PARAMETERS: [f32; PARAMETER_COLUMNS as usize] = [0.0; PARAMETER_COLUMNS as usize];

/// How the draft cache lies in the unit pool: the cache layout's statement of its draft group,
/// read once ([`DraftPool::of`]).
///
/// A drafter has fewer layers than a unit has columns, so each of its layers lies over `span`
/// columns of a unit: a draft page of the scheduler holds `span` runs of `page` tokens, and
/// the drafter's attention reads run `c` of the draft page in unit `u` as page
/// `c · units + u`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DraftPool {
    /// The draft group's index among the cache groups.
    pub group: u32,
    /// The runs of `page` tokens one draft page holds.
    pub span: u32,
    /// Tokens of one page as the drafter's attention reads it.
    pub page: u32,
    /// Units of the pool.
    pub units: u32,
}

impl DraftPool {
    /// The draft pool of a cache of `layout` over `units` units.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a layout that keeps no draft group: the model's drafter states
    /// no cache.
    pub(crate) fn of(layout: &CacheLayout, units: u32) -> Result<Self> {
        let stated = layout.draft_group().zip(layout.draft_span());
        let Some((group, span)) = stated.filter(|(_, span)| *span > 0) else {
            return Err(Error::Invalid(
                "the deployment speculates and its cache keeps no draft group".into(),
            ));
        };

        Ok(Self {
            group: group as u32,
            span,
            page: layout
                .group(group)
                .ok_or_else(|| Error::Invalid("draft group out of layout bounds".into()))?
                .block_size
                / span,
            units,
        })
    }

    /// The pages a row of the drafter's page table holds for sequences of at most
    /// `max_kv_len` keys.
    pub(crate) const fn width(&self, max_kv_len: u32) -> u32 {
        max_kv_len.div_ceil(if self.page == 0 { 1 } else { self.page })
    }

    /// The drafter's page of `position` in a table whose first draft page is `first` and
    /// whose pages lie in `units`, and whether the table holds a unit there.
    fn page_of(&self, first: u32, units: &[u32], position: u32) -> (u32, bool) {
        let tokens = self.page * self.span;
        let draft_page = position / tokens;
        let run = (position % tokens) / self.page;

        let unit = draft_page
            .checked_sub(first)
            .and_then(|held| units.get(held as usize).copied())
            .unwrap_or(0);
        (run * self.units + unit, unit != 0)
    }

    /// The cache slot the drafter writes `position` at, [`NO_SLOT`] where the table holds no
    /// unit: the entry is then not written.
    pub(crate) fn slot(&self, first: u32, units: &[u32], position: u32) -> u32 {
        match self.page_of(first, units, position) {
            (page, true) => page * self.page + position % self.page,
            _ => NO_SLOT,
        }
    }

    /// The cache slot the drafter writes `position` at through `tables` (a single lookup per
    /// position, avoiding scanning the whole table), [`NO_SLOT`] where absent or read-only.
    pub(crate) fn slot_from_tables(
        &self,
        tables: &BlockTables,
        slot: u32,
        class: u8,
        position: u32,
    ) -> Result<u32> {
        let tokens = self.page * self.span;
        let draft_page = position / tokens;
        let run = (position % tokens) / self.page;

        match tables.run_and_writable(slot, class, draft_page) {
            Some(((_, unit, 1), true)) if unit != 0 => {
                let page = run * self.units + unit;
                Ok(page * self.page + position % self.page)
            }
            Some(((_, _, units), _)) if units != 1 => Err(Error::Invalid(format!(
                "the draft block at position {draft_page} of slot {slot} spans {units} units, \
                 and a draft page is one"
            ))),
            _ => Ok(NO_SLOT),
        }
    }

    /// Writes one row of the drafter's page table (`width` pages) directly into `out` from the
    /// slot's dense `(unit, units)` slice without divisions or intermediate allocations.
    pub(crate) fn write_row_dense(
        &self,
        slot: u32,
        dense: &[(u32, u32)],
        width: usize,
        out: &mut [u32],
    ) -> Result<()> {
        let span = self.span as usize;
        let units = self.units;
        let mut page = 0usize;
        let mut dp = 0usize;
        while page < width {
            let unit = match dense.get(dp).copied() {
                Some((u, 1)) => u,
                Some((_, 0)) | None => 0,
                Some((_, count)) => {
                    return Err(Error::Invalid(format!(
                        "the draft block at position {dp} of slot {slot} spans {count} units, \
                         and a draft page is one"
                    )));
                }
            };
            let take = span.min(width - page);
            for run in 0..take {
                out[page + run] = (run as u32) * units + unit;
            }
            page += take;
            dp += 1;
        }
        Ok(())
    }

    /// One row of the drafter's page table: the page of each of its `width` pages, the
    /// padding unit's where the table holds none.
    pub(crate) fn row(&self, first: u32, units: &[u32], width: u32, out: &mut Vec<u32>) {
        out.extend((0..width).map(|page| self.page_of(first, units, page * self.page).0));
    }
}

/// The draft pages of one drafter row: the position of its table's first
/// entry, the unit of each draft page from there on, and the unit of each page the drafter may
/// write, unit 0 where it may not.
pub(crate) type DraftTable = (u32, Vec<u32>, Vec<u32>);

/// What a target forward leaves for the drafter's forward and for the completion, in memory
/// the runner owns: one tensor per entry of the sampling outputs, each verification's agreed
/// length, and the hidden rows (module documentation).
#[derive(Clone)]
pub(crate) struct Kept {
    /// Each kept tensor, by its entry's discriminant.
    tensors: [Tensor; Entry::COUNT],
    /// The tensors' memory; `None` for a runner whose graphs hold no device.
    _storage: Option<Arc<Storage>>,
}

/// The shape and the element type of each kept tensor, in the order of [`Entry::iter`], for
/// sampling rows `rows`, `tokens` tokens, `candidates` reported candidates and hidden rows of
/// `hidden` elements of `dtype`.
fn kept_shapes(
    rows: usize,
    tokens: usize,
    candidates: u32,
    hidden: u32,
    dtype: DType,
) -> Vec<(Shape, DType)> {
    // A runner that reports no candidate keeps one unread column.
    let width = candidates.max(1) as usize;

    Entry::iter()
        .map(|entry| entry.shape(rows, tokens, width, hidden as usize, dtype))
        .collect()
}

/// Each kept tensor's offset in its memory, and the memory's bytes.
fn kept_offsets(shapes: &[(Shape, DType)]) -> Result<(Vec<u64>, u64)> {
    let mut offsets = vec![0; shapes.len()];
    let mut bytes = 0_u64;

    for (offset, (shape, dtype)) in offsets.iter_mut().zip(shapes) {
        *offset = bytes;

        let element = ops::abi::bytes(*dtype).ok_or_else(|| {
            Error::Invalid(format!(
                "hidden rows of {} have no whole-byte layout to keep",
                ops::abi::name(*dtype)
            ))
        })?;
        bytes += (shape.elem_count() as u64 * element).next_multiple_of(ALIGNMENT);
    }
    Ok((offsets, bytes))
}

impl Kept {
    /// The bytes of device memory the kept tensors take.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for hidden rows of an element type with no whole-byte layout.
    pub(crate) fn bytes(
        rows: usize,
        tokens: usize,
        candidates: u32,
        hidden: u32,
        dtype: DType,
    ) -> Result<u64> {
        Ok(kept_offsets(&kept_shapes(rows, tokens, candidates, hidden, dtype))?.1)
    }

    /// The zeroed kept tensors. `stream` is the stream the runner's graphs replay on, and
    /// `None` for graphs that hold no device: the tensors are then meta tensors.
    ///
    /// # Errors
    ///
    /// As [`Kept::bytes`]; the driver's refusal of the allocation or of the fill.
    pub(crate) fn new(
        stream: Option<&Stream>,
        rows: usize,
        tokens: usize,
        candidates: u32,
        hidden: u32,
        dtype: DType,
    ) -> Result<Self> {
        Self::over(stream, kept_shapes(rows, tokens, candidates, hidden, dtype))
    }

    /// Zeroed kept tensors of `shapes`, one per entry in the order of [`Entry::iter`], on the
    /// device of `stream` (`None` for meta tensors).
    fn over(stream: Option<&Stream>, shapes: Vec<(Shape, DType)>) -> Result<Self> {
        let (offsets, bytes) = kept_offsets(&shapes)?;

        let mut tensors = Vec::with_capacity(Entry::COUNT);
        let storage = match stream {
            Some(stream) => {
                let bytes = usize::try_from(bytes).map_err(|_| {
                    Error::Invalid("the kept outputs are larger than memory".into())
                })?;
                let storage = Storage::linear(stream.device(), bytes)?;

                // The drafter's graph gathers from the kept tokens and agreed lengths by
                // columns that name no row for a prompt, and its idle forward reads the
                // hidden rows before any target wrote them: every byte starts defined.
                //
                // SAFETY: the range is the whole allocation, which this value keeps for as
                // long as the tensors over it exist.
                unsafe { platform::memset_d8(storage.address(), 0, bytes, stream) }?;

                for ((shape, dtype), offset) in shapes.into_iter().zip(offsets) {
                    // SAFETY: this value owns the storage and outlives the tensors' work:
                    // the runner that holds it holds the graphs captured over them, and
                    // only the kernels of those graphs write the tensors.
                    tensors.push(unsafe { storage.external(offset as usize, shape, dtype) }?);
                }
                Some(storage)
            }
            None => {
                let meta = ops::meta();
                for (shape, dtype) in shapes {
                    // SAFETY: a tensor over the meta device has no memory: its address is
                    // never read or written.
                    tensors.push(unsafe { ops::external(0, shape, dtype, &meta) }?);
                }
                None
            }
        };

        Ok(Self {
            tensors: tensors.try_into().map_err(|_| {
                Error::Invariant("the kept outputs hold another number of tensors".into())
            })?,
            _storage: storage,
        })
    }

    /// Zeroed kept tensors of this one's shapes and element types in memory of their own, on
    /// the device of `stream` (`None` for meta tensors): what a rehearsal's forward instance
    /// keeps its outputs in, so it writes none a serving step reads.
    ///
    /// # Errors
    ///
    /// The driver's refusal of the allocation or of the fill.
    pub(crate) fn alike(&self, stream: Option<&Stream>) -> Result<Self> {
        let shapes: Vec<(Shape, DType)> = self
            .tensors
            .iter()
            .map(|tensor| (tensor.shape().clone(), tensor.dtype()))
            .collect();
        Self::over(stream, shapes)
    }

    /// Kept tensor `entry`, over its whole extent.
    pub(crate) const fn tensor(&self, entry: Entry) -> &Tensor {
        &self.tensors[entry as usize]
    }

    /// Copies `value` to the head of kept tensor `entry` and returns that head: the tensor a
    /// later forward and the completion read in its place.
    ///
    /// # Errors
    ///
    /// A value of more rows, another trailing extent or another element type than the kept
    /// tensor's.
    pub(crate) fn keep(&self, entry: Entry, value: &Tensor) -> Result<Tensor> {
        let rows = value.dims().first().copied().unwrap_or(0);
        let head = self.tensors[entry as usize].narrow(0, 0, rows)?;

        head.slice_set(value, 0, 0)?;
        Ok(head)
    }
}

/// The speculation of one runner: its drafts, the draft cache it is lent, the sampler of its
/// verifications and what its forwards keep.
#[derive(Clone)]
pub(crate) struct Speculation {
    /// The drafts a verification holds at most.
    pub(crate) drafts: u32,
    /// How the draft cache lies in the unit pool.
    pub(crate) pool: DraftPool,
    /// What the target forwards keep.
    pub(crate) kept: Kept,
    /// The draft cache as it is lent: the drafter's planes and the workspace. Its page table
    /// is a column of each forward.
    pub(crate) draft: Option<Blocks>,
}

/// The `w` token ids each verification's slot continues from, `[rows, w]` U32 (module
/// documentation): the `w − 1` ids before `last`'s token and that token's own, `last`,
/// `[rows]` U32, being the token each verification's acceptance ends on ([`accept`]).
///
/// - `before`: `[tokens, w]` U32, the `w` ids before each token of the batch, the oldest
///   first: the verification's `nn::TokenBatch::token_history`;
/// - `ids`: `[tokens]` U32, the batch's token ids.
///
/// # Errors
///
/// Columns of another shape or element type.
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

/// Whether `call` is a verification: a verification, or a decode, which a speculating runner
/// serves as a verification of no draft.
fn verifying(call: &Row) -> bool {
    matches!(call.function.as_ref(), "verify" | "decode")
}

/// Whether `columns` verify: their calls are verifications ([`verifying`]).
///
/// # Errors
///
/// [`Error::Invalid`] for a batch that mixes prompt rows with verifications, a verification
/// that is not one row, that samples nothing or that holds more than `drafts` drafts.
pub(crate) fn verifies(columns: &Columns, drafts: u32) -> Result<bool> {
    let rows = &columns.rows;
    let count = rows.calls.iter().filter(|call| verifying(call)).count();
    if count == 0 {
        return Ok(false);
    }
    if count != rows.calls.len() {
        return Err(Error::Invalid(
            "a batch mixes prompt rows with verifications".into(),
        ));
    }

    for (index, call) in rows.calls.iter().enumerate() {
        let row = call.rows.start as usize;
        let span = rows.query_offsets.get(row..row + 2);
        let tokens = span.map_or(0, |span| (span[1] - span[0]).max(0) as u32);

        // Verification `index` is row `index`: the device keeps each one's agreed length by
        // its row.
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

/// The columns of a verification batch with one uniform `(drafts + 1)`-token slice per call:
/// call `index` occupies token slots `[index * width .. (index + 1) * width]` so multi-query
/// generation attention (`mMaxSeqLenQ = drafts + 1`) reads each sequence's KV cache once for all
/// its verification tokens while sampling still runs over every token slot.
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

        // Pad any call with fewer than `drafts` proposals to the uniform `drafts + 1` stride.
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

    // A batch whose rows adjust nothing states the optional columns empty.
    if biased.iter().any(|flag| *flag) {
        expanded.biased = biased;
    }
    if banned.iter().any(|tokens| !tokens.is_empty()) {
        expanded.banned = banned;
    }
    expanded
}

/// The columns of an idle verification of `bucket`: every row a committed token and `drafts`
/// drafts that address no slot, page or request, in the form a batch states them.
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
            function: Cow::Borrowed("verify"),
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
        commit: batch_columns::inert_commit(calls.len()),
        page_size,
        max_kv_len,
        ..Columns::default()
    }
}

/// Writes into `block` the columns of the verification batch `columns` padded to `bucket`, a
/// verification bucket (`columns` documents each).
///
/// `expanded` is [`token_rows`] of `columns`: the generic columns are its rows, one per token.
/// `mapping` is the cache slot each token writes (`columns::slot_mapping`), empty for a step
/// that writes none. The commit table holds the batch's row per call, whose task is the
/// call's own, then one count row per draft of each call, which counts when the device
/// accepted the draft.
///
/// # Errors
///
/// As `columns::fill`; [`Error::Invariant`] for a bucket that is no verification bucket of
/// the layout's drafts.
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
    mapping: &[u32],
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

    // Align `mapping` onto the uniform `stride_q = drafts + 1` layout matching `expanded`.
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

    // Each token is a sampling row, laid out at uniform stride `drafts + 1` per sequence.
    let rows_of_tokens = Bucket::prefill(bucket.tokens, bucket.tokens, bucket.mode);
    let masks = columns::fill(
        layout,
        slots,
        vocabulary,
        expanded,
        &rows_of_tokens,
        aligned_mapping,
        None,
        block,
    )?;

    // ---- Write per-sequence attention columns (`TableRows`, `SeqLens`, `QueryOffsets`) ----
    // Grouped-Q generation FMHA reads `bucket_rows` sequences of `max_q_len = drafts + 1`
    // contiguous queries each, scanning the KV cache once per sequence instead of `drafts + 1`x.
    layout
        .slice_mut::<u32>(block, Column::TableRows, bucket_rows)?
        .fill(slots);
    layout
        .slice_mut::<u32>(block, Column::SeqLens, bucket_rows)?
        .fill(0);
    {
        let query_offsets =
            layout.slice_mut::<u32>(block, Column::QueryOffsets, bucket_rows + 1)?;
        for (r, dst) in query_offsets.iter_mut().enumerate() {
            *dst = (r * stride_q) as u32;
        }
    }

    // ---- Write verification columns directly in-place into `block` ----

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
    layout
        .slice_mut::<u32>(block, Column::Drafts, bucket_tokens)?
        .fill(NO_SLOT);
    layout
        .slice_mut::<u32>(block, Column::Extras, bucket_tokens * drafts)?
        .fill(NO_SLOT);
    layout
        .slice_mut::<u32>(block, Column::Windows, bucket_rows * stride_q)?
        .fill(NO_SLOT);
    layout
        .slice_mut::<u32>(block, Column::DraftTokens, bucket_rows * drafts)?
        .fill(NO_SLOT);
    {
        let steps = layout.slice_mut::<u32>(block, Column::DraftSteps, bucket_rows * drafts)?;
        for (cell, dst) in steps.iter_mut().enumerate() {
            *dst = (cell % drafts) as u32;
        }
    }
    if width > 0 {
        let contexts = layout.slice_mut::<u32>(block, Column::TokenContext, history as usize)?;
        for (i, dst) in contexts.iter_mut().enumerate() {
            *dst = i as u32;
        }
    }

    // Populate the commit table directly in place.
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
    let seq_lens_off = layout.offset(Column::SeqLens) as usize;
    let state_offsets_off = layout.offset(Column::StateOffsets) as usize;
    let state_lens_off = layout.offset(Column::StateLens) as usize;
    let state_slots_off = layout.offset(Column::StateSlots) as usize;
    let firsts_off = layout.offset(Column::Firsts) as usize;
    let drafts_off = layout.offset(Column::Drafts) as usize;
    let extras_off = layout.offset(Column::Extras) as usize;
    let windows_off = layout.offset(Column::Windows) as usize;
    let draft_tokens_off = layout.offset(Column::DraftTokens) as usize;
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
        let pad = stride_q - real_len;
        let slot_base = index * stride_q;

        write_u32(block, state_offsets_off, index, slot_base as u32);
        let seq_len = rows
            .seq_lens
            .get(row)
            .map_or(0, |length| (*length).max(0) as u32);
        // When `real_len < stride_q`, shifting `seq_len` by `pad` keeps every real query `j <
        // real_len` attending to exact keys `0 .. seq_len - (real_len - 1 - j)` under uniform
        // `mMaxSeqLenQ = stride_q`, and keeps `start = padded_len - stride_q = seq_len - real_len`
        // exact for recurrent state operators.
        let padded_len = if real_len > 0 {
            seq_len.saturating_add(pad as u32)
        } else {
            0
        };
        write_u32(block, seq_lens_off, index, padded_len);
        write_u32(block, state_lens_off, index, padded_len);
        write_u32(block, firsts_off, index, slot_base as u32);

        let own = match columns.slots.get(row).copied().map(u32::try_from) {
            Some(Ok(slot)) => Some(slot_row(slot, slots)?),
            _ => None,
        };
        write_u32(block, table_rows_off, index, own.unwrap_or(slots));
        write_u32(block, state_slots_off, index, own.unwrap_or(NO_SLOT));

        // The row's drafts are its tokens after its first; read directly without heap Vec.
        let ids = columns
            .input_ids
            .get(first..first + real_len)
            .unwrap_or_default();
        let drafted_slice = ids.get(1..).unwrap_or_default();
        let drafted_len = drafted_slice.len();

        for ahead in 0..real_len {
            let token = slot_base + ahead;
            if let Some(&draft_id) = drafted_slice.get(ahead) {
                write_u32(block, drafts_off, token, draft_id.max(0) as u32);
            }
            for (k, &prev_id) in drafted_slice[..ahead].iter().enumerate() {
                write_u32(block, extras_off, token * drafts + k, prev_id.max(0) as u32);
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
        for offset in 0..=drafts {
            write_u32(
                block,
                windows_off,
                index * stride_q + offset,
                (slot_base + offset.min(drafted_len)) as u32,
            );
        }
        for (k, &draft_id) in drafted_slice.iter().enumerate() {
            write_u32(
                block,
                draft_tokens_off,
                index * drafts + k,
                draft_id.max(0) as u32,
            );
        }

        // The call's own row installs the token that ends its accepted prefix, task `index`;
        // a row the scheduler states no task for installs nothing.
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

        // An accepted draft joins the slot's counts before the installed token.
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

/// The last entry of drafter row `row` that a prompt batch states, as a token of the batch:
/// its last token when the batch samples the token after it or states it (`lookahead`), the
/// token before it otherwise, and `None` for a row with no token whose next one is known.
fn last_entry(rows: &Rows, row: usize, lookahead: Option<u32>) -> Option<usize> {
    let offset = |index: usize| {
        rows.query_offsets
            .get(index)
            .map_or(0, |at| (*at).max(0) as usize)
    };
    let (first, last) = (offset(row), offset(row + 1).min(rows.tokens()));

    let ends = rows.logits_rows.get(row).is_some_and(|logits| *logits >= 0) || lookahead.is_some();
    let entries = (last - first.min(last)).saturating_sub(usize::from(!ends));

    (entries > 0).then(|| first + entries - 1)
}

/// The draft work of the call that owns row `row` of `columns`, when the row is the call's
/// last: the row a call's lookahead and proposals belong to.
fn row_work(columns: &Columns, row: usize) -> DraftWork {
    columns
        .rows
        .calls
        .iter()
        .position(|call| call.rows.end as usize == row + 1)
        .and_then(|call| columns.drafts.get(call).copied())
        .unwrap_or_default()
}

/// Writes into `block` the columns of the drafter's forward behind `columns`, padded to the
/// rows and tokens of `bucket` (`columns` documents each).
///
/// The drafter rows of a verification batch are its calls, whose entries are bounded on the
/// device by the length each call agreed; a prompt batch's drafter rows are its rows, each
/// entry reading the prompt's next token, the last one the token the row sampled or its
/// call's lookahead. `tables` is each drafter row's draft pages, in row order: the first draft
/// page of its table, the unit of each page from there on, and the unit of each page the
/// drafter may write, `0` where it may not ([`DraftPool::table`]). A position whose page the
/// drafter may not write writes no entry.
///
/// A verification's sequences are its drafter rows, so the state offsets written here are those
/// [`fill_verification`] writes for them.
///
/// # Errors
///
/// [`Error::Invalid`] for a batch the bucket does not hold, a position that is none, or a
/// slot the runner does not hold.
pub(crate) fn fill_drafter(
    layout: &Layout,
    pool: &DraftPool,
    vocabulary: u32,
    columns: &Columns,
    tables: &[DraftTable],
    bucket: &Bucket,
    block: &mut [u8],
) -> Result<()> {
    let drafts = layout.drafts();
    let rows = &columns.rows;
    let verify = rows.calls.iter().any(verifying);
    let (bucket_rows, bucket_tokens) = (bucket.rows as usize, bucket.tokens as usize);
    let (sequences, tokens) = (rows.rows(), rows.tokens());

    if sequences > bucket_rows || tokens > bucket_tokens || bucket_rows > layout.rows() {
        return Err(Error::Invalid(format!(
            "a batch of {sequences} rows and {tokens} tokens does not fit the drafter's bucket \
             {bucket}"
        )));
    }
    let position = |token: usize| -> Result<u32> {
        let stated = rows.positions.get(token).copied().unwrap_or(0);

        u32::try_from(stated).map_err(|_| {
            Error::Invalid(format!(
                "token {token} states the position {stated}, which the draft cache holds no \
                 entry for"
            ))
        })
    };
    let offset = |index: usize| {
        rows.query_offsets
            .get(index)
            .map_or(0, |at| (*at).max(0) as usize)
    };
    let empty = (0, Vec::new(), Vec::new());

    // A drafter that computes its steps whole names each chained step's rows by their own
    // index.
    let token_rows: Vec<u32> = (0..bucket_tokens as u32).collect();
    layout.put(block, Column::TokenRows, &token_rows)?;

    // ---- The entries: one per token whose next token the step knows ----

    let mut next_ids = vec![0_u32; bucket_tokens];
    let mut next_rows = vec![NO_SLOT; bucket_tokens];
    let mut entry_rows = vec![NO_SLOT; bucket_tokens];
    let mut entry_steps = vec![1_u32; bucket_tokens];
    let mut draft_slots = vec![NO_SLOT; bucket_tokens];

    let stride_q = drafts + 1;
    let state_end = if verify {
        (sequences * stride_q) as u32
    } else {
        tokens as u32
    };
    let mut state_offsets = vec![state_end; bucket_rows + 1];
    let mut lens = vec![0_u32; bucket_rows];
    let mut pages = Vec::with_capacity(bucket_rows * layout.pages());

    // ---- The chained steps: one token a row at the positions after its entries ----

    let stride = layout.rows();
    let cells = 3 * drafts;
    let mut last_entries = vec![0_u32; bucket_rows];
    let mut proposal_rows = vec![NO_SLOT; bucket_rows];
    let mut chain_positions = vec![0_i32; drafts * stride];
    let mut chain_lens = vec![0_u32; drafts * stride];
    let mut chain_slots = vec![NO_SLOT; bucket_rows * cells];

    // A step that writes nothing reads its slot from a cell that holds none, whatever length
    // the row agreed: the cells from `2 · drafts - 1` on.
    let mut chain_index = vec![0_u32; drafts * stride];
    for step in 0..drafts {
        for row in 0..bucket_rows {
            chain_index[step * stride + row] = (row * cells + 2 * drafts - 1) as u32;
        }
    }

    for row in 0..sequences {
        let (first, last) = (offset(row), offset(row + 1).min(tokens));
        let (page, _, written) = tables.get(row).unwrap_or(&empty);
        let work = row_work(columns, row);

        // The entry of the batch's token that the row's first proposal continues from, before
        // the length a verification agreed.
        let (base, first_pos_token) = if verify {
            let slot_base = row * stride_q;
            let real_len = (last - first).min(stride_q);
            let pad = stride_q - real_len;
            state_offsets[row] = slot_base as u32;
            if real_len > 0 {
                lens[row] = position(first + real_len - 1)? + 1 + pad as u32;
            }
            for ahead in 0..real_len {
                let dst = slot_base + ahead;
                next_rows[dst] = dst as u32;
                entry_rows[dst] = row as u32;
                entry_steps[dst] = ahead as u32;
                draft_slots[dst] = pool.slot(*page, written, position(first + ahead)?);
            }
            proposal_rows[row] = row as u32;

            ((real_len > 0).then_some(slot_base), first)
        } else {
            state_offsets[row] = first as u32;
            if last > first {
                lens[row] = position(last - 1)? + 1;
            }
            let entries =
                last_entry(rows, row, work.lookahead).map_or(0, |entry| entry + 1 - first);

            for token in first..first + entries {
                entry_steps[token] = 0;
                draft_slots[token] = pool.slot(*page, written, position(token)?);

                // The prompt's next token, the token the row samples, or the call's lookahead.
                if token + 1 < last {
                    next_ids[token] = columns.input_ids[token + 1].max(0) as u32;
                } else if rows.logits_rows.get(row).is_some_and(|logits| *logits >= 0) {
                    next_rows[token] = row as u32;
                } else {
                    next_ids[token] = work.lookahead.unwrap_or(0).min(vocabulary - 1);
                }
            }
            (
                (entries > 0).then(|| first + entries - 1),
                first + entries.saturating_sub(1),
            )
        };

        let Some(base) = base else {
            continue;
        };
        last_entries[row] = base as u32;
        let start = position(first_pos_token)?;

        for cell in 0..2 * drafts - 1 {
            chain_slots[row * cells + cell] = pool.slot(*page, written, start + cell as u32 + 1);
        }
        let proposals = work.proposals.min(drafts as u32) as usize;
        for step in 1..drafts {
            chain_positions[step * stride + row] = (start + step as u32) as i32;
            chain_lens[step * stride + row] = start + step as u32 + 1;

            // A row that proposes fewer drafts writes nothing past its own.
            if step < proposals {
                chain_index[step * stride + row] = (row * cells + step - 1) as u32;
            }
        }
    }
    state_offsets[sequences..].fill(state_end);

    for row in 0..bucket_rows {
        let (page, read, _) = tables.get(row).unwrap_or(&empty);
        pool.row(*page, read, layout.pages() as u32, &mut pages);
    }

    let mut chain_offsets: Vec<u32> = (0..=sequences as u32).collect();
    chain_offsets.resize(bucket_rows + 1, sequences as u32);

    layout.put(block, Column::NextIds, &next_ids)?;
    layout.put(block, Column::NextRows, &next_rows)?;
    layout.put(block, Column::EntryRows, &entry_rows)?;
    layout.put(block, Column::EntrySteps, &entry_steps)?;
    layout.put(block, Column::DraftSlots, &draft_slots)?;
    layout.put(block, Column::NoSlots, &vec![NO_SLOT; bucket_tokens])?;
    layout.put(
        block,
        Column::TokenCap,
        &vec![vocabulary - 1; bucket_tokens],
    )?;
    layout.put(block, Column::StateOffsets, &state_offsets)?;
    layout.put(block, Column::DraftLens, &lens)?;
    layout.put(block, Column::DraftTables, &pages)?;
    layout.put(block, Column::LastEntries, &last_entries)?;
    layout.put(block, Column::ProposalRows, &proposal_rows)?;
    layout.put(block, Column::ChainPositions, &chain_positions)?;
    layout.put(block, Column::ChainLens, &chain_lens)?;
    layout.put(block, Column::ChainSlots, &chain_slots)?;
    layout.put(block, Column::ChainIndex, &chain_index)?;
    layout.put(block, Column::ChainOffsets, &chain_offsets)?;
    layout.put(block, Column::LiveRows, &[sequences as u32])
}

/// Fast path of [`fill_drafter`] reading directly from [`BlockTables`] without materializing
/// per-row `DraftTable` vectors or scanning the full `BTreeMap` on every step.
pub(crate) fn fill_drafter_fast(
    layout: &Layout,
    pool: &DraftPool,
    vocabulary: u32,
    columns: &Columns,
    tables: &BlockTables,
    bucket: &Bucket,
    block: &mut [u8],
) -> Result<()> {
    let class = u8::try_from(pool.group)
        .map_err(|_| Error::Invalid(format!("draft group {} names no class", pool.group)))?;
    let drafts = layout.drafts();
    let rows = &columns.rows;
    let verify = rows.calls.iter().any(verifying);
    let (bucket_rows, bucket_tokens) = (bucket.rows as usize, bucket.tokens as usize);
    let (sequences, tokens) = (rows.rows(), rows.tokens());

    if sequences > bucket_rows || tokens > bucket_tokens || bucket_rows > layout.rows() {
        return Err(Error::Invalid(format!(
            "a batch of {sequences} rows and {tokens} tokens does not fit the drafter's bucket \
             {bucket}"
        )));
    }
    let position = |token: usize| -> Result<u32> {
        let stated = rows.positions.get(token).copied().unwrap_or(0);

        u32::try_from(stated).map_err(|_| {
            Error::Invalid(format!(
                "token {token} states the position {stated}, which the draft cache holds no \
                 entry for"
            ))
        })
    };
    let offset = |index: usize| {
        rows.query_offsets
            .get(index)
            .map_or(0, |at| (*at).max(0) as usize)
    };
    let slot_of = |row: usize| -> Option<u32> {
        columns
            .slots
            .get(row)
            .copied()
            .and_then(|held| u32::try_from(held).ok())
            .filter(|slot| *slot > 0)
    };
    let slot_write = |slot: Option<u32>, pos: u32| -> Result<u32> {
        match slot {
            Some(slot) => pool.slot_from_tables(tables, slot, class, pos),
            None => Ok(NO_SLOT),
        }
    };

    {
        let token_rows = layout.slice_mut::<u32>(block, Column::TokenRows, bucket_tokens)?;
        for (i, dst) in token_rows.iter_mut().enumerate() {
            *dst = i as u32;
        }
    }

    // Initialize every drafter column directly in-place inside `block` (zero heap Vecs).
    let stride = layout.rows();
    let cells = 3 * drafts;
    layout
        .slice_mut::<u32>(block, Column::NextIds, bucket_tokens)?
        .fill(0);
    layout
        .slice_mut::<u32>(block, Column::NextRows, bucket_tokens)?
        .fill(NO_SLOT);
    layout
        .slice_mut::<u32>(block, Column::EntryRows, bucket_tokens)?
        .fill(NO_SLOT);
    layout
        .slice_mut::<u32>(block, Column::EntrySteps, bucket_tokens)?
        .fill(1);
    layout
        .slice_mut::<u32>(block, Column::DraftSlots, bucket_tokens)?
        .fill(NO_SLOT);
    layout
        .slice_mut::<u32>(block, Column::NoSlots, bucket_tokens)?
        .fill(NO_SLOT);
    layout
        .slice_mut::<u32>(block, Column::TokenCap, bucket_tokens)?
        .fill(vocabulary - 1);
    let stride_q = drafts + 1;
    let state_end = if verify {
        (sequences * stride_q) as u32
    } else {
        tokens as u32
    };
    layout
        .slice_mut::<u32>(block, Column::StateOffsets, bucket_rows + 1)?
        .fill(state_end);
    layout
        .slice_mut::<u32>(block, Column::DraftLens, bucket_rows)?
        .fill(0);
    layout
        .slice_mut::<u32>(block, Column::LastEntries, bucket_rows)?
        .fill(0);
    layout
        .slice_mut::<u32>(block, Column::ProposalRows, bucket_rows)?
        .fill(NO_SLOT);
    layout
        .slice_mut::<i32>(block, Column::ChainPositions, drafts * stride)?
        .fill(0);
    layout
        .slice_mut::<u32>(block, Column::ChainLens, drafts * stride)?
        .fill(0);
    layout
        .slice_mut::<u32>(block, Column::ChainSlots, bucket_rows * cells)?
        .fill(NO_SLOT);
    {
        let chain_index = layout.slice_mut::<u32>(block, Column::ChainIndex, drafts * stride)?;
        chain_index.fill(0);
        for step in 0..drafts {
            for row in 0..bucket_rows {
                chain_index[step * stride + row] = (row * cells + 2 * drafts - 1) as u32;
            }
        }
    }
    {
        let chain_offsets =
            layout.slice_mut::<u32>(block, Column::ChainOffsets, bucket_rows + 1)?;
        for (row, dst) in chain_offsets[..=sequences].iter_mut().enumerate() {
            *dst = row as u32;
        }
        chain_offsets[sequences + 1..].fill(sequences as u32);
    }
    layout.slice_mut::<u32>(block, Column::LiveRows, 1)?[0] = sequences as u32;

    let next_ids_off = layout.offset(Column::NextIds) as usize;
    let next_rows_off = layout.offset(Column::NextRows) as usize;
    let entry_rows_off = layout.offset(Column::EntryRows) as usize;
    let entry_steps_off = layout.offset(Column::EntrySteps) as usize;
    let draft_slots_off = layout.offset(Column::DraftSlots) as usize;
    let state_offsets_off = layout.offset(Column::StateOffsets) as usize;
    let draft_lens_off = layout.offset(Column::DraftLens) as usize;
    let last_entries_off = layout.offset(Column::LastEntries) as usize;
    let proposal_rows_off = layout.offset(Column::ProposalRows) as usize;
    let chain_pos_off = layout.offset(Column::ChainPositions) as usize;
    let chain_lens_off = layout.offset(Column::ChainLens) as usize;
    let chain_slots_off = layout.offset(Column::ChainSlots) as usize;
    let chain_index_off = layout.offset(Column::ChainIndex) as usize;

    let write_u32 = |block: &mut [u8], base: usize, idx: usize, val: u32| {
        let off = base + idx * 4;
        block[off..off + 4].copy_from_slice(&val.to_ne_bytes());
    };
    let write_i32 = |block: &mut [u8], base: usize, idx: usize, val: i32| {
        let off = base + idx * 4;
        block[off..off + 4].copy_from_slice(&val.to_ne_bytes());
    };

    // Advance a linear cursor across `rows.calls` instead of an O(R^2) scan per row.
    let mut call_cursor = 0_usize;
    for row in 0..sequences {
        let (first, last) = (offset(row), offset(row + 1).min(tokens));
        let slot = slot_of(row);
        while call_cursor < rows.calls.len()
            && (rows.calls[call_cursor].rows.end as usize) < row + 1
        {
            call_cursor += 1;
        }
        let work = if call_cursor < rows.calls.len()
            && rows.calls[call_cursor].rows.end as usize == row + 1
        {
            columns.drafts.get(call_cursor).copied().unwrap_or_default()
        } else {
            row_work(columns, row)
        };

        let (base, first_pos_token) = if verify {
            let slot_base = row * stride_q;
            let real_len = (last - first).min(stride_q);
            let pad = stride_q - real_len;
            write_u32(block, state_offsets_off, row, slot_base as u32);
            if real_len > 0 {
                write_u32(
                    block,
                    draft_lens_off,
                    row,
                    position(first + real_len - 1)? + 1 + pad as u32,
                );
            }
            for ahead in 0..real_len {
                let dst = slot_base + ahead;
                write_u32(block, next_rows_off, dst, dst as u32);
                write_u32(block, entry_rows_off, dst, row as u32);
                write_u32(block, entry_steps_off, dst, ahead as u32);
                let ds = slot_write(slot, position(first + ahead)?)?;
                write_u32(block, draft_slots_off, dst, ds);
            }
            write_u32(block, proposal_rows_off, row, row as u32);

            ((real_len > 0).then_some(slot_base), first)
        } else {
            write_u32(block, state_offsets_off, row, first as u32);
            if last > first {
                write_u32(block, draft_lens_off, row, position(last - 1)? + 1);
            }
            let entries =
                last_entry(rows, row, work.lookahead).map_or(0, |entry| entry + 1 - first);

            for token in first..first + entries {
                write_u32(block, entry_steps_off, token, 0);
                let ds = slot_write(slot, position(token)?)?;
                write_u32(block, draft_slots_off, token, ds);

                if token + 1 < last {
                    write_u32(
                        block,
                        next_ids_off,
                        token,
                        columns.input_ids[token + 1].max(0) as u32,
                    );
                } else if rows.logits_rows.get(row).is_some_and(|logits| *logits >= 0) {
                    write_u32(block, next_rows_off, token, row as u32);
                } else {
                    write_u32(
                        block,
                        next_ids_off,
                        token,
                        work.lookahead.unwrap_or(0).min(vocabulary - 1),
                    );
                }
            }
            (
                (entries > 0).then(|| first + entries - 1),
                first + entries.saturating_sub(1),
            )
        };

        let Some(base) = base else {
            continue;
        };
        write_u32(block, last_entries_off, row, base as u32);
        let start = position(first_pos_token)?;

        for cell in 0..2 * drafts - 1 {
            let cs = slot_write(slot, start + cell as u32 + 1)?;
            write_u32(block, chain_slots_off, row * cells + cell, cs);
        }
        let proposals = work.proposals.min(drafts as u32) as usize;
        for step in 1..drafts {
            write_i32(
                block,
                chain_pos_off,
                step * stride + row,
                (start + step as u32) as i32,
            );
            write_u32(
                block,
                chain_lens_off,
                step * stride + row,
                start + step as u32 + 1,
            );

            if step < proposals {
                write_u32(
                    block,
                    chain_index_off,
                    step * stride + row,
                    (row * cells + step - 1) as u32,
                );
            }
        }
    }

    // Fill `Column::DraftTables` directly in place from `tables.dense_runs` (zero heap Vecs,
    // zero divisions).
    let width = layout.pages();
    let draft_out = layout.slice_mut::<u32>(block, Column::DraftTables, bucket_rows * width)?;
    for row in 0..sequences {
        let dst = &mut draft_out[row * width..(row + 1) * width];
        match slot_of(row) {
            Some(slot) => pool.write_row_dense(slot, tables.dense_runs(slot, class), width, dst)?,
            None => pool.write_row_dense(0, &[], width, dst)?,
        }
    }
    if sequences < bucket_rows {
        let first_pad = sequences * width;
        pool.write_row_dense(0, &[], width, &mut draft_out[first_pad..first_pad + width])?;
        for row in (sequences + 1)..bucket_rows {
            let dst_start = row * width;
            draft_out.copy_within(first_pad..first_pad + width, dst_start);
        }
    }
    Ok(())
}

/// Gives each call of `batch` the drafts its row proposed: `proposals` are the drafter's
/// outputs, one `[rows]` U32 tensor per chained step, read under the installed context.
///
/// Zero-copy proposal decoding reading proposal rows directly from pinned host slices.
pub(crate) fn propose_slices(
    batch: &Batch,
    vocabulary: u32,
    steps: &[&[u32]],
    calls: &mut [CallOutput],
) -> Result<()> {
    let columns = &batch.columns;

    for (index, (call, output)) in columns.rows.calls.iter().zip(calls).enumerate() {
        let work = columns.drafts.get(index).copied().unwrap_or_default();
        let Some(row) = (call.rows.end as usize).checked_sub(1) else {
            continue;
        };

        let continues = verifying(call) || last_entry(&columns.rows, row, work.lookahead).is_some();
        if output.status != CallStatus::Ok || !continues {
            continue;
        }

        for step in steps.iter().take(work.proposals as usize) {
            let token = *step.get(row).ok_or_else(|| {
                Error::Invariant(format!(
                    "the drafter proposed for {} rows and the batch holds row {row}",
                    step.len()
                ))
            })?;
            if token >= vocabulary {
                break;
            }
            output.draft_token_ids.push(token);
        }
    }
    Ok(())
}

impl StepRunner {
    /// Prepares the inputs of a paired forward of `batch`, a verification of `bucket` the
    /// runner serves next (module documentation, paired verifications): the step's own columns
    /// over `tables`, with an inert commit table and, for a model that keeps a recurrent state,
    /// each state row's state read from its live block through a copy into the block of its
    /// last token's state ([`columns::paired_state`]). A call one of whose tokens names a cache
    /// entry that is missing or read-only has no paired forward: the graphs are told so
    /// (`Graphs::unpaired`).
    ///
    /// # Errors
    ///
    /// As [`Runner::prepare_inputs`](crate::runner::Runner::prepare_inputs).
    pub(super) fn prepare_paired_verification(
        &mut self,
        batch: &Batch,
        bucket: Bucket,
        tables: &BlockTables,
    ) -> Result<Bucket> {
        let (mapping, refused) = self.slot_mapping(batch, tables)?;
        if let Some((_, reason)) = refused.first() {
            self.paired.set(false);
            self.graphs
                .unpaired(&bucket, format!("batch {}: {reason}", batch.id.0));
            return Ok(bucket);
        }
        self.fill_inputs(batch, &bucket, tables, &mapping, None)?;

        // A paired forward commits nothing: the slots' state is the serving requests'.
        let calls = batch.columns.rows.calls.len();
        let inert = batch_columns::commit_table(
            &batch_columns::inert_commit(calls),
            calls,
            self.layout.rows(),
        )?;
        self.layout.put(&mut self.inputs, Column::Commit, &inert)?;

        if let Some(class) = self.config.state_class {
            columns::paired_state(
                &self.layout,
                tables,
                (class, self.config.state_frames as usize),
                &batch.columns,
                &bucket,
                &mut self.inputs,
            )?;
        }
        self.write_inputs(&bucket)?;
        self.verification.set(true);
        Ok(bucket)
    }

    /// Copies the recurrent state of each state row's live block, a block of the views
    /// `views.0`, into the block a paired forward advances in its place, a block of `views.1`
    /// (`columns::paired_state`, `columns::scratch_state`): what each side's forward begins
    /// with. A verification advances a block of the cache's own views; a decode or a prompt one
    /// of the scratch set's.
    pub(super) fn copy_paired_state(
        &self,
        (from, into): (&StateViews, &StateViews),
        rows: usize,
    ) -> Result<()> {
        let frames = self.config.state_frames as usize;
        let live = self.column(Column::LiveFrames, (rows, frames))?;
        let advanced = self.column(Column::AdvancedFrames, (rows, frames))?;

        // Each field spans as many frames of a block as its state holds; a row on no block
        // names no frame, which the gather reads as zero and the scatter skips. Cache the
        // flattened index vectors by unique frame count `held` so recurrent layers sharing a
        // field width reuse one gather/cast instead of re-emitting copy_strided per layer.
        let fields = crate::memory::context::state_layers(&self.model.contexts());
        let mut indices: std::collections::BTreeMap<usize, (Tensor, Tensor)> =
            std::collections::BTreeMap::new();
        let views = from.iter().flatten().zip(into.iter().flatten());
        for ((source, target), field) in views.zip(fields.iter().flatten()) {
            let held = field_frames(source, field);
            let (read, written) = match indices.entry(held) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let read = live
                        .narrow(1, 0, held)?
                        .contiguous()?
                        .flatten_all()?
                        .view(DType::I32)?;
                    let written = advanced
                        .narrow(1, 0, held)?
                        .contiguous()?
                        .flatten_all()?
                        .view(DType::I32)?;
                    entry.insert((read, written))
                }
            };
            functional::copy_rows_(target, written, source, read)?;
        }
        Ok(())
    }

    /// The speculation of a runner whose buckets verify or draft.
    fn speculating(&self) -> Result<&Speculation> {
        self.speculation.as_ref().ok_or_else(|| {
            Error::Invariant(
                "a verification or drafter bucket of a runner that speculates nothing".into(),
            )
        })
    }

    /// The forward of a verification bucket (module documentation). Its outputs are kept, in
    /// the order `output` states for a verification.
    pub(super) fn forward_verification(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let speculation = self.speculating()?;
        let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
        let drafts = speculation.drafts as usize;

        // ---- The model: each token an attention row, each verification a state row ----

        // A paired forward begins from the live state, copied into the block it advances.
        let paired = self.verification.get();
        if let Some(views) = self.state.as_ref().filter(|_| paired) {
            self.copy_paired_state((views, views), rows)?;
        }

        let slots = self.column(Column::Slots, tokens)?;
        // One page-table row per sequence (not per token) so grouped-Q trtllm-gen generation FMHA
        // attends all `drafts + 1` query tokens of each sequence in a single KV cache pass.
        let pages = self.verified_pages(&self.column(Column::TableRows, rows)?)?;
        let ids = self.column(Column::InputIds, tokens)?;

        // A model that reads token ids reads the two ids before each token: its request's
        // context, which the slot keeps and each token row gathers, then its own tokens.
        let contexts = match self.slots.context() {
            Some(table) => {
                let gathered = table.index_select(&self.column(Column::SlotRows, tokens)?, 0)?;
                let index = self.column(Column::TokenContext, (tokens, table.dim(1)?))?;

                Some(history_ids(&gathered, &ids, &index)?)
            }
            None => None,
        };

        // A verification's state rows are its calls, whose rows of the slot state the state
        // slots name, and whose blocks the state columns name: the live block, the checkpoint's,
        // and the block of the state after each token.
        let state_slots = self.column(Column::StateSlots, rows)?;
        let stateful = self.state.is_some();
        let state_column = |column: Column, extent: usize| -> Result<Option<Tensor>> {
            match stateful {
                true => Ok(Some(self.column(column, extent)?)),
                false => Ok(None),
            }
        };

        let batch = TokenBatch {
            token_ids: contexts.as_ref().map(|_| ids.clone()),
            token_history: contexts.clone(),
            positions: self.column(Column::Positions, tokens)?,
            slot_mapping: self.column(Column::SlotMapping, tokens)?,
            seq_lens: self.column(Column::SeqLens, rows)?,
            query_offsets: self.column(Column::QueryOffsets, rows + 1)?,
            logits_rows: self.column(Column::LogitsRows, tokens)?,
            decode: true,
            page_size: self.config.page_size,
            num_tokens: bucket.tokens,
            max_kv_len: self.config.max_kv_len,
            draft_lens: None,
            rope_positions: None,
            image_rows: None,
            live_tokens: Some(self.column(Column::LiveTokens, 1)?),
            state_offsets: match stateful {
                true => Some(self.column(Column::StateOffsets, rows + 1)?),
                false => None,
            },
            state_lens: match stateful {
                true => Some(self.column(Column::StateLens, rows)?),
                false => None,
            },
            state_blocks: state_column(Column::StateBlocks, rows)?,
            checkpoints: state_column(Column::Checkpoints, rows)?,
            checkpoint_blocks: state_column(Column::CheckpointBlocks, rows)?,
            token_blocks: state_column(Column::TokenBlocks, tokens)?,
        };
        batch.check()?;

        let state = self.state.as_ref();

        // ---- The selection of the token after every token ----

        let parameters = self.column(Column::Parameters, (tokens, PARAMETER_COLUMNS as usize))?;
        let adjustments = self.column(Column::Adjustments, (tokens, 2))?;
        let bans = self.slots.bans().narrow(0, 0, tokens)?;
        let extras = self.column(Column::Extras, (tokens, drafts))?;
        let draws = match bucket.mode.greedy {
            true => None,
            false => Some(self.column(Column::Draws, tokens)?),
        };

        // The selection of every token from its logits keeps what it chose, its validity and
        // the chosen tokens' scores.
        let choose = |logits: &Tensor| -> Result<(Tensor, Option<Tensor>, Vec<Tensor>)> {
            let (chosen, valid) = self.select_logits(
                logits,
                &slots,
                &parameters,
                draws.as_ref(),
                &adjustments,
                &bans,
                Some(&extras),
            )?;
            let scores = self.score_logits(logits, &chosen)?;
            Ok((chosen, valid, scores))
        };

        // A model that computes its step whole chooses every token in its own forward, through
        // the selection; any other runs its layers and its head here.
        let mut selection = None;
        let mut failure = None;
        let mut select = |logits: &Tensor| -> nn::Result<Tensor> {
            match choose(logits) {
                Ok((chosen, valid, scores)) => {
                    selection = Some((chosen.clone(), valid, scores));
                    Ok(chosen)
                }
                Err(error) => {
                    let refusal = nn::Error::Unsupported(format!("selecting tokens: {error}"));
                    failure = Some(error);
                    Err(refusal)
                }
            }
        };
        let sampling_param = if draws.is_none() {
            parameters.narrow(1, 0, 0)?
        } else {
            parameters.clone()
        };
        let (hidden, direct) = match self.model.step(
            &batch,
            (&ids, &batch.logits_rows, &sampling_param),
            (&pages, state, None),
            &mut select,
        ) {
            Ok((hidden, chosen)) => (Ok(hidden), Some(chosen)),
            Err(error) => (Err(error), None),
        };
        if let Some(error) = failure {
            return Err(error);
        }
        let hidden = hidden?;
        let (chosen, valid, scores) = match (selection, direct) {
            (Some(selected), _) => selected,
            (None, Some(chosen)) => {
                let valid = draws
                    .as_ref()
                    .map(|_| self.column(Column::Valid, tokens))
                    .transpose()?;
                (chosen, valid, Vec::new())
            }
            _ => {
                return Err(Error::Invariant(format!(
                    "bucket {bucket}'s verification chose no tokens"
                )));
            }
        };

        // ---- The acceptance, and the recurrent state after the accepted prefix ----

        let (agreed, last) = self.model.accept(
            &chosen,
            &self.column(Column::Drafts, tokens)?,
            &self.column(Column::Windows, (rows, drafts + 1))?,
            &self.column(Column::Firsts, rows)?,
        )?;

        if let Some(views) = self.state.as_ref().filter(|_| !paired) {
            // A request's live block takes the state its verification left after the last
            // token it accepted: each field's frames, from the block of `last` into the live
            // block. A row on no slot names no frame, which the gather reads as zero and the
            // placement skips (`NO_SLOT` read as I32 is negative).
            //
            // The frames are placed one program per frame and block of its elements
            // (`place_rows_`): the live frames are distinct, and a scatter along the frame axis
            // traverses the rows' thousands of frames one after another in each of a frame's few
            // element blocks, which took 1.6 ms a field of Qwen3.6-35B-A3B at 128 rows on GB200.
            let frames = self.config.state_frames as usize;
            let read = self
                .column(Column::TokenFrames, (tokens, frames))?
                .index_select(&last, 0)?;
            let written = self.column(Column::StateFrames, (rows, frames))?;
            let fields = crate::memory::context::state_layers(&self.model.contexts());
            let mut indices: std::collections::BTreeMap<usize, (Tensor, Tensor)> =
                std::collections::BTreeMap::new();
            for (view, field) in views.iter().flatten().zip(fields.iter().flatten()) {
                let held = field_frames(view, field);
                let (from, into) = match indices.entry(held) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let from = read
                            .narrow(1, 0, held)?
                            .contiguous()?
                            .flatten_all()?
                            .view(DType::I32)?;
                        let into = written
                            .narrow(1, 0, held)?
                            .contiguous()?
                            .flatten_all()?
                            .view(DType::I32)?;
                        entry.insert((from, into))
                    }
                };
                functional::copy_rows_(view, into, view, from)?;
            }
        }

        // ---- The commit: each verification's row, then a count row per draft ----

        let counts = rows * drafts;
        let ones = self.column(Column::Valid, tokens)?;

        let tasks = Tensor::cat(
            &[
                &chosen.index_select(&last, 0)?,
                &self
                    .column(Column::DraftTokens, (rows, drafts))?
                    .flatten_all()?,
            ],
            0,
        )?;
        let counted = match &valid {
            Some(valid) => Tensor::cat(
                &[&valid.index_select(&last, 0)?, &ones.narrow(0, 0, counts)?],
                0,
            )?,
            None => ones.clone(),
        };

        // A draft counts when it lies before the length its row agreed.
        let accepted = self
            .column(Column::DraftSteps, (rows, drafts))?
            .broadcast_lt(&agreed.reshape((rows, 1))?)?
            .flatten_all()?
            .to_dtype(DType::I32)?;
        let active = Tensor::cat(&[&self.column(Column::Active, rows)?, &accepted], 0)?;

        // A verification advances by its agreed drafts and the sample after them.
        let span = agreed.view(DType::I32)?.add(&ones.narrow(0, 0, rows)?)?;
        let points = Tensor::cat(&[&span, &self.column(Column::Points, counts)?], 0)?;

        let table = self
            .column(Column::Commit, (COMMIT_FIELDS, self.layout.rows()))?
            .narrow(1, 0, tokens)?;
        let [future, predicates, logical, sampling, verified] = self.slots.committed()?;

        self.commit_tokens(
            &table,
            &tasks,
            &counted,
            &active,
            &self.column(Column::Continuation, tokens)?,
            &points,
            &future,
            &predicates,
            &logical,
            &sampling,
            &verified,
        )?;

        let call_slots = self.column(Column::CallSlots, rows)?;
        let logical = self.slots.logical().index_select(&call_slots, 0)?;
        let sampling = self.slots.sampling().index_select(&call_slots, 0)?;

        // ---- What each verification's slot continues from ----

        // Its next row follows the token its acceptance ends on: the two ids before that row
        // are the one before that token and the token itself, and the tokens of this step
        // that stand are the agreed drafts and the token before them.
        if let (Some(table), Some(contexts), false) = (self.slots.context(), &contexts, paired) {
            write_rows(table, &state_slots, &continued(contexts, &ids, &last)?)?;
        }

        // ---- What the drafter and the completion read ----

        let kept = &speculation.kept;
        let mut scores = scores.into_iter();
        let mut outputs = vec![kept.keep(Entry::Chosen, &chosen)?];

        for (entry, score) in [Entry::Logprobs, Entry::Ranks]
            .into_iter()
            .zip(scores.by_ref())
        {
            outputs.push(kept.keep(entry, &score)?);
        }
        outputs.push(kept.keep(Entry::Logical, &logical)?);
        outputs.push(kept.keep(Entry::Sampling, &sampling)?);
        for (entry, score) in [Entry::TopValues, Entry::TopIds].into_iter().zip(scores) {
            outputs.push(kept.keep(entry, &score)?);
        }
        if let Some(valid) = &valid {
            outputs.push(kept.keep(Entry::Valid, valid)?);
        }
        outputs.push(kept.keep(Entry::Agreed, &agreed)?);

        kept.keep(Entry::Hidden, &hidden)?;
        Ok(outputs)
    }

    /// The forward of the drafter's bucket (module documentation): `drafts` outputs, the
    /// proposal of each chained step for every row, `[rows]` U32.
    pub(super) fn forward_drafter(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let speculation = self.speculating()?;
        let drafter = self
            .model
            .has_drafter()
            .then_some(&*self.model)
            .ok_or(Error::State(
                "a speculating runner's model carries its drafter",
            ))?;
        let lent = speculation
            .draft
            .as_ref()
            .ok_or(Error::State("a speculating runner was lent no draft cache"))?;

        let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
        let drafts = speculation.drafts as usize;
        let kept = &speculation.kept;
        let cap = self.column(Column::TokenCap, tokens)?;

        let pages = Blocks {
            tables: self.column(Column::DraftTables, (rows, self.layout.pages()))?,
            ..lent.clone()
        };

        // ---- The entries ----

        // The token after each entry: the one the batch states, or the one its sampling row
        // chose, held to the vocabulary so a row that chose none embeds a token.
        let chosen = kept
            .tensor(Entry::Chosen)
            .index_select(&self.column(Column::NextRows, tokens)?, 0)?;
        let next = self
            .column(Column::NextIds, tokens)?
            .add(&chosen)?
            .minimum(&cap)?;

        // An entry of a verification is written up to the length its row agreed.
        let bound = kept
            .tensor(Entry::Agreed)
            .index_select(&self.column(Column::EntryRows, tokens)?, 0)?;
        let written = self.column(Column::EntrySteps, tokens)?.le(&bound)?;
        let slot_mapping = written.where_cond(
            &self.column(Column::DraftSlots, tokens)?,
            &self.column(Column::NoSlots, tokens)?,
        )?;

        let lens = self.column(Column::DraftLens, rows)?;
        let batch = TokenBatch {
            token_ids: None,
            token_history: None,
            positions: self.column(Column::Positions, tokens)?,
            slot_mapping,
            seq_lens: lens.clone(),
            query_offsets: self.column(Column::StateOffsets, rows + 1)?,
            logits_rows: lens,
            decode: bucket.is_verify_draft(),
            page_size: speculation.pool.page,
            num_tokens: bucket.tokens,
            max_kv_len: self.config.max_kv_len,
            draft_lens: None,
            rope_positions: None,
            image_rows: None,
            live_tokens: Some(self.column(Column::LiveTokens, 1)?),
            state_offsets: None,
            state_lens: None,
            state_blocks: None,
            checkpoints: None,
            checkpoint_blocks: None,
            token_blocks: None,
        };
        batch.check()?;

        let token_rows = self.column(Column::TokenRows, tokens)?;
        let draft = |batch: &TokenBatch,
                     ids: &Tensor,
                     hidden: &Tensor,
                     rows: Option<&Tensor>|
         -> Result<(Tensor, Tensor)> {
            let proposing = match rows {
                Some(rows) => rows.clone(),
                None => token_rows.narrow(0, 0, batch.rows())?,
            };
            let mut argmax = |logits: &Tensor| functional::argmax(logits);
            let (out, proposals) =
                drafter.draft_step(batch, (ids, hidden, &proposing), &pages, &mut argmax)?;
            Ok((out.index_select(&proposing, 0)?, proposals))
        };

        // ---- The proposals: the first from each row's last entry, then the chained steps ----

        let ahead = kept
            .tensor(Entry::Agreed)
            .index_select(&self.column(Column::ProposalRows, rows)?, 0)?;
        let ahead_positions = ahead.view(DType::I32)?;
        let last = self.column(Column::LastEntries, rows)?.add(&ahead)?;

        let (mut current, first) = {
            let hidden = kept.tensor(Entry::Hidden).narrow(0, 0, tokens)?;

            draft(&batch, &next, &hidden, Some(&last))?
        };

        let slots = self
            .column(Column::ChainSlots, (rows, 3 * drafts))?
            .flatten_all()?;
        let step_column = |column: Column, step: usize| -> Result<Tensor> {
            Ok(self
                .column(column, (drafts, self.layout.rows()))?
                .narrow(0, step, 1)?
                .squeeze(0)?
                .narrow(0, 0, rows)?)
        };

        let mut proposals: Vec<Tensor> = Vec::with_capacity(drafts);
        if drafts > 0 {
            proposals.push(first);
        }

        for step in 1..drafts {
            let previous = &proposals[step - 1];
            let lens = step_column(Column::ChainLens, step)?.add(&ahead)?;
            let index = step_column(Column::ChainIndex, step)?.add(&ahead)?;

            let batch = TokenBatch {
                token_ids: None,
                token_history: None,
                positions: step_column(Column::ChainPositions, step)?.add(&ahead_positions)?,
                slot_mapping: slots.index_select(&index, 0)?,
                seq_lens: lens.clone(),
                query_offsets: self.column(Column::ChainOffsets, rows + 1)?,
                logits_rows: lens,
                decode: true,
                page_size: speculation.pool.page,
                num_tokens: bucket.rows,
                max_kv_len: self.config.max_kv_len,
                draft_lens: None,
                rope_positions: None,
                image_rows: None,
                live_tokens: Some(self.column(Column::LiveRows, 1)?),
                state_offsets: None,
                state_lens: None,
                state_blocks: None,
                checkpoints: None,
                checkpoint_blocks: None,
                token_blocks: None,
            };

            // A row whose step before proposed no token embeds one all the same: its
            // proposals end there, where the completion reads them.
            let ids = previous.minimum(&cap.narrow(0, 0, rows)?)?;
            let (rows_out, proposed) = draft(&batch, &ids, &current, None)?;
            current = rows_out;
            proposals.push(proposed);
        }
        Ok(proposals)
    }
}

/// The frames of `view`, a field's view of the pool (`crate::runner::model::StateViews`), that
/// one state of `field` spans from its block's first: what a copy of the state between two
/// blocks moves.
pub(crate) fn field_frames(view: &Tensor, field: &crate::memory::context::StateField) -> usize {
    let elements: usize = field.dims.iter().product();
    let stride = view.dims().get(1).copied().unwrap_or(1).max(1);

    elements.div_ceil(stride)
}
