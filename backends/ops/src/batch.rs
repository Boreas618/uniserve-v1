//! The input values execution passes a model: the index columns of a causal batch
//! ([`ForwardBatch`]), and the plain values of a video pipeline's rules and media formats.
//!
//! Execution dispatches by model interface, never by concrete model: a causal language model is a
//! model package (`hlse::model::Model`), which the base serves over the contexts it declares,
//! with the index columns of [`ForwardBatch`], and a video pipeline is called by its functions'
//! names. Every call takes and returns tensors and small
//! plain values: no request identity, no sampling state, no pool slot, no context and no stream
//! crosses this boundary (`AGENTS.md`, Model Library Boundary). The execution context a call
//! computes under is the thread's, installed by execution around the call.
//!
//! ## What a method takes
//!
//! - **Inputs** are tensors execution lends: a batch's index columns ([`ForwardBatch`]), token
//!   ids, hidden rows, media. They are external tensors over a runner's buffers, at the same
//!   addresses from a graph's capture to each of its replays.
//! - **Results** are returned: the hidden rows and the logits of a causal language model are
//!   tensors of the context's allocator, valid until the next forward on the context.
//! - **Persistent state** is a destination: a request's contexts,
//!   which the base lends a forward over their blocks, a request's latents, and the product
//!   buffers a later stage of the
//!   pipeline reads (an encoder's rows, a decoder's raster and waveform, an image's features)
//!   are execution's memory, lent as external tensors that the model writes in place. These are
//!   the only tensors a method writes without having made them.
//! - **Host values** a forward needs beyond its tensors (positions, packing indices, schedule
//!   coefficients) are computed inside the method as CPU tensors from the plain values it is
//!   given and moved to the device with `to_device`; their shapes follow from the bucket's
//!   extents alone, so every request of one shape replays one captured graph.
//!
//! ## Index tensors
//!
//! Index tensors are `U32`: token ids, sequence lengths and offsets, logits rows, page tables,
//! expert ids. Where a `U32` column has a row that addresses nothing (a padding row's request
//! slot, an absent following token), that row holds [`NO_SLOT`]. Rotary positions are
//! coordinates, not indices, and are `I32`. Appended KV cache slots are flattened 64-bit indices
//! (`I64`, `-1` where a padding token writes no cache row). The recurrent state's page columns are
//! byte offsets into the device arena, `I64`, [`NO_PAGE`] where a row names no page.

use tensor::{DType, Tensor};

use crate::{Error, Result};

/// The entry of a slot column that addresses no slot: a padding token writes no cache row.
pub const NO_SLOT: u32 = u32::MAX;

/// The entry of a page column that names no page, `u64::MAX` (−1 as the I64 element the column
/// holds it in): a padding row reads and writes no recurrent state
/// (`hlse::context::NO_PAGE`).
pub const NO_PAGE: i64 = -1;

/// The index columns of one batch, as a model's modules read them.
///
/// Every tensor is a column the scheduler's batch stated and execution placed on the device; a
/// model never converts a host value into one of them. They are laid out exactly as the
/// attention and KV-write kernels read them, and live as long as the runner's batch buffers, so
/// a captured graph addresses them unchanged from capture to replay.
#[derive(Clone)]
pub struct ForwardBatch {
    /// `[tokens]` I32 rotary positions.
    pub positions: Tensor,
    /// `[rows]` U32 keys visible to each row's last query.
    pub seq_lens: Tensor,
    /// `[rows + 1]` U32: where each row's span of tokens begins, the batch's token count last. A
    /// prefill packs its rows, so a row's span is its queries; a decode lays row `r`'s span at `r
    /// · span()` ([`Self::span`]).
    pub query_offsets: Tensor,
    /// `[rows]` U32: the queries each row holds in this step, the first tokens of its span, at
    /// the positions `seq_lens[r] − queries[r] .. seq_lens[r]`; zero for a row of no tokens. A
    /// row laid out at a stride holds its next token and the tokens proposed after it, however
    /// many fewer than the span those are.
    pub queries: Tensor,
    /// `[rows]` U32 hidden rows whose logits are produced.
    pub logits_rows: Tensor,
    /// Whether this batch runs single-token decode (true) or multi-token prefill (false).
    pub decode: bool,
    /// Tokens per cache page.
    pub page_size: u32,
    /// Query tokens packed into this batch, including the padding a bucket appends.
    pub num_tokens: u32,
    /// The bound on keys any row of this batch reads: the attention kernel's reduction
    /// length.
    pub max_kv_len: u32,
    /// Staged content-keyed context fields and row marks lent to a step that reads a content
    /// context (`Context::content`); `None` when the step reads no content context.
    pub content: Option<ContentBatch>,
    /// `[1]` U32: the token rows of this batch that are live, when execution states them.
    ///
    /// A captured bucket is wider than the batch that fills it. A module that partitions work by
    /// token row needs to know which rows are real, and it cannot derive that from any shape.
    /// The value is on the device because it changes per replay of one captured graph.
    pub live_tokens: Option<Tensor>,
    /// `[tokens]` U32: the token id of each packed token, as the request's prompt states it (a
    /// vision row holds its placeholder's id), for a model whose layers read token ids beside
    /// the embeddings (the history the model states it reads), such as an n-gram hash
    /// embedding that hashes each token with the ones before it. `None` for every other model.
    pub token_ids: Option<Tensor>,
    /// `[rows, width]` U32: the `width` token ids before each row's first token, oldest first,
    /// the model's [`crate::family::TokenHistory::fill`] where the request has no earlier
    /// token, `width` being the model's [`crate::family::TokenHistory::width`]. Present exactly
    /// when `token_ids` is: a row's first tokens read ids the batch does not hold, which
    /// execution reads from the request's token ids as it reads positions. A verification
    /// batch may instead lend `[tokens, width]`, the ids before each packed token. It is an input,
    /// not state: nothing is kept, checkpointed or committed for it.
    pub token_history: Option<Tensor>,
    /// `[state rows + 1]` U32: the packed offsets of each **state row**'s tokens, for a batch of
    /// a model that declares an overwritten context, whose kernels advance one request's state
    /// over its consecutive tokens in order. The state rows are the batch's rows. The five state
    /// columns are present together, and absent for a batch of a model that declares no
    /// overwritten context.
    pub state_offsets: Option<Tensor>,
    /// `[state rows]` U32: the tokens each state row has seen, its new ones included.
    pub state_lens: Option<Tensor>,
    /// `[layer fields, state rows]` I64: for each layer field of the overwritten contexts (every
    /// field of every layer of each overwritten context, in declaration order) the byte offset in
    /// the device arena of each state row's page, which holds the request's state of that field:
    /// read for a row that continues and written with the state after its last token;
    /// [`NO_PAGE`] for a padding row, whose state is neither read nor written. The page columns
    /// carry `u64` offsets bit for bit in the tensor library's 64-bit integer element, as
    /// `hlse::context::Field::pages` states them to a kernel.
    pub state_pages: Option<Tensor>,
    /// `[state rows]` U32: the absolute token count after which each row's state is kept in its
    /// checkpoint page, a page boundary inside the row's tokens or at its end; zero for a row
    /// that keeps none.
    pub checkpoints: Option<Tensor>,
    /// `[layer fields, state rows]` I64: the byte offset of the page each row's checkpoint of
    /// each layer field is written into; [`NO_PAGE`] for a row that keeps none.
    pub checkpoint_pages: Option<Tensor>,
    /// `[layer fields, state tokens]` I64: in a batch laid out at a stride above one, the byte
    /// offset of the page of each layer field that receives the state after each token, from
    /// which the base takes the state after the last token that stands ([`NO_PAGE`] where none
    /// is kept); absent in every other batch.
    pub token_pages: Option<Tensor>,
    /// `[tokens]` I32: each token's parent among its row's tokens (`-1` for a root token),
    /// produced by `prepare_inputs` and lent to `Model::forward` as `Batch::parents`.
    pub parents: Option<Tensor>,
    /// `[2 + drafts, tokens]` F32: per-token sampling and acceptance Philox draws, then, for a
    /// deployment whose drafter draws its drafts, one draft draw a depth; produced by
    /// `prepare_inputs` and lent to `Model::forward` as `Batch::draws`.
    pub draws: Option<Tensor>,
    /// `[tokens]` U32: the token after each token where the step does not choose it: a staged
    /// token's next staged one, and after a staged row's last the prompt token after its chunk
    /// where the request holds it; [`NO_SLOT`] where the step chooses it (a row continued from
    /// the device, a prompt's last token). Produced by `prepare_inputs` and lent to
    /// `Model::forward` as `Batch::following`.
    pub following: Option<Tensor>,
    /// `[entries, vocabulary]` F32: the distributions the batch's proposed tokens were drawn
    /// from, as the request slots keep them between the step that proposed the tokens and the
    /// one that verifies them; the whole table, whatever rows the batch holds. Lent to
    /// `Model::forward` as `Batch::draft`; `None` where the deployment's verification reads no
    /// draft distribution.
    pub draft: Option<Tensor>,
    /// `[tokens]` I32: each token's row of `draft`, −1 for a token drawn from none. Produced by
    /// `prepare_inputs` and lent to `Model::forward` as `Batch::draft_rows`.
    pub draft_rows: Option<Tensor>,
}

/// Staged content-keyed context fields lent to a step (`ForwardBatch::content`): each declared
/// field tensor `[tokens, ...dims]` alongside the `[tokens, 1]` U8 mask naming rows that hold
/// content entries.
#[derive(Clone, Debug)]
pub struct ContentBatch {
    /// Declared `(field_name, tensor)` views narrowed to the batch's token count.
    pub fields: Vec<(String, Tensor)>,
    /// `[tokens, 1]` U8: one where a content entry was copied, zero elsewhere.
    pub marks: Tensor,
}

/// The queries of the rows of a batch whose rows hold their whole spans (a prefill, or a decode
/// of one token a row), from their offsets, `[rows + 1]` U32: `offsets[r + 1] − offsets[r]`, a
/// row past the batch's own holding none. Computed where the offsets are, so a captured step
/// derives them on the device.
///
/// # Errors
///
/// Offsets of no rows, or the device's refusal.
pub fn spans(offsets: &Tensor) -> Result<Tensor> {
    let rows = offsets.elem_count().checked_sub(1).ok_or_else(|| {
        Error::shape(
            "ForwardBatch",
            "offsets of no rows hold no spans".to_owned(),
        )
    })?;

    Ok(offsets
        .narrow(0, 1, rows)?
        .sub(&offsets.narrow(0, 0, rows)?)?)
}

impl ForwardBatch {
    /// The number of rows (sequences) of the batch.
    pub fn rows(&self) -> usize {
        self.seq_lens.elem_count()
    }

    /// The number of packed query tokens.
    pub fn tokens(&self) -> usize {
        self.num_tokens as usize
    }

    /// The tokens of every row's span in a batch laid out at one stride: a row's next token and
    /// the tokens proposed after it, row `r`'s span beginning at token `r · span`; zero for a
    /// prefill, whose rows' spans are packed by `query_offsets`. A kernel
    /// chooses its programs from it, and each row then computes its own `queries` on the device.
    pub fn span(&self) -> usize {
        match self.decode {
            true => self.tokens() / self.rows().max(1),
            false => 0,
        }
    }

    /// Checks the batch's own parts against each other: the shapes and element types a kernel
    /// reads by address.
    ///
    /// The index tensors are read by arithmetic inside a kernel, so a batch whose slot mapping
    /// is one entry short, whose offsets end at another token count or whose `max_kv_len` is
    /// shorter than a page reads the wrong pages with nothing to refuse it. The modules cannot
    /// see the batch's intent, only its parts, so the check is here; it is shapes and types only
    /// (reading the values would need the device), and it is the one place a batch is validated.
    ///
    /// `rows` is derived from `seq_lens`, so a batch that states the wrong number of sequences
    /// is caught by the two columns that must agree with it.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`], naming the column that disagrees.
    pub fn check(&self) -> Result<()> {
        const OWNER: &str = "ForwardBatch";

        if self.rows() == 0 || self.tokens() == 0 {
            return Err(Error::shape(
                OWNER,
                "a batch of no rows or no tokens has nothing to run".to_owned(),
            ));
        }
        if self.page_size == 0 {
            return Err(Error::shape(
                OWNER,
                "a page of zero tokens cannot be addressed".to_owned(),
            ));
        }
        if self.max_kv_len < self.page_size {
            return Err(Error::shape(
                OWNER,
                format!(
                    "a key bound of {} is shorter than the {} tokens of a page",
                    self.max_kv_len, self.page_size
                ),
            ));
        }

        let (rows, tokens) = (self.rows(), self.tokens());
        for (name, column, expected, dtype) in [
            ("positions", &self.positions, tokens, DType::I32),
            ("seq_lens", &self.seq_lens, rows, DType::U32),
            ("query_offsets", &self.query_offsets, rows + 1, DType::U32),
            ("queries", &self.queries, rows, DType::U32),
        ] {
            if column.elem_count() != expected {
                return Err(Error::shape(
                    OWNER,
                    format!(
                        "{name} is {} elements, {expected} expected for {rows} rows of {tokens} \
                         tokens",
                        column.elem_count()
                    ),
                ));
            }
            if column.dtype() != dtype {
                return Err(Error::shape(
                    OWNER,
                    format!(
                        "{name} is {}, not {}",
                        crate::abi::name(column.dtype()),
                        crate::abi::name(dtype)
                    ),
                ));
            }
        }

        // A row names one hidden row for its logits, and a step of one stride may name one for
        // every token of its spans, each choosing the token after it.
        let logits = rows * self.span().max(1);
        if self.logits_rows.elem_count() > logits || self.logits_rows.dtype() != DType::U32 {
            return Err(Error::shape(
                OWNER,
                format!(
                    "logits_rows is {} {} elements, at most {logits} u32 for {rows} rows of span \
                     {}",
                    self.logits_rows.elem_count(),
                    crate::abi::name(self.logits_rows.dtype()),
                    self.span()
                ),
            ));
        }

        // A decode lays its rows out at one stride: the bucket's tokens are whole spans.
        if self.decode && !tokens.is_multiple_of(rows) {
            return Err(Error::shape(
                OWNER,
                format!("a decode of {rows} rows lays {tokens} tokens out in no whole spans"),
            ));
        }

        if let Some(following) = &self.following
            && (following.elem_count() != tokens || following.dtype() != DType::U32)
        {
            return Err(Error::shape(
                OWNER,
                format!(
                    "following is {} {} elements, {tokens} u32 expected",
                    following.elem_count(),
                    crate::abi::name(following.dtype())
                ),
            ));
        }

        if let Some(rows) = &self.draft_rows
            && (rows.elem_count() != tokens || rows.dtype() != DType::I32)
        {
            return Err(Error::shape(
                OWNER,
                format!(
                    "draft_rows is {} {} elements, {tokens} i32 expected",
                    rows.elem_count(),
                    crate::abi::name(rows.dtype())
                ),
            ));
        }
        if let Some(draft) = &self.draft
            && (draft.dims().len() != 2 || draft.dtype() != DType::F32)
        {
            return Err(Error::shape(
                OWNER,
                format!(
                    "draft is {} {:?}, f32 [entries, vocabulary] expected",
                    crate::abi::name(draft.dtype()),
                    draft.dims()
                ),
            ));
        }

        if let Some(live) = &self.live_tokens
            && (live.elem_count() != 1 || live.dtype() != DType::U32)
        {
            return Err(Error::shape(
                OWNER,
                format!(
                    "live_tokens is {} {} elements, one u32 expected",
                    live.elem_count(),
                    crate::abi::name(live.dtype())
                ),
            ));
        }

        if let Some(parents) = &self.parents
            && (parents.elem_count() != tokens || parents.dtype() != DType::I32)
        {
            return Err(Error::shape(
                OWNER,
                format!(
                    "parents is {} {} elements, {tokens} i32 expected",
                    parents.elem_count(),
                    crate::abi::name(parents.dtype())
                ),
            ));
        }

        if let Some(draws) = &self.draws
            && (!matches!(draws.dims(), &[rows_drawn, cols] if rows_drawn >= 2 && cols == tokens)
                || draws.dtype() != DType::F32)
        {
            return Err(Error::shape(
                OWNER,
                format!(
                    "draws is {} {:?}, f32 [>=2, {tokens}] expected",
                    crate::abi::name(draws.dtype()),
                    draws.dims()
                ),
            ));
        }

        if let Some(content) = &self.content {
            if content.marks.dims() != [tokens, 1] || content.marks.dtype() != DType::U8 {
                return Err(Error::shape(
                    OWNER,
                    format!(
                        "content.marks is {} {:?}, u8 [{tokens}, 1] expected",
                        crate::abi::name(content.marks.dtype()),
                        content.marks.dims()
                    ),
                ));
            }
            for (name, field) in &content.fields {
                if field.dims().first().copied() != Some(tokens) {
                    return Err(Error::shape(
                        OWNER,
                        format!(
                            "content field `{name}` is {:?}, leading axis {tokens} expected",
                            field.dims()
                        ),
                    ));
                }
            }
        }

        self.check_state()?;

        match (&self.token_ids, &self.token_history) {
            (None, None) => {}
            (Some(ids), Some(history))
                if ids.dims() == [tokens]
                    && ids.dtype() == DType::U32
                    && matches!(history.dims(), &[held, width] if (held == rows || held == tokens) && width > 0)
                    && history.dtype() == DType::U32 => {}
            (ids, history) => {
                return Err(Error::shape(
                    OWNER,
                    format!(
                        "token_ids is {:?} and token_history {:?}: [{tokens}] u32 and \
                         [{rows}|{tokens}, width] u32 expected, both or neither",
                        ids.as_ref().map(Tensor::dims),
                        history.as_ref().map(Tensor::dims)
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The batch of rows `rows` of this one, a batch laid out at one stride (a decode or a
    /// verification, [`Self::span`]): what one part of a step cut into microbatches computes.
    ///
    /// The part's columns are views of this batch's, its tokens `rows.start · span ..
    /// rows.end · span`. What addresses tokens by their place in the batch is made the part's own:
    /// the query and state offsets begin at zero and end at the part's live tokens, the logits
    /// rows name the part's hidden rows (a row that names none, or a padding row's zero, names
    /// the part's first), and `live_tokens` holds the batch's live tokens that fall in the part.
    /// These are computed on the device, so a captured step derives them from each replay's
    /// columns.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] for a batch that is not laid out at one stride, rows outside it or none,
    /// or one that lends content; the device's refusal.
    pub fn part(&self, rows: std::ops::Range<usize>) -> Result<Self> {
        const OWNER: &str = "ForwardBatch";

        let span = self.span();
        if span == 0 || rows.is_empty() || rows.end > self.rows() {
            return Err(Error::shape(
                OWNER,
                format!(
                    "rows {rows:?} of a batch of {} rows at a stride of {span} tokens",
                    self.rows()
                ),
            ));
        }
        if self.content.is_some() {
            return Err(Error::shape(
                OWNER,
                "a batch that lends content is not cut into parts".to_owned(),
            ));
        }

        let (first, count) = (rows.start, rows.len());
        let (start, tokens) = (first * span, count * span);
        let device = self.seq_lens.device();
        let at = |value: usize| -> Result<Tensor> {
            let value = u32::try_from(value)
                .map_err(|_| Error::shape(OWNER, format!("token {value} past u32")))?;
            Ok(Tensor::full(value, 1, device)?)
        };
        let (begin, end) = (at(start)?, at(start + tokens)?);

        // Offsets begin at the part's first row's: the rows before it hold every token before
        // the part's first row, or the batch's live tokens when it lies past them.
        let offsets = |offsets: &Tensor| -> Result<Tensor> {
            let part = offsets.narrow(0, first, count + 1)?;
            Ok(part.broadcast_sub(&part.narrow(0, 0, 1)?)?)
        };

        // A hidden row of the batch at or past the part's first token, or the part's first for
        // one before it: the zero a padding row names, which its discarded sample reads.
        let hidden = |rows: &Tensor| -> Result<Tensor> {
            Ok(rows.broadcast_maximum(&begin)?.broadcast_sub(&begin)?)
        };
        let logits_rows = match self.logits_rows.elem_count() {
            per_token if per_token == self.tokens() => {
                hidden(&self.logits_rows.narrow(0, start, tokens)?)?
            }
            _ => hidden(&self.logits_rows.narrow(0, first, count)?)?,
        };

        let by_row = |column: &Option<Tensor>| -> Result<Option<Tensor>> {
            Ok(column
                .as_ref()
                .map(|column| column.narrow(0, first, count))
                .transpose()?)
        };
        let by_token = |column: &Option<Tensor>| -> Result<Option<Tensor>> {
            Ok(column
                .as_ref()
                .map(|column| column.narrow(0, start, tokens))
                .transpose()?)
        };
        // A page column holds a row per layer field: its part is the part's rows (or tokens) of
        // every layer field, so each layer field's row stays contiguous.
        let pages = |column: &Option<Tensor>, (from, length): (usize, usize)| {
            column
                .as_ref()
                .map(|column| column.narrow(1, from, length))
                .transpose()
        };

        let token_history = match &self.token_history {
            None => None,
            // Verification batches may supply `[tokens, width]` (one history row per packed token)
            // instead of `[rows, width]`; slice along the matching granularity.
            Some(history) if history.dims().first().copied() == Some(self.tokens()) => {
                Some(history.narrow(0, start, tokens)?)
            }
            Some(history) => Some(history.narrow(0, first, count)?),
        };

        Ok(Self {
            positions: self.positions.narrow(0, start, tokens)?,
            seq_lens: self.seq_lens.narrow(0, first, count)?,
            query_offsets: offsets(&self.query_offsets)?,
            queries: self.queries.narrow(0, first, count)?,
            logits_rows,
            decode: self.decode,
            page_size: self.page_size,
            num_tokens: u32::try_from(tokens)
                .map_err(|_| Error::shape(OWNER, format!("{tokens} tokens past u32")))?,
            max_kv_len: self.max_kv_len,
            content: None,
            live_tokens: self
                .live_tokens
                .as_ref()
                .map(|live| -> Result<Tensor> {
                    Ok(live
                        .broadcast_maximum(&begin)?
                        .broadcast_minimum(&end)?
                        .broadcast_sub(&begin)?)
                })
                .transpose()?,
            token_ids: by_token(&self.token_ids)?,
            token_history,
            state_offsets: self.state_offsets.as_ref().map(offsets).transpose()?,
            state_lens: by_row(&self.state_lens)?,
            state_pages: pages(&self.state_pages, (first, count))?,
            checkpoints: by_row(&self.checkpoints)?,
            checkpoint_pages: pages(&self.checkpoint_pages, (first, count))?,
            token_pages: pages(&self.token_pages, (start, tokens))?,
            parents: by_token(&self.parents)?,
            following: by_token(&self.following)?,
            // The table the rows' tokens name rows of is the batch's whole.
            draft: self.draft.clone(),
            draft_rows: by_token(&self.draft_rows)?,
            // `[2 + drafts, tokens]`: each draw's row, its part's tokens laid out whole.
            draws: self
                .draws
                .as_ref()
                .map(|draws| draws.narrow(1, start, tokens)?.contiguous())
                .transpose()?,
        })
    }

    /// Checks the state columns against each other: the five of the state rows present together,
    /// one U32 entry per state row each and the offsets one more, the two page columns
    /// `[layer fields, state rows]` I64 over the same layer fields, and the token pages, when
    /// present, `[layer fields, state tokens]` I64 over those layer fields too.
    fn check_state(&self) -> Result<()> {
        const OWNER: &str = "ForwardBatch";

        let fields = match (
            &self.state_offsets,
            &self.state_lens,
            &self.state_pages,
            &self.checkpoints,
            &self.checkpoint_pages,
        ) {
            (None, None, None, None, None) => {
                return match &self.token_pages {
                    None => Ok(()),
                    Some(_) => Err(Error::shape(
                        OWNER,
                        "token pages without the state rows they belong to".to_owned(),
                    )),
                };
            }
            (Some(offsets), Some(lens), Some(pages), Some(checkpoints), Some(kept)) => {
                let rows = lens.elem_count();
                for (name, column, expected) in [
                    ("state_offsets", offsets, rows + 1),
                    ("checkpoints", checkpoints, rows),
                    ("state_lens", lens, rows),
                ] {
                    if column.elem_count() != expected || column.dtype() != DType::U32 {
                        return Err(Error::shape(
                            OWNER,
                            format!(
                                "{name} is {} {} elements, {expected} u32 expected for {rows} \
                                 state rows",
                                column.elem_count(),
                                crate::abi::name(column.dtype())
                            ),
                        ));
                    }
                }

                let fields = pages.dims().first().copied().unwrap_or(0);
                for (name, column) in [("state_pages", pages), ("checkpoint_pages", kept)] {
                    if column.dims() != [fields, rows] || column.dtype() != DType::I64 {
                        return Err(Error::shape(
                            OWNER,
                            format!(
                                "{name} is {:?} {}, [{fields}, {rows}] i64 expected for {rows} \
                                 state rows",
                                column.dims(),
                                crate::abi::name(column.dtype())
                            ),
                        ));
                    }
                }
                fields
            }
            _ => {
                return Err(Error::shape(
                    OWNER,
                    "state_offsets, state_lens, state_pages, checkpoints and checkpoint_pages \
                     are present together"
                        .to_owned(),
                ));
            }
        };

        match &self.token_pages {
            None => Ok(()),
            Some(pages)
                if pages.rank() == 2
                    && pages.dims()[0] == fields
                    && pages.dtype() == DType::I64 =>
            {
                Ok(())
            }
            Some(pages) => Err(Error::shape(
                OWNER,
                format!(
                    "token pages of {:?} {}: [{fields}, tokens] i64 expected, one page a layer \
                     field and token of the state rows",
                    pages.dims(),
                    crate::abi::name(pages.dtype())
                ),
            )),
        }
    }
}

/// The rows of one expert-parallel exchange, as execution lends them to the forward of a model
/// whose routed experts are split across ranks: what the expert axis's dispatch and combine
/// (`collective::dispatch`, `collective::combine`) move rows through.
///
/// A token routed to another rank's expert travels there. The base owns the transport (its
/// buffers, its ordering, its state, `crate::moe::exchange`); execution creates it once per device
/// and group and sets it on the execution context of the forward, so no value here holds it. What a model reads are the
/// tensors the transport wrote and the extents of the layout they are in. `ranks × rank_rows`
/// rows exist, and `live` states how many of them the running step holds, which the ranks agree
/// on the device.
#[derive(Clone)]
pub struct ExpertExchange {
    /// Ranks in the expert-parallel group; the leading axis of the received layout.
    pub ranks: u32,
    /// Leading ranks of the group that hold no experts.
    pub attention: u32,
    /// Rows of one rank's block of the received tensors: the most one rank may exchange in a
    /// step, which execution sizes the transport for.
    pub rank_rows: u32,
    /// Rows per rank the expert work of this forward is shaped for: the step's graph holds at
    /// most this many, so the received tensors are read to `ranks * step_rows` rows. At most
    /// `rank_rows`.
    pub step_rows: u32,
    /// Multiprocessors of the device the exchange runs on, which the exchange's kernels are
    /// compiled for (`crate::moe::ExchangeArgs::multiprocessors`).
    pub multiprocessors: u32,
    /// Experts in the router's vocabulary: the slots a route names, which the ranks' windows
    /// divide.
    pub experts: u32,
    /// `[ranks * rank_rows, hidden]` in the activation element type: the dispatched activations.
    pub states: Tensor,
    /// Optional `[ranks * rank_rows, hidden]` `F8E4M3` alias over the leading bytes of `states`
    /// for native MXFP8 dispatch; `None` when the transport does not expose quantized dispatch.
    pub codes: Option<Tensor>,
    /// Optional `[ranks * rank_rows, hidden / 32]` `F8E8M0` block scales for native MXFP8
    /// dispatch; `None` when the transport does not expose quantized dispatch.
    pub scales: Option<Tensor>,
    /// `[ranks * rank_rows, top]` U32: the experts each received row is routed to.
    pub ids: Tensor,
    /// `[ranks * rank_rows, top]` F32: the router weights of each received row.
    pub weights: Tensor,
    /// `[ranks * rank_rows, hidden]` in the activation element type: where this rank's experts
    /// leave each received row's sum, for the combine to return.
    pub combined: Tensor,
    /// `[1]` U32: the leading rows of these tensors the running step holds.
    pub live: Tensor,
    /// This rank holds no experts: it sends routes and takes sums back, and receives none.
    pub source_only: bool,
}

impl ExpertExchange {
    /// A launch of the transport in `mode` that sends and takes back no row: the extents of the
    /// transport, which a dispatch or a combine states its tensors over
    /// (`crate::collective::expert_exchange`).
    pub fn launch(&self, mode: crate::moe::exchange::Mode) -> crate::moe::ExchangeArgs {
        let hidden = self.states.dims().last().copied().unwrap_or(0);
        let top = self.ids.dims().last().copied().unwrap_or(0);

        crate::moe::ExchangeArgs {
            transport: None,
            mode,
            tokens: 0,
            state: crate::Operand::unread(),
            scales: None,
            ids: crate::Operand::unread(),
            weights: crate::Operand::unread(),
            live: None,
            out: crate::Operand::unread(),
            hidden: hidden as u32,
            top: top as u32,
            experts: self.experts,
            max_tokens: self.rank_rows,
            ranks: self.ranks,
            attention: self.attention,
            multiprocessors: self.multiprocessors,
            dtype: self.states.dtype(),
        }
    }

    /// The rows a dispatch delivers to this rank for a step shaped for [`Self::step_rows`] rows
    /// a rank: every rank's block of them, and none on a rank that holds no experts.
    pub fn received(&self) -> usize {
        match self.source_only {
            true => 0,
            false => self.ranks as usize * self.step_rows as usize,
        }
    }

    /// Checks the received tensors against the extents the exchange laid them out with: the
    /// shapes and element types a kernel reads by address.
    ///
    /// Execution builds this value, so a wrong extent is a wiring error; refusing it here keeps
    /// it out of a launch that would read unrelated memory.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`], naming the tensor that disagrees.
    pub fn check(&self) -> Result<()> {
        const OWNER: &str = "ExpertExchange";

        let (&[_, hidden], &[_, top]) = (self.states.dims(), self.ids.dims()) else {
            return Err(Error::shape(
                OWNER,
                format!(
                    "the received states are {:?} and their expert ids {:?}, not rows of hidden \
                     elements and rows of routes",
                    self.states.dims(),
                    self.ids.dims()
                ),
            ));
        };
        if top == 0 || hidden == 0 {
            return Err(Error::shape(
                OWNER,
                "an exchange of zero hidden elements or zero experts computes nothing".to_owned(),
            ));
        }
        if self.rank_rows == 0 || self.ranks == 0 {
            return Err(Error::shape(
                OWNER,
                "the exchange holds no row: a rank sends at least one".to_owned(),
            ));
        }
        if self.step_rows == 0 || self.step_rows > self.rank_rows || self.attention >= self.ranks {
            return Err(Error::shape(
                OWNER,
                format!(
                    "a step of {} rows per rank in blocks of {}, with {} of {} ranks holding no \
                     experts",
                    self.step_rows, self.rank_rows, self.attention, self.ranks
                ),
            ));
        }

        let rows = self.ranks as usize * self.rank_rows as usize;
        let activation = self.states.dtype();
        for (name, tensor, expected, dtype) in [
            ("states", &self.states, [rows, hidden], activation),
            ("ids", &self.ids, [rows, top], DType::U32),
            ("weights", &self.weights, [rows, top], DType::F32),
            ("combined", &self.combined, [rows, hidden], activation),
        ] {
            if tensor.dims() != expected || tensor.dtype() != dtype {
                return Err(Error::shape(
                    OWNER,
                    format!(
                        "the exchange's {name} is {} {:?}, {} {expected:?} expected",
                        crate::abi::name(tensor.dtype()),
                        tensor.dims(),
                        crate::abi::name(dtype)
                    ),
                ));
            }
        }

        if let (Some(codes), Some(scales)) = (&self.codes, &self.scales) {
            if !hidden.is_multiple_of(32) {
                return Err(Error::shape(
                    OWNER,
                    format!(
                        "quantized exchange views require hidden divisible by 32, found {hidden}"
                    ),
                ));
            }
            if codes.dims() != [rows, hidden] || codes.dtype() != DType::F8E4M3 {
                return Err(Error::shape(
                    OWNER,
                    format!(
                        "the exchange's codes is {} {:?}, f8e4m3 [{rows}, {hidden}] expected",
                        crate::abi::name(codes.dtype()),
                        codes.dims(),
                    ),
                ));
            }
            let scale_cols = hidden / 32;
            if scales.dims() != [rows, scale_cols] || scales.dtype() != DType::F8E8M0 {
                return Err(Error::shape(
                    OWNER,
                    format!(
                        "the exchange's scales is {} {:?}, f8e8m0 [{rows}, {scale_cols}] expected",
                        crate::abi::name(scales.dtype()),
                        scales.dims(),
                    ),
                ));
            }
        } else if self.codes.is_some() != self.scales.is_some() {
            return Err(Error::shape(
                OWNER,
                "the exchange's quantized codes and scales must both be present or both absent"
                    .to_owned(),
            ));
        }

        if self.live.elem_count() != 1 || self.live.dtype() != DType::U32 {
            return Err(Error::shape(
                OWNER,
                format!(
                    "the exchange's live count is {} {} elements, one u32 expected",
                    self.live.elem_count(),
                    crate::abi::name(self.live.dtype())
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use tensor::{DType, Device, Tensor};

    use super::*;

    /// A CPU column of `elements` zeros of `dtype`.
    fn column(dtype: DType, elements: usize) -> Tensor {
        Tensor::zeros(elements, dtype, &Device::Cpu).unwrap()
    }

    /// A batch of `rows` sequences, one token each, over 64-token pages.
    fn batch(rows: usize) -> ForwardBatch {
        ForwardBatch {
            positions: column(DType::I32, rows),
            seq_lens: column(DType::U32, rows),
            query_offsets: column(DType::U32, rows + 1),
            queries: column(DType::U32, rows),
            logits_rows: column(DType::U32, rows),
            decode: true,
            page_size: 64,
            num_tokens: u32::try_from(rows).unwrap(),
            max_kv_len: 4_096,
            content: None,
            live_tokens: None,
            token_ids: None,
            token_history: None,
            state_offsets: None,
            state_lens: None,
            state_pages: None,
            checkpoints: None,
            checkpoint_pages: None,
            token_pages: None,
            parents: None,
            draws: None,
            following: None,
            draft: None,
            draft_rows: None,
        }
    }

    #[test]
    fn a_batch_whose_parts_disagree_is_refused_by_the_part() {
        // The consistent one passes, or the rest of this test proves nothing.
        batch(15).check().expect("a consistent batch");

        // A position short: the rotary embedding would read a fifteenth position that is not
        // there.
        let mut short = batch(15);
        short.positions = column(DType::I32, 14);
        let error = short.check().expect_err("positions of another length");
        assert!(format!("{error}").contains("positions"), "{error}");

        // An index column is unsigned: a signed one is another element type.
        let mut signed = batch(15);
        signed.seq_lens = column(DType::I32, 15);
        let error = signed.check().expect_err("signed sequence lengths");
        assert!(
            format!("{error}").contains("seq_lens is i32, not u32"),
            "{error}"
        );

        // Offsets that do not close the batch: one entry per sequence plus the end.
        let mut offsets = batch(15);
        offsets.query_offsets = column(DType::U32, 15);
        assert!(offsets.check().is_err());

        // A key bound shorter than a page addresses no page at all.
        let mut unpaged = batch(4);
        unpaged.max_kv_len = 32;
        let error = unpaged.check().expect_err("a bound below one page");
        assert!(format!("{error}").contains("shorter than"), "{error}");

        // More logits rows than rows would have the sampler read past the last row.
        let mut logits = batch(4);
        logits.logits_rows = column(DType::U32, 8);
        assert!(logits.check().is_err());

        // Query counts are one per row.
        let mut queries = batch(4);
        queries.queries = column(DType::U32, 2);
        assert!(queries.check().is_err());

        // A decode's tokens are whole spans of its rows: four rows of three tokens are, five
        // tokens are not; a step of four rows of span three names each token's logits.
        let mut strided = batch(4);
        strided.num_tokens = 12;
        strided.positions = column(DType::I32, 12);
        strided.logits_rows = column(DType::U32, 12);
        strided.check().expect("four rows of three tokens");
        assert_eq!(strided.span(), 3);
        let mut ragged = batch(4);
        ragged.num_tokens = 5;
        ragged.positions = column(DType::I32, 5);
        assert!(ragged.check().is_err());

        // And an empty batch is not a batch.
        let mut empty = batch(4);
        empty.num_tokens = 0;
        assert!(empty.check().is_err());

        // Parents, draws, and content layouts are checked against `tokens`.
        let mut bad_parents = batch(4);
        bad_parents.parents = Some(column(DType::U32, 4));
        assert!(bad_parents.check().is_err());

        let mut bad_draws = batch(4);
        bad_draws.draws = Some(Tensor::zeros((1, 4), DType::F32, &Device::Cpu).unwrap());
        assert!(bad_draws.check().is_err());

        let mut ok_draws = batch(4);
        ok_draws.draws = Some(Tensor::zeros((3, 4), DType::F32, &Device::Cpu).unwrap());
        ok_draws.check().expect("[2 + drafts, tokens] f32 passes");

        let mut bad_content = batch(4);
        bad_content.content = Some(ContentBatch {
            fields: vec![(
                "vision".to_owned(),
                Tensor::zeros((3, 8), DType::F32, &Device::Cpu).unwrap(),
            )],
            marks: Tensor::zeros((4, 1), DType::U8, &Device::Cpu).unwrap(),
        });
        assert!(bad_content.check().is_err());
    }

    #[test]
    fn part_slices_per_token_history_by_token_range_in_verification_steps() {
        let mut verify = batch(4);
        verify.num_tokens = 12;
        verify.positions = column(DType::I32, 12);
        verify.logits_rows = column(DType::U32, 12);
        verify.token_ids = Some(column(DType::U32, 12));
        // Verification step with `[tokens, width]` history: row i holds value i.
        let data: Vec<u32> = (0_u32..24).collect();
        verify.token_history = Some(Tensor::from_vec(data, (12, 2), &Device::Cpu).unwrap());
        verify.check().unwrap();

        let second_half = verify.part(2..4).unwrap();
        let hist = second_half.token_history.unwrap();
        assert_eq!(hist.dims(), &[6, 2]);
        // Rows 2..4 with span 3 correspond to tokens 6..12 (values 12..24).
        let values: Vec<u32> = hist.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(values, (12_u32..24).collect::<Vec<_>>());
    }
}
