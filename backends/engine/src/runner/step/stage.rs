//! Input staging stage: device input-block layout and fill, content/vision staging, and
//! per-slot device state tables for [`super::ModelRunner`].

pub(crate) mod columns {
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

        // A row's pages are its slot's row of the pooled tables.
        layout.put(block, Column::SlotRows, &slot_rows)?;
        layout.put(block, Column::TableRows, &slot_rows)?;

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
                        let draw =
                            (address.position as u32).saturating_sub(count.saturating_sub(1));
                        Some((draw, length.saturating_sub(count)))
                    }
                    (0, false) => Some((0, 0)),
                    _ => None,
                };
                progress.extend(progress_row(slot_rows[row], (first, count, extent), staged));
                seeds.extend([address.key as u32, (address.key >> 32) as u32]);

                let penalties =
                    u32::from(ours && columns.penalties.get(row).copied().unwrap_or(false));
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

        // The arena's bounds as the worker issues the step: what its tables' entries and its token
        // pages may name.
        let mut bounds = [0_i64; BOUNDS];
        for (word, held) in bounds.iter_mut().zip(bound) {
            *word = i64::try_from(held)
                .map_err(|_| Error::Invariant(format!("an arena bound of {held} bytes")))?;
        }
        layout.put(block, Column::Bound, &bounds)?;

        // ---- Logits columns: what each logits row samples under ----

        // A packed step's logits row `r` is its row `r`'s, the logits of the last token of the row's
        // own span, whether the row samples or not (the commit discards the sample of a row that
        // samples nothing, `Column::Sampled`): the rows' entries rise strictly and a padding row's,
        // hidden row zero, is no greater than the last of them, so a model finds a token's logits row
        // by bisection over `ScheduleOutput::logits`. A strided step's logits row `t` is its token `t`, of row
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
    }
}

pub(crate) mod content {
    //! The staging of a model's context keyed by content for [`super::super::ModelRunner`]: the encoder
    //! outputs of the images a prefill writes, computed by the prefill's own batch.
    //!
    //! One declaration-driven [`ContentState`] holds, at fixed device addresses (which a captured
    //! graph replays), one `[tokens, ...]` tensor per field the model's `Context::content()`
    //! declares and a `[tokens, 1]` U8 mask. Before a prefill's forward, on the runner's stream, each
    //! image block of the batch ([`VisionRows`]) is encoded straight into the staging at the block's
    //! token rows: the base decodes the image's container (the client's bytes, as
    //! `Processor::render` stated them) through its media backend into a host frame `[height, width,
    //! 3]` of 8-bit RGB and passes it, with the fields' views of those rows, to the model's encode
    //! (`Model::forward("encode")`), whose kernels prepare the frame on the device. The block's rows
    //! are then marked, and the forward reads the encoder output in place of the block's tokens. A
    //! block that holds only the rows of an output past a cached prefix that ends inside the image
    //! is encoded whole into a second set of the fields' tensors, the spill, from which its rows are
    //! copied into the staging.
    //!
    //! An encoder output lives for the batch that computes it: the next batch's encodes overwrite the
    //! staging, and its marks are cleared first. A later request reuses an image only through the
    //! cached blocks of a prefix that holds it.

    use std::borrow::Cow;
    use std::collections::HashSet;
    use std::sync::Arc;

    use hlse::objects::Media as _;
    use ops::ContentBatch;
    use ops::allocator::ALIGNMENT;
    use platform::Stream;
    use tensor::{DType, Device, Tensor};

    use crate::batch::{ScheduleOutput, VisionRows};
    use crate::error::{Error, Result};
    use crate::package::PackageModel;
    use crate::package::media::HostMedia;
    use crate::storage::allocation::Storage;
    use crate::storage::context::StateField;

    /// The `(operator, key)` of each kernel a profile run launched.
    type LaunchKeys = Vec<(Cow<'static, str>, String)>;

    /// The distinct `(dtype, merged rank)` layouts a profile run wrote.
    type WrittenLayouts = HashSet<(DType, usize)>;

    /// Generic content-keyed context state attached to [`super::super::ModelRunner`].
    #[derive(Clone)]
    pub(crate) struct ContentState {
        function: String,
        /// Per declared field, its name, the bytes of one row and its `[tokens, ...dims]` staging
        /// tensor, which the forward reads.
        tensors: Vec<(String, u64, Tensor)>,
        /// Per declared field, its `[tokens, ...dims]` spill tensor, which a partial block's whole
        /// encoder output is computed into.
        spill: Vec<Tensor>,
        marks: Tensor,
        storage: Option<Arc<Storage>>,
        tokens: usize,
        marked: bool,
    }

    /// The staging's byte layout over `tokens` rows of `fields`: the offset of each field's staging
    /// tensor `[tokens, ...dims]`, of the `[tokens, 1]` U8 mask after them, and of each field's spill
    /// tensor after it, and the total aligned byte size.
    fn layout_offsets(
        tokens: usize,
        fields: &[StateField],
    ) -> Result<(Vec<u64>, u64, Vec<u64>, u64)> {
        // Each field's `[tokens, ...dims]` tensor from byte `bytes` on, each aligned.
        let place = |bytes: &mut u64| -> Result<Vec<u64>> {
            let mut offsets = Vec::with_capacity(fields.len());
            for field in fields {
                offsets.push(*bytes);
                *bytes += (tokens as u64 * field.bytes()?).next_multiple_of(ALIGNMENT);
            }
            Ok(offsets)
        };
        let mut bytes = 0u64;
        let offsets = place(&mut bytes)?;
        let marks = bytes;
        bytes += (tokens as u64).next_multiple_of(ALIGNMENT);
        let spill = place(&mut bytes)?;
        Ok((offsets, marks, spill, bytes))
    }

    /// Declared fields of the model's content-keyed context, if any.
    fn declared_fields(model: &PackageModel) -> Option<&[StateField]> {
        model
            .content_context()
            .and_then(|ctx| ctx.fields.first())
            .map(Vec::as_slice)
            .filter(|fields| !fields.is_empty())
    }

    impl ContentState {
        /// Function name derived from the model's declared content-keyed context, if any.
        pub(crate) fn function_name(model: &PackageModel) -> Option<String> {
            model
                .content_context()
                .map(|ctx| format!("encode_{}", ctx.name))
        }

        /// The content-encoding function name served by this state.
        pub(crate) fn function(&self) -> &str {
            &self.function
        }

        /// Bytes per row of the model's content-keyed context (`0` when the model declares none).
        pub(crate) fn row_bytes(model: &PackageModel) -> u32 {
            model.content_context().map_or(0, |ctx| {
                u32::try_from(ctx.decl.bytes_per_position).unwrap_or(u32::MAX)
            })
        }

        /// Profiles `model.encode_content` once on the meta device to collect every kernel key
        /// launched by content encoding (such as ViT kernels) so startup compiles them up front.
        pub(crate) fn profile_encode(
            model: &PackageModel,
            generation: &Arc<ops::Generation>,
        ) -> Result<(LaunchKeys, WrittenLayouts)> {
            let Some(fields) = declared_fields(model) else {
                return Ok((Vec::new(), HashSet::new()));
            };
            let rows = 4usize;
            let mut field_views = Vec::with_capacity(fields.len());
            for field in fields {
                let mut dims = Vec::with_capacity(1 + field.dims.len());
                dims.push(rows);
                dims.extend_from_slice(&field.dims);
                // SAFETY: meta tensor addresses are never dereferenced.
                let view = ops::meta_at(0, tensor::Shape::from(dims), field.dtype)?;
                field_views.push((field.name.clone(), view));
            }
            let payload = Tensor::from_slice(&[] as &[u8], 0, &Device::Cpu)?;
            let context = ops::Context::meta(None);
            context.set_kernels(Arc::clone(generation));
            // The encode is a call of the model, which resolves its operators in the model's modules.
            let _guard = context.enter();
            context.record_launches();
            model.encode_content(&payload, &field_views)?;
            let keys = context
                .take_launches()
                .into_iter()
                .map(|(operator, key, ..)| (operator, key))
                .collect();
            let layouts = context.take_written_layouts();
            Ok((keys, layouts))
        }

        /// Bytes of device storage needed for fixed prefill staging buffers up to `tokens` tokens.
        pub(crate) fn staging_bytes(model: &PackageModel, tokens: usize) -> Result<u64> {
            let Some(fields) = declared_fields(model) else {
                return Ok(0);
            };
            Ok(layout_offsets(tokens, fields)?.3)
        }

        /// Allocates fixed-address staging tensors over `stream`'s device (or meta tensors when `None`)
        /// for all fields declared by `model`'s content-keyed context.
        pub(crate) fn new(
            model: &PackageModel,
            tokens: usize,
            stream: Option<&Stream>,
        ) -> Result<Self> {
            let function = Self::function_name(model)
                .ok_or_else(|| Error::Invalid("model declares no content-keyed context".into()))?;
            let fields = declared_fields(model)
                .ok_or_else(|| Error::Invalid("model declares no content-keyed context".into()))?
                .to_vec();
            let (offsets, marks_offset, spill_offsets, bytes) = layout_offsets(tokens, &fields)?;

            let storage = match stream {
                Some(stream) => {
                    let bytes = usize::try_from(bytes).map_err(|_| {
                        Error::Resource("content staging buffer exceeds address space")
                    })?;
                    let storage = Storage::linear(stream.device(), bytes)?;
                    let marks = storage.lease().slice(marks_offset, tokens as u64)?;
                    drop(platform::fill_u8(&marks, 0, stream)?);
                    Some(storage)
                }
                None => None,
            };

            let make_tensor = |offset: u64, dims: &[usize], dtype: DType| -> Result<Tensor> {
                let shape = tensor::Shape::from(dims.to_vec());
                match &storage {
                    // SAFETY: `storage` is owned by `ContentState` and outlives captured graph replays.
                    Some(storage) => unsafe { storage.external(offset as usize, shape, dtype) },
                    // SAFETY: meta tensor addresses are never dereferenced; offsetting from one
                    // alignment unit keeps every staging tensor non-null for planning walks.
                    None => Ok(ops::meta_at(ALIGNMENT + offset, shape, dtype)?),
                }
            };

            let mut tensors = Vec::with_capacity(fields.len());
            let mut spill = Vec::with_capacity(fields.len());
            for ((field, offset), spilled) in fields.iter().zip(offsets).zip(spill_offsets) {
                let mut dims = Vec::with_capacity(1 + field.dims.len());
                dims.push(tokens);
                dims.extend_from_slice(&field.dims);
                let row = field.bytes()?;
                tensors.push((
                    field.name.clone(),
                    row,
                    make_tensor(offset, &dims, field.dtype)?,
                ));
                spill.push(make_tensor(spilled, &dims, field.dtype)?);
            }
            let marks = make_tensor(marks_offset, &[tokens, 1], DType::U8)?;

            Ok(Self {
                function,
                tensors,
                spill,
                marks,
                storage,
                tokens,
                marked: false,
            })
        }

        /// Reuses this staging buffer when it already fits `tokens`, or allocates a larger one.
        pub(crate) fn with_tokens(
            &self,
            model: &PackageModel,
            tokens: usize,
            stream: Option<&Stream>,
        ) -> Result<Self> {
            if tokens <= self.tokens {
                return Ok(self.clone());
            }
            Self::new(model, tokens, stream)
        }

        /// Computes `batch`'s image blocks into the staging, on `stream` ahead of the batch's forward:
        /// clears the marks an earlier batch set, encodes each block's image with `model` straight
        /// into the fields' rows of the block (an eager run of `graphs`), and marks those rows. A
        /// batch without image blocks only clears the marks; staging that holds no device does
        /// nothing.
        ///
        /// # Errors
        ///
        /// A block outside the staging's tokens, an image the media backend cannot decode, and the
        /// model's refusal of the encode: the batch fails, since its forward would read no encoder
        /// output for the block.
        pub(crate) fn encode(
            &mut self,
            model: &PackageModel,
            graphs: &crate::runner::graphs::Graphs,
            stream: Option<&Stream>,
            batch: &ScheduleOutput,
        ) -> Result<()> {
            let (Some(stream), Some(_)) = (stream, &self.storage) else {
                return Ok(());
            };
            let marks = crate::runner::span(&self.marks, self.tokens as u64)?;
            let mut issued = platform::Event::recording(stream);
            if self.marked {
                issued.join(platform::fill_u8(&marks, 0, stream)?)?;
            }
            self.marked = !batch.columns.vision.is_empty();

            for block in &batch.columns.vision {
                issued.join(
                    self.encode_block(model, graphs, stream, block)
                        .map_err(|error| {
                            Error::Invalid(format!("batch {}: {error}", batch.id.0))
                        })?,
                )?;
                // `encode_block` checked that the block's rows lie within the marks.
                let rows = marks.slice(u64::from(block.token), u64::from(block.rows))?;
                issued.join(platform::fill_u8(&rows, 1, stream)?)?;
            }
            Ok(())
        }

        /// Encodes `block`'s image into the staging's rows of the block (see [`ContentState::encode`]):
        /// a whole block straight into them, a partial one into the spill, whose rows of the block
        /// are then copied there on `stream`; returns those copies.
        fn encode_block(
            &self,
            model: &PackageModel,
            graphs: &crate::runner::graphs::Graphs,
            stream: &Stream,
            block: &VisionRows,
        ) -> Result<platform::Event<platform::Recording>> {
            let (token, rows) = (block.token as usize, block.rows as usize);
            let (skip, encoded) = (block.skip as usize, block.encoded as usize);
            if rows == 0
                || token + rows > self.tokens
                || skip + rows > encoded
                || encoded > self.tokens
            {
                return Err(Error::Invalid(format!(
                    "an image block of tokens {token}..{}, rows {skip}..{} of an output of {encoded}, \
                     lies outside the {} tokens of the content staging",
                    token + rows,
                    skip + rows,
                    self.tokens
                )));
            }
            // The fields' views the encode writes: the block's rows of the staging for a whole
            // block, the spill's first rows for a partial one.
            let whole = skip == 0 && rows == encoded;
            let mut views = Vec::with_capacity(self.tensors.len());
            for ((name, _, tensor), spilled) in self.tensors.iter().zip(&self.spill) {
                let view = match whole {
                    true => tensor.narrow(0, token, rows)?,
                    false => spilled.narrow(0, 0, encoded)?,
                };
                views.push((name.clone(), view));
            }

            // The frame the model's encode prepares: the image decoded in this process, within the
            // readers' formats and pixel bound, as interleaved 8-bit RGB rows.
            let (width, height, rgb) = HostMedia.decode_image(&block.image).map_err(|error| {
                Error::Invalid(format!("decoding an image block's image: {error}"))
            })?;
            let payload =
                Tensor::from_slice(&rgb, (height as usize, width as usize, 3), &Device::Cpu)?;
            // The staging the eager run moves host tensors through: the frame, and room for the
            // small tensors the encode computes on the host (filters, coordinates).
            let staging_bytes = rgb
                .len()
                .saturating_mul(2)
                .saturating_add(4 * 1024 * 1024)
                .next_multiple_of(4096);
            graphs.run_eager(model.packages(), staging_bytes, || {
                model.encode_content(&payload, &views)
            })?;
            let mut issued = platform::Event::recording(stream);
            if whole {
                return Ok(issued);
            }

            // The block's rows of the spilled output, into the staging behind the encode that
            // writes them.
            for ((_, row, tensor), spilled) in self.tensors.iter().zip(&self.spill) {
                let bytes = *row * rows as u64;
                let from = crate::runner::span(&spilled.narrow(0, skip, rows)?, bytes)?;
                let to = crate::runner::span(&tensor.narrow(0, token, rows)?, bytes)?;
                issued.join(platform::copy(&to, &from, stream)?)?;
            }
            Ok(issued)
        }

        /// Returns narrowed read-only views of all declared content fields and the `[tokens, 1]` mask.
        pub(crate) fn batch(&self, tokens: usize) -> Result<ContentBatch> {
            let mut fields = Vec::with_capacity(self.tensors.len());
            for (name, _, tensor) in &self.tensors {
                fields.push((name.clone(), tensor.narrow(0, 0, tokens)?));
            }
            Ok(ContentBatch {
                fields,
                marks: self.marks.narrow(0, 0, tokens)?,
            })
        }
    }
}

pub(crate) mod slots {
    //! The request slots' device state: what a step of a request reads on the device without a
    //! host round trip, and what the commit that ends the step advances.
    //!
    //! One row per request slot of each table, in memory this module owns. Request slot `s`, as
    //! the scheduler numbers it from one, owns row `s - 1` (`columns::slot_row`):
    //!
    //! | Table | Type and extent | Holds |
    //! | --- | --- | --- |
    //! | `counts` | I32 `[slots, vocabulary]` | how often the slot's request has seen each token |
    //! | `bias` | F32 `[slots, vocabulary]` | the request's logit bias, `-inf` outside its allowed set |
    //! | `future` | U32 `[slots + 1, width]` | the tokens the slot's next step holds: column 0 the token it continues from, the others the tokens a function proposed after it |
    //! | `parents` | I32 `[slots + 1, width]` | each future token's parent among the slot's future tokens, −1 for column 0 |
    //! | `distributions` | F32 `[slots + 1, width − 1, vocabulary]` | the distribution each proposed future token (columns `1..`) was drawn from |
    //! | `logical`, `sampling`, `lengths` | I32 `[slots + 1]` | the rotary and draw positions of the slot's first future token, and the slot's length: the cache positions it committed |
    //! | `bans` | U32 `[rows, ceil(vocabulary / 32)]` | the ban masks of the step being issued |
    //! | `context` | U32 `[slots + 1, width]` | the `width` token ids before the slot's next row, the oldest first (`hlse::base::token_history`) |
    //! | `rotation` | U32 `[slots + 1]` | the page of the slot's recurrent-state ring that holds its state, 0 its live block (`hlse::progress`) |
    //!
    //! The context table is held only where a forward reads it: for a model whose layers read token
    //! ids (`crate::package::PackageModel::token_history`). The distributions table is held only
    //! where a verification reads it, for a deployment whose drafter draws its drafts under a rule that
    //! judges them by their distributions (`hlse::progress::Acceptance::keeps_distributions`), and
    //! a step of more than one next input token a slot. It belongs to the proposals beside it: the
    //! commit installs a row's distributions wherever it installs the row's proposal, and a
    //! verification reads them in place by the rows `prepare_inputs` names
    //! (`hlse::progress::PrepareArgs::draft_rows`). A slot's distributions are read only for the
    //! proposed tokens its future holds, so a request's start, which drops its slot's proposal, leaves
    //! them as they are.
    //!
    //! The tables a forward gathers by a row's slot hold one row more than the request slots: the
    //! **padding row**, which a row without a slot gathers. It stays as the state starts it (zero),
    //! because the commit (`hlse::progress::Commit`) and a forward's writes skip a row on no
    //! slot.
    //!
    //! ## Writes
    //!
    //! The forwards read the tables and the commit kernel advances them. The host writes them at
    //! four moments, each as a copy on the runner's stream, ordered before the replay that reads
    //! the row:
    //!
    //! - at construction every table is zeroed;
    //! - a batch that starts a request on a slot ([`Slots::start`]) sets the slot's counts to the
    //!   request's own history, its future row to no proposal and its parents to a chain, its bias row when the request states a bias or an allowed set,
    //!   its context to the ids before the request's first token of the batch, the model's fill
    //!   id standing for those before the request's first token, its state ring's rotation to its
    //!   live block, where a restored checkpoint or an imported state is written, and, when the
    //!   request's first step here is a decode, the state the engine that sampled its last token
    //!   committed;
    //! - a batch whose rows ban tokens copies its masks to the head of `bans`
    //!   ([`Slots::ban`]);
    //! - a shape of the runner whose rows continue from more next input tokens than `future`
    //!   holds, or whose verifications read distributions these tables keep none of, keeps
    //!   `future`, `parents` and, where it reads them, `distributions` of its own
    //!   ([`Slots::with_future`]): they start with every slot holding no proposal and a chain of
    //!   parents, and the switch to that shape, or a rollback from it, hands each slot's next token
    //!   (column 0) from one future to the other on the device ([`Slots::carry`]), dropping the
    //!   proposals with their distributions.
    //!
    //! The copies read page-locked memory this module keeps until the stream has passed them: a
    //! step's writes take a staging turn no copy in flight reads ([`Slots::begin`]). The commit
    //! advances `context` with the other tables, by the ids of the positions each row commits
    //! (`super` module documentation, the forward).
    //!
    //! ## Without a device
    //!
    //! A runner over graphs that hold no device has no stream: the tables are meta tensors, a
    //! shape and an element type with no memory, and every write validates its rows and copies
    //! nothing.

    use std::sync::Arc;

    use ops::family::TokenHistory;

    use crate::batch::{Columns, NewSlot};
    use hlse::sampling::ban_words;
    use ops::allocator::ALIGNMENT;
    use platform::{Event, Lease, Pending, PinnedBuffer, Recording, Stream};
    use strum::{EnumCount, EnumIter, IntoEnumIterator as _};
    use tensor::{DType, Shape, Tensor};

    use super::columns::slot_row;
    use crate::error::{Error, Result};
    use crate::storage::allocation::Storage;

    /// A future column that holds no proposal (`hlse::progress`): no step computes it, and
    /// `prepare_inputs` embeds id 0 for it.
    pub(crate) const NO_PROPOSAL: u32 = u32::MAX;

    /// The least bytes of page-locked memory the write buffer grows by: a step's small writes
    /// (slot starts, a few ban masks) fit one such block.
    const WRITE_BLOCK: usize = 1 << 16;

    /// One table of the slot memory, declared in the order the tables lie in it: [`Table::iter`]
    /// traverses them in that order, and a table's discriminant is its place among them. Every runner
    /// holds the tables up to the ban masks ([`Held`]) but the distributions, which are held where a
    /// verification reads them; the context table is held where a forward reads it (module
    /// documentation).
    #[derive(Clone, Copy, PartialEq, Eq, Debug, EnumCount, EnumIter)]
    enum Table {
        Counts,
        Bias,
        Future,
        Parents,
        Distributions,
        Logical,
        Sampling,
        Lengths,
        Bans,
        Context,
        Rotation,
    }

    impl Table {
        /// The shape and the element type of the table, for `slots` request slots over a
        /// `vocabulary`-wide logit row, buckets of at most `rows` rows and `width` next input tokens
        /// a slot. `context` states the token history of a model whose layers read token ids, and
        /// `distributions` whether the slots keep their proposals' distributions; a table the runner
        /// does not hold has no row.
        fn shape(
            self,
            (slots, vocabulary, rows, width): (usize, usize, usize, usize),
            (context, distributions): (Option<TokenHistory>, bool),
        ) -> (Shape, DType) {
            let held = |held: bool| if held { slots + 1 } else { 0 };
            match self {
                Self::Counts => ((slots, vocabulary).into(), DType::I32),
                Self::Bias => ((slots, vocabulary).into(), DType::F32),
                Self::Future => ((slots + 1, width).into(), DType::U32),
                Self::Parents => ((slots + 1, width).into(), DType::I32),
                Self::Distributions => {
                    let proposed = width.saturating_sub(1);
                    let rows = held(distributions && proposed > 0);
                    ((rows, proposed, vocabulary).into(), DType::F32)
                }
                Self::Logical | Self::Sampling | Self::Lengths => ((slots + 1).into(), DType::I32),
                Self::Bans => {
                    let words = ban_words(vocabulary as u32) as usize;
                    ((rows, words).into(), DType::U32)
                }
                Self::Context => {
                    let history = context.map_or(0, |history| history.width as usize);
                    ((held(context.is_some()), history).into(), DType::U32)
                }
                Self::Rotation => ((slots + 1).into(), DType::U32),
            }
        }
    }

    /// The tables every runner holds, each over its part of the slot memory, and the distributions
    /// where its verifications read them.
    #[derive(Clone)]
    struct Held {
        counts: Tensor,
        bias: Tensor,
        future: Tensor,
        parents: Tensor,
        distributions: Option<Tensor>,
        logical: Tensor,
        sampling: Tensor,
        lengths: Tensor,
        bans: Tensor,
        rotation: Tensor,
    }

    /// The request slots' device state (module documentation).
    pub(crate) struct Slots {
        /// Request slots.
        slots: u32,
        /// The width of a logit row.
        vocabulary: u32,
        /// The rows of the largest bucket: the masks `bans` holds.
        rows: u32,
        /// The tokens a slot's next step holds: its next token, and the tokens a function may
        /// propose after it.
        width: u32,
        /// Each table every runner holds.
        tables: Held,
        /// The context table, for a model whose layers read token ids, with the history the model
        /// reads.
        context: Option<(Tensor, TokenHistory)>,
        /// The device side; `None` for a runner whose graphs hold no device.
        device: Option<Device>,
    }

    /// The memory and the stream of slot state on a GPU.
    struct Device {
        /// The stream the runner's graphs replay on: every write is ordered on it.
        stream: Stream,
        /// The tables' memory.
        storage: Arc<Storage>,
        /// The ban masks' memory, when they lie apart from the other tables: those of a shape of the
        /// runner whose buckets hold other rows than the tables were made for ([`Slots::with_rows`]).
        bans: Option<Arc<Storage>>,
        /// The future tokens', their parents' and their distributions' memory, when they lie apart
        /// from the other tables: those of a shape of the runner whose future holds more than the
        /// tables were made for ([`Slots::with_future`]).
        future: Option<Future>,
        /// Each table's offset in `storage`, by the table's discriminant.
        offsets: [u64; Table::COUNT],
        /// The page-locked staging turns the steps' copies read, as `Readback` keeps its turns: a
        /// step writes into one turn, and a turn is written again only once the point recorded
        /// behind the copies that read it was passed. A step never waits for an earlier step's
        /// replay: a step that finds every turn still read takes a new one.
        turns: Vec<Turn>,
        /// The turn the step in progress writes into, from [`Slots::begin`] on.
        current: Option<usize>,
        /// Folded page-locked blocks retained until the next quiescent generation boundary
        /// ([`Slots::drain_retired`] + `platform::reclaim::flush()`) or shutdown so serving never
        /// calls `cuMemFreeHost` on `cuda-reclaim` while TP ranks are in an NCCL collective.
        retired: Vec<Arc<PinnedBuffer>>,
    }

    /// One staging turn: the page-locked blocks one step's copies read, and those copies.
    struct Turn {
        /// The blocks the turn's step wrote. A step that needs more than the blocks hold adds one;
        /// the blocks are folded into one when a later step takes the turn.
        blocks: Vec<Arc<PinnedBuffer>>,
        /// The bytes of the last block the turn's step has written.
        used: usize,
        /// The copies and fills the turn's step issued so far, holding their leases.
        copies: Option<Event<Recording>>,
        /// Those copies behind the point recorded when the next step began, behind everything the
        /// turn's step enqueued: the turn is free once it was passed. `None` for a turn never used.
        passed: Option<Event<Pending>>,
    }

    impl Turn {
        fn new() -> Self {
            Self {
                blocks: Vec::new(),
                used: 0,
                copies: None,
                passed: None,
            }
        }

        /// Adds `issued` to the turn's step's copies.
        fn hold(&mut self, issued: Event<Recording>) -> Result<()> {
            match &mut self.copies {
                Some(copies) => copies.join(issued)?,
                None => self.copies = Some(issued),
            }
            Ok(())
        }
    }

    /// The memory of a future that lies apart from the other tables ([`Slots::with_future`]): the
    /// future tokens at its start, then their parents and their distributions at these offsets.
    #[derive(Clone)]
    struct Future {
        storage: Arc<Storage>,
        parents: u64,
        distributions: u64,
    }

    impl Device {
        /// A lease of the `bytes` from byte `offset` of `table`.
        ///
        /// # Errors
        ///
        /// Bytes past the table's storage.
        fn table(&self, table: Table, offset: u64, bytes: u64) -> Result<Lease> {
            let (storage, start) = match (&self.bans, &self.future, table) {
                (Some(bans), _, Table::Bans) => (bans, 0),
                (_, Some(future), Table::Future) => (&future.storage, 0),
                (_, Some(future), Table::Parents) => (&future.storage, future.parents),
                (_, Some(future), Table::Distributions) => (&future.storage, future.distributions),
                _ => (&self.storage, self.offsets[table as usize]),
            };
            Ok(storage.lease().slice(start + offset, bytes)?)
        }
    }

    /// The shape and the element type of each table, by the table's discriminant (as
    /// [`Table::shape`] states them).
    fn shapes(
        slots: u32,
        vocabulary: u32,
        rows: u32,
        width: u32,
        held: (Option<TokenHistory>, bool),
    ) -> Vec<(Shape, DType)> {
        let extents = (
            slots as usize,
            vocabulary as usize,
            rows as usize,
            width as usize,
        );
        Table::iter()
            .map(|table| table.shape(extents, held))
            .collect()
    }

    /// Each table's offset in the slot memory, by the table's discriminant, and the memory's bytes.
    fn offsets(shapes: &[(Shape, DType)]) -> ([u64; Table::COUNT], u64) {
        let mut offsets = [0; Table::COUNT];
        let mut bytes = 0_u64;

        for (offset, (shape, dtype)) in offsets.iter_mut().zip(shapes) {
            *offset = bytes;

            let element = if *dtype == DType::U8 { 1 } else { 4 };
            bytes += (shape.elem_count() as u64 * element).next_multiple_of(ALIGNMENT);
        }
        (offsets, bytes)
    }

    impl Slots {
        /// The same tables, for a forward instance of the runner (`Runner::capturer`): its forward
        /// reads and writes them on the device as the runner's does, and it writes nothing into them
        /// from the host, so it holds none of the means to.
        pub(crate) fn shared(&self) -> Self {
            Self {
                slots: self.slots,
                vocabulary: self.vocabulary,
                rows: self.rows,
                width: self.width,
                tables: self.tables.clone(),
                context: self.context.clone(),
                device: None,
            }
        }

        /// The same tables for a shape of the runner whose buckets hold at most `rows` rows
        /// (`Runner::reshape`): a request's state lies in these tables whatever shape serves it, so
        /// every table is shared but the ban masks, which every step writes before its replay and
        /// which a shape of other rows holds in memory of its own, on the same stream. The two
        /// values write on the stream in turn: the one that serves writes.
        ///
        /// # Errors
        ///
        /// [`Error::Invalid`] for no row; the driver's refusal of the masks' allocation.
        pub(crate) fn with_rows(&self, rows: u32) -> Result<Self> {
            if rows == 0 {
                return Err(Error::Invalid(
                    "slot state for buckets of no row holds no ban mask".into(),
                ));
            }
            let words = ban_words(self.vocabulary) as usize;
            let shape: Shape = (rows as usize, words).into();
            let bytes = rows as usize * words * 4;

            let mut tables = self.tables.clone();
            let device = match &self.device {
                Some(device) => {
                    let bans = if rows == self.rows {
                        device.bans.clone()
                    } else {
                        let storage = Storage::linear(device.stream.device(), bytes)?;
                        // SAFETY: the tensor lies over the whole allocation, which the value keeps
                        // for as long as the graphs captured over the tensor exist.
                        tables.bans = unsafe { storage.external(0, shape, DType::U32) }?;
                        Some(storage)
                    };
                    Some(Device {
                        stream: device.stream.clone(),
                        storage: Arc::clone(&device.storage),
                        bans,
                        future: device.future.clone(),
                        offsets: device.offsets,
                        turns: Vec::new(),
                        current: None,
                        retired: Vec::new(),
                    })
                }
                None => {
                    // SAFETY: a tensor over the meta device has no memory: its address is never
                    // read or written; one alignment unit keeps it non-null for planning walks.
                    tables.bans = ops::meta_at(ALIGNMENT, shape, DType::U32)?;
                    None
                }
            };

            Ok(Self {
                slots: self.slots,
                vocabulary: self.vocabulary,
                rows,
                width: self.width,
                tables,
                context: self.context.clone(),
                device,
            })
        }

        /// The bytes of device memory the ban masks of buckets of at most `rows` rows take, over a
        /// `vocabulary`-wide logit row: what a shape of other rows allocates ([`Slots::with_rows`]).
        pub(crate) fn ban_bytes(vocabulary: u32, rows: u32) -> u64 {
            u64::from(rows) * u64::from(ban_words(vocabulary)) * 4
        }

        /// The bytes one of the future and parents tables of `slots` request slots takes at
        /// `width` next input tokens a slot, its padding row included, aligned as the slot memory's
        /// tables are.
        fn future_table_bytes(slots: u32, width: u32) -> u64 {
            ((u64::from(slots) + 1) * u64::from(width) * 4).next_multiple_of(ALIGNMENT)
        }

        /// The bytes the distributions table of `slots` request slots takes at `width` next input
        /// tokens a slot over a `vocabulary`-wide distribution, its padding row included, aligned as
        /// the slot memory's tables are; none where `distributions` states that it is not held.
        fn distribution_bytes(slots: u32, vocabulary: u32, width: u32, distributions: bool) -> u64 {
            let proposed = u64::from(width.saturating_sub(1));
            match distributions {
                true => ((u64::from(slots) + 1) * proposed * u64::from(vocabulary) * 4)
                    .next_multiple_of(ALIGNMENT),
                false => 0,
            }
        }

        /// Whether a shape whose rows continue from `width` next input tokens, whose verifications
        /// read draft distributions where `distributions` states it, needs a future of its own
        /// ([`Slots::with_future`]): it is wider than these tables, or it reads distributions of
        /// proposals these tables keep none of.
        pub(crate) fn holds_less(&self, width: u32, distributions: bool) -> bool {
            let reads = distributions && width.max(self.width) > 1;
            width > self.width || (reads && self.tables.distributions.is_none())
        }

        /// The bytes of device memory the future of a shape of `width` next input tokens takes, its
        /// distributions held where `distributions` states it: what a shape that holds more than
        /// these tables allocates ([`Slots::with_future`]).
        pub(crate) fn future_bytes(&self, width: u32, distributions: bool) -> u64 {
            let width = width.max(self.width);
            2 * Self::future_table_bytes(self.slots, width)
                + Self::distribution_bytes(self.slots, self.vocabulary, width, distributions)
        }

        /// The same tables, for a shape over them whose verifications read no draft distribution
        /// where `distributions` states it: it neither reads nor installs the distributions these
        /// tables keep. A shape that reads them reads them as these tables hold them.
        pub(crate) fn keeping(mut self, distributions: bool) -> Self {
            if !distributions {
                self.tables.distributions = None;
            }
            self
        }

        /// The tables for a shape of the runner whose future holds more than these tables'
        /// ([`Slots::holds_less`]): its rows continue from `width` next input tokens, more than these
        /// tables hold (`Runner::reshape` of a generation that starts speculating, or speculates
        /// over more drafts), or its verifications read the distributions of the drafts, which these
        /// tables keep none of (`distributions`). Every table is shared but the future tokens, their
        /// parents and their distributions, which the shape holds in memory of its own at the wider
        /// of the two widths, on the same stream, made beside the serving tables while those serve.
        /// The new tables start as the state starts (zero) with every slot's row holding no proposal
        /// and a chain of parents; a slot's next token reaches them at the switch ([`Slots::carry`]).
        ///
        /// # Errors
        ///
        /// [`Error::Invalid`] for a shape that holds nothing more than these tables; the driver's
        /// refusal of the allocation or of the fills.
        pub(crate) fn with_future(&self, width: u32, distributions: bool) -> Result<Self> {
            if !self.holds_less(width, distributions) {
                return Err(Error::Invalid(format!(
                    "slot state of {} next input tokens a slot, {} distributions, holds what a \
                     shape of {width} needs",
                    self.width,
                    match self.tables.distributions.is_some() {
                        true => "with",
                        false => "without",
                    }
                )));
            }
            let width = width.max(self.width);
            let shape: Shape = (self.slots as usize + 1, width as usize).into();
            let table_bytes = Self::future_table_bytes(self.slots, width);
            let distributions = distributions && width > 1;
            let distributed: Shape = (
                self.slots as usize + 1,
                width as usize - 1,
                self.vocabulary as usize,
            )
                .into();
            let bytes = self.future_bytes(width, distributions);

            let mut tables = self.tables.clone();
            let device = match &self.device {
                Some(device) => {
                    let bytes = usize::try_from(bytes).map_err(|_| {
                        Error::Invalid("the slot state is larger than memory".into())
                    })?;
                    let storage = Storage::linear(device.stream.device(), bytes)?;
                    drop(platform::fill_u8(
                        &storage.lease().slice(0, bytes as u64)?,
                        0,
                        &device.stream,
                    )?);
                    // SAFETY: every tensor lies inside the allocation, which the value keeps for as
                    // long as the graphs captured over them exist: the future tokens, then their
                    // parents, then their distributions.
                    tables.future = unsafe { storage.external(0, shape.clone(), DType::U32) }?;
                    // SAFETY: as above, past the future table.
                    tables.parents =
                        unsafe { storage.external(table_bytes as usize, shape, DType::I32) }?;
                    tables.distributions = match distributions {
                        // SAFETY: as above, past the parents table.
                        true => Some(unsafe {
                            storage.external(2 * table_bytes as usize, distributed, DType::F32)
                        }?),
                        false => None,
                    };
                    Some(Device {
                        stream: device.stream.clone(),
                        storage: Arc::clone(&device.storage),
                        bans: device.bans.clone(),
                        future: Some(Future {
                            storage,
                            parents: table_bytes,
                            distributions: 2 * table_bytes,
                        }),
                        offsets: device.offsets,
                        turns: Vec::new(),
                        current: None,
                        retired: Vec::new(),
                    })
                }
                None => {
                    // SAFETY: a tensor over the meta device has no memory: its address is never
                    // read or written; one alignment unit keeps it non-null for planning walks.
                    tables.future = ops::meta_at(ALIGNMENT, shape.clone(), DType::U32)?;
                    // SAFETY: as above.
                    tables.parents = ops::meta_at(ALIGNMENT, shape, DType::I32)?;
                    tables.distributions = if distributions {
                        Some(ops::meta_at(ALIGNMENT, distributed, DType::F32)?)
                    } else {
                        None
                    };
                    None
                }
            };

            let widened = Self {
                slots: self.slots,
                vocabulary: self.vocabulary,
                rows: self.rows,
                width,
                tables,
                context: self.context.clone(),
                device,
            };
            widened.unproposed()?;
            Ok(widened)
        }

        /// Hands the slots' next tokens from these tables to `into`, the tables of the shape that
        /// serves from the next step on (`Runner::switch_shape`, `Runner::rollback_shape`), when
        /// the two hold their future tokens apart ([`Slots::with_future`]): each slot's row of
        /// `into` then holds the token its slot continues from, as these tables hold it once the
        /// stream passed every step launched before, and no proposal, its parents a chain. A
        /// proposal these tables hold is dropped with its distributions, so the slot's next step
        /// verifies no drafts. Two values over the same future tokens hand nothing over and keep
        /// the proposals, but where `into` reads distributions these tables did not install
        /// ([`Slots::keeping`]): those proposals are dropped. The copies and fills are ordered on
        /// the stream behind the steps launched before and ahead of the next.
        ///
        /// # Errors
        ///
        /// [`Error::Invalid`] for tables of other slots; the driver's refusal of the copies.
        pub(crate) fn carry(&self, into: &Self) -> Result<()> {
            let (Some(device), Some(target)) = (&self.device, &into.device) else {
                return Ok(());
            };
            let rows = self.slots as usize + 1;
            // Column 0 of every row, the padding row's zero included: rows `width` words apart.
            let span = |width: u32| ((rows - 1) * width as usize * 4 + 4) as u64;
            let from = device.table(Table::Future, 0, span(self.width))?;
            let to = target.table(Table::Future, 0, span(into.width))?;
            if from.address() == to.address() {
                let installed = self.tables.distributions.is_some();
                return match into.tables.distributions.is_some() && !installed {
                    true => into.unproposed(),
                    false => Ok(()),
                };
            }
            if self.slots != into.slots {
                return Err(Error::Invalid(format!(
                    "slot state of {} slots handed to tables of {}",
                    self.slots, into.slots
                )));
            }

            let mut batch = platform::PitchedBatch::new();
            batch.push(platform::Pitched {
                destination: to,
                destination_pitch: into.width as usize * 4,
                destination_layer: 0,
                source: from,
                source_pitch: self.width as usize * 4,
                source_layer: 0,
                width: 4,
                height: rows,
                depth: 1,
            })?;
            // The source is read in stream order; the copy holds both tables until the device
            // passed it.
            drop(batch.submit(&target.stream)?);
            into.unproposed()
        }

        /// Writes, on the stream, every slot's row of the future tokens past column 0 to no
        /// proposal and of their parents to a chain, as a request's start does ([`Slots::start`]);
        /// the padding row stays as it is.
        fn unproposed(&self) -> Result<()> {
            let Some(device) = &self.device else {
                return Ok(());
            };
            let (rows, pitch) = (self.slots as usize, self.width as usize * 4);
            // `rows` rows of `words` words from byte `column * 4` of a row span this many bytes.
            let span = |words: usize| ((rows - 1) * pitch + words * 4) as u64;

            // Every fill is `rows` rows of a table of `slots + 1` rows of `width` words; column 0
            // and the padding row are not written.
            let mut filled = Event::recording(&device.stream);
            if self.width > 1 {
                let words = self.width as usize - 1;
                let future = device.table(Table::Future, 4, span(words))?;
                filled.join(platform::fill_rows_u32(
                    &future,
                    pitch,
                    words,
                    rows,
                    NO_PROPOSAL,
                    &device.stream,
                )?)?;
            }
            for column in 0..self.width {
                let parent = (column as i32 - 1) as u32;
                let parents = device.table(Table::Parents, u64::from(column) * 4, span(1))?;
                filled.join(platform::fill_rows_u32(
                    &parents,
                    pitch,
                    1,
                    rows,
                    parent,
                    &device.stream,
                )?)?;
            }
            drop(filled);
            Ok(())
        }

        /// The bytes of device memory the state of `slots` request slots takes, over a
        /// `vocabulary`-wide logit row, for buckets of at most `rows` rows and `width` next input
        /// tokens a slot, with the context table of a model that reads the token history `context`
        /// and the distributions table where `distributions` states that the slots keep it.
        pub(crate) fn bytes(
            slots: u32,
            vocabulary: u32,
            rows: u32,
            width: u32,
            held: (Option<TokenHistory>, bool),
        ) -> u64 {
            offsets(&shapes(slots, vocabulary, rows, width, held)).1
        }

        /// The state of `slots` request slots as a runner starts it: every table zeroed. The context
        /// table is held for a model whose layers read the token history `context`, and the
        /// distributions table where `distributions` states that the slots keep it.
        ///
        /// `stream` is the stream the runner's graphs replay on, and `None` for graphs that hold
        /// no device: the tables are then meta tensors.
        ///
        /// # Errors
        ///
        /// [`Error::Invalid`] for no slot, an empty vocabulary or no next input token; the
        /// driver's refusal of the allocation or of the fill.
        pub(crate) fn new(
            stream: Option<Stream>,
            slots: u32,
            vocabulary: u32,
            rows: u32,
            width: u32,
            (context, distributions): (Option<TokenHistory>, bool),
        ) -> Result<Self> {
            if slots == 0 || vocabulary == 0 || rows == 0 || width == 0 {
                return Err(Error::Invalid(format!(
                    "slot state of {slots} slots over {vocabulary} tokens, for {rows} rows of \
                     {width} next input tokens, holds nothing"
                )));
            }

            let distributions = distributions && width > 1;
            let shapes = shapes(slots, vocabulary, rows, width, (context, distributions));
            let (offsets, bytes) = offsets(&shapes);

            let device = match stream {
                Some(stream) => {
                    let bytes = usize::try_from(bytes).map_err(|_| {
                        Error::Invalid("the slot state is larger than memory".into())
                    })?;
                    let storage = Storage::linear(stream.device(), bytes)?;

                    // A slot has seen no token and holds no bias before its first request, and a
                    // fresh allocation holds what its pages held last: the zeros are written on the
                    // stream, ahead of the first forward that reads a table.
                    drop(platform::fill_u8(
                        &storage.lease().slice(0, bytes as u64)?,
                        0,
                        &stream,
                    )?);

                    Some(Device {
                        stream,
                        storage,
                        bans: None,
                        future: None,
                        offsets,
                        turns: Vec::new(),
                        current: None,
                        retired: Vec::new(),
                    })
                }
                None => None,
            };

            // Each table's tensor over the memory, or a meta tensor for graphs that hold no device.
            let table = |table: Table| -> Result<Tensor> {
                let index = table as usize;
                let (shape, dtype) = shapes[index].clone();
                match &device {
                    // SAFETY: this value owns the storage and outlives the tensors' work: the
                    // runner that holds it holds the graphs captured over them, and only the copies
                    // issued here and the kernels of those graphs write the tables.
                    Some(device) => unsafe {
                        device
                            .storage
                            .external(offsets[index] as usize, shape, dtype)
                    },
                    // SAFETY: a tensor over the meta device has no memory: its address is never
                    // read or written; offsetting from one alignment unit keeps every table non-null
                    // and aligned for planning walks.
                    None => Ok(ops::meta_at(ALIGNMENT + offsets[index], shape, dtype)?),
                }
            };

            let held = Held {
                counts: table(Table::Counts)?,
                bias: table(Table::Bias)?,
                future: table(Table::Future)?,
                parents: table(Table::Parents)?,
                distributions: distributions
                    .then(|| table(Table::Distributions))
                    .transpose()?,
                logical: table(Table::Logical)?,
                sampling: table(Table::Sampling)?,
                lengths: table(Table::Lengths)?,
                bans: table(Table::Bans)?,
                rotation: table(Table::Rotation)?,
            };
            let context = context
                .map(|history| Ok::<_, Error>((table(Table::Context)?, history)))
                .transpose()?;

            Ok(Self {
                slots,
                vocabulary,
                rows,
                width,
                tables: held,
                context,
                device,
            })
        }

        /// The rows of the buckets this slot state's ban masks hold.
        pub(crate) const fn rows(&self) -> u32 {
            self.rows
        }

        /// Zeroes every table of the slot state on its stream, as a fresh slot state's are: what a
        /// probe suite of the resident shadow sandbox starts from (`ModelRunner::start_probe_slots`).
        ///
        /// # Errors
        ///
        /// [`Error::Invariant`] for a shared view, which writes nothing from the host; the driver's
        /// refusal of the fill.
        pub(crate) fn reset(&mut self) -> Result<()> {
            let Some(device) = &self.device else {
                return Err(Error::Invariant(
                    "a shared view of slot state writes nothing from the host".into(),
                ));
            };
            // The whole allocation, ordered on its stream ahead of every later write and forward
            // that reads it — including any separately allocated ban-mask or future-token tables.
            drop(platform::fill_u8(
                &device.storage.lease(),
                0,
                &device.stream,
            )?);
            if let Some(bans) = &device.bans {
                drop(platform::fill_u8(&bans.lease(), 0, &device.stream)?);
            }
            if let Some(future) = &device.future {
                drop(platform::fill_u8(
                    &future.storage.lease(),
                    0,
                    &device.stream,
                )?);
            }
            self.unproposed()
        }

        /// The count table, `[slots, vocabulary]` I32.
        pub(crate) const fn counts(&self) -> &Tensor {
            &self.tables.counts
        }

        /// The bias table, `[slots, vocabulary]` F32.
        pub(crate) const fn bias(&self) -> &Tensor {
            &self.tables.bias
        }

        /// The next input tokens, `[slots + 1, width]` U32, the padding row included: what a
        /// decode row gathers its input token from.
        pub(crate) const fn future(&self) -> &Tensor {
            &self.tables.future
        }

        /// The future tokens' parents, `[slots + 1, width]` I32, the padding row included: what
        /// `prepare_inputs` walks for each future token's depth.
        pub(crate) const fn parents(&self) -> &Tensor {
            &self.tables.parents
        }

        /// The distributions the slots' proposed future tokens were drawn from, `[slots + 1, width −
        /// 1, vocabulary]` F32, the padding row included: what a verification reads its drafts'
        /// distributions from and the commit installs a proposal's into. `None` for slots that keep
        /// none.
        pub(crate) fn distributions(&self) -> Option<&Tensor> {
            self.tables.distributions.as_ref()
        }

        /// The logical positions, `[slots + 1]` I32, the padding row included.
        pub(crate) const fn logical(&self) -> &Tensor {
            &self.tables.logical
        }

        /// The sampling positions, `[slots + 1]` I32, the padding row included.
        pub(crate) const fn sampling(&self) -> &Tensor {
            &self.tables.sampling
        }

        /// The lengths, `[slots + 1]` I32, the padding row included: the cache position
        /// each slot's first future token takes.
        pub(crate) const fn lengths(&self) -> &Tensor {
            &self.tables.lengths
        }

        /// The rotations of the slots' recurrent-state rings, `[slots + 1]` U32, the padding row
        /// included: the ring page that holds each slot's state, 0 its live block. Every shape of the
        /// runner shares it.
        pub(crate) const fn rotation(&self) -> &Tensor {
            &self.tables.rotation
        }

        /// The ban masks, `[rows, ceil(vocabulary / 32)]` U32.
        pub(crate) const fn bans(&self) -> &Tensor {
            &self.tables.bans
        }

        /// The context table, `[slots + 1, width]` U32, the padding row included: row `s - 1`
        /// holds the `width` token ids before the next row of request slot `s`, the oldest first.
        /// `None` for a runner whose model reads no token ids.
        pub(crate) fn context(&self) -> Option<&Tensor> {
            self.context.as_ref().map(|(table, _)| table)
        }

        /// Begins a step's writes into a staging turn no copy in flight reads.
        ///
        /// The previous step's turn gets its event, recorded behind everything that step enqueued
        /// on the stream, so it is free again once the stream passed it. The step takes the first
        /// turn whose event completed (a turn never recorded is free), or a new turn: it never
        /// waits for the stream, so a step launched while earlier ones replay is not serialized
        /// behind them.
        ///
        /// # Errors
        ///
        /// When an event cannot be recorded or queried, or the write buffer cannot be allocated.
        pub(crate) fn begin(&mut self) -> Result<()> {
            let Some(device) = &mut self.device else {
                return Ok(());
            };

            if let Some(previous) = device.current.take() {
                let turn = &mut device.turns[previous];
                let copies = turn
                    .copies
                    .take()
                    .unwrap_or_else(|| Event::recording(&device.stream));
                turn.passed = Some(copies.record()?);
            }
            let mut free = None;
            for (index, turn) in device.turns.iter_mut().enumerate() {
                let passed = match &mut turn.passed {
                    Some(passed) => passed.is_complete()?,
                    None => true,
                };
                if passed {
                    turn.passed = None;
                    free = Some(index);
                    break;
                }
            }
            let index = match free {
                Some(index) => index,
                None => {
                    device.turns.push(Turn::new());
                    device.turns.len() - 1
                }
            };

            let turn = &mut device.turns[index];
            if turn.blocks.len() > 1 {
                let bytes: usize = turn.blocks.iter().map(|block| block.len()).sum();
                // Grow geometrically and retain old blocks until the next quiescent generation
                // boundary (`drain_retired` + `platform::reclaim::flush()`) so `cuMemFreeHost` never
                // runs on `cuda-reclaim` concurrently with TP NCCL collectives and `cuMemHostAlloc`.
                let grown = PinnedBuffer::new(device.stream.device(), bytes.next_power_of_two())?;
                let old = std::mem::replace(&mut turn.blocks, vec![Arc::new(grown)]);
                device.retired.extend(old);
            }
            turn.used = 0;
            device.current = Some(index);
            Ok(())
        }

        /// Drops folded page-locked staging blocks retained from earlier growths, returning the number
        /// of buffers released.
        ///
        /// Call only inside a quiescent batch boundary (zero NCCL collectives in flight), followed by
        /// `platform::reclaim::flush()`.
        pub(crate) fn drain_retired(&mut self) -> usize {
            let Some(device) = self.device.as_mut() else {
                return 0;
            };
            let count = device.retired.len();
            device.retired.clear();
            count
        }

        /// Starts the sampling state of the requests a batch starts on their slots, `new_slots`
        /// (`crate::batch::ScheduleOutput::new_slots`), ahead of the step that reads it; `columns` are the
        /// batch's.
        ///
        /// - Each new slot's counts become its request's own history (`Sampler::count_row`): the
        ///   slot's previous request counted its tokens there, and the request may have generated
        ///   tokens before it reached this runner.
        /// - A request that states a bias or an allowed set has its bias row written
        ///   (`Sampler::bias_row`). A request that states neither leaves the row as it is: none of
        ///   its rows is flagged to read it (`Columns::biased`).
        /// - Where the runner holds them, the slot's context becomes the ids before the request's
        ///   first token of the batch (`NewSlot::context`), led by the model's fill id
        ///   (`ops::family::TokenHistory::fill`) for each position before the request's first
        ///   token.
        /// - In a decode batch (`decode`), a new slot's request continues from a token another
        ///   engine sampled, so the slot's commit state starts as that engine's commit left it:
        ///   the row's input token as the next input token, the token's position as the logical
        ///   position, the row's draw position as the sampling position, and the token's cache
        ///   position as the slot's length. A prefill's commit states the slot's state itself.
        ///
        /// # Errors
        ///
        /// [`Error::Invalid`] for a slot the runner holds no state for, a new slot of a decode
        /// batch that no row of the batch runs on, a context longer than the model's history, or a
        /// row whose values no slot state holds; the driver's refusal of a copy.
        pub(crate) fn start(
            &mut self,
            columns: &Columns,
            new_slots: &[NewSlot],
            decode: bool,
        ) -> Result<()> {
            let row_bytes = u64::from(self.vocabulary) * 4;

            for new in new_slots {
                let own = slot_row(new.slot, self.slots)?;

                // An empty history is a zeroed row, which the device fills without a copy.
                if new.history.is_empty() {
                    self.zero(Table::Counts, u64::from(own) * row_bytes, self.vocabulary)?;
                } else {
                    let row = crate::batch::columns::count_row(
                        self.slots,
                        self.vocabulary,
                        own,
                        &new.history,
                    )?;
                    self.write(Table::Counts, u64::from(own) * row_bytes, &row)?;
                }

                if !new.bias.is_empty() || new.allowed.is_some() {
                    let row = crate::batch::columns::bias_row(
                        self.slots,
                        self.vocabulary,
                        own,
                        &new.bias,
                        new.allowed.as_deref(),
                    )?;
                    self.write(Table::Bias, u64::from(own) * row_bytes, &row)?;
                }

                if let Some((_, history)) = self.context {
                    let width = history.width as usize;
                    let Some(fill) = width.checked_sub(new.context.len()) else {
                        return Err(Error::Invalid(format!(
                            "a context of {} ids for a model that reads {width} before a token",
                            new.context.len()
                        )));
                    };

                    let mut row = vec![history.fill; fill];
                    row.extend_from_slice(&new.context);
                    self.write(
                        Table::Context,
                        u64::from(own) * 4 * u64::from(history.width),
                        &row,
                    )?;
                }
                // The slot's request has proposed nothing yet: its future row holds the token it
                // continues from (the commit or the decode start below installs it) and no
                // proposal, so no step computes the proposals of the slot's earlier request. Its
                // future tokens start as a chain: each follows the one before it.
                let row = u64::from(own) * 4 * u64::from(self.width);
                let empty = vec![NO_PROPOSAL; self.width as usize - 1];
                self.write(Table::Future, row + 4, &empty)?;

                let chain: Vec<i32> = (-1..self.width as i32 - 1).collect();
                self.write(Table::Parents, row, &chain)?;

                // The request's state starts in its live block, where a restored checkpoint or an
                // imported state is written before its first row: the ring the slot's previous
                // request left rotated names a spare page that is not the request's.
                self.zero(Table::Rotation, u64::from(own) * 4, 1)?;

                if decode {
                    self.start_decode(new.slot, columns)?;
                }
            }
            Ok(())
        }

        /// Copies `masks`, the ban masks of the step being issued in row order
        /// (`sampler::adjustments`), to the head of the mask table. A step that bans nothing
        /// copies nothing: no row then names a mask.
        ///
        /// # Errors
        ///
        /// [`Error::Invalid`] for more masks than the table holds; the driver's refusal.
        pub(crate) fn ban(&mut self, masks: &[u32]) -> Result<()> {
            let words = ban_words(self.vocabulary) as usize;
            if masks.len() > self.rows as usize * words {
                return Err(Error::Invalid(format!(
                    "{} ban masks for a runner of {} rows",
                    masks.len() / words,
                    self.rows
                )));
            }

            self.write(Table::Bans, 0, masks)
        }

        /// Starts request slot `slot`'s progress from its row of the progress batch `columns`: the
        /// row's first token, the token another engine committed, as its next token, at that
        /// token's rotary, draw and cache positions. The row's other tokens are the device's.
        fn start_decode(&mut self, slot: u32, columns: &Columns) -> Result<()> {
            let own = u64::from(slot_row(slot, self.slots)?);
            let rows = &columns.rows;
            let row = columns
                .slots
                .iter()
                .position(|held| u32::try_from(*held).ok() == Some(slot))
                .ok_or_else(|| {
                    Error::Invalid(format!("new slot {slot} has no row in its decode batch"))
                })?;

            // The row's draw address names its last token's choice, `count − 1` past its first's.
            let stated = || -> Option<(u32, i32, i32, i32)> {
                let token = usize::try_from(*rows.query_offsets.get(row)?).ok()?;
                let end = usize::try_from(*rows.query_offsets.get(row + 1)?).ok()?;
                let id = u32::try_from(*columns.input_ids.get(token)?).ok()?;
                let last = u64::try_from(end.checked_sub(token)?.checked_sub(1)?).ok()?;
                let sampling = columns.draws.get(row)?.position.checked_sub(last)?;

                Some((
                    id,
                    *rows.positions.get(token)?,
                    i32::try_from(sampling).ok()?,
                    *rows.cache_positions.get(token)?,
                ))
            };
            let (id, logical, sampling, length) = stated().ok_or_else(|| {
                Error::Invalid(format!(
                    "row {row} of the decode batch states no input token, position, draw or length \
                     that slot {slot} can start from"
                ))
            })?;

            self.write(Table::Future, own * u64::from(self.width) * 4, &[id])?;
            self.write(Table::Logical, own * 4, &[logical])?;
            self.write(Table::Sampling, own * 4, &[sampling])?;
            self.write(Table::Lengths, own * 4, &[length])
        }

        /// Copies `values` to byte `offset` of `table`, on the stream, from the step's staging turn.
        fn write<T: bytemuck::Pod>(
            &mut self,
            table: Table,
            offset: u64,
            values: &[T],
        ) -> Result<()> {
            let Some(device) = &mut self.device else {
                return Ok(());
            };
            let source: &[u8] = bytemuck::cast_slice(values);
            if source.is_empty() {
                return Ok(());
            }
            let index = device
                .current
                .ok_or(Error::State("slot state was written before its step began"))?;
            let destination = device.table(table, offset, source.len() as u64)?;
            let stream = device.stream.clone();
            let turn = &mut device.turns[index];

            // The bytes take the next free bytes of the turn's last block, or a block of their own.
            let free = turn
                .blocks
                .last()
                .map_or(0, |block| block.len() - turn.used);
            if source.len() > free {
                let bytes = source.len().max(WRITE_BLOCK);
                turn.blocks
                    .push(Arc::new(PinnedBuffer::new(stream.device(), bytes)?));
                turn.used = 0;
            }
            let Some(block) = turn.blocks.last() else {
                return Err(Error::State("the slot state holds no write buffer"));
            };
            let at = turn.used;
            turn.used += source.len();

            // SAFETY: `at + source.len()` bytes lie inside the block, as reserved above, and no
            // copy in flight reads them: the bytes written since `begin` are disjoint, and the turn
            // was taken only once the event behind every earlier copy that read it completed.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source.as_ptr(),
                    block.as_ptr().add(at),
                    source.len(),
                );
            }

            // The destination is `source.len()` bytes of a table, which the callers address by a slot
            // or a row the table holds; the source stays as written until the point recorded behind
            // the turn's copies was passed (`begin`).
            let staged = block.lease().slice(at as u64, source.len() as u64)?;
            let copied = platform::copy(&destination, &staged, &stream)?;
            turn.hold(copied)
        }

        /// Zeroes `words` 32-bit words at byte `offset` of `table`, on the stream.
        fn zero(&mut self, table: Table, offset: u64, words: u32) -> Result<()> {
            let Some(device) = &mut self.device else {
                return Ok(());
            };
            // The destination is a row of a table, which the caller addresses by a slot the table
            // holds.
            let destination = device.table(table, offset, u64::from(words) * 4)?;
            let filled = platform::fill_u32(&destination, 0, &device.stream)?;
            match device.current {
                Some(index) => device.turns[index].hold(filled),
                None => Ok(()),
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use platform::DeviceId;

        /// `bytes` bytes at `address` of the stream's device, once the stream passed what it was
        /// given before.
        fn read(stream: &Stream, from: &Lease) -> Vec<u8> {
            let mut host = vec![0_u8; from.bytes() as usize];
            platform::copy_to_host(&mut host, from, stream).unwrap();
            host
        }

        /// The future tokens and their parents of `slots`, `(future, parents)` row by row, as the
        /// stream left them.
        fn futures(slots: &Slots) -> (Vec<Vec<u32>>, Vec<Vec<i32>>) {
            let device = slots.device.as_ref().unwrap();
            let width = slots.width as usize;
            let bytes = (slots.slots as usize + 1) * width * 4;
            let rows = |table: Table| -> Vec<Vec<u32>> {
                let held = read(
                    &device.stream,
                    &device.table(table, 0, bytes as u64).unwrap(),
                );
                let words: &[u32] = bytemuck::cast_slice(&held);
                words.chunks(width).map(<[u32]>::to_vec).collect()
            };
            let parents = rows(Table::Parents)
                .into_iter()
                .map(|row| row.into_iter().map(|word| word as i32).collect())
                .collect();
            (rows(Table::Future), parents)
        }

        /// The slot memory counts the draft distributions, `[slots + 1, width − 1, vocabulary]` F32,
        /// exactly where the slots keep them and a slot's next step holds proposed tokens, so they
        /// come out of what the cache is given.
        #[test]
        fn the_slot_memory_holds_draft_distributions_only_where_verifications_read_them() {
            let (slots, vocabulary, rows) = (3, 40, 4);
            let bytes = |width, distributions| {
                Slots::bytes(slots, vocabulary, rows, width, (None, distributions))
            };

            let table = (4 * 3 * 40 * 4_u64).next_multiple_of(ALIGNMENT);
            assert_eq!(bytes(4, true) - bytes(4, false), table);
            assert_eq!(bytes(1, true), bytes(1, false));
        }

        /// A shape whose verifications read draft distributions the serving slots keep none of holds
        /// a future of its own at the serving width, its distributions with it; a shape over slots
        /// that keep them reads them in place, and one that reads none leaves them alone.
        #[test]
        fn a_shape_that_reads_draft_distributions_holds_a_future_that_keeps_them() {
            let serving = Slots::new(None, 3, 40, 4, 4, (None, false)).unwrap();
            assert!(serving.distributions().is_none());
            assert!(!serving.holds_less(4, false));
            assert!(serving.holds_less(2, true));

            let reading = serving.with_future(2, true).unwrap();
            assert_eq!(reading.future().dims()[1], 4);
            assert_eq!(reading.distributions().unwrap().dims(), [4, 3, 40]);
            assert_eq!(
                serving.future_bytes(2, true) - serving.future_bytes(2, false),
                (4 * 3 * 40 * 4_u64).next_multiple_of(ALIGNMENT)
            );

            assert!(!reading.holds_less(4, true));
            assert!(reading.with_future(4, true).is_err());
            assert!(reading.shared().keeping(false).distributions().is_none());
            assert!(reading.shared().keeping(true).distributions().is_some());
        }

        /// A shape of a wider stride holds a future of its own, which starts as a request's start
        /// leaves a slot (no proposal, a chain of parents) and leaves the serving tables as they
        /// were; the switch hands it each slot's next token, as the steps launched before left it,
        /// and a rollback hands the token back, dropping the wider future's proposals. Every other
        /// table stays the one both shapes read, and each padding row stays zero.
        #[test]
        #[ignore = "requires a CUDA device"]
        fn a_wider_shape_takes_the_slots_next_tokens_at_the_switch_and_hands_them_back() {
            let stream = Stream::with_least_priority(DeviceId(0)).unwrap();
            let (slots, vocabulary, rows) = (3, 40, 4);
            let mut serving = Slots::new(
                Some(stream.clone()),
                slots,
                vocabulary,
                rows,
                1,
                (None, false),
            )
            .unwrap();

            // Each slot's next token, as a step's commit leaves it.
            serving.begin().unwrap();
            serving.write(Table::Future, 0, &[11_u32, 12, 13]).unwrap();
            let wider = serving.with_future(4, false).unwrap();
            assert_eq!(wider.future().dims()[1], 4);
            let address = |slots: &Slots, table: Table| {
                let device = slots.device.as_ref().unwrap();
                device.table(table, 0, 4).unwrap().address()
            };
            assert_eq!(
                address(&serving, Table::Counts),
                address(&wider, Table::Counts)
            );
            assert_ne!(
                address(&serving, Table::Future),
                address(&wider, Table::Future)
            );
            assert_eq!(
                futures(&wider),
                (
                    vec![vec![0, NO_PROPOSAL, NO_PROPOSAL, NO_PROPOSAL]; 3]
                        .into_iter()
                        .chain([vec![0; 4]])
                        .collect(),
                    vec![vec![-1, 0, 1, 2]; 3]
                        .into_iter()
                        .chain([vec![0; 4]])
                        .collect(),
                )
            );

            serving.carry(&wider).unwrap();
            let (future, parents) = futures(&wider);
            assert_eq!(
                future,
                [
                    vec![11, NO_PROPOSAL, NO_PROPOSAL, NO_PROPOSAL],
                    vec![12, NO_PROPOSAL, NO_PROPOSAL, NO_PROPOSAL],
                    vec![13, NO_PROPOSAL, NO_PROPOSAL, NO_PROPOSAL],
                    vec![0; 4],
                ]
            );
            assert_eq!(parents[0], [-1, 0, 1, 2]);
            assert_eq!(futures(&serving).0, [vec![11], vec![12], vec![13], vec![0]]);

            // The wider shape serves: its steps advance the slots and propose drafts; a rollback
            // hands the next tokens back alone.
            let device = wider.device.as_ref().unwrap();
            let advanced: [u32; 8] = [21, 5, 22, 6, 23, 7, 0, 0];
            let staged: &[u8] = bytemuck::cast_slice(&advanced);
            // Rows 0 and 1 hold a next token and one draft each in their first two columns.
            for row in 0..2_u64 {
                let to = device.table(Table::Future, row * 16, 8).unwrap();
                let from = &staged[row as usize * 8..][..8];
                drop(platform::copy_from_host(&to, from, &stream).unwrap());
            }
            wider.carry(&serving).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(futures(&serving).0, [vec![21], vec![22], vec![13], vec![0]]);
            assert_eq!(futures(&serving).1, [vec![-1], vec![-1], vec![-1], vec![0]]);

            // Two values over one future hand nothing over, and a width no wider is refused.
            serving.carry(&serving.with_rows(2).unwrap()).unwrap();
            assert!(wider.with_future(4, false).is_err());
        }
    }
}

pub(crate) use columns::{
    BOUNDS, Column, Layout, PROGRESS_FIELDS, Refusal, SAMPLED_FIELDS, fill, idle, refusals,
    slot_row, without_writes,
};
pub(crate) use content::ContentState;
pub(crate) use slots::Slots;
