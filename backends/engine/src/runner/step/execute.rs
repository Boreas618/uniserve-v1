//! Execution stage: forward dispatch, CUDA graph replay, `Forward`/`Runner` implementations,
//! and shadow/sanitizer probe forwards for [`super::ModelRunner`].

use super::commit::{Stated, successors};
use super::*;
use crate::batch::{Columns, NewSlot};
use crate::runner::graphs::Profiles;
use std::collections::BTreeSet;

impl ModelRunner {
    /// Serves one step of `batch` over `tables` and observes its end on the runner's stream:
    /// everything of [`Runner::execute`].
    fn serve(
        &mut self,
        batch: &ScheduleOutput,
        tables: &PageTable,
    ) -> Result<Event<Completed, BatchOutput>> {
        if !batch.media.is_empty() {
            return Err(Error::Invalid(format!(
                "batch {} carries media rows, which a token step serves none of",
                batch.id.0
            )));
        }
        let started = Instant::now();

        // A join names no call: it is this member's part in a step of the union.
        if batch.shape.is_expert_join() {
            return self.join_step(batch, started);
        }

        // Any other batch that names no call has no rows: it carries the table's changes and the
        // copies alone, which reached the runner before it, and computes nothing. Its output
        // names no call, and the worker observes the copies' end apart from it. The runner issued
        // nothing.
        if batch.requests.is_empty() && batch.columns.calls() == 0 {
            return Ok(Event::pending(BatchOutput::default(), Vec::new(), Vec::new()).wait()?);
        }

        let result = (|| -> Result<Event<Completed, BatchOutput>> {
            let flight = self.launch(batch, tables, started)?;
            let readback = self.flight.readback()?;
            land(readback, &self.store, batch, flight)
        })();
        if let Some(member) = self.union.as_mut() {
            member.release_step_lease();
        }
        result
    }

    /// Whether the step of `batch` may land after the runner launched the next one
    /// ([`Runner::start`]): a batch with rows, on a runner whose graphs hold a device, carrying no
    /// staged vision content rows. Both standard TP/DP runners and expert-parallel union runners
    /// overlap host preparation with in-flight GPU steps: `Transport::step` writes the step
    /// capacity stream-ordered (`cuMemsetD32Async`), `UnionLease` tracks leases per round, and
    /// `Flight` retains each step's collective lease until the lander observes completion. Every
    /// other batch is served by [`Runner::execute`] alone.
    fn overlaps(&self, batch: &ScheduleOutput) -> bool {
        batch.media.is_empty()
            && self.flight.has_device()
            && (self.active.content.is_none() || batch.columns.vision.is_empty())
            && !batch.shape.is_expert_join()
            && !(batch.requests.is_empty() && batch.columns.calls() == 0)
    }

    /// Issues one step of `batch`, a batch with rows, over `tables`, which the runner took at
    /// `started`: steps 1 to 7 of the module documentation, the last the copy of the step's
    /// outputs to the host behind the others. Nothing of the step is waited for; the returned
    /// flight is what `land` reads once the device completed it.
    fn launch(
        &mut self,
        batch: &ScheduleOutput,
        tables: &PageTable,
        started: Instant,
    ) -> Result<Flight> {
        if self.union.as_ref().is_some_and(Member::experts_only) {
            return Err(Error::Invalid(format!(
                "batch {} reached a member of an expert union that holds experts alone and \
                 serves no request",
                batch.id.0
            )));
        }
        if !batch.columns.state_copies.is_empty() && self.page_work.is_none() {
            return Err(Error::Invalid(format!(
                "batch {} carries state copies, and the runner was given nothing that issues \
                 them",
                batch.id.0
            )));
        }

        let id = batch.id.0;
        span::begin(Stage::CopyIn, id);
        let (bucket, refused, union_agreed) = match self.staged.take() {
            Some(staged) if staged.batch_id == batch.id => {
                let base = staged.base;
                let (bucket, union_agreed) = self.align_union_bucket(batch, base.clone())?;
                if bucket != base
                    && let Err(error) = self
                        .active
                        .graphs
                        .rebind_prepared(self.writer(&bucket), &bucket)
                {
                    if union_agreed {
                        self.active.graphs.abort_pending_launch(None);
                    }
                    if let Some(member) = self.union.as_mut() {
                        member.release_step_lease();
                    }
                    return Err(error);
                }
                (bucket, staged.refused, union_agreed)
            }
            _ => self.stage_and_align_direct(batch, tables)?,
        };
        span::end(Stage::CopyIn, id);

        let step_lease = self.union.as_mut().and_then(Member::take_step_lease);
        self.issue_step_flight(id, bucket, refused, started, union_agreed, step_lease)
    }

    /// Chooses a bucket, filters refused calls, agrees expert-union capacity (when in a union),
    /// and writes inputs directly into the pinned `InputBuffer` slot (eliminating the intermediate
    /// `self.inputs` host memcpy on single-host EP/DP/TP steps), then stages slots and pre-replay
    /// page work.
    fn stage_and_align_direct(
        &mut self,
        batch: &ScheduleOutput,
        tables: &PageTable,
    ) -> Result<(Bucket, Vec<Refusal>, bool)> {
        let base = self.choose(batch)?;
        let refused = self.refusals(batch, tables)?;
        let inert;
        let laid = match refused.is_empty() {
            true => batch,
            false => {
                let columns = stage::without_writes(&batch.columns, &refused)
                    .map_err(|error| Error::Invalid(format!("batch {}: {error}", batch.id.0)))?;
                inert = ScheduleOutput {
                    columns,
                    ..batch.clone()
                };
                &inert
            }
        };
        if !batch.shape.mode.is_progress() {
            self.place_content(laid)?;
        }

        let (bucket, union_agreed) = self.align_union_bucket(batch, base)?;
        let staged = (|| -> Result<()> {
            let masks = self.prepare_direct_inputs(laid, &bucket)?;

            self.active.slots.begin()?;
            let slots_staged = (|| -> Result<()> {
                self.active
                    .slots
                    .start(&batch.columns, &batch.new_slots, bucket.is_decode())?;
                self.update_slot_rotations(
                    &batch.new_slots,
                    &batch.columns.rows.calls,
                    bucket.stride(),
                );
                if !masks.is_empty() {
                    self.active.slots.ban(&masks)?;
                }
                Ok(())
            })();
            let finished = self.active.slots.finish();
            slots_staged?;
            finished?;
            if let Some(hook) = self.page_work.as_mut() {
                hook(PageWork::BeforeReplay(laid, tables))?;
            }
            Ok(())
        })();
        if let Err(error) = staged {
            if union_agreed {
                self.active.graphs.abort_pending_launch(None);
            }
            if let Some(member) = self.union.as_mut() {
                member.release_step_lease();
            }
            return Err(error);
        }
        Ok((bucket, refused, union_agreed))
    }

    /// Chooses a bucket, filters refused calls, stages vision content, input columns directly
    /// into the pinned `InputBuffer` slot, slot state, and pre-replay page work, returning
    /// `(base_bucket, refused)`.
    fn stage_batch_inputs(
        &mut self,
        batch: &ScheduleOutput,
        tables: &PageTable,
    ) -> Result<(Bucket, Vec<Refusal>)> {
        let base = self.choose(batch)?;
        let refused = self.refusals(batch, tables)?;
        let inert;
        let laid = match refused.is_empty() {
            true => batch,
            false => {
                let columns = stage::without_writes(&batch.columns, &refused)
                    .map_err(|error| Error::Invalid(format!("batch {}: {error}", batch.id.0)))?;
                inert = ScheduleOutput {
                    columns,
                    ..batch.clone()
                };
                &inert
            }
        };
        if !batch.shape.mode.is_progress() {
            self.place_content(laid)?;
        }

        let masks = self.prepare_direct_inputs(laid, &base)?;

        self.active.slots.begin()?;
        let staged = (|| -> Result<()> {
            self.active
                .slots
                .start(&batch.columns, &batch.new_slots, base.is_decode())?;
            self.update_slot_rotations(&batch.new_slots, &batch.columns.rows.calls, base.stride());
            if !masks.is_empty() {
                self.active.slots.ban(&masks)?;
            }
            Ok(())
        })();
        let finished = self.active.slots.finish();
        staged?;
        finished?;
        if let Some(hook) = self.page_work.as_mut() {
            hook(PageWork::BeforeReplay(laid, tables))?;
        }
        Ok((base, refused))
    }

    /// Negotiates expert-union capacity and local barrier round when the runner belongs to a
    /// union, returning `(effective_bucket, union_agreed)`.
    fn align_union_bucket(
        &mut self,
        batch: &ScheduleOutput,
        base: Bucket,
    ) -> Result<(Bucket, bool)> {
        let Some(shape) = self.union.as_ref().map(Member::shape) else {
            return Ok((base, false));
        };
        // Match `Column::LiveTokens` written by `stage::columns::write_token_columns`: a strided
        // verification step reads `stride` device-staged tokens per live request row (even when
        // `batch.columns.tokens()` carries fewer host-staged tokens), so the agreed exchange
        // capacity must cover `calls * stride`. For packed prefill (`stride == 0`), advertise at
        // least `base.tokens` so sibling ranks (`expert_join` / `verify`) select the exact same
        // capacity class when a prompt lands inside a prefill bucket whose smallest class exceeds
        // the compact decode class (e.g. `pt = 1500` in `prefill/2048` when the classes are
        // `[1536, 8192]`).
        let tokens = union_step_tokens(batch, &base);
        let asked = plan::asked_parts(&self.active.buckets, &base);
        let exchange_sig = self.exchange_signature(&base, &shape);
        let agreed = loop {
            let Some(member) = self.union.as_mut() else {
                return Ok((base, false));
            };
            let agreed = member.enter(tokens, asked, self.eager.get(), exchange_sig, batch)?;
            if agreed.deferred {
                self.launch_deferred_join(agreed)?;
                continue;
            }
            break agreed;
        };
        if agreed.eager {
            self.eager.set(true);
        }
        self.active.graphs.set_align_step(agreed.round);

        let prepared = (|| -> Result<Bucket> {
            let bucket = at_capacity(&self.active.buckets, &base, agreed)?;
            if let (Some(member), Some(stream)) = (self.union.as_mut(), &self.stream) {
                member.write(agreed.capacity, stream)?;
            }
            Ok(bucket)
        })();
        match prepared {
            Ok(bucket) => Ok((bucket, true)),
            Err(error) => {
                self.active.graphs.abort_pending_launch(None);
                if let Some(member) = self.union.as_mut() {
                    member.release_step_lease();
                }
                Err(error)
            }
        }
    }

    /// Brackets GPU timing events around the forward/replay launch and issues async D2H readback.
    fn issue_step_flight(
        &self,
        id: u64,
        bucket: Bucket,
        refused: Vec<Refusal>,
        started: Instant,
        union_agreed: bool,
        step_lease: Option<Arc<crate::process::control::collective_lease::StepLeaseGuard>>,
    ) -> Result<Flight> {
        let (Ok(readback), Some(stream)) = (self.flight.readback(), self.stream.as_ref()) else {
            if union_agreed {
                self.active.graphs.abort_pending_launch(None);
            }
            return Err(Error::State(
                "the runner's graphs hold no device to read a step from",
            ));
        };

        let timing_pair = {
            let start_ev = Readback::take_timing_event(readback);
            let end_ev = Readback::take_timing_event(readback);
            start_ev.record(stream).ok().map(|()| (start_ev, end_ev))
        };

        let launched = Instant::now();
        span::begin(Stage::Launch, id);
        let outputs = self
            .active
            .graphs
            .bracket_step(|| {
                self.active
                    .graphs
                    .launch_step(self.writer(&bucket), &bucket, self.eager.get())
            })
            .inspect_err(|_| {
                if union_agreed {
                    self.active.graphs.abort_pending_launch(None);
                }
            })?;
        span::end(Stage::Launch, id);

        let timing = timing_pair.and_then(|(start_ev, end_ev)| {
            end_ev
                .record(stream)
                .ok()
                .map(|()| (start_ev, end_ev, Instant::now()))
        });

        span::begin(Stage::CopyOut, id);
        let pending = Readback::issue(readback, &outputs, stream, || {
            self.active.graphs.outputs_bytes()
        })?;

        Ok(Flight {
            bucket,
            refused,
            pending,
            candidates: self.active.config.candidates,
            vocabulary: self.active.model.vocabulary(),
            started,
            launched,
            timing,
            step_lease,
        })
    }

    /// Scores every token of a scoring bucket against its target: `[logprobs, ranks]`, then
    /// the candidates' `[values, ids]` when the sampler reports any, each over the bucket's
    /// tokens.
    ///
    /// Every token's logits are `logits(start, count)`, the bucket's tokens `start..start +
    /// count`: projected in chunks bounded by the runner's largest single-step logits width so
    /// prompt scoring never expands the runner's scratch footprint beyond its declared decode /
    /// verify buckets (each chunk is a fixed sequence of launches). A token that names no target
    /// is scored all the same and reports rank zero.
    fn score_prompt(
        &self,
        bucket: &Bucket,
        logits: impl Fn(usize, usize) -> Result<Tensor>,
    ) -> Result<Vec<Tensor>> {
        let tokens = bucket.tokens as usize;
        let targets = self.column(Column::Targets, tokens)?;
        let chunk_rows = self
            .active
            .buckets
            .iter()
            .map(Bucket::logits)
            .max()
            .unwrap_or(1)
            .max(1) as usize;

        let mut chunks: Vec<Vec<Tensor>> = Vec::new();
        let mut start = 0;
        while start < tokens {
            let count = chunk_rows.min(tokens - start);

            // The chunk's logits are returned to the allocator before the next chunk's are
            // taken.
            let scores = {
                let logits = logits(start, count)?;
                self.score_logits(&logits, &targets.narrow(0, start, count)?)?
            };

            for (kind, part) in scores.into_iter().enumerate() {
                match chunks.get_mut(kind) {
                    Some(parts) => parts.push(part),
                    None => chunks.push(vec![part]),
                }
            }
            start += count;
        }

        chunks
            .iter()
            .map(|parts| Ok(Tensor::cat(parts, 0)?))
            .collect()
    }
}

impl ModelRunner {
    /// Settles the state rings of the request slots `slot` names, every one for `None`, into
    /// their live blocks (`hlse::progress`, the slots' rings): a slot whose rotation names a
    /// spare page has that page of every layer field copied into its live block
    /// (`hlse::context::CopyPages`), and every settled slot's rotation returns to its live
    /// block. The copies and the reset are issued on the runner's stream behind every step
    /// launched before, and the rotation is read on the device, so they settle whatever those
    /// steps commit.
    ///
    /// The base settles a ring before the slot's live block leaves the runner's rings: before a
    /// lend copies the request's live block to another engine, and before a switch to another
    /// shape, whose rings hold other spares. Nothing is copied for a runner of no strided bucket,
    /// whose rings are the live blocks alone.
    ///
    /// The settle runs eagerly through the runner's graphs ([`Graphs::run_eager`]), as every
    /// computation of the runner outside a captured step does: the model's packages entered, the
    /// graphs' staging buffer lent, under the serving generation, whose modules hold its kernels
    /// because the runner states its two forms as eager buckets ([`ModelRunner::settle_buckets`])
    /// that every profile of the runner computes.
    ///
    /// # Errors
    ///
    /// A slot outside the runner's; what the operators refuse.
    pub(crate) fn settle(&self, slot: Option<u32>) -> Result<()> {
        if self.settle_buckets().is_empty() {
            return Ok(());
        }
        let (first, count) = match slot {
            Some(slot) => (stage::slot_row(slot, self.active.config.slots)? as usize, 1),
            None => (0, self.active.config.slots as usize),
        };

        // The closure states the settle's own error, which the graphs' eager run passes through.
        self.active
            .graphs
            .run_eager(self.active.model.packages(), 0, || {
                self.settle_rows(first, count)
            })?;
        let mut rotated = self.slot_rotated.borrow_mut();
        match slot {
            Some(_) => {
                if let Some(entry) = rotated.get_mut(first) {
                    *entry = false;
                }
            }
            None => rotated.fill(false),
        }
        Ok(())
    }

    /// Updates [`ModelRunner::slot_rotated`] after [`Slots::start`]: fresh slots start at
    /// rotation 0, and only strided steps (`stride > 1`) can advance a slot's state-ring rotation
    /// onto a spare page (`hlse::progress::Commit`).
    fn update_slot_rotations(
        &self,
        new_slots: &[NewSlot],
        calls: &[crate::batch::Row],
        stride: u32,
    ) {
        if self
            .active
            .state
            .as_ref()
            .is_none_or(|state| state.spares.is_none())
        {
            return;
        }
        record_slot_rotations(
            &mut self.slot_rotated.borrow_mut(),
            self.active.config.slots,
            new_slots,
            calls,
            stride,
        );
    }

    /// The buckets of the settle ([`ModelRunner::settle`]) a runner whose slots own state rings
    /// states among its eager buckets, none for any other runner: the settle of every slot (rows
    /// the runner's slots) and of one slot (one row), whose launches differ in their operands'
    /// ranks and so in their kernels. A bucket's forward settles the slots it covers from the
    /// first ([`ModelRunner::forward_step`]); a profile runs it under the meta context, so every
    /// generation the runner serves resolves the settle's kernels with its steps'.
    pub(crate) fn settle_buckets(&self) -> Vec<Bucket> {
        let rings = self
            .active
            .state
            .as_ref()
            .is_some_and(|state| state.spares.is_some());
        if !rings {
            return Vec::new();
        }

        let slots = self.active.config.slots;
        let settle = |rows| Bucket::step(SETTLE, crate::batch::StepMode::DEFAULT, rows, 0);
        let mut buckets = vec![settle(slots)];
        if slots > 1 {
            buckets.push(settle(1));
        }
        buckets
    }

    /// The settle of `count` request slots' state rings from slot row `first` on
    /// ([`ModelRunner::settle`]), under the context and packages the caller entered.
    fn settle_rows(&self, first: usize, count: usize) -> Result<()> {
        let Some(state) = self.active.state.as_ref() else {
            return Ok(());
        };
        let Some(spares) = state.spares.as_ref() else {
            return Ok(());
        };
        let slots = self.active.config.slots as usize;
        let (fields, ring) = (state.aligns.dim(0)?, state.ring());
        let arena = state.arena.typed(DType::U8)?;
        let device = state.table.device();

        // The slots' live blocks, `[count, fields]` page indices at each field's alignment
        // (`NO_PAGE` for a slot that holds none), as `[fields, count]` byte offsets.
        let live = state
            .table
            .narrow(0, first, count)?
            .narrow(1, 0, 1)?
            .reshape((count, fields))?;
        // Whether each slot holds a live block, `[count]`: a slot's request holds a page of every
        // field or of none, so its first field's page says (`u32::MAX` names no page).
        let held = live.narrow(1, 0, 1)?.reshape(count)?.ne(u32::MAX)?;
        let aligns = state.aligns.to_dtype(DType::I64)?.unsqueeze(0)?;
        let into = live
            .to_dtype(DType::I64)?
            .broadcast_mul(&aligns)?
            .transpose(0, 1)?
            .contiguous()?;

        // Slot `s`'s spare `i` is column `s · (ring − 1) + i` of the spares: its ring page
        // `i + 1`. A slot whose ring stands at its live block, or that holds none, copies
        // nothing (−1). Computed in exact `i64` arithmetic without `f64` round-trip.
        let rotation = self.active.slots.rotation().narrow(0, first, count)?;
        let stride = Tensor::full((ring - 1) as i64, count, device)?;
        let minus_one = Tensor::full(-1_i64, count, device)?;
        let column = Tensor::arange(first as i64, (first + count) as i64, device)?
            .mul(&stride)?
            .add(&minus_one)?
            .add(&rotation.to_dtype(DType::I64)?)?;
        let moved = rotation.gt(0_u32)?.mul(&held)?;
        let none = Tensor::full(-1_i64, count, device)?;
        let pick = moved.where_cond(&column, &none)?.to_dtype(DType::I32)?;

        let from = spares.reshape((fields, slots * (ring - 1)))?;
        ops::call::<ops::rows::CopyPages>(ops::rows::PagesArgs {
            arena: ops::operand(&arena)?,
            into: ops::operand(&into)?,
            from: ops::operand(&from)?,
            pick: ops::operand(&pick)?,
            bytes: ops::operand(&state.bytes)?,
            page: state.page,
        })?;

        // Behind the copies on the stream: every settled ring stands at its live block.
        rotation.zero_set()?;
        Ok(())
    }
}

impl ModelRunner {
    /// The step of `bucket` over the runner's input tensors ([`Forward::forward`]), with the
    /// hidden states its model's step computed, `[tokens, hidden]`: what the resident shadow
    /// sandbox computes its probe steps' logits from (`ModelRunner::shadow_forward`). `None` for
    /// a join, which computes no row of its own. It runs through graphs that entered the model's
    /// packages ([`Forward::packages`]), where the base's operators resolve as the model's do.
    pub(super) fn forward_step(&self, bucket: &Bucket) -> Result<(Vec<Tensor>, Option<Tensor>)> {
        if bucket.function == SETTLE && self.settle_buckets().contains(bucket) {
            self.settle_rows(0, bucket.rows as usize)?;
            return Ok((Vec::new(), None));
        }
        if !self.active.buckets.contains(bucket) {
            return Err(Error::Invariant(format!(
                "bucket {bucket} is none the runner states"
            )));
        }
        self.partition(&bucket.function)?;

        let exchange = match &self.regions {
            Some(regions) => Some(regions.exchange(bucket.capacity)?),
            None => None,
        };
        let joins =
            bucket.is_expert_join() || self.regions.as_ref().is_some_and(Regions::experts_only);
        let joined_fn = self
            .active
            .buckets
            .iter()
            .find(|b| b.mode.is_progress())
            .or_else(|| self.active.buckets.iter().find(|b| b.is_prefill()))
            .map_or_else(|| bucket.function.clone(), |b| b.function.clone());
        let joined = Bucket::step(joined_fn, crate::batch::StepMode::DECODE_GREEDY, 1, 1);
        let parts = bucket.microbatches;
        let bucket = match joins {
            true => &joined,
            false => bucket,
        };

        let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
        let (stride, logits) = (bucket.stride() as usize, bucket.logits() as usize);
        let table_rows = self.column(Column::TableRows, rows)?;
        let mut pages = self.gathered_pages(&table_rows)?;
        let prepared = self.prepare((rows, tokens, stride), &mut pages)?;
        let lent_state = match (self.active.state.as_ref(), prepared.state_pages.as_ref()) {
            (Some(state), Some(live)) => Some(self.state_columns(
                state,
                (live, &prepared.checkpoints, &prepared.checkpoint_pages),
                (prepared.step_pages.as_ref(), stride),
            )?),
            _ => None,
        };
        let batch = self.build_forward_batch(bucket, &prepared, lent_state.as_ref())?;
        let record = self.build_sampling_record(bucket, &prepared)?;
        let sampling_param = match record.draws {
            None => record.parameters.narrow(1, 0, 0)?,
            Some(_) => record.parameters.clone(),
        };

        let step = Step {
            function: bucket.function.as_ref(),
            batch: &batch,
            inputs: (&prepared.ids, &batch.logits_rows, &sampling_param),
            pages: &pages,
            state: lent_state.as_ref().map(|lent| &lent.arena),
            exchange: exchange.as_ref(),
            record: &record,
        };
        let step_out = self.step_model(&step, parts, joins)?;
        if joins {
            return Ok((Vec::new(), None));
        }
        self.finalize_step_outputs(bucket, &prepared, &pages, record, step_out, logits)
    }

    /// Assembles the [`ForwardBatch`] handed to the model package for `bucket`.
    fn build_forward_batch(
        &self,
        bucket: &Bucket,
        prepared: &Prepared,
        lent_state: Option<&super::LentState>,
    ) -> Result<ForwardBatch> {
        let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
        let (stride, logits) = (bucket.stride() as usize, bucket.logits() as usize);
        let queries = self.column(Column::Queries, rows)?;
        let contexts = match self.active.slots.context() {
            Some(table) => Some(table.index_select(&self.column(Column::SlotRows, rows)?, 0)?),
            None => None,
        };
        let content = self.active.content.as_ref().filter(|_| stride == 0);
        let query_offsets = self.column(Column::QueryOffsets, rows + 1)?;
        let logits_rows = self.column(Column::LogitsRows, logits)?;
        let stateful = lent_state.is_some();
        let batch = ForwardBatch {
            token_ids: contexts.as_ref().map(|_| prepared.ids.clone()),
            token_history: contexts,
            content: match content {
                Some(content) => Some(content.batch(tokens)?),
                None => None,
            },
            positions: prepared.positions.clone(),
            state_offsets: stateful.then(|| query_offsets.clone()),
            state_lens: stateful.then(|| prepared.seq_lens.clone()),
            seq_lens: prepared.seq_lens.clone(),
            query_offsets,
            logits_rows,
            decode: stride > 0,
            page_size: self.active.config.page_size,
            num_tokens: bucket.tokens,
            max_kv_len: self.active.config.max_kv_len,
            queries,
            live_tokens: Some(self.column(Column::LiveTokens, 1)?),
            state_pages: lent_state.map(|lent| lent.pages.clone()),
            checkpoints: lent_state.map(|lent| lent.checkpoints.clone()),
            checkpoint_pages: lent_state.map(|lent| lent.checkpoint_pages.clone()),
            token_pages: lent_state.and_then(|lent| lent.tokens.clone()),
            parents: Some(prepared.parents.clone()),
            draws: Some(prepared.draws.clone()),
            following: Some(prepared.following.clone()),
            draft: self
                .active
                .slots
                .distributions()
                .map(|table| -> Result<Tensor> {
                    let (entries, vocabulary) = (table.dim(0)? * table.dim(1)?, table.dim(2)?);
                    Ok(table.reshape((entries, vocabulary))?)
                })
                .transpose()?,
            draft_rows: Some(prepared.draft_rows.clone()),
        };
        batch.check()?;
        Ok(batch)
    }

    /// Assembles the [`Sampling`] record (parameters, bans, draws, tree successors, and scores)
    /// for `bucket`.
    fn build_sampling_record(&self, bucket: &Bucket, prepared: &Prepared) -> Result<Sampling> {
        let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
        let (stride, logits) = (bucket.stride() as usize, bucket.logits() as usize);
        let parameters = self.column(Column::Parameters, (logits, PARAMETER_COLUMNS as usize))?;
        let adjustments = self.column(Column::Adjustments, (logits, 2))?;
        let bans = self.active.slots.bans().narrow(0, 0, logits)?;
        let sampled_draws = match (bucket.mode.is_greedy(), stride) {
            (true, _) => None,
            (false, 0) => Some(
                prepared
                    .draws
                    .narrow(0, 0, 1)?
                    .reshape(tokens)?
                    .index_select(&self.column(Column::LogitsRows, rows)?, 0)?,
            ),
            (false, _) => Some(prepared.draws.narrow(0, 0, 1)?.reshape(tokens)?),
        };
        let tree = match stride > 1 {
            true => Some((
                prepared.ids.reshape((rows, stride))?,
                prepared.parents.reshape((rows, stride))?,
            )),
            false => None,
        };
        let successors = match (&tree, &sampled_draws) {
            (Some((inputs, parents)), Some(_)) => Some(successors(inputs, parents)?),
            _ => None,
        };
        Ok(Sampling {
            parameters: parameters.clone(),
            slots: self.column(Column::Slots, logits)?,
            counts: self.active.slots.counts().clone(),
            bias: self.active.slots.bias().clone(),
            adjustments,
            bans,
            valid: sampled_draws
                .as_ref()
                .map(|_| Tensor::ones(logits, DType::I32, parameters.device()))
                .transpose()?,
            scores: sampled_draws
                .as_ref()
                .map(|_| self.scores(logits))
                .transpose()?,
            successors: successors
                .as_ref()
                .map(|successors| -> Result<[Tensor; 3]> {
                    Ok([
                        successors.clone(),
                        ops::empty(logits, DType::F32)?,
                        ops::empty(logits, DType::I32)?,
                    ])
                })
                .transpose()?,
            draws: sampled_draws,
            extras: None,
            inputs: tree.as_ref().map(|(inputs, _)| inputs.clone()),
            parents: tree.as_ref().map(|(_, parents)| parents.clone()),
        })
    }

    /// Reconciles successor/prompt scores, runs the progress commit, and packs readback outputs.
    fn finalize_step_outputs(
        &self,
        bucket: &Bucket,
        prepared: &Prepared,
        pages: &[Blocks],
        record: Sampling,
        step_out: crate::package::StepOutput,
        logits: usize,
    ) -> Result<(Vec<Tensor>, Option<Tensor>)> {
        let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
        let stride = bucket.stride() as usize;
        let chosen = step_out.tokens;
        let hidden = step_out.hidden;

        let scores = match (record.scores, record.successors) {
            (Some(scores), Some([successors, logprobs, ranks])) => {
                let stands = chosen.eq(&successors)?;
                let mut outputs = scores.into_outputs();
                outputs[0] = stands.where_cond(&logprobs, &outputs[0])?;
                outputs[1] = stands.where_cond(&ranks, &outputs[1])?;
                outputs
            }
            (scores, _) => scores.map_or_else(Vec::new, Scores::into_outputs),
        };
        let prompt = match bucket.mode.is_scores() {
            true => self.score_prompt(bucket, |start, count| {
                Ok(self
                    .active
                    .model
                    .compute_logits(&hidden.narrow(0, start, count)?)?)
            })?,
            false => Vec::new(),
        };
        let stands = match &step_out.commit {
            Some(commit) => commit.clone(),
            None => Tensor::ones(logits, DType::U32, chosen.device())?,
        };

        let stated = Stated {
            stride,
            chosen: &chosen,
            commit: step_out.commit.as_ref(),
            proposal: step_out.propose.as_ref(),
            prepared: (&prepared.positions, &prepared.drawn, &prepared.parents),
            ids: &prepared.ids,
        };
        let committed = self.commit(&stated, (rows, tokens), pages)?;

        let mut outputs = vec![chosen];
        outputs.extend(scores);
        outputs.extend(record.valid);
        outputs.extend(prompt);
        outputs.push(committed);
        outputs.push(stands);
        outputs.push(prepared.refused.clone());
        Ok((outputs, Some(hidden)))
    }
}

impl Forward for ModelRunner {
    fn buckets(&self) -> Vec<Bucket> {
        let policy = lock(&self.active.policy);
        self.active
            .buckets
            .capture_order()
            .filter(|bucket| policy.captures(bucket))
            .cloned()
            .collect()
    }

    fn eager_buckets(&self) -> Vec<Bucket> {
        let policy = lock(&self.active.policy);
        self.active
            .buckets
            .capture_order()
            .filter(|bucket| !policy.captures(bucket))
            .cloned()
            .chain(self.settle_buckets())
            .collect()
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        Ok(self.forward_step(bucket)?.0)
    }

    fn idle_inputs(&self, bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
        if !self.active.buckets.contains(bucket) {
            return Err(Error::Invariant(format!(
                "bucket {bucket} is none the runner states"
            )));
        }

        // A join's inputs are an idle decode of one row whose row holds no token (`forward`).
        if bucket.is_expert_join() || self.regions.as_ref().is_some_and(Regions::experts_only) {
            return self.join_inputs(columns);
        }

        let idle = stage::idle(
            bucket,
            self.active.config.page_size,
            self.active.config.max_kv_len,
        );
        stage::fill(
            (
                &self.active.layout,
                self.active.config.slots,
                self.active.model.vocabulary(),
                self.bounds(),
            ),
            &idle,
            bucket,
            columns,
        )?;
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.active.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        self.active.model.packages()
    }
}

impl Runner for ModelRunner {
    /// What the runner's graphs carve for a step ([`Graphs::host_staging`]), the step's slot
    /// state turn ([`stage::Slots::staging_bytes`]) and its readback turn, the largest outputs a
    /// step reads back ([`Graphs::outputs_bytes`]).
    fn host_staging(&self) -> u64 {
        let graphs = &self.active.graphs;
        let slots = u64::try_from(self.active.slots.staging_bytes()).unwrap_or(u64::MAX);
        graphs.host_staging(0) + slots + graphs.outputs_bytes()
    }

    /// The encodes of the batch's image blocks ([`stage::ContentState::staging`]). A settle's
    /// eager run ([`ModelRunner::settle_slot`]) is the one eager staging of a step that
    /// [`Runner::host_staging`] states.
    fn staging(&self, batch: &ScheduleOutput) -> u64 {
        match &self.active.content {
            Some(content) => content.staging(&self.active.model, &self.active.graphs, batch),
            None => 0,
        }
    }

    fn serves(&self, shape: &BatchShape) -> bool {
        lock(&self.active.policy).serves(shape)
    }

    fn functions(&self) -> &[String] {
        &self.active.config.functions
    }

    fn missing_buckets(&self, batch: &ScheduleOutput) -> Vec<(Bucket, u64)> {
        // Steady-state fast path: zero overhead once all buckets are installed and no unexamined
        // on-demand buckets remain from a concurrent generation preparation.
        if self.active.graphs.captured_count() >= self.active.buckets.iter().len()
            && !self.active.graphs.has_unexamined()
        {
            return Vec::new();
        }
        if !batch.media.is_empty() || batch.shape.is_media() {
            return Vec::new();
        }
        if batch.shape.is_expert_join() {
            // An expert-join batch carries zero calls/requests; if any join capacity variant was
            // evicted (e.g. by `evict_unused` or `max_resident_graphs` LRU), report it so the
            // union recaptures it asynchronously instead of remaining permanently eager.
            return self
                .active
                .buckets
                .iter()
                .filter(|bucket| bucket.is_expert_join())
                .filter_map(|bucket| {
                    self.active
                        .graphs
                        .needs_capture(bucket)
                        .map(|generation| (bucket.clone(), generation))
                })
                .collect();
        }
        if batch.requests.is_empty() && batch.columns.calls() == 0 {
            return Vec::new();
        }

        let shape = Self::effective_shape(batch);

        if self.union.is_none() && policy::batch_shape(&shape).is_some() {
            let Ok(Some(decision)) = self.decide_policy(batch, &shape, false) else {
                return Vec::new();
            };
            if let Decision::Replay(graph) = decision
                && let Some(bucket) = self.active.buckets.iter().find(|bucket| {
                    bucket.holds(&shape) && policy::shape(bucket).is_some_and(|held| held == graph)
                })
                && let Some(generation) = self.active.graphs.needs_capture(bucket)
            {
                return vec![(bucket.clone(), generation)];
            }
            return Vec::new();
        }

        if self.union.is_none() {
            if let Some(bucket) = self.active.config.buckets.select(&shape)
                && let Some(generation) = self.active.graphs.needs_capture(&bucket)
            {
                return vec![(bucket, generation)];
            }
            return Vec::new();
        }

        // Expert union: capture any uncaptured capacity/microbatch variant of the base bucket
        // so every rank agrees on the agreed capacity class without falling back to a larger size.
        let Some(base) = self.active.config.buckets.select(&shape) else {
            return Vec::new();
        };
        self.active
            .buckets
            .iter()
            .filter(|bucket| {
                bucket.function == base.function
                    && bucket.mode == base.mode
                    && bucket.rows == base.rows
                    && bucket.tokens == base.tokens
                    && bucket.extent == base.extent
            })
            .filter_map(|bucket| {
                self.active
                    .graphs
                    .needs_capture(bucket)
                    .map(|generation| (bucket.clone(), generation))
            })
            .collect()
    }

    fn leave_union(&mut self) -> Option<crate::runner::UnionMember> {
        self.union.take().map(crate::runner::UnionMember::new)
    }

    fn quiesce_union(&mut self) -> Result<()> {
        while let Some(agreed) = match self.union.as_mut() {
            Some(member) => member.agree_barrier()?,
            None => None,
        } {
            let result = (|| -> Result<()> {
                let _ = self.run_agreed_join(agreed, None)?;
                let _ = self.active.graphs.observe()?;
                Ok(())
            })();
            if let Some(member) = self.union.as_mut() {
                member.release_step_lease();
            }
            result?;
        }
        Ok(())
    }

    /// The runner's forward over `graphs` backed by an independent cloned `PackageModel` (fresh
    /// Wasm model + `Kernels` stores over the already-cached weights): shares the model's device
    /// weights and fixed-address slot/cache/state views while never sharing any Wasm store mutex
    /// with the serving worker thread.
    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        let model = self.active.model.clone_instance()?;
        let shape = self.active.for_capture(model, graphs);
        Ok(Box::new(self.instance(shape)))
    }

    fn capture_pair(&self, capture: Graphs, planning: Graphs) -> Result<crate::runner::Pair> {
        // The capture and planning instances run strictly sequentially on one capture thread, so
        // they share a single isolated `PackageModel` clone that is completely disjoint from the
        // serving worker's `self.active.model`.
        let model = self.active.model.clone_instance()?;
        let capture_runner = self.instance(self.active.for_capture(Arc::clone(&model), capture));
        let planning_runner = self.instance(self.active.for_capture(model, planning));
        Ok((Box::new(capture_runner), Box::new(planning_runner)))
    }

    /// The forward of a shape of `options` over graphs that hold no device, for the profile run
    /// that measures it before anything of it is allocated: its peak, its input values and its
    /// kernels. Every shape of options the runner serves is measured so (module documentation,
    /// "Shapes"), and so is one of options it serves now. A shape of `model`, the model a
    /// generation of other options loads, is measured over it, a load over meta weights.
    ///
    /// # Errors
    ///
    /// As [`ModelRunner::shape`].
    fn measure(
        &self,
        background: &platform::Background,
        options: &GraphOptions,
        model: Option<&crate::runner::model::Model>,
        kernels: &Arc<ops::Generation>,
    ) -> Result<Option<Measure>> {
        let Some(model) = model.map_or(Some(&self.active.model), crate::runner::model::Model::text)
        else {
            return Ok(None);
        };

        // Isolate the off-worker measurement instance's Wasm stores from the serving worker's
        // `self.active.model` so `Worker::measure`'s `profile_run` never contends on serving
        // Wasm locks or mutates `Runtime::axes` concurrently with live batches.
        let isolated = model.clone_instance()?;
        let shape = self.shape(options, &isolated, (background, false), None, |inputs| {
            self.active.graphs.measuring(Arc::clone(kernels), inputs)
        })?;
        let (storage, private) = self.shape_bytes(&shape)?;
        let pages = shape.state.as_ref().map_or(0, |state| state.pages());

        Ok(Some(Measure {
            storage,
            pages,
            private,
            instance: Box::new(self.instance(shape)),
        }))
    }

    fn size(
        &self,
        background: &platform::Background,
        options: &GraphOptions,
        model: Option<&crate::runner::model::Model>,
        kernels: &Arc<ops::Generation>,
    ) -> Result<Option<Measure>> {
        let Some(model) = model.map_or(Some(&self.active.model), crate::runner::model::Model::text)
        else {
            return Ok(None);
        };

        // As `measure`, on an instance of its own, over graphs whose profile run asks each
        // native call's plan entry for its workspace and its device state.
        let isolated = model.clone_instance()?;
        let shape = self.shape(options, &isolated, (background, false), None, |inputs| {
            self.active
                .graphs
                .measuring_workspaces(Arc::clone(kernels), inputs)
        })?;
        let (storage, private) = self.shape_bytes(&shape)?;
        let pages = shape.state.as_ref().map_or(0, |state| state.pages());

        Ok(Some(Measure {
            storage,
            pages,
            private,
            instance: Box::new(self.instance(shape)),
        }))
    }

    fn reshaped(&self) -> Option<(u64, &Graphs)> {
        self.shapes
            .prepared()
            .map(|(number, shape)| (number, &shape.graphs))
    }

    fn trial_shape(&self) -> Option<u64> {
        self.shapes.kept().map(|(number, _)| number)
    }

    fn reshaped_functions(&self) -> &[String] {
        self.shapes
            .prepared()
            .map_or(&[], |(_, shape)| shape.config.functions.as_slice())
    }

    /// The forward of the prepared shape over `graphs`, backed by an isolated `PackageModel`
    /// clone so background capture/planning never contends on the serving worker's Wasm locks.
    fn reshaped_capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        let Some((_, prepared)) = self.shapes.prepared() else {
            return Err(Error::State("the runner prepares no shape"));
        };
        let model = prepared.model.clone_instance()?;
        let shape = prepared.for_capture(model, graphs);
        Ok(Box::new(self.instance(shape)))
    }

    fn reshaped_capture_pair(
        &self,
        background: &platform::Background,
    ) -> Result<(crate::runner::Pair, Vec<Bucket>)> {
        let Some((_, prepared)) = self.shapes.prepared() else {
            return Err(Error::State("the runner prepares no shape"));
        };
        let model = prepared.model.clone_instance()?;
        let capture_runner =
            self.instance(prepared.for_capture(Arc::clone(&model), prepared.graphs.beside()?));
        let all_buckets = Forward::buckets(&capture_runner);
        let planning_runner = self.instance(
            prepared.for_capture(model, prepared.graphs.planning(background, &all_buckets)?),
        );
        Ok((
            (Box::new(capture_runner), Box::new(planning_runner)),
            all_buckets,
        ))
    }

    /// The capture and planning instances of the serving shape computing with an isolated clone of
    /// `model` (disjoint from the serving instance held by [`Runner::prepare_resource`]), each
    /// with the runner policy of `model`'s modules: the buckets the capture instance states are
    /// those that policy captures, or a vision runner's own fixed encoder buckets.
    fn instances(
        &self,
        background: &platform::Background,
        model: &crate::runner::model::Model,
    ) -> Result<Option<crate::runner::Pair>> {
        let Some(model) = model.text() else {
            return Ok(None);
        };

        let isolated = model.clone_instance()?;
        let capture: Box<dyn Forward> = self.remodeled(&isolated, self.active.graphs.beside()?)?;
        // The planning region is the runner's standing one, made at the worker's start for the
        // buckets it captures; a model whose buckets outgrow it computes in a shape of its own.
        let captured = Forward::buckets(self);
        let planning: Box<dyn Forward> = self.remodeled(
            &isolated,
            self.active.graphs.planning(background, &captured)?,
        )?;
        Ok(Some((capture, planning)))
    }

    fn prepare_resource(
        &mut self,
        background: &platform::Background,
        number: u64,
        spec: crate::runner::PrepareConfig<'_>,
    ) -> Result<bool> {
        match spec {
            crate::runner::PrepareConfig::Model(model) => {
                let Some(model) = model.text() else {
                    return Ok(false);
                };
                if self.models.is_active() || self.shapes.prepared().is_some() {
                    return Err(Error::State(
                        "a runner computes with one other model at a time: a generation's model is \
                         held",
                    ));
                }
                let next = self.remodeled(model, self.active.graphs.beside()?)?;
                self.models.prepare(number, next)?;
                Ok(true)
            }
            crate::runner::PrepareConfig::Shape {
                options,
                model,
                kernels,
                region: (region, values, planning, state),
                pages,
                private,
            } => {
                if self.shapes.is_active() {
                    return Err(Error::State(
                        "a runner prepares one shape at a time: a generation's shape is held",
                    ));
                }
                let Some(model) =
                    model.map_or(Some(&self.active.model), crate::runner::model::Model::text)
                else {
                    return Ok(false);
                };
                let model = Arc::clone(model);
                // The shape's private allocations draw the segments they map from the storage
                // booked for them before the worker was held, so none raises the quota here.
                let drawn = private.map(platform::private::draw_from).transpose()?;
                let shape = self.shape(options, &model, (background, true), pages, |inputs| {
                    self.active.graphs.over(
                        background,
                        kernels,
                        region,
                        inputs,
                        (values, planning, state),
                    )
                })?;
                drop(drawn);
                self.shapes.prepare(number, shape)?;
                Ok(true)
            }
        }
    }

    fn switch_resource(&mut self, resource: crate::runner::Resource, number: u64) -> Result<bool> {
        match resource {
            crate::runner::Resource::Model => {
                let active = &mut self.active;
                self.models.switch(number, |kept| {
                    std::mem::swap(&mut active.model, &mut kept.active.model);
                    std::mem::swap(&mut active.policy, &mut kept.active.policy);
                    std::mem::swap(&mut active.drafts, &mut kept.active.drafts);
                    Ok(())
                })
            }
            crate::runner::Resource::Shape => {
                // Validate candidate generation match and complete fallible pre-switch work
                // (`settle`, `graphs.rollback`, `take_over`) before mutating `self.shapes`.
                match self.shapes.prepared() {
                    None => return Ok(false),
                    Some((prepared, _)) if prepared != number => {
                        return Err(Error::Invariant(format!(
                            "generation {number} switches, and the runner prepared the shape of \
                             generation {prepared}"
                        )));
                    }
                    Some(_) => {}
                }
                self.settle(None)?;
                self.active.graphs.rollback(number)?;
                if let Some((_, prepared)) = self.shapes.prepared() {
                    prepared.graphs.take_over(&self.active.graphs)?;
                }
                let active = &mut self.active;
                let cached_decision = &self.cached_decision;
                let staged = &mut self.staged;
                self.shapes.switch(number, |kept| {
                    std::mem::swap(active, kept);
                    *cached_decision.borrow_mut() = None;
                    *staged = None;
                    kept.slots.carry(&active.slots)
                })
            }
        }
    }

    fn commit_resource(
        &mut self,
        resource: crate::runner::Resource,
        number: u64,
    ) -> Result<crate::runner::Committed> {
        match resource {
            crate::runner::Resource::Model => match self.models.commit(number) {
                Some(kept) => Ok(crate::runner::Committed::new(
                    true,
                    Some(crate::runner::Retired::model(kept)),
                )),
                None => Ok(crate::runner::Committed::NONE),
            },
            crate::runner::Resource::Shape => match self.shapes.commit(number) {
                Some(shape) => {
                    shape.graphs.wait()?;
                    Ok(crate::runner::Committed::new(
                        true,
                        Some(crate::runner::Retired::form(Box::new(shape))),
                    ))
                }
                None => Ok(crate::runner::Committed::NONE),
            },
        }
    }

    fn rollback_resource(
        &mut self,
        resource: crate::runner::Resource,
        number: u64,
    ) -> Result<bool> {
        match resource {
            crate::runner::Resource::Model => {
                let active = &mut self.active;
                self.models.rollback(
                    number,
                    |_| Ok(()),
                    || Ok(()),
                    |mut kept| {
                        std::mem::swap(&mut active.model, &mut kept.active.model);
                        std::mem::swap(&mut active.policy, &mut kept.active.policy);
                        std::mem::swap(&mut active.drafts, &mut kept.active.drafts);
                        Ok(())
                    },
                )
            }
            crate::runner::Resource::Shape => {
                if self.shapes.kept().is_some_and(|(kept, _)| kept == number) {
                    self.settle(None)?;
                }
                let active = &mut self.active;
                let cached_decision = &self.cached_decision;
                let staged = &mut self.staged;
                self.shapes.rollback(
                    number,
                    |shape| {
                        shape.graphs.wait()?;
                        drop(shape);
                        Ok(())
                    },
                    || Ok(()),
                    |mut shape| {
                        shape.graphs.take_over(&active.graphs)?;
                        std::mem::swap(active, &mut shape);
                        *cached_decision.borrow_mut() = None;
                        *staged = None;
                        shape.slots.carry(&active.slots)?;
                        shape.graphs.wait()?;
                        drop(shape);
                        Ok(())
                    },
                )
            }
        }
    }

    /// Prepares the inputs of a step of `batch` over `tables`.
    ///
    /// # Errors
    ///
    /// As [`Runner::prepare_inputs`]: a call one of whose tokens names a cache entry that is
    /// missing or read-only refuses the batch here, since a preparation reports no call; a
    /// served step fails that call alone ([`Runner::execute`]).
    fn prepare_inputs(&mut self, batch: &ScheduleOutput, tables: &PageTable) -> Result<Bucket> {
        // Outside a step, a member of an expert union prepares the smallest capacity class of
        // the bucket: the class a step runs follows from its agreement (`execute`).
        let bucket = self.choose(batch)?;

        let refused = self.refusals(batch, tables)?;
        if let Some((_, reason)) = refused.first() {
            return Err(Error::Invalid(format!("batch {}: {reason}", batch.id.0)));
        }
        if !batch.shape.mode.is_progress() {
            self.place_content(batch)?;
        }
        let _ = self.prepare_direct_inputs(batch, &bucket)?;
        Ok(bucket)
    }

    fn prepare_batch(&mut self, batch: &ScheduleOutput, tables: &PageTable) -> Result<()> {
        self.staged = None;
        if !batch.media.is_empty() {
            return Err(Error::Invalid(format!(
                "batch {} carries media rows, which a token step serves none of",
                batch.id.0
            )));
        }
        if batch.shape.is_expert_join() || (batch.requests.is_empty() && batch.columns.calls() == 0)
        {
            return Ok(());
        }
        if self.union.as_ref().is_some_and(Member::experts_only) {
            return Err(Error::Invalid(format!(
                "batch {} reached a member of an expert union that holds experts alone and \
                 serves no request",
                batch.id.0
            )));
        }
        if !batch.columns.state_copies.is_empty() && self.page_work.is_none() {
            return Err(Error::Invalid(format!(
                "batch {} carries state copies, and the runner was given nothing that issues \
                 them",
                batch.id.0
            )));
        }
        let _ = self.flight.readback()?;
        if self.stream.is_none() {
            return Err(Error::State(
                "the runner's graphs hold no device to read a step from",
            ));
        }
        if self.overlaps(batch) {
            self.flight.ensure_lander()?;
        }
        let (base, refused) = self.stage_batch_inputs(batch, tables)?;
        self.staged = Some(StagedBatch {
            batch_id: batch.id,
            base,
            refused,
        });
        Ok(())
    }

    fn abort_prepared(&mut self, batch: crate::batch::BatchId) {
        if self.staged.as_ref().is_some_and(|s| s.batch_id == batch) {
            self.staged = None;
            self.active.graphs.clear_prepared();
        }
    }

    /// Launches the step of `batch` without waiting for it, when the batch overlaps
    /// ([`ModelRunner::overlaps`]): steps 1 to 7 of the module documentation, through the copy of
    /// its outputs to the host, are issued, and the runner's lander thread lands the step once the
    /// device has completed it, then calls `resume`. The worker meanwhile takes its next job,
    /// which may be the next step, issued on the stream behind this one; [`Runner::execute`] of
    /// the batch then settles it with the outputs the lander assembled. A batch that does not
    /// overlap starts nothing.
    fn start(
        &mut self,
        batch: &Arc<ScheduleOutput>,
        tables: &PageTable,
        resume: Waker,
    ) -> Result<bool> {
        if !self.overlaps(batch) {
            return Ok(false);
        }
        self.flight.ensure_lander()?;
        let flight = self.launch(batch, tables, Instant::now())?;
        self.flight.submit(batch, flight, &self.store, resume)?;
        Ok(true)
    }

    /// One step of `batch` over `tables` (module documentation), or the settling of the step
    /// [`Runner::start`] launched for it, whose outputs its lander thread landed with the observed
    /// end of the step.
    fn execute(
        &mut self,
        batch: &ScheduleOutput,
        tables: &PageTable,
    ) -> Result<Event<Completed, BatchOutput>> {
        // Expert-join batches carry the union round in `batch.id` rather than a scheduler
        // `BatchId` and never enter `self.flight.flights`; route them straight to `join_step`.
        if batch.shape.is_expert_join() {
            return self.join_step(batch, Instant::now());
        }
        if let Some(landed) = self.flight.take_landed(batch) {
            return landed;
        }
        self.serve(batch, tables)
    }

    /// Synchronizes the host [`PageTable`]'s pending entries into the pooled page tables and
    /// resets the units the buffer pool allocated, through the page-work hook
    /// ([`PageWork::Tables`]), on the runner's stream, and returns the pending work behind them
    /// there.
    ///
    /// # Errors
    ///
    /// What the hook refuses; [`Error::Invalid`] for pending entries given to a runner that was
    /// given nothing that writes its tables.
    fn write_tables(&mut self, tables: &PageTable) -> Result<Event<platform::Pending>> {
        match self.page_work.as_mut() {
            Some(hook) => {
                hook(PageWork::Tables(tables))?;
                self.active.graphs.behind()
            }
            None if !tables.has_pending() => Ok(Event::empty()),
            None => Err(Error::Invalid(format!(
                "{} pending entries of the device block table reach a runner that was given \
                 nothing that writes its page tables",
                tables.pending_len()
            ))),
        }
    }

    fn write_tables_unrecorded(&mut self, tables: &PageTable) -> Result<()> {
        match self.page_work.as_mut() {
            Some(hook) => hook(PageWork::Tables(tables)),
            None if !tables.has_pending() => Ok(()),
            None => Err(Error::Invalid(format!(
                "{} pending entries of the device block table reach a runner that was given \
                 nothing that writes its page tables",
                tables.pending_len()
            ))),
        }
    }

    /// Copies the pages of `moves` to their new places through the page-work hook
    /// ([`PageWork::Moves`]), on the runner's stream ahead of the next batch, and returns the
    /// pending work holding the copies' leases and completion point.
    fn move_pages(
        &mut self,
        moves: &[(storage::runtime::Page, storage::runtime::Page)],
    ) -> Result<Option<Event<platform::Pending>>> {
        match self.page_work.as_mut() {
            Some(hook) => {
                let mut copied = None;
                hook(PageWork::Moves(moves, &mut copied))?;
                Ok(copied)
            }
            None if moves.is_empty() => Ok(None),
            None => Err(Error::Invalid(format!(
                "{} moves of pages reach a runner that was given nothing that issues them",
                moves.len()
            ))),
        }
    }

    /// The cache's memory, asked through the page-work hook ([`PageWork::Holds`]).
    fn maps(&mut self, region: u8) -> bool {
        let cached = Cell::new(false);
        if let Some(hook) = self.page_work.as_mut()
            && let Err(error) = hook(PageWork::Holds(region, &cached))
        {
            tracing::warn!(region, %error, "the page-work hook does not state the cache's regions");
        }
        cached.get()
    }

    fn is_alias_move(
        &mut self,
        from: storage::runtime::Page,
        to: storage::runtime::Page,
    ) -> (bool, bool) {
        let out = Cell::new((false, false));
        if let Some(hook) = self.page_work.as_mut()
            && let Err(error) = hook(PageWork::AliasMove(from, to, &out))
        {
            tracing::warn!(%error, "the page-work hook could not check alias move status");
        }
        out.get()
    }

    fn diagnose_numerical_fault(
        &mut self,
        background: &platform::Background,
        tables: &PageTable,
        ctx: &crate::storage::pool::NumericalFaultContext<'_>,
    ) {
        if let Some(hook) = self.page_work.as_mut()
            && let Err(error) = hook(PageWork::DiagnoseNumericalFault(background, tables, ctx))
        {
            tracing::warn!(%error, "NumericalFault forensic snapshot hook failed");
        }
    }

    fn copy(&mut self, copies: &[BlockCopy]) -> crate::runner::CopyWork {
        let mut copied = Event::empty();
        let mut deferred = Vec::new();
        let issued = match self.page_work.as_mut() {
            Some(hook) => hook(PageWork::Copies(copies, &mut copied, &mut deferred)),
            None => match copies.iter().find(|copy| !copy.pages.is_empty()) {
                Some(copy) => Err(Error::Unsupported(format!(
                    "the copies of request {} reach a runner that was given nothing that \
                     issues them",
                    copy.request.0
                ))),
                None => Ok(()),
            },
        };
        // Whatever was issued before a refusal stays in the pending work the batch's end covers.
        let mut pending = Event::pending(issued, Vec::new(), Vec::new());
        pending.join(copied);
        crate::runner::CopyWork { pending, deferred }
    }

    fn settle_slot(&mut self, slot: Option<u32>) -> Result<Event<platform::Pending>> {
        if self
            .active
            .state
            .as_ref()
            .is_none_or(|state| state.spares.is_none())
        {
            return Ok(Event::empty());
        }
        let needs_settle = match slot {
            Some(slot) => {
                let row = stage::slot_row(slot, self.active.config.slots)? as usize;
                self.slot_rotated.borrow().get(row).copied().unwrap_or(true)
            }
            None => self.slot_rotated.borrow().iter().any(|&rotated| rotated),
        };
        if !needs_settle {
            return Ok(Event::empty());
        }
        self.settle(slot)?;
        self.active.graphs.behind_blocking()
    }
}

/// The buckets a runner of `config` states outside an expert union, and the layout of its
/// input tensors.
pub(super) fn stated(config: &StepConfig) -> Result<(Buckets, Layout)> {
    let buckets = config.buckets.clone();
    let layout = Layout::of(buckets.iter())?;

    Ok((buckets, layout))
}

/// The captured graph of `bucket`'s shape that serves the expert step `agreed`: the smallest
/// capacity class that holds its rows a member, cut into its parts.
pub(super) fn at_capacity(buckets: &Buckets, bucket: &Bucket, agreed: Agreed) -> Result<Bucket> {
    let stated = bucket.at_capacity(0).in_parts(agreed.parts);

    // Select deterministically from the static prepared bucket set so all union members pick the
    // exact same capacity bucket regardless of asynchronous per-rank cold-graph installation;
    // `Graphs::launch_step` resolves Graph vs Eager via the shared union `LaunchBarrier`.
    buckets
        .iter()
        .filter(|held| held.at_capacity(0) == stated && held.capacity >= agreed.capacity)
        .min()
        .cloned()
        .ok_or_else(|| {
            Error::Invariant(format!(
                "no prepared bucket of {bucket} holds an expert step of {} rows a member in {} \
                 parts",
                agreed.capacity, agreed.parts
            ))
        })
}

/// Refuses a greedy bucket a row whose token it keeps while the row asks for a draw.
pub(super) fn refuse_drawn_rows(
    shape: &BatchShape,
    parameters: &[f32],
    logits_rows: &[i32],
) -> Result<()> {
    if !shape.mode.is_greedy() {
        return Ok(());
    }

    let width = PARAMETER_COLUMNS as usize;
    let rows = parameters.chunks_exact(width).zip(logits_rows).enumerate();
    for (row, (stated, logits)) in rows {
        let temperature = stated[TEMPERATURE as usize];
        if *logits >= 0 && temperature != 0.0 {
            return Err(Error::Invalid(format!(
                "row {row} of a {} batch states temperature {temperature}: its token is \
                 drawn from its distribution, and a greedy bucket takes each row's argmax",
                shape.label()
            )));
        }
    }
    Ok(())
}

/// Refuses a cache that is not `model`'s layers over `config`'s page size and slots: the layers of
/// every appended context the model declares that the arena keeps in pages.
pub(super) fn check_cache(
    model: &crate::package::PackageModel,
    config: &StepConfig,
    cache: &[Blocks],
) -> Result<()> {
    let declared: u32 = context::all_pages(&model.contexts())
        .into_iter()
        .map(|(_, layers)| layers)
        .sum();

    let layers: usize = cache.iter().map(Blocks::layers).sum();
    if layers != declared as usize {
        return Err(Error::Invalid(format!(
            "the cache lends {layers} layers in {} groups, and the model's layers store keys \
             and values in {declared}",
            cache.len(),
        )));
    }

    for (index, group) in cache.iter().enumerate() {
        let table = &group.tables;
        let pooled = table.rank() == 3
            && table.dims()[0] == group.layers()
            && table.dims()[1] == config.slots as usize + 1
            && table.dtype() == DType::U32;
        if !pooled || group.positions != config.page_size {
            return Err(Error::Invalid(format!(
                "context {index} of the cache lends page tables {:?} over blocks of {} \
                 positions, and the runner gathers u32 rows of each layer's {} slots and the \
                 padding row over blocks of {}",
                table.dims(),
                group.positions,
                config.slots,
                config.page_size
            )));
        }
    }
    Ok(())
}

/// Refuses `state`, what the arena lends a runner of `model` of a recurrent state, unless the
/// model keeps one, and its state table states a column of every layer field of the model's
/// overwritten contexts: a forward addresses each field's page by its row. A model that keeps no
/// state is lent none.
pub(super) fn check_state(
    model: &crate::package::PackageModel,
    state: Option<&State>,
) -> Result<()> {
    let fields: usize = model
        .contexts()
        .iter()
        .filter(|context| context.is_overwrite())
        .flat_map(|context| context.fields.iter())
        .map(Vec::len)
        .sum();
    match (fields, state) {
        (0, None) => Ok(()),
        (0, Some(_)) => Err(Error::Invalid(
            "the runner was lent a recurrent state its model does not keep".into(),
        )),
        (_, None) => Err(Error::Invalid(
            "the model keeps a recurrent state and the runner was lent none".into(),
        )),
        (fields, Some(state)) => {
            // `[slots + 1, columns, fields]`: a column's fields side by side.
            let stated = state.table.dims().get(2).copied();
            if stated != Some(fields) || state.aligns.dims() != [fields] {
                return Err(Error::Invalid(format!(
                    "the state table {:?} with alignments {:?} for a model of {fields} layer \
                     fields",
                    state.table.dims(),
                    state.aligns.dims()
                )));
            }
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Shadow & sanitizer probe execution
// ---------------------------------------------------------------------------

// What the resident shadow sandbox runs of a step runner (`process::shadow`): deterministic probe
// steps over request slots of its own, each issued eagerly, whose chosen tokens and logits the
// sandbox compares between the serving generation and a candidate.
//
// A probe suite is a sequence of steps over the runner's request slots: the sandbox starts the
// slots once ([`ModelRunner::start_probe_slots`]), and each step's columns are laid out in the
// runner's input block ([`ModelRunner::probe_inputs`]) and computed by one eager forward that
// also projects the logits of every logits row ([`ModelRunner::shadow_forward`]). A step commits
// as a served step does, so a decode continues from the slots' progress on the device the steps
// before it left. When the candidate's next inputs of a slot differ from the serving
// generation's (another token chosen at a near tie, or other drafts proposed), the sandbox
// writes the serving generation's next inputs into the slot ([`ModelRunner::set_probe_futures`]),
// so the following steps of both sides read the same tokens.
//
// A generation of another model is profiled and opened over the same slot state, cache and
// communicators ([`ModelRunner::profile_shadow_model`], [`ModelRunner::remodel_shadow`]).

/// What profiling a candidate model's probe steps found ([`ModelRunner::profile_shadow_model`]).
#[derive(Clone)]
pub(crate) struct ShadowProfile {
    /// Each probe bucket's launch table, which the candidate's graphs adopt.
    pub(crate) profiles: Profiles,
    /// Every kernel the probe steps launch: the modules the candidate generation compiles and
    /// loads.
    pub(crate) keys: BTreeSet<ops::LaunchRecord>,
    /// The bytes of the region the steps' forwards allocate in (`Graphs::peak`).
    pub(crate) peak: u64,
    /// The bytes of host values one step copies (`Graphs::input_peak`).
    pub(crate) inputs: u64,
    /// The bytes of input tensors laid out at the start of the activation region for these
    /// buckets (`Layout::bytes`).
    pub(crate) inputs_bytes: u64,
    /// Exact extra device bytes the candidate's shape allocates beside its activation region
    /// (widened bans/future/content and any spare recurrent step pages).
    pub(crate) shape_bytes: u64,
    /// Spare recurrent step-page bytes included in `shape_bytes` when reusing the golden arena.
    pub(crate) shape_pages: u64,
}

impl ModelRunner {
    /// Starts request slots `slots` for a probe suite whose first step is `columns`: every slot
    /// table is zeroed on the runner's stream, as a fresh runner's are, and each slot starts with
    /// no history, bias or context.
    ///
    /// # Errors
    ///
    /// A runner of no device stream, or what [`super::slots::Slots::start`] refuses.
    pub(crate) fn start_probe_slots(&mut self, columns: &Columns, slots: &[u32]) -> Result<()> {
        self.active.slots.reset()?;
        self.slot_rotated.borrow_mut().fill(false);
        self.active.slots.begin()?;
        let new: Vec<NewSlot> = slots
            .iter()
            .map(|&slot| NewSlot {
                slot,
                history: Vec::new(),
                bias: Vec::new(),
                allowed: None,
                context: Vec::new(),
            })
            .collect();
        let started = self.active.slots.start(columns, &new, false);
        let finished = self.active.slots.finish();
        started?;
        finished
    }

    /// Writes multiple `(slot, futures)` updates asynchronously on the runner's stream and waits
    /// once at the end, avoiding one `cuEventSynchronize` round-trip per forced slot. A probe step
    /// writes them, so each copy stages through the page-locked memory the rank reserved for the
    /// runner's steps ([`ModelRunner::host_staging`]) and allocates none: a row is the future's
    /// `width` tokens at most, which the step's own staging bound covers.
    ///
    /// # Errors
    ///
    /// A slot the runner holds no state for, more tokens than the row holds, or the driver's
    /// refusal of any copy.
    pub(crate) fn set_probe_futures_batch(&self, updates: &[(u32, &[u32])]) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let Some(stream) = self.stream.as_ref() else {
            return Ok(());
        };
        let future = self.active.slots.future();
        let width = future.dims().get(1).copied().unwrap_or(1);
        let mut last = None;
        for &(slot, futures) in updates {
            let row = stage::slot_row(slot, self.active.config.slots)?;
            if futures.len() > width {
                return Err(Error::Invalid(format!(
                    "{} next inputs for a slot whose future row holds {width}",
                    futures.len()
                )));
            }
            let to =
                future_row(future, row, width)?.slice(0, std::mem::size_of_val(futures) as u64)?;
            let bytes: &[u8] = bytemuck::cast_slice(futures);
            last = Some(platform::copy_from_host_reserved(&to, bytes, stream)?);
        }
        if let Some(issued) = last {
            issued.wait()?;
        }
        Ok(())
    }

    /// Leases covering the runner's whole `future` (`[slots + 1, width]` U32, with row stride in
    /// elements) and `lengths` (`[slots + 1]` I32) tables so a probe step can enqueue one async
    /// DtoH copy per table behind the forward instead of one synchronous copy per slot.
    ///
    /// # Errors
    ///
    /// A table whose device span cannot be leased.
    pub(crate) fn probe_state_leases(
        &self,
    ) -> Result<(platform::Lease, usize, usize, platform::Lease)> {
        let rows = (self.active.config.slots as usize) + 1;
        let future = self.active.slots.future();
        let width = future.dims().get(1).copied().unwrap_or(1);
        let stride = future.stride().first().copied().unwrap_or(width);
        let future_bytes = (rows * stride * std::mem::size_of::<u32>()) as u64;
        let future_lease = crate::runner::span(future, future_bytes)?;
        let lengths_bytes = (rows * std::mem::size_of::<i32>()) as u64;
        let lengths_lease = crate::runner::span(self.active.slots.lengths(), lengths_bytes)?;
        Ok((future_lease, stride, width, lengths_lease))
    }

    /// Maps a 1-based probe slot id to its row index in `future` / `lengths`.
    pub(crate) fn probe_slot_row(&self, slot: u32) -> Result<usize> {
        Ok(stage::slot_row(slot, self.active.config.slots)? as usize)
    }

    /// Writes `futures` as the first next inputs of request slot `slot` (the head of the slot's
    /// row of the future table, `Slots::future`: the token a decode of the slot reads next, then
    /// the drafts a verification of it reads after that token), on the runner's stream, and
    /// waits for the write. The columns past `futures` keep what they hold.
    ///
    /// # Errors
    ///
    /// A slot the runner holds no state for, more tokens than the row holds, or the driver's
    /// refusal of the copy.
    pub(crate) fn set_probe_futures(&self, slot: u32, futures: &[u32]) -> Result<()> {
        self.set_probe_futures_batch(&[(slot, futures)])
    }

    /// Lays out the probe step `columns` of `bucket` in `block`, the runner's input block, after
    /// checking every token against `tables`, the sandbox's block tables: a step's token whose
    /// block the slot does not hold writable is refused, as a served batch's is. The cache slot of
    /// every token and each row's state pages are stated on the device from the device tables
    /// the sandbox wrote (`ModelRunner::prepare`), as for a served step.
    ///
    /// # Errors
    ///
    /// A token the tables refuse, or what the columns' layout refuses.
    pub(crate) fn probe_inputs(
        &self,
        bucket: &Bucket,
        columns: &Columns,
        tables: &PageTable,
        block: &mut [u8],
    ) -> Result<()> {
        let refused = stage::refusals(
            &columns.rows,
            tables,
            self.active.config.page_size,
            self.cache.len() as u32,
        )?;
        if let Some(first) = refused.first() {
            return Err(Error::Invariant(format!(
                "a probe step's token was refused its block: {first:?}"
            )));
        }
        stage::fill(
            (
                &self.active.layout,
                self.active.config.slots,
                self.active.model.vocabulary(),
                self.bounds(),
            ),
            columns,
            bucket,
            block,
        )?;
        Ok(())
    }

    /// The step of `bucket` (`Forward::forward`), with the logits of its logits rows, `[logits,
    /// vocabulary]`, projected from the step's hidden states: `(chosen, logits)`. `None` for a
    /// rank whose step computes no row of its own (a dedicated expert rank's join), which takes
    /// part in the step's collectives alone. It runs through graphs that entered the model's
    /// packages ([`Forward::packages`]): `Graphs::run_shadow_eager` or `Graphs::profile_with`.
    ///
    /// # Errors
    ///
    /// What the forward or the projection fails with.
    pub(crate) fn shadow_forward(&self, bucket: &Bucket) -> Result<Option<(Tensor, Tensor)>> {
        let (outputs, hidden) = self.forward_step(bucket)?;
        let (Some(chosen), Some(hidden)) = (outputs.into_iter().next(), hidden) else {
            return Ok(None);
        };

        let logits_rows = self.column(Column::LogitsRows, bucket.logits() as usize)?;
        let selected = hidden.index_select(&logits_rows, 0)?;
        let logits = self.active.model.compute_logits(&selected)?;
        Ok(Some((chosen, logits)))
    }

    /// Stamps `bucket.capacity` into this rank's expert-exchange transport window ahead of a
    /// shadow forward or offline per-operator diagnostic launch.
    ///
    /// Serving steps update the transport's `step`/`live` slots inside `align_union_bucket` and
    /// `join_step`; shadow replay runs identical synced steps across all union ranks via
    /// [`Self::shadow_forward`] directly and therefore writes `bucket.capacity` onto the runner's
    /// stream before each step. No-op outside an expert union or without a device stream.
    pub(crate) fn prepare_shadow_exchange(&mut self, bucket: &Bucket) -> Result<()> {
        if let (Some(member), Some(stream)) = (self.union.as_mut(), &self.stream) {
            member.write(bucket.capacity, stream)?;
        }
        Ok(())
    }

    /// Builds a shadow runner computing `model` over `buckets`: reuses the serving shape when
    /// every bucket already lies in `self.active.buckets` and no alternate cache is supplied, or
    /// shapes a full [`Form`] (buckets, input layout, widened slots/content, and recurrent
    /// `shape_state` over `alt_cache` or with spare step pages on `device`) when `buckets` carry a
    /// different step structure such as another speculative stride.
    fn shadow_shape(
        &self,
        model: &Arc<crate::package::PackageModel>,
        buckets: &[Bucket],
        (background, device): (&platform::Background, bool),
        alt_cache: Option<&crate::storage::pool::KvStorage>,
        graphs: impl FnOnce(u64) -> Result<Graphs>,
    ) -> Result<Box<Self>> {
        let same_buckets = alt_cache.is_none()
            && buckets
                .iter()
                .all(|bucket| self.active.buckets.iter().any(|active| active == bucket));
        if same_buckets {
            return self.remodeled(model, graphs(self.active.graphs.inputs_bytes())?);
        }
        let shape = self.shape_buckets(
            (
                Buckets::new(buckets.to_vec()),
                self.active.config.candidates,
            ),
            model,
            (background, device),
            None,
            alt_cache,
            graphs,
        )?;
        let mut instance = self.instance(shape);
        if let Some(cache) = alt_cache {
            let mut contexts = Vec::new();
            for (class, _) in cache.layout().appended() {
                contexts.push(cache.blocks(class)?);
            }
            let extent = cache.extent();
            instance.active.graphs.lend_arena(extent.clone());
            instance.cache = contexts;
            instance.extent = extent;
        }
        Ok(Box::new(instance))
    }

    /// Profiles `model`, a candidate generation's, over this runner's slot state, cache,
    /// communicators and expert union, under `kernels`: every bucket of `buckets` as a probe step
    /// computes it ([`ModelRunner::shadow_forward`]), over graphs that hold no device.
    ///
    /// # Errors
    ///
    /// What the candidate's runner policy or a forward refuses.
    pub(crate) fn profile_shadow_model(
        &self,
        background: &platform::Background,
        model: &Arc<crate::package::PackageModel>,
        kernels: &Arc<ops::Generation>,
        buckets: &[Bucket],
        width: u32,
    ) -> Result<ShadowProfile> {
        let mut profiled =
            self.shadow_shape(model, buckets, (background, false), None, |inputs_bytes| {
                self.active
                    .graphs
                    .measuring(Arc::clone(kernels), inputs_bytes)
            })?;
        let distributed = model.keeps_distributions();
        profiled.active.slots = match profiled.active.slots.holds_less(width, distributed) {
            true => profiled
                .active
                .slots
                .with_future(background, width, distributed)?,
            false => profiled.active.slots.keeping(distributed),
        };
        let inputs_bytes = profiled.active.graphs.inputs_bytes();
        let (storage, private) = self.shape_bytes(&profiled.active)?;
        let shape_pages = profiled
            .active
            .state
            .as_ref()
            .map_or(0, |state| state.pages());
        let shape_bytes = storage.max(shape_pages.saturating_add(private));
        let graphs = Forward::graphs(profiled.as_ref());
        let profiled_result = buckets.iter().try_for_each(|bucket| {
            graphs
                .profile_with(bucket, Forward::packages(profiled.as_ref()), || {
                    profiled.shadow_forward(bucket).map(drop)
                })
                .map(|_| ())
        });
        let deferred = graphs.take_deferred_profile_symmetric();
        profiled_result?;
        ops::collective::commit_symmetric(background, deferred)?;
        Ok(ShadowProfile {
            profiles: graphs.profiles(),
            keys: graphs.keys(),
            peak: graphs.peak(),
            inputs: graphs.input_peak(),
            inputs_bytes,
            shape_bytes,
            shape_pages,
        })
    }

    /// Walks `buckets` of `model` under a workspace-sizing context ([`Graphs::measuring_workspaces`])
    /// once `kernels` holds the compiled modules, returning each bucket's exact activation peak
    /// including plan-sized temporary workspaces (`Tensor::temporary`), and the device state the
    /// calls keep (`Profiles::state`), without allocating GPU memory or launching kernels.
    pub(crate) fn size_shadow_workspaces(
        &self,
        background: &platform::Background,
        model: &Arc<crate::package::PackageModel>,
        kernels: &Arc<ops::Generation>,
        buckets: &[Bucket],
        width: u32,
    ) -> Result<(std::collections::HashMap<Bucket, u64>, u64)> {
        let mut profiled =
            self.shadow_shape(model, buckets, (background, false), None, |inputs_bytes| {
                self.active
                    .graphs
                    .measuring_workspaces(Arc::clone(kernels), inputs_bytes)
            })?;
        let distributed = model.keeps_distributions();
        profiled.active.slots = match profiled.active.slots.holds_less(width, distributed) {
            true => profiled
                .active
                .slots
                .with_future(background, width, distributed)?,
            false => profiled.active.slots.keeping(distributed),
        };
        let graphs = Forward::graphs(profiled.as_ref());
        let result = buckets.iter().try_for_each(|bucket| {
            graphs
                .profile_with(bucket, Forward::packages(profiled.as_ref()), || {
                    profiled.shadow_forward(bucket).map(drop)
                })
                .map(|_| ())
        });
        let _ = graphs.take_deferred_profile_symmetric();
        result?;
        let profiles = graphs.profiles();
        Ok((profiles.bucket_peaks(), profiles.state()))
    }

    /// The runner of `model`, a candidate generation's, over this runner's stream, slot state,
    /// cache, communicators and expert union, computing under `kernels` in `region` (this
    /// runner's region for `None`) with input slots of `values` bytes, its graphs adopting
    /// `profiles` ([`ModelRunner::profile_shadow_model`]); its probe steps run eagerly, so its
    /// graphs plan nothing and take no planning region. It owns the slot state's device writes,
    /// as this runner does, so it starts its own probe slots and may replace this runner once
    /// the candidate commits.
    ///
    /// # Errors
    ///
    /// What making the graphs, the runner policy or the ban masks fails with.
    pub(crate) fn remodel_shadow(
        &self,
        background: &platform::Background,
        (model, kernels): (&Arc<crate::package::PackageModel>, Arc<ops::Generation>),
        (buckets, alt_cache): (&[Bucket], Option<&crate::storage::pool::KvStorage>),
        (region, values): (Option<platform::Lease>, u64),
        profiles: &Profiles,
        width: u32,
    ) -> Result<Box<Self>> {
        let mut runner = self.shadow_shape(
            model,
            buckets,
            (background, true),
            alt_cache,
            |inputs_bytes| {
                let graphs = self.active.graphs.over(
                    background,
                    kernels,
                    region,
                    inputs_bytes,
                    (values, 0, profiles.state()),
                )?;
                graphs.adopt_profiles(profiles);
                Ok(graphs)
            },
        )?;
        // A remodeled instance reads the slot state and writes none of it from the host; the
        // candidate starts its own probe slots, so it holds the means to. When the candidate
        // speculates over more drafts than the serving slots hold, widen its future/parents tables.
        let rows = (runner.active.layout.logits() as u32).max(self.active.slots.rows());
        let slots = self.active.slots.with_rows(background, rows)?;
        let distributed = model.keeps_distributions();
        runner.active.slots = match slots.holds_less(width, distributed) {
            true => slots.with_future(background, width, distributed)?,
            false => slots.keeping(distributed),
        };
        runner.stream = self.stream.clone();
        Ok(runner)
    }
}

/// The lease of row `row` of `future`, the future table `[slots + 1, width]` U32: its `width`
/// elements.
///
/// # Errors
///
/// A table over memory no owner lent, or a row past it.
fn future_row(future: &Tensor, row: u32, width: usize) -> Result<platform::Lease> {
    let stride = future.stride().first().copied().unwrap_or(width) as u64;
    let start = u64::from(row) * stride * 4;
    let table = crate::runner::span(future, start + width as u64 * 4)?;
    Ok(table.slice(start, width as u64 * 4)?)
}

/// Live token count advertised to `Member::enter`, matching `Column::LiveTokens` written by
/// `stage::columns::write_token_columns`.
fn union_live_tokens(batch: &ScheduleOutput, base: &Bucket) -> u32 {
    match base.stride() {
        0 => batch.columns.tokens() as u32,
        stride => (batch.columns.rows.calls.len() as u32).saturating_mul(stride),
    }
}

/// Token count advertised by a rank entering an expert-union step: preserves exact live-row count
/// for strided decode/verify buckets (which carry every capacity class in the global ladder) and
/// floors packed prefill buckets (`stride == 0`) at `base.tokens` so every rank selects the exact
/// same `bucket.capacity` class even when `live_tokens < base.tokens` spans a class boundary.
fn union_step_tokens(batch: &ScheduleOutput, base: &Bucket) -> u32 {
    let live = union_live_tokens(batch, base);
    match base.stride() {
        0 => live.max(base.tokens),
        _ => live,
    }
}

/// Updates per-slot dirty rotation flags: fresh slots start at rotation 0, and only strided steps
/// (`stride > 1`) can advance a slot onto a spare state-ring page (`hlse::progress::Commit`).
fn record_slot_rotations(
    rotated: &mut [bool],
    slots: u32,
    new_slots: &[NewSlot],
    calls: &[crate::batch::Row],
    stride: u32,
) {
    for new in new_slots {
        if let Ok(row) = stage::slot_row(new.slot, slots)
            && let Some(entry) = rotated.get_mut(row as usize)
        {
            *entry = false;
        }
    }
    if stride > 1 {
        for call in calls {
            if let Ok(row) = stage::slot_row(call.slot, slots)
                && let Some(entry) = rotated.get_mut(row as usize)
            {
                *entry = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::{BatchId, Row, Rows, StepMode};

    fn dummy_batch(calls: usize, positions: usize, function: &'static str) -> ScheduleOutput {
        let columns = Columns {
            rows: Rows {
                positions: vec![0; positions],
                cache_positions: vec![0; positions],
                seq_lens: vec![1; calls],
                query_offsets: (0..=calls as i32).collect(),
                logits_rows: vec![0; calls],
                calls: (0..calls)
                    .map(|idx| Row {
                        slot: (idx + 1) as u32,
                        function: std::borrow::Cow::Borrowed(function),
                        cache_group: 0,
                        rows: idx as u32..idx as u32 + 1,
                    })
                    .collect(),
            },
            ..Columns::default()
        };
        ScheduleOutput {
            id: BatchId(1),
            group: storage::runtime::GroupId(0),
            function: std::borrow::Cow::Borrowed(function),
            kernels: 1,
            schedule: 1,
            revision: 1,
            copy_budget: 0,
            shape: BatchShape::step(
                function,
                StepMode::DECODE_GREEDY,
                calls as u32,
                positions as u32,
            ),
            requests: Vec::new(),
            columns,
            media: Vec::new(),
            new_slots: Vec::new(),
        }
    }

    #[test]
    fn union_live_tokens_matches_strided_verify_live_count() {
        let prefill = dummy_batch(2, 13, "prefill");
        let prefill_bucket = Bucket::step("prefill", StepMode::PREFILL_GREEDY, 8, 64);
        assert_eq!(union_live_tokens(&prefill, &prefill_bucket), 13);

        // First verify step after prefill can carry 1 host position per row while the device reads
        // `stride = 4` tokens per active row (`Column::LiveTokens = calls * stride`).
        let verify = dummy_batch(3, 3, "verify");
        let verify_bucket = Bucket::step("verify", StepMode::DECODE_GREEDY, 8, 32);
        assert_eq!(union_live_tokens(&verify, &verify_bucket), 12);
    }

    #[test]
    fn slot_rotation_tracking_marks_only_strided_steps_and_clears_on_new_slot() {
        let mut rotated = vec![false; 4];
        let prefill = dummy_batch(2, 16, "prefill");
        // Prefill (`stride == 0`) never rotates state rings.
        record_slot_rotations(&mut rotated, 4, &[], &prefill.columns.rows.calls, 0);
        assert_eq!(rotated, vec![false, false, false, false]);

        // Unit-stride decode (`stride == 1`) never rotates state rings.
        let decode = dummy_batch(2, 2, "decode");
        record_slot_rotations(&mut rotated, 4, &[], &decode.columns.rows.calls, 1);
        assert_eq!(rotated, vec![false, false, false, false]);

        // Strided verify (`stride == 4`) marks active slots (1-based slots 1 & 2 -> rows 0 & 1).
        let verify = dummy_batch(2, 8, "verify");
        record_slot_rotations(&mut rotated, 4, &[], &verify.columns.rows.calls, 4);
        assert_eq!(rotated, vec![true, true, false, false]);

        // Starting a fresh request on slot 1 clears its dirty bit while keeping slot 2 dirty.
        let fresh = NewSlot {
            slot: 1,
            history: Vec::new(),
            bias: Vec::new(),
            allowed: None,
            context: Vec::new(),
        };
        record_slot_rotations(&mut rotated, 4, &[fresh], &[], 0);
        assert_eq!(rotated, vec![false, true, false, false]);
    }

    #[test]
    fn at_capacity_selects_deterministically_from_prepared_buckets_when_cold() {
        let base = Bucket::step("prefill", StepMode::PREFILL_GREEDY, 8, 64);
        let buckets = Buckets::new(vec![
            base.at_capacity(16).in_parts(1),
            base.at_capacity(64).in_parts(1),
            base.at_capacity(64).in_parts(2),
        ]);

        let small = at_capacity(
            &buckets,
            &base,
            Agreed {
                capacity: 12,
                parts: 1,
                round: 1,
                kernels: 0,
                eager: false,
                deferred: false,
            },
        )
        .unwrap();
        assert_eq!(small, base.at_capacity(16).in_parts(1));

        let medium = at_capacity(
            &buckets,
            &base,
            Agreed {
                capacity: 32,
                parts: 1,
                round: 2,
                kernels: 0,
                eager: false,
                deferred: false,
            },
        )
        .unwrap();
        assert_eq!(medium, base.at_capacity(64).in_parts(1));

        let split = at_capacity(
            &buckets,
            &base,
            Agreed {
                capacity: 32,
                parts: 2,
                round: 3,
                kernels: 0,
                eager: false,
                deferred: false,
            },
        )
        .unwrap();
        assert_eq!(split, base.at_capacity(64).in_parts(2));

        let too_large = at_capacity(
            &buckets,
            &base,
            Agreed {
                capacity: 128,
                parts: 1,
                round: 4,
                kernels: 0,
                eager: false,
                deferred: false,
            },
        );
        assert!(too_large.is_err());
    }

    #[test]
    fn at_capacity_preserves_dp_local_decode_row_bucket_across_asymmetric_ranks() {
        // Rank 0 holds 24 verify rows (144 tokens at K=5) while rank 1 holds 36 rows (216 tokens).
        // Both ranks agree on `agreed.capacity = 216`, yet each replays its own local `(rows,
        // tokens)` graph rather than padding rank 0 up to rank 1's 36 rows.
        let rank0_base = Bucket::step("verify", StepMode::DECODE_GREEDY, 24, 144);
        let rank1_base = Bucket::step("verify", StepMode::DECODE_GREEDY, 36, 216);
        let buckets = Buckets::new(vec![
            rank0_base.at_capacity(768).in_parts(1),
            rank0_base.at_capacity(2048).in_parts(1),
            rank1_base.at_capacity(768).in_parts(1),
            rank1_base.at_capacity(2048).in_parts(1),
        ]);
        let agreed = Agreed {
            capacity: 216,
            parts: 1,
            round: 1,
            kernels: 0,
            eager: false,
            deferred: false,
        };

        let rank0 = at_capacity(&buckets, &rank0_base, agreed).unwrap();
        let rank1 = at_capacity(&buckets, &rank1_base, agreed).unwrap();
        assert_eq!((rank0.rows, rank0.tokens, rank0.capacity), (24, 144, 768));
        assert_eq!((rank1.rows, rank1.tokens, rank1.capacity), (36, 216, 768));
    }

    #[test]
    fn asymmetric_prefill_and_join_agree_on_identical_capacity_class_across_prompt_lengths() {
        // Mirror `expand_expert_classes` global ladder `[1536, 8192]` for DEP4 K=5 (`mrr=256`).
        let prefill_1024 = Bucket::step("prefill", StepMode::PREFILL_GREEDY, 256, 1024);
        let prefill_2048 = Bucket::step("prefill", StepMode::PREFILL_GREEDY, 256, 2048);
        let prefill_4096 = Bucket::step("prefill", StepMode::PREFILL_GREEDY, 256, 4096);
        let join = Bucket::expert_join();
        let buckets = Buckets::new(vec![
            prefill_1024.at_capacity(1536),
            prefill_1024.at_capacity(8192),
            prefill_2048.at_capacity(8192),
            prefill_4096.at_capacity(8192),
            join.at_capacity(1536),
            join.at_capacity(8192),
        ]);

        for (pt, base, expected_cap) in [
            (5u32, &prefill_1024, 1536u32),
            (1024, &prefill_1024, 1536),
            (1500, &prefill_2048, 8192),
            (1536, &prefill_2048, 8192),
            (1865, &prefill_2048, 8192),
            (2035, &prefill_2048, 8192),
            (2048, &prefill_2048, 8192),
            (4096, &prefill_4096, 8192),
        ] {
            let batch = dummy_batch(1, pt as usize, "prefill");
            let step_tokens = union_step_tokens(&batch, base);
            let agreed = Agreed {
                capacity: step_tokens.max(1),
                parts: 1,
                round: 1,
                kernels: 0,
                eager: false,
                deferred: false,
            };
            let prefill_chosen = at_capacity(&buckets, base, agreed).unwrap();
            let join_chosen = at_capacity(&buckets, &join, agreed).unwrap();
            assert_eq!(prefill_chosen.capacity, expected_cap, "pt={pt}");
            assert_eq!(
                prefill_chosen.capacity, join_chosen.capacity,
                "cross-rank capacity diverged at pt={pt}"
            );
        }
    }

    /// An `expert_join` carries the union round in `batch.id`, which can numerically equal an
    /// in-flight real batch's scheduler `BatchId` (e.g. round 5 while `prefill` batch 5 is still
    /// executing on the lander thread). `StepFlight::take_landed` must ignore `expert_join` and
    /// empty carriers so they never steal an unlanded real batch's `StepFlight` entry.
    #[test]
    fn expert_join_round_matching_in_flight_batch_id_never_steals_step_flight() {
        let mut flight = StepFlight::new(None);
        let landed = Arc::new(Landed::default());
        flight
            .flights
            .push_back((crate::batch::BatchId(5), Arc::clone(&landed)));

        let mut real_prefill = dummy_batch(1, 1, "prefill");
        real_prefill.id = crate::batch::BatchId(5);
        real_prefill.shape = BatchShape::step("prefill", StepMode::PREFILL_GREEDY, 1, 1);

        let expert_join_round_5 = ScheduleOutput {
            id: crate::batch::BatchId(5),
            group: storage::runtime::GroupId(0),
            function: std::borrow::Cow::Borrowed("prefill"),
            kernels: 1,
            schedule: 1,
            revision: 1,
            copy_budget: 0,
            shape: BatchShape::expert_join_as("prefill"),
            requests: Vec::new(),
            columns: Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        };

        // While real prefill batch 5 is still unlanded on GPU, an expert_join for round 5 must
        // not touch `StepFlight`.
        assert!(flight.take_landed(&expert_join_round_5).is_none());
        assert_eq!(flight.flights.len(), 1);

        // Once the lander settles real prefill batch 5, `take_landed` returns its output cleanly.
        let completed = Event::pending(BatchOutput::default(), Vec::new(), Vec::new())
            .wait()
            .unwrap();
        *lock(&landed.0) = Some(Ok(completed));

        let settled = flight
            .take_landed(&real_prefill)
            .expect("real prefill batch 5 must remain in StepFlight until its own settling turn");
        assert!(settled.is_ok());
        assert!(flight.flights.is_empty());
    }
}
