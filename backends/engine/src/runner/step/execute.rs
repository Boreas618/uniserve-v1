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
        // names no call, and the worker ends the copies with it. The runner issued nothing.
        if batch.requests.is_empty() && batch.columns.calls() == 0 {
            return Ok(Event::pending(BatchOutput::default(), Vec::new(), Vec::new()).wait()?);
        }

        let flight = self.launch(batch, tables, started)?;
        let readback = self.readback.as_ref().ok_or(Error::State(
            "the runner's graphs hold no device to read a step from",
        ))?;
        land(&mut lock(readback), batch, flight)
    }

    /// Whether the step of `batch` may land after the runner launched the next one
    /// ([`Runner::start`]): a batch with rows, on a runner whose graphs hold a device, that is
    /// no member of an expert union (whose members agree one step at a time) and carries no
    /// staged vision content rows. A progress step overlaps whatever its stride, including on
    /// multimodal models whose content buffer is unused by progress steps. Every other batch is
    /// served by [`Runner::execute`] alone.
    fn overlaps(&self, batch: &ScheduleOutput) -> bool {
        batch.media.is_empty()
            && self.readback.is_some()
            && self.union.is_none()
            && (self.content.is_none() || batch.columns.vision.is_empty())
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
        // The batch's host-to-device stage: its columns, slots and inputs, up to the replay.
        let id = batch.id.0;
        span::begin(Stage::CopyIn, id);

        // Everything that can refuse the batch comes first: the choice of a bucket, the cache
        // slots its tokens write and the padding of the columns.
        let base = self.choose(batch)?;

        // A refused call writes nothing and fails alone; the others are served. Its rows are laid
        // out on no request slot (`stage::without_writes`): the cache slots the device computes
        // come from the row's slot's tables, and the padding row's name no page.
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
        // A prefill's image blocks are encoded into the content staging first: the encode's eager
        // run lends the launching context a staging buffer of its own, which the inputs written
        // below must not share.
        if !batch.shape.mode.progress {
            self.place_content(laid)?;
        }

        // When no expert union needs a second staging pass over `self.inputs`, write columns
        // directly into the pinned `InputBuffer` slot, saving host memcpy on wide steps.
        let direct = self.union.is_none();
        let masks = if direct {
            self.prepare_direct_inputs(laid, &base)?
        } else {
            self.fill_inputs(laid, &base)?
        };

        // The slot state's writes, ahead of the replay that reads them, from a staging turn no
        // copy in flight reads (`Slots::begin`): a step launched while earlier ones replay does
        // not wait for them.
        self.slots.begin()?;
        self.slots
            .start(&batch.columns, &batch.new_slots, base.is_decode())?;
        if !masks.is_empty() {
            self.slots.ban(&masks)?;
        }

        // A refused call's slot is restored from no checkpoint: its rows read no live block.
        if let Some(hook) = self.page_work.as_mut() {
            hook(PageWork::BeforeReplay(laid, tables))?;
        }

        // A member of an expert union agrees the step with the other members, which blocks
        // until each has entered it, and runs the capacity class that holds it, cut into the
        // parts the members agreed. Align all local union members on `agreed.round` inside
        // `Graphs::replay` so lazy `cuGraphInstantiateWithFlags` completes on every rank before
        // any rank enters `cuGraphLaunch`.
        let mut union_agreed = false;
        let bucket = match self.union.as_mut() {
            Some(member) => {
                let tokens = batch.columns.tokens() as u32;
                let asked = plan::asked_parts(&self.buckets, &base);
                let agreed = member.enter(tokens, asked, batch)?;
                self.graphs.set_align_step(agreed.round);
                union_agreed = true;

                let prepared = (|| -> Result<Bucket> {
                    let bucket = at_capacity(&self.graphs, &base, agreed)?;
                    if let Some(stream) = &self.stream {
                        member.write(agreed.capacity, stream)?;
                    }
                    Ok(bucket)
                })();
                match prepared {
                    Ok(bucket) => bucket,
                    Err(error) => {
                        self.graphs.abort_pending_launch(None);
                        return Err(error);
                    }
                }
            }
            None => base,
        };
        if !direct && let Err(error) = self.write_inputs(&bucket) {
            if union_agreed {
                self.graphs.abort_pending_launch(None);
            }
            return Err(error);
        }
        span::end(Stage::CopyIn, id);

        let (Some(readback), Some(stream)) = (self.readback.as_ref(), self.stream.as_ref()) else {
            if union_agreed {
                self.graphs.abort_pending_launch(None);
            }
            return Err(Error::State(
                "the runner's graphs hold no device to read a step from",
            ));
        };

        let timing_pair = {
            let mut rb = lock(readback);
            let start_ev = rb.take_timing_event();
            let end_ev = rb.take_timing_event();
            drop(rb);
            start_ev.record(stream).ok().map(|()| (start_ev, end_ev))
        };

        let launched = Instant::now();
        span::begin(Stage::Launch, id);
        let outputs = self
            .graphs
            .bracket_step(|| match self.eager.get() {
                true => self.graphs.eager(&*self, &bucket),
                false => self.graphs.replay(&bucket),
            })
            .inspect_err(|_| {
                if union_agreed {
                    self.graphs.abort_pending_launch(None);
                }
            })?;
        span::end(Stage::Launch, id);

        let timing = timing_pair.and_then(|(start_ev, end_ev)| {
            end_ev
                .record(stream)
                .ok()
                .map(|()| (start_ev, end_ev, Instant::now()))
        });

        // The device-to-host stage lasts until the host holds the outputs (`land`).
        span::begin(Stage::CopyOut, id);
        let pending = lock(readback).issue(&outputs, stream)?;

        Ok(Flight {
            bucket,
            refused,
            pending,
            candidates: self.config.candidates,
            vocabulary: self.model.vocabulary(),
            started,
            launched,
            timing,
        })
    }

    /// Scores every token of a scoring bucket against its target: `[logprobs, ranks]`, then
    /// the candidates' `[values, ids]` when the sampler reports any, each over the bucket's
    /// tokens.
    ///
    /// Every token's logits are `logits(start, count)`, the bucket's tokens `start..start +
    /// count`: projected in chunks of [`SCORE_ROWS`] by the model's head, so the working set does
    /// not grow with the bucket (a chunk is a fixed sequence of launches and the graph holds one
    /// per chunk). A token that names no target is scored all the same and reports rank zero.
    fn score_prompt(
        &self,
        bucket: &Bucket,
        logits: impl Fn(usize, usize) -> Result<Tensor>,
    ) -> Result<Vec<Tensor>> {
        let tokens = bucket.tokens as usize;
        let targets = self.column(Column::Targets, tokens)?;

        let mut chunks: Vec<Vec<Tensor>> = Vec::new();
        let mut start = 0;
        while start < tokens {
            let count = SCORE_ROWS.min(tokens - start);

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
            Some(slot) => (stage::slot_row(slot, self.config.slots)? as usize, 1),
            None => (0, self.config.slots as usize),
        };

        // The closure states the settle's own error, which the graphs' eager run passes through.
        self.graphs
            .run_eager(self.model.packages(), 0, || self.settle_rows(first, count))
    }

    /// The buckets of the settle ([`ModelRunner::settle`]) a runner whose slots own state rings
    /// states among its eager buckets, none for any other runner: the settle of every slot (rows
    /// the runner's slots) and of one slot (one row), whose launches differ in their operands'
    /// ranks and so in their kernels. A bucket's forward settles the slots it covers from the
    /// first ([`ModelRunner::forward_step`]); a profile runs it under the meta context, so every
    /// generation the runner serves resolves the settle's kernels with its steps'.
    pub(crate) fn settle_buckets(&self) -> Vec<Bucket> {
        let rings = self
            .state
            .as_ref()
            .is_some_and(|state| state.spares.is_some());
        if !rings {
            return Vec::new();
        }

        let slots = self.config.slots;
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
        let Some(state) = self.state.as_ref() else {
            return Ok(());
        };
        let Some(spares) = state.spares.as_ref() else {
            return Ok(());
        };
        let slots = self.config.slots as usize;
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
        // nothing (−1).
        let rotation = self.slots.rotation().narrow(0, first, count)?;
        let column = Tensor::arange(first as i64, (first + count) as i64, device)?
            .affine((ring - 1) as f64, -1.0)?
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
        // A settle bucket's forward is the settle of the slots it covers, which outputs nothing.
        if bucket.function == SETTLE && self.settle_buckets().contains(bucket) {
            self.settle_rows(0, bucket.rows as usize)?;
            return Ok((Vec::new(), None));
        }
        if !self.buckets.contains(bucket) {
            return Err(Error::Invariant(format!(
                "bucket {bucket} is none the runner states"
            )));
        }
        // A function of a model of blocks computes over its block's groups.
        self.partition(&bucket.function)?;

        // A member of an expert union is lent the exchange of the bucket's capacity class.
        let exchange = match &self.regions {
            Some(regions) => Some(regions.exchange(bucket.capacity)?),
            None => None,
        };
        let joins =
            bucket.is_expert_join() || self.regions.as_ref().is_some_and(Regions::experts_only);
        let joined_fn = self
            .buckets
            .iter()
            .find(|b| b.mode.progress)
            .or_else(|| self.buckets.iter().find(|b| b.is_prefill()))
            .map_or_else(|| bucket.function.clone(), |b| b.function.clone());
        let joined = Bucket::step(joined_fn, crate::batch::StepMode::DECODE_GREEDY, 1, 1);
        // The parts the model's step is cut into are the stated bucket's: a join's forward runs
        // once for each part of the step it joins (`parts`).
        let parts = bucket.microbatches;
        let bucket = match joins {
            true => &joined,
            false => bucket,
        };

        let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
        let (stride, logits) = (bucket.stride() as usize, bucket.logits() as usize);
        // ---- The rows' inputs, from their staged values and their slots' progress ----
        let table_rows = self.column(Column::TableRows, rows)?;
        let mut pages = self.gathered_pages(&table_rows)?;
        let prepared = self.prepare((rows, tokens, stride), &mut pages)?;
        let Prepared {
            step_pages,
            ids,
            parents,
            positions,
            draws,
            seq_lens,
            state_pages,
            checkpoints,
            checkpoint_pages,
            refused,
            following,
            drawn,
            draft_rows,
        } = prepared;

        let queries = self.column(Column::Queries, rows)?;
        // The state the step's overwritten contexts read and write: the ring page that holds
        // each row's state, with their checkpoints and, at a stride above one, the ring page
        // each token keeps its state after in.
        let lent_state = match (self.state.as_ref(), state_pages.as_ref()) {
            (Some(state), Some(live)) => Some(self.state_columns(
                state,
                (live, &checkpoints, &checkpoint_pages),
                (step_pages.as_ref(), stride),
            )?),
            _ => None,
        };

        // The ids before each row's first token, for a model whose layers read them: its slot's
        // history, gathered before the forward, which the commit then advances in place by the
        // ids the row commits.
        let contexts = match self.slots.context() {
            Some(table) => Some(table.index_select(&self.column(Column::SlotRows, rows)?, 0)?),
            None => None,
        };

        // Staged content fields for the packed steps of runners lent a content context.
        let content = self.content.as_ref().filter(|_| stride == 0);
        let query_offsets = self.column(Column::QueryOffsets, rows + 1)?;
        let logits_rows = self.column(Column::LogitsRows, logits)?;
        let stateful = lent_state.is_some();
        let batch = ForwardBatch {
            token_ids: contexts.as_ref().map(|_| ids.clone()),
            token_history: contexts.clone(),
            content: match content {
                Some(content) => Some(content.batch(tokens)?),
                None => None,
            },
            positions: positions.clone(),
            state_offsets: stateful.then(|| query_offsets.clone()),
            state_lens: stateful.then(|| seq_lens.clone()),
            seq_lens,
            query_offsets,
            logits_rows,
            decode: stride > 0,
            page_size: self.config.page_size,
            num_tokens: bucket.tokens,
            max_kv_len: self.config.max_kv_len,
            queries,
            live_tokens: Some(self.column(Column::LiveTokens, 1)?),
            state_pages: lent_state.as_ref().map(|lent| lent.pages.clone()),
            checkpoints: lent_state.as_ref().map(|lent| lent.checkpoints.clone()),
            checkpoint_pages: lent_state
                .as_ref()
                .map(|lent| lent.checkpoint_pages.clone()),
            token_pages: lent_state.as_ref().and_then(|lent| lent.tokens.clone()),
            parents: Some(parents.clone()),
            draws: Some(draws.clone()),
            following: Some(following.clone()),
            // The slots' draft distributions, `[slots + 1, width − 1, vocabulary]`, as the rows
            // of `draft_rows` name them.
            draft: self
                .slots
                .distributions()
                .map(|table| -> Result<Tensor> {
                    let (entries, vocabulary) = (table.dim(0)? * table.dim(1)?, table.dim(2)?);
                    Ok(table.reshape((entries, vocabulary))?)
                })
                .transpose()?,
            draft_rows: Some(draft_rows),
        };
        batch.check()?;

        // ---- The sampling record ----
        let parameters = self.column(Column::Parameters, (logits, PARAMETER_COLUMNS as usize))?;
        let adjustments = self.column(Column::Adjustments, (logits, 2))?;
        let bans = self.slots.bans().narrow(0, 0, logits)?;
        let sampled_draws = match (bucket.mode.greedy, stride) {
            (true, _) => None,
            (false, 0) => Some(
                draws
                    .narrow(0, 0, 1)?
                    .reshape(tokens)?
                    .index_select(&self.column(Column::LogitsRows, rows)?, 0)?,
            ),
            (false, _) => Some(draws.narrow(0, 0, 1)?.reshape(tokens)?),
        };
        // A strided step's tokens form each row's tree, whose path to a token its penalties
        // count; and a step that draws scores, beside each logits row's chosen token, the token
        // after it in its row, which its function commits in the chosen one's place where it
        // stands under a rule other than equality (synthetic acceptance).
        let tree = match stride > 1 {
            true => Some((
                ids.reshape((rows, stride))?,
                parents.reshape((rows, stride))?,
            )),
            false => None,
        };
        let successors = match (&tree, &sampled_draws) {
            (Some((inputs, parents)), Some(_)) => Some(successors(inputs, parents)?),
            _ => None,
        };
        let record = Sampling {
            parameters: parameters.clone(),
            slots: self.column(Column::Slots, logits)?,
            counts: self.slots.counts().clone(),
            bias: self.slots.bias().clone(),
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
        };

        let sampling_param = match record.draws {
            None => parameters.narrow(1, 0, 0)?,
            Some(_) => parameters.clone(),
        };
        // The model's step, cut into the bucket's microbatches (`parts`); everything before it
        // and after it computes over the step's whole rows.
        let step = Step {
            function: bucket.function.as_ref(),
            batch: &batch,
            inputs: (&ids, &batch.logits_rows, &sampling_param),
            pages: &pages,
            state: lent_state.as_ref().map(|lent| &lent.arena),
            exchange: exchange.as_ref(),
            record: &record,
        };
        let step_out = self.step_model(&step, parts, joins)?;
        if joins {
            return Ok((Vec::new(), None));
        }
        let chosen = step_out.tokens;
        let hidden = step_out.hidden;

        // Each logits row's scores are its committed token's: the token after it in its row
        // where that is what its function committed, else its chosen token's.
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
        let prompt = match bucket.mode.scores {
            true => self.score_prompt(bucket, |start, count| {
                Ok(self
                    .model
                    .compute_logits(&hidden.narrow(0, start, count)?)?)
            })?,
            false => Vec::new(),
        };

        // Which logits rows stand: the function's statement, every one where it states none.
        let stands = match &step_out.commit {
            Some(commit) => commit.clone(),
            None => Tensor::ones(logits, DType::U32, chosen.device())?,
        };

        // ---- The commit: the step's statement applied to its slots' progress ----
        let step = Stated {
            stride,
            chosen: &chosen,
            commit: step_out.commit.as_ref(),
            proposal: step_out.propose.as_ref(),
            prepared: (&positions, &drawn, &parents),
            ids: &ids,
        };
        let committed = self.commit(&step, (rows, tokens), &pages)?;

        let mut scores = scores.into_iter();
        let mut outputs = vec![chosen];
        outputs.extend(scores.by_ref());
        outputs.extend(record.valid);
        outputs.extend(prompt);
        outputs.push(committed);
        outputs.push(stands);
        outputs.push(refused);
        Ok((outputs, Some(hidden)))
    }
}

impl Forward for ModelRunner {
    fn buckets(&self) -> Vec<Bucket> {
        let policy = lock(&self.policy);
        self.buckets
            .capture_order()
            .filter(|bucket| policy.captures(bucket))
            .cloned()
            .collect()
    }

    fn eager_buckets(&self) -> Vec<Bucket> {
        let policy = lock(&self.policy);
        self.buckets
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
        if !self.buckets.contains(bucket) {
            return Err(Error::Invariant(format!(
                "bucket {bucket} is none the runner states"
            )));
        }

        // A join's inputs are an idle decode of one row whose row holds no token (`forward`).
        if bucket.is_expert_join() || self.regions.as_ref().is_some_and(Regions::experts_only) {
            return self.join_inputs(columns);
        }

        let idle = stage::idle(bucket, self.config.page_size, self.config.max_kv_len);
        stage::fill(
            (
                &self.layout,
                self.config.slots,
                self.model.vocabulary(),
                self.bounds(),
            ),
            &idle,
            bucket,
            columns,
        )?;
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        self.model.packages()
    }
}

impl Runner for ModelRunner {
    fn serves(&self, shape: &BatchShape) -> bool {
        lock(&self.policy).serves(shape)
    }

    fn functions(&self) -> &[String] {
        &self.config.functions
    }

    fn missing_buckets(&self, batch: &ScheduleOutput) -> Vec<(Bucket, u64)> {
        // Steady-state fast path: zero overhead once all buckets are installed and no unexamined
        // on-demand buckets remain from a concurrent generation preparation.
        if self.graphs.captured_count() >= self.buckets.iter().len()
            && !self.graphs.has_unexamined()
        {
            return Vec::new();
        }
        if !batch.media.is_empty()
            || batch.shape.is_media()
            || batch.shape.is_expert_join()
            || (batch.requests.is_empty() && batch.columns.calls() == 0)
        {
            return Vec::new();
        }

        let columns = &batch.columns;
        let shape = match batch.shape.mode.progress {
            true => {
                let longest = columns
                    .rows
                    .query_offsets
                    .windows(2)
                    .map(|span| u32::try_from(span[1] - span[0]).unwrap_or(0))
                    .max()
                    .unwrap_or(1)
                    .max(1);
                let rows = columns.calls() as u32;
                BatchShape::step(
                    batch.shape.function.clone(),
                    batch.shape.mode,
                    rows,
                    rows * longest,
                )
            }
            false => batch.shape.clone(),
        };

        if self.union.is_none() && policy::batch_shape(&shape).is_some() {
            let function = shape.function.as_ref();
            let tokens = columns.tokens() as u32;
            let id = batch.id.0 as u32;
            let decision = lock(&self.policy)
                .run(function, tokens, &batch.requests, id)
                .and_then(|decisions| decisions.of(function, id));
            let Ok(decision) = decision else {
                return Vec::new();
            };
            *self.cached_decision.borrow_mut() = Some((batch.id.0, decision.clone()));
            if let Decision::Replay(graph) = decision
                && let Some(bucket) = self.buckets.iter().find(|bucket| {
                    bucket.holds(&shape) && policy::shape(bucket).is_some_and(|held| held == graph)
                })
                && let Some(generation) = self.graphs.needs_capture(bucket)
            {
                return vec![(bucket.clone(), generation)];
            }
            return Vec::new();
        }

        if self.union.is_none() {
            if let Some(bucket) = self.config.buckets.select(&shape)
                && let Some(generation) = self.graphs.needs_capture(&bucket)
            {
                return vec![(bucket, generation)];
            }
            return Vec::new();
        }

        // Expert union: capture any uncaptured capacity/microbatch variant of the base bucket
        // so every rank agrees on the agreed capacity class without falling back to a larger size.
        let Some(base) = self.config.buckets.select(&shape) else {
            return Vec::new();
        };
        self.buckets
            .iter()
            .filter(|bucket| {
                bucket.function == base.function
                    && bucket.mode == base.mode
                    && bucket.rows == base.rows
                    && bucket.tokens == base.tokens
                    && bucket.extent == base.extent
            })
            .filter_map(|bucket| {
                self.graphs
                    .needs_capture(bucket)
                    .map(|generation| (bucket.clone(), generation))
            })
            .collect()
    }

    fn leave_union(&mut self) -> Option<crate::runner::UnionMember> {
        self.union.take().map(crate::runner::UnionMember::new)
    }

    fn drain_retired(&mut self) -> usize {
        let mut drained = self
            .readback
            .as_ref()
            .map_or(0, |readback| lock(readback).drain_retired())
            + self.slots.drain_retired();
        if let Some((_, shape)) = self.prepared.as_mut() {
            drained += shape.slots.drain_retired();
        }
        if let Some((_, shape)) = self.kept.as_mut() {
            drained += shape.slots.drain_retired();
        }
        drained
    }

    /// The runner's forward over `graphs`: the model, the slot state, the cache and the state
    /// buffers, the content staging and the union's regions are the runner's own, which idle
    /// inputs address only at their padding rows and pages.
    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        let shape = Form {
            model: Arc::clone(&self.model),
            config: self.config.clone(),
            graphs,
            layout: self.layout.clone(),
            slots: self.slots.shared(),
            buckets: self.buckets.clone(),
            policy: Arc::clone(&self.policy),
            content: self.content.clone(),
            drafts: self.drafts.clone(),
            state: self.state.clone(),
        };

        Ok(Box::new(self.instance(shape)))
    }

    fn parallel_capturers(&self, count: usize) -> Result<Vec<Box<dyn Forward>>> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let model = self.model.clone_instance()?;
            let shape = Form {
                model,
                config: self.config.clone(),
                graphs: self.graphs.beside()?,
                layout: self.layout.clone(),
                slots: self.slots.shared(),
                buckets: self.buckets.clone(),
                policy: Arc::clone(&self.policy),
                content: self.content.clone(),
                drafts: self.drafts.clone(),
                state: self.state.clone(),
            };
            out.push(Box::new(self.instance(shape)) as Box<dyn Forward>);
        }
        Ok(out)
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
        options: &GraphOptions,
        model: Option<&crate::runner::model::Model>,
        kernels: &Arc<ops::Generation>,
    ) -> Result<Option<Measure>> {
        let Some(model) = model.map_or(Some(&self.model), crate::runner::model::Model::text) else {
            return Ok(None);
        };

        let shape = self.shape(options, model, false, |inputs| {
            self.graphs.measuring(Arc::clone(kernels), inputs)
        })?;
        let storage = self.shape_bytes(&shape)?;

        Ok(Some(Measure {
            storage,
            instance: Box::new(self.instance(shape)),
        }))
    }

    /// Prepares the shape of `options` for generation `number`, whose kernels are `kernels`,
    /// beside the serving one: its graphs over `region` (the runner's own when `None`) with an
    /// input buffer of `values` bytes a slot, planning in `planning` bytes of planning
    /// region ([`Graphs::over`]), and every storage of the shape
    /// that differs from the serving one's allocated on the runner's device. The shape computes
    /// with `model` when the generation loads one, else with the serving model.
    ///
    /// # Errors
    ///
    /// As [`ModelRunner::shape`]; [`Error::State`] while another shape is prepared or kept.
    fn reshape(
        &mut self,
        number: u64,
        (options, model): (&GraphOptions, Option<&crate::runner::model::Model>),
        kernels: Arc<ops::Generation>,
        (region, values, planning): (Option<platform::Lease>, u64, u64),
    ) -> Result<bool> {
        if self.prepared.is_some() || self.kept.is_some() {
            return Err(Error::State(
                "a runner prepares one shape at a time: a generation's shape is held",
            ));
        }

        let Some(model) = model.map_or(Some(&self.model), crate::runner::model::Model::text) else {
            return Ok(false);
        };
        let model = Arc::clone(model);
        let shape = self.shape(options, &model, true, |inputs| {
            self.graphs
                .over(kernels, region, inputs, (values, planning))
        })?;
        self.prepared = Some((number, shape));
        Ok(true)
    }

    fn reshaped(&self) -> Option<(u64, &Graphs)> {
        self.prepared
            .as_ref()
            .map(|(number, shape)| (*number, &shape.graphs))
    }

    fn reshaped_functions(&self) -> &[String] {
        self.prepared
            .as_ref()
            .map_or(&[], |(_, shape)| shape.config.functions.as_slice())
    }

    /// The forward of the prepared shape over `graphs`, as [`Runner::capturer`] makes the
    /// serving shape's.
    fn reshaped_capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        let Some((_, prepared)) = &self.prepared else {
            return Err(Error::State("the runner prepares no shape"));
        };
        let shape = Form {
            model: Arc::clone(&prepared.model),
            config: prepared.config.clone(),
            graphs,
            layout: prepared.layout.clone(),
            slots: prepared.slots.shared(),
            buckets: prepared.buckets.clone(),
            policy: Arc::clone(&prepared.policy),
            content: prepared.content.clone(),
            drafts: prepared.drafts.clone(),
            state: prepared.state.clone(),
        };

        Ok(Box::new(self.instance(shape)))
    }

    /// The capture and planning instances of the serving shape computing with `model`, each
    /// with the runner policy of `model`'s modules: the buckets the capture instance states are
    /// those that policy captures, or a vision runner's own fixed encoder buckets.
    fn instances(
        &self,
        model: &crate::runner::model::Model,
    ) -> Result<Option<crate::runner::Pair>> {
        let Some(model) = model.text() else {
            return Ok(None);
        };

        let capture: Box<dyn Forward> = self.remodeled(model, self.graphs.beside()?)?;
        // The planning region is the runner's standing one, made at the worker's start for the
        // buckets it captures; a model whose buckets outgrow it computes in a shape of its own.
        let captured = Forward::buckets(self);
        let planning: Box<dyn Forward> = self.remodeled(model, self.graphs.planning(&captured)?)?;
        Ok(Some((capture, planning)))
    }

    /// Holds the instance of the serving shape computing with `model` over graphs beside the
    /// runner's ([`ModelRunner::next_model`]): the runner's own graphs prepare the generation's
    /// buckets, and the instance writes the host values of the steps that compute at it.
    fn prepare_model(&mut self, number: u64, model: &crate::runner::model::Model) -> Result<bool> {
        let Some(model) = model.text() else {
            return Ok(false);
        };
        if self.next_model.is_some() || self.kept_model.is_some() || self.prepared.is_some() {
            return Err(Error::State(
                "a runner computes with one other model at a time: a generation's model is held",
            ));
        }

        let next = self.remodeled(model, self.graphs.beside()?)?;
        self.next_model = Some((number, next));
        Ok(true)
    }

    /// The runner serves the prepared model and its policy, and the instance that held them
    /// holds what served ([`ModelRunner::kept_model`]).
    fn switch_model(&mut self, number: u64) -> Result<bool> {
        let Some((prepared, mut next)) = self.next_model.take() else {
            return Ok(false);
        };
        if prepared != number {
            self.next_model = Some((prepared, next));
            return Err(Error::Invariant(format!(
                "generation {number} switches, and the runner prepared the model of generation \
                 {prepared}"
            )));
        }

        self.exchange_model(&mut next);
        self.kept_model = Some((number, next));
        Ok(true)
    }

    fn commit_model(&mut self, number: u64) -> bool {
        match self.kept_model.take() {
            // The kept model's last step ended: the worker committed behind every batch that
            // computed at the kept generation.
            Some((kept, _)) if kept == number => true,
            other => {
                self.kept_model = other;
                false
            }
        }
    }

    fn rollback_model(&mut self, number: u64) {
        if self
            .next_model
            .as_ref()
            .is_some_and(|(prepared, _)| *prepared == number)
        {
            self.next_model = None;
            return;
        }
        match self.kept_model.take() {
            Some((kept, mut instance)) if kept == number => {
                // The kept model and its policy serve again from the next step on.
                self.exchange_model(&mut instance);
            }
            other => self.kept_model = other,
        }
    }

    fn begin_trial_protection(&mut self, number: u64) -> Result<()> {
        if let Some(arena) = &self.arena {
            service::lock(arena).begin_trial(number, self.stream.as_ref())?;
        }
        Ok(())
    }

    fn commit_trial_protection(&mut self, number: u64) -> Result<()> {
        if let Some(arena) = &self.arena {
            service::lock(arena).commit_trial(number, self.stream.as_ref())?;
        }
        Ok(())
    }

    fn rollback_trial_protection(&mut self, number: u64) -> Result<()> {
        if let Some(arena) = &self.arena {
            service::lock(arena).rollback_trial(number, self.stream.as_ref())?;
        }
        Ok(())
    }

    fn switch_shape(&mut self, number: u64) -> Result<bool> {
        match &self.prepared {
            None => return Ok(false),
            Some((prepared, _)) if *prepared != number => {
                return Err(Error::Invariant(format!(
                    "generation {number} switches, and the runner prepared the shape of \
                     generation {prepared}"
                )));
            }
            Some(_) => {}
        }

        // What can fail runs while the shape is still prepared and the serving graphs are still
        // paired with the generation, so a failed switch leaves the runner for the rollback
        // as it was. The slots' state rings return to their live blocks behind the steps the
        // serving shape launched (the shape that serves next keeps the spares of its own rings),
        // then the serving graphs end their pairing, which switched nothing of theirs.
        self.settle(None)?;
        self.graphs.rollback(number)?;

        let Some((_, mut shape)) = self.prepared.take() else {
            return Err(Error::Invariant(format!(
                "generation {number}'s prepared shape left the runner during its switch"
            )));
        };
        shape.graphs.take_over(&self.graphs)?;
        self.exchange(&mut shape);
        // The shape that serves now reads the slots' next tokens from its own future when the
        // two hold them apart: they are handed over behind the steps the kept shape launched.
        shape.slots.carry(&self.slots)?;
        self.kept = Some((number, shape));
        Ok(true)
    }

    fn commit_shape(&mut self, number: u64) -> Result<bool> {
        match self.kept.take() {
            Some((kept, shape)) if kept == number => {
                // The kept shape's graphs are released once the device passed their last replay.
                shape.graphs.wait()?;
                drop(shape);
                Ok(true)
            }
            other => {
                self.kept = other;
                Ok(false)
            }
        }
    }

    fn rollback_shape(&mut self, number: u64) -> Result<bool> {
        if self
            .prepared
            .as_ref()
            .is_some_and(|(prepared, _)| *prepared == number)
            && let Some((_, shape)) = self.prepared.take()
        {
            // The prepared shape's graphs, and the step pages they address, are released once
            // the device passed what was issued on them: the preparation's captures.
            shape.graphs.wait()?;
            drop(shape);
            return Ok(false);
        }

        if !self.kept.as_ref().is_some_and(|(kept, _)| *kept == number) {
            return Ok(false);
        }

        // The rings of the generation's shape settle while the kept shape is still kept, so a
        // rollback that fails here can be asked again.
        self.settle(None)?;
        let Some((_, mut shape)) = self.kept.take() else {
            return Err(Error::Invariant(format!(
                "the shape generation {number} kept left the runner during its rollback"
            )));
        };
        shape.graphs.take_over(&self.graphs)?;
        self.exchange(&mut shape);
        shape.slots.carry(&self.slots)?;
        // The rolled-back shape's graphs are released once the device passed them.
        shape.graphs.wait()?;
        drop(shape);
        Ok(true)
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
        if !batch.shape.mode.progress {
            self.place_content(batch)?;
        }
        self.fill(batch, &bucket)?;
        Ok(bucket)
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
        copies: &mut Option<Event<platform::Pending>>,
        resume: Waker,
    ) -> Result<bool> {
        if !self.overlaps(batch) {
            return Ok(false);
        }
        if self.lander.is_none() {
            self.lander = Some(crate::runner::Lander::spawn(
                "lander",
                "starting a runner's lander thread",
                Landing::land,
            )?);
        }

        let flight = self.launch(batch, tables, Instant::now())?;
        let readback = Arc::clone(self.readback.as_ref().ok_or(Error::State(
            "the runner's graphs hold no device to read a step from",
        ))?);
        let landed = Arc::new(Landed::default());
        let event = lock(&readback).event(&flight.pending)?;
        let landing = Landing {
            flight,
            batch: Arc::clone(batch),
            event,
            copies: copies.take(),
            readback,
            landed: Arc::clone(&landed),
            resume,
        };
        let watched = match &self.lander {
            Some(lander) => lander.submit(landing),
            None => Err(Box::new(landing)),
        };

        // A step no thread lands would never be read: it is read here, which frees its turn,
        // and the batch fails.
        if let Err(landing) = watched {
            let _ = land(&mut lock(&landing.readback), batch, landing.flight);
            return Err(Error::State("a runner's lander thread has stopped"));
        }
        self.flights.push_back((batch.id, landed));
        Ok(true)
    }

    /// One step of `batch` over `tables` (module documentation), or the settling of the step
    /// [`Runner::start`] launched for it, whose outputs its lander thread landed with the observed
    /// end of the step and of the copies that started with it.
    fn execute(
        &mut self,
        batch: &ScheduleOutput,
        tables: &PageTable,
    ) -> Result<Event<Completed, BatchOutput>> {
        let launched = self
            .flights
            .iter()
            .position(|(id, _)| *id == batch.id)
            .and_then(|at| self.flights.remove(at));
        if let Some((_, landed)) = launched {
            // The lander observed the step's end and its copies' on its thread.
            return lock(&landed.0).take().unwrap_or(Err(Error::State(
                "a step's settling turn came before its lander landed it",
            )));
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
                self.graphs.behind()
            }
            None if !tables.has_pending() => Ok(Event::empty()),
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

    fn copy(&mut self, copies: &[BlockCopy]) -> Event<platform::Pending, Result<()>> {
        let mut copied = Event::empty();
        let issued = match self.page_work.as_mut() {
            Some(hook) => hook(PageWork::Copies(copies, &mut copied)),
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
        pending
    }

    fn settle_slot(&mut self, slot: Option<u32>) -> Result<Event<platform::Pending>> {
        if self
            .state
            .as_ref()
            .is_none_or(|state| state.spares.is_none())
        {
            return Ok(Event::empty());
        }
        self.settle(slot)?;
        self.graphs.behind()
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
pub(super) fn at_capacity(graphs: &Graphs, bucket: &Bucket, agreed: Agreed) -> Result<Bucket> {
    let stated = bucket.at_capacity(0).in_parts(agreed.parts);

    graphs
        .select(|held| held.at_capacity(0) == stated && held.capacity >= agreed.capacity)
        .ok_or_else(|| {
            Error::Invariant(format!(
                "no captured graph of bucket {bucket} holds an expert step of {} rows a member \
                 in {} parts",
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
    if !shape.mode.greedy {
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
    /// Every kernel the probe steps launch, as `(operator, entry)`: the modules the candidate
    /// generation compiles and loads.
    pub(crate) keys: BTreeSet<(std::borrow::Cow<'static, str>, String)>,
    /// The bytes of the region the steps' forwards allocate in (`Graphs::peak`).
    pub(crate) peak: u64,
    /// The bytes of host values one step copies (`Graphs::input_peak`).
    pub(crate) inputs: u64,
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
        self.slots.reset()?;
        self.slots.begin()?;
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
        self.slots.start(columns, &new, false)
    }

    /// Writes multiple `(slot, futures)` updates asynchronously on the runner's stream and waits
    /// once at the end, avoiding one `cuEventSynchronize` round-trip per forced slot.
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
        let future = self.slots.future();
        let width = future.dims().get(1).copied().unwrap_or(1);
        let mut last = None;
        for &(slot, futures) in updates {
            let row = stage::slot_row(slot, self.config.slots)?;
            if futures.len() > width {
                return Err(Error::Invalid(format!(
                    "{} next inputs for a slot whose future row holds {width}",
                    futures.len()
                )));
            }
            let to =
                future_row(future, row, width)?.slice(0, std::mem::size_of_val(futures) as u64)?;
            let bytes: &[u8] = bytemuck::cast_slice(futures);
            last = Some(platform::copy_from_host(&to, bytes, stream)?);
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
        let rows = (self.config.slots as usize) + 1;
        let future = self.slots.future();
        let width = future.dims().get(1).copied().unwrap_or(1);
        let stride = future.stride().first().copied().unwrap_or(width);
        let future_bytes = (rows * stride * std::mem::size_of::<u32>()) as u64;
        let future_lease = crate::runner::span(future, future_bytes)?;
        let lengths_bytes = (rows * std::mem::size_of::<i32>()) as u64;
        let lengths_lease = crate::runner::span(self.slots.lengths(), lengths_bytes)?;
        Ok((future_lease, stride, width, lengths_lease))
    }

    /// Maps a 1-based probe slot id to its row index in `future` / `lengths`.
    pub(crate) fn probe_slot_row(&self, slot: u32) -> Result<usize> {
        Ok(stage::slot_row(slot, self.config.slots)? as usize)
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
            self.config.page_size,
            self.cache.len() as u32,
        )?;
        if let Some(first) = refused.first() {
            return Err(Error::Invariant(format!(
                "a probe step's token was refused its block: {first:?}"
            )));
        }
        stage::fill(
            (
                &self.layout,
                self.config.slots,
                self.model.vocabulary(),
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
        let logits = self.model.compute_logits(&selected)?;
        Ok(Some((chosen, logits)))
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
        model: &Arc<crate::package::PackageModel>,
        kernels: &Arc<ops::Generation>,
        buckets: &[Bucket],
        width: u32,
    ) -> Result<ShadowProfile> {
        let graphs = self
            .graphs
            .measuring(Arc::clone(kernels), self.graphs.inputs_bytes())?;
        let mut profiled = self.remodeled(model, graphs)?;
        let distributed = model.keeps_distributions();
        profiled.slots = match profiled.slots.holds_less(width, distributed) {
            true => profiled.slots.with_future(width, distributed)?,
            false => profiled.slots.keeping(distributed),
        };
        let graphs = Forward::graphs(profiled.as_ref());
        for bucket in buckets {
            graphs.profile_with(bucket, Forward::packages(profiled.as_ref()), || {
                profiled.shadow_forward(bucket).map(drop)
            })?;
        }
        Ok(ShadowProfile {
            profiles: graphs.profiles(),
            keys: graphs.keys(),
            peak: graphs.peak(),
            inputs: graphs.input_peak(),
        })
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
        model: &Arc<crate::package::PackageModel>,
        kernels: Arc<ops::Generation>,
        (region, values): (Option<platform::Lease>, u64),
        profiles: &Profiles,
        width: u32,
    ) -> Result<Box<Self>> {
        let graphs = self
            .graphs
            .over(kernels, region, self.graphs.inputs_bytes(), (values, 0))?;
        graphs.adopt_profiles(profiles);
        let mut runner = self.remodeled(model, graphs)?;
        // A remodeled instance reads the slot state and writes none of it from the host; the
        // candidate starts its own probe slots, so it holds the means to. When the candidate
        // speculates over more drafts than the serving slots hold, widen its future/parents tables.
        let slots = self.slots.with_rows(self.slots.rows())?;
        let distributed = model.keeps_distributions();
        runner.slots = match slots.holds_less(width, distributed) {
            true => slots.with_future(width, distributed)?,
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
