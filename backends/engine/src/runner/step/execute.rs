//! Execution, forward graph construction, and `Runner` trait implementation for `StepRunner`.

use super::*;

impl StepRunner {
    /// Serves one step of `batch` over `tables` and waits for it: everything of
    /// [`Runner::execute`] but waiting for the copies the batch took.
    fn serve(&mut self, batch: &Batch, tables: &BlockTables) -> Result<BatchOutput> {
        if !batch.media.is_empty() {
            let content = self.content.as_ref().ok_or_else(|| {
                Error::Invalid(format!(
                    "batch {} carries media rows, and this runner has no content context",
                    batch.id.0
                ))
            })?;
            return content.serve_encode(
                &self.model,
                &self.graphs,
                self.stream.as_ref(),
                batch,
                tables,
            );
        }
        let started = Instant::now();

        // A join names no call: it is this member's part in a step of the union.
        if batch.shape.is_expert_join() {
            return self.join_step(batch, started);
        }

        // Any other batch that names no call has no rows: it carries the table's changes and the
        // copies alone, which reached the runner before it, and computes nothing. Its output
        // names no call, and `execute` ends the copies with it.
        if batch.requests.is_empty() && batch.columns.calls() == 0 {
            return Ok(BatchOutput::default());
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
    /// staged vision content rows. A verification overlaps as any decode does, including on
    /// multimodal models whose content buffer is unused by text/progress steps. Every other batch
    /// is served by [`Runner::execute`] alone.
    fn overlaps(&self, batch: &Batch) -> bool {
        batch.media.is_empty()
            && self.readback.is_some()
            && self.union.is_none()
            && (self.content.is_none() || batch.columns.vision.is_empty())
            && !batch.shape.is_expert_join()
            && !(batch.requests.is_empty() && batch.columns.calls() == 0)
    }

    /// Issues one step of `batch`, a batch with rows, over `tables`, which the runner took at
    /// `started`: steps 1 to 7 of the module documentation, then the copy of the step's
    /// outputs to the host behind them. Nothing of the step is waited for; the returned flight
    /// is what [`StepRunner::land`] reads once the device completed it.
    fn launch(&mut self, batch: &Batch, tables: &BlockTables, started: Instant) -> Result<Flight> {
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
        // out on no request slot (`columns::without_writes`): the cache slots the device computes
        // for a decode's or a verification's rows come from their slot's table, which nulling
        // the staged slots alone would leave them writing through.
        let (mapping, refused) = self.slot_mapping(batch, tables)?;
        let inert;
        let laid = match refused.is_empty() {
            true => batch,
            false => {
                let columns = columns::without_writes(&batch.columns, &refused)
                    .map_err(|error| Error::Invalid(format!("batch {}: {error}", batch.id.0)))?;
                inert = Batch {
                    columns,
                    ..batch.clone()
                };
                &inert
            }
        };
        // When no expert union needs a second staging pass over `self.inputs`, write columns
        // directly into the pinned `InputBuffer` slot, saving host memcpy on wide steps.
        let direct = self.union.is_none();
        let masks = if direct {
            self.prepare_direct_inputs(laid, &base, tables, &mapping)?
        } else {
            self.fill_inputs(laid, &base, tables, &mapping, None)?
        };
        let images = self.content_copies(batch, tables)?;

        // The slot state's writes, ahead of the replay that reads them, from a staging turn no
        // copy in flight reads (`Slots::begin`): a step launched while earlier ones replay does
        // not wait for them.
        self.slots.begin()?;
        self.slots
            .start(&batch.columns, &batch.new_slots, base.is_decode())?;
        if !masks.is_empty() {
            self.slots.ban(&masks)?;
        }
        if !batch.shape.mode.progress {
            self.place_content(batch, &images)?;
        }

        // A refused call's slot is restored from no checkpoint: its rows read no live block.
        if let Some(hook) = self.page_work.as_mut() {
            hook(PageWork::BeforeReplay(laid, tables))?;
        }

        // A member of an expert union agrees the step with the other members, which blocks
        // until each has entered it, and runs the capacity class that holds it, cut into the
        // parts the members agreed.
        let bucket = match self.union.as_mut() {
            Some(member) => {
                let tokens = batch.columns.tokens() as u32;
                let asked = experts::asked_parts(&self.buckets, &base);
                let agreed = member.enter(tokens, asked, batch)?;

                let bucket = at_capacity(&self.graphs, &base, agreed)?;
                if let Some(stream) = &self.stream {
                    member.write(agreed.capacity, stream)?;
                }
                bucket
            }
            None => base,
        };
        if !direct {
            self.write_inputs(&bucket)?;
        }
        span::end(Stage::CopyIn, id);

        let launched = Instant::now();
        span::begin(Stage::Launch, id);
        let mut outputs = self.graphs.bracket_step(|| match self.eager.get() {
            true => self.graphs.eager(&*self, &bucket),
            false => self.graphs.replay(&bucket),
        })?;
        span::end(Stage::Launch, id);

        // The forward's last output is each row's write refusal (`prepare_inputs`); the step's
        // own outputs are those before it, which it is read back behind.
        let refusals = outputs.pop().ok_or_else(|| {
            Error::Invariant(format!(
                "the forward of bucket {bucket} returned no write refusals"
            ))
        })?;

        // Determine whether the model appended a trailing `[rows, drafts]` proposal tensor:
        // scored vs unscored output counts always differ by 2 or 4 (even), so an appended
        // proposal tensor shifts the count by 1 (disjoint).
        let prompt_len = if bucket.mode.scores {
            2 + if self.config.candidates > 0 { 2 } else { 0 }
        } else {
            0
        };
        let valid_len = usize::from(!bucket.mode.greedy);
        let agreed_len = usize::from(bucket.is_verify());
        let unscored_len = 3 + valid_len + prompt_len + agreed_len;
        let scored_len = unscored_len + 2 + if self.config.candidates > 0 { 2 } else { 0 };
        let proposals = usize::from(
            self.config.drafts > 0
                && bucket.mode.outputs
                && (outputs.len() == unscored_len + 1 || outputs.len() == scored_len + 1),
        );

        let (Some(readback), Some(stream)) = (self.readback.as_ref(), self.stream.as_ref()) else {
            return Err(Error::State(
                "the runner's graphs hold no device to read a step from",
            ));
        };
        // The device-to-host stage lasts until the host holds the outputs (`land`).
        span::begin(Stage::CopyOut, id);
        outputs.push(refusals);
        let pending = lock(readback).issue(&outputs, stream)?;

        Ok(Flight {
            bucket,
            refused,
            pending,
            proposals,
            drafts: self.config.drafts as usize,
            candidates: self.config.candidates,
            vocabulary: self.model.vocabulary(),
            started,
            launched,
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

impl Forward for StepRunner {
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
            .collect()
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        // The base's calls of operators in this forward resolve in its model's modules, as the
        // model's own calls do: a forward at a generation's model computes with its kernels.
        let _packages = ops::packages::enter(self.model.packages());
        if !self.buckets.contains(bucket) {
            return Err(Error::Invariant(format!(
                "bucket {bucket} is none the runner states"
            )));
        }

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

        let verify = bucket.is_verify();
        let decode = bucket.is_decode();
        let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
        let drafts = self.config.drafts as usize;
        let sampled = if verify { tokens } else { rows };

        let paired_verify = verify && self.verification.get();
        let scratch_verify = verify && self.scratch_verification();
        let paired_nonverify = !verify && self.paired.get();

        // Paired forwards copy live recurrent state into their isolated target blocks first.
        let state = if paired_verify {
            if !scratch_verify
                && let Some(views) = self.state.as_ref()
            {
                ops::comparison::without_comparison(|| {
                    self.copy_paired_state((views, views), rows)
                })?;
            }
            if scratch_verify {
                self.scratch_state.as_ref()
            } else {
                self.state.as_ref()
            }
        } else if paired_nonverify {
            if let (Some(live), Some(scratch)) = (&self.state, &self.scratch_state) {
                ops::comparison::without_comparison(|| {
                    self.copy_paired_state((live, scratch), rows)
                })?;
            }
            self.scratch_state.as_ref()
        } else {
            self.state.as_ref()
        };

        // ---- Gather every appended attention group's page tables ----
        let table_rows = self.column(Column::TableRows, rows)?;
        let pages = if verify {
            self.verified_pages(&table_rows)?
        } else {
            self.gathered_pages(&table_rows)?
        };

        // ---- Prepare inputs from each slot's progress on device ----
        let scratch = match verify {
            true => scratch_verify,
            false => paired_nonverify,
        };
        let prepared = self.prepare((rows, tokens), (&pages[0].tables, scratch))?;
        let refused = prepared.refused.clone();
        let ids = prepared.ids.clone();
        let positions = prepared.positions.clone();
        let seq_lens = prepared.seq_lens.clone();
        let slots = self.column(Column::Slots, sampled)?;

        // For non-greedy verification, build the per-token draft and penalty-extra views from
        // `ids`. Pure-greedy verification runs `greedy_argmax` directly and reads neither view.
        let verify_drafts = if verify && !bucket.mode.greedy {
            let drafted = ids
                .reshape((rows, drafts + 1))?
                .narrow(1, 1, drafts)?
                .contiguous()?;
            let none = self.column(Column::NoSlot, 1)?;
            let cells = Tensor::cat(&[&drafted.flatten_all()?, &none], 0)?;
            let verified = cells.index_select(&self.column(Column::DraftCells, tokens)?, 0)?;
            let extras = cells
                .index_select(&self.column(Column::Extras, tokens * drafts)?, 0)?
                .reshape((tokens, drafts))?;
            Some((verified, extras))
        } else {
            None
        };

        // Token-history ids for models that read ids before each token.
        let contexts = match self.slots.context() {
            Some(table) if verify => {
                let gathered = table.index_select(&self.column(Column::SlotRows, tokens)?, 0)?;
                let index = self.column(Column::TokenContext, (tokens, table.dim(1)?))?;
                Some(history_ids(&gathered, &ids, &index)?)
            }
            Some(table) => {
                let slot_rows = self.column(Column::SlotRows, rows)?;
                Some(table.index_select(&slot_rows, 0)?)
            }
            None => None,
        };

        // Staged content fields for prefill steps on runners lent a content context.
        let content = self.content.as_ref().filter(|_| !decode && !verify);
        let query_offsets = self.column(Column::QueryOffsets, rows + 1)?;
        let logits_rows = self.column(Column::LogitsRows, sampled)?;
        let stateful = self.state.is_some();
        let batch = TokenBatch {
            token_ids: contexts.as_ref().map(|_| ids.clone()),
            token_history: contexts.clone(),
            content: match content {
                Some(content) => Some(content.batch(tokens)?),
                None => None,
            },
            positions,
            slot_mapping: prepared.slots.clone(),
            state_offsets: match (stateful, verify) {
                (true, true) => Some(self.column(Column::StateOffsets, rows + 1)?),
                (true, false) => Some(query_offsets.clone()),
                (false, _) => None,
            },
            state_lens: stateful.then(|| seq_lens.clone()),
            seq_lens,
            query_offsets,
            logits_rows,
            decode: decode || verify,
            page_size: self.config.page_size,
            num_tokens: bucket.tokens,
            max_kv_len: self.config.max_kv_len,
            queries: self.column(Column::Queries, rows)?,
            live_tokens: Some(self.column(Column::LiveTokens, 1)?),
            state_blocks: stateful
                .then(|| self.column(Column::StateBlocks, rows))
                .transpose()?,
            checkpoints: stateful.then(|| prepared.checkpoints.clone()),
            checkpoint_blocks: stateful.then(|| prepared.checkpoint_blocks.clone()),
            token_blocks: (stateful && verify)
                .then(|| self.column(Column::TokenBlocks, tokens))
                .transpose()?,
            parents: Some(prepared.parents.clone()),
            draws: Some(prepared.draws.clone()),
            next_ids: Some(self.column(Column::NextIds, rows)?),
            accept_rates: verify
                .then(|| self.column(Column::AcceptRates, drafts))
                .transpose()?,
        };
        batch.check()?;

        // ---- Sampling record ----
        let parameters = self.column(Column::Parameters, (sampled, PARAMETER_COLUMNS as usize))?;
        let adjustments = self.column(Column::Adjustments, (sampled, 2))?;
        let bans = self.slots.bans().narrow(0, 0, sampled)?;
        let draws = match bucket.mode.greedy {
            true => None,
            false if verify => Some(prepared.draws.narrow(0, 0, 1)?.reshape(tokens)?),
            false => Some(
                prepared
                    .draws
                    .narrow(0, 0, 1)?
                    .reshape(tokens)?
                    .index_select(&self.column(Column::LogitsRows, rows)?, 0)?,
            ),
        };
        let record = Sampling {
            parameters: parameters.clone(),
            slots: slots.clone(),
            counts: self.slots.counts().clone(),
            bias: self.slots.bias().clone(),
            adjustments,
            bans,
            valid: draws
                .as_ref()
                .map(|_| Tensor::ones(sampled, DType::I32, parameters.device()))
                .transpose()?,
            scores: draws.as_ref().map(|_| self.scores(sampled)).transpose()?,
            drafts: match (&draws, &verify_drafts) {
                (Some(_), Some((verified, _))) => Some([
                    verified.clone(),
                    ops::empty(tokens, DType::F32)?,
                    ops::empty(tokens, DType::I32)?,
                ]),
                _ => None,
            },
            draws,
            extras: verify_drafts.as_ref().map(|(_, extras)| extras.clone()),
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
            state,
            exchange: exchange.as_ref(),
            record: &record,
        };
        let step_out = self.step_model(&step, parts, joins)?;
        if joins {
            return Ok(Vec::new());
        }
        let valid = record.valid;

        if verify {
            let commit_mask = step_out.commit.ok_or_else(|| {
                Error::Invariant("verification forward returned no commit mask".into())
            })?;
            let committed = step_out.tokens;

            let scores = match (record.scores, record.drafts) {
                (Some(scores), Some([_, logprobs, ranks])) => {
                    let standing_u32 = commit_mask
                        .reshape((rows, drafts + 1))?
                        .narrow(1, 1, drafts)?
                        .contiguous()?;
                    let zeros_d = Tensor::zeros((rows, drafts), DType::U32, standing_u32.device())?;
                    let standing_bool = standing_u32.ne(&zeros_d)?;
                    let past =
                        Tensor::zeros((rows, 1), standing_bool.dtype(), standing_bool.device())?;
                    let stands = Tensor::cat(&[&standing_bool, &past], 1)?.flatten_all()?;
                    let mut outputs = scores.into_outputs();
                    outputs[0] = stands.where_cond(&logprobs, &outputs[0])?;
                    outputs[1] = stands.where_cond(&ranks, &outputs[1])?;
                    outputs
                }
                _ => Vec::new(),
            };

            let copy_state = self.state.is_some() && !paired_verify;
            let frames = if copy_state {
                self.config.state_frames as usize
            } else {
                0
            };

            let write_proposal = step_out.propose.is_some()
                && !self.paired.get()
                && !self.verification.get();
            let empty_u32_2d = ops::empty((0, 0), DType::U32)?;
            let empty_i32_2d = ops::empty((0, 0), DType::I32)?;
            let empty_i32_1d = ops::empty(0, DType::I32)?;

            let (prop_tokens_ref, prop_parents_ref) = match &step_out.propose {
                Some((prop_tokens, prop_parents)) if write_proposal => {
                    if prop_tokens.dims() != [rows, drafts] || prop_parents.dims() != [rows, drafts]
                    {
                        return Err(Error::Invariant(format!(
                            "proposal {:?}/{:?} does not match {rows} rows of {drafts} drafts",
                            prop_tokens.dims(),
                            prop_parents.dims(),
                        )));
                    }
                    (prop_tokens, prop_parents)
                }
                _ => (&empty_u32_2d, &empty_i32_2d),
            };

            let (token_frames, state_frames) = if frames > 0 {
                (
                    self.column(Column::TokenFrames, (tokens, frames))?,
                    self.column(Column::StateFrames, (rows, frames))?,
                )
            } else {
                (empty_u32_2d.clone(), empty_u32_2d.clone())
            };

            let agreed = ops::empty(rows, DType::U32)?;
            let last = ops::empty(rows, DType::U32)?;
            let logical = ops::empty(rows, DType::I32)?;
            let sampling = ops::empty(rows, DType::I32)?;
            let from_frames = if frames > 0 {
                ops::empty(rows * frames, DType::I32)?
            } else {
                empty_i32_1d.clone()
            };
            let from_first = if frames > 0 {
                ops::empty(rows, DType::I32)?
            } else {
                empty_i32_1d.clone()
            };
            let into_first = if frames > 0 {
                ops::empty(rows, DType::I32)?
            } else {
                empty_i32_1d.clone()
            };

            let table = self
                .column(Column::Commit, (COMMIT_FIELDS, self.layout.rows()))?
                .narrow(1, 0, tokens)?;
            let call_slots = self.column(Column::CallSlots, rows)?;
            let valid_arg = valid.as_ref().unwrap_or(&empty_i32_1d);

            // Single-launch fused verification epilogue: computes `agreed`/`last`, builds state
            // copy indices, commits verified + accepted-draft rows into slot state, writes
            // proposal columns `1..drafts+1`, and gathers updated `logical`/`sampling` outputs.
            ops::call::<ops::commit::VerifyCommit>(ops::commit::VerifyCommitArgs {
                columns: ops::operand(&table)?,
                commit_mask: ops::operand(&commit_mask)?,
                firsts: ops::operand(&self.column(Column::Firsts, rows)?)?,
                committed: ops::operand(&committed)?,
                ids: ops::operand(&ids)?,
                valid: ops::operand(valid_arg)?,
                active: ops::operand(&self.column(Column::Active, rows)?)?,
                continuation: ops::operand(&self.column(Column::Continuation, tokens)?)?,
                points: ops::operand(&self.column(Column::Points, rows * drafts)?)?,
                call_slots: ops::operand(&call_slots)?,
                prop_tokens: ops::operand(prop_tokens_ref)?,
                prop_parents: ops::operand(prop_parents_ref)?,
                token_frames: ops::operand(&token_frames)?,
                state_frames: ops::operand(&state_frames)?,
                future: ops::operand(self.slots.future())?,
                future_parents: ops::operand(self.slots.parents())?,
                predicates: ops::operand(self.slots.predicates())?,
                logical: ops::operand(self.slots.logical())?,
                sampling: ops::operand(self.slots.sampling())?,
                verified: ops::operand(self.slots.verified())?,
                penalties: ops::operand(self.slots.counts())?,
                agreed_out: ops::operand(&agreed)?,
                last_out: ops::operand(&last)?,
                logical_out: ops::operand(&logical)?,
                sampling_out: ops::operand(&sampling)?,
                from_frames: ops::operand(&from_frames)?,
                from_first: ops::operand(&from_first)?,
                into_first: ops::operand(&into_first)?,
                rows: rows as u64,
                drafts: drafts as u64,
                frames: frames as u64,
                write_proposal: u64::from(write_proposal),
            })?;

            if let Some(views) = self.state.as_ref().filter(|_| !paired_verify) {
                let fields = crate::memory::context::state_layers(&self.model.contexts());
                let mut groups: std::collections::BTreeMap<(usize, usize), Vec<&Tensor>> =
                    std::collections::BTreeMap::new();
                for (view, field) in views.iter().flatten().zip(fields.iter().flatten()) {
                    let held = columns::field_frames(view, field);
                    let row_bytes = view.dims()[1] * view.dtype().size_in_bytes().unwrap_or(0);
                    groups.entry((held, row_bytes)).or_default().push(view);
                }
                let into_all = state_frames.flatten_all()?.view(DType::I32)?;
                let mut extra_indices: std::collections::BTreeMap<usize, (Tensor, Tensor)> =
                    std::collections::BTreeMap::new();
                for ((held, _), group_views) in groups {
                    if held == 1 {
                        columns::copy_rows(&group_views, &[], &into_first, &from_first)?;
                    } else if held == frames {
                        columns::copy_rows(&group_views, &[], &into_all, &from_frames)?;
                    } else {
                        let (from, into) = match extra_indices.entry(held) {
                            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                            std::collections::btree_map::Entry::Vacant(entry) => {
                                let from = from_frames
                                    .reshape((rows, frames))?
                                    .narrow(1, 0, held)?
                                    .contiguous()?
                                    .flatten_all()?;
                                let into = state_frames
                                    .narrow(1, 0, held)?
                                    .contiguous()?
                                    .flatten_all()?
                                    .view(DType::I32)?;
                                entry.insert((from, into))
                            }
                        };
                        columns::copy_rows(&group_views, &[], into, from)?;
                    }
                }
            }

            let state_slots = self.column(Column::StateSlots, rows)?;
            if let (Some(table), Some(contexts), false) =
                (self.slots.context(), &contexts, paired_verify)
            {
                write_rows(table, &state_slots, &columns::continued(contexts, &ids, &last)?)?;
            }

            let proposed = step_out.propose.map(|(prop_tokens, _)| prop_tokens);

            let mut scores = scores.into_iter();
            let mut outputs = vec![committed];
            outputs.extend(scores.by_ref().take(2));
            outputs.push(logical);
            outputs.push(sampling);
            outputs.extend(scores);
            outputs.extend(valid);
            outputs.push(agreed);
            outputs.extend(proposed);
            outputs.push(refused);
            return Ok(outputs);
        }

        // ---- Non-verification (prefill / decode) ----
        let chosen = step_out.tokens;
        let hidden = step_out.hidden;
        let scores = record.scores.map_or_else(Vec::new, Scores::into_outputs);

        let prompt = match bucket.mode.scores {
            true => self.score_prompt(bucket, |start, count| {
                Ok(self
                    .model
                    .compute_logits(&hidden.narrow(0, start, count)?)?)
            })?,
            false => Vec::new(),
        };

        let table = self
            .column(Column::Commit, (COMMIT_FIELDS, self.layout.rows()))?
            .narrow(1, 0, rows)?;
        let counted = match &valid {
            Some(valid) => valid.clone(),
            None => self.column(Column::Valid, rows)?,
        };
        let [future, predicates, logical, sampling, verified_len] = self.slots.committed()?;
        self.commit_tokens(
            &table,
            &chosen,
            &counted,
            &self.column(Column::Active, rows)?,
            &self.column(Column::Continuation, rows)?,
            &self.column(Column::Points, rows)?,
            &future,
            &predicates,
            &logical,
            &sampling,
            &verified_len,
        )?;

        let call_slots = self.column(Column::CallSlots, rows)?;
        let logical = self.slots.logical().index_select(&call_slots, 0)?;
        let sampling = self.slots.sampling().index_select(&call_slots, 0)?;

        if !paired_nonverify
            && let (Some(table), Some(contexts)) = (self.slots.context(), &contexts)
        {
            let index = self.column(Column::NextContext, (rows, table.dim(1)?))?;
            write_rows(table, &slots, &history_ids(contexts, &ids, &index)?)?;
        }

        let proposed = match (bucket.mode.outputs, step_out.propose) {
            (true, Some((prop_tokens, prop_parents))) => {
                self.propose((&prop_tokens, &prop_parents), rows)?;
                Some(prop_tokens)
            }
            _ => None,
        };

        let mut scores = scores.into_iter();
        let mut outputs = vec![chosen];
        outputs.extend(scores.by_ref().take(2));
        outputs.push(logical);
        outputs.push(sampling);
        outputs.extend(scores);
        outputs.extend(valid);
        outputs.extend(prompt);
        outputs.extend(proposed);
        outputs.push(refused);
        Ok(outputs)
    }

    /// The paired forward [`Runner::prepare_shadow_inputs`] prepares of `bucket`: a verification
    /// over its requests' own blocks, any other step over the scratch page set, which a runner
    /// lent none, or a member of an expert union, never pairs.
    fn paired_forwards(&self, bucket: &Bucket) -> Result<()> {
        let verify = bucket.is_verify();
        if self.union.is_some() || bucket.is_expert_join() || !verify && self.scratch.is_empty() {
            return Ok(());
        }

        // The forward reads the flags the shadow inputs set, and leaves them as a step's.
        self.verification.set(verify);
        self.paired.set(!verify);
        let computed = self.forward(bucket);
        self.verification.set(false);
        self.paired.set(false);
        computed.map(drop)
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

        // An idle step is a serving step's forward: what a capture records.
        self.paired.set(false);
        self.verification.set(false);

        let vocabulary = self.model.vocabulary();
        let (page_size, max_kv_len) = (self.config.page_size, self.config.max_kv_len);

        if bucket.is_verify() {
            let idle =
                columns::idle_verification(bucket, self.config.drafts, page_size, max_kv_len);

            columns::fill_verification(
                &self.layout,
                self.config.slots,
                vocabulary,
                &idle,
                &columns::token_rows(&idle, self.layout.drafts()),
                bucket,
                (&[], None),
                columns,
            )?;
            return self.idle_state(bucket, columns);
        }

        let idle = columns::idle(bucket, page_size, max_kv_len);
        columns::fill(
            &self.layout,
            self.config.slots,
            vocabulary,
            &idle,
            bucket,
            &[],
            None,
            columns,
        )?;
        self.idle_state(bucket, columns)
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }
}

impl Runner for StepRunner {
    fn serves(&self, shape: &BatchShape) -> bool {
        if shape.is_media() && self.content.is_some() {
            return true;
        }
        lock(&self.policy).serves(shape)
    }

    fn functions(&self) -> &[String] {
        &self.config.functions
    }

    fn leave_union(&mut self) -> Option<crate::runner::UnionMember> {
        self.union.take().map(crate::runner::UnionMember::new)
    }

    fn has_retired(&self) -> bool {
        self.readback
            .as_ref()
            .is_some_and(|readback| lock(readback).has_retired())
            || self.slots.has_retired()
            || self.graphs.has_retired()
            || self
                .prepared
                .as_ref()
                .is_some_and(|(_, shape)| shape.slots.has_retired() || shape.graphs.has_retired())
            || self
                .kept
                .as_ref()
                .is_some_and(|(_, shape)| shape.slots.has_retired() || shape.graphs.has_retired())
    }

    fn drain_retired(&mut self) -> usize {
        let mut drained = self
            .readback
            .as_ref()
            .map_or(0, |readback| lock(readback).drain_retired())
            + self.slots.drain_retired()
            + self.graphs.drain_retired();
        if let Some((_, shape)) = self.prepared.as_mut() {
            drained += shape.slots.drain_retired() + shape.graphs.drain_retired();
        }
        if let Some((_, shape)) = self.kept.as_mut() {
            drained += shape.slots.drain_retired() + shape.graphs.drain_retired();
        }
        drained
    }

    /// The runner's forward over `graphs`: the model, the slot state, the cache and the state
    /// buffers, the scratch page set, the feature buffer and the union's regions are the
    /// runner's own, which idle inputs address only at their padding rows and pages. A
    /// speculating runner's kept outputs, which its drafter's forward and its completion read at
    /// fixed addresses, are the runner's own beside its graphs and the instance's own for a
    /// rehearsal.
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
            };
            out.push(Box::new(self.instance(shape)) as Box<dyn Forward>);
        }
        Ok(out)
    }

    /// The forward of a shape of `options` over graphs that hold no device, for the profile run
    /// that measures it before anything of it is allocated: its peak, its input values and its
    /// kernels. Every shape of options the runner serves is measured so (module documentation,
    /// "Shapes"), and so is one of options it serves now. A shape of `model`, the model a
    /// generation of other drafts loads, is measured over it, a load over meta weights.
    ///
    /// # Errors
    ///
    /// As [`StepRunner::shape`].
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
    /// input buffer of `values` bytes a slot ([`Graphs::over`]), and every storage of the shape
    /// that differs from the serving one's allocated on the runner's device. The shape computes
    /// with `model` when the generation loads one, else with the serving model.
    ///
    /// # Errors
    ///
    /// As [`StepRunner::shape`]; [`Error::State`] while another shape is prepared or kept.
    fn reshape(
        &mut self,
        number: u64,
        (options, model): (&GraphOptions, Option<&crate::runner::model::Model>),
        kernels: Arc<ops::Generation>,
        (region, values): (Option<platform::DeviceRange>, u64),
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
            self.graphs.over(kernels, region, inputs, values)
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
        };

        Ok(Box::new(self.instance(shape)))
    }

    fn chosen(&self, outputs: &[Tensor]) -> Option<Tensor> {
        // A step's first output is the token each of its rows chose.
        outputs.first().cloned()
    }

    fn candidates(&self, outputs: &[Tensor]) -> Option<Tensor> {
        if self.config.candidates == 0 {
            return None;
        }
        // Scored output order: [chosen, logprobs, ranks, logical, sampling, top_values, top_ids, ...].
        const TOP_IDS: usize = 6;
        outputs.get(TOP_IDS).cloned()
    }

    fn kept(&self, graphs: Graphs) -> Result<Option<Box<dyn Forward>>> {
        let kept = match (&self.kept, &self.kept_model) {
            (Some((_, kept)), _) => &kept.model,
            (None, Some((_, kept))) => &kept.model,
            (None, None) => return Ok(None),
        };
        if Arc::ptr_eq(kept, &self.model) {
            return Ok(None);
        }
        Ok(Some(self.paired(Arc::clone(kept), graphs)?))
    }

    fn packages(&self) -> Option<Arc<dyn ops::Packages>> {
        Some(self.model.packages())
    }

    fn compared(&self, graphs: Graphs) -> Result<Option<Box<dyn Forward>>> {
        let prepared = match (&self.prepared, &self.next_model) {
            (Some((_, prepared)), _) => &prepared.model,
            (None, Some((_, next))) => &next.model,
            (None, None) => return Ok(None),
        };
        if Arc::ptr_eq(prepared, &self.model) {
            return Ok(None);
        }
        // The prepared model's compared calls take their references from the serving model.
        prepared.replaces(&self.model);
        Ok(Some(self.paired(Arc::clone(prepared), graphs)?))
    }

    /// The capture and rehearsal instances of the serving shape computing with `model`, each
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
        let rehearsal: Box<dyn Forward> = self.remodeled(model, self.graphs.rehearsal()?)?;
        Ok(Some((capture, rehearsal)))
    }

    /// Holds the instance of the serving shape computing with `model` over graphs beside the
    /// runner's ([`StepRunner::next_model`]): the runner's own graphs prepare the generation's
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
    /// holds what served ([`StepRunner::kept_model`]).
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

    fn reference(&self, graphs: Graphs) -> Result<Option<Box<dyn Forward>>> {
        Ok(Some(self.paired(Arc::clone(&self.model), graphs)?))
    }

    fn switch_shape(&mut self, number: u64) -> Result<bool> {
        let Some((prepared, mut shape)) = self.prepared.take() else {
            return Ok(false);
        };
        if prepared != number {
            self.prepared = Some((prepared, shape));
            return Err(Error::Invariant(format!(
                "generation {number} switches, and the runner prepared the shape of generation \
                 {prepared}"
            )));
        }

        shape.graphs.take_over(&self.graphs)?;
        self.exchange(&mut shape);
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
        {
            self.prepared = None;
            return Ok(false);
        }

        match self.kept.take() {
            Some((kept, mut shape)) if kept == number => {
                shape.graphs.take_over(&self.graphs)?;
                self.exchange(&mut shape);
                // The rolled-back shape's graphs are released once the device passed them.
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

    /// Prepares the inputs of a step of `batch` over `tables`.
    ///
    /// # Errors
    ///
    /// As [`Runner::prepare_inputs`]: a call one of whose tokens names a cache entry that is
    /// missing or read-only refuses the batch here, since a preparation reports no call; a
    /// served step fails that call alone ([`Runner::execute`]).
    fn prepare_inputs(&mut self, batch: &Batch, tables: &BlockTables) -> Result<Bucket> {
        // Outside a step, a member of an expert union prepares the smallest capacity class of
        // the bucket: the class a step runs follows from its agreement (`execute`).
        let bucket = self.choose(batch)?;

        let (mapping, refused) = self.slot_mapping(batch, tables)?;
        if let Some((_, reason)) = refused.first() {
            return Err(Error::Invalid(format!("batch {}: {reason}", batch.id.0)));
        }
        let images = self.content_copies(batch, tables)?;

        self.fill(batch, &bucket, tables, &mapping, None)?;
        if !batch.shape.mode.progress {
            self.place_content(batch, &images)?;
        }
        Ok(bucket)
    }

    /// Prepares the inputs of a paired forward of `batch`, a batch the runner served, and
    /// returns the bucket the worker passes to `Graphs::shadow`.
    ///
    /// The scratch page set hands each row the pages of the context it reads, in row order
    /// (`columns::scratch_spans`). The columns are the batch's own, padded as a serving step's,
    /// except that every token writes its row's scratch pages at its cache position, every row
    /// gathers the row of the set's page table that begins at its first page, and the commit
    /// table is inert (`columns`). No slot is started and none of the batch's own page work is
    /// issued: the forward reads the slots' state as it stands and writes none of it.
    ///
    /// A batch whose rows need more pages than the set holds prepares nothing: its graphs are
    /// told it has no paired forward (`Graphs::unpaired`), and each paired forward the worker
    /// then asks of the bucket reports its operator uncompared.
    ///
    /// A verification computes over its requests' own blocks instead
    /// ([`StepRunner::prepare_paired_verification`]). A model that keeps a recurrent state
    /// reads each row's state from its live block, which the forward copies into the row's
    /// block of the set and advances there (`columns::scratch_state`), and keeps no checkpoint.
    ///
    /// A batch whose rows name no request slot is one the engine formed (`synthetic`): its rows
    /// read and write the scratch page set alone, their history and their states being what the
    /// paired forwards before them left in it. A verification of such rows computes over the set
    /// too ([`StepRunner::prepare_scratch_verification`]).
    ///
    /// # Errors
    ///
    /// As [`Runner::prepare_inputs`]; [`Error::Unsupported`] for a member of an expert union,
    /// whose exchange launches wait for the other members', and for a runner that was lent no
    /// scratch page set.
    fn prepare_shadow_inputs(&mut self, batch: &Batch, tables: &BlockTables) -> Result<Bucket> {
        if self.union.is_some() {
            return Err(Error::Unsupported(
                "a paired forward of a member of an expert union would wait on its device for \
                 exchange launches the other members do not make"
                    .into(),
            ));
        }
        let bucket = self.choose(batch)?;
        if bucket.is_verify() {
            return self.prepare_paired_verification(batch, bucket, tables);
        }
        if self.scratch.is_empty() {
            return Err(Error::Unsupported(
                "the runner was lent no scratch page set to compute a paired forward over".into(),
            ));
        }
        if !batch.columns.vision.is_empty() {
            return Err(Error::Unsupported(
                "a paired forward of a prefill with image rows, whose feature buffer holds the \
                 images of the batch served last"
                    .into(),
            ));
        }

        let rows = &batch.columns.rows;
        let spans = columns::scratch_spans(rows, self.config.page_size)?;
        if let Some(reason) = self.outgrows_scratch(batch, &spans) {
            self.paired.set(false);
            self.verification.set(false);
            self.graphs.unpaired(&bucket, reason);
            return Ok(bucket);
        }
        // A model that keeps a recurrent state advances each state row's state in its block of
        // the set's pages after those the contexts take.
        let blocks = self.scratch_blocks(bucket.rows);

        let mapping = columns::scratch_column(
            &rows.cache_positions,
            &rows.query_offsets,
            bucket.tokens as usize,
            &spans,
            self.config.page_size,
        )?;

        // The state columns join the batch's own before the input block is written, so the
        // forward reads the scratch blocks they name and no live block or checkpoint.
        self.fill_inputs(batch, &bucket, tables, &mapping, Some(&spans))?;
        if let Some(class) = self.config.state_class {
            columns::scratch_state(
                &self.layout,
                tables,
                (class, self.config.state_frames as usize),
                &batch.columns,
                (&bucket, &blocks),
                &mut self.inputs,
            )?;
        }
        self.write_inputs(&bucket)?;
        // No row an earlier batch's content marked stays marked.
        self.place_content(batch, &[])?;

        // The rows' cached history reaches their scratch pages ahead of the forward.
        let first: Vec<u32> = spans.iter().map(|span| span.start).collect();
        if let Some(hook) = self.page_work.as_mut() {
            hook(PageWork::BeforeShadow(batch, &first))?;
        }
        self.paired.set(true);
        Ok(bucket)
    }

    /// Launches the step of `batch` without waiting for it, when the batch overlaps
    /// ([`StepRunner::overlaps`]): steps 1 to 7 of the module documentation and the copy of
    /// its outputs to the host are issued, and the runner's lander thread lands the step once the
    /// device has completed it, then calls `resume`. The worker meanwhile takes its next job,
    /// which may be the next step, issued on the stream behind this one; [`Runner::execute`] of
    /// the batch then settles it with the outputs the lander assembled. A batch that does not
    /// overlap starts nothing.
    fn start(
        &mut self,
        batch: &Arc<Batch>,
        tables: &BlockTables,
        copy_waits: &mut Vec<Arc<CopyWait>>,
        resume: Waker,
    ) -> Result<bool> {
        if !self.overlaps(batch) {
            return Ok(false);
        }
        if self.lander.is_none() {
            self.lander = Some(Lander::spawn()?);
        }

        let flight = self.launch(batch, tables, Instant::now())?;
        let readback = Arc::clone(self.readback.as_ref().ok_or(Error::State(
            "the runner's graphs hold no device to read a step from",
        ))?);
        let landed = Arc::new(Landed::default());
        let event = lock(&readback).event(&flight.pending);
        let batch_copy_waits = std::mem::take(copy_waits);
        let landing = Landing {
            flight,
            batch: Arc::clone(batch),
            event,
            copy_waits: batch_copy_waits,
            readback,
            landed: Arc::clone(&landed),
            resume,
        };
        let watched = match &self.lander {
            Some(lander) => lander.watch(landing),
            None => Err(landing),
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
    /// [`Runner::start`] launched for it, whose outputs its lander thread landed. It returns once
    /// the device completed the step and the copies [`Runner::copy`] issued for it, whether the
    /// step was served or failed.
    fn execute(&mut self, batch: &Batch, tables: &BlockTables) -> Result<BatchOutput> {
        let launched = self
            .flights
            .iter()
            .position(|(id, _)| *id == batch.id)
            .and_then(|at| self.flights.remove(at));
        if let Some((_, landed)) = launched {
            // Overlapping batches already awaited both their readback and their own `copy_waits`
            // on the lander thread; do not call `wait_copies()` on the device worker thread, which
            // would block on a later pipelined batch's copies.
            return lock(&landed.0).take().unwrap_or(Err(Error::State(
                "a step's settling turn came before its lander landed it",
            )));
        }

        let served = self.serve(batch, tables);
        let needs_local_wait = self.pending_copy_waits.is_some()
            || self.content.as_ref().is_some_and(ContentState::has_pending);
        let ended = if needs_local_wait {
            self.wait_copies()
        } else {
            Ok(())
        };
        let output = served?;
        ended?;
        Ok(output)
    }

    /// Writes the device block table's `changes` into the pooled page tables and resets the
    /// units the buffer pool allocated, through the page-work hook ([`PageWork::Tables`]).
    ///
    /// # Errors
    ///
    /// What the hook refuses; [`Error::Invalid`] for changes given to a runner that was given
    /// nothing that writes its tables.
    fn write_tables(&mut self, changes: &[Change]) -> Result<()> {
        match self.page_work.as_mut() {
            Some(hook) => hook(PageWork::Tables(changes)),
            None if changes.is_empty() => Ok(()),
            None => Err(Error::Invalid(format!(
                "{} changes of the device block table reach a runner that was given nothing \
                 that writes its page tables",
                changes.len()
            ))),
        }
    }

    fn needs_writable_protection(&mut self, transitions: &[(storage::runtime::Run, bool)]) -> bool {
        if transitions.is_empty() {
            return false;
        }
        let changes = Cell::new(false);
        if let Some(hook) = self.page_work.as_mut()
            && let Err(error) = hook(PageWork::NeedsWritableProtection(transitions, &changes))
        {
            tracing::warn!(%error, "the page-work hook did not report V1 protection change");
        }
        changes.get()
    }

    fn protect_blocks(
        &mut self,
        transitions: &[(storage::runtime::Run, bool)],
        apply_readonly: bool,
    ) -> Result<()> {
        if transitions.is_empty() && !apply_readonly {
            return Ok(());
        }
        match self.page_work.as_mut() {
            Some(hook) => hook(PageWork::Protect(transitions, apply_readonly)),
            None => Ok(()),
        }
    }

    fn flush_readonly_protections(&mut self) -> Result<()> {
        match self.page_work.as_mut() {
            Some(hook) => hook(PageWork::FlushReadOnly),
            None => Ok(()),
        }
    }

    /// The cache's memory, asked through the page-work hook ([`PageWork::Holds`]), and for a
    /// runner lent a feature buffer the rank's media memory, where the encoder outputs lie.
    fn maps(&mut self, region: u8) -> bool {
        let media = self
            .content
            .as_ref()
            .is_some_and(|content| content.holds(region));

        let cached = Cell::new(false);
        if let Some(hook) = self.page_work.as_mut()
            && let Err(error) = hook(PageWork::Holds(region, &cached))
        {
            tracing::warn!(region, %error, "the page-work hook does not state the cache's regions");
        }
        media || cached.get()
    }

    fn copy(&mut self, copies: &[BlockCopy]) -> Result<()> {
        self.pending_copy_waits = None;
        let copies = match self.content.as_mut() {
            Some(content) => content.copy(copies, self.stream.as_ref())?,
            None => copies.to_vec(),
        };
        let copies = copies.as_slice();
        let mut waits = Vec::new();

        match self.page_work.as_mut() {
            Some(hook) => hook(PageWork::Copies(copies, &mut waits))?,
            None => {
                if let Some(copy) = copies.iter().find(|copy| !copy.runs.is_empty()) {
                    return Err(Error::Unsupported(format!(
                        "the copies of request {} reach a runner that was given nothing that \
                         issues them",
                        copy.request.0
                    )));
                }
            }
        }
        if !self.content.as_ref().is_some_and(ContentState::has_pending) {
            self.pending_copy_waits = Some(waits);
        }
        Ok(())
    }

    fn take_copy_waits(&mut self) -> Option<Vec<Arc<CopyWait>>> {
        self.pending_copy_waits.take()
    }

    fn wait_copies(&mut self) -> Result<()> {
        self.pending_copy_waits = None;
        let ended = match self.page_work.as_mut() {
            Some(hook) => hook(PageWork::Ended),
            None => Ok(()),
        };
        let settled = match self.content.as_mut() {
            Some(content) => content.settle(self.stream.as_ref()),
            None => Ok(()),
        };

        ended?;
        settled
    }
}

/// The buckets a runner of `config` states outside an expert union, and the layout of its
/// input tensors.
pub(super) fn stated(
    config: &StepConfig,
    model: &crate::package::PackageModel,
) -> Result<(Buckets, Layout)> {
    let buckets = config.buckets.clone();
    let history = model.token_history().map_or(0, |history| history.width);
    let layout = Layout::of(buckets.iter(), config.drafts, (history, config.state_frames))?;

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

/// Refuses a cache that is not `model`'s layers over `config`'s page size and slots: all appended
/// attention contexts the model declares of its attention layers' keys and values.
pub(super) fn check_cache(
    model: &crate::package::PackageModel,
    config: &StepConfig,
    cache: &[Blocks],
) -> Result<()> {
    let declared: u32 = context::all_pages(&model.contexts())
        .into_iter()
        .map(|(_, (layers, ..))| layers)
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
        let pooled = table.rank() == 2
            && table.dims()[0] == config.slots as usize + 1
            && table.dtype() == DType::U32;
        if !pooled || group.block_size != config.page_size {
            return Err(Error::Invalid(format!(
                "group {index} of the cache lends a page table {:?} over pages of {} tokens, \
                 and the runner gathers u32 rows of {} slots and the padding row over pages of \
                 {}",
                table.dims(),
                group.block_size,
                config.slots,
                config.page_size
            )));
        }
    }
    Ok(())
}

/// Refuses `state`, the views of a recurrent state a runner of `model` is lent, unless they are
/// a view per field of every layer of the model's overwritten contexts, in order, each
/// `[frames, frame_elements]` of the field's element type over at least one state of the field:
/// a forward addresses a block's state by an id no kernel bounds. A model that keeps no state
/// is lent none.
pub(super) fn check_state(
    model: &crate::package::PackageModel,
    state: Option<&StateViews>,
) -> Result<()> {
    let layers = state_layers(&model.contexts());
    let views = match (layers.is_empty(), state) {
        (true, None) => return Ok(()),
        (false, Some(views)) => views,
        (false, None) => {
            return Err(Error::Invalid(
                "the model keeps a recurrent state and the runner was lent none".into(),
            ));
        }
        (true, Some(_)) => {
            return Err(Error::Invalid(
                "the runner was lent a recurrent state its model does not keep".into(),
            ));
        }
    };

    let layered = views.len() == layers.len()
        && views
            .iter()
            .zip(&layers)
            .all(|(layer, fields)| layer.len() == fields.len());
    if !layered {
        return Err(Error::Invalid(format!(
            "the state lends views of {} layers, and {} layers keep a state, each its run's \
             fields",
            views.len(),
            layers.len()
        )));
    }
    for (views, fields) in views.iter().zip(&layers) {
        for (view, field) in views.iter().zip(fields) {
            let elements: usize = field.dims.iter().product();
            let holds = match view.dims() {
                &[frames, stride] => stride > 0 && frames * stride >= elements,
                _ => false,
            };
            if !holds || view.dtype() != field.dtype {
                return Err(Error::Invalid(format!(
                    "the view of state field {} is {} {:?}, and a state of it is {} {:?}",
                    field.name,
                    ops::abi::name(view.dtype()),
                    view.dims(),
                    ops::abi::name(field.dtype),
                    field.dims
                )));
            }
        }
    }
    Ok(())
}
