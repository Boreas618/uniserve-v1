//! Execution, forward graph construction, and `Runner` trait implementation for `StepRunner`.

use super::*;

impl StepRunner {
    /// Serves one step of `batch` over `tables` and waits for it: everything of
    /// [`Runner::execute`] but waiting for the copies the batch took.
    fn serve(&mut self, batch: &Batch, tables: &BlockTables) -> Result<BatchOutput> {
        if let Some(vision) = &self.vision {
            return vision.serve(
                self,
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
    /// no member of an expert union (whose members agree one step at a time) and was lent no
    /// feature buffer (whose image rows each batch places for its own step). A verification
    /// overlaps as any decode does: the drafter's graph behind it reads what it kept, and its
    /// readback is issued behind the drafter, before any later step. Every other batch is served
    /// by [`Runner::execute`] alone.
    fn overlaps(&self, batch: &Batch) -> bool {
        self.vision.is_none()
            && self.readback.is_some()
            && self.union.is_none()
            && self.features.is_none()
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

        // A runner that speculates computes the drafter's forward behind the batch's own, by its
        // graph or now, as the deployment's runner decided. The drafter's forward reads the
        // columns of the batch's bucket, so its graph is the one of the bucket's rows and tokens
        // whichever drafter's graph the runner named.
        let drafter = match &self.speculation {
            Some(_) => {
                let drafter = if base.is_verify() {
                    Bucket::draft_verify(base.rows, base.tokens)
                } else {
                    Bucket::draft(base.rows, base.tokens)
                };
                let eager = matches!(self.drafting.take(), Some(Decision::Execute));
                if !eager && self.graphs.select(|held| *held == drafter).is_none() {
                    return Err(Error::State(
                        "the drafter's bucket behind the batch's is not captured",
                    ));
                }
                Some((drafter, eager))
            }
            None => None,
        };

        // A refused call writes nothing and fails alone; the others are served.
        let (mapping, refused) = self.slot_mapping(batch, tables)?;
        // When neither an expert union nor an eager drafter needs a second staging pass over
        // `self.inputs`, write columns directly into the pinned `InputBuffer` slot, saving up to
        // 1.52 MiB of host memcpy on wide verification steps.
        let direct = self.union.is_none() && !matches!(drafter, Some((_, true)));
        let masks = if direct {
            self.prepare_direct_inputs(batch, &base, tables, &mapping)?
        } else {
            self.fill_inputs(batch, &base, tables, &mapping, None)?
        };
        let images = self.image_copies(batch, tables)?;

        // The slot state's writes, ahead of the replay that reads them, from a staging turn no
        // copy in flight reads (`Slots::begin`): a step launched while earlier ones replay does
        // not wait for them.
        self.slots.begin()?;
        self.slots
            .start(&batch.columns, &batch.new_slots, base.is_decode())?;
        if !masks.is_empty() {
            self.slots.ban(&masks)?;
        }
        self.place_images(batch, &images)?;

        if let Some(hook) = self.page_work.as_mut() {
            hook(PageWork::BeforeReplay(batch, tables))?;
        }

        // A member of an expert union agrees the step with the other members, which blocks
        // until each has entered it, and runs the capacity class that holds it.
        let bucket = match self.union.as_mut() {
            Some(member) => {
                let tokens = batch.columns.tokens() as u32;
                let capacity = member.enter(tokens, batch)?;

                let bucket = at_capacity(&self.graphs, &base, capacity)?;
                if let Some(stream) = &self.stream {
                    member.write(capacity, stream)?;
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
        // Bracket both the target forward and its trailing speculative drafter under one
        // `[STEP_BEGIN, STEP_END]` marker pair so range markers captured in the drafter graph are
        // attributed to this step and published into `probe_seconds`.
        let (outputs, proposals) = self.graphs.bracket_step(|| {
            let outputs = match self.eager.get() {
                true => self.graphs.eager(&*self, &bucket)?,
                false => self.graphs.replay(&bucket)?,
            };

            // The drafter's columns lie in the block the batch's graph was issued with, and its
            // graph reads what that graph kept: the stream's order is their synchronization.
            // Captured drafter replays reuse the already-copied input block directly without a
            // redundant host memcpy + HtoD transfer.
            let proposals = match &drafter {
                Some((drafter, true)) => {
                    self.write_inputs(drafter)?;
                    self.graphs.eager(&*self, drafter)?
                }
                Some((drafter, false)) => {
                    self.paired.set(false);
                    self.verification.set(false);
                    self.graphs
                        .replay_same_inputs(self.writer(drafter), drafter)?
                }
                None => Vec::new(),
            };
            Ok((outputs, proposals))
        })?;

        span::end(Stage::Launch, id);

        // The outputs, then the drafter's proposals, are copied to the host behind everything
        // of the step, the state keeps included, before anything of a later step is issued:
        // the next replay of the bucket writes the same memory again.
        let (Some(readback), Some(stream)) = (self.readback.as_ref(), self.stream.as_ref()) else {
            return Err(Error::State(
                "the runner's graphs hold no device to read a step from",
            ));
        };
        let read: Vec<Tensor> = outputs
            .into_iter()
            .chain(proposals.iter().cloned())
            .collect();
        // The device-to-host stage lasts until the host holds the outputs (`land`).
        span::begin(Stage::CopyOut, id);
        let pending = lock(readback).issue(&read, stream)?;

        Ok(Flight {
            bucket,
            refused,
            pending,
            proposals: proposals.len(),
            speculates: self.speculation.is_some(),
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
        if let Some(vision) = &self.vision {
            return vision
                .grids
                .iter()
                .map(|(bucket, _)| bucket.clone())
                .collect();
        }
        let policy = lock(&self.policy);
        self.buckets
            .capture_order()
            .filter(|bucket| policy.captures(bucket))
            .cloned()
            .collect()
    }

    fn eager_buckets(&self) -> Vec<Bucket> {
        if self.vision.is_some() {
            return Vec::new();
        }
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
        if let Some(vision) = &self.vision {
            return vision.forward(&self.model, &self.graphs, bucket);
        }
        if !self.buckets.contains(bucket) {
            return Err(Error::Invariant(format!(
                "bucket {bucket} is none the runner states"
            )));
        }

        // A runner that speculates states the verification buckets and the drafter's.
        if bucket.is_verify() {
            return self.forward_verification(bucket);
        }
        if bucket.is_draft() {
            return self.forward_drafter(bucket);
        }

        // A member of an expert union is lent the exchange of the bucket's capacity class. Its
        // join, and every bucket of a member that holds experts alone, is a step with no token
        // of the member's own (vLLM's dummy batch): a decode of one row that holds no token,
        // which writes no page, no slot and no logits, sends no route, and whose routed layers
        // meet the other members' and compute the rows they route here. It returns no output.
        let exchange = match &self.regions {
            Some(regions) => Some(regions.exchange(bucket.capacity)?),
            None => None,
        };
        let joins =
            bucket.is_expert_join() || self.regions.as_ref().is_some_and(Regions::experts_only);
        let joined = Bucket::decode(1, true);
        let bucket = match joins {
            true => &joined,
            false => bucket,
        };
        let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
        let decode = bucket.is_decode();

        // ---- What the rows read through their slots ----

        let slots = self.column(Column::Slots, rows)?;
        let slot_rows = self.column(Column::SlotRows, rows)?;
        // The model's appended context of keys and values, its blocks over the rows' tables.
        let pages = self.gathered_pages(&self.column(Column::TableRows, rows)?)?;

        // ---- The inputs, from each row's progress ----

        // A decode row's input token is the one the step before it committed into its slot, at
        // the slot's length; a prompt row's are the host's (`prepare_inputs`). A decode step
        // reads what the one before it committed without the host waiting for it.
        let prepared = self.prepare((rows, tokens), &pages.tables)?;
        let ids = prepared.ids.clone();

        // ---- The model ----

        // A model that reads token ids reads the two ids before each row, which its slot keeps.
        let contexts = match self.slots.context() {
            Some(table) => Some(table.index_select(&slot_rows, 0)?),
            None => None,
        };

        // A prefill of a runner lent a feature buffer takes its image rows from it.
        let images = self.features.as_ref().filter(|_| !decode);
        let positions = prepared.positions.clone();

        // A batch's state rows are its attention rows.
        let query_offsets = self.column(Column::QueryOffsets, rows + 1)?;
        let seq_lens = prepared.seq_lens.clone();
        let stateful = self.state.is_some();
        let batch = TokenBatch {
            token_ids: contexts.as_ref().map(|_| ids.clone()),
            token_history: contexts.clone(),
            rope_positions: match images {
                Some(features) => Some(features.rope(&positions, tokens)?),
                None => None,
            },
            image_rows: match images {
                Some(features) => Some(features.rows(tokens)?),
                None => None,
            },
            positions,
            slot_mapping: prepared.slots.clone(),
            state_offsets: stateful.then(|| query_offsets.clone()),
            state_lens: stateful.then(|| seq_lens.clone()),
            seq_lens,
            query_offsets,
            logits_rows: self.column(Column::LogitsRows, rows)?,
            decode,
            page_size: self.config.page_size,
            num_tokens: bucket.tokens,
            max_kv_len: self.config.max_kv_len,
            queries: self.column(Column::Queries, rows)?,
            live_tokens: Some(self.column(Column::LiveTokens, 1)?),
            state_blocks: match stateful {
                true => Some(self.column(Column::StateBlocks, rows)?),
                false => None,
            },
            checkpoints: match stateful {
                true => Some(self.column(Column::Checkpoints, rows)?),
                false => None,
            },
            checkpoint_blocks: match stateful {
                true => Some(self.column(Column::CheckpointBlocks, rows)?),
                false => None,
            },
            token_blocks: None,
        };
        batch.check()?;

        // A paired forward advances each row's state in the row's block of the scratch set,
        // which it copies the row's live block into first; any other reads and writes the
        // requests' own blocks.
        let state = match self.paired.get() {
            true => {
                if let (Some(live), Some(scratch)) = (&self.state, &self.scratch_state) {
                    self.copy_paired_state((live, scratch), rows)?;
                }
                self.scratch_state.as_ref()
            }
            false => self.state.as_ref(),
        };

        // ---- The selection of one token per row ----

        let parameters = self.column(Column::Parameters, (rows, PARAMETER_COLUMNS as usize))?;
        let adjustments = self.column(Column::Adjustments, (rows, 2))?;
        let bans = self.slots.bans().narrow(0, 0, rows)?;
        // Each row draws at the position of the token it samples, after its last.
        let draws = match bucket.mode.greedy {
            true => None,
            false => Some(
                prepared
                    .draws
                    .narrow(0, 0, 1)?
                    .reshape(tokens)?
                    .index_select(&self.column(Column::LogitsRows, rows)?, 0)?,
            ),
        };

        // The step chooses each row's token from the logits of its rows alone, whether or not the
        // bucket scores its prompt: a scoring bucket's prompt is scored after the step, from the
        // step's hidden states a few rows at a time ([`StepRunner::score_prompt`]), so its
        // region holds one chunk's logits and never every token's.
        let scored = bucket.mode.scores;

        // The record the model's `sample` operator chooses each row's token under: a bucket whose
        // rows are all greedy takes each row's largest shaped logit; any other draws, serves a
        // greedy row as a draw over its one largest candidate, writes each row's validity (every
        // row valid unless its kernel states otherwise) and reports the chosen tokens' scores.
        let record = Sampling {
            parameters: parameters.clone(),
            slots: slots.clone(),
            counts: self.slots.counts().clone(),
            bias: self.slots.bias().clone(),
            adjustments,
            bans,
            valid: draws
                .as_ref()
                .map(|_| Tensor::ones(rows, DType::I32, parameters.device()))
                .transpose()?,
            scores: draws.as_ref().map(|_| self.scores(rows)).transpose()?,
            draws,
            extras: None,
            drafts: None,
        };

        // A model that computes its step whole chooses its rows' tokens in its own forward,
        // through its `sample` operator over the record (or directly by a distributed greedy
        // argmax when the sampling parameters it is lent have width 0), and places a prefill's
        // image rows itself.
        let sampling_param = match record.draws {
            None => parameters.narrow(1, 0, 0)?,
            Some(_) => parameters.clone(),
        };
        let (hidden, chosen) = self.model.step(
            &batch,
            (&ids, &batch.logits_rows, &sampling_param),
            (&pages, state, exchange.as_ref()),
            Some(&record),
        )?;
        if joins {
            return Ok(Vec::new());
        }
        let valid = record.valid;
        let scores = record.scores.map_or_else(Vec::new, Scores::into_outputs);

        // The model's head projects every prompt token's hidden state, a chunk at a time.
        let prompt = match scored {
            true => self.score_prompt(bucket, |start, count| {
                Ok(self
                    .model
                    .compute_logits(&hidden.narrow(0, start, count)?)?)
            })?,
            false => Vec::new(),
        };

        // ---- The commit, and each call's positions after it ----

        let table = self
            .column(Column::Commit, (COMMIT_FIELDS, self.layout.rows()))?
            .narrow(1, 0, rows)?;
        let counted = match &valid {
            Some(valid) => valid.clone(),
            None => self.column(Column::Valid, rows)?,
        };
        let [future, predicates, logical, sampling, verified] = self.slots.committed()?;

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
            &verified,
        )?;

        let call_slots = self.column(Column::CallSlots, rows)?;
        let logical = self.slots.logical().index_select(&call_slots, 0)?;
        let sampling = self.slots.sampling().index_select(&call_slots, 0)?;

        // ---- What each row's slot continues from: its last ids, and one standing token ----

        // A paired forward writes nothing a serving request reads.
        if !self.paired.get()
            && let (Some(table), Some(contexts)) = (self.slots.context(), &contexts)
        {
            let index = self.column(Column::NextContext, (rows, table.dim(1)?))?;
            write_rows(table, &slots, &history_ids(contexts, &ids, &index)?)?;
        }

        // The order `output` states, each entry with its place among the kept tensors.
        let mut scores = scores.into_iter();
        let mut outputs = vec![(Entry::Chosen, chosen)];

        outputs.extend(
            [Entry::Logprobs, Entry::Ranks]
                .into_iter()
                .zip(scores.by_ref()),
        );
        outputs.extend([(Entry::Logical, logical), (Entry::Sampling, sampling)]);
        outputs.extend([Entry::TopValues, Entry::TopIds].into_iter().zip(scores));
        outputs.extend(valid.map(|valid| (Entry::Valid, valid)));
        outputs.extend(
            [
                Entry::PromptLogprobs,
                Entry::PromptRanks,
                Entry::PromptValues,
                Entry::PromptIds,
            ]
            .into_iter()
            .zip(prompt),
        );

        // The drafter's forward follows this one and takes the allocator's memory again: a
        // runner that speculates keeps the outputs and the hidden rows in its own.
        match &self.speculation {
            Some(speculation) => {
                speculation.kept.keep(Entry::Hidden, &hidden)?;

                outputs
                    .into_iter()
                    .map(|(entry, output)| speculation.kept.keep(entry, &output))
                    .collect()
            }
            None => Ok(outputs.into_iter().map(|(_, output)| output).collect()),
        }
    }

    fn idle_inputs(&self, bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
        if let Some(vision) = &self.vision {
            vision.grid.set(vision.grid_of(bucket)?);
            return Ok(());
        }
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

        let vocabulary = self.model.vocabulary();
        let (page_size, max_kv_len) = (self.config.page_size, self.config.max_kv_len);

        if bucket.is_verify() {
            let idle =
                speculation::idle_verification(bucket, self.config.drafts, page_size, max_kv_len);

            speculation::fill_verification(
                &self.layout,
                self.config.slots,
                vocabulary,
                &idle,
                &speculation::token_rows(&idle, self.layout.drafts()),
                bucket,
                (&[], None),
                columns,
            )?;
            return self.idle_state(bucket, columns);
        }

        if bucket.is_verify_draft() {
            let verify_bucket = Bucket::verify(bucket.rows, self.config.drafts, true);
            let idle = speculation::idle_verification(
                &verify_bucket,
                self.config.drafts,
                page_size,
                max_kv_len,
            );
            speculation::fill_verification(
                &self.layout,
                self.config.slots,
                vocabulary,
                &idle,
                &speculation::token_rows(&idle, self.layout.drafts()),
                &verify_bucket,
                (&[], None),
                columns,
            )?;
            if let Some(speculation) = &self.speculation {
                speculation::fill_drafter(
                    &self.layout,
                    &speculation.pool,
                    vocabulary,
                    &idle,
                    &[],
                    bucket,
                    columns,
                )?;
            }
            return self.idle_state(bucket, columns);
        }

        // The drafter's idle step follows an idle prefill of its rows and tokens: entries that
        // write no page of the draft cache, and rows that propose nothing.
        let target = if bucket.is_draft() {
            Bucket::prefill(bucket.rows, bucket.tokens, StepMode::PREFILL_WRITE)
        } else {
            bucket.clone()
        };
        let idle = columns::idle(&target, page_size, max_kv_len);
        columns::fill(
            &self.layout,
            self.config.slots,
            vocabulary,
            &idle,
            &target,
            &[],
            None,
            columns,
        )?;

        match &self.speculation {
            Some(speculation) if bucket.is_draft() => speculation::fill_drafter(
                &self.layout,
                &speculation.pool,
                vocabulary,
                &idle,
                &[],
                bucket,
                columns,
            )?,
            _ => {}
        }
        self.idle_state(bucket, columns)
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }
}

impl Runner for StepRunner {
    fn serves(&self, shape: &BatchShape) -> bool {
        if self.vision.is_some() {
            // Vision runners use fixed encoder buckets owned by the base rather than a Wasm
            // runner policy, so they never restrict other runners' shapes on the same worker.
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
        let speculation = instance_speculation(self.speculation.as_ref(), &graphs)?;
        let shape = Form {
            model: Arc::clone(&self.model),
            config: self.config.clone(),
            graphs,
            layout: self.layout.clone(),
            slots: self.slots.shared(),
            buckets: self.buckets.clone(),
            policy: Arc::clone(&self.policy),
            speculation,
            features: self.features.clone(),
        };

        Ok(Box::new(self.instance(shape)))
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
        // Vision runners keep their own fixed encoder buckets rather than causal graph options.
        if self.vision.is_some() {
            return Ok(None);
        }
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
        if self.vision.is_some() {
            return Ok(false);
        }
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
        let speculation = instance_speculation(prepared.speculation.as_ref(), &graphs)?;
        let shape = Form {
            model: Arc::clone(&prepared.model),
            config: prepared.config.clone(),
            graphs,
            layout: prepared.layout.clone(),
            slots: prepared.slots.shared(),
            buckets: prepared.buckets.clone(),
            policy: Arc::clone(&prepared.policy),
            speculation,
            features: prepared.features.clone(),
        };

        Ok(Box::new(self.instance(shape)))
    }

    fn chosen(&self, outputs: &[Tensor]) -> Option<Tensor> {
        if self.vision.is_some() {
            return None;
        }
        // A step's first output is the token each of its rows chose (`Entry::Chosen`).
        outputs.first().cloned()
    }

    fn candidates(&self, outputs: &[Tensor]) -> Option<Tensor> {
        if self.vision.is_some() {
            return None;
        }
        // The step's outputs are the kept tensors in their order: the most likely tokens are
        // `Entry::TopIds`'s.
        outputs.get(speculation::Entry::TopIds as usize).cloned()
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
        if self.vision.is_some() {
            return Ok(None);
        }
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
        let images = self.image_copies(batch, tables)?;

        self.fill(batch, &bucket, tables, &mapping, None)?;
        self.place_images(batch, &images)?;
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
        let served = batch.columns.slots.iter().any(|slot| *slot >= 0);
        if bucket.is_verify() && served {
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
        if bucket.is_verify() {
            return self.prepare_scratch_verification(batch, bucket, tables, (&mapping, &spans));
        }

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
        // No row an earlier batch's image marked stays marked.
        self.place_images(batch, &[])?;

        // The rows' cached history reaches their scratch pages ahead of the forward.
        let first: Vec<u32> = spans.iter().map(|span| span.start).collect();
        if let Some(hook) = self.page_work.as_mut() {
            hook(PageWork::BeforeShadow(batch, &first))?;
        }
        self.paired.set(true);
        Ok(bucket)
    }

    /// The synthetic sequences of the generation being prepared (`synthetic`): one for each kind
    /// of step among the buckets it examines, or among every captured bucket when it examines
    /// none of these graphs' (a generation that reshapes the runner, whose paired forwards
    /// compare over the serving shape). None for a runner that computes no paired forward of its
    /// own: a member of an expert union, or one lent no scratch page set.
    fn synthetic(&self) -> Result<Vec<Vec<Batch>>> {
        if self.union.is_some() || self.scratch.is_empty() {
            return Ok(Vec::new());
        }

        let examined = self.graphs.examined();
        let compared = match examined.is_empty() {
            true => self.graphs.buckets(),
            false => examined,
        };
        let runner = synthetic::Runner {
            served: &self.buckets,
            page_size: self.config.page_size,
            max_kv_len: self.config.max_kv_len,
            drafts: self
                .speculation
                .as_ref()
                .map_or(0, |speculation| speculation.drafts),
            slots: self.config.slots,
            vocabulary: self.model.vocabulary(),
        };
        synthetic::sequences(&runner, &compared)
    }

    /// Launches the step of `batch` without waiting for it, when the batch overlaps
    /// ([`StepRunner::overlaps`]): steps 1 to 7 of the module documentation and the copy of
    /// its outputs to the host are issued, and the runner's lander thread lands the step once the
    /// device has completed it, then calls `resume`. The worker meanwhile takes its next job,
    /// which may be the next step, issued on the stream behind this one; [`Runner::execute`] of
    /// the batch then settles it with the outputs the lander assembled. A batch that does not
    /// overlap starts nothing.
    fn start(&mut self, batch: &Arc<Batch>, tables: &BlockTables, resume: Waker) -> Result<bool> {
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
        let landing = Landing {
            flight,
            batch: Arc::clone(batch),
            event,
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
        let served = match launched {
            Some((_, landed)) => lock(&landed.0).take().unwrap_or(Err(Error::State(
                "a step's settling turn came before its lander landed it",
            ))),
            None => self.serve(batch, tables),
        };

        // The copies the batch took end with it, also when it failed.
        let ended = self.wait_copies();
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
        // Vision runners hold no KV page tables; encoder outputs live in media memory.
        if self.vision.is_some() {
            return Ok(());
        }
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

    fn will_change_protection(&mut self, transitions: &[(storage::runtime::Run, bool)]) -> bool {
        if transitions.is_empty() {
            return false;
        }
        let changes = Cell::new(false);
        if let Some(hook) = self.page_work.as_mut()
            && let Err(error) = hook(PageWork::WillChangeProtection(transitions, &changes))
        {
            tracing::warn!(%error, "the page-work hook did not report V1 protection change");
        }
        changes.get()
    }

    fn protect_blocks(&mut self, transitions: &[(storage::runtime::Run, bool)]) -> Result<()> {
        if transitions.is_empty() {
            return Ok(());
        }
        match self.page_work.as_mut() {
            Some(hook) => hook(PageWork::Protect(transitions)),
            None => Ok(()),
        }
    }

    /// The cache's memory, asked through the page-work hook ([`PageWork::Holds`]), and for a
    /// runner lent a feature buffer the rank's media memory, where the encoder outputs lie.
    fn maps(&mut self, region: u8) -> bool {
        let vision = self
            .vision
            .as_ref()
            .is_some_and(|vision| vision.memory.holds(region));
        let media = self
            .features
            .as_ref()
            .is_some_and(|features| features.holds(region));

        let cached = Cell::new(false);
        if let Some(hook) = self.page_work.as_mut()
            && let Err(error) = hook(PageWork::Holds(region, &cached))
        {
            tracing::warn!(region, %error, "the page-work hook does not state the cache's regions");
        }
        vision || media || cached.get()
    }

    /// Issues `copies` through the page-work hook ([`PageWork::Copies`]), and those of encoder
    /// outputs, for a runner lent a feature buffer, through the rank's media memory on its
    /// stream; the batch's end covers them ([`Runner::wait_copies`]).
    ///
    /// # Errors
    ///
    /// What the hook or the media memory refuses; [`Error::Unsupported`] for a copy with runs
    /// given to a runner that was given nothing that issues copies.
    fn copy(&mut self, copies: &[BlockCopy]) -> Result<()> {
        if let Some(vision) = &self.vision {
            let media: Vec<BlockCopy> = copies
                .iter()
                .filter(|copy| {
                    !copy.runs.is_empty()
                        && copy.runs.iter().all(|(from, to)| {
                            vision.memory.holds(from.0) && vision.memory.holds(to.0)
                        })
                })
                .cloned()
                .collect();
            if !media.is_empty() {
                vision.memory.copy(&media, self.stream.as_ref())?;
            }
            return Ok(());
        }
        let copies = match self.features.as_mut() {
            Some(features) => features.copy(copies, self.stream.as_ref())?,
            None => copies.to_vec(),
        };
        let copies = copies.as_slice();

        match self.page_work.as_mut() {
            Some(hook) => hook(PageWork::Copies(copies)),
            None => match copies.iter().find(|copy| !copy.runs.is_empty()) {
                Some(copy) => Err(Error::Unsupported(format!(
                    "the copies of request {} reach a runner that was given nothing that \
                     issues them",
                    copy.request.0
                ))),
                None => Ok(()),
            },
        }
    }

    /// Waits for the copies the cache issued ([`PageWork::Ended`]) and for those of encoder
    /// outputs, on the runner's stream.
    fn wait_copies(&mut self) -> Result<()> {
        let ended = match self.page_work.as_mut() {
            Some(hook) => hook(PageWork::Ended),
            None => Ok(()),
        };
        let settled = match self.features.as_mut() {
            Some(features) => features.settle(self.stream.as_ref()),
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
    let buckets = config.buckets.with_drafts(config.drafts);
    let history = model.token_history().map_or(0, |history| history.width);

    let pages = match (config.drafts, &config.draft_pool) {
        (0, _) => 0,
        (_, Some(pool)) => pool.width(config.max_kv_len),
        (_, None) => {
            return Err(Error::Invalid(
                "a config that states drafts states the draft pool of its cache".into(),
            ));
        }
    };
    let layout = Layout::of(
        buckets.iter(),
        config.drafts,
        (pages, history, config.state_frames),
    )?;

    Ok((buckets, layout))
}

/// What a forward instance over `graphs` holds of `speculation`, a runner's (`Runner::capturer`):
/// the same, and for a rehearsal's graphs kept outputs of its own, so a rehearsal writes nothing
/// a served step reads.
pub(super) fn instance_speculation(
    speculation: Option<&Speculation>,
    graphs: &Graphs,
) -> Result<Option<Speculation>> {
    match speculation {
        Some(speculation) if graphs.rehearses() => Ok(Some(Speculation {
            kept: speculation.kept.alike(graphs.stream())?,
            ..speculation.clone()
        })),
        other => Ok(other.cloned()),
    }
}

/// The smallest captured capacity class of `bucket` that holds a step of `capacity` rows a
/// member.
pub(super) fn at_capacity(graphs: &Graphs, bucket: &Bucket, capacity: u32) -> Result<Bucket> {
    let stated = bucket.at_capacity(0);

    graphs
        .select(|held| held.at_capacity(0) == stated && held.capacity >= capacity)
        .ok_or_else(|| {
            Error::Invariant(format!(
                "no captured graph of bucket {bucket} holds an expert step of {capacity} rows a \
                 member"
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

/// Refuses a cache that is not `model`'s layers over `config`'s page size and slots: the
/// blocks of the appended context the model declares of its attention layers' keys and values.
pub(super) fn check_cache(
    model: &crate::package::PackageModel,
    config: &StepConfig,
    cache: &[Blocks],
) -> Result<()> {
    let declared = context::pages(&model.contexts()).map_or(0, |(layers, ..)| layers);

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

/// Refuses `draft`, a draft cache a runner of `model` verifies over, when it is not the
/// drafter's layers: a model that loaded no drafter reads none.
pub(super) fn check_draft_cache(
    model: &crate::package::PackageModel,
    draft: &Blocks,
) -> Result<()> {
    let layers = model
        .has_drafter()
        .then(|| context::draft_pages(&model.contexts()))
        .flatten()
        .map(|(layers, ..)| layers);
    if Some(draft.layers() as u32) != layers {
        return Err(Error::Invalid(format!(
            "a draft cache of {} layers, and the drafter's {layers:?} layers read it",
            draft.layers()
        )));
    }
    Ok(())
}
