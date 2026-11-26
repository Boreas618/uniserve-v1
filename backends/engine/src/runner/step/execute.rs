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
    /// staged vision content rows. A progress step overlaps whatever its stride, including on
    /// multimodal models whose content buffer is unused by progress steps. Every other batch is
    /// served by [`Runner::execute`] alone.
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
        // come from the row's slot's tables, and the padding row's name no page.
        let refused = self.refusals(batch, tables)?;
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
            self.prepare_direct_inputs(laid, &base)?
        } else {
            self.fill_inputs(laid, &base, None)?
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
        let outputs = self.graphs.bracket_step(|| match self.eager.get() {
            true => self.graphs.eager(&*self, &bucket),
            false => self.graphs.replay(&bucket),
        })?;
        span::end(Stage::Launch, id);

        let (Some(readback), Some(stream)) = (self.readback.as_ref(), self.stream.as_ref()) else {
            return Err(Error::State(
                "the runner's graphs hold no device to read a step from",
            ));
        };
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

/// What a step's function stated, as its commit reads it ([`StepRunner::commit`]).
struct Stated<'a> {
    /// The bucket's stride (`Bucket::stride`), zero for a packed step.
    stride: usize,
    /// `[logits]` U32: the token the function chose after each logits row's position.
    chosen: &'a Tensor,
    /// `[logits]` U32: which logits rows stand, `None` where the function states every one.
    commit: Option<&'a Tensor>,
    /// `[rows, width − 1]` U32 and I32: the tokens the function proposed for each row's next
    /// step and their parents, `None` where it proposed none.
    proposal: Option<&'a (Tensor, Tensor)>,
    /// `[tokens]`: each token's rotary position, draw position and parent, as `prepare_inputs`
    /// computed them.
    prepared: (&'a Tensor, &'a Tensor, &'a Tensor),
    /// `[fields, rows]` I64: each row's live page of each layer field, for a model that keeps a
    /// recurrent state: what the state after each row's last standing token is copied into.
    state_pages: Option<&'a Tensor>,
}

/// `tensor`, lent to an operator that takes it when it is bound, or as no tensor.
fn lent(tensor: Option<&Tensor>) -> Result<ops::progress::Lent> {
    Ok(ops::progress::Lent(tensor.map(ops::operand).transpose()?))
}

/// The successor of each token of a strided step in its row's tree, `[rows · stride]` U32: the
/// token at the next index of its row where that token's parent is this one, [`nn::NO_SLOT`]
/// elsewhere. `inputs` and `parents` are the step's ids and parents, `[rows, stride]` U32 and
/// I32. A chain's successor is the token after it; a tree's is its first child.
fn successors(inputs: &Tensor, parents: &Tensor) -> Result<Tensor> {
    let (rows, stride) = (inputs.dim(0)?, inputs.dim(1)?);
    let device = inputs.device();
    let shifted = |tensor: &Tensor, past: Tensor| -> Result<Tensor> {
        Ok(Tensor::cat(&[&tensor.narrow(1, 1, stride - 1)?, &past], 1)?)
    };

    let after = shifted(inputs, Tensor::full(nn::NO_SLOT, (rows, 1), device)?)?;
    let after_parents = shifted(parents, Tensor::full(-1_i32, (rows, 1), device)?)?;
    let own = Tensor::arange(0_i32, stride as i32, device)?
        .unsqueeze(0)?
        .broadcast_as((rows, stride))?
        .contiguous()?;
    let none = Tensor::full(nn::NO_SLOT, (rows, stride), device)?;

    Ok(after_parents
        .eq(&own)?
        .where_cond(&after, &none)?
        .flatten_all()?)
}

impl StepRunner {
    /// Commits a step into its slots' progress, on the step's stream behind its forward: the
    /// `commit` operator (`evoserve::progress::Commit`) over the step's rows, then, for a step of
    /// a stride above one, the moves it states: the standing tokens' entries of every appended
    /// context (`compact_entries`, each context's views with the cache slots `prepare_inputs`
    /// stated of its layers) and the state after each row's last standing token into its live
    /// pages (`copy_pages`, from the step's token pages). Returns `[rows]` U32, the positions each
    /// row committed (`u32::MAX` for a row error), which the step reads back.
    ///
    /// # Errors
    ///
    /// [`Error::Invariant`] for a proposal that is not `[rows, width − 1]` for the slots' future
    /// width; what the operators refuse.
    fn commit(
        &self,
        step: &Stated<'_>,
        (rows, tokens): (usize, usize),
        pages: &[Blocks],
    ) -> Result<Tensor> {
        let width = self.slots.future().dim(1)?;
        if let Some((proposed, parents)) = step.proposal {
            let expected = [rows, width.saturating_sub(1)];
            if width < 2 || proposed.dims() != expected || parents.dims() != expected {
                return Err(Error::Invariant(format!(
                    "a proposal of {:?} tokens and {:?} parents for {rows} rows whose slots hold \
                     {width} future tokens",
                    proposed.dims(),
                    parents.dims()
                )));
            }
        }
        let (positions, drawn, parents) = step.prepared;

        let committed = ops::empty(rows, DType::U32)?;
        let state_from = ops::empty(rows, DType::I32)?;
        let cache_from = ops::empty(tokens, DType::I32)?;
        let cache_into = ops::empty(tokens, DType::I32)?;
        let progress = self.column(Column::Progress, (rows, columns::PROGRESS_FIELDS))?;
        let sampled = self.column(Column::Sampled, (rows, columns::SAMPLED_FIELDS))?;
        ops::call::<ops::progress::Commit>(ops::progress::CommitArgs {
            rows: ops::operand(&progress)?,
            sampled: ops::operand(&sampled)?,
            tokens: ops::operand(step.chosen)?,
            commit: lent(step.commit)?,
            proposal: lent(step.proposal.map(|(proposed, _)| proposed))?,
            proposal_parents: lent(step.proposal.map(|(_, parents)| parents))?,
            positions: ops::operand(positions)?,
            drawn: ops::operand(drawn)?,
            parents: ops::operand(parents)?,
            lengths: ops::operand(self.slots.lengths())?,
            future: ops::operand(self.slots.future())?,
            future_parents: ops::operand(self.slots.parents())?,
            logical: ops::operand(self.slots.logical())?,
            sampling: ops::operand(self.slots.sampling())?,
            penalties: ops::operand(self.slots.counts())?,
            committed: ops::operand(&committed)?,
            state_from: ops::operand(&state_from)?,
            cache_from: ops::operand(&cache_from)?,
            cache_into: ops::operand(&cache_into)?,
            vocabulary: u64::from(self.model.vocabulary()),
        })?;

        // A row of one token stands as its prefix or not at all, and a staged row stands whole:
        // only a step of a stride above one moves anything.
        if step.stride > 1 {
            for context in pages {
                let slots = context.slots.as_ref().ok_or_else(|| {
                    Error::Invariant(format!(
                        "the appended context {} of a step states no cache slots",
                        context.layout.name
                    ))
                })?;
                // Each layer's fields, layer by layer, each `[pages, entries, entry]`.
                let mut views = Vec::with_capacity(context.layers() * context.layout.parts.len());
                for layer in 0..context.layers() {
                    for part in &context.layout.parts {
                        let (view, ..) = context.entries(layer, &part.name)?;
                        views.push(ops::operand(&view)?);
                    }
                }
                ops::call::<ops::progress::CompactEntries>(ops::progress::CompactEntriesArgs {
                    views,
                    rows: ops::operand(&progress)?,
                    slots: ops::operand(slots)?,
                    into: ops::operand(&cache_into)?,
                    from: ops::operand(&cache_from)?,
                })?;
            }
            if let (Some(state), Some(live)) = (self.state.as_ref(), step.state_pages) {
                let token_pages = state
                    .tokens
                    .as_ref()
                    .ok_or_else(|| {
                        Error::Invariant("a strided step of a runner of no token pages".into())
                    })?
                    .narrow(1, 0, tokens)?;
                copy_pages(state, (live, &token_pages), &state_from)?;
            }
        }
        Ok(committed)
    }
}

/// Copies, for each row `r` whose `pick[r]` is non-negative, the page of every layer field that
/// column `pick[r]` of `from` names into the page `into[f, r]` names, inside the arena `state`
/// lends (`copy_pages`): `into` `[fields, rows]` and `from` `[fields, sources]` I64 byte offsets,
/// `pick` `[rows]` I32.
pub(super) fn copy_pages(
    state: &State,
    (into, from): (&Tensor, &Tensor),
    pick: &Tensor,
) -> Result<()> {
    let arena = state.arena.typed(DType::U8)?;
    ops::call::<ops::rows::CopyPages>(ops::rows::PagesArgs {
        arena: ops::operand(&arena)?,
        into: ops::operand(&into.contiguous()?)?,
        from: ops::operand(&from.contiguous()?)?,
        pick: ops::operand(pick)?,
        bytes: ops::operand(&state.bytes)?,
    })?;
    Ok(())
}

impl Forward for StepRunner {
    fn into_graphs(self: Box<Self>) -> Option<Graphs> {
        Some(self.graphs)
    }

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
        let paired = self.paired.get();

        // ---- The rows' inputs, from their staged values and their slots' progress ----
        let table_rows = self.column(Column::TableRows, rows)?;
        let mut pages = self.gathered_pages(&table_rows)?;
        let prepared = self.prepare((rows, tokens), &mut pages, paired)?;
        let Prepared {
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
        } = prepared;

        // The state the step's overwritten contexts read and write: a serving step's rows' live
        // pages, with their checkpoints and, at a stride above one, the step's token pages; a
        // paired forward's rows' scratch pages, into which it copies their live pages first, so
        // no page a request holds is written.
        let lent_state = match (self.state.as_ref(), state_pages.as_ref()) {
            (Some(state), Some(live)) => Some(self.state_columns(
                state,
                (live, &checkpoints, &checkpoint_pages),
                (rows, tokens, stride),
                paired,
            )?),
            _ => None,
        };

        // Token-history ids for models that read ids before each token: each row's slot's.
        let contexts = match self.slots.context() {
            Some(table) => Some(table.index_select(&self.column(Column::SlotRows, rows)?, 0)?),
            None => None,
        };

        // Staged content fields for the packed steps of runners lent a content context.
        let content = self.content.as_ref().filter(|_| stride == 0);
        let query_offsets = self.column(Column::QueryOffsets, rows + 1)?;
        let logits_rows = self.column(Column::LogitsRows, logits)?;
        let stateful = lent_state.is_some();
        let batch = TokenBatch {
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
            queries: self.column(Column::Queries, rows)?,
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
            return Ok(Vec::new());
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
        // A paired forward writes nothing a serving request reads: it commits nothing.
        let committed = match paired {
            true => Tensor::zeros(rows, DType::U32, chosen.device())?,
            false => {
                let step = Stated {
                    stride,
                    chosen: &chosen,
                    commit: step_out.commit.as_ref(),
                    proposal: step_out.propose.as_ref(),
                    prepared: (&positions, &drawn, &parents),
                    state_pages: state_pages.as_ref(),
                };
                let committed = self.commit(&step, (rows, tokens), &pages)?;

                // A slot's next row continues from the row's last token ids.
                if let (Some(table), Some(contexts)) = (self.slots.context(), &contexts) {
                    let index = self.column(Column::NextContext, (rows, table.dim(1)?))?;
                    let slots = self.column(Column::Slots, rows)?;
                    write_rows(table, &slots, &history_ids(contexts, &ids, &index)?)?;
                }
                committed
            }
        };

        let mut scores = scores.into_iter();
        let mut outputs = vec![chosen];
        outputs.extend(scores.by_ref());
        outputs.extend(record.valid);
        outputs.extend(prompt);
        outputs.push(committed);
        outputs.push(stands);
        outputs.push(refused);
        Ok(outputs)
    }

    /// The paired forward [`Runner::prepare_shadow_inputs`] prepares of `bucket`: every bucket's
    /// over the scratch page set, which a runner lent none, or a member of an expert union, never
    /// pairs.
    fn paired_forwards(&self, bucket: &Bucket) -> Result<bool> {
        if self.union.is_some() || bucket.is_expert_join() || self.scratch.is_empty() {
            return Ok(false);
        }

        // Every bucket pairs over the scratch page set: the forward reads the flag the shadow
        // inputs set, and leaves it as a step's.
        self.paired.set(true);
        let computed = self.forward(bucket);
        self.paired.set(false);
        computed.map(|_| true)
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

        let idle = columns::idle(bucket, self.config.page_size, self.config.max_kv_len);
        columns::fill(
            (&self.layout, self.config.slots, self.model.vocabulary()),
            &idle,
            bucket,
            None,
            columns,
        )?;
        Ok(())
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
    /// runner's own, which idle inputs address only at their padding rows and pages.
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
            state: prepared.state.clone(),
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
        // Scored output order: [chosen, logprobs, ranks, top_values, top_ids, ...] (`output`).
        const TOP_IDS: usize = 4;
        outputs.get(TOP_IDS).cloned()
    }

    fn kept(&self, free: &mut Vec<Graphs>) -> Result<Option<Box<dyn Forward>>> {
        let kept = match (&self.kept, &self.kept_model) {
            (Some((_, kept)), _) => &kept.model,
            (None, Some((_, kept))) => &kept.model,
            (None, None) => return Ok(None),
        };
        if Arc::ptr_eq(kept, &self.model) {
            return Ok(None);
        }
        Ok(Some(
            self.paired(Arc::clone(kept), self.free_graphs(free)?)?,
        ))
    }

    fn packages(&self) -> Option<Arc<dyn ops::Packages>> {
        Some(self.model.packages())
    }

    fn compared(&self, free: &mut Vec<Graphs>) -> Result<Option<Box<dyn Forward>>> {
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
        Ok(Some(
            self.paired(Arc::clone(prepared), self.free_graphs(free)?)?,
        ))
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

    fn reference(&self, free: &mut Vec<Graphs>) -> Result<Option<Box<dyn Forward>>> {
        Ok(Some(self.paired(
            Arc::clone(&self.model),
            self.free_graphs(free)?,
        )?))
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
            // the device passed what they issued: a paired forward of the preparation's.
            shape.graphs.wait()?;
            drop(shape);
            return Ok(false);
        }

        match self.kept.take() {
            Some((kept, mut shape)) if kept == number => {
                shape.graphs.take_over(&self.graphs)?;
                self.exchange(&mut shape);
                shape.slots.carry(&self.slots)?;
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

        let refused = self.refusals(batch, tables)?;
        if let Some((_, reason)) = refused.first() {
            return Err(Error::Invalid(format!("batch {}: {reason}", batch.id.0)));
        }
        let images = self.content_copies(batch, tables)?;

        self.fill(batch, &bucket, None)?;
        if !batch.shape.mode.progress {
            self.place_content(batch, &images)?;
        }
        Ok(bucket)
    }

    /// The scratch pages each layer of each appended context keeps for a paired forward's rows
    /// (`StepConfig::scratch_pages`); `None` for a runner that was lent no set.
    fn scratch(&self) -> Option<Scratch> {
        (!self.scratch.is_empty() && self.config.scratch_pages > 0).then(|| Scratch {
            pages: self.config.scratch_pages,
            page_size: self.config.page_size,
            ahead: self.ahead(),
        })
    }

    /// Prepares the inputs of a paired forward of `batch`, a batch the runner served, and
    /// returns the bucket the worker passes to `Graphs::shadow`.
    ///
    /// The scratch pages hand each row the pages of the context it reads, in row order
    /// (`columns::scratch_spans`). The columns are the batch's own, padded as a serving step's,
    /// except that every row gathers the row of the scratch tables that begins at its first page,
    /// through which `prepare_inputs` places its tokens (`columns`). No slot is started,
    /// none of the batch's own page work is issued and the forward commits nothing: it reads the
    /// slots' state as it stands and writes none of it. A step that continues its rows from the
    /// device is paired before the step it shadows (`crate::executor`), so it reads the
    /// progress that step reads.
    ///
    /// A batch whose rows need more pages than the set holds prepares the inputs of its leading
    /// calls whose rows' contexts the set holds together (`Scratch::calls`, `Batch::prefix`), in
    /// the bucket that serves the whole batch, whose rows past them are padding. One whose first
    /// call's rows alone outgrow the set prepares nothing: its graphs are told it has no paired
    /// forward (`Graphs::unpaired`), and each paired forward the worker then asks of the bucket
    /// reports its operator uncompared.
    ///
    /// A model that keeps a recurrent state reads each row's state from its live pages, which
    /// the forward copies into the row's scratch state pages and advances there, and keeps no
    /// checkpoint and no state after each token (`StepRunner::state_columns`).
    ///
    /// A batch whose rows name no request slot reads and writes the scratch page set alone, its
    /// history and its states being what the paired forwards before it left in it.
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
        if !batch.columns.vision.is_empty() {
            return Err(Error::Unsupported(
                "a paired forward of a prefill with image rows, whose feature buffer holds the \
                 images of the batch served last"
                    .into(),
            ));
        }

        // The calls whose rows' contexts the set holds together, from the first on: a paired
        // forward computes those calls over the bucket that serves the whole batch, the rows past
        // them being the bucket's padding, so the changed functions are compared at the shapes
        // the served step launches them at.
        let scratch = self.scratch().ok_or_else(|| {
            Error::Unsupported(
                "the runner was lent no scratch page set to compute a paired forward over".into(),
            )
        })?;
        let calls = scratch.calls(batch)?;
        if calls == 0 {
            self.paired.set(false);
            self.graphs.unpaired(&bucket);
            return Ok(bucket);
        }
        let prefix;
        let batch = match calls < batch.columns.calls() {
            true => {
                tracing::debug!(
                    batch = batch.id.0,
                    calls,
                    of = batch.columns.calls(),
                    %bucket,
                    "a paired forward computes the leading calls whose contexts the scratch page \
                     set holds"
                );
                prefix = batch.prefix(calls);
                &prefix
            }
            false => batch,
        };

        let rows = &batch.columns.rows;
        let spans = columns::scratch_spans(rows, scratch.page_size, scratch.ahead)?;
        self.fill_inputs(batch, &bucket, Some(&spans))?;
        self.write_inputs(&bucket)?;
        // No row an earlier batch's content marked stays marked.
        self.place_content(batch, &[])?;

        // The rows' cached history reaches their scratch pages ahead of the forward.
        let first: Vec<u32> = spans.iter().map(|span| span.start).collect();
        if let Some(hook) = self.page_work.as_mut() {
            hook(PageWork::BeforeShadow(batch, &first, tables))?;
        }
        self.paired.set(true);
        Ok(bucket)
    }

    fn detach(&mut self) -> Result<Option<Graphs>> {
        if self.union.is_some() || self.scratch.is_empty() {
            return Ok(None);
        }

        let graphs = self.graphs.detached()?;
        let slots = self.slots.snapshot()?;
        let content = self
            .content
            .as_ref()
            .map(|content| content.apart(&self.model, self.stream.as_ref()))
            .transpose()?;

        let (workspace, state_copy) = match &self.stream {
            Some(stream) => {
                let device = stream.device();
                // The scratch set's groups share one workspace, the cache's.
                let workspace = match self.scratch.first() {
                    Some(blocks) => {
                        let lent = &blocks.workspace;
                        let bytes = lent.elem_count() * lent.dtype().size_in_bytes().unwrap_or(1);
                        let storage = crate::memory::allocation::Storage::linear(device, bytes)?;
                        // SAFETY: the range is the whole allocation, which the detachment keeps
                        // for as long as the tensor over it is in use.
                        unsafe { platform::memset_d8(storage.address(), 0, bytes, stream) }?;
                        // SAFETY: as above; the tensor spans the allocation.
                        let tensor =
                            unsafe { storage.external(0, lent.shape().clone(), lent.dtype()) }?;
                        Some((storage, tensor))
                    }
                    None => None,
                };
                let state_copy = match &self.state {
                    Some(state) => Some(super::StateCopy::new(
                        stream,
                        state
                            .scratch
                            .as_ref()
                            .map_or(self.layout.rows(), |(_, _, absolute)| {
                                absolute.dims().get(1).copied().unwrap_or(0)
                            }),
                        state.aligns.dim(0)?,
                    )?),
                    None => None,
                };
                (workspace, state_copy)
            }
            None => (None, None),
        };

        // The detachment's device memory, part of the rank's standing update room.
        let held = |storage: Option<&Arc<crate::memory::allocation::Storage>>| {
            storage.map_or(0, |storage| storage.bytes())
        };
        tracing::info!(
            snapshot = slots.bytes_held(),
            workspace = held(workspace.as_ref().map(|(storage, _)| storage)),
            content = content.as_ref().map_or(0, ContentState::bytes_held),
            state_copy = state_copy.as_ref().map_or(0, |copy| copy.operands.bytes()),
            "a runner holds the memory of its detached paired forwards"
        );
        self.detachment = Some(super::Detachment {
            slots,
            workspace,
            content,
            state_copy,
        });
        Ok(Some(graphs))
    }

    fn snapshot_shadow(
        &mut self,
        batch: &Batch,
        tables: &BlockTables,
    ) -> Result<crate::runner::Snapshot> {
        if self.union.is_some() {
            return Err(Error::Unsupported(
                "a paired forward of a member of an expert union would wait on its device for \
                 exchange launches the other members do not make"
                    .into(),
            ));
        }
        let bucket = self.choose(batch)?;
        if !batch.columns.vision.is_empty() {
            return Err(Error::Unsupported(
                "a paired forward of a prefill with image rows, whose feature buffer holds the \
                 images of the batch served last"
                    .into(),
            ));
        }
        let scratch = self.scratch().ok_or_else(|| {
            Error::Unsupported(
                "the runner was lent no scratch page set to compute a paired forward over".into(),
            )
        })?;
        if self.detachment.is_none() {
            return Err(Error::State(
                "the runner was not detached: it holds no snapshot for a paired forward",
            ));
        }

        // The calls whose rows' contexts the set holds together, from the first on: a paired
        // forward computes those calls over the bucket that serves the whole batch, the rows past
        // them being the bucket's padding, so the changed functions are compared at the shapes
        // the served step launches them at.
        let calls = scratch.calls(batch)?;
        if calls == 0 {
            let rows = &batch.columns.rows;
            let spans = columns::scratch_spans(rows, scratch.page_size, scratch.ahead)?;
            let needed = rows
                .calls
                .first()
                .and_then(|call| spans.get((call.rows.end as usize).checked_sub(1)?))
                .map_or(0, |span| span.end);
            return Ok(crate::runner::Snapshot::Unpaired {
                bucket,
                reason: format!(
                    "batch {}: its first call's rows' contexts take {needed} scratch pages of {} \
                     tokens and the scratch page set holds {} for contexts",
                    batch.id.0, scratch.page_size, scratch.pages,
                ),
            });
        }
        let prefix;
        let batch = match calls < batch.columns.calls() {
            true => {
                prefix = batch.prefix(calls);
                &prefix
            }
            false => batch,
        };

        let rows = &batch.columns.rows;
        let spans = columns::scratch_spans(rows, scratch.page_size, scratch.ahead)?;

        // The paired forward's input block, on the host: the batch's columns over the scratch
        // set.
        self.fill_inputs(batch, &bucket, Some(&spans))?;

        // On the runner's stream, ahead of the batch's step: the rows' cached history into
        // their scratch pages, ...
        let first: Vec<u32> = spans.iter().map(|span| span.start).collect();
        if let Some(hook) = self.page_work.as_mut() {
            hook(PageWork::BeforeShadow(batch, &first, tables))?;
        }
        // ... each state row's live pages into its scratch state pages, ...
        self.snapshot_state(&bucket)?;
        // ... and each row's slot state into the snapshot, which the forward's rows read.
        if let Some(detachment) = &self.detachment {
            let moved = columns::compact_slots(
                &self.layout,
                &mut self.inputs,
                &bucket,
                (self.config.slots, detachment.slots.count()),
            )?;
            self.slots
                .copy_rows(&detachment.slots, &moved, bucket.logits() as usize)?;
        }
        let taken = self.graphs.mark()?;

        let active = self.layout.active_bytes(&bucket) as usize;
        Ok(crate::runner::Snapshot::Taken {
            inputs: self.inputs[..active.min(self.inputs.len())].to_vec(),
            bucket,
            taken,
        })
    }

    fn detached(&self, graphs: Graphs) -> Result<crate::runner::Detached> {
        let detachment = self.detachment.as_ref().ok_or(Error::State(
            "the runner was not detached: it holds no snapshot for a paired forward",
        ))?;
        let prepared = match (&self.prepared, &self.next_model) {
            (Some((_, prepared)), _) => Some(&prepared.model),
            (None, Some((_, next))) => Some(&next.model),
            (None, None) => None,
        };
        // A generation of another model computes with it, its compared calls taking their
        // references from the serving model; one that keeps the model computes with it.
        let (model, replaced) = match prepared {
            Some(prepared) if !Arc::ptr_eq(prepared, &self.model) => (
                Arc::clone(prepared),
                Some((Arc::clone(prepared), Arc::clone(&self.model))),
            ),
            _ => (Arc::clone(&self.model), None),
        };

        let shape = super::Form {
            model,
            config: self.config.clone(),
            graphs,
            layout: self.layout.clone(),
            slots: detachment.slots.shared(),
            buckets: self.buckets.clone(),
            policy: Arc::clone(&self.policy),
            content: detachment.content.clone(),
            state: self.state.clone(),
        };
        let mut instance = self.instance(shape);
        instance.paired.set(true);
        instance.detached = true;
        if let Some((_, workspace)) = &detachment.workspace {
            for blocks in &mut instance.scratch {
                blocks.workspace = workspace.clone();
            }
        }

        Ok(crate::runner::Detached {
            forward: Box::new(instance),
            replaced,
            judge: self.model.packages(),
        })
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

    /// Copies the pages of `moves` to their new places through the page-work hook
    /// ([`PageWork::Moves`]), on the runner's stream ahead of the next batch.
    fn move_pages(
        &mut self,
        moves: &[(storage::runtime::Page, storage::runtime::Page)],
    ) -> Result<()> {
        match self.page_work.as_mut() {
            Some(hook) => hook(PageWork::Moves(moves)),
            None if moves.is_empty() => Ok(()),
            None => Err(Error::Invalid(format!(
                "{} moves of pages reach a runner that was given nothing that issues them",
                moves.len()
            ))),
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
                if let Some(copy) = copies.iter().find(|copy| !copy.pages.is_empty()) {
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
    let layout = Layout::of(buckets.iter(), history)?;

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
            let stated = state.table.dims().get(1).copied();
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
