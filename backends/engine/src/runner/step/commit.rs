//! Commit stage: post-forward slot progress commit, pinned D2H readback turns, and
//! [`crate::batch::BatchOutput`] decoding/refusal for [`super::ModelRunner`].

use super::*;

/// What a step's function stated, as its commit reads it ([`ModelRunner::commit`]).
pub(super) struct Stated<'a> {
    /// The bucket's stride (`Bucket::stride`), zero for a packed step.
    pub(super) stride: usize,
    /// `[logits]` U32: the token the function chose after each logits row's position.
    pub(super) chosen: &'a Tensor,
    /// `[logits]` U32: which logits rows stand, `None` where the function states every one.
    pub(super) commit: Option<&'a Tensor>,
    /// `[rows, proposal_cols]` U32 and I32 where `0 <= proposal_cols <= width - 1`: the tokens
    /// the function proposed for each row's next step and their parents, with the
    /// `[rows, proposal_cols, vocabulary]` F32 distributions they were drawn from where it states
    /// them; `None` where it proposed none.
    pub(super) proposal: Option<&'a crate::package::Proposed>,
    /// `[tokens]`: each token's rotary position, draw position and parent, as `prepare_inputs`
    /// computed them.
    pub(super) prepared: (&'a Tensor, &'a Tensor, &'a Tensor),
    /// `[tokens]` U32: each token's id, as `prepare_inputs` computed it: what a slot's token
    /// history takes of the positions its row commits.
    pub(super) ids: &'a Tensor,
}

/// `tensor`, lent to an operator that takes it when it is bound, or as no tensor.
pub(super) fn lent(tensor: Option<&Tensor>) -> Result<ops::progress::Lent> {
    Ok(ops::progress::Lent(tensor.map(ops::operand).transpose()?))
}

/// The successor of each token of a strided step in its row's tree, `[rows · stride]` U32: the
/// token at the next index of its row where that token's parent is this one, [`ops::NO_SLOT`]
/// elsewhere. `inputs` and `parents` are the step's ids and parents, `[rows, stride]` U32 and
/// I32. A chain's successor is the token after it; a tree's is its first child.
pub(super) fn successors(inputs: &Tensor, parents: &Tensor) -> Result<Tensor> {
    let (rows, stride) = (inputs.dim(0)?, inputs.dim(1)?);
    let device = inputs.device();
    let shifted = |tensor: &Tensor, past: Tensor| -> Result<Tensor> {
        Ok(Tensor::cat(&[&tensor.narrow(1, 1, stride - 1)?, &past], 1)?)
    };

    let after = shifted(inputs, Tensor::full(ops::NO_SLOT, (rows, 1), device)?)?;
    let after_parents = shifted(parents, Tensor::full(-1_i32, (rows, 1), device)?)?;
    let own = Tensor::arange(0_i32, stride as i32, device)?
        .unsqueeze(0)?
        .broadcast_as((rows, stride))?
        .contiguous()?;
    let none = Tensor::full(ops::NO_SLOT, (rows, stride), device)?;

    Ok(after_parents
        .eq(&own)?
        .where_cond(&after, &none)?
        .flatten_all()?)
}

/// Validates `proposal` against the slot future capacity `width` (`1 + max_draft_tokens`),
/// returning the variable proposal column count `0..=(width - 1)` to install.
///
/// A `[rows, 0]` proposal is treated as proposing no drafts and is valid for any `width >= 1`.
fn validate_proposal(
    proposal: Option<&crate::package::Proposed>,
    rows: usize,
    width: usize,
    keeps_distributions: bool,
    vocabulary: usize,
) -> Result<usize> {
    let Some(proposed) = proposal else {
        return Ok(0);
    };
    let max_proposal = width.saturating_sub(1);
    let (tokens, parents) = (&proposed.tokens, &proposed.parents);
    let [token_rows, cols] = tokens.dims() else {
        return Err(Error::Invariant(format!(
            "a proposal of {:?} tokens and {:?} parents for {rows} rows whose slots hold \
             {width} future tokens",
            tokens.dims(),
            parents.dims()
        )));
    };
    if *token_rows != rows || *cols > max_proposal || parents.dims() != [rows, *cols] {
        return Err(Error::Invariant(format!(
            "a proposal of {:?} tokens and {:?} parents for {rows} rows whose slots hold \
             {width} future tokens (at most {max_proposal} drafts)",
            tokens.dims(),
            parents.dims()
        )));
    }
    if *cols > 0 && keeps_distributions {
        let Some(drawn) = proposed.distributions.as_ref() else {
            return Err(Error::Invariant(
                "a proposal states no distributions its tokens were drawn from, under a \
                 verification that reads them"
                    .into(),
            ));
        };
        if drawn.dims() != [rows, *cols, vocabulary] {
            return Err(Error::Invariant(format!(
                "a proposal's distributions are {:?}, expected [{rows}, {cols}, {vocabulary}]",
                drawn.dims()
            )));
        }
    }
    Ok(*cols)
}

impl ModelRunner {
    /// Commits a step into its slots' progress, on the step's stream behind its forward: the
    /// `commit` operator (`hlse::progress::Commit`) over the step's rows, which also advances
    /// each slot's token history by the ids its row commits for a model whose layers read them
    /// (`slots`, the context table) and, where the slots keep draft distributions, installs the
    /// distributions each row's proposal was drawn from with it and advances each slot's
    /// recurrent-state ring to the page after its row's last standing token, then, for a step of
    /// a stride above one, the moves it states: the standing tokens' entries of every appended
    /// context (one `compact_entries` over every context's views, each with the cache slots
    /// `prepare_inputs` stated of its layer, and `commit_entries` for each context's fields whose
    /// writer kept the step's drafts in its entries, which writes the standing drafts from them).
    /// Returns `[rows]` U32, the positions each row committed (`u32::MAX` for a row error), which
    /// the step reads back.
    ///
    /// # Errors
    ///
    /// [`Error::Invariant`] for a proposal whose width exceeds `width - 1` or whose shape does
    /// not match `[rows, proposal_cols]`, or that states no distributions where the slots keep
    /// them; what the operators refuse.
    pub(super) fn commit(
        &self,
        step: &Stated<'_>,
        (rows, tokens): (usize, usize),
        pages: &[Blocks],
    ) -> Result<Tensor> {
        let width = self.active.slots.future().dim(1)?;
        // The distributions a proposal's tokens were drawn from go into the slots that keep
        // them, and into none where the slots keep none (a deployment whose verification reads
        // none). Slots that keep them take every non-empty proposal's: the next verification
        // reads them.
        let distributions = self.active.slots.distributions();
        let proposal_cols = validate_proposal(
            step.proposal,
            rows,
            width,
            distributions.is_some(),
            self.active.model.vocabulary() as usize,
        )?;
        let active_proposal = step.proposal.filter(|_| proposal_cols > 0);
        let drawn_from = active_proposal
            .and_then(|proposed| proposed.distributions.as_ref())
            .filter(|_| distributions.is_some());
        let (positions, drawn, parents) = step.prepared;

        let committed = ops::empty(rows, DType::U32)?;
        let cache_from = ops::empty(tokens, DType::I32)?;
        let cache_into = ops::empty(tokens, DType::I32)?;
        let progress = self.column(Column::Progress, (rows, stage::PROGRESS_FIELDS))?;
        let sampled = self.column(Column::Sampled, (rows, stage::SAMPLED_FIELDS))?;
        ops::call::<ops::progress::Commit>(ops::progress::CommitArgs {
            rows: ops::operand(&progress)?,
            sampled: ops::operand(&sampled)?,
            tokens: ops::operand(step.chosen)?,
            commit: lent(step.commit)?,
            proposal: lent(active_proposal.map(|proposed| &proposed.tokens))?,
            proposal_parents: lent(active_proposal.map(|proposed| &proposed.parents))?,
            proposal_distributions: lent(drawn_from)?,
            positions: ops::operand(positions)?,
            drawn: ops::operand(drawn)?,
            parents: ops::operand(parents)?,
            ids: ops::operand(step.ids)?,
            lengths: ops::operand(self.active.slots.lengths())?,
            future: ops::operand(self.active.slots.future())?,
            future_parents: ops::operand(self.active.slots.parents())?,
            distributions: lent(distributions)?,
            logical: ops::operand(self.active.slots.logical())?,
            sampling: ops::operand(self.active.slots.sampling())?,
            penalties: ops::operand(self.active.slots.counts())?,
            history: lent(self.active.slots.context())?,
            committed: ops::operand(&committed)?,
            rotation: ops::operand(self.active.slots.rotation())?,
            cache_from: ops::operand(&cache_from)?,
            cache_into: ops::operand(&cache_into)?,
            vocabulary: u64::from(self.active.model.vocabulary()),
            ring: self.active.state.as_ref().map_or(1, State::ring) as u64,
        })?;

        // A row of one token stands as its prefix or not at all, and a staged row stands whole:
        // only a step of a stride above one moves anything.
        if step.stride > 1 {
            // One move over every moved field of every layer of every appended context: each
            // view with its layer's row of its context's slots, so a step launches the moves
            // once however many contexts the model appends.
            let fields: usize = pages
                .iter()
                .map(|context| context.layers() * context.layout.parts.len())
                .sum();
            let mut views = Vec::with_capacity(fields);
            let mut slots = Vec::with_capacity(fields);
            for context in pages {
                let context_slots = context.slots.as_ref().ok_or_else(|| {
                    Error::Invariant(format!(
                        "the appended context {} of a step states no cache slots",
                        context.layout.name
                    ))
                })?;
                // Each layer's fields, layer by layer, each `[pages, entries, entry]`: the fields
                // whose writer kept the step's drafts (stored in E4M3 with per-page scales) are
                // written from the step's entries by this context's `CommitEntries`, the others
                // moved as stored by the step's one `CompactEntries`. A context whose writer keeps
                // no drafts (`ModelRunner::drafts`) holds no step entries: its E4M3 fields are at
                // unit scale, whose raw moves are exact.
                let parts = &context.layout.parts;
                let (mut kept_views, mut scales, mut entries) =
                    (Vec::new(), Vec::new(), Vec::new());
                let mut written = None;
                for layer in 0..context.layers() {
                    // `[tokens]`: the slots this layer's tokens write, a row of `[layers, tokens]`.
                    let layer_slots = context_slots.get(layer)?;
                    for part in parts {
                        let (view, flags, scale) = context.entries(layer, &part.name)?;
                        let (Some(scale), Some(kept)) =
                            (scale, context.step_entries(layer, &part.name)?)
                        else {
                            views.push(ops::operand(&view)?);
                            slots.push(ops::operand(&layer_slots)?);
                            continue;
                        };
                        let width = part.dims.iter().product::<usize>();
                        kept_views.push(ops::operand(&view)?);
                        scales.push(ops::operand(&scale)?);
                        entries.push(ops::operand(&kept.reshape((tokens, width))?)?);
                        written.get_or_insert(flags);
                    }
                }
                // The kept fields' writes read the context's `[layers, tokens]` slots whole; they
                // touch no view the moves touch, so their order against the moves is free.
                if let Some(written) = written {
                    ops::call::<ops::progress::CommitEntries>(ops::progress::CommitEntriesArgs {
                        views: kept_views,
                        scales,
                        entries,
                        written: ops::operand(&written)?,
                        rows: ops::operand(&progress)?,
                        slots: ops::operand(context_slots)?,
                        committed: ops::operand(&committed)?,
                        from: ops::operand(&cache_from)?,
                    })?;
                }
            }
            if !views.is_empty() {
                ops::call::<ops::progress::CompactEntries>(ops::progress::CompactEntriesArgs {
                    views,
                    slots,
                    rows: ops::operand(&progress)?,
                    into: ops::operand(&cache_into)?,
                    from: ops::operand(&cache_from)?,
                })?;
            }
        }
        Ok(committed)
    }
}

pub(crate) mod readback {
    //! The read of a step's outputs to the host, issued on the runner's stream behind the step.
    //!
    //! A replay's outputs lie in its graph's memory, which the next replay of the bucket writes
    //! again. Each step's outputs are therefore copied to page-locked host memory by one batched copy
    //! on the stream, right behind the step's last work and before anything of a later step is
    //! issued, and an event is recorded behind the copy. The host reads the step's outputs once that
    //! event has completed, whether or not later steps were issued on the stream meanwhile: this is
    //! what lets a step land after the next one was launched ([`Runner::start`](crate::runner::Runner::start)).
    //!
    //! The memory is a set of turns, one per step whose outputs are issued and not yet read. A turn is
    //! taken when a step issues its copy and given back when the host has read it; a step that finds
    //! every turn taken gets a new one. The turns are therefore as many as the most steps of the
    //! runner ever in flight at once, which the scheduler's queue depth bounds, and none is allocated
    //! on the step path once the runner has served its largest outputs.

    use std::sync::{Arc, Mutex};

    use ops::allocator::ALIGNMENT;
    use platform::{
        Completed, CopyBatch, CudaEvent, DeviceId, Event, EventFlags, PinnedBuffer, Stream,
    };
    use service::lock;
    use tensor::{DType, Tensor};

    use crate::error::{Error, Result};

    /// The page-locked turns a runner's steps read their outputs into.
    pub(crate) struct Readback {
        device: DeviceId,
        turns: Vec<Turn>,
        /// Superseded page-locked buffers retained until the next quiescent generation boundary
        /// ([`Self::drain_retired`] followed by `platform::reclaim::flush()`) or runner shutdown so
        /// serving steps never invoke `cuMemFreeHost` on `cuda-reclaim` while another TP rank is
        /// inside an NCCL collective (which would AB-BA deadlock with `cuMemHostAlloc` on the CUDA
        /// driver memory lock).
        retired: Vec<Arc<PinnedBuffer>>,
        /// Recycled timing CUDA events used to measure per-batch `gpu_exec` and `inter_step_gap`
        /// without `cuEventCreate`/`cuEventDestroy` churn on the hot path.
        timing_pool: Vec<CudaEvent>,
        /// Timing event recorded immediately after the previously landed step's forward kernel
        /// completed on the stream, used to measure `inter_step_gap` to the next step's start.
        last_step_end: Option<CudaEvent>,
    }

    /// One turn: its pinned memory, sized for the largest outputs it has held, and whether a step
    /// currently owns it until [`Pending::read_with`] finishes reading and returns it.
    struct Turn {
        memory: Option<Arc<PinnedBuffer>>,
        /// Whether a step's outputs are in flight to this turn or not yet read from it.
        taken: bool,
    }

    /// One output tensor read directly from a completed pinned readback turn without copying into a
    /// CPU [`Tensor`].
    #[derive(Clone, Copy)]
    pub(crate) struct HostSlice<'a> {
        pub(crate) dtype: DType,
        pub(crate) bytes: &'a [u8],
    }

    impl<'a> HostSlice<'a> {
        /// Views this aligned pinned buffer as a slice of `T`, validating `dtype` and byte length.
        pub(crate) fn as_slice<T: bytemuck::Pod>(&self, expected: DType) -> Result<&'a [T]> {
            if self.dtype != expected {
                return Err(Error::Invariant(format!(
                    "expected readback output of {:?}, got {:?}",
                    expected, self.dtype
                )));
            }
            if self.bytes.is_empty() {
                return Ok(&[]);
            }
            bytemuck::try_cast_slice(self.bytes).map_err(|error| {
                Error::Invariant(format!(
                    "readback output bytes ({}) do not match {:?}: {error}",
                    self.bytes.len(),
                    expected
                ))
            })
        }
    }

    /// One step's outputs in flight to the host: the turn index to release when done, its cloned
    /// pinned buffer handle, the pending D2H copy event, and the element type, dimensions, offset
    /// and bytes of each output in the step's order.
    ///
    /// Carrying the pinned buffer handle and pending event directly lets the lander thread await
    /// device completion and decode all host outputs completely lock-free, acquiring the
    /// [`Readback`] mutex only for nanoseconds to return the turn slot when done.
    pub(crate) struct Pending {
        turn: usize,
        memory: Option<Arc<PinnedBuffer>>,
        copies: Event<platform::Pending>,
        outputs: Vec<(DType, Vec<usize>, usize, usize)>,
    }

    impl Pending {
        /// Waits for this step's D2H copy and passes zero-copy borrowed slices over the turn's
        /// 256-byte-aligned page-locked memory to `consume` **without holding `readback`'s mutex**,
        /// releasing the turn slot back to `readback` on every exit path (normal, error, or panic).
        pub(crate) fn read_with<R>(
            self,
            readback: &Mutex<Readback>,
            consume: impl FnOnce(&[HostSlice<'_>]) -> Result<R>,
        ) -> Result<Event<Completed, (std::time::Instant, R)>> {
            struct Release<'a>(&'a Mutex<Readback>, usize);
            impl Drop for Release<'_> {
                fn drop(&mut self) {
                    lock(self.0).release(self.1);
                }
            }
            let _release = Release(readback, self.turn);

            // The copy's leases return once its point was observed — completely lock-free.
            let observed = self.copies.wait()?;
            let landed = std::time::Instant::now();

            let base = self
                .memory
                .as_ref()
                .map_or(std::ptr::null(), |memory| memory.as_ptr());
            let mut slices = Vec::with_capacity(self.outputs.len());
            for (dtype, _, offset, size) in &self.outputs {
                let bytes: &[u8] = if *size == 0 {
                    &[]
                } else {
                    // SAFETY: the range lies inside the turn's page-locked memory (`Readback::issue`),
                    // aligned to `ALIGNMENT`, the point recorded behind the D2H copy was passed
                    // above, and `self.turn` stays marked `taken = true` until `_release` drops.
                    unsafe { std::slice::from_raw_parts(base.add(*offset), *size) }
                };
                slices.push(HostSlice {
                    dtype: *dtype,
                    bytes,
                });
            }
            let result = consume(&slices)?;
            Ok(observed.map(|()| (landed, result)))
        }
    }

    impl Readback {
        /// No turn yet: the first step allocates one.
        pub(crate) fn new(device: DeviceId) -> Self {
            Self {
                device,
                turns: Vec::new(),
                retired: Vec::new(),
                timing_pool: Vec::new(),
                last_step_end: None,
            }
        }

        /// Returns a recycled timing [`CudaEvent`], allocating a new lazy one only when the pool
        /// is empty.
        pub(crate) fn take_timing_event(&mut self) -> CudaEvent {
            self.timing_pool.pop().unwrap_or_else(|| {
                CudaEvent::new(EventFlags {
                    timing: true,
                    ..EventFlags::default()
                })
            })
        }

        /// Computes `(queue_delay_s, gpu_exec_s, inter_step_gap_s)` for a step whose `start` and
        /// `end` events have already completed on the stream (ordered before the landing event),
        /// and recycles the timing events back into the pool.
        pub(crate) fn complete_timing(
            &mut self,
            start: CudaEvent,
            end: CudaEvent,
            launch_done: std::time::Instant,
            landed: std::time::Instant,
        ) -> Option<(f64, f64, Option<f64>)> {
            const MAX_POOL: usize = 16;
            let gpu_exec_s = start
                .elapsed_ms(&end)
                .ok()
                .map(|ms| (f64::from(ms) * 1e-3).max(0.0));
            let inter_step_gap_s = self.last_step_end.replace(end).and_then(|prev_end| {
                let gap = prev_end
                    .elapsed_ms(&start)
                    .ok()
                    .map(|ms| (f64::from(ms) * 1e-3).max(0.0));
                if self.timing_pool.len() < MAX_POOL {
                    self.timing_pool.push(prev_end);
                }
                gap
            });
            if self.timing_pool.len() < MAX_POOL {
                self.timing_pool.push(start);
            }
            let gpu_exec_s = gpu_exec_s?;
            let since_launch_s = landed.saturating_duration_since(launch_done).as_secs_f64();
            let queue_delay_s = (since_launch_s - gpu_exec_s).max(0.0);
            Some((queue_delay_s, gpu_exec_s, inter_step_gap_s))
        }

        /// Drops superseded page-locked turn buffers retained from earlier growths, returning the
        /// number of buffers released.
        ///
        /// Call only inside a quiescent batch boundary (zero NCCL collectives in flight), followed by
        /// `platform::reclaim::flush()`.
        pub(crate) fn drain_retired(&mut self) -> usize {
            let count = self.retired.len();
            self.retired.clear();
            count
        }

        /// Issues the copy of `outputs`, device tensors in contiguous memory, to a free turn on
        /// `stream`, behind everything the stream holds, and records the turn's event behind it.
        ///
        /// # Errors
        ///
        /// [`Error::Invariant`] for an output that is not a contiguous device tensor; the driver's
        /// refusal of the allocation, the copy or the event. A turn is taken only once its copy and
        /// event were issued.
        pub(crate) fn issue(&mut self, outputs: &[Tensor], stream: &Stream) -> Result<Pending> {
            // Where each output lies in the turn.
            let mut layout = Vec::with_capacity(outputs.len());
            let mut sources = Vec::with_capacity(outputs.len());
            let mut bytes = 0;
            for (index, output) in outputs.iter().enumerate() {
                if !output.is_contiguous() {
                    return Err(Error::Invariant(format!(
                        "output {index} of the step is not contiguous, and is read back as stored"
                    )));
                }
                let size = output
                    .dtype()
                    .storage_bytes(output.elem_count())
                    .ok_or_else(|| {
                        Error::Invariant(format!(
                            "output {index} of the step holds more bytes than the address space"
                        ))
                    })?;
                // The output's lease, which the copy holds until the device passed it.
                let source = crate::runner::span(output, size as u64)?;

                layout.push((output.dtype(), output.dims().to_vec(), bytes, size));
                sources.push(source);
                // Each output starts at the allocator's alignment, which covers the widest element
                // type and is a copy's preferred one.
                bytes += size.next_multiple_of(ALIGNMENT as usize);
            }

            let turn = self.free_turn(bytes)?;

            // The destinations are disjoint ranges of the turn, which no copy in flight writes: the
            // turn is free. Each source is an output of the step, read in stream order behind it;
            // the turn is not read before the point recorded behind the copy was passed
            // (`Readback::read_with`).
            let mut copies = CopyBatch::new();
            if let Some(memory) = &self.turns[turn].memory {
                let memory = memory.lease();
                for ((_, _, offset, size), source) in layout.iter().zip(sources) {
                    if *size > 0 {
                        copies.push(memory.slice(*offset as u64, *size as u64)?, source)?;
                    }
                }
            }
            let copies = copies.submit(stream)?.record()?;
            let memory = self.turns[turn].memory.clone();

            self.turns[turn].taken = true;
            Ok(Pending {
                turn,
                memory,
                copies,
                outputs: layout,
            })
        }

        /// Returns `turn` to the free pool once its lander finished reading its pinned memory.
        fn release(&mut self, turn: usize) {
            if let Some(slot) = self.turns.get_mut(turn) {
                slot.taken = false;
            }
        }

        /// A turn no step holds, with at least `bytes` of memory: the first free one, its memory grown
        /// when it is too small, or a new one.
        fn free_turn(&mut self, bytes: usize) -> Result<usize> {
            let turn = match self.turns.iter().position(|turn| !turn.taken) {
                Some(turn) => turn,
                None => {
                    self.turns.push(Turn {
                        memory: None,
                        taken: false,
                    });
                    self.turns.len() - 1
                }
            };

            let held = self.turns[turn]
                .memory
                .as_ref()
                .map_or(0, |memory| memory.len());
            if bytes > held {
                // Retain the old page-locked buffer until the next quiescent generation boundary
                // (`drain_retired` + `platform::reclaim::flush()`): `cuMemFreeHost` synchronizes the
                // device under the CUDA driver lock and AB-BA deadlocks with TP ranks executing NCCL
                // collectives and another rank calling `cuMemHostAlloc`. Geometric power-of-two sizing
                // bounds total retained memory below the final buffer's size between boundaries.
                let grown = Arc::new(PinnedBuffer::new(self.device, bytes.next_power_of_two())?);
                if let Some(old) = self.turns[turn].memory.replace(grown) {
                    self.retired.push(old);
                }
            }
            Ok(turn)
        }
    }
}

pub(crate) mod output {
    //! A causal forward's outputs, and the completion of a step assembled from them.
    //!
    //! ## The outputs of a forward
    //!
    //! `ModelRunner::forward` returns its outputs in one order, of which a bucket's variant and
    //! the runner's config select the entries present. `rows` and `tokens` are the bucket's, and
    //! `logits` its logits rows (`Bucket::logits`: a strided bucket's every token, a packed bucket's
    //! rows).
    //!
    //! | Entry | Type and extent | Present |
    //! | --- | --- | --- |
    //! | the chosen tokens: the token the function chose after each logits row's position | U32 `[logits]` | always |
    //! | their log-probabilities, then their ranks | F32 and I32 `[logits]` | in a bucket that draws |
    //! | each logits row's most likely tokens' log-probabilities, then their ids | F32 and U32 `[logits, candidates]` | in a bucket that draws, when the runner reports candidates |
    //! | whether each logits row's candidates formed a distribution | I32 `[logits]` | in a bucket that draws |
    //! | each token's target's log-probability, then its rank | F32 and I32 `[tokens]` | in a bucket that scores its prompt |
    //! | each token's most likely tokens' log-probabilities, then their ids | F32 and U32 `[tokens, candidates]` | in a bucket that scores its prompt, when the runner reports candidates |
    //! | the positions each row committed, `u32::MAX` for a row error (`hlse::progress::Commit`) | U32 `[rows]` | always |
    //! | whether each logits row's position stands (`hlse::model::Outputs::commit`, every one where the function states none) | U32 `[logits]` | always |
    //! | each row's write refusal (`prepare_inputs`) | U32 `[rows]` | always |
    //!
    //! The join bucket of an expert union returns no output.
    //!
    //! ## The completion
    //!
    //! [`calls_output`] names one [`CallOutput`] per call of the batch, in the batch's order:
    //!
    //! - a staged call's tokens are those of the rows it owns whose logits the batch asked for, in
    //!   row order, each with its scores; a row the batch asked nothing of contributes nothing,
    //!   though the forward chose a token for it;
    //! - a strided call's tokens are the tokens its row's standing logits rows chose, in order, as
    //!   many as the commit states its row committed, each with its scores;
    //! - a call's committed positions are the commit's for its rows;
    //! - a call that scores its prompt reports, for each of its tokens that names a target, the
    //!   target's scores, in token order;
    //! - a call one of whose logits rows could not be sampled (no candidate formed a distribution,
    //!   or the choice is no token of the vocabulary) fails alone, as a numerical fault: the other
    //!   calls of the batch complete;
    //! - a call whose row the commit refused otherwise (its standing positions are no path of its
    //!   tree, or more than its tokens) fails alone, as an invariant violation: its function stated
    //!   a commit the base cannot apply;
    //! - a call whose tokens name a cache entry the batch may not write (`columns::slot_mapping`)
    //!   wrote nothing and fails alone, as an invariant violation ([`refuse`]): the control plane
    //!   scheduled a row outside the entries its owner may write;
    //! - a call one of whose rows the device refused, a token it placed on the device naming an entry
    //!   whose writable bit is clear (`prepare_inputs`), wrote nothing there and fails alone the
    //!   same way ([`deny`]): the device's progress of the slot left the entries its owner may
    //!   write.

    use super::super::stage::Refusal;
    use super::readback::HostSlice;
    use crate::batch::columns::scored;
    use crate::batch::{CallOutput, CallStatus, Columns, ErrorCode};
    use crate::error::{Error, Result};
    use crate::runner::buckets::Bucket;
    use crate::runner::performed;
    use tensor::DType;

    /// The positions a row committed when the commit refused it (`hlse::progress::Commit`).
    const ROW_ERROR: u32 = u32::MAX;

    /// A position the device holds as I32, which is never negative.
    const fn length(value: i32) -> u32 {
        if value < 0 { 0 } else { value as u32 }
    }

    /// Entry `index` of a column of positions; zero for an entry the column does not hold.
    fn position(column: &[i32], index: usize) -> u32 {
        length(column.get(index).copied().unwrap_or(0))
    }

    /// Typed views of one causal forward's outputs (module documentation), zero-copy over the
    /// page-locked memory they were read back into.
    pub(crate) struct Read<'a> {
        tokens: &'a [u32],
        logprobs: &'a [f32],
        ranks: &'a [i32],
        top_values: &'a [f32],
        top_ids: &'a [u32],
        valid: Option<&'a [i32]>,
        prompt: Option<(&'a [f32], &'a [i32])>,
        prompt_values: &'a [f32],
        prompt_ids: &'a [u32],
        committed: &'a [u32],
        stands: &'a [u32],
        /// Each row's write refusal.
        pub(crate) refused: &'a [u32],
    }

    /// The outputs of a forward of `bucket` for a runner that reports `candidates` candidates a
    /// scored row, as [`Read`] views them.
    ///
    /// # Errors
    ///
    /// [`Error::Invariant`] for fewer outputs than the bucket's variant states, or one of another
    /// element type.
    pub(crate) fn read<'a>(
        bucket: &Bucket,
        candidates: u32,
        outputs: &'a [HostSlice<'a>],
    ) -> Result<Read<'a>> {
        let short = || {
            Error::Invariant(format!(
                "the forward of bucket {bucket} returned {} outputs, fewer than its variant states",
                outputs.len()
            ))
        };
        let split = outputs.len().checked_sub(3).ok_or_else(short)?;
        let (stated, tail) = outputs.split_at(split);
        let mut entries = stated.iter();
        let mut next = || entries.next().ok_or_else(short);

        // A bucket that draws scores its chosen tokens and states their validity.
        let drawn = !bucket.mode.is_greedy();
        let tokens = next()?.as_slice::<u32>(DType::U32)?;
        let (logprobs, ranks) = match drawn {
            true => (
                next()?.as_slice::<f32>(DType::F32)?,
                next()?.as_slice::<i32>(DType::I32)?,
            ),
            false => (&[][..], &[][..]),
        };
        let (top_values, top_ids) = match drawn && candidates > 0 {
            true => (
                next()?.as_slice::<f32>(DType::F32)?,
                next()?.as_slice::<u32>(DType::U32)?,
            ),
            false => (&[][..], &[][..]),
        };
        let valid = match drawn {
            true => Some(next()?.as_slice::<i32>(DType::I32)?),
            false => None,
        };

        let prompt = match bucket.mode.is_scores() {
            true => Some((
                next()?.as_slice::<f32>(DType::F32)?,
                next()?.as_slice::<i32>(DType::I32)?,
            )),
            false => None,
        };
        let (prompt_values, prompt_ids) = match prompt.is_some() && candidates > 0 {
            true => (
                next()?.as_slice::<f32>(DType::F32)?,
                next()?.as_slice::<u32>(DType::U32)?,
            ),
            false => (&[][..], &[][..]),
        };

        Ok(Read {
            tokens,
            logprobs,
            ranks,
            top_values,
            top_ids,
            valid,
            prompt,
            prompt_values,
            prompt_ids,
            committed: tail[0].as_slice::<u32>(DType::U32)?,
            stands: tail[1].as_slice::<u32>(DType::U32)?,
            refused: tail[2].as_slice::<u32>(DType::U32)?,
        })
    }

    /// One [`CallOutput`] per call of `columns`, a batch a step of `bucket` served, from the step's
    /// outputs `read` (module documentation, the completion).
    ///
    /// # Errors
    ///
    /// [`Error::Invariant`] for outputs of fewer rows or logits rows than the batch holds.
    pub(crate) fn calls_output(
        columns: &Columns,
        bucket: &Bucket,
        vocabulary: u32,
        candidates: u32,
        read: &Read<'_>,
    ) -> Result<Vec<CallOutput>> {
        let rows = &columns.rows;
        let width = candidates as usize;
        let stride = bucket.stride() as usize;
        let logits = match stride {
            0 => rows.rows(),
            _ => rows.rows() * stride,
        };
        if read.tokens.len() < logits
            || read.stands.len() < logits
            || read.committed.len() < rows.rows()
        {
            return Err(Error::Invariant(format!(
                "the bucket chose {} tokens and committed {} rows, and the batch holds {} rows and \
                 {logits} logits rows",
                read.tokens.len(),
                read.committed.len(),
                rows.rows()
            )));
        }

        // The scores of the token logits row `logit` chose.
        let scores = |token: u32, logit: usize| {
            let (values, ids) = match width {
                0 => (&[][..], &[][..]),
                _ => {
                    let span = logit * width..(logit + 1) * width;
                    (
                        read.top_values.get(span.clone()).unwrap_or_default(),
                        read.top_ids.get(span).unwrap_or_default(),
                    )
                }
            };
            scored(
                token,
                read.logprobs.get(logit).copied().unwrap_or(0.0),
                position(read.ranks, logit),
                values,
                ids,
                vocabulary,
            )
        };
        // Whether logits row `logit` chose a token of the vocabulary from a distribution.
        let sampled = |logit: usize| {
            let drawable = read
                .valid
                .is_none_or(|valid| valid.get(logit).is_some_and(|flag| *flag != 0));
            read.tokens[logit] < vocabulary && drawable
        };
        let failed = |code: ErrorCode| CallOutput {
            status: CallStatus::Error,
            error_code: Some(code),
            ..performed()
        };

        let mut output = Vec::with_capacity(rows.calls.len());
        for call in &rows.calls {
            let owned = call.rows.start as usize..call.rows.end as usize;
            let mut entry = performed();

            // The logits rows of the call's rows: a staged row's own when it samples, a strided
            // row's every token.
            let mut chosen = Vec::new();
            for row in owned.clone() {
                match stride {
                    0 => {
                        if rows.logits_rows.get(row).is_some_and(|held| *held >= 0) {
                            chosen.push((row, row));
                        }
                    }
                    _ => {
                        let count = rows
                            .query_offsets
                            .get(row..row + 2)
                            .map_or(0, |span| usize::try_from(span[1] - span[0]).unwrap_or(0));
                        chosen.extend((0..count.min(stride)).map(|t| (row, row * stride + t)));
                    }
                }
            }
            if chosen.iter().any(|&(_, logit)| !sampled(logit)) {
                output.push(failed(ErrorCode::NumericalFault));
                continue;
            }

            // What the commit made of the call's rows: a row error with every token sampled is a
            // statement of the function's the base could not apply.
            let committed: Vec<u32> = owned.clone().map(|row| read.committed[row]).collect();
            let held = |row: usize| chosen.iter().filter(|(of, _)| *of == row).count();
            let beyond = owned.clone().zip(&committed).any(|(row, &count)| {
                count != ROW_ERROR && stride > 0 && count as usize > held(row)
            });
            if committed.contains(&ROW_ERROR) || beyond {
                tracing::error!(
                    slot = call.slot,
                    ?committed,
                    "the commit refused a row of the call: its standing positions are no path of \
                     its tokens"
                );
                output.push(failed(ErrorCode::InvariantViolation));
                continue;
            }
            entry.committed = committed.iter().sum();

            // A staged row's choice is its committed token; a strided row's committed tokens are its
            // standing logits rows' choices, in order, as many as it committed.
            for row in owned {
                let of_row = chosen
                    .iter()
                    .filter(|(of, _)| *of == row)
                    .map(|(_, logit)| *logit);
                let standing: Vec<usize> = match stride {
                    0 => of_row.collect(),
                    _ => of_row
                        .filter(|&logit| read.stands[logit] != 0)
                        .take(read.committed[row] as usize)
                        .collect(),
                };
                for logit in standing {
                    let token = read.tokens[logit];
                    entry.tokens.push(token);
                    entry.token_logprobs.push(scores(token, logit));
                }
            }
            output.push(entry);
        }

        if let Some((prompt_logprobs, prompt_ranks)) = read.prompt {
            let offset = |row: u32| {
                rows.query_offsets
                    .get(row as usize)
                    .map_or(0, |offset| (*offset).max(0) as usize)
            };

            for (call, entry) in rows.calls.iter().zip(&mut output) {
                if entry.status == CallStatus::Error {
                    continue;
                }
                for token in offset(call.rows.start)..offset(call.rows.end) {
                    let Some(target) = columns
                        .targets
                        .get(token)
                        .and_then(|target| u32::try_from(*target).ok())
                    else {
                        continue;
                    };
                    let Some(logprob) = prompt_logprobs.get(token) else {
                        continue;
                    };

                    let (values, ids) = match width {
                        0 => (&[][..], &[][..]),
                        _ => {
                            let span = token * width..(token + 1) * width;
                            (
                                read.prompt_values.get(span.clone()).unwrap_or_default(),
                                read.prompt_ids.get(span).unwrap_or_default(),
                            )
                        }
                    };
                    entry.prompt_logprobs.push(scored(
                        target,
                        *logprob,
                        position(prompt_ranks, token),
                        values,
                        ids,
                        vocabulary,
                    ));
                }
            }
        }

        Ok(output)
    }

    /// The bit of a `prepare_inputs` row's refusals (`hlse::progress::PrepareArgs::refused`)
    /// for a token the device placed that names an entry it may not write.
    pub(crate) const DENIED: u32 = 1;

    /// The bit of a `prepare_inputs` row's refusals for an entry that names a page past the arena's
    /// held extent (`crate::storage::pool::Extent`).
    pub(crate) const BEYOND: u32 = 2;

    /// What a call one of whose entries names a page past the arena's held extent is failed with.
    pub(crate) const PAST_EXTENT: &str =
        "a page table entry names a page past the arena's held extent";

    /// Fails every call one of whose `prepare_inputs` rows the device refused (`denied[row]`
    /// nonzero), as an invariant violation, as one the host refused ([`refuse`]):
    ///
    /// - [`BEYOND`]: an entry of the row's tables names a page whose bytes reach past the extent of
    ///   the arena the step was staged with, which took no slot or page; the call states
    ///   [`PAST_EXTENT`];
    /// - [`DENIED`]: a token of the row the device placed named an entry it may not write, and wrote
    ///   nothing.
    ///
    /// A step's `prepare_inputs` rows are the batch's rows, which their calls own.
    pub(crate) fn deny(calls: &mut [CallOutput], columns: &Columns, denied: &[u32]) {
        for (index, call) in columns.rows.calls.iter().enumerate() {
            let rows = call.rows.start as usize..call.rows.end as usize;
            let refused = rows
                .into_iter()
                .filter_map(|row| denied.get(row))
                .fold(0, |bits, flag| bits | flag);
            if refused == 0 {
                continue;
            }

            let message = if refused & BEYOND != 0 {
                tracing::error!(call = index, slot = call.slot, "{PAST_EXTENT}");
                Some(PAST_EXTENT.to_owned())
            } else if refused & DENIED != 0 {
                tracing::error!(
                    call = index,
                    slot = call.slot,
                    "the device refused a write of a call outside the entries its owner may write"
                );
                None
            } else {
                // A bit the kernel does not state: the call fails all the same.
                tracing::error!(
                    call = index,
                    slot = call.slot,
                    refused,
                    "the device refused a call's row for a reason the base does not know"
                );
                None
            };
            if let Some(entry) = calls.get_mut(index) {
                *entry = CallOutput {
                    status: CallStatus::Error,
                    error_code: Some(ErrorCode::InvariantViolation),
                    error_message: message,
                    ..performed()
                };
            }
        }
    }

    /// Fails each call of `refused`, by its index among `calls` with the reason it was refused
    /// (`columns::slot_mapping`): its tokens wrote no cache entry, so it reports no token and no
    /// state, as an invariant violation of the control plane, which scheduled a row outside the
    /// entries its owner may write. The reason is logged: a failed call states a message only for a
    /// refused input.
    pub(crate) fn refuse(calls: &mut [CallOutput], refused: &[Refusal]) {
        for (index, reason) in refused {
            tracing::error!(call = index, %reason, "a call writes a cache entry it may not");

            if let Some(entry) = calls.get_mut(*index) {
                *entry = CallOutput {
                    status: CallStatus::Error,
                    error_code: Some(ErrorCode::InvariantViolation),
                    ..performed()
                };
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use std::borrow::Cow;

        use super::*;
        use crate::batch::{Row, Rows};

        /// The columns of calls on slots `1..` whose rows hold `counts` tokens, each sampling.
        fn calls(function: &'static str, counts: &[i32]) -> Columns {
            let mut offsets = vec![0];
            for count in counts {
                offsets.push(offsets.last().unwrap() + count);
            }
            let tokens = *offsets.last().unwrap() as usize;
            Columns {
                rows: Rows {
                    calls: (0..counts.len() as u32)
                        .map(|row| Row {
                            slot: row + 1,
                            function: Cow::Borrowed(function),
                            cache_group: 0,
                            rows: row..row + 1,
                        })
                        .collect(),
                    positions: vec![0; tokens],
                    cache_positions: vec![0; tokens],
                    seq_lens: counts.to_vec(),
                    query_offsets: offsets,
                    logits_rows: (0..counts.len() as i32).collect(),
                },
                slots: (1..=counts.len() as i32).collect(),
                ..Columns::default()
            }
        }

        /// Outputs of a greedy step: its chosen tokens, committed positions and standing flags.
        fn outputs<'a>(tokens: &'a [u32], committed: &'a [u32], stands: &'a [u32]) -> Read<'a> {
            Read {
                tokens,
                logprobs: &[],
                ranks: &[],
                top_values: &[],
                top_ids: &[],
                valid: None,
                prompt: None,
                prompt_values: &[],
                prompt_ids: &[],
                committed,
                stands,
                refused: &[],
            }
        }

        /// A call one of whose `prepare_inputs` rows the device refused fails as an invariant
        /// violation, the calls beside it untouched.
        #[test]
        fn a_call_whose_row_the_device_refused_fails() {
            let mut columns = calls("decode", &[1, 1, 1]);
            columns.rows.calls = vec![
                columns.rows.calls[0].clone(),
                Row {
                    rows: 1..3,
                    ..columns.rows.calls[1].clone()
                },
            ];
            let completed = || vec![performed(), performed()];

            let mut calls = completed();
            deny(&mut calls, &columns, &[0, 0, DENIED]);
            assert_eq!(calls[0].status, CallStatus::Ok);
            assert_eq!(calls[1].status, CallStatus::Error);
            assert_eq!(calls[1].error_code, Some(ErrorCode::InvariantViolation));
            assert_eq!(calls[1].error_message, None);

            // A row whose entry names a page past the arena's extent fails its call by name, whatever
            // else the row was refused.
            for refused in [BEYOND, BEYOND | DENIED] {
                let mut calls = completed();
                deny(&mut calls, &columns, &[refused, 0, 0]);
                assert_eq!(calls[0].status, CallStatus::Error);
                assert_eq!(calls[0].error_code, Some(ErrorCode::InvariantViolation));
                assert_eq!(calls[0].error_message.as_deref(), Some(PAST_EXTENT));
                assert_eq!(calls[1].status, CallStatus::Ok);
            }

            let mut calls = completed();
            deny(&mut calls, &columns, &[0, 0, 0]);
            assert!(calls.iter().all(|call| call.status == CallStatus::Ok));
        }

        /// A strided row's committed tokens are the choices of its standing logits rows, in order,
        /// as many as the commit states it committed: a chain's prefix, a tree's path past a
        /// rejected sibling, the token chosen after the last one included.
        #[test]
        fn a_strided_rows_tokens_are_its_standing_positions_choices() {
            let bucket = Bucket::strided("chain", 2, 4, true);
            let columns = calls("chain", &[4, 3]);
            let tokens = [10, 11, 12, 13, 20, 21, 22, 0];
            // Row 0 stands 0 and 1; row 1 stands 0 and 2, its token 1 a rejected sibling.
            let stands = [1, 1, 0, 0, 1, 0, 1, 0];
            let read = outputs(&tokens, &[2, 2], &stands);

            let calls = calls_output(&columns, &bucket, 32, 0, &read).unwrap();
            assert_eq!(calls[0].tokens, [10, 11]);
            assert_eq!(calls[1].tokens, [20, 22]);
            assert_eq!((calls[0].committed, calls[1].committed), (2, 2));
        }

        /// A row the commit refused, or one that commits more positions than it holds, fails as an
        /// invariant violation, reporting no token; a token past the vocabulary is a numerical
        /// fault. The calls beside it complete.
        #[test]
        fn a_row_the_commit_refused_fails_its_call() {
            let bucket = Bucket::strided("chain", 2, 2, true);
            let columns = calls("chain", &[2, 1]);
            let stands = [1, 1, 1, 0];

            for (committed, tokens, code) in [
                ([ROW_ERROR, 1], [5, 6, 7, 0], ErrorCode::InvariantViolation),
                ([1, 2], [5, 6, 7, 0], ErrorCode::InvariantViolation),
                ([2, 1], [5, 99, 7, 0], ErrorCode::NumericalFault),
            ] {
                let read = outputs(&tokens, &committed, &stands);
                let calls = calls_output(&columns, &bucket, 32, 0, &read).unwrap();
                let (failed, served) = match code {
                    ErrorCode::NumericalFault => (0, 1),
                    _ if committed[0] == ROW_ERROR => (0, 1),
                    _ => (1, 0),
                };
                assert_eq!(calls[failed].status, CallStatus::Error, "{committed:?}");
                assert_eq!(calls[failed].error_code, Some(code));
                assert!(calls[failed].tokens.is_empty());
                assert_eq!(calls[served].status, CallStatus::Ok);
            }
        }

        /// A staged call's token is its row's choice, and it commits its row's tokens.
        #[test]
        fn a_staged_call_reports_its_choice_and_its_tokens_committed() {
            let bucket = Bucket::prefill(2, 8, crate::batch::StepMode::PREFILL_GREEDY);
            let mut columns = calls("prefill", &[3, 2]);
            columns.rows.logits_rows = vec![-1, 1];
            let read = outputs(&[4, 9], &[3, 2], &[1, 1]);

            let calls = calls_output(&columns, &bucket, 32, 0, &read).unwrap();
            assert!(calls[0].tokens.is_empty());
            assert_eq!(calls[1].tokens, [9]);
            assert_eq!((calls[0].committed, calls[1].committed), (3, 2));
        }

        #[test]
        fn validate_proposal_accepts_variable_widths_up_to_slot_capacity() {
            let cpu = tensor::Device::Cpu;
            let make = |rows: usize, cols: usize, dist: bool| crate::package::Proposed {
                tokens: tensor::Tensor::zeros((rows, cols), DType::U32, &cpu).unwrap(),
                parents: tensor::Tensor::zeros((rows, cols), DType::I32, &cpu).unwrap(),
                distributions: dist
                    .then(|| tensor::Tensor::zeros((rows, cols, 32), DType::F32, &cpu).unwrap()),
            };

            // Slot future capacity `width = 4` holds at most `width - 1 = 3` draft proposals.
            assert_eq!(
                super::super::validate_proposal(None, 2, 4, false, 32).unwrap(),
                0
            );
            for cols in 0..=3 {
                let proposed = make(2, cols, false);
                assert_eq!(
                    super::super::validate_proposal(Some(&proposed), 2, 4, false, 32).unwrap(),
                    cols
                );
            }
            // Zero-column proposal is valid even when `width == 1` (no draft capacity) or when
            // verification keeps distributions.
            let empty = make(2, 0, false);
            assert_eq!(
                super::super::validate_proposal(Some(&empty), 2, 1, true, 32).unwrap(),
                0
            );

            // Narrower proposals with distributions validate exact `[rows, cols, vocab]`.
            let narrow_dist = make(2, 1, true);
            assert_eq!(
                super::super::validate_proposal(Some(&narrow_dist), 2, 4, true, 32).unwrap(),
                1
            );
            let missing_dist = make(2, 1, false);
            assert!(super::super::validate_proposal(Some(&missing_dist), 2, 4, true, 32).is_err());

            // Exceeding `width - 1` is rejected.
            let too_wide = make(2, 4, false);
            assert!(super::super::validate_proposal(Some(&too_wide), 2, 4, false, 32).is_err());
        }
    }
}

pub(crate) use output::{calls_output, deny, read, refuse};
pub(crate) use readback::{Pending, Readback};
