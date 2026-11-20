//! What returns to the scheduler (`specs/scheduler-design.md` §3.5, §3.7, §7.2, §7.3): a batch's
//! output (`update`, vLLM's `update_from_output`), the buffer pool's completions (`responded`,
//! including cross-process video replication responses), and external progress messages
//! (`acknowledge`, `consumed`).

#[cfg(test)]
mod tests;

use std::fmt;
use std::ops::Range;
use std::time::Instant;

use crate::batch::{
    Batch, BatchId, BatchOutput, CallOutput, CallStatus, ErrorCode, MediaOutput, Phase,
};
use proto::request::{
    ArtifactEvent, Event, FinishReason, MediaKind, MigrationCause, PositionLogprobs, RejectionKind,
    RequestId, TokenLogprob,
};
use storage::runtime::{self, Cause, Completion, OwnerId};

use super::kv;
use super::lifecycle::migratable;
use super::{Error, Output, Request, RequestStatus, Scheduler, WorkerGroup};

/// Why a request fails once its execution began (SD §7.2 "A call's failure"): the message of its
/// `Error` event is this failure's statement.
#[derive(Debug, Clone, PartialEq)]
enum Failure {
    /// Call `row` of batch `batch`, of `phase`, failed on its rank with `code` and the rank's
    /// `message`, for a reason that leaves the rank serving and the request's inputs valid.
    Call {
        batch: BatchId,
        row: usize,
        phase: Phase,
        code: Option<ErrorCode>,
        message: Option<String>,
    },
    /// Call `row` of batch `batch`, of `phase`, returned an output a call of its phase cannot
    /// return at the request's progress.
    Output {
        batch: BatchId,
        row: usize,
        phase: Phase,
    },
    /// The request's final muxing call, call `row` of batch `batch`, published no artifact.
    Unpublished { batch: BatchId, row: usize },
}

impl fmt::Display for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Call {
                batch,
                row,
                phase,
                code,
                message,
            } => {
                write!(formatter, "call {}.{row} ({phase:?}) failed", batch.0)?;
                if let Some(code) = code {
                    write!(formatter, ": {code}")?;
                }
                if let Some(message) = message {
                    write!(formatter, ": {message}")?;
                }
                Ok(())
            }
            Self::Output { batch, row, phase } => write!(
                formatter,
                "call {}.{row} ({phase:?}) returned an output its call cannot return",
                batch.0
            ),
            Self::Unpublished { batch, row } => write!(
                formatter,
                "the final muxing call {}.{row} published no artifact",
                batch.0
            ),
        }
    }
}

/// A batch's output (SD §3.7).
impl Scheduler {
    /// Applies a batch's output, once, as it arrives (vLLM's `update_from_output`).
    pub(super) fn update(&mut self, batch: Batch, output: Result<BatchOutput, Error>) {
        let _range =
            crate::profiling::ranges::range(c"uniserve.scheduler.update", Some(batch.id.0));
        // Two events a call at most in the common case: a token and the request's end.
        self.outbox = Some(Vec::with_capacity(2 * batch.requests.len()));
        self.apply_calls(batch, output);
        if let Some(events) = self.outbox.take().filter(|events| !events.is_empty()) {
            // An engine that no longer listens has stopped this scheduler's epoch.
            let _ = self.output.send(Output::Events(events));
        }
    }

    /// Applies each call's output of `batch` to its request, in row order ([`Self::update`]).
    fn apply_calls(&mut self, batch: Batch, output: Result<BatchOutput, Error>) {
        let group = self.group_index(batch.group);
        if let Some(group) = group {
            self.groups[group].complete_batch();
        }

        let output = match output {
            Ok(output) if output.calls.len() == batch.requests.len() => output,
            Ok(_) => {
                return self.fail(Error::Executor(format!(
                    "batch {} returned other calls than it was given",
                    batch.id.0
                )));
            }
            Err(error) => {
                let said = match error {
                    Error::Executor(message) => message,
                    other => other.to_string(),
                };
                return self.fail(Error::Executor(format!(
                    "batch {} failed: {said}",
                    batch.id.0
                )));
            }
        };
        self.count_batch(&batch, &output);
        self.measure_step(&batch, &output);
        self.close_run(&batch, &output);

        let mut faulted = Vec::new();
        for (row, (&id, call)) in batch.requests.iter().zip(output.calls).enumerate() {
            let Some(request) = self.requests.get_mut(&id) else {
                continue;
            };

            // The call is counted in index order, and the stage it held is given up once no
            // call of its phase remains in flight. A video call's output is judged on the counts
            // before it.
            let before = request.completed_count(batch.phase);
            let valid = media_valid(request, batch.phase, before, &call, &self.groups);
            let index = call_index(request, &batch, row, &self.groups);
            request.complete(batch.phase, index);
            let in_flight = request.in_flight(batch.phase);
            let status = request.status();
            if let Some(group) = group {
                let finished_denoising = request.finished_denoising(&self.groups[group]);
                self.groups[group].vacate(batch.phase, in_flight, finished_denoising);
            }

            // Cancelled, preempted or finished while the call ran: its output is dropped.
            if status == RequestStatus::Finished {
                self.release(id);
                continue;
            }
            if call.status == CallStatus::Error {
                if call.error_code == Some(ErrorCode::NumericalFault) {
                    faulted.push(id);
                }
                self.call_failed(id, &batch, row, &call);
                if self.stopped {
                    return;
                }
                continue;
            }
            if !valid {
                let output = Failure::Output {
                    batch: batch.id,
                    row,
                    phase: batch.phase,
                };
                self.fail_request(id, &output);
                continue;
            }

            request.touch_progress(Instant::now());

            match batch.phase {
                Phase::Prefill | Phase::Refill => self.update_prefill(id, &batch, row, call),
                Phase::Decode | Phase::Verify => self.update_decode(id, &batch, row, call),
                _ => self.update_media(id, &batch, row, call),
            }
        }

        if !faulted.is_empty() {
            self.emit(Output::NumericalFault(batch.id, faulted));
        }
    }

    /// A prefill or refill chunk's output.
    fn update_prefill(&mut self, id: RequestId, batch: &Batch, row: usize, call: CallOutput) {
        if batch.phase == Phase::Refill {
            self.record_refill(id, batch, row);
            self.commit_filled(id, batch, row);
            return;
        }

        self.record_drafts(id, batch, row, call.tokens.len(), !call.tokens.is_empty());
        if !call.tokens.is_empty()
            && let Some(request) = self.requests.get_mut(&id)
        {
            request.update_draft_proposals(&call.draft_token_ids);
        }
        self.commit_filled(id, batch, row);
        self.give_up_behind(id, batch, row);
        if !self.prompt_scores(id, batch, row, &call) {
            return;
        }

        if call.tokens.is_empty()
            && let Some(&last) = token_span(batch, row)
                .last()
                .and_then(|token| batch.columns.rows.cache_positions.get(token))
            && let Ok(position) = u32::try_from(last)
        {
            self.send(
                id,
                Event::Commit {
                    num_computed_tokens: position.saturating_add(1),
                },
            );
        }

        if !call.tokens.is_empty() {
            let eos = self.eos_on(batch.group);
            self.append_tokens(id, &call.tokens, &call, &eos);
        }
        if self.transfers(id) {
            self.transfer(id);
        }
    }

    /// A decode's or a verification's output.
    fn update_decode(&mut self, id: RequestId, batch: &Batch, row: usize, call: CallOutput) {
        let eos = self.eos_on(batch.group);
        let tokens = match (call.tokens.is_empty(), eos.first()) {
            (true, Some(&end)) => vec![end],
            _ => call.tokens.clone(),
        };

        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        let rejected = tokens_of(batch, row).saturating_sub(len32(tokens.len()));
        request.apply_decode_outcome(rejected, &call.draft_token_ids);
        self.count_speculation(batch, row, &call);
        self.record_drafts(id, batch, row, tokens.len(), true);

        self.append_tokens(id, &tokens, &call, &eos);
        if self.runs(id) {
            self.commit_filled(id, batch, row);
            self.give_up_behind(id, batch, row);
        }
    }

    /// A media call's output.
    fn update_media(&mut self, id: RequestId, batch: &Batch, row: usize, call: CallOutput) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        if !request.is_video() {
            if matches!(batch.phase, Phase::VisionEncode | Phase::LatentEncode) {
                self.commit_encoding(id, batch, row);
                if let Some(request) = self.requests.get_mut(&id) {
                    request.skip_held_encodings();
                }
            }
            return;
        }
        if batch.phase == Phase::TextEncode {
            self.commit_encoding(id, batch, row);
        }

        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let progress = request.progress(batch.phase, &self.groups);
        let last = batch.phase == Phase::Mux
            && request.completed_count(Phase::Mux) == request.needed(Phase::Mux, &self.groups);
        if let Some(event) = progress {
            self.send(id, event);
        }
        if !last {
            return;
        }

        let Some(MediaOutput(medium)) = call.media_output else {
            let unpublished = Failure::Unpublished {
                batch: batch.id,
                row,
            };
            return self.fail_request(id, &unpublished);
        };
        let artifact = ArtifactEvent {
            media_kind: MediaKind::Video,
            content_type: "video/mp4".to_owned(),
            media: medium,
        };
        self.send(id, Event::Artifact(artifact));
        self.finish(id, self.finished(id, FinishReason::Completed, None));
    }

    /// Appends the tokens a call committed, in order, and sends each one the request publishes.
    fn append_tokens(&mut self, id: RequestId, tokens: &[u32], call: &CallOutput, eos: &[u32]) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let scored = request
            .generation()
            .filter(|input| input.sampling.generated_logprobs_requested())
            .map(|input| input.sampling.n_logprobs);

        for (at, &token) in tokens.iter().enumerate() {
            let Some(request) = self.requests.get_mut(&id) else {
                return;
            };
            let (stop, publish) = request.commit_token(token, eos);

            if publish {
                let candidates = scored.and_then(|count| {
                    let mut entries = call.token_logprobs.get(at)?.clone();
                    requested_candidates(&mut entries, count);
                    (!entries.is_empty()).then_some(entries)
                });
                let logprob = candidates
                    .as_ref()
                    .and_then(|entries| entries.first())
                    .map(|entry| entry.logprob);
                self.send(id, Event::TextToken { id: token, logprob });
                if let Some(candidates) = candidates {
                    self.send(
                        id,
                        Event::TokenLogprobs {
                            id: token,
                            candidates,
                        },
                    );
                }
            }

            if let Some((reason, stop_reason)) = stop {
                return self.finish(id, self.finished(id, reason, stop_reason));
            }
        }
    }

    /// Handles a failed call (SD §7.2 "A call's failure").
    fn call_failed(&mut self, id: RequestId, batch: &Batch, row: usize, call: &CallOutput) {
        if let Some(code) = call.error_code.filter(|code| code.fatal()) {
            let message = call.error_message.as_deref().unwrap_or("no message");
            return self.fail(Error::Executor(format!(
                "a worker's control-plane invariant failed in batch {}, call {row}: {code}: \
                 {message}",
                batch.id.0
            )));
        }

        let video = self.requests.get(&id).is_some_and(Request::is_video);
        let failure = Failure::Call {
            batch: batch.id,
            row,
            phase: batch.phase,
            code: call.error_code,
            message: call.error_message.clone(),
        };
        if call.error_code == Some(ErrorCode::InputError) {
            let message = match (&call.error_message, video) {
                (Some(message), _) => message.clone(),
                (None, false) => "the worker refused the request's inputs".to_owned(),
                (None, true) => return self.fail_request(id, &failure),
            };
            let rejection = Event::Rejected {
                kind: RejectionKind::Invalid,
                message,
            };
            return self.finish(id, rejection);
        }
        self.fail_request(id, &failure);
    }

    /// Fails a request for `failure`.
    fn fail_request(&mut self, id: RequestId, failure: &Failure) {
        let message = failure.to_string();
        if self.requests.get(&id).is_some_and(Request::is_video) {
            return self.finish(id, Event::Error { message });
        }
        self.send(id, Event::Error { message });
        self.finish(id, self.finished(id, FinishReason::Error, None));
    }

    /// Sends the prompt scores a prefill chunk returned, to a request that asked for them.
    fn prompt_scores(
        &mut self,
        id: RequestId,
        batch: &Batch,
        row: usize,
        call: &CallOutput,
    ) -> bool {
        let Some(count) = self
            .requests
            .get(&id)
            .and_then(Request::generation)
            .filter(|input| input.sampling.prompt_logprobs_requested())
            .map(|input| input.sampling.n_prompt_logprobs)
        else {
            return true;
        };

        let targets = batch
            .columns
            .targets
            .get(token_span(batch, row))
            .unwrap_or_default();
        let scored = targets.iter().filter(|target| **target >= 0).count();
        if call.prompt_logprobs.len() != scored {
            self.finish(id, self.finished(id, FinishReason::Error, None));
            return false;
        }
        if scored == 0 {
            return true;
        }

        let positions = call
            .prompt_logprobs
            .iter()
            .map(|entries| {
                let mut entries = entries.clone();
                requested_candidates(&mut entries, count);
                PositionLogprobs { entries }
            })
            .collect();
        self.send(id, Event::PromptLogprobs { positions });
        true
    }

    /// Advances a speculating request's draft cache over the entries call `row` of `batch` wrote.
    fn record_drafts(
        &mut self,
        id: RequestId,
        batch: &Batch,
        row: usize,
        committed: usize,
        sampled: bool,
    ) {
        if !self.speculates() {
            return;
        }
        let span = token_span(batch, row);
        let Some(start) = batch
            .columns
            .rows
            .cache_positions
            .get(span.start)
            .and_then(|position| u32::try_from(*position).ok())
        else {
            return;
        };

        let tokens = len32(span.len());
        let written = match batch.phase {
            Phase::Prefill => {
                let images = batch
                    .columns
                    .vision
                    .iter()
                    .any(|block| span.contains(&(block.token as usize)));
                let known = sampled
                    || batch
                        .columns
                        .drafts
                        .get(row)
                        .is_some_and(|draft| draft.lookahead.is_some());
                if images {
                    0
                } else {
                    tokens - u32::from(!known && tokens > 0)
                }
            }
            Phase::Decode | Phase::Verify => len32(committed).max(1),
            _ => 0,
        };
        self.extend_drafts(id, start, start.saturating_add(written));
    }

    /// Advances a request's draft cache over the entries a refill chunk wrote.
    fn record_refill(&mut self, id: RequestId, batch: &Batch, row: usize) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let start = batch
            .columns
            .drafts
            .get(row)
            .and_then(|draft| draft.refill)
            .unwrap_or_else(|| request.num_draft_tokens());
        self.extend_drafts(id, start, start.saturating_add(tokens_of(batch, row)));
    }

    /// The draft cache's entries `[start, end)` are valid when the cache reached `start` and
    /// holds draft blocks up to `end`.
    fn extend_drafts(&mut self, id: RequestId, start: u32, end: u32) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let held = kv::draft_class(request, &self.groups).is_none_or(|(class, tokens)| {
            request
                .block_table(class)
                .is_some_and(|blocks| blocks.end.saturating_mul(tokens) >= end)
        });
        if held && let Some(request) = self.requests.get_mut(&id) {
            request.extend_draft_cache(start, end);
        }
    }

    /// The output tokens of a request the daemon's decoder has passed.
    pub(super) fn acknowledge(&mut self, id: RequestId, tokens: u32) {
        let finished = self
            .requests
            .get_mut(&id)
            .is_some_and(|request| request.acknowledge_tokens(tokens));
        if finished {
            self.release(id);
        }
    }

    /// Events of a request its consumer took: their credit returns, up to the consumer's window.
    pub(super) fn consumed(&mut self, id: RequestId, events: u32) {
        if let Some(request) = self.requests.get_mut(&id) {
            request.return_event_credit(events);
        }
    }
}

/// The buffer pool's completions (SD §3.5 `responded`, §4.1).
impl Scheduler {
    /// Applies one completion, as `next_completion` returned it.
    pub(super) fn responded(
        &mut self,
        _: runtime::RequestId,
        owner: Option<OwnerId>,
        request: runtime::Request,
        completion: Completion,
    ) {
        if let Completion::Refused { cause } = completion
            && !refusal_is_miss(&request, cause)
        {
            return self.fail(Error::Storage(format!(
                "the buffer pool refused {request:?} for its {cause:?}"
            )));
        }

        self.kv.judge_view((&request, &completion));
        if let (runtime::Request::Victims { region, keys }, Completion::Done) =
            (&request, &completion)
        {
            self.kv.victims_responded(*region, keys);
        }

        let holder = owner
            .and_then(|owner| self.owners.get(&owner))
            .and_then(|id| self.requests.get(id));
        let response = (&request, &completion);
        if let Some(store) = self
            .kv
            .write_policy(response, holder, &self.groups, &self.budget)
        {
            self.submit(store);
        }
        match (&request, &completion) {
            (runtime::Request::Resize { region, .. }, Completion::Resized { units, .. }) => {
                return self.resized(*region, *units);
            }
            (runtime::Request::Tail { region, .. }, Completion::Tail { keys }) => {
                return self.demote_tail(*region, keys);
            }
            (runtime::Request::Prefetch { .. }, Completion::Prefetched { .. }) => {
                return self.prefetched(&request, &completion);
            }
            (runtime::Request::Import { tables, .. }, _) if !tables.is_empty() => {
                self.count_import(&completion);
            }
            _ => {}
        }

        let Some(owner) = owner else {
            return;
        };
        let Some(&id) = self.owners.get(&owner) else {
            return;
        };
        self.fill(id, owner, &request, &completion);
        let follow = self.filled(id, &request, &completion);
        if let (runtime::Request::Pin { .. }, Some(row)) = (&request, self.requests.get_mut(&id)) {
            row.skip_held_encodings();
        }

        // A crossing's response is the reading calls' to wait for, whatever the request is doing.
        if let runtime::Request::Replicate { .. } = request {
            return self.crossing_responded(id, &request, &completion);
        }

        let Some(row) = self.requests.get(&id) else {
            return;
        };
        match row.status() {
            RequestStatus::WaitingForRemoteKvs if row.is_queued() => {
                self.admission_responded(id, owner, &request, &completion, follow);
            }
            RequestStatus::WaitingForRemoteKvs => {
                if let runtime::Request::Lend { .. } = request {
                    self.lend_responded(id, owner);
                }
            }
            _ => {
                for ask in follow {
                    self.submit(ask);
                }
                self.running_responded(id, &request, &completion);
            }
        }
    }

    /// Applies the response to a crossing of request `id` (SD §3.5, §3.6, BP §9 R8).
    pub(super) fn crossing_responded(
        &mut self,
        id: RequestId,
        request: &runtime::Request,
        completion: &Completion,
    ) {
        let runtime::Request::Replicate {
            owner,
            class,
            at,
            group,
            ..
        } = *request
        else {
            return;
        };
        let replicated = matches!(completion, Completion::Replicated { .. });
        if let Some(row) = self.requests.get_mut(&id) {
            row.mark_crossing_responded(at, group, replicated);
        }

        match completion {
            Completion::Replicated { .. } => {}
            Completion::Full { region } => {
                let index = self
                    .kv
                    .region_index(*region)
                    .and_then(|index| u8::try_from(index).ok());
                if let (true, Some(index)) = (self.is_running(id), index) {
                    self.preempt(id, index);
                }
            }
            Completion::Failed => self.finish(id, migratable(MigrationCause::Transfer)),
            Completion::Refused { cause: Cause::Key } => self.encode_again(id, owner, class, at),
            _ => {}
        }
    }

    /// Gives up request `id`'s cached conditioning and allocates a private block to re-encode it
    /// (BP §9, R8).
    fn encode_again(&mut self, id: RequestId, owner: OwnerId, class: u8, at: u32) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let kind = request
            .declared(&self.groups)
            .get(at as usize)
            .map(|&(_, kind)| kind);
        let from = kind.and_then(|kind| self.writer_region(request, at, kind));
        let number = from.and_then(|from| self.kv.region_number(usize::from(from)));
        let results = self
            .kv
            .declared_results(request, &self.groups)
            .unwrap_or_default();
        let (Some(number), Some(&(_, _, units)), Some((key, _))) =
            (number, results.get(at as usize), request.encoding_entry(0))
        else {
            return;
        };

        if let Some(row) = self.requests.get_mut(&id) {
            row.reset_conditioning_crossing(at, number);
        }
        self.unpin(id, &[key]);
        self.submit(runtime::Request::Release {
            owner,
            class,
            at,
            count: 1,
            after: Vec::new(),
        });
        self.submit(runtime::Request::Allocate {
            owner,
            class,
            at,
            count: 1,
            units,
        });
    }

    /// What a response states of the request beyond its tables: attached slot, restored trajectory
    /// step, or unpinned duplicate keys.
    fn fill(
        &mut self,
        id: RequestId,
        owner: OwnerId,
        request: &runtime::Request,
        completion: &Completion,
    ) {
        let Some(row) = self.requests.get_mut(&id) else {
            return;
        };
        match (request, completion) {
            (runtime::Request::Attach { .. }, Completion::Attached { slot }) => {
                row.set_owner_slot(owner, *slot);
            }
            (runtime::Request::Commit { key, .. }, Completion::Duplicate) => {
                row.mark_unpinned(&[*key]);
            }
            (runtime::Request::Load { keys, .. }, Completion::Duplicate) => {
                row.mark_unpinned(keys);
            }
            // The slot holds the stored trajectory: denoising continues at its step.
            (runtime::Request::Restore { .. }, Completion::Restored) => {
                row.restore_denoised_steps();
            }
            _ => {}
        }
    }

    /// A response to a request of an admission (SD §3.5).
    fn admission_responded(
        &mut self,
        id: RequestId,
        owner: OwnerId,
        request: &runtime::Request,
        completion: &Completion,
        follow: Vec<runtime::Request>,
    ) {
        // Draft blocks are outside admission and take only the units the regions have free.
        if let (runtime::Request::Allocate { class, .. }, Completion::Full { .. }) =
            (request, completion)
        {
            let drafts = self
                .requests
                .get(&id)
                .and_then(|row| kv::draft_class(row, &self.groups))
                .is_some_and(|(draft, _)| draft == usize::from(*class));
            if drafts {
                if let Some(row) = self.requests.get_mut(&id) {
                    row.rewind_asked_to_end(usize::from(*class));
                }
                return self.response_arrived(id);
            }
        }
        if let Completion::Full { region } = completion {
            // An owner whose `Attach` found no room was never created, and takes no `Detach`.
            if let runtime::Request::Attach { .. } = request {
                if let Some(row) = self.requests.get_mut(&id) {
                    row.detach_owner(owner);
                }
                self.owners.remove(&owner);
                self.drop_unmapped(owner);
            }
            if let runtime::Request::Allocate { .. } = request {
                self.make_room(id, *region);
            }
            return self.requeue(id);
        }

        for ask in follow {
            self.ask(id, ask);
        }
        if !matches!(completion, Completion::Copy { .. }) {
            self.response_arrived(id);
        }
    }

    /// A response to a running or finished request.
    fn running_responded(
        &mut self,
        id: RequestId,
        request: &runtime::Request,
        completion: &Completion,
    ) {
        use runtime::Request as R;

        match (request, completion) {
            (R::Allocate { class, .. }, Completion::Full { region }) => {
                let running = self.runs(id);
                if let Some(row) = self.requests.get_mut(&id) {
                    row.rewind_asked_to_end(usize::from(*class));
                }
                let index = self
                    .kv
                    .region_index(*region)
                    .and_then(|index| u8::try_from(index).ok());
                if let (true, Some(index)) = (running, index) {
                    self.preempt(id, index);
                }
            }
            (R::Allocate { .. }, Completion::Allocated { .. }) => {}
            (R::Save { .. }, Completion::Saved) => self.saved(id, true),
            (R::Save { .. }, Completion::Done | Completion::Full { .. }) => self.saved(id, false),
            _ => {}
        }
    }

    /// A `Prefetch` ended (SD §3.5).
    fn prefetched(&mut self, request: &runtime::Request, completion: &Completion) {
        let Some(asked) = self
            .prefetches
            .iter()
            .position(|(_, prefetch)| prefetch == request)
        else {
            return;
        };
        let (id, _) = self.prefetches.remove(asked);
        let waits = self.requests.get(&id).is_some_and(|row| {
            row.status() == RequestStatus::WaitingForRemoteKvs && row.pending() > 0
        });
        if !waits {
            return;
        }

        for ask in self.filled(id, request, completion) {
            self.ask(id, ask);
        }
        self.response_arrived(id);
    }

    /// A region's units after a `Resize` (SD §3.8).
    fn resized(&mut self, region: u8, units: u32) {
        if let Some(index) = self.kv.region_index(region) {
            self.kv.resized(index, units);
        }
        match self.resizing.iter().position(|(owed, _)| *owed == region) {
            Some(at) => {
                let (_, reply) = self.resizing.remove(at);
                if let Some(reply) = reply {
                    let _ = reply.send(units);
                }
            }
            None => self.emit(Output::Shrunk(region, units)),
        }
        self.respond_to_bounds(region);
    }

    /// Whether the request is `Running`: admitted, and in no transfer.
    fn runs(&self, id: RequestId) -> bool {
        self.requests
            .get(&id)
            .is_some_and(|request| request.status() == RequestStatus::Running)
    }

    /// Whether the deployment speculates: a group verifies drafts.
    fn speculates(&self) -> bool {
        self.groups.iter().any(|group| group.serves(Phase::Verify))
    }
}

/// Whether a refusal is a miss the request goes on from (SD §3.5 `Refused`).
fn refusal_is_miss(request: &runtime::Request, cause: Cause) -> bool {
    matches!(
        (request, cause),
        (runtime::Request::Clone { .. }, Cause::Key)
            | (runtime::Request::Replicate { .. }, Cause::Key)
            | (runtime::Request::Restore { .. }, Cause::Key | Cause::Class)
            | (runtime::Request::Load { .. }, Cause::Class)
            | (runtime::Request::List, Cause::Request)
    )
}

/// The index of call `row` of `batch` among its request's calls of the batch's phase.
fn call_index(request: &Request, batch: &Batch, row: usize, groups: &[WorkerGroup]) -> u32 {
    match (batch.phase, batch.media.get(row)) {
        (Phase::VideoDecode | Phase::VideoEncode, Some(media)) => {
            request.round_of(media.unit, groups)
        }
        (Phase::Denoise, Some(media)) => media.step,
        (phase, _) => request.completed_count(phase),
    }
}

/// Whether the output of a video request's call of `phase` is valid at `completed` (SD §7.3).
fn media_valid(
    request: &Request,
    phase: Phase,
    completed: u32,
    call: &CallOutput,
    groups: &[WorkerGroup],
) -> bool {
    if !request.is_video() || call.status != CallStatus::Ok {
        return true;
    }
    let last =
        phase == Phase::Mux && completed.saturating_add(1) >= request.needed(Phase::Mux, groups);
    if call.media_output.is_some() && !last {
        return false;
    }
    match phase {
        Phase::Denoise => call.step_index > completed,
        Phase::LatentPrepare => call.step_index == request.completed_count(Phase::Denoise),
        _ => true,
    }
}

/// The token rows of call `row` of a token batch, as indices into its token columns.
fn token_span(batch: &Batch, row: usize) -> Range<usize> {
    let rows = &batch.columns.rows;
    let offset = |index: u32| {
        rows.query_offsets
            .get(index as usize)
            .and_then(|offset| usize::try_from(*offset).ok())
    };
    rows.calls
        .get(row)
        .and_then(|call| Some(offset(call.rows.start)?..offset(call.rows.end)?))
        .unwrap_or(0..0)
}

/// The tokens call `row` of `batch` took from its step.
fn tokens_of(batch: &Batch, row: usize) -> u32 {
    len32(token_span(batch, row).len())
}

/// Keeps of one scored position the candidates its request asks for (`{token} ∪ top-count`).
fn requested_candidates(entries: &mut Vec<TokenLogprob>, count: u32) {
    let Some(own) = entries.first().map(|entry| entry.token_id) else {
        return;
    };
    let mut kept = 1;
    for index in 1..entries.len().min(1 + count as usize) {
        if entries[index].token_id != own {
            entries.swap(kept, index);
            kept += 1;
        }
    }
    entries.truncate(kept);
}

/// A count as the `u32` the request's counters hold, saturated.
fn len32(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}
