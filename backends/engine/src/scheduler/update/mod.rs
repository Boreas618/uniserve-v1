//! What returns to the scheduler, and how a request ends (the architecture documentation,
//! §3.7, §7.2, §7.3): a batch's output (`update`, vLLM's `update_from_output`), the buffer pool's
//! completions (`responded`), the end of a request (`finish`, `release`, `free`), and the messages
//! that end or advance a request from outside its batches (`cancel`, `acknowledge`, `consumed`).
//!
//! # A batch's output
//!
//! Each call's output is applied to its request in row order. A request that finished while the
//! call ran has its output dropped (vLLM's rule) and is released once its last call returns. A
//! failed call follows the error rules of SD §7.2; a token call's committed tokens are appended,
//! sent and checked against the stop conditions; a video call reports its progress, and the final
//! muxing call its artifact. `num_computed_tokens` advanced when the call was scheduled, so only a
//! verification's rejected drafts are taken back.
//!
//! # The buffer pool's completions
//!
//! `next_completion` (`mod.rs`) has matched each completion to its request, passed what gives
//! entries to the executor, and applied what it states of the cache (`learn`); `responded` applies
//! the rest to the request the owner is for. What a response holds of the request's tables, and
//! the requests it calls for, are the KV decisions' (`Kv::filled`, `kv/tables.rs`); `responded` keeps the
//! request's slots, its admission's count of responses and its transfer.
//!
//! An admission (a request in `WaitingForRemoteKvs` that is still queued) counts its responses in
//! `pending`: every completion of one of its requests but a `Copy`, whose `Finish`'s response is the
//! request's last, and each request a response calls for joins it. When the last response arrives
//! the request is admitted if its entries hold its first call and low watermark (`settled`);
//! otherwise the next step's `admit` asks for the rest in one more round, which makes the hit
//! final. A `Full` returns the request to the waiting queue, detached.
//!
//! # Ending a request
//!
//! `finish` decides a request's end and `release` delivers it: the terminal event is sent as soon
//! as it may be (a `Migratable` once no call of the request is in flight, a `Finished` under stop
//! strings once the daemon's decoder passed every output token), a preempted video request saves
//! its trajectory first, and once nothing of the request is in flight and its terminal is sent,
//! `free` gives up its blocks (each owner's `Detach`, through the executor) and the request is
//! forgotten.

use std::fmt;
use std::ops::Range;
use std::time::Instant;

use crate::batch::{Batch, BatchId, BatchOutput, CallOutput, CallStatus, ErrorCode, MediaOutput};
use proto::request::{
    ArtifactEvent, Event, FinishReason, MediaKind, MigrationCause, PositionLogprobs, RejectionKind,
    RequestId, TokenLogprob,
};
use storage::runtime::{self, Cause, Completion, GroupId, OwnerId};
use uniserve::video::Phase;

use super::kv;
use super::types::{Error, Output, migratable};
use super::{Request, RequestStatus, Scheduler, WorkerGroup};

/// Why a request fails once its execution began (SD §7.2 "A call's failure"): the message of its
/// `Error` event is this failure's statement.
#[derive(Debug, Clone, PartialEq)]
enum Failure {
    /// Call `row` of batch `batch`, of `function`, failed on its rank with `code` and the rank's
    /// `message`, for a reason that leaves the rank serving and the request's inputs valid (a
    /// numerical fault included).
    Call {
        batch: BatchId,
        row: usize,
        function: String,
        code: Option<ErrorCode>,
        message: Option<String>,
    },
    /// Call `row` of batch `batch`, of `function`, returned an output a call of its function
    /// cannot return at the request's progress.
    Output {
        batch: BatchId,
        row: usize,
        function: String,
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
                function,
                code,
                message,
            } => {
                write!(formatter, "call {}.{row} ({function}) failed", batch.0)?;
                if let Some(code) = code {
                    write!(formatter, ": {code}")?;
                }
                if let Some(message) = message {
                    write!(formatter, ": {message}")?;
                }
                Ok(())
            }
            Self::Output {
                batch,
                row,
                function,
            } => write!(
                formatter,
                "call {}.{row} ({function}) returned an output its call cannot return",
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
    /// Applies a batch's output, once, as it arrives: the group has room for one more batch, and
    /// each call's output is applied to its request in row order. The executor that failed the
    /// batch, or responded to it with other calls than it was given, stops the scheduler: the requests
    /// of the epoch end as migratable with the cause `Loss` (SD §7.6), and the error the engine is
    /// told names the batch. A call that computed non-finite logits fails its request, and the
    /// batch and those requests are reported as `Output::NumericalFault`.
    ///
    /// The events the output produces leave together once every call is applied, as one
    /// `Output::Events` (vLLM's `EngineCoreOutputs`), so the engine writes a step's events to
    /// their daemon at once: the streams one step advances or ends are written together, rather
    /// than each a call's bookkeeping after the one before.
    pub(super) fn update(&mut self, batch: Batch, output: Result<BatchOutput, Error>) {
        // A timeline lines the events a batch's output produces up with the batch.
        let _range =
            crate::profiling::ranges::range(c"uniserve.scheduler.update", Some(batch.id.0));
        // Two events a call at most in the common case: a token and the request's end.
        self.outbox = Some(Vec::with_capacity(2 * batch.requests.len()));
        self.batch_stamps = true;
        self.apply_calls(batch, output);
        self.batch_stamps = false;
        self.flush_stamps();
        if let Some(events) = self.outbox.take().filter(|events| !events.is_empty()) {
            // An engine that no longer listens has stopped this scheduler's epoch.
            let _ = self.output.send(Output::Events(events));
        }
    }

    /// Applies each call's output of `batch` to its request, in row order ([`Self::update`]).
    fn apply_calls(&mut self, batch: Batch, output: Result<BatchOutput, Error>) {
        let group = self.group_index(batch.group);
        if let Some(group) = group {
            let group = &mut self.groups[group];
            group.occupancy.finish_batch();
        }

        let output = match output {
            Ok(output) if output.calls.len() == batch.requests.len() => output,
            Ok(_) => {
                return self.fail(Error::Executor(format!(
                    "batch {} returned other calls than it was given",
                    batch.id.0
                )));
            }
            // The executor states what the device said; the scheduler adds which batch it ended.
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
            // call of its function remains in flight. A video call's output is judged on the
            // counts before it.
            let before = request
                .completed
                .get(batch.function.as_ref())
                .copied()
                .unwrap_or(0);
            let valid = media_valid(
                request,
                batch.function.as_ref(),
                before,
                &call,
                &self.groups,
            );
            let index = call_index(request, &batch, row, &self.groups);
            complete(request, batch.function.as_ref(), index);
            // The call's tokens leave those in flight whatever its output: a token call that
            // computes on is one that follows it.
            if matches!(batch.function.as_ref(), "decode" | "verify") {
                request.num_tokens_in_flight = request
                    .num_tokens_in_flight
                    .saturating_sub(tokens_of(&batch, row));
            }
            if let Some(group) = group {
                request.vacate_group(batch.function.as_ref(), &mut self.groups[group]);
            }

            // Cancelled, preempted or finished while the call ran: its output is dropped.
            if request.status == RequestStatus::Finished {
                self.release(id);
                continue;
            }
            if call.status == CallStatus::Error {
                if call.error_code == Some(ErrorCode::NumericalFault) {
                    faulted.push(id);
                }
                self.call_failed(id, &batch, row, &call);
                // A rank that can no longer serve stopped the scheduler: nothing more applies.
                if self.stopped {
                    return;
                }
                continue;
            }
            if !valid {
                let output = Failure::Output {
                    batch: batch.id,
                    row,
                    function: batch.function.to_string(),
                };
                self.fail_request(id, &output);
                continue;
            }

            request.last_progress = Instant::now();

            match batch.function.as_ref() {
                "prefill" | "refill" => self.update_prefill(id, &batch, row, call),
                "decode" | "verify" => self.update_decode(id, &batch, row, call),
                _ => self.update_media(id, &batch, row, call),
            }
        }

        if !faulted.is_empty() {
            self.emit(Output::NumericalFault(batch.id, faulted));
        }
    }

    /// A prefill or refill chunk's output. A refill wrote the draft cache alone. A prefill chunk's
    /// complete blocks are committed and the blocks no later call reads are given up (SD §4.4);
    /// its prompt scores go to a request that asked for them; the chunk that ends the prompt
    /// samples the first token, and a request that transfers then lends its KV once nothing of it
    /// is in flight (`super::handoff`).
    fn update_prefill(&mut self, id: RequestId, batch: &Batch, row: usize, call: CallOutput) {
        let start = stated_start(batch, row);
        if batch.function.as_ref() == "refill" {
            self.record_refill(id, batch, row);
            self.commit_filled(id, (batch, row, start));
            return;
        }

        let sampled = !call.tokens.is_empty();
        self.record_drafts(id, (batch, row, start), call.tokens.len(), sampled);
        // The chunk that samples the prompt's first token asked the drafter for proposals after
        // it, which the first verification carries (SD §7.2 "Speculation").
        if !call.tokens.is_empty()
            && let Some(request) = self.requests.get_mut(&id)
        {
            request.spec_token_ids.clone_from(&call.draft_token_ids);
        }
        self.commit_filled(id, (batch, row, start));
        self.give_up_behind(id, (batch, row, start));
        if !self.prompt_scores(id, batch, row, &call) {
            return;
        }

        // A chunk that samples nothing states the position it committed, which the daemon keeps
        // in the request's record: the cache position of its last token, plus one. A chunk that
        // samples states its position by its token.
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

    /// A decode's or a verification's output: what it did not commit of the tokens it wrote was
    /// not computed (vLLM: `num_computed_tokens -= num_rejected`), its drafter's proposals are the
    /// next verification's, and its committed tokens are appended; then the blocks they filled are
    /// committed and those no later call reads given up. A call that committed no token resolves
    /// as the first end-of-sequence token (`S/output.rs:260`).
    ///
    /// The call started where the calls before it left the request: the calls in flight behind
    /// it, which `num_computed_tokens` counts ahead, are what lies past its own tokens. A
    /// verification scheduled behind one in flight was stated as if every draft of that one
    /// stood, and started at the base the output before it left (`Request::lag`).
    fn update_decode(&mut self, id: RequestId, batch: &Batch, row: usize, call: CallOutput) {
        let eos = self.eos_on(batch.group);
        let tokens = match (call.tokens.is_empty(), eos.first()) {
            (true, Some(&end)) => vec![end],
            _ => call.tokens.clone(),
        };

        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        let scheduled = tokens_of(batch, row);
        let start = request.landed_tokens().saturating_sub(scheduled);
        let rejected = scheduled.saturating_sub(len32(tokens.len()));
        request.num_computed_tokens = request.num_computed_tokens.saturating_sub(rejected);
        request.spec_token_ids.clone_from(&call.draft_token_ids);
        self.count_speculation(batch, row, &call);
        self.record_drafts(id, (batch, row, start), tokens.len(), true);

        self.append_tokens(id, &tokens, &call, &eos);
        if self.runs(id) {
            self.commit_filled(id, (batch, row, start));
            self.give_up_behind(id, (batch, row, start));
        }
    }

    /// A media call's output. A token request's image encoding holds the encoder output it
    /// computed, which is committed under its key, and so does a video request's text encoding,
    /// whose output is its conditioning. A video request reports its progress after every applied
    /// call, and its final muxing call sends the artifact, then the request's end.
    fn update_media(&mut self, id: RequestId, batch: &Batch, row: usize, call: CallOutput) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        if !request.is_video() {
            if matches!(batch.function.as_ref(), "encode_image" | "encode_latent") {
                self.commit_encoding(id, batch, row);
                // The request holds the output now; its next encoding is of the next it lacks.
                if let Some(request) = self.requests.get_mut(&id) {
                    skip_held_encodings(request);
                }
            }
            return;
        }
        if batch.function.as_ref() == "text_encoding" {
            self.commit_encoding(id, batch, row);
        }

        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let phase = Phase::named(batch.function.as_ref());
        let progress = phase.and_then(|phase| request.progress(phase, &self.groups));
        let last = phase == Some(Phase::Mux)
            && request.completed.get("mux").copied().unwrap_or(0)
                == request.video_needed(Phase::Mux, &self.groups);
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

    /// Appends the tokens a call committed, in order, and sends each one the request publishes;
    /// the first that ends the request finishes it, and the call's later tokens are dropped
    /// (SD §7.2 "Stop conditions", `S/output.rs:794-893`). A token's scores are sent when the
    /// request asks for them, cut to the token and the candidates it asks for. `eos` are the
    /// deployment's end-of-sequence tokens.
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
            request.token_ids.push(token);
            let stop = request.check_stop(token, eos);

            if request.publishes(token, stop.as_ref(), eos) {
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

    /// A call that failed (SD §7.2 "A call's failure", `S/execution/failure.rs:16-114`): a rank
    /// that can no longer serve, or whose control-plane invariant broke, stops the scheduler; an
    /// input the rank refused rejects the request as invalid; anything else, a numerical fault
    /// included, fails the request with a message naming the call.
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
            function: batch.function.to_string(),
            code: call.error_code,
            message: call.error_message.clone(),
        };
        if call.error_code == Some(ErrorCode::InputError) {
            // A video request whose rank states no reason fails as any other failed call does.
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

    /// Fails a request for `failure`, which its `Error` event states: a token request is sent
    /// `Error` at once and ends with `Finished { Error }`, a video request ends with the `Error`.
    fn fail_request(&mut self, id: RequestId, failure: &Failure) {
        let message = failure.to_string();
        if self.requests.get(&id).is_some_and(Request::is_video) {
            return self.finish(id, Event::Error { message });
        }
        self.send(id, Event::Error { message });
        self.finish(id, self.finished(id, FinishReason::Error, None));
    }

    /// Sends the prompt scores a prefill chunk returned, to a request that asked for them, each
    /// position cut to its token and the candidates asked for (SD §7.2 "Prompt logprobs"). A chunk
    /// scores each of its tokens whose row names a target, so a prompt is scored at every
    /// position but its first; a chunk that returned another count fails the request
    /// (`S/output.rs:399-411`). False when it ended the request.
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

    /// Advances a speculating request's draft cache over the entries call `row` of `batch`, which
    /// started at cache position `start`, wrote (`S/speculation.rs:282-315`). An entry is the drafter's evaluation of the target's hidden
    /// state at a position with the token after it, so a call writes those of its positions whose
    /// next token it knows: a prefill chunk without image rows its tokens, but its last when it
    /// neither samples nor knows the token after it; a decode or a verification one per token it
    /// committed. The draft cache counts entries from its start, so a write past a gap, or past
    /// the draft blocks the request holds, counts nothing.
    fn record_drafts(
        &mut self,
        id: RequestId,
        (batch, row, start): (&Batch, usize, u32),
        committed: usize,
        sampled: bool,
    ) {
        if !self.speculates() {
            return;
        }
        let span = token_span(batch, row);
        let tokens = len32(span.len());
        let written = match batch.function.as_ref() {
            "prefill" => {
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
            "decode" | "verify" => len32(committed).max(1),
            _ => 0,
        };
        self.extend_drafts(id, start, start.saturating_add(written));
    }

    /// Advances a request's draft cache over the entries a refill chunk wrote: its tokens from the
    /// position it started at (`DraftWork::refill`).
    fn record_refill(&mut self, id: RequestId, batch: &Batch, row: usize) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let start = batch
            .columns
            .drafts
            .get(row)
            .and_then(|draft| draft.refill)
            .unwrap_or(request.num_draft_tokens);
        self.extend_drafts(id, start, start.saturating_add(tokens_of(batch, row)));
    }

    /// The draft cache's entries `[start, end)` are valid: it reaches `end` when it reached
    /// `start`, and the request holds draft blocks up to `end`.
    fn extend_drafts(&mut self, id: RequestId, start: u32, end: u32) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let held = kv::draft_class(request, &self.groups).is_none_or(|(class, tokens)| {
            request
                .blocks
                .get(class)
                .is_some_and(|blocks| blocks.end.saturating_mul(tokens) >= end)
        });
        if let Some(request) = self.requests.get_mut(&id)
            && held
            && request.num_draft_tokens >= start
        {
            request.num_draft_tokens = request.num_draft_tokens.max(end);
        }
    }
}

/// The buffer pool's completions (SD §3.5 `responded`, §4.1).
impl Scheduler {
    /// Applies one completion, as `next_completion` returned it: the number of the request it
    /// responds, the owner that request acts for, the request and the completion. A refusal that
    /// is no miss names something the scheduler chose from its own counts, which is its defect:
    /// the scheduler stops. A block committed, or stored on the host, is stored on as the write
    /// policy says (`write_policy`), whether or not its owner is still live, and the response to a
    /// handoff's `Import` is counted in the statistics (SD §7.5). Completions of requests that act for no
    /// owner change the scheduler's regions and its admissions' prefetches; the rest apply to the
    /// request the owner is for, as an admission's, a lend's or a running request's response.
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

        // What the response shows of the view the scheduler asked it from (SD §4.5 "A stale view"),
        // and the head the buffer pool holds once it took a `Victims`.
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
            // Every handoff's import is counted by its response, also the import of a request
            // cancelled meanwhile.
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
        // What the response holds of the request's tables, and the requests it calls for (§4.4).
        // An encoder output a `Pin` found is held, and the next encoding is of one it lacks.
        let follow = self.filled(id, &request, &completion);
        if let (runtime::Request::Pin { .. }, Some(row)) = (&request, self.requests.get_mut(&id)) {
            skip_held_encodings(row);
        }

        // A crossing's response is the reading calls' to wait for, whatever the request is doing.
        if let runtime::Request::Replicate { .. } = request {
            return self.crossing_responded(id, &request, &completion);
        }

        let Some(row) = self.requests.get(&id) else {
            return;
        };
        match row.status {
            RequestStatus::WaitingForRemoteKvs if row.queued => {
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

    /// What a response states of the request beyond its tables, whatever the request is doing:
    /// the slot of an owner's `Attach`, the step a `Restore` brought back (SD §3.8), and the keys
    /// of the blocks a `Commit` or a `Load` left private to the request, responded to with `Duplicate`,
    /// which `cache` does not count it a holder of (BP §9, R4).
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
                for attachment in &mut row.attachments {
                    if attachment.1 == owner {
                        attachment.2 = *slot;
                    }
                }
            }
            (runtime::Request::Commit { key, .. }, Completion::Duplicate) => {
                row.unpinned.push(*key);
            }
            (runtime::Request::Load { keys, .. }, Completion::Duplicate) => {
                row.unpinned.extend_from_slice(keys);
            }
            // The slot holds the stored trajectory: denoising continues at its step.
            (runtime::Request::Restore { .. }, Completion::Restored) => {
                let steps = row
                    .video()
                    .map_or(0, |video| video.trajectory.denoised_steps);
                row.scheduled.insert("denoise".to_owned(), steps);
                row.completed.insert("denoise".to_owned(), steps);
            }
            _ => {}
        }
    }

    /// A response to a request of an admission (SD §3.5): a `Full` returns the request to the
    /// waiting queue, an allocation's after the cached blocks that make room for it are given up
    /// ([`Scheduler::make_room`]); the requests the response calls for (`follow`, from `filled`)
    /// join the admission; and the last response settles it.
    fn admission_responded(
        &mut self,
        id: RequestId,
        owner: OwnerId,
        request: &runtime::Request,
        completion: &Completion,
        follow: Vec<runtime::Request>,
    ) {
        // Draft blocks are outside admission and take only the units the regions have free (SD
        // §3.6): a `Full` to them leaves the draft cache short, which a refill fills later.
        if let (runtime::Request::Allocate { class, .. }, Completion::Full { .. }) =
            (request, completion)
        {
            let drafts = self
                .requests
                .get(&id)
                .and_then(|row| kv::draft_class(row, &self.groups))
                .is_some_and(|(draft, _)| draft == usize::from(*class));
            if drafts {
                if let Some(blocks) = self
                    .requests
                    .get_mut(&id)
                    .and_then(|row| row.blocks.get_mut(usize::from(*class)))
                {
                    blocks.asked = blocks.end;
                }
                return self.response_arrived(id);
            }
        }
        if let Completion::Full { region } = completion {
            // An owner whose `Attach` found no room was never created, and takes no `Detach`.
            if let runtime::Request::Attach { .. } = request {
                if let Some(row) = self.requests.get_mut(&id) {
                    row.attachments.retain(|attachment| attachment.1 != owner);
                }
                self.owners.remove(&owner);
                self.drop_unmapped(owner);
            }
            // An allocation the counted units did not hold gives up cached blocks for the
            // admission's next round.
            if let runtime::Request::Allocate { .. } = request {
                self.make_room(id, *region);
            }
            return self.requeue(id);
        }

        for ask in follow {
            self.ask(id, ask);
        }
        // A copy's last response is the response to its `Finish`.
        if !matches!(completion, Completion::Copy { .. }) {
            self.response_arrived(id);
        }
    }

    /// A response to a running or finished request: a running request's `Allocate` that found no
    /// room leaves its class short, and the request preempts (SD §3.6); a `Save` ends its
    /// request.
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
                if let Some(blocks) = self
                    .requests
                    .get_mut(&id)
                    .and_then(|row| row.blocks.get_mut(usize::from(*class)))
                {
                    blocks.asked = blocks.end;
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

    /// A `Prefetch` ended (SD §3.5): the found keys are on the host (`learn` recorded them). It
    /// is the response of the admission that asked it (`prefetches`), which loads what it found,
    /// now or in its next round, while it still waits for it. Another admission waiting for keys
    /// of the same prefix is not responded to: the positions this response names are not the
    /// ones it reads, and a load of them would name positions its own reads fill.
    fn prefetched(&mut self, request: &runtime::Request, completion: &Completion) {
        let Some(asked) = self
            .prefetches
            .iter()
            .position(|(_, prefetch)| prefetch == request)
        else {
            return;
        };
        let (id, _) = self.prefetches.remove(asked);
        let waits = self
            .requests
            .get(&id)
            .is_some_and(|row| row.status == RequestStatus::WaitingForRemoteKvs && row.pending > 0);
        if !waits {
            return;
        }

        for ask in self.filled(id, request, completion) {
            self.ask(id, ask);
        }
        self.response_arrived(id);
    }

    /// A region's units after a `Resize` (SD §3.8): the reply owed to a `Message::Resize` for the
    /// region, which states them; nothing for the scheduler's own shrink toward the region's
    /// bound or for a `Message::Bound`, whose reply waits until the region reached its bound
    /// (`resize.rs`); or, for the shrink of a drain, `Output::Shrunk`, which the engine divides
    /// among the target epoch's schedulers.
    fn resized(&mut self, region: u8, units: u32) {
        if let Some(index) = self.kv.region_index(region) {
            self.kv.resized(index, units);
        }
        match self.resizing.iter().position(|(owed, _)| *owed == region) {
            Some(at) => {
                let (_, reply) = self.resizing.remove(at);
                // A requester that stopped waiting needs no reply.
                if let Some(reply) = reply {
                    let _ = reply.send(units);
                }
            }
            None => self.emit(Output::Shrunk(region, units)),
        }
        self.respond_to_bounds(region);
    }
}

/// Helpers of a request's token calls.
impl Scheduler {
    /// Whether the request is `Running`: admitted, and in no transfer.
    fn runs(&self, id: RequestId) -> bool {
        self.requests
            .get(&id)
            .is_some_and(|request| request.status == RequestStatus::Running)
    }

    /// Whether the deployment speculates: a group verifies drafts.
    fn speculates(&self) -> bool {
        self.groups.iter().any(|group| group.serves("verify"))
    }

    /// The end-of-sequence tokens the workers of `group` state.
    fn eos_on(&self, group: GroupId) -> Vec<u32> {
        self.group(group)
            .map(|group| group.capacity.eos_token_ids.clone())
            .unwrap_or_default()
    }

    /// The end-of-sequence tokens of the group that decodes `request`, or that prefilled it.
    pub(super) fn eos_of(&self, request: &Request) -> Vec<u32> {
        let placed = request
            .placement
            .get("decode")
            .or_else(|| request.placement.get("prefill"))
            .copied();
        match placed {
            Some(group) => self.eos_on(group),
            None => Vec::new(),
        }
    }
}

impl Scheduler {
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
        let crossing = self.requests.get_mut(&id).and_then(|row| {
            row.crossings
                .iter_mut()
                .find(|(position, into, ..)| *position == at && *into == group)
        });
        if let Some(crossing) = crossing {
            crossing.3 = replicated.then_some(true);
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

    /// Gives up request `id`'s cached conditioning and allocates a fresh block for text encoding.
    fn encode_again(&mut self, id: RequestId, owner: OwnerId, class: u8, at: u32) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let kind = request
            .declared(&self.groups)
            .get(at as usize)
            .map(|&(_, kind)| kind);
        let from = kind.and_then(|kind| self.writer_region(request, at, kind));
        let from = from.and_then(|from| self.kv.region_number(from));
        let results = self
            .kv
            .declared_results(request, &self.groups)
            .unwrap_or_default();
        let (Some(number), Some(&(_, _, units)), Some(&(key, _))) =
            (from, results.get(at as usize), request.encodings.first())
        else {
            return;
        };

        if let Some(row) = self.requests.get_mut(&id) {
            if let Some(encoding) = row.encodings.first_mut() {
                encoding.1 = None;
            }
            let crossing = row
                .crossings
                .iter_mut()
                .find(|(position, ..)| *position == at);
            if let Some(crossing) = crossing {
                crossing.2 = number;
            }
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
}

/// Counts the applied output of call `index` of `function` (SD §3.3): `completed` counts calls in
/// index order, so an output ahead of the next uncounted call waits in `early` until every call
/// before it is counted. An index already counted changes nothing.
pub(super) fn complete(request: &mut Request, function: &str, index: u32) {
    let completed = request.completed.entry(function.to_owned()).or_insert(0);
    if index > *completed {
        if !request
            .early
            .iter()
            .any(|(early, call)| early == function && *call == index)
        {
            request.early.push((function.to_owned(), index));
        }
        return;
    }
    if index < *completed {
        return;
    }

    *completed += 1;
    while let Some(at) = request
        .early
        .iter()
        .position(|(early, call)| early == function && *call == *completed)
    {
        request.early.swap_remove(at);
        *completed += 1;
    }
}

/// Whether a refusal is a miss the request goes on from (SD §3.5 `Refused`): a key `cache`
/// believed held that the buffer pool does not hold, for a `Clone` or a `Restore`; a cached block
/// an epoch on trial may not copy into another memory, for a `Replicate` (BP §9, R8); a host copy
/// of another layout, for a `Load` or a `Restore`; and a `List` whose listing exceeds what one
/// completion holds, after which the scheduler knows the cache as it did.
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

/// Moves a token request's next encoding to the first encoder input whose output it lacks.
fn skip_held_encodings(request: &mut Request) {
    let next = request
        .encodings
        .iter()
        .position(|(_, position)| position.is_none())
        .unwrap_or(request.encodings.len());
    request.num_encoded_inputs = len32(next);
}

/// The index of call `row` of `batch` among its request's calls of the batch's function.
fn call_index(request: &Request, batch: &Batch, row: usize, groups: &[WorkerGroup]) -> u32 {
    match (batch.function.as_ref(), batch.media.get(row)) {
        ("video_decode" | "video_encode", Some(media)) => request.round_of(media.unit, groups),
        ("denoise", Some(media)) => media.step,
        (function, _) => request.completed.get(function).copied().unwrap_or(0),
    }
}

/// Whether the output of a video request's call of `function` is one its call can return.
fn media_valid(
    request: &Request,
    function: &str,
    completed: u32,
    call: &CallOutput,
    groups: &[WorkerGroup],
) -> bool {
    if !request.is_video() || call.status != CallStatus::Ok {
        return true;
    }
    let last = function == "mux"
        && completed.saturating_add(1) >= request.video_needed(Phase::Mux, groups);
    if call.media_output.is_some() && !last {
        return false;
    }
    match function {
        "denoise" => call.step_index > completed,
        "latent_prepare" => {
            call.step_index == request.completed.get("denoise").copied().unwrap_or(0)
        }
        _ => true,
    }
}

/// The token rows of call `row` of a token batch, as indices into its token columns: from the
/// query offset of its first row to that of the row after its last. Empty for a media call.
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

/// The cache position call `row` of `batch` was stated to start at: its first token's, or a
/// refill's start in the draft cache (`DraftWork::refill`), whose tokens write no target entry.
fn stated_start(batch: &Batch, row: usize) -> u32 {
    let refill = batch.columns.drafts.get(row).and_then(|draft| draft.refill);
    let first = token_span(batch, row).start;
    let stated = batch
        .columns
        .rows
        .cache_positions
        .get(first)
        .and_then(|position| u32::try_from(*position).ok());
    refill.or(stated).unwrap_or(0)
}

/// The tokens call `row` of `batch` took from its step.
fn tokens_of(batch: &Batch, row: usize) -> u32 {
    len32(token_span(batch, row).len())
}

/// Keeps of one scored position the candidates its request asks for (`S/completion.rs:232-244`):
/// the position's own token, then the first `count` of the position's most likely tokens without
/// the token itself, which is vLLM's set (`{token} ∪ top-count`, the token first). A rank reports
/// the deployment's `max_logprobs` candidates whatever the request asked.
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

#[cfg(test)]
mod tests;
