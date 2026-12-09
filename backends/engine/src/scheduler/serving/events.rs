//! ScheduleOutput output application and client event emission (`Scheduler::update`, `end`, `cancel`,
//! `consumed`).

use std::collections::BTreeMap;

use hlse_core::serving::{End, Input, RowOutcome};
use proto::request::{Event, FinishReason, PositionLogprobs, RejectionKind, RequestId, StopReason};
use storage::runtime;

use crate::batch::{BatchOutput, CallStatus, ErrorCode, ScheduleOutput};

use super::super::Scheduler;
use super::super::entry::Entry;
use super::super::types::Error;

/// ScheduleOutput outputs.
impl Scheduler {
    /// Applies a batch's output: each row's outcome joins its launched step's, a failed call's
    /// error is kept for its request's terminal, and once every part of the step returned the
    /// machine takes the step's end. A batch's error fails each of its rows.
    pub(in crate::scheduler) fn update(
        &mut self,
        batch: ScheduleOutput,
        output: Result<BatchOutput, Error>,
    ) {
        if let Some(index) = self.group_index(batch.group) {
            let group = &mut self.groups[index];
            group.in_flight = group.in_flight.saturating_sub(1);
            // The batch may be the stamp a detached owner's slot row waited for.
            self.retire(index);
            self.submit_queued(index);
        }
        // A batch that completed may be the stamp a kept block's release waited for or a carrier
        // batch that finished moving pre-detach reloaded blocks out of `kv_rw`.
        self.blocks.evicts.asked_idle.clear();
        self.evict_kept();
        self.flush_superseded_reclaims(false);
        self.advance_switch_host_detach();
        if self.lifecycle.draining.is_some() && self.groups.iter().all(|group| group.in_flight == 0)
        {
            self.flush_deferred_lends();
            self.give_back();
            self.retry_drain_shrink(true);
            self.respond_to_drain();
        }
        let Some((key, positions)) = self.exec.batches.remove(&batch.id) else {
            // A carrier of copies alone: what its workers observed is all its output holds.
            if let Ok(output) = &output {
                self.count_observed(output);
            }
            return;
        };

        let mut outcomes: Vec<RowOutcome> = Vec::with_capacity(positions.len());
        match output {
            Err(error) => {
                tracing::error!(batch = batch.id.0, %error, "a batch failed: its rows fail");
                for id in &batch.requests {
                    if let Some(entry) = self.requests.get_mut(id) {
                        entry.delivery.terminal.get_or_insert(Event::Error {
                            message: format!("batch {} failed: {error}", batch.id.0),
                        });
                    }
                    outcomes.push(RowOutcome::Failed);
                }
            }
            // An output of other calls than the batch's rows breaks the executor's contract (the
            // architecture's errors: a broken invariant is fatal): the scheduler stops, and every
            // request it holds leaves to be served again.
            Ok(output) if output.calls.len() != batch.requests.len() => {
                return self.fail(Error::Executor(format!(
                    "batch {} was answered with {} calls for its {} rows",
                    batch.id.0,
                    output.calls.len(),
                    batch.requests.len()
                )));
            }
            Ok(output) => {
                self.count_batch(&batch, &output);
                self.measure_step(&batch, &output);
                self.close_run(&batch, &output);
                let mut faulted = Vec::new();
                for (row, (call, id)) in output.calls.iter().zip(&batch.requests).enumerate() {
                    if call.status == CallStatus::Ok {
                        self.media_landed(&batch, row, *id, call);
                        self.count_speculation(&batch, row, call);
                        if let Some(entry) = self.requests.get_mut(id) {
                            if entry.input.sampling.generated_logprobs_requested() {
                                entry.delivery.scores =
                                    call.token_logprobs.iter().cloned().collect();
                            }
                            if entry.input.sampling.prompt_logprobs_requested()
                                && !call.prompt_logprobs.is_empty()
                            {
                                let count = entry.input.sampling.n_prompt_logprobs;
                                let positions = call
                                    .prompt_logprobs
                                    .iter()
                                    .map(|entries| {
                                        let mut entries = entries.clone();
                                        requested_candidates(&mut entries, count);
                                        PositionLogprobs { entries }
                                    })
                                    .collect();
                                self.send_event(*id, Event::PromptLogprobs { positions });
                            }
                        }
                        outcomes.push(RowOutcome::Done {
                            tokens: call.tokens.clone(),
                            named: BTreeMap::new(),
                        });
                        continue;
                    }
                    if call.error_code.is_some_and(ErrorCode::fatal) {
                        let message = call.error_message.as_deref().unwrap_or("no message");
                        return self.fail(Error::Executor(format!(
                            "a worker's control-plane invariant failed in batch {}, call {row}: \
                             {message}",
                            batch.id.0
                        )));
                    }
                    // A failed call ends its request: the engine's log states why, as the
                    // client's terminal does.
                    tracing::warn!(
                        request = id.0,
                        batch = batch.id.0,
                        function = %batch.function,
                        code = ?call.error_code,
                        message = call.error_message.as_deref().unwrap_or(""),
                        "a call failed: its request ends"
                    );
                    if call.error_code == Some(ErrorCode::NumericalFault) {
                        faulted.push(*id);
                    }
                    let terminal = if call.error_code == Some(ErrorCode::InputError) {
                        Event::Rejected {
                            kind: RejectionKind::Invalid,
                            message: call.error_message.clone().unwrap_or_else(|| {
                                "the worker refused the request's inputs".to_owned()
                            }),
                        }
                    } else {
                        Event::Error {
                            message: format!(
                                "call {row} of batch {} ({}) failed: {}",
                                batch.id.0,
                                batch.function,
                                call.error_message.as_deref().unwrap_or("no message")
                            ),
                        }
                    };
                    if let Some(entry) = self.requests.get_mut(id) {
                        entry.delivery.terminal.get_or_insert(terminal);
                    }
                    outcomes.push(RowOutcome::Failed);
                }
                if !faulted.is_empty() {
                    self.emit(super::super::Output::NumericalFault(batch.id, faulted));
                }
            }
        }

        let Some(launched) = self.exec.launched.get_mut(&key) else {
            return;
        };
        if launched.record_part(positions, outcomes)
            && let Some(launched) = self.exec.launched.remove(&key)
        {
            self.finish_launch(launched, Some(batch.id.0));
        }
    }
}

/// The client's events.
impl Scheduler {
    /// Sends the tokens `Requests` committed to request `id` that are not sent yet, each with its
    /// scores when the request asks for them, together: the tokens one step committed are one
    /// unit of the request's events ([`Scheduler::send_events`]).
    pub(super) fn send_tokens(&mut self, id: RequestId) {
        let events = self.token_events(id);
        self.send_events(id, events);
    }

    /// The events of the tokens `Requests` committed to request `id` that are not sent yet, each
    /// with its scores when the request asks for them, counted as sent.
    fn token_events(&mut self, id: RequestId) -> Vec<Event> {
        let Some(entry) = self.requests.get_mut(&id) else {
            return Vec::new();
        };
        let tokens = std::mem::take(&mut entry.delivery.unsent);
        // The first tokens a lent request's continuation commits here end the handoff: an epoch
        // switch's timeline reads it as the target's first step of the request.
        if entry.delivery.sent == 0 && !tokens.is_empty() && entry.input.lend.is_some() {
            tracing::info!(
                request = id.0,
                tokens = tokens.len(),
                realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
                "a lent request's continuation sent its first tokens"
            );
        }
        let count = entry.input.sampling.n_logprobs;
        let scored = entry.input.sampling.generated_logprobs_requested();
        let mut events = Vec::with_capacity(tokens.len());
        for token in tokens {
            let candidates = if scored {
                entry.delivery.scores.pop_front().map(|mut entries| {
                    requested_candidates(&mut entries, count);
                    entries
                })
            } else {
                None
            };
            let logprob = candidates
                .as_ref()
                .and_then(|entries| entries.first())
                .map(|entry| entry.logprob);
            events.push(Event::TextToken { id: token, logprob });
            if let Some(candidates) = candidates.filter(|entries| !entries.is_empty()) {
                events.push(Event::TokenLogprobs {
                    id: token,
                    candidates,
                });
            }
            entry.delivery.sent = entry.delivery.sent.saturating_add(1);
        }
        entry.timing.emitted = self.clock.now();
        events
    }

    /// The end of request `id`'s record: its last committed tokens (an end-of-sequence token that
    /// ended it is not) and its terminal, the one the scheduler chose or the machine's end as the
    /// client reads it, are sent together, as the last step's unit.
    pub(super) fn end(&mut self, id: RequestId, end: End) {
        let eos = self
            .requests
            .homes
            .get(&id)
            .and_then(|home| self.groups.get(*home))
            .map(|group| group.capacity.eos_token_ids.clone())
            .unwrap_or_default();
        let Some(entry) = self.requests.get_mut(&id) else {
            return;
        };
        let mut reason = FinishReason::MaxTokens;
        let mut stop_reason: Option<StopReason> = None;
        // The end-of-sequence token that ended the record is generated but not sent: the usage
        // counts it (vLLM's `num_generation_tokens` counts the stop token).
        let mut unsent_eos = 0;
        if end == End::Stopped {
            let last = entry.delivery.unsent.last().copied();
            if let Some(last) = last
                && !entry.input.sampling.ignore_eos
                && eos.contains(&last)
            {
                reason = FinishReason::Eos;
                unsent_eos = 1;
                entry.delivery.unsent.pop();
            } else if let Some(last) = last
                && entry.input.generated_token_ids.len()
                    + entry.delivery.sent as usize
                    + entry.delivery.unsent.len()
                    < entry.input.max_und_tokens
            {
                reason = FinishReason::Stop;
                stop_reason = Some(StopReason::Token(last));
            }
        }
        let cancelled = entry.delivery.cancelled.take();
        let chosen = entry.delivery.terminal.take();
        let mut unit = self.token_events(id);

        // The owner whose commits a migration's terminal waits for, if any are on their way.
        let committing = self
            .requests
            .get(&id)
            .and_then(|entry| entry.owner)
            .map(|(owner, _)| owner)
            .filter(|owner| self.commits_pending(*owner));
        let Some(entry) = self.requests.get_mut(&id) else {
            return;
        };
        let finished = |reason: FinishReason, stop_reason: Option<StopReason>, entry: &Entry| {
            Event::Finished {
                reason,
                stop_reason,
                prompt_tokens: entry.input.prompt_token_ids.len(),
                completion_tokens: entry.input.generated_token_ids.len()
                    + entry.delivery.sent as usize
                    + unsent_eos,
            }
        };
        let mut terminals = Vec::new();
        match (chosen, end) {
            (Some(error @ Event::Error { .. }), _) => {
                terminals.push(error);
                terminals.push(finished(FinishReason::Error, None, entry));
            }
            (Some(terminal), _) => terminals.push(terminal),
            (None, End::Stopped | End::Length) => {
                terminals.push(finished(reason, stop_reason, entry));
            }
            (None, End::Cancelled) => terminals.push(finished(
                cancelled.unwrap_or(FinishReason::Cancelled),
                None,
                entry,
            )),
            (None, End::Failed) => {
                terminals.push(Event::Error {
                    message: "a step of the request failed".to_owned(),
                });
                terminals.push(finished(FinishReason::Error, None, entry));
            }
            (None, End::Refused) => terminals.push(Event::Rejected {
                kind: RejectionKind::Invalid,
                message: "the serving machine refused the request".to_owned(),
            }),
            // A drain evicted the request: it may continue elsewhere from the tokens it was sent.
            (None, End::Evicted) => {
                self.obs.stats_dirty = true;
                let cause = self
                    .lifecycle
                    .draining
                    .as_ref()
                    .map_or(proto::request::MigrationCause::Drain, |drain| drain.cause);
                let terminal = super::super::types::migratable(cause);
                // A commit reaches the pool once the groups that wrote its block stamp it: a
                // terminal sent before would let the engine that serves next look the request's
                // blocks up before they are published. It waits for the owner's commits.
                match committing {
                    Some(owner) => {
                        self.handoff.migrations.insert(id, (owner, terminal));
                    }
                    None => terminals.push(terminal),
                }
            }
            // The request's positions were lent to the replica that continues it, which the
            // migratable event names, for the cause the lend stated (a P/D handoff, or a drain).
            (None, End::Handed) => {
                self.obs.stats_dirty = true;
                let (lend, cause) = match &entry.handoff.lent {
                    Some((lend, cause)) => (Some(lend.clone()), *cause),
                    None => (None, proto::request::MigrationCause::Handoff),
                };
                terminals.push(Event::Migratable {
                    cause,
                    denoised_steps: 0,
                    stored_layout: Vec::new(),
                    lend,
                });
            }
        }
        entry.delivery.ended = true;
        unit.extend(terminals);
        self.send_events(id, unit);
        // A refused arrival was never held: nothing forgets it but its end, which detaches the
        // owner its arrival attached.
        if end == End::Refused {
            let home = self.requests.homes.remove(&id);
            match self.remove_entry(id).and_then(|entry| entry.owner) {
                Some((owner, _)) => {
                    self.pair.submit(runtime::Request::Detach {
                        owner,
                        after: Vec::new(),
                    });
                    match home {
                        Some(home) => {
                            self.exec.detaching.insert(owner, home);
                        }
                        None => self.unhold(home),
                    }
                }
                None => self.unhold(home),
            }
        }
        self.respond_to_drain();
    }

    /// Ends request `id` on the daemon's word: one still waiting is gone at once; one the machine
    /// holds ends there, its steps in flight running on with their outputs dropped.
    pub(in crate::scheduler) fn cancel(&mut self, id: RequestId, reason: FinishReason) {
        if self.requests.waiting.contains(&id) {
            self.requests.waiting.retain(|waiting| *waiting != id);
            self.chains.cancel(id);
            if let Some(entry) = self.remove_entry(id) {
                let event = Event::Finished {
                    reason,
                    stop_reason: None,
                    prompt_tokens: entry.input.prompt_token_ids.len(),
                    completion_tokens: entry.input.generated_token_ids.len(),
                };
                if !entry.delivery.warm_up {
                    self.send_unheld(id, event);
                }
            }
            return;
        }
        let Some(entry) = self.requests.get_mut(&id) else {
            return;
        };
        if entry.delivery.ended {
            return;
        }
        entry.delivery.cancelled = Some(reason);
        self.take(Input::Cancelled { request: id.0 });
        self.perform();
    }

    /// Events of a request its consumer took: their credit returns, up to the consumer's window,
    /// and a question held for credit is answered once its step's events fit.
    pub(in crate::scheduler) fn consumed(&mut self, id: RequestId, events: u32) {
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.delivery.replenish(events);
        }
        self.release_held(id);
    }
}

/// Keeps of one scored position the candidates its request asks for: the position's own token,
/// then the first `count` of the position's most likely tokens without the token itself (vLLM's
/// `{token} ∪ top-count`, the token first).
fn requested_candidates(entries: &mut Vec<proto::request::TokenLogprob>, count: u32) {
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
