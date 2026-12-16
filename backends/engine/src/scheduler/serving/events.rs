//! ScheduleOutput output application and client event emission (`Scheduler::update`, `end`, `cancel`,
//! `consumed`).

use std::collections::BTreeMap;

use hlse_core::Machine as _;
use hlse_core::serving::{End, Input, RowOutcome};
use proto::request::{Event, FinishReason, PositionLogprobs, RejectionKind, RequestId, StopReason};
use storage::runtime;

use crate::batch::{BatchOutput, CallStatus, ErrorCode, ScheduleOutput};

use super::super::Scheduler;
use super::super::entry::Entry;
use super::super::media::MediaCallOutcome;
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
        let group_index = self.group_index(batch.group);
        if let Some(index) = group_index {
            let group = &mut self.groups[index];
            group.in_flight = group.in_flight.saturating_sub(1);
            self.record_batches_in_flight();
            // The batch may be the stamp a detached owner's slot row waited for.
            self.retire(index);
        }
        let Some((key, positions)) = self.exec.batches.remove(&batch.id) else {
            // A fatal failure on a carrier batch leaves the group unsafe to serve; stop before
            // dispatching any queued batch.
            if let Err(error) = output {
                if error.is_fatal() {
                    return self.fail(error);
                }
                tracing::error!(batch = batch.id.0, %error, "a copy-carrier batch failed");
                if !self.control.is_stopped()
                    && let Some(index) = group_index
                {
                    self.submit_queued(index);
                }
                self.evict_kept();
                if !self.control.is_stopped() {
                    self.settle_drain_if_idle();
                }
                return;
            }
            // Submit the next queued batch immediately so the device never idles behind host
            // observation or kept-block eviction work.
            if !self.control.is_stopped()
                && let Some(index) = group_index
            {
                self.submit_queued(index);
            }
            // A carrier of copies alone: what its workers observed is all its output holds.
            if let Ok(output) = &output {
                self.count_observed(output);
            }
            // A batch that completed may be the stamp a kept block's release waited for.
            self.evict_kept();
            if !self.control.is_stopped() {
                self.settle_drain_if_idle();
            }
            return;
        };

        // Validate fatal batch failures and fatal executor contract violations (mismatched row
        // count or fatal worker invariant error) uniformly across BOTH `Err` and `Ok` branches
        // before dispatching any queued work, so invariant/group-divergence/device faults stop the
        // group cleanly instead of dispatching queued batches onto a diverged group.
        match &output {
            Err(error) if error.is_fatal() => {
                if let Err(fatal) = output {
                    return self.fail(fatal);
                }
                return;
            }
            Ok(output) => {
                if output.calls.len() != batch.requests.len() {
                    return self.fail(Error::Executor(format!(
                        "batch {} was answered with {} calls for its {} rows",
                        batch.id.0,
                        output.calls.len(),
                        batch.requests.len()
                    )));
                }
                if let Some((row, call)) = output.calls.iter().enumerate().find(|(_, call)| {
                    call.status != CallStatus::Ok && call.error_code.is_some_and(ErrorCode::fatal)
                }) {
                    let message = call.error_message.as_deref().unwrap_or("no message");
                    return self.fail(Error::Executor(format!(
                        "a worker's control-plane invariant failed in batch {}, call {row}: \
                         {message}",
                        batch.id.0
                    )));
                }
            }
            Err(_) => {}
        }
        // Early-submit any front queued batch that is independent of the landing launch BEFORE
        // output accounting, logprob formatting, client event emission, and launch settlement so
        // the device never waits on host-side output processing. Batches containing any request
        // from this landing launch MUST wait for `finish_launch` so invariant A4 (`restate` with
        // updated `view.computed`, `exec.launched`, and flushed block releases) holds strictly.
        if !self.control.is_stopped()
            && let Some(index) = group_index
        {
            let mut landing_requests: Vec<RequestId> = batch.requests.clone();
            if let Some(launched) = self.exec.launched.get(&key) {
                landing_requests.extend(launched.rows().iter().map(|row| row.request));
            }
            self.submit_queued_while(index, |queued| {
                !queued
                    .requests
                    .iter()
                    .any(|id| landing_requests.contains(id))
            });
        }
        // A batch that completed may be the stamp a kept block's release waited for.
        self.evict_kept();

        let mut outcomes: Vec<RowOutcome> = Vec::with_capacity(positions.len());
        match output {
            Err(error) => {
                // Only cleanly group-voided non-fatal refusals reach here; fatal errors exited
                // serving above before dispatching any queued batch. Classify client terminals
                // using the same `ErrorCode` mapping as the `Ok(output)` branch.
                let code = match &error {
                    Error::Batch(failure) => {
                        tracing::error!(
                            batch = batch.id.0,
                            source = %failure.source,
                            code = %failure.code,
                            message = %failure.message,
                            "a batch was consistently voided across the group: its rows fail"
                        );
                        Some(failure.code)
                    }
                    other => {
                        tracing::error!(batch = batch.id.0, %other, "a batch failed: its rows fail");
                        None
                    }
                };
                let mut faulted = Vec::new();
                for id in &batch.requests {
                    if code == Some(ErrorCode::NumericalFault) {
                        faulted.push(*id);
                    }
                    let terminal = match code {
                        Some(ErrorCode::NumericalFault) => {
                            super::super::types::migratable(proto::request::MigrationCause::Loss)
                        }
                        Some(ErrorCode::InputError) => Event::Rejected {
                            kind: RejectionKind::Invalid,
                            message: match &error {
                                Error::Batch(failure) => failure.message.clone(),
                                other => other.to_string(),
                            },
                        },
                        _ => Event::Error {
                            message: format!("batch {} failed: {error}", batch.id.0),
                        },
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
            Ok(output) => {
                self.count_batch(&batch, &output);
                self.measure_step(&batch, &output);
                self.close_run(&batch, &output);
                let mut faulted = Vec::new();
                for (row, (call, id)) in output.calls.iter().zip(&batch.requests).enumerate() {
                    if call.status == CallStatus::Ok {
                        match self.media_landed(&batch, row, *id, call) {
                            MediaCallOutcome::Completed => {
                                outcomes.push(RowOutcome::Completed);
                                continue;
                            }
                            MediaCallOutcome::Failed => {
                                outcomes.push(RowOutcome::Failed);
                                continue;
                            }
                            MediaCallOutcome::Continue => {
                                outcomes.push(RowOutcome::Done {
                                    tokens: Vec::new(),
                                    named: BTreeMap::new(),
                                });
                                continue;
                            }
                            MediaCallOutcome::NotMedia => {}
                        }
                        if batch.shape.mode.is_progress() {
                            self.count_speculation(&batch, row, call);
                        }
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
                    let terminal = match call.error_code {
                        Some(ErrorCode::NumericalFault) => {
                            super::super::types::migratable(proto::request::MigrationCause::Loss)
                        }
                        Some(ErrorCode::InputError) => Event::Rejected {
                            kind: RejectionKind::Invalid,
                            message: call.error_message.clone().unwrap_or_else(|| {
                                "the worker refused the request's inputs".to_owned()
                            }),
                        },
                        _ => Event::Error {
                            message: format!(
                                "call {row} of batch {} ({}) failed: {}",
                                batch.id.0,
                                batch.function,
                                call.error_message.as_deref().unwrap_or("no message")
                            ),
                        },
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

        if let Some(launched) = self.exec.launched.get_mut(&key)
            && launched.record_part(positions, outcomes)
            && let Some(launched) = self.exec.remove_launched(&key)
        {
            self.finish_launch(launched, Some(batch.id.0));
        }
        // Check drain idleness only after output processing and launch completion, requiring both
        // `in_flight == 0` and `queued.is_empty()` so a pending queued batch never races with
        // deferred lend flushing, arena give-back, or `respond_to_drain`.
        if !self.control.is_stopped() {
            if let Some(index) = group_index {
                self.submit_queued(index);
            }
            self.settle_drain_if_idle();
        }
    }

    /// Settles drain-idle actions once every group has zero in-flight and zero queued batches.
    fn settle_drain_if_idle(&mut self) {
        if self.control.is_draining()
            && self
                .groups
                .iter()
                .all(|group| group.in_flight == 0 && group.queued.is_empty())
        {
            self.flush_deferred_lends();
            self.give_back();
            self.retry_drain_shrink();
            self.respond_to_drain();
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
        self.requests.mark_record_dirty(id);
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
                && entry.input.sampling.stop_token_ids.contains(&last)
            {
                reason = FinishReason::Stop;
                stop_reason = Some(StopReason::Token(last));
                if !entry.input.sampling.include_stop_str_in_output {
                    unsent_eos = 1;
                    entry.delivery.unsent.pop();
                }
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
            (Some(terminal @ (Event::Rejected { .. } | Event::Migratable { .. })), _) => {
                terminals.push(terminal);
            }
            // Never silently mask `End::Failed` behind a non-error terminal, and always log when
            // the serving machine fails a request without an already-recorded failure terminal.
            (unexpected, End::Failed) => {
                tracing::error!(
                    request = id.0,
                    masked_terminal = ?unexpected,
                    "serving machine ended request with End::Failed without a failure terminal"
                );
                terminals.push(Event::Error {
                    message: "a step of the request failed".to_owned(),
                });
                terminals.push(finished(FinishReason::Error, None, entry));
            }
            (Some(terminal), _) => terminals.push(terminal),
            (None, End::Completed) => {
                terminals.push(Event::Finished {
                    reason: FinishReason::Completed,
                    stop_reason: None,
                    prompt_tokens: 0,
                    completion_tokens: 0,
                });
            }
            (None, End::Stopped | End::Length) => {
                terminals.push(finished(reason, stop_reason, entry));
            }
            (None, End::Cancelled) => terminals.push(finished(
                cancelled.unwrap_or(FinishReason::Cancelled),
                None,
                entry,
            )),
            (None, End::Refused) => terminals.push(Event::Rejected {
                kind: RejectionKind::Invalid,
                message: "the serving machine refused the request".to_owned(),
            }),
            // A drain evicted the request: it may continue elsewhere from the tokens it was sent.
            (None, End::Evicted) => {
                self.obs.stats_dirty = true;
                let cause = self
                    .lifecycle
                    .drain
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
                let terminal = Event::Migratable {
                    cause,
                    denoised_steps: 0,
                    stored_layout: Vec::new(),
                    lend,
                };
                terminals.push(terminal);
            }
        }
        entry.delivery.ended = true;
        // A request handed over during an update leaves once the leaving epoch's drain begins or
        // the update ends: until then the daemon would route its continuation back here.
        if end == End::Handed
            && let Some(terminal) = terminals.pop()
            && let Some(terminal) = self.hold_handed(id, terminal)
        {
            terminals.push(terminal);
        }
        unit.extend(terminals);
        self.send_events(id, unit);
        // A refused arrival was never held: a request's arrival is stated once, as its admission
        // takes it out of the waiting queue (`Scheduler::enter`), so the machine holds nothing of
        // a request whose arrival it refuses. Nothing forgets it but its end, which detaches the
        // owner its arrival attached. The machine started no import for it either, so a lend it
        // named is returned as the lend of every request refused before the machine held it.
        if end == End::Refused {
            self.control
                .take(hlse_core::serving::ControlInput::ClearLacked { request: id });
            let home = self.requests.homes.remove(&id);
            let entry = self.remove_entry(id);
            if let Some(lend) = entry.as_ref().and_then(|entry| entry.input.lend.as_ref()) {
                self.return_unattached_lend(lend);
            }
            match entry.and_then(|entry| entry.owner) {
                Some((owner, _)) => {
                    self.pair.submit(runtime::Request::Detach {
                        owner,
                        after: Vec::new(),
                    });
                    match home {
                        Some(home) => {
                            self.control
                                .take(hlse_core::serving::ControlInput::StartDetach {
                                    owner: owner.0,
                                    home,
                                });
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
                    if let Some(lend) = &entry.input.lend {
                        self.return_unattached_lend(lend);
                    }
                    self.send_unheld(id, event);
                }
            }
            return;
        }
        let Some(entry) = self.requests.get_mut(&id) else {
            self.cancel_standing_lend(id);
            return;
        };
        if entry.delivery.ended {
            self.cancel_standing_lend(id);
            return;
        }
        entry.delivery.cancelled = Some(reason);
        self.take(Input::Cancelled { request: id });
        self.perform();
    }

    /// Ends a standing lend belonging to `id` when a client cancellation or abandoned migration
    /// arrives after `complete_lent_handoff` already emitted `Event::Migratable { lend: Some(_) }`
    /// and forgot `id` from `self.requests`.
    ///
    /// Detaching the lent owner frees its KV pages and slot row even under
    /// `kv_cache_config.lease == None`, preventing orphaned P/D lends from leaking GPU capacity
    /// or blocking subsequent shrinking drains indefinitely.
    fn cancel_standing_lend(&mut self, id: RequestId) {
        let standing_owner = self
            .handoff
            .standing
            .iter_mut()
            .find(|(_, lend)| lend.request == id && !lend.detaching)
            .map(|(&owner, lend)| {
                lend.detaching = true;
                owner
            });
        if let Some(owner) = standing_owner {
            tracing::info!(
                request = id.0,
                owner = owner.0,
                "ending standing lend of a request cancelled after Migratable"
            );
            self.end_own_lend(owner);
        }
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

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::collections::BTreeMap;
    use std::num::NonZeroU32;
    use std::sync::{Arc, Mutex};

    use hlse_core::Machine as _;
    use proto::config::{DeviceKind, KvCacheConfig, SchedulerConfig, WorkerGroupConfig};
    use proto::request::{GenerationFeatures, GenerationLimits, MigrationCause};
    use storage::QueuePair;
    use storage::runtime::{
        Class, Context, Group, GroupId, Medium, Open, Opened, Region, Registers,
        Request as PoolRequest, Segments,
    };

    use crate::batch::capacity::CapturedShapes;
    use crate::batch::{
        BatchExtent, BatchId, BatchOutput, CallOutput, CallStatus, Columns, ErrorCode, Generations,
        ScheduleOutput, Shape, StepMode, TimingCounters,
    };
    use crate::scheduler::types::tests::{built_in, capacity, tuned};
    use crate::scheduler::{Executor, Message, Scheduler};
    use hlse_core::contexts::ContextDecl;

    const PAGE: u64 = 4096;

    #[derive(Default)]
    struct RecordingExecutor {
        submitted: Arc<Mutex<Vec<ScheduleOutput>>>,
        stamped: Arc<Mutex<Vec<PoolRequest>>>,
    }

    impl Executor for RecordingExecutor {
        fn submit(&self, batch: ScheduleOutput) {
            self.submitted.lock().unwrap().push(batch);
        }

        fn map(&self, _: GroupId, _: Vec<crate::scheduler::Mapping>) {}

        fn stamp(&self, _: GroupId, requests: Vec<PoolRequest>) {
            self.stamped.lock().unwrap().extend(requests);
        }
    }

    type SchedulerHarness = (
        Scheduler,
        QueuePair,
        Arc<Mutex<Vec<ScheduleOutput>>>,
        crossbeam_channel::Receiver<crate::scheduler::Output>,
    );

    fn make_scheduler() -> SchedulerHarness {
        let mut pool = QueuePair::create(1 << 20, 1).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).unwrap() {}

        let group_id = GroupId(0);
        let layout = Open {
            oldest: storage::runtime::VERSIONS.oldest(),
            newest: Some(storage::runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 2,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(Context::Appended { positions: 16 }),
                    pages: vec![(PAGE, 64)],
                },
                Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: None,
                    pages: Vec::new(),
                },
            ],
            trajectory: 1,
            groups: vec![Group {
                id: group_id,
                memory: "memory".to_owned(),
                slots: 16,
                regions: vec![vec![0], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![group_id]],
        };
        let opened = Opened {
            regions: vec![(0, 2), (1, 4)],
            segments: vec![Segments::default(), Segments::default()],
            limits: vec![4, 4],
            registers: vec![Registers { completed: vec![0] }],
            session: 1,
            version: Some(storage::runtime::VERSIONS.newest()),
            transports: Vec::new(),
        };

        let mut cap = capacity();
        cap.call_window = 1;
        cap.kv_cache = Some(KvCacheConfig {
            block_size: NonZeroU32::new(16),
            host_tier: false,
            ..KvCacheConfig::default()
        });
        cap.cache_groups = vec![(ContextDecl::append(), 16)];
        cap.functions.insert("prefill".to_owned(), 16);
        cap.functions.insert("decode".to_owned(), 16);
        cap.buckets = CapturedShapes::from(vec![
            Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
            Shape::decode(16, true),
        ]);
        let mut group_cfg = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            DeviceKind::Cpu,
            1,
            1,
            1,
            BTreeMap::new(),
        )
        .remove(0);
        group_cfg.queue_depth = 1;

        let executor = RecordingExecutor::default();
        let submitted = Arc::clone(&executor.submitted);
        let (out_tx, out_rx) = crossbeam_channel::unbounded();
        let sched = Scheduler::new(
            SchedulerConfig::default(),
            GenerationLimits {
                features: GenerationFeatures::UNDERSTANDING,
                ..GenerationLimits::default()
            },
            &layout,
            &opened,
            0,
            engine,
            vec![(group_cfg, cap)],
            built_in(),
            Box::new(executor),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuned(),
        )
        .expect("scheduler builds on CPU");
        (sched, pool, submitted, out_rx)
    }

    fn carrier_batch(id: u64) -> ScheduleOutput {
        ScheduleOutput {
            id: BatchId(id),
            group: GroupId(0),
            function: Cow::Borrowed("decode"),
            kernels: 1,
            schedule: 1,
            revision: 1,
            copy_budget: 0,
            shape: Shape {
                function: Cow::Borrowed("decode"),
                mode: StepMode::DecodeGreedy,
                rows: 0,
                tokens: 0,
                extent: BatchExtent::None,
            },
            requests: Vec::new(),
            columns: Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        }
    }

    /// Regression test: with `queue_depth = 1` and a second batch queued when a lending shrinking
    /// `Drain` arrives, completing the first batch must dispatch the queued batch rather than
    /// prematurely settling `give_back` / `respond_to_drain` before `group.queued` empties.
    #[test]
    fn drain_does_not_settle_before_queued_batch_dispatches_and_completes() {
        let (mut sched, _pool, submitted, _out_rx) = make_scheduler();
        let first = carrier_batch(10);
        let second = carrier_batch(11);
        sched.groups[0].in_flight = 1;
        sched.groups[0].queued.push_back(second.clone());

        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        sched.begin_drain(MigrationCause::Drain, None, true, true, reply_tx);
        assert!(
            sched.control.is_draining()
                && sched.control.drain_giving_is_empty()
                && sched.control.drain_shrinking().is_none(),
            "draining must not give back or shrink while batches remain in flight or queued"
        );
        assert!(reply_rx.try_recv().is_err());

        // First batch completes: second batch dispatches immediately; drain must NOT begin
        // give-back or final shrink while the queued batch is dispatched and in flight.
        sched.apply(Message::Output(first, Ok(BatchOutput::default())));
        assert_eq!(submitted.lock().unwrap().len(), 1);
        assert_eq!(submitted.lock().unwrap()[0].id, BatchId(11));
        assert_eq!(sched.groups[0].in_flight, 1);
        assert!(sched.groups[0].queued.is_empty());
        assert!(
            sched.control.is_draining()
                && sched.control.drain_giving_is_empty()
                && sched.control.drain_shrinking().is_none(),
            "drain must not start give-back or shrink while dispatched queued batch is in flight"
        );
        assert!(reply_rx.try_recv().is_err());

        // Second batch completes: both `in_flight` and `queued` are now empty -> drain initiates
        // give-back / final shrink cleanly.
        sched.apply(Message::Output(second, Ok(BatchOutput::default())));
        assert_eq!(sched.groups[0].in_flight, 0);
        assert!(
            sched.control.is_draining()
                && (!sched.control.drain_giving_is_empty()
                    || sched.control.drain_shrinking().is_some()),
            "drain must initiate give-back or final shrink once all in-flight and queued batches \
             complete"
        );
    }

    /// Regression test: a fatal batch output (or a carrier completion on an already-stopped
    /// scheduler) must never dispatch remaining batches from `group.queued`.
    #[test]
    fn fatal_batch_output_and_stopped_carrier_never_submit_queued_batches() {
        // Case 1: carrier arriving after scheduler stopped must not dispatch queued batches.
        let (mut sched, _pool, submitted, _out_rx) = make_scheduler();
        sched.groups[0].in_flight = 1;
        sched.groups[0].queued.push_back(carrier_batch(21));
        sched.control.take(hlse_core::serving::ControlInput::Stop);
        sched.update(carrier_batch(20), Ok(BatchOutput::default()));
        assert!(
            submitted.lock().unwrap().is_empty(),
            "stopped scheduler must never dispatch queued batches on carrier completion"
        );

        // Case 2: fatal call error in a tracked batch calls `self.fail()` and must not dispatch.
        let (mut sched, _pool, submitted, _out_rx) = make_scheduler();
        let mut failing = carrier_batch(30);
        failing.requests.push(proto::request::RequestId(1));
        sched.exec.batches.insert(BatchId(30), ((0, 0), vec![0]));
        sched.groups[0].in_flight = 1;
        sched.groups[0].queued.push_back(carrier_batch(31));
        let fatal_output = BatchOutput {
            calls: vec![CallOutput {
                status: CallStatus::Error,
                error_code: Some(ErrorCode::InvariantViolation),
                error_message: Some("fatal worker invariant".to_owned()),
                tokens: Vec::new(),
                committed: 0,
                token_logprobs: Vec::new(),
                prompt_logprobs: Vec::new(),
                media_output: None,
            }],
            timing: TimingCounters::default(),
            ..BatchOutput::default()
        };
        sched.update(failing, Ok(fatal_output));
        assert!(sched.control.is_stopped());
        assert!(
            submitted.lock().unwrap().is_empty(),
            "fatal batch output must fail scheduler without submitting queued batches"
        );
    }

    /// Regression test: on a non-fatal tracked batch completion with another batch queued, the
    /// queued batch must be submitted to the executor BEFORE output processing emits events from
    /// the completed batch (fails if `submit_queued` is deferred until after output processing).
    #[test]
    fn queued_batch_submits_before_output_processing_emits_events() {
        struct OrderCheckingExecutor {
            submitted: Arc<Mutex<Vec<(BatchId, bool)>>>,
            out_rx: crossbeam_channel::Receiver<super::super::super::Output>,
        }
        impl Executor for OrderCheckingExecutor {
            fn submit(&self, batch: ScheduleOutput) {
                let output_already_emitted = !self.out_rx.is_empty();
                self.submitted
                    .lock()
                    .unwrap()
                    .push((batch.id, output_already_emitted));
            }

            fn map(&self, _: GroupId, _: Vec<crate::scheduler::Mapping>) {}

            fn stamp(&self, _: GroupId, _: Vec<PoolRequest>) {}
        }

        let (mut sched, _pool, _submitted, out_rx) = make_scheduler();
        let observed = Arc::new(Mutex::new(Vec::new()));
        sched.executor = Box::new(OrderCheckingExecutor {
            submitted: Arc::clone(&observed),
            out_rx: out_rx.clone(),
        });

        let mut completed = carrier_batch(40);
        completed.requests.push(proto::request::RequestId(9));
        sched.exec.batches.insert(BatchId(40), ((0, 0), vec![0]));
        sched.groups[0].in_flight = 1;
        sched.groups[0].queued.push_back(carrier_batch(41));

        // Non-fatal NumericalFault causes output processing to emit `Output::NumericalFault`.
        let non_fatal_output = BatchOutput {
            calls: vec![CallOutput {
                status: CallStatus::Error,
                error_code: Some(ErrorCode::NumericalFault),
                error_message: Some("nan logits".to_owned()),
                tokens: Vec::new(),
                committed: 0,
                token_logprobs: Vec::new(),
                prompt_logprobs: Vec::new(),
                media_output: None,
            }],
            timing: TimingCounters::default(),
            ..BatchOutput::default()
        };
        sched.update(completed, Ok(non_fatal_output));

        let submissions = observed.lock().unwrap();
        assert_eq!(submissions.len(), 1);
        assert_eq!(submissions[0].0, BatchId(41));
        assert!(
            !submissions[0].1,
            "queued batch must be submitted BEFORE output processing emits events from the \
             completed batch"
        );
        // Output processing still ran afterwards and emitted the NumericalFault event.
        assert!(matches!(
            out_rx.try_recv(),
            Ok(super::super::super::Output::NumericalFault(BatchId(40), ref reqs))
                if reqs == &[proto::request::RequestId(9)]
        ));
    }

    /// Verifies that a queued batch sharing a request with the completing batch is NOT submitted
    /// before output processing / `finish_launch` (preserving A4 restate ordering), whereas an
    /// independent queued batch still submits early before output events are emitted.
    #[test]
    fn dependent_queued_batch_waits_for_finish_launch_while_independent_submits_early() {
        struct OrderCheckingExecutor {
            submitted: Arc<Mutex<Vec<(BatchId, bool)>>>,
            out_rx: crossbeam_channel::Receiver<super::super::super::Output>,
        }
        impl Executor for OrderCheckingExecutor {
            fn submit(&self, batch: ScheduleOutput) {
                let output_already_emitted = !self.out_rx.is_empty();
                self.submitted
                    .lock()
                    .unwrap()
                    .push((batch.id, output_already_emitted));
            }

            fn map(&self, _: GroupId, _: Vec<crate::scheduler::Mapping>) {}

            fn stamp(&self, _: GroupId, _: Vec<PoolRequest>) {}
        }

        let (mut sched, _pool, _submitted, out_rx) = make_scheduler();
        let observed = Arc::new(Mutex::new(Vec::new()));
        sched.executor = Box::new(OrderCheckingExecutor {
            submitted: Arc::clone(&observed),
            out_rx: out_rx.clone(),
        });

        let mut completed = carrier_batch(50);
        completed.requests.push(proto::request::RequestId(9));
        sched.exec.batches.insert(BatchId(50), ((0, 0), vec![0]));
        sched.groups[0].in_flight = 1;

        // Dependent queued batch contains the same request (RequestId(9)) as the completing batch.
        let mut dependent = carrier_batch(51);
        dependent.requests.push(proto::request::RequestId(9));
        sched.groups[0].queued.push_back(dependent);

        let non_fatal_output = BatchOutput {
            calls: vec![CallOutput {
                status: CallStatus::Error,
                error_code: Some(ErrorCode::NumericalFault),
                error_message: Some("nan logits".to_owned()),
                tokens: Vec::new(),
                committed: 0,
                token_logprobs: Vec::new(),
                prompt_logprobs: Vec::new(),
                media_output: None,
            }],
            timing: TimingCounters::default(),
            ..BatchOutput::default()
        };
        sched.update(completed, Ok(non_fatal_output));

        let submissions = observed.lock().unwrap();
        assert_eq!(submissions.len(), 1);
        assert_eq!(submissions[0].0, BatchId(51));
        assert!(
            submissions[0].1,
            "queued batch overlapping the landing request MUST wait until after output processing \
             and finish_launch so invariant A4 restate sees settled state"
        );
    }

    fn test_generation_request(
        request_id: proto::request::RequestId,
        prompt_token_ids: Vec<u32>,
        max_und_tokens: usize,
    ) -> proto::request::GenerationRequest {
        proto::request::GenerationRequest {
            request_id,
            trace: Default::default(),
            prompt_token_ids,
            multimodal_inputs: proto::request::MultimodalInputs::default(),
            sampling: proto::request::SamplingParams::default(),
            max_und_tokens,
            priority: 0,
            cache: proto::request::CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        }
    }

    /// Regression test: `Scheduler::end(_, End::Failed)` must never silently mask a serving
    /// machine failure behind a non-error terminal such as `Finished { Completed }`, and
    /// `End::Completed` emits `Finished { Completed }` cleanly.
    #[test]
    fn end_never_masks_failed_behind_completed_and_handles_completed_cleanly() {
        use super::{End, Entry, Event, FinishReason, RequestId};

        let (mut sched, _pool, _submitted, out_rx) = make_scheduler();
        let now = sched.clock.now();

        let id_failed = RequestId(41);
        let mut entry_failed = Entry::new(
            test_generation_request(id_failed, vec![1, 2], 1),
            1,
            now,
            8,
            false,
        );
        entry_failed.delivery.terminal = Some(Event::Finished {
            reason: FinishReason::Completed,
            stop_reason: None,
            prompt_tokens: 0,
            completion_tokens: 0,
        });
        sched.requests.insert(id_failed, entry_failed);
        sched.end(id_failed, End::Failed);

        let emitted: Vec<Event> = out_rx
            .try_iter()
            .filter_map(|output| match output {
                crate::scheduler::Output::Events(events) => Some(events),
                _ => None,
            })
            .flatten()
            .filter_map(|(req, event)| (req == id_failed).then_some(event))
            .collect();
        assert!(
            emitted
                .iter()
                .any(|event| matches!(event, Event::Error { .. })),
            "End::Failed must emit Event::Error even if a Completed terminal was set: {emitted:?}"
        );
        assert!(
            matches!(
                emitted.last(),
                Some(Event::Finished {
                    reason: FinishReason::Error,
                    ..
                })
            ),
            "End::Failed must finish with FinishReason::Error: {emitted:?}"
        );

        let id_done = RequestId(42);
        let entry_done = Entry::new(
            test_generation_request(id_done, vec![1, 2], 0),
            1,
            now,
            8,
            false,
        );
        sched.requests.insert(id_done, entry_done);
        sched.end(id_done, End::Completed);

        let emitted_done: Vec<Event> = out_rx
            .try_iter()
            .filter_map(|output| match output {
                crate::scheduler::Output::Events(events) => Some(events),
                _ => None,
            })
            .flatten()
            .filter_map(|(req, event)| (req == id_done).then_some(event))
            .collect();
        assert!(
            matches!(
                emitted_done.as_slice(),
                [Event::Finished {
                    reason: FinishReason::Completed,
                    stop_reason: None,
                    prompt_tokens: 0,
                    completion_tokens: 0,
                }]
            ),
            "End::Completed must emit Finished::Completed cleanly: {emitted_done:?}"
        );
    }

    /// Regression test: if the final call of a media request returns `CallStatus::Ok` without a
    /// `media_output`, `media_landed` must return `MediaCallOutcome::Failed` and record an
    /// `Event::Error` terminal rather than silently succeeding.
    #[test]
    fn final_media_call_without_artifact_fails_explicitly() {
        use super::{Entry, Event, RequestId};
        use crate::batch::MediaRow;
        use crate::scheduler::media::{MediaCallOutcome, MediaWork};
        use hlse::request::Media;

        let (mut sched, _pool, _submitted, _out_rx) = make_scheduler();
        let id = RequestId(99);
        let mut entry = Entry::new(
            test_generation_request(id, vec![0, 1], 0),
            1,
            sched.clock.now(),
            8,
            false,
        );
        entry.media = Some(Box::new(MediaWork::new(
            Arc::new(Media::default()),
            Vec::new(),
            vec![0, 1],
            sched.clock.now(),
        )));
        sched.requests.insert(id, entry);

        let batch = ScheduleOutput {
            id: BatchId(77),
            group: GroupId(0),
            function: "splice".into(),
            kernels: 1,
            schedule: 1,
            revision: 0,
            copy_budget: 0,
            shape: Shape {
                function: "splice".into(),
                mode: StepMode::HOST,
                rows: 1,
                tokens: 0,
                extent: BatchExtent::None,
            },
            requests: vec![id],
            columns: Columns::default(),
            media: vec![MediaRow {
                request: id,
                slot: 0,
                conditioning: Vec::new(),
                media: Vec::new(),
                step: 0,
                steps: 0,
                seed: 0,
                width: 0,
                height: 0,
                frames: 0,
                rounds: 0,
                unit: 0,
                rank: None,
                results: Vec::new(),
                reads: 0,
                record: Some(Arc::new(Media::default())),
                call: 1,
                calls: 2,
            }],
            new_slots: Vec::new(),
        };
        let call = CallOutput {
            status: CallStatus::Ok,
            error_code: None,
            error_message: None,
            tokens: Vec::new(),
            committed: 1,
            token_logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
            media_output: None,
        };

        let outcome = sched.media_landed(&batch, 0, id, &call);
        assert_eq!(outcome, MediaCallOutcome::Failed);
        let terminal = sched.requests.get(&id).unwrap().delivery.terminal.as_ref();
        assert!(
            matches!(
                terminal,
                Some(Event::Error { message }) if message.contains("without producing a media artifact")
            ),
            "expected descriptive Event::Error terminal, got {terminal:?}"
        );
    }

    /// Regression test: multi-token ingest (`prefill`) batches and single-token decode batches
    /// completing through `Scheduler::update` must never pollute `spec_verify_*` counters; only
    /// device-progress verification rows carrying drafts after their first input token count.
    #[test]
    fn update_counts_speculation_only_for_progress_verification_rows() {
        use std::sync::atomic::Ordering;

        use proto::report::live;
        use service::AtomicPage;

        let (mut sched, _pool, _submitted, _out_rx) = make_scheduler();
        let page = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
        let reader = AtomicPage::open(&page.descriptor().unwrap(), live::SLOTS).unwrap();
        sched.set_live_page(Arc::clone(&page));

        let make_batch = |id: u64,
                          function: &'static str,
                          mode: StepMode,
                          row_tokens: &[usize]|
         -> ScheduleOutput {
            let mut query_offsets = Vec::with_capacity(row_tokens.len() + 1);
            query_offsets.push(0);
            let mut calls = Vec::with_capacity(row_tokens.len());
            let mut requests = Vec::with_capacity(row_tokens.len());
            let mut total = 0usize;
            for (idx, &len) in row_tokens.iter().enumerate() {
                total += len;
                query_offsets.push(total as i32);
                calls.push(crate::batch::Row {
                    slot: idx as u32,
                    function: Cow::Borrowed(function),
                    cache_group: 0,
                    rows: idx as u32..(idx + 1) as u32,
                });
                requests.push(proto::request::RequestId((idx + 1) as u64));
            }
            ScheduleOutput {
                id: BatchId(id),
                group: GroupId(0),
                function: Cow::Borrowed(function),
                kernels: 1,
                schedule: 1,
                revision: 1,
                copy_budget: 0,
                shape: Shape {
                    function: Cow::Borrowed(function),
                    mode,
                    rows: row_tokens.len() as u32,
                    tokens: total as u32,
                    extent: BatchExtent::None,
                },
                requests,
                columns: Columns {
                    rows: crate::batch::Rows {
                        calls,
                        query_offsets,
                        ..crate::batch::Rows::default()
                    },
                    input_ids: (0..total as i32).collect(),
                    ..Columns::default()
                },
                media: Vec::new(),
                new_slots: Vec::new(),
            }
        };
        let ok_call = |tokens: Vec<u32>| CallOutput {
            status: CallStatus::Ok,
            error_code: None,
            error_message: None,
            committed: tokens.len() as u32,
            tokens,
            token_logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
            media_output: None,
        };
        let run_batch = |sched: &mut Scheduler, batch: ScheduleOutput, calls: Vec<CallOutput>| {
            let positions: Vec<usize> = (0..batch.requests.len()).collect();
            sched.groups[0].in_flight += 1;
            sched
                .exec
                .batches
                .insert(batch.id, ((0, batch.id.0 as usize), positions));
            sched.update(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            );
        };

        // 1. Multi-token chunked prefill write (no token committed) and final prefill (18 prompt
        //    tokens, 1 token committed) must NOT increment any speculation counter.
        run_batch(
            &mut sched,
            make_batch(1, "prefill", StepMode::PREFILL_WRITE, &[16]),
            vec![ok_call(Vec::new())],
        );
        run_batch(
            &mut sched,
            make_batch(2, "prefill", StepMode::PREFILL_GREEDY, &[18]),
            vec![ok_call(vec![42])],
        );
        run_batch(
            &mut sched,
            make_batch(3, "prefill", StepMode::PREFILL_OUTPUT, &[12]),
            vec![ok_call(vec![43])],
        );
        run_batch(
            &mut sched,
            make_batch(4, "prefill", StepMode::PREFILL_SCORED, &[10]),
            vec![ok_call(vec![44])],
        );

        // 2. Plain 1-token decode rows must NOT increment any speculation counter.
        run_batch(
            &mut sched,
            make_batch(5, "decode", StepMode::DECODE_GREEDY, &[1, 1]),
            vec![ok_call(vec![50]), ok_call(vec![51])],
        );
        run_batch(
            &mut sched,
            make_batch(6, "decode", StepMode::DECODE_SAMPLED, &[1]),
            vec![ok_call(vec![52])],
        );

        assert!(
            sched.obs.stats.worker_forward_stats.is_none(),
            "prefill and plain decode batches must not create spec_verify forward stats"
        );
        assert_eq!(reader.load(live::SPEC_VERIFY_ROWS, Ordering::Acquire), 0);
        assert_eq!(
            reader.load(live::SPEC_VERIFY_DRAFT_TOKENS, Ordering::Acquire),
            0
        );
        assert_eq!(
            reader.load(live::SPEC_VERIFY_ACCEPTED_TOKENS, Ordering::Acquire),
            0
        );
        assert_eq!(
            reader.load(live::SPEC_VERIFY_COMMITTED_TOKENS, Ordering::Acquire),
            0
        );

        // 3. Mixed progress verify batch: row 0 is a plain 1-token decode (0 drafts), row 1
        //    verifies 4 drafts (5 tokens) with 3 accepted + 1 bonus = 4 committed.
        run_batch(
            &mut sched,
            make_batch(7, "verify", StepMode::DECODE_GREEDY, &[1, 5]),
            vec![ok_call(vec![60]), ok_call(vec![61, 62, 63, 64])],
        );
        // 4. Sampled verification batch with 3 drafts (4 tokens), 1 accepted + 1 bonus = 2 committed.
        run_batch(
            &mut sched,
            make_batch(8, "verify", StepMode::DECODE_SAMPLED, &[4]),
            vec![ok_call(vec![70, 71])],
        );

        let fwd = sched
            .obs
            .stats
            .worker_forward_stats
            .as_ref()
            .expect("verify batches must populate worker_forward_stats");
        assert_eq!(fwd.spec_verify_rows, 2);
        assert_eq!(fwd.spec_verify_draft_tokens, 7);
        assert_eq!(fwd.spec_verify_accepted_tokens, 4);
        assert_eq!(fwd.spec_verify_rejected_tokens, 3);
        assert_eq!(fwd.spec_verify_committed_tokens, 6);
        assert_eq!(reader.load(live::SPEC_VERIFY_ROWS, Ordering::Acquire), 2);
        assert_eq!(
            reader.load(live::SPEC_VERIFY_DRAFT_TOKENS, Ordering::Acquire),
            7
        );
        assert_eq!(
            reader.load(live::SPEC_VERIFY_ACCEPTED_TOKENS, Ordering::Acquire),
            4
        );
        assert_eq!(
            reader.load(live::SPEC_VERIFY_COMMITTED_TOKENS, Ordering::Acquire),
            6
        );
    }

    /// Regression for missing trailing block on a queued speculative step after
    /// `FinishReason::Length`: when speculative `step 1` (`bound = 4`, `9..13`) lands committing
    /// fewer tokens than its bound (`3 < 4`, `computed = 12`) AND reaches `max_tokens`
    /// (`FinishReason::Length`), `Contexts::commit` pulls already-queued `step 2` (`13..17`,
    /// crossing block 1 at pos 16) back to `12..16` and releases block 1 while `Serving::end`
    /// marks `entry.ended = Some(Length)` (so `Serving::view()` returns `None`).
    /// `Scheduler::restate` must read `RequestRecord::computed()` (`12`) rather than falling back
    /// to stale `row.base` (`13`), rewriting `step 2`'s positions off released block 1.
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "unit test drives Serving::dispatch directly without a schedule package"
    )]
    fn restate_uses_record_computed_after_length_end_releases_trailing_block() {
        use std::collections::BTreeMap;
        use std::num::NonZeroU32;

        use hlse_core::contexts::{ContextDecl, Kind, NewRequest};
        use hlse_core::key::Key;
        use hlse_core::machine::Machine;
        use hlse_core::requests::Stop;
        use hlse_core::scheduler::Budget;
        use hlse_core::serving::{
            Arrival, Input as ServingInput, LaunchRow, Output as ServingOutput, RowOutcome,
            Serving, ServingConfig,
        };

        let (mut sched, _pool, _submitted, _out_rx) = make_scheduler();
        let id = proto::request::RequestId(77);
        let prompt: Vec<u32> = (1..=9).collect();
        sched.requests.insert(
            id,
            super::Entry::new(
                test_generation_request(id, prompt.clone(), 4),
                1,
                sched.clock.now(),
                16,
                false,
            ),
        );

        let mut serving = Serving::try_new(ServingConfig {
            groups: 1,
            budget: Budget {
                tokens: 64,
                requests: 8,
                queue_depth: 2,
                call_window: 2,
            },
            stall: 1000,
            block_size: 16,
            max_len: 64,
            max_bound: 16,
            decls: vec![ContextDecl::new("kv", Kind::Append, 0, false)],
            snapshots: Vec::new(),
            computation: Key([1; 32]),
        })
        .expect("valid serving config");

        let drain_serving = |s: &mut Serving| {
            let mut out = Vec::new();
            while let Some(item) = s.next() {
                out.push(item);
            }
            out
        };
        let dispatch_one = |s: &mut Serving, tokens: u32| {
            s.dispatch(|requests, groups| {
                let Some((group, _)) = groups.split().into_iter().next() else {
                    return Vec::new();
                };
                let work = requests
                    .split()
                    .into_iter()
                    .map(|(pick, _)| (pick, NonZeroU32::new(tokens).expect("non-zero tokens")))
                    .collect();
                vec![(group, work)]
            });
        };

        serving.take(ServingInput::Arrived(Arrival {
            request: id,
            seed: 0,
            stop: Stop {
                max_tokens: 4,
                min_tokens: 0,
                eos: vec![999],
                ignore_eos: false,
            },
            context: NewRequest {
                home: 0,
                prompt,
                inputs: Vec::new(),
                salt: Vec::new(),
                skip_reading_prefix_cache: false,
                no_write: false,
                chain: None,
            },
            continues: false,
            import: None,
        }));
        for item in drain_serving(&mut serving) {
            if let ServingOutput::Next(n) = item {
                serving.take(n.answer(Some((0, 9))));
            }
        }
        let _ = drain_serving(&mut serving);

        // Prefill step (0..9) -> emits token 1 (`computed = 9, gen = 1`).
        dispatch_one(&mut serving, 9);
        let mut prefill_launch = None;
        for item in drain_serving(&mut serving) {
            match item {
                ServingOutput::Grow(g) => {
                    serving.take(g.placed());
                    for post in drain_serving(&mut serving) {
                        match post {
                            ServingOutput::Launch(l) => prefill_launch = Some(l),
                            ServingOutput::Next(n) => serving.take(n.answer(Some((1, 4)))),
                            _ => {}
                        }
                    }
                }
                ServingOutput::Launch(l) => prefill_launch = Some(l),
                ServingOutput::Next(n) => serving.take(n.answer(Some((1, 4)))),
                _ => {}
            }
        }
        let prefill_launch = prefill_launch.expect("prefill launch");
        serving.take(prefill_launch.finished(vec![RowOutcome::Done {
            tokens: vec![101],
            named: BTreeMap::new(),
        }]));
        for item in drain_serving(&mut serving) {
            if let ServingOutput::Next(n) = item {
                serving.take(n.answer(Some((1, 4))));
            }
        }

        // Launch speculative verify step 1 (`base = 9, bound = 4`, `9..13`).
        dispatch_one(&mut serving, 4);
        let mut step1_launch = None;
        for item in drain_serving(&mut serving) {
            match item {
                ServingOutput::Grow(g) => {
                    serving.take(g.placed());
                    for post in drain_serving(&mut serving) {
                        match post {
                            ServingOutput::Launch(l) => step1_launch = Some(l),
                            ServingOutput::Next(n) => serving.take(n.answer(Some((1, 4)))),
                            _ => {}
                        }
                    }
                }
                ServingOutput::Launch(l) => step1_launch = Some(l),
                ServingOutput::Next(n) => serving.take(n.answer(Some((1, 4)))),
                _ => {}
            }
        }
        let step1_launch = step1_launch.expect("verify step 1 launch");
        for item in drain_serving(&mut serving) {
            if let ServingOutput::Next(n) = item {
                serving.take(n.answer(Some((1, 4))));
            }
        }

        // Launch pipelined verify step 2 (`base = 13, bound = 4`, `13..17`, crossing block 1 at
        // pos 16) while step 1 is still in flight.
        dispatch_one(&mut serving, 4);
        let mut step2_launch = None;
        for item in drain_serving(&mut serving) {
            match item {
                ServingOutput::Grow(g) => {
                    serving.take(g.placed());
                    for post in drain_serving(&mut serving) {
                        if let ServingOutput::Launch(l) = post {
                            step2_launch = Some(l);
                        }
                    }
                }
                ServingOutput::Launch(l) => step2_launch = Some(l),
                _ => {}
            }
        }
        let step2_launch = step2_launch.expect("verify step 2 launch");
        let step2_num = step2_launch.step();
        let step2_row: LaunchRow = step2_launch.rows()[0].clone();
        assert_eq!(step2_row.base, 13);
        assert_eq!(step2_row.bound, 4);

        // Step 1 finishes rejecting 1 draft (`tokens.len() == 3 < 4`) AND hitting `max_tokens = 4`
        // (`FinishReason::Length`): `Contexts::commit` releases block 1 `(0, 1)` and `Serving::end`
        // marks `entry.ended = Some(Length)` so `serving.view(id)` becomes `None`.
        serving.take(step1_launch.finished(vec![RowOutcome::Done {
            tokens: vec![102, 103, 104],
            named: BTreeMap::new(),
        }]));
        let step1_outs = drain_serving(&mut serving);
        assert!(
            step1_outs
                .iter()
                .any(|o| matches!(o, ServingOutput::Release(r) if r.cells().contains(&(0, 1)))),
            "step 1 ending with 3 < 4 committed tokens must release trailing block 1: {step1_outs:?}"
        );
        assert!(
            serving.view(id).is_none(),
            "ended request must return None from Serving::view()"
        );
        assert_eq!(
            serving.requests().get(id).map(|r| r.computed()),
            Some(12),
            "RequestRecord::computed() must retain exact committed position 12 until Forget"
        );

        sched.serving = serving;
        let mut batch = ScheduleOutput {
            id: BatchId(99),
            group: GroupId(0),
            function: Cow::Borrowed("verify"),
            kernels: 1,
            schedule: 1,
            revision: 1,
            copy_budget: 0,
            shape: Shape {
                function: Cow::Borrowed("verify"),
                mode: StepMode::DECODE_GREEDY,
                rows: 1,
                tokens: 4,
                extent: BatchExtent::None,
            },
            requests: vec![id],
            columns: Columns {
                rows: crate::batch::Rows {
                    calls: vec![crate::batch::Row {
                        slot: 0,
                        function: Cow::Borrowed("verify"),
                        cache_group: 0,
                        rows: 0..1,
                    }],
                    query_offsets: vec![0, 4],
                    cache_positions: vec![13, 14, 15, 16],
                    positions: vec![13, 14, 15, 16],
                    seq_lens: vec![17],
                    ..crate::batch::Rows::default()
                },
                input_ids: vec![0, 1, 2, 3],
                draws: vec![crate::batch::philox::DrawAddress {
                    key: 1,
                    position: 17,
                }],
                ..Columns::default()
            },
            media: Vec::new(),
            new_slots: Vec::new(),
        };

        sched.restate(&mut batch, step2_num, &[step2_row]);

        assert_eq!(
            batch.columns.rows.cache_positions,
            vec![12, 13, 14, 15],
            "restate must pull queued post-end verify step off released block 1 (pos 16)"
        );
        assert_eq!(batch.columns.rows.positions, vec![12, 13, 14, 15]);
        assert_eq!(batch.columns.rows.seq_lens, vec![16]);
        assert_eq!(batch.columns.draws[0].position, 16);
    }

    /// Regression for `commit.rs:1287` writing a read-only published block on a queued speculative
    /// verify step after `End::Stopped` (`max_tokens` / EOS hit before the last committed token):
    /// when `step 1` commits `m = 8` (`block_size = 4`, filling & publishing block 1 `4..8`
    /// read-only AND rejecting 1 draft to release block 3 `12..16`), while `max_tokens` stops at
    /// `stop_idx = 1` (`Requests::rec_pos = 7`, inside read-only block 1), `Scheduler::restate`
    /// must read `Serving::committed()` (`8`) — NOT `Requests::rec_pos` (`7`, read-only block 1)
    /// and NOT stale `row.base` (`9`, released block 3 at pos 12) — placing `step 2` on `[8..12)`.
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "unit test drives Serving::dispatch directly without a schedule package"
    )]
    fn restate_uses_context_committed_after_stop_truncation_avoids_published_readonly_block() {
        use std::collections::BTreeMap;
        use std::num::NonZeroU32;

        use hlse_core::contexts::{ContextDecl, Kind, NewRequest};
        use hlse_core::key::Key;
        use hlse_core::machine::Machine;
        use hlse_core::requests::Stop;
        use hlse_core::scheduler::Budget;
        use hlse_core::serving::{
            Arrival, Input as ServingInput, LaunchRow, Output as ServingOutput, RowOutcome,
            Serving, ServingConfig,
        };

        let (mut sched, _pool, _submitted, _out_rx) = make_scheduler();
        let id = proto::request::RequestId(78);
        let prompt: Vec<u32> = (1..=5).collect();
        sched.requests.insert(
            id,
            super::Entry::new(
                test_generation_request(id, prompt.clone(), 3),
                1,
                sched.clock.now(),
                4,
                false,
            ),
        );

        let mut serving = Serving::try_new(ServingConfig {
            groups: 1,
            budget: Budget {
                tokens: 64,
                requests: 8,
                queue_depth: 2,
                call_window: 2,
            },
            stall: 1000,
            block_size: 4,
            max_len: 64,
            max_bound: 16,
            decls: vec![ContextDecl::new("kv", Kind::Append, 0, false)],
            snapshots: Vec::new(),
            computation: Key([2; 32]),
        })
        .expect("valid serving config");

        let drain_serving = |s: &mut Serving| {
            let mut out = Vec::new();
            while let Some(item) = s.next() {
                out.push(item);
            }
            out
        };
        let dispatch_one = |s: &mut Serving, tokens: u32| {
            s.dispatch(|requests, groups| {
                let Some((group, _)) = groups.split().into_iter().next() else {
                    return Vec::new();
                };
                let work = requests
                    .split()
                    .into_iter()
                    .map(|(pick, _)| (pick, NonZeroU32::new(tokens).expect("non-zero tokens")))
                    .collect();
                vec![(group, work)]
            });
        };

        serving.take(ServingInput::Arrived(Arrival {
            request: id,
            seed: 0,
            stop: Stop {
                max_tokens: 3,
                min_tokens: 0,
                eos: vec![999],
                ignore_eos: false,
            },
            context: NewRequest {
                home: 0,
                prompt,
                inputs: Vec::new(),
                salt: Vec::new(),
                skip_reading_prefix_cache: false,
                no_write: false,
                chain: None,
            },
            continues: false,
            import: None,
        }));
        for item in drain_serving(&mut serving) {
            if let ServingOutput::Next(n) = item {
                serving.take(n.answer(Some((0, 5))));
            }
        }
        let _ = drain_serving(&mut serving);

        // Prefill (0..5) -> emits gen #1 (`computed = 5`).
        dispatch_one(&mut serving, 5);
        let mut prefill_launch = None;
        for item in drain_serving(&mut serving) {
            match item {
                ServingOutput::Grow(g) => {
                    serving.take(g.placed());
                    for post in drain_serving(&mut serving) {
                        match post {
                            ServingOutput::Launch(l) => prefill_launch = Some(l),
                            ServingOutput::Next(n) => serving.take(n.answer(Some((1, 4)))),
                            _ => {}
                        }
                    }
                }
                ServingOutput::Launch(l) => prefill_launch = Some(l),
                ServingOutput::Next(n) => serving.take(n.answer(Some((1, 4)))),
                _ => {}
            }
        }
        let prefill_launch = prefill_launch.expect("prefill launch");
        serving.take(prefill_launch.finished(vec![RowOutcome::Done {
            tokens: vec![101],
            named: BTreeMap::new(),
        }]));
        for item in drain_serving(&mut serving) {
            if let ServingOutput::Next(n) = item {
                serving.take(n.answer(Some((1, 4))));
            }
        }

        // Speculative verify step 1 (`base = 5, bound = 4`, `5..9`).
        dispatch_one(&mut serving, 4);
        let mut step1_launch = None;
        for item in drain_serving(&mut serving) {
            match item {
                ServingOutput::Grow(g) => {
                    serving.take(g.placed());
                    for post in drain_serving(&mut serving) {
                        match post {
                            ServingOutput::Launch(l) => step1_launch = Some(l),
                            ServingOutput::Next(n) => serving.take(n.answer(Some((1, 4)))),
                            _ => {}
                        }
                    }
                }
                ServingOutput::Launch(l) => step1_launch = Some(l),
                ServingOutput::Next(n) => serving.take(n.answer(Some((1, 4)))),
                _ => {}
            }
        }
        let step1_launch = step1_launch.expect("verify step 1 launch");
        for item in drain_serving(&mut serving) {
            if let ServingOutput::Next(n) = item {
                serving.take(n.answer(Some((1, 4))));
            }
        }

        // Pipelined verify step 2 (`base = 9, bound = 4`, `9..13`, crossing block 3 at pos 12).
        dispatch_one(&mut serving, 4);
        let mut step2_launch = None;
        for item in drain_serving(&mut serving) {
            match item {
                ServingOutput::Grow(g) => {
                    serving.take(g.placed());
                    for post in drain_serving(&mut serving) {
                        if let ServingOutput::Launch(l) = post {
                            step2_launch = Some(l);
                        }
                    }
                }
                ServingOutput::Launch(l) => step2_launch = Some(l),
                _ => {}
            }
        }
        let step2_launch = step2_launch.expect("verify step 2 launch");
        let step2_num = step2_launch.step();
        let step2_row: LaunchRow = step2_launch.rows()[0].clone();
        assert_eq!(step2_row.base, 9);
        assert_eq!(step2_row.bound, 4);

        // Step 1 commits 3 tokens (`5..8`, `m = 8`):
        // - publishes block 1 (`4..8`) read-only,
        // - releases trailing block 3 (`12..16`),
        // - hits `max_tokens = 3` on `stop_idx = 1` -> `Requests::rec_pos = 7` (inside read-only
        //   block 1!).
        serving.take(step1_launch.finished(vec![RowOutcome::Done {
            tokens: vec![102, 103, 104],
            named: BTreeMap::new(),
        }]));
        let step1_outs = drain_serving(&mut serving);
        assert!(
            step1_outs.iter().any(|o| matches!(
                o,
                ServingOutput::Publish(p) if p.blocks().iter().any(|&(c, k, _)| c == 0 && k == 1)
            )),
            "step 1 must publish filled block 1 read-only: {step1_outs:?}"
        );
        assert!(
            step1_outs
                .iter()
                .any(|o| matches!(o, ServingOutput::Release(r) if r.cells().contains(&(0, 3)))),
            "step 1 rejecting 1 draft must release trailing block 3: {step1_outs:?}"
        );
        assert_eq!(serving.requests().get(id).map(|r| r.computed()), Some(7));
        assert_eq!(serving.committed(id), Some(8));

        sched.serving = serving;
        let mut batch = ScheduleOutput {
            id: BatchId(100),
            group: GroupId(0),
            function: Cow::Borrowed("verify"),
            kernels: 1,
            schedule: 1,
            revision: 1,
            copy_budget: 0,
            shape: Shape {
                function: Cow::Borrowed("verify"),
                mode: StepMode::DECODE_GREEDY,
                rows: 1,
                tokens: 4,
                extent: BatchExtent::None,
            },
            requests: vec![id],
            columns: Columns {
                rows: crate::batch::Rows {
                    calls: vec![crate::batch::Row {
                        slot: 0,
                        function: Cow::Borrowed("verify"),
                        cache_group: 0,
                        rows: 0..1,
                    }],
                    query_offsets: vec![0, 4],
                    cache_positions: vec![9, 10, 11, 12],
                    positions: vec![9, 10, 11, 12],
                    seq_lens: vec![13],
                    ..crate::batch::Rows::default()
                },
                input_ids: vec![0, 1, 2, 3],
                draws: vec![crate::batch::philox::DrawAddress {
                    key: 1,
                    position: 13,
                }],
                ..Columns::default()
            },
            media: Vec::new(),
            new_slots: Vec::new(),
        };

        sched.restate(&mut batch, step2_num, &[step2_row]);

        assert_eq!(
            batch.columns.rows.cache_positions,
            vec![8, 9, 10, 11],
            "restate must place queued post-stop verify step on writable block 2 [8..12), \
             neither read-only block 1 (pos 7) nor released block 3 (pos 12)"
        );
        assert_eq!(batch.columns.rows.positions, vec![8, 9, 10, 11]);
        assert_eq!(batch.columns.rows.seq_lens, vec![12]);
        assert_eq!(batch.columns.draws[0].position, 12);
    }

    fn answer_pool(pool: &mut QueuePair) {
        use storage::runtime::{Completion, Request as PoolReq, RequestId as PoolReqId};
        let mut raw = Vec::new();
        let mut reply = Vec::new();
        let mut respond = |pool: &mut QueuePair, id: PoolReqId, comp: Completion| {
            reply.clear();
            comp.encode(id, &mut reply);
            assert!(pool.complete(&reply).unwrap());
        };
        while pool.next_request(&mut raw).unwrap() {
            let (id, req) = PoolReq::decode(&raw).unwrap();
            match req {
                PoolReq::Attach { .. } => {
                    respond(pool, id, Completion::Attached { slot: 0 });
                }
                PoolReq::Take { .. } => {
                    respond(pool, id, Completion::Taken { blocks: Vec::new() });
                }
                PoolReq::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        respond(
                            pool,
                            id,
                            Completion::Place {
                                owner,
                                through,
                                blocks: Vec::new(),
                            },
                        );
                    }
                }
                PoolReq::Commit { .. } => {
                    respond(pool, id, Completion::Committed);
                }
                PoolReq::List => {
                    respond(pool, id, Completion::Listing { keys: Vec::new() });
                }
                PoolReq::Release { .. } | PoolReq::Detach { .. } | PoolReq::Evict { .. } => {
                    respond(pool, id, Completion::Done);
                }
                _ => {}
            }
        }
    }

    fn step_until_batch(
        sched: &mut Scheduler,
        pool: &mut QueuePair,
        submitted: &Arc<Mutex<Vec<ScheduleOutput>>>,
    ) -> ScheduleOutput {
        for _ in 0..16 {
            answer_pool(pool);
            sched.step();
            answer_pool(pool);
            if !submitted.lock().unwrap().is_empty() {
                return submitted.lock().unwrap().remove(0);
            }
        }
        panic!("scheduler did not submit a batch");
    }

    fn ok_token_output(token: u32) -> BatchOutput {
        BatchOutput {
            calls: vec![CallOutput {
                status: CallStatus::Ok,
                tokens: vec![token],
                committed: 1,
                token_logprobs: Vec::new(),
                prompt_logprobs: Vec::new(),
                error_code: None,
                error_message: None,
                media_output: None,
            }],
            timing: TimingCounters::default(),
            ..BatchOutput::default()
        }
    }

    fn make_sampled_scheduler() -> SchedulerHarness {
        let (mut sched, pool, submitted, out_rx) = make_scheduler();
        sched.groups[0].capacity.eos_token_ids = vec![0];
        sched.groups[0].capacity.buckets = CapturedShapes::from(vec![
            Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
            Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
            Shape::decode(16, true),
            Shape::decode(16, false),
        ]);
        sched.served_shapes = Scheduler::compute_served_shapes(&sched.groups);
        (sched, pool, submitted, out_rx)
    }

    /// End-to-end constrained decoding in `Scheduler`: compiled `json_schema` grammar produces
    /// per-step packed `columns.ban_masks` (forcing sampled step mode even at `temperature = 0.0`),
    /// advances strictly on committed tokens, bans EOS until the schema is satisfied, and unbans
    /// EOS once accepting.
    #[test]
    fn constrained_decoding_grammar_masks_every_step_and_advances_on_committed_tokens() {
        use proto::request::{Event, FinishReason, RequestId, SamplingParams};

        let (mut sched, mut pool, submitted, out_rx) = make_sampled_scheduler();
        let vocab = Arc::new(crate::grammar::VocabIndex::new(
            vec![
                b"<eos>".to_vec(),      // 0: EOS
                b"{\"ok\":".to_vec(),   // 1
                b" true}".to_vec(),     // 2
                b" false}".to_vec(),    // 3
                b" \"bad\"}".to_vec(),  // 4
                b"plain text".to_vec(), // 5
            ],
            vec![0],
        ));
        sched.set_vocab_index(vocab);

        let schema = serde_json::json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        });
        let grammar = crate::grammar::compile_json_schema(&schema).unwrap();
        let grammar_bytes = rmp_serde::to_vec(&grammar).unwrap();

        let id = RequestId(701);
        let mut req = test_generation_request(id, vec![5], 8);
        req.sampling = SamplingParams {
            temperature: 0.0,
            grammar: Some(grammar_bytes),
            ..Default::default()
        };
        sched.arrive(
            proto::request::Request::Generation(Box::new(req)),
            std::num::NonZeroU32::new(64).unwrap(),
            false,
            Vec::new(),
        );

        let is_banned =
            |mask: &[u32], tok: u32| (mask[(tok / 32) as usize] & (1u32 << (tok % 32))) != 0;

        // Step 0 (prefill): only token 1 (`{"ok":`) is unbanned; EOS (0) and others are banned.
        let b0 = step_until_batch(&mut sched, &mut pool, &submitted);
        assert_eq!(b0.shape.mode, StepMode::PREFILL_OUTPUT);
        assert_eq!(b0.columns.ban_masks.len(), 1);
        assert!(is_banned(&b0.columns.ban_masks[0], 0));
        assert!(!is_banned(&b0.columns.ban_masks[0], 1));
        assert!(is_banned(&b0.columns.ban_masks[0], 2));
        assert!(is_banned(&b0.columns.ban_masks[0], 5));
        sched.update(b0, Ok(ok_token_output(1)));

        // Step 1 (decode): only ` true}` (2) and ` false}` (3) are unbanned; `"bad"}` (4) and EOS banned.
        let b1 = step_until_batch(&mut sched, &mut pool, &submitted);
        assert_eq!(b1.shape.mode, StepMode::DECODE_SAMPLED);
        assert!(is_banned(&b1.columns.ban_masks[0], 0));
        assert!(!is_banned(&b1.columns.ban_masks[0], 2));
        assert!(!is_banned(&b1.columns.ban_masks[0], 3));
        assert!(is_banned(&b1.columns.ban_masks[0], 4));
        sched.update(b1, Ok(ok_token_output(2)));

        // Step 2 (decode): grammar is now accepting -> EOS (0) is unbanned and all non-EOS banned.
        let b2 = step_until_batch(&mut sched, &mut pool, &submitted);
        assert!(!is_banned(&b2.columns.ban_masks[0], 0));
        assert!(is_banned(&b2.columns.ban_masks[0], 1));
        assert!(is_banned(&b2.columns.ban_masks[0], 2));
        sched.update(b2, Ok(ok_token_output(0)));

        // Drain client events: emitted tokens [1, 2] then FinishReason::Eos (completion_tokens=3).
        let mut emitted = Vec::new();
        let mut finish = None;
        while let Ok(out) = out_rx.try_recv() {
            if let crate::scheduler::Output::Events(events) = out {
                for (req_id, ev) in events {
                    if req_id != id {
                        continue;
                    }
                    match ev {
                        Event::TextToken { id: tok, .. } => emitted.push(tok),
                        Event::Finished {
                            reason,
                            completion_tokens,
                            ..
                        } => finish = Some((reason, completion_tokens)),
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(emitted, vec![1, 2]);
        assert_eq!(finish, Some((FinishReason::Eos, 3)));
    }

    /// End-to-end `stop_token_ids` enforcement in `Scheduler`: stops natively via `End::Stopped`
    /// even when `ignore_eos = true`, suppresses the stop token when `include_stop_str_in_output`
    /// is false, and preserves it when `include_stop_str_in_output` is true.
    #[test]
    fn stop_token_ids_stops_natively_and_honors_include_stop_str_in_output() {
        use proto::request::{Event, FinishReason, RequestId, SamplingParams, StopReason};

        for include_stop in [false, true] {
            let (mut sched, mut pool, submitted, out_rx) = make_sampled_scheduler();
            let id = RequestId(if include_stop { 712 } else { 711 });
            let mut req = test_generation_request(id, vec![5], 8);
            req.sampling = SamplingParams {
                temperature: 0.0,
                ignore_eos: true,
                stop_token_ids: vec![42],
                include_stop_str_in_output: include_stop,
                ..Default::default()
            };
            sched.arrive(
                proto::request::Request::Generation(Box::new(req)),
                std::num::NonZeroU32::new(64).unwrap(),
                false,
                Vec::new(),
            );

            // Step 0 emits model EOS (0), which MUST be ignored because `ignore_eos = true`.
            let b0 = step_until_batch(&mut sched, &mut pool, &submitted);
            sched.update(b0, Ok(ok_token_output(0)));

            // Step 1 emits stop token 42 -> stops natively with FinishReason::Stop + StopReason::Token(42).
            let b1 = step_until_batch(&mut sched, &mut pool, &submitted);
            sched.update(b1, Ok(ok_token_output(42)));

            let mut emitted = Vec::new();
            let mut finish = None;
            while let Ok(out) = out_rx.try_recv() {
                if let crate::scheduler::Output::Events(events) = out {
                    for (req_id, ev) in events {
                        if req_id != id {
                            continue;
                        }
                        match ev {
                            Event::TextToken { id: tok, .. } => emitted.push(tok),
                            Event::Finished {
                                reason,
                                stop_reason,
                                completion_tokens,
                                ..
                            } => finish = Some((reason, stop_reason, completion_tokens)),
                            _ => {}
                        }
                    }
                }
            }
            let expected_tokens = if include_stop { vec![0, 42] } else { vec![0] };
            assert_eq!(emitted, expected_tokens, "include_stop={include_stop}");
            assert_eq!(
                finish,
                Some((FinishReason::Stop, Some(StopReason::Token(42)), 2)),
                "include_stop={include_stop}"
            );
        }
    }

    /// Regression test for constrained decoding under speculative decoding (`draft_tokens = 3`)
    /// and pipelined execution (`call_window = 2`):
    /// 1. Constrained requests wait (`holds`) for any in-flight sampling step to commit before
    ///    launching the next step so `GrammarMatcher` advances before the next `ban_masks` is built.
    /// 2. Constrained requests clamp decode/verify width to 1 token (`bound = 1`) even on a
    ///    speculating group with only `"verify"` (`stride = 4`) captured, co-scheduling cleanly
    ///    while unconstrained sibling requests continue running full `1 + drafts = 4` verify steps.
    #[test]
    fn constrained_request_clamps_speculative_verify_to_one_token_and_waits_for_in_flight_commit() {
        use proto::request::{Event, FinishReason, RequestId, SamplingParams};

        let (mut sched, mut pool, submitted, out_rx) = make_scheduler();
        sched.policy.config.draft_tokens = 3;
        sched.groups[0].capacity.call_window = 2;
        sched.groups[0].capacity.eos_token_ids = vec![0];
        sched.groups[0].capacity.functions.remove("decode");
        sched.groups[0]
            .capacity
            .functions
            .insert("verify".to_owned(), 16);
        sched.groups[0].capacity.buckets = CapturedShapes::from(vec![
            Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
            Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
            Shape::verify(16, 64, true),
            Shape::verify(16, 64, false),
        ]);
        sched.served_shapes = Scheduler::compute_served_shapes(&sched.groups);

        let vocab = Arc::new(crate::grammar::VocabIndex::new(
            vec![
                b"<eos>".to_vec(),      // 0: EOS
                b"{\"ok\":".to_vec(),   // 1
                b" true}".to_vec(),     // 2
                b" false}".to_vec(),    // 3
                b" \"bad\"}".to_vec(),  // 4
                b"plain text".to_vec(), // 5
            ],
            vec![0],
        ));
        sched.set_vocab_index(vocab);

        let schema = serde_json::json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        });
        let grammar = crate::grammar::compile_json_schema(&schema).unwrap();
        let grammar_bytes = rmp_serde::to_vec(&grammar).unwrap();

        let constrained_id = RequestId(801);
        let mut constrained_req = test_generation_request(constrained_id, vec![5], 8);
        constrained_req.sampling = SamplingParams {
            temperature: 0.0,
            grammar: Some(grammar_bytes),
            ..Default::default()
        };
        sched.arrive(
            proto::request::Request::Generation(Box::new(constrained_req)),
            std::num::NonZeroU32::new(64).unwrap(),
            false,
            Vec::new(),
        );

        let is_banned =
            |mask: &[u32], tok: u32| (mask[(tok / 32) as usize] & (1u32 << (tok % 32))) != 0;

        // Step 0 (prefill) launches; while it is in flight (even with call_window = 2), the
        // constrained request MUST NOT pipeline a second step with stale state S_0.
        let b0 = step_until_batch(&mut sched, &mut pool, &submitted);
        assert_eq!(b0.shape.mode, StepMode::PREFILL_OUTPUT);
        assert!(!is_banned(&b0.columns.ban_masks[0], 1));
        assert!(is_banned(&b0.columns.ban_masks[0], 2));
        for _ in 0..4 {
            answer_pool(&mut pool);
            sched.step();
            answer_pool(&mut pool);
        }
        assert!(
            submitted.lock().unwrap().is_empty(),
            "constrained request must hold while its sampling step is in flight (no stale-mask pipelining)"
        );
        sched.update(b0, Ok(ok_token_output(1)));

        // Step 1 (verify on speculating group): clamped to 1 token (`query_offsets = [0, 1]`),
        // with fresh S_1 mask banning token 1 (preventing `{"ok":{"ok":` repetition) and allowing
        // only ` true}` (2) / ` false}` (3).
        let b1 = step_until_batch(&mut sched, &mut pool, &submitted);
        assert_eq!(b1.function.as_ref(), "verify");
        assert_eq!(b1.shape.mode, StepMode::DECODE_SAMPLED);
        assert_eq!(
            b1.columns.rows.query_offsets,
            vec![0, 1],
            "constrained row in speculative verify batch must clamp to 1 token (bound = 1)"
        );
        assert!(is_banned(&b1.columns.ban_masks[0], 0));
        assert!(is_banned(&b1.columns.ban_masks[0], 1));
        assert!(!is_banned(&b1.columns.ban_masks[0], 2));
        assert!(!is_banned(&b1.columns.ban_masks[0], 3));
        sched.update(b1, Ok(ok_token_output(2)));

        // Step 2 (verify): still clamped to 1 token, grammar now accepting -> only EOS (0) unbanned.
        let b2 = step_until_batch(&mut sched, &mut pool, &submitted);
        assert_eq!(b2.function.as_ref(), "verify");
        assert_eq!(b2.columns.rows.query_offsets, vec![0, 1]);
        assert!(!is_banned(&b2.columns.ban_masks[0], 0));
        assert!(is_banned(&b2.columns.ban_masks[0], 2));
        sched.update(b2, Ok(ok_token_output(0)));

        // Verify exact emitted sequence [1, 2] + EOS (zero repeated tokens).
        let mut emitted = Vec::new();
        let mut finish = None;
        while let Ok(out) = out_rx.try_recv() {
            if let crate::scheduler::Output::Events(events) = out {
                for (req_id, ev) in events {
                    if req_id != constrained_id {
                        continue;
                    }
                    match ev {
                        Event::TextToken { id: tok, .. } => emitted.push(tok),
                        Event::Finished {
                            reason,
                            completion_tokens,
                            ..
                        } => finish = Some((reason, completion_tokens)),
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(emitted, vec![1, 2]);
        assert_eq!(finish, Some((FinishReason::Eos, 3)));

        // Unconstrained request on the exact same speculating scheduler still runs full 4-token verify!
        let plain_id = RequestId(802);
        let plain_req = test_generation_request(plain_id, vec![5], 8);
        sched.arrive(
            proto::request::Request::Generation(Box::new(plain_req)),
            std::num::NonZeroU32::new(64).unwrap(),
            false,
            Vec::new(),
        );
        let p0 = step_until_batch(&mut sched, &mut pool, &submitted);
        sched.update(p0, Ok(ok_token_output(5)));
        let p1 = step_until_batch(&mut sched, &mut pool, &submitted);
        assert_eq!(p1.function.as_ref(), "verify");
        assert_eq!(
            p1.columns.rows.query_offsets,
            vec![0, 4],
            "unconstrained request on the same speculating scheduler must keep full 1+drafts=4 verify width"
        );
    }
}
