//! Scheduler lifecycle delivery shell: channel replies and wall-clock deadlines backing the
//! Verus-verified [`hlse_core::serving::Control`] state machine.
//!
//! All lifecycle and drain protocol state (`paused`, `Halt`, `generation_trial`, `stopped`,
//! `states_admission`, `admission_closed`, and every drain phase/counter/deferred lend) lives
//! exclusively in [`hlse_core::serving::Control`].

use std::time::Instant;

use crossbeam_channel::Sender;
use hlse_core::Machine as _;
use hlse_core::serving::{ControlInput, ControlOutput, Input};
use proto::request::{Event, FinishReason, MigrationCause, RequestId};
use storage::runtime::{self, OwnerId};

use super::Scheduler;
use super::types::{self, Error, Output};

/// Non-protocol I/O handles and wall-clock wakeups associated with an active drain tracked inside
/// [`hlse_core::serving::Control`].
pub(super) struct DrainHandles {
    pub(super) reply: Sender<()>,
    /// One-shot reply notified as soon as `running == 0 && waiting == 0 && in_flight == 0 &&
    /// queued == 0`, even while lent KV blocks still await successor import (`Message::AwaitDrainIdle`).
    pub(super) idle_reply: Option<Sender<()>>,
    /// What a request that leaves migrates for.
    pub(super) cause: MigrationCause,
    /// Exact deadline when running requests are evicted or lent (drives event-loop wakeup).
    pub(super) deadline: Option<Instant>,
    /// Exact fallback deadline when lent requests time out (drives event-loop wakeup).
    pub(super) fallback: Option<Instant>,
}

/// Pure channel-handle shell for scheduler lifecycle boundaries (zero protocol state).
#[derive(Default)]
pub(super) struct LifecycleState {
    /// The replies owed to `Pause`/`Halt` once [`hlse_core::serving::Control`] emits
    /// [`ControlOutput::BoundaryReached`].
    pub(super) boundary: Vec<Sender<()>>,
    /// Reply channels, migration cause, and wall-clock wakeup deadlines for an active drain.
    pub(super) drain: Option<DrainHandles>,
}

impl Scheduler {
    /// Responds to `Pause` and `Halt` once paused, no group has a batch or pending move carrier
    /// in flight, and the pool answered every `Grow`. A halt is in force from this reply on.
    pub(super) fn reply_at_boundary(&mut self) {
        let groups_idle = self
            .groups
            .iter()
            .all(|group| group.in_flight == 0 && group.queued.is_empty());
        self.control
            .take(ControlInput::CheckBoundary { groups_idle });
        while let Some(out) = self.control.next() {
            if matches!(out, ControlOutput::BoundaryReached) {
                for reply in self.lifecycle.boundary.drain(..) {
                    let _ = reply.send(());
                }
            }
        }
    }

    /// Ends every waiting request of a drain: it leaves this engine as migratable for `cause`,
    /// having computed nothing here.
    pub(super) fn end_waiting(&mut self, cause: MigrationCause) {
        for id in std::mem::take(&mut self.requests.waiting) {
            self.chains.cancel(id);
            if let Some(entry) = self.remove_entry(id)
                && !entry.delivery.warm_up
            {
                if let Some(lend) = &entry.input.lend {
                    self.return_unattached_lend(lend);
                }
                self.send_unheld(id, types::migratable(cause));
            }
        }
    }

    /// `Resume`: the scheduler forms batches again and admits again; the placements it was given
    /// while paused launch their answer now.
    pub(super) fn resume(&mut self) {
        if self.handoff.has_holders() {
            let ttl = self
                .policy
                .config
                .lease
                .unwrap_or(super::serving::DEFAULT_FOLLOWER_TTL);
            self.handoff.holders_until = Some(self.clock.now() + ttl);
        }
        self.control.take(ControlInput::Resume);
        let mut deferred_places = Vec::new();
        while let Some(out) = self.control.next() {
            match out {
                ControlOutput::SetAdmission { open } => {
                    self.pair.submit(runtime::Request::Admission { open });
                }
                ControlOutput::RefuseDeferredLend(lend) => {
                    self.take(lend.refused());
                }
                ControlOutput::EndOwnLend { owner } => {
                    self.end_own_lend(OwnerId(owner));
                }
                ControlOutput::DrainEnded { .. } => {
                    let _ = self.lifecycle.drain.take();
                }
                ControlOutput::DeliverPlace(grow) => {
                    deferred_places.push(grow);
                }
                _ => {}
            }
        }
        self.expand_set_draining(false);
        self.take(Input::Uncordon);
        for grow in deferred_places {
            self.requests.mark_record_dirty(grow.request());
            self.take(grow.placed());
        }
        self.perform();
        self.flush_pending_returns();
        self.admit();
    }

    /// Starts a drain (`Message::Drain`).
    pub(super) fn begin_drain(
        &mut self,
        cause: MigrationCause,
        deadline: Option<Instant>,
        shrink: bool,
        lend: bool,
        reply: Sender<()>,
    ) {
        let fallback_instant = if lend {
            deadline
                .zip(self.policy.config.lease)
                .map(|(dl, lease)| dl + lease)
        } else {
            None
        };
        self.tier.relist = true;
        self.lifecycle.drain = Some(DrainHandles {
            reply,
            idle_reply: None,
            cause,
            deadline,
            fallback: fallback_instant,
        });
        // End waiting requests before closing session admission so any waiting continuation
        // carrying a standing lend submits its zero-page return (`Attach` + `Import { tables: [] }`)
        // on `Lane::Hot` strictly ahead of `Request::Admission { open: false }`.
        self.end_waiting(cause);
        self.control.take(ControlInput::BeginDrain { shrink, lend });
        // Enforce `NoExpandDuringDrain` for shrinking, lending, or deadline-bounded drains while
        // permitting `complete: true` (`!shrink && !lend && deadline.is_none()`) drains to grow
        // epoch-private `kv_rw` so in-flight requests finish decoding under shared `kv_ro`.
        self.expand_set_draining(shrink || lend || deadline.is_some());
        // The session closes its admission before the drain lends any owner: the pool learns it
        // attaches no owner from now on, so once every owner it holds is lent it runs no step and
        // no longer bounds how far a newer session grows the regions they share. The request is
        // posted at once, so the pool knows it before the drain replies.
        let mut closed_admission = false;
        while let Some(out) = self.control.next() {
            if let ControlOutput::SetAdmission { open } = out {
                self.pair.submit(runtime::Request::Admission { open });
                closed_admission = true;
            }
        }
        if closed_admission && let Err(error) = self.post_pair() {
            self.fail(error);
            return;
        }
        self.end_bounds(None);
        self.abort_precopy();
        self.release_all_followers();
        self.abort_prefix_seeding();
        let deadline_ns = deadline.map(registry::clock::at);
        let fallback_ns = fallback_instant.map(registry::clock::at);
        let wave_limit = lend.then_some(usize::MAX);
        self.take(Input::Drain {
            deadline: deadline_ns,
            lend,
            fallback: fallback_ns,
            wave_limit,
        });
        self.perform();
        self.give_back();
        self.respond_to_drain();
    }

    /// Next exact wall-clock deadline owed by an active drain (`deadline` or `fallback`), so the
    /// scheduler loop sleeps event-driven without periodic polling.
    pub(super) fn drain_due(&self) -> Option<Instant> {
        let drain = self.lifecycle.drain.as_ref()?;
        let now = self.clock.now();
        [drain.deadline, drain.fallback]
            .into_iter()
            .flatten()
            .filter(|&due| due > now)
            .min()
    }

    /// Reclaims every published cached block before a shrinking drain's final `Resize(0)`.
    fn flush_published_for_drain(&mut self) {
        if !self.blocks.catalogue.has_published() {
            return;
        }
        let ids = self.blocks.catalogue.published_unsorted();
        self.control
            .take(ControlInput::SetDrainFlushing { flushing: true });
        for block in ids {
            self.take(Input::Reclaim { block });
        }
        self.perform();
        self.flush_evicts();
        self.control
            .take(ControlInput::SetDrainFlushing { flushing: false });
    }

    /// Registers a one-shot waiter (`Message::AwaitDrainIdle`) notified the moment this draining
    /// scheduler has zero running, waiting, queued, or in-flight forward batches (`running == 0
    /// && in_flight == 0`), even while lent KV blocks still await successor import.
    ///
    /// If the scheduler is already paused after completing its drain, replies immediately; if the
    /// drain is later cancelled by [`Self::resume`], the sender is dropped without replying so
    /// callers do not release active step pages.
    pub(super) fn await_drain_idle(&mut self, reply: Sender<()>) {
        if self.control.is_draining()
            && let Some(drain) = self.lifecycle.drain.as_mut()
        {
            drain.idle_reply = Some(reply);
            self.notify_drain_idle();
        } else if self.control.is_paused()
            && self.serving.drained()
            && self.requests.waiting.is_empty()
            && self
                .groups
                .iter()
                .all(|group| group.in_flight == 0 && group.queued.is_empty())
        {
            let _ = reply.send(());
        }
    }

    /// Fires `drain.idle_reply` as soon as the draining scheduler will launch no further forward
    /// batch (`running == 0 && waiting == 0 && in_flight == 0 && queued == 0`).
    pub(super) fn notify_drain_idle(&mut self) {
        if !self.control.is_draining() {
            return;
        }
        let Some(drain) = self.lifecycle.drain.as_ref() else {
            return;
        };
        if drain.idle_reply.is_none() {
            return;
        }
        let idle = self.serving.drained()
            && self.requests.waiting.is_empty()
            && self
                .groups
                .iter()
                .all(|group| group.in_flight == 0 && group.queued.is_empty());
        if idle
            && let Some(reply) = self
                .lifecycle
                .drain
                .as_mut()
                .and_then(|drain| drain.idle_reply.take())
        {
            let _ = reply.send(());
        }
    }

    /// Responds to a drain once the machine holds no request (`Serving::drained`), none waits
    /// and every lend the drain made ended; with `shrink`, it first evicts every published block,
    /// waits for in-flight batches and retiring pages to clear, and targets every context arena of
    /// the scheduler's groups all the way to zero before replying.
    pub(super) fn respond_to_drain(&mut self) {
        self.notify_drain_idle();
        if !self.control.is_draining() || self.control.is_drain_flushing() {
            return;
        }
        let shrink = self.control.is_shrinking_drain();
        let flushed_published = self.control.has_drain_flushed_published();
        let lent_empty =
            self.control.drain_lent_is_empty() && self.control.drain_deferred_lends_is_empty();
        if !self.serving.drained()
            || !self.requests.waiting.is_empty()
            || !self.handoff.migrations.is_empty()
            || !self.tier.storing.is_empty()
            || self.pair.evicting()
        {
            return;
        }
        if !lent_empty {
            return;
        }
        if shrink {
            if self.groups.iter().any(|group| group.in_flight > 0)
                || self.pair.has_moves()
                || self.control.has_pending_carriers()
            {
                return;
            }
            if !self.blocks.evicts.pending_evicts.is_empty() {
                self.flush_evicts();
                if self.pair.evicting() {
                    return;
                }
            }
            if !flushed_published {
                self.flush_published_for_drain();
                self.control.take(ControlInput::MarkPublishedFlushed);
                if self.pair.evicting() {
                    return;
                }
            }
            if !self.control.drain_giving_is_empty() {
                return;
            }
            match self.control.drain_shrinking() {
                None => {
                    let arenas = self.context_arenas();
                    self.control
                        .take(ControlInput::DrainBeginFinalShrink { arenas });
                    let mut targets = Vec::new();
                    while let Some(out) = self.control.next() {
                        if let ControlOutput::ShrinkArena { arena } = out {
                            targets.push(arena);
                        }
                    }
                    for arena in targets {
                        self.submit_target(arena, 0, None);
                    }
                    return;
                }
                Some(pending) if !pending.is_empty() => return,
                Some(_) => {}
            }
        }
        self.control.take(ControlInput::CompleteDrain);
        while let Some(out) = self.control.next() {
            if matches!(out, ControlOutput::DrainEnded { completed: true })
                && let Some(drain) = self.lifecycle.drain.take()
            {
                if self.obs.stats_dirty {
                    self.publish_stats_now(self.clock.now());
                }
                self.expand_set_draining(false);
                let _ = drain.reply.send(());
            }
        }
    }

    /// Retries pending final drain targets strictly on event-driven progress (freed pages,
    /// evicted blocks, or completed batches).
    pub(super) fn retry_drain_shrink(&mut self) {
        if !self.control.is_shrinking_drain() {
            return;
        }
        if !self.serving.drained()
            || !self.requests.waiting.is_empty()
            || !self.handoff.migrations.is_empty()
            || !self.tier.storing.is_empty()
            || !self.control.drain_lent_is_empty()
            || self.pair.evicting()
            || self.pair.has_moves()
            || self.control.has_pending_carriers()
            || self
                .groups
                .iter()
                .any(|group| group.in_flight > 0 || !group.queued.is_empty())
            || !self.control.has_drain_retry_shrink()
        {
            return;
        }
        self.control.take(ControlInput::DrainTakeRetryShrink);
        let mut retry = Vec::new();
        while let Some(out) = self.control.next() {
            if let ControlOutput::ShrinkArena { arena } = out {
                retry.push(arena);
            }
        }
        for arena in retry {
            if !self.resizing(arena) {
                self.submit_target(arena, 0, None);
            }
        }
    }

    /// Gives the context arenas' memory back while a drain to an epoch of another layout
    /// (`shrink`) waits for its requests to end.
    pub(super) fn give_back(&mut self) {
        self.notify_drain_idle();
        if !self.control.is_shrinking_drain() {
            return;
        }
        if self.control.drain_shrinking().is_some() {
            return;
        }
        let lend = self.control.is_lending_drain();
        if lend
            && (!self.handoff.lending.is_empty()
                || self
                    .groups
                    .iter()
                    .any(|group| group.in_flight > 0 || !group.queued.is_empty()))
        {
            return;
        }
        if lend && self.serving.drained() && !self.control.drain_lent_is_empty() {
            if self.control.is_drain_lent_shrunk() {
                return;
            }
            let mut started_evict = false;
            let mut submitted_shrink = false;
            for arena in self.context_arenas() {
                if self.resizing(arena) {
                    continue;
                }
                let part = self.arenas.part_bytes.get(&arena).copied().unwrap_or(0);
                if part == 0 {
                    continue;
                }
                let (_, bytes) = self.allocator.usage(arena);
                if bytes == 0 {
                    continue;
                }
                let holds_cache = self.dual_pair(arena).is_none_or(|(_, ro)| ro == arena);
                let needs_evict = holds_cache && !self.control.drain_lent_evicted_contains(arena);
                if needs_evict {
                    self.control.take(ControlInput::DrainRecordGiving {
                        arena,
                        mark_lent_evicted: true,
                    });
                    self.submit_target(arena, 0, None);
                    started_evict = true;
                    continue;
                }
                let (reach, _) = self.allocator.reach(arena);
                let target = reach.div_ceil(part).saturating_mul(part);
                if target < bytes {
                    self.control.take(ControlInput::DrainRecordGiving {
                        arena,
                        mark_lent_evicted: false,
                    });
                    self.submit_target(arena, target, None);
                    submitted_shrink = true;
                }
            }
            if !started_evict && submitted_shrink {
                self.control.take(ControlInput::DrainMarkLentShrunk);
            }
            return;
        }
        let flush_cached = !lend || self.serving.drained();
        let flushing = self.control.is_drain_flushing();
        if lend
            && (!self.control.drain_lent_is_empty()
                || (!self.serving.drained() && self.serving.wave_done() == 0))
        {
            return;
        }
        if flush_cached && !flushing && !self.pair.evicting() {
            self.flush_published_for_drain();
        }
        let block = self.arenas.block_size.max(1);
        let remaining: usize = self
            .requests
            .iter()
            .filter(|(_, entry)| !entry.delivery.ended)
            .map(|(id, entry)| {
                let total = entry
                    .prompt
                    .len()
                    .saturating_add(entry.input.max_und_tokens);
                let computed = self.serving.view(*id).map_or(0, |view| view.computed);
                total.saturating_sub(computed).div_ceil(block)
            })
            .sum();
        for arena in self.context_arenas() {
            if self.resizing(arena) {
                continue;
            }
            let part = self.arenas.part_bytes.get(&arena).copied().unwrap_or(0);
            if part == 0 {
                continue;
            }
            let mut block_bytes: u64 = 0;
            for group in &self.groups {
                for &class in &self.arenas.contexts {
                    if group
                        .regions(class)
                        .iter()
                        .any(|region| self.arena(*region) == arena)
                    {
                        let pages = self.class_block_bytes(class);
                        block_bytes = block_bytes.saturating_add(pages);
                    }
                }
            }
            let (held, bytes) = self.allocator.usage(arena);
            let (reach, _) = self.allocator.reach(arena);
            let future = (remaining as u64).saturating_mul(block_bytes);
            let keep = reach.max(held.saturating_add(future));
            let target = keep.div_ceil(part).saturating_mul(part);
            if target < bytes {
                self.control.take(ControlInput::DrainRecordGiving {
                    arena,
                    mark_lent_evicted: false,
                });
                self.submit_target(arena, target, None);
            }
        }
    }

    /// Stops the scheduler on a fault it cannot recover from.
    pub(super) fn fail(&mut self, error: Error) {
        if self.control.is_stopped() {
            return;
        }
        self.control.take(ControlInput::Stop);
        self.tier.pending_detaches.clear();
        self.abort_precopy();
        self.release_all_followers();
        self.abort_prefix_seeding();
        self.obs.flush_outbox();
        self.obs.emit(Output::Failed(error));
        let lost: Vec<RequestId> = self
            .requests
            .iter()
            .filter(|(_, entry)| !entry.delivery.ended && !entry.delivery.warm_up)
            .map(|(id, _)| *id)
            .collect();
        let behind = std::mem::take(&mut self.requests.behind_warm_up)
            .into_iter()
            .map(|(input, ..)| input.request_id());
        for id in lost.into_iter().chain(behind) {
            self.obs
                .send_direct(id, types::migratable(MigrationCause::Loss));
        }
        for (id, (_, event)) in self.handoff.migrations.drain() {
            self.obs.send_direct(id, event);
        }
        self.requests.clear_on_fail();
    }

    /// `Shutdown`: every request ends, aborted, and the scheduler stops.
    pub(super) fn shutdown(&mut self) {
        self.tier.pending_detaches.clear();
        self.abort_precopy();
        self.release_all_followers();
        self.abort_prefix_seeding();
        self.abort_all();
        self.control.take(ControlInput::Stop);
    }

    /// No sender of the inbox is left: the engine has gone. Every request ends, aborted.
    pub(super) fn abandon(&mut self) {
        self.shutdown();
    }

    /// Ends every request the scheduler holds, aborted, and writes what their ends ask of the
    /// pool as far as it takes it.
    fn abort_all(&mut self) {
        let ids: Vec<RequestId> = self.requests.keys().copied().collect();
        for id in ids {
            self.cancel(id, FinishReason::Aborted);
        }
        for (input, ..) in std::mem::take(&mut self.requests.behind_warm_up) {
            let id = input.request_id();
            let (prompt_tokens, completion_tokens) = match &input {
                proto::request::Request::Generation(request) => (
                    request.prompt_token_ids.len(),
                    request.generated_token_ids.len(),
                ),
                proto::request::Request::Media(_) => (0, 0),
            };
            let event = Event::Finished {
                reason: FinishReason::Aborted,
                stop_reason: None,
                prompt_tokens,
                completion_tokens,
            };
            self.obs.send_direct(id, event);
        }
        self.pair.flush(self.executor.as_ref());
        let _ = self.post_pair();
    }
}
