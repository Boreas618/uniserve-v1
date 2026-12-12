//! Scheduler lifecycle state: pause/resume boundaries, shrinking and lending drains, fault
//! termination, and graceful shutdown.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use crossbeam_channel::Sender;
use hlse_core::serving::Input;
use proto::request::{Event, FinishReason, MigrationCause, RequestId};
use storage::runtime::{self, OwnerId};

use super::Scheduler;
use super::types::{self, Error, Output};

/// A drain under way (`Message::Drain`): the machine admits nothing and evicts what it holds at
/// the deadline, or lends what still runs then; the reply is owed once it holds no request and
/// every lend it made ended, and with `shrink` once every arena of the scheduler's groups
/// answered its shrink to nothing.
pub(super) struct Drain {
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
    /// Standing lent owners mapped to their `RequestId` forwarded to `Input::LendReturned`.
    pub(super) lent: HashMap<OwnerId, RequestId>,
    /// Whether the drain gives the arenas' memory back.
    pub(super) shrink: bool,
    /// Whether the drain lends running requests to its successor at its deadline.
    pub(super) lend: bool,
    /// Guard against re-entering `respond_to_drain` via `flush_published_for_drain() -> perform()`.
    pub(super) flushing: bool,
    /// Set once the shrinking drain has finished reclaiming its published blocks.
    pub(super) flushed_published: bool,
    /// Arenas whose final shrink to nothing (`SetTarget { bytes: 0 }`) has not yet answered with
    /// `bytes == 0`; `None` before the final shrink began.
    pub(super) shrinking: Option<Vec<u32>>,
    /// Arenas in `shrinking` whose previous final `SetTarget(0)` returned `bytes > 0`, retried
    /// strictly on event-driven progress (freed pages, evicted keys, or batch completion).
    pub(super) retry_shrink: Vec<u32>,
    /// Arenas a give-back is targeting while requests still run (`Scheduler::give_back`).
    pub(super) giving: Vec<u32>,
    /// Arenas on which a lending drain already ran its one-shot unheld-cache target pass.
    pub(super) lent_evicted: HashSet<u32>,
    /// Whether the lending drain already ran a tail-shrink pass for the current `lent` set.
    pub(super) lent_shrunk: bool,
    /// `Output::Lend` tokens deferred on a same-layout dual-arena drain strictly until pending
    /// `kv_rw -> kv_ro` publish promotions finish.
    pub(super) deferred_lends: Vec<hlse_core::serving::Lend>,
}

impl Drain {
    pub(super) fn new(
        cause: MigrationCause,
        deadline: Option<Instant>,
        fallback: Option<Instant>,
        shrink: bool,
        lend: bool,
        reply: Sender<()>,
    ) -> Self {
        Self {
            reply,
            idle_reply: None,
            cause,
            deadline,
            fallback,
            lent: HashMap::new(),
            shrink,
            lend,
            flushing: false,
            flushed_published: false,
            shrinking: None,
            retry_shrink: Vec::new(),
            giving: Vec::new(),
            lent_evicted: HashSet::new(),
            lent_shrunk: false,
            deferred_lends: Vec::new(),
        }
    }
}

/// How far a `Halt` got: asked while batches or moves are still in flight, and granted with the
/// boundary's reply, from which the scheduler submits nothing until `Resume`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Halt {
    #[default]
    None,
    Asked,
    Granted,
}

/// Scheduler-wide lifecycle state: pause boundary, in-place generation trial, stopped state, and
/// active drain.
#[derive(Default)]
pub(super) struct LifecycleState {
    pub(super) paused: bool,
    /// Whether the pause is a `Halt`, which holds back the carriers of pending moves as well
    /// once its boundary is reached.
    pub(super) halt: Halt,
    /// Whether an in-place generation trial is currently active (`SetSchedule` succeeded and
    /// neither `CommitSchedule` nor `RollbackSchedule` has arrived yet). While active, workers
    /// arm `KvStorage::begin_trial` so dual-arena `kv_rw -> kv_ro` publications must defer until
    /// `generation::commit` or `generation::rollback` completes.
    pub(super) generation_trial: bool,
    /// Whether the scheduler stopped: it takes no message and no step from then on.
    pub(super) stopped: bool,
    /// The replies owed to `Pause` once nothing is in flight.
    pub(super) boundary: Vec<Sender<()>>,
    /// The drain under way, from its `Drain` to its reply.
    pub(super) draining: Option<Drain>,
    /// Whether the version of the buffer pool's interface the session agreed on states a
    /// session's admission (`storage::runtime::ADMISSION`): only then does a drain close it.
    pub(super) states_admission: bool,
    /// Whether this scheduler closed its session's admission (`Request::Admission`): from its
    /// drain until the `Resume` that opens it again.
    pub(super) admission_closed: bool,
}

impl Scheduler {
    /// Responds to `Pause` and `Halt` once paused, no group has a batch or pending move carrier
    /// in flight, and the pool answered every `Grow`. A halt is in force from this reply on.
    pub(super) fn reply_at_boundary(&mut self) {
        // A halt in force keeps the moves that arrived since its reply waiting, with nothing of
        // theirs submitted: the scheduler still stands at the boundary it replied at.
        let halted = self.lifecycle.halt == Halt::Granted;
        let idle = self
            .groups
            .iter()
            .all(|group| group.in_flight == 0 && group.queued.is_empty())
            && self.exec.growing.is_empty()
            && (halted || self.exec.pending_carriers.is_empty());
        if self.lifecycle.paused && idle {
            if self.lifecycle.halt == Halt::Asked {
                self.lifecycle.halt = Halt::Granted;
            }
            for reply in self.lifecycle.boundary.drain(..) {
                let _ = reply.send(());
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
        self.lifecycle.paused = false;
        self.lifecycle.halt = Halt::None;
        // The session attaches owners again: the pool takes the requests of one lane in order, so
        // it opens the admission before any `Attach` this resume submits. A promotion took the
        // leases of the arenas before its `Resume`, so the steps it runs are placed by its own
        // allocator, within the units its ranks map.
        if self.lifecycle.admission_closed {
            self.pair.submit(runtime::Request::Admission { open: true });
            self.lifecycle.admission_closed = false;
        }
        if let Some(drain) = self.lifecycle.draining.take() {
            for lend in drain.deferred_lends {
                self.take(lend.refused());
            }
            // Every standing lend of the cancelled drain ends here, by the lender's `Detach`
            // of its owner: no GPU KV page, slot row or `handoffs.lends` entry stands when
            // `kv_cache_config.lease` is unset (`u64::MAX`), and the continuations that come
            // back find their rows free.
            let mut lent_owners: Vec<OwnerId> = drain.lent.into_keys().collect();
            lent_owners.sort_unstable();
            for owner in lent_owners {
                self.end_own_lend(owner);
            }
        }
        self.expand_set_draining(false);
        self.take(Input::Uncordon);
        for grow in std::mem::take(&mut self.exec.deferred_places) {
            self.requests.mark_record_dirty(grow.request());
            self.take(grow.placed());
        }
        self.perform();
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
        self.lifecycle.draining = Some(Drain::new(
            cause,
            deadline,
            fallback_instant,
            shrink,
            lend,
            reply,
        ));
        self.expand_set_draining(true);
        // The session closes its admission before the drain lends any owner: the pool learns it
        // attaches no owner from now on, so once every owner it holds is lent it runs no step and
        // no longer bounds how far a newer session grows the regions they share. The request is
        // posted at once, so the pool knows it before the drain replies.
        if self.lifecycle.states_admission && !self.lifecycle.admission_closed {
            self.pair
                .submit(runtime::Request::Admission { open: false });
            self.lifecycle.admission_closed = true;
            if let Err(error) = self.pair.post() {
                self.fail(error);
                return;
            }
        }
        self.end_waiting(cause);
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
        let drain = self.lifecycle.draining.as_ref()?;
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
        if let Some(drain) = self.lifecycle.draining.as_mut() {
            drain.flushing = true;
        }
        for block in ids {
            self.take(Input::Reclaim { block });
        }
        self.perform();
        self.flush_evicts();
        if let Some(drain) = self.lifecycle.draining.as_mut() {
            drain.flushing = false;
        }
    }

    /// Registers a one-shot waiter (`Message::AwaitDrainIdle`) notified the moment this draining
    /// scheduler has zero running, waiting, queued, or in-flight forward batches (`running == 0
    /// && in_flight == 0`), even while lent KV blocks still await successor import.
    ///
    /// If the scheduler is already paused after completing its drain, replies immediately; if the
    /// drain is later cancelled by [`Self::resume`], the sender is dropped without replying so
    /// callers do not release active step pages.
    pub(super) fn await_drain_idle(&mut self, reply: Sender<()>) {
        if let Some(drain) = self.lifecycle.draining.as_mut() {
            drain.idle_reply = Some(reply);
            self.notify_drain_idle();
        } else if self.lifecycle.paused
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
        let Some(drain) = self.lifecycle.draining.as_ref() else {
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
                .draining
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
        let Some(drain) = &self.lifecycle.draining else {
            return;
        };
        if drain.flushing {
            return;
        }
        let shrink = drain.shrink;
        let flushed_published = drain.flushed_published;
        let lent_empty = drain.lent.is_empty() && drain.deferred_lends.is_empty();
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
                || !self.exec.pending_carriers.is_empty()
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
                if let Some(drain) = self.lifecycle.draining.as_mut() {
                    drain.flushed_published = true;
                }
                if self.pair.evicting() {
                    return;
                }
            }
            if !self
                .lifecycle
                .draining
                .as_ref()
                .is_none_or(|drain| drain.giving.is_empty())
            {
                return;
            }
            let shrinking = self
                .lifecycle
                .draining
                .as_ref()
                .and_then(|drain| drain.shrinking.as_ref());
            match shrinking {
                None => {
                    let arenas = self.context_arenas();
                    if let Some(drain) = self.lifecycle.draining.as_mut() {
                        drain.shrinking = Some(arenas.clone());
                    }
                    for arena in arenas {
                        self.submit_target(arena, 0, None);
                    }
                    return;
                }
                Some(pending) if !pending.is_empty() => return,
                Some(_) => {}
            }
        }
        if let Some(drain) = self.lifecycle.draining.take() {
            if self.obs.stats_dirty {
                self.publish_stats_now(self.clock.now());
            }
            self.expand_set_draining(false);
            self.lifecycle.paused = true;
            let _ = drain.reply.send(());
        }
    }

    /// Retries pending final drain targets strictly on event-driven progress (freed pages,
    /// evicted blocks, or completed batches).
    pub(super) fn retry_drain_shrink(&mut self) {
        let Some(drain) = self
            .lifecycle
            .draining
            .as_ref()
            .filter(|drain| drain.shrink)
        else {
            return;
        };
        if !self.serving.drained()
            || !self.requests.waiting.is_empty()
            || !self.handoff.migrations.is_empty()
            || !self.tier.storing.is_empty()
            || !drain.lent.is_empty()
            || self.pair.evicting()
            || self.pair.has_moves()
            || !self.exec.pending_carriers.is_empty()
            || self
                .groups
                .iter()
                .any(|group| group.in_flight > 0 || !group.queued.is_empty())
            || drain.retry_shrink.is_empty()
        {
            return;
        }
        let retry = self
            .lifecycle
            .draining
            .as_mut()
            .map(|drain| std::mem::take(&mut drain.retry_shrink))
            .unwrap_or_default();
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
        let Some(drain) = self
            .lifecycle
            .draining
            .as_ref()
            .filter(|drain| drain.shrink)
        else {
            return;
        };
        if drain.shrinking.is_some() {
            return;
        }
        if drain.lend
            && (!self.handoff.lending.is_empty()
                || self
                    .groups
                    .iter()
                    .any(|group| group.in_flight > 0 || !group.queued.is_empty()))
        {
            return;
        }
        if drain.lend && self.serving.drained() && !drain.lent.is_empty() {
            if drain.lent_shrunk {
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
                let needs_evict = holds_cache
                    && self
                        .lifecycle
                        .draining
                        .as_ref()
                        .is_some_and(|drain| !drain.lent_evicted.contains(&arena));
                if needs_evict {
                    if let Some(drain) = self.lifecycle.draining.as_mut() {
                        drain.lent_evicted.insert(arena);
                        drain.giving.push(arena);
                    }
                    self.submit_target(arena, 0, None);
                    started_evict = true;
                    continue;
                }
                let (reach, _) = self.allocator.reach(arena);
                let target = reach.div_ceil(part).saturating_mul(part);
                if target < bytes {
                    if let Some(drain) = self.lifecycle.draining.as_mut() {
                        drain.giving.push(arena);
                    }
                    self.submit_target(arena, target, None);
                    submitted_shrink = true;
                }
            }
            if !started_evict
                && submitted_shrink
                && let Some(drain) = self.lifecycle.draining.as_mut()
            {
                drain.lent_shrunk = true;
            }
            return;
        }
        let flush_cached = !drain.lend || self.serving.drained();
        let flushing = drain.flushing;
        if drain.lend
            && (!drain.lent.is_empty()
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
                if let Some(drain) = self.lifecycle.draining.as_mut() {
                    drain.giving.push(arena);
                }
                self.submit_target(arena, target, None);
            }
        }
    }

    /// Stops the scheduler on a fault it cannot recover from.
    pub(super) fn fail(&mut self, error: Error) {
        if self.lifecycle.stopped {
            return;
        }
        self.lifecycle.stopped = true;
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
        self.lifecycle.stopped = true;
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
        let _ = self.pair.post();
    }
}
