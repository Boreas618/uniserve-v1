//! Scheduler lifecycle state: pause/resume boundaries, shrinking and lending drains, fault
//! termination, and graceful shutdown.

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use crossbeam_channel::Sender;
use hlse_core::dual_pool::ExpandInput;
use hlse_core::serving::Input;
use proto::request::{Event, FinishReason, MigrationCause, RequestId};
use storage::runtime::OwnerId;

use super::Scheduler;
use super::arenas::Owed;
use super::block_tracker::FORGET_WAVE_BLOCKS;
use super::types::{self, Error, Output};

/// How long the loop sleeps at most while a drain is under way, so that the machine's tick reaches
/// the drain's deadline in time.
pub(super) const DRAIN_TICK: Duration = Duration::from_millis(5);

/// How long a lending shrinking drain waits without any `Completion::Returned` progress before
/// running an eager mid-handoff `evict_past(0)` + tail-shrink pass (`Scheduler::give_back`).
pub(super) const LENT_GIVE_BACK_GRACE: Duration = Duration::from_millis(250);

/// Maximum time a same-layout dual-arena lending drain defers submitting `Request::Lend` while
/// in-flight `kv_rw -> kv_ro` publish promotions finish (`Scheduler::lend` /
/// `Scheduler::flush_deferred_lends`).
pub(super) const DRAIN_PROMOTION_FLUSH_CAP: Duration = Duration::from_millis(20);

/// A drain under way (`Message::Drain`): the machine admits nothing and evicts what it holds at
/// the deadline, or lends what still runs then; the reply is owed once it holds no request and
/// every lend it made ended, and with `shrink` once every arena of the scheduler's groups
/// answered its shrink to nothing.
pub(super) struct Drain {
    pub(super) reply: Sender<()>,
    /// What a request that leaves migrates for.
    pub(super) cause: MigrationCause,
    /// Standing lent owners mapped to their `RequestId` forwarded to `Input::LendReturned`.
    pub(super) lent: HashMap<OwnerId, u64>,
    /// Whether the drain gives the arenas' memory back.
    pub(super) shrink: bool,
    /// Whether the drain lends running requests to its successor at its deadline.
    pub(super) lend: bool,
    /// Guard against re-entering `respond_to_drain` via `flush() -> perform()`.
    pub(super) flushing: bool,
    /// Published block IDs queued for bounded-wave reclaim (`FORGET_WAVE_BLOCKS`) before the
    /// shrinking drain's final `Resize(0)`, keeping each `scheduler:step` sub-millisecond.
    pub(super) pending_flush: Option<VecDeque<usize>>,
    /// Set once the shrinking drain has finished reclaiming its published blocks.
    pub(super) flushed_published: bool,
    /// Whether `aside` has already been asked once before entering the final shrink pass.
    pub(super) flushed_aside: bool,
    /// Arenas whose final shrink to nothing (`Resize { bytes: 0 }`) has not yet answered with
    /// `bytes == 0`; `None` before the final shrink began.
    pub(super) shrinking: Option<Vec<u32>>,
    /// Arenas in `shrinking` whose previous final `Resize(0)` returned `bytes > 0`.
    pub(super) retry_shrink: Vec<u32>,
    /// Earliest instant a timer-driven `retry_drain_shrink(false)` may re-issue `Resize(0)`.
    pub(super) retry_shrink_at: Option<Instant>,
    /// Arenas a give-back is resizing while requests still run (`Scheduler::give_back`).
    pub(super) giving: Vec<u32>,
    /// Arenas on which a lending drain already ran its one-shot unheld-cache eviction pass.
    pub(super) lent_evicted: HashSet<u32>,
    /// Whether the lending drain already ran a tail-shrink pass for the current `lent` set.
    pub(super) lent_shrunk: bool,
    /// Last instant a lending drain entered the all-lent state or saw a `Completion::Returned`.
    pub(super) lent_progress_at: Option<Instant>,
    /// `Output::Lend` tokens deferred briefly on a same-layout dual-arena drain while pending
    /// `kv_rw -> kv_ro` publish promotions finish.
    pub(super) deferred_lends: Vec<hlse_core::serving::Lend>,
    /// First instant `deferred_lends` started waiting for pending dual-arena promotions.
    pub(super) deferred_lends_since: Option<Instant>,
}

impl Drain {
    pub(super) fn new(cause: MigrationCause, shrink: bool, lend: bool, reply: Sender<()>) -> Self {
        Self {
            reply,
            cause,
            lent: HashMap::new(),
            shrink,
            lend,
            flushing: false,
            pending_flush: None,
            flushed_published: false,
            flushed_aside: false,
            shrinking: None,
            retry_shrink: Vec::new(),
            retry_shrink_at: None,
            giving: Vec::new(),
            lent_evicted: HashSet::new(),
            lent_shrunk: false,
            lent_progress_at: None,
            deferred_lends: Vec::new(),
            deferred_lends_since: None,
        }
    }
}

/// Scheduler-wide lifecycle state: pause boundary, in-place generation trial, stopped state, and
/// active drain.
#[derive(Default)]
pub(super) struct LifecycleState {
    pub(super) paused: bool,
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
}

impl Scheduler {
    /// Responds to `Pause` once paused, no group has a batch or pending move carrier in flight,
    /// and the pool answered every `Grow`.
    pub(super) fn reply_at_boundary(&mut self) {
        let idle = self
            .groups
            .iter()
            .all(|group| group.in_flight == 0 && group.queued.is_empty())
            && self.exec.growing.is_empty()
            && self.exec.pending_carriers.is_empty();
        if self.lifecycle.paused && idle {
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
                self.send_unheld(id, types::migratable(cause));
            }
        }
    }

    /// `Resume`: the scheduler forms batches again and admits again; the placements it was given
    /// while paused launch their answer now.
    pub(super) fn resume(&mut self) {
        if !self.handoff.holders.is_empty() {
            self.handoff.holders_until = Some(self.clock.now() + self.policy.config.lease);
        }
        self.lifecycle.paused = false;
        if let Some(drain) = self.lifecycle.draining.take() {
            for lend in drain.deferred_lends {
                self.take(lend.refused());
            }
        }
        self.expand_take(ExpandInput::SetDraining { draining: false });
        self.take(Input::Uncordon);
        for grow in std::mem::take(&mut self.exec.deferred_places) {
            self.take(grow.placed());
        }
        self.perform();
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
        self.flush_serving_pending();
        self.flush_superseded_reclaims(true);
        self.tier.relist = true;
        self.lifecycle.draining = Some(Drain::new(cause, shrink, lend, reply));
        self.expand_take(ExpandInput::SetDraining { draining: true });
        self.end_waiting(cause);
        self.end_bounds(None);
        self.abort_switch_host_detach();
        let deadline = deadline.map(registry::clock::at);
        let fallback = if lend {
            deadline.map(|dl| {
                let grace = u64::try_from(
                    self.policy
                        .config
                        .lease
                        .min(Duration::from_secs(120))
                        .as_nanos(),
                )
                .unwrap_or(u64::MAX);
                dl.saturating_add(grace)
            })
        } else {
            None
        };
        let wave_limit = lend.then_some(usize::MAX);
        self.take(Input::Drain {
            deadline,
            lend,
            fallback,
            wave_limit,
        });
        self.perform();
        self.give_back();
        self.respond_to_drain();
    }

    /// Whether a shrinking drain has queued published-block reclaim waves ready to advance
    /// immediately (no `Request::Evict` batch is currently in flight).
    pub(super) fn drain_flush_ready(&self) -> bool {
        !self.pair.evicting()
            && self.pending_freed.is_empty()
            && self.blocks.evicts.pending_forgets.is_empty()
            && !self.tier.has_pending_catalogue()
            && !self.serving.has_pending()
            && self.lifecycle.draining.as_ref().is_some_and(|drain| {
                drain.shrinking.is_none()
                    && (!drain.lend || (self.serving.drained() && drain.lent.is_empty()))
                    && drain
                        .pending_flush
                        .as_ref()
                        .is_some_and(|queue| !queue.is_empty())
            })
    }

    /// Reclaims at most [`FORGET_WAVE_BLOCKS`] published blocks for an active shrinking drain,
    /// initializing `drain.pending_flush` from `catalogue.published()` on the first wave.
    ///
    /// Returns `true` once the current published snapshot has been fully drained (clearing
    /// `drain.pending_flush`), or `false` while further waves remain queued.
    fn flush_published_wave(&mut self) -> bool {
        if !self.blocks.catalogue.has_published() {
            if let Some(drain) = self.lifecycle.draining.as_mut() {
                drain.pending_flush = None;
            }
            return true;
        }
        let need_init = self
            .lifecycle
            .draining
            .as_ref()
            .is_some_and(|drain| drain.pending_flush.is_none());
        if need_init {
            let ids: VecDeque<usize> = self.blocks.catalogue.published_unsorted().into();
            if let Some(drain) = self.lifecycle.draining.as_mut() {
                drain.pending_flush = Some(ids);
            }
        }
        let has_queue = self
            .lifecycle
            .draining
            .as_ref()
            .is_some_and(|drain| drain.pending_flush.is_some());
        if !has_queue {
            return true;
        }
        // Bound both reclaimed blocks and stale-ID scans per step so a partially vanished
        // snapshot still yields cleanly across scheduler ticks.
        let max_scan = FORGET_WAVE_BLOCKS.saturating_mul(4);
        let mut wave = Vec::with_capacity(FORGET_WAVE_BLOCKS);
        let mut scanned = 0usize;
        let mut exhausted = false;
        if let Some(drain) = self.lifecycle.draining.as_mut()
            && let Some(queue) = drain.pending_flush.as_mut()
        {
            while wave.len() < FORGET_WAVE_BLOCKS && scanned < max_scan {
                let Some(block) = queue.pop_front() else {
                    break;
                };
                scanned += 1;
                if self.blocks.catalogue.key_of(block).is_some() {
                    wave.push(block);
                }
            }
            exhausted = queue.is_empty();
        }
        if !wave.is_empty() {
            if let Some(drain) = self.lifecycle.draining.as_mut() {
                drain.flushing = true;
            }
            for block in wave {
                self.take(Input::Reclaim { block });
            }
            self.perform();
            self.flush_evicts();
            if let Some(drain) = self.lifecycle.draining.as_mut() {
                drain.flushing = false;
            }
        }
        if exhausted && let Some(drain) = self.lifecycle.draining.as_mut() {
            drain.pending_flush = None;
        }
        exhausted
    }

    /// Responds to a drain once the machine holds no request (`Serving::drained`), none waits
    /// and every lend the drain made ended; with `shrink`, it first evicts every published and
    /// kept block in bounded [`FORGET_WAVE_BLOCKS`] waves, waits for in-flight batches and
    /// retiring pages to clear, and shrinks every context arena of the scheduler's groups all the
    /// way to zero before replying.
    pub(super) fn respond_to_drain(&mut self) {
        let Some(drain) = &self.lifecycle.draining else {
            return;
        };
        if drain.flushing {
            return;
        }
        // Let large `Completion::Freed`, `Listing::Shrunk` / catalogue reconciliations, and
        // `Serving` maintenance stream through `step()`'s bounded waves instead of synchronously
        // processing hundreds of thousands of pages/blocks in one `scheduler:step` call.
        if !self.pending_freed.is_empty()
            || !self.blocks.evicts.pending_forgets.is_empty()
            || self.tier.has_pending_catalogue()
            || self.serving.has_pending()
        {
            return;
        }
        let shrink = drain.shrink;
        let flushed_published = drain.flushed_published;
        let flushed_aside = drain.flushed_aside;
        let lent_empty = drain.lent.is_empty() && drain.deferred_lends.is_empty();
        if !self.serving.drained()
            || !self.requests.waiting.is_empty()
            || !self.handoff.migrations.is_empty()
            || !self.tier.storing.is_empty()
            || !self.blocks.evicts.kept.is_empty()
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
                if !self.flush_published_wave() {
                    return;
                }
                if self.pair.evicting() {
                    return;
                }
                if let Some(drain) = self.lifecycle.draining.as_mut() {
                    drain.flushed_published = true;
                }
            }
            if !flushed_aside && !self.blocks.evicts.aside.is_empty() {
                if let Some(drain) = self.lifecycle.draining.as_mut() {
                    drain.flushed_aside = true;
                }
                self.evict_kept();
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
                        self.submit_resize(arena, 0, Owed::Drain { asked: 0 });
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
            self.expand_take(ExpandInput::SetDraining { draining: false });
            self.lifecycle.paused = true;
            let _ = drain.reply.send(());
        }
    }

    /// Retries pending final drain shrinks once actual progress arrives or backoff elapses.
    pub(super) fn retry_drain_shrink(&mut self, progressed: bool) {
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
            || self.groups.iter().any(|group| group.in_flight > 0)
            || drain.retry_shrink.is_empty()
        {
            return;
        }
        if !progressed
            && drain
                .retry_shrink_at
                .is_some_and(|at| self.clock.now() < at)
        {
            return;
        }
        if !self.blocks.evicts.kept.is_empty() {
            let keys = std::mem::take(&mut self.blocks.evicts.kept);
            self.submit_evicts(keys);
            if self.pair.evicting() {
                return;
            }
        }
        let retry = self
            .lifecycle
            .draining
            .as_mut()
            .map(|drain| {
                drain.retry_shrink_at = None;
                std::mem::take(&mut drain.retry_shrink)
            })
            .unwrap_or_default();
        for arena in retry {
            if !self.resizing(arena) {
                self.submit_resize(arena, 0, Owed::Drain { asked: 0 });
            }
        }
    }

    /// Gives the context arenas' memory back while a drain to an epoch of another layout
    /// (`shrink`) waits for its requests to end.
    pub(super) fn give_back(&mut self) {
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
                || self.groups.iter().any(|group| group.in_flight > 0))
        {
            return;
        }
        if drain.lend && self.serving.drained() && !drain.lent.is_empty() {
            if drain.lent_shrunk {
                return;
            }
            let now = self.clock.now();
            let stalled = if let Some(drain) = self.lifecycle.draining.as_mut() {
                let since = *drain.lent_progress_at.get_or_insert(now);
                now.saturating_duration_since(since) >= LENT_GIVE_BACK_GRACE
            } else {
                false
            };
            if !stalled {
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
                    self.submit_resize(arena, 0, Owed::Drain { asked: 0 });
                    started_evict = true;
                    continue;
                }
                let (reach, _) = self.allocator.reach(arena);
                let target = reach.div_ceil(part).saturating_mul(part);
                if target < bytes {
                    if let Some(drain) = self.lifecycle.draining.as_mut() {
                        drain.giving.push(arena);
                    }
                    self.submit_resize(arena, target, Owed::Drain { asked: target });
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
        // Let active `Completion::Freed` / `Listing::Shrunk` / catalogue / `Serving` maintenance
        // waves finish forgetting vanished blocks before flushing cached blocks (flushing early
        // would emit spurious `Request::Evict`s for blocks the pool already dropped).
        if !self.pending_freed.is_empty()
            || !self.blocks.evicts.pending_forgets.is_empty()
            || self.tier.has_pending_catalogue()
            || self.serving.has_pending()
        {
            return;
        }
        if flush_cached && !flushing && !self.pair.evicting() {
            let _ = self.flush_published_wave();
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
                let computed = self.serving.view(id.0).map_or(0, |view| view.computed);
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
                self.submit_resize(arena, target, Owed::Drain { asked: target });
            }
        }
    }

    /// Stops the scheduler on a fault it cannot recover from.
    pub(super) fn fail(&mut self, error: Error) {
        if self.lifecycle.stopped {
            return;
        }
        self.lifecycle.stopped = true;
        self.handoff.precopy = None;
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
        self.handoff.precopy = None;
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
