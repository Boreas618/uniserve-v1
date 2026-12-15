//! Preemption and resumption: the engine takes back a running request's positions, and the
//! request is admitted again.

// The transitions' imports, the serving machine's types and the shared helpers.
use super::*;

verus! {

impl Serving {
    /// The engine takes back every position of the running request `request`, which has no step
    /// in flight, no reservation of the pending answer and no row on the device: `Contexts`
    /// preempts it (its cells are released, [`Release`]) and it waits there with its record;
    /// `Requests` unmounts its record, which reaches no position; the scheduler drops it, and an
    /// open question about it is answered by nothing. Any other request is refused.
    pub(super) fn preempt(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let slot = match self.slot_of(request) {
            Some(slot) => slot,
            None => {
                self.refuse();
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                return;
            },
        };
        let idle = match &self.entries[slot] {
            Some(e) => e.id == request && !e.reserved && e.rows == 0 && e.ended.is_none() && e.handoff.is_none(),
            None => false,
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !idle || !runs || self.contexts.reqs[slot].steps.len() > 0 {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        self.preempt_slot(slot);
    }

    /// Preempts the running request in `slot`, which has no step in flight, no reservation of
    /// the pending answer, no row on the device and no copy of its positions between hosts (the
    /// pool reads those cells until the copy ends): `Contexts` preempts it (its cells are
    /// released, [`Release`]) and it waits there with its record; `Requests` unmounts its record,
    /// which reaches no position; the scheduler drops it, and an open question about it is
    /// answered by nothing. Nothing of any other slot changes.
    pub(super) fn preempt_slot(&mut self, slot: usize)
        requires
            old(self).spec_inv(),
            slot < old(self).entries@.len(),
            slot < old(self).contexts.reqs@.len(),
            old(self).entries@[slot as int] is Some,
            !old(self).entries@[slot as int].unwrap().reserved,
            old(self).entries@[slot as int].unwrap().rows == 0,
            old(self).entries@[slot as int].unwrap().ended is None,
            old(self).entries@[slot as int].unwrap().handoff is None,
            old(self).contexts.reqs@[slot as int].state == RequestState::Running,
            old(self).contexts.reqs@[slot as int].steps@.len() == 0,
        ensures
            final(self).spec_inv(),
            final(self).entries@.len() == old(self).entries@.len(),
            final(self).contexts.reqs@.len() == old(self).contexts.reqs@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot
                ==> #[trigger] final(self).entries@[s] == old(self).entries@[s],
            forall|s: int| 0 <= s < old(self).contexts.reqs@.len() && s != slot
                ==> #[trigger] final(self).contexts.reqs@[s] == old(self).contexts.reqs@[s],
            final(self).entries@[slot as int] is Some,
            final(self).entries@[slot as int].unwrap().id == old(self).entries@[slot as int].unwrap().id,
            !final(self).entries@[slot as int].unwrap().reserved,
            final(self).entries@[slot as int].unwrap().rows == 0,
            final(self).entries@[slot as int].unwrap().ended is None,
            final(self).entries@[slot as int].unwrap().handoff is None,
            final(self).entries@[slot as int].unwrap().unanswered
                == old(self).entries@[slot as int].unwrap().unanswered,
            final(self).contexts.reqs@[slot as int].state == RequestState::Waiting,
            final(self).contexts.reqs@[slot as int].steps@.len() == 0,
            final(self).pending == old(self).pending,
            final(self).contexts.computation == old(self).contexts.computation,
            final(self).contexts.max_ahead == old(self).contexts.max_ahead,
    {
        let ghost pre = *self;
        let request = match &self.entries[slot] {
            Some(e) => e.id,
            None => return,
        };
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
        }
        let mut e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        let ghost taken = *self;
        proof {
            lemma_same_frame(pre, taken, slot as int, request);
        }

        // `Contexts`: the request gives up its positions and waits with its record.
        let group = e.group;
        let ghost before = *self;
        self.contexts.preempt(slot);
        let ghost preempted = self.contexts;
        let mut none: Vec<(usize, usize)> = Vec::new();
        let _ = self.drain_contexts(request, slot, group, 0, &mut none);
        proof {
            lemma_preempted(before.contexts, preempted, slot);
            lemma_ctx_frame(before, *self, slot as int, request);
            lemma_frame_trans(pre, before, *self, slot as int, request);
        }

        // `Requests`: the record is unmounted and reaches no position.
        let ghost before = *self;
        self.requests.take(ReqInput::Preempt { request });
        self.drain_requests(End::Failed);
        proof {
            lemma_req_frame(before, *self, slot as int, request);
            lemma_frame_trans(pre, before, *self, slot as int, request);
        }

        // The scheduler: the request leaves it.
        if self.scheduler.pending(request).is_some() {
            let ghost before = *self;
            self.scheduler.take(SchedInput::Dropped { request });
            let ghost dropped = self.scheduler;
            let _ = self.drain_scheduler();
            proof {
                crate::scheduler::lemma_sched_step(before.scheduler, dropped, SchedInput::Dropped { request });
                assert forall|x: RequestId| x != request implies #[trigger] self.spec_scheduled(x) == before.spec_scheduled(x) by {};
                lemma_sched_frame(before, *self, slot as int, request);
                lemma_frame_trans(pre, before, *self, slot as int, request);
            }
        }

        // The model is asked again once the request resumes.
        e.restart();
        let ghost before = *self;
        self.put_entry(slot, Some(e));
        proof {
            lemma_same_frame(before, *self, slot as int, request);
            lemma_frame_trans(pre, before, *self, slot as int, request);
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c.rec@ == pre.contexts.reqs@[slot as int].rec@);
            assert(spec_waits(r, c, self.entries@[slot as int].unwrap(), self.spec_scheduled(request)));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
    }

    /// The preempted request `request` resumes: when blocks of the host tier would let it start
    /// deeper than its group's alone, the pool is asked to load them ([`Load`]) and it is
    /// admitted once they are loaded; otherwise it is admitted now. Any other request is refused.
    pub(super) fn resume(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let slot = match self.slot_of(request) {
            Some(slot) => slot,
            None => {
                self.refuse();
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                return;
            },
        };
        let (live, group, awaits) = match &self.entries[slot] {
            Some(e) => (e.id == request && e.ended.is_none(), e.group, e.unanswered.is_some()),
            None => (false, 0, false),
        };
        // A withdrawn reservation whose `Grow` the pool has not answered may still change what
        // the pool holds at the positions an admission maps: it resumes once the answer arrived.
        if awaits {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        let waits = match self.contexts.reqs[slot].state {
            RequestState::Waiting => true,
            _ => false,
        };
        if live && waits {
            let hits = self.contexts.tier_hits(slot);
            if hits.len() > 0 {
                self.emit(Output::Load(Load::new(request, slot, group, hits)));
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                return;
            }
        }
        self.admit_waiting(request);
    }

    /// The waiting request `request` (preempted, or waiting for tier blocks) is admitted:
    /// `Contexts` maps the deepest cached prefix of its record ([`Map`]), `Requests` mounts its
    /// record, which reaches that prefix, and the model is asked for its next step. Its steps
    /// stage its record from the host through its last token (the record's length is its
    /// [`RequestView::prompt`] from now on). Any other request is refused.
    pub(super) fn admit_waiting(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let ghost pre = *self;
        let slot = match self.slot_of(request) {
            Some(slot) => slot,
            None => {
                self.refuse();
                proof {
                    lemma_same_links(pre, *self, Set::empty());
                }
                return;
            },
        };
        let live = match &self.entries[slot] {
            Some(e) => e.id == request && e.ended.is_none(),
            None => false,
        };
        let waits = match self.contexts.reqs[slot].state {
            RequestState::Waiting => true,
            _ => false,
        };
        if !live || !waits {
            self.refuse();
            proof {
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        proof {
            assert(pre.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_except(pre, Set::empty(), slot as int);
        }
        let mut e = match self.take_entry(slot) {
            Some(e) => e,
            None => return,
        };
        let ghost taken = *self;
        proof {
            lemma_same_frame(pre, taken, slot as int, request);
        }

        // `Contexts` admits it again, mapping the deepest prefix every context reaches.
        let group = e.group;
        let ghost waiting = self.contexts;
        self.contexts.admit(slot);
        let ghost admitted = self.contexts;
        proof {
            if !spec_stutter(waiting, admitted) {
                lemma_admitted(waiting, admitted, slot);
            }
        }
        let mut none: Vec<(usize, usize)> = Vec::new();
        let drained = self.drain_contexts(request, slot, group, 0, &mut none);
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !runs {
            // `Contexts` changed nothing: the request still waits.
            proof {
                assert(spec_stutter(waiting, admitted)) by {
                    if !spec_stutter(waiting, admitted) {
                        lemma_admitted(waiting, admitted, slot);
                    }
                };
            }
            self.put_entry(slot, Some(e));
            self.refuse();
            proof {
                assert(self.contexts.reqs@ == pre.contexts.reqs@);
                assert(self.entries@ =~= pre.entries@);
                lemma_same_links(pre, *self, Set::empty());
            }
            return;
        }
        proof {
            assert(!spec_stutter(waiting, admitted));
            lemma_admitted(waiting, admitted, slot);
            lemma_ctx_frame(taken, *self, slot as int, request);
            lemma_frame_trans(pre, taken, *self, slot as int, request);
        }

        // `Requests` mounts the record, which reaches the mapped prefix with no step.
        let prefix = self.contexts.reqs[slot].n;
        let staged = self.contexts.reqs[slot].rec.len();
        let ghost before = *self;
        self.requests.take(ReqInput::Mount { request });
        self.drain_requests(End::Failed);
        let ghost mounted = *self;
        proof {
            lemma_req_frame(before, mounted, slot as int, request);
            lemma_frame_trans(pre, before, mounted, slot as int, request);
        }
        if prefix > 0 {
            self.requests.take(ReqInput::Mapped { request, prefix });
            self.drain_requests(End::Failed);
            proof {
                lemma_req_frame(mounted, *self, slot as int, request);
                lemma_frame_trans(pre, mounted, *self, slot as int, request);
            }
        }

        // The record is staged from the host through its last token.
        e.prompt = staged;
        e.reach = drained.reach;
        e.checkpoint_interval = self.checkpoint_interval;
        let ghost before = *self;
        self.put_entry(slot, Some(e));
        proof {
            lemma_same_frame(before, *self, slot as int, request);
            lemma_frame_trans(pre, before, *self, slot as int, request);
            let r = self.requests.records_spec()[request];
            let c = self.contexts.reqs@[slot as int];
            assert(c.rec@ == pre.contexts.reqs@[slot as int].rec@);
            assert(r.rec_pos == c.n);
            assert(spec_runs(r, c, self.entries@[slot as int].unwrap(), self.spec_scheduled(request), 0));
            assert(self.spec_link(slot as int, spec_lag(Set::empty(), slot as int)));
            lemma_conclude(pre, *self, slot as int, request, Set::empty());
        }
        self.ask_next(slot);
    }

    /// Parks `request` out of decision candidates (or marks its pending import unsubmitted and
    /// waiting for room) after a shortage found no immediate relief (`ShortWaitExclusionAndWake`).
    pub(super) fn defer_shortage(&mut self, request: RequestId)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).entries@.len() == old(self).entries@.len(),
            (old(self).ids.map_view().dom().contains(request)
                && old(self).entries@[old(self).ids.map_view()[request] as int] is Some
                && old(self).entries@[old(self).ids.map_view()[request] as int].unwrap().ended is None
                && old(self).contexts.reqs@[old(self).ids.map_view()[request] as int].state
                    == RequestState::Running) ==> {
                let slot = old(self).ids.map_view()[request] as int;
                &&& final(self).entries@[slot] is Some
                &&& final(self).entries@[slot].unwrap().shortage_wait
                &&& (old(self).entries@[slot].unwrap().handoff != Some(Handoff::Import) ==> (
                    final(self).spec_scheduled(request) is Some
                    && final(self).spec_scheduled(request).unwrap().0 == 0
                ))
            },
    {
        let ghost pre = *self;
        let slot = match self.slot_of(request) {
            Some(slot) => slot,
            None => return,
        };
        let (live, is_import) = match &self.entries[slot] {
            Some(e) => (
                e.id == request && e.ended.is_none(),
                matches!(e.handoff, Some(Handoff::Import)),
            ),
            None => (false, false),
        };
        let runs = match self.contexts.reqs[slot].state {
            RequestState::Running => true,
            _ => false,
        };
        if !live || !runs {
            return;
        }
        if is_import {
            if let Some(mut e) = self.take_entry(slot) {
                e.shortage_wait = true;
                e.import_submitted = false;
                self.put_entry(slot, Some(e));
            }
            proof {
                lemma_same_marks(pre, *self, Set::empty());
            }
            return;
        }
        let cur = match self.scheduler.pending(request) {
            Some(p) => p,
            None => 0,
        };
        if let Some(mut e) = self.take_entry(slot) {
            e.shortage_wait = true;
            if cur > 0 {
                e.deferred_pending = cur;
            }
            self.put_entry(slot, Some(e));
        }
        proof {
            lemma_same_marks(pre, *self, Set::empty());
        }
        self.demand(request, 0);
    }

    /// Wakes shortage-parked requests (on `group`, or across all groups when `None`), restoring
    /// saved scheduler demand so ready requests re-enter decision candidates
    /// (`ShortWaitExclusionAndWake`). Only a request a decision may pick again is given demand or
    /// asked: one a lending drain holds ([`Serving::hold`]) or whose withdrawn reservation the
    /// pool has not answered ([`Unanswered`]) stays out of every decision, its park and saved
    /// demand dropped (the model is asked again once it may step). A request with a reservation
    /// of its own in the pending answer or set aside stays parked with its saved demand until a later wake, once the
    /// pool answered that reservation.
    pub(super) fn wake_shortage(&mut self, group: Option<GroupId>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int|
                0 <= s < final(self).entries@.len()
                    && (#[trigger] final(self).entries@[s]) is Some
                    && final(self).entries@[s].unwrap().ended is None
                    && (!final(self).entries@[s].unwrap().reserved || final(self).entries@[s].unwrap().handoff is Some)
                    && (group is None || group == Some(final(self).entries@[s].unwrap().group))
                ==> !final(self).entries@[s].unwrap().shortage_wait,
    {
        if self.shortage_waiting == 0 {
            proof {
                reveal(spec_counts_inv);
                assert forall|s: int|
                    0 <= s < self.entries@.len()
                        && (#[trigger] self.entries@[s]) is Some
                        && self.entries@[s].unwrap().ended is None
                        && (!self.entries@[s].unwrap().reserved || self.entries@[s].unwrap().handoff is Some)
                        && (group is None || group == Some(self.entries@[s].unwrap().group))
                    implies !self.entries@[s].unwrap().shortage_wait
                by {
                    crate::collections::lemma_seq_sum_at(self.entries@, s, spec_shortage_fn());
                };
            }
            return;
        }
        let n = self.entries.len();
        let mut slot: usize = 0;
        while slot < n
            invariant
                self.spec_inv(),
                slot <= n,
                self.entries@.len() == n,
                forall|s: int|
                    0 <= s < slot
                        && (#[trigger] self.entries@[s]) is Some
                        && self.entries@[s].unwrap().ended is None
                        && (!self.entries@[s].unwrap().reserved || self.entries@[s].unwrap().handoff is Some)
                        && (group is None || group == Some(self.entries@[s].unwrap().group))
                    ==> !self.entries@[s].unwrap().shortage_wait,
            decreases n - slot,
        {
            let wake = match &self.entries[slot] {
                Some(e) => {
                    let in_group = match group {
                        None => true,
                        Some(g) => e.group == g,
                    };
                    // A reservation of its own waits for the pool's answer (an import's is the
                    // step another host computed, which waking only resubmits).
                    let answering = e.reserved && e.handoff.is_none();
                    e.ended.is_none() && e.shortage_wait && !answering && in_group
                },
                None => false,
            };
            if wake {
                let ghost before = *self;
                let (id, saved, steps) = match self.take_entry(slot) {
                    Some(mut e) => {
                        let id = e.id;
                        let saved = e.deferred_pending;
                        let steps = e.handoff.is_none() && !e.lend_due && e.unanswered.is_none();
                        e.shortage_wait = false;
                        e.deferred_pending = 0;
                        self.put_entry(slot, Some(e));
                        (id, saved, steps)
                    },
                    None => (RequestId(0), 0, false),
                };
                proof {
                    lemma_same_marks(before, *self, Set::empty());
                }
                let runs = slot < self.contexts.reqs.len() && match self.contexts.reqs[slot].state {
                    RequestState::Running => true,
                    _ => false,
                };
                if steps && runs {
                    if saved > 0 {
                        self.demand(id, saved);
                    } else {
                        self.ask_next(slot);
                    }
                }
            }
            slot += 1;
        }
    }

    /// Whether `request` is currently parked waiting for room after a shortage.
    pub fn is_shortage_waiting(&self, request: RequestId) -> (res: bool)
        requires
            self.wf(),
    {
        match self.slot_of(request) {
            Some(slot) => match &self.entries[slot] {
                Some(e) => e.ended.is_none() && e.shortage_wait,
                None => false,
            },
            None => false,
        }
    }

    /// Number of entries currently parked waiting for room after a shortage (`O(1)`).
    pub fn shortage_waiting(&self) -> (res: usize)
        requires
            self.wf(),
    {
        self.shortage_waiting
    }

    /// Breaks a mutual shortage-wait stall independently per worker group: for every group not
    /// listed in `returning_groups` where no running request in that group is unparked and ready
    /// and at least one parked request in that group holding committed positions shares its group
    /// with another live request, wakes that group's shortage-parked requests so relief can
    /// preempt a holder instead of deadlocking while another DP group stays active.
    pub(crate) fn resolve_shortage_stall(&mut self, returning_groups: &[GroupId]) -> (woke: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if self.shortage_waiting == 0 {
            return false;
        }
        let mut live: DenseMap<GroupId, usize> = DenseMap::new();
        let mut ready_groups: DenseMap<GroupId, bool> = DenseMap::new();
        let mut holders: Vec<GroupId> = Vec::new();
        let n = self.entries.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.spec_inv(),
                i <= n,
                self.entries@.len() == n,
                live.wf(),
                ready_groups.wf(),
            decreases n - i,
        {
            if let Some(e) = &self.entries[i] {
                if e.ended.is_none() {
                    let count = match live.get(&e.group) {
                        Some(count) => *count,
                        None => 0,
                    };
                    if count < 2 {
                        let _ = live.insert(e.group, count + 1);
                    }
                    let runs = i < self.contexts.reqs.len() && match self.contexts.reqs[i].state {
                        RequestState::Running => true,
                        _ => false,
                    };
                    if e.handoff.is_none() && runs {
                        if !e.shortage_wait {
                            let ready = match self.scheduler.pending(e.id) {
                                Some(p) => p > 0,
                                None => false,
                            };
                            if ready {
                                let _ = ready_groups.insert(e.group, true);
                            }
                        } else if self.contexts.reqs[i].n > 0 {
                            holders.push(e.group);
                        }
                    }
                }
            }
            i += 1;
        }
        let mut woke = false;
        let mut k: usize = 0;
        while k < holders.len()
            invariant
                self.spec_inv(),
                k <= holders@.len(),
                live.wf(),
                ready_groups.wf(),
            decreases holders@.len() - k,
        {
            let g = holders[k];
            let shared = match live.get(&g) {
                Some(count) => *count > 1,
                None => false,
            };
            let group_ready = match ready_groups.get(&g) {
                Some(r) => *r,
                None => false,
            };
            let mut group_returning = false;
            let mut r: usize = 0;
            while r < returning_groups.len()
                invariant
                    r <= returning_groups@.len(),
                decreases returning_groups@.len() - r,
            {
                if returning_groups[r] == g {
                    group_returning = true;
                }
                r += 1;
            }
            if shared && !group_ready && !group_returning {
                let _ = ready_groups.insert(g, true);
                self.wake_shortage(Some(g));
                woke = true;
            }
            k += 1;
        }
        woke
    }
}

/// Specification of `DualArenaReliefIsolation`: a shortage in `ArenaRole::Mutable` (`rw`) must
/// never evict or credit cached blocks living in `ArenaRole::Immutable` (`ro`).
pub open spec fn spec_cache_role_reclaimable(
    shortage_role: ArenaRole,
    cache_role: ArenaRole,
) -> bool {
    !(shortage_role == ArenaRole::Mutable && cache_role == ArenaRole::Immutable)
}

/// Whether cached blocks in `cache_role` may be evicted and credited toward a shortage in
/// `shortage_role` (`DualArenaReliefIsolation`).
pub fn cache_role_reclaimable(
    shortage_role: ArenaRole,
    cache_role: ArenaRole,
) -> (res: bool)
    ensures
        res == spec_cache_role_reclaimable(shortage_role, cache_role),
        (shortage_role == ArenaRole::Mutable && cache_role == ArenaRole::Immutable) ==> !res,
{
    match (shortage_role, cache_role) {
        (ArenaRole::Mutable, ArenaRole::Immutable) => false,
        _ => true,
    }
}

/// Specification of post-preemption `reclaim_unheld` isolation: when cached blocks live in
/// `ArenaRole::Immutable` (`ro`), reclaiming them after an `rw` preemption frees zero `rw` room
/// and is prohibited (`DualArenaReliefIsolation`).
pub open spec fn spec_reclaim_unheld_after_preempt_allowed(cache_role: ArenaRole) -> bool {
    cache_role != ArenaRole::Immutable
}

/// Whether unheld cached blocks in `cache_role` may be reclaimed after a preemption
/// (`DualArenaReliefIsolation`).
pub fn reclaim_unheld_after_preempt_allowed(cache_role: ArenaRole) -> (res: bool)
    ensures
        res == spec_reclaim_unheld_after_preempt_allowed(cache_role),
        cache_role == ArenaRole::Immutable ==> !res,
{
    match cache_role {
        ArenaRole::Immutable => false,
        ArenaRole::Mutable => true,
    }
}

/// Specification of `NoZeroPagePreemption`: `req` appears in `candidates` with strictly positive
/// `held_rw > 0`, and never self-preempts when running `alone`.
pub open spec fn spec_valid_victim(
    candidates: Seq<ReliefCandidate>,
    short_req: RequestId,
    alone: bool,
    req: RequestId,
) -> bool {
    exists|j: int|
        0 <= j < candidates.len()
        && (#[trigger] candidates[j]).request == req
        && candidates[j].held_rw > 0
        && !(alone && candidates[j].request == short_req)
}

/// Inputs describing a shortage episode for [`plan_shortage_relief`].
#[derive(Clone, Copy, Debug)]
pub struct ShortageContext<'a> {
    pub short_req: RequestId,
    pub short_is_continuation: bool,
    pub shortage_role: ArenaRole,
    pub cache_role: ArenaRole,
    pub candidates: &'a Vec<ReliefCandidate>,
    pub growing: bool,
    pub import_deadlock: bool,
    pub alone: bool,
    pub returning: bool,
}

/// Computes the authoritative shortage-relief plan for `ctx.short_req`, enforcing:
/// - `DualArenaReliefIsolation`: an `rw` (`Mutable`) shortage never evicts or credits `ro`
///   (`Immutable`) cached blocks, and preemption never wipes `ro` via `reclaim_unheld`;
/// - `NoZeroPagePreemption`: every selected preemption victim holds strictly positive `rw` pages
///   (`held_rw > 0`) and never self-preempts when running `alone`.
pub fn plan_shortage_relief(ctx: &ShortageContext<'_>) -> (plan: ShortagePlan)
    ensures
        plan.evict_cache == spec_cache_role_reclaimable(ctx.shortage_role, ctx.cache_role),
        (ctx.shortage_role == ArenaRole::Mutable && ctx.cache_role == ArenaRole::Immutable)
            ==> !plan.evict_cache,
        plan.reclaim_unheld_after_preempt == spec_reclaim_unheld_after_preempt_allowed(ctx.cache_role),
        ctx.cache_role == ArenaRole::Immutable ==> !plan.reclaim_unheld_after_preempt,
        forall|i: int| 0 <= i < plan.victims@.len() ==>
            spec_valid_victim(ctx.candidates@, ctx.short_req, ctx.alone, #[trigger] plan.victims@[i]),
{
    let short_req = ctx.short_req;
    let short_is_continuation = ctx.short_is_continuation;
    let shortage_role = ctx.shortage_role;
    let cache_role = ctx.cache_role;
    let candidates = ctx.candidates;
    let growing = ctx.growing;
    let import_deadlock = ctx.import_deadlock;
    let alone = ctx.alone;
    let returning = ctx.returning;
    let evict_cache = cache_role_reclaimable(shortage_role, cache_role);
    let reclaim_unheld_after_preempt = reclaim_unheld_after_preempt_allowed(cache_role);

    let mut has_other_progressing = false;
    let mut k: usize = 0;
    while k < candidates.len()
        invariant
            k <= candidates@.len(),
        decreases candidates@.len() - k,
    {
        if candidates[k].request != short_req && !candidates[k].waiting_room {
            has_other_progressing = true;
        }
        k += 1;
    }

    let group_stalled = !alone && !returning && !has_other_progressing;
    let yield_fresh_for_imports = growing && import_deadlock && !short_is_continuation;
    let allow_preempt = !growing || yield_fresh_for_imports || (!alone && (import_deadlock || group_stalled));

    let mut victims: Vec<RequestId> = Vec::new();
    if !allow_preempt {
        return ShortagePlan {
            evict_cache,
            reclaim_unheld_after_preempt,
            victims,
        };
    }

    if yield_fresh_for_imports {
        let mut i: usize = 0;
        while i < candidates.len()
            invariant
                i <= candidates@.len(),
                forall|v: int| 0 <= v < victims@.len() ==>
                    spec_valid_victim(candidates@, short_req, alone, #[trigger] victims@[v]),
            decreases candidates@.len() - i,
        {
            let c = candidates[i];
            if c.request == short_req && c.held_rw > 0 && !alone {
                proof {
                    assert(candidates@[i as int].request == c.request);
                    assert(spec_valid_victim(candidates@, short_req, alone, c.request));
                }
                victims.push(c.request);
            }
            i += 1;
        }
        return ShortagePlan {
            evict_cache,
            reclaim_unheld_after_preempt,
            victims,
        };
    }

    if growing && import_deadlock {
        let mut i: usize = 0;
        while i < candidates.len()
            invariant
                i <= candidates@.len(),
                forall|v: int| 0 <= v < victims@.len() ==>
                    spec_valid_victim(candidates@, short_req, alone, #[trigger] victims@[v]),
            decreases candidates@.len() - i,
        {
            let c = candidates[i];
            if !c.is_continuation && c.held_rw > 0 && !(alone && c.request == short_req) {
                proof {
                    assert(candidates@[i as int].request == c.request);
                    assert(spec_valid_victim(candidates@, short_req, alone, c.request));
                }
                victims.push(c.request);
            }
            i += 1;
        }
        if victims.len() == 0 && group_stalled {
            let mut m: usize = 0;
            while m < candidates.len()
                invariant
                    m <= candidates@.len(),
                    forall|v: int| 0 <= v < victims@.len() ==>
                        spec_valid_victim(candidates@, short_req, alone, #[trigger] victims@[v]),
                decreases candidates@.len() - m,
            {
                let c = candidates[m];
                if c.waiting_room && c.held_rw > 0 && !(alone && c.request == short_req) {
                    proof {
                        assert(candidates@[m as int].request == c.request);
                        assert(spec_valid_victim(candidates@, short_req, alone, c.request));
                    }
                    victims.push(c.request);
                }
                m += 1;
            }
        }
        return ShortagePlan {
            evict_cache,
            reclaim_unheld_after_preempt,
            victims,
        };
    }

    if growing && group_stalled {
        // Tier 1: oversized prompts that cannot fit current mapped capacity (`held_rw > 0`).
        let mut i: usize = 0;
        while i < candidates.len()
            invariant
                i <= candidates@.len(),
                forall|v: int| 0 <= v < victims@.len() ==>
                    spec_valid_victim(candidates@, short_req, alone, #[trigger] victims@[v]),
            decreases candidates@.len() - i,
        {
            let c = candidates[i];
            if c.oversized && c.held_rw > 0 && !(alone && c.request == short_req) {
                proof {
                    assert(candidates@[i as int].request == c.request);
                    assert(spec_valid_victim(candidates@, short_req, alone, c.request));
                }
                victims.push(c.request);
            }
            i += 1;
        }
        if victims.len() > 0 {
            return ShortagePlan {
                evict_cache,
                reclaim_unheld_after_preempt,
                victims,
            };
        }
        // Tier 2: holders already parked waiting for room (`held_rw > 0`).
        let mut m: usize = 0;
        while m < candidates.len()
            invariant
                m <= candidates@.len(),
                forall|v: int| 0 <= v < victims@.len() ==>
                    spec_valid_victim(candidates@, short_req, alone, #[trigger] victims@[v]),
            decreases candidates@.len() - m,
        {
            let c = candidates[m];
            if c.waiting_room && c.held_rw > 0 && !(alone && c.request == short_req) {
                proof {
                    assert(candidates@[m as int].request == c.request);
                    assert(spec_valid_victim(candidates@, short_req, alone, c.request));
                }
                victims.push(c.request);
            }
            m += 1;
        }
        if victims.len() > 0 {
            return ShortagePlan {
                evict_cache,
                reclaim_unheld_after_preempt,
                victims,
            };
        }
    }

    // Steady-state or fallback stall relief: any holder with `held_rw > 0` (excluding self if alone).
    let mut i: usize = 0;
    while i < candidates.len()
        invariant
            i <= candidates@.len(),
            forall|v: int| 0 <= v < victims@.len() ==>
                spec_valid_victim(candidates@, short_req, alone, #[trigger] victims@[v]),
        decreases candidates@.len() - i,
    {
        let c = candidates[i];
        if c.held_rw > 0 && !(alone && c.request == short_req) {
            proof {
                assert(candidates@[i as int].request == c.request);
                assert(spec_valid_victim(candidates@, short_req, alone, c.request));
            }
            victims.push(c.request);
        }
        i += 1;
    }

    ShortagePlan {
        evict_cache,
        reclaim_unheld_after_preempt,
        victims,
    }
}

} // verus!
