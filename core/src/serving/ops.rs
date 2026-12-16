//! The transitions of [`Serving`]: each input in terms of the three machines' inputs, and their
//! outputs in terms of the effects the backend performs.
//!
//! Every transition keeps [`Serving::spec_inv`]: each machine's invariant and the agreements
//! between them (`links.rs`). A machine's input is given only once `Serving` checked, on the
//! state it reads, that the machine takes it (its guard), or, for a `Contexts` input whose
//! refusal is possible, once it read the machine's state after it; what a refused input would
//! have left unaligned is undone by an input the machine always takes (`Withdraw`, `Discard`).
//!
//! Each family of inputs has its own module: questions and answers, shared blocks, the end of a
//! request, P/D disaggregation, preemption, the declaration, drain, migration, the step's
//! decision, the end of a batch, a lost batch and arrival.

use vstd::prelude::*;

use super::Map;
#[cfg(verus_keep_ghost)]
use super::frames::*;
#[cfg(verus_keep_ghost)]
use super::links::*;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::contexts::Request as CtxRequest;
#[cfg(verus_keep_ghost)]
use crate::contexts::{
    commit_rest, decls_view, spec_add_request, spec_admit, spec_commit, spec_demote, spec_dev_n,
    spec_dev_rec, spec_discard, spec_discard_enabled, spec_fault, spec_fault_enabled, spec_forget,
    spec_forget_enabled, spec_forward, spec_import, spec_import_enabled, spec_keep_tail,
    spec_learned, spec_load, spec_move, spec_pick, spec_pick_enabled, spec_placed,
    spec_placed_count, spec_preempt, spec_ran_count, spec_reclaim, spec_replace,
    spec_replace_enabled, spec_reserve, spec_same_record, spec_set_fenced, spec_set_publishing,
    spec_short, spec_store, spec_stutter, spec_tier_evict, spec_tier_learned, spec_trim,
    spec_upper, spec_withdraw, spec_withdraw_enabled,
};
use crate::decision::Candidates;
#[cfg(verus_keep_ghost)]
use crate::requests::RequestRecord;
#[cfg(verus_keep_ghost)]
use crate::requests::{
    ActiveStep, other_records_unchanged, rec_tla_eq, spec_in_flight_sum, spec_take,
};
use crate::scheduler::Work;

mod answers;
mod arrival;
mod blocks;
mod completion;
mod decision;
mod declaration;
mod disaggregation;
mod drain;
mod end;
mod loss;
mod migration;
mod preemption;

pub use preemption::{
    ShortageContext, cache_role_reclaimable, plan_shortage_relief,
    reclaim_unheld_after_preempt_allowed,
};

// The parts' specification items and lemmas, which the other parts use; erased outside Verus.
#[cfg(verus_keep_ghost)]
use {arrival::*, completion::*, decision::*, declaration::*, loss::*, migration::*};

verus! {

/// One picked reservation range `(base, top, reserve)` drained from `Contexts`.
pub(crate) type PickedRange = (usize, usize, Vec<(usize, usize)>);

/// What `Contexts` gave for one input of `Serving`, beyond the effects already queued.
pub(crate) struct Drained {
    /// The reservations picked: `(base, top, reserve)`.
    pub(crate) picked: Vec<PickedRange>,
    /// Whether a shared block was reclaimed or demoted.
    pub(crate) reclaimed: bool,
    /// The cells a `Withdrawn` or a `Committed` left unreleased (`dropped`): only a reservation
    /// the pool had not placed reserved them, and the pool holds them until it answers it.
    pub(crate) dropped: Vec<(usize, usize)>,
    /// Deepest appended-context prefix reach reported by `CtxOutput::Admitted` (or `0` when none).
    pub(crate) reach: usize,
}

/// `post` agrees with `pre` on everything the agreements read.
pub(crate) open spec fn spec_same_links(pre: Serving, post: Serving) -> bool {
    &&& post.requests.records_spec() == pre.requests.records_spec()
    &&& post.requests.ranks_spec() == pre.requests.ranks_spec()
    &&& post.contexts.reqs@ == pre.contexts.reqs@
    &&& post.scheduler.spec_requests_map() == pre.scheduler.spec_requests_map()
    &&& post.entries@ == pre.entries@
    &&& post.ids.map_view() == pre.ids.map_view()
}

/// What `spec_link` reads of each slot's entry is the same in `pre` and `post`.
pub(crate) open spec fn spec_same_marks(pre: Serving, post: Serving) -> bool {
    &&& post.entries@.len() == pre.entries@.len()
    &&& forall|s: int| 0 <= s < pre.entries@.len() ==> {
        &&& (#[trigger] post.entries@[s]).is_some() == pre.entries@[s].is_some()
        &&& pre.entries@[s].is_some() ==> {
            let a = pre.entries@[s].unwrap();
            let b = post.entries@[s].unwrap();
            &&& b.id == a.id
            &&& b.ended == a.ended
            &&& b.reserved == a.reserved
            &&& b.rows == a.rows
            &&& b.group == a.group
            &&& b.prompt == a.prompt
        }
    }
}

proof fn lemma_same_links(pre: Serving, post: Serving, l: Set<int>)
    requires
        spec_same_links(pre, post),
        pre.spec_linked(l),
    ensures
        post.spec_linked(l),
        // The reservations agreement carries when the rows waiting to launch are unchanged.
        (post.pending == pre.pending && post.aside@ == pre.aside@ && spec_answered(pre, Seq::empty()))
            ==> spec_answered(post, Seq::empty()),
{
    if post.pending == pre.pending && post.aside@ == pre.aside@ && spec_answered(pre, Seq::empty()) {
        lemma_same_answers(pre, post, Seq::empty());
    }
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(l, s)) by {
        assert(pre.spec_link(s, spec_lag(l, s)));
        match pre.entries@[s] {
            None => {},
            Some(e) => {
                assert(post.spec_scheduled(e.id) == pre.spec_scheduled(e.id));
            },
        }
    };
}

proof fn lemma_same_marks(pre: Serving, post: Serving, l: Set<int>)
    requires
        spec_same_marks(pre, post),
        post.requests.records_spec() == pre.requests.records_spec(),
        post.requests.ranks_spec() == pre.requests.ranks_spec(),
        post.contexts.reqs@ == pre.contexts.reqs@,
        post.scheduler.spec_requests_map() == pre.scheduler.spec_requests_map(),
        post.ids.map_view() == pre.ids.map_view(),
        pre.spec_linked(l),
    ensures
        post.spec_linked(l),
        (spec_same_answers(pre, post) && spec_answered(pre, Seq::empty())) ==> spec_answered(post, Seq::empty()),
{
    if spec_same_answers(pre, post) && spec_answered(pre, Seq::empty()) {
        lemma_same_answers(pre, post, Seq::empty());
    }
    assert forall|s: int| 0 <= s < post.entries@.len() implies #[trigger] post.spec_link(s, spec_lag(l, s)) by {
        assert(pre.spec_link(s, spec_lag(l, s)));
        assert(post.entries@[s].is_some() == pre.entries@[s].is_some());
        match pre.entries@[s] {
            None => {},
            Some(e) => {
                let e2 = post.entries@[s].unwrap();
                let sched = pre.spec_scheduled(e.id);
                let r = pre.requests.records_spec()[e.id];
                let c = pre.contexts.reqs@[s];
                assert(post.spec_scheduled(e.id) == sched);
                assert(e2.id == e.id && e2.ended == e.ended && e2.reserved == e.reserved && e2.rows == e.rows);
                if e.ended is None {
                    assert(spec_live(r, c, e, sched, spec_lag(l, s)));
                    if c.state == RequestState::Waiting {
                        assert(spec_waits(r, c, e, sched));
                        assert(spec_waits(r, c, e2, sched));
                    } else {
                        assert(spec_runs(r, c, e, sched, spec_lag(l, s)));
                        assert(spec_runs(r, c, e2, sched, spec_lag(l, s)));
                    }
                    assert(spec_live(r, c, e2, sched, spec_lag(l, s)));
                }
            },
        }
    };
    assert forall|id: RequestId| #[trigger] post.ids.map_view().dom().contains(id) implies {
        let s = post.ids.map_view()[id];
        &&& 0 <= s < post.entries@.len()
        &&& post.entries@[s as int].is_some()
        &&& post.entries@[s as int].unwrap().id == id
    } by {
        let s = pre.ids.map_view()[id];
        assert(pre.entries@[s as int].is_some());
    };
}

impl Serving {
    // -----------------------------------------------------------------------
    // The machines' outputs as effects
    // -----------------------------------------------------------------------

    /// Takes `Requests`' queued outputs: the tokens it committed and the end of a record are what
    /// the request's client is told; `cause` names why a record `Serving` discarded ended.
    fn drain_requests(&mut self, cause: End)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_same_links(*old(self), *final(self)),
            final(self).contexts == old(self).contexts,
            final(self).scheduler == old(self).scheduler,
            final(self).pending == old(self).pending,
            final(self).aside@ == old(self).aside@,
            final(self).ids == old(self).ids,
            final(self).requests.max_in_flight_spec() == old(self).requests.max_in_flight_spec(),
    {
        let n = self.requests.queued();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                spec_same_links(*old(self), *self),
                self.contexts == old(self).contexts,
                self.scheduler == old(self).scheduler,
                self.pending == old(self).pending,
                self.aside@ == old(self).aside@,
                self.ids == old(self).ids,
                self.requests.max_in_flight_spec() == old(self).requests.max_in_flight_spec(),
            decreases n - i,
        {
            match self.requests.take_output() {
                Some(ReqOutput::TokensCommitted { request, tokens, .. }) => {
                    self.emit(Output::Emit(Emit { request, event: Event::Tokens(tokens) }));
                },
                Some(ReqOutput::Stopped { request, .. }) => {
                    self.emit(Output::Emit(Emit { request, event: Event::End(End::Stopped) }));
                },
                Some(ReqOutput::Discarded { request, .. }) => {
                    self.emit(Output::Emit(Emit { request, event: Event::End(cause) }));
                },
                Some(_) => {},
                None => {},
            }
            i += 1;
        }
    }

    /// Takes the scheduler's queued outputs: its faults leave as they are, and its launches are
    /// returned in the order it gave them.
    fn drain_scheduler(&mut self) -> (launches: Vec<SchedLaunch>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_same_links(*old(self), *final(self)),
            final(self).contexts == old(self).contexts,
            final(self).requests == old(self).requests,
            final(self).pending == old(self).pending,
            final(self).aside@ == old(self).aside@,
            final(self).ids == old(self).ids,
            final(self).scheduler.spec_question() == old(self).scheduler.spec_question(),
            Scheduler::spec_same_groups(old(self).scheduler, final(self).scheduler),
    {
        let mut launches: Vec<SchedLaunch> = Vec::new();
        let n = self.scheduler.queued();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                spec_same_links(*old(self), *self),
                self.contexts == old(self).contexts,
                self.requests == old(self).requests,
                self.pending == old(self).pending,
                self.aside@ == old(self).aside@,
                self.ids == old(self).ids,
                self.scheduler.spec_question() == old(self).scheduler.spec_question(),
                Scheduler::spec_same_groups(old(self).scheduler, self.scheduler),
            decreases n - i,
        {
            match self.scheduler.take_output() {
                Some(SchedOutput::Launch(launch)) => launches.push(launch),
                Some(SchedOutput::Fault(fault)) => self.emit(Output::Fault(fault)),
                None => {},
            }
            i += 1;
        }
        launches
    }

    /// Takes `Contexts`' queued outputs for the request `id` of group `group` in `slot`, of which
    /// `rows` launched rows are still on the device: what the pool and the device tables are to
    /// do. The cells a request ending releases wait in `deferred` while launched rows of it may
    /// still write them.
    fn drain_contexts(
        &mut self,
        id: RequestId,
        slot: usize,
        group: GroupId,
        rows: usize,
        deferred: &mut Vec<(usize, usize)>,
    ) -> (res: Drained)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_same_links(*old(self), *final(self)),
            final(self).contexts.reqs@ == old(self).contexts.reqs@,
            final(self).contexts.max_len == old(self).contexts.max_len,
            final(self).contexts.max_bound == old(self).contexts.max_bound,
            final(self).contexts.max_in_flight == old(self).contexts.max_in_flight,
            final(self).contexts.max_ahead == old(self).contexts.max_ahead,
            final(self).contexts.computation == old(self).contexts.computation,
            final(self).requests == old(self).requests,
            final(self).scheduler == old(self).scheduler,
            final(self).pending == old(self).pending,
            final(self).aside@ == old(self).aside@,
            final(self).ids == old(self).ids,
    {
        let mut drained = Drained { picked: Vec::new(), reclaimed: false, dropped: Vec::new(), reach: 0 };
        let n = self.contexts.outputs.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                spec_same_links(*old(self), *self),
                self.contexts.reqs@ == old(self).contexts.reqs@,
                self.contexts.max_len == old(self).contexts.max_len,
                self.contexts.max_bound == old(self).contexts.max_bound,
                self.contexts.max_in_flight == old(self).contexts.max_in_flight,
                self.contexts.max_ahead == old(self).contexts.max_ahead,
                self.contexts.computation == old(self).contexts.computation,
                self.requests == old(self).requests,
                self.scheduler == old(self).scheduler,
                self.pending == old(self).pending,
                self.aside@ == old(self).aside@,
                self.ids == old(self).ids,
            decreases n - i,
        {
            match self.contexts.take_output() {
                Some(CtxOutput::Admitted { prefix, reach, mapped, live, cloned, .. }) => {
                    drained.reach = reach;
                    self.emit(Output::Map(Map { request: id, slot, group, prefix, reach, blocks: mapped, live, cloned }));
                },
                Some(CtxOutput::Picked { base, top, reserve, .. }) => {
                    drained.picked.push((base, top, reserve));
                },
                Some(CtxOutput::Committed { published, sealed, released, dropped, .. }) => {
                    // Every block and snapshot the commit took goes to the pool's commit under
                    // its key, duplicates of blocks the group holds included: the pool keeps
                    // whichever copy it still holds, and a duplicate block stays the request's
                    // own. A commit maps nothing, so it never gives up pages the request reads
                    // for a block the pool may no longer hold.
                    if published.len() > 0 {
                        self.emit(Output::Publish(Publish { request: id, slot, group, blocks: published, tokens: None }));
                    }
                    // Private blocks newly filled while shared cache publication is suppressed
                    // are sealed in place without entering the shared prefix cache.
                    if sealed.len() > 0 {
                        self.emit(Output::Seal(Seal { request: id, slot, group, blocks: sealed }));
                    }
                    // Only the cells whose pages the pool holds whatever it answers are released.
                    // The commit can land before the pool's answer to the request's unplaced
                    // reservation is read: the cells only that reservation made private
                    // (`dropped`) the pool gave up if it answered short, so a release of them
                    // would name positions its table does not hold; the caller keeps them until
                    // the answer.
                    if released.len() > 0 {
                        self.emit(Output::Release(Release { request: id, slot, group, cells: released }));
                    }
                    drained.dropped = dropped;
                },
                Some(CtxOutput::Withdrawn { released, dropped, .. }) => {
                    // A withdrawn step never launched: nothing on the device writes its cells.
                    // Only the cells whose pages the pool holds whatever it answers are released.
                    // The cells an unplaced reservation alone reserved (`dropped`) the pool gave
                    // up if it answered short, so a release of them would name positions its
                    // table does not hold; the caller keeps them until the pool's answer.
                    if released.len() > 0 {
                        self.emit(Output::Release(Release { request: id, slot, group, cells: released }));
                    }
                    drained.dropped = dropped;
                },
                Some(CtxOutput::Discarded { released, .. }) => {
                    // The cells only an unplaced reservation made private (`dropped`) are never
                    // released: the pool gives them up if it answers that reservation short, and
                    // frees them with the owner's table when the ended request is forgotten.
                    if rows > 0 {
                        let mut k: usize = 0;
                        while k < released.len()
                            decreases released@.len() - k,
                        {
                            deferred.push(released[k]);
                            k += 1;
                        }
                    } else if released.len() > 0 {
                        self.emit(Output::Release(Release { request: id, slot, group, cells: released }));
                    }
                },
                Some(CtxOutput::TailKept { tokens, published, .. }) => {
                    if published.len() > 0 {
                        self.emit(Output::Publish(Publish { request: id, slot, group, blocks: published, tokens: Some(tokens) }));
                    }
                },
                Some(CtxOutput::Preempted { released, .. }) => {
                    // A preempted request has no row on the device: its cells are released now.
                    if released.len() > 0 {
                        self.emit(Output::Release(Release { request: id, slot, group, cells: released }));
                    }
                },
                Some(CtxOutput::MovedGroup { from, to, copied, .. }) => {
                    self.emit(Output::Migrate(Migrate { request: id, slot, from: from as u32, to: to as u32, copied }));
                },
                Some(CtxOutput::Reclaimed { group, block, .. }) => {
                    drained.reclaimed = true;
                    self.emit(Output::Reclaim(Reclaim {
                        block,
                        granted: true,
                        group: Some(group),
                    }));
                },
                Some(CtxOutput::Demoted { group, block, .. }) => {
                    // The block's copy is in the tier: its pages in the group may go.
                    drained.reclaimed = true;
                    self.emit(Output::Reclaim(Reclaim {
                        block,
                        granted: true,
                        group: Some(group),
                    }));
                },
                Some(_) => {},
                None => {},
            }
            i += 1;
        }
        drained
    }

    // -----------------------------------------------------------------------
    // What `Serving` keeps of a request
    // -----------------------------------------------------------------------

    /// Sets the open question of the request in `slot`.
    fn set_question(&mut self, slot: usize, question: Option<u64>, asked_at: (usize, usize))
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            spec_same_answers(*old(self), *final(self)),
            forall|s: int| 0 <= s < old(self).entries@.len() && old(self).entries@[s] is Some ==> {
                &&& (#[trigger] final(self).entries@[s]).unwrap().shortage_wait
                    == old(self).entries@[s].unwrap().shortage_wait
                &&& final(self).entries@[s].unwrap().handoff
                    == old(self).entries@[s].unwrap().handoff
            },
    {
        match self.take_entry(slot) {
            Some(mut e) => {
                e.question = question;
                e.asked_at = asked_at;
                self.put_entry(slot, Some(e));
            },
            None => {},
        }
    }

    /// Sets the function the model stated for the next step of the request in `slot`.
    fn set_function(&mut self, slot: usize, function: u32)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            spec_same_answers(*old(self), *final(self)),
    {
        match self.take_entry(slot) {
            Some(mut e) => {
                e.function = function;
                self.put_entry(slot, Some(e));
            },
            None => {},
        }
    }

    /// Synchronizes `slot`'s entry `checkpoint_interval` with [`Serving::checkpoint_interval`] at
    /// an idle step boundary (no steps in flight) so a live `SetCheckpointInterval` takes effect
    /// cleanly on the next step without causing `Grow` and `Commit` to disagree.
    pub(super) fn refresh_checkpoint_interval(&mut self, slot: usize)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            spec_same_answers(*old(self), *final(self)),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot ==>
                #[trigger] final(self).entries@[s] == old(self).entries@[s],
            old(self).entries@[slot as int] is Some ==> {
                let a = old(self).entries@[slot as int].unwrap();
                let b = final(self).entries@[slot as int].unwrap();
                &&& b.handoff == a.handoff
                &&& b.unanswered == a.unanswered
            },
    {
        let interval = self.checkpoint_interval;
        match self.take_entry(slot) {
            Some(mut e) => {
                e.checkpoint_interval = interval;
                self.put_entry(slot, Some(e));
            },
            None => {},
        }
    }

    /// Sets whether the request in `slot` has a reservation in the pending answer, and its rows on
    /// the device.
    fn set_marks(&mut self, slot: usize, reserved: bool, rows: usize)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
            old(self).entries@[slot as int] is Some,
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot ==>
                #[trigger] final(self).entries@[s] == old(self).entries@[s],
            final(self).entries@[slot as int] is Some,
            ({
                let a = old(self).entries@[slot as int].unwrap();
                let b = final(self).entries@[slot as int].unwrap();
                &&& b.id == a.id
                &&& b.ended == a.ended
                &&& b.group == a.group
                &&& b.prompt == a.prompt
                &&& b.reserved == reserved
                &&& b.rows == rows
                &&& b.handoff == a.handoff
            }),
    {
        match self.take_entry(slot) {
            Some(mut e) => {
                e.reserved = reserved;
                e.rows = rows;
                self.put_entry(slot, Some(e));
            },
            None => {},
        }
    }

    /// Sets the copy between hosts the request in `slot` takes part in.
    fn set_handoff(&mut self, slot: usize, handoff: Option<Handoff>)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot ==>
                #[trigger] final(self).entries@[s] == old(self).entries@[s],
            old(self).entries@[slot as int] is Some ==> {
                let a = old(self).entries@[slot as int].unwrap();
                let b = final(self).entries@[slot as int].unwrap();
                &&& final(self).entries@[slot as int] is Some
                &&& b.id == a.id
                &&& b.ended == a.ended
                &&& b.reserved == a.reserved
                &&& b.rows == a.rows
                &&& b.group == a.group
                &&& b.prompt == a.prompt
                &&& b.handoff == handoff
            },
    {
        match self.take_entry(slot) {
            Some(mut e) => {
                e.handoff = handoff;
                if handoff.is_none() || matches!(handoff, Some(Handoff::Import)) {
                    e.import_submitted = false;
                    e.shortage_wait = false;
                }
                self.put_entry(slot, Some(e));
            },
            None => {},
        }
    }

    /// Saves `pending` on the shortage-parked entry in `slot` for restoration on wake.
    fn set_deferred_pending(&mut self, slot: usize, pending: u32)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            spec_same_answers(*old(self), *final(self)),
    {
        match self.take_entry(slot) {
            Some(mut e) => {
                e.deferred_pending = pending;
                self.put_entry(slot, Some(e));
            },
            None => {},
        }
    }

    /// Sets the withdrawn reservation of the request in `slot` whose `Grow` the pool has not
    /// answered.
    fn set_unanswered(&mut self, slot: usize, unanswered: Option<Unanswered>)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            spec_same_answers(*old(self), *final(self)),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot ==>
                #[trigger] final(self).entries@[s] == old(self).entries@[s],
    {
        match self.take_entry(slot) {
            Some(mut e) => {
                e.unanswered = unanswered;
                self.put_entry(slot, Some(e));
            },
            None => {},
        }
    }

    /// Adds `cells` to the cells the request in `slot` keeps for the pool's answer to its
    /// unplaced reservation ([`Entry::held`]).
    fn keep_held(&mut self, slot: usize, cells: Vec<(usize, usize)>)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            spec_same_answers(*old(self), *final(self)),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot ==>
                #[trigger] final(self).entries@[s] == old(self).entries@[s],
    {
        match self.take_entry(slot) {
            Some(mut e) => {
                let mut cells = cells;
                e.held.append(&mut cells);
                self.put_entry(slot, Some(e));
            },
            None => {},
        }
    }

    /// Takes the cells the request in `slot` keeps for the pool's answer to its unplaced
    /// reservation ([`Entry::held`]), leaving it none.
    fn take_held(&mut self, slot: usize) -> (cells: Vec<(usize, usize)>)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            spec_same_answers(*old(self), *final(self)),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot ==>
                #[trigger] final(self).entries@[s] == old(self).entries@[s],
    {
        let mut cells: Vec<(usize, usize)> = Vec::new();
        match self.take_entry(slot) {
            Some(mut e) => {
                core::mem::swap(&mut cells, &mut e.held);
                self.put_entry(slot, Some(e));
            },
            None => {},
        }
        cells
    }

    /// Sets whether a lending drain holds the request in `slot` for its lend. A request held for
    /// its lend is parked by the drain, not for room: a shortage park and the demand it saved
    /// are dropped, so no wake gives it demand again ([`Serving::wake_shortage`]).
    fn set_lend_due(&mut self, slot: usize, due: bool)
        requires
            old(self).wf(),
            slot < old(self).entries@.len(),
        ensures
            final(self).wf(),
            Self::spec_same_machines(*old(self), *final(self)),
            spec_same_marks(*old(self), *final(self)),
            spec_same_answers(*old(self), *final(self)),
            final(self).entries@.len() == old(self).entries@.len(),
            forall|s: int| 0 <= s < old(self).entries@.len() && s != slot ==>
                #[trigger] final(self).entries@[s] == old(self).entries@[s],
            old(self).entries@[slot as int] is Some ==> {
                let a = old(self).entries@[slot as int].unwrap();
                let b = final(self).entries@[slot as int].unwrap();
                &&& final(self).entries@[slot as int] is Some
                &&& b.id == a.id
                &&& b.ended == a.ended
                &&& b.reserved == a.reserved
                &&& b.rows == a.rows
                &&& b.handoff == a.handoff
            },
    {
        match self.take_entry(slot) {
            Some(mut e) => {
                e.lend_due = due;
                if due {
                    e.shortage_wait = false;
                    e.deferred_pending = 0;
                }
                self.put_entry(slot, Some(e));
            },
            None => {},
        }
    }
}

impl Serving {
    /// Takes `input` with bounded work `budget` for bulk catalogue/tier inputs (`Learned`,
    /// `Listed`, `Catalogued`, `ForgetTier`, `Migrated`, `Loaded`).
    ///
    /// At most `budget` context-layer updates run inline (`0` = enqueue without executing); any
    /// remainder is queued internally and advanced via [`Input::StepPending`]. All other inputs
    /// execute immediately. [`Machine::take`] delegates to `take_budgeted(input, usize::MAX)`
    /// (unwrapping [`Input::Budgeted`] to its explicit budget).
    pub(crate) fn take_budgeted(&mut self, input: Input, budget: usize)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Serving::spec_composed(*old(self), *final(self)),
    {
        let check_launch = matches!(
            input,
            Input::Grown(_)
                | Input::Defer { .. }
                | Input::Cancelled { .. }
                | Input::Finished(_)
                | Input::Lost(_)
                | Input::Drain { .. }
                | Input::Tick { .. }
        );
        match input {
            Input::Arrived(arrival) => self.arrive(arrival),
            Input::Listed(listed) => self.listed_budgeted(listed, budget),
            Input::Catalogued(catalogue) => self.catalogued_budgeted(catalogue, budget),
            Input::ForgetTier { digests } => self.forget_tier_budgeted(digests, budget),
            Input::Lend { request } => self.lend(request),
            Input::Lent(lent) => self.lent(lent),
            Input::Imported(imported) => self.imported(imported),
            Input::Returned(returned) => self.returned(returned),
            Input::Cancelled { request } => self.cancelled(request),
            Input::Preempt { request } => self.preempt(request),
            Input::Resume { request } => self.resume(request),
            Input::Replace { computation, decls, snapshots } => self.replace(computation, decls, snapshots),
            Input::SetPublishing { publishing } => self.set_publishing(publishing),
            Input::SetCheckpointInterval { interval } => self.set_checkpoint_interval(interval),
            Input::SetFenced { group, keys, fenced } => self.set_fenced(group, keys, fenced),
            Input::MoveGroup { request, group } => self.move_group(request, group),
            Input::Drain { deadline, lend, fallback, wave_limit } => {
                self.drain(deadline, lend, fallback, wave_limit)
            },
            Input::LendReturned { request } => self.lend_returned(request),
            Input::Uncordon => self.uncordon(),
            Input::Withdraw => self.withdraw(),
            Input::Invalidate => self.invalidate(),
            Input::Defer { request } => self.defer(request),
            Input::Migrated(migrated) => self.migrated_budgeted(migrated, budget),
            Input::Tick { now } => self.tick(now),
            Input::Reclaim { block } => self.reclaim(block),
            Input::Nexted(nexted) => self.nexted(nexted),
            Input::Grown(grown) => self.grown(grown),
            Input::Finished(finished) => self.finished(finished),
            Input::Lost(lost) => self.lost(lost),
            Input::Learned(learned) => self.learned_budgeted(learned, budget),
            Input::Store { block } => self.store(block, false),
            Input::Demote { block } => self.store(block, true),
            Input::Stored(stored) => self.stored(stored),
            Input::Prefetch { group, digests } => self.prefetch(group, digests),
            Input::Loaded(loaded) => self.loaded_budgeted(loaded, budget),
            Input::DeferShortage { request } => self.defer_shortage(request),
            Input::WakeShortage { group } => self.wake_shortage(group),
            Input::ImportSubmitted { request } => self.import_submitted(request),
            Input::ImportShort { request, park } => self.import_short(request, park),
            Input::Rejoin => self.rejoin(),
            Input::ResolveShortageStall { returning_groups } => {
                let _ = self.resolve_shortage_stall(&returning_groups);
            },
            Input::StepPending { budget: step_budget } => {
                let _ = self.step_pending(step_budget);
                return;
            },
            Input::Budgeted { work, budget: work_budget } => match work {
                BulkInput::Learned(learned) => self.learned_budgeted(learned, work_budget),
                BulkInput::Listed(listed) => self.listed_budgeted(listed, work_budget),
                BulkInput::Catalogued(catalogue) => {
                    self.catalogued_budgeted(catalogue, work_budget)
                },
                BulkInput::ForgetTier { digests } => {
                    self.forget_tier_budgeted(digests, work_budget)
                },
                BulkInput::Migrated(migrated) => self.migrated_budgeted(migrated, work_budget),
                BulkInput::Loaded(loaded) => self.loaded_budgeted(loaded, work_budget),
            },
        }
        // The pending answer launches once every reservation it keeps is placed, whichever
        // input made it so: the pool's placement of its last one, or the end of a request whose
        // reservation the answer then forgets (a cancellation, an eviction, a request that met
        // its stop while a later step of it was reserved), which leaves the rest placed.
        if check_launch {
            self.try_launch();
        }
        // Past a lending drain's deadline, a request lends with the input that made it idle.
        self.lend_due();
    }
}

impl Machine for Serving {
    type Input = Input;
    type Output = Output;

    /// Every machine's invariant, and the agreements between them (`links.rs`).
    open spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    /// Every input steps each machine only through its own transitions, so each machine's
    /// invariant holds after it; the agreements hold after it too (`inv`).
    open spec fn spec_step(pre: Self, post: Self, input: Input) -> bool {
        post.spec_inv() && Serving::spec_composed(pre, post)
    }

    fn take(&mut self, input: Input) {
        self.take_budgeted(input, usize::MAX);
    }

    fn next(&mut self) -> Option<Output> {
        let ghost pre = *self;
        let out = self.outputs.pop_front();
        proof {
            lemma_same_links(pre, *self, Set::empty());
        }
        out
    }
}

} // verus!

pub use crate::scheduler::Answer;

impl Serving {
    /// Lends the step's decision to `decide`, the schedule mounted at the scheduler's decision
    /// point: the ready requests and the groups with room, as the candidates of one decision
    /// ([`Scheduler::runnable`]). An answer the scheduler refuses leaves as its fault and
    /// changes nothing; an accepted one reserves its positions and asks the pool to place them,
    /// and its batches launch once every reservation is placed. While an answer waits for its
    /// placements no other decision is lent. The rows set aside from an earlier answer
    /// ([`Input::Defer`]) that the pool placed since form the open answer first, before the
    /// schedule is asked ([`Input::Rejoin`]).
    pub fn dispatch<F>(&mut self, decide: F)
    where
        F: for<'s> FnOnce(Candidates<'s, RequestId>, Candidates<'s, GroupId>) -> Answer<'s>,
    {
        // The rows set aside that the pool placed since form the open answer first, so the
        // schedule is asked only once no answer of an earlier decision waits.
        self.rejoin();
        if self.pending.is_some() {
            return;
        }
        let batches = self.scheduler.answered(decide);
        self.reserve_checked(batches);
    }

    /// Whether an accepted answer waits for the pool to place its reservations.
    pub fn deciding(&self) -> bool {
        self.pending.is_some()
    }

    /// The rows of the open answer, each request with whether the pool placed its reservation;
    /// empty while no answer is open.
    pub fn open_rows(&self) -> Vec<(RequestId, bool)> {
        let Some((_, planned)) = &self.pending else {
            return Vec::new();
        };
        planned
            .iter()
            .map(|p| {
                let placed = self
                    .contexts
                    .reqs
                    .get(p.row.slot)
                    .and_then(|c| c.steps.last())
                    .is_some_and(|step| step.placed);
                (p.row.request, placed)
            })
            .collect()
    }

    /// The requests of the rows set aside from an answer ([`Input::Defer`]), in their order.
    pub fn aside(&self) -> Vec<RequestId> {
        self.aside.iter().map(|(_, p, _)| p.row.request).collect()
    }

    /// The candidates of the next step's decision: the ready requests and the groups with room.
    /// None while an answer waits for its placements.
    pub fn candidates(&self) -> (Vec<RequestId>, Vec<GroupId>) {
        if self.pending.is_some() {
            return (Vec::new(), Vec::new());
        }
        self.scheduler.runnable()
    }
}

// Read-only accessors and the executable form of the agreements between the three machines.
impl Serving {
    /// Inputs that answered or reported nothing `Serving` asked for, or that a machine refused.
    pub fn refusals(&self) -> u64 {
        self.refused
    }

    /// Active periodic overwritten-context checkpoint interval in token positions (`>= 1`).
    pub fn checkpoint_interval(&self) -> usize {
        self.checkpoint_interval
    }

    /// Table position (`k >= 1`, where `k * block_size` is the boundary token position) of the
    /// overwritten recurrent-state checkpoint that a step `[base, top)` of `request` takes, or `0`
    /// when the step takes no checkpoint.
    ///
    /// Shares the exact verified [`should_snapshot`] predicate used by `Serving::land_row` so
    /// `Request::Grow`, `Request::Import`, room accounting, and `Contexts::commit` always agree.
    /// Intentionally does not gate on `self.contexts.publishing`: a schedule-switch trial can
    /// toggle `SetPublishing(false)` before `Grow` and restore `SetPublishing(true)` via
    /// `CommitSchedule` before `land_row`, so `Grow` must still allocate the checkpoint slot
    /// whenever `should_snapshot` holds.
    pub fn checkpoint_position(&self, request: RequestId, base: usize, top: usize) -> u32 {
        if self.snapshots.is_empty() {
            return 0;
        }
        let Some(&slot) = self.ids.get(&request) else {
            return 0;
        };
        let Some(entry) = self.entries.get(slot).and_then(|e| e.as_ref()) else {
            return 0;
        };
        let Some(context) = self.contexts.requests().get(slot) else {
            return 0;
        };
        if context.no_write {
            return 0;
        }
        let block = self.contexts.block_size;
        if block == 0
            || !should_snapshot(
                base,
                top,
                entry.prompt,
                entry.reach,
                block,
                entry.checkpoint_interval,
            )
        {
            return 0;
        }
        let crossed = top / block;
        if crossed > u32::MAX as usize {
            u32::MAX
        } else {
            crossed as u32
        }
    }

    /// The request's facts as the model's `next` reads them, while it runs.
    pub fn view(&self, request: RequestId) -> Option<RequestView> {
        let slot = *self.ids.get(&request)?;
        let entry = self.entries.get(slot)?.as_ref()?;
        let context = self.contexts.requests().get(slot)?;
        if entry.ended.is_some() || context.state != RequestState::Running {
            return None;
        }
        let record = self.requests.get(request)?;
        let upper = self.contexts.upper(slot);
        Some(RequestView {
            prompt: entry.prompt,
            computed: context.n,
            in_flight: upper.saturating_sub(context.n),
            generated: record.generated.len(),
        })
    }

    /// The context's committed position for `request`, while `Serving` holds it: `context.n`
    /// while running, or the committed position recorded when the request ended (before
    /// `Contexts::discard` zeroed `context.n`). Unlike `Requests`'s `rec_pos`, this reflects the
    /// exact position the device committed and `Contexts` published read-only and kept/released
    /// blocks around, even when a multi-token speculative step hit a stop fact before its last
    /// token.
    pub fn committed(&self, request: RequestId) -> Option<usize> {
        let slot = *self.ids.get(&request)?;
        let entry = self.entries.get(slot)?.as_ref()?;
        let context = self.contexts.requests().get(slot)?;
        if entry.ended.is_none() {
            (context.state == RequestState::Running).then_some(context.n)
        } else {
            Some(entry.committed)
        }
    }

    /// The positions the model stated for the request's next step, as the scheduler holds them.
    pub fn stated(&self, request: RequestId) -> Option<u32> {
        self.scheduler.pending(request)
    }

    /// The slot of the request's positions in the device tables, while `Serving` holds it.
    pub fn slot(&self, request: RequestId) -> Option<usize> {
        self.ids.get(&request).copied()
    }

    /// The requests `Serving` holds, ended or not, with their slots.
    pub fn held(&self) -> Vec<(RequestId, usize)> {
        if self.ids.is_empty() {
            return Vec::new();
        }
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| entry.as_ref().map(|e| (e.id, slot)))
            .collect()
    }

    /// The requests that can be preempted ([`Input::Preempt`]): running, with no step in flight,
    /// no reservation of the pending answer and no row on the device.
    pub fn preemptible(&self) -> Vec<RequestId> {
        if self.ids.is_empty() {
            return Vec::new();
        }
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                let e = entry.as_ref()?;
                let c = self.contexts.reqs.get(slot)?;
                let idle = e.ended.is_none() && !e.reserved && e.rows == 0 && e.handoff.is_none();
                (idle && matches!(c.state, RequestState::Running) && c.steps.is_empty())
                    .then_some(e.id)
            })
            .collect()
    }

    /// Whether the scheduler drains ([`Input::Drain`]) and holds no request any more (`O(1)`).
    pub fn drained(&self) -> bool {
        self.cordoned && self.ids.is_empty()
    }

    /// Whether arena expansion (`Output::ExpandArena`) is permitted: strictly forbidden while a
    /// lending or deadline drain is active (`NoExpandDuringDrain`), and permitted during a
    /// complete drain (`!lend && deadline.is_none()`) whose already-admitted requests must run to
    /// completion without publishing to a successor-leased shared `kv_ro`.
    pub fn allows_arena_expansion(&self) -> bool {
        !(self.cordoned && (self.lend || self.deadline.is_some()))
    }

    /// Requests currently selected by the rolling-wave lending drain.
    pub fn wave_active(&self) -> &[RequestId] {
        &self.wave.active
    }

    /// Number of rolling-wave lends whose pool lend has returned (`Input::LendReturned`).
    pub fn wave_done(&self) -> usize {
        self.wave.done
    }

    /// Maximum concurrent rolling-wave lends permitted before the hard fallback deadline.
    pub fn wave_limit(&self) -> usize {
        if self.wave.max > 0 {
            self.wave.max
        } else if self.wave.done == 0 {
            1
        } else {
            2
        }
    }

    /// Whether a reservation of `request` was withdrawn before the pool answered its [`Grow`],
    /// whose answer has not arrived yet: until it does, the request takes no step and is not
    /// resumed ([`Input::Resume`] is refused).
    pub fn unanswered(&self, request: RequestId) -> bool {
        let Some(&slot) = self.ids.get(&request) else {
            return false;
        };
        matches!(self.entries.get(slot), Some(Some(e)) if e.unanswered.is_some())
    }

    /// The preempted requests, waiting to be resumed ([`Input::Resume`]).
    pub fn preempted(&self) -> Vec<RequestId> {
        if self.ids.is_empty() {
            return Vec::new();
        }
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                let e = entry.as_ref()?;
                let c = self.contexts.reqs.get(slot)?;
                (e.ended.is_none() && matches!(c.state, RequestState::Waiting)).then_some(e.id)
            })
            .collect()
    }

    /// The core's request records.
    pub fn requests(&self) -> &Requests {
        &self.requests
    }

    /// The context layer.
    pub fn contexts(&self) -> &Contexts {
        &self.contexts
    }

    /// The scheduler.
    pub fn scheduler(&self) -> &Scheduler {
        &self.scheduler
    }

    /// Checks every machine's invariant and the agreements between them for every request
    /// `Serving` holds:
    ///
    /// - L1: a running request's steps in `Requests` and in `Contexts` are one FIFO with equal
    ///   bounds (`Contexts` holding one more, the reservation of the pending answer, while it is
    ///   reserved), the scheduler counts as many in flight, and as many rows of it are launched;
    /// - L2: `Requests`' computed positions are `Contexts`' committed positions;
    /// - L3: `Contexts`' record is `Requests`' prompt followed by its generated tokens;
    /// - an ended request has ended in all three, and nothing schedules it.
    ///
    /// # Errors
    ///
    /// The first violation found.
    pub fn check(&self) -> Result<(), String> {
        self.requests.check()?;
        self.contexts.check()?;
        self.scheduler.check_invariants()?;
        if self.entries.len() > self.contexts.requests().len() {
            return Err("more entries than context slots".to_owned());
        }
        let mut held = 0;
        for (slot, entry) in self.entries.iter().enumerate() {
            let Some(e) = entry else { continue };
            held += 1;
            if self.ids.get(&e.id) != Some(&slot) {
                return Err(format!(
                    "request {} in slot {slot} is not found there",
                    e.id
                ));
            }
            let context = &self.contexts.requests()[slot];
            let record = self
                .requests
                .get(e.id)
                .ok_or_else(|| format!("request {} has no record", e.id))?;
            if e.ended.is_some() {
                if record.state != RecordState::Done || context.state != RequestState::Done {
                    return Err(format!("ended request {} still runs in a machine", e.id));
                }
                if self.scheduler.pending(e.id).is_some() {
                    return Err(format!("ended request {} is still scheduled", e.id));
                }
                continue;
            }
            // The cells a commit left to the pool's answer to the request's unplaced
            // reservation: that reservation is still the request's newest step, so no step
            // reserved any of them again, and the release a placed answer gives frees no cell
            // the request holds.
            if !e.held.is_empty() {
                let awaiting = e.reserved
                    && context.state == RequestState::Running
                    && context.steps.last().is_some_and(|step| !step.placed);
                if !awaiting {
                    return Err(format!(
                        "request {} keeps cells for the answer to a reservation it no longer awaits",
                        e.id
                    ));
                }
                for &(c, k) in &e.held {
                    if context.tab.get(c).and_then(|row| row.get(k))
                        != Some(&crate::contexts::Cell::Empty)
                    {
                        return Err(format!(
                            "request {} holds cell ({c}, {k}) it keeps for the pool's answer",
                            e.id
                        ));
                    }
                }
            }
            if context.state == RequestState::Waiting {
                // Preempted: it holds nothing anywhere and reaches no position.
                let idle = record.state == RecordState::Running
                    && !record.mounted
                    && record.steps.is_empty()
                    && record.computed() == 0
                    && context.n == 0
                    && context.steps.is_empty()
                    && !e.reserved
                    && e.rows == 0
                    && self.scheduler.pending(e.id).is_none();
                if !idle {
                    return Err(format!(
                        "preempted request {} still holds a step or a position",
                        e.id
                    ));
                }
                let p = record.prompt.len();
                let matches_rec = context.rec.len() == p + record.generated.len()
                    && context.rec[..p] == record.prompt[..]
                    && context.rec[p..] == record.generated[..];
                if !matches_rec {
                    return Err(format!(
                        "L3: preempted request {}'s context record is not its prompt and generated tokens",
                        e.id
                    ));
                }
                continue;
            }
            if record.state != RecordState::Running
                || !record.mounted
                || context.state != RequestState::Running
            {
                return Err(format!(
                    "running request {} is not running in every machine",
                    e.id
                ));
            }
            let extra = usize::from(e.reserved);
            if context.steps.len() != record.steps.len() + extra {
                return Err(format!(
                    "L1: request {} has {} steps in Contexts and {} in Requests (reserved: {})",
                    e.id,
                    context.steps.len(),
                    record.steps.len(),
                    e.reserved
                ));
            }
            for (k, step) in record.steps.iter().enumerate() {
                if step.bound != context.steps[k].bound {
                    return Err(format!("L1: request {} step {k} bounds differ", e.id));
                }
            }
            if e.rows != record.steps.len() {
                return Err(format!(
                    "L1: request {} has {} rows launched and {} steps in flight",
                    e.id,
                    e.rows,
                    record.steps.len()
                ));
            }
            let scheduled =
                usize::try_from(self.scheduler.request_in_flight(e.id)).unwrap_or(usize::MAX);
            if scheduled != record.steps.len() {
                return Err(format!(
                    "L1: request {} has {scheduled} steps in the scheduler and {} in Requests",
                    e.id,
                    record.steps.len()
                ));
            }
            if record.computed() != context.n {
                return Err(format!(
                    "L2: request {} computed {} positions, its contexts hold {}",
                    e.id,
                    record.computed(),
                    context.n
                ));
            }
            let p = record.prompt.len();
            let matches_rec = context.rec.len() == p + record.generated.len()
                && context.rec[..p] == record.prompt[..]
                && context.rec[p..] == record.generated[..];
            if !matches_rec {
                return Err(format!(
                    "L3: request {}'s context record is not its prompt and generated tokens",
                    e.id
                ));
            }
        }
        if self.ids.len() != held {
            return Err(format!("{} ids for {held} held requests", self.ids.len()));
        }
        self.check_answered()
    }

    /// The reservations agreement: a request holds a reservation of a step of its own exactly
    /// when the open answer or the rows set aside hold its row, never both and never twice, and
    /// every row there names a request `Serving` holds. An importing request's reservation is
    /// the step another host computed ([`Handoff::Import`]), which no answer holds.
    fn check_answered(&self) -> Result<(), String> {
        let planned: &[Planned] = match &self.pending {
            Some((_, planned)) => planned,
            None => &[],
        };
        let rows = planned
            .iter()
            .chain(self.aside.iter().map(|(_, row, _)| row));
        let mut seen: std::collections::HashSet<RequestId> = std::collections::HashSet::new();
        for row in rows {
            let request = row.row.request;
            if !seen.insert(request) {
                return Err(format!("request {request} has two rows waiting to launch"));
            }
            let reserved = self
                .ids
                .get(&request)
                .and_then(|&slot| self.entries.get(slot)?.as_ref())
                .is_some_and(|e| e.reserved && e.handoff != Some(Handoff::Import));
            if !reserved {
                return Err(format!(
                    "request {request} has a row waiting to launch and no reservation"
                ));
            }
        }
        for e in self.entries.iter().flatten() {
            if e.reserved && e.handoff != Some(Handoff::Import) && !seen.contains(&e.id) {
                return Err(format!(
                    "request {} holds a reservation no row waits to launch",
                    e.id
                ));
            }
        }
        Ok(())
    }
}
